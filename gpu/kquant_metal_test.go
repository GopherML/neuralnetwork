//go:build darwin && arm64 && cgo && metal && !purego

package gpu

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"sync"
	"testing"
)

func Test_MetalKQuantMatMulParity(t *testing.T) {
	var (
		gpu     = requireMetalDevice(t)
		native  = gpu.state.backend.(metalBackend).runtime
		initial = native.ResourceSnapshot()
	)

	type shapeCase struct {
		name              string
		rows, inner, cols int64
		zero              bool
	}
	var cases = []shapeCase{
		// Zero-value guard
		{name: "zero_m1_k256_n1", rows: 1, inner: 256, cols: 1, zero: true},
		{name: "zero_m3_k512_n7", rows: 3, inner: 512, cols: 7, zero: true},
		// M=1 (RowRT 2-row-per-simdgroup GEMV)
		{name: "m1_k256_n1", rows: 1, inner: 256, cols: 1},
		{name: "m1_k256_n7", rows: 1, inner: 256, cols: 7},
		{name: "m1_k512_n64", rows: 1, inner: 512, cols: 64},
		{name: "m1_k512_n65", rows: 1, inner: 512, cols: 65},
		// M=2..7 (GemvNT small-M multi-row kernel)
		{name: "m2_k256_n1", rows: 2, inner: 256, cols: 1},
		{name: "m2_k256_n7", rows: 2, inner: 256, cols: 7},
		{name: "m3_k512_n65", rows: 3, inner: 512, cols: 65},
		{name: "m7_k256_n7", rows: 7, inner: 256, cols: 7},
		{name: "m7_k512_n64", rows: 7, inner: 512, cols: 64},
		{name: "m7_k2048_n65", rows: 7, inner: 2048, cols: 65},
		// M>=8 (simdgroup_float8x8 tiled GEMM: partial, exact, edge, non-aligned N including N=1, N=7)
		{name: "m8_k256_n1", rows: 8, inner: 256, cols: 1},
		{name: "m8_k256_n7", rows: 8, inner: 256, cols: 7},
		{name: "m8_k512_n64", rows: 8, inner: 512, cols: 64},
		{name: "m9_k512_n65", rows: 9, inner: 512, cols: 65},
		{name: "m17_k512_n65", rows: 17, inner: 512, cols: 65},
		{name: "m32_k256_n64", rows: 32, inner: 256, cols: 64},
		{name: "m33_k512_n65", rows: 33, inner: 512, cols: 65},
		{name: "m64_k2048_n64", rows: 64, inner: 2048, cols: 64},
		{name: "m128_k512_n128", rows: 128, inner: 512, cols: 128},
		// Realistic Llama-3.2-1B decode & prefill shapes
		{name: "llama_qo_m1_k2048_n2048", rows: 1, inner: 2048, cols: 2048},
		{name: "llama_gate_m1_k2048_n8192", rows: 1, inner: 2048, cols: 8192},
		{name: "llama_down_m1_k8192_n2048", rows: 1, inner: 8192, cols: 2048},
		{name: "llama_lmhead_m1_k2048_n128256", rows: 1, inner: 2048, cols: 128256},
		{name: "llama_qo_m7_k2048_n2048", rows: 7, inner: 2048, cols: 2048},
		{name: "llama_qo_m64_k2048_n2048", rows: 64, inner: 2048, cols: 2048},
		{name: "llama_down_m17_k8192_n2048", rows: 17, inner: 8192, cols: 2048},
	}

	for _, dtype := range []DType{Q4_K, Q6_K} {
		t.Run(dtype.String(), func(t *testing.T) {
			var worstErr float64
			for _, tc := range cases {
				t.Run(tc.name, func(t *testing.T) {
					var (
						left   = make([]float32, tc.rows*tc.inner)
						weight = make([]float32, tc.cols*tc.inner)
						random = rand.New(rand.NewPCG(0x4b6b12, uint64(tc.rows*1000003+tc.inner*1009+tc.cols)))
					)
					if !tc.zero {
						for i := range left {
							left[i] = 2*random.Float32() - 1
						}
						for i := range weight {
							weight[i] = 2*random.Float32() - 1
						}
					}

					var (
						raw     []byte
						dequant []float32
						err     error
					)
					if dtype == Q4_K {
						raw, err = QuantizeQ4_K(weight)
						requireError(t, err, nil)
						dequant, err = DequantizeQ4_K(raw)
						requireError(t, err, nil)
					} else {
						raw, err = QuantizeQ6_K(weight)
						requireError(t, err, nil)
						dequant, err = DequantizeQ6_K(raw)
						requireError(t, err, nil)
					}

					var got = runMetalMatMulKQuantRaw(t, gpu, dtype, tc.rows, tc.inner, tc.cols, left, raw)
					var nanCount, maxErr = checkKQuantMatMulParity(t, tc.rows, tc.inner, tc.cols, left, dequant, got)
					if nanCount != 0 {
						t.Fatalf("%s %s produced %d NaN/Inf values", dtype, tc.name, nanCount)
					}
					if maxErr > worstErr {
						worstErr = maxErr
					}
				})
			}
			t.Logf("%s worst maxErr across all %d shapes: %g", dtype, len(cases), worstErr)
		})
	}

	var after = native.ResourceSnapshot()
	if after.LiveBuffers != initial.LiveBuffers || after.LiveBufferBytes != initial.LiveBufferBytes || after.LiveScopes != initial.LiveScopes {
		t.Fatalf("K-quant matmul leaked native resources: before %+v; after %+v", initial, after)
	}
}

func Test_MetalKQuantManualBlockAndSpecialValues(t *testing.T) {
	var (
		gpu = requireMetalDevice(t)
		inf = float32(math.Inf(1))
		nan = float32(math.NaN())
	)

	// Hand-constructed canonical Q4_K and Q6_K blocks tested across all 3 Metal
	// kernel paths (M=1 RowRT, M=3 SmallM, M=8 N=1 Tiled, M=9 N=9 Tiled, M=33 N=65 Tiled).
	var (
		q4Sc [8]uint8 = [8]uint8{3, 19, 37, 63, 49, 22, 58, 61}
		q4Mn [8]uint8 = [8]uint8{2, 15, 44, 62, 18, 53, 39, 60}
		q4Q  [256]uint8
		q6Sc [16]int8 = [16]int8{-128, -55, -19, -1, 0, 1, 14, 31, -127, -41, -7, 9, 25, 64, 99, 127}
		q6Q  [256]uint8
	)
	for i := range 256 {
		q4Q[i] = uint8((i*5 + 1) & 0x0f)
		q6Q[i] = uint8((i*11 + 7) & 63)
	}
	var (
		manualQ4 = buildManualQ4_KBlock(0.125, 0.0625, q4Sc, q4Mn, q4Q)
		manualQ6 = buildManualQ6_KBlock(0.03125, q6Sc, q6Q)
		deqQ4, _ = DequantizeQ4_K(manualQ4)
		deqQ6, _ = DequantizeQ6_K(manualQ6)
		rng      = rand.New(rand.NewPCG(0x4b6b99, 1))
	)

	type pathShape struct {
		name string
		m, n int64
	}
	var shapes = []pathShape{
		{name: "rowrt_m1_n1", m: 1, n: 1},
		{name: "rowrt_m1_n2", m: 1, n: 2},
		{name: "smallm_m3_n5", m: 3, n: 5},
		{name: "tiled_m8_n1", m: 8, n: 1},
		{name: "tiled_m9_n9", m: 9, n: 9},
		{name: "tiled_m33_n65", m: 33, n: 65},
	}

	for _, tc := range []struct {
		dtype DType
		block []byte
		deq   []float32
	}{
		{dtype: Q4_K, block: manualQ4, deq: deqQ4},
		{dtype: Q6_K, block: manualQ6, deq: deqQ6},
	} {
		t.Run("manual_"+tc.dtype.String(), func(t *testing.T) {
			for _, sc := range shapes {
				t.Run(sc.name, func(t *testing.T) {
					var (
						left      = make([]float32, sc.m*QuantBlockSizeK)
						rawBlocks = make([]byte, 0, int(sc.n)*len(tc.block))
						deqAll    = make([]float32, 0, int(sc.n)*QuantBlockSizeK)
					)
					for i := range left {
						left[i] = 2*rng.Float32() - 1
					}
					for range sc.n {
						rawBlocks = append(rawBlocks, tc.block...)
						deqAll = append(deqAll, tc.deq...)
					}
					var got = runMetalMatMulKQuantRaw(t, gpu, tc.dtype, sc.m, QuantBlockSizeK, sc.n, left, rawBlocks)
					var nanCount, _ = checkKQuantMatMulParity(t, sc.m, QuantBlockSizeK, sc.n, left, deqAll, got)
					if nanCount != 0 {
						t.Fatalf("manual %s %s produced %d NaN/Inf", tc.dtype, sc.name, nanCount)
					}
				})
			}
		})
	}

	// Special values: zero scale, NaN scale, Inf left, NaN left.
	for _, dtype := range []DType{Q4_K, Q6_K} {
		t.Run("special_"+dtype.String(), func(t *testing.T) {
			makeUniformBlock := func(dBits uint16) []byte {
				var blk = make([]byte, dtype.BlockBytes())
				if dtype == Q4_K {
					binary.LittleEndian.PutUint16(blk[0:2], dBits)
					binary.LittleEndian.PutUint16(blk[2:4], 0)
					for j := range 4 {
						blk[4+j] = 1
					}
					for j := 4; j < 8; j++ {
						blk[4+j+4] = 1
					}
					for i := range 128 {
						blk[16+i] = 0x11
					}
				} else {
					for i := range 128 {
						blk[i] = 0x11 // low 4 bits = 1
					}
					for i := range 64 {
						blk[128+i] = 0xAA // high 2 bits = 2 -> q = 33 -> q - 32 = +1
					}
					for i := range 16 {
						blk[192+i] = 1
					}
					binary.LittleEndian.PutUint16(blk[208:210], dBits)
				}
				return blk
			}

			var specialCases = []struct {
				name    string
				dBits   uint16
				leftVal float32
				want    float32
			}{
				{name: "zero_scale_finite_left", dBits: 0x0000, leftVal: 2.0, want: 0.0},
				{name: "zero_scale_inf_left", dBits: 0x0000, leftVal: inf, want: nan},
				{name: "nan_scale", dBits: 0x7e00, leftVal: 1.0, want: nan},
				{name: "inf_scale_zero_left", dBits: 0x7c00, leftVal: 0.0, want: nan},
				{name: "nan_left", dBits: Float32ToFloat16(1.0), leftVal: nan, want: nan},
				{name: "inf_left", dBits: Float32ToFloat16(1.0), leftVal: inf, want: inf},
			}

			for _, sc := range specialCases {
				t.Run(sc.name, func(t *testing.T) {
					var blk = makeUniformBlock(sc.dBits)
					for _, ps := range []struct{ m, n int64 }{{1, 1}, {1, 2}, {3, 2}, {8, 9}} {
						var (
							left = make([]float32, ps.m*QuantBlockSizeK)
							raw  = make([]byte, 0, int(ps.n)*len(blk))
						)
						for i := range left {
							left[i] = sc.leftVal
						}
						for range ps.n {
							raw = append(raw, blk...)
						}
						var got = runMetalMatMulKQuantRaw(t, gpu, dtype, ps.m, QuantBlockSizeK, ps.n, left, raw)
						for idx, v := range got {
							if !sameSpecialFloat32(v, sc.want) {
								t.Fatalf("%s M=%d N=%d idx=%d: got %g, want %g", sc.name, ps.m, ps.n, idx, v, sc.want)
							}
						}
					}
				})
			}
		})
	}
}

func Test_MetalKQuantGatherRowsBitExact(t *testing.T) {
	var (
		gpu     = requireMetalDevice(t)
		native  = gpu.state.backend.(metalBackend).runtime
		initial = native.ResourceSnapshot()
		ctx     = context.Background()
		vocab   = int64(17)
		width   = int64(512)
		rows    = []int64{0, 16, 5, 5, 1, 12}
	)

	for _, dtype := range []DType{Q4_K, Q6_K} {
		t.Run(dtype.String(), func(t *testing.T) {
			var (
				rng   = rand.New(rand.NewPCG(0x4b6b77, uint64(dtype)))
				vals  = make([]float32, vocab*width)
				src   = requireTensorWithDType(t, gpu, dtype, vocab, width)
				dstF  = requireTensor(t, gpu, int64(len(rows)), width)
				dstQ  = requireTensorWithDType(t, gpu, dtype, int64(len(rows)), width)
				scope = requireScope(t, gpu)
			)
			for i := range vals {
				vals[i] = 2*rng.Float32() - 1
			}
			requireError(t, src.UploadFloat32As(vals), nil)
			var (
				srcBytes = make([]byte, src.Bytes())
				deqRef   = make([]float32, vocab*width)
			)
			requireError(t, src.DownloadBytesInto(srcBytes), nil)
			requireError(t, src.DownloadFloat32Into(deqRef), nil)

			requireError(t, scope.GatherRows(src, rows, dstF), nil)
			requireError(t, scope.GatherRows(src, rows, dstQ), nil)
			requireError(t, scope.Submit(ctx), nil)
			requireError(t, scope.Wait(ctx), nil)
			requireError(t, scope.Close(), nil)

			var gotF = make([]float32, int64(len(rows))*width)
			requireError(t, dstF.DownloadInto(gotF), nil)
			for i, r := range rows {
				for c := range width {
					var (
						got  = gotF[int64(i)*width+c]
						want = deqRef[r*width+c]
					)
					if math.Float32bits(got) != math.Float32bits(want) {
						t.Fatalf("GatherRows %s->Float32 row %d (src %d) col %d: got %g (0x%08x), want %g (0x%08x)",
							dtype, i, r, c, got, math.Float32bits(got), want, math.Float32bits(want))
					}
				}
			}

			var (
				gotQ     = make([]byte, dstQ.Bytes())
				rowBytes = int((uint64(width) / QuantBlockSizeK) * dtype.BlockBytes())
			)
			requireError(t, dstQ.DownloadBytesInto(gotQ), nil)
			for i, r := range rows {
				var (
					gotSlice  = gotQ[i*rowBytes : (i+1)*rowBytes]
					wantSlice = srcBytes[int(r)*rowBytes : (int(r)+1)*rowBytes]
				)
				if !slices.Equal(gotSlice, wantSlice) {
					t.Fatalf("GatherRows %s->%s row %d (src %d) byte mismatch", dtype, dtype, i, r)
				}
			}
		})
	}

	var after = native.ResourceSnapshot()
	if after.LiveBuffers != initial.LiveBuffers || after.LiveBufferBytes != initial.LiveBufferBytes || after.LiveScopes != initial.LiveScopes {
		t.Fatalf("K-quant GatherRows leaked native resources: before %+v; after %+v", initial, after)
	}
}

func Test_MetalKQuantConcurrentStress(t *testing.T) {
	var (
		gpu     = requireMetalDevice(t)
		native  = gpu.state.backend.(metalBackend).runtime
		initial = native.ResourceSnapshot()
		ctx     = context.Background()
		rows    = int64(33)
		inner   = int64(512)
		cols    = int64(65)
		workers = 4
	)

	for _, dtype := range []DType{Q4_K, Q6_K} {
		t.Run(dtype.String(), func(t *testing.T) {
			var (
				rng     = rand.New(rand.NewPCG(0x4b6b88, uint64(dtype)))
				leftVal = make([]float32, rows*inner)
				weightV = make([]float32, cols*inner)
			)
			for i := range leftVal {
				leftVal[i] = 2*rng.Float32() - 1
			}
			for i := range weightV {
				weightV[i] = 2*rng.Float32() - 1
			}
			var weight = requireTensorWithDType(t, gpu, dtype, cols, inner)
			requireError(t, weight.UploadFloat32As(weightV), nil)
			var dequant = make([]float32, cols*inner)
			requireError(t, weight.DownloadFloat32Into(dequant), nil)

			var (
				wg   sync.WaitGroup
				errs = make(chan error, workers)
			)
			for worker := range workers {
				wg.Add(1)
				go func(workerID int) {
					defer wg.Done()
					var (
						left, errL = gpu.NewFloat32([]int64{rows, inner})
						out, errO  = gpu.NewFloat32([]int64{rows, cols})
					)
					if errL != nil {
						errs <- errL
						return
					}
					defer left.Close()
					if errO != nil {
						errs <- errO
						return
					}
					defer out.Close()
					if err := left.Upload(leftVal); err != nil {
						errs <- err
						return
					}
					for iter := range 3 {
						var scope, errS = gpu.NewScope()
						if errS != nil {
							errs <- errS
							return
						}
						if err := scope.MatMulRightTranspose(left, weight, out); err != nil {
							_ = scope.Close()
							errs <- err
							return
						}
						if err := scope.Submit(ctx); err != nil {
							_ = scope.Close()
							errs <- err
							return
						}
						if err := scope.Wait(ctx); err != nil {
							_ = scope.Close()
							errs <- err
							return
						}
						if err := scope.Close(); err != nil {
							errs <- err
							return
						}
						if iter == 2 {
							var got = make([]float32, rows*cols)
							if err := out.DownloadInto(got); err != nil {
								errs <- err
								return
							}
							for r := range rows {
								for c := range cols {
									var want float64
									for k := range inner {
										want += float64(leftVal[r*inner+k]) * float64(dequant[c*inner+k])
									}
									var diff = math.Abs(float64(got[r*cols+c]) - want)
									if diff > 1e-3 {
										errs <- fmt.Errorf("worker %d (%d,%d): got %g, want %g (diff %g)", workerID, r, c, got[r*cols+c], want, diff)
										return
									}
								}
							}
						}
					}
				}(worker)
			}
			wg.Wait()
			close(errs)
			for err := range errs {
				t.Fatal(err)
			}
		})
	}

	var after = native.ResourceSnapshot()
	if after.LiveBuffers != initial.LiveBuffers || after.LiveBufferBytes != initial.LiveBufferBytes || after.LiveScopes != initial.LiveScopes {
		t.Fatalf("concurrent K-quant matmul leaked native resources: before %+v; after %+v", initial, after)
	}
}

func runMetalMatMulKQuantRaw(
	t *testing.T,
	gpu *Device,
	dtype DType,
	rows, inner, cols int64,
	values []float32,
	rawRight []byte,
) (got []float32) {
	t.Helper()
	var (
		left        = requireTensor(t, gpu, rows, inner)
		right       = requireTensorWithDType(t, gpu, dtype, cols, inner)
		destination = requireTensor(t, gpu, rows, cols)
		scope       = requireScope(t, gpu)
		ctx         = context.Background()
		wantBytes   = uint64(cols*(inner/QuantBlockSizeK)) * dtype.BlockBytes()
	)
	if right.Bytes() != wantBytes {
		t.Fatalf("right bytes = %d, want %d", right.Bytes(), wantBytes)
	}
	requireError(t, left.Upload(values), nil)
	requireError(t, right.UploadBytes(rawRight), nil)
	requireError(t, scope.MatMulRightTranspose(left, right, destination), nil)
	requireError(t, scope.Submit(ctx), nil)
	requireError(t, scope.Wait(ctx), nil)
	requireError(t, scope.Close(), nil)
	got = make([]float32, rows*cols)
	requireError(t, destination.DownloadInto(got), nil)
	return got
}

func checkKQuantMatMulParity(
	t *testing.T,
	rows, inner, cols int64,
	left, dequant, got []float32,
) (nanCount int, maxErr float64) {
	t.Helper()
	var tol = 1e-4 * math.Sqrt(float64(inner))
	if tol < 5e-4 {
		tol = 5e-4
	}
	// For very wide outputs (e.g., N=128256), sample all edge columns plus strided interior
	// so tests remain fast while still verifying every output for NaN/Inf.
	var stride int64 = 1
	if rows*cols > 200000 {
		stride = 31
	}
	for i, v := range got {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			nanCount++
		}
		_ = i
	}
	if nanCount > 0 {
		return nanCount, math.NaN()
	}

	for r := range rows {
		var lOff = r * inner
		for c := int64(0); c < cols; c++ {
			if stride > 1 && c >= 64 && c < cols-64 && c%stride != 0 {
				continue
			}
			var (
				rOff = c * inner
				want float64
			)
			for k := range inner {
				want += float64(left[lOff+k]) * float64(dequant[rOff+k])
			}
			var (
				g    = got[r*cols+c]
				diff = math.Abs(float64(g) - want)
			)
			if diff > maxErr {
				maxErr = diff
			}
			if diff > tol {
				t.Fatalf("(%d,%d): got %g, want %g (diff %g > tol %g)", r, c, g, want, diff, tol)
			}
		}
	}
	return 0, maxErr
}
