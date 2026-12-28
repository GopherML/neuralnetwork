//go:build darwin && arm64 && cgo && metal && !purego

package gpu

import (
	"context"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func Test_MetalAddRMSNormParity(t *testing.T) {
	var (
		dev      = requireMetalDevice(t)
		native   = dev.state.backend.(metalBackend).runtime
		baseline = native.ResourceSnapshot()
		ctx      = context.Background()
	)

	type shapeCase struct {
		name string
		rows int64
		dim  int64
	}
	var shapes = []shapeCase{
		{name: "r1_d64", rows: 1, dim: 64},
		{name: "r1_d384", rows: 1, dim: 384},
		{name: "r1_d2048", rows: 1, dim: 2048},
		{name: "r8_d64", rows: 8, dim: 64},
		{name: "r8_d384", rows: 8, dim: 384},
		{name: "r8_d2048", rows: 8, dim: 2048},
		{name: "r32_d64", rows: 32, dim: 64},
		{name: "r32_d384", rows: 32, dim: 384},
		{name: "r32_d2048", rows: 32, dim: 2048},
		{name: "non_mult4_d1", rows: 4, dim: 1},
		{name: "non_mult4_d3", rows: 4, dim: 3},
		{name: "non_mult4_d13", rows: 5, dim: 13},
		{name: "non_mult4_d65", rows: 3, dim: 65},
		{name: "non_mult4_d387", rows: 2, dim: 387},
		{name: "non_mult4_d2049", rows: 2, dim: 2049},
		{name: "uncached_d4096", rows: 2, dim: 4096},
		{name: "uncached_d5120", rows: 2, dim: 5120},
	}

	for _, ioDType := range []DType{Float32, Float16} {
		for _, tc := range shapes {
			for _, inPlace := range []bool{false, true} {
				var weightDType = ioDType
				if tc.dim == 384 && ioDType == Float32 && inPlace {
					weightDType = BFloat16
				} else if tc.dim == 64 && ioDType == Float32 && inPlace {
					weightDType = Float16
				} else if tc.dim == 384 && ioDType == Float16 && inPlace {
					weightDType = Float32
				}
				var mode = "outofplace"
				if inPlace {
					mode = "inplace"
				}
				t.Run(fmt.Sprintf("%s/%s/w_%s/%s", ioDType, tc.name, weightDType, mode), func(t *testing.T) {
					var (
						n       = tc.rows * tc.dim
						resData = attentionValues(n, 1101, 1.5)
						xData   = attentionValues(n, 1102, 0.75)
						wData   = attentionValues(tc.dim, 1103, 1.0)
						resT    = requireTensorWithDType(t, dev, ioDType, tc.rows, tc.dim)
						xT      = requireTensorWithDType(t, dev, ioDType, tc.rows, tc.dim)
						wT      = requireTensorWithDType(t, dev, weightDType, tc.dim)
						normOut = requireTensorWithDType(t, dev, ioDType, tc.rows, tc.dim)
						resOut  = resT
					)
					if !inPlace {
						resOut = requireTensorWithDType(t, dev, ioDType, tc.rows, tc.dim)
					}
					requireError(t, resT.UploadFloat32As(resData), nil)
					requireError(t, xT.UploadFloat32As(xData), nil)
					requireError(t, wT.UploadFloat32As(wData), nil)

					var scope = requireScope(t, dev)
					requireError(t, scope.AddRMSNorm(resOut, normOut, resT, xT, wT, attentionEpsilon), nil)
					requireError(t, scope.Submit(ctx), nil)
					requireError(t, scope.Wait(ctx), nil)

					var (
						gotRes  = make([]float32, n)
						gotNorm = make([]float32, n)
					)
					requireError(t, resOut.DownloadFloat32Into(gotRes), nil)
					requireError(t, normOut.DownloadFloat32Into(gotNorm), nil)

					var wantRes, wantNorm = referenceAddRMSNorm(resData, xData, wData, int(tc.dim), attentionEpsilon, ioDType, weightDType)
					var (
						resTol  = 1e-6
						normTol = 2e-5
					)
					if ioDType == Float16 {
						resTol = 0 // FP16 add rounded to half must match bit-for-bit
						normTol = 5e-3
					}
					for i := range wantRes {
						if math.IsNaN(float64(gotRes[i])) || math.IsNaN(float64(gotNorm[i])) {
							t.Fatalf("unexpected NaN at idx %d: res=%v norm=%v", i, gotRes[i], gotNorm[i])
						}
						if d := math.Abs(float64(gotRes[i] - wantRes[i])); d > resTol {
							t.Fatalf("residualOut[%d] = %v, want %v (diff=%g > %g)", i, gotRes[i], wantRes[i], d, resTol)
						}
						if d := math.Abs(float64(gotNorm[i] - wantNorm[i])); d > normTol {
							t.Fatalf("normOut[%d] = %v, want %v (diff=%g > %g)", i, gotNorm[i], wantNorm[i], d, normTol)
						}
					}

					// Also verify exact parity against unfused Add + RMSNorm for FP32.
					if ioDType == Float32 && !inPlace && tc.rows == 1 && tc.dim == 2048 {
						var (
							refRes  = requireTensor(t, dev, tc.rows, tc.dim)
							refNorm = requireTensor(t, dev, tc.rows, tc.dim)
							sRef    = requireScope(t, dev)
						)
						requireError(t, sRef.Add(resT, xT, refRes), nil)
						requireError(t, sRef.RMSNorm(refRes, wT, refNorm, attentionEpsilon), nil)
						requireError(t, sRef.Submit(ctx), nil)
						requireError(t, sRef.Wait(ctx), nil)
						var (
							gotRefRes  = make([]float32, n)
							gotRefNorm = make([]float32, n)
						)
						requireError(t, refRes.DownloadInto(gotRefRes), nil)
						requireError(t, refNorm.DownloadInto(gotRefNorm), nil)
						for i := range n {
							if gotRes[i] != gotRefRes[i] {
								t.Fatalf("residualOut[%d] = %v != Add ref %v", i, gotRes[i], gotRefRes[i])
							}
							if d := math.Abs(float64(gotNorm[i] - gotRefNorm[i])); d > 1e-5 {
								t.Fatalf("normOut[%d] = %v != RMSNorm ref %v (diff=%g)", i, gotNorm[i], gotRefNorm[i], d)
							}
						}
					}
				})
			}
		}
	}

	// Edge cases: all-zero row, tiny epsilon, and huge MaxFloat32 values (zero NaNs).
	t.Run("edge_cases_zero_eps_and_huge_f32", func(t *testing.T) {
		var (
			rows    = int64(3)
			dim     = int64(8)
			resData = []float32{
				// Row 0: all zeros
				0, 0, 0, 0, 0, 0, 0, 0,
				// Row 1: huge values that would overflow x*x without scaled fallback
				math.MaxFloat32 * 0.4, -math.MaxFloat32 * 0.4, 1e30, -1e30, 1e25, 0, 1e20, -1e20,
				// Row 2: tiny sub-1e-18 values
				1e-20, -2e-20, 3e-20, -4e-20, 5e-20, -6e-20, 7e-20, -8e-20,
			}
			xData = []float32{
				0, 0, 0, 0, 0, 0, 0, 0,
				math.MaxFloat32 * 0.4, -math.MaxFloat32 * 0.4, 0, 0, 0, 0, 0, 0,
				1e-20, -1e-20, 1e-20, -1e-20, 1e-20, -1e-20, 1e-20, -1e-20,
			}
			wData = []float32{1, 1.5, 0.5, 2, -1, 0.25, 3, -0.5}
		)
		for _, eps := range []float32{1e-5, 1e-12, 1e-35} {
			var (
				resT    = requireTensor(t, dev, rows, dim)
				xT      = requireTensor(t, dev, rows, dim)
				wT      = requireTensor(t, dev, dim)
				resOut  = requireTensor(t, dev, rows, dim)
				normOut = requireTensor(t, dev, rows, dim)
			)
			requireError(t, resT.Upload(resData), nil)
			requireError(t, xT.Upload(xData), nil)
			requireError(t, wT.Upload(wData), nil)
			var scope = requireScope(t, dev)
			requireError(t, scope.AddRMSNorm(resOut, normOut, resT, xT, wT, eps), nil)
			requireError(t, scope.Submit(ctx), nil)
			requireError(t, scope.Wait(ctx), nil)

			var (
				gotRes  = make([]float32, rows*dim)
				gotNorm = make([]float32, rows*dim)
			)
			requireError(t, resOut.DownloadInto(gotRes), nil)
			requireError(t, normOut.DownloadInto(gotNorm), nil)
			var wantRes, wantNorm = referenceAddRMSNorm(resData, xData, wData, int(dim), eps, Float32, Float32)
			for i := range wantNorm {
				if math.IsNaN(float64(gotRes[i])) || math.IsNaN(float64(gotNorm[i])) {
					t.Fatalf("eps=%g idx=%d produced NaN: res=%v norm=%v", eps, i, gotRes[i], gotNorm[i])
				}
				if gotRes[i] != wantRes[i] {
					t.Fatalf("eps=%g res[%d] = %v, want %v", eps, i, gotRes[i], wantRes[i])
				}
				if d := math.Abs(float64(gotNorm[i] - wantNorm[i])); d > 1e-5 {
					t.Fatalf("eps=%g norm[%d] = %v, want %v (diff=%g)", eps, i, gotNorm[i], wantNorm[i], d)
				}
			}
		}
	})

	var after = native.ResourceSnapshot()
	if after.LiveBuffers != baseline.LiveBuffers || after.LiveBufferBytes != baseline.LiveBufferBytes || after.LiveScopes != baseline.LiveScopes {
		t.Fatalf("AddRMSNorm resource leak: before %+v after %+v", baseline, after)
	}
}

func Test_MetalArgMaxParity(t *testing.T) {
	var (
		dev      = requireMetalDevice(t)
		native   = dev.state.backend.(metalBackend).runtime
		baseline = native.ResourceSnapshot()
		ctx      = context.Background()
	)

	var (
		vocabs = []int64{1, 7, 255, 256, 1024, 8193, 32000, 128256, 128257}
		rows   = []int64{1, 4}
	)
	for _, dtype := range []DType{Float32, Float16} {
		for _, r := range rows {
			for _, v := range vocabs {
				t.Run(fmt.Sprintf("%s/r%d_v%d", dtype, r, v), func(t *testing.T) {
					var (
						rng  = rand.New(rand.NewPCG(uint64(r*1000003+v), uint64(dtype)*0x9e3779b97f4a7c15))
						n    = int(r * v)
						data = make([]float32, n)
					)
					for i := range data {
						data[i] = (rng.Float32()*2 - 1) * 20.0
					}
					// Plant a distinct peak per row (including ties at a later index) to test lowest-index tie-breaking.
					for row := range r {
						var peakIdx = int((row*97 + v/2) % v)
						data[int(row)*int(v)+peakIdx] = 42.5
						if v > 3 {
							var tieIdx = (peakIdx + int(v/3) + 1) % int(v)
							if tieIdx > peakIdx {
								data[int(row)*int(v)+tieIdx] = 42.5
							}
						}
					}

					var (
						inT  = requireTensorWithDType(t, dev, dtype, r, v)
						outT = requireTensorWithDType(t, dev, Int32, r)
					)
					requireError(t, inT.UploadFloat32As(data), nil)
					var scope = requireScope(t, dev)
					requireError(t, scope.ArgMax(inT, outT), nil)
					requireError(t, scope.Submit(ctx), nil)
					requireError(t, scope.Wait(ctx), nil)

					var (
						got  = make([]int32, r)
						want = referenceArgMax(data, int(r), int(v), dtype)
					)
					requireError(t, outT.DownloadInt32Into(got), nil)
					if !slices.Equal(got, want) {
						t.Fatalf("ArgMax(%s r=%d v=%d) = %v, want %v", dtype, r, v, got, want)
					}
				})
			}
		}
	}

	// Test multi-row (>8 rows) on large vocab (exercises 1-stage path for large vocab).
	t.Run("multi_row_16_vocab_16384", func(t *testing.T) {
		const (
			r = int64(16)
			v = int64(16384)
		)
		var (
			rng  = rand.New(rand.NewPCG(777, 888))
			data = make([]float32, r*v)
		)
		for i := range data {
			data[i] = -50.0 + rng.Float32()*10.0
		}
		for row := range r {
			data[row*v+(row*997)%v] = -1.25
		}
		var (
			inT  = requireTensor(t, dev, r, v)
			outT = requireTensorWithDType(t, dev, Int32, r, 1)
		)
		requireError(t, inT.Upload(data), nil)
		var scope = requireScope(t, dev)
		requireError(t, scope.ArgMax(inT, outT), nil)
		requireError(t, scope.Submit(ctx), nil)
		requireError(t, scope.Wait(ctx), nil)
		var (
			got  = make([]int32, r)
			want = referenceArgMax(data, int(r), int(v), Float32)
		)
		requireError(t, outT.DownloadInt32Into(got), nil)
		if !slices.Equal(got, want) {
			t.Fatalf("ArgMax 16x16384 = %v, want %v", got, want)
		}
	})

	// Edge cases: all-negative, all -Inf, mixed -Inf/negative, ties across threadgroups (128256), +Inf, NaN, -0/+0.
	t.Run("edge_cases_ties_negatives_inf_nan", func(t *testing.T) {
		var (
			negInf = float32(math.Inf(-1))
			posInf = float32(math.Inf(1))
			nanVal = float32(math.NaN())
			neg0   = float32(math.Copysign(0, -1))
		)
		for _, dtype := range []DType{Float32, Float16} {
			// Small 1-stage edge cases.
			var (
				cols  = int64(17)
				rows  = int64(7)
				small = make([]float32, rows*cols)
			)
			// Row 0: all negative, tie at idx 3 and 15
			for c := range cols {
				small[0*cols+c] = -100.0 - float32(c)
			}
			small[0*cols+3] = -2.5
			small[0*cols+15] = -2.5
			// Row 1: all -Inf -> index 0
			for c := range cols {
				small[1*cols+c] = negInf
			}
			// Row 2: -Inf everywhere except last element is -500
			for c := range cols {
				small[2*cols+c] = negInf
			}
			small[2*cols+16] = -500.0
			// Row 3: +Inf tie at idx 5 and 12
			for c := range cols {
				small[3*cols+c] = 10.0
			}
			small[3*cols+5] = posInf
			small[3*cols+12] = posInf
			// Row 4: -0.0 at idx 2, +0.0 at idx 7, negatives elsewhere -> lowest index 2 wins
			for c := range cols {
				small[4*cols+c] = -1.0
			}
			small[4*cols+2] = neg0
			small[4*cols+7] = 0.0
			// Row 5: NaNs mixed with finite negative -> finite wins
			for c := range cols {
				small[5*cols+c] = nanVal
			}
			small[5*cols+11] = -99.0
			// Row 6: all NaN -> index 0
			for c := range cols {
				small[6*cols+c] = nanVal
			}

			var (
				inT  = requireTensorWithDType(t, dev, dtype, rows, cols)
				outT = requireTensorWithDType(t, dev, Int32, rows)
			)
			requireError(t, inT.UploadFloat32As(small), nil)
			var scope = requireScope(t, dev)
			requireError(t, scope.ArgMax(inT, outT), nil)
			requireError(t, scope.Submit(ctx), nil)
			requireError(t, scope.Wait(ctx), nil)
			var (
				got  = make([]int32, rows)
				want = []int32{3, 0, 16, 5, 2, 11, 0}
			)
			requireError(t, outT.DownloadInt32Into(got), nil)
			if !slices.Equal(got, want) {
				t.Fatalf("small edge cases (%s) = %v, want %v", dtype, got, want)
			}

			// Large 2-stage (128256) edge cases: all -Inf, all equal negative, cross-group ties.
			const bigV = int64(128256)
			var big = make([]float32, 3*bigV)
			// Row 0: all -Inf -> 0
			for c := range bigV {
				big[0*bigV+c] = negInf
			}
			// Row 1: all -100, ties at 1000, 65000, 128255 -> 1000
			for c := range bigV {
				big[1*bigV+c] = -100.0
			}
			big[1*bigV+1000] = -1.0
			big[1*bigV+65000] = -1.0
			big[1*bigV+128255] = -1.0
			// Row 2: unique max at very last element 128255, all negative
			for c := range bigV {
				big[2*bigV+c] = -50.0
			}
			big[2*bigV+128255] = -0.25

			var (
				bigIn  = requireTensorWithDType(t, dev, dtype, 3, bigV)
				bigOut = requireTensorWithDType(t, dev, Int32, 3)
			)
			requireError(t, bigIn.UploadFloat32As(big), nil)
			var sBig = requireScope(t, dev)
			// Encode two ArgMax calls in the same scope to test scratch buffer reuse!
			var bigOut2 = requireTensorWithDType(t, dev, Int32, 3)
			requireError(t, sBig.ArgMax(bigIn, bigOut), nil)
			requireError(t, sBig.ArgMax(bigIn, bigOut2), nil)
			requireError(t, sBig.Submit(ctx), nil)
			requireError(t, sBig.Wait(ctx), nil)

			var (
				got1    = make([]int32, 3)
				got2    = make([]int32, 3)
				wantBig = []int32{0, 1000, 128255}
			)
			requireError(t, bigOut.DownloadInt32Into(got1), nil)
			requireError(t, bigOut2.DownloadInt32Into(got2), nil)
			if !slices.Equal(got1, wantBig) || !slices.Equal(got2, wantBig) {
				t.Fatalf("large 2-stage edge cases (%s) = (%v, %v), want %v", dtype, got1, got2, wantBig)
			}
		}
	})

	var after = native.ResourceSnapshot()
	if after.LiveBuffers != baseline.LiveBuffers || after.LiveBufferBytes != baseline.LiveBufferBytes || after.LiveScopes != baseline.LiveScopes {
		t.Fatalf("ArgMax resource leak: before %+v after %+v", baseline, after)
	}
}
