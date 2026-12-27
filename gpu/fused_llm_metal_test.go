//go:build darwin && arm64 && cgo && metal && !purego

package gpu

import (
	"context"
	"fmt"
	"math"
	"testing"
)

func Test_MetalSwiGLUSplitParity(t *testing.T) {
	var (
		dev      = requireMetalDevice(t)
		native   = dev.state.backend.(metalBackend).runtime
		baseline = native.ResourceSnapshot()
		ctx      = context.Background()
	)

	type testcase struct {
		name     string
		inShape  []int64
		outShape []int64
		dtype    DType
	}
	var tests = []testcase{
		{name: "decode_llama_1b_f32", inShape: []int64{1, 16384}, outShape: []int64{1, 8192}, dtype: Float32},
		{name: "prefill_llama_1b_f32", inShape: []int64{8, 16384}, outShape: []int64{8, 8192}, dtype: Float32},
		{name: "non_mult4_13_f32", inShape: []int64{5, 26}, outShape: []int64{5, 13}, dtype: Float32},
		{name: "non_mult4_1_f32", inShape: []int64{7, 2}, outShape: []int64{7, 1}, dtype: Float32},
		{name: "rank3_aligned_f32", inShape: []int64{2, 5, 128}, outShape: []int64{2, 5, 64}, dtype: Float32},
		{name: "rank3_tail_f32", inShape: []int64{2, 3, 30}, outShape: []int64{2, 3, 15}, dtype: Float32},
		{name: "decode_llama_1b_f16", inShape: []int64{1, 16384}, outShape: []int64{1, 8192}, dtype: Float16},
		{name: "prefill_llama_1b_f16", inShape: []int64{8, 16384}, outShape: []int64{8, 8192}, dtype: Float16},
		{name: "non_mult4_13_f16", inShape: []int64{5, 26}, outShape: []int64{5, 13}, dtype: Float16},
		{name: "non_mult4_3_f16", inShape: []int64{4, 6}, outShape: []int64{4, 3}, dtype: Float16},
		{name: "rank3_tail_f16", inShape: []int64{2, 3, 30}, outShape: []int64{2, 3, 15}, dtype: Float16},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var (
				packed    = requireTensorWithDType(t, dev, tc.dtype, tc.inShape...)
				fusedOut  = requireTensorWithDType(t, dev, tc.dtype, tc.outShape...)
				gateSlice = requireTensorWithDType(t, dev, tc.dtype, tc.outShape...)
				upSlice   = requireTensorWithDType(t, dev, tc.dtype, tc.outShape...)
				refOut    = requireTensorWithDType(t, dev, tc.dtype, tc.outShape...)
				inCount   = int64(packed.state.storage.count)
				inData    = attentionValues(inCount, 701, 2.0)
				lastAxis  = len(tc.inShape) - 1
				hidden    = int(tc.outShape[lastAxis])
			)
			requireError(t, packed.UploadFloat32As(inData), nil)

			var scope = requireScope(t, dev)
			requireError(t, scope.SwiGLUSplit(packed, fusedOut), nil)
			requireError(t, scope.SliceAxis(packed, gateSlice, lastAxis, 0, 1), nil)
			requireError(t, scope.SliceAxis(packed, upSlice, lastAxis, hidden, 1), nil)
			requireError(t, scope.SwiGLU(gateSlice, upSlice, refOut), nil)
			requireError(t, scope.Submit(ctx), nil)
			requireError(t, scope.Wait(ctx), nil)

			var (
				got  []float32
				want []float32
			)
			if tc.dtype == Float16 {
				got = downloadFloat16(t, fusedOut)
				want = downloadFloat16(t, refOut)
			} else {
				got = make([]float32, fusedOut.state.storage.count)
				want = make([]float32, refOut.state.storage.count)
				requireError(t, fusedOut.DownloadInto(got), nil)
				requireError(t, refOut.DownloadInto(want), nil)
			}
			var maxErr float64
			for i := range want {
				if math.IsNaN(float64(got[i])) {
					t.Fatalf("%s idx %d: unexpected NaN", tc.name, i)
				}
				var d = math.Abs(float64(got[i] - want[i]))
				if d > maxErr {
					maxErr = d
				}
			}
			if maxErr != 0 {
				t.Fatalf("%s: maxErr vs SliceAxis+SwiGLU = %g, want 0", tc.name, maxErr)
			}
		})
	}

	// Special values: NaN propagation and +/-Inf handling.
	t.Run("special_values_f32", func(t *testing.T) {
		var (
			nanVal = float32(math.NaN())
			posInf = float32(math.Inf(1))
			negInf = float32(math.Inf(-1))
			inData = []float32{
				// row 0: gate = [NaN, +Inf, -Inf, 0, 2], up = [1, 2, 1, 3, -1]
				nanVal, posInf, negInf, 0, 2,
				1, 2, 1, 3, -1,
			}
			packed = requireTensor(t, dev, 1, 10)
			out    = requireTensor(t, dev, 1, 5)
		)
		requireError(t, packed.Upload(inData), nil)
		var scope = requireScope(t, dev)
		requireError(t, scope.SwiGLUSplit(packed, out), nil)
		requireError(t, scope.Submit(ctx), nil)
		requireError(t, scope.Wait(ctx), nil)
		var got = make([]float32, 5)
		requireError(t, out.DownloadInto(got), nil)
		if !math.IsNaN(float64(got[0])) {
			t.Fatalf("NaN gate got %v, want NaN", got[0])
		}
		if !math.IsInf(float64(got[1]), 1) {
			t.Fatalf("+Inf gate got %v, want +Inf", got[1])
		}
		if !math.IsNaN(float64(got[2])) {
			t.Fatalf("-Inf gate got %v, want NaN", got[2])
		}
		if got[3] != 0 {
			t.Fatalf("0 gate got %v, want 0", got[3])
		}
		var want4 = cpuSiLU(2) * (-1)
		if math.Abs(float64(got[4]-want4)) > 1e-6 {
			t.Fatalf("finite gate got %v, want %v", got[4], want4)
		}
	})

	var after = native.ResourceSnapshot()
	if after.LiveBuffers != baseline.LiveBuffers || after.LiveScopes != baseline.LiveScopes {
		t.Fatalf("resource leak: before %+v after %+v", baseline, after)
	}
}

func Test_MetalQKVRoPEAppendKVParity(t *testing.T) {
	var (
		dev      = requireMetalDevice(t)
		native   = dev.state.backend.(metalBackend).runtime
		baseline = native.ResourceSnapshot()
		ctx      = context.Background()
	)

	type testcase struct {
		name       string
		qHeads     int64
		kvHeads    int64
		headWidth  int64
		prefillPos int64
		rows       int64
		tableStart int64
		tableLen   int64
		q3D        bool
	}
	var tests = []testcase{
		{name: "llama1b_decode_pos0", qHeads: 32, kvHeads: 8, headWidth: 64, prefillPos: 0, rows: 1, tableStart: 0, tableLen: 32},
		{name: "llama1b_decode_pos17", qHeads: 32, kvHeads: 8, headWidth: 64, prefillPos: 17, rows: 1, tableStart: 5, tableLen: 32},
		{name: "llama1b_prefill_rows16", qHeads: 32, kvHeads: 8, headWidth: 64, prefillPos: 0, rows: 16, tableStart: 0, tableLen: 32},
		{name: "llama1b_chunked_prefill", qHeads: 32, kvHeads: 8, headWidth: 64, prefillPos: 7, rows: 9, tableStart: 4, tableLen: 32, q3D: true},
		{name: "mha_1to1_head128", qHeads: 1, kvHeads: 1, headWidth: 128, prefillPos: 3, rows: 5, tableStart: 0, tableLen: 16},
		{name: "mqa_8to1_head10", qHeads: 8, kvHeads: 1, headWidth: 10, prefillPos: 2, rows: 4, tableStart: 1, tableLen: 16, q3D: true},
		{name: "gqa_4to2_head2", qHeads: 4, kvHeads: 2, headWidth: 2, prefillPos: 0, rows: 6, tableStart: 0, tableLen: 16},
		{name: "gqa_4to2_head6", qHeads: 4, kvHeads: 2, headWidth: 6, prefillPos: 4, rows: 3, tableStart: 2, tableLen: 16},
	}

	for _, kvDType := range []DType{Float32, Float16} {
		for _, tc := range tests {
			t.Run(fmt.Sprintf("%s/%s", kvDType, tc.name), func(t *testing.T) {
				var (
					capacity       = tc.prefillPos + tc.rows + 4
					qWidth         = tc.qHeads * tc.headWidth
					kvWidth        = tc.kvHeads * tc.headWidth
					totalWidth     = qWidth + 2*kvWidth
					halfHead       = tc.headWidth / 2
					cacheFused, e1 = NewKVCacheWithDType(dev, capacity, tc.kvHeads, tc.headWidth, kvDType)
					cacheRef, e2   = NewKVCacheWithDType(dev, capacity, tc.kvHeads, tc.headWidth, kvDType)
				)
				requireError(t, e1, nil)
				requireError(t, e2, nil)
				t.Cleanup(func() {
					requireError(t, cacheFused.Close(), nil)
					requireError(t, cacheRef.Close(), nil)
				})

				// Seed initial prefix when testing decode / chunked prefill (position > 0).
				if tc.prefillPos > 0 {
					var (
						kSeed = requireTensor(t, dev, tc.prefillPos, kvWidth)
						vSeed = requireTensor(t, dev, tc.prefillPos, kvWidth)
						s0    = requireScope(t, dev)
					)
					requireError(t, kSeed.Upload(attentionValues(tc.prefillPos*kvWidth, 801, 0.5)), nil)
					requireError(t, vSeed.Upload(attentionValues(tc.prefillPos*kvWidth, 802, 0.5)), nil)
					var uF, errF = s0.AppendKV(cacheFused, kSeed, vSeed, 0)
					requireError(t, errF, nil)
					var uR, errR = s0.AppendKV(cacheRef, kSeed, vSeed, 0)
					requireError(t, errR, nil)
					requireError(t, s0.Submit(ctx), nil)
					requireError(t, s0.Wait(ctx), nil)
					requireError(t, uF.Publish(), nil)
					requireError(t, uR.Publish(), nil)
				}

				var (
					packed  = requireTensor(t, dev, tc.rows, totalWidth)
					cosTab  = requireTensor(t, dev, tc.tableLen, halfHead)
					sinTab  = requireTensor(t, dev, tc.tableLen, halfHead)
					qShape  = []int64{tc.rows, qWidth}
					cosData = make([]float32, tc.tableLen*halfHead)
					sinData = make([]float32, tc.tableLen*halfHead)
				)
				if tc.q3D {
					qShape = []int64{tc.rows, tc.qHeads, tc.headWidth}
				}
				for i := range cosData {
					var angle = float64(i) * 0.031
					cosData[i] = float32(math.Cos(angle))
					sinData[i] = float32(math.Sin(angle))
				}
				requireError(t, packed.Upload(attentionValues(tc.rows*totalWidth, 803, 0.75)), nil)
				requireError(t, cosTab.Upload(cosData), nil)
				requireError(t, sinTab.Upload(sinData), nil)

				var (
					qFused    = requireTensor(t, dev, qShape...)
					qRaw      = requireTensor(t, dev, tc.rows, qWidth)
					kRaw      = requireTensor(t, dev, tc.rows, kvWidth)
					vRaw      = requireTensor(t, dev, tc.rows, kvWidth)
					qRef      = requireTensor(t, dev, tc.rows, qWidth)
					kRef      = requireTensor(t, dev, tc.rows, kvWidth)
					attnFused = requireTensor(t, dev, qShape...)
					attnRef   = requireTensor(t, dev, tc.rows, qWidth)
					scope     = requireScope(t, dev)
				)
				// Fused path: 1 dispatch + CausalAttention in same scope.
				var updFused, err1 = scope.QKVRoPEAppendKV(
					packed, cosTab, sinTab, qFused, cacheFused,
					tc.qHeads, tc.kvHeads, tc.headWidth, tc.prefillPos, tc.tableStart,
				)
				requireError(t, err1, nil)
				requireError(t, scope.CausalAttention(qFused, cacheFused, attnFused, tc.prefillPos), nil)

				// Baseline path: 3x SliceAxis + 2x RotatePairs + AppendKV + CausalAttention.
				requireError(t, scope.SliceAxis(packed, qRaw, 1, 0, 1), nil)
				requireError(t, scope.SliceAxis(packed, kRaw, 1, int(qWidth), 1), nil)
				requireError(t, scope.SliceAxis(packed, vRaw, 1, int(qWidth+kvWidth), 1), nil)
				requireError(t, scope.RotatePairs(qRaw, cosTab, sinTab, qRef, tc.headWidth, tc.prefillPos, tc.tableStart), nil)
				requireError(t, scope.RotatePairs(kRaw, cosTab, sinTab, kRef, tc.headWidth, tc.prefillPos, tc.tableStart), nil)
				var updRef, err2 = scope.AppendKV(cacheRef, kRef, vRaw, tc.prefillPos)
				requireError(t, err2, nil)
				requireError(t, scope.CausalAttention(qRef, cacheRef, attnRef, tc.prefillPos), nil)

				requireError(t, scope.Submit(ctx), nil)
				requireError(t, scope.Wait(ctx), nil)
				requireError(t, updFused.Publish(), nil)
				requireError(t, updRef.Publish(), nil)

				if cacheFused.Len() != tc.prefillPos+tc.rows {
					t.Fatalf("cacheFused.Len() = %d, want %d", cacheFused.Len(), tc.prefillPos+tc.rows)
				}

				var (
					gotQ     = make([]float32, tc.rows*qWidth)
					wantQ    = make([]float32, tc.rows*qWidth)
					gotAttn  = make([]float32, tc.rows*qWidth)
					wantAttn = make([]float32, tc.rows*qWidth)
				)
				requireError(t, qFused.DownloadInto(gotQ), nil)
				requireError(t, qRef.DownloadInto(wantQ), nil)
				requireError(t, attnFused.DownloadInto(gotAttn), nil)
				requireError(t, attnRef.DownloadInto(wantAttn), nil)

				var (
					maxQErr    float64
					maxAttnErr float64
				)
				for i := range wantQ {
					if math.IsNaN(float64(gotQ[i])) || math.IsNaN(float64(gotAttn[i])) {
						t.Fatalf("unexpected NaN at idx %d", i)
					}
					if d := math.Abs(float64(gotQ[i] - wantQ[i])); d > maxQErr {
						maxQErr = d
					}
					if d := math.Abs(float64(gotAttn[i] - wantAttn[i])); d > maxAttnErr {
						maxAttnErr = d
					}
				}
				if maxQErr > 1e-6 {
					t.Fatalf("Q maxErr = %g > 1e-6", maxQErr)
				}
				if maxAttnErr > 1e-6 {
					t.Fatalf("CausalAttention maxErr = %g > 1e-6", maxAttnErr)
				}

				// Direct raw KV slot comparison against baseline cache.slot.
				if kvDType == Float16 {
					var (
						gotKV  = downloadFloat16(t, cacheFused.state.slot)
						wantKV = downloadFloat16(t, cacheRef.state.slot)
					)
					for i := range wantKV {
						// Only compare populated rows [0..prefillPos+rows) in both K and V planes.
						var (
							plane = int(capacity * kvWidth)
							inRow = (i % plane) / int(kvWidth)
						)
						if int64(inRow) >= tc.prefillPos+tc.rows {
							continue
						}
						if math.IsNaN(float64(gotKV[i])) || gotKV[i] != wantKV[i] {
							t.Fatalf("FP16 KV cache mismatch at %d: got %v want %v", i, gotKV[i], wantKV[i])
						}
					}
				} else {
					var (
						gotKV  = make([]float32, cacheFused.state.slot.state.storage.count)
						wantKV = make([]float32, cacheRef.state.slot.state.storage.count)
					)
					requireError(t, cacheFused.state.slot.DownloadInto(gotKV), nil)
					requireError(t, cacheRef.state.slot.DownloadInto(wantKV), nil)
					for i := range wantKV {
						var (
							plane = int(capacity * kvWidth)
							inRow = (i % plane) / int(kvWidth)
						)
						if int64(inRow) >= tc.prefillPos+tc.rows {
							continue
						}
						if math.IsNaN(float64(gotKV[i])) || math.Abs(float64(gotKV[i]-wantKV[i])) > 1e-6 {
							t.Fatalf("FP32 KV cache mismatch at %d: got %v want %v", i, gotKV[i], wantKV[i])
						}
					}
				}
			})
		}
	}

	var after = native.ResourceSnapshot()
	if after.LiveBuffers != baseline.LiveBuffers || after.LiveScopes != baseline.LiveScopes {
		t.Fatalf("resource leak: before %+v after %+v", baseline, after)
	}
}
