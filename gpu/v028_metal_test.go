//go:build darwin && arm64 && cgo && metal && !purego

package gpu

import (
	"context"
	"fmt"
	"math"
	"testing"
)

func Test_BatchedMatMulGEMVParityMetal(t *testing.T) {
	type testcase struct {
		name   string
		batch  int64
		heads  int64
		m      int64
		k      int64
		n      int64
		rightT bool
	}
	var cases = []testcase{
		{name: "NN_M1_K64_N512", batch: 1, heads: 6, m: 1, k: 64, n: 512, rightT: false},
		{name: "NT_M1_K64_N512", batch: 1, heads: 6, m: 1, k: 64, n: 512, rightT: true},
		{name: "NN_M1_OddK37_OddN19", batch: 2, heads: 3, m: 1, k: 37, n: 19, rightT: false},
		{name: "NT_M1_OddK37_OddN19", batch: 2, heads: 3, m: 1, k: 37, n: 19, rightT: true},
		{name: "NN_M2_K1_N1", batch: 1, heads: 2, m: 2, k: 1, n: 1, rightT: false},
		{name: "NT_M3_K65_N63", batch: 1, heads: 4, m: 3, k: 65, n: 63, rightT: true},
		{name: "NN_M3_K128_N67", batch: 1, heads: 4, m: 3, k: 128, n: 67, rightT: false},
		{name: "NT_M5_K64_N128", batch: 1, heads: 2, m: 5, k: 64, n: 128, rightT: true},
		{name: "NT_M7_OddK33_OddN17", batch: 1, heads: 2, m: 7, k: 33, n: 17, rightT: true},
	}

	var (
		dev    = requireMetalDevice(t)
		native = dev.state.backend.(metalBackend).runtime
		base   = native.ResourceSnapshot()
		ctx    = context.Background()
	)

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var (
				bh         = tc.batch * tc.heads
				leftShape  = []int64{tc.batch, tc.heads, tc.m, tc.k}
				rightShape = []int64{tc.batch, tc.heads, tc.k, tc.n}
				dstShape   = []int64{tc.batch, tc.heads, tc.m, tc.n}
			)
			if tc.rightT {
				rightShape = []int64{tc.batch, tc.heads, tc.n, tc.k}
			}

			var (
				leftVals  = make([]float32, bh*tc.m*tc.k)
				rightVals = make([]float32, bh*tc.k*tc.n)
				want      = make([]float32, bh*tc.m*tc.n)
			)
			for i := range leftVals {
				leftVals[i] = float32((i%19)-9) * 0.05
			}
			for i := range rightVals {
				rightVals[i] = float32((i%17)-8) * 0.05
			}
			for b := range bh {
				for mi := range tc.m {
					for ni := range tc.n {
						var acc float64
						for ki := range tc.k {
							var a = float64(leftVals[(b*tc.m+mi)*tc.k+ki])
							var r float64
							if tc.rightT {
								r = float64(rightVals[(b*tc.n+ni)*tc.k+ki])
							} else {
								r = float64(rightVals[(b*tc.k+ki)*tc.n+ni])
							}
							acc += a * r
						}
						want[(b*tc.m+mi)*tc.n+ni] = float32(acc)
					}
				}
			}

			var (
				lF32   = requireTensor(t, dev, leftShape...)
				rF32   = requireTensor(t, dev, rightShape...)
				outF32 = requireTensor(t, dev, dstShape...)
				lF16   = uploadFloat16(t, dev, leftShape, leftVals)
				rF16   = uploadFloat16(t, dev, rightShape, rightVals)
				outF16 = requireTensorWithDType(t, dev, Float16, dstShape...)
				scope  = requireScope(t, dev)
			)
			requireError(t, lF32.Upload(leftVals), nil)
			requireError(t, rF32.Upload(rightVals), nil)

			if tc.rightT {
				requireError(t, scope.BatchedMatMulRightTranspose(lF32, rF32, outF32), nil)
				requireError(t, scope.BatchedMatMulRightTranspose(lF16, rF16, outF16), nil)
			} else {
				requireError(t, scope.BatchedMatMul(lF32, rF32, outF32), nil)
				requireError(t, scope.BatchedMatMul(lF16, rF16, outF16), nil)
			}
			requireError(t, scope.Submit(ctx), nil)
			requireError(t, scope.Wait(ctx), nil)

			var gotF32 = make([]float32, len(want))
			requireError(t, outF32.DownloadInto(gotF32), nil)
			assertFloat16Close(t, tc.name+"/f32", gotF32, want, 1e-4)
			assertFloat16Close(t, tc.name+"/f16", downloadFloat16(t, outF16), want, 1e-2)
		})
	}

	t.Cleanup(func() {
		var after = native.ResourceSnapshot()
		if after.LiveBuffers != base.LiveBuffers ||
			after.LiveBufferBytes != base.LiveBufferBytes ||
			after.LiveScopes != base.LiveScopes {
			t.Fatalf("resource leak: before=%+v after=%+v", base, after)
		}
	})
}

func Test_SDPATiledAndDecodeParityMetal(t *testing.T) {
	type testcase struct {
		name     string
		batch    int64
		heads    int64
		seqQ     int64
		seqK     int64
		headDim  int64
		valueDim int64
		withMask bool
		causal   bool
	}
	var cases = []testcase{
		{name: "Decode_Q1_K64_D64", batch: 1, heads: 4, seqQ: 1, seqK: 64, headDim: 64, valueDim: 64, withMask: false},
		{name: "Decode_Q1_K257_D64_Masked", batch: 1, heads: 4, seqQ: 1, seqK: 257, headDim: 64, valueDim: 64, withMask: true},
		{name: "Decode_Q3_K129_D96_Dv64", batch: 1, heads: 2, seqQ: 3, seqK: 129, headDim: 96, valueDim: 64, withMask: true},
		{name: "Prefill_D64_Q4_K17", batch: 1, heads: 3, seqQ: 4, seqK: 17, headDim: 64, valueDim: 64, withMask: false},
		{name: "Prefill_D64_OddD37_Dv45_Q13_K35", batch: 2, heads: 2, seqQ: 13, seqK: 35, headDim: 37, valueDim: 45, withMask: true},
		{name: "Prefill_D64_ViT_Q197_K197_Causal", batch: 1, heads: 2, seqQ: 197, seqK: 197, headDim: 64, valueDim: 64, withMask: true, causal: true},
		{name: "Prefill_D128_Q9_K41_Masked", batch: 1, heads: 2, seqQ: 9, seqK: 41, headDim: 128, valueDim: 128, withMask: true, causal: true},
		{name: "Prefill_D128_OddD97_Dv101_Q5_K19", batch: 1, heads: 2, seqQ: 5, seqK: 19, headDim: 97, valueDim: 101, withMask: false},
	}

	var (
		dev    = requireMetalDevice(t)
		native = dev.state.backend.(metalBackend).runtime
		base   = native.ResourceSnapshot()
		ctx    = context.Background()
	)

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var (
				B     = tc.batch
				H     = tc.heads
				Sq    = tc.seqQ
				Sk    = tc.seqK
				D     = tc.headDim
				Dv    = tc.valueDim
				scale = float32(1.0 / math.Sqrt(float64(D)))
				qVals = make([]float32, B*H*Sq*D)
				kVals = make([]float32, B*H*Sk*D)
				vVals = make([]float32, B*H*Sk*Dv)
				want  = make([]float32, B*H*Sq*Dv)
			)
			for i := range qVals {
				qVals[i] = float32((i%19)-9) * 0.05
			}
			for i := range kVals {
				kVals[i] = float32((i%17)-8) * 0.05
			}
			for i := range vVals {
				vVals[i] = float32((i%13)-6) * 0.05
			}

			var maskVals []float32
			if tc.withMask {
				maskVals = make([]float32, B*Sq*Sk)
				for b := range B {
					for q := range Sq {
						for k := range Sk {
							var idx = (b*Sq+q)*Sk + k
							if tc.causal && k > q {
								maskVals[idx] = float32(math.Inf(-1))
							} else if !tc.causal && (k%7 == 0) {
								maskVals[idx] = -2.0
							}
						}
					}
				}
			}

			for b := range B {
				for h := range H {
					var bh = b*H + h
					for q := range Sq {
						var (
							scores = make([]float64, Sk)
							maxS   = math.Inf(-1)
						)
						for k := range Sk {
							var dot float64
							for d := range D {
								dot += float64(qVals[(bh*Sq+q)*D+d]) * float64(kVals[(bh*Sk+k)*D+d])
							}
							var s = dot * float64(scale)
							if tc.withMask {
								s += float64(maskVals[(b*Sq+q)*Sk+k])
							}
							scores[k] = s
							if s > maxS {
								maxS = s
							}
						}
						var sumExp float64
						for k := range Sk {
							if math.IsInf(scores[k], -1) && math.IsInf(maxS, -1) {
								scores[k] = 0
							} else {
								scores[k] = math.Exp(scores[k] - maxS)
							}
							sumExp += scores[k]
						}
						for d := range Dv {
							var acc float64
							if sumExp > 0 {
								for k := range Sk {
									acc += (scores[k] / sumExp) * float64(vVals[(bh*Sk+k)*Dv+d])
								}
							}
							want[(bh*Sq+q)*Dv+d] = float32(acc)
						}
					}
				}
			}

			var (
				qF32   = requireTensor(t, dev, B, H, Sq, D)
				kF32   = requireTensor(t, dev, B, H, Sk, D)
				vF32   = requireTensor(t, dev, B, H, Sk, Dv)
				outF32 = requireTensor(t, dev, B, H, Sq, Dv)
				qF16   = uploadFloat16(t, dev, []int64{B, H, Sq, D}, qVals)
				kF16   = uploadFloat16(t, dev, []int64{B, H, Sk, D}, kVals)
				vF16   = uploadFloat16(t, dev, []int64{B, H, Sk, Dv}, vVals)
				outF16 = requireTensorWithDType(t, dev, Float16, B, H, Sq, Dv)
				mF32   *Tensor
				mF16   *Tensor
				scope  = requireScope(t, dev)
			)
			requireError(t, qF32.Upload(qVals), nil)
			requireError(t, kF32.Upload(kVals), nil)
			requireError(t, vF32.Upload(vVals), nil)
			if tc.withMask {
				mF32 = requireTensor(t, dev, B, 1, Sq, Sk)
				requireError(t, mF32.Upload(maskVals), nil)
				mF16 = uploadFloat16(t, dev, []int64{B, 1, Sq, Sk}, maskVals)
			}

			requireError(t, scope.ScaledDotProductAttention(qF32, kF32, vF32, mF32, outF32, scale), nil)
			requireError(t, scope.ScaledDotProductAttention(qF16, kF16, vF16, mF16, outF16, scale), nil)
			requireError(t, scope.Submit(ctx), nil)
			requireError(t, scope.Wait(ctx), nil)

			var gotF32 = make([]float32, len(want))
			requireError(t, outF32.DownloadInto(gotF32), nil)
			assertFloat16Close(t, fmt.Sprintf("%s/f32", tc.name), gotF32, want, 1e-4)
			assertFloat16Close(t, fmt.Sprintf("%s/f16", tc.name), downloadFloat16(t, outF16), want, 5e-3)
		})
	}

	t.Cleanup(func() {
		var after = native.ResourceSnapshot()
		if after.LiveBuffers != base.LiveBuffers ||
			after.LiveBufferBytes != base.LiveBufferBytes ||
			after.LiveScopes != base.LiveScopes {
			t.Fatalf("resource leak: before=%+v after=%+v", base, after)
		}
	})
}
