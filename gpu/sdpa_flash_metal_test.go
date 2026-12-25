//go:build darwin && arm64 && cgo && metal && !purego

package gpu

import (
	"context"
	"math"
	"testing"
)

func Test_SDPAFlashSimdgroupMatrixParityMetal(t *testing.T) {
	type maskMode int
	const (
		maskNone maskMode = iota
		mask2D
		mask4DBroadcast11
		mask4DBroadcastB1
		mask4DFullBH
		maskCausal
		maskAllNegInfRows
	)

	type testcase struct {
		name     string
		batch    int64
		heads    int64
		seqQ     int64
		seqK     int64
		headDim  int64
		valueDim int64
		mask     maskMode
	}

	var cases = []testcase{
		{name: "Odd_Q9_K9_D64_Unmasked", batch: 1, heads: 2, seqQ: 9, seqK: 9, headDim: 64, valueDim: 64, mask: maskNone},
		{name: "Odd_Q17_K29_D64_Mask2D", batch: 2, heads: 2, seqQ: 17, seqK: 29, headDim: 64, valueDim: 64, mask: mask2D},
		{name: "Odd_Q50_K50_D64_Mask4D_1x1", batch: 2, heads: 3, seqQ: 50, seqK: 50, headDim: 64, valueDim: 64, mask: mask4DBroadcast11},
		{name: "CLIP_Q77_K77_D64_Causal", batch: 2, heads: 4, seqQ: 77, seqK: 77, headDim: 64, valueDim: 64, mask: maskCausal},
		{name: "ViT_Q197_K197_D64_Unmasked", batch: 1, heads: 2, seqQ: 197, seqK: 197, headDim: 64, valueDim: 64, mask: maskNone},
		{name: "ViT_Q197_K197_D64_Mask4D_BH", batch: 1, heads: 2, seqQ: 197, seqK: 197, headDim: 64, valueDim: 64, mask: mask4DFullBH},
		{name: "Long_Q513_K513_D64_Causal", batch: 1, heads: 2, seqQ: 513, seqK: 513, headDim: 64, valueDim: 64, mask: maskCausal},
		{name: "Whisper_Q1500_K1500_D64_Unmasked", batch: 1, heads: 1, seqQ: 1500, seqK: 1500, headDim: 64, valueDim: 64, mask: maskNone},
		{name: "D128_Q9_K41_Mask4D_B1", batch: 2, heads: 2, seqQ: 9, seqK: 41, headDim: 128, valueDim: 128, mask: mask4DBroadcastB1},
		{name: "D128_Q77_K197_Causal", batch: 1, heads: 2, seqQ: 77, seqK: 197, headDim: 128, valueDim: 128, mask: maskCausal},
		{name: "D128_Q513_K257_Unmasked", batch: 1, heads: 1, seqQ: 513, seqK: 257, headDim: 128, valueDim: 128, mask: maskNone},
		{name: "OddDim_D37_Dv45_Q35_K67_Mask2D", batch: 1, heads: 2, seqQ: 35, seqK: 67, headDim: 37, valueDim: 45, mask: mask2D},
		{name: "OddDim_D97_Dv101_Q33_K65_Causal", batch: 1, heads: 2, seqQ: 33, seqK: 65, headDim: 97, valueDim: 101, mask: maskCausal},
		{name: "AllNegInfRows_D64_Q35_K40", batch: 1, heads: 2, seqQ: 35, seqK: 40, headDim: 64, valueDim: 64, mask: maskAllNegInfRows},
		{name: "AllNegInfRows_D128_Q33_K35", batch: 1, heads: 2, seqQ: 33, seqK: 35, headDim: 128, valueDim: 128, mask: maskAllNegInfRows},
		{name: "Fallback_D160_Q16_K24_Mask4D_B1", batch: 1, heads: 2, seqQ: 16, seqK: 24, headDim: 160, valueDim: 160, mask: mask4DBroadcastB1},
		{name: "Fallback_SmallQ7_K33_D64_Causal", batch: 1, heads: 2, seqQ: 7, seqK: 33, headDim: 64, valueDim: 64, mask: maskCausal},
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

			var (
				maskShape []int64
				maskVals  []float32
				maskAt    func(b, h, q, k int64) (val float64)
			)
			switch tc.mask {
			case maskNone:
				maskAt = func(_, _, _, _ int64) (val float64) {
					return 0
				}
			case mask2D:
				maskShape = []int64{Sq, Sk}
				maskVals = make([]float32, Sq*Sk)
				for q := range Sq {
					for k := range Sk {
						if (q+k)%5 == 0 {
							maskVals[q*Sk+k] = -1.5
						}
					}
				}
				maskAt = func(_, _, q, k int64) (val float64) {
					return float64(maskVals[q*Sk+k])
				}
			case mask4DBroadcast11:
				maskShape = []int64{1, 1, Sq, Sk}
				maskVals = make([]float32, Sq*Sk)
				for q := range Sq {
					for k := range Sk {
						if k%7 == 0 {
							maskVals[q*Sk+k] = -2.25
						}
					}
				}
				maskAt = func(_, _, q, k int64) (val float64) {
					return float64(maskVals[q*Sk+k])
				}
			case mask4DBroadcastB1:
				maskShape = []int64{B, 1, Sq, Sk}
				maskVals = make([]float32, B*Sq*Sk)
				for b := range B {
					for q := range Sq {
						for k := range Sk {
							if (b+q+k)%6 == 0 {
								maskVals[(b*Sq+q)*Sk+k] = -1.75
							}
						}
					}
				}
				maskAt = func(b, _, q, k int64) (val float64) {
					return float64(maskVals[(b*Sq+q)*Sk+k])
				}
			case mask4DFullBH:
				maskShape = []int64{B, H, Sq, Sk}
				maskVals = make([]float32, B*H*Sq*Sk)
				for b := range B {
					for h := range H {
						for q := range Sq {
							for k := range Sk {
								if (b+h+q+k)%9 == 0 {
									maskVals[(((b*H+h)*Sq)+q)*Sk+k] = -2.5
								}
							}
						}
					}
				}
				maskAt = func(b, h, q, k int64) (val float64) {
					return float64(maskVals[(((b*H+h)*Sq)+q)*Sk+k])
				}
			case maskCausal:
				maskShape = []int64{B, 1, Sq, Sk}
				maskVals = make([]float32, B*Sq*Sk)
				for b := range B {
					for q := range Sq {
						for k := range Sk {
							if k > q {
								maskVals[(b*Sq+q)*Sk+k] = float32(math.Inf(-1))
							}
						}
					}
				}
				maskAt = func(b, _, q, k int64) (val float64) {
					return float64(maskVals[(b*Sq+q)*Sk+k])
				}
			case maskAllNegInfRows:
				maskShape = []int64{1, 1, Sq, Sk}
				maskVals = make([]float32, Sq*Sk)
				for q := range Sq {
					for k := range Sk {
						if q == 0 || q == 7 || q == 32 || q == Sq-1 {
							maskVals[q*Sk+k] = float32(math.Inf(-1))
						} else if k > q {
							maskVals[q*Sk+k] = float32(math.Inf(-1))
						}
					}
				}
				maskAt = func(_, _, q, k int64) (val float64) {
					return float64(maskVals[q*Sk+k])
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
							var s = dot*float64(scale) + maskAt(b, h, q, k)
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
			if len(maskShape) > 0 {
				mF32 = requireTensor(t, dev, maskShape...)
				requireError(t, mF32.Upload(maskVals), nil)
				mF16 = uploadFloat16(t, dev, maskShape, maskVals)
			}

			requireError(t, scope.ScaledDotProductAttention(qF32, kF32, vF32, mF32, outF32, scale), nil)
			requireError(t, scope.ScaledDotProductAttention(qF16, kF16, vF16, mF16, outF16, scale), nil)
			requireError(t, scope.Submit(ctx), nil)
			requireError(t, scope.Wait(ctx), nil)
			requireError(t, scope.Close(), nil)

			var gotF32 = make([]float32, len(want))
			requireError(t, outF32.DownloadInto(gotF32), nil)
			assertFloat16Close(t, "F32", gotF32, want, 1e-4)
			assertFloat16Close(t, "F16", downloadFloat16(t, outF16), want, 1e-2)

			for _, ten := range []*Tensor{qF32, kF32, vF32, outF32, qF16, kF16, vF16, outF16, mF32, mF16} {
				if ten != nil {
					requireError(t, ten.Close(), nil)
				}
			}
		})
	}

	t.Cleanup(func() {
		var after = native.ResourceSnapshot()
		if after.LiveBuffers != base.LiveBuffers ||
			after.LiveBufferBytes != base.LiveBufferBytes ||
			after.LiveScopes != base.LiveScopes {
			t.Fatalf("Metal resource leak after SDPA flash parity: before=%+v after=%+v", base, after)
		}
	})
}
