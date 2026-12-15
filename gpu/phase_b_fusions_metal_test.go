//go:build darwin && arm64 && cgo && metal && !purego

package gpu

import (
	"context"
	"math"
	"testing"
)

func TestMetalConv2DFusedActivationsAndLayerNormChannelFirst(t *testing.T) {
	dev := requireMetalDevice(t)
	ctx := context.Background()

	t.Run("conv2d_fused_relu_and_silu_f32_and_f16", func(t *testing.T) {
		type convCase struct {
			name    string
			inShape []int64
			wShape  []int64
			cfg     Conv2DConfig
		}
		cases := []convCase{
			{
				name:    "1x1_stride1_pad0",
				inShape: []int64{1, 16, 8, 8},
				wShape:  []int64{16, 16, 1, 1},
				cfg:     Conv2DConfig{Strides: [2]int64{1, 1}, Pads: [4]int64{0, 0, 0, 0}, Dilations: [2]int64{1, 1}, Groups: 1},
			},
			{
				name:    "3x3_implicit_gemm",
				inShape: []int64{1, 16, 8, 8},
				wShape:  []int64{16, 16, 3, 3},
				cfg:     Conv2DConfig{Strides: [2]int64{1, 1}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}, Groups: 1},
			},
			{
				name:    "depthwise_direct",
				inShape: []int64{1, 8, 6, 6},
				wShape:  []int64{8, 1, 3, 3},
				cfg:     Conv2DConfig{Strides: [2]int64{1, 1}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}, Groups: 8},
			},
		}

		for _, tc := range cases {
			outShape, err := Conv2DShape(tc.inShape, tc.wShape, tc.cfg)
			requireError(t, err, nil)

			inElems := int64(1)
			for _, d := range tc.inShape {
				inElems *= d
			}
			wElems := int64(1)
			for _, d := range tc.wShape {
				wElems *= d
			}
			outElems := int64(1)
			for _, d := range outShape {
				outElems *= d
			}

			inVals := make([]float32, inElems)
			for i := range inVals {
				inVals[i] = float32((i%13)-6) * 0.15
			}
			wVals := make([]float32, wElems)
			for i := range wVals {
				wVals[i] = float32((i%11)-5) * 0.08
			}
			bVals := make([]float32, tc.wShape[0])
			for i := range bVals {
				bVals[i] = float32((i%7)-3) * 0.1
			}

			for _, act := range []Conv2DActivation{Conv2DActivationReLU, Conv2DActivationSiLU} {
				// FP32 fused vs unfused
				inF32 := requireTensor(t, dev, tc.inShape...)
				wF32 := requireTensor(t, dev, tc.wShape...)
				bF32 := requireTensor(t, dev, tc.wShape[0])
				requireError(t, inF32.Upload(inVals), nil)
				requireError(t, wF32.Upload(wVals), nil)
				requireError(t, bF32.Upload(bVals), nil)

				convOut := requireTensor(t, dev, outShape...)
				unfusedOut := requireTensor(t, dev, outShape...)
				fusedOut := requireTensor(t, dev, outShape...)

				fusedCfg := tc.cfg
				fusedCfg.Activation = act

				scope := requireScope(t, dev)
				requireError(t, scope.Conv2D(inF32, wF32, bF32, convOut, tc.cfg), nil)
				if act == Conv2DActivationReLU {
					requireError(t, scope.ReLU(convOut, unfusedOut), nil)
				} else {
					requireError(t, scope.SiLU(convOut, unfusedOut), nil)
				}
				requireError(t, scope.Conv2D(inF32, wF32, bF32, fusedOut, fusedCfg), nil)
				requireError(t, scope.Submit(ctx), nil)
				requireError(t, scope.Wait(ctx), nil)

				want := make([]float32, outElems)
				got := make([]float32, outElems)
				requireError(t, unfusedOut.DownloadInto(want), nil)
				requireError(t, fusedOut.DownloadInto(got), nil)
				assertFloat16Close(t, tc.name+"/f32", got, want, 1e-5)

				// FP16 fused vs FP32 reference
				inF16 := uploadFloat16(t, dev, tc.inShape, inVals)
				wF16 := uploadFloat16(t, dev, tc.wShape, wVals)
				bF16 := uploadFloat16(t, dev, []int64{tc.wShape[0]}, bVals)
				fusedF16 := requireTensorWithDType(t, dev, Float16, outShape...)

				scope16 := requireScope(t, dev)
				requireError(t, scope16.Conv2D(inF16, wF16, bF16, fusedF16, fusedCfg), nil)
				requireError(t, scope16.Submit(ctx), nil)
				requireError(t, scope16.Wait(ctx), nil)

				assertFloat16Close(t, tc.name+"/f16", downloadFloat16(t, fusedF16), want, 2e-2)
			}
		}
	})

	t.Run("layernorm_channel_first_f32_and_f16", func(t *testing.T) {
		const (
			N   = 2
			C   = 12
			H   = 4
			W   = 5
			eps = float32(1e-6)
		)
		S := H * W
		inVals := make([]float32, N*C*S)
		for i := range inVals {
			inVals[i] = float32((i%19)-9) * 0.25
		}
		wVals := make([]float32, C)
		bVals := make([]float32, C)
		for c := range C {
			wVals[c] = 0.75 + float32(c)*0.04
			bVals[c] = -0.2 + float32(c)*0.03
		}

		// Exact CPU reference
		want := make([]float32, len(inVals))
		for n := range N {
			for s := range S {
				var sum float64
				for c := range C {
					sum += float64(inVals[(n*C+c)*S+s])
				}
				mean := sum / float64(C)
				var varSum float64
				for c := range C {
					d := float64(inVals[(n*C+c)*S+s]) - mean
					varSum += d * d
				}
				invStd := 1.0 / math.Sqrt(varSum/float64(C)+float64(eps))
				for c := range C {
					idx := (n*C+c)*S + s
					norm := (float64(inVals[idx]) - mean) * invStd
					want[idx] = float32(norm*float64(wVals[c]) + float64(bVals[c]))
				}
			}
		}

		inF32 := requireTensor(t, dev, N, C, H, W)
		wF32 := requireTensor(t, dev, C)
		bF32 := requireTensor(t, dev, C)
		requireError(t, inF32.Upload(inVals), nil)
		requireError(t, wF32.Upload(wVals), nil)
		requireError(t, bF32.Upload(bVals), nil)
		outF32 := requireTensor(t, dev, N, C, H, W)

		inF16 := uploadFloat16(t, dev, []int64{N, C, H, W}, inVals)
		wF16 := uploadFloat16(t, dev, []int64{C}, wVals)
		bF16 := uploadFloat16(t, dev, []int64{C}, bVals)
		outF16 := requireTensorWithDType(t, dev, Float16, N, C, H, W)

		scope := requireScope(t, dev)
		requireError(t, scope.LayerNormChannelFirst(inF32, wF32, bF32, outF32, eps), nil)
		requireError(t, scope.LayerNormChannelFirst(inF16, wF16, bF16, outF16, eps), nil)
		requireError(t, scope.Submit(ctx), nil)
		requireError(t, scope.Wait(ctx), nil)

		gotF32 := make([]float32, len(want))
		requireError(t, outF32.DownloadInto(gotF32), nil)
		assertFloat16Close(t, "LayerNormChFirst/f32", gotF32, want, 1e-5)
		assertFloat16Close(t, "LayerNormChFirst/f16", downloadFloat16(t, outF16), want, 1e-2)
	})

	t.Run("sdpa_unmasked_and_masked_f32_and_f16", func(t *testing.T) {
		for _, withMask := range []bool{false, true} {
			const (
				B  = 2
				H  = 4
				Sq = 12
				Sk = 16
				D  = 64
			)
			scale := float32(1.0 / math.Sqrt(float64(D)))
			qVals := make([]float32, B*H*Sq*D)
			kVals := make([]float32, B*H*Sk*D)
			vVals := make([]float32, B*H*Sk*D)
			for i := range qVals {
				qVals[i] = float32((i%13)-6) * 0.12
			}
			for i := range kVals {
				kVals[i] = float32((i%11)-5) * 0.12
			}
			for i := range vVals {
				vVals[i] = float32((i%9)-4) * 0.15
			}
			maskVals := make([]float32, B*1*1*Sk)
			for b := range B {
				for k := range Sk {
					if k >= Sk-3 {
						maskVals[b*Sk+k] = -10000.0
					}
				}
			}

			// Exact CPU reference
			want := make([]float32, B*H*Sq*D)
			for b := range B {
				for h := range H {
					bh := b*H + h
					for q := range Sq {
						scores := make([]float64, Sk)
						maxS := math.Inf(-1)
						for k := range Sk {
							var dot float64
							for d := range D {
								dot += float64(qVals[((bh*Sq+q)*D)+d]) * float64(kVals[((bh*Sk+k)*D)+d])
							}
							s := dot * float64(scale)
							if withMask {
								s += float64(maskVals[b*Sk+k])
							}
							scores[k] = s
							if s > maxS {
								maxS = s
							}
						}
						var sumExp float64
						for k := range Sk {
							scores[k] = math.Exp(scores[k] - maxS)
							sumExp += scores[k]
						}
						for d := range D {
							var acc float64
							for k := range Sk {
								acc += (scores[k] / sumExp) * float64(vVals[((bh*Sk+k)*D)+d])
							}
							want[((bh*Sq+q)*D)+d] = float32(acc)
						}
					}
				}
			}

			qF32 := requireTensor(t, dev, B, H, Sq, D)
			kF32 := requireTensor(t, dev, B, H, Sk, D)
			vF32 := requireTensor(t, dev, B, H, Sk, D)
			requireError(t, qF32.Upload(qVals), nil)
			requireError(t, kF32.Upload(kVals), nil)
			requireError(t, vF32.Upload(vVals), nil)
			outF32 := requireTensor(t, dev, B, H, Sq, D)

			var mF32, mF16 *Tensor
			if withMask {
				mF32 = requireTensor(t, dev, B, 1, 1, Sk)
				requireError(t, mF32.Upload(maskVals), nil)
				mF16 = uploadFloat16(t, dev, []int64{B, 1, 1, Sk}, maskVals)
			}

			qF16 := uploadFloat16(t, dev, []int64{B, H, Sq, D}, qVals)
			kF16 := uploadFloat16(t, dev, []int64{B, H, Sk, D}, kVals)
			vF16 := uploadFloat16(t, dev, []int64{B, H, Sk, D}, vVals)
			outF16 := requireTensorWithDType(t, dev, Float16, B, H, Sq, D)

			scope := requireScope(t, dev)
			requireError(t, scope.ScaledDotProductAttention(qF32, kF32, vF32, mF32, outF32, scale), nil)
			requireError(t, scope.ScaledDotProductAttention(qF16, kF16, vF16, mF16, outF16, scale), nil)
			requireError(t, scope.Submit(ctx), nil)
			requireError(t, scope.Wait(ctx), nil)

			gotF32 := make([]float32, len(want))
			requireError(t, outF32.DownloadInto(gotF32), nil)
			assertFloat16Close(t, "SDPA/f32", gotF32, want, 1e-5)
			assertFloat16Close(t, "SDPA/f16", downloadFloat16(t, outF16), want, 5e-3)
		}
	})
}
