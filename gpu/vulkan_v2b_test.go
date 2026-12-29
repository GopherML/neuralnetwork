//go:build cgo && vulkan && !purego && (linux || darwin)

package gpu

import (
	"context"
	"errors"
	"fmt"
	"math"
	"testing"

	"github.com/GopherML/neuralnetwork/internal/vulkan"
)

func cpuConv2D(
	input, weights, bias []float32,
	batch, inC, inH, inW, outC, outH, outW, kH, kW, sH, sW, padTop, padLeft, dilH, dilW, groups int,
	act Conv2DActivation,
) []float32 {
	out := make([]float32, batch*outC*outH*outW)
	outPerGroup := outC / groups
	inPerGroup := inC / groups
	for n := 0; n < batch; n++ {
		for oc := 0; oc < outC; oc++ {
			g := oc / outPerGroup
			icStart := g * inPerGroup
			for oh := 0; oh < outH; oh++ {
				for ow := 0; ow < outW; ow++ {
					var acc float64
					for ic := 0; ic < inPerGroup; ic++ {
						for kh := 0; kh < kH; kh++ {
							ih := oh*sH - padTop + kh*dilH
							if ih < 0 || ih >= inH {
								continue
							}
							for kw := 0; kw < kW; kw++ {
								iw := ow*sW - padLeft + kw*dilW
								if iw < 0 || iw >= inW {
									continue
								}
								inIdx := ((n*inC+icStart+ic)*inH+ih)*inW + iw
								wIdx := ((oc*inPerGroup+ic)*kH+kh)*kW + kw
								acc += float64(input[inIdx]) * float64(weights[wIdx])
							}
						}
					}
					if bias != nil {
						acc += float64(bias[oc])
					}
					switch act {
					case Conv2DActivationReLU:
						if acc < 0 {
							acc = 0
						}
					case Conv2DActivationSiLU:
						acc = acc / (1.0 + math.Exp(-acc))
					}
					out[((n*outC+oc)*outH+oh)*outW+ow] = float32(acc)
				}
			}
		}
	}
	return out
}

func cpuConvTranspose2D(
	input, weights, bias []float32,
	batch, inC, inH, inW, outC, outH, outW, kH, kW, sH, sW, padTop, padLeft, dilH, dilW, groups int,
) []float32 {
	out := make([]float32, batch*outC*outH*outW)
	outPerGroup := outC / groups
	inPerGroup := inC / groups
	for n := 0; n < batch; n++ {
		for oc := 0; oc < outC; oc++ {
			g := oc / outPerGroup
			ocInG := oc - g*outPerGroup
			cInStart := g * inPerGroup
			for oh := 0; oh < outH; oh++ {
				for ow := 0; ow < outW; ow++ {
					var acc float64
					if bias != nil {
						acc = float64(bias[oc])
					}
					for kh := 0; kh < kH; kh++ {
						ihNum := oh + padTop - kh*dilH
						if ihNum < 0 || ihNum%sH != 0 {
							continue
						}
						ih := ihNum / sH
						if ih >= inH {
							continue
						}
						for kw := 0; kw < kW; kw++ {
							iwNum := ow + padLeft - kw*dilW
							if iwNum < 0 || iwNum%sW != 0 {
								continue
							}
							iw := iwNum / sW
							if iw >= inW {
								continue
							}
							for ci := 0; ci < inPerGroup; ci++ {
								inIdx := ((n*inC+cInStart+ci)*inH+ih)*inW + iw
								wIdx := (((cInStart+ci)*outPerGroup+ocInG)*kH+kh)*kW + kw
								acc += float64(input[inIdx]) * float64(weights[wIdx])
							}
						}
					}
					out[((n*outC+oc)*outH+oh)*outW+ow] = float32(acc)
				}
			}
		}
	}
	return out
}

func cpuPool2D(
	input []float32,
	channelsTotal, inH, inW, outH, outW, kH, kW, sH, sW, padTop, padLeft, dilH, dilW int,
	average, countIncludePad bool,
) []float32 {
	out := make([]float32, channelsTotal*outH*outW)
	for nc := 0; nc < channelsTotal; nc++ {
		for oh := 0; oh < outH; oh++ {
			for ow := 0; ow < outW; ow++ {
				if average {
					var sum float64
					valid := 0
					for kh := 0; kh < kH; kh++ {
						ih := oh*sH - padTop + kh*dilH
						if ih < 0 || ih >= inH {
							continue
						}
						for kw := 0; kw < kW; kw++ {
							iw := ow*sW - padLeft + kw*dilW
							if iw < 0 || iw >= inW {
								continue
							}
							sum += float64(input[(nc*inH+ih)*inW+iw])
							valid++
						}
					}
					div := float64(valid)
					if countIncludePad {
						div = float64(kH * kW)
					}
					out[(nc*outH+oh)*outW+ow] = float32(sum / div)
				} else {
					best := float32(math.Inf(-1))
					for kh := 0; kh < kH; kh++ {
						ih := oh*sH - padTop + kh*dilH
						if ih < 0 || ih >= inH {
							continue
						}
						for kw := 0; kw < kW; kw++ {
							iw := ow*sW - padLeft + kw*dilW
							if iw < 0 || iw >= inW {
								continue
							}
							s := input[(nc*inH+ih)*inW+iw]
							if s > best || math.IsNaN(float64(s)) {
								best = s
							}
						}
					}
					out[(nc*outH+oh)*outW+ow] = best
				}
			}
		}
	}
	return out
}

func cpuBatchNorm(input, scale, bias, mean, variance []float32, batch, channels, spatial int, eps float32) []float32 {
	out := make([]float32, batch*channels*spatial)
	for n := 0; n < batch; n++ {
		for c := 0; c < channels; c++ {
			denom := math.Sqrt(float64(variance[c]) + float64(eps))
			for s := 0; s < spatial; s++ {
				idx := (n*channels+c)*spatial + s
				out[idx] = float32(float64(scale[c])*(float64(input[idx])-float64(mean[c]))/denom + float64(bias[c]))
			}
		}
	}
	return out
}

func cpuResizeCoord(outCoord, inDim, outDim int, alignCorners bool) float64 {
	if alignCorners {
		if outDim <= 1 {
			return 0
		}
		return float64(outCoord) * float64(inDim-1) / float64(outDim-1)
	}
	return (float64(outCoord)+0.5)*(float64(inDim)/float64(outDim)) - 0.5
}

func cpuResizeNearest2D(input []float32, outer, inH, inW, outH, outW int) []float32 {
	out := make([]float32, outer*outH*outW)
	for oc := 0; oc < outer; oc++ {
		for oy := 0; oy < outH; oy++ {
			iy := (oy * inH) / outH
			if iy >= inH {
				iy = inH - 1
			}
			for ox := 0; ox < outW; ox++ {
				ix := (ox * inW) / outW
				if ix >= inW {
					ix = inW - 1
				}
				out[(oc*outH+oy)*outW+ox] = input[(oc*inH+iy)*inW+ix]
			}
		}
	}
	return out
}

func cpuResizeBilinear2D(input []float32, outer, inH, inW, outH, outW int, alignCorners bool) []float32 {
	out := make([]float32, outer*outH*outW)
	for oc := 0; oc < outer; oc++ {
		for oy := 0; oy < outH; oy++ {
			inY := math.Max(0, math.Min(float64(inH-1), cpuResizeCoord(oy, inH, outH, alignCorners)))
			y0 := int(math.Floor(inY))
			y1 := y0 + 1
			if y1 >= inH {
				y1 = inH - 1
			}
			wy := inY - float64(y0)
			for ox := 0; ox < outW; ox++ {
				inX := math.Max(0, math.Min(float64(inW-1), cpuResizeCoord(ox, inW, outW, alignCorners)))
				x0 := int(math.Floor(inX))
				x1 := x0 + 1
				if x1 >= inW {
					x1 = inW - 1
				}
				wx := inX - float64(x0)
				v00 := float64(input[(oc*inH+y0)*inW+x0])
				v01 := float64(input[(oc*inH+y0)*inW+x1])
				v10 := float64(input[(oc*inH+y1)*inW+x0])
				v11 := float64(input[(oc*inH+y1)*inW+x1])
				v := (1-wy)*(1-wx)*v00 + (1-wy)*wx*v01 + wy*(1-wx)*v10 + wy*wx*v11
				out[(oc*outH+oy)*outW+ox] = float32(v)
			}
		}
	}
	return out
}

func cpuBicubicWeight(t, a float64) float64 {
	if t <= 1.0 {
		return ((a+2.0)*t-(a+3.0))*t*t + 1.0
	}
	if t < 2.0 {
		return ((a*t-5.0*a)*t+8.0*a)*t - 4.0*a
	}
	return 0.0
}

func cpuResizeBicubic2D(input []float32, outer, inH, inW, outH, outW int, alignCorners bool, coeffA float32, excludeOutside bool) []float32 {
	out := make([]float32, outer*outH*outW)
	a := float64(coeffA)
	for oc := 0; oc < outer; oc++ {
		for oy := 0; oy < outH; oy++ {
			inY := cpuResizeCoord(oy, inH, outH, alignCorners)
			baseY := int(math.Floor(inY))
			sy := inY - float64(baseY)
			var wy [4]float64
			var iy [4]int
			var wSumY float64
			for k := 0; k < 4; k++ {
				off := k - 1
				idx := baseY + off
				w := cpuBicubicWeight(math.Abs(float64(off)-sy), a)
				if excludeOutside && (idx < 0 || idx >= inH) {
					w = 0
				}
				wy[k] = w
				wSumY += w
				if idx < 0 {
					idx = 0
				} else if idx >= inH {
					idx = inH - 1
				}
				iy[k] = idx
			}
			if excludeOutside && wSumY != 0 {
				for k := 0; k < 4; k++ {
					wy[k] /= wSumY
				}
			}

			for ox := 0; ox < outW; ox++ {
				inX := cpuResizeCoord(ox, inW, outW, alignCorners)
				baseX := int(math.Floor(inX))
				sx := inX - float64(baseX)
				var wx [4]float64
				var ix [4]int
				var wSumX float64
				for k := 0; k < 4; k++ {
					off := k - 1
					idx := baseX + off
					w := cpuBicubicWeight(math.Abs(float64(off)-sx), a)
					if excludeOutside && (idx < 0 || idx >= inW) {
						w = 0
					}
					wx[k] = w
					wSumX += w
					if idx < 0 {
						idx = 0
					} else if idx >= inW {
						idx = inW - 1
					}
					ix[k] = idx
				}
				if excludeOutside && wSumX != 0 {
					for k := 0; k < 4; k++ {
						wx[k] /= wSumX
					}
				}
				var acc float64
				for ky := 0; ky < 4; ky++ {
					var rowSum float64
					for kx := 0; kx < 4; kx++ {
						rowSum += wx[kx] * float64(input[(oc*inH+iy[ky])*inW+ix[kx]])
					}
					acc += wy[ky] * rowSum
				}
				out[(oc*outH+oy)*outW+ox] = float32(acc)
			}
		}
	}
	return out
}

func cpuPad(input []float32, inShape, pads []int64, mode PadMode, constVal float32) ([]float32, []int64) {
	rank := len(inShape)
	outShape := make([]int64, rank)
	outCount := 1
	for d := 0; d < rank; d++ {
		outShape[d] = inShape[d] + pads[d] + pads[rank+d]
		outCount *= int(outShape[d])
	}
	inStrides := make([]int, rank)
	outStrides := make([]int, rank)
	inStrides[rank-1] = 1
	outStrides[rank-1] = 1
	for d := rank - 2; d >= 0; d-- {
		inStrides[d] = inStrides[d+1] * int(inShape[d+1])
		outStrides[d] = outStrides[d+1] * int(outShape[d+1])
	}
	out := make([]float32, outCount)
	for idx := 0; idx < outCount; idx++ {
		rem := idx
		srcIdx := 0
		useConst := false
		for d := 0; d < rank; d++ {
			coord := rem / outStrides[d]
			rem %= outStrides[d]
			c := coord - int(pads[d])
			dim := int(inShape[d])
			if c >= 0 && c < dim {
				srcIdx += c * inStrides[d]
				continue
			}
			switch mode {
			case PadModeConstant:
				useConst = true
			case PadModeEdge:
				if c < 0 {
					c = 0
				} else {
					c = dim - 1
				}
				srcIdx += c * inStrides[d]
			case PadModeReflect:
				if dim <= 1 {
					c = 0
				} else {
					period := 2 * (dim - 1)
					m := c % period
					if m < 0 {
						m += period
					}
					if m >= dim {
						m = period - m
					}
					c = m
				}
				srcIdx += c * inStrides[d]
			}
			if useConst {
				break
			}
		}
		if useConst {
			out[idx] = constVal
		} else {
			out[idx] = input[srcIdx]
		}
	}
	return out, outShape
}

func makePattern(n int, scale float32, seed int) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = float32(((i*7+seed*13)%31)-15) * scale
	}
	return out
}

func TestVulkanV2BConv2DParity(t *testing.T) {
	d, rt := requireVulkanDevice(t)
	has16 := rt.DeviceInfo().Has16BitStorage

	cases := []struct {
		name                       string
		inDT, wDT, bDT, dstDT      DType
		batch, inC, inH, inW, outC int64
		kH, kW                     int64
		cfg                        Conv2DConfig
		hasBias                    bool
		tol                        float64
	}{
		{
			name: "f32_std_3x3_nobias",
			inDT: Float32, wDT: Float32, dstDT: Float32,
			batch: 2, inC: 6, inH: 11, inW: 13, outC: 8, kH: 3, kW: 3,
			cfg:     Conv2DConfig{Strides: [2]int64{1, 1}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}, Groups: 1},
			hasBias: false, tol: 1e-4,
		},
		{
			name: "f32_1x1_odd_bias_silu",
			inDT: Float32, wDT: Float32, bDT: Float32, dstDT: Float32,
			batch: 2, inC: 11, inH: 9, inW: 11, outC: 37, kH: 1, kW: 1,
			cfg:     Conv2DConfig{Strides: [2]int64{1, 1}, Pads: [4]int64{0, 0, 0, 0}, Dilations: [2]int64{1, 1}, Groups: 1, Activation: Conv2DActivationSiLU},
			hasBias: true, tol: 1e-4,
		},
		{
			name: "f32_strided_dilated_asympad_relu",
			inDT: Float32, wDT: Float32, bDT: Float32, dstDT: Float32,
			batch: 2, inC: 5, inH: 15, inW: 17, outC: 9, kH: 3, kW: 3,
			cfg:     Conv2DConfig{Strides: [2]int64{2, 3}, Pads: [4]int64{1, 2, 2, 1}, Dilations: [2]int64{2, 2}, Groups: 1, Activation: Conv2DActivationReLU},
			hasBias: true, tol: 1e-4,
		},
		{
			name: "f32_grouped_4",
			inDT: Float32, wDT: Float32, bDT: Float32, dstDT: Float32,
			batch: 2, inC: 16, inH: 8, inW: 10, outC: 24, kH: 3, kW: 3,
			cfg:     Conv2DConfig{Strides: [2]int64{1, 1}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}, Groups: 4},
			hasBias: true, tol: 1e-4,
		},
		{
			name: "f32_depthwise_3x3",
			inDT: Float32, wDT: Float32, bDT: Float32, dstDT: Float32,
			batch: 2, inC: 12, inH: 11, inW: 13, outC: 12, kH: 3, kW: 3,
			cfg:     Conv2DConfig{Strides: [2]int64{2, 1}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}, Groups: 12, Activation: Conv2DActivationReLU},
			hasBias: true, tol: 1e-4,
		},
		{
			name: "f32_direct_small_oc",
			inDT: Float32, wDT: Float32, bDT: Float32, dstDT: Float32,
			batch: 1, inC: 4, inH: 7, inW: 9, outC: 3, kH: 5, kW: 3,
			cfg:     Conv2DConfig{Strides: [2]int64{1, 2}, Pads: [4]int64{2, 1, 2, 1}, Dilations: [2]int64{1, 1}, Groups: 1, Activation: Conv2DActivationSiLU},
			hasBias: true, tol: 1e-4,
		},
		{
			name: "f32_mixed_w_f16_b_bf16",
			inDT: Float32, wDT: Float16, bDT: BFloat16, dstDT: Float32,
			batch: 2, inC: 8, inH: 9, inW: 11, outC: 12, kH: 3, kW: 3,
			cfg:     Conv2DConfig{Strides: [2]int64{1, 1}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}, Groups: 2},
			hasBias: true, tol: 1e-4,
		},
		{
			name: "f32_mixed_direct_w_bf16_b_f16",
			inDT: Float32, wDT: BFloat16, bDT: Float16, dstDT: Float32,
			batch: 1, inC: 6, inH: 8, inW: 8, outC: 6, kH: 3, kW: 3,
			cfg:     Conv2DConfig{Strides: [2]int64{1, 1}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}, Groups: 6},
			hasBias: true, tol: 1e-4,
		},
		{
			name: "f16_std_3x3_f16bias",
			inDT: Float16, wDT: Float16, bDT: Float16, dstDT: Float16,
			batch: 2, inC: 8, inH: 10, inW: 12, outC: 10, kH: 3, kW: 3,
			cfg:     Conv2DConfig{Strides: [2]int64{1, 1}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}, Groups: 1, Activation: Conv2DActivationReLU},
			hasBias: true, tol: 2e-2,
		},
		{
			name: "f16_depthwise_f32bias_outf32",
			inDT: Float16, wDT: Float16, bDT: Float32, dstDT: Float32,
			batch: 2, inC: 8, inH: 9, inW: 11, outC: 8, kH: 3, kW: 3,
			cfg:     Conv2DConfig{Strides: [2]int64{1, 1}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}, Groups: 8, Activation: Conv2DActivationSiLU},
			hasBias: true, tol: 2e-3,
		},
		{
			name: "f16_gemm_f32bias_outf32",
			inDT: Float16, wDT: Float16, bDT: Float32, dstDT: Float32,
			batch: 1, inC: 12, inH: 9, inW: 9, outC: 16, kH: 3, kW: 3,
			cfg:     Conv2DConfig{Strides: [2]int64{2, 2}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}, Groups: 2},
			hasBias: true, tol: 2e-3,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if (tc.inDT != Float32 || tc.wDT != Float32 || (tc.hasBias && tc.bDT != Float32) || tc.dstDT != Float32) && !has16 {
				t.Skip("device lacks 16-bit storage")
			}
			inShape := []int64{tc.batch, tc.inC, tc.inH, tc.inW}
			wShape := []int64{tc.outC, tc.inC / tc.cfg.Groups, tc.kH, tc.kW}
			outShape, err := Conv2DShape(inShape, wShape, tc.cfg)
			requireError(t, err, nil)

			inVals := makePattern(int(tc.batch*tc.inC*tc.inH*tc.inW), 0.05, 1)
			wVals := makePattern(int(tc.outC*(tc.inC/tc.cfg.Groups)*tc.kH*tc.kW), 0.05, 2)
			var bVals []float32
			if tc.hasBias {
				bVals = makePattern(int(tc.outC), 0.1, 3)
			}

			inT := requireTypedTensorVulkan(t, d, tc.inDT, inShape...)
			wT := requireTypedTensorVulkan(t, d, tc.wDT, wShape...)
			dstT := requireTypedTensorVulkan(t, d, tc.dstDT, outShape...)
			uploadTyped(t, inT, inVals)
			uploadTyped(t, wT, wVals)

			var bT *Tensor
			var bRef []float32
			if tc.hasBias {
				bT = requireTypedTensorVulkan(t, d, tc.bDT, tc.outC)
				uploadTyped(t, bT, bVals)
				bRef = quantizeRef(bVals, tc.bDT)
			}

			runScopeOnce(t, d, func(s *Scope) {
				requireError(t, s.Conv2D(inT, wT, bT, dstT, tc.cfg), nil)
			})

			got := downloadTyped(t, dstT)
			want := cpuConv2D(
				quantizeRef(inVals, tc.inDT),
				quantizeRef(wVals, tc.wDT),
				bRef,
				int(tc.batch), int(tc.inC), int(tc.inH), int(tc.inW),
				int(tc.outC), int(outShape[2]), int(outShape[3]),
				int(tc.kH), int(tc.kW),
				int(tc.cfg.Strides[0]), int(tc.cfg.Strides[1]),
				int(tc.cfg.Pads[0]), int(tc.cfg.Pads[1]),
				int(tc.cfg.Dilations[0]), int(tc.cfg.Dilations[1]),
				int(tc.cfg.Groups),
				tc.cfg.Activation,
			)
			assertParity(t, tc.name, got, want, tc.tol)
		})
	}
}

func TestVulkanV2BConvTranspose2DParity(t *testing.T) {
	d, rt := requireVulkanDevice(t)
	has16 := rt.DeviceInfo().Has16BitStorage

	cases := []struct {
		name                       string
		dt                         DType
		batch, inC, inH, inW, outC int64
		outH, outW, kH, kW         int64
		cfg                        ConvTranspose2DConfig
		hasBias                    bool
		tol                        float64
	}{
		{
			name: "f32_stride2_outpad1_bias",
			dt:   Float32, batch: 2, inC: 6, inH: 5, inW: 7, outC: 8, outH: 10, outW: 14, kH: 3, kW: 3,
			cfg:     ConvTranspose2DConfig{StrideH: 2, StrideW: 2, PadTop: 1, PadBottom: 1, PadLeft: 1, PadRight: 1, DilationH: 1, DilationW: 1, Group: 1},
			hasBias: true, tol: 1e-4,
		},
		{
			name: "f32_grouped_dilated_nobias",
			dt:   Float32, batch: 2, inC: 6, inH: 4, inW: 5, outC: 9, outH: 11, outW: 16, kH: 3, kW: 3,
			cfg:     ConvTranspose2DConfig{StrideH: 2, StrideW: 3, PadTop: 1, PadBottom: 0, PadLeft: 1, PadRight: 1, DilationH: 2, DilationW: 1, Group: 3},
			hasBias: false, tol: 1e-4,
		},
		{
			name: "f16_stride2_bias",
			dt:   Float16, batch: 2, inC: 6, inH: 5, inW: 6, outC: 8, outH: 10, outW: 12, kH: 4, kW: 4,
			cfg:     ConvTranspose2DConfig{StrideH: 2, StrideW: 2, PadTop: 1, PadBottom: 1, PadLeft: 1, PadRight: 1, DilationH: 1, DilationW: 1, Group: 2},
			hasBias: true, tol: 2e-2,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if tc.dt == Float16 && !has16 {
				t.Skip("device lacks 16-bit storage")
			}
			inVals := makePattern(int(tc.batch*tc.inC*tc.inH*tc.inW), 0.05, 4)
			wVals := makePattern(int(tc.inC*(tc.outC/int64(tc.cfg.Group))*tc.kH*tc.kW), 0.05, 5)
			var bVals []float32
			if tc.hasBias {
				bVals = makePattern(int(tc.outC), 0.1, 6)
			}

			inT := requireTypedTensorVulkan(t, d, tc.dt, tc.batch, tc.inC, tc.inH, tc.inW)
			wT := requireTypedTensorVulkan(t, d, tc.dt, tc.inC, tc.outC/int64(tc.cfg.Group), tc.kH, tc.kW)
			dstT := requireTypedTensorVulkan(t, d, tc.dt, tc.batch, tc.outC, tc.outH, tc.outW)
			uploadTyped(t, inT, inVals)
			uploadTyped(t, wT, wVals)

			var bT *Tensor
			var bRef []float32
			if tc.hasBias {
				bT = requireTypedTensorVulkan(t, d, tc.dt, tc.outC)
				uploadTyped(t, bT, bVals)
				bRef = quantizeRef(bVals, tc.dt)
			}

			runScopeOnce(t, d, func(s *Scope) {
				requireError(t, s.ConvTranspose2D(dstT, inT, wT, bT, tc.cfg), nil)
			})

			got := downloadTyped(t, dstT)
			want := cpuConvTranspose2D(
				quantizeRef(inVals, tc.dt),
				quantizeRef(wVals, tc.dt),
				bRef,
				int(tc.batch), int(tc.inC), int(tc.inH), int(tc.inW),
				int(tc.outC), int(tc.outH), int(tc.outW),
				int(tc.kH), int(tc.kW),
				tc.cfg.StrideH, tc.cfg.StrideW, tc.cfg.PadTop, tc.cfg.PadLeft,
				tc.cfg.DilationH, tc.cfg.DilationW, tc.cfg.Group,
			)
			assertParity(t, tc.name, got, want, tc.tol)
		})
	}
}

func TestVulkanV2BPool2DParity(t *testing.T) {
	d, rt := requireVulkanDevice(t)
	has16 := rt.DeviceInfo().Has16BitStorage

	dtypes := []DType{Float32}
	if has16 {
		dtypes = append(dtypes, Float16)
	}

	configs := []struct {
		name string
		cfg  Pool2DConfig
		avg  bool
	}{
		{"max_2x2_s2", Pool2DConfig{Kernel: [2]int64{2, 2}, Strides: [2]int64{2, 2}, Pads: [4]int64{0, 0, 0, 0}, Dilations: [2]int64{1, 1}}, false},
		{"max_3x3_s2_p1_ceil", Pool2DConfig{Kernel: [2]int64{3, 3}, Strides: [2]int64{2, 2}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}, CeilMode: true}, false},
		{"max_3x3_dil2", Pool2DConfig{Kernel: [2]int64{3, 3}, Strides: [2]int64{1, 1}, Pads: [4]int64{2, 2, 2, 2}, Dilations: [2]int64{2, 2}}, false},
		{"avg_3x3_excl_pad", Pool2DConfig{Kernel: [2]int64{3, 3}, Strides: [2]int64{2, 2}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}, CountIncludePad: false}, true},
		{"avg_3x3_incl_pad", Pool2DConfig{Kernel: [2]int64{3, 3}, Strides: [2]int64{2, 2}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}, CountIncludePad: true}, true},
	}

	inShape := []int64{2, 5, 11, 13}
	inVals := makePattern(int(2*5*11*13), 0.125, 7)

	for _, dt := range dtypes {
		tol := 1e-4
		if dt == Float16 {
			tol = 1e-2
		}
		inT := requireTypedTensorVulkan(t, d, dt, inShape...)
		uploadTyped(t, inT, inVals)
		inRef := quantizeRef(inVals, dt)

		for _, tc := range configs {
			t.Run(fmt.Sprintf("%s/%s", dt, tc.name), func(t *testing.T) {
				outShape, err := Pool2DShape(inShape, tc.cfg)
				requireError(t, err, nil)
				dstT := requireTypedTensorVulkan(t, d, dt, outShape...)
				runScopeOnce(t, d, func(s *Scope) {
					if tc.avg {
						requireError(t, s.AvgPool2D(inT, dstT, tc.cfg), nil)
					} else {
						requireError(t, s.MaxPool2D(inT, dstT, tc.cfg), nil)
					}
				})
				got := downloadTyped(t, dstT)
				want := cpuPool2D(
					inRef,
					int(inShape[0]*inShape[1]), int(inShape[2]), int(inShape[3]),
					int(outShape[2]), int(outShape[3]),
					int(tc.cfg.Kernel[0]), int(tc.cfg.Kernel[1]),
					int(tc.cfg.Strides[0]), int(tc.cfg.Strides[1]),
					int(tc.cfg.Pads[0]), int(tc.cfg.Pads[1]),
					int(tc.cfg.Dilations[0]), int(tc.cfg.Dilations[1]),
					tc.avg, tc.cfg.CountIncludePad,
				)
				assertParity(t, tc.name, got, want, tol)
			})
		}
	}
}

func TestVulkanV2BBatchNormParity(t *testing.T) {
	d, rt := requireVulkanDevice(t)
	has16 := rt.DeviceInfo().Has16BitStorage

	dtypes := []DType{Float32}
	if has16 {
		dtypes = append(dtypes, Float16)
	}
	shapes := [][]int64{
		{2, 7, 9, 11},
		{5, 13}, // 2D spatial=1
	}

	for _, dt := range dtypes {
		tol := 1e-4
		if dt == Float16 {
			tol = 2e-2
		}
		for _, sh := range shapes {
			t.Run(fmt.Sprintf("%s_%v", dt, sh), func(t *testing.T) {
				batch := int(sh[0])
				ch := int(sh[1])
				spatial := 1
				for _, dim := range sh[2:] {
					spatial *= int(dim)
				}
				inVals := makePattern(batch*ch*spatial, 0.15, 8)
				scaleVals := makePattern(ch, 0.2, 9)
				biasVals := makePattern(ch, 0.1, 10)
				meanVals := makePattern(ch, 0.1, 11)
				varVals := make([]float32, ch)
				for i := range varVals {
					varVals[i] = float32(i+1) * 0.25
				}

				inT := requireTypedTensorVulkan(t, d, dt, sh...)
				dstT := requireTypedTensorVulkan(t, d, dt, sh...)
				scaleT := requireTensor(t, d, int64(ch))
				biasT := requireTensor(t, d, int64(ch))
				meanT := requireTensor(t, d, int64(ch))
				varT := requireTensor(t, d, int64(ch))

				uploadTyped(t, inT, inVals)
				requireError(t, scaleT.Upload(scaleVals), nil)
				requireError(t, biasT.Upload(biasVals), nil)
				requireError(t, meanT.Upload(meanVals), nil)
				requireError(t, varT.Upload(varVals), nil)

				const eps float32 = 1e-5
				runScopeOnce(t, d, func(s *Scope) {
					requireError(t, s.BatchNorm(inT, scaleT, biasT, meanT, varT, dstT, eps), nil)
				})

				got := downloadTyped(t, dstT)
				want := cpuBatchNorm(quantizeRef(inVals, dt), scaleVals, biasVals, meanVals, varVals, batch, ch, spatial, eps)
				assertParity(t, "BatchNorm", got, want, tol)
			})
		}
	}
}

func TestVulkanV2BResize2DParity(t *testing.T) {
	d, rt := requireVulkanDevice(t)
	has16 := rt.DeviceInfo().Has16BitStorage

	dtypes := []DType{Float32}
	if has16 {
		dtypes = append(dtypes, Float16)
	}

	sizePairs := []struct {
		inH, inW, outH, outW int64
	}{
		{5, 7, 10, 14}, // 2x upsample
		{4, 5, 16, 20}, // 4x upsample
		{5, 7, 11, 13}, // odd non-integer upsample
		{11, 13, 4, 5}, // downsample
		{5, 7, 1, 1},   // outDim=1 edge case
	}

	const batch, ch int64 = 2, 3
	for _, dt := range dtypes {
		tol := 1e-4
		if dt == Float16 {
			tol = 2e-2
		}
		for _, sp := range sizePairs {
			inVals := makePattern(int(batch*ch*sp.inH*sp.inW), 0.1, 12)
			inT := requireTypedTensorVulkan(t, d, dt, batch, ch, sp.inH, sp.inW)
			uploadTyped(t, inT, inVals)
			inRef := quantizeRef(inVals, dt)
			dstT := requireTypedTensorVulkan(t, d, dt, batch, ch, sp.outH, sp.outW)

			// Nearest
			t.Run(fmt.Sprintf("Nearest/%s/%dx%d_to_%dx%d", dt, sp.inH, sp.inW, sp.outH, sp.outW), func(t *testing.T) {
				runScopeOnce(t, d, func(s *Scope) {
					requireError(t, s.ResizeNearest2D(inT, dstT), nil)
				})
				got := downloadTyped(t, dstT)
				want := cpuResizeNearest2D(inRef, int(batch*ch), int(sp.inH), int(sp.inW), int(sp.outH), int(sp.outW))
				assertParity(t, "ResizeNearest2D", got, want, 1e-6)
			})

			// Bilinear (half_pixel + align_corners)
			for _, align := range []bool{false, true} {
				t.Run(fmt.Sprintf("Bilinear/%s/align=%t/%dx%d_to_%dx%d", dt, align, sp.inH, sp.inW, sp.outH, sp.outW), func(t *testing.T) {
					runScopeOnce(t, d, func(s *Scope) {
						requireError(t, s.ResizeBilinear2D(dstT, inT, align), nil)
					})
					got := downloadTyped(t, dstT)
					want := cpuResizeBilinear2D(inRef, int(batch*ch), int(sp.inH), int(sp.inW), int(sp.outH), int(sp.outW), align)
					assertParity(t, "ResizeBilinear2D", got, want, tol)
				})
			}

			// Bicubic (alignCorners x excludeOutside x coeffA)
			for _, align := range []bool{false, true} {
				for _, excl := range []bool{false, true} {
					coeffA := float32(-0.75)
					if align {
						coeffA = -0.5
					}
					t.Run(fmt.Sprintf("Bicubic/%s/align=%t/excl=%t/%dx%d_to_%dx%d", dt, align, excl, sp.inH, sp.inW, sp.outH, sp.outW), func(t *testing.T) {
						runScopeOnce(t, d, func(s *Scope) {
							requireError(t, s.ResizeBicubic2D(dstT, inT, align, coeffA, excl), nil)
						})
						got := downloadTyped(t, dstT)
						want := cpuResizeBicubic2D(inRef, int(batch*ch), int(sp.inH), int(sp.inW), int(sp.outH), int(sp.outW), align, coeffA, excl)
						assertParity(t, "ResizeBicubic2D", got, want, tol)
					})
				}
			}
		}
	}
}

func TestVulkanV2BPadParity(t *testing.T) {
	d, rt := requireVulkanDevice(t)
	has16 := rt.DeviceInfo().Has16BitStorage

	dtypes := []DType{Float32}
	if has16 {
		dtypes = append(dtypes, Float16)
	}

	cases := []struct {
		name     string
		inShape  []int64
		pads     []int64
		mode     PadMode
		constVal float32
	}{
		{"4d_constant", []int64{2, 3, 5, 7}, []int64{0, 1, 2, 3, 1, 0, 1, 2}, PadModeConstant, -2.5},
		{"4d_reflect_large_pad", []int64{1, 2, 3, 4}, []int64{0, 0, 5, 6, 0, 0, 5, 4}, PadModeReflect, 0},
		{"4d_edge", []int64{2, 3, 4, 5}, []int64{1, 0, 2, 3, 0, 1, 3, 2}, PadModeEdge, 0},
		{"4d_negative_crop_and_pad", []int64{2, 3, 6, 8}, []int64{0, 0, -1, 2, 0, 0, -2, -1}, PadModeConstant, 1.25},
		{"6d_reflect_dim1", []int64{1, 2, 1, 3, 2, 4}, []int64{1, 1, 2, 2, 1, 2, 0, 1, 1, 1, 1, 2}, PadModeReflect, 0},
	}

	for _, dt := range dtypes {
		for _, tc := range cases {
			t.Run(fmt.Sprintf("%s/%s", dt, tc.name), func(t *testing.T) {
				inCount := 1
				for _, dim := range tc.inShape {
					inCount *= int(dim)
				}
				inVals := makePattern(inCount, 0.25, 14)
				inRef := quantizeRef(inVals, dt)
				cRef := tc.constVal
				if dt == Float16 {
					cRef = Float16ToFloat32(Float32ToFloat16(tc.constVal))
				}
				want, outShape := cpuPad(inRef, tc.inShape, tc.pads, tc.mode, cRef)

				inT := requireTypedTensorVulkan(t, d, dt, tc.inShape...)
				dstT := requireTypedTensorVulkan(t, d, dt, outShape...)
				uploadTyped(t, inT, inVals)

				runScopeOnce(t, d, func(s *Scope) {
					requireError(t, s.Pad(dstT, inT, tc.pads, tc.mode, tc.constVal), nil)
				})

				got := downloadTyped(t, dstT)
				assertParity(t, tc.name, got, want, 1e-6)
			})
		}
	}
}

func TestVulkanV2BLeakyReLUParity(t *testing.T) {
	d, rt := requireVulkanDevice(t)
	has16 := rt.DeviceInfo().Has16BitStorage

	dtypes := []DType{Float32}
	if has16 {
		dtypes = append(dtypes, Float16)
	}

	const n = 1029
	inVals := makePattern(n, 0.2, 15)
	alphas := []float32{0.01, 0.2, 0.0, -0.15}

	for _, dt := range dtypes {
		tol := 1e-5
		if dt == Float16 {
			tol = 1e-2
		}
		inT := requireTypedTensorVulkan(t, d, dt, n)
		dstT := requireTypedTensorVulkan(t, d, dt, n)
		uploadTyped(t, inT, inVals)
		inRef := quantizeRef(inVals, dt)

		for _, alpha := range alphas {
			t.Run(fmt.Sprintf("%s/alpha=%g", dt, alpha), func(t *testing.T) {
				runScopeOnce(t, d, func(s *Scope) {
					requireError(t, s.LeakyReLU(inT, dstT, alpha), nil)
				})
				got := downloadTyped(t, dstT)
				want := make([]float32, n)
				for i, x := range inRef {
					if x > 0 {
						want[i] = x
					} else {
						want[i] = x * alpha
					}
				}
				assertParity(t, "LeakyReLU", got, want, tol)
			})
		}
	}

	// Verify NaN propagation for LeakyReLU and MaxPool2D.
	t.Run("NaNPropagation", func(t *testing.T) {
		nan := float32(math.NaN())
		in := requireTensor(t, d, 1, 1, 2, 2)
		lrOut := requireTensor(t, d, 1, 1, 2, 2)
		mpOut := requireTensor(t, d, 1, 1, 1, 1)
		requireError(t, in.Upload([]float32{1.0, nan, -2.0, 3.0}), nil)

		runScopeOnce(t, d, func(s *Scope) {
			requireError(t, s.LeakyReLU(in, lrOut, 0.1), nil)
			requireError(t, s.MaxPool2D(in, mpOut, Pool2DConfig{
				Kernel: [2]int64{2, 2}, Strides: [2]int64{2, 2}, Dilations: [2]int64{1, 1},
			}), nil)
		})
		gotLR := make([]float32, 4)
		gotMP := make([]float32, 1)
		requireError(t, lrOut.DownloadInto(gotLR), nil)
		requireError(t, mpOut.DownloadInto(gotMP), nil)
		if !math.IsNaN(float64(gotLR[1])) {
			t.Fatalf("LeakyReLU failed to propagate NaN: got %v", gotLR)
		}
		if !math.IsNaN(float64(gotMP[0])) {
			t.Fatalf("MaxPool2D failed to propagate NaN: got %v", gotMP)
		}
	})
}

func TestVulkanV2BStagingRingVisionPipeline(t *testing.T) {
	d, rt, err := openVulkanIsolated(vulkan.WithForceStaging(true))
	if errors.Is(err, ErrBackendUnavailable) {
		t.Skipf("Vulkan backend unavailable: %v", err)
	}
	requireError(t, err, nil)
	t.Cleanup(func() {
		requireError(t, d.Close(), nil)
		requireError(t, rt.Close(), nil)
	})

	dtypes := []DType{Float32}
	if rt.DeviceInfo().Has16BitStorage {
		dtypes = append(dtypes, Float16)
	}

	for _, dt := range dtypes {
		t.Run(dt.String(), func(t *testing.T) {
			tol := 1e-4
			if dt == Float16 {
				tol = 5e-2
			}
			// Pipeline:
			// [1, 4, 6, 6] --Pad(1)--> [1, 4, 8, 8]
			// --Conv2D(3x3, pad=0, outC=8)--> [1, 8, 6, 6]
			// --BatchNorm--> [1, 8, 6, 6]
			// --LeakyReLU(0.1)--> [1, 8, 6, 6]
			// --MaxPool2D(2x2, s2)--> [1, 8, 3, 3]
			// --ResizeBilinear2D(align=false)--> [1, 8, 6, 6]
			// --ConvTranspose2D(3x3, s2, p1, out=12x12, outC=4)--> [1, 4, 12, 12]
			inVals := makePattern(1*4*6*6, 0.1, 20)
			w1Vals := makePattern(8*4*3*3, 0.05, 21)
			b1Vals := makePattern(8, 0.05, 22)
			scaleVals := makePattern(8, 0.1, 23)
			bnBiasVals := makePattern(8, 0.05, 24)
			meanVals := makePattern(8, 0.05, 25)
			varVals := []float32{0.5, 0.8, 1.0, 1.2, 0.7, 0.9, 1.1, 0.6}
			w2Vals := makePattern(8*4*3*3, 0.05, 26)
			b2Vals := makePattern(4, 0.05, 27)

			inT := requireTypedTensorVulkan(t, d, dt, 1, 4, 6, 6)
			padT := requireTypedTensorVulkan(t, d, dt, 1, 4, 8, 8)
			w1T := requireTypedTensorVulkan(t, d, dt, 8, 4, 3, 3)
			b1T := requireTypedTensorVulkan(t, d, dt, 8)
			convT := requireTypedTensorVulkan(t, d, dt, 1, 8, 6, 6)
			bnT := requireTypedTensorVulkan(t, d, dt, 1, 8, 6, 6)
			lrT := requireTypedTensorVulkan(t, d, dt, 1, 8, 6, 6)
			poolT := requireTypedTensorVulkan(t, d, dt, 1, 8, 3, 3)
			resT := requireTypedTensorVulkan(t, d, dt, 1, 8, 6, 6)
			w2T := requireTypedTensorVulkan(t, d, dt, 8, 4, 3, 3)
			b2T := requireTypedTensorVulkan(t, d, dt, 4)
			outT := requireTypedTensorVulkan(t, d, dt, 1, 4, 12, 12)

			scaleT := requireTensor(t, d, 8)
			bnBiasT := requireTensor(t, d, 8)
			meanT := requireTensor(t, d, 8)
			varT := requireTensor(t, d, 8)

			uploadTyped(t, inT, inVals)
			uploadTyped(t, w1T, w1Vals)
			uploadTyped(t, b1T, b1Vals)
			requireError(t, scaleT.Upload(scaleVals), nil)
			requireError(t, bnBiasT.Upload(bnBiasVals), nil)
			requireError(t, meanT.Upload(meanVals), nil)
			requireError(t, varT.Upload(varVals), nil)
			uploadTyped(t, w2T, w2Vals)
			uploadTyped(t, b2T, b2Vals)

			convCfg := Conv2DConfig{Strides: [2]int64{1, 1}, Pads: [4]int64{0, 0, 0, 0}, Dilations: [2]int64{1, 1}, Groups: 1}
			poolCfg := Pool2DConfig{Kernel: [2]int64{2, 2}, Strides: [2]int64{2, 2}, Dilations: [2]int64{1, 1}}
			ctCfg := ConvTranspose2DConfig{StrideH: 2, StrideW: 2, PadTop: 1, PadBottom: 1, PadLeft: 1, PadRight: 1, DilationH: 1, DilationW: 1, Group: 1}

			ctx := context.Background()
			scope := requireScope(t, d)
			requireError(t, scope.Pad(padT, inT, []int64{0, 0, 1, 1, 0, 0, 1, 1}, PadModeReflect, 0), nil)
			requireError(t, scope.Conv2D(padT, w1T, b1T, convT, convCfg), nil)
			requireError(t, scope.BatchNorm(convT, scaleT, bnBiasT, meanT, varT, bnT, 1e-5), nil)
			requireError(t, scope.LeakyReLU(bnT, lrT, 0.1), nil)
			requireError(t, scope.MaxPool2D(lrT, poolT, poolCfg), nil)
			requireError(t, scope.ResizeBilinear2D(resT, poolT, false), nil)
			requireError(t, scope.ConvTranspose2D(outT, resT, w2T, b2T, ctCfg), nil)
			requireError(t, scope.Submit(ctx), nil)
			requireError(t, scope.Wait(ctx), nil)

			got := downloadTyped(t, outT)

			// CPU reference matching stage-by-stage dtype quantization
			r0, _ := cpuPad(quantizeRef(inVals, dt), []int64{1, 4, 6, 6}, []int64{0, 0, 1, 1, 0, 0, 1, 1}, PadModeReflect, 0)
			r1 := quantizeRef(cpuConv2D(r0, quantizeRef(w1Vals, dt), quantizeRef(b1Vals, dt), 1, 4, 8, 8, 8, 6, 6, 3, 3, 1, 1, 0, 0, 1, 1, 1, Conv2DActivationNone), dt)
			r2 := quantizeRef(cpuBatchNorm(r1, scaleVals, bnBiasVals, meanVals, varVals, 1, 8, 36, 1e-5), dt)
			r3 := make([]float32, len(r2))
			for i, x := range r2 {
				if x > 0 {
					r3[i] = x
				} else {
					r3[i] = x * 0.1
				}
			}
			r3 = quantizeRef(r3, dt)
			r4 := quantizeRef(cpuPool2D(r3, 8, 6, 6, 3, 3, 2, 2, 2, 2, 0, 0, 1, 1, false, false), dt)
			r5 := quantizeRef(cpuResizeBilinear2D(r4, 8, 3, 3, 6, 6, false), dt)
			want := cpuConvTranspose2D(r5, quantizeRef(w2Vals, dt), quantizeRef(b2Vals, dt), 1, 8, 6, 6, 4, 12, 12, 3, 3, 2, 2, 1, 1, 1, 1, 1)

			assertParity(t, "staging vision pipeline "+dt.String(), got, want, tol)
		})
	}

	snap := rt.ResourceSnapshot()
	if snap.StagingUploads == 0 || snap.StagingDownloads == 0 || snap.DirectUploads != 0 || snap.DirectDownloads != 0 {
		t.Fatalf("unexpected staging counters: %+v", snap)
	}
}
