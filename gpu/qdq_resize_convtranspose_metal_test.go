//go:build darwin && arm64 && cgo && metal && !purego

package gpu

import (
	"context"
	"math"
	"testing"
)

func quantizeDequantizeCPU(in []float32, scale, zeroPoint, qMin, qMax float32) (out []float32) {
	out = make([]float32, len(in))
	for i, x := range in {
		if math.IsNaN(float64(x)) {
			out[i] = x
			continue
		}
		var q = float32(math.RoundToEven(float64(x/scale))) + zeroPoint
		if q < qMin {
			q = qMin
		} else if q > qMax {
			q = qMax
		}
		out[i] = (q - zeroPoint) * scale
	}
	return out
}

func resizeCoordCPU(outCoord, inDim, outDim int, alignCorners bool) (coord float32) {
	if alignCorners {
		if outDim <= 1 {
			return 0
		}
		return float32(outCoord) * float32(inDim-1) / float32(outDim-1)
	}
	return (float32(outCoord)+0.5)*(float32(inDim)/float32(outDim)) - 0.5
}

func resizeBilinear2DCPU(in []float32, n, c, inH, inW, outH, outW int, alignCorners bool) (out []float32) {
	out = make([]float32, n*c*outH*outW)
	var outer = n * c
	for oc := range outer {
		var (
			inBase  = oc * inH * inW
			outBase = oc * outH * outW
		)
		for oh := range outH {
			var inY = resizeCoordCPU(oh, inH, outH, alignCorners)
			if inY < 0 {
				inY = 0
			} else if inY > float32(inH-1) {
				inY = float32(inH - 1)
			}
			var (
				y0 = int(math.Floor(float64(inY)))
				y1 = min(y0+1, inH-1)
				wy = inY - float32(y0)
			)
			for ow := range outW {
				var inX = resizeCoordCPU(ow, inW, outW, alignCorners)
				if inX < 0 {
					inX = 0
				} else if inX > float32(inW-1) {
					inX = float32(inW - 1)
				}
				var (
					x0  = int(math.Floor(float64(inX)))
					x1  = min(x0+1, inW-1)
					wx  = inX - float32(x0)
					v00 = in[inBase+y0*inW+x0]
					v01 = in[inBase+y0*inW+x1]
					v10 = in[inBase+y1*inW+x0]
					v11 = in[inBase+y1*inW+x1]
				)
				out[outBase+oh*outW+ow] = (1-wy)*(1-wx)*v00 +
					(1-wy)*wx*v01 +
					wy*(1-wx)*v10 +
					wy*wx*v11
			}
		}
	}
	return out
}

func bicubicWeightCPU(t, a float32) (w float32) {
	if t <= 1 {
		return ((a+2)*t-(a+3))*t*t + 1
	}
	if t < 2 {
		return ((a*t-5*a)*t+8*a)*t - 4*a
	}
	return 0
}

func resizeBicubic2DCPU(in []float32, n, c, inH, inW, outH, outW int, alignCorners bool, cubicCoeffA float32, excludeOutside bool) (out []float32) {
	out = make([]float32, n*c*outH*outW)
	var outer = n * c
	for oc := range outer {
		var (
			inBase  = oc * inH * inW
			outBase = oc * outH * outW
		)
		for oh := range outH {
			var (
				inY   = resizeCoordCPU(oh, inH, outH, alignCorners)
				baseY = int(math.Floor(float64(inY)))
				sy    = inY - float32(baseY)
				wy    [4]float32
				iy    [4]int
				wSumY float32
			)
			for k := range 4 {
				var (
					off = k - 1
					idx = baseY + off
					t   = float32(math.Abs(float64(float32(off) - sy)))
					w   = bicubicWeightCPU(t, cubicCoeffA)
				)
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
				for k := range 4 {
					wy[k] /= wSumY
				}
			}

			for ow := range outW {
				var (
					inX   = resizeCoordCPU(ow, inW, outW, alignCorners)
					baseX = int(math.Floor(float64(inX)))
					sx    = inX - float32(baseX)
					wx    [4]float32
					ix    [4]int
					wSumX float32
				)
				for k := range 4 {
					var (
						off = k - 1
						idx = baseX + off
						t   = float32(math.Abs(float64(float32(off) - sx)))
						w   = bicubicWeightCPU(t, cubicCoeffA)
					)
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
					for k := range 4 {
						wx[k] /= wSumX
					}
				}

				var acc float32
				for ky := range 4 {
					var rowSum float32
					for kx := range 4 {
						rowSum += wx[kx] * in[inBase+iy[ky]*inW+ix[kx]]
					}
					acc += wy[ky] * rowSum
				}
				out[outBase+oh*outW+ow] = acc
			}
		}
	}
	return out
}

func convTranspose2DCPU(
	in, weight, bias []float32,
	nBatch, cIn, inH, inW, cOut, outH, outW, kH, kW int,
	cfg ConvTranspose2DConfig,
) (out []float32) {
	out = make([]float32, nBatch*cOut*outH*outW)
	var (
		cInPerGroup  = cIn / cfg.Group
		cOutPerGroup = cOut / cfg.Group
	)
	for n := range nBatch {
		for oc := range cOut {
			var (
				g         = oc / cOutPerGroup
				ocInGroup = oc % cOutPerGroup
				cInStart  = g * cInPerGroup
			)
			for oh := range outH {
				for ow := range outW {
					var acc float32
					if bias != nil {
						acc = bias[oc]
					}
					for kh := range kH {
						var ihNum = oh + cfg.PadTop - kh*cfg.DilationH
						if ihNum < 0 || ihNum%cfg.StrideH != 0 {
							continue
						}
						var ih = ihNum / cfg.StrideH
						if ih >= inH {
							continue
						}
						for kw := range kW {
							var iwNum = ow + cfg.PadLeft - kw*cfg.DilationW
							if iwNum < 0 || iwNum%cfg.StrideW != 0 {
								continue
							}
							var iw = iwNum / cfg.StrideW
							if iw >= inW {
								continue
							}
							for ci := range cInPerGroup {
								var (
									inIdx = ((n*cIn+cInStart+ci)*inH+ih)*inW + iw
									wIdx  = (((cInStart+ci)*cOutPerGroup+ocInGroup)*kH+kh)*kW + kw
								)
								acc += in[inIdx] * weight[wIdx]
							}
						}
					}
					out[((n*cOut+oc)*outH+oh)*outW+ow] = acc
				}
			}
		}
	}
	return out
}

func roundToFP16Values(vals []float32) (out []float32) {
	out = make([]float32, len(vals))
	for i, v := range vals {
		out[i] = Float16ToFloat32(Float32ToFloat16(v))
	}
	return out
}

func TestMetalScopeQuantizeDequantize(t *testing.T) {
	var (
		dev = requireMetalDevice(t)
		ctx = context.Background()
	)
	type qdqCase struct {
		name      string
		shape     []int64
		vals      []float32
		scale     float32
		zeroPoint float32
		qMin      float32
		qMax      float32
	}
	var cases = []qdqCase{
		{
			name:  "uint8_tie_to_even_and_clamp_vec4",
			shape: []int64{12},
			vals: []float32{
				-5.0, -0.5, 0.0, 0.5, 1.5, 2.5, 3.5, 127.5, 254.5, 255.0, 260.0, 12.25,
			},
			scale:     1.0,
			zeroPoint: 0.0,
			qMin:      0.0,
			qMax:      255.0,
		},
		{
			name:  "uint8_zp128_non_div4_scale",
			shape: []int64{2, 5},
			vals: []float32{
				-3.5, -3.0, -1.23, -0.0235, 0.0, 0.01175, 0.03525, 1.5, 2.98, 4.0,
			},
			scale:     0.0235,
			zeroPoint: 128.0,
			qMin:      0.0,
			qMax:      255.0,
		},
		{
			name:  "int8_symmetric_4d",
			shape: []int64{2, 2, 3, 3},
			vals: func() []float32 {
				var out = make([]float32, 36)
				for i := range out {
					out[i] = float32(i-18) * 0.13
				}
				return out
			}(),
			scale:     0.065,
			zeroPoint: 0.0,
			qMin:      -128.0,
			qMax:      127.0,
		},
		{
			name:  "int8_asymmetric_zp_neg15",
			shape: []int64{7},
			vals:  []float32{-10.0, -4.5, -0.5, 0.0, 0.5, 5.25, 12.0},
			scale: 0.05, zeroPoint: -15.0, qMin: -128.0, qMax: 127.0,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var (
				srcF32  = requireTensor(t, dev, tc.shape...)
				dstF32  = requireTensor(t, dev, tc.shape...)
				srcF16  = uploadFloat16(t, dev, tc.shape, tc.vals)
				dstF16  = requireTensorWithDType(t, dev, Float16, tc.shape...)
				wantF32 = quantizeDequantizeCPU(tc.vals, tc.scale, tc.zeroPoint, tc.qMin, tc.qMax)
				wantF16 = roundToFP16Values(quantizeDequantizeCPU(roundToFP16Values(tc.vals), tc.scale, tc.zeroPoint, tc.qMin, tc.qMax))
			)
			requireError(t, srcF32.Upload(tc.vals), nil)

			var scope = requireScope(t, dev)
			requireError(t, scope.QuantizeDequantize(dstF32, srcF32, tc.scale, tc.zeroPoint, tc.qMin, tc.qMax), nil)
			requireError(t, scope.QuantizeDequantize(dstF16, srcF16, tc.scale, tc.zeroPoint, tc.qMin, tc.qMax), nil)
			requireError(t, scope.Submit(ctx), nil)
			requireError(t, scope.Wait(ctx), nil)
			requireError(t, scope.Close(), nil)

			var gotF32 = make([]float32, len(tc.vals))
			requireError(t, dstF32.DownloadInto(gotF32), nil)
			assertFloat16Close(t, tc.name+"/f32", gotF32, wantF32, 1e-6)
			assertFloat16Close(t, tc.name+"/f16", downloadFloat16(t, dstF16), wantF16, 1e-3)
		})
	}
}

func TestMetalScopeResizeBilinear2D(t *testing.T) {
	var (
		dev = requireMetalDevice(t)
		ctx = context.Background()
	)
	type resizeCase struct {
		name         string
		n, c         int
		inH, inW     int
		outH, outW   int
		alignCorners bool
	}
	var cases = []resizeCase{
		{"half_pixel_upsample_2x3_to_5x7", 2, 3, 2, 3, 5, 7, false},
		{"align_corners_upsample_2x3_to_5x7", 2, 3, 2, 3, 5, 7, true},
		{"half_pixel_downsample_7x5_to_3x2", 2, 2, 7, 5, 3, 2, false},
		{"align_corners_downsample_7x5_to_3x2", 2, 2, 7, 5, 3, 2, true},
		{"align_corners_1x1_out", 1, 2, 3, 4, 1, 1, true},
		{"upsample_1x1_in", 1, 2, 1, 1, 3, 3, false},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var inVals = make([]float32, tc.n*tc.c*tc.inH*tc.inW)
			for i := range inVals {
				inVals[i] = float32((i%17)-8) * 0.35
			}
			var (
				inShape  = []int64{int64(tc.n), int64(tc.c), int64(tc.inH), int64(tc.inW)}
				outShape = []int64{int64(tc.n), int64(tc.c), int64(tc.outH), int64(tc.outW)}
				srcF32   = requireTensor(t, dev, inShape...)
				dstF32   = requireTensor(t, dev, outShape...)
				srcF16   = uploadFloat16(t, dev, inShape, inVals)
				dstF16   = requireTensorWithDType(t, dev, Float16, outShape...)
				wantF32  = resizeBilinear2DCPU(inVals, tc.n, tc.c, tc.inH, tc.inW, tc.outH, tc.outW, tc.alignCorners)
				wantF16  = roundToFP16Values(resizeBilinear2DCPU(roundToFP16Values(inVals), tc.n, tc.c, tc.inH, tc.inW, tc.outH, tc.outW, tc.alignCorners))
			)
			requireError(t, srcF32.Upload(inVals), nil)

			var scope = requireScope(t, dev)
			requireError(t, scope.ResizeBilinear2D(dstF32, srcF32, tc.alignCorners), nil)
			requireError(t, scope.ResizeBilinear2D(dstF16, srcF16, tc.alignCorners), nil)
			requireError(t, scope.Submit(ctx), nil)
			requireError(t, scope.Wait(ctx), nil)
			requireError(t, scope.Close(), nil)

			var gotF32 = make([]float32, len(wantF32))
			requireError(t, dstF32.DownloadInto(gotF32), nil)
			assertFloat16Close(t, tc.name+"/f32", gotF32, wantF32, 1e-6)
			assertFloat16Close(t, tc.name+"/f16", downloadFloat16(t, dstF16), wantF16, 2e-3)
		})
	}
}

func TestMetalScopeResizeBicubic2D(t *testing.T) {
	var (
		dev = requireMetalDevice(t)
		ctx = context.Background()
	)
	type bicubicCase struct {
		name           string
		n, c           int
		inH, inW       int
		outH, outW     int
		alignCorners   bool
		cubicCoeffA    float32
		excludeOutside bool
	}
	var cases = []bicubicCase{
		{"half_pixel_a_neg075_excl_false", 2, 2, 3, 4, 7, 9, false, -0.75, false},
		{"half_pixel_a_neg075_excl_true", 2, 2, 3, 4, 7, 9, false, -0.75, true},
		{"align_corners_a_neg075_excl_false", 2, 2, 3, 4, 7, 9, true, -0.75, false},
		{"align_corners_a_neg075_excl_true", 2, 2, 3, 4, 7, 9, true, -0.75, true},
		{"downsample_a_neg05_excl_false", 1, 3, 8, 7, 4, 3, false, -0.5, false},
		{"downsample_a_neg075_excl_true", 1, 3, 8, 7, 4, 3, true, -0.75, true},
		{"upsample_1x1_excl_true", 1, 2, 1, 1, 3, 3, false, -0.75, true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var inVals = make([]float32, tc.n*tc.c*tc.inH*tc.inW)
			for i := range inVals {
				inVals[i] = float32((i%19)-9) * 0.25
			}
			var (
				inShape  = []int64{int64(tc.n), int64(tc.c), int64(tc.inH), int64(tc.inW)}
				outShape = []int64{int64(tc.n), int64(tc.c), int64(tc.outH), int64(tc.outW)}
				srcF32   = requireTensor(t, dev, inShape...)
				dstF32   = requireTensor(t, dev, outShape...)
				srcF16   = uploadFloat16(t, dev, inShape, inVals)
				dstF16   = requireTensorWithDType(t, dev, Float16, outShape...)
				wantF32  = resizeBicubic2DCPU(inVals, tc.n, tc.c, tc.inH, tc.inW, tc.outH, tc.outW, tc.alignCorners, tc.cubicCoeffA, tc.excludeOutside)
				wantF16  = roundToFP16Values(resizeBicubic2DCPU(roundToFP16Values(inVals), tc.n, tc.c, tc.inH, tc.inW, tc.outH, tc.outW, tc.alignCorners, tc.cubicCoeffA, tc.excludeOutside))
			)
			requireError(t, srcF32.Upload(inVals), nil)

			var scope = requireScope(t, dev)
			requireError(t, scope.ResizeBicubic2D(dstF32, srcF32, tc.alignCorners, tc.cubicCoeffA, tc.excludeOutside), nil)
			requireError(t, scope.ResizeBicubic2D(dstF16, srcF16, tc.alignCorners, tc.cubicCoeffA, tc.excludeOutside), nil)
			requireError(t, scope.Submit(ctx), nil)
			requireError(t, scope.Wait(ctx), nil)
			requireError(t, scope.Close(), nil)

			var gotF32 = make([]float32, len(wantF32))
			requireError(t, dstF32.DownloadInto(gotF32), nil)
			assertFloat16Close(t, tc.name+"/f32", gotF32, wantF32, 1e-5)
			assertFloat16Close(t, tc.name+"/f16", downloadFloat16(t, dstF16), wantF16, 5e-3)
		})
	}
}

func TestMetalScopeConvTranspose2D(t *testing.T) {
	var (
		dev = requireMetalDevice(t)
		ctx = context.Background()
	)
	type ctCase struct {
		name                     string
		n, cIn, inH, inW         int
		cOut, outH, outW, kH, kW int
		cfg                      ConvTranspose2DConfig
		withBias                 bool
	}
	var cases = []ctCase{
		{
			name: "stride2x2_pad1_4x4_with_bias",
			n:    2, cIn: 4, inH: 3, inW: 4,
			cOut: 6, outH: 6, outW: 8, kH: 4, kW: 4,
			cfg: ConvTranspose2DConfig{
				StrideH: 2, StrideW: 2,
				PadTop: 1, PadBottom: 1, PadLeft: 1, PadRight: 1,
				DilationH: 1, DilationW: 1, Group: 1,
			},
			withBias: true,
		},
		{
			name: "stride4x4_no_bias",
			n:    1, cIn: 3, inH: 2, inW: 3,
			cOut: 5, outH: 8, outW: 12, kH: 4, kW: 4,
			cfg: ConvTranspose2DConfig{
				StrideH: 4, StrideW: 4,
				PadTop: 0, PadBottom: 0, PadLeft: 0, PadRight: 0,
				DilationH: 1, DilationW: 1, Group: 1,
			},
			withBias: false,
		},
		{
			name: "asymmetric_pads_dilation_with_bias",
			n:    2, cIn: 3, inH: 4, inW: 4,
			cOut: 4, outH: 8, outW: 9, kH: 3, kW: 3,
			cfg: ConvTranspose2DConfig{
				StrideH: 2, StrideW: 2,
				PadTop: 1, PadBottom: 2, PadLeft: 0, PadRight: 1,
				DilationH: 2, DilationW: 2, Group: 1,
			},
			withBias: true,
		},
		{
			name: "grouped_2_output_padding_via_dst_shape",
			n:    2, cIn: 6, inH: 3, inW: 3,
			cOut: 4, outH: 6, outW: 6, kH: 3, kW: 3,
			cfg: ConvTranspose2DConfig{
				StrideH: 2, StrideW: 2,
				PadTop: 1, PadBottom: 1, PadLeft: 1, PadRight: 1,
				DilationH: 1, DilationW: 1, Group: 2,
			},
			withBias: true,
		},
		{
			name: "depthwise_grouped_no_bias",
			n:    1, cIn: 4, inH: 3, inW: 2,
			cOut: 4, outH: 7, outW: 5, kH: 3, kW: 3,
			cfg: ConvTranspose2DConfig{
				StrideH: 2, StrideW: 2,
				PadTop: 0, PadBottom: 0, PadLeft: 0, PadRight: 0,
				DilationH: 1, DilationW: 1, Group: 4,
			},
			withBias: false,
		},
		{
			name: "gemm_unet_4x4_s2p1_with_bias",
			n:    2, cIn: 16, inH: 8, inW: 9,
			cOut: 24, outH: 16, outW: 18, kH: 4, kW: 4,
			cfg: ConvTranspose2DConfig{
				StrideH: 2, StrideW: 2,
				PadTop: 1, PadBottom: 1, PadLeft: 1, PadRight: 1,
				DilationH: 1, DilationW: 1, Group: 1,
			},
			withBias: true,
		},
		{
			name: "gemm_non_multiple_tail_3x3_s1p1_no_bias",
			n:    2, cIn: 13, inH: 7, inW: 11,
			cOut: 19, outH: 7, outW: 11, kH: 3, kW: 3,
			cfg: ConvTranspose2DConfig{
				StrideH: 1, StrideW: 1,
				PadTop: 1, PadBottom: 1, PadLeft: 1, PadRight: 1,
				DilationH: 1, DilationW: 1, Group: 1,
			},
			withBias: false,
		},
		{
			name: "gemm_asymmetric_stride_dilation_with_bias",
			n:    2, cIn: 12, inH: 5, inW: 6,
			cOut: 16, outH: 15, outW: 13, kH: 3, kW: 3,
			cfg: ConvTranspose2DConfig{
				StrideH: 3, StrideW: 2,
				PadTop: 1, PadBottom: 1, PadLeft: 0, PadRight: 1,
				DilationH: 2, DilationW: 2, Group: 1,
			},
			withBias: true,
		},
		{
			name: "gemm_grouped_2_with_bias",
			n:    2, cIn: 20, inH: 6, inW: 6,
			cOut: 24, outH: 12, outW: 12, kH: 4, kW: 4,
			cfg: ConvTranspose2DConfig{
				StrideH: 2, StrideW: 2,
				PadTop: 1, PadBottom: 1, PadLeft: 1, PadRight: 1,
				DilationH: 1, DilationW: 1, Group: 2,
			},
			withBias: true,
		},
		{
			name: "gemm_stride_gt_kernel_empty_phase_with_bias",
			n:    1, cIn: 12, inH: 4, inW: 4,
			cOut: 16, outH: 11, outW: 11, kH: 2, kW: 2,
			cfg: ConvTranspose2DConfig{
				StrideH: 3, StrideW: 3,
				PadTop: 0, PadBottom: 0, PadLeft: 0, PadRight: 0,
				DilationH: 1, DilationW: 1, Group: 1,
			},
			withBias: true,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var (
				inVals     = make([]float32, tc.n*tc.cIn*tc.inH*tc.inW)
				weightVals = make([]float32, tc.cIn*(tc.cOut/tc.cfg.Group)*tc.kH*tc.kW)
				biasVals   []float32
			)
			for i := range inVals {
				inVals[i] = float32((i%13)-6) * 0.15
			}
			for i := range weightVals {
				weightVals[i] = float32((i%11)-5) * 0.1
			}
			if tc.withBias {
				biasVals = make([]float32, tc.cOut)
				for i := range biasVals {
					biasVals[i] = float32((i%7)-3) * 0.2
				}
			}

			var (
				inShape  = []int64{int64(tc.n), int64(tc.cIn), int64(tc.inH), int64(tc.inW)}
				wShape   = []int64{int64(tc.cIn), int64(tc.cOut / tc.cfg.Group), int64(tc.kH), int64(tc.kW)}
				dstShape = []int64{int64(tc.n), int64(tc.cOut), int64(tc.outH), int64(tc.outW)}

				inF32  = requireTensor(t, dev, inShape...)
				wF32   = requireTensor(t, dev, wShape...)
				dstF32 = requireTensor(t, dev, dstShape...)
				inF16  = uploadFloat16(t, dev, inShape, inVals)
				wF16   = uploadFloat16(t, dev, wShape, weightVals)
				dstF16 = requireTensorWithDType(t, dev, Float16, dstShape...)

				bF32      *Tensor
				bF16      *Tensor
				biasF16In []float32
			)
			requireError(t, inF32.Upload(inVals), nil)
			requireError(t, wF32.Upload(weightVals), nil)
			if tc.withBias {
				bF32 = requireTensor(t, dev, int64(tc.cOut))
				requireError(t, bF32.Upload(biasVals), nil)
				bF16 = uploadFloat16(t, dev, []int64{int64(tc.cOut)}, biasVals)
				biasF16In = roundToFP16Values(biasVals)
			}

			var (
				wantF32 = convTranspose2DCPU(inVals, weightVals, biasVals, tc.n, tc.cIn, tc.inH, tc.inW, tc.cOut, tc.outH, tc.outW, tc.kH, tc.kW, tc.cfg)
				wantF16 = roundToFP16Values(convTranspose2DCPU(roundToFP16Values(inVals), roundToFP16Values(weightVals), biasF16In, tc.n, tc.cIn, tc.inH, tc.inW, tc.cOut, tc.outH, tc.outW, tc.kH, tc.kW, tc.cfg))
			)

			var scope = requireScope(t, dev)
			requireError(t, scope.ConvTranspose2D(dstF32, inF32, wF32, bF32, tc.cfg), nil)
			requireError(t, scope.ConvTranspose2D(dstF16, inF16, wF16, bF16, tc.cfg), nil)
			requireError(t, scope.Submit(ctx), nil)
			requireError(t, scope.Wait(ctx), nil)
			requireError(t, scope.Close(), nil)

			var gotF32 = make([]float32, len(wantF32))
			requireError(t, dstF32.DownloadInto(gotF32), nil)
			assertFloat16Close(t, tc.name+"/f32", gotF32, wantF32, 1e-5)
			assertFloat16Close(t, tc.name+"/f16", downloadFloat16(t, dstF16), wantF16, 1e-2)
		})
	}
}
