//go:build cgo && vulkan && !purego && (linux || darwin)

package gpu

import (
	"context"
	"math"
	"math/rand/v2"
	"testing"
)

func roundToFP16Slice(vals []float32) []float32 {
	out := make([]float32, len(vals))
	for i, v := range vals {
		out[i] = Float16ToFloat32(Float32ToFloat16(v))
	}
	return out
}

func encodeFP16Bits(vals []float32) []uint16 {
	bits := make([]uint16, len(vals))
	for i, v := range vals {
		bits[i] = Float32ToFloat16(v)
	}
	return bits
}

func decodeFP16Bits(bits []uint16) []float32 {
	out := make([]float32, len(bits))
	for i, b := range bits {
		out[i] = Float16ToFloat32(b)
	}
	return out
}

func vulkanRefQuantizeDequantize(vals []float32, scale, zeroPoint, qMin, qMax float32) []float32 {
	out := make([]float32, len(vals))
	for i, x := range vals {
		if math.IsNaN(float64(x)) {
			out[i] = x
			continue
		}
		q := float32(math.RoundToEven(float64(x/scale))) + zeroPoint
		if q < qMin {
			q = qMin
		} else if q > qMax {
			q = qMax
		}
		out[i] = (q - zeroPoint) * scale
	}
	return out
}

func vulkanRefDynamicQuantize(input []float32) (shifted []float32, scale float32) {
	var minVal, maxVal float32
	for _, v := range input {
		if v < minVal {
			minVal = v
		}
		if v > maxVal {
			maxVal = v
		}
	}
	scale = (maxVal - minVal) / 255.0
	shifted = make([]float32, len(input))
	if scale == 0 {
		return shifted, 0
	}
	zp := float32(math.RoundToEven(float64(-minVal / scale)))
	if zp < 0 {
		zp = 0
	} else if zp > 255 {
		zp = 255
	}
	for i, v := range input {
		q := float32(math.RoundToEven(float64(v/scale))) + zp
		if q < 0 {
			q = 0
		} else if q > 255 {
			q = 255
		}
		shifted[i] = q - zp
	}
	return shifted, scale
}

func TestVulkanV4QuantizeDequantize(t *testing.T) {
	dev, _ := requireVulkanDevice(t)
	ctx := context.Background()

	type qdqCase struct {
		name      string
		shape     []int64
		vals      []float32
		scale     float32
		zeroPoint float32
		qMin      float32
		qMax      float32
	}
	cases := []qdqCase{
		{
			name:  "uint8_tie_to_even_and_clamp",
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
				out := make([]float32, 36)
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
			name:      "int8_asymmetric_zp_neg15",
			shape:     []int64{7},
			vals:      []float32{-10.0, -4.5, -0.5, 0.0, 0.5, 5.25, 12.0},
			scale:     0.05,
			zeroPoint: -15.0,
			qMin:      -128.0,
			qMax:      127.0,
		},
		{
			name:  "large_non_multiple_of_256",
			shape: []int64{1033},
			vals: func() []float32 {
				rng := rand.New(rand.NewPCG(42, 0x9e3779b97f4a7c15))
				out := make([]float32, 1033)
				for i := range out {
					out[i] = -6.0 + rng.Float32()*12.0
				}
				return out
			}(),
			scale:     0.04,
			zeroPoint: 120.0,
			qMin:      0.0,
			qMax:      255.0,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			srcF32 := requireTensor(t, dev, tc.shape...)
			dstF32 := requireTensor(t, dev, tc.shape...)
			f16In := roundToFP16Slice(tc.vals)
			srcF16 := requireTensorWithDType(t, dev, Float16, tc.shape...)
			dstF16 := requireTensorWithDType(t, dev, Float16, tc.shape...)
			defer srcF32.Close()
			defer dstF32.Close()
			defer srcF16.Close()
			defer dstF16.Close()

			requireError(t, srcF32.Upload(tc.vals), nil)
			requireError(t, srcF16.UploadBits(encodeFP16Bits(f16In)), nil)

			scope := requireScope(t, dev)
			defer scope.Close()
			requireError(t, scope.QuantizeDequantize(dstF32, srcF32, tc.scale, tc.zeroPoint, tc.qMin, tc.qMax), nil)
			requireError(t, scope.QuantizeDequantize(dstF16, srcF16, tc.scale, tc.zeroPoint, tc.qMin, tc.qMax), nil)
			requireError(t, scope.Submit(ctx), nil)
			requireError(t, scope.Wait(ctx), nil)

			wantF32 := vulkanRefQuantizeDequantize(tc.vals, tc.scale, tc.zeroPoint, tc.qMin, tc.qMax)
			gotF32 := make([]float32, len(tc.vals))
			requireError(t, dstF32.DownloadInto(gotF32), nil)
			assertParity(t, tc.name+"/f32", gotF32, wantF32, 1e-6)

			wantF16 := roundToFP16Slice(vulkanRefQuantizeDequantize(f16In, tc.scale, tc.zeroPoint, tc.qMin, tc.qMax))
			gotF16Bits := make([]uint16, len(tc.vals))
			requireError(t, dstF16.DownloadBitsInto(gotF16Bits), nil)
			// FP16 spacing is 1 ULP = 2^-8 (0.00390625) for |x| in [4, 8), so native
			// hardware FP16 rounding (e.g. NVIDIA Turing) can differ by 1 ULP.
			assertParity(t, tc.name+"/f16", decodeFP16Bits(gotF16Bits), wantF16, 5e-3)
		})
	}
}

func TestVulkanV4DynamicQuantize(t *testing.T) {
	dev, rt := requireVulkanDevice(t)
	initial := rt.ResourceSnapshot()
	ctx := context.Background()

	makeRandom := func(n int, seed uint64, lo, hi float32) []float32 {
		rng := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
		out := make([]float32, n)
		for i := range out {
			out[i] = lo + rng.Float32()*(hi-lo)
		}
		return out
	}

	type testcase struct {
		name  string
		shape []int64
		data  []float32
	}
	cases := []testcase{
		{name: "n1_zero", shape: []int64{1}, data: []float32{0}},
		{name: "n1_pos", shape: []int64{1}, data: []float32{12.75}},
		{name: "n1_neg", shape: []int64{1}, data: []float32{-7.5}},
		{name: "all_zeros", shape: []int64{32, 32}, data: make([]float32, 1024)},
		{name: "all_positive", shape: []int64{17}, data: makeRandom(17, 1, 0.25, 10.0)},
		{name: "all_negative", shape: []int64{31}, data: makeRandom(31, 2, -12.0, -0.5)},
		{
			name:  "ties_to_even_unit_scale",
			shape: []int64{16},
			data: []float32{
				-127.5, -126.5, -3.5, -2.5, -1.5, -0.5, 0.0, 0.5,
				1.5, 2.5, 3.5, 4.5, 125.5, 126.5, 127.5, 127.5,
			},
		},
		{name: "small_256", shape: []int64{16, 16}, data: makeRandom(256, 3, -5.0, 7.0)},
		{name: "small_257", shape: []int64{257}, data: makeRandom(257, 4, -3.5, 3.5)},
		{name: "single_stage_boundary_1024", shape: []int64{1024}, data: makeRandom(1024, 7, -9.0, 4.0)},
		{name: "two_stage_1025", shape: []int64{1025}, data: makeRandom(1025, 5, -20.0, 15.0)},
		{name: "large_200000", shape: []int64{200, 1000}, data: makeRandom(200000, 6, -8.0, 12.0)},
	}

	for _, dstDType := range []DType{Float32, Float16} {
		t.Run(dstDType.String(), func(t *testing.T) {
			for _, tc := range cases {
				t.Run(tc.name, func(t *testing.T) {
					inT := requireTensorWithDType(t, dev, Float32, tc.shape...)
					dstT := requireTensorWithDType(t, dev, dstDType, tc.shape...)
					scaleT := requireTensorWithDType(t, dev, Float32, 1)
					defer inT.Close()
					defer dstT.Close()
					defer scaleT.Close()

					requireError(t, inT.Upload(tc.data), nil)

					scope := requireScope(t, dev)
					defer scope.Close()
					requireError(t, scope.DynamicQuantize(inT, dstT, scaleT), nil)
					requireError(t, scope.Submit(ctx), nil)
					requireError(t, scope.Wait(ctx), nil)

					gotScale := make([]float32, 1)
					requireError(t, scaleT.DownloadInto(gotScale), nil)

					var gotDst []float32
					if dstDType == Float16 {
						bits := make([]uint16, len(tc.data))
						requireError(t, dstT.DownloadBitsInto(bits), nil)
						gotDst = decodeFP16Bits(bits)
					} else {
						gotDst = make([]float32, len(tc.data))
						requireError(t, dstT.DownloadInto(gotDst), nil)
					}

					wantDst, wantScale := vulkanRefDynamicQuantize(tc.data)
					scaleTol := math.Max(1e-8, math.Abs(float64(wantScale))*1e-6)
					if math.Abs(float64(gotScale[0])-float64(wantScale)) > scaleTol {
						t.Fatalf("scale = %g (bits=0x%08x), want %g (bits=0x%08x)",
							gotScale[0], math.Float32bits(gotScale[0]),
							wantScale, math.Float32bits(wantScale))
					}
					for i := range wantDst {
						diff := math.Abs(float64(gotDst[i]) - float64(wantDst[i]))
						if diff == 0 {
							continue
						}
						// When MoltenVK fast-math fdiv differs by 1 ULP on scale,
						// verify any ±1 diff sits within 1e-4 of a .5 tie boundary.
						frac := math.Abs(float64(tc.data[i]) / float64(wantScale))
						frac -= math.Floor(frac)
						if gotScale[0] != wantScale && diff <= 1 && math.Abs(frac-0.5) < 1e-4 {
							continue
						}
						t.Fatalf("dst[%d] = %g, want %g (input=%g, gotScale=%g, wantScale=%g, frac=%g)",
							i, gotDst[i], wantDst[i], tc.data[i], gotScale[0], wantScale, frac)
					}
				})
			}
		})
	}

	// Verify multiple DynamicQuantize calls in one scope reuse scratch cleanly.
	t.Run("multi_call_single_scope", func(t *testing.T) {
		aData := makeRandom(4096, 10, -4.0, 6.0)
		bData := makeRandom(8192, 11, -10.0, 2.0)
		aIn := requireTensorWithDType(t, dev, Float32, 64, 64)
		bIn := requireTensorWithDType(t, dev, Float32, 64, 128)
		aDst := requireTensorWithDType(t, dev, Float16, 64, 64)
		bDst := requireTensorWithDType(t, dev, Float32, 64, 128)
		aScaleT := requireTensorWithDType(t, dev, Float32, 1)
		bScaleT := requireTensorWithDType(t, dev, Float32, 1)
		defer aIn.Close()
		defer bIn.Close()
		defer aDst.Close()
		defer bDst.Close()
		defer aScaleT.Close()
		defer bScaleT.Close()

		requireError(t, aIn.Upload(aData), nil)
		requireError(t, bIn.Upload(bData), nil)

		scope := requireScope(t, dev)
		defer scope.Close()
		requireError(t, scope.DynamicQuantize(aIn, aDst, aScaleT), nil)
		requireError(t, scope.DynamicQuantize(bIn, bDst, bScaleT), nil)
		requireError(t, scope.Submit(ctx), nil)
		requireError(t, scope.Wait(ctx), nil)

		gotAScale := make([]float32, 1)
		gotBScale := make([]float32, 1)
		aBits := make([]uint16, len(aData))
		gotBDst := make([]float32, len(bData))
		requireError(t, aScaleT.DownloadInto(gotAScale), nil)
		requireError(t, bScaleT.DownloadInto(gotBScale), nil)
		requireError(t, aDst.DownloadBitsInto(aBits), nil)
		requireError(t, bDst.DownloadInto(gotBDst), nil)
		gotADst := decodeFP16Bits(aBits)

		wantADst, wantAScale := vulkanRefDynamicQuantize(aData)
		wantBDst, wantBScale := vulkanRefDynamicQuantize(bData)
		if math.Abs(float64(gotAScale[0])-float64(wantAScale)) > math.Max(1e-8, math.Abs(float64(wantAScale))*1e-6) ||
			math.Abs(float64(gotBScale[0])-float64(wantBScale)) > math.Max(1e-8, math.Abs(float64(wantBScale))*1e-6) {
			t.Fatalf("scales = (%g, %g), want (%g, %g)", gotAScale[0], gotBScale[0], wantAScale, wantBScale)
		}
		assertParity(t, "multi_call/aDst", gotADst, wantADst, 1e-6)
		assertParity(t, "multi_call/bDst", gotBDst, wantBDst, 1e-6)
	})

	after := rt.ResourceSnapshot()
	if after.LiveBuffers != initial.LiveBuffers || after.LiveBufferBytes != initial.LiveBufferBytes || after.LiveScopes != initial.LiveScopes {
		t.Fatalf("dynamic quantize leaked Vulkan resources: before %+v; after %+v", initial, after)
	}
}
