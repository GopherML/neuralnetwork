//go:build darwin && arm64 && cgo && metal && !purego

package gpu

import (
	"context"
	"math"
	"testing"
)

func TestMetalResizeBilinear2DFP16Vec4Parity(t *testing.T) {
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
		injectNaN    bool
	}
	var cases = []resizeCase{
		// Fast path: 2x half-pixel upsampling (aligned & odd widths/channels)
		{name: "2x_half_pixel_aligned", n: 2, c: 4, inH: 8, inW: 8, outH: 16, outW: 16, alignCorners: false, injectNaN: true},
		{name: "2x_half_pixel_segformer_37x37_to_74x74", n: 1, c: 3, inH: 37, inW: 37, outH: 74, outW: 74, alignCorners: false, injectNaN: false},
		{name: "2x_half_pixel_odd_inW_3_to_6", n: 2, c: 3, inH: 5, inW: 3, outH: 10, outW: 6, alignCorners: false, injectNaN: true},
		{name: "2x_half_pixel_odd_inW_5_to_10", n: 1, c: 5, inH: 4, inW: 5, outH: 8, outW: 10, alignCorners: false, injectNaN: false},
		{name: "2x_half_pixel_inW_1_to_2", n: 1, c: 2, inH: 3, inW: 1, outH: 6, outW: 2, alignCorners: false, injectNaN: false},
		{name: "2x_half_pixel_inW_2_to_4", n: 1, c: 2, inH: 3, inW: 2, outH: 6, outW: 4, alignCorners: false, injectNaN: false},
		// Fast path: 4x half-pixel upsampling (aligned & odd widths/channels)
		{name: "4x_half_pixel_aligned", n: 1, c: 4, inH: 8, inW: 8, outH: 32, outW: 32, alignCorners: false, injectNaN: true},
		{name: "4x_half_pixel_inW_1_to_4", n: 1, c: 2, inH: 2, inW: 1, outH: 8, outW: 4, alignCorners: false, injectNaN: false},
		{name: "4x_half_pixel_inW_2_to_8", n: 1, c: 3, inH: 3, inW: 2, outH: 12, outW: 8, alignCorners: false, injectNaN: false},
		{name: "4x_half_pixel_inW_3_to_12", n: 2, c: 3, inH: 3, inW: 3, outH: 12, outW: 12, alignCorners: false, injectNaN: false},
		{name: "4x_half_pixel_odd_inW_7_to_28", n: 1, c: 3, inH: 5, inW: 7, outH: 20, outW: 28, alignCorners: false, injectNaN: true},
		// Align corners modes (2x, 4x, non-integer, tails)
		{name: "2x_align_corners_aligned", n: 2, c: 4, inH: 8, inW: 8, outH: 16, outW: 16, alignCorners: true, injectNaN: true},
		{name: "4x_align_corners_aligned", n: 1, c: 4, inH: 8, inW: 8, outH: 32, outW: 32, alignCorners: true, injectNaN: false},
		{name: "align_corners_segformer_37x37_to_74x74", n: 1, c: 3, inH: 37, inW: 37, outH: 74, outW: 74, alignCorners: true, injectNaN: false},
		{name: "align_corners_odd_13x17_to_29x37", n: 2, c: 3, inH: 13, inW: 17, outH: 29, outW: 37, alignCorners: true, injectNaN: true},
		{name: "align_corners_1x1_out", n: 2, c: 3, inH: 5, inW: 7, outH: 1, outW: 1, alignCorners: true, injectNaN: false},
		{name: "align_corners_outW_1_tail", n: 1, c: 3, inH: 4, inW: 5, outH: 7, outW: 1, alignCorners: true, injectNaN: false},
		{name: "align_corners_outW_3_tail", n: 1, c: 3, inH: 4, inW: 5, outH: 7, outW: 3, alignCorners: true, injectNaN: false},
		// General half-pixel shapes (DepthAnything-like non-integer, downsample, identity, tails)
		{name: "half_pixel_depth_148_to_518_small_c", n: 1, c: 2, inH: 148, inW: 148, outH: 518, outW: 518, alignCorners: false, injectNaN: false},
		{name: "half_pixel_non_int_13x17_to_29x37", n: 2, c: 3, inH: 13, inW: 17, outH: 29, outW: 37, alignCorners: false, injectNaN: true},
		{name: "half_pixel_downsample_19x23_to_7x11", n: 2, c: 3, inH: 19, inW: 23, outH: 7, outW: 11, alignCorners: false, injectNaN: false},
		{name: "half_pixel_identity_odd_7x11", n: 2, c: 3, inH: 7, inW: 11, outH: 7, outW: 11, alignCorners: false, injectNaN: false},
		{name: "half_pixel_outW_1_tail", n: 1, c: 2, inH: 3, inW: 5, outH: 7, outW: 1, alignCorners: false, injectNaN: false},
		{name: "half_pixel_outW_2_tail", n: 1, c: 2, inH: 3, inW: 5, outH: 7, outW: 2, alignCorners: false, injectNaN: false},
		{name: "half_pixel_outW_3_tail", n: 1, c: 2, inH: 3, inW: 5, outH: 7, outW: 3, alignCorners: false, injectNaN: false},
		{name: "half_pixel_outW_5_unaligned_row", n: 2, c: 3, inH: 3, inW: 7, outH: 5, outW: 5, alignCorners: false, injectNaN: false},
		{name: "half_pixel_outW_13_mixed_vec_tail", n: 1, c: 5, inH: 9, inW: 11, outH: 11, outW: 13, alignCorners: false, injectNaN: true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var (
				inShape  = []int64{int64(tc.n), int64(tc.c), int64(tc.inH), int64(tc.inW)}
				outShape = []int64{int64(tc.n), int64(tc.c), int64(tc.outH), int64(tc.outW)}
				inCount  = int64(tc.n * tc.c * tc.inH * tc.inW)
				inVals   = attentionValues(inCount, 601, 2.0)
			)
			for i := range inVals {
				inVals[i] = Float16ToFloat32(Float32ToFloat16(inVals[i]))
			}
			if tc.injectNaN {
				var nanVal = float32(math.NaN())
				inVals[0] = nanVal
				if len(inVals) > 5 {
					inVals[len(inVals)/2] = nanVal
				}
				inVals[len(inVals)-1] = nanVal
			}

			var (
				srcF32 = requireTensor(t, dev, inShape...)
				dstF32 = requireTensor(t, dev, outShape...)
				srcF16 = uploadFloat16(t, dev, inShape, inVals)
				dstF16 = requireTensorWithDType(t, dev, Float16, outShape...)
			)
			requireError(t, srcF32.Upload(inVals), nil)

			var scope = requireScope(t, dev)
			requireError(t, scope.ResizeBilinear2D(dstF32, srcF32, tc.alignCorners), nil)
			requireError(t, scope.ResizeBilinear2D(dstF16, srcF16, tc.alignCorners), nil)
			requireError(t, scope.Submit(ctx), nil)
			requireError(t, scope.Wait(ctx), nil)
			requireError(t, scope.Close(), nil)

			var (
				gotF16 = downloadFloat16(t, dstF16)
				want   = make([]float32, len(gotF16))
			)
			requireError(t, dstF32.DownloadInto(want), nil)

			var nanMismatches int
			for i := range want {
				var g, w = gotF16[i], want[i]
				if math.IsNaN(float64(w)) {
					if !math.IsNaN(float64(g)) {
						nanMismatches++
					}
					continue
				}
				if math.IsNaN(float64(g)) {
					nanMismatches++
					continue
				}
				var w16 = Float16ToFloat32(Float32ToFloat16(w))
				if diff := math.Abs(float64(g - w16)); diff > 2e-3 {
					t.Fatalf("%s idx %d: got %v, want %v (f16 %v, diff %g)", tc.name, i, g, w, w16, diff)
				}
			}
			if nanMismatches != 0 {
				t.Fatalf("%s: NaN mismatches = %d, want 0", tc.name, nanMismatches)
			}
		})
	}
}
