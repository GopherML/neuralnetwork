//go:build darwin && arm64 && cgo && metal && !purego

package gpu

import (
	"context"
	"math"
	"testing"
)

func Test_MetalVisionFP16Vec4Parity(t *testing.T) {
	var (
		dev = requireMetalDevice(t)
		ctx = context.Background()
	)

	t.Run("max_pool2d_f16_shapes_and_nan", func(t *testing.T) {
		type testcase struct {
			name    string
			shape   []int64
			cfg     Pool2DConfig
			injectN bool
		}
		var tests = []testcase{
			{
				name:    "yolo_sppf_k5s1p2_aligned",
				shape:   []int64{2, 4, 16, 16},
				cfg:     Pool2DConfig{Kernel: [2]int64{5, 5}, Strides: [2]int64{1, 1}, Pads: [4]int64{2, 2, 2, 2}, Dilations: [2]int64{1, 1}},
				injectN: true,
			},
			{
				name:    "yolo_sppf_k5s1p2_odd_width",
				shape:   []int64{1, 3, 13, 17},
				cfg:     Pool2DConfig{Kernel: [2]int64{5, 5}, Strides: [2]int64{1, 1}, Pads: [4]int64{2, 2, 2, 2}, Dilations: [2]int64{1, 1}},
				injectN: true,
			},
			{
				name:    "k3s1p1_width7",
				shape:   []int64{2, 3, 7, 7},
				cfg:     Pool2DConfig{Kernel: [2]int64{3, 3}, Strides: [2]int64{1, 1}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}},
				injectN: true,
			},
			{
				name:    "k7s1p3_width15",
				shape:   []int64{1, 2, 15, 15},
				cfg:     Pool2DConfig{Kernel: [2]int64{7, 7}, Strides: [2]int64{1, 1}, Pads: [4]int64{3, 3, 3, 3}, Dilations: [2]int64{1, 1}},
				injectN: true,
			},
			{
				name:    "resnet_k3s2p1_aligned",
				shape:   []int64{2, 4, 24, 24},
				cfg:     Pool2DConfig{Kernel: [2]int64{3, 3}, Strides: [2]int64{2, 2}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}},
				injectN: true,
			},
			{
				name:    "resnet_k3s2p1_odd_width",
				shape:   []int64{1, 3, 15, 19},
				cfg:     Pool2DConfig{Kernel: [2]int64{3, 3}, Strides: [2]int64{2, 2}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}},
				injectN: true,
			},
			{
				name:    "depth_k2s2_aligned",
				shape:   []int64{2, 4, 16, 16},
				cfg:     Pool2DConfig{Kernel: [2]int64{2, 2}, Strides: [2]int64{2, 2}, Dilations: [2]int64{1, 1}},
				injectN: true,
			},
			{
				name:    "depth_k2s2_odd_outW",
				shape:   []int64{1, 3, 10, 14},
				cfg:     Pool2DConfig{Kernel: [2]int64{2, 2}, Strides: [2]int64{2, 2}, Dilations: [2]int64{1, 1}},
				injectN: true,
			},
			{
				name:    "k2s2p1_odd_pad",
				shape:   []int64{1, 2, 11, 13},
				cfg:     Pool2DConfig{Kernel: [2]int64{2, 2}, Strides: [2]int64{2, 2}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}},
				injectN: true,
			},
			{
				name:    "dilated_k3s2d2_general",
				shape:   []int64{2, 2, 17, 19},
				cfg:     Pool2DConfig{Kernel: [2]int64{3, 3}, Strides: [2]int64{2, 2}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{2, 2}},
				injectN: true,
			},
			{
				name:    "stride3_k3s3_general",
				shape:   []int64{1, 2, 13, 17},
				cfg:     Pool2DConfig{Kernel: [2]int64{3, 3}, Strides: [2]int64{3, 3}, Dilations: [2]int64{1, 1}},
				injectN: true,
			},
			{
				name:    "tiny_width1_tail",
				shape:   []int64{1, 2, 3, 1},
				cfg:     Pool2DConfig{Kernel: [2]int64{2, 1}, Strides: [2]int64{1, 1}, Dilations: [2]int64{1, 1}},
				injectN: true,
			},
			{
				name:    "tiny_width3_tail",
				shape:   []int64{1, 2, 3, 3},
				cfg:     Pool2DConfig{Kernel: [2]int64{3, 3}, Strides: [2]int64{1, 1}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}},
				injectN: true,
			},
		}

		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				var (
					outShape, err = Pool2DShape(tc.shape, tc.cfg)
					inCount       = tc.shape[0] * tc.shape[1] * tc.shape[2] * tc.shape[3]
					inData        = attentionValues(inCount, 501, 2.0)
				)
				requireError(t, err, nil)
				for i := range inData {
					inData[i] = Float16ToFloat32(Float32ToFloat16(inData[i]))
				}
				if tc.injectN {
					var nanVal = float32(math.NaN())
					inData[0] = nanVal
					if inCount > 5 {
						inData[inCount/2] = nanVal
					}
					inData[inCount-1] = nanVal
				}

				var (
					inF16  = uploadFloat16(t, dev, tc.shape, inData)
					outF16 = requireTensorWithDType(t, dev, Float16, outShape...)
					inF32  = requireTensor(t, dev, tc.shape...)
					outF32 = requireTensor(t, dev, outShape...)
				)
				requireError(t, inF32.Upload(inData), nil)

				var scope = requireScope(t, dev)
				requireError(t, scope.MaxPool2D(inF16, outF16, tc.cfg), nil)
				requireError(t, scope.MaxPool2D(inF32, outF32, tc.cfg), nil)
				requireError(t, scope.Submit(ctx), nil)
				requireError(t, scope.Wait(ctx), nil)

				var (
					gotF16 = downloadFloat16(t, outF16)
					want   = make([]float32, len(gotF16))
				)
				requireError(t, outF32.DownloadInto(want), nil)

				for i := range want {
					var g, w = gotF16[i], want[i]
					if math.IsNaN(float64(w)) {
						if !math.IsNaN(float64(g)) {
							t.Fatalf("idx %d: got %v, want NaN", i, g)
						}
						continue
					}
					if math.IsNaN(float64(g)) || g != w {
						t.Fatalf("idx %d: got %v, want %v", i, g, w)
					}
				}
			})
		}
	})

	t.Run("resize_nearest_2d_f16_shapes", func(t *testing.T) {
		type testcase struct {
			name     string
			inShape  []int64
			outShape []int64
		}
		var tests = []testcase{
			{name: "upsample_2x_aligned", inShape: []int64{2, 4, 8, 8}, outShape: []int64{2, 4, 16, 16}},
			{name: "upsample_2x_odd_inW", inShape: []int64{2, 3, 7, 9}, outShape: []int64{2, 3, 14, 18}},
			{name: "upsample_4x_aligned", inShape: []int64{1, 4, 8, 8}, outShape: []int64{1, 4, 32, 32}},
			{name: "upsample_4x_odd_inW", inShape: []int64{2, 3, 5, 7}, outShape: []int64{2, 3, 20, 28}},
			{name: "identity_1x_odd", inShape: []int64{2, 3, 7, 11}, outShape: []int64{2, 3, 7, 11}},
			{name: "general_non_int_up", inShape: []int64{2, 3, 13, 17}, outShape: []int64{2, 3, 29, 37}},
			{name: "general_downsample", inShape: []int64{2, 3, 17, 19}, outShape: []int64{2, 3, 7, 11}},
			{name: "tail_outW_1", inShape: []int64{1, 2, 3, 3}, outShape: []int64{1, 2, 5, 1}},
			{name: "tail_outW_3", inShape: []int64{1, 2, 2, 2}, outShape: []int64{1, 2, 3, 3}},
		}
		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				var (
					inCount = tc.inShape[0] * tc.inShape[1] * tc.inShape[2] * tc.inShape[3]
					inData  = attentionValues(inCount, 502, 2.0)
				)
				for i := range inData {
					inData[i] = Float16ToFloat32(Float32ToFloat16(inData[i]))
				}
				var (
					inF16  = uploadFloat16(t, dev, tc.inShape, inData)
					outF16 = requireTensorWithDType(t, dev, Float16, tc.outShape...)
					inF32  = requireTensor(t, dev, tc.inShape...)
					outF32 = requireTensor(t, dev, tc.outShape...)
				)
				requireError(t, inF32.Upload(inData), nil)

				var scope = requireScope(t, dev)
				requireError(t, scope.ResizeNearest2D(inF16, outF16), nil)
				requireError(t, scope.ResizeNearest2D(inF32, outF32), nil)
				requireError(t, scope.Submit(ctx), nil)
				requireError(t, scope.Wait(ctx), nil)

				var (
					gotF16 = downloadFloat16(t, outF16)
					want   = make([]float32, len(gotF16))
				)
				requireError(t, outF32.DownloadInto(want), nil)
				assertFloat16Close(t, tc.name, gotF16, want, 0)
			})
		}
	})
}
