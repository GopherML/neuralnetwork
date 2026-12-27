//go:build darwin && arm64 && cgo && metal && !purego

package gpu

import (
	"context"
	"fmt"
	"testing"
	"time"
)

// Benchmark_VisionFP16Vec4Metal compares FP32 vs FP16 MaxPool2D and
// ResizeNearest2D on realistic YOLO, SegFormer, DepthAnything, and ResNet
// feature map shapes using coalesced resident batches (10 dispatches/scope).
func Benchmark_VisionFP16Vec4Metal(b *testing.B) {
	const dispatchesPerScope = 10

	type poolCase struct {
		name  string
		shape []int64
		cfg   Pool2DConfig
	}
	var poolCases = []poolCase{
		{
			name:  "ResNet50_32x64x56x56_k3s2p1",
			shape: []int64{32, 64, 56, 56},
			cfg:   Pool2DConfig{Kernel: [2]int64{3, 3}, Strides: [2]int64{2, 2}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}},
		},
		{
			name:  "YOLO_SPPF_8x256x40x40_k5s1p2",
			shape: []int64{8, 256, 40, 40},
			cfg:   Pool2DConfig{Kernel: [2]int64{5, 5}, Strides: [2]int64{1, 1}, Pads: [4]int64{2, 2, 2, 2}, Dilations: [2]int64{1, 1}},
		},
		{
			name:  "SegFormer_4x64x128x128_k3s2p1",
			shape: []int64{4, 64, 128, 128},
			cfg:   Pool2DConfig{Kernel: [2]int64{3, 3}, Strides: [2]int64{2, 2}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}},
		},
		{
			name:  "DepthAnything_1x256x128x128_k2s2",
			shape: []int64{1, 256, 128, 128},
			cfg:   Pool2DConfig{Kernel: [2]int64{2, 2}, Strides: [2]int64{2, 2}, Dilations: [2]int64{1, 1}},
		},
	}

	for _, tc := range poolCases {
		var outShape, err = Pool2DShape(tc.shape, tc.cfg)
		requireError(b, err, nil)
		for _, dtype := range []DType{Float32, Float16} {
			b.Run(fmt.Sprintf("MaxPool2D/%s/%s", tc.name, dtype), func(b *testing.B) {
				var (
					dev   = requireMetalDevice(b)
					ctx   = context.Background()
					inT   = requireTensorWithDType(b, dev, dtype, tc.shape...)
					outT  = requireTensorWithDType(b, dev, dtype, outShape...)
					count = int64(inT.state.storage.count)
					bytes = float64(inT.Bytes() + outT.Bytes())
				)
				requireError(b, inT.UploadFloat32As(attentionValues(count, 411, 1)), nil)
				runBatch := func() (elapsed time.Duration) {
					var (
						start    = time.Now()
						scope, e = dev.NewScope()
					)
					requireError(b, e, nil)
					defer scope.Close()
					for range dispatchesPerScope {
						requireError(b, scope.MaxPool2D(inT, outT, tc.cfg), nil)
					}
					requireError(b, scope.Submit(ctx), nil)
					requireError(b, scope.Wait(ctx), nil)
					requireError(b, scope.Close(), nil)
					return time.Since(start)
				}
				for range 2 {
					runBatch()
				}
				var total time.Duration
				b.ReportAllocs()
				b.ResetTimer()
				for b.Loop() {
					total += runBatch()
				}
				b.StopTimer()
				var (
					usPerDisp = float64(total.Nanoseconds()) / float64(b.N*dispatchesPerScope) / 1e3
					gbPerSec  = (bytes / 1e9) / (usPerDisp / 1e6)
				)
				b.ReportMetric(usPerDisp, "us/disp")
				b.ReportMetric(gbPerSec, "GB/s")
			})
		}
	}

	type resizeCase struct {
		name     string
		inShape  []int64
		outShape []int64
	}
	var resizeCases = []resizeCase{
		{
			name:     "YOLO_FPN_8x128x40x40_to_80x80",
			inShape:  []int64{8, 128, 40, 40},
			outShape: []int64{8, 128, 80, 80},
		},
		{
			name:     "SegFormer_1x256x64x64_to_256x256",
			inShape:  []int64{1, 256, 64, 64},
			outShape: []int64{1, 256, 256, 256},
		},
		{
			name:     "DepthAnything_1x256x64x64_to_128x128",
			inShape:  []int64{1, 256, 64, 64},
			outShape: []int64{1, 256, 128, 128},
		},
		{
			name:     "General_4x64x50x50_to_80x80",
			inShape:  []int64{4, 64, 50, 50},
			outShape: []int64{4, 64, 80, 80},
		},
	}

	for _, tc := range resizeCases {
		for _, dtype := range []DType{Float32, Float16} {
			b.Run(fmt.Sprintf("ResizeNearest2D/%s/%s", tc.name, dtype), func(b *testing.B) {
				var (
					dev   = requireMetalDevice(b)
					ctx   = context.Background()
					inT   = requireTensorWithDType(b, dev, dtype, tc.inShape...)
					outT  = requireTensorWithDType(b, dev, dtype, tc.outShape...)
					count = int64(inT.state.storage.count)
					bytes = float64(inT.Bytes() + outT.Bytes())
				)
				requireError(b, inT.UploadFloat32As(attentionValues(count, 412, 1)), nil)
				runBatch := func() (elapsed time.Duration) {
					var (
						start    = time.Now()
						scope, e = dev.NewScope()
					)
					requireError(b, e, nil)
					defer scope.Close()
					for range dispatchesPerScope {
						requireError(b, scope.ResizeNearest2D(inT, outT), nil)
					}
					requireError(b, scope.Submit(ctx), nil)
					requireError(b, scope.Wait(ctx), nil)
					requireError(b, scope.Close(), nil)
					return time.Since(start)
				}
				for range 2 {
					runBatch()
				}
				var total time.Duration
				b.ReportAllocs()
				b.ResetTimer()
				for b.Loop() {
					total += runBatch()
				}
				b.StopTimer()
				var (
					usPerDisp = float64(total.Nanoseconds()) / float64(b.N*dispatchesPerScope) / 1e3
					gbPerSec  = (bytes / 1e9) / (usPerDisp / 1e6)
				)
				b.ReportMetric(usPerDisp, "us/disp")
				b.ReportMetric(gbPerSec, "GB/s")
			})
		}
	}
}
