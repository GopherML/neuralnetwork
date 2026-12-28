//go:build darwin && arm64 && cgo && metal && !purego

package gpu

import (
	"context"
	"fmt"
	"testing"
	"time"
)

// BenchmarkMetalResizeBilinear2DFP16vsFP32 compares FP32 vs vectorized half4
// FP16 ResizeBilinear2D on DepthAnything and SegFormer upsampling shapes using
// coalesced resident batches (10 dispatches/scope).
func BenchmarkMetalResizeBilinear2DFP16vsFP32(b *testing.B) {
	const dispatchesPerScope = 10

	type resizeCase struct {
		name         string
		inShape      []int64
		outShape     []int64
		alignCorners bool
	}
	var cases = []resizeCase{
		{
			name:         "SegFormer_1x64x128x128_to_512x512_4x",
			inShape:      []int64{1, 64, 128, 128},
			outShape:     []int64{1, 64, 512, 512},
			alignCorners: false,
		},
		{
			name:         "DepthAnything_1x256x37x37_to_74x74_2x",
			inShape:      []int64{1, 256, 37, 37},
			outShape:     []int64{1, 256, 74, 74},
			alignCorners: false,
		},
		{
			name:         "DepthAnything_1x64x148x148_to_518x518_gen",
			inShape:      []int64{1, 64, 148, 148},
			outShape:     []int64{1, 64, 518, 518},
			alignCorners: false,
		},
		{
			name:         "SegFormer_1x256x64x64_to_128x128_align",
			inShape:      []int64{1, 256, 64, 64},
			outShape:     []int64{1, 256, 128, 128},
			alignCorners: true,
		},
	}

	for _, tc := range cases {
		for _, dtype := range []DType{Float32, Float16} {
			b.Run(fmt.Sprintf("%s/%s", tc.name, dtype), func(b *testing.B) {
				var (
					dev   = requireMetalDevice(b)
					ctx   = context.Background()
					inT   = requireTensorWithDType(b, dev, dtype, tc.inShape...)
					outT  = requireTensorWithDType(b, dev, dtype, tc.outShape...)
					count = int64(inT.state.storage.count)
					bytes = float64(inT.Bytes() + outT.Bytes())
				)
				requireError(b, inT.UploadFloat32As(attentionValues(count, 612, 1)), nil)
				runBatch := func() (elapsed time.Duration) {
					var (
						start    = time.Now()
						scope, e = dev.NewScope()
					)
					requireError(b, e, nil)
					defer scope.Close()
					for range dispatchesPerScope {
						requireError(b, scope.ResizeBilinear2D(outT, inT, tc.alignCorners), nil)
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
