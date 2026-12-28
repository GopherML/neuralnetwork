//go:build darwin && arm64 && cgo && metal && !purego

package gpu

import (
	"context"
	"fmt"
	"testing"
)

func Benchmark_V035_DynamicQuantizeMetal(b *testing.B) {
	type shapeCase struct {
		name  string
		shape []int64
		count int64
	}
	var cases = []shapeCase{
		{name: "MiniLM_1x8x384", shape: []int64{1, 8, 384}, count: 3072},
		{name: "ResNet50_1x64x56x56", shape: []int64{1, 64, 56, 56}, count: 200704},
		{name: "ResNet50_1x256x56x56", shape: []int64{1, 256, 56, 56}, count: 802816},
	}

	const batch = 16
	for _, tc := range cases {
		for _, dstDType := range []DType{Float32, Float16} {
			b.Run(fmt.Sprintf("%s/%s", tc.name, dstDType.String()), func(b *testing.B) {
				var (
					dev    = requireMetalDevice(b)
					ctx    = context.Background()
					input  = requireTensorWithDType(b, dev, Float32, tc.shape...)
					dst    = requireTensorWithDType(b, dev, dstDType, tc.shape...)
					scale  = requireTensorWithDType(b, dev, Float32, 1)
					values = attentionValues(tc.count, 3501, 2.0)
				)
				defer input.Close()
				defer dst.Close()
				defer scale.Close()
				requireError(b, input.Upload(values), nil)

				runOnce := func() {
					var scope, err = dev.NewScope()
					requireError(b, err, nil)
					for range batch {
						requireError(b, scope.DynamicQuantize(input, dst, scale), nil)
					}
					requireError(b, scope.Submit(ctx), nil)
					requireError(b, scope.Wait(ctx), nil)
					requireError(b, scope.Close(), nil)
				}
				for range 3 {
					runOnce()
				}
				b.ResetTimer()
				for b.Loop() {
					runOnce()
				}
				b.StopTimer()
				b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N*batch), "ns/dispatch")
			})
		}
	}
}

func Benchmark_V035_ErfMetal(b *testing.B) {
	type shapeCase struct {
		name  string
		shape []int64
		count int64
	}
	var cases = []shapeCase{
		{name: "ViT_1x197x3072", shape: []int64{1, 197, 3072}, count: 605184},
		{name: "Whisper_1x1500x1536", shape: []int64{1, 1500, 1536}, count: 2304000},
	}

	const batch = 16
	for _, tc := range cases {
		for _, dtype := range []DType{Float32, Float16} {
			b.Run(fmt.Sprintf("%s/%s", tc.name, dtype.String()), func(b *testing.B) {
				var (
					dev    = requireMetalDevice(b)
					ctx    = context.Background()
					input  *Tensor
					dst    = requireTensorWithDType(b, dev, dtype, tc.shape...)
					values = attentionValues(tc.count, 3502, 1.5)
				)
				if dtype == Float16 {
					input = uploadFloat16Bench(b, dev, tc.shape, values)
				} else {
					input = requireTensorWithDType(b, dev, dtype, tc.shape...)
					requireError(b, input.Upload(values), nil)
				}
				defer input.Close()
				defer dst.Close()

				runOnce := func() {
					var scope, err = dev.NewScope()
					requireError(b, err, nil)
					for range batch {
						requireError(b, scope.Erf(input, dst), nil)
					}
					requireError(b, scope.Submit(ctx), nil)
					requireError(b, scope.Wait(ctx), nil)
					requireError(b, scope.Close(), nil)
				}
				for range 3 {
					runOnce()
				}
				b.ResetTimer()
				for b.Loop() {
					runOnce()
				}
				b.StopTimer()
				b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N*batch), "ns/dispatch")
			})
		}
	}
}

func Benchmark_V035_LayerNormChannelFirstMetal(b *testing.B) {
	type shapeCase struct {
		name     string
		batch    int64
		channels int64
		height   int64
		width    int64
	}
	var cases = []shapeCase{
		{name: "1x96x56x56", batch: 1, channels: 96, height: 56, width: 56},
		{name: "1x192x28x28", batch: 1, channels: 192, height: 28, width: 28},
		{name: "1x384x14x14", batch: 1, channels: 384, height: 14, width: 14},
	}

	const repeats = 16
	for _, tc := range cases {
		for _, dtype := range []DType{Float32, Float16} {
			b.Run(fmt.Sprintf("%s/%s", tc.name, dtype.String()), func(b *testing.B) {
				var (
					dev    = requireMetalDevice(b)
					ctx    = context.Background()
					count  = tc.batch * tc.channels * tc.height * tc.width
					input  *Tensor
					dst    = requireTensorWithDType(b, dev, dtype, tc.batch, tc.channels, tc.height, tc.width)
					weight *Tensor
					bias   *Tensor
					inVals = attentionValues(count, 3503, 1.0)
					wVals  = attentionValues(tc.channels, 3504, 1.0)
					bVals  = attentionValues(tc.channels, 3505, 0.25)
				)
				if dtype == Float16 {
					input = uploadFloat16Bench(b, dev, []int64{tc.batch, tc.channels, tc.height, tc.width}, inVals)
					weight = uploadFloat16Bench(b, dev, []int64{tc.channels}, wVals)
					bias = uploadFloat16Bench(b, dev, []int64{tc.channels}, bVals)
				} else {
					input = requireTensorWithDType(b, dev, dtype, tc.batch, tc.channels, tc.height, tc.width)
					weight = requireTensorWithDType(b, dev, dtype, tc.channels)
					bias = requireTensorWithDType(b, dev, dtype, tc.channels)
					requireError(b, input.Upload(inVals), nil)
					requireError(b, weight.Upload(wVals), nil)
					requireError(b, bias.Upload(bVals), nil)
				}
				defer input.Close()
				defer dst.Close()
				defer weight.Close()
				defer bias.Close()

				runOnce := func() {
					var scope, err = dev.NewScope()
					requireError(b, err, nil)
					for range repeats {
						requireError(b, scope.LayerNormChannelFirst(input, weight, bias, dst, 1e-5), nil)
					}
					requireError(b, scope.Submit(ctx), nil)
					requireError(b, scope.Wait(ctx), nil)
					requireError(b, scope.Close(), nil)
				}
				for range 3 {
					runOnce()
				}
				b.ResetTimer()
				for b.Loop() {
					runOnce()
				}
				b.StopTimer()
				b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N*repeats), "ns/dispatch")
			})
		}
	}
}

func Benchmark_V035_PadMetal(b *testing.B) {
	type padCase struct {
		name     string
		inShape  []int64
		outShape []int64
		pads     []int64
		mode     PadMode
	}
	var cases = []padCase{
		{
			name:     "SileroVAD_1x512_Reflect",
			inShape:  []int64{1, 512},
			outShape: []int64{1, 640},
			pads:     []int64{0, 64, 0, 64},
			mode:     PadModeReflect,
		},
		{
			name:     "NCHW_1x64x56x56_Constant",
			inShape:  []int64{1, 64, 56, 56},
			outShape: []int64{1, 64, 58, 58},
			pads:     []int64{0, 0, 1, 1, 0, 0, 1, 1},
			mode:     PadModeConstant,
		},
	}

	const repeats = 16
	for _, tc := range cases {
		for _, dtype := range []DType{Float32, Float16} {
			b.Run(fmt.Sprintf("%s/%s", tc.name, dtype.String()), func(b *testing.B) {
				var (
					dev           = requireMetalDevice(b)
					ctx           = context.Background()
					inCount int64 = 1
				)
				for _, d := range tc.inShape {
					inCount *= d
				}
				var (
					values = attentionValues(inCount, 3506, 1.0)
					src    *Tensor
					dst    = requireTensorWithDType(b, dev, dtype, tc.outShape...)
				)
				if dtype == Float16 {
					src = uploadFloat16Bench(b, dev, tc.inShape, values)
				} else {
					src = requireTensorWithDType(b, dev, dtype, tc.inShape...)
					requireError(b, src.Upload(values), nil)
				}
				defer src.Close()
				defer dst.Close()

				runOnce := func() {
					var scope, err = dev.NewScope()
					requireError(b, err, nil)
					for range repeats {
						requireError(b, scope.Pad(dst, src, tc.pads, tc.mode, 0), nil)
					}
					requireError(b, scope.Submit(ctx), nil)
					requireError(b, scope.Wait(ctx), nil)
					requireError(b, scope.Close(), nil)
				}
				for range 3 {
					runOnce()
				}
				b.ResetTimer()
				for b.Loop() {
					runOnce()
				}
				b.StopTimer()
				b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N*repeats), "ns/dispatch")
			})
		}
	}
}
