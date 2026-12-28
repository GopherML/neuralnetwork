//go:build darwin && arm64 && cgo && metal && !purego

package gpu

import (
	"context"
	"fmt"
	"testing"
)

func BenchmarkGridSample2D(b *testing.B) {
	type shapeCase struct {
		name                              string
		batch, channels, inH, inW, oH, oW int64
	}
	var cases = []shapeCase{
		{name: "RFDETR_8x32_36x36_to_300x4", batch: 8, channels: 32, inH: 36, inW: 36, oH: 300, oW: 4},
		{name: "RFDETR_8x32_72x72_to_1296x4", batch: 8, channels: 32, inH: 72, inW: 72, oH: 1296, oW: 4},
	}

	const batchDispatches = 16
	for _, tc := range cases {
		for _, dtype := range []DType{Float32, Float16} {
			b.Run(fmt.Sprintf("%s/%s", tc.name, dtype.String()), func(b *testing.B) {
				var (
					dev       = requireMetalDevice(b)
					ctx       = context.Background()
					inCount   = tc.batch * tc.channels * tc.inH * tc.inW
					gridCount = tc.batch * tc.oH * tc.oW * 2
					inVals    = attentionValues(inCount, 3601, 2.0)
					gridVals  = attentionValues(gridCount, 3602, 1.0)
					inT       *Tensor
					gridT     *Tensor
					dstT      = requireTensorWithDType(b, dev, dtype, tc.batch, tc.channels, tc.oH, tc.oW)
				)
				if dtype == Float16 {
					inT = uploadFloat16Bench(b, dev, []int64{tc.batch, tc.channels, tc.inH, tc.inW}, inVals)
					gridT = uploadFloat16Bench(b, dev, []int64{tc.batch, tc.oH, tc.oW, 2}, gridVals)
				} else {
					inT = requireTensorWithDType(b, dev, Float32, tc.batch, tc.channels, tc.inH, tc.inW)
					gridT = requireTensorWithDType(b, dev, Float32, tc.batch, tc.oH, tc.oW, 2)
					requireError(b, inT.Upload(inVals), nil)
					requireError(b, gridT.Upload(gridVals), nil)
				}
				defer inT.Close()
				defer gridT.Close()
				defer dstT.Close()

				runOnce := func() {
					var scope, err = dev.NewScope()
					requireError(b, err, nil)
					for range batchDispatches {
						requireError(b, scope.GridSample2D(inT, gridT, dstT, GridSampleBilinear, GridSamplePadZeros, false), nil)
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
				b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N*batchDispatches), "ns/dispatch")
			})
		}
	}
}

func BenchmarkTopK(b *testing.B) {
	type shapeCase struct {
		name string
		n    int64
		k    int
	}
	var cases = []shapeCase{
		{name: "RFDETR_N1296_K300", n: 1296, k: 300},
		{name: "RFDETR_N5184_K300", n: 5184, k: 300},
		{name: "RFDETR_N27300_K300", n: 27300, k: 300},
	}

	const batchDispatches = 16
	for _, tc := range cases {
		for _, dtype := range []DType{Float32, Float16} {
			b.Run(fmt.Sprintf("%s/%s", tc.name, dtype.String()), func(b *testing.B) {
				var (
					dev    = requireMetalDevice(b)
					ctx    = context.Background()
					values = attentionValues(tc.n, 3603, 5.0)
					inT    *Tensor
					valT   = requireTensorWithDType(b, dev, dtype, 1, int64(tc.k))
					idxT   = requireTensorWithDType(b, dev, Int32, 1, int64(tc.k))
				)
				if dtype == Float16 {
					inT = uploadFloat16Bench(b, dev, []int64{1, tc.n}, values)
				} else {
					inT = requireTensorWithDType(b, dev, Float32, 1, tc.n)
					requireError(b, inT.Upload(values), nil)
				}
				defer inT.Close()
				defer valT.Close()
				defer idxT.Close()

				runOnce := func() {
					var scope, err = dev.NewScope()
					requireError(b, err, nil)
					for range batchDispatches {
						requireError(b, scope.TopK(inT, valT, idxT, 1, tc.k, true, true), nil)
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
				b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N*batchDispatches), "ns/dispatch")
			})
		}
	}
}

func BenchmarkGatherElements(b *testing.B) {
	type shapeCase struct {
		name string
		n    int64
		k    int64
		d    int64
	}
	var cases = []shapeCase{
		{name: "RFDETR_1x1296x256_to_300", n: 1296, k: 300, d: 256},
		{name: "RFDETR_1x5184x256_to_300", n: 5184, k: 300, d: 256},
	}

	const batchDispatches = 16
	for _, tc := range cases {
		for _, dtype := range []DType{Float32, Float16} {
			b.Run(fmt.Sprintf("%s/%s", tc.name, dtype.String()), func(b *testing.B) {
				var (
					dev     = requireMetalDevice(b)
					ctx     = context.Background()
					data    = attentionValues(tc.n*tc.d, 3604, 2.0)
					idxData = make([]int32, tc.k*tc.d)
					dataT   *Tensor
					idxT    = requireTensorWithDType(b, dev, Int32, 1, tc.k, tc.d)
					dstT    = requireTensorWithDType(b, dev, dtype, 1, tc.k, tc.d)
				)
				for i := range idxData {
					idxData[i] = int32((i * 13) % int(tc.n))
				}
				if dtype == Float16 {
					dataT = uploadFloat16Bench(b, dev, []int64{1, tc.n, tc.d}, data)
				} else {
					dataT = requireTensorWithDType(b, dev, Float32, 1, tc.n, tc.d)
					requireError(b, dataT.Upload(data), nil)
				}
				requireError(b, idxT.UploadInt32(idxData), nil)
				defer dataT.Close()
				defer idxT.Close()
				defer dstT.Close()

				runOnce := func() {
					var scope, err = dev.NewScope()
					requireError(b, err, nil)
					for range batchDispatches {
						requireError(b, scope.GatherElements(dataT, idxT, dstT, 1), nil)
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
				b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N*batchDispatches), "ns/dispatch")
			})
		}
	}
}
