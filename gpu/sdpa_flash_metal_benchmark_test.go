//go:build darwin && arm64 && cgo && metal && !purego

package gpu

import (
	"context"
	"math"
	"testing"
	"time"
)

func Benchmark_SDPAFlashMetal(b *testing.B) {
	type benchCase struct {
		name     string
		batch    int64
		heads    int64
		seqQ     int64
		seqK     int64
		headDim  int64
		withMask bool
		dtype    DType
	}
	var cases = []benchCase{
		{name: "ViT_1x12x197x64_NoMask/F32", batch: 1, heads: 12, seqQ: 197, seqK: 197, headDim: 64, withMask: false, dtype: Float32},
		{name: "ViT_1x12x197x64_NoMask/F16", batch: 1, heads: 12, seqQ: 197, seqK: 197, headDim: 64, withMask: false, dtype: Float16},
		{name: "ViT_1x12x197x64_Masked/F32", batch: 1, heads: 12, seqQ: 197, seqK: 197, headDim: 64, withMask: true, dtype: Float32},
		{name: "ViT_1x12x197x64_Masked/F16", batch: 1, heads: 12, seqQ: 197, seqK: 197, headDim: 64, withMask: true, dtype: Float16},
		{name: "CLIP_2x8x77x64_Masked/F32", batch: 2, heads: 8, seqQ: 77, seqK: 77, headDim: 64, withMask: true, dtype: Float32},
		{name: "CLIP_2x8x77x64_Masked/F16", batch: 2, heads: 8, seqQ: 77, seqK: 77, headDim: 64, withMask: true, dtype: Float16},
		{name: "DepthAnything_1x6x1370x64_NoMask/F32", batch: 1, heads: 6, seqQ: 1370, seqK: 1370, headDim: 64, withMask: false, dtype: Float32},
		{name: "DepthAnything_1x6x1370x64_NoMask/F16", batch: 1, heads: 6, seqQ: 1370, seqK: 1370, headDim: 64, withMask: false, dtype: Float16},
		{name: "Whisper_1x6x1500x64_NoMask/F32", batch: 1, heads: 6, seqQ: 1500, seqK: 1500, headDim: 64, withMask: false, dtype: Float32},
		{name: "Whisper_1x6x1500x64_NoMask/F16", batch: 1, heads: 6, seqQ: 1500, seqK: 1500, headDim: 64, withMask: false, dtype: Float16},
		{name: "Prefill_1x8x512x128_NoMask/F32", batch: 1, heads: 8, seqQ: 512, seqK: 512, headDim: 128, withMask: false, dtype: Float32},
		{name: "Prefill_1x8x512x128_NoMask/F16", batch: 1, heads: 8, seqQ: 512, seqK: 512, headDim: 128, withMask: false, dtype: Float16},
	}

	var (
		dev = requireMetalDevice(b)
		ctx = context.Background()
	)
	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			var (
				qCount = tc.batch * tc.heads * tc.seqQ * tc.headDim
				kCount = tc.batch * tc.heads * tc.seqK * tc.headDim
				qData  = make([]float32, qCount)
				kData  = make([]float32, kCount)
				vData  = make([]float32, kCount)
				scale  = float32(1.0 / math.Sqrt(float64(tc.headDim)))
				q      *Tensor
				k      *Tensor
				v      *Tensor
				mask   *Tensor
				out    *Tensor
				err    error
			)
			for i := range qData {
				qData[i] = float32((i%19)-9) * 0.05
			}
			for i := range kData {
				kData[i] = float32((i%17)-8) * 0.05
				vData[i] = float32((i%13)-6) * 0.05
			}
			var maskData []float32
			if tc.withMask {
				maskData = make([]float32, tc.batch*tc.seqQ*tc.seqK)
				for batchIdx := range tc.batch {
					for qi := range tc.seqQ {
						for ki := range tc.seqK {
							if ki > qi {
								maskData[(batchIdx*tc.seqQ+qi)*tc.seqK+ki] = float32(math.Inf(-1))
							}
						}
					}
				}
			}
			if tc.dtype == Float16 {
				q = uploadFloat16Bench(b, dev, []int64{tc.batch, tc.heads, tc.seqQ, tc.headDim}, qData)
				k = uploadFloat16Bench(b, dev, []int64{tc.batch, tc.heads, tc.seqK, tc.headDim}, kData)
				v = uploadFloat16Bench(b, dev, []int64{tc.batch, tc.heads, tc.seqK, tc.headDim}, vData)
				out = requireTensorWithDType(b, dev, Float16, tc.batch, tc.heads, tc.seqQ, tc.headDim)
				if tc.withMask {
					mask = uploadFloat16Bench(b, dev, []int64{tc.batch, 1, tc.seqQ, tc.seqK}, maskData)
				}
			} else {
				q = requireTensor(b, dev, tc.batch, tc.heads, tc.seqQ, tc.headDim)
				k = requireTensor(b, dev, tc.batch, tc.heads, tc.seqK, tc.headDim)
				v = requireTensor(b, dev, tc.batch, tc.heads, tc.seqK, tc.headDim)
				out = requireTensor(b, dev, tc.batch, tc.heads, tc.seqQ, tc.headDim)
				requireError(b, q.Upload(qData), nil)
				requireError(b, k.Upload(kData), nil)
				requireError(b, v.Upload(vData), nil)
				if tc.withMask {
					mask = requireTensor(b, dev, tc.batch, 1, tc.seqQ, tc.seqK)
					requireError(b, mask.Upload(maskData), nil)
				}
			}

			runOnce := func() (elapsed time.Duration) {
				var (
					start = time.Now()
					scope *Scope
				)
				if scope, err = dev.NewScope(); err != nil {
					b.Fatalf("NewScope: %v", err)
				}
				defer scope.Close()
				requireError(b, scope.ScaledDotProductAttention(q, k, v, mask, out, scale), nil)
				requireError(b, scope.Submit(ctx), nil)
				requireError(b, scope.Wait(ctx), nil)
				requireError(b, scope.Close(), nil)
				return time.Since(start)
			}
			_ = runOnce()
			var total time.Duration
			b.ResetTimer()
			for range b.N {
				total += runOnce()
			}
			b.StopTimer()
			b.ReportMetric(float64(total.Nanoseconds())/float64(b.N)/1e6, "ms/op")
		})
	}
}

func Benchmark_SDPAUnfusedMatMulWhisper1500Metal(b *testing.B) {
	type benchCase struct {
		name  string
		dtype DType
	}
	var cases = []benchCase{
		{name: "Whisper_1x6x1500x64_Unfused/F32", dtype: Float32},
		{name: "Whisper_1x6x1500x64_Unfused/F16", dtype: Float16},
	}

	var (
		dev    = requireMetalDevice(b)
		ctx    = context.Background()
		batch  = int64(1)
		heads  = int64(6)
		seqLen = int64(1500)
		dim    = int64(64)
	)
	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			var (
				count = batch * heads * seqLen * dim
				qData = make([]float32, count)
				kData = make([]float32, count)
				vData = make([]float32, count)
				q     *Tensor
				k     *Tensor
				v     *Tensor
				sBuf  *Tensor
				pBuf  *Tensor
				out   *Tensor
				err   error
			)
			for i := range qData {
				qData[i] = float32((i%19)-9) * 0.05
				kData[i] = float32((i%17)-8) * 0.05
				vData[i] = float32((i%13)-6) * 0.05
			}
			if tc.dtype == Float16 {
				q = uploadFloat16Bench(b, dev, []int64{batch, heads, seqLen, dim}, qData)
				k = uploadFloat16Bench(b, dev, []int64{batch, heads, seqLen, dim}, kData)
				v = uploadFloat16Bench(b, dev, []int64{batch, heads, seqLen, dim}, vData)
				sBuf = requireTensorWithDType(b, dev, Float16, batch, heads, seqLen, seqLen)
				pBuf = requireTensorWithDType(b, dev, Float16, batch, heads, seqLen, seqLen)
				out = requireTensorWithDType(b, dev, Float16, batch, heads, seqLen, dim)
			} else {
				q = requireTensor(b, dev, batch, heads, seqLen, dim)
				k = requireTensor(b, dev, batch, heads, seqLen, dim)
				v = requireTensor(b, dev, batch, heads, seqLen, dim)
				sBuf = requireTensor(b, dev, batch, heads, seqLen, seqLen)
				pBuf = requireTensor(b, dev, batch, heads, seqLen, seqLen)
				out = requireTensor(b, dev, batch, heads, seqLen, dim)
				requireError(b, q.Upload(qData), nil)
				requireError(b, k.Upload(kData), nil)
				requireError(b, v.Upload(vData), nil)
			}

			runOnce := func() (elapsed time.Duration) {
				var (
					start = time.Now()
					scope *Scope
				)
				if scope, err = dev.NewScope(); err != nil {
					b.Fatalf("NewScope: %v", err)
				}
				defer scope.Close()
				requireError(b, scope.BatchedMatMulRightTranspose(q, k, sBuf), nil)
				requireError(b, scope.Softmax(sBuf, pBuf), nil)
				requireError(b, scope.BatchedMatMul(pBuf, v, out), nil)
				requireError(b, scope.Submit(ctx), nil)
				requireError(b, scope.Wait(ctx), nil)
				requireError(b, scope.Close(), nil)
				return time.Since(start)
			}
			_ = runOnce()
			var total time.Duration
			b.ResetTimer()
			for range b.N {
				total += runOnce()
			}
			b.StopTimer()
			b.ReportMetric(float64(total.Nanoseconds())/float64(b.N)/1e6, "ms/op")
		})
	}
}
