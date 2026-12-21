//go:build darwin && arm64 && cgo && metal && !purego

package gpu

import (
	"context"
	"fmt"
	"math"
	"testing"
	"time"
)

func Benchmark_BufferAllocFreeChurnMetal(b *testing.B) {
	type benchCase struct {
		name  string
		dtype DType
		shape []int64
	}
	var cases = []benchCase{
		{name: "F32_4KB", dtype: Float32, shape: []int64{1024}},
		{name: "F32_64KB", dtype: Float32, shape: []int64{16384}},
		{name: "F32_1MB", dtype: Float32, shape: []int64{262144}},
		{name: "F16_1MB", dtype: Float16, shape: []int64{524288}},
		{name: "F32_4MB", dtype: Float32, shape: []int64{1048576}},
	}
	var device = requireMetalDevice(b)
	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			b.ResetTimer()
			for range b.N {
				var (
					tensor *Tensor
					err    error
				)
				if tensor, err = device.NewTensorWithDType(tc.shape, tc.dtype); err != nil {
					b.Fatalf("NewTensorWithDType: %v", err)
				}
				if err = tensor.Close(); err != nil {
					b.Fatalf("Close: %v", err)
				}
			}
		})
	}
}

func Benchmark_BatchedMatMulGEMVMetal(b *testing.B) {
	type benchCase struct {
		name       string
		leftShape  []int64
		rightShape []int64
		dstShape   []int64
		rightT     bool
		dtype      DType
	}
	var cases = []benchCase{
		{
			name:       "NN_1x6x1x64_x_1x6x64x512/F32",
			leftShape:  []int64{1, 6, 1, 64},
			rightShape: []int64{1, 6, 64, 512},
			dstShape:   []int64{1, 6, 1, 512},
			rightT:     false,
			dtype:      Float32,
		},
		{
			name:       "NN_1x6x1x64_x_1x6x64x512/F16",
			leftShape:  []int64{1, 6, 1, 64},
			rightShape: []int64{1, 6, 64, 512},
			dstShape:   []int64{1, 6, 1, 512},
			rightT:     false,
			dtype:      Float16,
		},
		{
			name:       "NT_1x6x1x64_x_1x6x512x64/F32",
			leftShape:  []int64{1, 6, 1, 64},
			rightShape: []int64{1, 6, 512, 64},
			dstShape:   []int64{1, 6, 1, 512},
			rightT:     true,
			dtype:      Float32,
		},
		{
			name:       "NT_1x6x1x64_x_1x6x512x64/F16",
			leftShape:  []int64{1, 6, 1, 64},
			rightShape: []int64{1, 6, 512, 64},
			dstShape:   []int64{1, 6, 1, 512},
			rightT:     true,
			dtype:      Float16,
		},
		{
			name:       "NT_1x12x1x64_x_1x12x1024x64/F32",
			leftShape:  []int64{1, 12, 1, 64},
			rightShape: []int64{1, 12, 1024, 64},
			dstShape:   []int64{1, 12, 1, 1024},
			rightT:     true,
			dtype:      Float32,
		},
		{
			name:       "NN_1x12x1x1024_x_1x12x1024x64/F32",
			leftShape:  []int64{1, 12, 1, 1024},
			rightShape: []int64{1, 12, 1024, 64},
			dstShape:   []int64{1, 12, 1, 64},
			rightT:     false,
			dtype:      Float32,
		},
	}
	var (
		device = requireMetalDevice(b)
		ctx    = context.Background()
	)
	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			var (
				leftCount  = productInt64(tc.leftShape)
				rightCount = productInt64(tc.rightShape)
				leftData   = make([]float32, leftCount)
				rightData  = make([]float32, rightCount)
				left       *Tensor
				right      *Tensor
				dst        *Tensor
				err        error
			)
			for i := range leftData {
				leftData[i] = float32((i%17)-8) * 0.05
			}
			for i := range rightData {
				rightData[i] = float32((i%13)-6) * 0.05
			}
			if tc.dtype == Float16 {
				left = uploadFloat16Bench(b, device, tc.leftShape, leftData)
				right = uploadFloat16Bench(b, device, tc.rightShape, rightData)
				dst = requireTensorWithDType(b, device, Float16, tc.dstShape...)
			} else {
				left = requireTensor(b, device, tc.leftShape...)
				right = requireTensor(b, device, tc.rightShape...)
				dst = requireTensor(b, device, tc.dstShape...)
				requireError(b, left.Upload(leftData), nil)
				requireError(b, right.Upload(rightData), nil)
			}

			runOnce := func() (elapsed time.Duration) {
				var (
					start = time.Now()
					scope *Scope
				)
				if scope, err = device.NewScope(); err != nil {
					b.Fatalf("NewScope: %v", err)
				}
				defer scope.Close()
				for range 8 {
					if tc.rightT {
						requireError(b, scope.BatchedMatMulRightTranspose(left, right, dst), nil)
					} else {
						requireError(b, scope.BatchedMatMul(left, right, dst), nil)
					}
				}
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

func Benchmark_SDPAMetal(b *testing.B) {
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
		{name: "Whisper_1x6x64x64_NoMask/F32", batch: 1, heads: 6, seqQ: 64, seqK: 64, headDim: 64, withMask: false, dtype: Float32},
		{name: "Whisper_1x6x64x64_NoMask/F16", batch: 1, heads: 6, seqQ: 64, seqK: 64, headDim: 64, withMask: false, dtype: Float16},
		{name: "Decode_1x6x1x64_K512/F32", batch: 1, heads: 6, seqQ: 1, seqK: 512, headDim: 64, withMask: false, dtype: Float32},
		{name: "Decode_1x6x1x64_K512/F16", batch: 1, heads: 6, seqQ: 1, seqK: 512, headDim: 64, withMask: false, dtype: Float16},
	}
	var (
		device = requireMetalDevice(b)
		ctx    = context.Background()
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
				for qi := range tc.seqQ {
					for ki := range tc.seqK {
						if ki > qi {
							maskData[qi*tc.seqK+ki] = -1e4
						}
					}
				}
			}
			if tc.dtype == Float16 {
				q = uploadFloat16Bench(b, device, []int64{tc.batch, tc.heads, tc.seqQ, tc.headDim}, qData)
				k = uploadFloat16Bench(b, device, []int64{tc.batch, tc.heads, tc.seqK, tc.headDim}, kData)
				v = uploadFloat16Bench(b, device, []int64{tc.batch, tc.heads, tc.seqK, tc.headDim}, vData)
				out = requireTensorWithDType(b, device, Float16, tc.batch, tc.heads, tc.seqQ, tc.headDim)
				if tc.withMask {
					mask = uploadFloat16Bench(b, device, []int64{tc.batch, 1, tc.seqQ, tc.seqK}, maskData)
				}
			} else {
				q = requireTensor(b, device, tc.batch, tc.heads, tc.seqQ, tc.headDim)
				k = requireTensor(b, device, tc.batch, tc.heads, tc.seqK, tc.headDim)
				v = requireTensor(b, device, tc.batch, tc.heads, tc.seqK, tc.headDim)
				out = requireTensor(b, device, tc.batch, tc.heads, tc.seqQ, tc.headDim)
				requireError(b, q.Upload(qData), nil)
				requireError(b, k.Upload(kData), nil)
				requireError(b, v.Upload(vData), nil)
				if tc.withMask {
					mask = requireTensor(b, device, tc.batch, 1, tc.seqQ, tc.seqK)
					requireError(b, mask.Upload(maskData), nil)
				}
			}

			runOnce := func() (elapsed time.Duration) {
				var (
					start = time.Now()
					scope *Scope
				)
				if scope, err = device.NewScope(); err != nil {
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

func Benchmark_ScopeMixedCopyGatherKVComputeMetal(b *testing.B) {
	const (
		layers   = 8
		vocab    = 256
		dim      = 256
		kvHeads  = 4
		headDim  = 64
		capacity = 64
	)
	var (
		device = requireMetalDevice(b)
		ctx    = context.Background()
		table  = requireTensor(b, device, vocab, dim)
		rowOut = requireTensor(b, device, 1, dim)
		copyA  = requireTensor(b, device, 1, dim)
		copyB  = requireTensor(b, device, 1, dim)
		keys   = requireTensor(b, device, 1, kvHeads, headDim)
		values = requireTensor(b, device, 1, kvHeads, headDim)
		caches = make([]*KVCache, layers)
		rows   = []int64{7}
		err    error
	)
	var tableData = make([]float32, vocab*dim)
	for i := range tableData {
		tableData[i] = float32((i%23)-11) * 0.05
	}
	requireError(b, table.Upload(tableData), nil)
	requireError(b, keys.Upload(tableData[:kvHeads*headDim]), nil)
	requireError(b, values.Upload(tableData[kvHeads*headDim:2*kvHeads*headDim]), nil)
	for i := range caches {
		if caches[i], err = NewKVCacheWithDType(device, capacity, kvHeads, headDim, Float32); err != nil {
			b.Fatalf("NewKVCacheWithDType %d: %v", i, err)
		}
		var c = caches[i]
		b.Cleanup(func() { requireError(b, c.Close(), nil) })
	}

	var updates = make([]*KVAppend, layers)
	runOnce := func() (elapsed time.Duration) {
		var (
			start = time.Now()
			scope *Scope
		)
		if scope, err = device.NewScope(); err != nil {
			b.Fatalf("NewScope: %v", err)
		}
		defer scope.Close()
		for i := range layers {
			requireError(b, scope.GatherRows(table, rows, rowOut), nil)
			requireError(b, scope.Scale(rowOut, copyA, 1.05), nil)
			requireError(b, scope.Copy(copyA, copyB), nil)
			requireError(b, scope.Add(copyB, rowOut, copyA), nil)
			if updates[i], err = scope.AppendKV(caches[i], keys, values, 0); err != nil {
				b.Fatalf("AppendKV %d: %v", i, err)
			}
		}
		requireError(b, scope.Submit(ctx), nil)
		requireError(b, scope.Wait(ctx), nil)
		requireError(b, scope.Close(), nil)
		for i, upd := range updates {
			requireError(b, upd.Close(), nil)
			updates[i] = nil
		}
		return time.Since(start)
	}
	_ = runOnce()
	var total time.Duration
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		total += runOnce()
	}
	b.StopTimer()
	b.ReportMetric(float64(total.Nanoseconds())/float64(b.N)/1e6, "ms/op")
	b.ReportMetric(float64(layers), "layers/op")
}

func uploadFloat16Bench(b *testing.B, device *Device, shape []int64, values []float32) (out *Tensor) {
	b.Helper()
	var (
		bits = make([]uint16, len(values))
		i    int
		v    float32
	)
	for i, v = range values {
		bits[i] = Float32ToFloat16(v)
	}
	out = requireTensorWithDType(b, device, Float16, shape...)
	requireError(b, out.UploadBits(bits), nil)
	return out
}

func productInt64(shape []int64) (out int64) {
	out = 1
	for _, d := range shape {
		out *= d
	}
	if out <= 0 {
		panic(fmt.Sprintf("invalid shape %v", shape))
	}
	return out
}
