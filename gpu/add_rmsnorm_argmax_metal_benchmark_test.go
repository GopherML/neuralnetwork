//go:build darwin && arm64 && cgo && metal && !purego

package gpu

import (
	"context"
	"fmt"
	"math"
	"testing"
	"time"
)

// Benchmark_AddRMSNormMetal compares baseline unfused Add + RMSNorm (2 dispatches
// per norm = 64 dispatches across 16 Llama-3.2-1B layers) against fused
// AddRMSNorm (1 dispatch per norm = 32 dispatches) for dim=2048 decode and
// prefill shapes in both FP32 and FP16.
func Benchmark_AddRMSNormMetal(b *testing.B) {
	type shapeCase struct {
		name       string
		rows       int64
		dim        int64
		dispatches int
	}
	var cases = []shapeCase{
		{name: "Decode_M1_D2048_x1", rows: 1, dim: 2048, dispatches: 1},
		{name: "Decode_M1_D2048_x32", rows: 1, dim: 2048, dispatches: 32},
		{name: "Prefill_M32_D2048_x32", rows: 32, dim: 2048, dispatches: 32},
	}

	for _, tc := range cases {
		// FP32: Baseline Add + RMSNorm vs Fused AddRMSNorm.
		b.Run(fmt.Sprintf("FP32/%s/Baseline_Add_RMSNorm", tc.name), func(b *testing.B) {
			var (
				dev     = requireMetalDevice(b)
				ctx     = context.Background()
				res     = requireTensor(b, dev, tc.rows, tc.dim)
				x       = requireTensor(b, dev, tc.rows, tc.dim)
				w       = requireTensor(b, dev, tc.dim)
				resOut  = requireTensor(b, dev, tc.rows, tc.dim)
				normOut = requireTensor(b, dev, tc.rows, tc.dim)
			)
			requireError(b, res.Upload(attentionValues(tc.rows*tc.dim, 1201, 1.0)), nil)
			requireError(b, x.Upload(attentionValues(tc.rows*tc.dim, 1202, 0.5)), nil)
			requireError(b, w.Upload(attentionValues(tc.dim, 1203, 1.0)), nil)

			runOnce := func() (elapsed time.Duration) {
				var (
					start      = time.Now()
					scope, err = dev.NewScope()
				)
				requireError(b, err, nil)
				defer scope.Close()
				for range tc.dispatches {
					requireError(b, scope.Add(res, x, resOut), nil)
					requireError(b, scope.RMSNorm(resOut, w, normOut, attentionEpsilon), nil)
				}
				requireError(b, scope.Submit(ctx), nil)
				requireError(b, scope.Wait(ctx), nil)
				requireError(b, scope.Close(), nil)
				return time.Since(start)
			}
			for range 3 {
				runOnce()
			}
			var total time.Duration
			b.ReportAllocs()
			b.ResetTimer()
			for b.Loop() {
				total += runOnce()
			}
			b.StopTimer()
			b.ReportMetric(float64(total.Nanoseconds())/float64(b.N)/1e3, "us/op")
			b.ReportMetric(float64(tc.dispatches*2), "dispatches/op")
		})

		for _, dtype := range []DType{Float32, Float16} {
			for _, inPlace := range []bool{false, true} {
				var mode = "Fused_AddRMSNorm"
				if inPlace {
					mode = "Fused_AddRMSNorm_InPlace"
				}
				b.Run(fmt.Sprintf("%s/%s/%s", dtype, tc.name, mode), func(b *testing.B) {
					var (
						dev     = requireMetalDevice(b)
						ctx     = context.Background()
						res     = requireTensorWithDType(b, dev, dtype, tc.rows, tc.dim)
						x       = requireTensorWithDType(b, dev, dtype, tc.rows, tc.dim)
						w       = requireTensorWithDType(b, dev, dtype, tc.dim)
						normOut = requireTensorWithDType(b, dev, dtype, tc.rows, tc.dim)
						resOut  = res
					)
					if !inPlace {
						resOut = requireTensorWithDType(b, dev, dtype, tc.rows, tc.dim)
					}
					requireError(b, res.UploadFloat32As(attentionValues(tc.rows*tc.dim, 1201, 1.0)), nil)
					requireError(b, x.UploadFloat32As(attentionValues(tc.rows*tc.dim, 1202, 0.5)), nil)
					requireError(b, w.UploadFloat32As(attentionValues(tc.dim, 1203, 1.0)), nil)

					runOnce := func() (elapsed time.Duration) {
						var (
							start      = time.Now()
							scope, err = dev.NewScope()
						)
						requireError(b, err, nil)
						defer scope.Close()
						for range tc.dispatches {
							requireError(b, scope.AddRMSNorm(resOut, normOut, res, x, w, attentionEpsilon), nil)
						}
						requireError(b, scope.Submit(ctx), nil)
						requireError(b, scope.Wait(ctx), nil)
						requireError(b, scope.Close(), nil)
						return time.Since(start)
					}
					for range 3 {
						runOnce()
					}
					var total time.Duration
					b.ReportAllocs()
					b.ResetTimer()
					for b.Loop() {
						total += runOnce()
					}
					b.StopTimer()
					b.ReportMetric(float64(total.Nanoseconds())/float64(b.N)/1e3, "us/op")
					b.ReportMetric(float64(tc.dispatches), "dispatches/op")
				})
			}
		}
	}
}

// Benchmark_ArgMaxMetal compares downloading full Llama-3.2-1B logits
// ([1, 128256], 513 KB FP32 / 256.5 KB FP16) + CPU argmax against GPU ArgMax
// + 4-byte int32 readback.
func Benchmark_ArgMaxMetal(b *testing.B) {
	const vocab = int64(128256)

	for _, dtype := range []DType{Float32, Float16} {
		var logitsData = make([]float32, vocab)
		for i := range logitsData {
			logitsData[i] = float32(math.Sin(float64(i)*0.013)) * 10.0
		}
		logitsData[98765] = 42.0

		b.Run(fmt.Sprintf("%s/Baseline_DownloadLogits_CPUArgMax", dtype), func(b *testing.B) {
			var (
				dev    = requireMetalDevice(b)
				logits = requireTensorWithDType(b, dev, dtype, 1, vocab)
				host   = make([]float32, vocab)
				sink   int32
			)
			requireError(b, logits.UploadFloat32As(logitsData), nil)

			runOnce := func() (elapsed time.Duration) {
				var start = time.Now()
				requireError(b, logits.DownloadFloat32Into(host), nil)
				var (
					bestVal = host[0]
					bestIdx int32
				)
				for i := 1; i < len(host); i++ {
					if host[i] > bestVal {
						bestVal = host[i]
						bestIdx = int32(i)
					}
				}
				sink = bestIdx
				return time.Since(start)
			}
			for range 3 {
				runOnce()
			}
			var total time.Duration
			b.ReportAllocs()
			b.ResetTimer()
			for b.Loop() {
				total += runOnce()
			}
			b.StopTimer()
			if sink != 98765 {
				b.Fatalf("unexpected argmax %d", sink)
			}
			b.ReportMetric(float64(total.Nanoseconds())/float64(b.N)/1e3, "us/op")
			b.ReportMetric(float64(logits.Bytes()), "readback_bytes/op")
		})

		b.Run(fmt.Sprintf("%s/GPU_ArgMax_4ByteReadback", dtype), func(b *testing.B) {
			var (
				dev    = requireMetalDevice(b)
				ctx    = context.Background()
				logits = requireTensorWithDType(b, dev, dtype, 1, vocab)
				idxOut = requireTensorWithDType(b, dev, Int32, 1)
				id     [1]int32
			)
			requireError(b, logits.UploadFloat32As(logitsData), nil)

			runOnce := func() (elapsed time.Duration) {
				var (
					start      = time.Now()
					scope, err = dev.NewScope()
				)
				requireError(b, err, nil)
				defer scope.Close()
				requireError(b, scope.ArgMax(logits, idxOut), nil)
				requireError(b, scope.Submit(ctx), nil)
				requireError(b, scope.Wait(ctx), nil)
				requireError(b, scope.Close(), nil)
				requireError(b, idxOut.DownloadInt32Into(id[:]), nil)
				return time.Since(start)
			}
			for range 3 {
				runOnce()
			}
			var total time.Duration
			b.ReportAllocs()
			b.ResetTimer()
			for b.Loop() {
				total += runOnce()
			}
			b.StopTimer()
			if id[0] != 98765 {
				b.Fatalf("unexpected argmax %d", id[0])
			}
			b.ReportMetric(float64(total.Nanoseconds())/float64(b.N)/1e3, "us/op")
			b.ReportMetric(float64(idxOut.Bytes()), "readback_bytes/op")
		})

		// Realistic decode tail: logits produced inside a Scope (simulated via
		// Scale into logits), comparing full logits readback + CPU argmax vs
		// in-scope GPU ArgMax + 4-byte int32 readback (same 1 Scope submission).
		b.Run(fmt.Sprintf("%s/DecodeTail_Baseline_Readback513KB_CPUArgMax", dtype), func(b *testing.B) {
			var (
				dev    = requireMetalDevice(b)
				ctx    = context.Background()
				src    = requireTensorWithDType(b, dev, dtype, 1, vocab)
				logits = requireTensorWithDType(b, dev, dtype, 1, vocab)
				host   = make([]float32, vocab)
				sink   int32
			)
			requireError(b, src.UploadFloat32As(logitsData), nil)

			runOnce := func() (elapsed time.Duration) {
				var (
					start      = time.Now()
					scope, err = dev.NewScope()
				)
				requireError(b, err, nil)
				defer scope.Close()
				requireError(b, scope.Scale(src, logits, 1.0), nil)
				requireError(b, scope.Submit(ctx), nil)
				requireError(b, scope.Wait(ctx), nil)
				requireError(b, scope.Close(), nil)
				requireError(b, logits.DownloadFloat32Into(host), nil)
				var (
					bestVal = host[0]
					bestIdx int32
				)
				for i := 1; i < len(host); i++ {
					if host[i] > bestVal {
						bestVal = host[i]
						bestIdx = int32(i)
					}
				}
				sink = bestIdx
				return time.Since(start)
			}
			for range 3 {
				runOnce()
			}
			var total time.Duration
			b.ReportAllocs()
			b.ResetTimer()
			for b.Loop() {
				total += runOnce()
			}
			b.StopTimer()
			if sink != 98765 {
				b.Fatalf("unexpected argmax %d", sink)
			}
			b.ReportMetric(float64(total.Nanoseconds())/float64(b.N)/1e3, "us/op")
			b.ReportMetric(float64(logits.Bytes()), "readback_bytes/op")
		})

		b.Run(fmt.Sprintf("%s/DecodeTail_GPUArgMax_Readback4B", dtype), func(b *testing.B) {
			var (
				dev    = requireMetalDevice(b)
				ctx    = context.Background()
				src    = requireTensorWithDType(b, dev, dtype, 1, vocab)
				logits = requireTensorWithDType(b, dev, dtype, 1, vocab)
				idxOut = requireTensorWithDType(b, dev, Int32, 1)
				id     [1]int32
			)
			requireError(b, src.UploadFloat32As(logitsData), nil)

			runOnce := func() (elapsed time.Duration) {
				var (
					start      = time.Now()
					scope, err = dev.NewScope()
				)
				requireError(b, err, nil)
				defer scope.Close()
				requireError(b, scope.Scale(src, logits, 1.0), nil)
				requireError(b, scope.ArgMax(logits, idxOut), nil)
				requireError(b, scope.Submit(ctx), nil)
				requireError(b, scope.Wait(ctx), nil)
				requireError(b, scope.Close(), nil)
				requireError(b, idxOut.DownloadInt32Into(id[:]), nil)
				return time.Since(start)
			}
			for range 3 {
				runOnce()
			}
			var total time.Duration
			b.ReportAllocs()
			b.ResetTimer()
			for b.Loop() {
				total += runOnce()
			}
			b.StopTimer()
			if id[0] != 98765 {
				b.Fatalf("unexpected argmax %d", id[0])
			}
			b.ReportMetric(float64(total.Nanoseconds())/float64(b.N)/1e3, "us/op")
			b.ReportMetric(float64(idxOut.Bytes()), "readback_bytes/op")
		})
	}
}
