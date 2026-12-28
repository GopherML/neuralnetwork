//go:build darwin && arm64 && cgo && metal && !purego

package gpu

import (
	"context"
	"math/rand/v2"
	"testing"
	"time"
)

// Benchmark_KQuantMetal measures isolated resident Metal Q4_K and Q6_K
// right-transposed projections on Llama-3.2-1B decode (GemvNT M=1, M=4) and
// prefill (tiled MatMul M=64, M=128) shapes, reporting us/op and est-GB/s.
func Benchmark_KQuantMetal(b *testing.B) {
	var cases = []struct {
		name              string
		rows, inner, cols int64
	}{
		// Decode GemvNT (M=1)
		{name: "GemvNT_M1_2048x2048", rows: 1, inner: 2048, cols: 2048},
		{name: "GemvNT_M1_8192x2048", rows: 1, inner: 2048, cols: 8192},
		{name: "GemvNT_M1_2048x8192", rows: 1, inner: 8192, cols: 2048},
		{name: "GemvNT_M1_128256x2048", rows: 1, inner: 2048, cols: 128256},
		// Small-M GemvNT (M=4)
		{name: "GemvNT_M4_8192x2048", rows: 4, inner: 2048, cols: 8192},
		// Prefill MatMul (M=64, M=128)
		{name: "MatMul_M64_2048x2048", rows: 64, inner: 2048, cols: 2048},
		{name: "MatMul_M64_8192x2048", rows: 64, inner: 2048, cols: 8192},
		{name: "MatMul_M64_2048x8192", rows: 64, inner: 8192, cols: 2048},
		{name: "MatMul_M128_2048x2048", rows: 128, inner: 2048, cols: 2048},
		{name: "MatMul_M128_8192x2048", rows: 128, inner: 2048, cols: 8192},
		{name: "MatMul_M128_2048x8192", rows: 128, inner: 8192, cols: 2048},
	}

	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			for _, dtype := range []DType{Q4_K, Q6_K} {
				b.Run(dtype.String(), func(b *testing.B) {
					benchmarkKQuantMatMul(b, dtype, tc.rows, tc.inner, tc.cols)
				})
			}
		})
	}
}

func benchmarkKQuantMatMul(b *testing.B, dtype DType, rows, inner, cols int64) {
	var (
		gpu      = requireMetalDevice(b)
		native   = gpu.state.backend.(metalBackend).runtime
		baseline = native.ResourceSnapshot()
		left     = requireTensor(b, gpu, rows, inner)
		right    = requireTensorWithDType(b, gpu, dtype, cols, inner)
		output   = requireTensor(b, gpu, rows, cols)
		random   = rand.New(rand.NewPCG(0x4b6b55, uint64(rows*1000003+inner*1009+cols)))
	)
	var (
		leftValues  = make([]float32, rows*inner)
		rightValues = make([]float32, cols*inner)
	)
	for i := range leftValues {
		leftValues[i] = 2*random.Float32() - 1
	}
	for i := range rightValues {
		rightValues[i] = 2*random.Float32() - 1
	}
	requireError(b, left.Upload(leftValues), nil)
	requireError(b, right.UploadFloat32As(rightValues), nil)
	leftValues = nil
	rightValues = nil

	var run = func() {
		var scope, err = gpu.NewScope()
		requireError(b, err, nil)
		requireError(b, scope.MatMulRightTranspose(left, right, output), nil)
		requireError(b, scope.Submit(context.Background()), nil)
		requireError(b, scope.Wait(context.Background()), nil)
		requireError(b, scope.Close(), nil)
	}

	// Warmup (compiles pipelines and primes caches).
	for range 4 {
		run()
	}

	b.ReportAllocs()
	b.ResetTimer()
	var totalStart = time.Now()
	for b.Loop() {
		run()
	}
	var totalElapsed = time.Since(totalStart)
	b.StopTimer()

	var (
		totalTrafficBytes = float64(left.Bytes() + right.Bytes() + output.Bytes())
		totalFlops        = 2.0 * float64(rows) * float64(inner) * float64(cols)
		secondsPerOp      = totalElapsed.Seconds() / float64(b.N)
	)
	if secondsPerOp > 0 {
		b.ReportMetric(secondsPerOp*1e6, "us/op")
		b.ReportMetric(totalTrafficBytes/secondsPerOp/1e9, "est-GB/s")
		b.ReportMetric(totalFlops/secondsPerOp/1e9, "est-GFLOP/s")
	}
	b.ReportMetric(float64(right.Bytes()), "weight-B")

	var final = native.ResourceSnapshot()
	var expectedBuffers = baseline.LiveBuffers + 3
	if final.LiveBuffers != expectedBuffers || final.LiveScopes != baseline.LiveScopes {
		b.Fatalf("unexpected K-quant benchmark resource use: before %+v, after %+v", baseline, final)
	}
}
