//go:build darwin && arm64 && cgo && metal && !purego

package gpu

import (
	"context"
	"fmt"
	"testing"
	"time"
)

// Benchmark_ConvTranspose2DMetal measures isolated Scope.ConvTranspose2D across
// Float32 and Float16 on Apple Silicon Metal for U-Net/decoder upsampling and
// stride-1 shapes.
func Benchmark_ConvTranspose2DMetal(b *testing.B) {
	type testcase struct {
		name     string
		inShape  []int64
		wShape   []int64
		outShape []int64
		cfg      ConvTranspose2DConfig
	}
	var cases = []testcase{
		{
			name:     "UNet_Up2x_4x4_N1_256x32x32_128_s2p1",
			inShape:  []int64{1, 256, 32, 32},
			wShape:   []int64{256, 128, 4, 4},
			outShape: []int64{1, 128, 64, 64},
			cfg: ConvTranspose2DConfig{
				StrideH:   2,
				StrideW:   2,
				PadTop:    1,
				PadLeft:   1,
				DilationH: 1,
				DilationW: 1,
				Group:     1,
			},
		},
		{
			name:     "UNet_Up2x_2x2_N1_256x32x32_128_s2p0",
			inShape:  []int64{1, 256, 32, 32},
			wShape:   []int64{256, 128, 2, 2},
			outShape: []int64{1, 128, 64, 64},
			cfg: ConvTranspose2DConfig{
				StrideH:   2,
				StrideW:   2,
				DilationH: 1,
				DilationW: 1,
				Group:     1,
			},
		},
		{
			name:     "Decoder_3x3_N4_128x28x28_64_s2p1",
			inShape:  []int64{4, 128, 28, 28},
			wShape:   []int64{128, 64, 3, 3},
			outShape: []int64{4, 64, 56, 56},
			cfg: ConvTranspose2DConfig{
				StrideH:   2,
				StrideW:   2,
				PadTop:    1,
				PadLeft:   1,
				DilationH: 1,
				DilationW: 1,
				Group:     1,
			},
		},
		{
			name:     "Stride1_3x3_N4_64x56x56_64_s1p1",
			inShape:  []int64{4, 64, 56, 56},
			wShape:   []int64{64, 64, 3, 3},
			outShape: []int64{4, 64, 56, 56},
			cfg: ConvTranspose2DConfig{
				StrideH:   1,
				StrideW:   1,
				PadTop:    1,
				PadLeft:   1,
				DilationH: 1,
				DilationW: 1,
				Group:     1,
			},
		},
	}

	var dtypes = []DType{Float32, Float16}

	for _, tc := range cases {
		var (
			inCount  = tc.inShape[0] * tc.inShape[1] * tc.inShape[2] * tc.inShape[3]
			wCount   = tc.wShape[0] * tc.wShape[1] * tc.wShape[2] * tc.wShape[3]
			inData   = attentionValues(inCount, 701, 1)
			wData    = attentionValues(wCount, 709, 2)
			bData    = attentionValues(tc.outShape[1], 719, 3)
			outTotal = tc.outShape[0] * tc.outShape[1] * tc.outShape[2] * tc.outShape[3]
			// Effective MACs: each input element contributes to (outC/group * kH * kW) outputs.
			flops = 2.0 * float64(inCount) * float64(tc.wShape[1]*tc.wShape[2]*tc.wShape[3])
		)
		_ = outTotal

		for _, dt := range dtypes {
			b.Run(fmt.Sprintf("%s/%s", dt, tc.name), func(b *testing.B) {
				var (
					dev  = requireMetalDevice(b)
					ctx  = context.Background()
					inT  = requireTensorWithDType(b, dev, dt, tc.inShape...)
					wT   = requireTensorWithDType(b, dev, dt, tc.wShape...)
					bT   = requireTensorWithDType(b, dev, dt, tc.outShape[1])
					outT = requireTensorWithDType(b, dev, dt, tc.outShape...)
				)
				if dt == Float32 {
					requireError(b, inT.Upload(inData), nil)
					requireError(b, wT.Upload(wData), nil)
					requireError(b, bT.Upload(bData), nil)
				} else {
					requireError(b, inT.UploadFloat32As(inData), nil)
					requireError(b, wT.UploadFloat32As(wData), nil)
					requireError(b, bT.UploadFloat32As(bData), nil)
				}

				runOnce := func() (elapsed time.Duration) {
					var (
						start      = time.Now()
						scope, err = dev.NewScope()
					)
					requireError(b, err, nil)
					defer scope.Close()
					requireError(b, scope.ConvTranspose2D(outT, inT, wT, bT, tc.cfg), nil)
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
				for range b.N {
					total += runOnce()
				}
				b.StopTimer()
				if b.N > 0 && total > 0 {
					var (
						avgSec = total.Seconds() / float64(b.N)
						gflops = flops / (avgSec * 1e9)
					)
					b.ReportMetric(avgSec*1e3, "ms/op")
					b.ReportMetric(gflops, "GFLOP/s")
				}
			})
		}
	}
}
