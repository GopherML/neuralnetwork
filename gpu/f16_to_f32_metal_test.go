//go:build darwin && arm64 && cgo && metal && !purego

package gpu

import (
	"context"
	"math"
	"testing"
)

func Test_Metal_MatMul_Float16Inputs_Float32Output_ExactIntegers(t *testing.T) {
	var (
		dev = requireMetalDevice(t)
		ctx = context.Background()
	)
	type testcase struct {
		name            string
		m, k, n         int64
		rightTransposed bool
		leftVal         int
		rightVal        int
	}
	// Each case exercises a distinct kernel path (fallback, row_rt, tiled_nn, tiled_nt)
	// and produces exact integer dot products exceeding FP16 max (65504) up to ~1,000,000.
	var cases = []testcase{
		// Fallback path (small dims)
		{name: "fallback_nn_exceeds_f16", m: 2, k: 3, n: 3, rightTransposed: false, leftVal: 200, rightVal: 200},
		{name: "fallback_nt_exceeds_f16", m: 2, k: 3, n: 3, rightTransposed: true, leftVal: 200, rightVal: 200},
		// Row-RT path (M == 1, rightTransposed == true)
		{name: "row_rt_100k", m: 1, k: 256, n: 64, rightTransposed: true, leftVal: 20, rightVal: 20},
		{name: "row_rt_1m", m: 1, k: 1024, n: 33, rightTransposed: true, leftVal: 31, rightVal: 32},
		// Tiled NN path (M >= 4, N >= 8, K >= 8)
		{name: "tiled_nn_100k", m: 16, k: 64, n: 32, rightTransposed: false, leftVal: 40, rightVal: 40},
		{name: "tiled_nn_1m_odd", m: 17, k: 257, n: 33, rightTransposed: false, leftVal: 63, rightVal: 64},
		// Tiled NT path (M >= 8, N >= 8, K >= 8, rightTransposed == true)
		{name: "tiled_nt_100k", m: 16, k: 64, n: 32, rightTransposed: true, leftVal: 40, rightVal: 40},
		{name: "tiled_nt_1m_odd", m: 19, k: 257, n: 35, rightTransposed: true, leftVal: 63, rightVal: 64},
		// Mixed-sign exact integers exceeding FP16 max
		{name: "tiled_nt_signed_exceeds_f16", m: 12, k: 128, n: 24, rightTransposed: true, leftVal: -100, rightVal: 10},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var (
				leftF32  = make([]float32, tc.m*tc.k)
				leftBits = make([]uint16, tc.m*tc.k)
				rightF32 []float32
				rightShp []int64
			)
			if tc.rightTransposed {
				rightShp = []int64{tc.n, tc.k}
				rightF32 = make([]float32, tc.n*tc.k)
			} else {
				rightShp = []int64{tc.k, tc.n}
				rightF32 = make([]float32, tc.k*tc.n)
			}
			var rightBits = make([]uint16, len(rightF32))

			for i := range leftF32 {
				var v = float32(tc.leftVal + (i%5 - 2))
				leftF32[i] = v
				leftBits[i] = Float32ToFloat16(v)
			}
			for i := range rightF32 {
				var v = float32(tc.rightVal + (i%7 - 3))
				rightF32[i] = v
				rightBits[i] = Float32ToFloat16(v)
			}

			var (
				leftT  = requireTensorWithDType(t, dev, Float16, tc.m, tc.k)
				rightT = requireTensorWithDType(t, dev, Float16, rightShp...)
				dstT   = requireTensorWithDType(t, dev, Float32, tc.m, tc.n)
			)
			defer leftT.Close()
			defer rightT.Close()
			defer dstT.Close()

			requireError(t, leftT.UploadBits(leftBits), nil)
			requireError(t, rightT.UploadBits(rightBits), nil)

			var scope = requireScope(t, dev)
			defer scope.Close()
			if tc.rightTransposed {
				requireError(t, scope.MatMulRightTranspose(leftT, rightT, dstT), nil)
			} else {
				requireError(t, scope.MatMul(leftT, rightT, dstT), nil)
			}
			requireError(t, scope.Submit(ctx), nil)
			requireError(t, scope.Wait(ctx), nil)

			var got = make([]float32, tc.m*tc.n)
			requireError(t, dstT.DownloadInto(got), nil)

			var maxAbs float64
			var maxMag float64
			for r := int64(0); r < tc.m; r++ {
				for c := int64(0); c < tc.n; c++ {
					var acc float64
					for kk := int64(0); kk < tc.k; kk++ {
						var a = float64(leftF32[r*tc.k+kk])
						var b float64
						if tc.rightTransposed {
							b = float64(rightF32[c*tc.k+kk])
						} else {
							b = float64(rightF32[kk*tc.n+c])
						}
						acc += a * b
					}
					var diff = math.Abs(float64(got[r*tc.n+c]) - acc)
					if diff > maxAbs {
						maxAbs = diff
					}
					if math.Abs(acc) > maxMag {
						maxMag = math.Abs(acc)
					}
				}
			}
			if maxMag <= 65504 {
				t.Fatalf("test setup error: expected dot product magnitude > 65504, got %g", maxMag)
			}
			if maxAbs != 0 {
				t.Fatalf("max_abs = %g, want 0 (exact integer parity in FP32)", maxAbs)
			}
		})
	}
}

func Test_Metal_Conv2D_Float16Inputs_Float32Output_ExactIntegers(t *testing.T) {
	var (
		dev = requireMetalDevice(t)
		ctx = context.Background()
	)
	type testcase struct {
		name    string
		inShape []int64
		wShape  []int64
		cfg     Conv2DConfig
		inVal   int
		wVal    int
		hasBias bool
		biasVal float32
	}
	// Exercises all three F16 Conv2D kernel paths: direct, 1x1 fast path, and implicit GEMM.
	// Every case produces exact integer sums > 65504 (up to ~1,000,000).
	var cases = []testcase{
		{
			name:    "direct_small_exceeds_f16",
			inShape: []int64{1, 4, 3, 3},
			wShape:  []int64{4, 4, 3, 3},
			cfg:     Conv2DConfig{Strides: [2]int64{1, 1}, Dilations: [2]int64{1, 1}, Groups: 1},
			inVal:   50,
			wVal:    50,
			hasBias: true,
			biasVal: 123,
		},
		{
			name:    "1x1_fastpath_exceeds_f16",
			inShape: []int64{2, 64, 4, 4},
			wShape:  []int64{16, 64, 1, 1},
			cfg:     Conv2DConfig{Strides: [2]int64{1, 1}, Dilations: [2]int64{1, 1}, Groups: 1},
			inVal:   100,
			wVal:    100,
			hasBias: true,
			biasVal: -77,
		},
		{
			name:    "1x1_fastpath_odd_spatial_1m",
			inShape: []int64{1, 64, 3, 5},
			wShape:  []int64{17, 64, 1, 1},
			cfg:     Conv2DConfig{Strides: [2]int64{1, 1}, Dilations: [2]int64{1, 1}, Groups: 1},
			inVal:   125,
			wVal:    125,
		},
		{
			name:    "implicit_gemm_3x3_exceeds_f16",
			inShape: []int64{1, 16, 6, 6},
			wShape:  []int64{16, 16, 3, 3},
			cfg:     Conv2DConfig{Strides: [2]int64{1, 1}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}, Groups: 1},
			inVal:   40,
			wVal:    40,
			hasBias: true,
			biasVal: 500,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var outShape, err = Conv2DShape(tc.inShape, tc.wShape, tc.cfg)
			requireError(t, err, nil)

			var (
				inN   = tc.inShape[0] * tc.inShape[1] * tc.inShape[2] * tc.inShape[3]
				wN    = tc.wShape[0] * tc.wShape[1] * tc.wShape[2] * tc.wShape[3]
				outN  = outShape[0] * outShape[1] * outShape[2] * outShape[3]
				inF32 = make([]float32, inN)
				wF32  = make([]float32, wN)
				inB   = make([]uint16, inN)
				wB    = make([]uint16, wN)
			)
			for i := range inF32 {
				var v = float32(tc.inVal + (i%5 - 2))
				inF32[i] = v
				inB[i] = Float32ToFloat16(v)
			}
			for i := range wF32 {
				var v = float32(tc.wVal + (i%3 - 1))
				wF32[i] = v
				wB[i] = Float32ToFloat16(v)
			}

			var (
				inT  = requireTensorWithDType(t, dev, Float16, tc.inShape...)
				wT   = requireTensorWithDType(t, dev, Float16, tc.wShape...)
				dstT = requireTensorWithDType(t, dev, Float32, outShape...)
				bT   *Tensor
				bF32 []float32
			)
			defer inT.Close()
			defer wT.Close()
			defer dstT.Close()
			requireError(t, inT.UploadBits(inB), nil)
			requireError(t, wT.UploadBits(wB), nil)

			if tc.hasBias {
				bF32 = make([]float32, tc.wShape[0])
				for i := range bF32 {
					bF32[i] = tc.biasVal + float32(i)
				}
				bT = requireTensorWithDType(t, dev, Float32, tc.wShape[0])
				defer bT.Close()
				requireError(t, bT.Upload(bF32), nil)
			}

			var scope = requireScope(t, dev)
			defer scope.Close()
			requireError(t, scope.Conv2D(inT, wT, bT, dstT, tc.cfg), nil)
			requireError(t, scope.Submit(ctx), nil)
			requireError(t, scope.Wait(ctx), nil)

			var got = make([]float32, outN)
			requireError(t, dstT.DownloadInto(got), nil)

			var (
				batch  = tc.inShape[0]
				inC    = tc.inShape[1]
				inH    = tc.inShape[2]
				inW    = tc.inShape[3]
				outC   = tc.wShape[0]
				kH     = tc.wShape[2]
				kW     = tc.wShape[3]
				outH   = outShape[2]
				outW   = outShape[3]
				maxAbs float64
				maxMag float64
			)
			for n := int64(0); n < batch; n++ {
				for oc := int64(0); oc < outC; oc++ {
					for oh := int64(0); oh < outH; oh++ {
						for ow := int64(0); ow < outW; ow++ {
							var acc float64
							for ic := int64(0); ic < inC; ic++ {
								for kh := int64(0); kh < kH; kh++ {
									var ih = oh*tc.cfg.Strides[0] - tc.cfg.Pads[0] + kh*tc.cfg.Dilations[0]
									if ih < 0 || ih >= inH {
										continue
									}
									for kw := int64(0); kw < kW; kw++ {
										var iw = ow*tc.cfg.Strides[1] - tc.cfg.Pads[1] + kw*tc.cfg.Dilations[1]
										if iw < 0 || iw >= inW {
											continue
										}
										var inIdx = ((n*inC+ic)*inH+ih)*inW + iw
										var wIdx = ((oc*inC+ic)*kH+kh)*kW + kw
										acc += float64(inF32[inIdx]) * float64(wF32[wIdx])
									}
								}
							}
							if tc.hasBias {
								acc += float64(bF32[oc])
							}
							var outIdx = ((n*outC+oc)*outH+oh)*outW + ow
							var diff = math.Abs(float64(got[outIdx]) - acc)
							if diff > maxAbs {
								maxAbs = diff
							}
							if math.Abs(acc) > maxMag {
								maxMag = math.Abs(acc)
							}
						}
					}
				}
			}
			if maxMag <= 65504 {
				t.Fatalf("test setup error: expected conv2d sum magnitude > 65504, got %g", maxMag)
			}
			if maxAbs != 0 {
				t.Fatalf("max_abs = %g, want 0 (exact integer parity in FP32)", maxAbs)
			}
		})
	}
}
