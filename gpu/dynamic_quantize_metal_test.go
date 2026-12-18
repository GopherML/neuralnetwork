//go:build darwin && arm64 && cgo && metal && !purego

package gpu

import (
	"context"
	"math"
	"math/rand/v2"
	"testing"
)

func referenceDynamicQuantize(input []float32) (shifted []float32, scale float32) {
	var (
		minVal float32
		maxVal float32
	)
	for _, v := range input {
		if v < minVal {
			minVal = v
		}
		if v > maxVal {
			maxVal = v
		}
	}
	scale = (maxVal - minVal) / 255.0
	shifted = make([]float32, len(input))
	if scale == 0 {
		return shifted, 0
	}
	var zp = float32(math.RoundToEven(float64(-minVal / scale)))
	if zp < 0 {
		zp = 0
	} else if zp > 255 {
		zp = 255
	}
	for i, v := range input {
		var q = float32(math.RoundToEven(float64(v/scale))) + zp
		if q < 0 {
			q = 0
		} else if q > 255 {
			q = 255
		}
		shifted[i] = q - zp
	}
	return shifted, scale
}

func Test_Metal_DynamicQuantize_Parity(t *testing.T) {
	var (
		dev     = requireMetalDevice(t)
		native  = dev.state.backend.(metalBackend).runtime
		initial = native.ResourceSnapshot()
		ctx     = context.Background()
	)

	makeRandom := func(n int, seed uint64, lo, hi float32) (out []float32) {
		var rng = rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
		out = make([]float32, n)
		for i := range out {
			out[i] = lo + rng.Float32()*(hi-lo)
		}
		return out
	}

	type testcase struct {
		name  string
		shape []int64
		data  []float32
	}
	var cases = []testcase{
		{name: "n1_zero", shape: []int64{1}, data: []float32{0}},
		{name: "n1_pos", shape: []int64{1}, data: []float32{12.75}},
		{name: "n1_neg", shape: []int64{1}, data: []float32{-7.5}},
		{name: "all_zeros", shape: []int64{32, 32}, data: make([]float32, 1024)},
		{name: "all_positive", shape: []int64{17}, data: makeRandom(17, 1, 0.25, 10.0)},
		{name: "all_negative", shape: []int64{31}, data: makeRandom(31, 2, -12.0, -0.5)},
		{
			name:  "ties_to_even_unit_scale",
			shape: []int64{16},
			data: []float32{
				-127.5, -126.5, -3.5, -2.5, -1.5, -0.5, 0.0, 0.5,
				1.5, 2.5, 3.5, 4.5, 125.5, 126.5, 127.5, 127.5,
			},
		},
		{name: "small_256", shape: []int64{16, 16}, data: makeRandom(256, 3, -5.0, 7.0)},
		{name: "small_257", shape: []int64{257}, data: makeRandom(257, 4, -3.5, 3.5)},
		{name: "medium_1025", shape: []int64{1025}, data: makeRandom(1025, 5, -20.0, 15.0)},
		{name: "large_200000", shape: []int64{200, 1000}, data: makeRandom(200000, 6, -8.0, 12.0)},
	}

	for _, dstDType := range []DType{Float32, Float16} {
		t.Run(dstDType.String(), func(t *testing.T) {
			for _, tc := range cases {
				t.Run(tc.name, func(t *testing.T) {
					var (
						inT    = requireTensorWithDType(t, dev, Float32, tc.shape...)
						dstT   = requireTensorWithDType(t, dev, dstDType, tc.shape...)
						scaleT = requireTensorWithDType(t, dev, Float32, 1)
					)
					defer inT.Close()
					defer dstT.Close()
					defer scaleT.Close()

					requireError(t, inT.Upload(tc.data), nil)

					var scope = requireScope(t, dev)
					defer scope.Close()
					requireError(t, scope.DynamicQuantize(inT, dstT, scaleT), nil)
					requireError(t, scope.Submit(ctx), nil)
					requireError(t, scope.Wait(ctx), nil)

					var (
						gotScale = make([]float32, 1)
						gotDst   []float32
					)
					requireError(t, scaleT.DownloadInto(gotScale), nil)
					if dstDType == Float16 {
						gotDst = downloadFloat16AsFloat32(t, dstT)
					} else {
						gotDst = make([]float32, len(tc.data))
						requireError(t, dstT.DownloadInto(gotDst), nil)
					}

					var wantDst, wantScale = referenceDynamicQuantize(tc.data)
					if gotScale[0] != wantScale {
						t.Fatalf("scale = %g (bits=0x%08x), want %g (bits=0x%08x)",
							gotScale[0], math.Float32bits(gotScale[0]),
							wantScale, math.Float32bits(wantScale))
					}
					for i := range wantDst {
						if gotDst[i] != wantDst[i] {
							t.Fatalf("dst[%d] = %g, want %g (input=%g, scale=%g)",
								i, gotDst[i], wantDst[i], tc.data[i], wantScale)
						}
					}
				})
			}
		})
	}

	// Verify multiple DynamicQuantize calls in one scope reuse scratch cleanly.
	t.Run("multi_call_single_scope", func(t *testing.T) {
		var (
			aData   = makeRandom(4096, 10, -4.0, 6.0)
			bData   = makeRandom(8192, 11, -10.0, 2.0)
			aIn     = requireTensorWithDType(t, dev, Float32, 64, 64)
			bIn     = requireTensorWithDType(t, dev, Float32, 64, 128)
			aDst    = requireTensorWithDType(t, dev, Float16, 64, 64)
			bDst    = requireTensorWithDType(t, dev, Float32, 64, 128)
			aScaleT = requireTensorWithDType(t, dev, Float32, 1)
			bScaleT = requireTensorWithDType(t, dev, Float32, 1)
		)
		defer aIn.Close()
		defer bIn.Close()
		defer aDst.Close()
		defer bDst.Close()
		defer aScaleT.Close()
		defer bScaleT.Close()

		requireError(t, aIn.Upload(aData), nil)
		requireError(t, bIn.Upload(bData), nil)

		var scope = requireScope(t, dev)
		defer scope.Close()
		requireError(t, scope.DynamicQuantize(aIn, aDst, aScaleT), nil)
		requireError(t, scope.DynamicQuantize(bIn, bDst, bScaleT), nil)
		requireError(t, scope.Submit(ctx), nil)
		requireError(t, scope.Wait(ctx), nil)

		var (
			gotAScale = make([]float32, 1)
			gotBScale = make([]float32, 1)
			gotADst   = downloadFloat16AsFloat32(t, aDst)
			gotBDst   = make([]float32, len(bData))
		)
		requireError(t, aScaleT.DownloadInto(gotAScale), nil)
		requireError(t, bScaleT.DownloadInto(gotBScale), nil)
		requireError(t, bDst.DownloadInto(gotBDst), nil)

		var wantADst, wantAScale = referenceDynamicQuantize(aData)
		var wantBDst, wantBScale = referenceDynamicQuantize(bData)
		if gotAScale[0] != wantAScale || gotBScale[0] != wantBScale {
			t.Fatalf("scales = (%g, %g), want (%g, %g)", gotAScale[0], gotBScale[0], wantAScale, wantBScale)
		}
		for i := range wantADst {
			if gotADst[i] != wantADst[i] {
				t.Fatalf("aDst[%d] = %g, want %g", i, gotADst[i], wantADst[i])
			}
		}
		for i := range wantBDst {
			if gotBDst[i] != wantBDst[i] {
				t.Fatalf("bDst[%d] = %g, want %g", i, gotBDst[i], wantBDst[i])
			}
		}
	})

	var after = native.ResourceSnapshot()
	if after.LiveBuffers != initial.LiveBuffers || after.LiveBufferBytes != initial.LiveBufferBytes || after.LiveScopes != initial.LiveScopes {
		t.Fatalf("dynamic quantize leaked native resources: before %+v; after %+v", initial, after)
	}
}
