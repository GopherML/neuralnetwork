//go:build darwin && arm64 && cgo && metal && !purego

package gpu

import (
	"context"
	"math"
	"testing"
)

func referencePad(src []float32, inShape, pads []int64, mode PadMode, constantValue float32) (out []float32, outShape []int64) {
	var rank = len(inShape)
	outShape = make([]int64, rank)
	var outTotal int64 = 1
	for d := range rank {
		outShape[d] = inShape[d] + pads[d] + pads[rank+d]
		outTotal *= outShape[d]
	}
	var inStrides = make([]int64, rank)
	var outStrides = make([]int64, rank)
	inStrides[rank-1] = 1
	outStrides[rank-1] = 1
	for d := rank - 2; d >= 0; d-- {
		inStrides[d] = inStrides[d+1] * inShape[d+1]
		outStrides[d] = outStrides[d+1] * outShape[d+1]
	}
	mapCoord := func(coord, dim int64) (int64, bool) {
		if coord >= 0 && coord < dim {
			return coord, true
		}
		switch mode {
		case PadModeConstant:
			return 0, false
		case PadModeEdge:
			if coord < 0 {
				return 0, true
			}
			return dim - 1, true
		case PadModeReflect:
			if dim <= 1 {
				return 0, true
			}
			var period = 2 * (dim - 1)
			var m = coord % period
			if m < 0 {
				m += period
			}
			if m >= dim {
				m = period - m
			}
			return m, true
		}
		return 0, false
	}
	out = make([]float32, outTotal)
	for i := range outTotal {
		var rem = i
		var srcIdx int64
		var ok = true
		for d := range rank {
			var outCoord = rem / outStrides[d]
			rem %= outStrides[d]
			var inCoord, valid = mapCoord(outCoord-pads[d], inShape[d])
			if !valid {
				ok = false
				break
			}
			srcIdx += inCoord * inStrides[d]
		}
		if ok {
			out[i] = src[srcIdx]
		} else {
			out[i] = constantValue
		}
	}
	return out, outShape
}

func Test_Metal_Pad_Parity(t *testing.T) {
	var (
		dev     = requireMetalDevice(t)
		native  = dev.state.backend.(metalBackend).runtime
		initial = native.ResourceSnapshot()
		ctx     = context.Background()
	)

	type testcase struct {
		name          string
		inShape       []int64
		pads          []int64
		constantValue float32
		modes         []PadMode
	}
	var cases = []testcase{
		{
			name:          "1D_basic",
			inShape:       []int64{5},
			pads:          []int64{2, 3},
			constantValue: -1.5,
			modes:         []PadMode{PadModeConstant, PadModeReflect, PadModeEdge},
		},
		{
			name:          "2D_silero_vad_reflect_1x512",
			inShape:       []int64{1, 512},
			pads:          []int64{0, 64, 0, 64},
			constantValue: 0,
			modes:         []PadMode{PadModeConstant, PadModeReflect, PadModeEdge},
		},
		{
			name:          "2D_crop_and_pad",
			inShape:       []int64{4, 6},
			pads:          []int64{-1, 2, -1, 1},
			constantValue: 3.25,
			modes:         []PadMode{PadModeConstant, PadModeReflect, PadModeEdge},
		},
		{
			name:          "3D_asymmetric",
			inShape:       []int64{2, 3, 4},
			pads:          []int64{0, 1, 2, 1, 0, 1},
			constantValue: 7.0,
			modes:         []PadMode{PadModeConstant, PadModeReflect, PadModeEdge},
		},
		{
			name:          "4D_nchw",
			inShape:       []int64{1, 2, 4, 5},
			pads:          []int64{0, 0, 1, 2, 0, 0, 2, 1},
			constantValue: -2.0,
			modes:         []PadMode{PadModeConstant, PadModeReflect, PadModeEdge},
		},
	}

	modeName := func(m PadMode) string {
		switch m {
		case PadModeConstant:
			return "constant"
		case PadModeReflect:
			return "reflect"
		case PadModeEdge:
			return "edge"
		default:
			return "unknown"
		}
	}

	for _, dtype := range []DType{Float32, Float16} {
		t.Run(dtype.String(), func(t *testing.T) {
			for _, tc := range cases {
				var inTotal int64 = 1
				for _, d := range tc.inShape {
					inTotal *= d
				}
				var data = make([]float32, inTotal)
				for i := range data {
					data[i] = float32(i%37) * 0.25 - 4.0
				}
				for _, mode := range tc.modes {
					t.Run(tc.name+"/"+modeName(mode), func(t *testing.T) {
						var want, outShape = referencePad(data, tc.inShape, tc.pads, mode, tc.constantValue)
						var src *Tensor
						if dtype == Float16 {
							src = uploadFloat16(t, dev, tc.inShape, data)
						} else {
							src = requireTensorWithDType(t, dev, dtype, tc.inShape...)
							requireError(t, src.Upload(data), nil)
						}
						var dst = requireTensorWithDType(t, dev, dtype, outShape...)
						defer src.Close()
						defer dst.Close()

						var scope = requireScope(t, dev)
						defer scope.Close()
						requireError(t, scope.Pad(dst, src, tc.pads, mode, tc.constantValue), nil)
						requireError(t, scope.Submit(ctx), nil)
						requireError(t, scope.Wait(ctx), nil)

						var got []float32
						if dtype == Float16 {
							got = downloadFloat16AsFloat32(t, dst)
						} else {
							got = make([]float32, len(want))
							requireError(t, dst.DownloadInto(got), nil)
						}
						for i := range want {
							var expected = want[i]
							if dtype == Float16 {
								expected = Float16ToFloat32(Float32ToFloat16(expected))
							}
							if math.Abs(float64(got[i]-expected)) > 0 {
								t.Fatalf("idx=%d got=%v want=%v", i, got[i], expected)
							}
						}
					})
				}
			}
		})
	}

	var after = native.ResourceSnapshot()
	if after.LiveBuffers != initial.LiveBuffers || after.LiveBufferBytes != initial.LiveBufferBytes || after.LiveScopes != initial.LiveScopes {
		t.Fatalf("pad leaked native resources: before %+v; after %+v", initial, after)
	}
}
