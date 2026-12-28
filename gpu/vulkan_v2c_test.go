//go:build cgo && vulkan && !purego && (linux || darwin)

package gpu

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/GopherML/neuralnetwork/internal/vulkan"
)

func requireViewVulkan(t testing.TB, src *Tensor, shape ...int64) *Tensor {
	t.Helper()
	v, err := src.View(shape)
	requireError(t, err, nil)
	t.Cleanup(func() { requireError(t, v.Close(), nil) })
	return v
}

func cpuGridSampleReflect(coord, low, high float32) float32 {
	if low == high || math.IsNaN(float64(coord)) || math.IsInf(float64(coord), 0) {
		return 0
	}
	span := float64(high - low)
	rel := math.Abs(float64(coord) - float64(low))
	extra := math.Mod(rel, span)
	q := math.Floor(rel / span)
	if math.Mod(q, 2.0) == 0.0 {
		return float32(float64(low) + extra)
	}
	return float32(float64(high) - extra)
}

func cpuGridSample2D(
	input, grid []float32,
	batch, channels, inH, inW, outH, outW int,
	mode GridSampleMode,
	paddingMode GridSamplePaddingMode,
	alignCorners bool,
) []float32 {
	outHW := outH * outW
	inHW := inH * inW
	out := make([]float32, batch*channels*outHW)
	unnorm := func(coord float32, size int) float32 {
		if alignCorners {
			return (coord + 1.0) * 0.5 * float32(size-1)
		}
		return ((coord+1.0)*float32(size) - 1.0) * 0.5
	}
	applyPad := func(coord float32, size int) float32 {
		if math.IsNaN(float64(coord)) || math.IsInf(float64(coord), 0) {
			return coord
		}
		maxC := float32(size - 1)
		switch paddingMode {
		case GridSamplePadBorder:
			if coord < 0 {
				return 0
			}
			if coord > maxC {
				return maxC
			}
			return coord
		case GridSamplePadReflection:
			low := float32(-0.5)
			high := float32(size) - 0.5
			if alignCorners {
				low = 0
				high = maxC
			}
			r := cpuGridSampleReflect(coord, low, high)
			if r < 0 {
				return 0
			}
			if r > maxC {
				return maxC
			}
			return r
		default:
			return coord
		}
	}
	for n := 0; n < batch; n++ {
		for hw := 0; hw < outHW; hw++ {
			gBase := (n*outHW + hw) * 2
			ix := unnorm(grid[gBase], inW)
			iy := unnorm(grid[gBase+1], inH)
			if paddingMode != GridSamplePadZeros {
				ix = applyPad(ix, inW)
				iy = applyPad(iy, inH)
			}
			for c := 0; c < channels; c++ {
				inBase := (n*channels + c) * inHW
				outIdx := (n*channels+c)*outHW + hw
				var val float32
				if mode == GridSampleNearest {
					if !math.IsNaN(float64(ix)) && !math.IsInf(float64(ix), 0) &&
						!math.IsNaN(float64(iy)) && !math.IsInf(float64(iy), 0) {
						nx := int(math.RoundToEven(float64(ix)))
						ny := int(math.RoundToEven(float64(iy)))
						if paddingMode != GridSamplePadZeros {
							nx = max(0, min(nx, inW-1))
							ny = max(0, min(ny, inH-1))
						}
						if nx >= 0 && nx < inW && ny >= 0 && ny < inH {
							val = input[inBase+ny*inW+nx]
						}
					}
				} else if paddingMode == GridSamplePadZeros {
					if ix > -1.0 && ix < float32(inW) && iy > -1.0 && iy < float32(inH) {
						x0 := int(math.Floor(float64(ix)))
						y0 := int(math.Floor(float64(iy)))
						x1 := x0 + 1
						y1 := y0 + 1
						wx1 := ix - float32(x0)
						wy1 := iy - float32(y0)
						wx0 := 1.0 - wx1
						wy0 := 1.0 - wy1
						if y0 >= 0 && y0 < inH && x0 >= 0 && x0 < inW {
							val += (wy0 * wx0) * input[inBase+y0*inW+x0]
						}
						if y0 >= 0 && y0 < inH && x1 >= 0 && x1 < inW {
							val += (wy0 * wx1) * input[inBase+y0*inW+x1]
						}
						if y1 >= 0 && y1 < inH && x0 >= 0 && x0 < inW {
							val += (wy1 * wx0) * input[inBase+y1*inW+x0]
						}
						if y1 >= 0 && y1 < inH && x1 >= 0 && x1 < inW {
							val += (wy1 * wx1) * input[inBase+y1*inW+x1]
						}
					}
				} else if !math.IsNaN(float64(ix)) && !math.IsInf(float64(ix), 0) &&
					!math.IsNaN(float64(iy)) && !math.IsInf(float64(iy), 0) {
					x0 := max(0, min(int(math.Floor(float64(ix))), inW-1))
					y0 := max(0, min(int(math.Floor(float64(iy))), inH-1))
					x1 := min(x0+1, inW-1)
					y1 := min(y0+1, inH-1)
					wx1 := ix - float32(x0)
					wy1 := iy - float32(y0)
					wx0 := 1.0 - wx1
					wy0 := 1.0 - wy1
					val = (wy0*wx0)*input[inBase+y0*inW+x0] +
						(wy0*wx1)*input[inBase+y0*inW+x1] +
						(wy1*wx0)*input[inBase+y1*inW+x0] +
						(wy1*wx1)*input[inBase+y1*inW+x1]
				}
				out[outIdx] = val
			}
		}
	}
	return out
}

func cpuTopK(input []float32, shape []int64, axis, k int, largest bool) ([]float32, []int32) {
	rank := len(shape)
	if axis < 0 {
		axis += rank
	}
	outer, axisSize, inner := 1, int(shape[axis]), 1
	for d := 0; d < axis; d++ {
		outer *= int(shape[d])
	}
	for d := axis + 1; d < rank; d++ {
		inner *= int(shape[d])
	}
	type pair struct {
		val float32
		idx int32
	}
	vals := make([]float32, outer*k*inner)
	idxs := make([]int32, outer*k*inner)
	buf := make([]pair, axisSize)
	for o := 0; o < outer; o++ {
		for in := 0; in < inner; in++ {
			for a := 0; a < axisSize; a++ {
				buf[a] = pair{val: input[(o*axisSize+a)*inner+in], idx: int32(a)}
			}
			slices.SortFunc(buf, func(a, b pair) int {
				aNaN := math.IsNaN(float64(a.val))
				bNaN := math.IsNaN(float64(b.val))
				if aNaN != bNaN {
					if !aNaN {
						return -1
					}
					return 1
				}
				if !aNaN && a.val != b.val {
					if largest {
						if a.val > b.val {
							return -1
						}
						return 1
					}
					if a.val < b.val {
						return -1
					}
					return 1
				}
				if a.idx < b.idx {
					return -1
				}
				if a.idx > b.idx {
					return 1
				}
				return 0
			})
			for i := 0; i < k; i++ {
				off := (o*k+i)*inner + in
				vals[off] = buf[i].val
				idxs[off] = buf[i].idx
			}
		}
	}
	return vals, idxs
}

func cpuGatherElements(data []float32, dataShape []int64, indices []int32, idxShape []int64, axis int) []float32 {
	rank := len(dataShape)
	if axis < 0 {
		axis += rank
	}
	dataStrides := make([]int, rank)
	outStrides := make([]int, rank)
	dataStrides[rank-1] = 1
	outStrides[rank-1] = 1
	for d := rank - 2; d >= 0; d-- {
		dataStrides[d] = dataStrides[d+1] * int(dataShape[d+1])
		outStrides[d] = outStrides[d+1] * int(idxShape[d+1])
	}
	total := 1
	for _, dim := range idxShape {
		total *= int(dim)
	}
	out := make([]float32, total)
	axisDim := int(dataShape[axis])
	for outIdx := 0; outIdx < total; outIdx++ {
		rem := outIdx
		srcIdx := 0
		for d := 0; d < rank; d++ {
			coord := rem / outStrides[d]
			rem %= outStrides[d]
			if d == axis {
				idx := int(indices[outIdx])
				if idx < 0 {
					idx += axisDim
				}
				idx = max(0, min(idx, axisDim-1))
				srcIdx += idx * dataStrides[d]
			} else {
				srcIdx += coord * dataStrides[d]
			}
		}
		out[outIdx] = data[srcIdx]
	}
	return out
}

func cpuTile(input []float32, inShape, repeats []int64) ([]float32, []int64) {
	rank := len(inShape)
	outShape := make([]int64, rank)
	outTotal := 1
	for d := 0; d < rank; d++ {
		outShape[d] = inShape[d] * repeats[d]
		outTotal *= int(outShape[d])
	}
	inStrides := make([]int, rank)
	outStrides := make([]int, rank)
	inStrides[rank-1] = 1
	outStrides[rank-1] = 1
	for d := rank - 2; d >= 0; d-- {
		inStrides[d] = inStrides[d+1] * int(inShape[d+1])
		outStrides[d] = outStrides[d+1] * int(outShape[d+1])
	}
	out := make([]float32, outTotal)
	for i := 0; i < outTotal; i++ {
		rem := i
		srcIdx := 0
		for d := 0; d < rank; d++ {
			coord := rem / outStrides[d]
			rem %= outStrides[d]
			srcIdx += (coord % int(inShape[d])) * inStrides[d]
		}
		out[i] = input[srcIdx]
	}
	return out, outShape
}

func cpuReduceSum(input []float32, shape []int64, axis int) []float32 {
	rank := len(shape)
	if axis < 0 {
		axis += rank
	}
	outer, axisSize, inner := 1, int(shape[axis]), 1
	for d := 0; d < axis; d++ {
		outer *= int(shape[d])
	}
	for d := axis + 1; d < rank; d++ {
		inner *= int(shape[d])
	}
	out := make([]float32, outer*inner)
	for o := 0; o < outer; o++ {
		for in := 0; in < inner; in++ {
			var acc float64
			for a := 0; a < axisSize; a++ {
				acc += float64(input[(o*axisSize+a)*inner+in])
			}
			out[o*inner+in] = float32(acc)
		}
	}
	return out
}

func cpuReduceMinMax(input []float32, shape []int64, axis int, isMin bool) []float32 {
	rank := len(shape)
	if axis < 0 {
		axis += rank
	}
	outer, axisSize, inner := 1, int(shape[axis]), 1
	for d := 0; d < axis; d++ {
		outer *= int(shape[d])
	}
	for d := axis + 1; d < rank; d++ {
		inner *= int(shape[d])
	}
	out := make([]float32, outer*inner)
	for o := 0; o < outer; o++ {
		for in := 0; in < inner; in++ {
			best := float32(math.Inf(-1))
			if isMin {
				best = float32(math.Inf(1))
			}
			hasNaN := false
			for a := 0; a < axisSize; a++ {
				v := input[(o*axisSize+a)*inner+in]
				if math.IsNaN(float64(v)) {
					hasNaN = true
				} else if isMin {
					if v < best {
						best = v
					}
				} else if v > best {
					best = v
				}
			}
			if hasNaN {
				out[o*inner+in] = float32(math.NaN())
			} else {
				out[o*inner+in] = best
			}
		}
	}
	return out
}

func cpuArgMax(input []float32, rows, cols int) []int32 {
	out := make([]int32, rows)
	for r := 0; r < rows; r++ {
		best := float32(math.Inf(-1))
		bestIdx := -1
		for c := 0; c < cols; c++ {
			v := input[r*cols+c]
			if !math.IsNaN(float64(v)) {
				if bestIdx == -1 || v > best {
					best = v
					bestIdx = c
				}
			}
		}
		if bestIdx < 0 {
			bestIdx = 0
		}
		out[r] = int32(bestIdx)
	}
	return out
}

func TestVulkanV2CGridSample2DParity(t *testing.T) {
	d, _ := requireVulkanDevice(t)

	const (
		batch    = 2
		channels = 7
		inH      = 5
		inW      = 6
		outH     = 4
		outW     = 5
	)
	rawIn := makePattern(batch*channels*inH*inW, 0.25, 11)
	rawGrid := make([]float32, batch*outH*outW*2)
	for i := range rawGrid {
		// Include interior, boundary, and out-of-bounds coordinates in [-1.45, 1.45].
		rawGrid[i] = float32(((i*37+13)%59)-29) * 0.05
	}

	modes := []struct {
		name string
		mode GridSampleMode
	}{
		{"Bilinear", GridSampleBilinear},
		{"Nearest", GridSampleNearest},
	}
	pads := []struct {
		name string
		pad  GridSamplePaddingMode
	}{
		{"Zeros", GridSamplePadZeros},
		{"Border", GridSamplePadBorder},
		{"Reflection", GridSamplePadReflection},
	}

	for _, dt := range []DType{Float32, Float16} {
		qIn := quantizeRef(rawIn, dt)
		qGrid := quantizeRef(rawGrid, dt)
		tol := 1e-5
		if dt == Float16 {
			tol = 1e-2
		}

		for _, m := range modes {
			for _, p := range pads {
				for _, align := range []bool{false, true} {
					name := fmt.Sprintf("%s_%s_%s_align%t", dt, m.name, p.name, align)
					t.Run(name, func(t *testing.T) {
						inT := requireTypedTensorVulkan(t, d, dt, batch, channels, inH, inW)
						gridT := requireTypedTensorVulkan(t, d, dt, batch, outH, outW, 2)
						dstT := requireTypedTensorVulkan(t, d, dt, batch, channels, outH, outW)
						uploadTyped(t, inT, rawIn)
						uploadTyped(t, gridT, rawGrid)

						runScopeOnce(t, d, func(s *Scope) {
							requireError(t, s.GridSample2D(inT, gridT, dstT, m.mode, p.pad, align), nil)
						})

						got := downloadTyped(t, dstT)
						want := cpuGridSample2D(qIn, qGrid, batch, channels, inH, inW, outH, outW, m.mode, p.pad, align)
						assertParity(t, name, got, want, tol)
					})
				}
			}
		}
	}
}

func TestVulkanV2CTopKParityAndTieBreaking(t *testing.T) {
	d, _ := requireVulkanDevice(t)

	cases := []struct {
		name    string
		shape   []int64
		axis    int
		k       int
		largest bool
		sorted  bool
		ties    bool
		withNaN bool
	}{
		{"SmallLast_Largest", []int64{3, 19}, -1, 5, true, true, false, false},
		{"SmallLast_Smallest", []int64{3, 19}, 1, 5, false, true, false, false},
		{"MiddleAxis_Largest", []int64{2, 23, 5}, 1, 7, true, true, false, false},
		{"TieBreaking_Largest", []int64{4, 37}, -1, 12, true, true, true, false},
		{"TieBreaking_Smallest", []int64{4, 37}, -1, 12, false, false, true, false},
		{"WithNaN_Largest", []int64{2, 17}, -1, 17, true, true, false, true},
		{"WithNaN_Smallest", []int64{2, 17}, -1, 17, false, true, false, true},
		{"RFDETRStream_3000_K300", []int64{2, 3000}, -1, 300, true, true, true, false},
		{"FullSharedMem_1500_K1200", []int64{2, 1500}, -1, 1200, true, true, false, false},
		{"GlobalBitonic_2500_K1100", []int64{2, 2500}, -1, 1100, true, true, true, false},
	}

	for _, dt := range []DType{Float32, Float16} {
		for _, tc := range cases {
			name := fmt.Sprintf("%s_%s", dt, tc.name)
			t.Run(name, func(t *testing.T) {
				total := int64(1)
				for _, dim := range tc.shape {
					total *= dim
				}
				raw := make([]float32, total)
				for i := range raw {
					if tc.ties {
						// Heavy ties to stress deterministic smaller-original-index-first tie-breaking.
						raw[i] = float32(((i*13 + 7) % 9) - 4)
					} else {
						raw[i] = float32(((i*193+17)%1009)-504) * 0.01
					}
				}
				if tc.withNaN {
					raw[2] = float32(math.NaN())
					raw[7] = float32(math.NaN())
					raw[17+4] = float32(math.NaN())
				}

				qIn := quantizeRef(raw, dt)
				wantVals, wantIdxs := cpuTopK(qIn, tc.shape, tc.axis, tc.k, tc.largest)

				outShape := slices.Clone(tc.shape)
				axis := tc.axis
				if axis < 0 {
					axis += len(outShape)
				}
				outShape[axis] = int64(tc.k)

				inT := requireTypedTensorVulkan(t, d, dt, tc.shape...)
				valT := requireTypedTensorVulkan(t, d, dt, outShape...)
				idxT := requireTypedTensorVulkan(t, d, Int32, outShape...)
				uploadTyped(t, inT, raw)

				runScopeOnce(t, d, func(s *Scope) {
					requireError(t, s.TopK(inT, valT, idxT, tc.axis, tc.k, tc.largest, tc.sorted), nil)
				})

				gotVals := downloadTyped(t, valT)
				gotIdxs := make([]int32, len(wantIdxs))
				requireError(t, idxT.DownloadInt32Into(gotIdxs), nil)

				for i := range wantIdxs {
					if gotIdxs[i] != wantIdxs[i] {
						t.Fatalf("%s: idx[%d] = %d, want %d (gotVal=%g wantVal=%g)",
							name, i, gotIdxs[i], wantIdxs[i], gotVals[i], wantVals[i])
					}
					if math.IsNaN(float64(wantVals[i])) {
						if !math.IsNaN(float64(gotVals[i])) {
							t.Fatalf("%s: val[%d] = %g, want NaN", name, i, gotVals[i])
						}
					} else if gotVals[i] != wantVals[i] {
						t.Fatalf("%s: val[%d] = %g, want %g", name, i, gotVals[i], wantVals[i])
					}
				}
			})
		}
	}
}

func TestVulkanV2CGatherElementsAndTopKChain(t *testing.T) {
	d, rt := requireVulkanDevice(t)

	// 1. 3D fast path (matching non-axis dims) with negative index wrap across Float32, Float16, Int32.
	t.Run("3DFastPath_NegativeWrap", func(t *testing.T) {
		dataShape := []int64{2, 6, 4}
		idxShape := []int64{2, 3, 4}
		indices := []int32{
			0, -1, 2, -6, 5, -2, 1, -4, 3, 0, -5, 4,
			-1, 1, -3, 2, 0, 5, -6, 3, 4, -2, 2, -1,
		}

		for _, dt := range []DType{Float32, Float16} {
			raw := makePattern(2*6*4, 0.2, 23)
			qData := quantizeRef(raw, dt)
			dataT := requireTypedTensorVulkan(t, d, dt, dataShape...)
			idxT := requireTypedTensorVulkan(t, d, Int32, idxShape...)
			dstT := requireTypedTensorVulkan(t, d, dt, idxShape...)
			uploadTyped(t, dataT, raw)
			requireError(t, idxT.UploadInt32(indices), nil)

			runScopeOnce(t, d, func(s *Scope) {
				requireError(t, s.GatherElements(dataT, idxT, dstT, 1), nil)
			})

			got := downloadTyped(t, dstT)
			want := cpuGatherElements(qData, dataShape, indices, idxShape, 1)
			assertParity(t, fmt.Sprintf("GatherElements_3D_%s", dt), got, want, 1e-6)
		}

		// Int32 data path.
		rawI32 := make([]int32, 2*6*4)
		rawF32 := make([]float32, 2*6*4)
		for i := range rawI32 {
			rawI32[i] = int32(i*7 - 100)
			rawF32[i] = float32(rawI32[i])
		}
		dataI32 := requireTypedTensorVulkan(t, d, Int32, dataShape...)
		idxT := requireTypedTensorVulkan(t, d, Int32, idxShape...)
		dstI32 := requireTypedTensorVulkan(t, d, Int32, idxShape...)
		requireError(t, dataI32.UploadInt32(rawI32), nil)
		requireError(t, idxT.UploadInt32(indices), nil)
		runScopeOnce(t, d, func(s *Scope) {
			requireError(t, s.GatherElements(dataI32, idxT, dstI32, 1), nil)
		})
		gotI32 := make([]int32, len(indices))
		requireError(t, dstI32.DownloadInt32Into(gotI32), nil)
		wantF := cpuGatherElements(rawF32, dataShape, indices, idxShape, 1)
		for i := range gotI32 {
			if gotI32[i] != int32(wantF[i]) {
				t.Fatalf("GatherElements_Int32[%d] = %d, want %d", i, gotI32[i], int32(wantF[i]))
			}
		}
	})

	// 2. General ND path (non-matching non-axis dims, 4D, negative axis).
	t.Run("GeneralND_4D", func(t *testing.T) {
		dataShape := []int64{2, 4, 5, 3}
		idxShape := []int64{2, 2, 3, 2}
		indices := make([]int32, 2*2*3*2)
		for i := range indices {
			indices[i] = int32((i % 9) - 4) // covers [-4..4] wrapping into [0..4]
		}
		for _, dt := range []DType{Float32, Float16} {
			raw := makePattern(2*4*5*3, 0.15, 41)
			qData := quantizeRef(raw, dt)
			dataT := requireTypedTensorVulkan(t, d, dt, dataShape...)
			idxT := requireTypedTensorVulkan(t, d, Int32, idxShape...)
			dstT := requireTypedTensorVulkan(t, d, dt, idxShape...)
			uploadTyped(t, dataT, raw)
			requireError(t, idxT.UploadInt32(indices), nil)

			runScopeOnce(t, d, func(s *Scope) {
				requireError(t, s.GatherElements(dataT, idxT, dstT, -2), nil)
			})
			got := downloadTyped(t, dstT)
			want := cpuGatherElements(qData, dataShape, indices, idxShape, -2)
			assertParity(t, fmt.Sprintf("GatherElements_4D_%s", dt), got, want, 1e-6)
		}
	})

	// 3. Zero-readback single-VkCommandBuffer chain: TopK -> Tile -> GatherElements.
	t.Run("SingleScope_TopK_Tile_GatherElements", func(t *testing.T) {
		const (
			batch = 2
			nCand = 128
			k     = 16
			featD = 8
		)
		scoresRaw := makePattern(batch*nCand, 0.1, 71)
		featsRaw := makePattern(batch*nCand*featD, 0.2, 83)

		scoresT := requireTypedTensorVulkan(t, d, Float32, batch, nCand)
		featsT := requireTypedTensorVulkan(t, d, Float32, batch, nCand, featD)
		topValsT := requireTypedTensorVulkan(t, d, Float32, batch, k)
		topIdxT := requireTypedTensorVulkan(t, d, Int32, batch, k)
		tiledIdxT := requireTypedTensorVulkan(t, d, Int32, batch, k, featD)
		gatheredT := requireTypedTensorVulkan(t, d, Float32, batch, k, featD)

		uploadTyped(t, scoresT, scoresRaw)
		uploadTyped(t, featsT, featsRaw)

		topIdxView := requireViewVulkan(t, topIdxT, batch, k, 1)

		before := rt.ResourceSnapshot()
		runScopeOnce(t, d, func(s *Scope) {
			requireError(t, s.TopK(scoresT, topValsT, topIdxT, -1, k, true, true), nil)
			requireError(t, s.Tile(topIdxView, tiledIdxT, []int64{1, 1, featD}), nil)
			requireError(t, s.GatherElements(featsT, tiledIdxT, gatheredT, 1), nil)
		})
		after := rt.ResourceSnapshot()
		if after.SubmittedCommands-before.SubmittedCommands != 1 {
			t.Fatalf("expected 1 single VkCommandBuffer submit, got %d", after.SubmittedCommands-before.SubmittedCommands)
		}

		_, wantTopIdx := cpuTopK(scoresRaw, []int64{batch, nCand}, -1, k, true)
		wantTiled := make([]int32, batch*k*featD)
		for b := 0; b < batch; b++ {
			for q := 0; q < k; q++ {
				for f := 0; f < featD; f++ {
					wantTiled[(b*k+q)*featD+f] = wantTopIdx[b*k+q]
				}
			}
		}
		wantGathered := cpuGatherElements(featsRaw, []int64{batch, nCand, featD}, wantTiled, []int64{batch, k, featD}, 1)
		gotGathered := downloadTyped(t, gatheredT)
		assertParity(t, "TopK_Tile_GatherElements", gotGathered, wantGathered, 1e-6)
	})
}

func TestVulkanV2CGatherRowsParity(t *testing.T) {
	d, _ := requireVulkanDevice(t)

	const (
		vocab = 32
		dim   = 65
	)
	rows := []int64{31, 0, 5, 5, 17, 12, 0}
	raw := makePattern(vocab*dim, 0.2, 101)

	combos := []struct {
		name  string
		srcDT DType
		dstDT DType
	}{
		{"F32_to_F32", Float32, Float32},
		{"F16_to_F16", Float16, Float16},
		{"BF16_to_BF16", BFloat16, BFloat16},
		{"F16_to_F32", Float16, Float32},
		{"BF16_to_F32", BFloat16, Float32},
	}

	for _, c := range combos {
		t.Run(c.name, func(t *testing.T) {
			qSrc := quantizeRef(raw, c.srcDT)
			srcT := requireTypedTensorVulkan(t, d, c.srcDT, vocab, dim)
			dstT := requireTypedTensorVulkan(t, d, c.dstDT, int64(len(rows)), dim)
			uploadTyped(t, srcT, raw)

			runScopeOnce(t, d, func(s *Scope) {
				requireError(t, s.GatherRows(srcT, rows, dstT), nil)
			})

			got := downloadTyped(t, dstT)
			want := make([]float32, len(rows)*dim)
			for i, r := range rows {
				copy(want[i*dim:(i+1)*dim], qSrc[int(r)*dim:int(r+1)*dim])
			}
			assertParity(t, c.name, got, want, 1e-6)
		})
	}
}

func TestVulkanV2CTileParity(t *testing.T) {
	d, _ := requireVulkanDevice(t)

	inShape := []int64{2, 3, 4}
	repeats := []int64{2, 1, 3}
	raw := makePattern(2*3*4, 0.25, 131)

	for _, dt := range []DType{Float32, Float16} {
		t.Run(dt.String(), func(t *testing.T) {
			qIn := quantizeRef(raw, dt)
			want, outShape := cpuTile(qIn, inShape, repeats)
			inT := requireTypedTensorVulkan(t, d, dt, inShape...)
			dstT := requireTypedTensorVulkan(t, d, dt, outShape...)
			uploadTyped(t, inT, raw)

			runScopeOnce(t, d, func(s *Scope) {
				requireError(t, s.Tile(inT, dstT, repeats), nil)
			})
			got := downloadTyped(t, dstT)
			assertParity(t, "Tile_"+dt.String(), got, want, 1e-6)
		})
	}

	t.Run("Int32", func(t *testing.T) {
		rawI32 := make([]int32, 2*3*4)
		rawF32 := make([]float32, 2*3*4)
		for i := range rawI32 {
			rawI32[i] = int32(i*3 - 10)
			rawF32[i] = float32(rawI32[i])
		}
		wantF, outShape := cpuTile(rawF32, inShape, repeats)
		inT := requireTypedTensorVulkan(t, d, Int32, inShape...)
		dstT := requireTypedTensorVulkan(t, d, Int32, outShape...)
		requireError(t, inT.UploadInt32(rawI32), nil)

		runScopeOnce(t, d, func(s *Scope) {
			requireError(t, s.Tile(inT, dstT, repeats), nil)
		})
		got := make([]int32, len(wantF))
		requireError(t, dstT.DownloadInt32Into(got), nil)
		for i := range got {
			if got[i] != int32(wantF[i]) {
				t.Fatalf("Tile_Int32[%d] = %d, want %d", i, got[i], int32(wantF[i]))
			}
		}
	})
}

func TestVulkanV2CReduceSumAndMinMaxParity(t *testing.T) {
	d, _ := requireVulkanDevice(t)

	shape := []int64{2, 5, 17}
	raw := makePattern(2*5*17, 0.25, 151)

	for _, dt := range []DType{Float32, Float16} {
		qIn := quantizeRef(raw, dt)
		sumTol := 1e-4
		mmTol := 1e-6
		if dt == Float16 {
			sumTol = 2e-2
			mmTol = 1e-3
		}

		for _, axis := range []int{-1, 1, 0} {
			normAxis := axis
			if normAxis < 0 {
				normAxis += len(shape)
			}
			var dstShape []int64
			for i, dim := range shape {
				if i != normAxis {
					dstShape = append(dstShape, dim)
				}
			}

			t.Run(fmt.Sprintf("%s_axis%d", dt, axis), func(t *testing.T) {
				inT := requireTypedTensorVulkan(t, d, dt, shape...)
				sumT := requireTypedTensorVulkan(t, d, dt, dstShape...)
				maxT := requireTypedTensorVulkan(t, d, dt, dstShape...)
				minT := requireTypedTensorVulkan(t, d, dt, dstShape...)
				uploadTyped(t, inT, raw)

				runScopeOnce(t, d, func(s *Scope) {
					requireError(t, s.ReduceSum(inT, sumT, axis), nil)
					requireError(t, s.ReduceMax(inT, maxT, axis), nil)
					requireError(t, s.ReduceMin(inT, minT, axis), nil)
				})

				assertParity(t, "ReduceSum", downloadTyped(t, sumT), cpuReduceSum(qIn, shape, axis), sumTol)
				assertParity(t, "ReduceMax", downloadTyped(t, maxT), cpuReduceMinMax(qIn, shape, axis, false), mmTol)
				assertParity(t, "ReduceMin", downloadTyped(t, minT), cpuReduceMinMax(qIn, shape, axis, true), mmTol)
			})
		}

		// Verify strict NaN propagation on ReduceMax and ReduceMin (last axis & strided).
		t.Run(fmt.Sprintf("%s_NaNPropagation", dt), func(t *testing.T) {
			nanIn := []float32{
				1.0, float32(math.NaN()), 3.0, 2.0,
				-5.0, -2.0, 4.0, 1.0,
			}
			inT := requireTypedTensorVulkan(t, d, dt, 2, 4)
			maxLast := requireTypedTensorVulkan(t, d, dt, 2)
			minLast := requireTypedTensorVulkan(t, d, dt, 2)
			maxStrided := requireTypedTensorVulkan(t, d, dt, 4)
			minStrided := requireTypedTensorVulkan(t, d, dt, 4)
			uploadTyped(t, inT, nanIn)

			runScopeOnce(t, d, func(s *Scope) {
				requireError(t, s.ReduceMax(inT, maxLast, -1), nil)
				requireError(t, s.ReduceMin(inT, minLast, -1), nil)
				requireError(t, s.ReduceMax(inT, maxStrided, 0), nil)
				requireError(t, s.ReduceMin(inT, minStrided, 0), nil)
			})

			gMaxL := downloadTyped(t, maxLast)
			gMinL := downloadTyped(t, minLast)
			if !math.IsNaN(float64(gMaxL[0])) || gMaxL[1] != 4.0 {
				t.Fatalf("%s ReduceMax last-axis NaN got %v, want [NaN 4]", dt, gMaxL)
			}
			if !math.IsNaN(float64(gMinL[0])) || gMinL[1] != -5.0 {
				t.Fatalf("%s ReduceMin last-axis NaN got %v, want [NaN -5]", dt, gMinL)
			}

			gMaxS := downloadTyped(t, maxStrided)
			gMinS := downloadTyped(t, minStrided)
			if !math.IsNaN(float64(gMaxS[1])) || gMaxS[2] != 4.0 {
				t.Fatalf("%s ReduceMax strided NaN got %v", dt, gMaxS)
			}
			if !math.IsNaN(float64(gMinS[1])) || gMinS[0] != -5.0 {
				t.Fatalf("%s ReduceMin strided NaN got %v", dt, gMinS)
			}
		})
	}
}

func TestVulkanV2CArgMaxAndSwiGLUSplitParity(t *testing.T) {
	d, _ := requireVulkanDevice(t)

	for _, dt := range []DType{Float32, Float16} {
		t.Run("ArgMax_"+dt.String(), func(t *testing.T) {
			const rows, cols = 5, 311
			raw := make([]float32, rows*cols)
			// Row 0: normal unique max
			for c := 0; c < cols; c++ {
				raw[c] = float32((c*17)%101) * 0.01
			}
			// Row 1: tie-breaking -> lowest index wins (indices 42 and 290 share max 9.5)
			for c := 0; c < cols; c++ {
				raw[cols+c] = -1.0
			}
			raw[cols+42] = 9.5
			raw[cols+290] = 9.5
			// Row 2: NaNs ignored when non-NaN present
			for c := 0; c < cols; c++ {
				raw[2*cols+c] = float32(math.NaN())
			}
			raw[2*cols+123] = -100.0
			raw[2*cols+250] = -100.0
			// Row 3: all NaNs -> yields 0
			for c := 0; c < cols; c++ {
				raw[3*cols+c] = float32(math.NaN())
			}
			// Row 4: -Inf beats NaN
			for c := 0; c < cols; c++ {
				raw[4*cols+c] = float32(math.NaN())
			}
			raw[4*cols+77] = float32(math.Inf(-1))

			qIn := quantizeRef(raw, dt)
			want := cpuArgMax(qIn, rows, cols)

			inT := requireTypedTensorVulkan(t, d, dt, rows, cols)
			dstT := requireTypedTensorVulkan(t, d, Int32, rows)
			uploadTyped(t, inT, raw)

			runScopeOnce(t, d, func(s *Scope) {
				requireError(t, s.ArgMax(inT, dstT), nil)
			})

			got := make([]int32, rows)
			requireError(t, dstT.DownloadInt32Into(got), nil)
			for r := 0; r < rows; r++ {
				if got[r] != want[r] {
					t.Fatalf("ArgMax_%s row %d = %d, want %d", dt, r, got[r], want[r])
				}
			}
		})

		t.Run("SwiGLUSplit_"+dt.String(), func(t *testing.T) {
			const rows, hidden = 7, 65
			raw := makePattern(rows*2*hidden, 0.2, 173)
			qIn := quantizeRef(raw, dt)

			inT := requireTypedTensorVulkan(t, d, dt, rows, 2*hidden)
			dstT := requireTypedTensorVulkan(t, d, dt, rows, hidden)
			uploadTyped(t, inT, raw)

			runScopeOnce(t, d, func(s *Scope) {
				requireError(t, s.SwiGLUSplit(inT, dstT), nil)
			})

			got := downloadTyped(t, dstT)
			want := make([]float32, rows*hidden)
			for r := 0; r < rows; r++ {
				for c := 0; c < hidden; c++ {
					g := float64(qIn[r*2*hidden+c])
					u := float64(qIn[r*2*hidden+hidden+c])
					want[r*hidden+c] = float32((g / (1.0 + math.Exp(-g))) * u)
				}
			}
			tol := 1e-5
			if dt == Float16 {
				tol = 1e-2
			}
			assertParity(t, "SwiGLUSplit_"+dt.String(), got, want, tol)
		})
	}
}

func cpuLayerNorm(input, weight, bias []float32, rows, width int, eps float32) []float32 {
	out := make([]float32, rows*width)
	for r := 0; r < rows; r++ {
		var mean float64
		for c := 0; c < width; c++ {
			mean += float64(input[r*width+c])
		}
		mean /= float64(width)
		var variance float64
		for c := 0; c < width; c++ {
			d := float64(input[r*width+c]) - mean
			variance += d * d
		}
		variance /= float64(width)
		invStd := 1.0 / math.Sqrt(variance+float64(eps))
		for c := 0; c < width; c++ {
			v := (float64(input[r*width+c]) - mean) * invStd * float64(weight[c])
			if bias != nil {
				v += float64(bias[c])
			}
			out[r*width+c] = float32(v)
		}
	}
	return out
}

func cpuSDPA(q, k, v []float32, batch, heads, seqQ, seqK, headDim, valDim int, scale float32) []float32 {
	out := make([]float32, batch*heads*seqQ*valDim)
	scores := make([]float64, seqK)
	for b := 0; b < batch; b++ {
		for h := 0; h < heads; h++ {
			qBase := (b*heads + h) * seqQ * headDim
			kBase := (b*heads + h) * seqK * headDim
			vBase := (b*heads + h) * seqK * valDim
			oBase := (b*heads + h) * seqQ * valDim
			for i := 0; i < seqQ; i++ {
				maxS := math.Inf(-1)
				for j := 0; j < seqK; j++ {
					var dot float64
					for d := 0; d < headDim; d++ {
						dot += float64(q[qBase+i*headDim+d]) * float64(k[kBase+j*headDim+d])
					}
					s := dot * float64(scale)
					scores[j] = s
					if s > maxS {
						maxS = s
					}
				}
				var sum float64
				for j := 0; j < seqK; j++ {
					scores[j] = math.Exp(scores[j] - maxS)
					sum += scores[j]
				}
				for vd := 0; vd < valDim; vd++ {
					var acc float64
					for j := 0; j < seqK; j++ {
						acc += (scores[j] / sum) * float64(v[vBase+j*valDim+vd])
					}
					out[oBase+i*valDim+vd] = float32(acc)
				}
			}
		}
	}
	return out
}

func cpuBatchedMatMul3D(a, b []float32, batch, m, k, n int) []float32 {
	out := make([]float32, batch*m*n)
	for bi := 0; bi < batch; bi++ {
		for i := 0; i < m; i++ {
			for j := 0; j < n; j++ {
				var acc float64
				for p := 0; p < k; p++ {
					acc += float64(a[(bi*m+i)*k+p]) * float64(b[(bi*k+p)*n+j])
				}
				out[(bi*m+i)*n+j] = float32(acc)
			}
		}
	}
	return out
}

// TestVulkanWaveV2C_RFDETRSyntheticPipeline runs the full end-to-end RF-DETR
// synthetic pipeline:
//
//	Conv2D -> LayerNorm -> SDPA -> ReduceMax -> TopK -> Tile -> GatherElements -> GridSample2D -> BatchedMatMul
//
// inside a single gpu.Scope (ScopeSubmits == 1) for both Float32 and Float16,
// exercising both the default UMA path and WithForceStaging(true).
func TestVulkanWaveV2C_RFDETRSyntheticPipeline(t *testing.T) {
	// Skip cleanly if Vulkan is unavailable on this host.
	dCheck, _ := requireVulkanDevice(t)
	_ = dCheck

	const (
		batch   = 1
		inC     = 16
		featC   = 32
		featH   = 8
		featW   = 8
		numTok  = featH * featW // 64 spatial tokens
		heads   = 4
		headDim = featC / heads // 8
		numCls  = 10
		topK    = 16
		outDim  = 16
		lnEps   = float32(1e-5)
		convPad = 1
	)
	scale := float32(1.0 / math.Sqrt(float64(headDim)))

	imgRaw := makePattern(batch*inC*featH*featW, 0.15, 201)
	convWRaw := makePattern(featC*inC*3*3, 0.05, 202)
	convBRaw := makePattern(featC, 0.05, 203)
	lnWRaw := make([]float32, featC)
	lnBRaw := make([]float32, featC)
	for i := range lnWRaw {
		lnWRaw[i] = 1.0 + float32(i%5)*0.02
		lnBRaw[i] = float32((i%7)-3) * 0.01
	}
	clsWRaw := makePattern(featC*numCls, 0.12, 204)
	refPtsRaw := make([]float32, batch*numTok*2)
	for i := 0; i < numTok; i++ {
		y := i / featW
		x := i % featW
		refPtsRaw[i*2] = (float32(x)+0.5)/float32(featW)*1.8 - 0.9
		refPtsRaw[i*2+1] = (float32(y)+0.5)/float32(featH)*1.8 - 0.9
	}
	decWRaw := makePattern(batch*featC*outDim, 0.1, 205)

	configs := []struct {
		name         string
		dt           DType
		forceStaging bool
	}{
		{"F32_Default", Float32, false},
		{"F32_ForceStaging", Float32, true},
		{"F16_Default", Float16, false},
		{"F16_ForceStaging", Float16, true},
	}

	for _, cfg := range configs {
		t.Run(cfg.name, func(t *testing.T) {
			var opts []vulkan.Option
			if cfg.forceStaging {
				opts = append(opts, vulkan.WithForceStaging(true))
			}
			d, rt, err := openVulkanIsolated(opts...)
			if errors.Is(err, ErrBackendUnavailable) {
				t.Skipf("Vulkan unavailable: %v", err)
			}
			requireError(t, err, nil)
			t.Cleanup(func() {
				requireError(t, d.Close(), nil)
				requireError(t, rt.Close(), nil)
			})

			dt := cfg.dt
			imgT := requireTypedTensorVulkan(t, d, dt, batch, inC, featH, featW)
			convWT := requireTypedTensorVulkan(t, d, dt, featC, inC, 3, 3)
			convBT := requireTypedTensorVulkan(t, d, dt, featC)
			featMapT := requireTypedTensorVulkan(t, d, dt, batch, featC, featH, featW)

			tokTransT := requireTypedTensorVulkan(t, d, dt, batch, numTok, featC)
			lnWT := requireTypedTensorVulkan(t, d, dt, featC)
			lnBT := requireTypedTensorVulkan(t, d, dt, featC)
			lnOutT := requireTypedTensorVulkan(t, d, dt, batch, numTok, featC)

			qkvHeadsT := requireTypedTensorVulkan(t, d, dt, batch, heads, numTok, headDim)
			sdpaOutT := requireTypedTensorVulkan(t, d, dt, batch, heads, numTok, headDim)
			sdpaFlatT := requireTypedTensorVulkan(t, d, dt, batch, numTok, featC)

			clsWT := requireTypedTensorVulkan(t, d, dt, featC, numCls)
			logitsT := requireTypedTensorVulkan(t, d, dt, numTok, numCls)

			maxScoresT := requireTypedTensorVulkan(t, d, dt, batch, numTok)
			topValsT := requireTypedTensorVulkan(t, d, dt, batch, topK)
			topIdxT := requireTypedTensorVulkan(t, d, Int32, batch, topK)
			tiledIdxT := requireTypedTensorVulkan(t, d, Int32, batch, topK, 2)

			refPtsT := requireTypedTensorVulkan(t, d, dt, batch, numTok, 2)
			selGridT := requireTypedTensorVulkan(t, d, dt, batch, topK, 2)

			sampledT := requireTypedTensorVulkan(t, d, dt, batch, featC, topK, 1)
			sampledTransT := requireTypedTensorVulkan(t, d, dt, batch, topK, featC)
			decWT := requireTypedTensorVulkan(t, d, dt, batch, featC, outDim)
			finalOutT := requireTypedTensorVulkan(t, d, dt, batch, topK, outDim)

			uploadTyped(t, imgT, imgRaw)
			uploadTyped(t, convWT, convWRaw)
			uploadTyped(t, convBT, convBRaw)
			uploadTyped(t, lnWT, lnWRaw)
			uploadTyped(t, lnBT, lnBRaw)
			uploadTyped(t, clsWT, clsWRaw)
			uploadTyped(t, refPtsT, refPtsRaw)
			uploadTyped(t, decWT, decWRaw)

			// Views for zero-copy shape transitions inside the single scope.
			featMapFlatView := requireViewVulkan(t, featMapT, batch, featC, numTok)
			lnHeadsView := requireViewVulkan(t, lnOutT, batch, numTok, heads, headDim)
			sdpaTransView := requireViewVulkan(t, sdpaFlatT, batch, numTok, heads, headDim)
			sdpa2DView := requireViewVulkan(t, sdpaFlatT, numTok, featC)
			logits3DView := requireViewVulkan(t, logitsT, batch, numTok, numCls)
			topIdx3DView := requireViewVulkan(t, topIdxT, batch, topK, 1)
			selGrid4DView := requireViewVulkan(t, selGridT, batch, topK, 1, 2)
			sampled3DView := requireViewVulkan(t, sampledT, batch, featC, topK)

			ctx := context.Background()
			before := rt.ResourceSnapshot()

			scope := requireScope(t, d)
			// 1. Conv2D (backbone)
			requireError(t, scope.Conv2D(imgT, convWT, convBT, featMapT, Conv2DConfig{
				Strides: [2]int64{1, 1}, Pads: [4]int64{convPad, convPad, convPad, convPad},
				Dilations: [2]int64{1, 1}, Groups: 1, Activation: Conv2DActivationSiLU,
			}), nil)
			// 2. Transpose [1, C, HW] -> [1, HW, C] + LayerNorm
			requireError(t, scope.Transpose(featMapFlatView, tokTransT, []int{0, 2, 1}), nil)
			requireError(t, scope.LayerNorm(tokTransT, lnWT, lnBT, lnOutT, lnEps), nil)
			// 3. Transpose [1, N, H, D] -> [1, H, N, D] + SDPA + Transpose back + class head MatMul
			requireError(t, scope.Transpose(lnHeadsView, qkvHeadsT, []int{0, 2, 1, 3}), nil)
			requireError(t, scope.ScaledDotProductAttention(qkvHeadsT, qkvHeadsT, qkvHeadsT, nil, sdpaOutT, scale), nil)
			requireError(t, scope.Transpose(sdpaOutT, sdpaTransView, []int{0, 2, 1, 3}), nil)
			requireError(t, scope.MatMul(sdpa2DView, clsWT, logitsT), nil)
			// 4. ReduceMax over classes -> [1, N]
			requireError(t, scope.ReduceMax(logits3DView, maxScoresT, -1), nil)
			// 5. TopK proposals -> [1, topK] values & GPU-resident Int32 indices
			requireError(t, scope.TopK(maxScoresT, topValsT, topIdxT, -1, topK, true, true), nil)
			// 6. Tile Int32 indices [1, topK, 1] -> [1, topK, 2]
			requireError(t, scope.Tile(topIdx3DView, tiledIdxT, []int64{1, 1, 2}), nil)
			// 7. GatherElements sampling coordinates [1, N, 2] -> [1, topK, 2]
			requireError(t, scope.GatherElements(refPtsT, tiledIdxT, selGridT, 1), nil)
			// 8. GridSample2D on backbone feature map [1, C, H, W] at gathered coords [1, topK, 1, 2]
			requireError(t, scope.GridSample2D(featMapT, selGrid4DView, sampledT, GridSampleBilinear, GridSamplePadZeros, false), nil)
			// 9. Transpose [1, C, topK] -> [1, topK, C] + BatchedMatMul decoder projection -> [1, topK, outDim]
			requireError(t, scope.Transpose(sampled3DView, sampledTransT, []int{0, 2, 1}), nil)
			requireError(t, scope.BatchedMatMul(sampledTransT, decWT, finalOutT), nil)

			requireError(t, scope.Submit(ctx), nil)
			requireError(t, scope.Wait(ctx), nil)

			after := rt.ResourceSnapshot()
			if sub := after.SubmittedCommands - before.SubmittedCommands; sub != 1 {
				t.Fatalf("%s: expected ScopeSubmits=1, got %d", cfg.name, sub)
			}
			if comp := after.CompletedCommands - before.CompletedCommands; comp != 1 {
				t.Fatalf("%s: expected CompletedCommands delta=1, got %d", cfg.name, comp)
			}
			if cfg.forceStaging && after.StagingUploads == 0 {
				t.Fatalf("%s: expected staging uploads > 0 with WithForceStaging(true)", cfg.name)
			}

			gotFinal := downloadTyped(t, finalOutT)
			gotTopIdx := make([]int32, topK)
			requireError(t, topIdxT.DownloadInt32Into(gotTopIdx), nil)

			// Compute exact CPU reference pipeline.
			qImg := quantizeRef(imgRaw, dt)
			qConvW := quantizeRef(convWRaw, dt)
			qConvB := quantizeRef(convBRaw, dt)
			qLnW := quantizeRef(lnWRaw, dt)
			qLnB := quantizeRef(lnBRaw, dt)
			qClsW := quantizeRef(clsWRaw, dt)
			qRefPts := quantizeRef(refPtsRaw, dt)
			qDecW := quantizeRef(decWRaw, dt)

			refFeat := cpuConv2D(qImg, qConvW, qConvB, batch, inC, featH, featW, featC, featH, featW, 3, 3, 1, 1, convPad, convPad, 1, 1, 1, Conv2DActivationSiLU)
			if dt == Float16 {
				refFeat = quantizeRef(refFeat, Float16)
			}
			refTok := make([]float32, numTok*featC)
			for c := 0; c < featC; c++ {
				for tIdx := 0; tIdx < numTok; tIdx++ {
					refTok[tIdx*featC+c] = refFeat[c*numTok+tIdx]
				}
			}
			refLN := cpuLayerNorm(refTok, qLnW, qLnB, numTok, featC, lnEps)
			if dt == Float16 {
				refLN = quantizeRef(refLN, Float16)
			}
			refQKV := make([]float32, heads*numTok*headDim)
			for tIdx := 0; tIdx < numTok; tIdx++ {
				for h := 0; h < heads; h++ {
					for hd := 0; hd < headDim; hd++ {
						refQKV[(h*numTok+tIdx)*headDim+hd] = refLN[(tIdx*heads+h)*headDim+hd]
					}
				}
			}
			refSDPA := cpuSDPA(refQKV, refQKV, refQKV, batch, heads, numTok, numTok, headDim, headDim, scale)
			if dt == Float16 {
				refSDPA = quantizeRef(refSDPA, Float16)
			}
			refFlat := make([]float32, numTok*featC)
			for h := 0; h < heads; h++ {
				for tIdx := 0; tIdx < numTok; tIdx++ {
					for hd := 0; hd < headDim; hd++ {
						refFlat[(tIdx*heads+h)*headDim+hd] = refSDPA[(h*numTok+tIdx)*headDim+hd]
					}
				}
			}
			refLogits := cpuBatchedMatMul3D(refFlat, qClsW, 1, numTok, featC, numCls)
			if dt == Float16 {
				refLogits = quantizeRef(refLogits, Float16)
			}
			refMax := cpuReduceMinMax(refLogits, []int64{batch, numTok, numCls}, -1, false)
			_, refTopIdx := cpuTopK(refMax, []int64{batch, numTok}, -1, topK, true)

			// For FP16, minor score rounding can swap two nearly-equal proposals, so
			// verify TopK indices match in FP32 and use GPU's chosen indices when comparing
			// downstream GridSample2D/BatchedMatMul if FP16 rounding swapped ties.
			usedIdx := refTopIdx
			if dt == Float32 {
				for i := range refTopIdx {
					if gotTopIdx[i] != refTopIdx[i] {
						t.Fatalf("%s: topIdx[%d] = %d, want %d", cfg.name, i, gotTopIdx[i], refTopIdx[i])
					}
				}
			} else {
				usedIdx = gotTopIdx
			}

			refTiled := make([]int32, topK*2)
			for q := 0; q < topK; q++ {
				refTiled[q*2] = usedIdx[q]
				refTiled[q*2+1] = usedIdx[q]
			}
			refGrid := cpuGatherElements(qRefPts, []int64{batch, numTok, 2}, refTiled, []int64{batch, topK, 2}, 1)
			refSampled := cpuGridSample2D(refFeat, refGrid, batch, featC, featH, featW, topK, 1, GridSampleBilinear, GridSamplePadZeros, false)
			if dt == Float16 {
				refSampled = quantizeRef(refSampled, Float16)
			}
			refSampledT := make([]float32, topK*featC)
			for c := 0; c < featC; c++ {
				for q := 0; q < topK; q++ {
					refSampledT[q*featC+c] = refSampled[c*topK+q]
				}
			}
			refFinal := cpuBatchedMatMul3D(refSampledT, qDecW, batch, topK, featC, outDim)

			tol := 2e-4
			if dt == Float16 {
				tol = 3e-2
			}
			assertParity(t, cfg.name+"_Final", gotFinal, refFinal, tol)
		})
	}
}
