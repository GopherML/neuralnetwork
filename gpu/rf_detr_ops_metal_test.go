//go:build darwin && arm64 && cgo && metal && !purego

package gpu

import (
	"context"
	"fmt"
	"math"
	"slices"
	"testing"
)

func refGridSample2D(
	input []float32,
	grid []float32,
	batch, channels, inH, inW, outH, outW int,
	mode GridSampleMode,
	paddingMode GridSamplePaddingMode,
	alignCorners bool,
) (out []float32) {
	var (
		outHW = outH * outW
		inHW  = inH * inW
	)
	out = make([]float32, batch*channels*outHW)
	unnorm := func(coord float32, size int) float32 {
		if alignCorners {
			return (coord + 1.0) * 0.5 * float32(size-1)
		}
		return ((coord+1.0)*float32(size) - 1.0) * 0.5
	}
	applyPad := func(coord float32, size int) float32 {
		var maxC = float32(size - 1)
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
			var (
				low  = float32(-0.5)
				high = float32(size) - 0.5
			)
			if alignCorners {
				low = 0
				high = maxC
			}
			var r = fakeGridSampleReflect(coord, low, high)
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
	for n := range batch {
		for hw := range outHW {
			var (
				gBase = (n*outHW + hw) * 2
				ix    = unnorm(grid[gBase], inW)
				iy    = unnorm(grid[gBase+1], inH)
			)
			if paddingMode != GridSamplePadZeros {
				ix = applyPad(ix, inW)
				iy = applyPad(iy, inH)
			}
			for c := range channels {
				var (
					inBase = (n*channels + c) * inHW
					outIdx = (n*channels+c)*outHW + hw
					val    float32
				)
				if mode == GridSampleNearest {
					if !math.IsNaN(float64(ix)) && !math.IsInf(float64(ix), 0) &&
						!math.IsNaN(float64(iy)) && !math.IsInf(float64(iy), 0) {
						var (
							nx = int(math.RoundToEven(float64(ix)))
							ny = int(math.RoundToEven(float64(iy)))
						)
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
						var (
							x0  = int(math.Floor(float64(ix)))
							y0  = int(math.Floor(float64(iy)))
							x1  = x0 + 1
							y1  = y0 + 1
							wx1 = ix - float32(x0)
							wy1 = iy - float32(y0)
							wx0 = 1.0 - wx1
							wy0 = 1.0 - wy1
						)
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
				} else {
					var (
						x0  = max(0, min(int(math.Floor(float64(ix))), inW-1))
						y0  = max(0, min(int(math.Floor(float64(iy))), inH-1))
						x1  = min(x0+1, inW-1)
						y1  = min(y0+1, inH-1)
						wx1 = ix - float32(x0)
						wy1 = iy - float32(y0)
						wx0 = 1.0 - wx1
						wy0 = 1.0 - wy1
					)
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

func refTopK(input []float32, shape []int64, axis, k int, largest bool) (vals []float32, idxs []int32) {
	var rank = len(shape)
	if axis < 0 {
		axis += rank
	}
	var (
		outer    = 1
		axisSize = int(shape[axis])
		inner    = 1
	)
	for d := range axis {
		outer *= int(shape[d])
	}
	for d := axis + 1; d < rank; d++ {
		inner *= int(shape[d])
	}
	type pair struct {
		val float32
		idx int32
	}
	vals = make([]float32, outer*k*inner)
	idxs = make([]int32, outer*k*inner)
	var buf = make([]pair, axisSize)
	for o := range outer {
		for in := range inner {
			for a := range axisSize {
				buf[a] = pair{val: input[(o*axisSize+a)*inner+in], idx: int32(a)}
			}
			slices.SortFunc(buf, func(a, b pair) int {
				var (
					aNaN = math.IsNaN(float64(a.val))
					bNaN = math.IsNaN(float64(b.val))
				)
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
			for i := range k {
				var outOff = (o*k+i)*inner + in
				vals[outOff] = buf[i].val
				idxs[outOff] = buf[i].idx
			}
		}
	}
	return vals, idxs
}

func refGatherElements(data []float32, dataShape []int64, indices []int32, idxShape []int64, axis int) (out []float32) {
	var rank = len(dataShape)
	if axis < 0 {
		axis += rank
	}
	var (
		dataStrides = make([]int, rank)
		outStrides  = make([]int, rank)
		outTotal    = 1
	)
	dataStrides[rank-1] = 1
	outStrides[rank-1] = 1
	for d := rank - 2; d >= 0; d-- {
		dataStrides[d] = dataStrides[d+1] * int(dataShape[d+1])
		outStrides[d] = outStrides[d+1] * int(idxShape[d+1])
	}
	for _, dim := range idxShape {
		outTotal *= int(dim)
	}
	out = make([]float32, outTotal)
	var axisDim = int(dataShape[axis])
	for outIdx := range outTotal {
		var (
			rem    = outIdx
			srcIdx int
		)
		for d := range rank {
			var coord = rem / outStrides[d]
			rem %= outStrides[d]
			if d == axis {
				var idx = int(indices[outIdx])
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

func Test_Metal_GridSample2D_Parity(t *testing.T) {
	var (
		dev     = requireMetalDevice(t)
		native  = dev.state.backend.(metalBackend).runtime
		initial = native.ResourceSnapshot()
		ctx     = context.Background()
	)

	type shapeCase struct {
		name                              string
		batch, channels, inH, inW, oH, oW int
		partialOOB                        bool
	}
	var cases = []shapeCase{
		{name: "small_partial_oob", batch: 2, channels: 5, inH: 4, inW: 5, oH: 4, oW: 5, partialOOB: true},
		{name: "rf_detr_deform_attn", batch: 8, channels: 32, inH: 36, inW: 36, oH: 300, oW: 4},
	}

	for _, dtype := range []DType{Float32, Float16} {
		for _, tc := range cases {
			for _, mode := range []GridSampleMode{GridSampleBilinear, GridSampleNearest} {
				for _, padMode := range []GridSamplePaddingMode{GridSamplePadZeros, GridSamplePadBorder, GridSamplePadReflection} {
					for _, alignCorners := range []bool{false, true} {
						if tc.name == "rf_detr_deform_attn" && (mode == GridSampleNearest || padMode != GridSamplePadZeros) {
							continue
						}
						var testName = fmt.Sprintf("%s/%s/mode%d/pad%d/ac%t", dtype, tc.name, mode, padMode, alignCorners)
						t.Run(testName, func(t *testing.T) {
							var (
								inCount   = tc.batch * tc.channels * tc.inH * tc.inW
								outHW     = tc.oH * tc.oW
								gridCount = tc.batch * outHW * 2
								inData    = make([]float32, inCount)
								gridData  = make([]float32, gridCount)
							)
							for i := range inData {
								inData[i] = float32((i*17+3)%41)*0.125 - 2.5
							}
							if tc.partialOOB {
								// Explicitly exercise interior, corners, partial OOB, far OOB, and multi-period reflection.
								var coords = []float32{-2.3, -1.25, -1.0, -0.9, -0.35, 0.0, 0.42, 0.95, 1.0, 1.15, 2.75}
								for i := range gridCount / 2 {
									gridData[2*i] = coords[(i*3)%len(coords)]
									gridData[2*i+1] = coords[(i*5+2)%len(coords)]
								}
							} else {
								for i := range gridCount / 2 {
									gridData[2*i] = float32((i*31)%240)/100.0 - 1.2
									gridData[2*i+1] = float32((i*47+13)%240)/100.0 - 1.2
								}
							}

							// Round inputs to FP16 when testing FP16 so CPU ref matches exact stored values.
							var (
								refIn   = inData
								refGrid = gridData
							)
							if dtype == Float16 {
								refIn = make([]float32, len(inData))
								for i, v := range inData {
									refIn[i] = Float16ToFloat32(Float32ToFloat16(v))
								}
								refGrid = make([]float32, len(gridData))
								for i, v := range gridData {
									refGrid[i] = Float16ToFloat32(Float32ToFloat16(v))
								}
							}
							var want = refGridSample2D(refIn, refGrid, tc.batch, tc.channels, tc.inH, tc.inW, tc.oH, tc.oW, mode, padMode, alignCorners)

							var (
								inT   *Tensor
								gridT *Tensor
								dstT  = requireTensorWithDType(t, dev, dtype, int64(tc.batch), int64(tc.channels), int64(tc.oH), int64(tc.oW))
							)
							if dtype == Float16 {
								inT = uploadFloat16(t, dev, []int64{int64(tc.batch), int64(tc.channels), int64(tc.inH), int64(tc.inW)}, inData)
								gridT = uploadFloat16(t, dev, []int64{int64(tc.batch), int64(tc.oH), int64(tc.oW), 2}, gridData)
							} else {
								inT = requireTensorWithDType(t, dev, Float32, int64(tc.batch), int64(tc.channels), int64(tc.inH), int64(tc.inW))
								gridT = requireTensorWithDType(t, dev, Float32, int64(tc.batch), int64(tc.oH), int64(tc.oW), 2)
								requireError(t, inT.Upload(inData), nil)
								requireError(t, gridT.Upload(gridData), nil)
							}
							defer inT.Close()
							defer gridT.Close()
							defer dstT.Close()

							var scope = requireScope(t, dev)
							defer scope.Close()
							requireError(t, scope.GridSample2D(inT, gridT, dstT, mode, padMode, alignCorners), nil)
							requireError(t, scope.Submit(ctx), nil)
							requireError(t, scope.Wait(ctx), nil)

							var got []float32
							if dtype == Float16 {
								got = downloadFloat16AsFloat32(t, dstT)
							} else {
								got = make([]float32, len(want))
								requireError(t, dstT.DownloadInto(got), nil)
							}

							var tol = 1e-5
							if dtype == Float16 {
								tol = 5e-3
							}
							for i := range want {
								var expected = want[i]
								if dtype == Float16 {
									expected = Float16ToFloat32(Float32ToFloat16(expected))
								}
								if math.Abs(float64(got[i]-expected)) > tol {
									t.Fatalf("idx=%d got=%v want=%v (diff=%v)", i, got[i], expected, math.Abs(float64(got[i]-expected)))
								}
							}
						})
					}
				}
			}
		}
	}

	var after = native.ResourceSnapshot()
	if after.LiveBuffers != initial.LiveBuffers || after.LiveBufferBytes != initial.LiveBufferBytes || after.LiveScopes != initial.LiveScopes {
		t.Fatalf("GridSample2D leaked native resources: before %+v; after %+v", initial, after)
	}
}

func Test_Metal_TopK_Parity(t *testing.T) {
	var (
		dev     = requireMetalDevice(t)
		native  = dev.state.backend.(metalBackend).runtime
		initial = native.ResourceSnapshot()
		ctx     = context.Background()
	)

	type testcase struct {
		name    string
		shape   []int64
		axis    int
		k       int
		largest bool
		sorted  bool
		ties    bool
	}
	var cases = []testcase{
		{name: "ties_small_largest", shape: []int64{4, 37}, axis: -1, k: 15, largest: true, sorted: true, ties: true},
		{name: "ties_small_smallest", shape: []int64{4, 37}, axis: 1, k: 15, largest: false, sorted: true, ties: true},
		{name: "non_last_axis_3d", shape: []int64{2, 65, 5}, axis: 1, k: 12, largest: true, sorted: true},
		{name: "non_last_axis_neg2", shape: []int64{3, 19, 7}, axis: -2, k: 7, largest: false, sorted: false},
		{name: "rf_detr_N1296_K300", shape: []int64{1, 1296}, axis: 1, k: 300, largest: true, sorted: true},
		{name: "rf_detr_N2592_K300_ties", shape: []int64{1, 2592}, axis: -1, k: 300, largest: true, sorted: true, ties: true},
		{name: "rf_detr_N4096_K300", shape: []int64{1, 4096}, axis: 1, k: 300, largest: true, sorted: true},
		{name: "rf_detr_N5184_K300_ties", shape: []int64{1, 5184}, axis: -1, k: 300, largest: true, sorted: true, ties: true},
		{name: "rf_detr_N27300_K300", shape: []int64{1, 27300}, axis: 1, k: 300, largest: true, sorted: true},
		{name: "path1_full_N1800_K1200", shape: []int64{1, 1800}, axis: 1, k: 1200, largest: true, sorted: true},
		{name: "path4_global_N4500_K1500", shape: []int64{1, 4500}, axis: 1, k: 1500, largest: true, sorted: true},
		{name: "path4_global_N4500_K1500_min", shape: []int64{1, 4500}, axis: 1, k: 1500, largest: false, sorted: true},
	}

	// Extra edge test: NaN ordering + negative/positive zero tie-breaking in TopK.
	t.Run("float32/nan_and_signed_zero_ties", func(t *testing.T) {
		var (
			negZero = float32(math.Copysign(0, -1))
			nanVal  = float32(math.NaN())
			data    = []float32{nanVal, negZero, 0.0, 1.5, nanVal, 1.5, -2.0, 0.0}
			shape   = []int64{1, int64(len(data))}
			k       = 8
		)
		var wantVals, wantIdxs = refTopK(data, shape, 1, k, true)
		var (
			inT  = requireTensorWithDType(t, dev, Float32, shape...)
			valT = requireTensorWithDType(t, dev, Float32, 1, int64(k))
			idxT = requireTensorWithDType(t, dev, Int32, 1, int64(k))
		)
		requireError(t, inT.Upload(data), nil)
		defer inT.Close()
		defer valT.Close()
		defer idxT.Close()

		var scope = requireScope(t, dev)
		defer scope.Close()
		requireError(t, scope.TopK(inT, valT, idxT, 1, k, true, true), nil)
		requireError(t, scope.Submit(ctx), nil)
		requireError(t, scope.Wait(ctx), nil)

		var (
			gotVals = make([]float32, k)
			gotIdxs = make([]int32, k)
		)
		requireError(t, valT.DownloadInto(gotVals), nil)
		requireError(t, idxT.DownloadInt32Into(gotIdxs), nil)
		for i := range k {
			if gotIdxs[i] != wantIdxs[i] {
				t.Fatalf("pos=%d idx got=%d want=%d", i, gotIdxs[i], wantIdxs[i])
			}
			if math.IsNaN(float64(wantVals[i])) {
				if !math.IsNaN(float64(gotVals[i])) {
					t.Fatalf("pos=%d expected NaN, got %v", i, gotVals[i])
				}
			} else if gotVals[i] != wantVals[i] {
				t.Fatalf("pos=%d val got=%v want=%v", i, gotVals[i], wantVals[i])
			}
		}
	})

	for _, dtype := range []DType{Float32, Float16} {
		for _, tc := range cases {
			t.Run(fmt.Sprintf("%s/%s", dtype, tc.name), func(t *testing.T) {
				var total int64 = 1
				for _, d := range tc.shape {
					total *= d
				}
				var data = make([]float32, total)
				for i := range data {
					if tc.ties {
						// Small value set creates dense ties across chunks and threadgroups!
						data[i] = float32((i*13+7)%9)*0.5 - 2.0
					} else {
						// Mix sparse high values with background to exercise chunk-skip + merge paths.
						var v = float32(math.Sin(float64(i)*0.1731))*10.0 + float32((i*37)%113)*0.01
						data[i] = v
					}
				}
				var refData = data
				if dtype == Float16 {
					refData = make([]float32, len(data))
					for i, v := range data {
						refData[i] = Float16ToFloat32(Float32ToFloat16(v))
					}
				}
				var wantVals, wantIdxs = refTopK(refData, tc.shape, tc.axis, tc.k, tc.largest)

				var normAxis = tc.axis
				if normAxis < 0 {
					normAxis += len(tc.shape)
				}
				var outShape = slices.Clone(tc.shape)
				outShape[normAxis] = int64(tc.k)

				var inT *Tensor
				if dtype == Float16 {
					inT = uploadFloat16(t, dev, tc.shape, data)
				} else {
					inT = requireTensorWithDType(t, dev, Float32, tc.shape...)
					requireError(t, inT.Upload(data), nil)
				}
				var (
					valT = requireTensorWithDType(t, dev, dtype, outShape...)
					idxT = requireTensorWithDType(t, dev, Int32, outShape...)
				)
				defer inT.Close()
				defer valT.Close()
				defer idxT.Close()

				var scope = requireScope(t, dev)
				defer scope.Close()
				requireError(t, scope.TopK(inT, valT, idxT, tc.axis, tc.k, tc.largest, tc.sorted), nil)
				requireError(t, scope.Submit(ctx), nil)
				requireError(t, scope.Wait(ctx), nil)

				var gotVals []float32
				if dtype == Float16 {
					gotVals = downloadFloat16AsFloat32(t, valT)
				} else {
					gotVals = make([]float32, len(wantVals))
					requireError(t, valT.DownloadInto(gotVals), nil)
				}
				var gotIdxs = make([]int32, len(wantIdxs))
				requireError(t, idxT.DownloadInt32Into(gotIdxs), nil)

				for i := range wantVals {
					if gotVals[i] != wantVals[i] || gotIdxs[i] != wantIdxs[i] {
						t.Fatalf("pos=%d got=(%v, idx=%d) want=(%v, idx=%d)", i, gotVals[i], gotIdxs[i], wantVals[i], wantIdxs[i])
					}
				}
			})
		}
	}

	var after = native.ResourceSnapshot()
	if after.LiveBuffers != initial.LiveBuffers || after.LiveBufferBytes != initial.LiveBufferBytes || after.LiveScopes != initial.LiveScopes {
		t.Fatalf("TopK leaked native resources: before %+v; after %+v", initial, after)
	}
}

func Test_Metal_GatherElements_And_SingleScope_TopK_Chain(t *testing.T) {
	var (
		dev     = requireMetalDevice(t)
		native  = dev.state.backend.(metalBackend).runtime
		initial = native.ResourceSnapshot()
		ctx     = context.Background()
	)

	// Part 1: Direct GatherElements across 3D fast path, ND non-matching path, negative axis & negative indices.
	type gatherCase struct {
		name      string
		dataShape []int64
		idxShape  []int64
		axis      int
	}
	var cases = []gatherCase{
		{name: "3d_fast_path_axis1", dataShape: []int64{2, 64, 16}, idxShape: []int64{2, 20, 16}, axis: 1},
		{name: "3d_fast_path_neg_axis", dataShape: []int64{2, 16, 32}, idxShape: []int64{2, 16, 10}, axis: -1},
		{name: "nd_smaller_non_axis_dims", dataShape: []int64{2, 7, 5, 4}, idxShape: []int64{2, 4, 3, 2}, axis: -2},
	}
	for _, dtype := range []DType{Float32, Float16} {
		for _, tc := range cases {
			t.Run(fmt.Sprintf("%s/%s", dtype, tc.name), func(t *testing.T) {
				var (
					dataTotal = int64(1)
					idxTotal  = int64(1)
				)
				for _, d := range tc.dataShape {
					dataTotal *= d
				}
				for _, d := range tc.idxShape {
					idxTotal *= d
				}
				var normAxis = tc.axis
				if normAxis < 0 {
					normAxis += len(tc.dataShape)
				}
				var (
					axisDim = int(tc.dataShape[normAxis])
					data    = make([]float32, dataTotal)
					idxs    = make([]int32, idxTotal)
				)
				for i := range data {
					data[i] = float32(i%97)*0.25 - 12.0
				}
				for i := range idxs {
					// Mix positive and negative indices in [-axisDim, axisDim-1].
					var v = (i*7 + 3) % (2 * axisDim)
					idxs[i] = int32(v - axisDim)
				}
				var refData = data
				if dtype == Float16 {
					refData = make([]float32, len(data))
					for i, v := range data {
						refData[i] = Float16ToFloat32(Float32ToFloat16(v))
					}
				}
				var want = refGatherElements(refData, tc.dataShape, idxs, tc.idxShape, tc.axis)

				var dataT *Tensor
				if dtype == Float16 {
					dataT = uploadFloat16(t, dev, tc.dataShape, data)
				} else {
					dataT = requireTensorWithDType(t, dev, Float32, tc.dataShape...)
					requireError(t, dataT.Upload(data), nil)
				}
				var (
					idxT = requireTensorWithDType(t, dev, Int32, tc.idxShape...)
					dstT = requireTensorWithDType(t, dev, dtype, tc.idxShape...)
				)
				requireError(t, idxT.UploadInt32(idxs), nil)
				defer dataT.Close()
				defer idxT.Close()
				defer dstT.Close()

				var scope = requireScope(t, dev)
				defer scope.Close()
				requireError(t, scope.GatherElements(dataT, idxT, dstT, tc.axis), nil)
				requireError(t, scope.Submit(ctx), nil)
				requireError(t, scope.Wait(ctx), nil)

				var got []float32
				if dtype == Float16 {
					got = downloadFloat16AsFloat32(t, dstT)
				} else {
					got = make([]float32, len(want))
					requireError(t, dstT.DownloadInto(got), nil)
				}
				for i := range want {
					if got[i] != want[i] {
						t.Fatalf("idx=%d got=%v want=%v", i, got[i], want[i])
					}
				}
			})
		}
	}

	// Part 2: Direct Int32 GatherElements (negative index wrapping + 4-byte raw bit path).
	t.Run("int32/gather_elements", func(t *testing.T) {
		var (
			dataT = requireTensorWithDType(t, dev, Int32, 2, 4)
			idxT  = requireTensorWithDType(t, dev, Int32, 2, 3)
			dstT  = requireTensorWithDType(t, dev, Int32, 2, 3)
		)
		requireError(t, dataT.UploadInt32([]int32{10, 20, 30, 40, 50, 60, 70, 80}), nil)
		requireError(t, idxT.UploadInt32([]int32{-1, 0, -3, 2, -4, 1}), nil)
		defer dataT.Close()
		defer idxT.Close()
		defer dstT.Close()

		var scope = requireScope(t, dev)
		defer scope.Close()
		requireError(t, scope.GatherElements(dataT, idxT, dstT, -1), nil)
		requireError(t, scope.Submit(ctx), nil)
		requireError(t, scope.Wait(ctx), nil)

		var got = make([]int32, 6)
		requireError(t, dstT.DownloadInt32Into(got), nil)
		var want = []int32{40, 10, 20, 70, 50, 60}
		if !slices.Equal(got, want) {
			t.Fatalf("Int32 GatherElements = %v, want %v", got, want)
		}
	})

	// Part 3: Single-scope zero-readback RF-DETR pattern: TopK([1, 1296, 1]) -> Tile(Int32 -> [1, 1296->300, 256]) -> GatherElements([1, 1296, 256]).
	for _, dtype := range []DType{Float32, Float16} {
		t.Run("SingleScope_TopK_Tile_GatherElements/"+dtype.String(), func(t *testing.T) {
			const (
				N = 1296
				K = 300
				D = 256
			)
			var (
				scoresData = make([]float32, N)
				featData   = make([]float32, N*D)
			)
			for i := range scoresData {
				scoresData[i] = float32(math.Sin(float64(i)*0.31))*5.0 + float32(i%17)*0.1
			}
			for i := range featData {
				featData[i] = float32((i*11+5)%101)*0.125 - 6.0
			}
			var (
				refScores = scoresData
				refFeats  = featData
			)
			if dtype == Float16 {
				refScores = make([]float32, len(scoresData))
				for i, v := range scoresData {
					refScores[i] = Float16ToFloat32(Float32ToFloat16(v))
				}
				refFeats = make([]float32, len(featData))
				for i, v := range featData {
					refFeats[i] = Float16ToFloat32(Float32ToFloat16(v))
				}
			}
			var _, wantIdx = refTopK(refScores, []int64{1, N, 1}, 1, K, true)
			var wantTiled = make([]int32, K*D)
			for k := range K {
				for d := range D {
					wantTiled[k*D+d] = wantIdx[k]
				}
			}
			var wantOut = refGatherElements(refFeats, []int64{1, N, D}, wantTiled, []int64{1, K, D}, 1)

			var (
				scoresT *Tensor
				featsT  *Tensor
			)
			if dtype == Float16 {
				scoresT = uploadFloat16(t, dev, []int64{1, N, 1}, scoresData)
				featsT = uploadFloat16(t, dev, []int64{1, N, D}, featData)
			} else {
				scoresT = requireTensorWithDType(t, dev, Float32, 1, N, 1)
				featsT = requireTensorWithDType(t, dev, Float32, 1, N, D)
				requireError(t, scoresT.Upload(scoresData), nil)
				requireError(t, featsT.Upload(featData), nil)
			}
			var (
				topValsT  = requireTensorWithDType(t, dev, dtype, 1, K, 1)
				topIdxT   = requireTensorWithDType(t, dev, Int32, 1, K, 1)
				tiledIdxT = requireTensorWithDType(t, dev, Int32, 1, K, D)
				gatheredT = requireTensorWithDType(t, dev, dtype, 1, K, D)
			)
			defer scoresT.Close()
			defer featsT.Close()
			defer topValsT.Close()
			defer topIdxT.Close()
			defer tiledIdxT.Close()
			defer gatheredT.Close()

			// ONE Scope, ONE Submit, ZERO host readback between TopK, Tile, and GatherElements!
			var scope = requireScope(t, dev)
			defer scope.Close()
			requireError(t, scope.TopK(scoresT, topValsT, topIdxT, 1, K, true, true), nil)
			requireError(t, scope.Tile(topIdxT, tiledIdxT, []int64{1, 1, D}), nil)
			requireError(t, scope.GatherElements(featsT, tiledIdxT, gatheredT, 1), nil)
			requireError(t, scope.Submit(ctx), nil)
			requireError(t, scope.Wait(ctx), nil)

			var got []float32
			if dtype == Float16 {
				got = downloadFloat16AsFloat32(t, gatheredT)
			} else {
				got = make([]float32, len(wantOut))
				requireError(t, gatheredT.DownloadInto(got), nil)
			}
			for i := range wantOut {
				if got[i] != wantOut[i] {
					t.Fatalf("idx=%d got=%v want=%v", i, got[i], wantOut[i])
				}
			}
		})
	}

	var after = native.ResourceSnapshot()
	if after.LiveBuffers != initial.LiveBuffers || after.LiveBufferBytes != initial.LiveBufferBytes || after.LiveScopes != initial.LiveScopes {
		t.Fatalf("GatherElements/TopK chain leaked native resources: before %+v; after %+v", initial, after)
	}
}

func Test_Metal_Sin_Cos_ReduceMax_ReduceMin_Tile_Parity(t *testing.T) {
	var (
		dev     = requireMetalDevice(t)
		native  = dev.state.backend.(metalBackend).runtime
		initial = native.ResourceSnapshot()
		ctx     = context.Background()
	)

	// Sin & Cos across scalar (<4), aligned vec4, and unaligned tail lengths.
	for _, dtype := range []DType{Float32, Float16} {
		for _, n := range []int64{1, 3, 4, 17, 1024} {
			t.Run(fmt.Sprintf("SinCos/%s/n%d", dtype, n), func(t *testing.T) {
				var data = make([]float32, n)
				for i := range data {
					data[i] = float32(i)*0.27 - 5.0
				}
				var inT *Tensor
				if dtype == Float16 {
					inT = uploadFloat16(t, dev, []int64{n}, data)
				} else {
					inT = requireTensorWithDType(t, dev, Float32, n)
					requireError(t, inT.Upload(data), nil)
				}
				var (
					sinT = requireTensorWithDType(t, dev, dtype, n)
					cosT = requireTensorWithDType(t, dev, dtype, n)
				)
				defer inT.Close()
				defer sinT.Close()
				defer cosT.Close()

				var scope = requireScope(t, dev)
				defer scope.Close()
				requireError(t, scope.Sin(inT, sinT), nil)
				requireError(t, scope.Cos(inT, cosT), nil)
				requireError(t, scope.Submit(ctx), nil)
				requireError(t, scope.Wait(ctx), nil)

				var gotSin, gotCos []float32
				if dtype == Float16 {
					gotSin = downloadFloat16AsFloat32(t, sinT)
					gotCos = downloadFloat16AsFloat32(t, cosT)
				} else {
					gotSin = make([]float32, n)
					gotCos = make([]float32, n)
					requireError(t, sinT.DownloadInto(gotSin), nil)
					requireError(t, cosT.DownloadInto(gotCos), nil)
				}
				var tol = 1e-5
				if dtype == Float16 {
					tol = 2e-3
				}
				for i, v := range data {
					if dtype == Float16 {
						v = Float16ToFloat32(Float32ToFloat16(v))
					}
					var (
						wSin = math.Sin(float64(v))
						wCos = math.Cos(float64(v))
					)
					if math.Abs(float64(gotSin[i])-wSin) > tol {
						t.Fatalf("Sin[%d] got=%v want=%v", i, gotSin[i], wSin)
					}
					if math.Abs(float64(gotCos[i])-wCos) > tol {
						t.Fatalf("Cos[%d] got=%v want=%v", i, gotCos[i], wCos)
					}
				}
			})
		}
	}

	// ReduceMax & ReduceMin across last-axis TG, strided TG, strided small, and NaN propagation.
	type reduceCase struct {
		name      string
		shape     []int64
		axis      int
		keepdims  bool
		injectNaN bool
	}
	var reduceCases = []reduceCase{
		{name: "last_axis_tg_aligned", shape: []int64{4, 128}, axis: -1, keepdims: true},
		{name: "last_axis_tg_unaligned", shape: []int64{3, 91}, axis: 1, keepdims: false},
		{name: "strided_tg", shape: []int64{2, 300, 16}, axis: 1, keepdims: true},
		{name: "strided_small", shape: []int64{2, 13, 32}, axis: -2, keepdims: false},
		{name: "nan_propagation", shape: []int64{2, 70}, axis: 1, keepdims: true, injectNaN: true},
	}
	for _, dtype := range []DType{Float32, Float16} {
		for _, tc := range reduceCases {
			t.Run(fmt.Sprintf("ReduceMinMax/%s/%s", dtype, tc.name), func(t *testing.T) {
				var total int64 = 1
				for _, d := range tc.shape {
					total *= d
				}
				var data = make([]float32, total)
				for i := range data {
					data[i] = float32(math.Sin(float64(i)*0.41))*7.5 - 1.25
				}
				if tc.injectNaN {
					data[total-5] = float32(math.NaN())
				}
				var refData = data
				if dtype == Float16 {
					refData = make([]float32, len(data))
					for i, v := range data {
						refData[i] = Float16ToFloat32(Float32ToFloat16(v))
					}
				}
				var normAxis = tc.axis
				if normAxis < 0 {
					normAxis += len(tc.shape)
				}
				var (
					outer    = 1
					axisSize = int(tc.shape[normAxis])
					inner    = 1
				)
				for d := range normAxis {
					outer *= int(tc.shape[d])
				}
				for d := normAxis + 1; d < len(tc.shape); d++ {
					inner *= int(tc.shape[d])
				}
				var (
					wantMax = make([]float32, outer*inner)
					wantMin = make([]float32, outer*inner)
				)
				for o := range outer {
					for in := range inner {
						var (
							mx     = float32(math.Inf(-1))
							mn     = float32(math.Inf(1))
							hasNaN bool
						)
						for a := range axisSize {
							var v = refData[(o*axisSize+a)*inner+in]
							if math.IsNaN(float64(v)) {
								hasNaN = true
							} else {
								if v > mx {
									mx = v
								}
								if v < mn {
									mn = v
								}
							}
						}
						if hasNaN {
							wantMax[o*inner+in] = float32(math.NaN())
							wantMin[o*inner+in] = float32(math.NaN())
						} else {
							wantMax[o*inner+in] = mx
							wantMin[o*inner+in] = mn
						}
					}
				}
				var dstShape []int64
				if tc.keepdims {
					dstShape = slices.Clone(tc.shape)
					dstShape[normAxis] = 1
				} else {
					for d, dim := range tc.shape {
						if d != normAxis {
							dstShape = append(dstShape, dim)
						}
					}
				}

				var inT *Tensor
				if dtype == Float16 {
					inT = uploadFloat16(t, dev, tc.shape, data)
				} else {
					inT = requireTensorWithDType(t, dev, Float32, tc.shape...)
					requireError(t, inT.Upload(data), nil)
				}
				var (
					maxT = requireTensorWithDType(t, dev, dtype, dstShape...)
					minT = requireTensorWithDType(t, dev, dtype, dstShape...)
				)
				defer inT.Close()
				defer maxT.Close()
				defer minT.Close()

				var scope = requireScope(t, dev)
				defer scope.Close()
				requireError(t, scope.ReduceMax(inT, maxT, tc.axis), nil)
				requireError(t, scope.ReduceMin(inT, minT, tc.axis), nil)
				requireError(t, scope.Submit(ctx), nil)
				requireError(t, scope.Wait(ctx), nil)

				var gotMax, gotMin []float32
				if dtype == Float16 {
					gotMax = downloadFloat16AsFloat32(t, maxT)
					gotMin = downloadFloat16AsFloat32(t, minT)
				} else {
					gotMax = make([]float32, len(wantMax))
					gotMin = make([]float32, len(wantMin))
					requireError(t, maxT.DownloadInto(gotMax), nil)
					requireError(t, minT.DownloadInto(gotMin), nil)
				}
				for i := range wantMax {
					if math.IsNaN(float64(wantMax[i])) {
						if !math.IsNaN(float64(gotMax[i])) || !math.IsNaN(float64(gotMin[i])) {
							t.Fatalf("idx=%d expected NaN, got max=%v min=%v", i, gotMax[i], gotMin[i])
						}
						continue
					}
					if gotMax[i] != wantMax[i] {
						t.Fatalf("ReduceMax[%d] got=%v want=%v", i, gotMax[i], wantMax[i])
					}
					if gotMin[i] != wantMin[i] {
						t.Fatalf("ReduceMin[%d] got=%v want=%v", i, gotMin[i], wantMin[i])
					}
				}
			})
		}
	}

	// Tile parity for Float32, Float16, and Int32 across multi-axis repeats.
	for _, dtype := range []DType{Float32, Float16, Int32} {
		t.Run("Tile/"+dtype.String(), func(t *testing.T) {
			var (
				inShape  = []int64{2, 3, 4}
				repeats  = []int64{2, 1, 3}
				outShape = []int64{4, 3, 12}
				inTotal  = 24
				outTotal = 144
			)
			var scope = requireScope(t, dev)
			defer scope.Close()
			if dtype == Int32 {
				var inVals = make([]int32, inTotal)
				for i := range inVals {
					inVals[i] = int32(i*7 - 50)
				}
				var (
					inT  = requireTensorWithDType(t, dev, Int32, inShape...)
					dstT = requireTensorWithDType(t, dev, Int32, outShape...)
				)
				requireError(t, inT.UploadInt32(inVals), nil)
				defer inT.Close()
				defer dstT.Close()
				requireError(t, scope.Tile(inT, dstT, repeats), nil)
				requireError(t, scope.Submit(ctx), nil)
				requireError(t, scope.Wait(ctx), nil)
				var got = make([]int32, outTotal)
				requireError(t, dstT.DownloadInt32Into(got), nil)
				for a := range 4 {
					for b := range 3 {
						for c := range 12 {
							var (
								gotV  = got[(a*3+b)*12+c]
								wantV = inVals[((a%2)*3+b)*4+(c%4)]
							)
							if gotV != wantV {
								t.Fatalf("Tile[%d,%d,%d] got=%d want=%d", a, b, c, gotV, wantV)
							}
						}
					}
				}
				return
			}
			var inVals = make([]float32, inTotal)
			for i := range inVals {
				inVals[i] = float32(i)*0.5 - 6.0
			}
			var inT *Tensor
			if dtype == Float16 {
				inT = uploadFloat16(t, dev, inShape, inVals)
			} else {
				inT = requireTensorWithDType(t, dev, Float32, inShape...)
				requireError(t, inT.Upload(inVals), nil)
			}
			var dstT = requireTensorWithDType(t, dev, dtype, outShape...)
			defer inT.Close()
			defer dstT.Close()
			requireError(t, scope.Tile(inT, dstT, repeats), nil)
			requireError(t, scope.Submit(ctx), nil)
			requireError(t, scope.Wait(ctx), nil)
			var got []float32
			if dtype == Float16 {
				got = downloadFloat16AsFloat32(t, dstT)
			} else {
				got = make([]float32, outTotal)
				requireError(t, dstT.DownloadInto(got), nil)
			}
			for a := range 4 {
				for b := range 3 {
					for c := range 12 {
						var (
							gotV  = got[(a*3+b)*12+c]
							wantV = inVals[((a%2)*3+b)*4+(c%4)]
						)
						if dtype == Float16 {
							wantV = Float16ToFloat32(Float32ToFloat16(wantV))
						}
						if gotV != wantV {
							t.Fatalf("Tile[%d,%d,%d] got=%v want=%v", a, b, c, gotV, wantV)
						}
					}
				}
			}
		})
	}

	var after = native.ResourceSnapshot()
	if after.LiveBuffers != initial.LiveBuffers || after.LiveBufferBytes != initial.LiveBufferBytes || after.LiveScopes != initial.LiveScopes {
		t.Fatalf("Sin/Cos/ReduceMinMax leaked native resources: before %+v; after %+v", initial, after)
	}
}
