package gpu

import (
	"context"
	"errors"
	"math"
	"testing"
)

func Test_Scope_GridSample2D_ValidationAndCPU(t *testing.T) {
	var (
		dev     = newDevice(&fakeBackend{}, 64*1024)
		ctx     = context.Background()
		inF32   = requireTensorWithDType(t, dev, Float32, 1, 2, 3, 4)
		gridF32 = requireTensorWithDType(t, dev, Float32, 1, 2, 2, 2)
		dstF32  = requireTensorWithDType(t, dev, Float32, 1, 2, 2, 2)
		inF16   = requireTensorWithDType(t, dev, Float16, 1, 2, 3, 4)
		gridF16 = requireTensorWithDType(t, dev, Float16, 1, 2, 2, 2)
		dstF16  = requireTensorWithDType(t, dev, Float16, 1, 2, 2, 2)
		badRank = requireTensorWithDType(t, dev, Float32, 2, 3, 4)
		badGrid = requireTensorWithDType(t, dev, Float32, 1, 2, 2, 3)
		badDst  = requireTensorWithDType(t, dev, Float32, 1, 2, 2, 3)
	)
	var inVals = make([]float32, 24)
	for i := range inVals {
		inVals[i] = float32(i + 1)
	}
	var gridVals = []float32{
		-1.0, -1.0, // top-left
		1.0, -1.0, // top-right
		-1.25, 0.0, // partial OOB left
		0.0, 1.25, // partial OOB bottom
	}
	requireError(t, inF32.Upload(inVals), nil)
	requireError(t, gridF32.Upload(gridVals), nil)
	requireError(t, inF16.UploadFloat32As(inVals), nil)
	requireError(t, gridF16.UploadFloat32As(gridVals), nil)
	requireError(t, badRank.Upload(make([]float32, 24)), nil)
	requireError(t, badGrid.Upload(make([]float32, 12)), nil)

	var scope, err = dev.NewScope()
	requireError(t, err, nil)
	defer scope.Close()

	var badCases = []struct {
		name string
		run  func() error
	}{
		{name: "nil_input", run: func() error {
			return scope.GridSample2D(nil, gridF32, dstF32, GridSampleBilinear, GridSamplePadZeros, false)
		}},
		{name: "nil_grid", run: func() error {
			return scope.GridSample2D(inF32, nil, dstF32, GridSampleBilinear, GridSamplePadZeros, false)
		}},
		{name: "nil_dst", run: func() error {
			return scope.GridSample2D(inF32, gridF32, nil, GridSampleBilinear, GridSamplePadZeros, false)
		}},
		{name: "bad_mode", run: func() error {
			return scope.GridSample2D(inF32, gridF32, dstF32, GridSampleMode(9), GridSamplePadZeros, false)
		}},
		{name: "bad_padding", run: func() error {
			return scope.GridSample2D(inF32, gridF32, dstF32, GridSampleBilinear, GridSamplePaddingMode(9), false)
		}},
		{name: "dtype_mismatch", run: func() error {
			return scope.GridSample2D(inF32, gridF16, dstF32, GridSampleBilinear, GridSamplePadZeros, false)
		}},
		{name: "bad_rank", run: func() error {
			return scope.GridSample2D(badRank, gridF32, dstF32, GridSampleBilinear, GridSamplePadZeros, false)
		}},
		{name: "bad_grid_last_dim", run: func() error {
			return scope.GridSample2D(inF32, badGrid, dstF32, GridSampleBilinear, GridSamplePadZeros, false)
		}},
		{name: "bad_dst_shape", run: func() error {
			return scope.GridSample2D(inF32, gridF32, badDst, GridSampleBilinear, GridSamplePadZeros, false)
		}},
		{name: "alias_dst_input", run: func() error {
			var g = requireTensorWithDType(t, dev, Float32, 1, 3, 4, 2)
			requireError(t, g.Upload(make([]float32, 24)), nil)
			return scope.GridSample2D(inF32, g, inF32, GridSampleBilinear, GridSamplePadZeros, false)
		}},
	}
	for _, tc := range badCases {
		t.Run(tc.name, func(t *testing.T) {
			var got = tc.run()
			if !errors.Is(got, ErrInvalid) {
				t.Fatalf("GridSample2D(%s) = %v, want ErrInvalid", tc.name, got)
			}
		})
	}

	requireError(t, scope.GridSample2D(inF32, gridF32, dstF32, GridSampleBilinear, GridSamplePadZeros, true), nil)
	requireError(t, scope.GridSample2D(inF16, gridF16, dstF16, GridSampleBilinear, GridSamplePadReflection, false), nil)
	requireError(t, scope.Submit(ctx), nil)
	requireError(t, scope.Wait(ctx), nil)

	var got = make([]float32, 8)
	requireError(t, dstF32.DownloadInto(got), nil)
	// Channel 0: alignCorners=true -> (-1,-1) is (0,0)=1, (1,-1) is (3,0)=4.
	if got[0] != 1.0 || got[1] != 4.0 {
		t.Fatalf("GridSample2D corners = (%v, %v), want (1, 4)", got[0], got[1])
	}
	// (-1.25, 0) with W=4, alignCorners=true -> ix = -0.375 -> x0=-1(OOB), x1=0(in), wx1=0.625, iy=1 -> row 1 col 0 = 5 => 0.625*5 = 3.125.
	if math.Abs(float64(got[2]-3.125)) > 1e-5 {
		t.Fatalf("GridSample2D partial OOB = %v, want 3.125", got[2])
	}
}

func Test_Scope_TopK_GatherElements_Tile_ValidationAndCPU(t *testing.T) {
	var (
		dev     = newDevice(&fakeBackend{}, 64*1024)
		ctx     = context.Background()
		scores  = requireTensorWithDType(t, dev, Float32, 1, 6, 1)
		valsDst = requireTensorWithDType(t, dev, Float32, 1, 3, 1)
		idxDst  = requireTensorWithDType(t, dev, Int32, 1, 3, 1)
		idxTile = requireTensorWithDType(t, dev, Int32, 1, 3, 2)
		data    = requireTensorWithDType(t, dev, Float32, 1, 6, 2)
		gathDst = requireTensorWithDType(t, dev, Float32, 1, 3, 2)
		badIdx  = requireTensorWithDType(t, dev, Float32, 1, 3, 1)
		badDst  = requireTensorWithDType(t, dev, Float32, 1, 4, 1)
	)
	// Equal values (5.0 at idx 1, 3, 5) test deterministic smaller-index-first tie-breaking.
	requireError(t, scores.Upload([]float32{2.0, 5.0, 1.0, 5.0, 8.0, 5.0}), nil)
	requireError(t, data.Upload([]float32{
		10, 11,
		20, 21,
		30, 31,
		40, 41,
		50, 51,
		60, 61,
	}), nil)

	var scope, err = dev.NewScope()
	requireError(t, err, nil)
	defer scope.Close()

	var badCases = []struct {
		name string
		run  func() error
	}{
		{name: "topk_nil", run: func() error { return scope.TopK(nil, valsDst, idxDst, 1, 3, true, true) }},
		{name: "topk_bad_idx_dtype", run: func() error { return scope.TopK(scores, valsDst, badIdx, 1, 3, true, true) }},
		{name: "topk_bad_axis", run: func() error { return scope.TopK(scores, valsDst, idxDst, 4, 3, true, true) }},
		{name: "topk_bad_k_zero", run: func() error { return scope.TopK(scores, valsDst, idxDst, 1, 0, true, true) }},
		{name: "topk_bad_k_gt_axis", run: func() error { return scope.TopK(scores, valsDst, idxDst, 1, 7, true, true) }},
		{name: "topk_bad_dst_shape", run: func() error { return scope.TopK(scores, badDst, idxDst, 1, 3, true, true) }},
		{name: "gather_nil", run: func() error { return scope.GatherElements(nil, idxTile, gathDst, 1) }},
		{name: "gather_bad_axis", run: func() error { return scope.GatherElements(data, idxTile, gathDst, -5) }},
		{name: "gather_bad_idx_dtype", run: func() error { return scope.GatherElements(data, gathDst, gathDst, 1) }},
		{name: "tile_bad_repeats_len", run: func() error { return scope.Tile(idxDst, idxTile, []int64{1, 1}) }},
		{name: "tile_bad_repeats_val", run: func() error { return scope.Tile(idxDst, idxTile, []int64{1, 1, 3}) }},
	}
	for _, tc := range badCases {
		t.Run(tc.name, func(t *testing.T) {
			var got = tc.run()
			if !errors.Is(got, ErrInvalid) {
				t.Fatalf("%s = %v, want ErrInvalid", tc.name, got)
			}
		})
	}

	// Single-scope pipeline: TopK -> Tile(Int32) -> GatherElements with zero host readback!
	requireError(t, scope.TopK(scores, valsDst, idxDst, -2, 3, true, true), nil)
	requireError(t, scope.Tile(idxDst, idxTile, []int64{1, 1, 2}), nil)
	requireError(t, scope.GatherElements(data, idxTile, gathDst, -2), nil)
	requireError(t, scope.Submit(ctx), nil)
	requireError(t, scope.Wait(ctx), nil)

	var (
		gotVals = make([]float32, 3)
		gotIdx  = make([]int32, 3)
		gotGath = make([]float32, 6)
	)
	requireError(t, valsDst.DownloadInto(gotVals), nil)
	requireError(t, idxDst.DownloadInt32Into(gotIdx), nil)
	requireError(t, gathDst.DownloadInto(gotGath), nil)

	var (
		wantVals = []float32{8.0, 5.0, 5.0}
		wantIdx  = []int32{4, 1, 3}
		wantGath = []float32{50, 51, 20, 21, 40, 41}
	)
	for i := range wantVals {
		if gotVals[i] != wantVals[i] || gotIdx[i] != wantIdx[i] {
			t.Fatalf("TopK[%d] = (%v, %d), want (%v, %d)", i, gotVals[i], gotIdx[i], wantVals[i], wantIdx[i])
		}
	}
	for i := range wantGath {
		if gotGath[i] != wantGath[i] {
			t.Fatalf("GatherElements[%d] = %v, want %v", i, gotGath[i], wantGath[i])
		}
	}
}

func Test_Scope_Sin_Cos_ReduceMax_ReduceMin_ValidationAndCPU(t *testing.T) {
	var (
		dev    = newDevice(&fakeBackend{}, 64*1024)
		ctx    = context.Background()
		in     = requireTensorWithDType(t, dev, Float32, 2, 3)
		sinDst = requireTensorWithDType(t, dev, Float32, 2, 3)
		cosDst = requireTensorWithDType(t, dev, Float32, 2, 3)
		maxDst = requireTensorWithDType(t, dev, Float32, 2, 1)
		minDst = requireTensorWithDType(t, dev, Float32, 2)
		badDst = requireTensorWithDType(t, dev, Float32, 3)
	)
	requireError(t, in.Upload([]float32{0.0, -1.5, 2.5, 3.0, -4.0, 1.0}), nil)

	var scope, err = dev.NewScope()
	requireError(t, err, nil)
	defer scope.Close()

	if got := scope.ReduceMax(in, badDst, -1); !errors.Is(got, ErrInvalid) {
		t.Fatalf("ReduceMax(bad shape) = %v, want ErrInvalid", got)
	}
	if got := scope.ReduceMin(in, minDst, 5); !errors.Is(got, ErrInvalid) {
		t.Fatalf("ReduceMin(bad axis) = %v, want ErrInvalid", got)
	}

	requireError(t, scope.Sin(in, sinDst), nil)
	requireError(t, scope.Cos(in, cosDst), nil)
	requireError(t, scope.ReduceMax(in, maxDst, -1), nil)
	requireError(t, scope.ReduceMin(in, minDst, 1), nil)
	requireError(t, scope.Submit(ctx), nil)
	requireError(t, scope.Wait(ctx), nil)

	var (
		gotSin = make([]float32, 6)
		gotCos = make([]float32, 6)
		gotMax = make([]float32, 2)
		gotMin = make([]float32, 2)
	)
	requireError(t, sinDst.DownloadInto(gotSin), nil)
	requireError(t, cosDst.DownloadInto(gotCos), nil)
	requireError(t, maxDst.DownloadInto(gotMax), nil)
	requireError(t, minDst.DownloadInto(gotMin), nil)

	var srcVals = []float32{0.0, -1.5, 2.5, 3.0, -4.0, 1.0}
	for i, v := range srcVals {
		if math.Abs(float64(gotSin[i])-math.Sin(float64(v))) > 1e-6 {
			t.Fatalf("Sin[%d] = %v, want %v", i, gotSin[i], math.Sin(float64(v)))
		}
		if math.Abs(float64(gotCos[i])-math.Cos(float64(v))) > 1e-6 {
			t.Fatalf("Cos[%d] = %v, want %v", i, gotCos[i], math.Cos(float64(v)))
		}
	}
	if gotMax[0] != 2.5 || gotMax[1] != 3.0 {
		t.Fatalf("ReduceMax = %v, want [2.5 3]", gotMax)
	}
	if gotMin[0] != -1.5 || gotMin[1] != -4.0 {
		t.Fatalf("ReduceMin = %v, want [-1.5 -4]", gotMin)
	}
}
