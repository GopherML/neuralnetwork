package gpu

import (
	"errors"
	"testing"
)

func Test_Scope_Pad_Validation(t *testing.T) {
	var (
		dev     = newDevice(&fakeBackend{}, 4096)
		srcF32  = requireTensorWithDType(t, dev, Float32, 2, 3)
		dstF32  = requireTensorWithDType(t, dev, Float32, 4, 7)
		srcF16  = requireTensorWithDType(t, dev, Float16, 2, 3)
		dstF16  = requireTensorWithDType(t, dev, Float16, 4, 7)
		srcBF16 = requireTensorWithDType(t, dev, BFloat16, 2, 3)
		dstBF16 = requireTensorWithDType(t, dev, BFloat16, 4, 7)
		srcUnin = requireTensorWithDType(t, dev, Float32, 2, 3)
		dstBad  = requireTensorWithDType(t, dev, Float32, 5, 7)
		dst1D   = requireTensorWithDType(t, dev, Float32, 28)
		src7D   = requireTensorWithDType(t, dev, Float32, 1, 1, 1, 1, 1, 1, 1)
		dst7D   = requireTensorWithDType(t, dev, Float32, 1, 1, 1, 1, 1, 1, 1)
	)
	requireError(t, srcF32.Upload(make([]float32, 6)), nil)
	requireError(t, srcF16.UploadBytes(make([]byte, 12)), nil)
	requireError(t, srcBF16.UploadBytes(make([]byte, 12)), nil)
	requireError(t, src7D.Upload([]float32{1}), nil)

	var scope, err = dev.NewScope()
	requireError(t, err, nil)
	defer scope.Close()

	// Valid FP32 and FP16 calls.
	requireError(t, scope.Pad(dstF32, srcF32, []int64{1, 2, 1, 2}, PadModeConstant, 0), nil)
	requireError(t, scope.Pad(dstF16, srcF16, []int64{1, 2, 1, 2}, PadModeReflect, 0), nil)
	_ = srcUnin

	var badCases = []struct {
		name string
		run  func() error
	}{
		{name: "nil_dst", run: func() error { return scope.Pad(nil, srcF32, []int64{1, 2, 1, 2}, PadModeConstant, 0) }},
		{name: "nil_src", run: func() error { return scope.Pad(dstF32, nil, []int64{1, 2, 1, 2}, PadModeConstant, 0) }},
		{name: "alias", run: func() error { return scope.Pad(srcF32, srcF32, []int64{0, 0, 0, 0}, PadModeConstant, 0) }},
		{name: "dtype_mismatch", run: func() error { return scope.Pad(dstF16, srcF32, []int64{1, 2, 1, 2}, PadModeConstant, 0) }},
		{name: "bf16_unsupported", run: func() error { return scope.Pad(dstBF16, srcBF16, []int64{1, 2, 1, 2}, PadModeConstant, 0) }},
		{name: "bad_mode", run: func() error { return scope.Pad(dstF32, srcF32, []int64{1, 2, 1, 2}, PadMode(9), 0) }},
		{name: "bad_pads_len", run: func() error { return scope.Pad(dstF32, srcF32, []int64{1, 2}, PadModeConstant, 0) }},
		{name: "rank_mismatch", run: func() error { return scope.Pad(dst1D, srcF32, []int64{1, 2, 1, 2}, PadModeConstant, 0) }},
		{name: "output_shape_mismatch", run: func() error { return scope.Pad(dstBad, srcF32, []int64{1, 2, 1, 2}, PadModeConstant, 0) }},
		{name: "rank_gt_6", run: func() error { return scope.Pad(dst7D, src7D, make([]int64, 14), PadModeEdge, 0) }},
	}
	for _, tc := range badCases {
		t.Run(tc.name, func(t *testing.T) {
			var got = tc.run()
			if !errors.Is(got, ErrInvalid) {
				t.Fatalf("Pad(%s) = %v, want ErrInvalid", tc.name, got)
			}
		})
	}
}
