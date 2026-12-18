package gpu

import (
	"context"
	"testing"
)

func Test_Scope_DynamicQuantize_Validation(t *testing.T) {
	var (
		backend   fakeBackend
		dev       = newDevice(&backend, 4096)
		otherBack fakeBackend
		otherDev  = newDevice(&otherBack, 4096)
		inF32     = requireTensorWithDType(t, dev, Float32, 2, 4)
		inF16     = requireTensorWithDType(t, dev, Float16, 2, 4)
		uninitIn  = requireTensorWithDType(t, dev, Float32, 2, 4)
		otherIn   = requireTensorWithDType(t, otherDev, Float32, 2, 4)
		dstF32    = requireTensorWithDType(t, dev, Float32, 2, 4)
		dstF16    = requireTensorWithDType(t, dev, Float16, 2, 4)
		dstBF16   = requireTensorWithDType(t, dev, BFloat16, 2, 4)
		dstWrong  = requireTensorWithDType(t, dev, Float32, 4, 2)
		scaleF32  = requireTensorWithDType(t, dev, Float32, 1)
		scaleF16  = requireTensorWithDType(t, dev, Float16, 1)
		scaleTwo  = requireTensorWithDType(t, dev, Float32, 2)
		in1       = requireTensorWithDType(t, dev, Float32, 1)
		dst1      = requireTensorWithDType(t, dev, Float32, 1)
	)
	requireError(t, inF32.Upload(make([]float32, 8)), nil)
	requireError(t, inF16.UploadBits(make([]uint16, 8)), nil)
	requireError(t, otherIn.Upload(make([]float32, 8)), nil)
	requireError(t, in1.Upload([]float32{1}), nil)

	var (
		inView, viewErr = inF32.View([]int64{2, 4})
		scaleView       *Tensor
	)
	requireError(t, viewErr, nil)
	scaleView, viewErr = scaleF32.View([]int64{1})
	requireError(t, viewErr, nil)

	type errCase struct {
		name string
		run  func(s *Scope) error
		want error
	}
	var cases = []errCase{
		{name: "nil_input", run: func(s *Scope) error { return s.DynamicQuantize(nil, dstF32, scaleF32) }, want: ErrInvalid},
		{name: "nil_dst", run: func(s *Scope) error { return s.DynamicQuantize(inF32, nil, scaleF32) }, want: ErrInvalid},
		{name: "nil_scale", run: func(s *Scope) error { return s.DynamicQuantize(inF32, dstF32, nil) }, want: ErrInvalid},
		{name: "f16_input", run: func(s *Scope) error { return s.DynamicQuantize(inF16, dstF16, scaleF32) }, want: ErrInvalid},
		{name: "bf16_dst", run: func(s *Scope) error { return s.DynamicQuantize(inF32, dstBF16, scaleF32) }, want: ErrInvalid},
		{name: "f16_scale", run: func(s *Scope) error { return s.DynamicQuantize(inF32, dstF32, scaleF16) }, want: ErrInvalid},
		{name: "non_scalar_scale", run: func(s *Scope) error { return s.DynamicQuantize(inF32, dstF32, scaleTwo) }, want: ErrInvalid},
		{name: "shape_mismatch", run: func(s *Scope) error { return s.DynamicQuantize(inF32, dstWrong, scaleF32) }, want: ErrInvalid},
		{name: "alias_input_dst", run: func(s *Scope) error { return s.DynamicQuantize(inF32, inF32, scaleF32) }, want: ErrInvalid},
		{name: "alias_input_dst_view", run: func(s *Scope) error { return s.DynamicQuantize(inF32, inView, scaleF32) }, want: ErrInvalid},
		{name: "alias_input_scale", run: func(s *Scope) error { return s.DynamicQuantize(in1, dst1, in1) }, want: ErrInvalid},
		{name: "alias_dst_scale", run: func(s *Scope) error { return s.DynamicQuantize(in1, scaleF32, scaleView) }, want: ErrInvalid},
		{name: "uninitialized_input", run: func(s *Scope) error { return s.DynamicQuantize(uninitIn, dstF32, scaleF32) }, want: ErrUninitialized},
		{name: "cross_device_input", run: func(s *Scope) error { return s.DynamicQuantize(otherIn, dstF32, scaleF32) }, want: ErrInvalid},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var scope = requireScope(t, dev)
			defer scope.Close()
			requireError(t, tc.run(scope), tc.want)
		})
	}
	if backend.dynamicQuantizes.Load() != 0 {
		t.Fatalf("invalid dynamic quantize reached backend: %d", backend.dynamicQuantizes.Load())
	}

	var scope = requireScope(t, dev)
	requireError(t, scope.DynamicQuantize(inF32, dstF32, scaleF32), nil)
	requireError(t, scope.DynamicQuantize(inF32, dstF16, scaleF32), nil)
	requireError(t, scope.Submit(context.Background()), nil)
	requireError(t, scope.Wait(context.Background()), nil)
	requireError(t, scope.Close(), nil)
	if backend.dynamicQuantizes.Load() != 2 {
		t.Fatalf("dynamicQuantizes encoded = %d, want 2", backend.dynamicQuantizes.Load())
	}
}
