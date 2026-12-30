package gpu

import (
	"errors"
	"testing"
)

func TestCompareLogicalMaskValidation(t *testing.T) {
	var (
		dev    = newDevice(&fakeBackend{}, 1<<20)
		aF32   = requireTensorWithDType(t, dev, Float32, 2, 3, 4)
		bF32   = requireTensorWithDType(t, dev, Float32, 1)
		aF16   = requireTensorWithDType(t, dev, Float16, 2, 3, 4)
		bF16   = requireTensorWithDType(t, dev, Float16, 1)
		aI32   = requireTensorWithDType(t, dev, Int32, 2, 3, 4)
		bI32   = requireTensorWithDType(t, dev, Int32, 1)
		outI32 = requireTensorWithDType(t, dev, Int32, 2, 3, 4)
		outF32 = requireTensorWithDType(t, dev, Float32, 2, 3, 4)
		outF16 = requireTensorWithDType(t, dev, Float16, 2, 3, 4)
		sumI32 = requireTensorWithDType(t, dev, Int32, 2, 3)
	)
	defer dev.Close()
	defer aF32.Close()
	defer bF32.Close()
	defer aF16.Close()
	defer bF16.Close()
	defer aI32.Close()
	defer bI32.Close()
	defer outI32.Close()
	defer outF32.Close()
	defer outF16.Close()
	defer sumI32.Close()

	requireError(t, aF32.Upload(make([]float32, 24)), nil)
	requireError(t, bF32.Upload([]float32{0.5}), nil)
	requireError(t, aF16.UploadBits(make([]uint16, 24)), nil)
	requireError(t, bF16.UploadBits([]uint16{0x3800}), nil)
	requireError(t, aI32.UploadInt32(make([]int32, 24)), nil)
	requireError(t, bI32.UploadInt32([]int32{1}), nil)

	t.Run("valid_ops", func(t *testing.T) {
		var s = requireScope(t, dev)
		defer s.Close()
		requireError(t, s.Equal(aF32, bF32, outI32), nil)
		requireError(t, s.Greater(aF32, bF32, outI32), nil)
		requireError(t, s.GreaterOrEqual(aF32, bF32, outI32), nil)
		requireError(t, s.Less(aF32, bF32, outI32), nil)
		requireError(t, s.LessOrEqual(aF32, bF32, outI32), nil)

		requireError(t, s.Equal(aF16, bF16, outI32), nil)
		requireError(t, s.Greater(aF16, bF16, outI32), nil)
		requireError(t, s.GreaterOrEqual(aF16, bF16, outI32), nil)
		requireError(t, s.Less(aF16, bF16, outI32), nil)
		requireError(t, s.LessOrEqual(aF16, bF16, outI32), nil)

		requireError(t, s.Equal(aI32, bI32, outI32), nil)
		requireError(t, s.Greater(aI32, bI32, outI32), nil)
		requireError(t, s.GreaterOrEqual(aI32, bI32, outI32), nil)
		requireError(t, s.Less(aI32, bI32, outI32), nil)
		requireError(t, s.LessOrEqual(aI32, bI32, outI32), nil)

		requireError(t, s.LogicalAnd(aI32, bI32, outI32), nil)
		requireError(t, s.LogicalOr(aI32, bI32, outI32), nil)
		requireError(t, s.LogicalNot(aI32, outI32), nil)

		requireError(t, s.Where(bI32, aF32, bF32, outF32), nil)
		requireError(t, s.Where(bI32, aF16, bF16, outF16), nil)
		requireError(t, s.Where(bI32, aI32, bI32, outI32), nil)

		requireError(t, s.Cast(aF32, outI32), nil)
		requireError(t, s.Cast(aI32, outF32), nil)
		requireError(t, s.Cast(aF16, outI32), nil)
		requireError(t, s.Cast(aI32, outF16), nil)
		requireError(t, s.Cast(aI32, outI32), nil)

		requireError(t, s.ReduceSum(aI32, sumI32, -1), nil)
	})

	var errCases = []struct {
		name string
		fn   func(*Scope) error
	}{
		{name: "ge_float_out", fn: func(s *Scope) error { return s.GreaterOrEqual(aF32, bF32, outF32) }},
		{name: "lt_float_out", fn: func(s *Scope) error { return s.Less(aF32, bF32, outF32) }},
		{name: "le_float_out", fn: func(s *Scope) error { return s.LessOrEqual(aF32, bF32, outF32) }},
		{name: "and_float_in", fn: func(s *Scope) error { return s.LogicalAnd(aF32, bF32, outI32) }},
		{name: "or_float_out", fn: func(s *Scope) error { return s.LogicalOr(aI32, bI32, outF32) }},
		{name: "not_float_in", fn: func(s *Scope) error { return s.LogicalNot(aF32, outI32) }},
		{name: "not_shape_mismatch", fn: func(s *Scope) error { return s.LogicalNot(bI32, outI32) }},
		{name: "not_alias", fn: func(s *Scope) error { return s.LogicalNot(outI32, outI32) }},
		{name: "where_i32_data_f32_cond", fn: func(s *Scope) error { return s.Where(bF32, aI32, bI32, outI32) }},
	}
	for _, tc := range errCases {
		t.Run(tc.name, func(t *testing.T) {
			var s = requireScope(t, dev)
			defer s.Close()
			if err := tc.fn(s); !errors.Is(err, ErrInvalid) {
				t.Fatalf("%s = %v, want ErrInvalid", tc.name, err)
			}
		})
	}
}
