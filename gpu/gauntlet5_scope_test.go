package gpu

import (
	"errors"
	"testing"
)

func Test_Scope_UnaryAbsExpErf_Validation(t *testing.T) {
	var (
		dev   = newDevice(&fakeBackend{}, 4096)
		scope = requireScope(t, dev)
	)
	defer scope.Close()

	var (
		inF32    = requireTensorWithDType(t, dev, Float32, 2, 4)
		outF32   = requireTensorWithDType(t, dev, Float32, 2, 4)
		inF16    = requireTensorWithDType(t, dev, Float16, 2, 4)
		outF16   = requireTensorWithDType(t, dev, Float16, 2, 4)
		badShape = requireTensorWithDType(t, dev, Float32, 2, 3)
		inBF16   = requireTensorWithDType(t, dev, BFloat16, 2, 4)
		outBF16  = requireTensorWithDType(t, dev, BFloat16, 2, 4)
	)
	defer inF32.Close()
	defer outF32.Close()
	defer inF16.Close()
	defer outF16.Close()
	defer badShape.Close()
	defer inBF16.Close()
	defer outBF16.Close()

	requireError(t, inF32.Upload(make([]float32, 8)), nil)
	requireError(t, inF16.UploadBits(make([]uint16, 8)), nil)
	requireError(t, inBF16.UploadBits(make([]uint16, 8)), nil)

	type opEntry struct {
		name string
		fn   func(*Scope, *Tensor, *Tensor) error
	}
	var ops = []opEntry{
		{name: "Abs", fn: (*Scope).Abs},
		{name: "Exp", fn: (*Scope).Exp},
		{name: "Erf", fn: (*Scope).Erf},
	}

	for _, op := range ops {
		t.Run(op.name, func(t *testing.T) {
			var s = requireScope(t, dev)
			requireError(t, op.fn(s, inF32, outF32), nil)
			requireError(t, op.fn(s, inF16, outF16), nil)
			requireError(t, s.Close(), nil)

			var cases = []struct {
				name string
				in   *Tensor
				out  *Tensor
			}{
				{name: "nil_input", in: nil, out: outF32},
				{name: "nil_dst", in: inF32, out: nil},
				{name: "shape_mismatch", in: inF32, out: badShape},
				{name: "dtype_mismatch", in: inF32, out: outF16},
				{name: "unsupported_bf16", in: inBF16, out: outBF16},
				{name: "alias_same", in: inF32, out: inF32},
			}
			for _, tc := range cases {
				t.Run(tc.name, func(t *testing.T) {
					var badScope = requireScope(t, dev)
					defer badScope.Close()
					var err = op.fn(badScope, tc.in, tc.out)
					if !errors.Is(err, ErrInvalid) {
						t.Fatalf("%s(%s) = %v, want ErrInvalid", op.name, tc.name, err)
					}
				})
			}
		})
	}
}

func Test_Scope_ReduceSum_Validation(t *testing.T) {
	var (
		dev      = newDevice(&fakeBackend{}, 4096)
		in3D     = requireTensorWithDType(t, dev, Float32, 2, 3, 4)
		keepAx1  = requireTensorWithDType(t, dev, Float32, 2, 1, 4)
		sqAx1    = requireTensorWithDType(t, dev, Float32, 2, 4)
		sqAxNeg1 = requireTensorWithDType(t, dev, Float32, 2, 3)
		badDst   = requireTensorWithDType(t, dev, Float32, 2, 2)
		in1D     = requireTensorWithDType(t, dev, Float32, 5)
		out1D    = requireTensorWithDType(t, dev, Float32, 1)
		inF16    = requireTensorWithDType(t, dev, Float16, 2, 3, 4)
		outF16   = requireTensorWithDType(t, dev, Float16, 2, 4)
	)
	defer in3D.Close()
	defer keepAx1.Close()
	defer sqAx1.Close()
	defer sqAxNeg1.Close()
	defer badDst.Close()
	defer in1D.Close()
	defer out1D.Close()
	defer inF16.Close()
	defer outF16.Close()

	requireError(t, in3D.Upload(make([]float32, 24)), nil)
	requireError(t, in1D.Upload(make([]float32, 5)), nil)
	requireError(t, inF16.UploadBits(make([]uint16, 24)), nil)

	var okCases = []struct {
		name string
		in   *Tensor
		out  *Tensor
		axis int
	}{
		{name: "keepdims_axis1", in: in3D, out: keepAx1, axis: 1},
		{name: "squeezed_axis1", in: in3D, out: sqAx1, axis: 1},
		{name: "squeezed_neg1", in: in3D, out: sqAxNeg1, axis: -1},
		{name: "rank1_keepdims", in: in1D, out: out1D, axis: 0},
		{name: "float16_squeezed", in: inF16, out: outF16, axis: -2},
	}
	for _, tc := range okCases {
		t.Run(tc.name, func(t *testing.T) {
			var s = requireScope(t, dev)
			defer s.Close()
			requireError(t, s.ReduceSum(tc.in, tc.out, tc.axis), nil)
		})
	}

	var errCases = []struct {
		name string
		in   *Tensor
		out  *Tensor
		axis int
	}{
		{name: "nil_input", in: nil, out: sqAx1, axis: 1},
		{name: "nil_dst", in: in3D, out: nil, axis: 1},
		{name: "axis_too_high", in: in3D, out: sqAx1, axis: 3},
		{name: "axis_too_low", in: in3D, out: sqAx1, axis: -4},
		{name: "wrong_dst_shape", in: in3D, out: badDst, axis: 1},
		{name: "dtype_mismatch", in: in3D, out: outF16, axis: 1},
		{name: "alias_same", in: in1D, out: in1D, axis: 0},
	}
	for _, tc := range errCases {
		t.Run(tc.name, func(t *testing.T) {
			var s = requireScope(t, dev)
			defer s.Close()
			var err = s.ReduceSum(tc.in, tc.out, tc.axis)
			if !errors.Is(err, ErrInvalid) {
				t.Fatalf("ReduceSum(%s) = %v, want ErrInvalid", tc.name, err)
			}
		})
	}
}

func Test_Scope_SliceAxis_Validation(t *testing.T) {
	var (
		dev     = newDevice(&fakeBackend{}, 4096)
		in4D    = requireTensorWithDType(t, dev, Float32, 1, 1, 2, 3)
		out4D   = requireTensorWithDType(t, dev, Float32, 1, 1, 2, 2)
		inF16   = requireTensorWithDType(t, dev, Float16, 2, 6, 3)
		outF16  = requireTensorWithDType(t, dev, Float16, 2, 3, 3)
		badRank = requireTensorWithDType(t, dev, Float32, 2, 2)
		badDim  = requireTensorWithDType(t, dev, Float32, 1, 1, 1, 2)
	)
	defer in4D.Close()
	defer out4D.Close()
	defer inF16.Close()
	defer outF16.Close()
	defer badRank.Close()
	defer badDim.Close()

	requireError(t, in4D.Upload(make([]float32, 6)), nil)
	requireError(t, inF16.UploadBits(make([]uint16, 36)), nil)

	var okCases = []struct {
		name  string
		in    *Tensor
		out   *Tensor
		axis  int
		start int
		step  int
	}{
		{name: "whisper_axis3", in: in4D, out: out4D, axis: 3, start: 0, step: 1},
		{name: "whisper_neg_axis", in: in4D, out: out4D, axis: -1, start: 1, step: 1},
		{name: "f16_step2", in: inF16, out: outF16, axis: 1, start: 0, step: 2},
		{name: "f16_neg_step", in: inF16, out: outF16, axis: 1, start: 5, step: -2},
	}
	for _, tc := range okCases {
		t.Run(tc.name, func(t *testing.T) {
			var s = requireScope(t, dev)
			defer s.Close()
			requireError(t, s.SliceAxis(tc.in, tc.out, tc.axis, tc.start, tc.step), nil)
		})
	}

	var errCases = []struct {
		name  string
		in    *Tensor
		out   *Tensor
		axis  int
		start int
		step  int
	}{
		{name: "nil_input", in: nil, out: out4D, axis: 3, start: 0, step: 1},
		{name: "nil_dst", in: in4D, out: nil, axis: 3, start: 0, step: 1},
		{name: "zero_step", in: in4D, out: out4D, axis: 3, start: 0, step: 0},
		{name: "start_negative", in: in4D, out: out4D, axis: 3, start: -1, step: 1},
		{name: "end_oob", in: in4D, out: out4D, axis: 3, start: 2, step: 1},
		{name: "neg_step_oob", in: in4D, out: out4D, axis: 3, start: 0, step: -1},
		{name: "axis_oob", in: in4D, out: out4D, axis: 4, start: 0, step: 1},
		{name: "rank_mismatch", in: in4D, out: badRank, axis: 3, start: 0, step: 1},
		{name: "non_slice_dim_mismatch", in: in4D, out: badDim, axis: 3, start: 0, step: 1},
		{name: "dtype_mismatch", in: in4D, out: outF16, axis: 3, start: 0, step: 1},
		{name: "alias_same", in: in4D, out: in4D, axis: 3, start: 0, step: 1},
	}
	for _, tc := range errCases {
		t.Run(tc.name, func(t *testing.T) {
			var s = requireScope(t, dev)
			defer s.Close()
			var err = s.SliceAxis(tc.in, tc.out, tc.axis, tc.start, tc.step)
			if !errors.Is(err, ErrInvalid) {
				t.Fatalf("SliceAxis(%s) = %v, want ErrInvalid", tc.name, err)
			}
		})
	}
}

func Test_Scope_WhereEqualGreater_Validation(t *testing.T) {
	var (
		dev    = newDevice(&fakeBackend{}, 4096)
		a      = requireTensorWithDType(t, dev, Float32, 2, 1, 4)
		b      = requireTensorWithDType(t, dev, Float32, 1, 3, 4)
		c      = requireTensorWithDType(t, dev, Float32, 1)
		out    = requireTensorWithDType(t, dev, Float32, 2, 3, 4)
		badOut = requireTensorWithDType(t, dev, Float32, 2, 2, 4)
		incomp = requireTensorWithDType(t, dev, Float32, 2, 2, 4)
		aF16   = requireTensorWithDType(t, dev, Float16, 2, 1, 4)
		bF16   = requireTensorWithDType(t, dev, Float16, 1, 3, 4)
		cF16   = requireTensorWithDType(t, dev, Float16, 1)
		outF16 = requireTensorWithDType(t, dev, Float16, 2, 3, 4)
	)
	defer a.Close()
	defer b.Close()
	defer c.Close()
	defer out.Close()
	defer badOut.Close()
	defer incomp.Close()
	defer aF16.Close()
	defer bF16.Close()
	defer cF16.Close()
	defer outF16.Close()

	requireError(t, a.Upload(make([]float32, 8)), nil)
	requireError(t, b.Upload(make([]float32, 12)), nil)
	requireError(t, c.Upload(make([]float32, 1)), nil)
	requireError(t, incomp.Upload(make([]float32, 16)), nil)
	requireError(t, aF16.UploadBits(make([]uint16, 8)), nil)
	requireError(t, bF16.UploadBits(make([]uint16, 12)), nil)
	requireError(t, cF16.UploadBits(make([]uint16, 1)), nil)

	t.Run("valid_broadcasts", func(t *testing.T) {
		var s = requireScope(t, dev)
		defer s.Close()
		requireError(t, s.Equal(a, b, out), nil)
		requireError(t, s.Greater(a, b, out), nil)
		requireError(t, s.Where(c, a, b, out), nil)
		requireError(t, s.Equal(aF16, bF16, outF16), nil)
		requireError(t, s.Greater(aF16, bF16, outF16), nil)
		requireError(t, s.Where(cF16, aF16, bF16, outF16), nil)
	})

	t.Run("duplicate_read_inputs", func(t *testing.T) {
		var (
			s       = requireScope(t, dev)
			sameOut = requireTensorWithDType(t, dev, Float32, 2, 1, 4)
		)
		defer s.Close()
		defer sameOut.Close()
		requireError(t, s.Equal(a, a, sameOut), nil)
		requireError(t, s.Where(a, a, a, sameOut), nil)
	})

	var errCases = []struct {
		name string
		fn   func(*Scope) error
	}{
		{name: "equal_nil", fn: func(s *Scope) error { return s.Equal(nil, b, out) }},
		{name: "equal_wrong_dst", fn: func(s *Scope) error { return s.Equal(a, b, badOut) }},
		{name: "equal_incompatible", fn: func(s *Scope) error { return s.Equal(incomp, b, out) }},
		{name: "equal_dtype_mismatch", fn: func(s *Scope) error { return s.Equal(a, bF16, out) }},
		{name: "greater_alias", fn: func(s *Scope) error { return s.Greater(out, b, out) }},
		{name: "where_nil", fn: func(s *Scope) error { return s.Where(c, nil, b, out) }},
		{name: "where_wrong_dst", fn: func(s *Scope) error { return s.Where(c, a, b, badOut) }},
		{name: "where_incompatible", fn: func(s *Scope) error { return s.Where(c, incomp, b, out) }},
		{name: "where_dtype_mismatch", fn: func(s *Scope) error { return s.Where(cF16, a, b, out) }},
		{name: "where_alias", fn: func(s *Scope) error { return s.Where(c, out, b, out) }},
	}
	for _, tc := range errCases {
		t.Run(tc.name, func(t *testing.T) {
			var s = requireScope(t, dev)
			defer s.Close()
			var err = tc.fn(s)
			if !errors.Is(err, ErrInvalid) {
				t.Fatalf("%s = %v, want ErrInvalid", tc.name, err)
			}
		})
	}
}
