package gpu

import (
	"errors"
	"testing"
)

func TestScopeAddRowVectorValidation(t *testing.T) {
	var (
		backend   fakeBackend
		dev       = newDevice(&backend, ^uint64(0))
		val2D     = requireTensor(t, dev, 3, 4)
		val3D     = requireTensor(t, dev, 2, 3, 4)
		val1D     = requireTensor(t, dev, 4)
		bias4     = requireTensor(t, dev, 4)
		bias5     = requireTensor(t, dev, 5)
		valFP16   = requireTensorWithDType(t, dev, Float16, 2, 4)
		biasFP16  = requireTensorWithDType(t, dev, Float16, 4)
		aliasView *Tensor
		err       error
	)

	requireError(t, val2D.Upload(make([]float32, 12)), nil)
	requireError(t, val3D.Upload(make([]float32, 24)), nil)
	requireError(t, val1D.Upload(make([]float32, 4)), nil)
	requireError(t, bias4.Upload([]float32{1, 2, 3, 4}), nil)
	requireError(t, bias5.Upload([]float32{1, 2, 3, 4, 5}), nil)
	requireError(t, valFP16.UploadFloat32As(make([]float32, 8)), nil)
	requireError(t, biasFP16.UploadFloat32As(make([]float32, 4)), nil)

	aliasView, err = val2D.View([]int64{12})
	requireError(t, err, nil)

	t.Run("valid 2D and 3D", func(t *testing.T) {
		scope := requireScope(t, dev)
		if err = scope.AddRowVector(val2D, bias4); err != nil {
			t.Fatalf("AddRowVector 2D failed: %v", err)
		}
		if err = scope.AddRowVector(val3D, bias4); err != nil {
			t.Fatalf("AddRowVector 3D failed: %v", err)
		}
		if got := backend.addRowVectors.Load(); got != 2 {
			t.Fatalf("addRowVectors = %d, want 2", got)
		}
	})

	invalidCases := []struct {
		name      string
		values    *Tensor
		rowVector *Tensor
	}{
		{name: "nil values", values: nil, rowVector: bias4},
		{name: "nil rowVector", values: val2D, rowVector: nil},
		{name: "fp16 values", values: valFP16, rowVector: bias4},
		{name: "fp16 rowVector", values: val2D, rowVector: biasFP16},
		{name: "values rank 1", values: val1D, rowVector: bias4},
		{name: "rowVector rank 2", values: val2D, rowVector: val2D},
		{name: "trailing dim mismatch", values: val2D, rowVector: bias5},
		{name: "aliased view", values: val2D, rowVector: aliasView},
	}

	for _, tc := range invalidCases {
		t.Run(tc.name, func(t *testing.T) {
			scope := requireScope(t, dev)
			if err = scope.AddRowVector(tc.values, tc.rowVector); !errors.Is(err, ErrInvalid) {
				t.Fatalf("AddRowVector(%s) err = %v, want ErrInvalid", tc.name, err)
			}
		})
	}
}
