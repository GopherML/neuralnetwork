package matrix_test

import (
	"errors"
	"math/rand"
	"testing"

	"github.com/GopherML/neuralnetwork/matrix"
)

func Test_Constructors_ValidateDimensionsAndInputs(t *testing.T) {
	type testcase struct {
		name string
		run  func() (*matrix.Matrix, error)
	}

	var (
		maxInt int
		tests  []testcase
		tt     testcase
	)

	maxInt = int(^uint(0) >> 1)
	tests = []testcase{
		{
			name: "FromSlice zero rows",
			run: func() (*matrix.Matrix, error) {
				return matrix.FromSlice(0, 2, []float32{})
			},
		},
		{
			name: "FromSlice overflow",
			run: func() (*matrix.Matrix, error) {
				return matrix.FromSlice(maxInt, 2, []float32{1})
			},
		},
		{
			name: "NewUniform zero rows",
			run: func() (*matrix.Matrix, error) {
				return matrix.NewUniform(0, 2, 0, 1, rand.New(rand.NewSource(1)))
			},
		},
		{
			name: "NewUniform zero cols",
			run: func() (*matrix.Matrix, error) {
				return matrix.NewUniform(2, 0, 0, 1, rand.New(rand.NewSource(1)))
			},
		},
		{
			name: "NewNormal zero rows",
			run: func() (*matrix.Matrix, error) {
				return matrix.NewNormal(0, 2, 0, 1, rand.New(rand.NewSource(1)))
			},
		},
		{
			name: "NewNormal zero cols",
			run: func() (*matrix.Matrix, error) {
				return matrix.NewNormal(2, 0, 0, 1, rand.New(rand.NewSource(1)))
			},
		},
		{
			name: "NewXavierUniform zero fanIn",
			run: func() (*matrix.Matrix, error) {
				return matrix.NewXavierUniform(0, 2, rand.New(rand.NewSource(1)))
			},
		},
		{
			name: "NewHeNormal zero fanOut",
			run: func() (*matrix.Matrix, error) {
				return matrix.NewHeNormal(2, 0, rand.New(rand.NewSource(1)))
			},
		},
	}

	for _, tt = range tests {
		t.Run(tt.name, func(t *testing.T) {
			var (
				got *matrix.Matrix
				err error
			)

			got, err = tt.run()
			if err == nil {
				t.Fatalf("error = nil, want error")
			}
			if got != nil {
				t.Fatalf("got %v on error, want nil", got)
			}
		})
	}
}

func Test_NilMatrixReceivers(t *testing.T) {
	type testcase struct {
		name string
		run  func() error
	}

	var (
		nilMatrix *matrix.Matrix
		valid     *matrix.Matrix
		rowVec    *matrix.Matrix
		colDest   *matrix.Matrix
		rowDest   *matrix.Matrix
		transDest *matrix.Matrix
		tests     []testcase
		tt        testcase
	)

	valid = mustMatrix(t, 2, 2, []float32{1, 2, 3, 4})
	rowVec = mustMatrix(t, 1, 2, []float32{1, 2})
	colDest = mustMatrix(t, 1, 2, []float32{0, 0})
	rowDest = mustMatrix(t, 2, 1, []float32{0, 0})
	transDest = mustMatrix(t, 2, 2, []float32{0, 0, 0, 0})

	if nilMatrix.Rows() != 0 {
		t.Fatalf("nil.Rows() = %d, want 0", nilMatrix.Rows())
	}
	if nilMatrix.Cols() != 0 {
		t.Fatalf("nil.Cols() = %d, want 0", nilMatrix.Cols())
	}
	var rows, cols int
	rows, cols = nilMatrix.Shape()
	if rows != 0 || cols != 0 {
		t.Fatalf("nil.Shape() = (%d, %d), want (0, 0)", rows, cols)
	}

	tests = []testcase{
		{name: "Validate", run: func() error { return nilMatrix.Validate() }},
		{name: "ValuesInto", run: func() error { return nilMatrix.ValuesInto(make([]float32, 4)) }},
		{name: "At", run: func() error { _, err := nilMatrix.At(0, 0); return err }},
		{name: "Set", run: func() error { return nilMatrix.Set(0, 0, 1) }},
		{name: "Fill", run: func() error { return nilMatrix.Fill(1) }},
		{name: "Clone", run: func() error { _, err := nilMatrix.Clone(); return err }},
		{name: "CopyFrom", run: func() error { return nilMatrix.CopyFrom(valid) }},
		{name: "CopyValuesFrom", run: func() error { return nilMatrix.CopyValuesFrom([]float32{1, 2, 3, 4}) }},
		{name: "SelectRows", run: func() error { _, err := nilMatrix.SelectRows([]int{0}); return err }},
		{name: "SelectRowsInto", run: func() error { return nilMatrix.SelectRowsInto([]int{0}, valid) }},
		{name: "Add", run: func() error { _, err := nilMatrix.Add(valid); return err }},
		{name: "AddInto", run: func() error { return nilMatrix.AddInto(valid, valid) }},
		{name: "AddInPlace", run: func() error { return nilMatrix.AddInPlace(valid) }},
		{name: "AddScaledInPlace", run: func() error { return nilMatrix.AddScaledInPlace(valid, 1) }},
		{name: "AddMappedInPlace", run: func() error { return nilMatrix.AddMappedInPlace(valid, func(v float32) float32 { return v }) }},
		{name: "AdamUpdateInPlace", run: func() error { return nilMatrix.AdamUpdateInPlace(valid, valid, valid, 0.1, 0.9, 0.99, 1e-8, 1, 1) }},
		{name: "MultiplyScalarInPlace", run: func() error { return nilMatrix.MultiplyScalarInPlace(2) }},
		{name: "Subtract", run: func() error { _, err := nilMatrix.Subtract(valid); return err }},
		{name: "SubtractInto", run: func() error { return nilMatrix.SubtractInto(valid, valid) }},
		{name: "MultiplyElements", run: func() error { _, err := nilMatrix.MultiplyElements(valid); return err }},
		{name: "MultiplyElementsInto", run: func() error { return nilMatrix.MultiplyElementsInto(valid, valid) }},
		{name: "DivideElements", run: func() error { _, err := nilMatrix.DivideElements(valid); return err }},
		{name: "DivideElementsInto", run: func() error { return nilMatrix.DivideElementsInto(valid, valid) }},
		{name: "AddScalar", run: func() error { _, err := nilMatrix.AddScalar(1); return err }},
		{name: "AddScalarInto", run: func() error { return nilMatrix.AddScalarInto(1, valid) }},
		{name: "MultiplyScalar", run: func() error { _, err := nilMatrix.MultiplyScalar(2); return err }},
		{name: "MultiplyScalarInto", run: func() error { return nilMatrix.MultiplyScalarInto(2, valid) }},
		{name: "DivideScalar", run: func() error { _, err := nilMatrix.DivideScalar(2); return err }},
		{name: "DivideScalarInto", run: func() error { return nilMatrix.DivideScalarInto(2, valid) }},
		{name: "SoftmaxRowsInto", run: func() error { return nilMatrix.SoftmaxRowsInto(valid) }},
		{name: "SoftmaxRowsBackwardInto", run: func() error { return nilMatrix.SoftmaxRowsBackwardInto(valid, transDest) }},
		{name: "SegmentedSoftmaxRowsInto", run: func() error { return nilMatrix.SegmentedSoftmaxRowsInto([]int{2}, valid) }},
		{name: "SegmentedSoftmaxRowsBackwardInto", run: func() error { return nilMatrix.SegmentedSoftmaxRowsBackwardInto([]int{2}, valid, transDest) }},
		{name: "MatMul", run: func() error { _, err := nilMatrix.MatMul(valid); return err }},
		{name: "MatMulInto", run: func() error { return nilMatrix.MatMulInto(valid, transDest) }},
		{name: "MatMulLeftTransposeInto", run: func() error { return nilMatrix.MatMulLeftTransposeInto(valid, transDest) }},
		{name: "MatMulRightTransposeInto", run: func() error { return nilMatrix.MatMulRightTransposeInto(valid, transDest) }},
		{name: "Transpose", run: func() error { _, err := nilMatrix.Transpose(); return err }},
		{name: "TransposeInto", run: func() error { return nilMatrix.TransposeInto(transDest) }},
		{name: "RowSums", run: func() error { _, err := nilMatrix.RowSums(); return err }},
		{name: "RowSumsInto", run: func() error { return nilMatrix.RowSumsInto(rowDest) }},
		{name: "ColumnSums", run: func() error { _, err := nilMatrix.ColumnSums(); return err }},
		{name: "ColumnSumsInto", run: func() error { return nilMatrix.ColumnSumsInto(colDest) }},
		{name: "AccumulateColumnSumsInto", run: func() error { return nilMatrix.AccumulateColumnSumsInto(colDest) }},
		{name: "AddRowVectorInPlace", run: func() error { return nilMatrix.AddRowVectorInPlace(rowVec) }},
		{name: "Apply", run: func() error { _, err := nilMatrix.Apply(func(v float32) float32 { return v }); return err }},
		{name: "ApplyInto", run: func() error { return nilMatrix.ApplyInto(func(v float32) float32 { return v }, valid) }},
		{name: "Pairwise", run: func() error { return nilMatrix.Pairwise(valid, func(_, _ int, _, _ float32) error { return nil }) }},
		{name: "PairwiseInto", run: func() error {
			return nilMatrix.PairwiseInto(valid, transDest, func(_, _ int, _, _ float32) (float32, error) { return 0, nil })
		}},
	}

	for _, tt = range tests {
		t.Run(tt.name, func(t *testing.T) {
			var err error

			err = tt.run()
			if err == nil {
				t.Fatalf("%s on nil matrix returned nil error, want error", tt.name)
			}
		})
	}
}

func Test_CopyFrom_Self(t *testing.T) {
	var (
		m   *matrix.Matrix
		err error
	)

	m = mustMatrix(t, 2, 2, []float32{1, 2, 3, 4})
	if err = m.CopyFrom(m); err != nil {
		t.Fatalf("CopyFrom(self) returned error: %v", err)
	}
	requireMatrixValues(t, m, []float32{1, 2, 3, 4})
}

func Test_ElementwiseAndScalar_ValidationEdges(t *testing.T) {
	type testcase struct {
		name string
		run  func() error
	}

	var (
		left      *matrix.Matrix
		right     *matrix.Matrix
		wrong     *matrix.Matrix
		nilMatrix *matrix.Matrix
		tests     []testcase
		tt        testcase
	)

	left = mustMatrix(t, 2, 2, []float32{1, 2, 3, 4})
	right = mustMatrix(t, 2, 2, []float32{5, 6, 7, 8})
	wrong = mustMatrix(t, 1, 4, []float32{1, 2, 3, 4})

	tests = []testcase{
		{name: "Add nil other", run: func() error { _, err := left.Add(nilMatrix); return err }},
		{name: "AddInto wrong other", run: func() error { return left.AddInto(wrong, right) }},
		{name: "AddInto nil result", run: func() error { return left.AddInto(right, nilMatrix) }},
		{name: "AddScaledInPlace wrong other", run: func() error { return left.AddScaledInPlace(wrong, 1) }},
		{name: "AddMappedInPlace wrong other", run: func() error { return left.AddMappedInPlace(wrong, func(v float32) float32 { return v }) }},
		{name: "Subtract wrong other", run: func() error { _, err := left.Subtract(wrong); return err }},
		{name: "SubtractInto wrong other", run: func() error { return left.SubtractInto(wrong, right) }},
		{name: "SubtractInto wrong result", run: func() error { return left.SubtractInto(right, wrong) }},
		{name: "MultiplyElements wrong other", run: func() error { _, err := left.MultiplyElements(wrong); return err }},
		{name: "MultiplyElementsInto wrong other", run: func() error { return left.MultiplyElementsInto(wrong, right) }},
		{name: "MultiplyElementsInto wrong result", run: func() error { return left.MultiplyElementsInto(right, wrong) }},
		{name: "DivideElements wrong other", run: func() error { _, err := left.DivideElements(wrong); return err }},
		{name: "DivideElementsInto wrong other", run: func() error { return left.DivideElementsInto(wrong, right) }},
		{name: "DivideElementsInto wrong result", run: func() error { return left.DivideElementsInto(right, wrong) }},
		{name: "AddScalarInto wrong result", run: func() error { return left.AddScalarInto(1, wrong) }},
		{name: "MultiplyScalarInto wrong result", run: func() error { return left.MultiplyScalarInto(2, wrong) }},
		{name: "DivideScalarInto wrong result", run: func() error { return left.DivideScalarInto(2, wrong) }},
		{name: "ApplyInto wrong result", run: func() error { return left.ApplyInto(func(v float32) float32 { return v }, wrong) }},
		{name: "Pairwise callback error", run: func() error {
			return left.Pairwise(right, func(_, _ int, _, _ float32) error {
				return errors.New("stop")
			})
		}},
		{name: "PairwiseInto callback error", run: func() error {
			return left.PairwiseInto(right, mustMatrix(t, 2, 2, []float32{0, 0, 0, 0}), func(_, _ int, _, _ float32) (float32, error) {
				return 0, errors.New("stop")
			})
		}},
		{name: "PairwiseInto wrong result", run: func() error {
			return left.PairwiseInto(right, wrong, func(_, _ int, a, b float32) (float32, error) {
				return a + b, nil
			})
		}},
	}

	for _, tt = range tests {
		t.Run(tt.name, func(t *testing.T) {
			if err := tt.run(); err == nil {
				t.Fatalf("%s returned nil error, want error", tt.name)
			}
		})
	}
}

func Test_AdamUpdateInPlace_ValidationEdges(t *testing.T) {
	type testcase struct {
		name string
		run  func() error
	}

	var (
		params *matrix.Matrix
		grad   *matrix.Matrix
		m1     *matrix.Matrix
		m2     *matrix.Matrix
		wrong  *matrix.Matrix
		tests  []testcase
		tt     testcase
	)

	params = mustMatrix(t, 1, 2, []float32{1, 2})
	grad = mustMatrix(t, 1, 2, []float32{0.1, 0.2})
	m1 = mustMatrix(t, 1, 2, []float32{0, 0})
	m2 = mustMatrix(t, 1, 2, []float32{0, 0})
	wrong = mustMatrix(t, 2, 1, []float32{0, 0})

	tests = []testcase{
		{name: "wrong grad shape", run: func() error { return params.AdamUpdateInPlace(wrong, m1, m2, 0.1, 0.9, 0.99, 1e-8, 1, 1) }},
		{name: "wrong first moment shape", run: func() error { return params.AdamUpdateInPlace(grad, wrong, m2, 0.1, 0.9, 0.99, 1e-8, 1, 1) }},
		{name: "wrong second moment shape", run: func() error { return params.AdamUpdateInPlace(grad, m1, wrong, 0.1, 0.9, 0.99, 1e-8, 1, 1) }},
		{name: "alias params and grad", run: func() error { return params.AdamUpdateInPlace(params, m1, m2, 0.1, 0.9, 0.99, 1e-8, 1, 1) }},
		{name: "alias params and first moment", run: func() error { return params.AdamUpdateInPlace(grad, params, m2, 0.1, 0.9, 0.99, 1e-8, 1, 1) }},
		{name: "alias params and second moment", run: func() error { return params.AdamUpdateInPlace(grad, m1, params, 0.1, 0.9, 0.99, 1e-8, 1, 1) }},
		{name: "alias grad and first moment", run: func() error { return params.AdamUpdateInPlace(grad, grad, m2, 0.1, 0.9, 0.99, 1e-8, 1, 1) }},
		{name: "alias grad and second moment", run: func() error { return params.AdamUpdateInPlace(grad, m1, grad, 0.1, 0.9, 0.99, 1e-8, 1, 1) }},
		{name: "alias moments", run: func() error { return params.AdamUpdateInPlace(grad, m1, m1, 0.1, 0.9, 0.99, 1e-8, 1, 1) }},
		{name: "zero first correction", run: func() error { return params.AdamUpdateInPlace(grad, m1, m2, 0.1, 0.9, 0.99, 1e-8, 0, 1) }},
		{name: "zero second correction", run: func() error { return params.AdamUpdateInPlace(grad, m1, m2, 0.1, 0.9, 0.99, 1e-8, 1, 0) }},
	}

	for _, tt = range tests {
		t.Run(tt.name, func(t *testing.T) {
			if err := tt.run(); err == nil {
				t.Fatalf("%s returned nil error, want error", tt.name)
			}
		})
	}
}

func Test_MatMulTransposeReduction_ValidationEdges(t *testing.T) {
	type testcase struct {
		name string
		run  func() error
	}

	var (
		a         *matrix.Matrix
		b         *matrix.Matrix
		wrong     *matrix.Matrix
		nilMatrix *matrix.Matrix
		dest      *matrix.Matrix
		rowSum    *matrix.Matrix
		colSum    *matrix.Matrix
		tests     []testcase
		tt        testcase
	)

	a = mustMatrix(t, 2, 3, []float32{1, 2, 3, 4, 5, 6})
	b = mustMatrix(t, 3, 2, []float32{1, 2, 3, 4, 5, 6})
	wrong = mustMatrix(t, 4, 4, make([]float32, 16))
	dest = mustMatrix(t, 2, 2, []float32{0, 0, 0, 0})
	rowSum = mustMatrix(t, 2, 1, []float32{0, 0})
	colSum = mustMatrix(t, 1, 3, []float32{0, 0, 0})

	tests = []testcase{
		{name: "MatMul nil right", run: func() error { _, err := a.MatMul(nilMatrix); return err }},
		{name: "MatMul shape mismatch", run: func() error { _, err := a.MatMul(wrong); return err }},
		{name: "MatMulInto nil right", run: func() error { return a.MatMulInto(nilMatrix, dest) }},
		{name: "MatMulInto shape mismatch", run: func() error { return a.MatMulInto(a, dest) }},
		{name: "MatMulLeftTransposeInto nil right", run: func() error { return a.MatMulLeftTransposeInto(nilMatrix, dest) }},
		{name: "MatMulLeftTransposeInto shape mismatch", run: func() error { return a.MatMulLeftTransposeInto(b, dest) }},
		{name: "MatMulRightTransposeInto nil right", run: func() error { return a.MatMulRightTransposeInto(nilMatrix, dest) }},
		{name: "MatMulRightTransposeInto shape mismatch", run: func() error { return a.MatMulRightTransposeInto(b, dest) }},
		{name: "TransposeInto alias", run: func() error { return dest.TransposeInto(dest) }},
		{name: "TransposeInto wrong shape", run: func() error { return a.TransposeInto(dest) }},
		{name: "RowSumsInto alias", run: func() error { return rowSum.RowSumsInto(rowSum) }},
		{name: "RowSumsInto wrong shape", run: func() error { return a.RowSumsInto(dest) }},
		{name: "ColumnSumsInto alias", run: func() error { return colSum.ColumnSumsInto(colSum) }},
		{name: "ColumnSumsInto wrong shape", run: func() error { return a.ColumnSumsInto(dest) }},
		{name: "AccumulateColumnSumsInto alias", run: func() error { return colSum.AccumulateColumnSumsInto(colSum) }},
		{name: "AccumulateColumnSumsInto wrong shape", run: func() error { return a.AccumulateColumnSumsInto(dest) }},
		{name: "AddRowVectorInPlace nil vector", run: func() error { return a.AddRowVectorInPlace(nilMatrix) }},
		{name: "AddRowVectorInPlace wrong vector shape", run: func() error { return a.AddRowVectorInPlace(dest) }},
	}

	for _, tt = range tests {
		t.Run(tt.name, func(t *testing.T) {
			if err := tt.run(); err == nil {
				t.Fatalf("%s returned nil error, want error", tt.name)
			}
		})
	}
}

func Test_SegmentedSoftmax_ValidationEdges(t *testing.T) {
	type testcase struct {
		name string
		run  func() error
	}

	var (
		input  *matrix.Matrix
		grad   *matrix.Matrix
		dest   *matrix.Matrix
		wrong  *matrix.Matrix
		maxInt int
		tests  []testcase
		tt     testcase
	)

	input = mustMatrix(t, 2, 4, []float32{1, 2, 3, 4, 5, 6, 7, 8})
	grad = mustMatrix(t, 2, 4, []float32{1, 1, 1, 1, 1, 1, 1, 1})
	dest = mustMatrix(t, 2, 4, make([]float32, 8))
	wrong = mustMatrix(t, 2, 3, make([]float32, 6))
	maxInt = int(^uint(0) >> 1)

	tests = []testcase{
		{name: "forward empty widths", run: func() error { return input.SegmentedSoftmaxRowsInto(nil, dest) }},
		{name: "forward non-positive width", run: func() error { return input.SegmentedSoftmaxRowsInto([]int{2, 0, 2}, dest) }},
		{name: "forward width overflow", run: func() error { return input.SegmentedSoftmaxRowsInto([]int{maxInt, 1}, dest) }},
		{name: "forward width sum mismatch", run: func() error { return input.SegmentedSoftmaxRowsInto([]int{2, 1}, dest) }},
		{name: "forward wrong dest shape", run: func() error { return input.SegmentedSoftmaxRowsInto([]int{2, 2}, wrong) }},
		{name: "backward empty widths", run: func() error { return input.SegmentedSoftmaxRowsBackwardInto(nil, grad, dest) }},
		{name: "backward non-positive width", run: func() error { return input.SegmentedSoftmaxRowsBackwardInto([]int{-1, 5}, grad, dest) }},
		{name: "backward width sum mismatch", run: func() error { return input.SegmentedSoftmaxRowsBackwardInto([]int{2, 3}, grad, dest) }},
		{name: "backward wrong grad shape", run: func() error { return input.SegmentedSoftmaxRowsBackwardInto([]int{2, 2}, wrong, dest) }},
		{name: "backward wrong dest shape", run: func() error { return input.SegmentedSoftmaxRowsBackwardInto([]int{2, 2}, grad, wrong) }},
		{name: "backward dest aliases grad", run: func() error { return input.SegmentedSoftmaxRowsBackwardInto([]int{2, 2}, grad, grad) }},
	}

	for _, tt = range tests {
		t.Run(tt.name, func(t *testing.T) {
			if err := tt.run(); err == nil {
				t.Fatalf("%s returned nil error, want error", tt.name)
			}
		})
	}
}
