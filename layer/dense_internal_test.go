package layer

import (
	"strings"
	"testing"

	"github.com/GopherML/neuralnetwork/matrix"
	"github.com/GopherML/neuralnetwork/optimizer"
)

func Test_Dense_ValidateRejectsInvalidInternalState(t *testing.T) {
	type testcase struct {
		name      string
		mutate    func(dense *Dense)
		wantError string
	}

	tests := []testcase{
		{
			name: "non-positive input size",
			mutate: func(dense *Dense) {
				dense.inputSize = 0
			},
			wantError: "input size must be positive",
		},
		{
			name: "non-positive output size",
			mutate: func(dense *Dense) {
				dense.outputSize = 0
			},
			wantError: "output size must be positive",
		},
		{
			name: "nil weights",
			mutate: func(dense *Dense) {
				dense.weights = nil
			},
			wantError: "weights parameter is nil",
		},
		{
			name: "nil biases",
			mutate: func(dense *Dense) {
				dense.biases = nil
			},
			wantError: "biases parameter is nil",
		},
		{
			name: "wrong weights shape",
			mutate: func(dense *Dense) {
				dense.weights = mustInternalDenseParameter(t, 1, 3)
			},
			wantError: "dense weights shape mismatch",
		},
		{
			name: "empty weights parameter",
			mutate: func(dense *Dense) {
				dense.weights = &optimizer.Parameter{}
			},
			wantError: "dense weights is nil",
		},
		{
			name: "wrong biases shape",
			mutate: func(dense *Dense) {
				dense.biases = mustInternalDenseParameter(t, 1, 2)
			},
			wantError: "dense biases shape mismatch",
		},
		{
			name: "empty biases parameter",
			mutate: func(dense *Dense) {
				dense.biases = &optimizer.Parameter{}
			},
			wantError: "dense biases is nil",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var (
				dense *Dense
				err   error
			)

			dense = mustInternalDense(t)
			tt.mutate(dense)
			err = dense.validate()
			if err == nil {
				t.Fatal("validate error = nil, want error")
			}
			if !strings.Contains(err.Error(), tt.wantError) {
				t.Fatalf("validate error = %q, want substring %q", err, tt.wantError)
			}
		})
	}

	var invalidMatrix matrix.Matrix
	if err := validateMatrixShape("test matrix", &invalidMatrix, 1, 1); err == nil {
		t.Fatal("validateMatrixShape error = nil for invalid matrix, want error")
	}
}

func mustInternalDense(tb testing.TB) (dense *Dense) {
	var err error

	tb.Helper()
	dense, err = NewDense(2, 3, ZeroWeights)
	if err != nil {
		tb.Fatalf("NewDense returned error: %v", err)
	}

	return dense
}

func mustInternalDenseParameter(tb testing.TB, rows, cols int) (parameter *optimizer.Parameter) {
	var (
		values *matrix.Matrix
		err    error
	)

	tb.Helper()
	values, err = matrix.New(rows, cols)
	if err != nil {
		tb.Fatalf("matrix.New returned error: %v", err)
	}
	parameter, err = optimizer.NewParameter(values)
	if err != nil {
		tb.Fatalf("NewParameter returned error: %v", err)
	}

	return parameter
}
