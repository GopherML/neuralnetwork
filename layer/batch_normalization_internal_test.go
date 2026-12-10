package layer

import (
	"strings"
	"testing"

	"github.com/GopherML/neuralnetwork/matrix"
)

func Test_BatchNormalization_BackwardValidatesNormalizedCache(t *testing.T) {
	var (
		batchNorm *BatchNormalization
		err       error
	)

	batchNorm = mustInternalBatchNormalization(t)
	batchNorm.normalizedCache = nil

	_, err = batchNorm.Backward(mustInternalMatrix(t, 2, 2, []float32{
		1, 2,
		3, 4,
	}))
	if err == nil {
		t.Fatal("Backward error = nil, want cache error")
	}

	if !strings.Contains(err.Error(), "normalized cache is nil") {
		t.Fatalf("Backward error = %q, want normalized cache error", err.Error())
	}
}

func Test_BatchNormalization_BackwardValidatesInverseStdCache(t *testing.T) {
	var (
		batchNorm *BatchNormalization
		err       error
	)

	batchNorm = mustInternalBatchNormalization(t)
	batchNorm.inverseStdCache = []float32{1}

	_, err = batchNorm.Backward(mustInternalMatrix(t, 2, 2, []float32{
		1, 2,
		3, 4,
	}))
	if err == nil {
		t.Fatal("Backward error = nil, want cache error")
	}

	if !strings.Contains(err.Error(), "inverse std cache length mismatch") {
		t.Fatalf("Backward error = %q, want inverse std cache error", err.Error())
	}
}

func Test_BatchNormalization_ValidateRejectsInvalidInternalState(t *testing.T) {
	type testcase struct {
		name      string
		mutate    func(batchNorm *BatchNormalization)
		wantError string
	}

	tests := []testcase{
		{
			name: "non-positive feature size",
			mutate: func(batchNorm *BatchNormalization) {
				batchNorm.featureSize = 0
			},
			wantError: "feature size must be positive",
		},
		{
			name: "invalid momentum",
			mutate: func(batchNorm *BatchNormalization) {
				batchNorm.momentum = 1
			},
			wantError: "momentum",
		},
		{
			name: "invalid epsilon",
			mutate: func(batchNorm *BatchNormalization) {
				batchNorm.epsilon = 0
			},
			wantError: "epsilon",
		},
		{
			name: "nil gamma",
			mutate: func(batchNorm *BatchNormalization) {
				batchNorm.gamma = nil
			},
			wantError: "gamma parameter is nil",
		},
		{
			name: "nil beta",
			mutate: func(batchNorm *BatchNormalization) {
				batchNorm.beta = nil
			},
			wantError: "beta parameter is nil",
		},
		{
			name: "wrong gamma shape",
			mutate: func(batchNorm *BatchNormalization) {
				batchNorm.gamma = mustInternalSimpleRNNParameter(t, 1, 3)
			},
			wantError: "batch normalization gamma shape mismatch",
		},
		{
			name: "wrong beta shape",
			mutate: func(batchNorm *BatchNormalization) {
				batchNorm.beta = mustInternalSimpleRNNParameter(t, 1, 3)
			},
			wantError: "batch normalization beta shape mismatch",
		},
		{
			name: "wrong running mean shape",
			mutate: func(batchNorm *BatchNormalization) {
				batchNorm.runningMean = mustInternalMatrix(t, 1, 3, []float32{0, 0, 0})
			},
			wantError: "running mean shape mismatch",
		},
		{
			name: "wrong running variance shape",
			mutate: func(batchNorm *BatchNormalization) {
				batchNorm.runningVariance = mustInternalMatrix(t, 1, 3, []float32{1, 1, 1})
			},
			wantError: "running variance shape mismatch",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var (
				batchNorm *BatchNormalization
				err       error
			)

			batchNorm = mustInternalBatchNormalization(t)
			tt.mutate(batchNorm)
			err = batchNorm.validate()
			if err == nil {
				t.Fatal("validate error = nil, want error")
			}
			if !strings.Contains(err.Error(), tt.wantError) {
				t.Fatalf("validate error = %q, want substring %q", err, tt.wantError)
			}
		})
	}
}

func Test_BatchNormalization_BackwardAllocatesGammaValuesWhenNil(t *testing.T) {
	var (
		batchNorm *BatchNormalization
		err       error
	)

	batchNorm = mustInternalBatchNormalization(t)
	batchNorm.gammaValues = nil
	if _, err = batchNorm.Backward(mustInternalMatrix(t, 2, 2, []float32{
		1, 2,
		3, 4,
	})); err != nil {
		t.Fatalf("Backward returned error: %v", err)
	}
}

func mustInternalBatchNormalization(tb testing.TB) (batchNorm *BatchNormalization) {
	var err error

	tb.Helper()

	batchNorm, err = NewBatchNormalization(2)
	if err != nil {
		tb.Fatalf("NewBatchNormalization returned error: %v", err)
	}

	_, err = batchNorm.Forward(mustInternalMatrix(tb, 2, 2, []float32{
		1, 2,
		3, 6,
	}))
	if err != nil {
		tb.Fatalf("Forward returned error: %v", err)
	}

	return batchNorm
}

func mustInternalMatrix(tb testing.TB, rows, cols int, values []float32) (m *matrix.Matrix) {
	var err error

	tb.Helper()

	m, err = matrix.FromSlice(rows, cols, values)
	if err != nil {
		tb.Fatalf("FromSlice returned error: %v", err)
	}

	return m
}
