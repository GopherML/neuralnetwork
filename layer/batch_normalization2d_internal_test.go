package layer

import (
	"strings"
	"testing"

	"github.com/GopherML/neuralnetwork/matrix"
	"github.com/GopherML/neuralnetwork/optimizer"
)

func Test_BatchNormalization2D_ValidateRejectsInvalidInternalState(t *testing.T) {
	type testcase struct {
		name      string
		mutate    func(batchNorm *BatchNormalization2D)
		wantError string
	}

	tests := []testcase{
		{
			name: "nil gamma",
			mutate: func(batchNorm *BatchNormalization2D) {
				batchNorm.gamma = nil
			},
			wantError: "gamma parameter is nil",
		},
		{
			name: "nil beta",
			mutate: func(batchNorm *BatchNormalization2D) {
				batchNorm.beta = nil
			},
			wantError: "beta parameter is nil",
		},
		{
			name: "wrong gamma shape",
			mutate: func(batchNorm *BatchNormalization2D) {
				batchNorm.gamma = mustInternalBN2DParameter(t, 1, 3)
			},
			wantError: "batch normalization2d gamma shape mismatch",
		},
		{
			name: "empty gamma parameter",
			mutate: func(batchNorm *BatchNormalization2D) {
				batchNorm.gamma = &optimizer.Parameter{}
			},
			wantError: "batch normalization2d gamma is nil",
		},
		{
			name: "wrong beta shape",
			mutate: func(batchNorm *BatchNormalization2D) {
				batchNorm.beta = mustInternalBN2DParameter(t, 1, 3)
			},
			wantError: "batch normalization2d beta shape mismatch",
		},
		{
			name: "empty beta parameter",
			mutate: func(batchNorm *BatchNormalization2D) {
				batchNorm.beta = &optimizer.Parameter{}
			},
			wantError: "batch normalization2d beta is nil",
		},
		{
			name: "wrong running mean shape",
			mutate: func(batchNorm *BatchNormalization2D) {
				batchNorm.runningMean = mustInternalBN2DMatrix(t, 1, 3)
			},
			wantError: "running mean shape mismatch",
		},
		{
			name: "wrong running variance shape",
			mutate: func(batchNorm *BatchNormalization2D) {
				batchNorm.runningVariance = mustInternalBN2DMatrix(t, 1, 3)
			},
			wantError: "running variance shape mismatch",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var (
				batchNorm *BatchNormalization2D
				err       error
			)

			batchNorm = mustInternalBatchNormalization2D(t)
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

func Test_BatchNormalization2D_BackwardValidatesCaches(t *testing.T) {
	type testcase struct {
		name      string
		mutate    func(batchNorm *BatchNormalization2D)
		wantError string
	}

	tests := []testcase{
		{
			name: "normalized cache length mismatch",
			mutate: func(batchNorm *BatchNormalization2D) {
				batchNorm.normalizedCache = nil
			},
			wantError: "normalized cache length mismatch",
		},
		{
			name: "inverse std cache length mismatch",
			mutate: func(batchNorm *BatchNormalization2D) {
				batchNorm.inverseStdCache = []float32{1}
			},
			wantError: "inverse std cache length mismatch",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var (
				batchNorm *BatchNormalization2D
				err       error
			)

			batchNorm = mustInternalBatchNormalization2D(t)
			if _, err = batchNorm.Forward(mustInternalBN2DMatrix(t, 1, 4)); err != nil {
				t.Fatalf("Forward returned error: %v", err)
			}
			tt.mutate(batchNorm)
			if _, err = batchNorm.Backward(mustInternalBN2DMatrix(t, 1, 4)); err == nil {
				t.Fatal("Backward error = nil, want cache error")
			}
			if !strings.Contains(err.Error(), tt.wantError) {
				t.Fatalf("Backward error = %q, want substring %q", err, tt.wantError)
			}
		})
	}
}

func Test_BatchNormalization2D_BackwardAllocatesGammaValuesWhenNil(t *testing.T) {
	var (
		batchNorm *BatchNormalization2D
		err       error
	)

	batchNorm = mustInternalBatchNormalization2D(t)
	if _, err = batchNorm.Forward(mustInternalBN2DMatrix(t, 1, 4)); err != nil {
		t.Fatalf("Forward returned error: %v", err)
	}
	batchNorm.gammaValues = nil
	if _, err = batchNorm.Backward(mustInternalBN2DMatrix(t, 1, 4)); err != nil {
		t.Fatalf("Backward returned error: %v", err)
	}
}

func mustInternalBatchNormalization2D(tb testing.TB) (batchNorm *BatchNormalization2D) {
	var (
		shape  SpatialShape
		config BatchNormalization2DConfig
		err    error
	)

	tb.Helper()
	if shape, err = NewSpatialShape(2, 1, 2); err != nil {
		tb.Fatalf("NewSpatialShape returned error: %v", err)
	}
	config = BatchNormalization2DConfig{InputShape: shape, Momentum: 0.9, Epsilon: 1e-5}
	if batchNorm, err = NewBatchNormalization2D(config); err != nil {
		tb.Fatalf("NewBatchNormalization2D returned error: %v", err)
	}

	return batchNorm
}

func mustInternalBN2DParameter(tb testing.TB, rows, cols int) (parameter *optimizer.Parameter) {
	var err error

	tb.Helper()
	parameter, err = optimizer.NewParameter(mustInternalBN2DMatrix(tb, rows, cols))
	if err != nil {
		tb.Fatalf("NewParameter returned error: %v", err)
	}

	return parameter
}

func mustInternalBN2DMatrix(tb testing.TB, rows, cols int) (value *matrix.Matrix) {
	var err error

	tb.Helper()
	value, err = matrix.New(rows, cols)
	if err != nil {
		tb.Fatalf("matrix.New returned error: %v", err)
	}

	return value
}
