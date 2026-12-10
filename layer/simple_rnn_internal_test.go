package layer

import (
	"strings"
	"testing"

	"github.com/GopherML/neuralnetwork/matrix"
	"github.com/GopherML/neuralnetwork/optimizer"
)

func Test_SimpleRNN_ValidateRejectsInvalidParameterState(t *testing.T) {
	type testcase struct {
		name      string
		modify    func(recurrent *SimpleRNN)
		wantError string
	}

	tests := []testcase{
		{
			name: "nil input weights",
			modify: func(recurrent *SimpleRNN) {
				recurrent.inputWeights = nil
			},
			wantError: "input weights parameter is nil",
		},
		{
			name: "input weight shape mismatch",
			modify: func(recurrent *SimpleRNN) {
				recurrent.inputWeights = mustInternalSimpleRNNParameter(t, 1, 2)
			},
			wantError: "input weights shape mismatch",
		},
		{
			name: "recurrent weight shape mismatch",
			modify: func(recurrent *SimpleRNN) {
				recurrent.recurrentWeights = mustInternalSimpleRNNParameter(t, 1, 2)
			},
			wantError: "recurrent weights shape mismatch",
		},
		{
			name: "bias shape mismatch",
			modify: func(recurrent *SimpleRNN) {
				recurrent.biases = mustInternalSimpleRNNParameter(t, 2, 2)
			},
			wantError: "biases shape mismatch",
		},
		{
			name: "nil recurrent weights",
			modify: func(recurrent *SimpleRNN) {
				recurrent.recurrentWeights = nil
			},
			wantError: "recurrent weights parameter is nil",
		},
		{
			name: "nil biases",
			modify: func(recurrent *SimpleRNN) {
				recurrent.biases = nil
			},
			wantError: "biases parameter is nil",
		},
		{
			name: "invalid empty parameter",
			modify: func(recurrent *SimpleRNN) {
				recurrent.inputWeights = &optimizer.Parameter{}
			},
			wantError: "input weights is nil",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var (
				recurrent *SimpleRNN
				err       error
			)

			recurrent = mustInternalSimpleRNN(t)
			tt.modify(recurrent)
			err = recurrent.validate()
			if err == nil {
				t.Fatal("validate error = nil, want error")
			}
			if !strings.Contains(err.Error(), tt.wantError) {
				t.Fatalf("validate error = %q, want substring %q", err, tt.wantError)
			}
		})
	}
}

func Test_SimpleRNN_BackwardValidatesCachesAndMatrixState(t *testing.T) {
	type testcase struct {
		name      string
		mutate    func(recurrent *SimpleRNN)
		wantError string
	}

	tests := []testcase{
		{
			name: "nil input cache",
			mutate: func(recurrent *SimpleRNN) {
				recurrent.inputCache = nil
			},
			wantError: "input cache is nil",
		},
		{
			name: "nil hidden cache",
			mutate: func(recurrent *SimpleRNN) {
				recurrent.hiddenCache = nil
			},
			wantError: "hidden cache is nil",
		},
		{
			name: "wrong input cache shape",
			mutate: func(recurrent *SimpleRNN) {
				recurrent.inputCache = mustInternalSimpleRNNMatrix(t, 1, 1)
			},
			wantError: "input cache shape mismatch",
		},
		{
			name: "wrong hidden cache shape",
			mutate: func(recurrent *SimpleRNN) {
				recurrent.hiddenCache = mustInternalSimpleRNNMatrix(t, 1, 1)
			},
			wantError: "hidden cache shape mismatch",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var (
				recurrent *SimpleRNN
				err       error
			)

			recurrent = mustInternalSimpleRNN(t)
			if _, err = recurrent.Forward(mustInternalSimpleRNNMatrix(t, 1, 4)); err != nil {
				t.Fatalf("Forward returned error: %v", err)
			}
			tt.mutate(recurrent)
			if _, err = recurrent.Backward(mustInternalSimpleRNNMatrix(t, 1, 4)); err == nil {
				t.Fatal("Backward error = nil, want error")
			}
			if !strings.Contains(err.Error(), tt.wantError) {
				t.Fatalf("Backward error = %q, want substring %q", err, tt.wantError)
			}
		})
	}

	var invalidMatrix matrix.Matrix
	if err := validateSimpleRNNMatrix("test matrix", &invalidMatrix, 1, 1); err == nil || !strings.Contains(err.Error(), "test matrix invalid") {
		t.Fatalf("validateSimpleRNNMatrix error = %v, want invalid matrix error", err)
	}
}

func mustInternalSimpleRNNMatrix(tb testing.TB, rows, cols int) (value *matrix.Matrix) {
	var err error

	tb.Helper()
	value, err = matrix.New(rows, cols)
	if err != nil {
		tb.Fatalf("matrix.New returned error: %v", err)
	}

	return value
}

func mustInternalSimpleRNN(tb testing.TB) (recurrent *SimpleRNN) {
	var (
		config     SimpleRNNConfig
		inputShape SequenceShape
		err        error
	)

	tb.Helper()
	inputShape, err = NewSequenceShape(2, 2)
	if err != nil {
		tb.Fatalf("NewSequenceShape returned error: %v", err)
	}
	config, err = NewSimpleRNNConfig(inputShape, 2)
	if err != nil {
		tb.Fatalf("NewSimpleRNNConfig returned error: %v", err)
	}
	recurrent, err = NewSimpleRNN(config, ZeroWeights, ZeroWeights)
	if err != nil {
		tb.Fatalf("NewSimpleRNN returned error: %v", err)
	}

	return recurrent
}

func mustInternalSimpleRNNParameter(tb testing.TB, rows, cols int) (parameter *optimizer.Parameter) {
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
