package model

import (
	"math"
	"testing"

	"github.com/GopherML/neuralnetwork/loss"
	"github.com/GopherML/neuralnetwork/optimizer"
)

func Test_FitConfigValidateRejectsInvalidEarlyStopping(t *testing.T) {
	type testcase struct {
		name          string
		earlyStopping *EarlyStopping
	}

	var tests []testcase

	tests = []testcase{
		{
			name:          "zero patience",
			earlyStopping: &EarlyStopping{},
		},
		{
			name: "negative min delta",
			earlyStopping: &EarlyStopping{
				patience: 1,
				minDelta: -0.1,
			},
		},
		{
			name: "nan min delta",
			earlyStopping: &EarlyStopping{
				patience: 1,
				minDelta: float32(math.NaN()),
			},
		},
		{
			name: "infinite min delta",
			earlyStopping: &EarlyStopping{
				patience: 1,
				minDelta: float32(math.Inf(1)),
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var (
				sgd    *optimizer.SGD
				config FitConfig
				err    error
			)

			sgd, err = optimizer.NewSGD(0.1)
			if err != nil {
				t.Fatalf("NewSGD returned error: %v", err)
			}

			config = FitConfig{
				Epochs:        1,
				BatchSize:     1,
				Optimizer:     sgd,
				Loss:          loss.MeanSquaredError{},
				EarlyStopping: tt.earlyStopping,
			}

			err = config.validate()
			if err == nil {
				t.Fatal("validate error = nil, want error")
			}
		})
	}
}

func Test_SequenceAndBatchSourceFitConfigValidate(t *testing.T) {
	type testcase struct {
		name string
		run  func(sgd *optimizer.SGD) error
	}

	var (
		sgd   *optimizer.SGD
		tests []testcase
		err   error
	)

	if sgd, err = optimizer.NewSGD(0.1); err != nil {
		t.Fatalf("NewSGD returned error: %v", err)
	}

	tests = []testcase{
		{
			name: "sequence invalid early stopping",
			run: func(opt *optimizer.SGD) error {
				return SequenceFitConfig{
					Epochs:        1,
					BatchSize:     1,
					Optimizer:     opt,
					Loss:          loss.MeanSquaredError{},
					EarlyStopping: &EarlyStopping{},
				}.validate()
			},
		},
		{
			name: "batch source non-positive epochs",
			run: func(opt *optimizer.SGD) error {
				return BatchSourceFitConfig{
					Epochs:    0,
					Optimizer: opt,
					Loss:      loss.MeanSquaredError{},
				}.validate()
			},
		},
		{
			name: "batch source nil optimizer",
			run: func(*optimizer.SGD) error {
				return BatchSourceFitConfig{
					Epochs: 1,
					Loss:   loss.MeanSquaredError{},
				}.validate()
			},
		},
		{
			name: "batch source nil loss",
			run: func(opt *optimizer.SGD) error {
				return BatchSourceFitConfig{
					Epochs:    1,
					Optimizer: opt,
				}.validate()
			},
		},
		{
			name: "batch source invalid early stopping",
			run: func(opt *optimizer.SGD) error {
				return BatchSourceFitConfig{
					Epochs:        1,
					Optimizer:     opt,
					Loss:          loss.MeanSquaredError{},
					EarlyStopping: &EarlyStopping{},
				}.validate()
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if err = tt.run(sgd); err == nil {
				t.Fatal("validate error = nil, want error")
			}
		})
	}
}

func Test_EarlyStoppingState_HandlesNilAndImprovementReset(t *testing.T) {
	var (
		nilState *earlyStoppingState
		state    earlyStoppingState
		config   *EarlyStopping
		err      error
	)

	if nilState.observe(EpochMetrics{Loss: 1}) {
		t.Fatal("nil earlyStoppingState.observe = true, want false")
	}

	if config, err = NewEarlyStopping(2, 0.1); err != nil {
		t.Fatalf("NewEarlyStopping returned error: %v", err)
	}
	state = newEarlyStoppingState(config)
	if state.observe(EpochMetrics{Loss: 5}) {
		t.Fatal("initial observe returned stop=true")
	}
	if state.observe(EpochMetrics{Loss: 4.95}) {
		t.Fatal("first non-improving observe returned stop=true")
	}
	if state.observe(EpochMetrics{Loss: 4.5}) {
		t.Fatal("improving observe returned stop=true")
	}
	if state.waitCount != 0 || state.bestLoss != 4.5 {
		t.Fatalf("state after improvement = (%d, %g), want (0, 4.5)", state.waitCount, state.bestLoss)
	}
	if state.observe(EpochMetrics{Loss: 4.5}) {
		t.Fatal("first plateau observe after improvement returned stop=true")
	}
	if !state.observe(EpochMetrics{Loss: 4.5}) {
		t.Fatal("second plateau observe after improvement returned stop=false")
	}
}
