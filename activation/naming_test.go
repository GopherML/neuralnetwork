package activation_test

import (
	"testing"

	"github.com/GopherML/neuralnetwork/activation"
	"github.com/GopherML/neuralnetwork/matrix"
)

func Test_Name_BuiltInActivations(t *testing.T) {
	type testcase struct {
		name       string
		function   activation.Activation
		serialized string
	}

	var segmented *activation.SegmentedSoftmax
	var err error

	if segmented, err = activation.NewSegmentedSoftmax(2, 3); err != nil {
		t.Fatalf("NewSegmentedSoftmax returned error: %v", err)
	}

	tests := []testcase{
		{
			name:       "elu",
			function:   activation.ELU{},
			serialized: "elu",
		},
		{
			name:       "gelu",
			function:   activation.GELU{},
			serialized: "gelu",
		},
		{
			name:       "leaky relu",
			function:   activation.LeakyReLU{},
			serialized: "leaky_relu",
		},
		{
			name:       "linear",
			function:   activation.Linear{},
			serialized: "linear",
		},
		{
			name:       "relu",
			function:   activation.ReLU{},
			serialized: "relu",
		},
		{
			name:       "sigmoid",
			function:   activation.Sigmoid{},
			serialized: "sigmoid",
		},
		{
			name:       "softmax",
			function:   activation.Softmax{},
			serialized: "softmax",
		},
		{
			name:       "segmented softmax",
			function:   segmented,
			serialized: "segmented_softmax",
		},
		{
			name:       "tanh",
			function:   activation.Tanh{},
			serialized: "tanh",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var (
				name string
				err  error
			)

			name, err = activation.Name(tt.function)
			if err != nil {
				t.Fatalf("Name returned error: %v", err)
			}

			if name != tt.serialized {
				t.Fatalf("Name = %q, want %q", name, tt.serialized)
			}
		})
	}
}

func Test_FromName_BuiltInActivations(t *testing.T) {
	type testcase struct {
		name string
	}

	tests := []testcase{
		{name: "elu"},
		{name: "gelu"},
		{name: "leaky_relu"},
		{name: "linear"},
		{name: "relu"},
		{name: "sigmoid"},
		{name: "softmax"},
		{name: "tanh"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var (
				function activation.Activation
				name     string
				err      error
			)

			function, err = activation.FromName(tt.name)
			if err != nil {
				t.Fatalf("FromName returned error: %v", err)
			}

			name, err = activation.Name(function)
			if err != nil {
				t.Fatalf("Name returned error: %v", err)
			}

			if name != tt.name {
				t.Fatalf("round-trip name = %q, want %q", name, tt.name)
			}
		})
	}
}

func Test_FromName_RejectsUnknownName(t *testing.T) {
	var (
		function activation.Activation
		err      error
	)

	function, err = activation.FromName("swish")
	if err == nil {
		t.Fatal("FromName error = nil, want error")
	}

	if function != nil {
		t.Fatal("FromName returned activation on error")
	}
}

func Test_FromName_RejectsSegmentedSoftmaxWithoutConfiguration(t *testing.T) {
	var (
		function activation.Activation
		err      error
	)

	function, err = activation.FromName("segmented_softmax")
	if err == nil {
		t.Fatal("FromName error = nil, want configuration error")
	}
	if function != nil {
		t.Fatal("FromName returned activation on error")
	}
}

type unsupportedActivation struct{}

func (u unsupportedActivation) Forward(input *matrix.Matrix) (output *matrix.Matrix, err error) {
	return input, nil
}

func (u unsupportedActivation) Backward(input, outputGradient *matrix.Matrix) (inputGradient *matrix.Matrix, err error) {
	return outputGradient, nil
}

func Test_Name_PointersAndInvalidActivations(t *testing.T) {
	type validCase struct {
		name       string
		function   activation.Activation
		serialized string
	}

	type invalidCase struct {
		name     string
		function activation.Activation
	}

	var (
		validTests   []validCase
		invalidTests []invalidCase
	)

	validTests = []validCase{
		{name: "elu pointer", function: &activation.ELU{}, serialized: "elu"},
		{name: "gelu pointer", function: &activation.GELU{}, serialized: "gelu"},
		{name: "leaky relu pointer", function: &activation.LeakyReLU{}, serialized: "leaky_relu"},
		{name: "linear pointer", function: &activation.Linear{}, serialized: "linear"},
		{name: "relu pointer", function: &activation.ReLU{}, serialized: "relu"},
		{name: "sigmoid pointer", function: &activation.Sigmoid{}, serialized: "sigmoid"},
		{name: "softmax pointer", function: &activation.Softmax{}, serialized: "softmax"},
		{name: "tanh pointer", function: &activation.Tanh{}, serialized: "tanh"},
	}

	for _, tt := range validTests {
		t.Run(tt.name, func(t *testing.T) {
			var (
				name string
				err  error
			)

			name, err = activation.Name(tt.function)
			if err != nil {
				t.Fatalf("Name returned error: %v", err)
			}
			if name != tt.serialized {
				t.Fatalf("Name = %q, want %q", name, tt.serialized)
			}
		})
	}

	invalidTests = []invalidCase{
		{name: "nil interface", function: nil},
		{name: "nil elu pointer", function: (*activation.ELU)(nil)},
		{name: "nil gelu pointer", function: (*activation.GELU)(nil)},
		{name: "nil leaky relu pointer", function: (*activation.LeakyReLU)(nil)},
		{name: "nil linear pointer", function: (*activation.Linear)(nil)},
		{name: "nil relu pointer", function: (*activation.ReLU)(nil)},
		{name: "nil sigmoid pointer", function: (*activation.Sigmoid)(nil)},
		{name: "nil softmax pointer", function: (*activation.Softmax)(nil)},
		{name: "nil segmented softmax pointer", function: (*activation.SegmentedSoftmax)(nil)},
		{name: "nil tanh pointer", function: (*activation.Tanh)(nil)},
		{name: "unsupported custom type", function: unsupportedActivation{}},
	}

	for _, tt := range invalidTests {
		t.Run(tt.name, func(t *testing.T) {
			var (
				name string
				err  error
			)

			name, err = activation.Name(tt.function)
			if err == nil {
				t.Fatalf("Name(%T) = %q, want error", tt.function, name)
			}
			if name != "" {
				t.Fatalf("Name(%T) returned %q on error, want empty string", tt.function, name)
			}
		})
	}
}
