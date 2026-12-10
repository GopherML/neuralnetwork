package model

import (
	"bytes"
	"errors"
	"math"
	"strings"
	"testing"

	activationpkg "github.com/GopherML/neuralnetwork/activation"
	layerpkg "github.com/GopherML/neuralnetwork/layer"
	matrixpkg "github.com/GopherML/neuralnetwork/matrix"
)

func TestSerializedLayerFromLayerRejectsNilAndInvalidLayers(t *testing.T) {
	type testcase struct {
		name     string
		layer    layerpkg.Layer
		wantText string
	}

	var (
		nilAct      *layerpkg.Activation
		nilAdapt    *layerpkg.AdaptiveAveragePool2D
		nilAvg      *layerpkg.AveragePool2D
		nilBN       *layerpkg.BatchNormalization
		nilBN2D     *layerpkg.BatchNormalization2D
		nilConv     *layerpkg.Conv2D
		nilDense    *layerpkg.Dense
		nilDropout  *layerpkg.Dropout
		nilFlatten  *layerpkg.Flatten
		nilGather   *layerpkg.GatherLastValid
		nilLastStep *layerpkg.LastStep
		nilMaxPool  *layerpkg.MaxPool2D
		nilRNN      *layerpkg.SimpleRNN
		badActLayer *layerpkg.Activation
		err         error
	)

	if badActLayer, err = layerpkg.NewActivation(unknownTestActivation{}); err != nil {
		t.Fatalf("NewActivation returned error: %v", err)
	}

	tests := []testcase{
		{name: "untyped nil", layer: nil, wantText: "is nil"},
		{name: "typed nil activation", layer: nilAct, wantText: "activation layer is nil"},
		{name: "typed nil adaptive avg pool", layer: nilAdapt, wantText: "adaptive average pool2d layer is nil"},
		{name: "typed nil avg pool", layer: nilAvg, wantText: "average pool2d layer is nil"},
		{name: "typed nil bn", layer: nilBN, wantText: "batch normalization layer is nil"},
		{name: "typed nil bn2d", layer: nilBN2D, wantText: "batch normalization2d layer is nil"},
		{name: "typed nil conv2d", layer: nilConv, wantText: "conv2d layer is nil"},
		{name: "typed nil dense", layer: nilDense, wantText: "dense layer is nil"},
		{name: "typed nil dropout", layer: nilDropout, wantText: "dropout layer is nil"},
		{name: "typed nil flatten", layer: nilFlatten, wantText: "flatten layer is nil"},
		{name: "typed nil gather", layer: nilGather, wantText: "gather last valid layer is nil"},
		{name: "typed nil last step", layer: nilLastStep, wantText: "last step layer is nil"},
		{name: "typed nil max pool", layer: nilMaxPool, wantText: "max pool2d layer is nil"},
		{name: "typed nil simple rnn", layer: nilRNN, wantText: "simple rnn layer is nil"},
		{name: "unknown activation", layer: badActLayer, wantText: "activation name failed"},
		{name: "zero bn", layer: &layerpkg.BatchNormalization{}, wantText: "gamma parameter is nil"},
		{name: "zero bn2d", layer: &layerpkg.BatchNormalization2D{}, wantText: "gamma parameter is nil"},
		{name: "zero conv2d", layer: &layerpkg.Conv2D{}, wantText: "configuration serialize failed"},
		{name: "zero dense", layer: &layerpkg.Dense{}, wantText: "weights parameter is nil"},
		{name: "zero flatten", layer: &layerpkg.Flatten{}, wantText: "input shape serialize failed"},
		{name: "zero gather", layer: &layerpkg.GatherLastValid{}, wantText: "input shape serialize failed"},
		{name: "zero last step", layer: &layerpkg.LastStep{}, wantText: "input shape serialize failed"},
		{name: "zero max pool", layer: &layerpkg.MaxPool2D{}, wantText: "configuration serialize failed"},
		{name: "zero avg pool", layer: &layerpkg.AveragePool2D{}, wantText: "configuration serialize failed"},
		{name: "zero adaptive avg pool", layer: &layerpkg.AdaptiveAveragePool2D{}, wantText: "configuration serialize failed"},
		{name: "zero simple rnn", layer: &layerpkg.SimpleRNN{}, wantText: "input shape serialize failed"},
	}

	if _, err = sequentialDocumentFromModel(nil); err == nil {
		t.Fatal("sequentialDocumentFromModel(nil) error = nil, want error")
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, err = serializedLayerFromLayer(0, tt.layer); err == nil || !strings.Contains(err.Error(), tt.wantText) {
				t.Fatalf("serializedLayerFromLayer error = %v, want substring %q", err, tt.wantText)
			}
		})
	}
}

func TestSerializedLayerDeserializationRejectsMalformedConfigs(t *testing.T) {
	validM := func(rows, cols int) *serializedMatrix {
		return &serializedMatrix{
			Rows:   rows,
			Cols:   cols,
			Values: make([]float32, rows*cols),
		}
	}
	invalidM := &serializedMatrix{Rows: 0, Cols: 1}
	wrongM := validM(1, 5)

	tests := []struct {
		name     string
		layer    serializedLayer
		wantText string
	}{
		// BatchNormalization
		{name: "bn missing gamma", layer: serializedLayer{Type: serializationLayerBatchNormalization}, wantText: "gamma is missing"},
		{name: "bn missing beta", layer: serializedLayer{Type: serializationLayerBatchNormalization, Gamma: validM(1, 2)}, wantText: "beta is missing"},
		{name: "bn missing mean", layer: serializedLayer{Type: serializationLayerBatchNormalization, Gamma: validM(1, 2), Beta: validM(1, 2)}, wantText: "running mean is missing"},
		{name: "bn missing var", layer: serializedLayer{Type: serializationLayerBatchNormalization, Gamma: validM(1, 2), Beta: validM(1, 2), RunningMean: validM(1, 2)}, wantText: "running variance is missing"},
		{name: "bn invalid gamma", layer: serializedLayer{Type: serializationLayerBatchNormalization, Gamma: invalidM, Beta: validM(1, 2), RunningMean: validM(1, 2), RunningVariance: validM(1, 2)}, wantText: "gamma load failed"},
		{name: "bn invalid beta", layer: serializedLayer{Type: serializationLayerBatchNormalization, Gamma: validM(1, 2), Beta: invalidM, RunningMean: validM(1, 2), RunningVariance: validM(1, 2)}, wantText: "beta load failed"},
		{name: "bn invalid mean", layer: serializedLayer{Type: serializationLayerBatchNormalization, Gamma: validM(1, 2), Beta: validM(1, 2), RunningMean: invalidM, RunningVariance: validM(1, 2)}, wantText: "running mean load failed"},
		{name: "bn invalid var", layer: serializedLayer{Type: serializationLayerBatchNormalization, Gamma: validM(1, 2), Beta: validM(1, 2), RunningMean: validM(1, 2), RunningVariance: invalidM}, wantText: "running variance load failed"},
		{name: "bn invalid config", layer: serializedLayer{Type: serializationLayerBatchNormalization, FeatureSize: 0, Gamma: validM(1, 2), Beta: validM(1, 2), RunningMean: validM(1, 2), RunningVariance: validM(1, 2)}, wantText: "construct failed"},
		{name: "bn gamma shape mismatch", layer: serializedLayer{Type: serializationLayerBatchNormalization, FeatureSize: 2, Momentum: 0.9, Epsilon: 1e-5, Gamma: wrongM, Beta: validM(1, 2), RunningMean: validM(1, 2), RunningVariance: validM(1, 2)}, wantText: "gamma copy failed"},
		{name: "bn beta shape mismatch", layer: serializedLayer{Type: serializationLayerBatchNormalization, FeatureSize: 2, Momentum: 0.9, Epsilon: 1e-5, Gamma: validM(1, 2), Beta: wrongM, RunningMean: validM(1, 2), RunningVariance: validM(1, 2)}, wantText: "beta copy failed"},
		{name: "bn mean shape mismatch", layer: serializedLayer{Type: serializationLayerBatchNormalization, FeatureSize: 2, Momentum: 0.9, Epsilon: 1e-5, Gamma: validM(1, 2), Beta: validM(1, 2), RunningMean: wrongM, RunningVariance: validM(1, 2)}, wantText: "running mean copy failed"},
		{name: "bn var shape mismatch", layer: serializedLayer{Type: serializationLayerBatchNormalization, FeatureSize: 2, Momentum: 0.9, Epsilon: 1e-5, Gamma: validM(1, 2), Beta: validM(1, 2), RunningMean: validM(1, 2), RunningVariance: wrongM}, wantText: "running variance copy failed"},

		// BatchNormalization2D
		{name: "bn2d missing gamma", layer: serializedLayer{Type: serializationLayerBatchNormalization2D}, wantText: "gamma is missing"},
		{name: "bn2d missing beta", layer: serializedLayer{Type: serializationLayerBatchNormalization2D, Gamma: validM(1, 2)}, wantText: "beta is missing"},
		{name: "bn2d missing mean", layer: serializedLayer{Type: serializationLayerBatchNormalization2D, Gamma: validM(1, 2), Beta: validM(1, 2)}, wantText: "running mean is missing"},
		{name: "bn2d missing var", layer: serializedLayer{Type: serializationLayerBatchNormalization2D, Gamma: validM(1, 2), Beta: validM(1, 2), RunningMean: validM(1, 2)}, wantText: "running variance is missing"},
		{name: "bn2d invalid gamma", layer: serializedLayer{Type: serializationLayerBatchNormalization2D, Gamma: invalidM, Beta: validM(1, 2), RunningMean: validM(1, 2), RunningVariance: validM(1, 2)}, wantText: "gamma load failed"},
		{name: "bn2d invalid beta", layer: serializedLayer{Type: serializationLayerBatchNormalization2D, Gamma: validM(1, 2), Beta: invalidM, RunningMean: validM(1, 2), RunningVariance: validM(1, 2)}, wantText: "beta load failed"},
		{name: "bn2d invalid mean", layer: serializedLayer{Type: serializationLayerBatchNormalization2D, Gamma: validM(1, 2), Beta: validM(1, 2), RunningMean: invalidM, RunningVariance: validM(1, 2)}, wantText: "running mean load failed"},
		{name: "bn2d invalid var", layer: serializedLayer{Type: serializationLayerBatchNormalization2D, Gamma: validM(1, 2), Beta: validM(1, 2), RunningMean: validM(1, 2), RunningVariance: invalidM}, wantText: "running variance load failed"},
		{name: "bn2d missing shape", layer: serializedLayer{Type: serializationLayerBatchNormalization2D, Gamma: validM(1, 2), Beta: validM(1, 2), RunningMean: validM(1, 2), RunningVariance: validM(1, 2)}, wantText: "input shape is missing"},
		{name: "bn2d invalid config", layer: serializedLayer{Type: serializationLayerBatchNormalization2D, InputChannels: 2, InputHeight: 2, InputWidth: 2, Momentum: -1, Epsilon: 1e-5, Gamma: validM(1, 2), Beta: validM(1, 2), RunningMean: validM(1, 2), RunningVariance: validM(1, 2)}, wantText: "construct failed"},
		{name: "bn2d gamma mismatch", layer: serializedLayer{Type: serializationLayerBatchNormalization2D, InputChannels: 2, InputHeight: 2, InputWidth: 2, Momentum: 0.9, Epsilon: 1e-5, Gamma: wrongM, Beta: validM(1, 2), RunningMean: validM(1, 2), RunningVariance: validM(1, 2)}, wantText: "gamma copy failed"},
		{name: "bn2d beta mismatch", layer: serializedLayer{Type: serializationLayerBatchNormalization2D, InputChannels: 2, InputHeight: 2, InputWidth: 2, Momentum: 0.9, Epsilon: 1e-5, Gamma: validM(1, 2), Beta: wrongM, RunningMean: validM(1, 2), RunningVariance: validM(1, 2)}, wantText: "beta copy failed"},
		{name: "bn2d mean mismatch", layer: serializedLayer{Type: serializationLayerBatchNormalization2D, InputChannels: 2, InputHeight: 2, InputWidth: 2, Momentum: 0.9, Epsilon: 1e-5, Gamma: validM(1, 2), Beta: validM(1, 2), RunningMean: wrongM, RunningVariance: validM(1, 2)}, wantText: "running mean copy failed"},
		{name: "bn2d var mismatch", layer: serializedLayer{Type: serializationLayerBatchNormalization2D, InputChannels: 2, InputHeight: 2, InputWidth: 2, Momentum: 0.9, Epsilon: 1e-5, Gamma: validM(1, 2), Beta: validM(1, 2), RunningMean: validM(1, 2), RunningVariance: wrongM}, wantText: "running variance copy failed"},

		// Conv2D
		{name: "conv2d missing weights", layer: serializedLayer{Type: serializationLayerConv2D}, wantText: "weights are missing"},
		{name: "conv2d missing biases", layer: serializedLayer{Type: serializationLayerConv2D, Weights: validM(1, 1)}, wantText: "biases are missing"},
		{name: "conv2d missing shape", layer: serializedLayer{Type: serializationLayerConv2D, Weights: validM(1, 1), Biases: validM(1, 1)}, wantText: "input shape is missing"},
		{name: "conv2d invalid config", layer: serializedLayer{Type: serializationLayerConv2D, InputChannels: 1, InputHeight: 4, InputWidth: 4, OutputChannels: 1, KernelHeight: 0, KernelWidth: 2, StrideHeight: 1, StrideWidth: 1, Weights: validM(4, 1), Biases: validM(1, 1)}, wantText: "configuration load failed"},
		{name: "conv2d invalid weights", layer: serializedLayer{Type: serializationLayerConv2D, InputChannels: 1, InputHeight: 4, InputWidth: 4, OutputChannels: 1, KernelHeight: 2, KernelWidth: 2, StrideHeight: 1, StrideWidth: 1, Weights: invalidM, Biases: validM(1, 1)}, wantText: "weights load failed"},
		{name: "conv2d invalid biases", layer: serializedLayer{Type: serializationLayerConv2D, InputChannels: 1, InputHeight: 4, InputWidth: 4, OutputChannels: 1, KernelHeight: 2, KernelWidth: 2, StrideHeight: 1, StrideWidth: 1, Weights: validM(4, 1), Biases: invalidM}, wantText: "biases load failed"},
		{name: "conv2d weights shape mismatch", layer: serializedLayer{Type: serializationLayerConv2D, InputChannels: 1, InputHeight: 4, InputWidth: 4, OutputChannels: 1, KernelHeight: 2, KernelWidth: 2, StrideHeight: 1, StrideWidth: 1, Weights: wrongM, Biases: validM(1, 1)}, wantText: "construct failed"},
		{name: "conv2d biases shape mismatch", layer: serializedLayer{Type: serializationLayerConv2D, InputChannels: 1, InputHeight: 4, InputWidth: 4, OutputChannels: 1, KernelHeight: 2, KernelWidth: 2, StrideHeight: 1, StrideWidth: 1, Weights: validM(4, 1), Biases: wrongM}, wantText: "biases copy failed"},

		// Dense
		{name: "dense missing weights", layer: serializedLayer{Type: serializationLayerDense}, wantText: "weights are missing"},
		{name: "dense missing biases", layer: serializedLayer{Type: serializationLayerDense, Weights: validM(2, 2)}, wantText: "biases are missing"},
		{name: "dense invalid weights", layer: serializedLayer{Type: serializationLayerDense, InputSize: 2, OutputSize: 2, Weights: invalidM, Biases: validM(1, 2)}, wantText: "weights load failed"},
		{name: "dense invalid biases", layer: serializedLayer{Type: serializationLayerDense, InputSize: 2, OutputSize: 2, Weights: validM(2, 2), Biases: invalidM}, wantText: "biases load failed"},
		{name: "dense weights mismatch", layer: serializedLayer{Type: serializationLayerDense, InputSize: 2, OutputSize: 2, Weights: wrongM, Biases: validM(1, 2)}, wantText: "construct failed"},
		{name: "dense biases mismatch", layer: serializedLayer{Type: serializationLayerDense, InputSize: 2, OutputSize: 2, Weights: validM(2, 2), Biases: wrongM}, wantText: "biases copy failed"},

		// Dropout, Flatten, GatherLastValid, LastStep, Pooling
		{name: "dropout invalid rate", layer: serializedLayer{Type: serializationLayerDropout, Rate: -0.25}, wantText: "dropout construct failed"},
		{name: "flatten invalid shape", layer: serializedLayer{Type: serializationLayerFlatten, InputChannels: -1, InputHeight: 2, InputWidth: 2}, wantText: "input shape load failed"},
		{name: "gather invalid shape", layer: serializedLayer{Type: serializationLayerGatherLastValid, Steps: -1, FeatureSize: 2}, wantText: "input shape load failed"},
		{name: "last step invalid shape", layer: serializedLayer{Type: serializationLayerLastStep, Steps: -1, FeatureSize: 2}, wantText: "input shape load failed"},
		{name: "avg pool invalid shape", layer: serializedLayer{Type: serializationLayerAveragePool2D, InputChannels: -1, InputHeight: 2, InputWidth: 2}, wantText: "input shape load failed"},
		{name: "avg pool invalid config", layer: serializedLayer{Type: serializationLayerAveragePool2D, InputChannels: 1, InputHeight: 4, InputWidth: 4, WindowHeight: 0, WindowWidth: 2, StrideHeight: 1, StrideWidth: 1}, wantText: "configuration load failed"},
		{name: "adaptive avg pool invalid shape", layer: serializedLayer{Type: serializationLayerAdaptiveAveragePool2D, InputChannels: -1, InputHeight: 2, InputWidth: 2}, wantText: "input shape load failed"},
		{name: "adaptive avg pool invalid config", layer: serializedLayer{Type: serializationLayerAdaptiveAveragePool2D, InputChannels: 1, InputHeight: 4, InputWidth: 4, OutputHeight: 0, OutputWidth: 2}, wantText: "configuration load failed"},
		{name: "max pool invalid shape", layer: serializedLayer{Type: serializationLayerMaxPool2D, InputChannels: -1, InputHeight: 2, InputWidth: 2}, wantText: "input shape load failed"},
		{name: "max pool invalid config", layer: serializedLayer{Type: serializationLayerMaxPool2D, InputChannels: 1, InputHeight: 4, InputWidth: 4, WindowHeight: 0, WindowWidth: 2, StrideHeight: 1, StrideWidth: 1}, wantText: "configuration load failed"},

		// SimpleRNN
		{name: "rnn missing input weights", layer: serializedLayer{Type: serializationLayerSimpleRNN}, wantText: "input weights are missing"},
		{name: "rnn missing recurrent weights", layer: serializedLayer{Type: serializationLayerSimpleRNN, InputWeights: validM(2, 3)}, wantText: "recurrent weights are missing"},
		{name: "rnn missing biases", layer: serializedLayer{Type: serializationLayerSimpleRNN, InputWeights: validM(2, 3), RecurrentWeights: validM(3, 3)}, wantText: "biases are missing"},
		{name: "rnn missing shape", layer: serializedLayer{Type: serializationLayerSimpleRNN, InputWeights: validM(2, 3), RecurrentWeights: validM(3, 3), Biases: validM(1, 3)}, wantText: "input shape is missing"},
		{name: "rnn invalid hidden size", layer: serializedLayer{Type: serializationLayerSimpleRNN, Steps: 2, FeatureSize: 2, HiddenSize: 0, InputWeights: validM(2, 3), RecurrentWeights: validM(3, 3), Biases: validM(1, 3)}, wantText: "configuration load failed"},
		{name: "rnn invalid input weights", layer: serializedLayer{Type: serializationLayerSimpleRNN, Steps: 2, FeatureSize: 2, HiddenSize: 3, InputWeights: invalidM, RecurrentWeights: validM(3, 3), Biases: validM(1, 3)}, wantText: "input weights load failed"},
		{name: "rnn invalid recurrent weights", layer: serializedLayer{Type: serializationLayerSimpleRNN, Steps: 2, FeatureSize: 2, HiddenSize: 3, InputWeights: validM(2, 3), RecurrentWeights: invalidM, Biases: validM(1, 3)}, wantText: "recurrent weights load failed"},
		{name: "rnn invalid biases", layer: serializedLayer{Type: serializationLayerSimpleRNN, Steps: 2, FeatureSize: 2, HiddenSize: 3, InputWeights: validM(2, 3), RecurrentWeights: validM(3, 3), Biases: invalidM}, wantText: "biases load failed"},
		{name: "rnn weights mismatch", layer: serializedLayer{Type: serializationLayerSimpleRNN, Steps: 2, FeatureSize: 2, HiddenSize: 3, InputWeights: wrongM, RecurrentWeights: validM(3, 3), Biases: validM(1, 3)}, wantText: "construct failed"},
		{name: "rnn biases mismatch", layer: serializedLayer{Type: serializationLayerSimpleRNN, Steps: 2, FeatureSize: 2, HiddenSize: 3, InputWeights: validM(2, 3), RecurrentWeights: validM(3, 3), Biases: wrongM}, wantText: "biases copy failed"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := tt.layer.layer(0); err == nil || !strings.Contains(err.Error(), tt.wantText) {
				t.Fatalf("layer() error = %v, want substring %q", err, tt.wantText)
			}
		})
	}
}

func TestSerializedMatrixAndJSONHelpersRejectInvalidState(t *testing.T) {
	t.Run("serializedMatrix copyInto and validate errors", func(t *testing.T) {
		invalid := serializedMatrix{Rows: 0, Cols: 1}
		if err := invalid.copyInto(&matrixpkg.Matrix{}); err == nil {
			t.Fatal("copyInto invalid source error = nil, want error")
		}
		valid := serializedMatrix{Rows: 1, Cols: 1, Values: []float32{1}}
		if err := valid.copyInto(nil); err == nil {
			t.Fatal("copyInto nil destination error = nil, want error")
		}
		if err := valid.copyInto(&matrixpkg.Matrix{}); err == nil {
			t.Fatal("copyInto invalid destination error = nil, want error")
		}
		overflow := serializedMatrix{Rows: math.MaxInt, Cols: 2}
		if err := overflow.validate(); err == nil || !strings.Contains(err.Error(), "too large") {
			t.Fatalf("validate overflow error = %v, want too large", err)
		}
		if _, err := serializedMatrixFromMatrix(&matrixpkg.Matrix{}); err == nil {
			t.Fatal("serializedMatrixFromMatrix invalid matrix error = nil, want error")
		}
	})

	t.Run("encodeSequential writer error and trailing malformed JSON", func(t *testing.T) {
		net, err := NewSequential()
		if err != nil {
			t.Fatalf("NewSequential returned error: %v", err)
		}
		if err = encodeSequential(&limitedFailWriter{remaining: 0, err: errors.New("write boom")}, net); err == nil || !strings.Contains(err.Error(), "encode JSON") {
			t.Fatalf("encodeSequential error = %v, want encode JSON", err)
		}

		var valid bytes.Buffer
		if err = encodeSequential(&valid, net); err != nil {
			t.Fatalf("encodeSequential returned error: %v", err)
		}
		valid.WriteString(" {")
		if _, err = decodeSequential(&valid); err == nil || !strings.Contains(err.Error(), "decode trailing JSON") {
			t.Fatalf("decodeSequential trailing malformed error = %v, want decode trailing JSON", err)
		}
	})
}

type unknownTestActivation struct{}

func (unknownTestActivation) Forward(input *matrixpkg.Matrix) (*matrixpkg.Matrix, error) {
	return input.Clone()
}

func (unknownTestActivation) Backward(input, outputGradient *matrixpkg.Matrix) (*matrixpkg.Matrix, error) {
	return outputGradient.Clone()
}

var _ activationpkg.Activation = unknownTestActivation{}
