package model

import (
	"errors"
	"math/rand"
	"strings"
	"testing"

	"github.com/GopherML/neuralnetwork/activation"
	"github.com/GopherML/neuralnetwork/layer"
	"github.com/GopherML/neuralnetwork/matrix"
)

func TestSequentialInternalNilAndZeroGuards(t *testing.T) {
	var (
		nilSeq     *Sequential
		nilScratch *fitScratch
		nilPair    *fitMatrixPair
		err        error
	)

	if nilSeq.Training() {
		t.Fatal("nil Sequential.Training() = true, want false")
	}
	if nilSeq.Parameters() != nil {
		t.Fatal("nil Sequential.Parameters() != nil")
	}
	if err = nilSeq.SetTraining(true); err == nil {
		t.Fatal("nil Sequential.SetTraining error = nil, want error")
	}
	if err = nilSeq.Add(&layer.Flatten{}); err == nil {
		t.Fatal("nil Sequential.Add error = nil, want error")
	}
	if err = nilScratch.release(); err != nil {
		t.Fatalf("nil fitScratch.release returned error: %v", err)
	}
	if err = nilPair.release(); err != nil {
		t.Fatalf("nil fitMatrixPair.release returned error: %v", err)
	}
	nilSeq.invalidateLengthAwareForward()
}

func TestValidateViewFitLayerCoversAllLayerVariantsAndErrors(t *testing.T) {
	var (
		spatial  layer.SpatialShape
		seqShape layer.SequenceShape
		convCfg  layer.Conv2DConfig
		poolCfg  layer.MaxPool2DConfig
		rnnCfg   layer.SimpleRNNConfig

		denseLayer   *layer.Dense
		actLayer     *layer.Activation
		dropoutLayer *layer.Dropout
		bnLayer      *layer.BatchNormalization
		convLayer    *layer.Conv2D
		poolLayer    *layer.MaxPool2D
		flattenLayer *layer.Flatten
		rnnLayer     *layer.SimpleRNN
		lastLayer    *layer.LastStep
		gatherLayer  *layer.GatherLastValid

		nilDense   *layer.Dense
		nilAct     *layer.Activation
		nilDropout *layer.Dropout
		nilBN      *layer.BatchNormalization
		nilConv    *layer.Conv2D
		nilPool    *layer.MaxPool2D
		nilFlatten *layer.Flatten
		nilRNN     *layer.SimpleRNN
		nilLast    *layer.LastStep
		nilGather  *layer.GatherLastValid
		err        error
	)

	if spatial, err = layer.NewSpatialShape(1, 4, 4); err != nil {
		t.Fatalf("NewSpatialShape returned error: %v", err)
	}
	if seqShape, err = layer.NewSequenceShape(2, 3); err != nil {
		t.Fatalf("NewSequenceShape returned error: %v", err)
	}
	if convCfg, err = layer.NewConv2DConfig(spatial, 2, 2, 2, 1, 1, 0, 0); err != nil {
		t.Fatalf("NewConv2DConfig returned error: %v", err)
	}
	if poolCfg, err = layer.NewMaxPool2DConfig(spatial, 2, 2, 2, 2); err != nil {
		t.Fatalf("NewMaxPool2DConfig returned error: %v", err)
	}
	if rnnCfg, err = layer.NewSimpleRNNConfig(seqShape, 4); err != nil {
		t.Fatalf("NewSimpleRNNConfig returned error: %v", err)
	}

	if denseLayer, err = layer.NewDense(3, 2, layer.ZeroWeights); err != nil {
		t.Fatalf("NewDense returned error: %v", err)
	}
	if actLayer, err = layer.NewActivation(activation.Linear{}); err != nil {
		t.Fatalf("NewActivation returned error: %v", err)
	}
	if bnLayer, err = layer.NewBatchNormalization(3); err != nil {
		t.Fatalf("NewBatchNormalization returned error: %v", err)
	}
	if convLayer, err = layer.NewConv2D(convCfg, layer.ZeroWeights); err != nil {
		t.Fatalf("NewConv2D returned error: %v", err)
	}
	if poolLayer, err = layer.NewMaxPool2D(poolCfg); err != nil {
		t.Fatalf("NewMaxPool2D returned error: %v", err)
	}
	if flattenLayer, err = layer.NewFlatten(spatial); err != nil {
		t.Fatalf("NewFlatten returned error: %v", err)
	}
	if rnnLayer, err = layer.NewSimpleRNN(rnnCfg, layer.ZeroWeights, layer.ZeroWeights); err != nil {
		t.Fatalf("NewSimpleRNN returned error: %v", err)
	}
	if lastLayer, err = layer.NewLastStep(seqShape); err != nil {
		t.Fatalf("NewLastStep returned error: %v", err)
	}
	if gatherLayer, err = layer.NewGatherLastValid(seqShape); err != nil {
		t.Fatalf("NewGatherLastValid returned error: %v", err)
	}
	if dropoutLayer, err = layer.NewDropout(0.1, rand.New(rand.NewSource(1))); err != nil {
		t.Fatalf("NewDropout returned error: %v", err)
	}

	tests := []struct {
		name     string
		layer    layer.Layer
		input    int
		wantOut  int
		wantText string
	}{
		{name: "dense ok", layer: denseLayer, input: 3, wantOut: 2},
		{name: "dense nil", layer: nilDense, input: 3, wantText: "dense layer is nil"},
		{name: "dense mismatch", layer: denseLayer, input: 4, wantText: "input size mismatch"},
		{name: "activation ok", layer: actLayer, input: 3, wantOut: 3},
		{name: "activation nil", layer: nilAct, input: 3, wantText: "activation layer is nil"},
		{name: "dropout ok", layer: dropoutLayer, input: 3, wantOut: 3},
		{name: "dropout nil", layer: nilDropout, input: 3, wantText: "dropout layer is nil"},
		{name: "bn ok", layer: bnLayer, input: 3, wantOut: 3},
		{name: "bn nil", layer: nilBN, input: 3, wantText: "batch normalization layer is nil"},
		{name: "bn mismatch", layer: bnLayer, input: 4, wantText: "input size mismatch"},
		{name: "conv ok", layer: convLayer, input: 16, wantOut: 18},
		{name: "conv nil", layer: nilConv, input: 16, wantText: "convolution layer is nil"},
		{name: "conv mismatch", layer: convLayer, input: 8, wantText: "input size mismatch"},
		{name: "pool ok", layer: poolLayer, input: 16, wantOut: 4},
		{name: "pool nil", layer: nilPool, input: 16, wantText: "max pooling layer is nil"},
		{name: "pool mismatch", layer: poolLayer, input: 8, wantText: "input size mismatch"},
		{name: "flatten ok", layer: flattenLayer, input: 16, wantOut: 16},
		{name: "flatten nil", layer: nilFlatten, input: 16, wantText: "flatten layer is nil"},
		{name: "flatten mismatch", layer: flattenLayer, input: 8, wantText: "input size mismatch"},
		{name: "rnn ok", layer: rnnLayer, input: 6, wantOut: 8},
		{name: "rnn nil", layer: nilRNN, input: 6, wantText: "simple recurrent layer is nil"},
		{name: "rnn mismatch", layer: rnnLayer, input: 5, wantText: "input size mismatch"},
		{name: "last step ok", layer: lastLayer, input: 6, wantOut: 3},
		{name: "last step nil", layer: nilLast, input: 6, wantText: "last step layer is nil"},
		{name: "last step mismatch", layer: lastLayer, input: 5, wantText: "input size mismatch"},
		{name: "gather ok", layer: gatherLayer, input: 6, wantOut: 3},
		{name: "gather nil", layer: nilGather, input: 6, wantText: "gather last valid layer is nil"},
		{name: "gather mismatch", layer: gatherLayer, input: 5, wantText: "input size mismatch"},
		{name: "unsupported type", layer: unsupportedViewLayer{}, input: 3, wantText: "does not expose dimensions"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			out, err := validateViewFitLayer(0, tt.layer, tt.input)
			if tt.wantText != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantText) {
					t.Fatalf("validateViewFitLayer error = %v, want substring %q", err, tt.wantText)
				}
				return
			}
			if err != nil {
				t.Fatalf("validateViewFitLayer returned error: %v", err)
			}
			if out != tt.wantOut {
				t.Fatalf("outputSize = %d, want %d", out, tt.wantOut)
			}
		})
	}
}

func TestLengthValueValidationHelpers(t *testing.T) {
	var (
		seq      *Sequential
		seqShape layer.SequenceShape
		gather   *layer.GatherLastValid
		validIn  *matrix.Matrix
		err      error
	)

	if seqShape, err = layer.NewSequenceShape(3, 2); err != nil {
		t.Fatalf("NewSequenceShape returned error: %v", err)
	}
	if gather, err = layer.NewGatherLastValid(seqShape); err != nil {
		t.Fatalf("NewGatherLastValid returned error: %v", err)
	}
	if seq, err = NewSequential(&layer.GatherLastValid{}); err != nil {
		t.Fatalf("NewSequential returned error: %v", err)
	}
	if _, _, err = seq.lengthAwareGraph("test"); err == nil || !strings.Contains(err.Error(), "is invalid") {
		t.Fatalf("lengthAwareGraph zero gather error = %v, want invalid", err)
	}

	if seq, err = NewSequential(gather); err != nil {
		t.Fatalf("NewSequential returned error: %v", err)
	}
	if validIn, err = matrix.New(2, 6); err != nil {
		t.Fatalf("matrix.New returned error: %v", err)
	}

	if _, err = seq.prepareLengthValues(nil, 3, []int{1, 2}, gather, "test"); err == nil {
		t.Fatal("prepareLengthValues nil input error = nil")
	}
	if _, err = seq.prepareLengthValues(validIn, 2, []int{1, 2}, gather, "test"); err == nil || !strings.Contains(err.Error(), "steps mismatch") {
		t.Fatalf("prepareLengthValues steps mismatch error = %v", err)
	}
	if _, err = seq.prepareLengthValues(validIn, 3, []int{1}, gather, "test"); err == nil || !strings.Contains(err.Error(), "count mismatch") {
		t.Fatalf("prepareLengthValues count mismatch error = %v", err)
	}
	if _, err = seq.prepareLengthValues(validIn, 3, []int{0, 2}, gather, "test"); err == nil || !strings.Contains(err.Error(), "out of range") {
		t.Fatalf("prepareLengthValues out of range error = %v", err)
	}

	if err = seq.validateLengthViewValues(nil, 3, []int{1, 2}, gather, "test"); err == nil {
		t.Fatal("validateLengthViewValues nil input error = nil")
	}
	if err = seq.validateLengthViewValues(validIn, 2, []int{1, 2}, gather, "test"); err == nil || !strings.Contains(err.Error(), "steps mismatch") {
		t.Fatalf("validateLengthViewValues steps mismatch error = %v", err)
	}
	if err = seq.validateLengthViewValues(validIn, 3, []int{1}, gather, "test"); err == nil || !strings.Contains(err.Error(), "count mismatch") {
		t.Fatalf("validateLengthViewValues count mismatch error = %v", err)
	}
	if err = seq.validateLengthViewValues(validIn, 3, []int{1, 4}, gather, "test"); err == nil || !strings.Contains(err.Error(), "out of range") {
		t.Fatalf("validateLengthViewValues out of range error = %v", err)
	}

	var pair fitMatrixPair
	if _, _, err = pair.get(0, 1, 1); err == nil {
		t.Fatal("fitMatrixPair.get zero rows error = nil")
	}
	if _, _, err = pair.get(1, 0, 1); err == nil {
		t.Fatal("fitMatrixPair.get zero target cols error = nil")
	}
}

type unsupportedViewLayer struct{}

func (unsupportedViewLayer) Forward(input *matrix.Matrix) (*matrix.Matrix, error) {
	return nil, errors.New("unsupported")
}

func (unsupportedViewLayer) Backward(grad *matrix.Matrix) (*matrix.Matrix, error) {
	return nil, errors.New("unsupported")
}
