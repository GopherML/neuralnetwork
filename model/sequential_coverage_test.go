package model_test

import (
	"bytes"
	"context"
	"errors"
	"math/rand"
	"strings"
	"testing"

	"github.com/GopherML/neuralnetwork/activation"
	"github.com/GopherML/neuralnetwork/data"
	"github.com/GopherML/neuralnetwork/layer"
	"github.com/GopherML/neuralnetwork/loss"
	"github.com/GopherML/neuralnetwork/matrix"
	"github.com/GopherML/neuralnetwork/model"
	"github.com/GopherML/neuralnetwork/optimizer"
)

func Test_Sequential_NilAndOwnerLifecycleGuards(t *testing.T) {
	t.Run("NewSequential rejects nil layer", func(t *testing.T) {
		if _, err := model.NewSequential(nil); err == nil {
			t.Fatal("NewSequential(nil) error = nil, want error")
		}
	})

	t.Run("nil model rejects operations", func(t *testing.T) {
		var (
			nilModel *model.Sequential
			buf      bytes.Buffer
			input    = mustMatrix(t, 1, 2, []float32{1, 2})
			target   = mustMatrix(t, 1, 1, []float32{1})
			sgd, _   = optimizer.NewSGD(0.1)
			ds       = mustFitDataset(t)
			err      error
		)

		if err = nilModel.Save(&buf); err == nil {
			t.Fatal("nil Save error = nil")
		}
		if _, err = nilModel.SaveBinary(&buf); err == nil {
			t.Fatal("nil SaveBinary error = nil")
		}
		if _, err = nilModel.Predict(input); err == nil {
			t.Fatal("nil Predict error = nil")
		}
		if _, err = nilModel.Backward(target); err == nil {
			t.Fatal("nil Backward error = nil")
		}
		if _, err = nilModel.PredictWithLengths(input, nil); err == nil {
			t.Fatal("nil PredictWithLengths error = nil")
		}
		if _, err = nilModel.BackwardWithLengths(target); err == nil {
			t.Fatal("nil BackwardWithLengths error = nil")
		}
		if _, err = nilModel.TrainBatch(input, target, loss.MeanSquaredError{}, sgd); err == nil {
			t.Fatal("nil TrainBatch error = nil")
		}
		if _, err = nilModel.TrainBatchWithLengths(input, target, nil, loss.MeanSquaredError{}, sgd); err == nil {
			t.Fatal("nil TrainBatchWithLengths error = nil")
		}
		if _, err = nilModel.Fit(ds, model.FitConfig{Epochs: 1, BatchSize: 1, Optimizer: sgd, Loss: loss.MeanSquaredError{}}); err == nil {
			t.Fatal("nil Fit error = nil")
		}
		if _, err = nilModel.FitWithBatchSource(context.Background(), validReusingBatchSource(), validBatchSourceFitConfig()); err == nil {
			t.Fatal("nil FitWithBatchSource error = nil")
		}
		if _, err = nilModel.FitWithViews(ds, model.ViewFitConfig{FitConfig: model.FitConfig{Epochs: 1, BatchSize: 1, Optimizer: sgd, Loss: loss.MeanSquaredError{}}}); err == nil {
			t.Fatal("nil FitWithViews error = nil")
		}
	})

	t.Run("SaveBinary propagates writer error", func(t *testing.T) {
		net, err := model.NewSequential(mustDense(t))
		if err != nil {
			t.Fatalf("NewSequential returned error: %v", err)
		}
		if _, err = net.SaveBinary(failingWriter{err: errors.New("write boom")}); err == nil || !strings.Contains(err.Error(), "save sequential binary") {
			t.Fatalf("SaveBinary error = %v, want save sequential binary", err)
		}
	})

	t.Run("ErrSequentialInUse on reentrant operations", func(t *testing.T) {
		var (
			net    *model.Sequential
			hooked *hookForwardLayer
			input  = mustMatrix(t, 1, 2, []float32{1, 2})
			target = mustMatrix(t, 1, 2, []float32{0, 0})
			sgd, _ = optimizer.NewSGD(0.1)
			ds     = mustFitDataset(t)
			seqDS  = mustSequenceFitDataset(t)
			err    error
		)

		hooked = &hookForwardLayer{}
		if net, err = model.NewSequential(hooked); err != nil {
			t.Fatalf("NewSequential returned error: %v", err)
		}

		var reentrantErrors []error
		hooked.onForward = func() {
			_, e := net.Predict(input)
			reentrantErrors = append(reentrantErrors, e)
			_, e = net.PredictWithLengths(input, nil)
			reentrantErrors = append(reentrantErrors, e)
			_, e = net.Backward(input)
			reentrantErrors = append(reentrantErrors, e)
			_, e = net.BackwardWithLengths(input)
			reentrantErrors = append(reentrantErrors, e)
			_, e = net.TrainBatch(input, target, loss.MeanSquaredError{}, sgd)
			reentrantErrors = append(reentrantErrors, e)
			_, e = net.TrainBatchWithLengths(input, target, nil, loss.MeanSquaredError{}, sgd)
			reentrantErrors = append(reentrantErrors, e)
			_, e = net.Fit(ds, model.FitConfig{Epochs: 1, BatchSize: 1, Optimizer: sgd, Loss: loss.MeanSquaredError{}})
			reentrantErrors = append(reentrantErrors, e)
			_, e = net.FitWithBatchSource(context.Background(), validReusingBatchSource(), validBatchSourceFitConfig())
			reentrantErrors = append(reentrantErrors, e)
			_, e = net.FitWithLengths(seqDS, model.SequenceFitConfig{Epochs: 1, BatchSize: 1, Optimizer: sgd, Loss: loss.MeanSquaredError{}})
			reentrantErrors = append(reentrantErrors, e)
			_, e = net.FitWithViews(ds, model.ViewFitConfig{FitConfig: model.FitConfig{Epochs: 1, BatchSize: 1, Optimizer: sgd, Loss: loss.MeanSquaredError{}}})
			reentrantErrors = append(reentrantErrors, e)
			_, e = net.FitWithLengthViews(seqDS, model.SequenceViewFitConfig{SequenceFitConfig: model.SequenceFitConfig{Epochs: 1, BatchSize: 1, Optimizer: sgd, Loss: loss.MeanSquaredError{}}})
			reentrantErrors = append(reentrantErrors, e)
			_, e = net.NewInferenceSession()
			reentrantErrors = append(reentrantErrors, e)
		}
		if _, err = net.Predict(input); err != nil {
			t.Fatalf("Predict returned error: %v", err)
		}
		for i, gotErr := range reentrantErrors {
			if !errors.Is(gotErr, model.ErrSequentialInUse) {
				t.Fatalf("reentrant call %d error = %v, want ErrSequentialInUse", i, gotErr)
			}
		}
	})

	t.Run("ErrInferenceSessionsActive across methods", func(t *testing.T) {
		var (
			net     *model.Sequential
			session *model.InferenceSession
			input   = mustMatrix(t, 1, 2, []float32{1, 2})
			target  = mustMatrix(t, 1, 1, []float32{1})
			sgd, _  = optimizer.NewSGD(0.1)
			ds      = mustFitDataset(t)
			seqDS   = mustSequenceFitDataset(t)
			err     error
		)

		if net, err = model.NewSequential(mustDense(t)); err != nil {
			t.Fatalf("NewSequential returned error: %v", err)
		}
		if session, err = net.NewInferenceSession(); err != nil {
			t.Fatalf("NewInferenceSession returned error: %v", err)
		}
		defer session.Close()

		calls := []error{}
		_, err = net.PredictWithLengths(input, nil)
		calls = append(calls, err)
		_, err = net.Backward(target)
		calls = append(calls, err)
		_, err = net.BackwardWithLengths(target)
		calls = append(calls, err)
		_, err = net.TrainBatchWithLengths(input, target, nil, loss.MeanSquaredError{}, sgd)
		calls = append(calls, err)
		_, err = net.Fit(ds, model.FitConfig{Epochs: 1, BatchSize: 1, Optimizer: sgd, Loss: loss.MeanSquaredError{}})
		calls = append(calls, err)
		_, err = net.FitWithBatchSource(context.Background(), validReusingBatchSource(), validBatchSourceFitConfig())
		calls = append(calls, err)
		_, err = net.FitWithLengths(seqDS, model.SequenceFitConfig{Epochs: 1, BatchSize: 1, Optimizer: sgd, Loss: loss.MeanSquaredError{}})
		calls = append(calls, err)
		_, err = net.FitWithViews(ds, model.ViewFitConfig{FitConfig: model.FitConfig{Epochs: 1, BatchSize: 1, Optimizer: sgd, Loss: loss.MeanSquaredError{}}})
		calls = append(calls, err)
		_, err = net.FitWithLengthViews(seqDS, model.SequenceViewFitConfig{SequenceFitConfig: model.SequenceFitConfig{Epochs: 1, BatchSize: 1, Optimizer: sgd, Loss: loss.MeanSquaredError{}}})
		calls = append(calls, err)

		for i, gotErr := range calls {
			if !errors.Is(gotErr, model.ErrInferenceSessionsActive) {
				t.Fatalf("call %d error = %v, want ErrInferenceSessionsActive", i, gotErr)
			}
		}
	})
}

func Test_Sequential_PredictBackwardAndTrainBatchErrorPaths(t *testing.T) {
	t.Run("Predict and Backward validation", func(t *testing.T) {
		var (
			empty  *model.Sequential
			gather *model.Sequential
			dense  *model.Sequential
			err    error
		)

		if empty, err = model.NewSequential(); err != nil {
			t.Fatalf("NewSequential returned error: %v", err)
		}
		if _, err = empty.Backward(mustMatrix(t, 1, 1, []float32{1})); err == nil {
			t.Fatal("empty Backward error = nil")
		}

		shape, _ := layer.NewSequenceShape(2, 2)
		gLayer, _ := layer.NewGatherLastValid(shape)
		if gather, err = model.NewSequential(gLayer); err != nil {
			t.Fatalf("NewSequential gather returned error: %v", err)
		}
		if _, err = gather.Backward(mustMatrix(t, 1, 2, []float32{1, 2})); err == nil {
			t.Fatal("gather Backward error = nil")
		}
		if _, err = gather.TrainBatch(mustMatrix(t, 1, 4, []float32{1, 2, 3, 4}), mustMatrix(t, 1, 2, []float32{1, 2}), loss.MeanSquaredError{}, &recordingOptimizer{}); err == nil {
			t.Fatal("gather TrainBatch error = nil")
		}

		if dense, err = model.NewSequential(mustDense(t)); err != nil {
			t.Fatalf("NewSequential dense returned error: %v", err)
		}
		if _, err = dense.Predict(&matrix.Matrix{}); err == nil {
			t.Fatal("Predict invalid matrix error = nil")
		}
		if _, err = dense.Backward(nil); err == nil {
			t.Fatal("Backward nil error = nil")
		}
		if _, err = dense.Backward(&matrix.Matrix{}); err == nil {
			t.Fatal("Backward invalid matrix error = nil")
		}
	})

	t.Run("TrainBatch backward and loss gradient errors", func(t *testing.T) {
		net, err := model.NewSequential(&backwardErrorLayer{err: errors.New("backward boom")})
		if err != nil {
			t.Fatalf("NewSequential returned error: %v", err)
		}
		input := mustMatrix(t, 1, 2, []float32{1, 2})
		target := mustMatrix(t, 1, 2, []float32{0, 0})
		if _, err = net.TrainBatch(input, target, loss.MeanSquaredError{}, &recordingOptimizer{}); err == nil || !strings.Contains(err.Error(), "backward failed") {
			t.Fatalf("TrainBatch error = %v, want backward failed", err)
		}

		idNet, err := model.NewSequential(&recordingLayer{})
		if err != nil {
			t.Fatalf("NewSequential returned error: %v", err)
		}
		if _, err = idNet.TrainBatch(input, target, &errorLoss{gradientErr: errors.New("grad boom")}, &recordingOptimizer{}); err == nil || !strings.Contains(err.Error(), "loss gradient failed") {
			t.Fatalf("TrainBatch error = %v, want loss gradient failed", err)
		}
	})
}

func Test_Sequential_LengthAwareErrorPaths(t *testing.T) {
	var (
		shape   layer.SequenceShape
		gather  *layer.GatherLastValid
		lengths *data.SequenceLengths
		err     error
	)

	if shape, err = layer.NewSequenceShape(3, 2); err != nil {
		t.Fatalf("NewSequenceShape returned error: %v", err)
	}
	if gather, err = layer.NewGatherLastValid(shape); err != nil {
		t.Fatalf("NewGatherLastValid returned error: %v", err)
	}
	if lengths, err = data.NewSequenceLengths(3, []int{2, 1}); err != nil {
		t.Fatalf("NewSequenceLengths returned error: %v", err)
	}

	t.Run("PredictWithLengths forward errors", func(t *testing.T) {
		net, _ := model.NewSequential(gather)
		// Wrong column count triggers selector.ForwardWithLengths error
		if _, err = net.PredictWithLengths(mustMatrix(t, 2, 4, make([]float32, 8)), lengths); err == nil || !strings.Contains(err.Error(), "length-aware forward failed") {
			t.Fatalf("PredictWithLengths error = %v, want length-aware forward failed", err)
		}

		// Mismatched downstream Dense triggers layer 1 forward failed
		badDense, _ := layer.NewDense(5, 1, layer.ZeroWeights)
		net2, _ := model.NewSequential(gather, badDense)
		if _, err = net2.PredictWithLengths(mustMatrix(t, 2, 6, make([]float32, 12)), lengths); err == nil || !strings.Contains(err.Error(), "layer 1 forward failed") {
			t.Fatalf("PredictWithLengths error = %v, want layer 1 forward failed", err)
		}

		// Invalid input matrix / nil lengths / invalid lengths / count mismatch / steps mismatch
		if _, err = net.PredictWithLengths(nil, lengths); err == nil {
			t.Fatal("PredictWithLengths nil input error = nil")
		}
		if _, err = net.PredictWithLengths(&matrix.Matrix{}, lengths); err == nil {
			t.Fatal("PredictWithLengths invalid input error = nil")
		}
		if _, err = net.PredictWithLengths(mustMatrix(t, 2, 6, make([]float32, 12)), nil); err == nil {
			t.Fatal("PredictWithLengths nil lengths error = nil")
		}
		if _, err = net.PredictWithLengths(mustMatrix(t, 2, 6, make([]float32, 12)), &data.SequenceLengths{}); err == nil {
			t.Fatal("PredictWithLengths invalid lengths error = nil")
		}
		wrongStepsLengths, _ := data.NewSequenceLengths(2, []int{1, 1})
		if _, err = net.PredictWithLengths(mustMatrix(t, 2, 6, make([]float32, 12)), wrongStepsLengths); err == nil || !strings.Contains(err.Error(), "steps mismatch") {
			t.Fatalf("PredictWithLengths wrong steps error = %v", err)
		}
		wrongRowsLengths, _ := data.NewSequenceLengths(3, []int{1})
		if _, err = net.PredictWithLengths(mustMatrix(t, 2, 6, make([]float32, 12)), wrongRowsLengths); err == nil || !strings.Contains(err.Error(), "count mismatch") {
			t.Fatalf("PredictWithLengths wrong count error = %v", err)
		}
	})

	t.Run("BackwardWithLengths errors", func(t *testing.T) {
		net, _ := model.NewSequential(gather)
		input := mustMatrix(t, 2, 6, make([]float32, 12))
		grad := mustMatrix(t, 2, 2, make([]float32, 4))

		if _, err = net.BackwardWithLengths(grad); err == nil || !strings.Contains(err.Error(), "before matching PredictWithLengths") {
			t.Fatalf("BackwardWithLengths without forward error = %v", err)
		}
		if _, err = net.PredictWithLengths(input, lengths); err != nil {
			t.Fatalf("PredictWithLengths returned error: %v", err)
		}
		if _, err = net.BackwardWithLengths(nil); err == nil {
			t.Fatal("BackwardWithLengths nil grad error = nil")
		}
		if _, err = net.PredictWithLengths(input, lengths); err != nil {
			t.Fatalf("PredictWithLengths returned error: %v", err)
		}
		if _, err = net.BackwardWithLengths(&matrix.Matrix{}); err == nil {
			t.Fatal("BackwardWithLengths invalid grad error = nil")
		}
		if _, err = net.PredictWithLengths(input, lengths); err != nil {
			t.Fatalf("PredictWithLengths returned error: %v", err)
		}
		if _, err = net.BackwardWithLengths(mustMatrix(t, 1, 2, []float32{1, 2})); err == nil || !strings.Contains(err.Error(), "shape mismatch") {
			t.Fatalf("BackwardWithLengths mismatch error = %v", err)
		}

		// Layer 0 backward error after gather
		errNet, _ := model.NewSequential(&backwardErrorLayer{err: errors.New("bwd boom")}, gather)
		if _, err = errNet.PredictWithLengths(input, lengths); err != nil {
			t.Fatalf("PredictWithLengths returned error: %v", err)
		}
		if _, err = errNet.BackwardWithLengths(grad); err == nil || !strings.Contains(err.Error(), "layer 0 backward failed") {
			t.Fatalf("BackwardWithLengths layer 0 error = %v", err)
		}
	})

	t.Run("TrainBatchWithLengths errors", func(t *testing.T) {
		net, _ := model.NewSequential(gather)
		input := mustMatrix(t, 2, 6, make([]float32, 12))
		targets := mustMatrix(t, 2, 2, make([]float32, 4))

		if _, err = net.TrainBatchWithLengths(input, targets, lengths, nil, &recordingOptimizer{}); err == nil {
			t.Fatal("nil loss error = nil")
		}
		if _, err = net.TrainBatchWithLengths(input, targets, lengths, loss.MeanSquaredError{}, nil); err == nil {
			t.Fatal("nil optimizer error = nil")
		}
		if _, err = net.TrainBatchWithLengths(input, nil, lengths, loss.MeanSquaredError{}, &recordingOptimizer{}); err == nil {
			t.Fatal("nil targets error = nil")
		}
		if _, err = net.TrainBatchWithLengths(input, &matrix.Matrix{}, lengths, loss.MeanSquaredError{}, &recordingOptimizer{}); err == nil {
			t.Fatal("invalid targets error = nil")
		}
		if _, err = net.TrainBatchWithLengths(input, mustMatrix(t, 1, 2, []float32{1, 2}), lengths, loss.MeanSquaredError{}, &recordingOptimizer{}); err == nil {
			t.Fatal("row mismatch targets error = nil")
		}
		if _, err = net.TrainBatchWithLengths(input, targets, lengths, &errorLoss{gradientErr: errors.New("grad boom")}, &recordingOptimizer{}); err == nil || !strings.Contains(err.Error(), "length-aware loss gradient failed") {
			t.Fatalf("loss gradient error = %v", err)
		}
		if _, err = net.TrainBatchWithLengths(input, targets, lengths, loss.MeanSquaredError{}, &recordingOptimizer{updateErr: errors.New("opt boom")}); err == nil || !strings.Contains(err.Error(), "length-aware optimizer update failed") {
			t.Fatalf("optimizer update error = %v", err)
		}

		errNet, _ := model.NewSequential(&backwardErrorLayer{err: errors.New("bwd boom")}, gather)
		if _, err = errNet.TrainBatchWithLengths(input, targets, lengths, loss.MeanSquaredError{}, &recordingOptimizer{}); err == nil || !strings.Contains(err.Error(), "length-aware backward failed") {
			t.Fatalf("backward failed error = %v", err)
		}
	})
}

func Test_Sequential_FitAndFitWithLengthsErrorPaths(t *testing.T) {
	t.Run("Fit dataset, validation, accuracy, and training errors", func(t *testing.T) {
		net, _ := model.NewSequential(mustDense(t))
		ds := mustFitDataset(t)
		sgd, _ := optimizer.NewSGD(0.1)

		if _, err := net.Fit(&data.Dataset{}, model.FitConfig{Epochs: 1, BatchSize: 1, Optimizer: sgd, Loss: loss.MeanSquaredError{}}); err == nil {
			t.Fatal("invalid training dataset error = nil")
		}
		if _, err := net.Fit(ds, model.FitConfig{Epochs: 1, BatchSize: 1, Optimizer: sgd, Loss: loss.MeanSquaredError{}, ValidationData: &data.Dataset{}}); err == nil {
			t.Fatal("invalid validation dataset error = nil")
		}

		// Training batch failure (wrong input width)
		badTrainDS, _ := data.NewDataset(mustMatrix(t, 2, 3, make([]float32, 6)), mustMatrix(t, 2, 1, make([]float32, 2)))
		if _, err := net.Fit(badTrainDS, model.FitConfig{Epochs: 1, BatchSize: 1, Optimizer: sgd, Loss: loss.MeanSquaredError{}}); err == nil || !strings.Contains(err.Error(), "train batch failed") {
			t.Fatalf("Fit bad train ds error = %v", err)
		}

		// Validation evaluation failure (wrong validation input width)
		badValDS, _ := data.NewDataset(mustMatrix(t, 2, 3, make([]float32, 6)), mustMatrix(t, 2, 1, make([]float32, 2)))
		if _, err := net.Fit(ds, model.FitConfig{Epochs: 1, BatchSize: 2, Optimizer: sgd, Loss: loss.MeanSquaredError{}, ValidationData: badValDS}); err == nil || !strings.Contains(err.Error(), "validation evaluation failed") {
			t.Fatalf("Fit bad val ds error = %v", err)
		}

		// Accuracy error
		if _, err := net.Fit(ds, model.FitConfig{
			Epochs:    1,
			BatchSize: 2,
			Optimizer: sgd,
			Loss:      loss.MeanSquaredError{},
			Accuracy:  func(*matrix.Matrix, *matrix.Matrix) (float32, error) { return 0, errors.New("acc boom") },
		}); err == nil || !strings.Contains(err.Error(), "acc boom") {
			t.Fatalf("Fit accuracy error = %v", err)
		}

		// Fit on GatherLastValid model rejected
		shape, _ := layer.NewSequenceShape(3, 2)
		gather, _ := layer.NewGatherLastValid(shape)
		gatherNet, _ := model.NewSequential(gather)
		if _, err := gatherNet.Fit(ds, model.FitConfig{Epochs: 1, BatchSize: 1, Optimizer: sgd, Loss: loss.MeanSquaredError{}}); err == nil {
			t.Fatal("Fit on gather model error = nil")
		}
	})

	t.Run("FitWithLengths errors, schedule, callback, and early stopping", func(t *testing.T) {
		shape, _ := layer.NewSequenceShape(3, 2)
		gather, _ := layer.NewGatherLastValid(shape)
		dense, _ := layer.NewDense(2, 1, layer.ZeroWeights)
		net, _ := model.NewSequential(gather, dense)
		seqDS := mustSequenceFitDataset(t)
		sgd, _ := optimizer.NewSGD(0.1)

		plainNet, _ := model.NewSequential(mustDense(t))
		if _, err := plainNet.FitWithLengths(seqDS, model.SequenceFitConfig{Epochs: 1, BatchSize: 1, Optimizer: sgd, Loss: loss.MeanSquaredError{}}); err == nil {
			t.Fatal("FitWithLengths on plain model error = nil")
		}

		if _, err := net.FitWithLengths(nil, model.SequenceFitConfig{Epochs: 1, BatchSize: 1, Optimizer: sgd, Loss: loss.MeanSquaredError{}}); err == nil {
			t.Fatal("nil seq dataset error = nil")
		}
		if _, err := net.FitWithLengths(&data.SequenceDataset{}, model.SequenceFitConfig{Epochs: 1, BatchSize: 1, Optimizer: sgd, Loss: loss.MeanSquaredError{}}); err == nil {
			t.Fatal("invalid seq dataset error = nil")
		}
		wrongStepsSeqDS, _ := data.NewSequenceDataset(mustMatrix(t, 2, 4, make([]float32, 8)), mustMatrix(t, 2, 1, make([]float32, 2)), mustLengths(t, 2, []int{1, 2}))
		if _, err := net.FitWithLengths(wrongStepsSeqDS, model.SequenceFitConfig{Epochs: 1, BatchSize: 1, Optimizer: sgd, Loss: loss.MeanSquaredError{}}); err == nil || !strings.Contains(err.Error(), "steps mismatch") {
			t.Fatalf("wrong steps seq dataset error = %v", err)
		}
		if _, err := net.FitWithLengths(seqDS, model.SequenceFitConfig{Epochs: 0, BatchSize: 1, Optimizer: sgd, Loss: loss.MeanSquaredError{}}); err == nil {
			t.Fatal("invalid config error = nil")
		}
		if _, err := net.FitWithLengths(seqDS, model.SequenceFitConfig{Epochs: 1, BatchSize: 1, Optimizer: sgd, Loss: loss.MeanSquaredError{}, ValidationData: wrongStepsSeqDS}); err == nil {
			t.Fatal("invalid validation seq dataset error = nil")
		}
		if _, err := net.FitWithLengths(seqDS, model.SequenceFitConfig{Epochs: 1, BatchSize: 1, Optimizer: sgd, Loss: loss.MeanSquaredError{}, LearningRateSchedule: &recordingSchedule{err: errors.New("sched boom")}}); err == nil || !strings.Contains(err.Error(), "learning rate schedule failed") {
			t.Fatalf("schedule error = %v", err)
		}
		if _, err := net.FitWithLengths(seqDS, model.SequenceFitConfig{Epochs: 1, BatchSize: 1, Optimizer: &recordingOptimizer{setLearningRateErr: errors.New("lr boom")}, Loss: loss.MeanSquaredError{}, LearningRateSchedule: &recordingSchedule{rates: []float32{0.1}}}); err == nil || !strings.Contains(err.Error(), "learning rate update failed") {
			t.Fatalf("set lr error = %v", err)
		}

		// Training batch failure (wrong target width)
		badTargetSeqDS, _ := data.NewSequenceDataset(mustMatrix(t, 2, 6, make([]float32, 12)), mustMatrix(t, 2, 3, make([]float32, 6)), mustLengths(t, 3, []int{1, 2}))
		if _, err := net.FitWithLengths(badTargetSeqDS, model.SequenceFitConfig{Epochs: 1, BatchSize: 1, Optimizer: sgd, Loss: loss.MeanSquaredError{}}); err == nil || !strings.Contains(err.Error(), "training failed") {
			t.Fatalf("bad target seq training error = %v", err)
		}

		// Validation evaluation failure
		if _, err := net.FitWithLengths(seqDS, model.SequenceFitConfig{Epochs: 1, BatchSize: 2, Optimizer: sgd, Loss: loss.MeanSquaredError{}, ValidationData: badTargetSeqDS}); err == nil || !strings.Contains(err.Error(), "validation evaluation failed") {
			t.Fatalf("bad validation seq error = %v", err)
		}

		// Accuracy error
		if _, err := net.FitWithLengths(seqDS, model.SequenceFitConfig{
			Epochs:    1,
			BatchSize: 2,
			Optimizer: sgd,
			Loss:      loss.MeanSquaredError{},
			Accuracy:  func(*matrix.Matrix, *matrix.Matrix) (float32, error) { return 0, errors.New("seq acc boom") },
		}); err == nil || !strings.Contains(err.Error(), "seq acc boom") {
			t.Fatalf("seq accuracy error = %v", err)
		}

		// Callback error
		if _, err := net.FitWithLengths(seqDS, model.SequenceFitConfig{
			Epochs:    2,
			BatchSize: 2,
			Optimizer: sgd,
			Loss:      loss.MeanSquaredError{},
			Callback:  func(model.EpochMetrics) error { return errors.New("cb boom") },
		}); err == nil || !strings.Contains(err.Error(), "callback failed") {
			t.Fatalf("seq callback error = %v", err)
		}

		// Early stopping
		es, _ := model.NewEarlyStopping(1, 0)
		hist, err := net.FitWithLengths(seqDS, model.SequenceFitConfig{
			Epochs:        5,
			BatchSize:     2,
			Optimizer:     &recordingOptimizer{},
			EarlyStopping: es,
			Loss:          loss.MeanSquaredError{},
		})
		if err != nil {
			t.Fatalf("FitWithLengths early stopping returned error: %v", err)
		}
		requireEpochCount(t, hist, 2)
	})
}

func Test_Sequential_FitWithViewsAndLengthViewsErrorPaths(t *testing.T) {
	t.Run("FitWithViews errors, schedule, callback, and early stopping", func(t *testing.T) {
		net, _ := model.NewSequential(mustDense(t))
		ds := mustFitDataset(t)
		sgd, _ := optimizer.NewSGD(0.1)

		shape, _ := layer.NewSequenceShape(3, 2)
		gLayer, _ := layer.NewGatherLastValid(shape)
		gatherNet, _ := model.NewSequential(gLayer)

		if _, err := gatherNet.FitWithViews(ds, model.ViewFitConfig{FitConfig: model.FitConfig{Epochs: 1, BatchSize: 1, Optimizer: sgd, Loss: loss.MeanSquaredError{}}, Policy: data.ViewOnly}); err == nil {
			t.Fatal("gather FitWithViews error = nil")
		}
		if _, err := net.FitWithViews(&data.Dataset{}, model.ViewFitConfig{FitConfig: model.FitConfig{Epochs: 1, BatchSize: 1, Optimizer: sgd, Loss: loss.MeanSquaredError{}}, Policy: data.ViewOnly}); err == nil {
			t.Fatal("invalid train FitWithViews error = nil")
		}
		if _, err := net.FitWithViews(ds, model.ViewFitConfig{FitConfig: model.FitConfig{Epochs: 1, BatchSize: 1, Optimizer: sgd, Loss: loss.MeanSquaredError{}, ValidationData: &data.Dataset{}}, Policy: data.ViewOnly}); err == nil {
			t.Fatal("invalid val FitWithViews error = nil")
		}
		if _, err := net.FitWithViews(ds, model.ViewFitConfig{FitConfig: model.FitConfig{Epochs: 0, BatchSize: 1, Optimizer: sgd, Loss: loss.MeanSquaredError{}}, Policy: data.ViewOnly}); err == nil {
			t.Fatal("invalid config FitWithViews error = nil")
		}
		if _, err := net.FitWithViews(ds, model.ViewFitConfig{FitConfig: model.FitConfig{Epochs: 1, BatchSize: 1, Optimizer: sgd, Loss: loss.MeanSquaredError{}}, Policy: data.ViewPolicy(99)}); err == nil {
			t.Fatal("invalid policy FitWithViews error = nil")
		}
		if _, err := net.FitWithViews(ds, model.ViewFitConfig{FitConfig: model.FitConfig{Epochs: 1, BatchSize: 1, Shuffle: true, Random: rand.New(rand.NewSource(1)), Optimizer: sgd, Loss: loss.MeanSquaredError{}}, Policy: data.ViewOnly}); err == nil {
			t.Fatal("shuffle ViewOnly FitWithViews error = nil")
		}

		// Validation dataset dimension mismatches
		badValIn, _ := data.NewDataset(mustMatrix(t, 2, 3, make([]float32, 6)), mustMatrix(t, 2, 1, make([]float32, 2)))
		if _, err := net.FitWithViews(ds, model.ViewFitConfig{FitConfig: model.FitConfig{Epochs: 1, BatchSize: 2, Optimizer: sgd, Loss: loss.MeanSquaredError{}, ValidationData: badValIn}, Policy: data.ViewOnly}); err == nil || !strings.Contains(err.Error(), "input size mismatch") {
			t.Fatalf("val input mismatch error = %v", err)
		}
		badValTarget, _ := data.NewDataset(mustMatrix(t, 2, 2, make([]float32, 4)), mustMatrix(t, 2, 3, make([]float32, 6)))
		if _, err := net.FitWithViews(ds, model.ViewFitConfig{FitConfig: model.FitConfig{Epochs: 1, BatchSize: 2, Optimizer: sgd, Loss: loss.MeanSquaredError{}, ValidationData: badValTarget}, Policy: data.ViewOnly}); err == nil || !strings.Contains(err.Error(), "target size mismatch") {
			t.Fatalf("val target mismatch error = %v", err)
		}

		// Schedule error
		if _, err := net.FitWithViews(ds, model.ViewFitConfig{FitConfig: model.FitConfig{Epochs: 1, BatchSize: 2, Optimizer: sgd, Loss: loss.MeanSquaredError{}, LearningRateSchedule: &recordingSchedule{err: errors.New("sched boom")}}, Policy: data.ViewOnly}); err == nil || !strings.Contains(err.Error(), "view fit:") {
			t.Fatalf("schedule error = %v", err)
		}

		// Unshuffled ViewBatches training error (optimizer fails)
		if _, err := net.FitWithViews(ds, model.ViewFitConfig{FitConfig: model.FitConfig{Epochs: 1, BatchSize: 2, Optimizer: &recordingOptimizer{updateErr: errors.New("opt boom")}, Loss: loss.MeanSquaredError{}}, Policy: data.ViewOnly}); err == nil || !strings.Contains(err.Error(), "training failed") {
			t.Fatalf("unshuffled training error = %v", err)
		}

		// Shuffled ViewOrCopy training error
		if _, err := net.FitWithViews(ds, model.ViewFitConfig{FitConfig: model.FitConfig{Epochs: 1, BatchSize: 2, Shuffle: true, Random: rand.New(rand.NewSource(1)), Optimizer: &recordingOptimizer{updateErr: errors.New("opt boom")}, Loss: loss.MeanSquaredError{}}, Policy: data.ViewOrCopy}); err == nil || !strings.Contains(err.Error(), "view fit:") {
			t.Fatalf("shuffled training error = %v", err)
		}

		// Evaluation failures (loss value error, accuracy error, forward eval error)
		if _, err := net.FitWithViews(ds, model.ViewFitConfig{FitConfig: model.FitConfig{Epochs: 1, BatchSize: 2, Optimizer: &recordingOptimizer{}, Loss: &failOnCallLoss{failAt: 3, err: errors.New("eval val boom")}}, Policy: data.ViewOnly}); err == nil || !strings.Contains(err.Error(), "training evaluation failed") {
			t.Fatalf("eval loss error = %v", err)
		}
		if _, err := net.FitWithViews(ds, model.ViewFitConfig{FitConfig: model.FitConfig{Epochs: 1, BatchSize: 2, Optimizer: &recordingOptimizer{}, Loss: &failOnCallLoss{failAt: 4, err: errors.New("eval val boom")}, ValidationData: ds}, Policy: data.ViewOnly}); err == nil || !strings.Contains(err.Error(), "validation evaluation failed") {
			t.Fatalf("val eval loss error = %v", err)
		}
		if _, err := net.FitWithViews(ds, model.ViewFitConfig{FitConfig: model.FitConfig{Epochs: 1, BatchSize: 2, Optimizer: &recordingOptimizer{}, Loss: loss.MeanSquaredError{}, Accuracy: func(*matrix.Matrix, *matrix.Matrix) (float32, error) { return 0, errors.New("acc boom") }}, Policy: data.ViewOnly}); err == nil || !strings.Contains(err.Error(), "acc boom") {
			t.Fatalf("eval acc error = %v", err)
		}
		failAct, _ := layer.NewActivation(&failOnCallActivation{failForwardAt: 3, err: errors.New("eval fwd boom")})
		failActNet, _ := model.NewSequential(mustDense(t), failAct)
		if _, err := failActNet.FitWithViews(ds, model.ViewFitConfig{FitConfig: model.FitConfig{Epochs: 1, BatchSize: 2, Optimizer: &recordingOptimizer{}, Loss: loss.MeanSquaredError{}}, Policy: data.ViewOnly}); err == nil || !strings.Contains(err.Error(), "eval fwd boom") {
			t.Fatalf("eval forward error = %v", err)
		}

		// Callback error & early stopping
		if _, err := net.FitWithViews(ds, model.ViewFitConfig{FitConfig: model.FitConfig{Epochs: 1, BatchSize: 2, Optimizer: sgd, Loss: loss.MeanSquaredError{}, Callback: func(model.EpochMetrics) error { return errors.New("cb boom") }}, Policy: data.ViewOnly}); err == nil || !strings.Contains(err.Error(), "callback failed") {
			t.Fatalf("callback error = %v", err)
		}
		es, _ := model.NewEarlyStopping(1, 0)
		hist, err := net.FitWithViews(ds, model.ViewFitConfig{FitConfig: model.FitConfig{Epochs: 5, BatchSize: 2, Optimizer: &recordingOptimizer{}, EarlyStopping: es, Loss: loss.MeanSquaredError{}}, Policy: data.ViewOnly})
		if err != nil {
			t.Fatalf("FitWithViews early stopping returned error: %v", err)
		}
		requireEpochCount(t, hist, 2)
	})

	t.Run("FitWithLengthViews errors, schedule, callback, and early stopping", func(t *testing.T) {
		shape, _ := layer.NewSequenceShape(3, 2)
		gather, _ := layer.NewGatherLastValid(shape)
		dense, _ := layer.NewDense(2, 1, layer.ZeroWeights)
		net, _ := model.NewSequential(gather, dense)
		seqDS := mustSequenceFitDataset(t)
		sgd, _ := optimizer.NewSGD(0.1)

		plainNet, _ := model.NewSequential(mustDense(t))
		if _, err := plainNet.FitWithLengthViews(seqDS, model.SequenceViewFitConfig{SequenceFitConfig: model.SequenceFitConfig{Epochs: 1, BatchSize: 1, Optimizer: sgd, Loss: loss.MeanSquaredError{}}, Policy: data.ViewOnly}); err == nil {
			t.Fatal("non-gather FitWithLengthViews error = nil")
		}
		if _, err := net.FitWithLengthViews(&data.SequenceDataset{}, model.SequenceViewFitConfig{SequenceFitConfig: model.SequenceFitConfig{Epochs: 1, BatchSize: 1, Optimizer: sgd, Loss: loss.MeanSquaredError{}}, Policy: data.ViewOnly}); err == nil {
			t.Fatal("invalid train FitWithLengthViews error = nil")
		}
		if _, err := net.FitWithLengthViews(seqDS, model.SequenceViewFitConfig{SequenceFitConfig: model.SequenceFitConfig{Epochs: 1, BatchSize: 1, Optimizer: sgd, Loss: loss.MeanSquaredError{}, ValidationData: &data.SequenceDataset{}}, Policy: data.ViewOnly}); err == nil {
			t.Fatal("invalid val FitWithLengthViews error = nil")
		}
		if _, err := net.FitWithLengthViews(seqDS, model.SequenceViewFitConfig{SequenceFitConfig: model.SequenceFitConfig{Epochs: 0, BatchSize: 1, Optimizer: sgd, Loss: loss.MeanSquaredError{}}, Policy: data.ViewOnly}); err == nil {
			t.Fatal("invalid config FitWithLengthViews error = nil")
		}
		if _, err := net.FitWithLengthViews(seqDS, model.SequenceViewFitConfig{SequenceFitConfig: model.SequenceFitConfig{Epochs: 1, BatchSize: 1, Optimizer: sgd, Loss: loss.MeanSquaredError{}}, Policy: data.ViewPolicy(99)}); err == nil {
			t.Fatal("invalid policy FitWithLengthViews error = nil")
		}
		if _, err := net.FitWithLengthViews(seqDS, model.SequenceViewFitConfig{SequenceFitConfig: model.SequenceFitConfig{Epochs: 1, BatchSize: 1, Shuffle: true, Random: rand.New(rand.NewSource(1)), Optimizer: sgd, Loss: loss.MeanSquaredError{}}, Policy: data.ViewOnly}); err == nil {
			t.Fatal("shuffle ViewOnly FitWithLengthViews error = nil")
		}

		// Model output size mismatch
		wrongOutDense, _ := layer.NewDense(2, 4, layer.ZeroWeights)
		wrongOutNet, _ := model.NewSequential(gather, wrongOutDense)
		if _, err := wrongOutNet.FitWithLengthViews(seqDS, model.SequenceViewFitConfig{SequenceFitConfig: model.SequenceFitConfig{Epochs: 1, BatchSize: 1, Optimizer: sgd, Loss: loss.MeanSquaredError{}}, Policy: data.ViewOnly}); err == nil || !strings.Contains(err.Error(), "output size mismatch") {
			t.Fatalf("model output mismatch error = %v", err)
		}

		// Validation sequence dataset dimension mismatch (target size mismatch & step mismatch)
		badValTarget, _ := data.NewSequenceDataset(mustMatrix(t, 2, 6, make([]float32, 12)), mustMatrix(t, 2, 3, make([]float32, 6)), mustLengths(t, 3, []int{1, 2}))
		if _, err := net.FitWithLengthViews(seqDS, model.SequenceViewFitConfig{SequenceFitConfig: model.SequenceFitConfig{Epochs: 1, BatchSize: 2, Optimizer: sgd, Loss: loss.MeanSquaredError{}, ValidationData: badValTarget}, Policy: data.ViewOnly}); err == nil || !strings.Contains(err.Error(), "target size mismatch") {
			t.Fatalf("val target mismatch error = %v", err)
		}

		// Schedule error
		if _, err := net.FitWithLengthViews(seqDS, model.SequenceViewFitConfig{SequenceFitConfig: model.SequenceFitConfig{Epochs: 1, BatchSize: 2, Optimizer: sgd, Loss: loss.MeanSquaredError{}, LearningRateSchedule: &recordingSchedule{err: errors.New("sched boom")}}, Policy: data.ViewOnly}); err == nil || !strings.Contains(err.Error(), "length-view fit:") {
			t.Fatalf("schedule error = %v", err)
		}

		// Unshuffled training failure & shuffled training failure
		if _, err := net.FitWithLengthViews(seqDS, model.SequenceViewFitConfig{SequenceFitConfig: model.SequenceFitConfig{Epochs: 1, BatchSize: 2, Optimizer: &recordingOptimizer{updateErr: errors.New("opt boom")}, Loss: loss.MeanSquaredError{}}, Policy: data.ViewOnly}); err == nil || !strings.Contains(err.Error(), "training failed") {
			t.Fatalf("unshuffled training error = %v", err)
		}
		if _, err := net.FitWithLengthViews(seqDS, model.SequenceViewFitConfig{SequenceFitConfig: model.SequenceFitConfig{Epochs: 1, BatchSize: 2, Shuffle: true, Random: rand.New(rand.NewSource(1)), Optimizer: &recordingOptimizer{updateErr: errors.New("opt boom")}, Loss: loss.MeanSquaredError{}}, Policy: data.ViewOrCopy}); err == nil || !strings.Contains(err.Error(), "length-view fit:") {
			t.Fatalf("shuffled training error = %v", err)
		}

		// Evaluation failures (loss value error, accuracy error)
		if _, err := net.FitWithLengthViews(seqDS, model.SequenceViewFitConfig{SequenceFitConfig: model.SequenceFitConfig{Epochs: 1, BatchSize: 2, Optimizer: &recordingOptimizer{}, Loss: &failOnCallLoss{failAt: 2, err: errors.New("eval val boom")}}, Policy: data.ViewOnly}); err == nil || !strings.Contains(err.Error(), "training evaluation failed") {
			t.Fatalf("eval loss error = %v", err)
		}
		if _, err := net.FitWithLengthViews(seqDS, model.SequenceViewFitConfig{SequenceFitConfig: model.SequenceFitConfig{Epochs: 1, BatchSize: 2, Optimizer: &recordingOptimizer{}, Loss: &failOnCallLoss{failAt: 3, err: errors.New("eval val boom")}, ValidationData: seqDS}, Policy: data.ViewOnly}); err == nil || !strings.Contains(err.Error(), "validation evaluation failed") {
			t.Fatalf("val eval loss error = %v", err)
		}
		if _, err := net.FitWithLengthViews(seqDS, model.SequenceViewFitConfig{SequenceFitConfig: model.SequenceFitConfig{Epochs: 1, BatchSize: 2, Optimizer: &recordingOptimizer{}, Loss: loss.MeanSquaredError{}, Accuracy: func(*matrix.Matrix, *matrix.Matrix) (float32, error) { return 0, errors.New("acc boom") }}, Policy: data.ViewOnly}); err == nil || !strings.Contains(err.Error(), "acc boom") {
			t.Fatalf("eval acc error = %v", err)
		}
		failAct, _ := layer.NewActivation(&failOnCallActivation{failForwardAt: 2, err: errors.New("seq eval fwd boom")})
		failActSeqNet, _ := model.NewSequential(gather, dense, failAct)
		if _, err := failActSeqNet.FitWithLengthViews(seqDS, model.SequenceViewFitConfig{SequenceFitConfig: model.SequenceFitConfig{Epochs: 1, BatchSize: 2, Optimizer: &recordingOptimizer{}, Loss: loss.MeanSquaredError{}}, Policy: data.ViewOnly}); err == nil || !strings.Contains(err.Error(), "seq eval fwd boom") {
			t.Fatalf("seq eval forward error = %v", err)
		}

		// Callback error & early stopping
		if _, err := net.FitWithLengthViews(seqDS, model.SequenceViewFitConfig{SequenceFitConfig: model.SequenceFitConfig{Epochs: 1, BatchSize: 2, Optimizer: sgd, Loss: loss.MeanSquaredError{}, Callback: func(model.EpochMetrics) error { return errors.New("cb boom") }}, Policy: data.ViewOnly}); err == nil || !strings.Contains(err.Error(), "callback failed") {
			t.Fatalf("callback error = %v", err)
		}
		es, _ := model.NewEarlyStopping(1, 0)
		hist, err := net.FitWithLengthViews(seqDS, model.SequenceViewFitConfig{SequenceFitConfig: model.SequenceFitConfig{Epochs: 5, BatchSize: 2, Optimizer: &recordingOptimizer{}, EarlyStopping: es, Loss: loss.MeanSquaredError{}}, Policy: data.ViewOnly})
		if err != nil {
			t.Fatalf("FitWithLengthViews early stopping returned error: %v", err)
		}
		requireEpochCount(t, hist, 2)
	})
}

func mustSequenceFitDataset(t *testing.T) *data.SequenceDataset {
	t.Helper()
	ds, err := data.NewSequenceDataset(
		mustMatrix(t, 2, 6, []float32{
			1, 2, 3, 4, 5, 6,
			-1, -2, -3, -4, -5, -6,
		}),
		mustMatrix(t, 2, 1, []float32{1, -1}),
		mustLengths(t, 3, []int{2, 1}),
	)
	if err != nil {
		t.Fatalf("NewSequenceDataset returned error: %v", err)
	}
	return ds
}

func mustLengths(t *testing.T, steps int, values []int) *data.SequenceLengths {
	t.Helper()
	lengths, err := data.NewSequenceLengths(steps, values)
	if err != nil {
		t.Fatalf("NewSequenceLengths returned error: %v", err)
	}
	return lengths
}

type failOnCallLoss struct {
	calls  int
	failAt int
	err    error
}

func (f *failOnCallLoss) Value(predictions, targets *matrix.Matrix) (float32, error) {
	var mse loss.MeanSquaredError
	f.calls++
	if f.calls == f.failAt {
		return 0, f.err
	}
	return mse.Value(predictions, targets)
}

func (f *failOnCallLoss) Gradient(predictions, targets *matrix.Matrix) (*matrix.Matrix, error) {
	var mse loss.MeanSquaredError
	return mse.Gradient(predictions, targets)
}

type failOnCallActivation struct {
	forwardCalls  int
	failForwardAt int
	err           error
}

func (f *failOnCallActivation) Forward(input *matrix.Matrix) (*matrix.Matrix, error) {
	f.forwardCalls++
	if f.forwardCalls == f.failForwardAt {
		return nil, f.err
	}
	return input.Clone()
}

func (f *failOnCallActivation) Backward(input, outputGradient *matrix.Matrix) (*matrix.Matrix, error) {
	return outputGradient.Clone()
}

type failingWriter struct {
	err error
}

func (w failingWriter) Write([]byte) (int, error) {
	return 0, w.err
}

type hookForwardLayer struct {
	onForward func()
}

func (h *hookForwardLayer) Forward(input *matrix.Matrix) (*matrix.Matrix, error) {
	if h.onForward != nil {
		fn := h.onForward
		h.onForward = nil
		fn()
	}
	return input.Clone()
}

func (h *hookForwardLayer) Backward(grad *matrix.Matrix) (*matrix.Matrix, error) {
	return grad.Clone()
}

type backwardErrorLayer struct {
	err error
}

func (b *backwardErrorLayer) Forward(input *matrix.Matrix) (*matrix.Matrix, error) {
	return input.Clone()
}

func (b *backwardErrorLayer) Backward(*matrix.Matrix) (*matrix.Matrix, error) {
	return nil, b.err
}

var _ = activation.Linear{}
