package layer

import (
	"math/rand"
	"strings"
	"testing"

	"github.com/GopherML/neuralnetwork/matrix"
)

func Test_Dropout_ValidateRejectsInvalidInternalState(t *testing.T) {
	var (
		dropout *Dropout
		input   *matrix.Matrix
		err     error
	)

	if dropout, err = NewDropout(0.5, rand.New(rand.NewSource(1))); err != nil {
		t.Fatalf("NewDropout returned error: %v", err)
	}
	dropout.rate = 1
	if err = dropout.validate(); err == nil || !strings.Contains(err.Error(), "dropout rate") {
		t.Fatalf("validate error = %v, want rate error", err)
	}

	if dropout, err = NewDropout(0.5, rand.New(rand.NewSource(1))); err != nil {
		t.Fatalf("NewDropout returned error: %v", err)
	}
	if input, err = matrix.FromSlice(1, 2, []float32{1, 2}); err != nil {
		t.Fatalf("FromSlice returned error: %v", err)
	}
	if _, err = dropout.Forward(input); err != nil {
		t.Fatalf("Forward returned error: %v", err)
	}

	dropout.maskCache = nil
	if _, err = dropout.Backward(input); err == nil || !strings.Contains(err.Error(), "mask cache is nil") {
		t.Fatalf("Backward error = %v, want mask cache error", err)
	}
}
