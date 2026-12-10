package layer

import (
	"strings"
	"testing"
)

func Test_AdaptiveAveragePool2DConfig_ValidateRejectsMismatchedOutputShape(t *testing.T) {
	var (
		inputShape  SpatialShape
		outputShape SpatialShape
		config      AdaptiveAveragePool2DConfig
		err         error
	)

	if inputShape, err = NewSpatialShape(1, 2, 2); err != nil {
		t.Fatalf("NewSpatialShape returned error: %v", err)
	}
	if config, err = NewAdaptiveAveragePool2DConfig(inputShape, 2, 2); err != nil {
		t.Fatalf("NewAdaptiveAveragePool2DConfig returned error: %v", err)
	}
	if outputShape, err = NewSpatialShape(2, 2, 2); err != nil {
		t.Fatalf("NewSpatialShape output returned error: %v", err)
	}

	config.outputShape = outputShape
	if err = config.validate(); err == nil || !strings.Contains(err.Error(), "output shape mismatch") {
		t.Fatalf("config.validate error = %v, want output shape mismatch", err)
	}
}
