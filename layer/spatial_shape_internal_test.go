package layer

import (
	"strings"
	"testing"
)

func Test_SpatialShape_ValidateRejectsMismatchedSize(t *testing.T) {
	var (
		shape SpatialShape
		err   error
	)

	if shape, err = NewSpatialShape(2, 3, 4); err != nil {
		t.Fatalf("NewSpatialShape returned error: %v", err)
	}
	shape.size = 1
	if err = shape.validate(); err == nil || !strings.Contains(err.Error(), "size mismatch") {
		t.Fatalf("SpatialShape.validate error = %v, want size mismatch", err)
	}
}

func Test_SequenceShape_ValidateRejectsMismatchedSize(t *testing.T) {
	var (
		shape SequenceShape
		err   error
	)

	if shape, err = NewSequenceShape(2, 3); err != nil {
		t.Fatalf("NewSequenceShape returned error: %v", err)
	}
	shape.size = 1
	if err = shape.validate(); err == nil || !strings.Contains(err.Error(), "size mismatch") {
		t.Fatalf("SequenceShape.validate error = %v, want size mismatch", err)
	}
}

func Test_CalculateSpatialOutputDimension_ValidatesBounds(t *testing.T) {
	type testcase struct {
		name        string
		inputSize   int
		extentSize  int
		strideSize  int
		paddingSize int
		wantError   string
	}

	tests := []testcase{
		{
			name:        "non-positive input",
			inputSize:   0,
			extentSize:  1,
			strideSize:  1,
			paddingSize: 0,
			wantError:   "input dimension must be positive",
		},
		{
			name:        "non-positive extent",
			inputSize:   2,
			extentSize:  0,
			strideSize:  1,
			paddingSize: 0,
			wantError:   "extent must be positive",
		},
		{
			name:        "non-positive stride",
			inputSize:   2,
			extentSize:  1,
			strideSize:  0,
			paddingSize: 0,
			wantError:   "stride must be positive",
		},
		{
			name:        "negative padding",
			inputSize:   2,
			extentSize:  1,
			strideSize:  1,
			paddingSize: -1,
			wantError:   "padding must be non-negative",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var err error

			_, err = calculateSpatialOutputDimension("test", tt.inputSize, tt.extentSize, tt.strideSize, tt.paddingSize)
			if err == nil {
				t.Fatal("calculateSpatialOutputDimension error = nil, want error")
			}
			if !strings.Contains(err.Error(), tt.wantError) {
				t.Fatalf("error = %q, want substring %q", err, tt.wantError)
			}
		})
	}
}
