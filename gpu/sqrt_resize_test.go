package gpu

import (
	"errors"
	"testing"
)

func TestScopeSqrtAndResizeNearest2DValidation(t *testing.T) {
	var (
		backend fakeBackend
		dev     = newDevice(&backend, ^uint64(0))
		in4D    = requireTensor(t, dev, 2, 3, 4, 4)
		out4D   = requireTensor(t, dev, 2, 3, 8, 8)
		outBadC = requireTensor(t, dev, 2, 4, 8, 8)
		in2D    = requireTensor(t, dev, 4, 4)
		out2D   = requireTensor(t, dev, 4, 4)
		inFP16  = requireTensorWithDType(t, dev, Float16, 2, 3, 4, 4)
		outFP16 = requireTensorWithDType(t, dev, Float16, 2, 3, 8, 8)
	)
	requireError(t, in4D.Upload(make([]float32, 2*3*4*4)), nil)
	requireError(t, in2D.Upload(make([]float32, 16)), nil)
	requireError(t, inFP16.UploadFloat32As(make([]float32, 2*3*4*4)), nil)

	t.Run("valid sqrt and resize", func(t *testing.T) {
		scope := requireScope(t, dev)
		if err := scope.Sqrt(in2D, out2D); err != nil {
			t.Fatalf("Sqrt failed: %v", err)
		}
		if err := scope.ResizeNearest2D(in4D, out4D); err != nil {
			t.Fatalf("ResizeNearest2D failed: %v", err)
		}
		if got := backend.resizeNearest2Ds.Load(); got != 1 {
			t.Fatalf("resizeNearest2Ds = %d, want 1", got)
		}
	})

	invalid := []struct {
		name string
		run  func(s *Scope) error
	}{
		{"sqrt nil in", func(s *Scope) error { return s.Sqrt(nil, out2D) }},
		{"sqrt nil dst", func(s *Scope) error { return s.Sqrt(in2D, nil) }},
		{"resize nil in", func(s *Scope) error { return s.ResizeNearest2D(nil, out4D) }},
		{"resize nil dst", func(s *Scope) error { return s.ResizeNearest2D(in4D, nil) }},
		{"resize fp16 in", func(s *Scope) error { return s.ResizeNearest2D(inFP16, out4D) }},
		{"resize fp16 dst", func(s *Scope) error { return s.ResizeNearest2D(in4D, outFP16) }},
		{"resize alias", func(s *Scope) error { return s.ResizeNearest2D(in4D, in4D) }},
		{"resize rank 2", func(s *Scope) error { return s.ResizeNearest2D(in2D, out2D) }},
		{"resize channel mismatch", func(s *Scope) error { return s.ResizeNearest2D(in4D, outBadC) }},
	}

	for _, tc := range invalid {
		t.Run(tc.name, func(t *testing.T) {
			scope := requireScope(t, dev)
			if err := tc.run(scope); !errors.Is(err, ErrInvalid) {
				t.Fatalf("%s: err = %v, want ErrInvalid", tc.name, err)
			}
		})
	}
}
