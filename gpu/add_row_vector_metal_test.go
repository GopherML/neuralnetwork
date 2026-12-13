//go:build darwin && arm64 && cgo && metal && !purego

package gpu

import (
	"context"
	"math"
	"testing"
)

func TestMetalScopeAddRowVector(t *testing.T) {
	dev := requireMetalDevice(t)

	tests := []struct {
		name  string
		shape []int64
		vals  []float32
		bias  []float32
	}{
		{
			name:  "2D",
			shape: []int64{3, 4},
			vals:  []float32{1, 2, 3, 4, 5, 6, 7, 8, -1, -2, -3, -4},
			bias:  []float32{0.5, -1.5, 2.0, 0.25},
		},
		{
			name:  "3D",
			shape: []int64{2, 3, 5},
			vals:  make([]float32, 30),
			bias:  []float32{10, -20, 30, -40, 50},
		},
	}

	for i := range tests[1].vals {
		tests[1].vals[i] = float32(i)*0.25 - 3.0
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			vals := requireTensor(t, dev, tc.shape...)
			requireError(t, vals.Upload(tc.vals), nil)

			bias := requireTensor(t, dev, int64(len(tc.bias)))
			requireError(t, bias.Upload(tc.bias), nil)

			scope := requireScope(t, dev)
			if err := scope.AddRowVector(vals, bias); err != nil {
				t.Fatalf("AddRowVector failed: %v", err)
			}
			if err := scope.Submit(context.Background()); err != nil {
				t.Fatalf("Submit failed: %v", err)
			}
			if err := scope.Wait(context.Background()); err != nil {
				t.Fatalf("Wait failed: %v", err)
			}

			got := make([]float32, len(tc.vals))
			requireError(t, vals.DownloadInto(got), nil)

			cols := len(tc.bias)
			for idx, v := range tc.vals {
				want := v + tc.bias[idx%cols]
				if math.Abs(float64(got[idx]-want)) > 1e-6 {
					t.Fatalf("idx %d: got %v, want %v", idx, got[idx], want)
				}
			}
		})
	}
}
