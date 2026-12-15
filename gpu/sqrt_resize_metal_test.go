//go:build darwin && arm64 && cgo && metal && !purego

package gpu

import (
	"context"
	"math"
	"testing"
)

func TestMetalScopeSqrtAndResizeNearest2D(t *testing.T) {
	dev := requireMetalDevice(t)

	t.Run("sqrt", func(t *testing.T) {
		inVals := []float32{0, 1, 4, 9, 2.25, 0.25, 16, 100}
		in := requireTensor(t, dev, 2, 4)
		requireError(t, in.Upload(inVals), nil)
		out := requireTensor(t, dev, 2, 4)

		scope := requireScope(t, dev)
		requireError(t, scope.Sqrt(in, out), nil)
		requireError(t, scope.Submit(context.Background()), nil)
		requireError(t, scope.Wait(context.Background()), nil)

		got := make([]float32, len(inVals))
		requireError(t, out.DownloadInto(got), nil)
		for i, v := range inVals {
			want := float32(math.Sqrt(float64(v)))
			if math.Abs(float64(got[i]-want)) > 1e-6 {
				t.Fatalf("idx %d: got %v, want %v", i, got[i], want)
			}
		}
	})

	t.Run("resize_nearest_2d_upsample_2x", func(t *testing.T) {
		inVals := []float32{
			1, 2,
			3, 4,
			5, 6,
			7, 8,
		}
		in := requireTensor(t, dev, 1, 2, 2, 2)
		requireError(t, in.Upload(inVals), nil)
		out := requireTensor(t, dev, 1, 2, 4, 4)

		scope := requireScope(t, dev)
		requireError(t, scope.ResizeNearest2D(in, out), nil)
		requireError(t, scope.Submit(context.Background()), nil)
		requireError(t, scope.Wait(context.Background()), nil)

		got := make([]float32, 1*2*4*4)
		requireError(t, out.DownloadInto(got), nil)
		want := []float32{
			1, 1, 2, 2,
			1, 1, 2, 2,
			3, 3, 4, 4,
			3, 3, 4, 4,
			5, 5, 6, 6,
			5, 5, 6, 6,
			7, 7, 8, 8,
			7, 7, 8, 8,
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("idx %d: got %v, want %v", i, got[i], want[i])
			}
		}
	})
}
