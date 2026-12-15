//go:build darwin && arm64 && cgo && metal && !purego

package gpu

import (
	"context"
	"math"
	"testing"
)

func uploadFloat16(t *testing.T, dev *Device, shape []int64, values []float32) (out *Tensor) {
	t.Helper()
	out = requireTensorWithDType(t, dev, Float16, shape...)
	bits := make([]uint16, len(values))
	for i, v := range values {
		bits[i] = Float32ToFloat16(v)
	}
	requireError(t, out.UploadBits(bits), nil)
	return out
}

func downloadFloat16(t *testing.T, tensor *Tensor) (out []float32) {
	t.Helper()
	bits := make([]uint16, tensor.state.storage.count)
	requireError(t, tensor.DownloadBitsInto(bits), nil)
	out = make([]float32, len(bits))
	for i, b := range bits {
		out[i] = Float16ToFloat32(b)
	}
	return out
}

func assertFloat16Close(t *testing.T, label string, got, want []float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len(got)=%d != len(want)=%d", label, len(got), len(want))
	}
	for i := range want {
		diff := math.Abs(float64(got[i] - want[i]))
		if diff > tol || math.IsNaN(diff) {
			t.Fatalf("%s[%d]: got=%v want=%v diff=%v > tol=%v", label, i, got[i], want[i], diff, tol)
		}
	}
}

func TestMetalScopeFloat16ElementwiseBroadcastScaleResizeFillAddRow(t *testing.T) {
	dev := requireMetalDevice(t)
	ctx := context.Background()

	// Use both divisible-by-4 (vec4) and non-divisible-by-4 (scalar) counts.
	for _, count := range []int64{8, 5} {
		aVals := make([]float32, count)
		bVals := make([]float32, count)
		posVals := make([]float32, count)
		for i := range int(count) {
			aVals[i] = float32(i)*0.25 - 0.75
			bVals[i] = float32(i)*0.2 + 0.5
			posVals[i] = float32(i)*0.5 + 0.25
		}

		aF16 := uploadFloat16(t, dev, []int64{count}, aVals)
		bF16 := uploadFloat16(t, dev, []int64{count}, bVals)
		pF16 := uploadFloat16(t, dev, []int64{count}, posVals)
		aF32 := requireTensor(t, dev, count)
		bF32 := requireTensor(t, dev, count)
		pF32 := requireTensor(t, dev, count)
		requireError(t, aF32.Upload(aVals), nil)
		requireError(t, bF32.Upload(bVals), nil)
		requireError(t, pF32.Upload(posVals), nil)

		type opSpec struct {
			name string
			run  func(s *Scope, a, b, p, dst *Tensor) error
		}
		ops := []opSpec{
			{"Sub", func(s *Scope, a, b, _, dst *Tensor) error { return s.Sub(a, b, dst) }},
			{"Mul", func(s *Scope, a, b, _, dst *Tensor) error { return s.Mul(a, b, dst) }},
			{"Div", func(s *Scope, a, b, _, dst *Tensor) error { return s.Div(a, b, dst) }},
			{"SiLU", func(s *Scope, a, _, _, dst *Tensor) error { return s.SiLU(a, dst) }},
			{"SwiGLU", func(s *Scope, a, b, _, dst *Tensor) error { return s.SwiGLU(a, b, dst) }},
			{"Sigmoid", func(s *Scope, a, _, _, dst *Tensor) error { return s.Sigmoid(a, dst) }},
			{"Tanh", func(s *Scope, a, _, _, dst *Tensor) error { return s.Tanh(a, dst) }},
			{"GELU", func(s *Scope, a, _, _, dst *Tensor) error { return s.GELU(a, dst) }},
			{"GELUTanh", func(s *Scope, a, _, _, dst *Tensor) error { return s.GELUTanh(a, dst) }},
			{"Sqrt", func(s *Scope, _, _, p, dst *Tensor) error { return s.Sqrt(p, dst) }},
			{"Scale", func(s *Scope, a, _, _, dst *Tensor) error { return s.Scale(a, dst, 1.75) }},
		}

		for _, op := range ops {
			dstF16 := requireTensorWithDType(t, dev, Float16, count)
			dstF32 := requireTensor(t, dev, count)

			scope := requireScope(t, dev)
			requireError(t, op.run(scope, aF16, bF16, pF16, dstF16), nil)
			requireError(t, op.run(scope, aF32, bF32, pF32, dstF32), nil)
			requireError(t, scope.Submit(ctx), nil)
			requireError(t, scope.Wait(ctx), nil)

			want := make([]float32, count)
			requireError(t, dstF32.DownloadInto(want), nil)
			got := downloadFloat16(t, dstF16)
			assertFloat16Close(t, op.name, got, want, 5e-3)
		}
	}

	t.Run("fill_and_add_row_vector_f16", func(t *testing.T) {
		vals := requireTensorWithDType(t, dev, Float16, 2, 4)
		row := uploadFloat16(t, dev, []int64{4}, []float32{0.5, -1.0, 2.25, 0.75})

		scope := requireScope(t, dev)
		requireError(t, scope.Fill(vals, 1.5), nil)
		requireError(t, scope.AddRowVector(vals, row), nil)
		requireError(t, scope.Submit(ctx), nil)
		requireError(t, scope.Wait(ctx), nil)

		got := downloadFloat16(t, vals)
		want := []float32{2.0, 0.5, 3.75, 2.25, 2.0, 0.5, 3.75, 2.25}
		assertFloat16Close(t, "Fill+AddRowVector", got, want, 1e-3)
	})

	t.Run("broadcast_scalar_last_axis_and_general_f16", func(t *testing.T) {
		xVals := []float32{1, 2, 3, 4, 5, 6, 7, 8}
		xF16 := uploadFloat16(t, dev, []int64{1, 2, 2, 2}, xVals)
		scalarF16 := uploadFloat16(t, dev, []int64{1}, []float32{0.5})
		lastF16 := uploadFloat16(t, dev, []int64{2}, []float32{10, 20})
		chanF16 := uploadFloat16(t, dev, []int64{1, 2, 1, 1}, []float32{2, 3})

		outScalar := requireTensorWithDType(t, dev, Float16, 1, 2, 2, 2)
		outLast := requireTensorWithDType(t, dev, Float16, 1, 2, 2, 2)
		outChan := requireTensorWithDType(t, dev, Float16, 1, 2, 2, 2)

		scope := requireScope(t, dev)
		requireError(t, scope.AddBroadcast(xF16, scalarF16, outScalar), nil)
		requireError(t, scope.SubBroadcast(xF16, lastF16, outLast), nil)
		requireError(t, scope.MulBroadcast(xF16, chanF16, outChan), nil)
		requireError(t, scope.Submit(ctx), nil)
		requireError(t, scope.Wait(ctx), nil)

		assertFloat16Close(t, "AddBroadcastScalar", downloadFloat16(t, outScalar), []float32{1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5}, 1e-3)
		assertFloat16Close(t, "SubBroadcastLast", downloadFloat16(t, outLast), []float32{-9, -18, -7, -16, -5, -14, -3, -12}, 1e-2)
		assertFloat16Close(t, "MulBroadcastChan", downloadFloat16(t, outChan), []float32{2, 4, 6, 8, 15, 18, 21, 24}, 1e-2)
	})

	t.Run("resize_nearest_2d_f16", func(t *testing.T) {
		inF16 := uploadFloat16(t, dev, []int64{1, 2, 2, 2}, []float32{1, 2, 3, 4, 5, 6, 7, 8})
		outF16 := requireTensorWithDType(t, dev, Float16, 1, 2, 4, 4)

		scope := requireScope(t, dev)
		requireError(t, scope.ResizeNearest2D(inF16, outF16), nil)
		requireError(t, scope.Submit(ctx), nil)
		requireError(t, scope.Wait(ctx), nil)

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
		assertFloat16Close(t, "ResizeNearest2DF16", downloadFloat16(t, outF16), want, 0)
	})
}
