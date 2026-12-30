//go:build darwin && cgo && metal && !purego

package gpu

import (
	"context"
	"math"
	"slices"
	"testing"
)

func runCompareLogicalMaskSuite(t *testing.T, dev *Device) {
	t.Helper()

	t.Run("comparisons_f32_f16_i32_broadcast_scalar", func(t *testing.T) {
		nan := float32(math.NaN())
		aVals := []float32{-2, -0.5, 0, 0.5, 1, 2, nan, 3}
		bVals := []float32{-2, 0, 0, 0.5, 0.5, 3, 0, nan}
		scalar := []float32{0.5}

		aF32 := requireTensorWithDType(t, dev, Float32, 2, 4)
		bF32 := requireTensorWithDType(t, dev, Float32, 2, 4)
		sF32 := requireTensorWithDType(t, dev, Float32, 1)
		aF16 := requireTensorWithDType(t, dev, Float16, 2, 4)
		bF16 := requireTensorWithDType(t, dev, Float16, 2, 4)
		sF16 := requireTensorWithDType(t, dev, Float16, 1)
		aI32 := requireTensorWithDType(t, dev, Int32, 2, 4)
		bI32 := requireTensorWithDType(t, dev, Int32, 2, 4)
		sI32 := requireTensorWithDType(t, dev, Int32, 1)
		defer aF32.Close()
		defer bF32.Close()
		defer sF32.Close()
		defer aF16.Close()
		defer bF16.Close()
		defer sF16.Close()
		defer aI32.Close()
		defer bI32.Close()
		defer sI32.Close()

		aI := []int32{-3, -1, 0, 1, 2, 5, 0, -2}
		bI := []int32{-3, 0, 0, 1, 1, 6, -1, 2}
		sI := []int32{1}

		requireError(t, aF32.Upload(aVals), nil)
		requireError(t, bF32.Upload(bVals), nil)
		requireError(t, sF32.Upload(scalar), nil)
		requireError(t, aF16.UploadFloat32As(aVals), nil)
		requireError(t, bF16.UploadFloat32As(bVals), nil)
		requireError(t, sF16.UploadFloat32As(scalar), nil)
		requireError(t, aI32.UploadInt32(aI), nil)
		requireError(t, bI32.UploadInt32(bI), nil)
		requireError(t, sI32.UploadInt32(sI), nil)

		b2i := func(v bool) int32 {
			if v {
				return 1
			}
			return 0
		}
		type cmpOp struct {
			name string
			fn   func(*Scope, *Tensor, *Tensor, *Tensor) error
			refF func(a, b float32) int32
			refI func(a, b int32) int32
		}
		ops := []cmpOp{
			{"Equal", (*Scope).Equal, func(a, b float32) int32 { return b2i(a == b) }, func(a, b int32) int32 { return b2i(a == b) }},
			{"Greater", (*Scope).Greater, func(a, b float32) int32 { return b2i(a > b) }, func(a, b int32) int32 { return b2i(a > b) }},
			{"GreaterOrEqual", (*Scope).GreaterOrEqual, func(a, b float32) int32 { return b2i(a >= b) }, func(a, b int32) int32 { return b2i(a >= b) }},
			{"Less", (*Scope).Less, func(a, b float32) int32 { return b2i(a < b) }, func(a, b int32) int32 { return b2i(a < b) }},
			{"LessOrEqual", (*Scope).LessOrEqual, func(a, b float32) int32 { return b2i(a <= b) }, func(a, b int32) int32 { return b2i(a <= b) }},
		}

		for _, op := range ops {
			outF32 := requireTensorWithDType(t, dev, Int32, 2, 4)
			outF32S := requireTensorWithDType(t, dev, Int32, 2, 4)
			outF16 := requireTensorWithDType(t, dev, Int32, 2, 4)
			outF16S := requireTensorWithDType(t, dev, Int32, 2, 4)
			outI32 := requireTensorWithDType(t, dev, Int32, 2, 4)
			outI32S := requireTensorWithDType(t, dev, Int32, 2, 4)

			scope := requireScope(t, dev)
			requireError(t, op.fn(scope, aF32, bF32, outF32), nil)
			requireError(t, op.fn(scope, aF32, sF32, outF32S), nil)
			requireError(t, op.fn(scope, aF16, bF16, outF16), nil)
			requireError(t, op.fn(scope, aF16, sF16, outF16S), nil)
			requireError(t, op.fn(scope, aI32, bI32, outI32), nil)
			requireError(t, op.fn(scope, aI32, sI32, outI32S), nil)
			requireError(t, scope.Submit(context.Background()), nil)
			requireError(t, scope.Wait(context.Background()), nil)
			scope.Close()

			for _, check := range []struct {
				label string
				t     *Tensor
				want  []int32
			}{
				{op.name + "/f32", outF32, mapPairF32(aVals, bVals, op.refF)},
				{op.name + "/f32_scalar", outF32S, mapScalarF32(aVals, scalar[0], op.refF)},
				{op.name + "/f16", outF16, mapPairF32(aVals, bVals, op.refF)},
				{op.name + "/f16_scalar", outF16S, mapScalarF32(aVals, scalar[0], op.refF)},
				{op.name + "/i32", outI32, mapPairI32(aI, bI, op.refI)},
				{op.name + "/i32_scalar", outI32S, mapScalarI32(aI, sI[0], op.refI)},
			} {
				got := make([]int32, len(check.want))
				requireError(t, check.t.DownloadInt32Into(got), nil)
				check.t.Close()
				if !slices.Equal(got, check.want) {
					t.Fatalf("%s: got %v, want %v", check.label, got, check.want)
				}
			}
		}
	})

	t.Run("logical_ops_and_interop", func(t *testing.T) {
		a := requireTensorWithDType(t, dev, Int32, 2, 4)
		b := requireTensorWithDType(t, dev, Int32, 1, 4)
		andOut := requireTensorWithDType(t, dev, Int32, 2, 4)
		orOut := requireTensorWithDType(t, dev, Int32, 2, 4)
		notOut := requireTensorWithDType(t, dev, Int32, 2, 4)
		sumLast := requireTensorWithDType(t, dev, Int32, 2)
		sumStrided := requireTensorWithDType(t, dev, Int32, 1, 4)
		f32In := requireTensorWithDType(t, dev, Float32, 2, 4)
		f32ToI32 := requireTensorWithDType(t, dev, Int32, 2, 4)
		i32ToF32 := requireTensorWithDType(t, dev, Float32, 2, 4)
		f16In := requireTensorWithDType(t, dev, Float16, 2, 4)
		f16ToI32 := requireTensorWithDType(t, dev, Int32, 2, 4)
		i32ToF16 := requireTensorWithDType(t, dev, Float16, 2, 4)
		xF32 := requireTensorWithDType(t, dev, Float32, 2, 4)
		yF32 := requireTensorWithDType(t, dev, Float32, 1)
		whereF32 := requireTensorWithDType(t, dev, Float32, 2, 4)
		xF16 := requireTensorWithDType(t, dev, Float16, 2, 4)
		yF16 := requireTensorWithDType(t, dev, Float16, 1)
		whereF16 := requireTensorWithDType(t, dev, Float16, 2, 4)
		whereI32 := requireTensorWithDType(t, dev, Int32, 2, 4)
		defer a.Close()
		defer b.Close()
		defer andOut.Close()
		defer orOut.Close()
		defer notOut.Close()
		defer sumLast.Close()
		defer sumStrided.Close()
		defer f32In.Close()
		defer f32ToI32.Close()
		defer i32ToF32.Close()
		defer f16In.Close()
		defer f16ToI32.Close()
		defer i32ToF16.Close()
		defer xF32.Close()
		defer yF32.Close()
		defer whereF32.Close()
		defer xF16.Close()
		defer yF16.Close()
		defer whereF16.Close()
		defer whereI32.Close()

		aVals := []int32{0, 1, -2, 0, 5, 0, 3, 4}
		bVals := []int32{0, 2, 0, -1}
		fVals := []float32{-3.9, -0.9, 0.0, 1.9, 2.5, -2.1, 4.0, 7.75}
		f16Vals := []float32{-3.5, -0.5, 0.0, 1.5, 2.5, -2.0, 4.0, 7.5}
		requireError(t, a.UploadInt32(aVals), nil)
		requireError(t, b.UploadInt32(bVals), nil)
		requireError(t, f32In.Upload(fVals), nil)
		requireError(t, f16In.UploadFloat32As(f16Vals), nil)
		requireError(t, xF32.Upload(fVals), nil)
		requireError(t, yF32.Upload([]float32{-99}), nil)
		requireError(t, xF16.UploadFloat32As(f16Vals), nil)
		requireError(t, yF16.UploadFloat32As([]float32{-99}), nil)

		scope := requireScope(t, dev)
		requireError(t, scope.LogicalAnd(a, b, andOut), nil)
		requireError(t, scope.LogicalOr(a, b, orOut), nil)
		requireError(t, scope.LogicalNot(a, notOut), nil)
		requireError(t, scope.ReduceSum(a, sumLast, -1), nil)
		requireError(t, scope.ReduceSum(a, sumStrided, 0), nil)
		requireError(t, scope.Cast(f32In, f32ToI32), nil)
		requireError(t, scope.Cast(a, i32ToF32), nil)
		requireError(t, scope.Cast(f16In, f16ToI32), nil)
		requireError(t, scope.Cast(a, i32ToF16), nil)
		requireError(t, scope.Where(andOut, xF32, yF32, whereF32), nil)
		requireError(t, scope.Where(orOut, xF16, yF16, whereF16), nil)
		requireError(t, scope.Where(notOut, a, b, whereI32), nil)
		requireError(t, scope.Submit(context.Background()), nil)
		requireError(t, scope.Wait(context.Background()), nil)
		scope.Close()

		gotAnd := make([]int32, 8)
		gotOr := make([]int32, 8)
		gotNot := make([]int32, 8)
		gotSumLast := make([]int32, 2)
		gotSumStrided := make([]int32, 4)
		gotF32I32 := make([]int32, 8)
		gotI32F32 := make([]float32, 8)
		gotF16I32 := make([]int32, 8)
		gotI32F16 := make([]float32, 8)
		gotWhereF32 := make([]float32, 8)
		gotWhereF16 := make([]float32, 8)
		gotWhereI32 := make([]int32, 8)
		requireError(t, andOut.DownloadInt32Into(gotAnd), nil)
		requireError(t, orOut.DownloadInt32Into(gotOr), nil)
		requireError(t, notOut.DownloadInt32Into(gotNot), nil)
		requireError(t, sumLast.DownloadInt32Into(gotSumLast), nil)
		requireError(t, sumStrided.DownloadInt32Into(gotSumStrided), nil)
		requireError(t, f32ToI32.DownloadInt32Into(gotF32I32), nil)
		requireError(t, i32ToF32.DownloadInto(gotI32F32), nil)
		requireError(t, f16ToI32.DownloadInt32Into(gotF16I32), nil)
		requireError(t, i32ToF16.DownloadFloat32Into(gotI32F16), nil)
		requireError(t, whereF32.DownloadInto(gotWhereF32), nil)
		requireError(t, whereF16.DownloadFloat32Into(gotWhereF16), nil)
		requireError(t, whereI32.DownloadInt32Into(gotWhereI32), nil)

		wantAnd := []int32{0, 1, 0, 0, 0, 0, 0, 1}
		wantOr := []int32{0, 1, 1, 1, 1, 1, 1, 1}
		wantNot := []int32{1, 0, 0, 1, 0, 1, 0, 0}
		if !slices.Equal(gotAnd, wantAnd) {
			t.Fatalf("LogicalAnd = %v, want %v", gotAnd, wantAnd)
		}
		if !slices.Equal(gotOr, wantOr) {
			t.Fatalf("LogicalOr = %v, want %v", gotOr, wantOr)
		}
		if !slices.Equal(gotNot, wantNot) {
			t.Fatalf("LogicalNot = %v, want %v", gotNot, wantNot)
		}
		if !slices.Equal(gotSumLast, []int32{-1, 12}) {
			t.Fatalf("ReduceSum(last) = %v, want [-1 12]", gotSumLast)
		}
		if !slices.Equal(gotSumStrided, []int32{5, 1, 1, 4}) {
			t.Fatalf("ReduceSum(strided) = %v, want [5 1 1 4]", gotSumStrided)
		}
		if !slices.Equal(gotF32I32, []int32{-3, 0, 0, 1, 2, -2, 4, 7}) {
			t.Fatalf("Cast(f32->i32) = %v, want [-3 0 0 1 2 -2 4 7]", gotF32I32)
		}
		if !slices.Equal(gotF16I32, []int32{-3, 0, 0, 1, 2, -2, 4, 7}) {
			t.Fatalf("Cast(f16->i32) = %v, want [-3 0 0 1 2 -2 4 7]", gotF16I32)
		}
		for i, v := range aVals {
			if gotI32F32[i] != float32(v) || gotI32F16[i] != float32(v) {
				t.Fatalf("Cast(i32->float) idx %d: f32=%v f16=%v want=%v", i, gotI32F32[i], gotI32F16[i], float32(v))
			}
			wF32 := float32(-99)
			if wantAnd[i] != 0 {
				wF32 = fVals[i]
			}
			if gotWhereF32[i] != wF32 {
				t.Fatalf("Where(i32->f32) idx %d: got %v want %v", i, gotWhereF32[i], wF32)
			}
			wF16 := float32(-99)
			if wantOr[i] != 0 {
				wF16 = f16Vals[i]
			}
			if gotWhereF16[i] != wF16 {
				t.Fatalf("Where(i32->f16) idx %d: got %v want %v", i, gotWhereF16[i], wF16)
			}
			wI32 := bVals[i%4]
			if wantNot[i] != 0 {
				wI32 = aVals[i]
			}
			if gotWhereI32[i] != wI32 {
				t.Fatalf("Where(i32->i32) idx %d: got %v want %v", i, gotWhereI32[i], wI32)
			}
		}
	})

	t.Run("single_scope_proposal_validity_mask", func(t *testing.T) {
		const numBoxes = 2500
		boxesData := make([]float32, numBoxes*4)
		scoresData := make([]float32, numBoxes)
		for i := range numBoxes {
			base := i * 4
			scoresData[i] = float32(i)*0.01 - 5.0
			switch i % 7 {
			case 0:
				boxesData[base+0], boxesData[base+1], boxesData[base+2], boxesData[base+3] = 0.005, 0.2, 0.5, 0.8
			case 3:
				boxesData[base+0], boxesData[base+1], boxesData[base+2], boxesData[base+3] = 0.1, 0.2, 0.995, 0.8
			case 5:
				boxesData[base+0], boxesData[base+1], boxesData[base+2], boxesData[base+3] = 0.01, 0.2, 0.5, 0.8
			default:
				boxesData[base+0], boxesData[base+1], boxesData[base+2], boxesData[base+3] = 0.1, 0.2, 0.5, 0.8
			}
		}

		boxes := requireTensorWithDType(t, dev, Float32, 1, numBoxes, 4)
		scores := requireTensorWithDType(t, dev, Float32, 1, numBoxes)
		lo := requireTensorWithDType(t, dev, Float32, 1)
		hi := requireTensorWithDType(t, dev, Float32, 1)
		four := requireTensorWithDType(t, dev, Int32, 1)
		negInf := requireTensorWithDType(t, dev, Float32, 1)
		gtLo := requireTensorWithDType(t, dev, Int32, 1, numBoxes, 4)
		ltHi := requireTensorWithDType(t, dev, Int32, 1, numBoxes, 4)
		inBounds := requireTensorWithDType(t, dev, Int32, 1, numBoxes, 4)
		validCount := requireTensorWithDType(t, dev, Int32, 1, numBoxes)
		valid := requireTensorWithDType(t, dev, Int32, 1, numBoxes)
		invalid := requireTensorWithDType(t, dev, Int32, 1, numBoxes)
		maskedScores := requireTensorWithDType(t, dev, Float32, 1, numBoxes)
		defer boxes.Close()
		defer scores.Close()
		defer lo.Close()
		defer hi.Close()
		defer four.Close()
		defer negInf.Close()
		defer gtLo.Close()
		defer ltHi.Close()
		defer inBounds.Close()
		defer validCount.Close()
		defer valid.Close()
		defer invalid.Close()
		defer maskedScores.Close()

		requireError(t, boxes.Upload(boxesData), nil)
		requireError(t, scores.Upload(scoresData), nil)
		requireError(t, lo.Upload([]float32{0.01}), nil)
		requireError(t, hi.Upload([]float32{0.99}), nil)
		requireError(t, four.UploadInt32([]int32{4}), nil)
		requireError(t, negInf.Upload([]float32{float32(math.Inf(-1))}), nil)

		// Execute the entire validity mask pipeline in ONE scope with ZERO host downloads.
		scope := requireScope(t, dev)
		requireError(t, scope.Greater(boxes, lo, gtLo), nil)
		requireError(t, scope.Less(boxes, hi, ltHi), nil)
		requireError(t, scope.LogicalAnd(gtLo, ltHi, inBounds), nil)
		requireError(t, scope.ReduceSum(inBounds, validCount, -1), nil)
		requireError(t, scope.GreaterOrEqual(validCount, four, valid), nil)
		requireError(t, scope.LogicalNot(valid, invalid), nil)
		requireError(t, scope.Where(valid, scores, negInf, maskedScores), nil)
		requireError(t, scope.Submit(context.Background()), nil)
		requireError(t, scope.Wait(context.Background()), nil)
		scope.Close()

		gotMasked := make([]float32, numBoxes)
		gotInvalid := make([]int32, numBoxes)
		requireError(t, maskedScores.DownloadInto(gotMasked), nil)
		requireError(t, invalid.DownloadInt32Into(gotInvalid), nil)

		for i := range numBoxes {
			base := i * 4
			sum := int32(0)
			for c := range 4 {
				v := boxesData[base+c]
				if v > 0.01 && v < 0.99 {
					sum++
				}
			}
			isValid := sum >= 4
			wantInvalid := int32(1)
			wantScore := float32(math.Inf(-1))
			if isValid {
				wantInvalid = 0
				wantScore = scoresData[i]
			}
			if gotInvalid[i] != wantInvalid {
				t.Fatalf("invalid[%d] = %d, want %d", i, gotInvalid[i], wantInvalid)
			}
			if gotMasked[i] != wantScore {
				t.Fatalf("masked[%d] = %v, want %v", i, gotMasked[i], wantScore)
			}
		}
	})
}

func mapPairF32(a, b []float32, fn func(float32, float32) int32) []int32 {
	out := make([]int32, len(a))
	for i := range a {
		out[i] = fn(a[i], b[i])
	}
	return out
}

func mapScalarF32(a []float32, s float32, fn func(float32, float32) int32) []int32 {
	out := make([]int32, len(a))
	for i := range a {
		out[i] = fn(a[i], s)
	}
	return out
}

func mapPairI32(a, b []int32, fn func(int32, int32) int32) []int32 {
	out := make([]int32, len(a))
	for i := range a {
		out[i] = fn(a[i], b[i])
	}
	return out
}

func mapScalarI32(a []int32, s int32, fn func(int32, int32) int32) []int32 {
	out := make([]int32, len(a))
	for i := range a {
		out[i] = fn(a[i], s)
	}
	return out
}

func TestCompareLogicalMaskMetal(t *testing.T) {
	dev := requireMetalDevice(t)
	runCompareLogicalMaskSuite(t, dev)
}
