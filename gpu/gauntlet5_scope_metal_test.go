//go:build darwin && arm64 && cgo && metal && !purego

package gpu

import (
	"context"
	"math"
	"math/rand/v2"
	"testing"
)

func Test_Metal_UnaryAbsExpErf_Parity(t *testing.T) {
	var (
		dev     = requireMetalDevice(t)
		native  = dev.state.backend.(metalBackend).runtime
		initial = native.ResourceSnapshot()
		ctx     = context.Background()
		posInf  = float32(math.Inf(1))
		negInf  = float32(math.Inf(-1))
		nanVal  = float32(math.NaN())
		negZero = float32(math.Copysign(0, -1))
	)

	var edgeValues = []float32{
		0.0, negZero, 1.0, -1.0, 0.25, -0.25, 0.5, -0.5,
		0.84, -0.84, 0.85, -0.85, 1.5, -1.5, 3.0, -3.0,
		4.0, -4.0, 10.0, -10.0, 88.0, -88.0, 100.0, -100.0,
		posInf, negInf, nanVal,
	}

	t.Run("float32_edge_cases", func(t *testing.T) {
		var (
			n      = len(edgeValues)
			inT    = requireTensorWithDType(t, dev, Float32, int64(n))
			absOut = requireTensorWithDType(t, dev, Float32, int64(n))
			expOut = requireTensorWithDType(t, dev, Float32, int64(n))
			erfOut = requireTensorWithDType(t, dev, Float32, int64(n))
		)
		defer inT.Close()
		defer absOut.Close()
		defer expOut.Close()
		defer erfOut.Close()

		requireError(t, inT.Upload(edgeValues), nil)

		var scope = requireScope(t, dev)
		defer scope.Close()
		requireError(t, scope.Abs(inT, absOut), nil)
		requireError(t, scope.Exp(inT, expOut), nil)
		requireError(t, scope.Erf(inT, erfOut), nil)
		requireError(t, scope.Submit(ctx), nil)
		requireError(t, scope.Wait(ctx), nil)

		var (
			gotAbs = make([]float32, n)
			gotExp = make([]float32, n)
			gotErf = make([]float32, n)
		)
		requireError(t, absOut.DownloadInto(gotAbs), nil)
		requireError(t, expOut.DownloadInto(gotExp), nil)
		requireError(t, erfOut.DownloadInto(gotErf), nil)

		for i, x := range edgeValues {
			var wantAbs = float32(math.Abs(float64(x)))
			if math.IsNaN(float64(x)) {
				if !math.IsNaN(float64(gotAbs[i])) {
					t.Fatalf("abs[%d](NaN) = %v, want NaN", i, gotAbs[i])
				}
				if !math.IsNaN(float64(gotExp[i])) {
					t.Fatalf("exp[%d](NaN) = %v, want NaN", i, gotExp[i])
				}
				if !math.IsNaN(float64(gotErf[i])) {
					t.Fatalf("erf[%d](NaN) = %v, want NaN", i, gotErf[i])
				}
				continue
			}
			if gotAbs[i] != wantAbs {
				t.Fatalf("abs[%d](%v) = %v, want %v", i, x, gotAbs[i], wantAbs)
			}

			var wantExp = float32(math.Exp(float64(x)))
			if math.IsInf(float64(wantExp), 1) {
				if !math.IsInf(float64(gotExp[i]), 1) {
					t.Fatalf("exp[%d](%v) = %v, want +Inf", i, x, gotExp[i])
				}
			} else if wantExp == 0 {
				if gotExp[i] != 0 {
					t.Fatalf("exp[%d](%v) = %v, want 0", i, x, gotExp[i])
				}
			} else {
				var relErr = math.Abs(float64(gotExp[i]-wantExp)) / math.Max(1.0, math.Abs(float64(wantExp)))
				if relErr > 1e-6 {
					t.Fatalf("exp[%d](%v) = %v, want %v (relErr=%g)", i, x, gotExp[i], wantExp, relErr)
				}
			}

			var wantErf = math.Erf(float64(x))
			var erfErr = math.Abs(float64(gotErf[i]) - wantErf)
			if erfErr > 1.5e-7 {
				t.Fatalf("erf[%d](%v) = %v, want %v (err=%g > 1.5e-7)", i, x, gotErf[i], wantErf, erfErr)
			}
		}
	})

	t.Run("float32_erf_dense_accuracy", func(t *testing.T) {
		const n = 10001
		var inputs = make([]float32, n)
		for i := range n {
			inputs[i] = -5.0 + 10.0*float32(i)/float32(n-1)
		}
		var (
			inT  = requireTensorWithDType(t, dev, Float32, n)
			outT = requireTensorWithDType(t, dev, Float32, n)
		)
		defer inT.Close()
		defer outT.Close()
		requireError(t, inT.Upload(inputs), nil)

		var scope = requireScope(t, dev)
		defer scope.Close()
		requireError(t, scope.Erf(inT, outT), nil)
		requireError(t, scope.Submit(ctx), nil)
		requireError(t, scope.Wait(ctx), nil)

		var (
			got    = make([]float32, n)
			maxErr float64
			maxX   float32
		)
		requireError(t, outT.DownloadInto(got), nil)
		for i, x := range inputs {
			var err = math.Abs(float64(got[i]) - math.Erf(float64(x)))
			if err > maxErr {
				maxErr = err
				maxX = x
			}
		}
		if maxErr > 1.5e-7 {
			t.Fatalf("Erf FP32 dense max error = %g at x=%v, exceeds 1.5e-7", maxErr, maxX)
		}
	})

	t.Run("float16_scalar_and_vec4", func(t *testing.T) {
		var sizes = []int{17, 64}
		for _, n := range sizes {
			var vals = make([]float32, n)
			for i := range n {
				vals[i] = -3.0 + 6.0*float32(i)/float32(n-1)
			}
			vals[0] = 0.0
			vals[1] = negZero
			vals[2] = posInf
			vals[3] = negInf
			vals[4] = nanVal
			vals[5] = 15.0 // exp(15) overflows FP16 to +Inf
			vals[6] = -15.0

			var (
				inT    = uploadFloat16(t, dev, []int64{int64(n)}, vals)
				absOut = requireTensorWithDType(t, dev, Float16, int64(n))
				expOut = requireTensorWithDType(t, dev, Float16, int64(n))
				erfOut = requireTensorWithDType(t, dev, Float16, int64(n))
			)
			defer inT.Close()
			defer absOut.Close()
			defer expOut.Close()
			defer erfOut.Close()

			var scope = requireScope(t, dev)
			defer scope.Close()
			requireError(t, scope.Abs(inT, absOut), nil)
			requireError(t, scope.Exp(inT, expOut), nil)
			requireError(t, scope.Erf(inT, erfOut), nil)
			requireError(t, scope.Submit(ctx), nil)
			requireError(t, scope.Wait(ctx), nil)

			var (
				gotAbs = downloadFloat16(t, absOut)
				gotExp = downloadFloat16(t, expOut)
				gotErf = downloadFloat16(t, erfOut)
			)
			for i, raw := range vals {
				var x = Float16ToFloat32(Float32ToFloat16(raw))
				if math.IsNaN(float64(x)) {
					if !math.IsNaN(float64(gotAbs[i])) || !math.IsNaN(float64(gotExp[i])) || !math.IsNaN(float64(gotErf[i])) {
						t.Fatalf("n=%d idx=%d NaN did not propagate: abs=%v exp=%v erf=%v", n, i, gotAbs[i], gotExp[i], gotErf[i])
					}
					continue
				}
				var wantAbs = Float16ToFloat32(Float32ToFloat16(float32(math.Abs(float64(x)))))
				if gotAbs[i] != wantAbs {
					t.Fatalf("f16 abs n=%d idx=%d x=%v: got %v, want %v", n, i, x, gotAbs[i], wantAbs)
				}
				var wantExp = Float16ToFloat32(Float32ToFloat16(float32(math.Exp(float64(x)))))
				if math.IsInf(float64(wantExp), 1) {
					if !math.IsInf(float64(gotExp[i]), 1) {
						t.Fatalf("f16 exp n=%d idx=%d x=%v: got %v, want +Inf", n, i, x, gotExp[i])
					}
				} else {
					var tol = math.Max(2e-3, 2e-3*math.Abs(float64(wantExp)))
					if math.Abs(float64(gotExp[i]-wantExp)) > tol {
						t.Fatalf("f16 exp n=%d idx=%d x=%v: got %v, want %v", n, i, x, gotExp[i], wantExp)
					}
				}
				var wantErf = Float16ToFloat32(Float32ToFloat16(float32(math.Erf(float64(x)))))
				if math.Abs(float64(gotErf[i]-wantErf)) > 2e-3 {
					t.Fatalf("f16 erf n=%d idx=%d x=%v: got %v, want %v", n, i, x, gotErf[i], wantErf)
				}
			}
		}
	})

	var after = native.ResourceSnapshot()
	if after.LiveBuffers != initial.LiveBuffers || after.LiveBufferBytes != initial.LiveBufferBytes || after.LiveScopes != initial.LiveScopes {
		t.Fatalf("unary ops leaked native resources: before %+v; after %+v", initial, after)
	}
}

func referenceReduceSum(input []float32, shape []int64, axis int) (out []float32) {
	if axis < 0 {
		axis += len(shape)
	}
	var (
		outer    = 1
		axisSize = int(shape[axis])
		inner    = 1
	)
	for d := range axis {
		outer *= int(shape[d])
	}
	for d := axis + 1; d < len(shape); d++ {
		inner *= int(shape[d])
	}
	out = make([]float32, outer*inner)
	for o := range outer {
		for inIdx := range inner {
			var sum float64
			for a := range axisSize {
				sum += float64(input[(o*axisSize+a)*inner+inIdx])
			}
			out[o*inner+inIdx] = float32(sum)
		}
	}
	return out
}

func Test_Metal_ReduceSum_Parity(t *testing.T) {
	var (
		dev     = requireMetalDevice(t)
		native  = dev.state.backend.(metalBackend).runtime
		initial = native.ResourceSnapshot()
		ctx     = context.Background()
		rng     = rand.New(rand.NewPCG(42, 99))
	)

	type testcase struct {
		name     string
		inShape  []int64
		outShape []int64
		axis     int
	}
	var cases = []testcase{
		{name: "axis0_squeezed", inShape: []int64{4, 5, 3}, outShape: []int64{5, 3}, axis: 0},
		{name: "middle_keepdims", inShape: []int64{3, 7, 5}, outShape: []int64{3, 1, 5}, axis: 1},
		{name: "last_small_outer1", inShape: []int64{1, 13}, outShape: []int64{1, 1}, axis: -1},
		{name: "last_small_outer_gt1", inShape: []int64{4, 15}, outShape: []int64{4}, axis: 1},
		{name: "last_large_512_vec4", inShape: []int64{6, 512}, outShape: []int64{6}, axis: -1},
		{name: "last_large_515_scalar", inShape: []int64{5, 515}, outShape: []int64{5, 1}, axis: 1},
		{name: "last_large_4096", inShape: []int64{3, 4096}, outShape: []int64{3}, axis: 1},
		{name: "strided_large_tg", inShape: []int64{2, 512, 7}, outShape: []int64{2, 7}, axis: 1},
	}

	for _, dtype := range []DType{Float32, Float16} {
		t.Run(dtype.String(), func(t *testing.T) {
			for _, tc := range cases {
				t.Run(tc.name, func(t *testing.T) {
					var total = 1
					for _, d := range tc.inShape {
						total *= int(d)
					}
					var data = make([]float32, total)
					for i := range data {
						var v = (rng.Float32() - 0.5) * 0.5
						if dtype == Float16 {
							v = Float16ToFloat32(Float32ToFloat16(v))
						}
						data[i] = v
					}

					var (
						inT  *Tensor
						outT = requireTensorWithDType(t, dev, dtype, tc.outShape...)
					)
					if dtype == Float16 {
						inT = uploadFloat16(t, dev, tc.inShape, data)
					} else {
						inT = requireTensorWithDType(t, dev, Float32, tc.inShape...)
						requireError(t, inT.Upload(data), nil)
					}
					defer inT.Close()
					defer outT.Close()

					var scope = requireScope(t, dev)
					defer scope.Close()
					requireError(t, scope.ReduceSum(inT, outT, tc.axis), nil)
					requireError(t, scope.Submit(ctx), nil)
					requireError(t, scope.Wait(ctx), nil)

					var want = referenceReduceSum(data, tc.inShape, tc.axis)
					var got []float32
					if dtype == Float16 {
						got = downloadFloat16(t, outT)
					} else {
						got = make([]float32, len(want))
						requireError(t, outT.DownloadInto(got), nil)
					}
					for i := range want {
						var expected = want[i]
						var tol = 1e-4
						if dtype == Float16 {
							expected = Float16ToFloat32(Float32ToFloat16(expected))
							tol = math.Max(1e-2, 2e-3*math.Abs(float64(expected)))
						}
						if math.Abs(float64(got[i]-expected)) > tol {
							t.Fatalf("idx %d: got %v, want %v (tol=%g)", i, got[i], expected, tol)
						}
					}
				})
			}
		})
	}

	t.Run("float16_fp32_accumulation_no_precision_loss", func(t *testing.T) {
		// Summing 4096 * 0.25 = 1024.0; naive FP16 accumulation stalls around 2048*eps.
		// Summing 4096 * 0.5 = 2048.0 is exact in FP32 and FP16.
		const n = 4096
		var data = make([]float32, n)
		for i := range data {
			data[i] = 0.25
		}
		var (
			inT  = uploadFloat16(t, dev, []int64{1, n}, data)
			outT = requireTensorWithDType(t, dev, Float16, 1)
		)
		defer inT.Close()
		defer outT.Close()

		var scope = requireScope(t, dev)
		defer scope.Close()
		requireError(t, scope.ReduceSum(inT, outT, 1), nil)
		requireError(t, scope.Submit(ctx), nil)
		requireError(t, scope.Wait(ctx), nil)

		var got = downloadFloat16(t, outT)
		if got[0] != 1024.0 {
			t.Fatalf("FP16 sum of 4096*0.25 = %v, want exact 1024.0", got[0])
		}
	})

	t.Run("special_values_nan_inf", func(t *testing.T) {
		var data = []float32{
			1.0, float32(math.NaN()), 2.0, 3.0,
			1.0, float32(math.Inf(1)), 2.0, 3.0,
			float32(math.Inf(1)), float32(math.Inf(-1)), 0.0, 1.0,
		}
		var (
			inT  = requireTensorWithDType(t, dev, Float32, 3, 4)
			outT = requireTensorWithDType(t, dev, Float32, 3)
		)
		defer inT.Close()
		defer outT.Close()
		requireError(t, inT.Upload(data), nil)

		var scope = requireScope(t, dev)
		defer scope.Close()
		requireError(t, scope.ReduceSum(inT, outT, 1), nil)
		requireError(t, scope.Submit(ctx), nil)
		requireError(t, scope.Wait(ctx), nil)

		var got = make([]float32, 3)
		requireError(t, outT.DownloadInto(got), nil)
		if !math.IsNaN(float64(got[0])) {
			t.Fatalf("row 0 (NaN) = %v, want NaN", got[0])
		}
		if !math.IsInf(float64(got[1]), 1) {
			t.Fatalf("row 1 (+Inf) = %v, want +Inf", got[1])
		}
		if !math.IsNaN(float64(got[2])) {
			t.Fatalf("row 2 (+Inf + -Inf) = %v, want NaN", got[2])
		}
	})

	var after = native.ResourceSnapshot()
	if after.LiveBuffers != initial.LiveBuffers || after.LiveBufferBytes != initial.LiveBufferBytes || after.LiveScopes != initial.LiveScopes {
		t.Fatalf("reduce sum leaked native resources: before %+v; after %+v", initial, after)
	}
}

func referenceSliceAxis(input []float32, inShape, outShape []int64, axis, start, step int) (out []float32) {
	if axis < 0 {
		axis += len(inShape)
	}
	var (
		outer   = 1
		inAxis  = int(inShape[axis])
		outAxis = int(outShape[axis])
		inner   = 1
	)
	for d := range axis {
		outer *= int(inShape[d])
	}
	for d := axis + 1; d < len(inShape); d++ {
		inner *= int(inShape[d])
	}
	out = make([]float32, outer*outAxis*inner)
	for o := range outer {
		for a := range outAxis {
			var srcA = start + a*step
			for inIdx := range inner {
				var srcIdx = (o*inAxis+srcA)*inner + inIdx
				var dstIdx = (o*outAxis+a)*inner + inIdx
				out[dstIdx] = input[srcIdx]
			}
		}
	}
	return out
}

func Test_Metal_SliceAxis_Parity(t *testing.T) {
	var (
		dev     = requireMetalDevice(t)
		native  = dev.state.backend.(metalBackend).runtime
		initial = native.ResourceSnapshot()
		ctx     = context.Background()
	)

	type testcase struct {
		name     string
		inShape  []int64
		outShape []int64
		axis     int
		start    int
		step     int
	}
	var cases = []testcase{
		{name: "whisper_outer_gt1_axis3", inShape: []int64{1, 1, 2, 3}, outShape: []int64{1, 1, 2, 2}, axis: 3, start: 0, step: 1},
		{name: "whisper_offset1_neg_axis", inShape: []int64{1, 1, 2, 3}, outShape: []int64{1, 1, 2, 2}, axis: -1, start: 1, step: 1},
		{name: "outer_and_inner_gt1_step2", inShape: []int64{3, 7, 5}, outShape: []int64{3, 3, 5}, axis: 1, start: 1, step: 2},
		{name: "axis0_step3", inShape: []int64{10, 4, 3}, outShape: []int64{3, 4, 3}, axis: 0, start: 1, step: 3},
		{name: "negative_step_reverse", inShape: []int64{2, 6, 4}, outShape: []int64{2, 3, 4}, axis: 1, start: 5, step: -2},
	}

	for _, dtype := range []DType{Float32, Float16} {
		t.Run(dtype.String(), func(t *testing.T) {
			for _, tc := range cases {
				t.Run(tc.name, func(t *testing.T) {
					var total = 1
					for _, d := range tc.inShape {
						total *= int(d)
					}
					var data = make([]float32, total)
					for i := range data {
						var v = float32(i)*0.5 - 3.0
						if dtype == Float16 {
							v = Float16ToFloat32(Float32ToFloat16(v))
						}
						data[i] = v
					}

					var (
						inT  *Tensor
						outT = requireTensorWithDType(t, dev, dtype, tc.outShape...)
					)
					if dtype == Float16 {
						inT = uploadFloat16(t, dev, tc.inShape, data)
					} else {
						inT = requireTensorWithDType(t, dev, Float32, tc.inShape...)
						requireError(t, inT.Upload(data), nil)
					}
					defer inT.Close()
					defer outT.Close()

					var scope = requireScope(t, dev)
					defer scope.Close()
					requireError(t, scope.SliceAxis(inT, outT, tc.axis, tc.start, tc.step), nil)
					requireError(t, scope.Submit(ctx), nil)
					requireError(t, scope.Wait(ctx), nil)

					var want = referenceSliceAxis(data, tc.inShape, tc.outShape, tc.axis, tc.start, tc.step)
					var got []float32
					if dtype == Float16 {
						got = downloadFloat16(t, outT)
					} else {
						got = make([]float32, len(want))
						requireError(t, outT.DownloadInto(got), nil)
					}
					for i := range want {
						if got[i] != want[i] {
							t.Fatalf("idx %d: got %v, want %v", i, got[i], want[i])
						}
					}
				})
			}
		})
	}

	var after = native.ResourceSnapshot()
	if after.LiveBuffers != initial.LiveBuffers || after.LiveBufferBytes != initial.LiveBufferBytes || after.LiveScopes != initial.LiveScopes {
		t.Fatalf("slice axis leaked native resources: before %+v; after %+v", initial, after)
	}
}

func broadcastStridesForRef(shape, outShape []int64) (strides []int) {
	var (
		outRank = len(outShape)
		inRank  = len(shape)
		stride  = 1
	)
	strides = make([]int, outRank)
	for i := inRank - 1; i >= 0; i-- {
		var outIdx = outRank - inRank + i
		if shape[i] == 1 {
			strides[outIdx] = 0
		} else {
			strides[outIdx] = stride
			stride *= int(shape[i])
		}
	}
	return strides
}

func referenceBroadcastIndex(flat int, outShape []int64, strides []int) (idx int) {
	var rem = flat
	for d := len(outShape) - 1; d >= 0; d-- {
		var dim = int(outShape[d])
		var coord = rem % dim
		rem /= dim
		idx += coord * strides[d]
	}
	return idx
}

func Test_Metal_WhereEqualGreater_Parity(t *testing.T) {
	var (
		dev     = requireMetalDevice(t)
		native  = dev.state.backend.(metalBackend).runtime
		initial = native.ResourceSnapshot()
		ctx     = context.Background()
		rng     = rand.New(rand.NewPCG(7, 13))
	)

	type cmpCase struct {
		name       string
		leftShape  []int64
		rightShape []int64
		outShape   []int64
	}
	var cmpCases = []cmpCase{
		{name: "contiguous_1d", leftShape: []int64{13}, rightShape: []int64{13}, outShape: []int64{13}},
		{name: "scalar_right", leftShape: []int64{3, 4}, rightShape: []int64{1}, outShape: []int64{3, 4}},
		{name: "scalar_left", leftShape: []int64{1}, rightShape: []int64{3, 4}, outShape: []int64{3, 4}},
		{name: "last_axis_2d", leftShape: []int64{4, 5}, rightShape: []int64{5}, outShape: []int64{4, 5}},
		{name: "3d_broadcast", leftShape: []int64{2, 1, 4}, rightShape: []int64{1, 3, 4}, outShape: []int64{2, 3, 4}},
		{name: "4d_broadcast", leftShape: []int64{2, 1, 3, 1}, rightShape: []int64{1, 4, 1, 5}, outShape: []int64{2, 4, 3, 5}},
	}

	var makeValues = func(shape []int64, dtype DType) (vals []float32) {
		var total = 1
		for _, d := range shape {
			total *= int(d)
		}
		vals = make([]float32, total)
		for i := range vals {
			// Discrete small integers so Equal hits both true and false frequently.
			var v = float32(rng.IntN(5) - 2)
			if dtype == Float16 {
				v = Float16ToFloat32(Float32ToFloat16(v))
			}
			vals[i] = v
		}
		return vals
	}

	for _, dtype := range []DType{Float32, Float16} {
		t.Run("cmp_"+dtype.String(), func(t *testing.T) {
			for _, tc := range cmpCases {
				t.Run(tc.name, func(t *testing.T) {
					var (
						lVals = makeValues(tc.leftShape, dtype)
						rVals = makeValues(tc.rightShape, dtype)
						lT    *Tensor
						rT    *Tensor
						eqT   = requireTensorWithDType(t, dev, dtype, tc.outShape...)
						gtT   = requireTensorWithDType(t, dev, dtype, tc.outShape...)
					)
					if dtype == Float16 {
						lT = uploadFloat16(t, dev, tc.leftShape, lVals)
						rT = uploadFloat16(t, dev, tc.rightShape, rVals)
					} else {
						lT = requireTensorWithDType(t, dev, Float32, tc.leftShape...)
						rT = requireTensorWithDType(t, dev, Float32, tc.rightShape...)
						requireError(t, lT.Upload(lVals), nil)
						requireError(t, rT.Upload(rVals), nil)
					}
					defer lT.Close()
					defer rT.Close()
					defer eqT.Close()
					defer gtT.Close()

					var scope = requireScope(t, dev)
					defer scope.Close()
					requireError(t, scope.Equal(lT, rT, eqT), nil)
					requireError(t, scope.Greater(lT, rT, gtT), nil)
					requireError(t, scope.Submit(ctx), nil)
					requireError(t, scope.Wait(ctx), nil)

					var (
						outTotal = 1
						lStrides = broadcastStridesForRef(tc.leftShape, tc.outShape)
						rStrides = broadcastStridesForRef(tc.rightShape, tc.outShape)
						gotEq    []float32
						gotGt    []float32
					)
					for _, d := range tc.outShape {
						outTotal *= int(d)
					}
					if dtype == Float16 {
						gotEq = downloadFloat16(t, eqT)
						gotGt = downloadFloat16(t, gtT)
					} else {
						gotEq = make([]float32, outTotal)
						gotGt = make([]float32, outTotal)
						requireError(t, eqT.DownloadInto(gotEq), nil)
						requireError(t, gtT.DownloadInto(gotGt), nil)
					}
					for i := range outTotal {
						var a = lVals[referenceBroadcastIndex(i, tc.outShape, lStrides)]
						var b = rVals[referenceBroadcastIndex(i, tc.outShape, rStrides)]
						var wantEq float32
						if a == b {
							wantEq = 1.0
						}
						var wantGt float32
						if a > b {
							wantGt = 1.0
						}
						if gotEq[i] != wantEq {
							t.Fatalf("Equal[%d] (%v == %v): got %v, want %v", i, a, b, gotEq[i], wantEq)
						}
						if gotGt[i] != wantGt {
							t.Fatalf("Greater[%d] (%v > %v): got %v, want %v", i, a, b, gotGt[i], wantGt)
						}
					}
				})
			}
		})
	}

	type whereCase struct {
		name      string
		condShape []int64
		xShape    []int64
		yShape    []int64
		outShape  []int64
	}
	var whereCases = []whereCase{
		{name: "contiguous_1d", condShape: []int64{11}, xShape: []int64{11}, yShape: []int64{11}, outShape: []int64{11}},
		{name: "scalar_cond", condShape: []int64{1}, xShape: []int64{2, 3}, yShape: []int64{2, 3}, outShape: []int64{2, 3}},
		{name: "2d_broadcast", condShape: []int64{3, 1}, xShape: []int64{1, 4}, yShape: []int64{3, 4}, outShape: []int64{3, 4}},
		{name: "3d_3way_broadcast", condShape: []int64{2, 1, 1}, xShape: []int64{1, 3, 1}, yShape: []int64{1, 1, 4}, outShape: []int64{2, 3, 4}},
		{name: "4d_broadcast", condShape: []int64{1, 2, 1, 3}, xShape: []int64{2, 1, 4, 1}, yShape: []int64{1}, outShape: []int64{2, 2, 4, 3}},
	}

	for _, dtype := range []DType{Float32, Float16} {
		t.Run("where_"+dtype.String(), func(t *testing.T) {
			for _, tc := range whereCases {
				t.Run(tc.name, func(t *testing.T) {
					var (
						cVals = makeValues(tc.condShape, dtype)
						xVals = makeValues(tc.xShape, dtype)
						yVals = makeValues(tc.yShape, dtype)
						cT    *Tensor
						xT    *Tensor
						yT    *Tensor
						outT  = requireTensorWithDType(t, dev, dtype, tc.outShape...)
					)
					if dtype == Float16 {
						cT = uploadFloat16(t, dev, tc.condShape, cVals)
						xT = uploadFloat16(t, dev, tc.xShape, xVals)
						yT = uploadFloat16(t, dev, tc.yShape, yVals)
					} else {
						cT = requireTensorWithDType(t, dev, Float32, tc.condShape...)
						xT = requireTensorWithDType(t, dev, Float32, tc.xShape...)
						yT = requireTensorWithDType(t, dev, Float32, tc.yShape...)
						requireError(t, cT.Upload(cVals), nil)
						requireError(t, xT.Upload(xVals), nil)
						requireError(t, yT.Upload(yVals), nil)
					}
					defer cT.Close()
					defer xT.Close()
					defer yT.Close()
					defer outT.Close()

					var scope = requireScope(t, dev)
					defer scope.Close()
					requireError(t, scope.Where(cT, xT, yT, outT), nil)
					requireError(t, scope.Submit(ctx), nil)
					requireError(t, scope.Wait(ctx), nil)

					var (
						outTotal = 1
						cStrides = broadcastStridesForRef(tc.condShape, tc.outShape)
						xStrides = broadcastStridesForRef(tc.xShape, tc.outShape)
						yStrides = broadcastStridesForRef(tc.yShape, tc.outShape)
						got      []float32
					)
					for _, d := range tc.outShape {
						outTotal *= int(d)
					}
					if dtype == Float16 {
						got = downloadFloat16(t, outT)
					} else {
						got = make([]float32, outTotal)
						requireError(t, outT.DownloadInto(got), nil)
					}
					for i := range outTotal {
						var cond = cVals[referenceBroadcastIndex(i, tc.outShape, cStrides)]
						var xv = xVals[referenceBroadcastIndex(i, tc.outShape, xStrides)]
						var yv = yVals[referenceBroadcastIndex(i, tc.outShape, yStrides)]
						var want = yv
						if cond != 0 {
							want = xv
						}
						if got[i] != want {
							t.Fatalf("Where[%d] (cond=%v, x=%v, y=%v): got %v, want %v", i, cond, xv, yv, got[i], want)
						}
					}
				})
			}
		})
	}

	t.Run("special_values_nan_zero_inf", func(t *testing.T) {
		var (
			nanVal  = float32(math.NaN())
			negZero = float32(math.Copysign(0, -1))
			posInf  = float32(math.Inf(1))
			negInf  = float32(math.Inf(-1))
			left    = []float32{0.0, nanVal, nanVal, posInf, posInf, negInf}
			right   = []float32{negZero, nanVal, 1.0, posInf, negInf, posInf}
			cond    = []float32{0.0, negZero, nanVal, -2.5, posInf, 1.0}
			xVals   = []float32{10, 20, 30, 40, 50, 60}
			yVals   = []float32{-10, -20, -30, -40, -50, -60}
		)
		var (
			lT  = requireTensorWithDType(t, dev, Float32, 6)
			rT  = requireTensorWithDType(t, dev, Float32, 6)
			cT  = requireTensorWithDType(t, dev, Float32, 6)
			xT  = requireTensorWithDType(t, dev, Float32, 6)
			yT  = requireTensorWithDType(t, dev, Float32, 6)
			eqT = requireTensorWithDType(t, dev, Float32, 6)
			gtT = requireTensorWithDType(t, dev, Float32, 6)
			whT = requireTensorWithDType(t, dev, Float32, 6)
		)
		defer lT.Close()
		defer rT.Close()
		defer cT.Close()
		defer xT.Close()
		defer yT.Close()
		defer eqT.Close()
		defer gtT.Close()
		defer whT.Close()

		requireError(t, lT.Upload(left), nil)
		requireError(t, rT.Upload(right), nil)
		requireError(t, cT.Upload(cond), nil)
		requireError(t, xT.Upload(xVals), nil)
		requireError(t, yT.Upload(yVals), nil)

		var scope = requireScope(t, dev)
		defer scope.Close()
		requireError(t, scope.Equal(lT, rT, eqT), nil)
		requireError(t, scope.Greater(lT, rT, gtT), nil)
		requireError(t, scope.Where(cT, xT, yT, whT), nil)
		requireError(t, scope.Submit(ctx), nil)
		requireError(t, scope.Wait(ctx), nil)

		var (
			gotEq = make([]float32, 6)
			gotGt = make([]float32, 6)
			gotWh = make([]float32, 6)
		)
		requireError(t, eqT.DownloadInto(gotEq), nil)
		requireError(t, gtT.DownloadInto(gotGt), nil)
		requireError(t, whT.DownloadInto(gotWh), nil)

		var (
			wantEq = []float32{1, 0, 0, 1, 0, 0}
			wantGt = []float32{0, 0, 0, 0, 1, 0}
			wantWh = []float32{-10, -20, 30, 40, 50, 60}
		)
		for i := range 6 {
			if gotEq[i] != wantEq[i] {
				t.Fatalf("Equal special[%d] = %v, want %v", i, gotEq[i], wantEq[i])
			}
			if gotGt[i] != wantGt[i] {
				t.Fatalf("Greater special[%d] = %v, want %v", i, gotGt[i], wantGt[i])
			}
			if gotWh[i] != wantWh[i] {
				t.Fatalf("Where special[%d] = %v, want %v", i, gotWh[i], wantWh[i])
			}
		}
	})

	var after = native.ResourceSnapshot()
	if after.LiveBuffers != initial.LiveBuffers || after.LiveBufferBytes != initial.LiveBufferBytes || after.LiveScopes != initial.LiveScopes {
		t.Fatalf("where/equal/greater leaked native resources: before %+v; after %+v", initial, after)
	}
}
