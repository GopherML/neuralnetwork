package gpu

import (
	"context"
	"math"
	"testing"
)

func cpuRefMatMulBiasAct(a, b, bias []float32, m, n, k int, transB bool, act MatMulActivation) []float32 {
	out := make([]float32, m*n)
	for i := range m {
		for j := range n {
			var sum float64
			for p := range k {
				rIdx := p*n + j
				if transB {
					rIdx = j*k + p
				}
				sum += float64(a[i*k+p]) * float64(b[rIdx])
			}
			if bias != nil {
				sum += float64(bias[j])
			}
			switch act {
			case MatMulActivationGELU:
				sum = 0.5 * sum * (1.0 + math.Erf(sum/math.Sqrt2))
			case MatMulActivationReLU:
				if sum < 0 {
					sum = 0
				}
			case MatMulActivationGELUTanh:
				inner := math.Sqrt(2.0/math.Pi) * (sum + 0.044715*sum*sum*sum)
				sum = 0.5 * sum * (1.0 + math.Tanh(inner))
			}
			out[i*n+j] = float32(sum)
		}
	}
	return out
}

func cpuRefAddLayerNorm(res, x, weight, bias []float32, rows, width int, eps float32) (resOut, normOut []float32) {
	resOut = make([]float32, len(res))
	normOut = make([]float32, len(res))
	for r := range rows {
		off := r * width
		var sum float64
		for c := range width {
			s := res[off+c] + x[off+c]
			resOut[off+c] = s
			sum += float64(s)
		}
		mean := sum / float64(width)
		var varSum float64
		for c := range width {
			d := float64(resOut[off+c]) - mean
			varSum += d * d
		}
		invStd := 1.0 / math.Sqrt(varSum/float64(width)+float64(eps))
		for c := range width {
			v := (float64(resOut[off+c]) - mean) * invStd * float64(weight[c])
			if bias != nil {
				v += float64(bias[c])
			}
			normOut[off+c] = float32(v)
		}
	}
	return resOut, normOut
}

func requireTypedTensorTB(tb testing.TB, dev *Device, dt DType, shape ...int64) *Tensor {
	tb.Helper()
	t, err := dev.NewTensorWithDType(shape, dt)
	if err != nil {
		tb.Fatalf("NewTensorWithDType(%v, %s): %v", shape, dt, err)
	}
	return t
}

func Test_Scope_MatMulBiasAct_ValidationAndCPUParity(t *testing.T) {
	var fb fakeBackend
	dev := newDevice(&fb, 1<<20)
	defer func() { _ = dev.Close() }()
	ctx := context.Background()

	aF32 := requireTensor(t, dev, 3, 4)
	bF32 := requireTensor(t, dev, 4, 5)
	bRTF32 := requireTensor(t, dev, 5, 4)
	biasF32 := requireTensor(t, dev, 5)
	biasBadShape := requireTensor(t, dev, 4)
	biasF16 := requireTypedTensorTB(t, dev, Float16, 5)
	dstF32 := requireTensor(t, dev, 3, 5)
	rank3 := requireTensor(t, dev, 1, 3, 4)
	uninit := requireTensor(t, dev, 3, 4)
	aI32 := requireTypedTensorTB(t, dev, Int32, 3, 4)

	requireError(t, aF32.Upload([]float32{
		0.5, -1.0, 0.25, 2.0,
		-0.75, 1.5, -0.5, 0.25,
		1.0, 0.0, -1.25, 0.75,
	}), nil)
	bVals := []float32{
		0.2, -0.4, 0.6, -0.1, 0.3,
		-0.5, 0.8, -0.2, 0.4, -0.6,
		0.7, 0.1, -0.9, 0.5, 0.2,
		-0.3, 0.2, 0.4, -0.8, 0.9,
	}
	requireError(t, bF32.Upload(bVals), nil)
	bRTVals := make([]float32, 5*4)
	for i := range 4 {
		for j := range 5 {
			bRTVals[j*4+i] = bVals[i*5+j]
		}
	}
	requireError(t, bRTF32.Upload(bRTVals), nil)
	biasVals := []float32{0.1, -0.2, 0.3, -0.4, 0.5}
	requireError(t, biasF32.Upload(biasVals), nil)
	requireError(t, biasBadShape.Upload([]float32{1, 2, 3, 4}), nil)
	requireError(t, biasF16.UploadBits(make([]uint16, 5)), nil)
	requireError(t, rank3.Upload(make([]float32, 12)), nil)
	requireError(t, aI32.UploadInt32(make([]int32, 12)), nil)

	// Validation cases
	valCases := []struct {
		name string
		run  func(s *Scope) error
		want error
	}{
		{"invalid activation", func(s *Scope) error { return s.MatMulBiasAct(aF32, bF32, biasF32, dstF32, MatMulActivation(99)) }, ErrInvalid},
		{"nil left", func(s *Scope) error { return s.MatMulBiasAct(nil, bF32, biasF32, dstF32, MatMulActivationGELU) }, ErrInvalid},
		{"rank3 left", func(s *Scope) error { return s.MatMulBiasAct(rank3, bF32, biasF32, dstF32, MatMulActivationGELU) }, ErrInvalid},
		{"int32 left", func(s *Scope) error { return s.MatMulBiasAct(aI32, bF32, biasF32, dstF32, MatMulActivationGELU) }, ErrInvalid},
		{"bias shape mismatch", func(s *Scope) error { return s.MatMulBiasAct(aF32, bF32, biasBadShape, dstF32, MatMulActivationGELU) }, ErrInvalid},
		{"bias dtype mismatch", func(s *Scope) error { return s.MatMulBiasAct(aF32, bF32, biasF16, dstF32, MatMulActivationGELU) }, ErrInvalid},
		{"uninit left", func(s *Scope) error { return s.MatMulBiasAct(uninit, bF32, biasF32, dstF32, MatMulActivationReLU) }, ErrUninitialized},
		{"alias dst==left", func(s *Scope) error {
			sq := requireTensor(t, dev, 4, 4)
			defer func() { _ = sq.Close() }()
			_ = sq.Upload(make([]float32, 16))
			return s.MatMulBiasAct(sq, sq, biasBadShape, sq, MatMulActivationReLU)
		}, ErrInvalid},
	}
	for _, tc := range valCases {
		t.Run(tc.name, func(t *testing.T) {
			sc := requireScope(t, dev)
			defer func() { _ = sc.Close() }()
			requireError(t, tc.run(sc), tc.want)
		})
	}

	// CPU parity across NN/NT, bias/no-bias, None/GELU/ReLU/GELUTanh
	aVals := []float32{
		0.5, -1.0, 0.25, 2.0,
		-0.75, 1.5, -0.5, 0.25,
		1.0, 0.0, -1.25, 0.75,
	}
	for _, transB := range []bool{false, true} {
		for _, withBias := range []bool{false, true} {
			for _, act := range []MatMulActivation{MatMulActivationNone, MatMulActivationGELU, MatMulActivationReLU, MatMulActivationGELUTanh} {
				if !withBias && act == MatMulActivationNone {
					continue
				}
				sc := requireScope(t, dev)
				var bTensor *Tensor
				if withBias {
					bTensor = biasF32
				}
				if transB {
					requireError(t, sc.MatMulRightTransposeBiasAct(aF32, bRTF32, bTensor, dstF32, act), nil)
				} else {
					requireError(t, sc.MatMulBiasAct(aF32, bF32, bTensor, dstF32, act), nil)
				}
				requireError(t, sc.Submit(ctx), nil)
				requireError(t, sc.Wait(ctx), nil)
				requireError(t, sc.Close(), nil)

				got := make([]float32, 3*5)
				requireError(t, dstF32.DownloadInto(got), nil)
				var refBias []float32
				if withBias {
					refBias = biasVals
				}
				var want []float32
				if transB {
					want = cpuRefMatMulBiasAct(aVals, bRTVals, refBias, 3, 5, 4, true, act)
				} else {
					want = cpuRefMatMulBiasAct(aVals, bVals, refBias, 3, 5, 4, false, act)
				}
				for i := range want {
					if diff := math.Abs(float64(got[i] - want[i])); diff > 1e-5 {
						t.Fatalf("transB=%v bias=%v act=%d idx=%d got=%v want=%v", transB, withBias, act, i, got[i], want[i])
					}
				}
			}
		}
	}
	if fb.matMulBiasActs.Load() == 0 {
		t.Fatal("expected fakeBackend.matMulBiasActs > 0")
	}
}

func Test_Scope_AddLayerNorm_ValidationAndCPUParity(t *testing.T) {
	var fb fakeBackend
	dev := newDevice(&fb, 1<<20)
	defer func() { _ = dev.Close() }()
	ctx := context.Background()

	const rows, width = 3, 8
	resF32 := requireTensor(t, dev, rows, width)
	xF32 := requireTensor(t, dev, rows, width)
	resOutF32 := requireTensor(t, dev, rows, width)
	normOutF32 := requireTensor(t, dev, rows, width)
	wF32 := requireTensor(t, dev, width)
	bF32 := requireTensor(t, dev, width)
	badShape := requireTensor(t, dev, rows, width-1)
	wBadShape := requireTensor(t, dev, width-1)
	resF16 := requireTypedTensorTB(t, dev, Float16, rows, width)
	wI32 := requireTypedTensorTB(t, dev, Int32, width)

	resVals := make([]float32, rows*width)
	xVals := make([]float32, rows*width)
	wVals := make([]float32, width)
	bVals := make([]float32, width)
	for i := range resVals {
		resVals[i] = float32((i%11)-5) * 0.2
		xVals[i] = float32((i%7)-3) * 0.15
	}
	for i := range wVals {
		wVals[i] = 0.8 + float32(i)*0.05
		bVals[i] = -0.2 + float32(i)*0.03
	}
	requireError(t, resF32.Upload(resVals), nil)
	requireError(t, xF32.Upload(xVals), nil)
	requireError(t, wF32.Upload(wVals), nil)
	requireError(t, bF32.Upload(bVals), nil)
	requireError(t, badShape.Upload(make([]float32, rows*(width-1))), nil)
	requireError(t, wBadShape.Upload(make([]float32, width-1)), nil)
	requireError(t, resF16.UploadBits(make([]uint16, rows*width)), nil)
	requireError(t, wI32.UploadInt32(make([]int32, width)), nil)

	valCases := []struct {
		name string
		run  func(s *Scope) error
		want error
	}{
		{"nil normOut", func(s *Scope) error { return s.AddLayerNorm(resOutF32, nil, resF32, xF32, wF32, bF32, 1e-5) }, ErrInvalid},
		{"nil weight", func(s *Scope) error { return s.AddLayerNorm(resOutF32, normOutF32, resF32, xF32, nil, bF32, 1e-5) }, ErrInvalid},
		{"bad eps zero", func(s *Scope) error { return s.AddLayerNorm(resOutF32, normOutF32, resF32, xF32, wF32, bF32, 0) }, ErrInvalid},
		{"bad eps nan", func(s *Scope) error {
			return s.AddLayerNorm(resOutF32, normOutF32, resF32, xF32, wF32, bF32, float32(math.NaN()))
		}, ErrInvalid},
		{"shape mismatch x", func(s *Scope) error { return s.AddLayerNorm(resOutF32, normOutF32, resF32, badShape, wF32, bF32, 1e-5) }, ErrInvalid},
		{"bias shape mismatch", func(s *Scope) error {
			return s.AddLayerNorm(resOutF32, normOutF32, resF32, xF32, wF32, wBadShape, 1e-5)
		}, ErrInvalid},
		{"dtype mismatch res", func(s *Scope) error { return s.AddLayerNorm(resOutF32, normOutF32, resF16, xF32, wF32, bF32, 1e-5) }, ErrInvalid},
		{"int32 weight", func(s *Scope) error { return s.AddLayerNorm(resOutF32, normOutF32, resF32, xF32, wI32, bF32, 1e-5) }, ErrInvalid},
		{"alias resOut==normOut", func(s *Scope) error { return s.AddLayerNorm(resOutF32, resOutF32, resF32, xF32, wF32, bF32, 1e-5) }, ErrInvalid},
		{"alias normOut==res", func(s *Scope) error { return s.AddLayerNorm(resOutF32, resF32, resF32, xF32, wF32, bF32, 1e-5) }, ErrInvalid},
		{"alias resOut==x", func(s *Scope) error { return s.AddLayerNorm(xF32, normOutF32, resF32, xF32, wF32, bF32, 1e-5) }, ErrInvalid},
	}
	for _, tc := range valCases {
		t.Run(tc.name, func(t *testing.T) {
			sc := requireScope(t, dev)
			defer func() { _ = sc.Close() }()
			requireError(t, tc.run(sc), tc.want)
		})
	}

	for _, mode := range []string{"oop_bias", "nil_resOut_bias", "inplace_nobias"} {
		t.Run(mode, func(t *testing.T) {
			requireError(t, resF32.Upload(resVals), nil)
			var ro *Tensor
			var bt *Tensor
			var refBias []float32
			switch mode {
			case "oop_bias":
				ro, bt, refBias = resOutF32, bF32, bVals
			case "nil_resOut_bias":
				ro, bt, refBias = nil, bF32, bVals
			case "inplace_nobias":
				ro, bt, refBias = resF32, nil, nil
			}
			sc := requireScope(t, dev)
			requireError(t, sc.AddLayerNorm(ro, normOutF32, resF32, xF32, wF32, bt, 1e-5), nil)
			requireError(t, sc.Submit(ctx), nil)
			requireError(t, sc.Wait(ctx), nil)
			requireError(t, sc.Close(), nil)

			wantRes, wantNorm := cpuRefAddLayerNorm(resVals, xVals, wVals, refBias, rows, width, 1e-5)
			gotNorm := make([]float32, rows*width)
			requireError(t, normOutF32.DownloadInto(gotNorm), nil)
			for i := range wantNorm {
				if diff := math.Abs(float64(gotNorm[i] - wantNorm[i])); diff > 1e-5 {
					t.Fatalf("norm[%d] got=%v want=%v", i, gotNorm[i], wantNorm[i])
				}
			}
			if ro != nil {
				gotRes := make([]float32, rows*width)
				requireError(t, ro.DownloadInto(gotRes), nil)
				for i := range wantRes {
					if diff := math.Abs(float64(gotRes[i] - wantRes[i])); diff > 1e-5 {
						t.Fatalf("res[%d] got=%v want=%v", i, gotRes[i], wantRes[i])
					}
				}
			}
		})
	}
	if fb.addLayerNorms.Load() == 0 {
		t.Fatal("expected fakeBackend.addLayerNorms > 0")
	}
}

func Test_Scope_FusedOps_AdditionalGuardsAndErrors(t *testing.T) {
	var fb fakeBackend
	dev := newDevice(&fb, 1<<20)
	defer func() { _ = dev.Close() }()
	ctx := context.Background()

	aF32 := requireTensor(t, dev, 3, 4)
	bF32 := requireTensor(t, dev, 4, 5)
	bBadShape := requireTensor(t, dev, 6, 5)
	bI32 := requireTypedTensorTB(t, dev, Int32, 4, 5)
	dstF32 := requireTensor(t, dev, 3, 5)
	dstF16 := requireTypedTensorTB(t, dev, Float16, 3, 5)
	aF16 := requireTypedTensorTB(t, dev, Float16, 3, 4)
	bF16 := requireTypedTensorTB(t, dev, Float16, 4, 5)
	biasF32 := requireTensor(t, dev, 5)
	biasF16 := requireTypedTensorTB(t, dev, Float16, 5)
	_ = aF32.Upload(make([]float32, 12))
	_ = bF32.Upload(make([]float32, 20))
	_ = bBadShape.Upload(make([]float32, 30))
	_ = bI32.UploadInt32(make([]int32, 20))
	_ = aF16.UploadBits(make([]uint16, 12))
	_ = bF16.UploadBits(make([]uint16, 20))
	_ = biasF32.Upload(make([]float32, 5))
	_ = biasF16.UploadBits(make([]uint16, 5))

	// Closed scope guards for both MatMulBiasAct and AddLayerNorm.
	closedSc := requireScope(t, dev)
	requireError(t, closedSc.Close(), nil)
	requireError(t, closedSc.MatMulBiasAct(aF32, bF32, biasF32, dstF32, MatMulActivation(99)), ErrClosed)
	requireError(t, closedSc.MatMulBiasAct(aF32, bF32, biasF32, dstF32, MatMulActivationGELU), ErrClosed)

	// MatMulBiasAct: bias==nil && act==None delegates cleanly to matMul.
	sc0 := requireScope(t, dev)
	requireError(t, sc0.MatMulBiasAct(aF32, bF32, nil, dstF32, MatMulActivationNone), nil)
	requireError(t, sc0.Submit(ctx), nil)
	requireError(t, sc0.Wait(ctx), nil)
	requireError(t, sc0.Close(), nil)

	// MatMulBiasAct dtype/shape error branches + encode error poisoning.
	for _, tc := range []struct {
		name string
		fn   func(*Scope) error
	}{
		{"f16_bad_right_dtype", func(s *Scope) error { return s.MatMulBiasAct(aF16, bF32, biasF16, dstF16, MatMulActivationGELU) }},
		{"f32_bad_right_dtype", func(s *Scope) error { return s.MatMulBiasAct(aF32, bI32, biasF32, dstF32, MatMulActivationGELU) }},
		{"f32_bad_dst_dtype", func(s *Scope) error { return s.MatMulBiasAct(aF32, bF32, biasF16, dstF16, MatMulActivationGELU) }},
		{"shape_mismatch_nn", func(s *Scope) error { return s.MatMulBiasAct(aF32, bBadShape, biasF32, dstF32, MatMulActivationGELU) }},
		{"shape_mismatch_nt", func(s *Scope) error {
			return s.MatMulRightTransposeBiasAct(aF32, bBadShape, biasF32, dstF32, MatMulActivationGELU)
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			sc := requireScope(t, dev)
			defer func() { _ = sc.Close() }()
			requireError(t, tc.fn(sc), ErrInvalid)
		})
	}

	// AddLayerNorm additional error branches: closed scope, nil-state resOut, int32 bias, uninit operands, lease upgrades.
	const rows, width = 2, 8
	res := requireTensor(t, dev, rows, width)
	x := requireTensor(t, dev, rows, width)
	resOut := requireTensor(t, dev, rows, width)
	normOut := requireTensor(t, dev, rows, width)
	uninitRes := requireTensor(t, dev, rows, width)
	uninitX := requireTensor(t, dev, rows, width)
	uninitW := requireTensor(t, dev, width)
	uninitB := requireTensor(t, dev, width)
	w := requireTensor(t, dev, width)
	b := requireTensor(t, dev, width)
	bI32LN := requireTypedTensorTB(t, dev, Int32, width)
	_ = res.Upload(make([]float32, rows*width))
	_ = x.Upload(make([]float32, rows*width))
	_ = w.Upload(make([]float32, width))
	_ = b.Upload(make([]float32, width))
	_ = bI32LN.UploadInt32(make([]int32, width))

	requireError(t, closedSc.AddLayerNorm(resOut, normOut, res, x, w, b, 1e-5), ErrClosed)

	// Closed/nil-state residualOut & int32 bias
	closedTensor := requireTensor(t, dev, rows, width)
	_ = closedTensor.Close()
	for _, tc := range []struct {
		name string
		fn   func(*Scope) error
		want error
	}{
		{"nil_state_resOut", func(s *Scope) error { return s.AddLayerNorm(&Tensor{}, normOut, res, x, w, b, 1e-5) }, ErrInvalid},
		{"closed_resOut", func(s *Scope) error { return s.AddLayerNorm(closedTensor, normOut, res, x, w, b, 1e-5) }, ErrClosed},
		{"closed_normOut", func(s *Scope) error { return s.AddLayerNorm(resOut, closedTensor, res, x, w, b, 1e-5) }, ErrClosed},
		{"int32_bias", func(s *Scope) error { return s.AddLayerNorm(resOut, normOut, res, x, w, bI32LN, 1e-5) }, ErrInvalid},
		{"uninit_res", func(s *Scope) error { return s.AddLayerNorm(resOut, normOut, uninitRes, x, w, b, 1e-5) }, ErrUninitialized},
		{"uninit_x", func(s *Scope) error { return s.AddLayerNorm(resOut, normOut, res, uninitX, w, b, 1e-5) }, ErrUninitialized},
		{"uninit_w", func(s *Scope) error { return s.AddLayerNorm(resOut, normOut, res, x, uninitW, b, 1e-5) }, ErrUninitialized},
		{"uninit_b", func(s *Scope) error { return s.AddLayerNorm(resOut, normOut, res, x, w, uninitB, 1e-5) }, ErrUninitialized},
	} {
		t.Run(tc.name, func(t *testing.T) {
			sc := requireScope(t, dev)
			defer func() { _ = sc.Close() }()
			requireError(t, tc.fn(sc), tc.want)
		})
	}

	// Read-then-write lease promotion inside a single scope for both resOut and normOut.
	scLease := requireScope(t, dev)
	requireError(t, scLease.Add(res, x, resOut), nil)
	requireError(t, scLease.Add(resOut, x, normOut), nil)
	// Now promote resOut & normOut from read -> write within the same scope via AddLayerNorm.
	requireError(t, scLease.AddLayerNorm(res, x, res, normOut, w, b, 1e-5), nil)
	requireError(t, scLease.Submit(ctx), nil)
	requireError(t, scLease.Wait(ctx), nil)
	requireError(t, scLease.Close(), nil)

	// Poisoning on backend encode errors.
	scErr1 := requireScope(t, dev)
	scErr1.state.commands.(*fakeCommandBuffer).encodeErr = ErrInvalid
	if err := scErr1.MatMulBiasAct(aF32, bF32, biasF32, dstF32, MatMulActivationGELU); err == nil {
		t.Fatal("expected matmulBiasAct encode error")
	}
	_ = scErr1.Close()
	scErr2 := requireScope(t, dev)
	scErr2.state.commands.(*fakeCommandBuffer).encodeErr = ErrInvalid
	if err := scErr2.AddLayerNorm(resOut, normOut, res, x, w, b, 1e-5); err == nil {
		t.Fatal("expected AddLayerNorm encode error")
	}
	_ = scErr2.Close()
}
