package gpu

import (
	"context"
	"errors"
	"math"
	"testing"
)

func Test_V046Fusions_FakeBackendAndValidation(t *testing.T) {
	ctx := context.Background()
	var fb fakeBackend
	dev := newDevice(&fb, 64<<20)
	defer func() { _ = dev.Close() }()

	// 1. MatMulBiasAct with MatMulActivationSiLU
	{
		a := mustFakeTensor(t, dev, Float32, []int64{2, 3}, []float32{1, -2, 0.5, -1, 3, 2})
		b := mustFakeTensor(t, dev, Float32, []int64{3, 2}, []float32{0.5, -0.5, 1, 2, -1, 0.25})
		bias := mustFakeTensor(t, dev, Float32, []int64{2}, []float32{0.1, -0.2})
		dst := mustFakeTensor(t, dev, Float32, []int64{2, 2}, nil)
		defer func() { _ = a.Close(); _ = b.Close(); _ = bias.Close(); _ = dst.Close() }()

		sc, err := dev.NewScope()
		requireError(t, err, nil)
		defer func() { _ = sc.Close() }()
		requireError(t, sc.MatMulBiasAct(a, b, bias, dst, MatMulActivationSiLU), nil)
		requireError(t, sc.Submit(ctx), nil)
		requireError(t, sc.Wait(ctx), nil)

		got := downloadFloat32(t, dst)
		for i, v := range got {
			if math.IsNaN(float64(v)) {
				t.Fatalf("MatMulBiasAct SiLU NaN at %d", i)
			}
		}
	}

	// 2. BatchedMatMulBiasAct & BatchedMatMulRightTransposeBiasAct
	{
		a := mustFakeTensor(t, dev, Float32, []int64{2, 2, 3}, []float32{
			1, 2, 3, 4, 5, 6,
			-1, 0.5, 2, 1, -2, 0.25,
		})
		b := mustFakeTensor(t, dev, Float32, []int64{2, 3, 2}, []float32{
			0.5, -0.5, 1, 2, -1, 0.25,
			1, 0, 0, 1, -0.5, 0.5,
		})
		bNT := mustFakeTensor(t, dev, Float32, []int64{2, 2, 3}, []float32{
			0.5, 1, -1, -0.5, 2, 0.25,
			1, 0, -0.5, 0, 1, 0.5,
		})
		bias := mustFakeTensor(t, dev, Float32, []int64{2}, []float32{0.1, -0.2})
		dst1 := mustFakeTensor(t, dev, Float32, []int64{2, 2, 2}, nil)
		dst2 := mustFakeTensor(t, dev, Float32, []int64{2, 2, 2}, nil)
		defer func() {
			_ = a.Close()
			_ = b.Close()
			_ = bNT.Close()
			_ = bias.Close()
			_ = dst1.Close()
			_ = dst2.Close()
		}()

		sc, err := dev.NewScope()
		requireError(t, err, nil)
		defer func() { _ = sc.Close() }()
		requireError(t, sc.BatchedMatMulBiasAct(a, b, bias, dst1, MatMulActivationSiLU), nil)
		requireError(t, sc.BatchedMatMulRightTransposeBiasAct(a, bNT, bias, dst2, MatMulActivationSiLU), nil)
		requireError(t, sc.Submit(ctx), nil)
		requireError(t, sc.Wait(ctx), nil)

		g1 := downloadFloat32(t, dst1)
		g2 := downloadFloat32(t, dst2)
		for i := range g1 {
			if math.Abs(float64(g1[i]-g2[i])) > 1e-5 {
				t.Fatalf("BatchedMatMulBiasAct NN vs NT mismatch at %d: %g vs %g", i, g1[i], g2[i])
			}
		}

		// Invalid activation & nil bias/none fallback
		scBad, err := dev.NewScope()
		requireError(t, err, nil)
		defer func() { _ = scBad.Close() }()
		if err := scBad.BatchedMatMulBiasAct(a, b, bias, dst1, MatMulActivation(99)); !errors.Is(err, ErrInvalid) {
			t.Fatalf("expected ErrInvalid for bad activation, got %v", err)
		}
		scNone, err := dev.NewScope()
		requireError(t, err, nil)
		defer func() { _ = scNone.Close() }()
		requireError(t, scNone.BatchedMatMulBiasAct(a, b, nil, dst1, MatMulActivationNone), nil)
		requireError(t, scNone.BatchedMatMulRightTransposeBiasAct(a, bNT, nil, dst2, MatMulActivationNone), nil)
		requireError(t, scNone.Submit(ctx), nil)
		requireError(t, scNone.Wait(ctx), nil)
	}

	// 3. ChannelScaleResidualAdd (out-of-place & in-place)
	{
		res := mustFakeTensor(t, dev, Float32, []int64{2, 4}, []float32{1, 2, 3, 4, 5, 6, 7, 8})
		x := mustFakeTensor(t, dev, Float32, []int64{2, 4}, []float32{0.5, -1, 2, 0.25, -2, 3, 0, 1})
		scale := mustFakeTensor(t, dev, Float32, []int64{4}, []float32{0.1, 0.2, 0.3, 0.4})
		dst := mustFakeTensor(t, dev, Float32, []int64{2, 4}, nil)
		defer func() { _ = res.Close(); _ = x.Close(); _ = scale.Close(); _ = dst.Close() }()

		sc, err := dev.NewScope()
		requireError(t, err, nil)
		defer func() { _ = sc.Close() }()
		requireError(t, sc.ChannelScaleResidualAdd(res, x, scale, dst), nil)
		requireError(t, sc.ChannelScaleResidualAdd(res, x, scale, res), nil)
		requireError(t, sc.Submit(ctx), nil)
		requireError(t, sc.Wait(ctx), nil)

		g1 := downloadFloat32(t, dst)
		g2 := downloadFloat32(t, res)
		for i := range g1 {
			if math.Abs(float64(g1[i]-g2[i])) > 1e-6 {
				t.Fatalf("ChannelScaleResidualAdd mismatch at %d: %g vs %g", i, g1[i], g2[i])
			}
		}

		// Validation errors
		badScale := mustFakeTensor(t, dev, Float32, []int64{3}, []float32{1, 2, 3})
		defer func() { _ = badScale.Close() }()
		scBad, err := dev.NewScope()
		requireError(t, err, nil)
		defer func() { _ = scBad.Close() }()
		if err := scBad.ChannelScaleResidualAdd(res, x, badScale, dst); !errors.Is(err, ErrInvalid) {
			t.Fatalf("expected ErrInvalid for bad scale shape, got %v", err)
		}
		scAlias, err := dev.NewScope()
		requireError(t, err, nil)
		defer func() { _ = scAlias.Close() }()
		if err := scAlias.ChannelScaleResidualAdd(res, x, scale, scale); !errors.Is(err, ErrInvalid) {
			t.Fatalf("expected ErrInvalid for dst==scale, got %v", err)
		}
	}

	// 4. ChannelScaleAddLayerNorm (with & without residualOut, with & without bias)
	{
		res := mustFakeTensor(t, dev, Float32, []int64{2, 4}, []float32{1, 2, 3, 4, -1, 0, 1, 2})
		x := mustFakeTensor(t, dev, Float32, []int64{2, 4}, []float32{0.5, -0.5, 1.5, -1.5, 2, -1, 0.5, 0.25})
		scale := mustFakeTensor(t, dev, Float32, []int64{4}, []float32{0.1, 0.2, 0.3, 0.4})
		weight := mustFakeTensor(t, dev, Float32, []int64{4}, []float32{1, 1.1, 0.9, 1.2})
		bias := mustFakeTensor(t, dev, Float32, []int64{4}, []float32{0.05, -0.05, 0.1, -0.1})
		resOut := mustFakeTensor(t, dev, Float32, []int64{2, 4}, nil)
		normOut := mustFakeTensor(t, dev, Float32, []int64{2, 4}, nil)
		normOut2 := mustFakeTensor(t, dev, Float32, []int64{2, 4}, nil)
		normOutNoBias := mustFakeTensor(t, dev, Float32, []int64{2, 4}, nil)
		defer func() {
			_ = res.Close()
			_ = x.Close()
			_ = scale.Close()
			_ = weight.Close()
			_ = bias.Close()
			_ = resOut.Close()
			_ = normOut.Close()
			_ = normOut2.Close()
			_ = normOutNoBias.Close()
		}()

		sc, err := dev.NewScope()
		requireError(t, err, nil)
		defer func() { _ = sc.Close() }()
		requireError(t, sc.ChannelScaleAddLayerNorm(resOut, normOut, res, x, scale, weight, bias, 1e-5), nil)
		requireError(t, sc.ChannelScaleAddLayerNorm(nil, normOut2, res, x, scale, weight, bias, 1e-5), nil)
		requireError(t, sc.ChannelScaleAddLayerNorm(nil, normOutNoBias, res, x, scale, weight, nil, 1e-5), nil)
		requireError(t, sc.Submit(ctx), nil)
		requireError(t, sc.Wait(ctx), nil)

		n1 := downloadFloat32(t, normOut)
		n2 := downloadFloat32(t, normOut2)
		for i := range n1 {
			if math.Abs(float64(n1[i]-n2[i])) > 1e-5 {
				t.Fatalf("ChannelScaleAddLayerNorm mismatch at %d: %g vs %g", i, n1[i], n2[i])
			}
		}

		scBad, err := dev.NewScope()
		requireError(t, err, nil)
		defer func() { _ = scBad.Close() }()
		if err := scBad.ChannelScaleAddLayerNorm(normOut, normOut, res, x, scale, weight, bias, 1e-5); !errors.Is(err, ErrInvalid) {
			t.Fatalf("expected ErrInvalid for resOut==normOut, got %v", err)
		}
	}

	// 5. SplitQKVTranspose4D (with & without bias, rank 2 & rank 3)
	{
		qkv := mustFakeTensor(t, dev, Float32, []int64{2, 3, 24}, makeSeqFloat32(2*3*24))
		bias := mustFakeTensor(t, dev, Float32, []int64{24}, makeSeqFloat32(24))
		q := mustFakeTensor(t, dev, Float32, []int64{2, 2, 3, 4}, nil)
		k := mustFakeTensor(t, dev, Float32, []int64{2, 2, 3, 4}, nil)
		v := mustFakeTensor(t, dev, Float32, []int64{2, 2, 3, 4}, nil)
		q2 := mustFakeTensor(t, dev, Float32, []int64{2, 2, 3, 4}, nil)
		k2 := mustFakeTensor(t, dev, Float32, []int64{2, 2, 3, 4}, nil)
		v2 := mustFakeTensor(t, dev, Float32, []int64{2, 2, 3, 4}, nil)
		defer func() {
			_ = qkv.Close()
			_ = bias.Close()
			_ = q.Close()
			_ = k.Close()
			_ = v.Close()
			_ = q2.Close()
			_ = k2.Close()
			_ = v2.Close()
		}()

		sc, err := dev.NewScope()
		requireError(t, err, nil)
		defer func() { _ = sc.Close() }()
		requireError(t, sc.SplitQKVTranspose4D(qkv, bias, q, k, v, 2), nil)
		requireError(t, sc.SplitQKVTranspose4D(qkv, nil, q2, k2, v2, 2), nil)
		requireError(t, sc.Submit(ctx), nil)
		requireError(t, sc.Wait(ctx), nil)

		qVals := downloadFloat32(t, q)
		if len(qVals) != 48 {
			t.Fatalf("unexpected Q len %d", len(qVals))
		}

		scBad, err := dev.NewScope()
		requireError(t, err, nil)
		defer func() { _ = scBad.Close() }()
		if err := scBad.SplitQKVTranspose4D(qkv, bias, q, k, v, 0); !errors.Is(err, ErrInvalid) {
			t.Fatalf("expected ErrInvalid for numHeads=0, got %v", err)
		}
	}

	// 6. ScaledDotProductAttentionTransposeOut (4D, 3D, 2D dst shapes)
	{
		q := mustFakeTensor(t, dev, Float32, []int64{1, 2, 4, 8}, makeSeqFloat32(64))
		k := mustFakeTensor(t, dev, Float32, []int64{1, 2, 4, 8}, makeSeqFloat32(64))
		v := mustFakeTensor(t, dev, Float32, []int64{1, 2, 4, 8}, makeSeqFloat32(64))
		dst4 := mustFakeTensor(t, dev, Float32, []int64{1, 4, 2, 8}, nil)
		dst3 := mustFakeTensor(t, dev, Float32, []int64{1, 4, 16}, nil)
		dst2 := mustFakeTensor(t, dev, Float32, []int64{4, 16}, nil)
		defer func() {
			_ = q.Close()
			_ = k.Close()
			_ = v.Close()
			_ = dst4.Close()
			_ = dst3.Close()
			_ = dst2.Close()
		}()

		sc, err := dev.NewScope()
		requireError(t, err, nil)
		defer func() { _ = sc.Close() }()
		requireError(t, sc.ScaledDotProductAttentionTransposeOut(q, k, v, nil, dst4, 0.25), nil)
		requireError(t, sc.ScaledDotProductAttentionTransposeOut(q, k, v, nil, dst3, 0.25), nil)
		requireError(t, sc.ScaledDotProductAttentionTransposeOut(q, k, v, nil, dst2, 0.25), nil)
		requireError(t, sc.Submit(ctx), nil)
		requireError(t, sc.Wait(ctx), nil)
	}

	// 7. GridSample2DWeightedReduce validation
	{
		in := mustFakeTensor(t, dev, Float32, []int64{2, 4, 6, 6}, makeSeqFloat32(2*4*6*6))
		grid := mustFakeTensor(t, dev, Float32, []int64{2, 5, 2, 2}, makeSeqFloat32(2*5*2*2))
		w := mustFakeTensor(t, dev, Float32, []int64{2, 1, 5, 2}, makeSeqFloat32(2*5*2))
		dst := mustFakeTensor(t, dev, Float32, []int64{2, 4, 5}, nil)
		dstT := mustFakeTensor(t, dev, Float32, []int64{1, 5, 8}, nil)
		defer func() { _ = in.Close(); _ = grid.Close(); _ = w.Close(); _ = dst.Close(); _ = dstT.Close() }()

		sc, err := dev.NewScope()
		requireError(t, err, nil)
		defer func() { _ = sc.Close() }()
		requireError(t, sc.GridSample2DWeightedReduce(in, grid, w, dst, GridSampleBilinear, GridSamplePadZeros, false, 2.0, -1.0, false), nil)
		requireError(t, sc.GridSample2DWeightedReduce(in, grid, w, dstT, GridSampleBilinear, GridSamplePadZeros, false, 2.0, -1.0, true), nil)
		requireError(t, sc.Submit(ctx), nil)
		requireError(t, sc.Wait(ctx), nil)

		scBad, err := dev.NewScope()
		requireError(t, err, nil)
		defer func() { _ = scBad.Close() }()
		if err := scBad.GridSample2DWeightedReduce(in, grid, w, dst, GridSampleMode(9), GridSamplePadZeros, false, 1, 0, false); !errors.Is(err, ErrInvalid) {
			t.Fatalf("expected ErrInvalid for bad mode, got %v", err)
		}
	}

	// 8. InverseSigmoidAddSigmoid (out-of-place & in-place + error handling)
	{
		ref := mustFakeTensor(t, dev, Float32, []int64{4}, []float32{0.1, 0.5, 0.9, 0.0})
		delta := mustFakeTensor(t, dev, Float32, []int64{4}, []float32{0.5, -0.5, 0.25, 1.0})
		dst := mustFakeTensor(t, dev, Float32, []int64{4}, nil)
		defer func() { _ = ref.Close(); _ = delta.Close(); _ = dst.Close() }()

		sc, err := dev.NewScope()
		requireError(t, err, nil)
		defer func() { _ = sc.Close() }()
		requireError(t, sc.InverseSigmoidAddSigmoid(ref, delta, dst, 1e-4), nil)
		requireError(t, sc.InverseSigmoidAddSigmoid(ref, delta, ref, 1e-4), nil)
		requireError(t, sc.Submit(ctx), nil)
		requireError(t, sc.Wait(ctx), nil)

		g1 := downloadFloat32(t, dst)
		g2 := downloadFloat32(t, ref)
		for i := range g1 {
			if math.Abs(float64(g1[i]-g2[i])) > 1e-6 {
				t.Fatalf("InverseSigmoidAddSigmoid mismatch at %d: %g vs %g", i, g1[i], g2[i])
			}
		}

		scBad, err := dev.NewScope()
		requireError(t, err, nil)
		defer func() { _ = scBad.Close() }()
		if err := scBad.InverseSigmoidAddSigmoid(ref, delta, dst, 0.5); !errors.Is(err, ErrInvalid) {
			t.Fatalf("expected ErrInvalid for eps=0.5, got %v", err)
		}
	}

	// 9. Conv2DActivationGELU validation on fake backend
	{
		in := mustFakeTensor(t, dev, Float32, []int64{1, 4, 4, 4}, makeSeqFloat32(64))
		w := mustFakeTensor(t, dev, Float32, []int64{4, 4, 3, 3}, makeSeqFloat32(144))
		b := mustFakeTensor(t, dev, Float32, []int64{4}, makeSeqFloat32(4))
		dst := mustFakeTensor(t, dev, Float32, []int64{1, 4, 4, 4}, nil)
		defer func() { _ = in.Close(); _ = w.Close(); _ = b.Close(); _ = dst.Close() }()
		cfg := Conv2DConfig{
			Strides:    [2]int64{1, 1},
			Pads:       [4]int64{1, 1, 1, 1},
			Dilations:  [2]int64{1, 1},
			Groups:     1,
			Activation: Conv2DActivationGELU,
		}
		sc, err := dev.NewScope()
		requireError(t, err, nil)
		defer func() { _ = sc.Close() }()
		requireError(t, sc.Conv2D(in, w, b, dst, cfg), nil)
		requireError(t, sc.Submit(ctx), nil)
		requireError(t, sc.Wait(ctx), nil)
	}
}

func makeSeqFloat32(n int) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = float32(((i*17)%29)-14) * 0.03
	}
	return out
}

func mustFakeTensor(t *testing.T, dev *Device, dt DType, shape []int64, vals []float32) *Tensor {
	t.Helper()
	ten, err := dev.NewTensorWithDType(shape, dt)
	requireError(t, err, nil)
	if vals != nil {
		requireError(t, ten.UploadFloat32As(vals), nil)
	}
	return ten
}

func downloadFloat32(t *testing.T, ten *Tensor) []float32 {
	t.Helper()
	n := int64(1)
	for _, d := range ten.Shape() {
		n *= d
	}
	out := make([]float32, n)
	requireError(t, ten.DownloadFloat32Into(out), nil)
	return out
}

func Test_V046Fusions_ScopeValidationExhaustive(t *testing.T) {
	var fb fakeBackend
	dev := newDevice(&fb, 64<<20)
	defer func() { _ = dev.Close() }()

	// Helper tensors
	t1D := mustFakeTensor(t, dev, Float32, []int64{4}, makeSeqFloat32(4))
	t2D := mustFakeTensor(t, dev, Float32, []int64{2, 4}, makeSeqFloat32(8))
	t2DBad := mustFakeTensor(t, dev, Float32, []int64{3, 4}, makeSeqFloat32(12))
	t2DI32, err := dev.NewInt32([]int64{2, 4})
	requireError(t, err, nil)
	t1DI32, err := dev.NewInt32([]int64{4})
	requireError(t, err, nil)
	t2DF16 := mustFakeTensor(t, dev, Float16, []int64{2, 4}, makeSeqFloat32(8))
	t1DF16 := mustFakeTensor(t, dev, Float16, []int64{4}, makeSeqFloat32(4))
	t3DF32 := mustFakeTensor(t, dev, Float32, []int64{2, 2, 4}, makeSeqFloat32(16))
	t3DF16 := mustFakeTensor(t, dev, Float16, []int64{2, 2, 4}, makeSeqFloat32(16))
	t3DBadK := mustFakeTensor(t, dev, Float32, []int64{2, 3, 4}, makeSeqFloat32(24))
	t3DBadOut := mustFakeTensor(t, dev, Float32, []int64{2, 2, 5}, makeSeqFloat32(20))
	t4D := mustFakeTensor(t, dev, Float32, []int64{1, 2, 4, 4}, makeSeqFloat32(32))
	t4DF16 := mustFakeTensor(t, dev, Float16, []int64{1, 2, 4, 4}, makeSeqFloat32(32))
	t4DBad := mustFakeTensor(t, dev, Float32, []int64{1, 3, 4, 4}, makeSeqFloat32(48))
	tMaskBad := mustFakeTensor(t, dev, Float32, []int64{2, 3, 3, 3}, makeSeqFloat32(54))
	tQKV := mustFakeTensor(t, dev, Float32, []int64{1, 4, 24}, makeSeqFloat32(96))
	tQKVBad := mustFakeTensor(t, dev, Float32, []int64{1, 4, 25}, makeSeqFloat32(100))
	tQKV1D := mustFakeTensor(t, dev, Float32, []int64{24}, makeSeqFloat32(24))
	tQ := mustFakeTensor(t, dev, Float32, []int64{1, 2, 4, 4}, nil)
	tK := mustFakeTensor(t, dev, Float32, []int64{1, 2, 4, 4}, nil)
	tV := mustFakeTensor(t, dev, Float32, []int64{1, 2, 4, 4}, nil)
	tGSIn := mustFakeTensor(t, dev, Float32, []int64{2, 4, 4, 4}, makeSeqFloat32(128))
	tGSGrid := mustFakeTensor(t, dev, Float32, []int64{2, 3, 2, 2}, makeSeqFloat32(24))
	tGSWt := mustFakeTensor(t, dev, Float32, []int64{2, 1, 3, 2}, makeSeqFloat32(12))
	tGSDst := mustFakeTensor(t, dev, Float32, []int64{2, 4, 3}, nil)
	defer func() {
		for _, ten := range []*Tensor{
			t1D, t2D, t2DBad, t2DI32, t1DI32, t2DF16, t1DF16, t3DF32, t3DF16, t3DBadK, t3DBadOut,
			t4D, t4DF16, t4DBad, tMaskBad, tQKV, tQKVBad, tQKV1D, tQ, tK, tV, tGSIn, tGSGrid, tGSWt, tGSDst,
		} {
			_ = ten.Close()
		}
	}()

	checkErr := func(name string, fn func(s *Scope) error) {
		t.Helper()
		sc, sErr := dev.NewScope()
		requireError(t, sErr, nil)
		defer func() { _ = sc.Close() }()
		if got := fn(sc); got == nil {
			t.Fatalf("%s: expected error, got nil", name)
		}
	}

	// Closed scope rejections
	closedSc, err := dev.NewScope()
	requireError(t, err, nil)
	requireError(t, closedSc.Close(), nil)
	for name, got := range map[string]error{
		"closed_BMMBA": closedSc.BatchedMatMulBiasAct(t3DF32, t3DF32, t1D, t3DF32, MatMulActivationReLU),
		"closed_CSRA":  closedSc.ChannelScaleResidualAdd(t2D, t2D, t1D, t2D),
		"closed_CSALN": closedSc.ChannelScaleAddLayerNorm(t2D, t2D, t2D, t2D, t1D, t1D, t1D, 1e-5),
		"closed_SQKV":  closedSc.SplitQKVTranspose4D(tQKV, tQKV1D, tQ, tK, tV, 2),
		"closed_GSWR":  closedSc.GridSample2DWeightedReduce(tGSIn, tGSGrid, tGSWt, tGSDst, GridSampleBilinear, GridSamplePadZeros, false, 1, 0, false),
		"closed_ISAS":  closedSc.InverseSigmoidAddSigmoid(t2D, t2D, t2D, 1e-4),
		"closed_SDPAT": closedSc.ScaledDotProductAttentionTransposeOut(t4D, t4D, t4D, nil, t4D, 0.5),
	} {
		if got == nil {
			t.Fatalf("%s: expected error on closed scope", name)
		}
	}

	// BatchedMatMulBiasAct validation errors
	checkErr("bmm_nil", func(s *Scope) error { return s.BatchedMatMulBiasAct(nil, t3DF32, t1D, t3DF32, MatMulActivationReLU) })
	checkErr("bmm_rank1", func(s *Scope) error { return s.BatchedMatMulBiasAct(t1D, t1D, t1D, t1D, MatMulActivationReLU) })
	checkErr("bmm_bad_left_dt", func(s *Scope) error { return s.BatchedMatMulBiasAct(t2DI32, t2D, t1D, t2D, MatMulActivationReLU) })
	checkErr("bmm_f16_bad_right", func(s *Scope) error {
		return s.BatchedMatMulBiasAct(t3DF16, t3DF32, t1DF16, t3DF16, MatMulActivationReLU)
	})
	checkErr("bmm_f32_bad_right", func(s *Scope) error { return s.BatchedMatMulBiasAct(t2D, t2DI32, t1D, t2D, MatMulActivationReLU) })
	checkErr("bmm_f32_bad_dst", func(s *Scope) error {
		return s.BatchedMatMulBiasAct(t3DF32, t3DF32, t1DF16, t3DF16, MatMulActivationReLU)
	})
	checkErr("bmm_bad_k", func(s *Scope) error {
		return s.BatchedMatMulBiasAct(t3DF32, t3DBadK, t1D, t3DF32, MatMulActivationReLU)
	})
	checkErr("bmm_bad_dst_shape", func(s *Scope) error {
		r := mustFakeTensor(t, dev, Float32, []int64{2, 4, 2}, nil)
		defer func() { _ = r.Close() }()
		return s.BatchedMatMulBiasAct(t3DF32, r, nil, t3DBadOut, MatMulActivationReLU)
	})
	checkErr("bmm_bad_bias_dt", func(s *Scope) error {
		r := mustFakeTensor(t, dev, Float32, []int64{2, 4, 4}, nil)
		defer func() { _ = r.Close() }()
		return s.BatchedMatMulBiasAct(t3DF32, r, t1DF16, t3DF32, MatMulActivationReLU)
	})
	checkErr("bmm_alias", func(s *Scope) error {
		r := mustFakeTensor(t, dev, Float32, []int64{2, 4, 4}, nil)
		defer func() { _ = r.Close() }()
		return s.BatchedMatMulBiasAct(t3DF32, r, t1D, t3DF32, MatMulActivationReLU)
	})

	// ScaledDotProductAttention & TransposeOut validation errors
	checkErr("sdpa_std", func(s *Scope) error { return s.ScaledDotProductAttention(t4D, t4D, t4D, nil, t4DBad, 0.5) })
	checkErr("sdpa_nil_dst", func(s *Scope) error { return s.ScaledDotProductAttentionTransposeOut(t4D, t4D, t4D, nil, nil, 0.5) })
	checkErr("sdpa_rank_bad", func(s *Scope) error { return s.ScaledDotProductAttentionTransposeOut(t3DF32, t4D, t4D, nil, t4D, 0.5) })
	checkErr("sdpa_dtype_bad", func(s *Scope) error { return s.ScaledDotProductAttentionTransposeOut(t4D, t4DF16, t4D, nil, t4D, 0.5) })
	checkErr("sdpa_shape_bad", func(s *Scope) error { return s.ScaledDotProductAttentionTransposeOut(t4D, t4D, t4D, nil, t4DBad, 0.5) })
	checkErr("sdpa_scale_bad", func(s *Scope) error {
		dst := mustFakeTensor(t, dev, Float32, []int64{1, 4, 2, 4}, nil)
		defer func() { _ = dst.Close() }()
		return s.ScaledDotProductAttentionTransposeOut(t4D, t4D, t4D, nil, dst, float32(math.NaN()))
	})
	checkErr("sdpa_mask_dt", func(s *Scope) error {
		dst := mustFakeTensor(t, dev, Float32, []int64{1, 4, 2, 4}, nil)
		defer func() { _ = dst.Close() }()
		return s.ScaledDotProductAttentionTransposeOut(t4D, t4D, t4D, t4DF16, dst, 0.5)
	})
	checkErr("sdpa_mask_shape", func(s *Scope) error {
		dst := mustFakeTensor(t, dev, Float32, []int64{1, 4, 2, 4}, nil)
		defer func() { _ = dst.Close() }()
		return s.ScaledDotProductAttentionTransposeOut(t4D, t4D, t4D, tMaskBad, dst, 0.5)
	})

	// ChannelScaleResidualAdd validation errors
	checkErr("csra_nil", func(s *Scope) error { return s.ChannelScaleResidualAdd(nil, t2D, t1D, t2D) })
	checkErr("csra_dt_mismatch", func(s *Scope) error { return s.ChannelScaleResidualAdd(t2D, t2DF16, t1D, t2D) })
	checkErr("csra_scale_dt", func(s *Scope) error { return s.ChannelScaleResidualAdd(t2D, t2D, t1DI32, t2D) })
	checkErr("csra_shape_mismatch", func(s *Scope) error { return s.ChannelScaleResidualAdd(t2D, t2DBad, t1D, t2D) })

	// ChannelScaleAddLayerNorm validation errors
	checkErr("csaln_nil", func(s *Scope) error { return s.ChannelScaleAddLayerNorm(nil, nil, t2D, t2D, t1D, t1D, t1D, 1e-5) })
	checkErr("csaln_dt_mismatch", func(s *Scope) error { return s.ChannelScaleAddLayerNorm(nil, t2DF16, t2D, t2D, t1D, t1D, t1D, 1e-5) })
	checkErr("csaln_resout_dt", func(s *Scope) error { return s.ChannelScaleAddLayerNorm(t2DF16, t2D, t2D, t2D, t1D, t1D, t1D, 1e-5) })
	checkErr("csaln_scale_dt", func(s *Scope) error { return s.ChannelScaleAddLayerNorm(nil, t2D, t2D, t2D, t1DI32, t1D, t1D, 1e-5) })
	checkErr("csaln_weight_dt", func(s *Scope) error { return s.ChannelScaleAddLayerNorm(nil, t2D, t2D, t2D, t1D, t1DI32, t1D, 1e-5) })
	checkErr("csaln_bias_dt", func(s *Scope) error { return s.ChannelScaleAddLayerNorm(nil, t2D, t2D, t2D, t1D, t1D, t1DI32, 1e-5) })
	checkErr("csaln_eps_bad", func(s *Scope) error { return s.ChannelScaleAddLayerNorm(nil, t2D, t2D, t2D, t1D, t1D, t1D, 0) })
	checkErr("csaln_shape_mismatch", func(s *Scope) error { return s.ChannelScaleAddLayerNorm(nil, t2DBad, t2D, t2D, t1D, t1D, t1D, 1e-5) })

	// SplitQKVTranspose4D validation errors
	checkErr("sqkv_nil", func(s *Scope) error { return s.SplitQKVTranspose4D(nil, tQKV1D, tQ, tK, tV, 2) })
	checkErr("sqkv_rank1", func(s *Scope) error { return s.SplitQKVTranspose4D(tQKV1D, tQKV1D, tQ, tK, tV, 2) })
	checkErr("sqkv_dt_bad", func(s *Scope) error { return s.SplitQKVTranspose4D(tQKV, t1DI32, tQ, tK, tV, 2) })
	checkErr("sqkv_not_div3h", func(s *Scope) error { return s.SplitQKVTranspose4D(tQKVBad, nil, tQ, tK, tV, 2) })
	checkErr("sqkv_bad_bias_len", func(s *Scope) error { return s.SplitQKVTranspose4D(tQKV, t1D, tQ, tK, tV, 2) })
	checkErr("sqkv_bad_q_shape", func(s *Scope) error { return s.SplitQKVTranspose4D(tQKV, tQKV1D, t4DBad, tK, tV, 2) })
	checkErr("sqkv_alias", func(s *Scope) error { return s.SplitQKVTranspose4D(tQKV, tQKV1D, tQ, tQ, tV, 2) })

	// GridSample2DWeightedReduce validation errors
	checkErr("gswr_nil", func(s *Scope) error {
		return s.GridSample2DWeightedReduce(nil, tGSGrid, tGSWt, tGSDst, GridSampleBilinear, GridSamplePadZeros, false, 1, 0, false)
	})
	checkErr("gswr_dt_bad", func(s *Scope) error {
		return s.GridSample2DWeightedReduce(tGSIn, t4DF16, tGSWt, tGSDst, GridSampleBilinear, GridSamplePadZeros, false, 1, 0, false)
	})
	checkErr("gswr_pad_bad", func(s *Scope) error {
		return s.GridSample2DWeightedReduce(tGSIn, tGSGrid, tGSWt, tGSDst, GridSampleBilinear, GridSamplePaddingMode(9), false, 1, 0, false)
	})
	checkErr("gswr_rank_bad", func(s *Scope) error {
		return s.GridSample2DWeightedReduce(t2D, tGSGrid, tGSWt, tGSDst, GridSampleBilinear, GridSamplePadZeros, false, 1, 0, false)
	})
	checkErr("gswr_bad_dst_shape", func(s *Scope) error {
		return s.GridSample2DWeightedReduce(tGSIn, tGSGrid, tGSWt, t2D, GridSampleBilinear, GridSamplePadZeros, false, 1, 0, false)
	})
	checkErr("gswr_bad_dst_tr_shape", func(s *Scope) error {
		return s.GridSample2DWeightedReduce(tGSIn, tGSGrid, tGSWt, t2D, GridSampleBilinear, GridSamplePadZeros, false, 1, 0, true)
	})

	// InverseSigmoidAddSigmoid validation errors
	checkErr("isas_nil", func(s *Scope) error { return s.InverseSigmoidAddSigmoid(nil, t2D, t2D, 1e-4) })
	checkErr("isas_dt_bad", func(s *Scope) error { return s.InverseSigmoidAddSigmoid(t2D, t2DF16, t2D, 1e-4) })
	checkErr("isas_shape_bad", func(s *Scope) error { return s.InverseSigmoidAddSigmoid(t2D, t2DBad, t2D, 1e-4) })
	checkErr("isas_eps_zero", func(s *Scope) error { return s.InverseSigmoidAddSigmoid(t2D, t2D, t2D, 0) })
}
