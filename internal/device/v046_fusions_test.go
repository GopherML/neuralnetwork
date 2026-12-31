package device

import (
	"errors"
	"math"
	"testing"
)

func Test_ScopeV046Fusions_ValidationAndExecution(t *testing.T) {
	backend := newTestBackend()
	rt := newRuntime(backend)

	newBuf := func(bytes uint64) *Buffer {
		t.Helper()
		b, err := rt.NewByteBuffer(bytes)
		if err != nil {
			t.Fatalf("NewByteBuffer(%d): %v", bytes, err)
		}
		return b
	}

	b1 := newBuf(256)
	defer b1.Release()
	b2 := newBuf(256)
	defer b2.Release()
	b3 := newBuf(256)
	defer b3.Release()
	b4 := newBuf(256)
	defer b4.Release()
	b5 := newBuf(256)
	defer b5.Release()
	b6 := newBuf(256)
	defer b6.Release()
	b7 := newBuf(256)
	defer b7.Release()
	released := newBuf(64)
	released.Release()

	// Happy paths on a single scope
	sc, err := rt.NewScope()
	if err != nil {
		t.Fatalf("NewScope: %v", err)
	}
	if err = sc.EncodeTensorChannelScaleResidualAdd(b1, b2, b3, b4, 2, 4, 0, false); err != nil {
		t.Fatalf("ChannelScaleResidualAdd: %v", err)
	}
	if err = sc.EncodeTensorChannelScaleAddLayerNorm(b1, b2, b3, b4, b5, b6, b7, 2, 4, 1e-5, 0, 0, 0, false); err != nil {
		t.Fatalf("ChannelScaleAddLayerNorm full: %v", err)
	}
	if err = sc.EncodeTensorChannelScaleAddLayerNorm(nil, b2, b3, b4, b5, b6, nil, 2, 4, 1e-5, 0, 0, 0, true); err != nil {
		t.Fatalf("ChannelScaleAddLayerNorm nil resOut/bias: %v", err)
	}
	if err = sc.EncodeTensorSplitQKVTranspose4D(b1, b2, b3, b4, b5, 1, 2, 2, 4, 0, false); err != nil {
		t.Fatalf("SplitQKVTranspose4D with bias: %v", err)
	}
	if err = sc.EncodeTensorSplitQKVTranspose4D(b1, nil, b3, b4, b5, 1, 2, 2, 4, 0, true); err != nil {
		t.Fatalf("SplitQKVTranspose4D no bias: %v", err)
	}
	gsSpec := GridSample2DWeightedReduceSpec{
		Batch: 1, Channels: 2, InH: 4, InW: 4, Queries: 2, Points: 2,
		GridScale: 2, GridBias: -1, TransposeOut: true,
	}
	if err = sc.EncodeTensorGridSample2DWeightedReduce(b1, b2, b3, b4, gsSpec); err != nil {
		t.Fatalf("GridSample2DWeightedReduce: %v", err)
	}
	if err = sc.EncodeTensorInverseSigmoidAddSigmoid(b1, b2, b3, 8, 1e-4, false); err != nil {
		t.Fatalf("InverseSigmoidAddSigmoid: %v", err)
	}
	bmmSpec := BatchedMatMulSpec{
		M: 2, N: 2, K: 2, TotalBatches: 1, Activation: 4,
	}
	if err = sc.EncodeTensorBatchedMatMulBiasAct(b1, b2, b3, b4, bmmSpec); err != nil {
		t.Fatalf("BatchedMatMulBiasAct with bias: %v", err)
	}
	if err = sc.EncodeTensorBatchedMatMulBiasAct(b1, b2, nil, b4, bmmSpec); err != nil {
		t.Fatalf("BatchedMatMulBiasAct no bias: %v", err)
	}
	if err = sc.Commit(); err != nil {
		t.Fatalf("Commit: %v", err)
	}
	if err = sc.Wait(); err != nil {
		t.Fatalf("Wait: %v", err)
	}
	// Committed scope rejections
	for name, callErr := range map[string]error{
		"CSRA":  sc.EncodeTensorChannelScaleResidualAdd(b1, b2, b3, b4, 2, 4, 0, false),
		"CSALN": sc.EncodeTensorChannelScaleAddLayerNorm(b1, b2, b3, b4, b5, b6, b7, 2, 4, 1e-5, 0, 0, 0, false),
		"SQKV":  sc.EncodeTensorSplitQKVTranspose4D(b1, b2, b3, b4, b5, 1, 2, 2, 4, 0, false),
		"GSWR":  sc.EncodeTensorGridSample2DWeightedReduce(b1, b2, b3, b4, gsSpec),
		"ISAS":  sc.EncodeTensorInverseSigmoidAddSigmoid(b1, b2, b3, 8, 1e-4, false),
		"BMMBA": sc.EncodeTensorBatchedMatMulBiasAct(b1, b2, b3, b4, bmmSpec),
	} {
		if callErr == nil {
			t.Fatalf("%s on committed scope should fail", name)
		}
	}
	_ = sc.Release()

	// Validation error branches
	errCases := []struct {
		name string
		call func(s *Scope) error
	}{
		{"csra_nil_res", func(s *Scope) error { return s.EncodeTensorChannelScaleResidualAdd(nil, b2, b3, b4, 2, 4, 0, false) }},
		{"csra_nil_x", func(s *Scope) error { return s.EncodeTensorChannelScaleResidualAdd(b1, nil, b3, b4, 2, 4, 0, false) }},
		{"csra_nil_scale", func(s *Scope) error { return s.EncodeTensorChannelScaleResidualAdd(b1, b2, nil, b4, 2, 4, 0, false) }},
		{"csra_nil_dst", func(s *Scope) error { return s.EncodeTensorChannelScaleResidualAdd(b1, b2, b3, nil, 2, 4, 0, false) }},
		{"csra_bad_dim", func(s *Scope) error { return s.EncodeTensorChannelScaleResidualAdd(b1, b2, b3, b4, 0, 4, 0, false) }},
		{"csra_bad_dt", func(s *Scope) error { return s.EncodeTensorChannelScaleResidualAdd(b1, b2, b3, b4, 2, 4, 3, false) }},

		{"csaln_rel_resout", func(s *Scope) error {
			return s.EncodeTensorChannelScaleAddLayerNorm(released, b2, b3, b4, b5, b6, b7, 2, 4, 1e-5, 0, 0, 0, false)
		}},
		{"csaln_nil_norm", func(s *Scope) error {
			return s.EncodeTensorChannelScaleAddLayerNorm(b1, nil, b3, b4, b5, b6, b7, 2, 4, 1e-5, 0, 0, 0, false)
		}},
		{"csaln_nil_res", func(s *Scope) error {
			return s.EncodeTensorChannelScaleAddLayerNorm(b1, b2, nil, b4, b5, b6, b7, 2, 4, 1e-5, 0, 0, 0, false)
		}},
		{"csaln_nil_x", func(s *Scope) error {
			return s.EncodeTensorChannelScaleAddLayerNorm(b1, b2, b3, nil, b5, b6, b7, 2, 4, 1e-5, 0, 0, 0, false)
		}},
		{"csaln_nil_scale", func(s *Scope) error {
			return s.EncodeTensorChannelScaleAddLayerNorm(b1, b2, b3, b4, nil, b6, b7, 2, 4, 1e-5, 0, 0, 0, false)
		}},
		{"csaln_nil_weight", func(s *Scope) error {
			return s.EncodeTensorChannelScaleAddLayerNorm(b1, b2, b3, b4, b5, nil, b7, 2, 4, 1e-5, 0, 0, 0, false)
		}},
		{"csaln_rel_bias", func(s *Scope) error {
			return s.EncodeTensorChannelScaleAddLayerNorm(b1, b2, b3, b4, b5, b6, released, 2, 4, 1e-5, 0, 0, 0, false)
		}},
		{"csaln_alias", func(s *Scope) error {
			return s.EncodeTensorChannelScaleAddLayerNorm(b1, b1, b3, b4, b5, b6, b7, 2, 4, 1e-5, 0, 0, 0, false)
		}},
		{"csaln_bad_eps", func(s *Scope) error {
			return s.EncodeTensorChannelScaleAddLayerNorm(b1, b2, b3, b4, b5, b6, b7, 2, 4, 0, 0, 0, 0, false)
		}},

		{"sqkv_nil_qkv", func(s *Scope) error {
			return s.EncodeTensorSplitQKVTranspose4D(nil, b2, b3, b4, b5, 1, 2, 2, 4, 0, false)
		}},
		{"sqkv_rel_bias", func(s *Scope) error {
			return s.EncodeTensorSplitQKVTranspose4D(b1, released, b3, b4, b5, 1, 2, 2, 4, 0, false)
		}},
		{"sqkv_nil_q", func(s *Scope) error {
			return s.EncodeTensorSplitQKVTranspose4D(b1, b2, nil, b4, b5, 1, 2, 2, 4, 0, false)
		}},
		{"sqkv_nil_k", func(s *Scope) error {
			return s.EncodeTensorSplitQKVTranspose4D(b1, b2, b3, nil, b5, 1, 2, 2, 4, 0, false)
		}},
		{"sqkv_nil_v", func(s *Scope) error {
			return s.EncodeTensorSplitQKVTranspose4D(b1, b2, b3, b4, nil, 1, 2, 2, 4, 0, false)
		}},
		{"sqkv_bad_dim", func(s *Scope) error {
			return s.EncodeTensorSplitQKVTranspose4D(b1, b2, b3, b4, b5, 0, 2, 2, 4, 0, false)
		}},

		{"gswr_nil_in", func(s *Scope) error { return s.EncodeTensorGridSample2DWeightedReduce(nil, b2, b3, b4, gsSpec) }},
		{"gswr_nil_grid", func(s *Scope) error { return s.EncodeTensorGridSample2DWeightedReduce(b1, nil, b3, b4, gsSpec) }},
		{"gswr_nil_wt", func(s *Scope) error { return s.EncodeTensorGridSample2DWeightedReduce(b1, b2, nil, b4, gsSpec) }},
		{"gswr_nil_dst", func(s *Scope) error { return s.EncodeTensorGridSample2DWeightedReduce(b1, b2, b3, nil, gsSpec) }},
		{"gswr_bad_spec", func(s *Scope) error {
			return s.EncodeTensorGridSample2DWeightedReduce(b1, b2, b3, b4, GridSample2DWeightedReduceSpec{})
		}},

		{"isas_nil_ref", func(s *Scope) error { return s.EncodeTensorInverseSigmoidAddSigmoid(nil, b2, b3, 8, 1e-4, false) }},
		{"isas_nil_delta", func(s *Scope) error { return s.EncodeTensorInverseSigmoidAddSigmoid(b1, nil, b3, 8, 1e-4, false) }},
		{"isas_nil_dst", func(s *Scope) error { return s.EncodeTensorInverseSigmoidAddSigmoid(b1, b2, nil, 8, 1e-4, false) }},
		{"isas_bad_eps", func(s *Scope) error {
			return s.EncodeTensorInverseSigmoidAddSigmoid(b1, b2, b3, 8, float32(math.NaN()), false)
		}},
		{"isas_zero_count", func(s *Scope) error { return s.EncodeTensorInverseSigmoidAddSigmoid(b1, b2, b3, 0, 1e-4, false) }},

		{"bmmba_nil_left", func(s *Scope) error { return s.EncodeTensorBatchedMatMulBiasAct(nil, b2, b3, b4, bmmSpec) }},
		{"bmmba_nil_right", func(s *Scope) error { return s.EncodeTensorBatchedMatMulBiasAct(b1, nil, b3, b4, bmmSpec) }},
		{"bmmba_nil_dst", func(s *Scope) error { return s.EncodeTensorBatchedMatMulBiasAct(b1, b2, b3, nil, bmmSpec) }},
		{"bmmba_rel_bias", func(s *Scope) error { return s.EncodeTensorBatchedMatMulBiasAct(b1, b2, released, b4, bmmSpec) }},
		{"bmmba_alias", func(s *Scope) error { return s.EncodeTensorBatchedMatMulBiasAct(b1, b2, b3, b1, bmmSpec) }},
		{"bmmba_bad_act", func(s *Scope) error {
			bad := bmmSpec
			bad.Activation = 5
			return s.EncodeTensorBatchedMatMulBiasAct(b1, b2, b3, b4, bad)
		}},
	}
	for _, tc := range errCases {
		t.Run(tc.name, func(t *testing.T) {
			s, sErr := rt.NewScope()
			if sErr != nil {
				t.Fatalf("NewScope: %v", sErr)
			}
			defer func() { _ = s.Release() }()
			if err = tc.call(s); err == nil {
				t.Fatalf("expected error for %s", tc.name)
			}
		})
	}

	// Backend encode error propagation poisons scope
	backend.encodeErr = errors.New("forced v046 encode error")
	for name, fn := range map[string]func(*Scope) error{
		"CSRA": func(s *Scope) error { return s.EncodeTensorChannelScaleResidualAdd(b1, b2, b3, b4, 2, 4, 0, false) },
		"CSALN": func(s *Scope) error {
			return s.EncodeTensorChannelScaleAddLayerNorm(b1, b2, b3, b4, b5, b6, b7, 2, 4, 1e-5, 0, 0, 0, false)
		},
		"SQKV": func(s *Scope) error {
			return s.EncodeTensorSplitQKVTranspose4D(b1, b2, b3, b4, b5, 1, 2, 2, 4, 0, false)
		},
		"GSWR":  func(s *Scope) error { return s.EncodeTensorGridSample2DWeightedReduce(b1, b2, b3, b4, gsSpec) },
		"ISAS":  func(s *Scope) error { return s.EncodeTensorInverseSigmoidAddSigmoid(b1, b2, b3, 8, 1e-4, false) },
		"BMMBA": func(s *Scope) error { return s.EncodeTensorBatchedMatMulBiasAct(b1, b2, b3, b4, bmmSpec) },
	} {
		s, sErr := rt.NewScope()
		if sErr != nil {
			t.Fatalf("NewScope: %v", sErr)
		}
		if err = fn(s); err == nil {
			t.Fatalf("%s expected forced backend encode error", name)
		}
		_ = s.Release()
	}
	backend.encodeErr = nil
}
