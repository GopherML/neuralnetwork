package gpu

import (
	"errors"
	"math"
	"testing"
)

func TestScopeQuantizeDequantizeResizeConvTransposeValidation(t *testing.T) {
	var (
		backend fakeBackend
		dev     = newDevice(&backend, ^uint64(0))
		other   = newDevice(&backend, ^uint64(0))

		f32Src    = requireTensor(t, dev, 2, 3, 4, 4)
		f32Dst    = requireTensor(t, dev, 2, 3, 4, 4)
		f16Src    = requireTensorWithDType(t, dev, Float16, 2, 3, 4, 4)
		f16Dst    = requireTensorWithDType(t, dev, Float16, 2, 3, 4, 4)
		bf16Src   = requireTensorWithDType(t, dev, BFloat16, 2, 3, 4, 4)
		bf16Dst   = requireTensorWithDType(t, dev, BFloat16, 2, 3, 4, 4)
		f32Uninit = requireTensor(t, dev, 2, 3, 4, 4)
		f32Other  = requireTensor(t, other, 2, 3, 4, 4)

		rOutF32  = requireTensor(t, dev, 2, 3, 8, 8)
		rOutF16  = requireTensorWithDType(t, dev, Float16, 2, 3, 8, 8)
		rOutBadC = requireTensor(t, dev, 2, 4, 8, 8)
		rOutBadN = requireTensor(t, dev, 1, 3, 8, 8)
		r2DF32   = requireTensor(t, dev, 4, 4)

		ctInF32     = requireTensor(t, dev, 2, 4, 3, 3)
		ctWeightF32 = requireTensor(t, dev, 4, 3, 3, 3)
		ctBiasF32   = requireTensor(t, dev, 6)
		ctDstF32    = requireTensor(t, dev, 2, 6, 6, 6)

		ctInF16     = requireTensorWithDType(t, dev, Float16, 2, 4, 3, 3)
		ctWeightF16 = requireTensorWithDType(t, dev, Float16, 4, 3, 3, 3)
		ctBiasF16   = requireTensorWithDType(t, dev, Float16, 6)
		ctDstF16    = requireTensorWithDType(t, dev, Float16, 2, 6, 6, 6)

		ctBiasBadLen = requireTensor(t, dev, 4)
		ctWeightBad0 = requireTensor(t, dev, 2, 3, 3, 3)
		ctWeightBad1 = requireTensor(t, dev, 4, 2, 3, 3)
		ctDstBadN    = requireTensor(t, dev, 1, 6, 6, 6)
		ctDstBadC    = requireTensor(t, dev, 2, 5, 6, 6)
	)

	requireError(t, f32Src.Upload(make([]float32, 2*3*4*4)), nil)
	requireError(t, f16Src.UploadFloat32As(make([]float32, 2*3*4*4)), nil)
	requireError(t, bf16Src.UploadFloat32As(make([]float32, 2*3*4*4)), nil)
	requireError(t, r2DF32.Upload(make([]float32, 16)), nil)
	requireError(t, ctInF32.Upload(make([]float32, 2*4*3*3)), nil)
	requireError(t, ctWeightF32.Upload(make([]float32, 4*3*3*3)), nil)
	requireError(t, ctBiasF32.Upload(make([]float32, 6)), nil)
	requireError(t, ctInF16.UploadFloat32As(make([]float32, 2*4*3*3)), nil)
	requireError(t, ctWeightF16.UploadFloat32As(make([]float32, 4*3*3*3)), nil)
	requireError(t, ctBiasF16.UploadFloat32As(make([]float32, 6)), nil)
	requireError(t, ctBiasBadLen.Upload(make([]float32, 4)), nil)
	requireError(t, ctWeightBad0.Upload(make([]float32, 2*3*3*3)), nil)
	requireError(t, ctWeightBad1.Upload(make([]float32, 4*2*3*3)), nil)

	validCfg := ConvTranspose2DConfig{
		StrideH:   2,
		StrideW:   2,
		PadTop:    1,
		PadBottom: 1,
		PadLeft:   1,
		PadRight:  1,
		DilationH: 1,
		DilationW: 1,
		Group:     2,
	}

	t.Run("valid_dispatches", func(t *testing.T) {
		var scope = requireScope(t, dev)
		requireError(t, scope.QuantizeDequantize(f32Dst, f32Src, 0.1, 0, -128, 127), nil)
		requireError(t, scope.QuantizeDequantize(f16Dst, f16Src, 0.25, 128, 0, 255), nil)
		requireError(t, scope.ResizeBilinear2D(rOutF32, f32Src, false), nil)
		requireError(t, scope.ResizeBilinear2D(rOutF16, f16Src, true), nil)
		requireError(t, scope.ResizeBicubic2D(rOutF32, f32Src, false, -0.75, false), nil)
		requireError(t, scope.ResizeBicubic2D(rOutF16, f16Src, true, -0.5, true), nil)
		requireError(t, scope.ConvTranspose2D(ctDstF32, ctInF32, ctWeightF32, ctBiasF32, validCfg), nil)
		requireError(t, scope.ConvTranspose2D(ctDstF16, ctInF16, ctWeightF16, nil, validCfg), nil)
		requireError(t, scope.ConvTranspose2D(ctDstF16, ctInF16, ctWeightF16, ctBiasF16, validCfg), nil)
		if err := scope.Close(); err != nil {
			t.Fatalf("scope.Close() = %v", err)
		}

		if got := backend.quantizeDequantizes.Load(); got != 2 {
			t.Fatalf("quantizeDequantizes = %d, want 2", got)
		}
		if got := backend.resizeBilinear2Ds.Load(); got != 2 {
			t.Fatalf("resizeBilinear2Ds = %d, want 2", got)
		}
		if got := backend.resizeBicubic2Ds.Load(); got != 2 {
			t.Fatalf("resizeBicubic2Ds = %d, want 2", got)
		}
		if got := backend.convTranspose2Ds.Load(); got != 3 {
			t.Fatalf("convTranspose2Ds = %d, want 3", got)
		}
	})

	type invalidCase struct {
		name    string
		wantErr error
		run     func(s *Scope) error
	}
	var cases = []invalidCase{
		// QuantizeDequantize
		{"qdq_nil_dst", ErrInvalid, func(s *Scope) error { return s.QuantizeDequantize(nil, f32Src, 1, 0, -128, 127) }},
		{"qdq_nil_src", ErrInvalid, func(s *Scope) error { return s.QuantizeDequantize(f32Dst, nil, 1, 0, -128, 127) }},
		{"qdq_dtype_mismatch", ErrInvalid, func(s *Scope) error { return s.QuantizeDequantize(f16Dst, f32Src, 1, 0, -128, 127) }},
		{"qdq_bf16", ErrInvalid, func(s *Scope) error { return s.QuantizeDequantize(bf16Dst, bf16Src, 1, 0, -128, 127) }},
		{"qdq_shape_mismatch", ErrInvalid, func(s *Scope) error { return s.QuantizeDequantize(rOutF32, f32Src, 1, 0, -128, 127) }},
		{"qdq_alias", ErrInvalid, func(s *Scope) error { return s.QuantizeDequantize(f32Src, f32Src, 1, 0, -128, 127) }},
		{"qdq_uninit_src", ErrUninitialized, func(s *Scope) error { return s.QuantizeDequantize(f32Dst, f32Uninit, 1, 0, -128, 127) }},
		{"qdq_other_dev", ErrInvalid, func(s *Scope) error { return s.QuantizeDequantize(f32Other, f32Src, 1, 0, -128, 127) }},
		{"qdq_scale_zero", ErrInvalid, func(s *Scope) error { return s.QuantizeDequantize(f32Dst, f32Src, 0, 0, -128, 127) }},
		{"qdq_scale_neg", ErrInvalid, func(s *Scope) error { return s.QuantizeDequantize(f32Dst, f32Src, -1, 0, -128, 127) }},
		{"qdq_scale_inf", ErrInvalid, func(s *Scope) error { return s.QuantizeDequantize(f32Dst, f32Src, float32(math.Inf(1)), 0, -128, 127) }},
		{"qdq_scale_nan", ErrInvalid, func(s *Scope) error { return s.QuantizeDequantize(f32Dst, f32Src, float32(math.NaN()), 0, -128, 127) }},
		{"qdq_zp_nan", ErrInvalid, func(s *Scope) error { return s.QuantizeDequantize(f32Dst, f32Src, 1, float32(math.NaN()), -128, 127) }},
		{"qdq_qmin_inf", ErrInvalid, func(s *Scope) error { return s.QuantizeDequantize(f32Dst, f32Src, 1, 0, float32(math.Inf(-1)), 127) }},
		{"qdq_qmax_inf", ErrInvalid, func(s *Scope) error { return s.QuantizeDequantize(f32Dst, f32Src, 1, 0, -128, float32(math.Inf(1))) }},
		{"qdq_qmin_gt_qmax", ErrInvalid, func(s *Scope) error { return s.QuantizeDequantize(f32Dst, f32Src, 1, 0, 10, 5) }},

		// ResizeBilinear2D
		{"bilinear_nil_dst", ErrInvalid, func(s *Scope) error { return s.ResizeBilinear2D(nil, f32Src, false) }},
		{"bilinear_nil_src", ErrInvalid, func(s *Scope) error { return s.ResizeBilinear2D(rOutF32, nil, false) }},
		{"bilinear_dtype_mismatch", ErrInvalid, func(s *Scope) error { return s.ResizeBilinear2D(rOutF16, f32Src, false) }},
		{"bilinear_bf16", ErrInvalid, func(s *Scope) error { return s.ResizeBilinear2D(bf16Dst, bf16Src, false) }},
		{"bilinear_alias", ErrInvalid, func(s *Scope) error { return s.ResizeBilinear2D(f32Src, f32Src, false) }},
		{"bilinear_rank2", ErrInvalid, func(s *Scope) error { return s.ResizeBilinear2D(r2DF32, r2DF32, false) }},
		{"bilinear_batch_mismatch", ErrInvalid, func(s *Scope) error { return s.ResizeBilinear2D(rOutBadN, f32Src, false) }},
		{"bilinear_channel_mismatch", ErrInvalid, func(s *Scope) error { return s.ResizeBilinear2D(rOutBadC, f32Src, false) }},

		// ResizeBicubic2D
		{"bicubic_nil_dst", ErrInvalid, func(s *Scope) error { return s.ResizeBicubic2D(nil, f32Src, false, -0.75, false) }},
		{"bicubic_nil_src", ErrInvalid, func(s *Scope) error { return s.ResizeBicubic2D(rOutF32, nil, false, -0.75, false) }},
		{"bicubic_dtype_mismatch", ErrInvalid, func(s *Scope) error { return s.ResizeBicubic2D(rOutF16, f32Src, false, -0.75, false) }},
		{"bicubic_bf16", ErrInvalid, func(s *Scope) error { return s.ResizeBicubic2D(bf16Dst, bf16Src, false, -0.75, false) }},
		{"bicubic_alias", ErrInvalid, func(s *Scope) error { return s.ResizeBicubic2D(f32Src, f32Src, false, -0.75, false) }},
		{"bicubic_rank2", ErrInvalid, func(s *Scope) error { return s.ResizeBicubic2D(r2DF32, r2DF32, false, -0.75, false) }},
		{"bicubic_channel_mismatch", ErrInvalid, func(s *Scope) error { return s.ResizeBicubic2D(rOutBadC, f32Src, false, -0.75, false) }},
		{"bicubic_coeff_nan", ErrInvalid, func(s *Scope) error { return s.ResizeBicubic2D(rOutF32, f32Src, false, float32(math.NaN()), false) }},
		{"bicubic_coeff_inf", ErrInvalid, func(s *Scope) error { return s.ResizeBicubic2D(rOutF32, f32Src, false, float32(math.Inf(1)), false) }},

		// ConvTranspose2D
		{"ct_nil_dst", ErrInvalid, func(s *Scope) error { return s.ConvTranspose2D(nil, ctInF32, ctWeightF32, ctBiasF32, validCfg) }},
		{"ct_nil_in", ErrInvalid, func(s *Scope) error { return s.ConvTranspose2D(ctDstF32, nil, ctWeightF32, ctBiasF32, validCfg) }},
		{"ct_nil_w", ErrInvalid, func(s *Scope) error { return s.ConvTranspose2D(ctDstF32, ctInF32, nil, ctBiasF32, validCfg) }},
		{"ct_dtype_mismatch_w", ErrInvalid, func(s *Scope) error { return s.ConvTranspose2D(ctDstF32, ctInF32, ctWeightF16, nil, validCfg) }},
		{"ct_dtype_mismatch_dst", ErrInvalid, func(s *Scope) error { return s.ConvTranspose2D(ctDstF16, ctInF32, ctWeightF32, nil, validCfg) }},
		{"ct_dtype_mismatch_bias", ErrInvalid, func(s *Scope) error { return s.ConvTranspose2D(ctDstF32, ctInF32, ctWeightF32, ctBiasF16, validCfg) }},
		{"ct_bf16", ErrInvalid, func(s *Scope) error { return s.ConvTranspose2D(bf16Dst, bf16Src, bf16Src, nil, validCfg) }},
		{"ct_rank2", ErrInvalid, func(s *Scope) error { return s.ConvTranspose2D(r2DF32, ctInF32, ctWeightF32, nil, validCfg) }},
		{"ct_bad_stride", ErrInvalid, func(s *Scope) error {
			cfg := validCfg
			cfg.StrideH = 0
			return s.ConvTranspose2D(ctDstF32, ctInF32, ctWeightF32, nil, cfg)
		}},
		{"ct_bad_dilation", ErrInvalid, func(s *Scope) error {
			cfg := validCfg
			cfg.DilationW = 0
			return s.ConvTranspose2D(ctDstF32, ctInF32, ctWeightF32, nil, cfg)
		}},
		{"ct_bad_group", ErrInvalid, func(s *Scope) error {
			cfg := validCfg
			cfg.Group = 0
			return s.ConvTranspose2D(ctDstF32, ctInF32, ctWeightF32, nil, cfg)
		}},
		{"ct_neg_pad", ErrInvalid, func(s *Scope) error {
			cfg := validCfg
			cfg.PadBottom = -1
			return s.ConvTranspose2D(ctDstF32, ctInF32, ctWeightF32, nil, cfg)
		}},
		{"ct_batch_mismatch", ErrInvalid, func(s *Scope) error { return s.ConvTranspose2D(ctDstBadN, ctInF32, ctWeightF32, nil, validCfg) }},
		{"ct_group_divisibility", ErrInvalid, func(s *Scope) error { return s.ConvTranspose2D(ctDstBadC, ctInF32, ctWeightF32, nil, validCfg) }},
		{"ct_weight_cin_mismatch", ErrInvalid, func(s *Scope) error { return s.ConvTranspose2D(ctDstF32, ctInF32, ctWeightBad0, nil, validCfg) }},
		{"ct_weight_cout_mismatch", ErrInvalid, func(s *Scope) error { return s.ConvTranspose2D(ctDstF32, ctInF32, ctWeightBad1, nil, validCfg) }},
		{"ct_bias_shape_mismatch", ErrInvalid, func(s *Scope) error { return s.ConvTranspose2D(ctDstF32, ctInF32, ctWeightF32, ctBiasBadLen, validCfg) }},
		{"ct_alias_in", ErrInvalid, func(s *Scope) error {
			cfg := ConvTranspose2DConfig{StrideH: 1, StrideW: 1, DilationH: 1, DilationW: 1, Group: 1}
			return s.ConvTranspose2D(f32Src, f32Src, f32Dst, nil, cfg)
		}},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var scope = requireScope(t, dev)
			defer func() { _ = scope.Close() }()
			if err := tc.run(scope); !errors.Is(err, tc.wantErr) {
				t.Fatalf("%s: err = %v, want %v", tc.name, err, tc.wantErr)
			}
		})
	}
}
