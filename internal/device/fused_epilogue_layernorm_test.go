package device

import (
	"errors"
	"math"
	"testing"
)

func Test_ScopeEncodeTensorAddLayerNorm_ValidationAndExecution(t *testing.T) {
	backend := newTestBackend()
	rt := newRuntime(backend)

	const (
		rows  uint32 = 2
		width uint32 = 8
	)
	f32Bytes := uint64(rows*width) * 4
	f16Bytes := uint64(rows*width) * 2
	wF32Bytes := uint64(width) * 4
	wF16Bytes := uint64(width) * 2

	newBuf := func(bytes uint64) *Buffer {
		t.Helper()
		b, err := rt.NewByteBuffer(bytes)
		if err != nil {
			t.Fatalf("NewByteBuffer(%d): %v", bytes, err)
		}
		return b
	}

	res := newBuf(f32Bytes)
	defer res.Release()
	x := newBuf(f32Bytes)
	defer x.Release()
	resOut := newBuf(f32Bytes)
	defer resOut.Release()
	normOut := newBuf(f32Bytes)
	defer normOut.Release()
	wF32 := newBuf(wF32Bytes)
	defer wF32.Release()
	bF32 := newBuf(wF32Bytes)
	defer bF32.Release()
	wF16 := newBuf(wF16Bytes)
	defer wF16.Release()
	bF16 := newBuf(wF16Bytes)
	defer bF16.Release()
	badLen := newBuf(f32Bytes + 4)
	defer badLen.Release()
	resF16 := newBuf(f16Bytes)
	defer resF16.Release()
	xF16 := newBuf(f16Bytes)
	defer xF16.Release()
	resOutF16 := newBuf(f16Bytes)
	defer resOutF16.Release()
	normOutF16 := newBuf(f16Bytes)
	defer normOutF16.Release()

	released := newBuf(f32Bytes)
	released.Release()

	// Valid F32 (OOP + bias, nil residualOut, in-place + no bias) and F16 + mixed F16 weight/bias.
	sc, err := rt.NewScope()
	if err != nil {
		t.Fatalf("NewScope: %v", err)
	}
	if err = sc.EncodeTensorAddLayerNorm(resOut, normOut, res, x, wF32, bF32, rows, width, 1e-5, 0, 0, false); err != nil {
		t.Fatalf("valid f32 oop: %v", err)
	}
	if err = sc.EncodeTensorAddLayerNorm(nil, normOut, res, x, wF16, bF16, rows, width, 1e-5, 1, 2, false); err != nil {
		t.Fatalf("valid f32 nil resOut mixed wb: %v", err)
	}
	if err = sc.EncodeTensorAddLayerNorm(res, normOut, res, x, wF32, nil, rows, width, 1e-5, 0, 0, false); err != nil {
		t.Fatalf("valid f32 inplace nobias: %v", err)
	}
	if err = sc.EncodeTensorAddLayerNorm(resOutF16, normOutF16, resF16, xF16, wF16, bF16, rows, width, 1e-5, 1, 1, true); err != nil {
		t.Fatalf("valid f16 oop: %v", err)
	}
	if err = sc.Commit(); err != nil {
		t.Fatalf("Commit: %v", err)
	}
	if err = sc.Wait(); err != nil {
		t.Fatalf("Wait: %v", err)
	}
	// Encoding on committed scope must fail.
	if err = sc.EncodeTensorAddLayerNorm(resOut, normOut, res, x, wF32, bF32, rows, width, 1e-5, 0, 0, false); err == nil {
		t.Fatal("expected error on committed scope")
	}
	_ = sc.Release()

	// Validation error branches
	errCases := []struct {
		name string
		call func(s *Scope) error
	}{
		{"released residualOut", func(s *Scope) error {
			return s.EncodeTensorAddLayerNorm(released, normOut, res, x, wF32, bF32, rows, width, 1e-5, 0, 0, false)
		}},
		{"nil normOut", func(s *Scope) error {
			return s.EncodeTensorAddLayerNorm(resOut, nil, res, x, wF32, bF32, rows, width, 1e-5, 0, 0, false)
		}},
		{"nil residual", func(s *Scope) error {
			return s.EncodeTensorAddLayerNorm(resOut, normOut, nil, x, wF32, bF32, rows, width, 1e-5, 0, 0, false)
		}},
		{"nil x", func(s *Scope) error {
			return s.EncodeTensorAddLayerNorm(resOut, normOut, res, nil, wF32, bF32, rows, width, 1e-5, 0, 0, false)
		}},
		{"nil weight", func(s *Scope) error {
			return s.EncodeTensorAddLayerNorm(resOut, normOut, res, x, nil, bF32, rows, width, 1e-5, 0, 0, false)
		}},
		{"released bias", func(s *Scope) error {
			return s.EncodeTensorAddLayerNorm(resOut, normOut, res, x, wF32, released, rows, width, 1e-5, 0, 0, false)
		}},
		{"alias normOut==residual", func(s *Scope) error {
			return s.EncodeTensorAddLayerNorm(resOut, res, res, x, wF32, bF32, rows, width, 1e-5, 0, 0, false)
		}},
		{"zero rows", func(s *Scope) error {
			return s.EncodeTensorAddLayerNorm(resOut, normOut, res, x, wF32, bF32, 0, width, 1e-5, 0, 0, false)
		}},
		{"bad epsilon", func(s *Scope) error {
			return s.EncodeTensorAddLayerNorm(resOut, normOut, res, x, wF32, bF32, rows, width, 0, 0, 0, false)
		}},
		{"bad weightDType", func(s *Scope) error {
			return s.EncodeTensorAddLayerNorm(resOut, normOut, res, x, wF32, bF32, rows, width, 1e-5, 3, 0, false)
		}},
		{"overflow uint32", func(s *Scope) error {
			return s.EncodeTensorAddLayerNorm(resOut, normOut, res, x, wF32, bF32, math.MaxUint32, 2, 1e-5, 0, 0, false)
		}},
		{"io len mismatch", func(s *Scope) error {
			return s.EncodeTensorAddLayerNorm(badLen, normOut, res, x, wF32, bF32, rows, width, 1e-5, 0, 0, false)
		}},
		{"weight len mismatch", func(s *Scope) error {
			return s.EncodeTensorAddLayerNorm(resOut, normOut, res, x, wF16, bF32, rows, width, 1e-5, 0, 0, false)
		}},
		{"bias len mismatch", func(s *Scope) error {
			return s.EncodeTensorAddLayerNorm(resOut, normOut, res, x, wF32, bF16, rows, width, 1e-5, 0, 0, false)
		}},
	}
	for _, tc := range errCases {
		t.Run(tc.name, func(t *testing.T) {
			s, err := rt.NewScope()
			if err != nil {
				t.Fatalf("NewScope: %v", err)
			}
			defer func() { _ = s.Release() }()
			if err = tc.call(s); err == nil {
				t.Fatalf("expected error for %s", tc.name)
			}
		})
	}

	// Backend encode error poisons scope.
	backend.encodeErr = errors.New("forced add_layernorm encode error")
	sFail, err := rt.NewScope()
	if err != nil {
		t.Fatalf("NewScope: %v", err)
	}
	defer func() { _ = sFail.Release() }()
	if err = sFail.EncodeTensorAddLayerNorm(resOut, normOut, res, x, wF32, bF32, rows, width, 1e-5, 0, 0, false); err == nil {
		t.Fatal("expected backend encode error")
	}
	backend.encodeErr = nil
}

func Test_ScopeEncodeTensorMatMulBiasAct_ValidationAndExecution(t *testing.T) {
	backend := newTestBackend()
	rt := newRuntime(backend)

	a, err := rt.NewBuffer(16)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Release()
	b, err := rt.NewBuffer(16)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Release()
	bias, err := rt.NewBuffer(4)
	if err != nil {
		t.Fatal(err)
	}
	defer bias.Release()
	dst, err := rt.NewBuffer(16)
	if err != nil {
		t.Fatal(err)
	}
	defer dst.Release()
	released, err := rt.NewBuffer(4)
	if err != nil {
		t.Fatal(err)
	}
	released.Release()

	sc, err := rt.NewScope()
	if err != nil {
		t.Fatal(err)
	}
	if err = sc.EncodeTensorMatMulBiasAct(a, b, bias, dst, 4, 4, 4, false, 0, 0, 0, 1); err != nil {
		t.Fatalf("valid NN bias GELU: %v", err)
	}
	if err = sc.EncodeTensorMatMulBiasAct(a, b, nil, dst, 4, 4, 4, true, 0, 0, 0, 2); err != nil {
		t.Fatalf("valid NT nobias ReLU: %v", err)
	}
	if err = sc.Commit(); err != nil {
		t.Fatal(err)
	}
	if err = sc.Wait(); err != nil {
		t.Fatal(err)
	}
	if err = sc.EncodeTensorMatMulBiasAct(a, b, bias, dst, 4, 4, 4, false, 0, 0, 0, 1); err == nil {
		t.Fatal("expected error on committed scope")
	}
	_ = sc.Release()

	errCases := []struct {
		name string
		call func(s *Scope) error
	}{
		{"nil left", func(s *Scope) error {
			return s.EncodeTensorMatMulBiasAct(nil, b, bias, dst, 4, 4, 4, false, 0, 0, 0, 1)
		}},
		{"nil right", func(s *Scope) error {
			return s.EncodeTensorMatMulBiasAct(a, nil, bias, dst, 4, 4, 4, false, 0, 0, 0, 1)
		}},
		{"nil dst", func(s *Scope) error { return s.EncodeTensorMatMulBiasAct(a, b, bias, nil, 4, 4, 4, false, 0, 0, 0, 1) }},
		{"released bias", func(s *Scope) error {
			return s.EncodeTensorMatMulBiasAct(a, b, released, dst, 4, 4, 4, false, 0, 0, 0, 1)
		}},
		{"dst==bias", func(s *Scope) error { return s.EncodeTensorMatMulBiasAct(a, b, dst, dst, 4, 4, 4, false, 0, 0, 0, 1) }},
		{"dst==left", func(s *Scope) error { return s.EncodeTensorMatMulBiasAct(a, b, bias, a, 4, 4, 4, false, 0, 0, 0, 1) }},
		{"zero m", func(s *Scope) error { return s.EncodeTensorMatMulBiasAct(a, b, bias, dst, 0, 4, 4, false, 0, 0, 0, 1) }},
		{"bad actType", func(s *Scope) error { return s.EncodeTensorMatMulBiasAct(a, b, bias, dst, 4, 4, 4, false, 0, 0, 0, 4) }},
	}
	for _, tc := range errCases {
		t.Run(tc.name, func(t *testing.T) {
			s, err := rt.NewScope()
			if err != nil {
				t.Fatal(err)
			}
			defer func() { _ = s.Release() }()
			if err = tc.call(s); err == nil {
				t.Fatalf("expected error for %s", tc.name)
			}
		})
	}

	backend.encodeErr = errors.New("forced matmul_bias_act error")
	sFail, err := rt.NewScope()
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = sFail.Release() }()
	if err = sFail.EncodeTensorMatMulBiasAct(a, b, bias, dst, 4, 4, 4, false, 0, 0, 0, 1); err == nil {
		t.Fatal("expected backend encode error")
	}
	backend.encodeErr = nil
}
