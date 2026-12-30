//go:build darwin && cgo && metal && !purego

package device

import "testing"

func Test_MetalBackend_AddLayerNormAndMatMulBiasActDirect(t *testing.T) {
	rt := requireMetalRuntime(t)
	mb, ok := rt.backend.(*metalBackend)
	if !ok {
		t.Fatalf("backend type = %T, want *metalBackend", rt.backend)
	}

	// Direct nil/invalid handle guards on metalBackend.
	if err := mb.encodeTensorAddLayerNorm(nil, nil, nil, nil, nil, nil, nil, 1, 4, 1e-5, 0, 0, false); err == nil {
		t.Fatal("expected error for nil scope in encodeTensorAddLayerNorm")
	}
	if err := mb.encodeMatMulBiasAct(nil, nil, nil, nil, nil, 1, 4, 4, false, 0, 0, 0, 1); err == nil {
		t.Fatal("expected error for nil scope in encodeMatMulBiasAct")
	}

	// Execute live Metal AddLayerNorm (F32 & F16, with/without resOut, with/without bias)
	// and MatMulBiasAct (F32/W16A32/BF16/F16/F16->F32, NN/NT, with/without bias, acts 0..3).
	const (
		m, n, k uint32 = 8, 16, 16
	)
	newBuf := func(bytes uint64) *Buffer {
		t.Helper()
		b, err := rt.NewByteBuffer(bytes)
		if err != nil {
			t.Fatalf("NewByteBuffer(%d): %v", bytes, err)
		}
		return b
	}

	aF32 := newBuf(uint64(m*k) * 4)
	defer aF32.Release()
	bF32 := newBuf(uint64(k*n) * 4)
	defer bF32.Release()
	biasF32 := newBuf(uint64(n) * 4)
	defer biasF32.Release()
	cF32 := newBuf(uint64(m*n) * 4)
	defer cF32.Release()

	aF16 := newBuf(uint64(m*k) * 2)
	defer aF16.Release()
	bF16 := newBuf(uint64(k*n) * 2)
	defer bF16.Release()
	biasF16 := newBuf(uint64(n) * 2)
	defer biasF16.Release()
	cF16 := newBuf(uint64(m*n) * 2)
	defer cF16.Release()

	resF32 := newBuf(uint64(m*n) * 4)
	defer resF32.Release()
	resOutF32 := newBuf(uint64(m*n) * 4)
	defer resOutF32.Release()
	normOutF32 := newBuf(uint64(m*n) * 4)
	defer normOutF32.Release()

	resF16 := newBuf(uint64(m*n) * 2)
	defer resF16.Release()
	resOutF16 := newBuf(uint64(m*n) * 2)
	defer resOutF16.Release()
	normOutF16 := newBuf(uint64(m*n) * 2)
	defer normOutF16.Release()

	sc, err := rt.NewScope()
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = sc.Release() }()

	// Check invalid buffer handle errors on real scope.
	if err = mb.encodeTensorAddLayerNorm(sc.handle, nil, nil, nil, nil, nil, nil, m, n, 1e-5, 0, 0, false); err == nil {
		t.Fatal("expected invalid buffer handle error in encodeTensorAddLayerNorm")
	}
	if err = mb.encodeMatMulBiasAct(sc.handle, nil, nil, nil, nil, m, n, k, false, 0, 0, 0, 1); err == nil {
		t.Fatal("expected invalid buffer handle error in encodeMatMulBiasAct")
	}

	// Valid Metal dispatches across dtype/transpose/act matrix.
	for _, transB := range []bool{false, true} {
		for _, act := range []uint32{0, 1, 2, 3} {
			if err = sc.EncodeTensorMatMulBiasAct(aF32, bF32, biasF32, cF32, m, n, k, transB, 0, 0, 0, act); err != nil {
				t.Fatalf("F32 transB=%v act=%d: %v", transB, act, err)
			}
			if err = sc.EncodeTensorMatMulBiasAct(aF32, bF16, biasF32, cF32, m, n, k, transB, 0, 1, 0, act); err != nil {
				t.Fatalf("W16A32 transB=%v act=%d: %v", transB, act, err)
			}
			if err = sc.EncodeTensorMatMulBiasAct(aF32, bF16, nil, cF32, m, n, k, transB, 0, 2, 0, act); err != nil {
				t.Fatalf("BF16 transB=%v act=%d: %v", transB, act, err)
			}
			if err = sc.EncodeTensorMatMulBiasAct(aF16, bF16, biasF16, cF16, m, n, k, transB, 1, 1, 1, act); err != nil {
				t.Fatalf("F16 transB=%v act=%d: %v", transB, act, err)
			}
			if err = sc.EncodeTensorMatMulBiasAct(aF16, bF16, biasF32, cF32, m, n, k, transB, 1, 1, 0, act); err != nil {
				t.Fatalf("F16->F32 transB=%v act=%d: %v", transB, act, err)
			}
		}
	}

	if err = sc.EncodeTensorAddLayerNorm(resOutF32, normOutF32, resF32, cF32, biasF32, biasF32, m, n, 1e-5, 0, 0, false); err != nil {
		t.Fatalf("AddLayerNorm F32 oop: %v", err)
	}
	if err = sc.EncodeTensorAddLayerNorm(nil, normOutF32, resF32, cF32, biasF16, nil, m, n, 1e-5, 1, 0, false); err != nil {
		t.Fatalf("AddLayerNorm F32 nil resOut mixed: %v", err)
	}
	if err = sc.EncodeTensorAddLayerNorm(resOutF16, normOutF16, resF16, cF16, biasF16, biasF16, m, n, 1e-5, 1, 1, true); err != nil {
		t.Fatalf("AddLayerNorm F16 oop: %v", err)
	}
	if err = sc.EncodeTensorAddLayerNorm(nil, normOutF16, resF16, cF16, biasF32, biasF32, m, n, 1e-5, 0, 0, true); err != nil {
		t.Fatalf("AddLayerNorm F16 W32 DETR: %v", err)
	}

	if err = sc.Commit(); err != nil {
		t.Fatalf("Commit: %v", err)
	}
	if err = sc.Wait(); err != nil {
		t.Fatalf("Wait: %v", err)
	}
}
