//go:build cgo && vulkan && !purego && (linux || darwin)

package vulkan

import (
	"errors"
	"math"
	"testing"

	"github.com/GopherML/neuralnetwork/internal/device"
)

func TestSelectMatMulEpilogueOpMatrix(t *testing.T) {
	dtypes := [][3]uint32{
		{DTypeFloat32, DTypeFloat32, DTypeFloat32},
		{DTypeFloat16, DTypeFloat16, DTypeFloat16},
		{DTypeFloat16, DTypeFloat16, DTypeFloat32},
		{DTypeFloat32, DTypeFloat16, DTypeFloat32},
		{DTypeFloat32, DTypeBFloat16, DTypeFloat32},
	}
	for _, dt := range dtypes {
		for _, large := range []bool{false, true} {
			m, n := uint32(16), uint32(16)
			if large {
				m, n = 256, 256
			}
			for _, transB := range []bool{false, true} {
				for _, coop := range []bool{false, true} {
					op, tile, err := selectMatMulEpilogueOp(m, n, transB, dt[0], dt[1], dt[2], coop)
					if err != nil {
						t.Fatalf("dt=%v large=%v transB=%v coop=%v: %v", dt, large, transB, coop, err)
					}
					if op == 0 || (tile != 32 && tile != 64) {
						t.Fatalf("unexpected op=%d tile=%d", op, tile)
					}
				}
			}
		}
	}
	if _, _, err := selectMatMulEpilogueOp(16, 16, false, DTypeBFloat16, DTypeBFloat16, DTypeBFloat16, false); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("expected ErrUnsupported for BF16xBF16, got %v", err)
	}
}

func TestVulkanRuntimeV045KernelsDirect(t *testing.T) {
	rt, err := Open()
	if errors.Is(err, ErrBackendUnavailable) {
		t.Skipf("Vulkan backend unavailable: %v", err)
	}
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer func() { _ = rt.Close() }()

	newBuf := func(bytes uint64) *Buffer {
		t.Helper()
		b, bErr := rt.NewByteBuffer(bytes)
		if bErr != nil {
			t.Fatalf("NewByteBuffer(%d): %v", bytes, bErr)
		}
		return b
	}

	sc, err := rt.NewScope()
	if err != nil {
		t.Fatalf("NewScope: %v", err)
	}
	defer func() { _ = sc.Release() }()

	// Error & zero-size guards
	if err = sc.EncodeMatMulBiasActTyped(nil, nil, nil, nil, 4, 4, 4, false, DTypeFloat32, DTypeFloat32, DTypeFloat32, 1); !errors.Is(err, ErrInvalid) {
		t.Fatalf("expected ErrInvalid for nil matmul bias act, got %v", err)
	}
	if err = sc.EncodeAddLayerNorm(nil, nil, nil, nil, nil, nil, 4, 4, 1e-5, false, DTypeFloat32, DTypeFloat32); !errors.Is(err, ErrInvalid) {
		t.Fatalf("expected ErrInvalid for nil add_layernorm, got %v", err)
	}

	// Small and large shapes for MatMulBiasAct (covers 32-tile, 64-tile, vec4, and CoopMat v4 when available).
	for _, sh := range []struct {
		name    string
		m, n, k uint32
	}{
		{"small_32tile", 16, 16, 16},
		{"vec4_large", 256, 256, 32},
	} {
		aF32 := newBuf(uint64(sh.m*sh.k) * 4)
		bF32 := newBuf(uint64(sh.k*sh.n) * 4)
		biasF32 := newBuf(uint64(sh.n) * 4)
		cF32 := newBuf(uint64(sh.m*sh.n) * 4)
		aF16 := newBuf(uint64(sh.m*sh.k) * 2)
		bF16 := newBuf(uint64(sh.k*sh.n) * 2)
		biasF16 := newBuf(uint64(sh.n) * 2)
		cF16 := newBuf(uint64(sh.m*sh.n) * 2)

		if sh.m == 16 {
			// Zero-dim no-op and bias==nil && act==0 delegation
			if err = sc.EncodeMatMulBiasActTyped(aF32, bF32, biasF32, cF32, 0, sh.n, sh.k, false, DTypeFloat32, DTypeFloat32, DTypeFloat32, 1); err != nil {
				t.Fatalf("zero m: %v", err)
			}
			if err = sc.EncodeMatMulBiasActTyped(aF32, bF32, nil, cF32, sh.m, sh.n, sh.k, false, DTypeFloat32, DTypeFloat32, DTypeFloat32, 0); err != nil {
				t.Fatalf("no-epilogue delegation: %v", err)
			}
			if err = sc.EncodeMatMulBiasActTyped(aF32, bF32, biasF32, cF32, sh.m, sh.n, sh.k, false, DTypeBFloat16, DTypeBFloat16, DTypeBFloat16, 1); !errors.Is(err, ErrUnsupported) {
				t.Fatalf("expected ErrUnsupported, got %v", err)
			}
		}

		for _, transB := range []bool{false, true} {
			if err = sc.EncodeMatMulBiasActTyped(aF32, bF32, biasF32, cF32, sh.m, sh.n, sh.k, transB, DTypeFloat32, DTypeFloat32, DTypeFloat32, 1); err != nil {
				t.Fatalf("%s F32 transB=%v: %v", sh.name, transB, err)
			}
			if rt.DeviceInfo().Has16BitStorage || sh.m == 256 {
				if rt.DeviceInfo().Has16BitStorage {
					if err = sc.EncodeMatMulBiasActTyped(aF16, bF16, biasF16, cF16, sh.m, sh.n, sh.k, transB, DTypeFloat16, DTypeFloat16, DTypeFloat16, 2); err != nil {
						t.Fatalf("%s F16 transB=%v: %v", sh.name, transB, err)
					}
					if err = sc.EncodeMatMulBiasActTyped(aF16, bF16, biasF32, cF32, sh.m, sh.n, sh.k, transB, DTypeFloat16, DTypeFloat16, DTypeFloat32, 3); err != nil {
						t.Fatalf("%s F16->F32 transB=%v: %v", sh.name, transB, err)
					}
					if err = sc.EncodeMatMulBiasActTyped(aF32, bF16, biasF32, cF32, sh.m, sh.n, sh.k, transB, DTypeFloat32, DTypeFloat16, DTypeFloat32, 1); err != nil {
						t.Fatalf("%s W16A32 transB=%v: %v", sh.name, transB, err)
					}
					if err = sc.EncodeMatMulBiasActTyped(aF32, bF16, nil, cF32, sh.m, sh.n, sh.k, transB, DTypeFloat32, DTypeBFloat16, DTypeFloat32, 2); err != nil {
						t.Fatalf("%s BF16 transB=%v: %v", sh.name, transB, err)
					}
				}
			}
		}

		aF32.Release()
		bF32.Release()
		biasF32.Release()
		cF32.Release()
		aF16.Release()
		bF16.Release()
		biasF16.Release()
		cF16.Release()
	}

	// AddLayerNorm across vec4 F32, vec4 F16, vec4 F16+W32, general F32 (odd width), general F32 mixed, general F16.
	for _, w := range []uint32{16, 17} {
		const rows uint32 = 4
		resF32 := newBuf(uint64(rows*w) * 4)
		xF32 := newBuf(uint64(rows*w) * 4)
		resOutF32 := newBuf(uint64(rows*w) * 4)
		normOutF32 := newBuf(uint64(rows*w) * 4)
		wF32 := newBuf(uint64(w) * 4)
		bF32 := newBuf(uint64(w) * 4)
		resF16 := newBuf(uint64(rows*w) * 2)
		xF16 := newBuf(uint64(rows*w) * 2)
		resOutF16 := newBuf(uint64(rows*w) * 2)
		normOutF16 := newBuf(uint64(rows*w) * 2)
		wF16 := newBuf(uint64(w) * 2)
		bF16 := newBuf(uint64(w) * 2)

		if w == 16 {
			if err = sc.EncodeAddLayerNorm(resOutF32, normOutF32, resF32, xF32, wF32, bF32, 0, w, 1e-5, false, DTypeFloat32, DTypeFloat32); err != nil {
				t.Fatalf("AddLayerNorm zero rows: %v", err)
			}
		}
		if err = sc.EncodeAddLayerNorm(resOutF32, normOutF32, resF32, xF32, wF32, bF32, rows, w, 1e-5, false, DTypeFloat32, DTypeFloat32); err != nil {
			t.Fatalf("AddLayerNorm F32 w=%d: %v", w, err)
		}
		if err = sc.EncodeAddLayerNorm(nil, normOutF32, resF32, xF32, wF32, nil, rows, w, 1e-5, false, DTypeFloat32, DTypeFloat32); err != nil {
			t.Fatalf("AddLayerNorm F32 nil resOut w=%d: %v", w, err)
		}
		if rt.DeviceInfo().Has16BitStorage {
			if err = sc.EncodeAddLayerNorm(resOutF32, normOutF32, resF32, xF32, wF16, bF16, rows, w, 1e-5, false, DTypeFloat16, DTypeBFloat16); err != nil {
				t.Fatalf("AddLayerNorm F32 mixed w=%d: %v", w, err)
			}
			if err = sc.EncodeAddLayerNorm(resOutF16, normOutF16, resF16, xF16, wF16, bF16, rows, w, 1e-5, true, DTypeFloat16, DTypeFloat16); err != nil {
				t.Fatalf("AddLayerNorm F16 w=%d: %v", w, err)
			}
			if err = sc.EncodeAddLayerNorm(nil, normOutF16, resF16, xF16, wF32, bF32, rows, w, 1e-5, true, DTypeFloat32, DTypeFloat32); err != nil {
				t.Fatalf("AddLayerNorm F16 W32 w=%d: %v", w, err)
			}
		}

		resF32.Release()
		xF32.Release()
		resOutF32.Release()
		normOutF32.Release()
		wF32.Release()
		bF32.Release()
		resF16.Release()
		xF16.Release()
		resOutF16.Release()
		normOutF16.Release()
		wF16.Release()
		bF16.Release()
	}

	// FP32 SDPA FA2 for D in {32, 64, 128}
	for _, d := range []uint32{32, 64, 128} {
		const sLen uint32 = 16
		q := newBuf(uint64(sLen*d) * 4)
		k := newBuf(uint64(sLen*d) * 4)
		v := newBuf(uint64(sLen*d) * 4)
		o := newBuf(uint64(sLen*d) * 4)
		spec := device.SDPASpec{
			Batch: 1, Heads: 1, SeqQ: sLen, SeqK: sLen, HeadDim: d, ValueDim: d,
			Scale: float32(1.0 / math.Sqrt(float64(d))),
		}
		if err = sc.EncodeSDPA(q, k, v, nil, o, spec); err != nil {
			t.Fatalf("EncodeSDPA D=%d: %v", d, err)
		}
		q.Release()
		k.Release()
		v.Release()
		o.Release()
	}

	// BatchedMatMul CoopMat v4 / Tier-A direct paths (NN/NT x FP16/F16->F32/W16A32)
	if rt.DeviceInfo().Has16BitStorage {
		const B, M, K, N uint32 = 2, 32, 32, 32
		aF16 := newBuf(uint64(B*M*K) * 2)
		bF16 := newBuf(uint64(B*K*N) * 2)
		cF16 := newBuf(uint64(B*M*N) * 2)
		aF32 := newBuf(uint64(B*M*K) * 4)
		cF32 := newBuf(uint64(B*M*N) * 4)
		for _, transB := range []bool{false, true} {
			for _, tc := range []struct {
				name       string
				a, b, c    *Buffer
				rightDType uint32
				float16    bool
				outFloat32 bool
			}{
				{"f16", aF16, bF16, cF16, DTypeFloat16, true, false},
				{"f16_f32", aF16, bF16, cF32, DTypeFloat16, true, true},
				{"w16a32", aF32, bF16, cF32, DTypeFloat16, false, true},
			} {
				spec := device.BatchedMatMulSpec{
					TotalBatches:      B,
					BatchRank:         1,
					M:                 M,
					N:                 N,
					K:                 K,
					RightTransposed:   transB,
					RightDType:        tc.rightDType,
					Float16:           tc.float16,
					OutFloat32:        tc.outFloat32,
					OutBatchStrides:   [4]uint32{1, 0, 0, 0},
					LeftBatchStrides:  [4]uint32{M * K, 0, 0, 0},
					RightBatchStrides: [4]uint32{K * N, 0, 0, 0},
				}
				if err = sc.EncodeBatchedMatMul(tc.a, tc.b, tc.c, spec); err != nil {
					if !rt.DeviceInfo().HasCooperativeMatrix && tc.name == "f16_f32" && errors.Is(err, ErrUnsupported) {
						continue
					}
					t.Fatalf("EncodeBatchedMatMul %s transB=%v: %v", tc.name, transB, err)
				}
			}
		}
		aF16.Release()
		bF16.Release()
		cF16.Release()
		aF32.Release()
		cF32.Release()
	}

	if err = sc.Commit(); err != nil {
		t.Fatalf("Commit: %v", err)
	}
	if err = sc.Wait(); err != nil {
		t.Fatalf("Wait: %v", err)
	}
}
