//go:build cgo && vulkan && !purego && (linux || darwin)

package vulkan

import (
	"errors"
	"math"
	"testing"

	"github.com/GopherML/neuralnetwork/internal/device"
)

func TestSDPALongNonMultipleOf32Parity(t *testing.T) {
	rt, err := Open()
	if errors.Is(err, ErrBackendUnavailable) {
		t.Skipf("Vulkan backend unavailable: %v", err)
	}
	if err != nil {
		t.Fatalf("Open() failed: %v", err)
	}
	defer func() { _ = rt.Close() }()

	cases := []struct {
		name  string
		heads uint32
		seq   uint32
		dim   uint32
		f16   bool
	}{
		{"F32_H6_S626_D64", 6, 626, 64, false},
		{"F16_H6_S626_D64", 6, 626, 64, true},
		{"F32_H12_S626_D32", 12, 626, 32, false},
		{"F16_H12_S626_D32", 12, 626, 32, true},
		{"F32_H6_S2501_D64", 6, 2501, 64, false},
		{"F16_H6_S2501_D64", 6, 2501, 64, true},
		{"F32_H12_S2501_D32", 12, 2501, 32, false},
		{"F16_H12_S2501_D32", 12, 2501, 32, true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if tc.f16 && !rt.DeviceInfo().Has16BitStorage {
				t.Skip("device lacks 16-bit storage support")
			}

			total := int(tc.heads) * int(tc.seq) * int(tc.dim)
			qData := make([]float32, total)
			kData := make([]float32, total)
			vData := make([]float32, total)
			for i := 0; i < total; i++ {
				qData[i] = float32(((i*7+3)%19)-9) * 0.05
				kData[i] = float32(((i*11+5)%17)-8) * 0.05
				vData[i] = float32(((i*13+1)%15)-7) * 0.0625
			}

			var (
				qBuf, kBuf, vBuf, oBuf *Buffer
				qBits, kBits, vBits    []uint16
			)
			if tc.f16 {
				qBits = make([]uint16, total)
				kBits = make([]uint16, total)
				vBits = make([]uint16, total)
				for i := 0; i < total; i++ {
					qBits[i] = float32ToFloat16Bits(qData[i])
					kBits[i] = float32ToFloat16Bits(kData[i])
					vBits[i] = float32ToFloat16Bits(vData[i])
					qData[i] = f16ToF32(qBits[i])
					kData[i] = f16ToF32(kBits[i])
					vData[i] = f16ToF32(vBits[i])
				}
				var err error
				qBuf, err = rt.NewByteBuffer(uint64(total * 2))
				if err != nil {
					t.Fatalf("alloc Q: %v", err)
				}
				defer qBuf.Release()
				kBuf, err = rt.NewByteBuffer(uint64(total * 2))
				if err != nil {
					t.Fatalf("alloc K: %v", err)
				}
				defer kBuf.Release()
				vBuf, err = rt.NewByteBuffer(uint64(total * 2))
				if err != nil {
					t.Fatalf("alloc V: %v", err)
				}
				defer vBuf.Release()
				oBuf, err = rt.NewByteBuffer(uint64(total * 2))
				if err != nil {
					t.Fatalf("alloc O: %v", err)
				}
				defer oBuf.Release()
				if err := qBuf.UploadUint16(qBits); err != nil {
					t.Fatalf("upload Q: %v", err)
				}
				if err := kBuf.UploadUint16(kBits); err != nil {
					t.Fatalf("upload K: %v", err)
				}
				if err := vBuf.UploadUint16(vBits); err != nil {
					t.Fatalf("upload V: %v", err)
				}
			} else {
				var err error
				qBuf, err = rt.NewBuffer(uint64(total))
				if err != nil {
					t.Fatalf("alloc Q: %v", err)
				}
				defer qBuf.Release()
				kBuf, err = rt.NewBuffer(uint64(total))
				if err != nil {
					t.Fatalf("alloc K: %v", err)
				}
				defer kBuf.Release()
				vBuf, err = rt.NewBuffer(uint64(total))
				if err != nil {
					t.Fatalf("alloc V: %v", err)
				}
				defer vBuf.Release()
				oBuf, err = rt.NewBuffer(uint64(total))
				if err != nil {
					t.Fatalf("alloc O: %v", err)
				}
				defer oBuf.Release()
				if err := qBuf.Upload(qData); err != nil {
					t.Fatalf("upload Q: %v", err)
				}
				if err := kBuf.Upload(kData); err != nil {
					t.Fatalf("upload K: %v", err)
				}
				if err := vBuf.Upload(vData); err != nil {
					t.Fatalf("upload V: %v", err)
				}
			}

			scale := float32(1.0 / math.Sqrt(float64(tc.dim)))
			scope, err := rt.NewScope()
			if err != nil {
				t.Fatalf("NewScope: %v", err)
			}
			if err := scope.EncodeSDPA(qBuf, kBuf, vBuf, nil, oBuf, device.SDPASpec{
				Batch:    1,
				Heads:    tc.heads,
				SeqQ:     tc.seq,
				SeqK:     tc.seq,
				HeadDim:  tc.dim,
				ValueDim: tc.dim,
				Scale:    scale,
				Float16:  tc.f16,
			}); err != nil {
				_ = scope.Release()
				t.Fatalf("EncodeSDPA: %v", err)
			}
			if err := scope.Commit(); err != nil {
				_ = scope.Release()
				t.Fatalf("Commit: %v", err)
			}
			if err := scope.Wait(); err != nil {
				_ = scope.Release()
				t.Fatalf("Wait: %v", err)
			}
			_ = scope.Release()

			got := make([]float32, total)
			if tc.f16 {
				outBits := make([]uint16, total)
				if err := oBuf.DownloadUint16(outBits); err != nil {
					t.Fatalf("download O: %v", err)
				}
				for i, b := range outBits {
					got[i] = f16ToF32(b)
				}
			} else {
				if err := oBuf.Download(got); err != nil {
					t.Fatalf("download O: %v", err)
				}
			}

			for i, v := range got {
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
					t.Fatalf("non-finite output %g at flat index %d", v, i)
				}
			}

			// Verify representative heads and rows (including tile boundaries and non-multiple-of-32 tail).
			checkHeads := []int{0, int(tc.heads) / 2, int(tc.heads) - 1}
			seqInt := int(tc.seq)
			dimInt := int(tc.dim)
			checkRows := []int{0, 1, 15, 16, 31, 32, seqInt / 2, seqInt - 6, seqInt - 2, seqInt - 1}
			scores := make([]float64, seqInt)
			var maxAbs float64
			for _, h := range checkHeads {
				headBase := h * seqInt * dimInt
				for _, qr := range checkRows {
					maxS := math.Inf(-1)
					for kr := 0; kr < seqInt; kr++ {
						dot := 0.0
						qOff := headBase + qr*dimInt
						kOff := headBase + kr*dimInt
						for d := 0; d < dimInt; d++ {
							dot += float64(qData[qOff+d]) * float64(kData[kOff+d])
						}
						s := dot * float64(scale)
						scores[kr] = s
						if s > maxS {
							maxS = s
						}
					}
					sumExp := 0.0
					for kr := 0; kr < seqInt; kr++ {
						scores[kr] = math.Exp(scores[kr] - maxS)
						sumExp += scores[kr]
					}
					invSum := 1.0 / sumExp
					for d := 0; d < dimInt; d++ {
						want := 0.0
						for kr := 0; kr < seqInt; kr++ {
							want += (scores[kr] * invSum) * float64(vData[headBase+kr*dimInt+d])
						}
						diff := math.Abs(float64(got[headBase+qr*dimInt+d]) - want)
						if diff > maxAbs {
							maxAbs = diff
						}
					}
				}
			}
			tol := 1e-4
			if tc.f16 {
				tol = 5e-3
			}
			if maxAbs >= tol {
				t.Fatalf("%s max_abs=%g >= %g", tc.name, maxAbs, tol)
			}
		})
	}
}

func TestSDPAMaskedBR32AndShortSeqFallbackParity(t *testing.T) {
	rt, err := Open()
	if errors.Is(err, ErrBackendUnavailable) {
		t.Skipf("Vulkan backend unavailable: %v", err)
	}
	if err != nil {
		t.Fatalf("Open() failed: %v", err)
	}
	defer func() { _ = rt.Close() }()

	cases := []struct {
		name string
		seqQ uint32
		seqK uint32
		dim  uint32
		f16  bool
	}{
		{"F32_Masked_BR32_D64", 37, 67, 64, false},
		{"F16_Masked_BR32_D64", 37, 67, 64, true},
		{"F32_Masked_BR32_D32", 37, 67, 32, false},
		{"F16_Masked_BR32_D32", 37, 67, 32, true},
		{"F32_Masked_BR16_ShortQ_D64", 12, 67, 64, false},
		{"F16_Masked_BR16_ShortQ_D32", 12, 67, 32, true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if tc.f16 && !rt.DeviceInfo().Has16BitStorage {
				t.Skip("device lacks 16-bit storage support")
			}
			sq, sk, d := int(tc.seqQ), int(tc.seqK), int(tc.dim)
			qData := make([]float32, sq*d)
			kData := make([]float32, sk*d)
			vData := make([]float32, sk*d)
			mData := make([]float32, sq*sk)
			for i := range qData {
				qData[i] = float32(((i*7+1)%15)-7) * 0.0625
			}
			for i := range kData {
				kData[i] = float32(((i*5+3)%13)-6) * 0.0625
			}
			for i := range vData {
				vData[i] = float32(((i*3+2)%11)-5) * 0.0625
			}
			negInf := float32(math.Inf(-1))
			for q := 0; q < sq; q++ {
				for kk := 0; kk < sk; kk++ {
					if q == 0 || (q > 5 && kk > q+10) {
						mData[q*sk+kk] = negInf
					}
				}
			}

			var qBuf, kBuf, vBuf, mBuf, oBuf *Buffer
			if tc.f16 {
				toBits := func(src []float32) []uint16 {
					out := make([]uint16, len(src))
					for i, v := range src {
						out[i] = float32ToFloat16Bits(v)
						src[i] = f16ToF32(out[i])
					}
					return out
				}
				qb, kb, vb, mb := toBits(qData), toBits(kData), toBits(vData), toBits(mData)
				var err error
				qBuf, err = rt.NewByteBuffer(uint64(len(qb) * 2))
				if err != nil {
					t.Fatalf("alloc Q: %v", err)
				}
				defer qBuf.Release()
				kBuf, err = rt.NewByteBuffer(uint64(len(kb) * 2))
				if err != nil {
					t.Fatalf("alloc K: %v", err)
				}
				defer kBuf.Release()
				vBuf, err = rt.NewByteBuffer(uint64(len(vb) * 2))
				if err != nil {
					t.Fatalf("alloc V: %v", err)
				}
				defer vBuf.Release()
				mBuf, err = rt.NewByteBuffer(uint64(len(mb) * 2))
				if err != nil {
					t.Fatalf("alloc M: %v", err)
				}
				defer mBuf.Release()
				oBuf, err = rt.NewByteBuffer(uint64(sq * d * 2))
				if err != nil {
					t.Fatalf("alloc O: %v", err)
				}
				defer oBuf.Release()
				_ = qBuf.UploadUint16(qb)
				_ = kBuf.UploadUint16(kb)
				_ = vBuf.UploadUint16(vb)
				_ = mBuf.UploadUint16(mb)
			} else {
				var err error
				qBuf, err = rt.NewBuffer(uint64(len(qData)))
				if err != nil {
					t.Fatalf("alloc Q: %v", err)
				}
				defer qBuf.Release()
				kBuf, err = rt.NewBuffer(uint64(len(kData)))
				if err != nil {
					t.Fatalf("alloc K: %v", err)
				}
				defer kBuf.Release()
				vBuf, err = rt.NewBuffer(uint64(len(vData)))
				if err != nil {
					t.Fatalf("alloc V: %v", err)
				}
				defer vBuf.Release()
				mBuf, err = rt.NewBuffer(uint64(len(mData)))
				if err != nil {
					t.Fatalf("alloc M: %v", err)
				}
				defer mBuf.Release()
				oBuf, err = rt.NewBuffer(uint64(sq * d))
				if err != nil {
					t.Fatalf("alloc O: %v", err)
				}
				defer oBuf.Release()
				_ = qBuf.Upload(qData)
				_ = kBuf.Upload(kData)
				_ = vBuf.Upload(vData)
				_ = mBuf.Upload(mData)
			}

			scale := float32(1.0 / math.Sqrt(float64(d)))
			sc, err := rt.NewScope()
			if err != nil {
				t.Fatalf("NewScope: %v", err)
			}
			if err := sc.EncodeSDPA(qBuf, kBuf, vBuf, mBuf, oBuf, device.SDPASpec{
				Batch: 1, Heads: 1, SeqQ: tc.seqQ, SeqK: tc.seqK,
				HeadDim: tc.dim, ValueDim: tc.dim, Scale: scale,
				HasMask: true, MaskStrides: [4]uint32{0, 0, tc.seqK, 1}, Float16: tc.f16,
			}); err != nil {
				_ = sc.Release()
				t.Fatalf("EncodeSDPA: %v", err)
			}
			if err := sc.Commit(); err != nil {
				_ = sc.Release()
				t.Fatalf("Commit: %v", err)
			}
			if err := sc.Wait(); err != nil {
				_ = sc.Release()
				t.Fatalf("Wait: %v", err)
			}
			_ = sc.Release()

			got := make([]float32, sq*d)
			if tc.f16 {
				bits := make([]uint16, sq*d)
				_ = oBuf.DownloadUint16(bits)
				for i, b := range bits {
					got[i] = f16ToF32(b)
				}
			} else {
				_ = oBuf.Download(got)
			}

			// Row 0 is all -inf masked -> must be exact 0.
			for c := 0; c < d; c++ {
				if math.IsNaN(float64(got[c])) || got[c] != 0.0 {
					t.Fatalf("%s all-masked row 0 col %d = %g, want 0", tc.name, c, got[c])
				}
			}
			var maxAbs float64
			scores := make([]float64, sk)
			for q := 1; q < sq; q++ {
				maxS := math.Inf(-1)
				for kk := 0; kk < sk; kk++ {
					dot := 0.0
					for j := 0; j < d; j++ {
						dot += float64(qData[q*d+j]) * float64(kData[kk*d+j])
					}
					s := dot*float64(scale) + float64(mData[q*sk+kk])
					scores[kk] = s
					if s > maxS {
						maxS = s
					}
				}
				sum := 0.0
				for kk := 0; kk < sk; kk++ {
					if math.IsInf(scores[kk], -1) {
						scores[kk] = 0
					} else {
						scores[kk] = math.Exp(scores[kk] - maxS)
					}
					sum += scores[kk]
				}
				for j := 0; j < d; j++ {
					want := 0.0
					for kk := 0; kk < sk; kk++ {
						want += (scores[kk] / sum) * float64(vData[kk*d+j])
					}
					if diff := math.Abs(float64(got[q*d+j]) - want); diff > maxAbs {
						maxAbs = diff
					}
				}
			}
			tol := 1e-4
			if tc.f16 {
				tol = 5e-3
			}
			if maxAbs >= tol {
				t.Fatalf("%s max_abs=%g >= %g", tc.name, maxAbs, tol)
			}
		})
	}
}

func TestMatMulW16A32AndViT384TailParity(t *testing.T) {
	rt, err := Open()
	if errors.Is(err, ErrBackendUnavailable) {
		t.Skipf("Vulkan backend unavailable: %v", err)
	}
	if err != nil {
		t.Fatalf("Open() failed: %v", err)
	}
	defer func() { _ = rt.Close() }()
	if !rt.DeviceInfo().Has16BitStorage {
		t.Skip("device lacks 16-bit storage support")
	}

	const (
		m = 626
		n = 192
		k = 96
	)
	a := make([]float32, m*k)
	bBits := make([]uint16, k*n)
	for i := range a {
		a[i] = float32(((i*5+1)%17)-8) * 0.0625
	}
	for i := range bBits {
		bBits[i] = float32ToFloat16Bits(float32(((i*7+3)%13)-6) * 0.0625)
	}

	aBuf, err := rt.NewBuffer(uint64(len(a)))
	if err != nil {
		t.Fatalf("alloc A: %v", err)
	}
	defer aBuf.Release()
	bBuf, err := rt.NewByteBuffer(uint64(len(bBits) * 2))
	if err != nil {
		t.Fatalf("alloc B: %v", err)
	}
	defer bBuf.Release()
	cBuf, err := rt.NewBuffer(uint64(m * n))
	if err != nil {
		t.Fatalf("alloc C: %v", err)
	}
	defer cBuf.Release()
	if err := aBuf.Upload(a); err != nil {
		t.Fatalf("upload A: %v", err)
	}
	if err := bBuf.UploadUint16(bBits); err != nil {
		t.Fatalf("upload B: %v", err)
	}

	for _, transB := range []bool{false, true} {
		scope, err := rt.NewScope()
		if err != nil {
			t.Fatalf("NewScope: %v", err)
		}
		if err := scope.EncodeMatMulTyped(aBuf, bBuf, cBuf, m, n, k, transB, DTypeFloat32, DTypeFloat16, DTypeFloat32); err != nil {
			_ = scope.Release()
			t.Fatalf("EncodeMatMulTyped W16A32 transB=%v: %v", transB, err)
		}
		if err := scope.Commit(); err != nil {
			_ = scope.Release()
			t.Fatalf("Commit: %v", err)
		}
		if err := scope.Wait(); err != nil {
			_ = scope.Release()
			t.Fatalf("Wait: %v", err)
		}
		_ = scope.Release()

		got := make([]float32, m*n)
		if err := cBuf.Download(got); err != nil {
			t.Fatalf("download C: %v", err)
		}

		checkRows := []int{0, 1, 63, 64, 300, m - 5, m - 1}
		var maxAbs float64
		for _, r := range checkRows {
			for c := 0; c < n; c++ {
				acc := 0.0
				for kk := 0; kk < k; kk++ {
					bv := f16ToF32(bBits[kk*n+c])
					if transB {
						bv = f16ToF32(bBits[c*k+kk])
					}
					acc += float64(a[r*k+kk]) * float64(bv)
				}
				if diff := math.Abs(float64(got[r*n+c]) - acc); diff > maxAbs {
					maxAbs = diff
				}
			}
		}
		if maxAbs >= 5e-4 {
			t.Fatalf("W16A32 transB=%v max_abs=%g >= 5e-4", transB, maxAbs)
		}
	}
}

func benchmarkMatMulShape(b *testing.B, rt *Runtime, m, n, k uint32, transB bool, actDType, rightDType, dstDType uint32) {
	b.Helper()
	elemBytes := func(dt uint32) uint64 {
		if dt == DTypeFloat16 || dt == DTypeBFloat16 {
			return 2
		}
		return 4
	}
	aBuf, err := rt.NewByteBuffer(uint64(m) * uint64(k) * elemBytes(actDType))
	if err != nil {
		b.Fatalf("alloc A: %v", err)
	}
	defer aBuf.Release()
	bBuf, err := rt.NewByteBuffer(uint64(k) * uint64(n) * elemBytes(rightDType))
	if err != nil {
		b.Fatalf("alloc B: %v", err)
	}
	defer bBuf.Release()
	cBuf, err := rt.NewByteBuffer(uint64(m) * uint64(n) * elemBytes(dstDType))
	if err != nil {
		b.Fatalf("alloc C: %v", err)
	}
	defer cBuf.Release()

	// Warm up pipeline compilation + caches.
	warmup, err := rt.NewScope()
	if err != nil {
		b.Fatalf("warmup scope: %v", err)
	}
	if err := warmup.EncodeMatMulTyped(aBuf, bBuf, cBuf, m, n, k, transB, actDType, rightDType, dstDType); err != nil {
		_ = warmup.Release()
		b.Fatalf("warmup encode: %v", err)
	}
	if err := warmup.Commit(); err != nil {
		_ = warmup.Release()
		b.Fatalf("warmup commit: %v", err)
	}
	if err := warmup.Wait(); err != nil {
		_ = warmup.Release()
		b.Fatalf("warmup wait: %v", err)
	}
	_ = warmup.Release()

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		sc, err := rt.NewScope()
		if err != nil {
			b.Fatalf("NewScope: %v", err)
		}
		if err := sc.EncodeMatMulTyped(aBuf, bBuf, cBuf, m, n, k, transB, actDType, rightDType, dstDType); err != nil {
			_ = sc.Release()
			b.Fatalf("EncodeMatMulTyped: %v", err)
		}
		if err := sc.Commit(); err != nil {
			_ = sc.Release()
			b.Fatalf("Commit: %v", err)
		}
		if err := sc.Wait(); err != nil {
			_ = sc.Release()
			b.Fatalf("Wait: %v", err)
		}
		_ = sc.Release()
	}
	b.StopTimer()
}

func BenchmarkViT384MatMul(b *testing.B) {
	rt, err := Open()
	if errors.Is(err, ErrBackendUnavailable) {
		b.Skipf("Vulkan backend unavailable: %v", err)
	}
	if err != nil {
		b.Fatalf("Open() failed: %v", err)
	}
	defer func() { _ = rt.Close() }()

	cases := []struct {
		name          string
		m, n, k       uint32
		transB        bool
		aDT, bDT, cDT uint32
	}{
		{"F32_NN_2501x384x1152", 2501, 1152, 384, false, DTypeFloat32, DTypeFloat32, DTypeFloat32},
		{"F32_NT_2501x384x1152", 2501, 1152, 384, true, DTypeFloat32, DTypeFloat32, DTypeFloat32},
		{"F32_NN_2501x384x1536", 2501, 1536, 384, false, DTypeFloat32, DTypeFloat32, DTypeFloat32},
		{"F32_NT_2501x384x1536", 2501, 1536, 384, true, DTypeFloat32, DTypeFloat32, DTypeFloat32},
		{"F32_NN_2501x1536x384", 2501, 384, 1536, false, DTypeFloat32, DTypeFloat32, DTypeFloat32},
		{"F32_NT_2501x1536x384", 2501, 384, 1536, true, DTypeFloat32, DTypeFloat32, DTypeFloat32},
		{"F32_NN_626x384x1536", 626, 1536, 384, false, DTypeFloat32, DTypeFloat32, DTypeFloat32},
		{"F32_NT_626x384x1536", 626, 1536, 384, true, DTypeFloat32, DTypeFloat32, DTypeFloat32},
		{"W16A32_NT_2501x384x1536", 2501, 1536, 384, true, DTypeFloat32, DTypeFloat16, DTypeFloat32},
		{"W16A32_NT_2501x1536x384", 2501, 384, 1536, true, DTypeFloat32, DTypeFloat16, DTypeFloat32},
		{"F16_NT_2501x384x1536", 2501, 1536, 384, true, DTypeFloat16, DTypeFloat16, DTypeFloat16},
		{"F16_NT_2501x1536x384", 2501, 384, 1536, true, DTypeFloat16, DTypeFloat16, DTypeFloat16},
	}

	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			if (tc.aDT != DTypeFloat32 || tc.bDT != DTypeFloat32 || tc.cDT != DTypeFloat32) && !rt.DeviceInfo().Has16BitStorage {
				b.Skip("device lacks 16-bit storage support")
			}
			benchmarkMatMulShape(b, rt, tc.m, tc.n, tc.k, tc.transB, tc.aDT, tc.bDT, tc.cDT)
		})
	}
}

func BenchmarkGuardMatMul(b *testing.B) {
	rt, err := Open()
	if errors.Is(err, ErrBackendUnavailable) {
		b.Skipf("Vulkan backend unavailable: %v", err)
	}
	if err != nil {
		b.Fatalf("Open() failed: %v", err)
	}
	defer func() { _ = rt.Close() }()

	cases := []struct {
		name          string
		m, n, k       uint32
		transB        bool
		aDT, bDT, cDT uint32
	}{
		{"F32_NN_128x256x192", 128, 192, 256, false, DTypeFloat32, DTypeFloat32, DTypeFloat32},
		{"F32_NT_128x256x192", 128, 192, 256, true, DTypeFloat32, DTypeFloat32, DTypeFloat32},
		{"F32_NN_300x256x256", 300, 256, 256, false, DTypeFloat32, DTypeFloat32, DTypeFloat32},
		{"F32_NT_300x256x256", 300, 256, 256, true, DTypeFloat32, DTypeFloat32, DTypeFloat32},
		{"F32_NN_512x512x512", 512, 512, 512, false, DTypeFloat32, DTypeFloat32, DTypeFloat32},
		{"F32_NT_512x512x512", 512, 512, 512, true, DTypeFloat32, DTypeFloat32, DTypeFloat32},
		{"F16_NT_128x256x192", 128, 192, 256, true, DTypeFloat16, DTypeFloat16, DTypeFloat16},
		{"F16_NT_300x256x256", 300, 256, 256, true, DTypeFloat16, DTypeFloat16, DTypeFloat16},
		{"F16_NT_512x512x512", 512, 512, 512, true, DTypeFloat16, DTypeFloat16, DTypeFloat16},
	}

	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			if (tc.aDT != DTypeFloat32 || tc.bDT != DTypeFloat32 || tc.cDT != DTypeFloat32) && !rt.DeviceInfo().Has16BitStorage {
				b.Skip("device lacks 16-bit storage support")
			}
			benchmarkMatMulShape(b, rt, tc.m, tc.n, tc.k, tc.transB, tc.aDT, tc.bDT, tc.cDT)
		})
	}
}

func BenchmarkViT384SDPA(b *testing.B) {
	rt, err := Open()
	if errors.Is(err, ErrBackendUnavailable) {
		b.Skipf("Vulkan backend unavailable: %v", err)
	}
	if err != nil {
		b.Fatalf("Open() failed: %v", err)
	}
	defer func() { _ = rt.Close() }()

	cases := []struct {
		name  string
		heads uint32
		seq   uint32
		dim   uint32
		f16   bool
	}{
		{"F32_1x6x2501x64", 6, 2501, 64, false},
		{"F16_1x6x2501x64", 6, 2501, 64, true},
		{"F32_1x12x2501x32", 12, 2501, 32, false},
		{"F16_1x12x2501x32", 12, 2501, 32, true},
		{"F32_1x6x626x64", 6, 626, 64, false},
		{"F16_1x6x626x64", 6, 626, 64, true},
	}

	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			if tc.f16 && !rt.DeviceInfo().Has16BitStorage {
				b.Skip("device lacks 16-bit storage support")
			}
			elemBytes := uint64(4)
			if tc.f16 {
				elemBytes = 2
			}
			byteSize := uint64(tc.heads) * uint64(tc.seq) * uint64(tc.dim) * elemBytes
			qBuf, err := rt.NewByteBuffer(byteSize)
			if err != nil {
				b.Fatalf("alloc Q: %v", err)
			}
			defer qBuf.Release()
			kBuf, err := rt.NewByteBuffer(byteSize)
			if err != nil {
				b.Fatalf("alloc K: %v", err)
			}
			defer kBuf.Release()
			vBuf, err := rt.NewByteBuffer(byteSize)
			if err != nil {
				b.Fatalf("alloc V: %v", err)
			}
			defer vBuf.Release()
			oBuf, err := rt.NewByteBuffer(byteSize)
			if err != nil {
				b.Fatalf("alloc O: %v", err)
			}
			defer oBuf.Release()

			spec := device.SDPASpec{
				Batch:    1,
				Heads:    tc.heads,
				SeqQ:     tc.seq,
				SeqK:     tc.seq,
				HeadDim:  tc.dim,
				ValueDim: tc.dim,
				Scale:    float32(1.0 / math.Sqrt(float64(tc.dim))),
				Float16:  tc.f16,
			}

			// Warm up pipeline compilation.
			warmup, err := rt.NewScope()
			if err != nil {
				b.Fatalf("warmup scope: %v", err)
			}
			if err := warmup.EncodeSDPA(qBuf, kBuf, vBuf, nil, oBuf, spec); err != nil {
				_ = warmup.Release()
				b.Fatalf("warmup encode: %v", err)
			}
			if err := warmup.Commit(); err != nil {
				_ = warmup.Release()
				b.Fatalf("warmup commit: %v", err)
			}
			if err := warmup.Wait(); err != nil {
				_ = warmup.Release()
				b.Fatalf("warmup wait: %v", err)
			}
			_ = warmup.Release()

			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				sc, err := rt.NewScope()
				if err != nil {
					b.Fatalf("NewScope: %v", err)
				}
				if err := sc.EncodeSDPA(qBuf, kBuf, vBuf, nil, oBuf, spec); err != nil {
					_ = sc.Release()
					b.Fatalf("EncodeSDPA: %v", err)
				}
				if err := sc.Commit(); err != nil {
					_ = sc.Release()
					b.Fatalf("Commit: %v", err)
				}
				if err := sc.Wait(); err != nil {
					_ = sc.Release()
					b.Fatalf("Wait: %v", err)
				}
				_ = sc.Release()
			}
			b.StopTimer()
		})
	}
}
