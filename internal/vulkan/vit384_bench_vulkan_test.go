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

func runBatchedScopeBench(b *testing.B, rt *Runtime, reps int, encode func(sc *Scope) error) {
	b.Helper()
	warmup, err := rt.NewScope()
	if err != nil {
		b.Fatalf("warmup scope: %v", err)
	}
	if err := encode(warmup); err != nil {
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
		for r := 0; r < reps; r++ {
			if err := encode(sc); err != nil {
				_ = sc.Release()
				b.Fatalf("encode: %v", err)
			}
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
	b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N*reps)/1e6, "ms/op")
}

func BenchmarkViT384NonSDPABreakdown(b *testing.B) {
	rt, err := Open()
	if errors.Is(err, ErrBackendUnavailable) {
		b.Skipf("Vulkan backend unavailable: %v", err)
	}
	if err != nil {
		b.Fatalf("Open() failed: %v", err)
	}
	defer func() { _ = rt.Close() }()

	const reps = 10

	for _, f16 := range []bool{true, false} {
		dtName := "F32"
		elemBytes := uint64(4)
		dtTag := DTypeFloat32
		if f16 {
			if !rt.DeviceInfo().Has16BitStorage {
				continue
			}
			dtName = "F16"
			elemBytes = 2
			dtTag = DTypeFloat16
		}

		// 1. LayerNorm [2501, 384] and [626, 384]
		for _, rows := range []uint32{2501, 626} {
			b.Run("LayerNorm_"+dtName+"_"+u32Str(rows)+"x384", func(b *testing.B) {
				const width = 384
				inBuf, err := rt.NewByteBuffer(uint64(rows) * width * elemBytes)
				if err != nil {
					b.Fatal(err)
				}
				defer inBuf.Release()
				wBuf, err := rt.NewByteBuffer(width * elemBytes)
				if err != nil {
					b.Fatal(err)
				}
				defer wBuf.Release()
				bBuf, err := rt.NewByteBuffer(width * elemBytes)
				if err != nil {
					b.Fatal(err)
				}
				defer bBuf.Release()
				outBuf, err := rt.NewByteBuffer(uint64(rows) * width * elemBytes)
				if err != nil {
					b.Fatal(err)
				}
				defer outBuf.Release()
				runBatchedScopeBench(b, rt, reps, func(sc *Scope) error {
					return sc.EncodeLayerNorm(inBuf, wBuf, bBuf, outBuf, rows, width, 1e-6, f16, dtTag, dtTag)
				})
			})
		}

		// 2. Transpose 4D [1, 2501, 6, 64] -> [1, 6, 2501, 64] (coalesced rank-3 [6, 2501, 64]) and reverse
		for _, seq := range []uint32{2501, 626} {
			b.Run("Transpose4D_Fwd_"+dtName+"_1x"+u32Str(seq)+"x6x64", func(b *testing.B) {
				count := seq * 6 * 64
				srcBuf, err := rt.NewByteBuffer(uint64(count) * elemBytes)
				if err != nil {
					b.Fatal(err)
				}
				defer srcBuf.Release()
				dstBuf, err := rt.NewByteBuffer(uint64(count) * elemBytes)
				if err != nil {
					b.Fatal(err)
				}
				defer dstBuf.Release()
				spec := device.TransposeSpec{
					Rank:       3,
					Count:      count,
					ElemBytes:  uint32(elemBytes),
					Dims:       [6]uint32{6, seq, 64},
					OutStrides: [6]uint32{seq * 64, 64, 1},
					InStrides:  [6]uint32{64, 384, 1},
				}
				runBatchedScopeBench(b, rt, reps, func(sc *Scope) error {
					return sc.EncodeTranspose(srcBuf, dstBuf, spec)
				})
			})

			b.Run("Transpose4D_Rev_"+dtName+"_1x6x"+u32Str(seq)+"x64", func(b *testing.B) {
				count := seq * 6 * 64
				srcBuf, err := rt.NewByteBuffer(uint64(count) * elemBytes)
				if err != nil {
					b.Fatal(err)
				}
				defer srcBuf.Release()
				dstBuf, err := rt.NewByteBuffer(uint64(count) * elemBytes)
				if err != nil {
					b.Fatal(err)
				}
				defer dstBuf.Release()
				spec := device.TransposeSpec{
					Rank:       3,
					Count:      count,
					ElemBytes:  uint32(elemBytes),
					Dims:       [6]uint32{seq, 6, 64},
					OutStrides: [6]uint32{384, 64, 1},
					InStrides:  [6]uint32{64, seq * 64, 1},
				}
				runBatchedScopeBench(b, rt, reps, func(sc *Scope) error {
					return sc.EncodeTranspose(srcBuf, dstBuf, spec)
				})
			})
		}

		// 3. GELU / GELUTanh / Erf [2501, 1536]
		for _, opCase := range []struct {
			name string
			op32 Op
			op16 Op
		}{
			{"GELU", OpGELU, OpGELUF16},
			{"GELUTanh", OpGELUTanh, OpGELUTanhF16},
			{"Erf", OpErf, OpErfF16},
		} {
			b.Run(opCase.name+"_"+dtName+"_2501x1536", func(b *testing.B) {
				const count = 2501 * 1536
				srcBuf, err := rt.NewByteBuffer(uint64(count) * elemBytes)
				if err != nil {
					b.Fatal(err)
				}
				defer srcBuf.Release()
				dstBuf, err := rt.NewByteBuffer(uint64(count) * elemBytes)
				if err != nil {
					b.Fatal(err)
				}
				defer dstBuf.Release()
				op := opCase.op32
				if f16 {
					op = opCase.op16
				}
				runBatchedScopeBench(b, rt, reps, func(sc *Scope) error {
					return sc.EncodeElementwise(srcBuf, nil, dstBuf, op)
				})
			})
		}

		// 4. Residual Add [2501, 384] and [2501, 1536]
		b.Run("Add_"+dtName+"_2501x384", func(b *testing.B) {
			const count = 2501 * 384
			aBuf, _ := rt.NewByteBuffer(uint64(count) * elemBytes)
			defer aBuf.Release()
			bBuf, _ := rt.NewByteBuffer(uint64(count) * elemBytes)
			defer bBuf.Release()
			cBuf, _ := rt.NewByteBuffer(uint64(count) * elemBytes)
			defer cBuf.Release()
			op := OpAdd
			if f16 {
				op = OpAddF16
			}
			runBatchedScopeBench(b, rt, reps, func(sc *Scope) error {
				return sc.EncodeElementwise(aBuf, bBuf, cBuf, op)
			})
		})

		// 5. Broadcast Bias Add [2501, 1536] + [1536] and AddRowVector [2501, 1536] + [1536]
		b.Run("BroadcastAddRow_"+dtName+"_2501x1536", func(b *testing.B) {
			const rows, cols = 2501, 1536
			const count = rows * cols
			lBuf, _ := rt.NewByteBuffer(uint64(count) * elemBytes)
			defer lBuf.Release()
			rBuf, _ := rt.NewByteBuffer(uint64(cols) * elemBytes)
			defer rBuf.Release()
			dBuf, _ := rt.NewByteBuffer(uint64(count) * elemBytes)
			defer dBuf.Release()
			spec := device.BroadcastSpec{
				Rank:         2,
				Count:        count,
				Dims:         [6]uint32{rows, cols},
				OutStrides:   [6]uint32{cols, 1},
				LeftStrides:  [6]uint32{cols, 1},
				RightStrides: [6]uint32{0, 1},
				Float16:      f16,
			}
			runBatchedScopeBench(b, rt, reps, func(sc *Scope) error {
				return sc.EncodeBroadcast(lBuf, rBuf, dBuf, device.BroadcastAdd, spec)
			})
		})

		b.Run("AddRowVector_"+dtName+"_2501x1536", func(b *testing.B) {
			const rows, cols = 2501, 1536
			lBuf, _ := rt.NewByteBuffer(uint64(rows*cols) * elemBytes)
			defer lBuf.Release()
			rBuf, _ := rt.NewByteBuffer(uint64(cols) * elemBytes)
			defer rBuf.Release()
			runBatchedScopeBench(b, rt, reps, func(sc *Scope) error {
				return sc.EncodeAddRowVector(lBuf, rBuf, rows, cols, f16)
			})
		})

		// 6. GridSample2D (deformable attention & spatial warp shapes)
		for _, gs := range []struct {
			name                string
			batch, ch, inH, inW uint32
			outH, outW          uint32
		}{
			{"B8_C32_50x50_Q300x4", 8, 32, 50, 50, 300, 4},
			{"B1_C256_50x50_Q300x4", 1, 256, 50, 50, 300, 4},
			{"B1_C384_50x50_Q50x50", 1, 384, 50, 50, 50, 50},
		} {
			b.Run("GridSample2D_"+dtName+"_"+gs.name, func(b *testing.B) {
				inBuf, _ := rt.NewByteBuffer(uint64(gs.batch*gs.ch*gs.inH*gs.inW) * elemBytes)
				defer inBuf.Release()
				gridBuf, _ := rt.NewByteBuffer(uint64(gs.batch*gs.outH*gs.outW*2) * elemBytes)
				defer gridBuf.Release()
				outBuf, _ := rt.NewByteBuffer(uint64(gs.batch*gs.ch*gs.outH*gs.outW) * elemBytes)
				defer outBuf.Release()
				spec := device.GridSample2DSpec{
					Batch: gs.batch, Channels: gs.ch,
					InH: gs.inH, InW: gs.inW,
					OutH: gs.outH, OutW: gs.outW,
					Mode:        device.GridSampleBilinear,
					PaddingMode: device.GridSamplePadZeros,
					Float16:     f16,
				}
				runBatchedScopeBench(b, rt, reps, func(sc *Scope) error {
					return sc.EncodeGridSample2D(inBuf, gridBuf, outBuf, spec)
				})
			})
		}

		// 7. TopK(N=2500, K=300)
		b.Run("TopK_"+dtName+"_N2500_K300", func(b *testing.B) {
			const n, k = 2500, 300
			inBuf, _ := rt.NewByteBuffer(uint64(n) * elemBytes)
			defer inBuf.Release()
			valBuf, _ := rt.NewByteBuffer(uint64(k) * elemBytes)
			defer valBuf.Release()
			idxBuf, _ := rt.NewByteBuffer(uint64(k) * 4)
			defer idxBuf.Release()
			// Populate non-constant input so TopK streaming exercises realistic merges.
			if f16 {
				bits := make([]uint16, n)
				for i := range bits {
					bits[i] = float32ToFloat16Bits(float32(((i*37+13)%1000)-500) * 0.01)
				}
				_ = inBuf.UploadUint16(bits)
			} else {
				vals := make([]float32, n)
				for i := range vals {
					vals[i] = float32(((i*37+13)%1000)-500) * 0.01
				}
				_ = inBuf.Upload(vals)
			}
			spec := device.TopKSpec{
				Outer: 1, AxisSize: n, Inner: 1, K: k, Largest: true, Float16: f16,
			}
			runBatchedScopeBench(b, rt, reps, func(sc *Scope) error {
				return sc.EncodeTopK(inBuf, valBuf, idxBuf, spec)
			})
		})
	}
}

func BenchmarkViT384OptimizationGuards(b *testing.B) {
	rt, err := Open()
	if errors.Is(err, ErrBackendUnavailable) {
		b.Skipf("Vulkan backend unavailable: %v", err)
	}
	if err != nil {
		b.Fatalf("Open() failed: %v", err)
	}
	defer func() { _ = rt.Close() }()

	const reps = 10

	for _, f16 := range []bool{true, false} {
		dtName := "F32"
		elemBytes := uint64(4)
		dtTag := DTypeFloat32
		if f16 {
			if !rt.DeviceInfo().Has16BitStorage {
				continue
			}
			dtName = "F16"
			elemBytes = 2
			dtTag = DTypeFloat16
		}

		// LayerNorm guards
		for _, tc := range []struct {
			name        string
			rows, width uint32
		}{
			{"1024x256", 1024, 256},
			{"64x768", 64, 768},
			{"16x1024", 16, 1024},
			{"32x384", 32, 384},
			{"128x385_odd", 128, 385},
		} {
			b.Run("LayerNorm_"+dtName+"_"+tc.name, func(b *testing.B) {
				inBuf, _ := rt.NewByteBuffer(uint64(tc.rows*tc.width) * elemBytes)
				defer inBuf.Release()
				wBuf, _ := rt.NewByteBuffer(uint64(tc.width) * elemBytes)
				defer wBuf.Release()
				bBuf, _ := rt.NewByteBuffer(uint64(tc.width) * elemBytes)
				defer bBuf.Release()
				outBuf, _ := rt.NewByteBuffer(uint64(tc.rows*tc.width) * elemBytes)
				defer outBuf.Release()
				runBatchedScopeBench(b, rt, reps, func(sc *Scope) error {
					return sc.EncodeLayerNorm(inBuf, wBuf, bBuf, outBuf, tc.rows, tc.width, 1e-6, f16, dtTag, dtTag)
				})
			})
		}

		// Transpose guards (H=12 D=32, small 4D, B=2 rank-4, odd inner)
		for _, tc := range []struct {
			name string
			spec device.TransposeSpec
		}{
			{
				"Fwd_1x2501x12x32",
				device.TransposeSpec{
					Rank: 3, Count: 2501 * 12 * 32, ElemBytes: uint32(elemBytes),
					Dims: [6]uint32{12, 2501, 32}, OutStrides: [6]uint32{2501 * 32, 32, 1}, InStrides: [6]uint32{32, 384, 1},
				},
			},
			{
				"Rev_1x12x2501x32",
				device.TransposeSpec{
					Rank: 3, Count: 2501 * 12 * 32, ElemBytes: uint32(elemBytes),
					Dims: [6]uint32{2501, 12, 32}, OutStrides: [6]uint32{384, 32, 1}, InStrides: [6]uint32{32, 2501 * 32, 1},
				},
			},
			{
				"Small_1x64x6x64",
				device.TransposeSpec{
					Rank: 3, Count: 64 * 6 * 64, ElemBytes: uint32(elemBytes),
					Dims: [6]uint32{6, 64, 64}, OutStrides: [6]uint32{64 * 64, 64, 1}, InStrides: [6]uint32{64, 384, 1},
				},
			},
			{
				"Rank4_2x128x8x32",
				device.TransposeSpec{
					Rank: 4, Count: 2 * 128 * 8 * 32, ElemBytes: uint32(elemBytes),
					Dims:       [6]uint32{2, 8, 128, 32},
					OutStrides: [6]uint32{8 * 128 * 32, 128 * 32, 32, 1},
					InStrides:  [6]uint32{128 * 8 * 32, 32, 8 * 32, 1},
				},
			},
			{
				"OddInner_1x64x6x13",
				device.TransposeSpec{
					Rank: 3, Count: 64 * 6 * 13, ElemBytes: uint32(elemBytes),
					Dims: [6]uint32{6, 64, 13}, OutStrides: [6]uint32{64 * 13, 13, 1}, InStrides: [6]uint32{13, 78, 1},
				},
			},
		} {
			b.Run("Transpose_"+dtName+"_"+tc.name, func(b *testing.B) {
				srcBuf, _ := rt.NewByteBuffer(uint64(tc.spec.Count) * elemBytes)
				defer srcBuf.Release()
				dstBuf, _ := rt.NewByteBuffer(uint64(tc.spec.Count) * elemBytes)
				defer dstBuf.Release()
				runBatchedScopeBench(b, rt, reps, func(sc *Scope) error {
					return sc.EncodeTranspose(srcBuf, dstBuf, tc.spec)
				})
			})
		}

		// BroadcastAddRow & AddRowVector guards
		for _, tc := range []struct {
			name       string
			rows, cols uint32
		}{
			{"2501x384", 2501, 384},
			{"626x1536", 626, 1536},
			{"64x256", 64, 256},
			{"256x13_odd", 256, 13},
		} {
			b.Run("BroadcastAddRow_"+dtName+"_"+tc.name, func(b *testing.B) {
				count := tc.rows * tc.cols
				lBuf, _ := rt.NewByteBuffer(uint64(count) * elemBytes)
				defer lBuf.Release()
				rBuf, _ := rt.NewByteBuffer(uint64(tc.cols) * elemBytes)
				defer rBuf.Release()
				dBuf, _ := rt.NewByteBuffer(uint64(count) * elemBytes)
				defer dBuf.Release()
				spec := device.BroadcastSpec{
					Rank: 2, Count: count, Dims: [6]uint32{tc.rows, tc.cols},
					OutStrides: [6]uint32{tc.cols, 1}, LeftStrides: [6]uint32{tc.cols, 1}, RightStrides: [6]uint32{0, 1},
					Float16: f16,
				}
				runBatchedScopeBench(b, rt, reps, func(sc *Scope) error {
					return sc.EncodeBroadcast(lBuf, rBuf, dBuf, device.BroadcastAdd, spec)
				})
			})
			b.Run("AddRowVector_"+dtName+"_"+tc.name, func(b *testing.B) {
				lBuf, _ := rt.NewByteBuffer(uint64(tc.rows*tc.cols) * elemBytes)
				defer lBuf.Release()
				rBuf, _ := rt.NewByteBuffer(uint64(tc.cols) * elemBytes)
				defer rBuf.Release()
				runBatchedScopeBench(b, rt, reps, func(sc *Scope) error {
					return sc.EncodeAddRowVector(lBuf, rBuf, tc.rows, tc.cols, f16)
				})
			})
		}

		// GELU guards
		for _, tc := range []struct {
			name  string
			count uint32
		}{
			{"626x1536", 626 * 1536},
			{"64x384", 64 * 384},
		} {
			b.Run("GELU_"+dtName+"_"+tc.name, func(b *testing.B) {
				srcBuf, _ := rt.NewByteBuffer(uint64(tc.count) * elemBytes)
				defer srcBuf.Release()
				dstBuf, _ := rt.NewByteBuffer(uint64(tc.count) * elemBytes)
				defer dstBuf.Release()
				op := OpGELU
				if f16 {
					op = OpGELUF16
				}
				runBatchedScopeBench(b, rt, reps, func(sc *Scope) error {
					return sc.EncodeElementwise(srcBuf, nil, dstBuf, op)
				})
			})
		}
	}
}

func u32Str(v uint32) string {
	if v == 0 {
		return "0"
	}
	var buf [16]byte
	i := len(buf)
	for v > 0 {
		i--
		buf[i] = byte('0' + v%10)
		v /= 10
	}
	return string(buf[i:])
}

func TestTransposeVec4AndOddEdgeParity(t *testing.T) {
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
		f16  bool
		spec device.TransposeSpec
	}{
		{
			"F16_Fwd_1x65x6x64", true,
			device.TransposeSpec{
				Rank: 3, Count: 65 * 6 * 64, ElemBytes: 2,
				Dims: [6]uint32{6, 65, 64}, OutStrides: [6]uint32{65 * 64, 64, 1}, InStrides: [6]uint32{64, 384, 1},
			},
		},
		{
			"F16_Rev_1x6x65x64", true,
			device.TransposeSpec{
				Rank: 3, Count: 65 * 6 * 64, ElemBytes: 2,
				Dims: [6]uint32{65, 6, 64}, OutStrides: [6]uint32{384, 64, 1}, InStrides: [6]uint32{64, 65 * 64, 1},
			},
		},
		{
			"F32_Fwd_1x65x6x64", false,
			device.TransposeSpec{
				Rank: 3, Count: 65 * 6 * 64, ElemBytes: 4,
				Dims: [6]uint32{6, 65, 64}, OutStrides: [6]uint32{65 * 64, 64, 1}, InStrides: [6]uint32{64, 384, 1},
			},
		},
		{
			"F32_Rev_1x6x65x64", false,
			device.TransposeSpec{
				Rank: 3, Count: 65 * 6 * 64, ElemBytes: 4,
				Dims: [6]uint32{65, 6, 64}, OutStrides: [6]uint32{384, 64, 1}, InStrides: [6]uint32{64, 65 * 64, 1},
			},
		},
		{
			"F16_Rank4_2x13x5x16", true,
			device.TransposeSpec{
				Rank: 4, Count: 2 * 13 * 5 * 16, ElemBytes: 2,
				Dims: [6]uint32{2, 5, 13, 16}, OutStrides: [6]uint32{5 * 13 * 16, 13 * 16, 16, 1}, InStrides: [6]uint32{13 * 5 * 16, 16, 5 * 16, 1},
			},
		},
		{
			"F32_Rank4_2x13x5x16", false,
			device.TransposeSpec{
				Rank: 4, Count: 2 * 13 * 5 * 16, ElemBytes: 4,
				Dims: [6]uint32{2, 5, 13, 16}, OutStrides: [6]uint32{5 * 13 * 16, 13 * 16, 16, 1}, InStrides: [6]uint32{13 * 5 * 16, 16, 5 * 16, 1},
			},
		},
		{
			"F16_EvenNon8_1x9x4x6", true,
			device.TransposeSpec{
				Rank: 3, Count: 9 * 4 * 6, ElemBytes: 2,
				Dims: [6]uint32{4, 9, 6}, OutStrides: [6]uint32{9 * 6, 6, 1}, InStrides: [6]uint32{6, 24, 1},
			},
		},
		{
			"F16_OddInner_1x7x5x13", true,
			device.TransposeSpec{
				Rank: 3, Count: 7 * 5 * 13, ElemBytes: 2,
				Dims: [6]uint32{5, 7, 13}, OutStrides: [6]uint32{7 * 13, 13, 1}, InStrides: [6]uint32{13, 65, 1},
			},
		},
		{
			"F32_OddInner_1x7x5x13", false,
			device.TransposeSpec{
				Rank: 3, Count: 7 * 5 * 13, ElemBytes: 4,
				Dims: [6]uint32{5, 7, 13}, OutStrides: [6]uint32{7 * 13, 13, 1}, InStrides: [6]uint32{13, 65, 1},
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if tc.f16 && !rt.DeviceInfo().Has16BitStorage {
				t.Skip("device lacks 16-bit storage support")
			}
			n := int(tc.spec.Count)
			elemBytes := uint64(tc.spec.ElemBytes)
			srcBuf, err := rt.NewByteBuffer(uint64(n) * elemBytes)
			if err != nil {
				t.Fatal(err)
			}
			defer srcBuf.Release()
			dstBuf, err := rt.NewByteBuffer(uint64(n) * elemBytes)
			if err != nil {
				t.Fatal(err)
			}
			defer dstBuf.Release()

			if tc.f16 {
				src := make([]uint16, n)
				for i := range src {
					src[i] = uint16((i*131 + 17) & 0xffff)
				}
				if err := srcBuf.UploadUint16(src); err != nil {
					t.Fatal(err)
				}
				sc, err := rt.NewScope()
				if err != nil {
					t.Fatal(err)
				}
				if err := sc.EncodeTranspose(srcBuf, dstBuf, tc.spec); err != nil {
					_ = sc.Release()
					t.Fatal(err)
				}
				if err := sc.Commit(); err != nil {
					_ = sc.Release()
					t.Fatal(err)
				}
				if err := sc.Wait(); err != nil {
					_ = sc.Release()
					t.Fatal(err)
				}
				_ = sc.Release()

				got := make([]uint16, n)
				if err := dstBuf.DownloadUint16(got); err != nil {
					t.Fatal(err)
				}
				for idx := uint32(0); idx < tc.spec.Count; idx++ {
					rem := idx
					inIdx := uint32(0)
					for d := uint32(0); d < tc.spec.Rank; d++ {
						c := rem / tc.spec.OutStrides[d]
						rem -= c * tc.spec.OutStrides[d]
						inIdx += c * tc.spec.InStrides[d]
					}
					if got[idx] != src[inIdx] {
						t.Fatalf("idx=%d got=0x%04x want=0x%04x (inIdx=%d)", idx, got[idx], src[inIdx], inIdx)
					}
				}
			} else {
				src := make([]float32, n)
				for i := range src {
					src[i] = float32(i)*0.25 - 10.0
				}
				if err := srcBuf.Upload(src); err != nil {
					t.Fatal(err)
				}
				sc, err := rt.NewScope()
				if err != nil {
					t.Fatal(err)
				}
				if err := sc.EncodeTranspose(srcBuf, dstBuf, tc.spec); err != nil {
					_ = sc.Release()
					t.Fatal(err)
				}
				if err := sc.Commit(); err != nil {
					_ = sc.Release()
					t.Fatal(err)
				}
				if err := sc.Wait(); err != nil {
					_ = sc.Release()
					t.Fatal(err)
				}
				_ = sc.Release()

				got := make([]float32, n)
				if err := dstBuf.Download(got); err != nil {
					t.Fatal(err)
				}
				for idx := uint32(0); idx < tc.spec.Count; idx++ {
					rem := idx
					inIdx := uint32(0)
					for d := uint32(0); d < tc.spec.Rank; d++ {
						c := rem / tc.spec.OutStrides[d]
						rem -= c * tc.spec.OutStrides[d]
						inIdx += c * tc.spec.InStrides[d]
					}
					if got[idx] != src[inIdx] {
						t.Fatalf("idx=%d got=%g want=%g (inIdx=%d)", idx, got[idx], src[inIdx], inIdx)
					}
				}
			}
		})
	}
}

func TestBroadcastRowVec4AndAddRowVectorParity(t *testing.T) {
	rt, err := Open()
	if errors.Is(err, ErrBackendUnavailable) {
		t.Skipf("Vulkan backend unavailable: %v", err)
	}
	if err != nil {
		t.Fatalf("Open() failed: %v", err)
	}
	defer func() { _ = rt.Close() }()

	shapes := []struct {
		name       string
		rows, cols uint32
	}{
		{"19x384_vec4", 19, 384},
		{"7x1536_vec4", 7, 1536},
		{"11x67_odd", 11, 67},
		{"11x12_narrow", 11, 12},
	}

	for _, f16 := range []bool{false, true} {
		if f16 && !rt.DeviceInfo().Has16BitStorage {
			continue
		}
		dtName := "F32"
		elemBytes := uint64(4)
		tol := 1e-5
		if f16 {
			dtName = "F16"
			elemBytes = 2
			tol = 5e-3
		}
		for _, sh := range shapes {
			for _, swap := range []bool{false, true} {
				for _, op := range []device.BroadcastOperation{
					device.BroadcastAdd,
					device.BroadcastSub,
					device.BroadcastMul,
					device.BroadcastDiv,
				} {
					name := dtName + "_" + sh.name + "_op" + u32Str(uint32(op))
					if swap {
						name += "_swap"
					}
					t.Run("Broadcast_"+name, func(t *testing.T) {
						count := int(sh.rows * sh.cols)
						mat := make([]float32, count)
						row := make([]float32, sh.cols)
						for i := range mat {
							mat[i] = float32(((i*7+3)%17)-8)*0.25 + 2.5
						}
						for i := range row {
							row[i] = float32(((i*5+1)%11)-5)*0.25 + 3.0
						}

						matBuf, _ := rt.NewByteBuffer(uint64(count) * elemBytes)
						defer matBuf.Release()
						rowBuf, _ := rt.NewByteBuffer(uint64(sh.cols) * elemBytes)
						defer rowBuf.Release()
						dstBuf, _ := rt.NewByteBuffer(uint64(count) * elemBytes)
						defer dstBuf.Release()

						if f16 {
							mb := make([]uint16, count)
							rb := make([]uint16, sh.cols)
							for i, v := range mat {
								mb[i] = float32ToFloat16Bits(v)
								mat[i] = f16ToF32(mb[i])
							}
							for i, v := range row {
								rb[i] = float32ToFloat16Bits(v)
								row[i] = f16ToF32(rb[i])
							}
							_ = matBuf.UploadUint16(mb)
							_ = rowBuf.UploadUint16(rb)
						} else {
							_ = matBuf.Upload(mat)
							_ = rowBuf.Upload(row)
						}

						spec := device.BroadcastSpec{
							Rank:       2,
							Count:      uint32(count),
							Dims:       [6]uint32{sh.rows, sh.cols},
							OutStrides: [6]uint32{sh.cols, 1},
							Float16:    f16,
						}
						lBuf, rBuf := matBuf, rowBuf
						if swap {
							lBuf, rBuf = rowBuf, matBuf
							spec.LeftStrides = [6]uint32{0, 1}
							spec.RightStrides = [6]uint32{sh.cols, 1}
						} else {
							spec.LeftStrides = [6]uint32{sh.cols, 1}
							spec.RightStrides = [6]uint32{0, 1}
						}

						sc, err := rt.NewScope()
						if err != nil {
							t.Fatal(err)
						}
						if err := sc.EncodeBroadcast(lBuf, rBuf, dstBuf, op, spec); err != nil {
							_ = sc.Release()
							t.Fatal(err)
						}
						if err := sc.Commit(); err != nil {
							_ = sc.Release()
							t.Fatal(err)
						}
						if err := sc.Wait(); err != nil {
							_ = sc.Release()
							t.Fatal(err)
						}
						_ = sc.Release()

						got := make([]float32, count)
						if f16 {
							bits := make([]uint16, count)
							_ = dstBuf.DownloadUint16(bits)
							for i, b := range bits {
								got[i] = f16ToF32(b)
							}
						} else {
							_ = dstBuf.Download(got)
						}

						var maxAbs float64
						for r := 0; r < int(sh.rows); r++ {
							for c := 0; c < int(sh.cols); c++ {
								a := mat[r*int(sh.cols)+c]
								b := row[c]
								if swap {
									a, b = b, a
								}
								var want float32
								switch op {
								case device.BroadcastAdd:
									want = a + b
								case device.BroadcastSub:
									want = a - b
								case device.BroadcastMul:
									want = a * b
								case device.BroadcastDiv:
									want = a / b
								}
								if d := math.Abs(float64(got[r*int(sh.cols)+c] - want)); d > maxAbs {
									maxAbs = d
								}
							}
						}
						if maxAbs >= tol {
							t.Fatalf("%s max_abs=%g >= %g", name, maxAbs, tol)
						}
					})
				}
			}

			t.Run("AddRowVector_"+dtName+"_"+sh.name, func(t *testing.T) {
				count := int(sh.rows * sh.cols)
				mat := make([]float32, count)
				row := make([]float32, sh.cols)
				for i := range mat {
					mat[i] = float32(((i*11+2)%19)-9) * 0.25
				}
				for i := range row {
					row[i] = float32(((i*3+1)%13)-6) * 0.125
				}
				valBuf, _ := rt.NewByteBuffer(uint64(count) * elemBytes)
				defer valBuf.Release()
				rowBuf, _ := rt.NewByteBuffer(uint64(sh.cols) * elemBytes)
				defer rowBuf.Release()
				if f16 {
					mb := make([]uint16, count)
					rb := make([]uint16, sh.cols)
					for i, v := range mat {
						mb[i] = float32ToFloat16Bits(v)
						mat[i] = f16ToF32(mb[i])
					}
					for i, v := range row {
						rb[i] = float32ToFloat16Bits(v)
						row[i] = f16ToF32(rb[i])
					}
					_ = valBuf.UploadUint16(mb)
					_ = rowBuf.UploadUint16(rb)
				} else {
					_ = valBuf.Upload(mat)
					_ = rowBuf.Upload(row)
				}
				sc, err := rt.NewScope()
				if err != nil {
					t.Fatal(err)
				}
				if err := sc.EncodeAddRowVector(valBuf, rowBuf, sh.rows, sh.cols, f16); err != nil {
					_ = sc.Release()
					t.Fatal(err)
				}
				if err := sc.Commit(); err != nil {
					_ = sc.Release()
					t.Fatal(err)
				}
				if err := sc.Wait(); err != nil {
					_ = sc.Release()
					t.Fatal(err)
				}
				_ = sc.Release()

				got := make([]float32, count)
				if f16 {
					bits := make([]uint16, count)
					_ = valBuf.DownloadUint16(bits)
					for i, b := range bits {
						got[i] = f16ToF32(b)
					}
				} else {
					_ = valBuf.Download(got)
				}
				var maxAbs float64
				for r := 0; r < int(sh.rows); r++ {
					for c := 0; c < int(sh.cols); c++ {
						want := mat[r*int(sh.cols)+c] + row[c]
						if d := math.Abs(float64(got[r*int(sh.cols)+c] - want)); d > maxAbs {
							maxAbs = d
						}
					}
				}
				if maxAbs >= tol {
					t.Fatalf("AddRowVector %s max_abs=%g >= %g", sh.name, maxAbs, tol)
				}
			})
		}
	}
}

func TestLayerNormVec4AndEdgeParity(t *testing.T) {
	rt, err := Open()
	if errors.Is(err, ErrBackendUnavailable) {
		t.Skipf("Vulkan backend unavailable: %v", err)
	}
	if err != nil {
		t.Fatalf("Open() failed: %v", err)
	}
	defer func() { _ = rt.Close() }()

	cases := []struct {
		name    string
		rows    uint32
		width   uint32
		f16     bool
		hasBias bool
		offset  float32
	}{
		{"F32_37x384_bias", 37, 384, false, true, 0.0},
		{"F32_37x384_nobias", 37, 384, false, false, 0.0},
		{"F16_37x384_bias", 37, 384, true, true, 0.0},
		{"F16_37x384_nobias", 37, 384, true, false, 0.0},
		{"F32_17x256_shifted", 17, 256, false, true, 1000.0},
		{"F16_17x256_shifted", 17, 256, true, true, 500.0},
		{"F32_260x768_stream", 260, 768, false, true, 0.0},
		{"F16_9x768_stream", 9, 768, true, true, 0.0},
		{"F32_13x385_odd", 13, 385, false, true, 0.0},
		{"F16_13x385_odd", 13, 385, true, true, 0.0},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if tc.f16 && !rt.DeviceInfo().Has16BitStorage {
				t.Skip("device lacks 16-bit storage support")
			}
			const eps = float32(1e-5)
			count := int(tc.rows * tc.width)
			in := make([]float32, count)
			w := make([]float32, tc.width)
			b := make([]float32, tc.width)
			for i := range in {
				in[i] = tc.offset + float32(((i*13+5)%23)-11)*0.125
			}
			for i := range w {
				w[i] = 0.75 + float32((i%7)-3)*0.1
				b[i] = float32((i%9)-4) * 0.05
			}

			elemBytes := uint64(4)
			dtTag := DTypeFloat32
			tol := 5e-5
			if tc.f16 {
				elemBytes = 2
				dtTag = DTypeFloat16
				tol = 5e-3
			}
			inBuf, _ := rt.NewByteBuffer(uint64(count) * elemBytes)
			defer inBuf.Release()
			wBuf, _ := rt.NewByteBuffer(uint64(tc.width) * elemBytes)
			defer wBuf.Release()
			var bBuf *Buffer
			if tc.hasBias {
				bBuf, _ = rt.NewByteBuffer(uint64(tc.width) * elemBytes)
				defer bBuf.Release()
			}
			outBuf, _ := rt.NewByteBuffer(uint64(count) * elemBytes)
			defer outBuf.Release()

			if tc.f16 {
				ib := make([]uint16, count)
				wb := make([]uint16, tc.width)
				bb := make([]uint16, tc.width)
				for i, v := range in {
					ib[i] = float32ToFloat16Bits(v)
					in[i] = f16ToF32(ib[i])
				}
				for i, v := range w {
					wb[i] = float32ToFloat16Bits(v)
					w[i] = f16ToF32(wb[i])
				}
				for i, v := range b {
					bb[i] = float32ToFloat16Bits(v)
					b[i] = f16ToF32(bb[i])
				}
				_ = inBuf.UploadUint16(ib)
				_ = wBuf.UploadUint16(wb)
				if bBuf != nil {
					_ = bBuf.UploadUint16(bb)
				}
			} else {
				_ = inBuf.Upload(in)
				_ = wBuf.Upload(w)
				if bBuf != nil {
					_ = bBuf.Upload(b)
				}
			}

			sc, err := rt.NewScope()
			if err != nil {
				t.Fatal(err)
			}
			if err := sc.EncodeLayerNorm(inBuf, wBuf, bBuf, outBuf, tc.rows, tc.width, eps, tc.f16, dtTag, dtTag); err != nil {
				_ = sc.Release()
				t.Fatal(err)
			}
			if err := sc.Commit(); err != nil {
				_ = sc.Release()
				t.Fatal(err)
			}
			if err := sc.Wait(); err != nil {
				_ = sc.Release()
				t.Fatal(err)
			}
			_ = sc.Release()

			got := make([]float32, count)
			if tc.f16 {
				bits := make([]uint16, count)
				_ = outBuf.DownloadUint16(bits)
				for i, v := range bits {
					got[i] = f16ToF32(v)
				}
			} else {
				_ = outBuf.Download(got)
			}

			var maxAbs float64
			for r := 0; r < int(tc.rows); r++ {
				base := r * int(tc.width)
				mean := 0.0
				for c := 0; c < int(tc.width); c++ {
					mean += float64(in[base+c])
				}
				mean /= float64(tc.width)
				variance := 0.0
				for c := 0; c < int(tc.width); c++ {
					d := float64(in[base+c]) - mean
					variance += d * d
				}
				variance /= float64(tc.width)
				invStd := 1.0 / math.Sqrt(variance+float64(eps))
				for c := 0; c < int(tc.width); c++ {
					want := (float64(in[base+c]) - mean) * invStd * float64(w[c])
					if tc.hasBias {
						want += float64(b[c])
					}
					if diff := math.Abs(float64(got[base+c]) - want); diff > maxAbs {
						maxAbs = diff
					}
				}
			}
			if maxAbs >= tol {
				t.Fatalf("%s max_abs=%g >= %g", tc.name, maxAbs, tol)
			}
		})
	}
}

func TestElementwiseF16Vec4AndOddParity(t *testing.T) {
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

	counts := []int{1536, 384, 19, 22}
	for _, n := range counts {
		src := make([]float32, n)
		rhs := make([]float32, n)
		srcBits := make([]uint16, n)
		rhsBits := make([]uint16, n)
		for i := 0; i < n; i++ {
			v := float32(((i*17+3)%41)-20) * 0.25
			if i == 0 {
				v = -12.0
			} else if i == 1 {
				v = 12.0
			} else if i == 2 {
				v = 0.0
			}
			srcBits[i] = float32ToFloat16Bits(v)
			src[i] = f16ToF32(srcBits[i])
			rv := float32(((i*11+5)%19)-9) * 0.125
			rhsBits[i] = float32ToFloat16Bits(rv)
			rhs[i] = f16ToF32(rhsBits[i])
		}

		srcBuf, _ := rt.NewByteBuffer(uint64(n * 2))
		rhsBuf, _ := rt.NewByteBuffer(uint64(n * 2))
		dstBuf, _ := rt.NewByteBuffer(uint64(n * 2))
		_ = srcBuf.UploadUint16(srcBits)
		_ = rhsBuf.UploadUint16(rhsBits)

		unaryCases := []struct {
			name string
			op   Op
			fn   func(float64) float64
		}{
			{"GELU", OpGELUF16, func(x float64) float64 { return 0.5 * x * (1.0 + math.Erf(x/math.Sqrt2)) }},
			{"GELUTanh", OpGELUTanhF16, func(x float64) float64 {
				return 0.5 * x * (1.0 + math.Tanh(math.Sqrt(2.0/math.Pi)*(x+0.044715*x*x*x)))
			}},
			{"Erf", OpErfF16, math.Erf},
		}
		for _, tc := range unaryCases {
			sc, err := rt.NewScope()
			if err != nil {
				t.Fatal(err)
			}
			if err := sc.EncodeElementwise(srcBuf, nil, dstBuf, tc.op); err != nil {
				_ = sc.Release()
				t.Fatal(err)
			}
			if err := sc.Commit(); err != nil {
				_ = sc.Release()
				t.Fatal(err)
			}
			if err := sc.Wait(); err != nil {
				_ = sc.Release()
				t.Fatal(err)
			}
			_ = sc.Release()

			outBits := make([]uint16, n)
			_ = dstBuf.DownloadUint16(outBits)
			var maxAbs float64
			for i := 0; i < n; i++ {
				got := float64(f16ToF32(outBits[i]))
				want := tc.fn(float64(src[i]))
				if d := math.Abs(got - want); d > maxAbs {
					maxAbs = d
				}
			}
			if maxAbs >= 1e-2 {
				t.Fatalf("%s n=%d max_abs=%g >= 1e-2", tc.name, n, maxAbs)
			}
		}

		for _, tc := range []struct {
			name string
			op   Op
			fn   func(a, b float64) float64
		}{
			{"Add", OpAddF16, func(a, b float64) float64 { return a + b }},
			{"Mul", OpMulF16, func(a, b float64) float64 { return a * b }},
		} {
			sc, err := rt.NewScope()
			if err != nil {
				t.Fatal(err)
			}
			if err := sc.EncodeElementwise(srcBuf, rhsBuf, dstBuf, tc.op); err != nil {
				_ = sc.Release()
				t.Fatal(err)
			}
			if err := sc.Commit(); err != nil {
				_ = sc.Release()
				t.Fatal(err)
			}
			if err := sc.Wait(); err != nil {
				_ = sc.Release()
				t.Fatal(err)
			}
			_ = sc.Release()

			outBits := make([]uint16, n)
			_ = dstBuf.DownloadUint16(outBits)
			var maxAbs float64
			for i := 0; i < n; i++ {
				got := float64(f16ToF32(outBits[i]))
				want := tc.fn(float64(src[i]), float64(rhs[i]))
				if d := math.Abs(got - want); d > maxAbs {
					maxAbs = d
				}
			}
			if maxAbs >= 1e-2 {
				t.Fatalf("%s n=%d max_abs=%g >= 1e-2", tc.name, n, maxAbs)
			}
		}

		srcBuf.Release()
		rhsBuf.Release()
		dstBuf.Release()
	}
}
