//go:build cgo && vulkan && !purego && (linux || darwin)

package vulkan

import (
	"encoding/binary"
	"errors"
	"math"
	"testing"

	"github.com/GopherML/neuralnetwork/internal/device"
)

func f16ToF32(bits uint16) float32 {
	sign := uint32(bits&0x8000) << 16
	exp := uint32((bits >> 10) & 0x1f)
	mant := uint32(bits & 0x03ff)
	if exp == 0 {
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		fe := uint32(113)
		for mant&0x0400 == 0 {
			mant <<= 1
			fe--
		}
		mant &= 0x03ff
		return math.Float32frombits(sign | (fe << 23) | (mant << 13))
	}
	if exp == 31 {
		if mant == 0 {
			return math.Float32frombits(sign | 0x7f800000)
		}
		return math.Float32frombits(sign | 0x7fc00000 | (mant << 13))
	}
	return math.Float32frombits(sign | ((exp + 112) << 23) | (mant << 13))
}

func TestFillInt32AndCastInt32Float32(t *testing.T) {
	rt, err := Open()
	if errors.Is(err, ErrBackendUnavailable) {
		t.Skipf("Vulkan backend unavailable: %v", err)
	}
	if err != nil {
		t.Fatalf("Open() failed: %v", err)
	}
	defer func() { _ = rt.Close() }()

	const n = 517
	i32Buf, err := rt.NewByteBuffer(n * 4)
	if err != nil {
		t.Fatalf("NewByteBuffer i32: %v", err)
	}
	defer i32Buf.Release()

	f32Buf, err := rt.NewBuffer(n)
	if err != nil {
		t.Fatalf("NewBuffer f32: %v", err)
	}
	defer f32Buf.Release()

	i32Out, err := rt.NewByteBuffer(n * 4)
	if err != nil {
		t.Fatalf("NewByteBuffer i32Out: %v", err)
	}
	defer i32Out.Release()

	// 1) Test EncodeFillInt32
	scope, err := rt.NewScope()
	if err != nil {
		t.Fatalf("NewScope: %v", err)
	}
	if err := scope.EncodeFillInt32(i32Buf, -42); err != nil {
		t.Fatalf("EncodeFillInt32: %v", err)
	}
	if err := scope.EncodeCast(i32Buf, f32Buf, n, DTypeInt32, DTypeFloat32); err != nil {
		t.Fatalf("EncodeCast i32->f32: %v", err)
	}
	if err := scope.Commit(); err != nil {
		t.Fatalf("Commit: %v", err)
	}
	if err := scope.Wait(); err != nil {
		t.Fatalf("Wait: %v", err)
	}
	_ = scope.Release()

	gotF32 := make([]float32, n)
	if err := f32Buf.Download(gotF32); err != nil {
		t.Fatalf("Download f32: %v", err)
	}
	for i, v := range gotF32 {
		if v != -42.0 {
			t.Fatalf("FillInt32+Cast[%d] = %g, want -42", i, v)
		}
	}

	// 2) Test Int32 -> FP32 -> Int32 round-trip with varied values
	inBytes := make([]byte, n*4)
	wantI32 := make([]int32, n)
	for i := 0; i < n; i++ {
		val := int32((i%201)-100) * 17
		wantI32[i] = val
		binary.LittleEndian.PutUint32(inBytes[i*4:], uint32(val))
	}
	if err := i32Buf.UploadBytes(inBytes); err != nil {
		t.Fatalf("UploadBytes: %v", err)
	}

	scope2, err := rt.NewScope()
	if err != nil {
		t.Fatalf("NewScope 2: %v", err)
	}
	if err := scope2.EncodeCast(i32Buf, f32Buf, n, DTypeInt32, DTypeFloat32); err != nil {
		t.Fatalf("EncodeCast i32->f32: %v", err)
	}
	if err := scope2.EncodeCast(f32Buf, i32Out, n, DTypeFloat32, DTypeInt32); err != nil {
		t.Fatalf("EncodeCast f32->i32: %v", err)
	}
	if err := scope2.Commit(); err != nil {
		t.Fatalf("Commit 2: %v", err)
	}
	if err := scope2.Wait(); err != nil {
		t.Fatalf("Wait 2: %v", err)
	}
	_ = scope2.Release()

	outBytes := make([]byte, n*4)
	if err := i32Out.DownloadBytes(outBytes); err != nil {
		t.Fatalf("DownloadBytes: %v", err)
	}
	for i := 0; i < n; i++ {
		got := int32(binary.LittleEndian.Uint32(outBytes[i*4:]))
		if got != wantI32[i] {
			t.Fatalf("i32->f32->i32[%d] = %d, want %d", i, got, wantI32[i])
		}
	}
}

func TestMatMulLeftTransposeFP16(t *testing.T) {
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
		m = 19
		n = 23
		k = 17
	)
	aBits := make([]uint16, k*m)
	bBits := make([]uint16, k*n)
	for i := range aBits {
		aBits[i] = float32ToFloat16Bits(float32((i%11)-5) * 0.125)
	}
	for i := range bBits {
		bBits[i] = float32ToFloat16Bits(float32((i%9)-4) * 0.125)
	}

	aBuf, err := rt.NewByteBuffer(uint64(len(aBits) * 2))
	if err != nil {
		t.Fatalf("alloc A: %v", err)
	}
	defer aBuf.Release()
	bBuf, err := rt.NewByteBuffer(uint64(len(bBits) * 2))
	if err != nil {
		t.Fatalf("alloc B: %v", err)
	}
	defer bBuf.Release()
	cBuf, err := rt.NewByteBuffer(uint64(m * n * 2))
	if err != nil {
		t.Fatalf("alloc C: %v", err)
	}
	defer cBuf.Release()

	if err := aBuf.UploadUint16(aBits); err != nil {
		t.Fatalf("upload A: %v", err)
	}
	if err := bBuf.UploadUint16(bBits); err != nil {
		t.Fatalf("upload B: %v", err)
	}

	scope, err := rt.NewScope()
	if err != nil {
		t.Fatalf("NewScope: %v", err)
	}
	if err := scope.EncodeMatMulLeftTranspose(aBuf, bBuf, cBuf, m, n, k, DTypeFloat16, DTypeFloat16, DTypeFloat16); err != nil {
		t.Fatalf("EncodeMatMulLeftTranspose FP16: %v", err)
	}
	if err := scope.Commit(); err != nil {
		t.Fatalf("Commit: %v", err)
	}
	if err := scope.Wait(); err != nil {
		t.Fatalf("Wait: %v", err)
	}
	_ = scope.Release()

	gotBits := make([]uint16, m*n)
	if err := cBuf.DownloadUint16(gotBits); err != nil {
		t.Fatalf("download C: %v", err)
	}

	var maxAbs float64
	for row := 0; row < m; row++ {
		for col := 0; col < n; col++ {
			var acc float64
			for inner := 0; inner < k; inner++ {
				acc += float64(f16ToF32(aBits[inner*m+row])) * float64(f16ToF32(bBits[inner*n+col]))
			}
			got := f16ToF32(gotBits[row*n+col])
			if math.IsNaN(float64(got)) {
				t.Fatalf("NaN at (%d,%d)", row, col)
			}
			if diff := math.Abs(float64(got) - acc); diff > maxAbs {
				maxAbs = diff
			}
		}
	}
	if maxAbs >= 1e-2 {
		t.Fatalf("MatMulLeftTranspose FP16 max_abs=%g >= 1e-2", maxAbs)
	}
}

func TestTierA64x64MatMulBatchedSDPAAndScopeBarriers(t *testing.T) {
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

	// 1) Multi-tile 64x64 MatMul FP16 (normal & NT) + BatchedMatMul FP16 (normal & NT) + MatMulLeftTranspose FP16
	const (
		m = 71
		n = 67
		k = 35
	)
	aBits := make([]uint16, m*k)
	bBits := make([]uint16, k*n)
	for i := range aBits {
		aBits[i] = float32ToFloat16Bits(float32((i%11)-5) * 0.0625)
	}
	for i := range bBits {
		bBits[i] = float32ToFloat16Bits(float32((i%9)-4) * 0.0625)
	}

	for _, transposeB := range []bool{false, true} {
		aBuf, err := rt.NewByteBuffer(uint64(len(aBits) * 2))
		if err != nil {
			t.Fatalf("alloc A: %v", err)
		}
		bBuf, err := rt.NewByteBuffer(uint64(len(bBits) * 2))
		if err != nil {
			aBuf.Release()
			t.Fatalf("alloc B: %v", err)
		}
		cBuf, err := rt.NewByteBuffer(uint64(m * n * 2))
		if err != nil {
			aBuf.Release()
			bBuf.Release()
			t.Fatalf("alloc C: %v", err)
		}
		cCopy, err := rt.NewByteBuffer(uint64(m * n * 2))
		if err != nil {
			aBuf.Release()
			bBuf.Release()
			cBuf.Release()
			t.Fatalf("alloc cCopy: %v", err)
		}
		if err := aBuf.UploadUint16(aBits); err != nil {
			t.Fatalf("upload A: %v", err)
		}
		if err := bBuf.UploadUint16(bBits); err != nil {
			t.Fatalf("upload B: %v", err)
		}

		// Also exercises compute -> compute (same pipeline) -> copy -> compute barrier transitions.
		scope, err := rt.NewScope()
		if err != nil {
			t.Fatalf("NewScope: %v", err)
		}
		if err := scope.EncodeMatMulTyped(aBuf, bBuf, cBuf, m, n, k, transposeB, DTypeFloat16, DTypeFloat16, DTypeFloat16); err != nil {
			t.Fatalf("EncodeMatMulTyped #1: %v", err)
		}
		if err := scope.EncodeMatMulTyped(aBuf, bBuf, cBuf, m, n, k, transposeB, DTypeFloat16, DTypeFloat16, DTypeFloat16); err != nil {
			t.Fatalf("EncodeMatMulTyped #2: %v", err)
		}
		if err := scope.EncodeCopy(cBuf, cCopy); err != nil {
			t.Fatalf("EncodeCopy: %v", err)
		}
		bSpec := device.BatchedMatMulSpec{
			M:               m,
			N:               n,
			K:               k,
			TotalBatches:    1,
			BatchRank:       1,
			RightTransposed: transposeB,
			Float16:         true,
			OutBatchStrides: [4]uint32{1},
		}
		if err := scope.EncodeBatchedMatMul(aBuf, bBuf, cBuf, bSpec); err != nil {
			t.Fatalf("EncodeBatchedMatMul: %v", err)
		}
		if err := scope.Commit(); err != nil {
			t.Fatalf("Commit: %v", err)
		}
		if err := scope.Wait(); err != nil {
			t.Fatalf("Wait: %v", err)
		}
		_ = scope.Release()

		gotMM := make([]uint16, m*n)
		gotBMM := make([]uint16, m*n)
		if err := cCopy.DownloadUint16(gotMM); err != nil {
			t.Fatalf("download cCopy: %v", err)
		}
		if err := cBuf.DownloadUint16(gotBMM); err != nil {
			t.Fatalf("download cBuf: %v", err)
		}
		aBuf.Release()
		bBuf.Release()
		cBuf.Release()
		cCopy.Release()

		var maxMM, maxBMM float64
		for r := 0; r < m; r++ {
			for c := 0; c < n; c++ {
				var acc float64
				for inner := 0; inner < k; inner++ {
					bv := f16ToF32(bBits[inner*n+c])
					if transposeB {
						bv = f16ToF32(bBits[c*k+inner])
					}
					acc += float64(f16ToF32(aBits[r*k+inner])) * float64(bv)
				}
				if d := math.Abs(float64(f16ToF32(gotMM[r*n+c])) - acc); d > maxMM {
					maxMM = d
				}
				if d := math.Abs(float64(f16ToF32(gotBMM[r*n+c])) - acc); d > maxBMM {
					maxBMM = d
				}
			}
		}
		if maxMM >= 1e-2 || maxBMM >= 1e-2 {
			t.Fatalf("64x64 tB=%v parity failed: maxMM=%g maxBMM=%g", transposeB, maxMM, maxBMM)
		}
	}

	// 2) SDPA FP16 multi-tile Bc=32 (SeqQ=35, SeqK=71), D=200, Dv=200, with all-(-inf) masked row 0.
	const (
		sq = 35
		sk = 71
		hd = 200
		vd = 200
	)
	qBits := make([]uint16, sq*hd)
	kBits := make([]uint16, sk*hd)
	vBits := make([]uint16, sk*vd)
	mBits := make([]uint16, sq*sk)
	for i := range qBits {
		qBits[i] = float32ToFloat16Bits(float32((i%13)-6) * 0.05)
	}
	for i := range kBits {
		kBits[i] = float32ToFloat16Bits(float32((i%11)-5) * 0.05)
	}
	for i := range vBits {
		vBits[i] = float32ToFloat16Bits(float32((i%9)-4) * 0.0625)
	}
	negInfF16 := float32ToFloat16Bits(float32(math.Inf(-1)))
	for q := 0; q < sq; q++ {
		for kk := 0; kk < sk; kk++ {
			if q == 0 || (q > 10 && kk > q) {
				mBits[q*sk+kk] = negInfF16
			}
		}
	}

	qBuf, err := rt.NewByteBuffer(uint64(len(qBits) * 2))
	if err != nil {
		t.Fatalf("alloc Q: %v", err)
	}
	defer qBuf.Release()
	kBuf, err := rt.NewByteBuffer(uint64(len(kBits) * 2))
	if err != nil {
		t.Fatalf("alloc K: %v", err)
	}
	defer kBuf.Release()
	vBuf, err := rt.NewByteBuffer(uint64(len(vBits) * 2))
	if err != nil {
		t.Fatalf("alloc V: %v", err)
	}
	defer vBuf.Release()
	mBuf, err := rt.NewByteBuffer(uint64(len(mBits) * 2))
	if err != nil {
		t.Fatalf("alloc M: %v", err)
	}
	defer mBuf.Release()
	oBuf, err := rt.NewByteBuffer(uint64(sq * vd * 2))
	if err != nil {
		t.Fatalf("alloc O: %v", err)
	}
	defer oBuf.Release()

	_ = qBuf.UploadUint16(qBits)
	_ = kBuf.UploadUint16(kBits)
	_ = vBuf.UploadUint16(vBits)
	_ = mBuf.UploadUint16(mBits)

	scale := float32(1.0 / math.Sqrt(float64(hd)))
	scope, err := rt.NewScope()
	if err != nil {
		t.Fatalf("NewScope SDPA: %v", err)
	}
	if err := scope.EncodeSDPA(qBuf, kBuf, vBuf, mBuf, oBuf, device.SDPASpec{
		Batch:       1,
		Heads:       1,
		SeqQ:        sq,
		SeqK:        sk,
		HeadDim:     hd,
		ValueDim:    vd,
		Scale:       scale,
		HasMask:     true,
		MaskStrides: [4]uint32{0, 0, sk, 1},
		Float16:     true,
	}); err != nil {
		t.Fatalf("EncodeSDPA: %v", err)
	}
	if err := scope.Commit(); err != nil {
		t.Fatalf("Commit SDPA: %v", err)
	}
	if err := scope.Wait(); err != nil {
		t.Fatalf("Wait SDPA: %v", err)
	}
	_ = scope.Release()

	gotO := make([]uint16, sq*vd)
	if err := oBuf.DownloadUint16(gotO); err != nil {
		t.Fatalf("download O: %v", err)
	}
	// Row 0 is all -inf masked -> must be exactly 0.0 (no NaNs).
	for c := 0; c < vd; c++ {
		v := f16ToF32(gotO[c])
		if math.IsNaN(float64(v)) || v != 0.0 {
			t.Fatalf("SDPA all-masked row 0 col %d = %g, want 0", c, v)
		}
	}
	// Check numerical parity for rows 1..sq-1.
	var maxDiff float64
	scores := make([]float64, sk)
	for q := 1; q < sq; q++ {
		maxS := math.Inf(-1)
		for kk := 0; kk < sk; kk++ {
			dot := 0.0
			for d := 0; d < hd; d++ {
				dot += float64(f16ToF32(qBits[q*hd+d])) * float64(f16ToF32(kBits[kk*hd+d]))
			}
			s := dot*float64(scale) + float64(f16ToF32(mBits[q*sk+kk]))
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
		for c := 0; c < vd; c++ {
			want := 0.0
			for kk := 0; kk < sk; kk++ {
				want += (scores[kk] / sum) * float64(f16ToF32(vBits[kk*vd+c]))
			}
			got := f16ToF32(gotO[q*vd+c])
			if math.IsNaN(float64(got)) {
				t.Fatalf("SDPA NaN at (%d,%d)", q, c)
			}
			if diff := math.Abs(float64(got) - want); diff > maxDiff {
				maxDiff = diff
			}
		}
	}
	if maxDiff >= 2e-2 {
		t.Fatalf("SDPA D=200 Dv=200 SeqK=71 maxDiff=%g >= 2e-2", maxDiff)
	}
}
