//go:build cgo && vulkan && !purego && (linux || darwin)

package vulkan

import (
	"encoding/binary"
	"errors"
	"math"
	"testing"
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
