package gpu

import (
	"context"
	"encoding/binary"
	"errors"
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func Test_KQuantDTypeMetadata(t *testing.T) {
	type testcase struct {
		dtype       DType
		valid       bool
		quantized   bool
		bytes       uint64
		blockSize   uint64
		blockBytes  uint64
		stringValue string
	}

	var tests = []testcase{
		{dtype: Q4_K, valid: true, quantized: true, bytes: 0, blockSize: 256, blockBytes: 144, stringValue: "q4_k"},
		{dtype: Q6_K, valid: true, quantized: true, bytes: 0, blockSize: 256, blockBytes: 210, stringValue: "q6_k"},
	}

	for _, tt := range tests {
		if tt.dtype.Valid() != tt.valid ||
			tt.dtype.IsQuantized() != tt.quantized ||
			tt.dtype.Bytes() != tt.bytes ||
			tt.dtype.BlockSize() != tt.blockSize ||
			tt.dtype.BlockBytes() != tt.blockBytes ||
			tt.dtype.String() != tt.stringValue {
			t.Fatalf("DType(%d) = (valid=%t, quant=%t, bytes=%d, blockSize=%d, blockBytes=%d, str=%q), want (%t, %t, %d, %d, %d, %q)",
				tt.dtype, tt.dtype.Valid(), tt.dtype.IsQuantized(), tt.dtype.Bytes(), tt.dtype.BlockSize(), tt.dtype.BlockBytes(), tt.dtype.String(),
				tt.valid, tt.quantized, tt.bytes, tt.blockSize, tt.blockBytes, tt.stringValue)
		}
	}
}

// buildManualQ4_KBlock constructs a canonical ggml block_q4_K (144 bytes) from
// explicit d, dmin, 8 6-bit scales, 8 6-bit mins, and 256 4-bit quants.
func buildManualQ4_KBlock(d, dmin float32, sc, mn [8]uint8, quants [256]uint8) (block []byte) {
	block = make([]byte, QuantBlockBytesQ4_K)
	binary.LittleEndian.PutUint16(block[0:2], Float32ToFloat16(d))
	binary.LittleEndian.PutUint16(block[2:4], Float32ToFloat16(dmin))

	var scales = block[4:16]
	for j := range 4 {
		scales[j] = sc[j] & 63
		scales[j+4] = mn[j] & 63
	}
	for j := 4; j < 8; j++ {
		scales[j+4] = (sc[j] & 0x0f) | ((mn[j] & 0x0f) << 4)
		scales[j-4] |= ((sc[j] >> 4) & 3) << 6
		scales[j] |= ((mn[j] >> 4) & 3) << 6
	}

	var qs = block[16:144]
	for chunk := range 4 {
		for l := range 32 {
			var (
				lo = quants[chunk*64+l] & 0x0f
				hi = quants[chunk*64+32+l] & 0x0f
			)
			qs[chunk*32+l] = lo | (hi << 4)
		}
	}
	return block
}

// buildManualQ6_KBlock constructs a canonical ggml block_q6_K (210 bytes) from
// explicit d, 16 signed int8 scales, and 256 6-bit unsigned quants (0..63,
// decoded with -32 offset).
func buildManualQ6_KBlock(d float32, scales [16]int8, quants [256]uint8) (block []byte) {
	block = make([]byte, QuantBlockBytesQ6_K)
	for half := range 2 {
		var (
			n     = half * 128
			qlOff = half * 64
			qhOff = 128 + half*32
		)
		for l := range 32 {
			var (
				q1 = quants[n+l] & 63
				q2 = quants[n+l+32] & 63
				q3 = quants[n+l+64] & 63
				q4 = quants[n+l+96] & 63
			)
			block[qlOff+l] = (q1 & 0x0f) | ((q3 & 0x0f) << 4)
			block[qlOff+l+32] = (q2 & 0x0f) | ((q4 & 0x0f) << 4)
			block[qhOff+l] = ((q1 >> 4) & 3) | (((q2 >> 4) & 3) << 2) | (((q3 >> 4) & 3) << 4) | (((q4 >> 4) & 3) << 6)
		}
	}
	for i := range 16 {
		block[192+i] = byte(scales[i])
	}
	binary.LittleEndian.PutUint16(block[208:210], Float32ToFloat16(d))
	return block
}

func Test_Q4_KBitLevelLayout(t *testing.T) {
	// Exercise every 6-bit scale/min position (j<4 and j>=4 including upper 2 bits),
	// every chunk (0..3), and both low and high nibbles, verifying exact ggml sign:
	// val = d * sc * q - dmin * m.
	var (
		d      float32 = 0.25
		dmin   float32 = 0.125
		sc             = [8]uint8{1, 17, 33, 63, 48, 21, 55, 62}
		mn             = [8]uint8{0, 12, 41, 63, 19, 52, 37, 61}
		quants [256]uint8
	)
	for i := range 256 {
		quants[i] = uint8((i*7 + 3) & 0x0f)
	}

	var block = buildManualQ4_KBlock(d, dmin, sc, mn, quants)
	if len(block) != QuantBlockBytesQ4_K {
		t.Fatalf("Q4_K block length = %d, want %d", len(block), QuantBlockBytesQ4_K)
	}

	// Independently verify getScaleMinK4 for all j = 0..7.
	for j := range 8 {
		var gotSC, gotMN = getScaleMinK4(j, block[4:16])
		if gotSC != sc[j] || gotMN != mn[j] {
			t.Fatalf("getScaleMinK4(%d) = (%d, %d), want (%d, %d)", j, gotSC, gotMN, sc[j], mn[j])
		}
	}

	var decoded, err = DequantizeQ4_K(block)
	requireError(t, err, nil)
	if len(decoded) != QuantBlockSizeK {
		t.Fatalf("decoded length = %d, want %d", len(decoded), QuantBlockSizeK)
	}
	for i := range 256 {
		var (
			sub  = i / 32
			want = float32((d*float32(sc[sub]))*float32(quants[i])) - (dmin * float32(mn[sub]))
		)
		if decoded[i] != want {
			t.Fatalf("Q4_K element[%d] (sub=%d, q=%d, sc=%d, mn=%d) = %g, want %g",
				i, sub, quants[i], sc[sub], mn[sub], decoded[i], want)
		}
	}
}

func Test_Q6_KBitLevelLayout(t *testing.T) {
	// Exercise both 128-element halves, all 4 quads (+0, +32, +64, +96),
	// lower 4 bits (ql) + upper 2 bits (qh), -32 offset, and all 16 signed int8
	// scales including negative scales and -128 / +127 extremes.
	var (
		d      float32 = 0.0625
		scales         = [16]int8{-128, -64, -31, -1, 0, 1, 15, 32, -127, -45, -10, 7, 23, 63, 100, 127}
		quants [256]uint8
	)
	for i := range 256 {
		quants[i] = uint8((i*13 + 5) & 63)
	}

	var block = buildManualQ6_KBlock(d, scales, quants)
	if len(block) != QuantBlockBytesQ6_K {
		t.Fatalf("Q6_K block length = %d, want %d", len(block), QuantBlockBytesQ6_K)
	}

	var decoded, err = DequantizeQ6_K(block)
	requireError(t, err, nil)
	if len(decoded) != QuantBlockSizeK {
		t.Fatalf("decoded length = %d, want %d", len(decoded), QuantBlockSizeK)
	}
	for i := range 256 {
		var (
			sb   = i / 16
			want = d * float32(scales[sb]) * float32(int(quants[i])-32)
		)
		if decoded[i] != want {
			t.Fatalf("Q6_K element[%d] (sb=%d, q=%d, sc=%d) = %g, want %g",
				i, sb, quants[i], scales[sb], decoded[i], want)
		}
	}
}

func Test_QuantizeDequantizeQ4_KAndQ6_K(t *testing.T) {
	// Invalid lengths return ErrInvalid.
	for _, length := range []int{0, 1, 32, 128, 255, 257, 511} {
		var _, err4 = QuantizeQ4_K(make([]float32, length))
		requireError(t, err4, ErrInvalid)
		var _, err6 = QuantizeQ6_K(make([]float32, length))
		requireError(t, err6, ErrInvalid)
	}
	for _, length := range []int{0, 1, 143, 145, 287} {
		var _, err = DequantizeQ4_K(make([]byte, length))
		requireError(t, err, ErrInvalid)
	}
	for _, length := range []int{0, 1, 209, 211, 419} {
		var _, err = DequantizeQ6_K(make([]byte, length))
		requireError(t, err, ErrInvalid)
	}

	// Zero superblocks round-trip to exact zeros.
	var zeros = make([]float32, QuantBlockSizeK)
	var z4, errZ4 = QuantizeQ4_K(zeros)
	requireError(t, errZ4, nil)
	if len(z4) != QuantBlockBytesQ4_K {
		t.Fatalf("Q4_K zero length = %d, want %d", len(z4), QuantBlockBytesQ4_K)
	}
	var dz4, errDZ4 = DequantizeQ4_K(z4)
	requireError(t, errDZ4, nil)
	if !slices.Equal(dz4, zeros) {
		t.Fatalf("Q4_K zero round-trip mismatch")
	}

	var z6, errZ6 = QuantizeQ6_K(zeros)
	requireError(t, errZ6, nil)
	if len(z6) != QuantBlockBytesQ6_K {
		t.Fatalf("Q6_K zero length = %d, want %d", len(z6), QuantBlockBytesQ6_K)
	}
	var dz6, errDZ6 = DequantizeQ6_K(z6)
	requireError(t, errDZ6, nil)
	if !slices.Equal(dz6, zeros) {
		t.Fatalf("Q6_K zero round-trip mismatch")
	}

	// Random 2-superblock round-trip accuracy check (Q6_K should have tighter error than Q4_K).
	var (
		rng   = rand.New(rand.NewPCG(0x4b6b01, 0x12345))
		input = make([]float32, 2*QuantBlockSizeK)
	)
	for i := range input {
		input[i] = 2*rng.Float32() - 1
	}

	var enc4, errQ4 = QuantizeQ4_K(input)
	requireError(t, errQ4, nil)
	var dec4, errD4 = DequantizeQ4_K(enc4)
	requireError(t, errD4, nil)

	var enc6, errQ6 = QuantizeQ6_K(input)
	requireError(t, errQ6, nil)
	var dec6, errD6 = DequantizeQ6_K(enc6)
	requireError(t, errD6, nil)

	var maxErr4, maxErr6 float64
	for i, want := range input {
		var e4 = math.Abs(float64(dec4[i] - want))
		var e6 = math.Abs(float64(dec6[i] - want))
		if e4 > maxErr4 {
			maxErr4 = e4
		}
		if e6 > maxErr6 {
			maxErr6 = e6
		}
	}
	if maxErr4 > 0.15 {
		t.Fatalf("Q4_K max round-trip error = %g, want <= 0.15", maxErr4)
	}
	if maxErr6 > 0.05 {
		t.Fatalf("Q6_K max round-trip error = %g, want <= 0.05", maxErr6)
	}
	if maxErr6 >= maxErr4 {
		t.Fatalf("expected Q6_K maxErr (%g) < Q4_K maxErr (%g)", maxErr6, maxErr4)
	}

	// NaN propagation.
	var nanBlock = make([]float32, QuantBlockSizeK)
	nanBlock[137] = float32(math.NaN())
	var nan4, errN4 = QuantizeQ4_K(nanBlock)
	requireError(t, errN4, nil)
	var dnan4, errDN4 = DequantizeQ4_K(nan4)
	requireError(t, errDN4, nil)
	if !math.IsNaN(float64(dnan4[137])) {
		t.Fatalf("Q4_K NaN did not propagate: got %g", dnan4[137])
	}
	var nan6, errN6 = QuantizeQ6_K(nanBlock)
	requireError(t, errN6, nil)
	var dnan6, errDN6 = DequantizeQ6_K(nan6)
	requireError(t, errDN6, nil)
	if !math.IsNaN(float64(dnan6[137])) {
		t.Fatalf("Q6_K NaN did not propagate: got %g", dnan6[137])
	}
}

func Test_KQuantTensorValidationAndCPUReference(t *testing.T) {
	var (
		b   fakeBackend
		dev = newDevice(&b, 1024*1024)
		ctx = context.Background()
	)

	// Invalid shapes: non-rank-2, non-positive, K not multiple of 256 (including K=32, 64, 128, 255, 257).
	for _, dtype := range []DType{Q4_K, Q6_K} {
		for _, shape := range [][]int64{
			{256},
			{1, 1, 256},
			{0, 256},
			{2, -256},
			{2, 32},
			{2, 64},
			{2, 128},
			{2, 255},
			{2, 257},
			{math.MaxInt64, 256},
		} {
			var out, err = dev.NewTensorWithDType(shape, dtype)
			if out != nil || !errors.Is(err, ErrInvalid) {
				t.Fatalf("NewTensorWithDType(%v, %s) = %v, %v, want nil and ErrInvalid", shape, dtype, out, err)
			}
		}
	}

	// Device byte limit enforcement.
	var tinyDev = newDevice(&b, 200)
	if out, err := tinyDev.NewTensorWithDType([]int64{2, 256}, Q4_K); out != nil || !errors.Is(err, ErrInvalid) {
		t.Fatalf("Q4_K over limit = %v, %v, want ErrInvalid", out, err)
	}
	if out, err := tinyDev.NewTensorWithDType([]int64{1, 256}, Q6_K); out != nil || !errors.Is(err, ErrInvalid) {
		t.Fatalf("Q6_K over limit = %v, %v, want ErrInvalid", out, err)
	}

	// Exact byte sizes, transfers, GatherRows, and CPU MatMulRightTranspose via Scope.
	const (
		m = int64(3)
		k = int64(256)
		n = int64(3)
	)
	var (
		rng   = rand.New(rand.NewPCG(0x4b6b02, 0x9999))
		leftV = make([]float32, m*k)
		wV    = make([]float32, n*k)
	)
	for i := range leftV {
		leftV[i] = 2*rng.Float32() - 1
	}
	for i := range wV {
		wV[i] = 2*rng.Float32() - 1
	}

	for _, dtype := range []DType{Q4_K, Q6_K} {
		t.Run(dtype.String(), func(t *testing.T) {
			var (
				left      = requireTensor(t, dev, m, k)
				weight    = requireTensorWithDType(t, dev, dtype, n, k)
				weightCp  = requireTensorWithDType(t, dev, dtype, n, k)
				out       = requireTensor(t, dev, m, n)
				gathered  = requireTensor(t, dev, 2, k)
				gathQuant = requireTensorWithDType(t, dev, dtype, 2, k)
				wantBytes = uint64(n*(k/QuantBlockSizeK)) * dtype.BlockBytes()
			)
			if weight.Bytes() != wantBytes {
				t.Fatalf("weight.Bytes() = %d, want %d", weight.Bytes(), wantBytes)
			}
			requireError(t, left.Upload(leftV), nil)
			requireError(t, weight.UploadFloat32As(wV), nil)

			// Byte transfer and DownloadFloat32Into round-trip.
			var raw = make([]byte, weight.Bytes())
			requireError(t, weight.DownloadBytesInto(raw), nil)
			var deq = make([]float32, n*k)
			requireError(t, weight.DownloadFloat32Into(deq), nil)

			// Non-transposed MatMul must reject K-quant weights.
			var (
				badScope = requireScope(t, dev)
				sqLeft   = requireTensor(t, dev, 1, 256)
				sqWeight = requireTensorWithDType(t, dev, dtype, 256, 256)
				sqOut    = requireTensor(t, dev, 1, 256)
			)
			requireError(t, sqLeft.Upload(make([]float32, 256)), nil)
			requireError(t, sqWeight.UploadBytes(make([]byte, sqWeight.Bytes())), nil)
			requireError(t, badScope.MatMul(sqLeft, sqWeight, sqOut), ErrInvalid)
			requireError(t, badScope.Close(), nil)

			// Valid Copy, GatherRows (same-dtype & dequantizing), and MatMulRightTranspose.
			var scope = requireScope(t, dev)
			requireError(t, scope.Copy(weight, weightCp), nil)
			requireError(t, scope.GatherRows(weight, []int64{2, 0}, gathered), nil)
			requireError(t, scope.GatherRows(weight, []int64{2, 0}, gathQuant), nil)
			requireError(t, scope.MatMulRightTranspose(left, weight, out), nil)
			requireError(t, scope.Submit(ctx), nil)
			requireError(t, scope.Wait(ctx), nil)
			requireError(t, scope.Close(), nil)

			var gotOut = make([]float32, m*n)
			requireError(t, out.DownloadInto(gotOut), nil)
			for row := range m {
				for col := range n {
					var want float64
					for j := range k {
						want += float64(leftV[row*k+j]) * float64(deq[col*k+j])
					}
					var diff = math.Abs(float64(gotOut[row*n+col]) - want)
					if diff > 1e-4 {
						t.Fatalf("CPU MatMulRightTranspose (%d,%d): got %g, want %g (diff %g)", row, col, gotOut[row*n+col], want, diff)
					}
				}
			}

			var gotGather = make([]float32, 2*k)
			requireError(t, gathered.DownloadInto(gotGather), nil)
			if !slices.Equal(gotGather[:k], deq[2*k:3*k]) || !slices.Equal(gotGather[k:], deq[:k]) {
				t.Fatalf("GatherRows %s -> Float32 mismatch", dtype)
			}
			var gotGatherRaw = make([]byte, gathQuant.Bytes())
			requireError(t, gathQuant.DownloadBytesInto(gotGatherRaw), nil)
			var rowBytes = int(dtype.BlockBytes())
			if !slices.Equal(gotGatherRaw[:rowBytes], raw[2*rowBytes:3*rowBytes]) || !slices.Equal(gotGatherRaw[rowBytes:], raw[:rowBytes]) {
				t.Fatalf("GatherRows %s -> %s mismatch", dtype, dtype)
			}
		})
	}
}
