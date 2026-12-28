package gpu

import (
	"encoding/binary"
	"fmt"
	"math"
)

const (
	// QuantBlockSize is the number of logical elements encoded in each Q8_0,
	// Q4_0, or Q4_1 quantization block along the inner dimension.
	QuantBlockSize = 32
	// QuantBlockSizeK is the number of logical elements encoded in each Q4_K
	// or Q6_K K-quant superblock along the inner dimension (ggml QK_K).
	QuantBlockSizeK = 256
	// QuantBlockBytesQ8_0 is the encoded byte size of one Q8_0 block: 2-byte
	// little-endian IEEE-754 binary16 scale plus 32 signed int8 values.
	QuantBlockBytesQ8_0 = 34
	// QuantBlockBytesQ4_0 is the encoded byte size of one Q4_0 block: 2-byte
	// little-endian IEEE-754 binary16 scale plus 16 packed uint8 nibble pairs.
	QuantBlockBytesQ4_0 = 18
	// QuantBlockBytesQ4_1 is the encoded byte size of one Q4_1 block: 2-byte
	// little-endian IEEE-754 binary16 scale, 2-byte little-endian IEEE-754
	// binary16 minimum, plus 16 packed uint8 unsigned nibble pairs.
	QuantBlockBytesQ4_1 = 20
	// QuantBlockBytesQ4_K is the encoded byte size of one Q4_K superblock
	// (256 elements): 2-byte little-endian IEEE-754 binary16 d, 2-byte
	// little-endian IEEE-754 binary16 dmin, 12-byte packed 6-bit scales/mins,
	// and 128-byte packed 4-bit quantized values.
	QuantBlockBytesQ4_K = 144
	// QuantBlockBytesQ6_K is the encoded byte size of one Q6_K superblock
	// (256 elements): 128-byte lower 4-bit quants, 64-byte upper 2-bit quants,
	// 16-byte signed int8 scales, and 2-byte little-endian IEEE-754 binary16 d.
	QuantBlockBytesQ6_K = 210
)

// QuantizeQ8_0 encodes contiguous FP32 values into GGUF-compatible Q8_0 blocks.
// The input length must be a positive multiple of QuantBlockSize (32).
func QuantizeQ8_0(values []float32) (encoded []byte, err error) {
	if len(values) == 0 || len(values)%QuantBlockSize != 0 {
		return nil, fmt.Errorf("%w: Q8_0 quantization length %d must be a positive multiple of %d", ErrInvalid, len(values), QuantBlockSize)
	}

	var blockCount = len(values) / QuantBlockSize
	encoded = make([]byte, blockCount*QuantBlockBytesQ8_0)
	for block := range blockCount {
		var (
			src    = values[block*QuantBlockSize : (block+1)*QuantBlockSize]
			dst    = encoded[block*QuantBlockBytesQ8_0 : (block+1)*QuantBlockBytesQ8_0]
			maxAbs float32
			hasNaN bool
		)
		for _, v := range src {
			if math.IsNaN(float64(v)) {
				hasNaN = true
				break
			}
			var abs = float32(math.Abs(float64(v)))
			if abs > maxAbs {
				maxAbs = abs
			}
		}
		if hasNaN {
			binary.LittleEndian.PutUint16(dst[0:2], Float32ToFloat16(float32(math.NaN())))
			continue
		}
		if maxAbs == 0 {
			continue
		}

		var (
			scaleBits = Float32ToFloat16(maxAbs / 127.0)
			scale     = Float16ToFloat32(scaleBits)
		)
		binary.LittleEndian.PutUint16(dst[0:2], scaleBits)
		if scale == 0 || math.IsInf(float64(scale), 0) || math.IsNaN(float64(scale)) {
			continue
		}

		var invScale = 1.0 / scale
		for i, v := range src {
			var scaled = math.RoundToEven(float64(v * invScale))
			if scaled > 127 {
				scaled = 127
			} else if scaled < -127 {
				scaled = -127
			}
			dst[2+i] = byte(int8(scaled))
		}
	}
	return encoded, nil
}

// DequantizeQ8_0 decodes GGUF-compatible Q8_0 blocks into FP32 values.
// The input byte length must be a positive multiple of QuantBlockBytesQ8_0 (34).
func DequantizeQ8_0(encoded []byte) (values []float32, err error) {
	if len(encoded) == 0 || len(encoded)%QuantBlockBytesQ8_0 != 0 {
		return nil, fmt.Errorf("%w: Q8_0 byte length %d must be a positive multiple of %d", ErrInvalid, len(encoded), QuantBlockBytesQ8_0)
	}
	values = make([]float32, (len(encoded)/QuantBlockBytesQ8_0)*QuantBlockSize)
	dequantizeQ8_0Into(encoded, values)
	return values, nil
}

func dequantizeQ8_0Into(encoded []byte, destination []float32) {
	var blockCount = len(encoded) / QuantBlockBytesQ8_0
	for block := range blockCount {
		var (
			src   = encoded[block*QuantBlockBytesQ8_0 : (block+1)*QuantBlockBytesQ8_0]
			dst   = destination[block*QuantBlockSize : (block+1)*QuantBlockSize]
			scale = Float16ToFloat32(binary.LittleEndian.Uint16(src[0:2]))
		)
		for i := range QuantBlockSize {
			dst[i] = scale * float32(int8(src[2+i]))
		}
	}
}

// QuantizeQ4_0 encodes contiguous FP32 values into GGUF-compatible Q4_0 blocks.
// Each block stores a 2-byte little-endian IEEE-754 binary16 scale followed by
// 16 packed uint8 bytes where byte j holds element j in its low nibble and
// element j+16 in its high nibble, each offset by -8. The input length must be
// a positive multiple of QuantBlockSize (32).
func QuantizeQ4_0(values []float32) (encoded []byte, err error) {
	if len(values) == 0 || len(values)%QuantBlockSize != 0 {
		return nil, fmt.Errorf("%w: Q4_0 quantization length %d must be a positive multiple of %d", ErrInvalid, len(values), QuantBlockSize)
	}

	var blockCount = len(values) / QuantBlockSize
	encoded = make([]byte, blockCount*QuantBlockBytesQ4_0)
	for block := range blockCount {
		var (
			src    = values[block*QuantBlockSize : (block+1)*QuantBlockSize]
			dst    = encoded[block*QuantBlockBytesQ4_0 : (block+1)*QuantBlockBytesQ4_0]
			maxAbs float32
			maxVal float32
			hasNaN bool
		)
		for _, v := range src {
			if math.IsNaN(float64(v)) {
				hasNaN = true
				break
			}
			var abs = float32(math.Abs(float64(v)))
			if abs > maxAbs {
				maxAbs = abs
				maxVal = v
			}
		}
		if hasNaN {
			binary.LittleEndian.PutUint16(dst[0:2], Float32ToFloat16(float32(math.NaN())))
			for j := range 16 {
				dst[2+j] = 0x88
			}
			continue
		}
		if maxAbs == 0 {
			for j := range 16 {
				dst[2+j] = 0x88
			}
			continue
		}

		var (
			scaleBits = Float32ToFloat16(maxVal / -8.0)
			scale     = Float16ToFloat32(scaleBits)
		)
		binary.LittleEndian.PutUint16(dst[0:2], scaleBits)
		if scale == 0 || math.IsInf(float64(scale), 0) || math.IsNaN(float64(scale)) {
			for j := range 16 {
				dst[2+j] = 0x88
			}
			continue
		}

		var invScale = 1.0 / scale
		for j := range 16 {
			var (
				lo = clampQ4Nibble(math.RoundToEven(float64(src[j]*invScale)) + 8)
				hi = clampQ4Nibble(math.RoundToEven(float64(src[j+16]*invScale)) + 8)
			)
			dst[2+j] = lo | (hi << 4)
		}
	}
	return encoded, nil
}

// DequantizeQ4_0 decodes GGUF-compatible Q4_0 blocks into FP32 values.
// The input byte length must be a positive multiple of QuantBlockBytesQ4_0 (18).
func DequantizeQ4_0(encoded []byte) (values []float32, err error) {
	if len(encoded) == 0 || len(encoded)%QuantBlockBytesQ4_0 != 0 {
		return nil, fmt.Errorf("%w: Q4_0 byte length %d must be a positive multiple of %d", ErrInvalid, len(encoded), QuantBlockBytesQ4_0)
	}
	values = make([]float32, (len(encoded)/QuantBlockBytesQ4_0)*QuantBlockSize)
	dequantizeQ4_0Into(encoded, values)
	return values, nil
}

func dequantizeQ4_0Into(encoded []byte, destination []float32) {
	var blockCount = len(encoded) / QuantBlockBytesQ4_0
	for block := range blockCount {
		var (
			src   = encoded[block*QuantBlockBytesQ4_0 : (block+1)*QuantBlockBytesQ4_0]
			dst   = destination[block*QuantBlockSize : (block+1)*QuantBlockSize]
			scale = Float16ToFloat32(binary.LittleEndian.Uint16(src[0:2]))
		)
		for j := range 16 {
			var packed = src[2+j]
			dst[j] = scale * float32(int(packed&0x0f)-8)
			dst[j+16] = scale * float32(int(packed>>4)-8)
		}
	}
}

// QuantizeQ4_1 encodes contiguous FP32 values into GGUF-compatible asymmetric
// Q4_1 blocks. Each 20-byte block stores a 2-byte little-endian IEEE-754
// binary16 scale d, a 2-byte little-endian IEEE-754 binary16 minimum m, and 16
// packed uint8 bytes where byte j holds unsigned element j in its low nibble
// and unsigned element j+16 in its high nibble (range 0..15). The input length
// must be a positive multiple of QuantBlockSize (32).
func QuantizeQ4_1(values []float32) (encoded []byte, err error) {
	if len(values) == 0 || len(values)%QuantBlockSize != 0 {
		return nil, fmt.Errorf("%w: Q4_1 quantization length %d must be a positive multiple of %d", ErrInvalid, len(values), QuantBlockSize)
	}

	var blockCount = len(values) / QuantBlockSize
	encoded = make([]byte, blockCount*QuantBlockBytesQ4_1)
	for block := range blockCount {
		var (
			src    = values[block*QuantBlockSize : (block+1)*QuantBlockSize]
			dst    = encoded[block*QuantBlockBytesQ4_1 : (block+1)*QuantBlockBytesQ4_1]
			minVal = src[0]
			maxVal = src[0]
			hasNaN bool
		)
		for _, v := range src {
			if math.IsNaN(float64(v)) {
				hasNaN = true
				break
			}
			if v < minVal {
				minVal = v
			}
			if v > maxVal {
				maxVal = v
			}
		}
		if hasNaN {
			var nanBits = Float32ToFloat16(float32(math.NaN()))
			binary.LittleEndian.PutUint16(dst[0:2], nanBits)
			binary.LittleEndian.PutUint16(dst[2:4], nanBits)
			continue
		}

		var (
			minBits = Float32ToFloat16(minVal)
			minF32  = Float16ToFloat32(minBits)
		)
		binary.LittleEndian.PutUint16(dst[2:4], minBits)
		if maxVal == minVal {
			continue
		}

		var (
			span      = float64(maxVal) - float64(minVal)
			scaleBits = Float32ToFloat16(float32(span / 15.0))
			scale     = Float16ToFloat32(scaleBits)
		)
		binary.LittleEndian.PutUint16(dst[0:2], scaleBits)
		if scale == 0 || math.IsInf(float64(scale), 0) || math.IsNaN(float64(scale)) ||
			math.IsInf(float64(minF32), 0) || math.IsNaN(float64(minF32)) {
			continue
		}

		var invScale = 1.0 / scale
		for j := range 16 {
			var (
				lo = clampQ4Nibble(math.RoundToEven(float64((src[j] - minF32) * invScale)))
				hi = clampQ4Nibble(math.RoundToEven(float64((src[j+16] - minF32) * invScale)))
			)
			dst[4+j] = lo | (hi << 4)
		}
	}
	return encoded, nil
}

// DequantizeQ4_1 decodes GGUF-compatible Q4_1 blocks into FP32 values.
// The input byte length must be a positive multiple of QuantBlockBytesQ4_1 (20).
func DequantizeQ4_1(encoded []byte) (values []float32, err error) {
	if len(encoded) == 0 || len(encoded)%QuantBlockBytesQ4_1 != 0 {
		return nil, fmt.Errorf("%w: Q4_1 byte length %d must be a positive multiple of %d", ErrInvalid, len(encoded), QuantBlockBytesQ4_1)
	}
	values = make([]float32, (len(encoded)/QuantBlockBytesQ4_1)*QuantBlockSize)
	dequantizeQ4_1Into(encoded, values)
	return values, nil
}

func dequantizeQ4_1Into(encoded []byte, destination []float32) {
	var blockCount = len(encoded) / QuantBlockBytesQ4_1
	for block := range blockCount {
		var (
			src    = encoded[block*QuantBlockBytesQ4_1 : (block+1)*QuantBlockBytesQ4_1]
			dst    = destination[block*QuantBlockSize : (block+1)*QuantBlockSize]
			scale  = Float16ToFloat32(binary.LittleEndian.Uint16(src[0:2]))
			minVal = Float16ToFloat32(binary.LittleEndian.Uint16(src[2:4]))
		)
		for j := range 16 {
			var packed = src[4+j]
			// Explicit float32 conversion prevents FMA contraction so host
			// dequantization matches Metal fastMathEnabled=NO bit-for-bit.
			dst[j] = float32(scale*float32(packed&0x0f)) + minVal
			dst[j+16] = float32(scale*float32(packed>>4)) + minVal
		}
	}
}

func clampQ4Nibble(value float64) (nibble uint8) {
	if value < 0 {
		return 0
	}
	if value > 15 {
		return 15
	}
	return uint8(value)
}

func clampQ6Bit(value float64) (quant uint8) {
	if value < 0 {
		return 0
	}
	if value > 63 {
		return 63
	}
	return uint8(value)
}

func clampInt8Scale(value float64) (scale int8) {
	if value < -127 {
		return -127
	}
	if value > 127 {
		return 127
	}
	return int8(value)
}

func getScaleMinK4(j int, scales []byte) (sc, m uint8) {
	if j < 4 {
		return scales[j] & 63, scales[j+4] & 63
	}
	sc = (scales[j+4] & 0x0f) | ((scales[j-4] >> 6) << 4)
	m = (scales[j+4] >> 4) | ((scales[j] >> 6) << 4)
	return sc, m
}

// QuantizeQ4_K encodes contiguous FP32 values into canonical GGUF Q4_K
// 256-element superblocks (144 bytes per 256 elements). Each superblock stores
// a 2-byte little-endian FP16 scale d, a 2-byte little-endian FP16 min scale
// dmin, 12 bytes of packed 6-bit sub-block scales and mins for 8 32-element
// sub-blocks, and 128 bytes of packed 4-bit unsigned quants organized in four
// 64-element chunks. The input length must be a positive multiple of
// QuantBlockSizeK (256).
func QuantizeQ4_K(values []float32) (encoded []byte, err error) {
	if len(values) == 0 || len(values)%QuantBlockSizeK != 0 {
		return nil, fmt.Errorf("%w: Q4_K quantization length %d must be a positive multiple of %d", ErrInvalid, len(values), QuantBlockSizeK)
	}

	var blockCount = len(values) / QuantBlockSizeK
	encoded = make([]byte, blockCount*QuantBlockBytesQ4_K)
	for block := range blockCount {
		var (
			src    = values[block*QuantBlockSizeK : (block+1)*QuantBlockSizeK]
			dst    = encoded[block*QuantBlockBytesQ4_K : (block+1)*QuantBlockBytesQ4_K]
			hasNaN bool
		)
		for _, v := range src {
			if math.IsNaN(float64(v)) {
				hasNaN = true
				break
			}
		}
		if hasNaN {
			var nanBits = Float32ToFloat16(float32(math.NaN()))
			binary.LittleEndian.PutUint16(dst[0:2], nanBits)
			binary.LittleEndian.PutUint16(dst[2:4], nanBits)
			continue
		}

		var (
			subScales [8]float64
			subMins   [8]float64
			maxScale  float64
			maxMin    float64
		)
		for j := range 8 {
			var (
				sub    = src[j*32 : (j+1)*32]
				minVal = float64(sub[0])
				maxVal = float64(sub[0])
			)
			for _, v := range sub[1:] {
				var fv = float64(v)
				if fv < minVal {
					minVal = fv
				}
				if fv > maxVal {
					maxVal = fv
				}
			}
			var sm float64
			if minVal < 0 {
				sm = -minVal
			}
			var span = maxVal + sm
			if span < 0 {
				span = 0
			}
			var sc = span / 15.0
			subScales[j] = sc
			subMins[j] = sm
			if sc > maxScale {
				maxScale = sc
			}
			if sm > maxMin {
				maxMin = sm
			}
		}

		var (
			dBits    = Float32ToFloat16(float32(maxScale / 63.0))
			dminBits = Float32ToFloat16(float32(maxMin / 63.0))
			d        = Float16ToFloat32(dBits)
			dmin     = Float16ToFloat32(dminBits)
		)
		binary.LittleEndian.PutUint16(dst[0:2], dBits)
		binary.LittleEndian.PutUint16(dst[2:4], dminBits)
		if math.IsInf(float64(d), 0) || math.IsNaN(float64(d)) ||
			math.IsInf(float64(dmin), 0) || math.IsNaN(float64(dmin)) {
			continue
		}

		var (
			qScales [8]uint8
			qMins   [8]uint8
			scales  = dst[4:16]
		)
		for j := range 8 {
			if d > 0 {
				qScales[j] = clampQ6Bit(math.RoundToEven(subScales[j] / float64(d)))
			}
			if dmin > 0 {
				qMins[j] = clampQ6Bit(math.RoundToEven(subMins[j] / float64(dmin)))
			}
		}
		for j := range 4 {
			scales[j] = qScales[j] & 63
			scales[j+4] = qMins[j] & 63
		}
		for j := 4; j < 8; j++ {
			scales[j+4] = (qScales[j] & 0x0f) | ((qMins[j] & 0x0f) << 4)
			scales[j-4] |= (qScales[j] >> 4) << 6
			scales[j] |= (qMins[j] >> 4) << 6
		}

		var qs = dst[16:144]
		for chunk := range 4 {
			var (
				d1 = d * float32(qScales[2*chunk])
				m1 = dmin * float32(qMins[2*chunk])
				d2 = d * float32(qScales[2*chunk+1])
				m2 = dmin * float32(qMins[2*chunk+1])
			)
			for l := range 32 {
				var (
					lo uint8
					hi uint8
				)
				if d1 > 0 {
					lo = clampQ4Nibble(math.RoundToEven(float64((src[chunk*64+l] + m1) / d1)))
				}
				if d2 > 0 {
					hi = clampQ4Nibble(math.RoundToEven(float64((src[chunk*64+32+l] + m2) / d2)))
				}
				qs[chunk*32+l] = lo | (hi << 4)
			}
		}
	}
	return encoded, nil
}

// DequantizeQ4_K decodes canonical GGUF Q4_K superblocks into FP32 values.
// The input byte length must be a positive multiple of QuantBlockBytesQ4_K (144).
func DequantizeQ4_K(encoded []byte) (values []float32, err error) {
	if len(encoded) == 0 || len(encoded)%QuantBlockBytesQ4_K != 0 {
		return nil, fmt.Errorf("%w: Q4_K byte length %d must be a positive multiple of %d", ErrInvalid, len(encoded), QuantBlockBytesQ4_K)
	}
	values = make([]float32, (len(encoded)/QuantBlockBytesQ4_K)*QuantBlockSizeK)
	dequantizeQ4_KInto(encoded, values)
	return values, nil
}

func dequantizeQ4_KInto(encoded []byte, destination []float32) {
	var blockCount = len(encoded) / QuantBlockBytesQ4_K
	for block := range blockCount {
		var (
			src    = encoded[block*QuantBlockBytesQ4_K : (block+1)*QuantBlockBytesQ4_K]
			dst    = destination[block*QuantBlockSizeK : (block+1)*QuantBlockSizeK]
			d      = Float16ToFloat32(binary.LittleEndian.Uint16(src[0:2]))
			dmin   = Float16ToFloat32(binary.LittleEndian.Uint16(src[2:4]))
			scales = src[4:16]
			qs     = src[16:144]
		)
		for chunk := range 4 {
			var (
				sc0, mn0 = getScaleMinK4(2*chunk, scales)
				sc1, mn1 = getScaleMinK4(2*chunk+1, scales)
				d1       = d * float32(sc0)
				m1       = dmin * float32(mn0)
				d2       = d * float32(sc1)
				m2       = dmin * float32(mn1)
			)
			for l := range 32 {
				var packed = qs[chunk*32+l]
				// Explicit float32 conversion prevents FMA contraction so host
				// dequantization matches Metal fastMathEnabled=NO bit-for-bit.
				dst[chunk*64+l] = float32(d1*float32(packed&0x0f)) - m1
				dst[chunk*64+32+l] = float32(d2*float32(packed>>4)) - m2
			}
		}
	}
}

// QuantizeQ6_K encodes contiguous FP32 values into canonical GGUF Q6_K
// 256-element superblocks (210 bytes per 256 elements). Each superblock stores
// 128 bytes of lower 4-bit quants, 64 bytes of upper 2-bit quants, 16 signed
// int8 sub-block scales (one per 16 elements), and a 2-byte little-endian FP16
// superblock scale d. The input length must be a positive multiple of
// QuantBlockSizeK (256).
func QuantizeQ6_K(values []float32) (encoded []byte, err error) {
	if len(values) == 0 || len(values)%QuantBlockSizeK != 0 {
		return nil, fmt.Errorf("%w: Q6_K quantization length %d must be a positive multiple of %d", ErrInvalid, len(values), QuantBlockSizeK)
	}

	var blockCount = len(values) / QuantBlockSizeK
	encoded = make([]byte, blockCount*QuantBlockBytesQ6_K)
	for block := range blockCount {
		var (
			src    = values[block*QuantBlockSizeK : (block+1)*QuantBlockSizeK]
			dst    = encoded[block*QuantBlockBytesQ6_K : (block+1)*QuantBlockBytesQ6_K]
			hasNaN bool
		)
		for _, v := range src {
			if math.IsNaN(float64(v)) {
				hasNaN = true
				break
			}
		}
		if hasNaN {
			binary.LittleEndian.PutUint16(dst[208:210], Float32ToFloat16(float32(math.NaN())))
			for i := range 64 {
				dst[128+i] = 0xaa
			}
			continue
		}

		var (
			subScales   [16]float64
			maxAbsScale float64
		)
		for sb := range 16 {
			var (
				sub    = src[sb*16 : (sb+1)*16]
				maxAbs float64
				maxVal float64
			)
			for _, v := range sub {
				var (
					fv  = float64(v)
					abs = math.Abs(fv)
				)
				if abs > maxAbs {
					maxAbs = abs
					maxVal = fv
				}
			}
			var sc = maxVal / -32.0
			subScales[sb] = sc
			if math.Abs(sc) > maxAbsScale {
				maxAbsScale = math.Abs(sc)
			}
		}

		if maxAbsScale == 0 {
			for i := range 64 {
				dst[128+i] = 0xaa
			}
			continue
		}

		var (
			dBits = Float32ToFloat16(float32(maxAbsScale / 127.0))
			d     = Float16ToFloat32(dBits)
		)
		binary.LittleEndian.PutUint16(dst[208:210], dBits)
		if d == 0 || math.IsInf(float64(d), 0) || math.IsNaN(float64(d)) {
			for i := range 64 {
				dst[128+i] = 0xaa
			}
			continue
		}

		var quants [256]uint8
		for sb := range 16 {
			var (
				sc       = clampInt8Scale(math.RoundToEven(subScales[sb] / float64(d)))
				effScale = float64(d) * float64(sc)
			)
			dst[192+sb] = byte(sc)
			for i := range 16 {
				var q uint8 = 32
				if effScale != 0 {
					q = clampQ6Bit(math.RoundToEven(float64(src[sb*16+i])/effScale) + 32)
				}
				quants[sb*16+i] = q
			}
		}

		for half := range 2 {
			var (
				n     = half * 128
				qlOff = half * 64
				qhOff = 128 + half*32
			)
			for l := range 32 {
				var (
					q1 = quants[n+l]
					q2 = quants[n+l+32]
					q3 = quants[n+l+64]
					q4 = quants[n+l+96]
				)
				dst[qlOff+l] = (q1 & 0x0f) | ((q3 & 0x0f) << 4)
				dst[qlOff+l+32] = (q2 & 0x0f) | ((q4 & 0x0f) << 4)
				dst[qhOff+l] = ((q1 >> 4) & 3) | (((q2 >> 4) & 3) << 2) | (((q3 >> 4) & 3) << 4) | (((q4 >> 4) & 3) << 6)
			}
		}
	}
	return encoded, nil
}

// DequantizeQ6_K decodes canonical GGUF Q6_K superblocks into FP32 values.
// The input byte length must be a positive multiple of QuantBlockBytesQ6_K (210).
func DequantizeQ6_K(encoded []byte) (values []float32, err error) {
	if len(encoded) == 0 || len(encoded)%QuantBlockBytesQ6_K != 0 {
		return nil, fmt.Errorf("%w: Q6_K byte length %d must be a positive multiple of %d", ErrInvalid, len(encoded), QuantBlockBytesQ6_K)
	}
	values = make([]float32, (len(encoded)/QuantBlockBytesQ6_K)*QuantBlockSizeK)
	dequantizeQ6_KInto(encoded, values)
	return values, nil
}

func dequantizeQ6_KInto(encoded []byte, destination []float32) {
	var blockCount = len(encoded) / QuantBlockBytesQ6_K
	for block := range blockCount {
		var (
			src = encoded[block*QuantBlockBytesQ6_K : (block+1)*QuantBlockBytesQ6_K]
			dst = destination[block*QuantBlockSizeK : (block+1)*QuantBlockSizeK]
			d   = Float16ToFloat32(binary.LittleEndian.Uint16(src[208:210]))
		)
		for half := range 2 {
			var (
				n     = half * 128
				qlOff = half * 64
				qhOff = 128 + half*32
				scOff = 192 + half*8
			)
			for l := range 32 {
				var (
					is  = l / 16
					ql0 = src[qlOff+l]
					ql1 = src[qlOff+l+32]
					qh0 = src[qhOff+l]
					q1  = int((ql0&0x0f)|(((qh0>>0)&3)<<4)) - 32
					q2  = int((ql1&0x0f)|(((qh0>>2)&3)<<4)) - 32
					q3  = int((ql0>>4)|(((qh0>>4)&3)<<4)) - 32
					q4  = int((ql1>>4)|(((qh0>>6)&3)<<4)) - 32
				)
				dst[n+l+0] = d * float32(int8(src[scOff+is+0])) * float32(q1)
				dst[n+l+32] = d * float32(int8(src[scOff+is+2])) * float32(q2)
				dst[n+l+64] = d * float32(int8(src[scOff+is+4])) * float32(q3)
				dst[n+l+96] = d * float32(int8(src[scOff+is+6])) * float32(q4)
			}
		}
	}
}

func matMulRightTransposeQ4_KCPU(left []float32, right []byte, destination []float32, m, n, k int) {
	var (
		blocksPerRow = k / QuantBlockSizeK
		rowStride    = blocksPerRow * QuantBlockBytesQ4_K
		deq          [QuantBlockSizeK]float32
	)
	for col := range n {
		var wRow = right[col*rowStride : (col+1)*rowStride]
		for row := range m {
			destination[row*n+col] = 0
		}
		for sb := range blocksPerRow {
			dequantizeQ4_KInto(wRow[sb*QuantBlockBytesQ4_K:(sb+1)*QuantBlockBytesQ4_K], deq[:])
			var kBase = sb * QuantBlockSizeK
			for row := range m {
				var (
					x   = left[row*k+kBase : row*k+kBase+QuantBlockSizeK]
					acc float32
				)
				for i := range QuantBlockSizeK {
					acc += x[i] * deq[i]
				}
				destination[row*n+col] += acc
			}
		}
	}
}

func matMulRightTransposeQ6_KCPU(left []float32, right []byte, destination []float32, m, n, k int) {
	var (
		blocksPerRow = k / QuantBlockSizeK
		rowStride    = blocksPerRow * QuantBlockBytesQ6_K
		deq          [QuantBlockSizeK]float32
	)
	for col := range n {
		var wRow = right[col*rowStride : (col+1)*rowStride]
		for row := range m {
			destination[row*n+col] = 0
		}
		for sb := range blocksPerRow {
			dequantizeQ6_KInto(wRow[sb*QuantBlockBytesQ6_K:(sb+1)*QuantBlockBytesQ6_K], deq[:])
			var kBase = sb * QuantBlockSizeK
			for row := range m {
				var (
					x   = left[row*k+kBase : row*k+kBase+QuantBlockSizeK]
					acc float32
				)
				for i := range QuantBlockSizeK {
					acc += x[i] * deq[i]
				}
				destination[row*n+col] += acc
			}
		}
	}
}
