package device

import (
	"errors"
	"math"
	"strings"
	"testing"
)

func Test_ScopeTensorOperationsValidationAndErrors(t *testing.T) {
	var (
		attBackend *testAttentionBackend
		plainRT    *Runtime
		rt         *Runtime
		plainScope *Scope
		f1         *Buffer
		f4         *Buffer
		f4B        *Buffer
		f6         *Buffer
		f8         *Buffer
		f12        *Buffer
		b8         *Buffer
		b8B        *Buffer
		b12        *Buffer
		b16        *Buffer
		b36        *Buffer
		b40        *Buffer
		b68        *Buffer
		hugeF      *Buffer
		hugeB      *Buffer
		err        error
	)

	attBackend = newTestAttentionBackend()
	rt = newRuntime(attBackend)
	plainRT = newRuntime(newTestBackend())

	for _, item := range []struct {
		dst   **Buffer
		count uint64
		bytes bool
	}{
		{&f1, 1, false},
		{&f4, 4, false},
		{&f4B, 4, false},
		{&f6, 6, false},
		{&f8, 8, false},
		{&f12, 12, false},
		{&b8, 8, true},
		{&b8B, 8, true},
		{&b12, 12, true},
		{&b16, 16, true},
		{&b36, 36, true},
		{&b40, 40, true},
		{&b68, 68, true},
	} {
		if item.bytes {
			*item.dst, err = rt.NewByteBuffer(item.count)
		} else {
			*item.dst, err = rt.NewBuffer(item.count)
		}
		if err != nil {
			t.Fatalf("allocate buffer (%d, bytes=%t) returned error: %v", item.count, item.bytes, err)
		}
		defer (*item.dst).Release()
	}

	hugeF = syntheticBuffer(rt, uint64(math.MaxUint32)+1, (uint64(math.MaxUint32)+1)*4)
	hugeB = syntheticBuffer(rt, 0, (uint64(math.MaxUint32)+1)*2)

	if plainScope, err = plainRT.NewScope(); err != nil {
		t.Fatalf("NewScope plain returned error: %v", err)
	}
	defer plainScope.Release()

	// Attention-backend interface missing -> ErrUnavailable.
	plainBuf := syntheticBuffer(plainRT, 4, 16)
	plainDst := syntheticBuffer(plainRT, 4, 16)
	plainByte := syntheticBuffer(plainRT, 0, 16)
	if err = plainScope.EncodeGatherRowsMixed(plainByte, plainDst, 4, []int64{0}, 1); !errors.Is(err, ErrUnavailable) {
		t.Fatalf("EncodeGatherRowsMixed without attentionBackend = %v, want ErrUnavailable", err)
	}
	if err = plainScope.EncodeKVAppend(plainBuf, plainBuf, plainDst, 4, 0); !errors.Is(err, ErrUnavailable) {
		t.Fatalf("EncodeKVAppend without attentionBackend = %v, want ErrUnavailable", err)
	}
	if err = plainScope.EncodeKVAppendFloat16(plainBuf, plainBuf, plainByte, 4, 0); !errors.Is(err, ErrUnavailable) {
		t.Fatalf("EncodeKVAppendFloat16 without attentionBackend = %v, want ErrUnavailable", err)
	}
	if err = plainScope.EncodeQKVRoPEAppendKV(plainBuf, plainBuf, plainBuf, plainDst, plainByte, QKVRoPEAppendKVSpec{
		Rows: 1, QHeads: 1, KVHeads: 1, HeadWidth: 2, Plane: 2,
	}); !errors.Is(err, ErrUnavailable) {
		t.Fatalf("EncodeQKVRoPEAppendKV without attentionBackend = %v, want ErrUnavailable", err)
	}
	if err = plainScope.EncodeAttentionMath(TensorRMSNorm, plainBuf, plainBuf, plainDst, nil, [6]uint32{4}, 1); !errors.Is(err, ErrUnavailable) {
		t.Fatalf("EncodeAttentionMath without attentionBackend = %v, want ErrUnavailable", err)
	}

	// Non-attention encodeGatherRows returns ErrUnavailable on plain testBackend.
	plainSrc2 := syntheticBuffer(plainRT, 8, 32)
	if err = plainScope.EncodeGatherRows(plainSrc2, plainDst, 4, 4, []int64{0}); !errors.Is(err, ErrUnavailable) {
		t.Fatalf("EncodeGatherRows on plain testBackend = %v, want ErrUnavailable", err)
	}

	validScope := func(t *testing.T) *Scope {
		t.Helper()
		var s *Scope
		if s, err = rt.NewScope(); err != nil {
			t.Fatalf("NewScope returned error: %v", err)
		}
		t.Cleanup(func() { _ = s.Release() })
		return s
	}

	// Lock-failure check on closed scope across all tensor operations.
	closedScope, err := rt.NewScope()
	if err != nil {
		t.Fatalf("NewScope returned error: %v", err)
	}
	_ = closedScope.Release()
	closedChecks := []func() error{
		func() error { return closedScope.EncodeGatherRows(f8, f4, 4, 4, []int64{0}) },
		func() error { return closedScope.EncodeGatherRowsMixed(b8, f4, 4, []int64{0}, 1) },
		func() error { return closedScope.EncodeElementwise(f4, f4B, f6, ElementwiseAdd) },
		func() error { return closedScope.EncodeElementwiseFloat16(b8, b8B, b12, ElementwiseAdd) },
		func() error { return closedScope.EncodeTensorCast(f4, b8, 4, 0, 1) },
		func() error { return closedScope.EncodeTensorClip(f4, f4B, 0, 1) },
		func() error { return closedScope.EncodeTensorClipFloat16(b8, b8B, 0, 1) },
		func() error { return closedScope.EncodeTensorLeakyReLU(f4, f4B, 0.1) },
		func() error { return closedScope.EncodeTensorLeakyReLUFloat16(b8, b8B, 0.1) },
		func() error { return closedScope.EncodeTensorQuantizeDequantize(f4, f4B, 1, 0, -128, 127) },
		func() error { return closedScope.EncodeTensorQuantizeDequantizeFloat16(b8, b8B, 1, 0, -128, 127) },
		func() error { return closedScope.EncodeTensorResizeBilinear2D(f4, f4B, Resize2DSpec{}) },
		func() error { return closedScope.EncodeTensorResizeBicubic2D(f4, f4B, Resize2DSpec{}) },
		func() error { return closedScope.EncodeTensorScale(f4, f4B, 2) },
		func() error { return closedScope.EncodeTensorBroadcast(f4, f4B, f6, BroadcastAdd, BroadcastSpec{}) },
		func() error { return closedScope.EncodeTensorSoftmax(f4, f4B, 1, 2, 2) },
		func() error { return closedScope.EncodeTensorLayerNorm(f4, f4, nil, f4B, 1, 4, 1e-5, 0, 0) },
		func() error { return closedScope.EncodeTensorBatchNorm(f4, f4, f4, f4, f4, f4B, 1, 4, 1, 1e-5) },
		func() error { return closedScope.EncodeTensorBatchNormFloat16(b8, f4, f4, f4, f4, b8B, 1, 4, 1, 1e-5) },
		func() error { return closedScope.EncodeTensorPool2D(f4, f4B, Pool2DSpec{}) },
		func() error { return closedScope.EncodeTensorConv2D(f4, f4, nil, f4B, Conv2DSpec{}) },
		func() error { return closedScope.EncodeTensorConvTranspose2D(f4, f4, nil, f4B, ConvTranspose2DSpec{}) },
		func() error { return closedScope.EncodeTensorTranspose(f4, f4B, TransposeSpec{}) },
		func() error { return closedScope.EncodeTensorConcat([]*Buffer{f4}, f4B, ConcatSpec{}) },
		func() error { return closedScope.EncodeTensorMatMulLeftTranspose(f4, f4, f4B, 2, 2, 2, 0) },
		func() error { return closedScope.EncodeTensorBatchedMatMul(f4, f4, f4B, BatchedMatMulSpec{}) },
		func() error { return closedScope.EncodeKVAppend(f4, f4B, f8, 4, 0) },
		func() error { return closedScope.EncodeKVAppendFloat16(f4, f4B, b16, 4, 0) },
		func() error {
			return closedScope.EncodeAttentionMath(TensorRMSNorm, f4, f4, f4B, nil, [6]uint32{4}, 1)
		},
	}
	for index, fn := range closedChecks {
		if err = fn(); !errors.Is(err, ErrInvalidState) {
			t.Fatalf("closedScope tensor check %d = %v, want ErrInvalidState", index, err)
		}
	}

	s := validScope(t)

	// Table of validation errors for all tensor Scope methods.
	q32 := syntheticBuffer(rt, 32, 128)
	invalidCases := []struct {
		name string
		fn   func() error
	}{
		// EncodeGatherRows
		{"gather nil src", func() error { return s.EncodeGatherRows(nil, f4, 4, 4, []int64{0}) }},
		{"gather nil dst", func() error { return s.EncodeGatherRows(f8, nil, 4, 4, []int64{0}) }},
		{"gather bad width", func() error { return s.EncodeGatherRows(f8, f4, 4, 8, []int64{0}) }},
		{"gather alias", func() error { return s.EncodeGatherRows(f4, f4, 4, 4, []int64{0}) }},
		{"gather zero cols", func() error { return s.EncodeGatherRows(f8, f4, 0, 4, []int64{0}) }},
		{"gather empty rows", func() error { return s.EncodeGatherRows(f8, f4, 4, 4, nil) }},
		{"gather rowBytes mismatch", func() error { return s.EncodeGatherRows(f8, f4, 3, 4, []int64{0}) }},
		{"gather row negative", func() error { return s.EncodeGatherRows(f8, f4, 4, 4, []int64{-1}) }},
		{"gather row out of range", func() error { return s.EncodeGatherRows(f8, f4, 4, 4, []int64{2}) }},
		// EncodeGatherRowsMixed
		{"gatherMixed nil src", func() error { return s.EncodeGatherRowsMixed(nil, f4, 4, []int64{0}, 1) }},
		{"gatherMixed nil dst", func() error { return s.EncodeGatherRowsMixed(b16, nil, 4, []int64{0}, 1) }},
		{"gatherMixed bad dtype", func() error { return s.EncodeGatherRowsMixed(b16, f4, 4, []int64{0}, 6) }},
		{"gatherMixed f32 src", func() error { return s.EncodeGatherRowsMixed(f8, f4, 4, []int64{0}, 1) }},
		{"gatherMixed q8 bad cols", func() error { return s.EncodeGatherRowsMixed(b68, q32, 4, []int64{0}, 3) }},
		{"gatherMixed q4_0 bad cols", func() error { return s.EncodeGatherRowsMixed(b36, q32, 4, []int64{0}, 4) }},
		{"gatherMixed q4_1 bad cols", func() error { return s.EncodeGatherRowsMixed(b36, q32, 4, []int64{0}, 5) }},
		{"gatherMixed length mismatch", func() error { return s.EncodeGatherRowsMixed(b8, f8, 4, []int64{0}, 1) }},
		{"gatherMixed row out of range", func() error { return s.EncodeGatherRowsMixed(b16, f4, 4, []int64{2}, 1) }},
		// EncodeElementwise
		{"ew unsupported op", func() error { return s.EncodeElementwise(f4, f4B, f6, ElementwiseOperation(99)) }},
		{"ew unary with right", func() error { return s.EncodeElementwise(f4, f4B, f6, ElementwiseReLU) }},
		{"ew nil left", func() error { return s.EncodeElementwise(nil, f4B, f4, ElementwiseAdd) }},
		{"ew nil dst", func() error { return s.EncodeElementwise(f4, f4B, nil, ElementwiseAdd) }},
		{"ew alias", func() error { return s.EncodeElementwise(f4, f4B, f4, ElementwiseAdd) }},
		{"ew nil right", func() error { return s.EncodeElementwise(f4, nil, f4B, ElementwiseAdd) }},
		{"ew right length", func() error { return s.EncodeElementwise(f4, f6, f4B, ElementwiseAdd) }},
		{"ew overflow", func() error {
			return s.EncodeElementwise(hugeF, nil, syntheticBuffer(rt, hugeF.count, hugeF.bytes), ElementwiseReLU)
		}},
		// EncodeElementwiseFloat16
		{"ewF16 bad op", func() error { return s.EncodeElementwiseFloat16(b8, nil, b8B, ElementwiseOperation(99)) }},
		{"ewF16 nil left", func() error { return s.EncodeElementwiseFloat16(nil, b8B, b8, ElementwiseAdd) }},
		{"ewF16 nil dst", func() error { return s.EncodeElementwiseFloat16(b8, b8B, nil, ElementwiseAdd) }},
		{"ewF16 alias", func() error { return s.EncodeElementwiseFloat16(b8, nil, b8, ElementwiseReLU) }},
		{"ewF16 nil right", func() error { return s.EncodeElementwiseFloat16(b8, nil, b8B, ElementwiseAdd) }},
		{"ewF16 right len", func() error { return s.EncodeElementwiseFloat16(b8, b12, b8B, ElementwiseAdd) }},
		{"ewF16 overflow", func() error {
			return s.EncodeElementwiseFloat16(hugeB, nil, syntheticBuffer(rt, 0, hugeB.bytes), ElementwiseReLU)
		}},
		// EncodeTensorCast
		{"cast nil in", func() error { return s.EncodeTensorCast(nil, b8, 4, 0, 1) }},
		{"cast nil dst", func() error { return s.EncodeTensorCast(f4, nil, 4, 0, 1) }},
		{"cast same dtype", func() error { return s.EncodeTensorCast(f4, f4B, 4, 0, 0) }},
		{"cast length mismatch", func() error { return s.EncodeTensorCast(f4, b12, 4, 0, 1) }},
		// EncodeTensorClip & Float16
		{"clip bad bounds", func() error { return s.EncodeTensorClip(f4, f4B, 2, 1) }},
		{"clip nan bounds", func() error { return s.EncodeTensorClip(f4, f4B, float32(math.NaN()), 1) }},
		{"clip nil in", func() error { return s.EncodeTensorClip(nil, f4B, 0, 1) }},
		{"clip nil dst", func() error { return s.EncodeTensorClip(f4, nil, 0, 1) }},
		{"clip alias", func() error { return s.EncodeTensorClip(f4, f4, 0, 1) }},
		{"clipF16 bad bounds", func() error { return s.EncodeTensorClipFloat16(b8, b8B, 2, 1) }},
		{"clipF16 nil in", func() error { return s.EncodeTensorClipFloat16(nil, b8B, 0, 1) }},
		{"clipF16 nil dst", func() error { return s.EncodeTensorClipFloat16(b8, nil, 0, 1) }},
		{"clipF16 alias", func() error { return s.EncodeTensorClipFloat16(b8, b8, 0, 1) }},
		// EncodeTensorLeakyReLU & Float16
		{"leaky nan", func() error { return s.EncodeTensorLeakyReLU(f4, f4B, float32(math.NaN())) }},
		{"leaky inf", func() error { return s.EncodeTensorLeakyReLU(f4, f4B, float32(math.Inf(1))) }},
		{"leaky alias", func() error { return s.EncodeTensorLeakyReLU(f4, f4, 0.1) }},
		{"leakyF16 inf", func() error { return s.EncodeTensorLeakyReLUFloat16(b8, b8B, float32(math.Inf(-1))) }},
		{"leakyF16 alias", func() error { return s.EncodeTensorLeakyReLUFloat16(b8, b8, 0.1) }},
		// EncodeTensorScale
		{"scale nil in", func() error { return s.EncodeTensorScale(nil, f4B, 2) }},
		{"scale nil dst", func() error { return s.EncodeTensorScale(f4, nil, 2) }},
		{"scale alias", func() error { return s.EncodeTensorScale(f4, f4, 2) }},
		// EncodeTensorBroadcast
		{"bcast bad op", func() error { return s.EncodeTensorBroadcast(f4, f4B, f6, BroadcastOperation(9), BroadcastSpec{}) }},
		{"bcast nil left", func() error { return s.EncodeTensorBroadcast(nil, f4B, f4, BroadcastAdd, BroadcastSpec{}) }},
		{"bcast nil right", func() error { return s.EncodeTensorBroadcast(f4, nil, f4B, BroadcastAdd, BroadcastSpec{}) }},
		{"bcast nil dst", func() error { return s.EncodeTensorBroadcast(f4, f4B, nil, BroadcastAdd, BroadcastSpec{}) }},
		{"bcast bad rank", func() error {
			return s.EncodeTensorBroadcast(f4, f4B, f6, BroadcastAdd, BroadcastSpec{Rank: 0, Count: 6})
		}},
		{"bcast zero dim", func() error {
			return s.EncodeTensorBroadcast(f4, f4B, f4, BroadcastAdd, BroadcastSpec{Rank: 1, Count: 4, Dims: [6]uint32{0}})
		}},
		{"bcast product overflow", func() error {
			return s.EncodeTensorBroadcast(f4, f4B, f4, BroadcastAdd, BroadcastSpec{Rank: 2, Count: 4, Dims: [6]uint32{1 << 20, 1 << 20}})
		}},
		{"bcast strides exceed", func() error {
			return s.EncodeTensorBroadcast(f4, f4B, f6, BroadcastAdd, BroadcastSpec{
				Rank:        1,
				Count:       6,
				Dims:        [6]uint32{6},
				LeftStrides: [6]uint32{1},
			})
		}},
		// EncodeTensorSoftmax
		{"softmax nil in", func() error { return s.EncodeTensorSoftmax(nil, f4, 1, 2, 2) }},
		{"softmax nil dst", func() error { return s.EncodeTensorSoftmax(f4, nil, 1, 2, 2) }},
		{"softmax zero dim", func() error { return s.EncodeTensorSoftmax(f4, f4B, 0, 2, 2) }},
		{"softmax overflow outer*axis", func() error { return s.EncodeTensorSoftmax(f4, f4B, 1<<20, 1<<20, 1) }},
		{"softmax overflow total", func() error { return s.EncodeTensorSoftmax(f4, f4B, 1<<16, 1<<10, 1<<10) }},
		// EncodeTensorLayerNorm
		{"ln nil in", func() error { return s.EncodeTensorLayerNorm(nil, f4, nil, f4B, 1, 4, 1e-5, 0, 0) }},
		{"ln nil weight", func() error { return s.EncodeTensorLayerNorm(f4, nil, nil, f4B, 1, 4, 1e-5, 0, 0) }},
		{"ln broken bias", func() error { return s.EncodeTensorLayerNorm(f4, f4, &Buffer{}, f4B, 1, 4, 1e-5, 0, 0) }},
		{"ln nil dst", func() error { return s.EncodeTensorLayerNorm(f4, f4, nil, nil, 1, 4, 1e-5, 0, 0) }},
		{"ln bad eps", func() error { return s.EncodeTensorLayerNorm(f4, f4, nil, f4B, 1, 4, 0, 0, 0) }},
		{"ln total mismatch", func() error { return s.EncodeTensorLayerNorm(f4, f4, nil, f4B, 2, 4, 1e-5, 0, 0) }},
		{"ln weight bytes", func() error { return s.EncodeTensorLayerNorm(f4, b16, nil, f4B, 1, 4, 1e-5, 1, 0) }},
		{"ln bias bytes", func() error { return s.EncodeTensorLayerNorm(f4, f4, b16, f4B, 1, 4, 1e-5, 0, 1) }},
		// EncodeTensorBatchNorm & Float16
		{"bn nil input", func() error { return s.EncodeTensorBatchNorm(nil, f4, f4, f4, f4, f4B, 1, 4, 1, 1e-5) }},
		{"bn nil scale", func() error { return s.EncodeTensorBatchNorm(f4, nil, f4, f4, f4, f4B, 1, 4, 1, 1e-5) }},
		{"bn nil bias", func() error { return s.EncodeTensorBatchNorm(f4, f4, nil, f4, f4, f4B, 1, 4, 1, 1e-5) }},
		{"bn nil mean", func() error { return s.EncodeTensorBatchNorm(f4, f4, f4, nil, f4, f4B, 1, 4, 1, 1e-5) }},
		{"bn nil var", func() error { return s.EncodeTensorBatchNorm(f4, f4, f4, f4, nil, f4B, 1, 4, 1, 1e-5) }},
		{"bn nil dst", func() error { return s.EncodeTensorBatchNorm(f4, f4, f4, f4, f4, nil, 1, 4, 1, 1e-5) }},
		{"bn bad eps", func() error { return s.EncodeTensorBatchNorm(f4, f4, f4, f4, f4, f4B, 1, 4, 1, -1) }},
		{"bn batch*ch overflow", func() error {
			return s.EncodeTensorBatchNorm(f4, f4, f4, f4, f4, f4B, 1<<20, 1<<20, 1, 1e-5)
		}},
		{"bn total overflow", func() error {
			return s.EncodeTensorBatchNorm(f4, f4, f4, f4, f4, f4B, 1<<16, 1<<10, 1<<10, 1e-5)
		}},
		{"bn param mismatch", func() error { return s.EncodeTensorBatchNorm(f4, f6, f4, f4, f4, f4B, 1, 4, 1, 1e-5) }},
		{"bnF16 nil input", func() error { return s.EncodeTensorBatchNormFloat16(nil, f4, f4, f4, f4, b8B, 1, 4, 1, 1e-5) }},
		{"bnF16 nil scale", func() error { return s.EncodeTensorBatchNormFloat16(b8, nil, f4, f4, f4, b8B, 1, 4, 1, 1e-5) }},
		{"bnF16 nil bias", func() error { return s.EncodeTensorBatchNormFloat16(b8, f4, nil, f4, f4, b8B, 1, 4, 1, 1e-5) }},
		{"bnF16 nil mean", func() error { return s.EncodeTensorBatchNormFloat16(b8, f4, f4, nil, f4, b8B, 1, 4, 1, 1e-5) }},
		{"bnF16 nil var", func() error { return s.EncodeTensorBatchNormFloat16(b8, f4, f4, f4, nil, b8B, 1, 4, 1, 1e-5) }},
		{"bnF16 nil dst", func() error { return s.EncodeTensorBatchNormFloat16(b8, f4, f4, f4, f4, nil, 1, 4, 1, 1e-5) }},
		{"bnF16 bad eps", func() error { return s.EncodeTensorBatchNormFloat16(b8, f4, f4, f4, f4, b8B, 1, 4, 1, -1) }},
		{"bnF16 batch*ch overflow", func() error {
			return s.EncodeTensorBatchNormFloat16(b8, f4, f4, f4, f4, b8B, 1<<20, 1<<20, 1, 1e-5)
		}},
		{"bnF16 total mismatch", func() error { return s.EncodeTensorBatchNormFloat16(b12, f4, f4, f4, f4, b8B, 1, 4, 1, 1e-5) }},
		{"bnF16 param mismatch", func() error { return s.EncodeTensorBatchNormFloat16(b8, f6, f4, f4, f4, b8B, 1, 4, 1, 1e-5) }},
		// EncodeTensorPool2D
		{"pool nil in", func() error { return s.EncodeTensorPool2D(nil, f4, Pool2DSpec{}) }},
		{"pool nil dst", func() error { return s.EncodeTensorPool2D(f4, nil, Pool2DSpec{}) }},
		{"pool zero dim", func() error { return s.EncodeTensorPool2D(f4, f4B, Pool2DSpec{ChannelsTotal: 1}) }},
		{"pool int32 coord", func() error {
			return s.EncodeTensorPool2D(f4, f4B, Pool2DSpec{
				ChannelsTotal: 1, InH: math.MaxInt32 + 1, InW: 1, OutH: 1, OutW: 1,
				KernelH: 1, KernelW: 1, StrideH: 1, StrideW: 1, DilationH: 1, DilationW: 1,
			})
		}},
		{"pool overflow", func() error {
			return s.EncodeTensorPool2D(f4, f4B, Pool2DSpec{
				ChannelsTotal: 1 << 20, InH: 1 << 10, InW: 1 << 10, OutH: 1, OutW: 1,
				KernelH: 1, KernelW: 1, StrideH: 1, StrideW: 1, DilationH: 1, DilationW: 1,
			})
		}},
		{"pool f16 mismatch", func() error {
			return s.EncodeTensorPool2D(b8, b12, Pool2DSpec{
				ChannelsTotal: 1, InH: 2, InW: 2, OutH: 1, OutW: 1,
				KernelH: 2, KernelW: 2, StrideH: 1, StrideW: 1, DilationH: 1, DilationW: 1, Float16: true,
			})
		}},
		{"pool f32 mismatch", func() error {
			return s.EncodeTensorPool2D(f4, f4B, Pool2DSpec{
				ChannelsTotal: 1, InH: 2, InW: 2, OutH: 1, OutW: 1,
				KernelH: 2, KernelW: 2, StrideH: 1, StrideW: 1, DilationH: 1, DilationW: 1,
			})
		}},
		// EncodeTensorConv2D
		{"conv nil in", func() error { return s.EncodeTensorConv2D(nil, f4, nil, f4B, Conv2DSpec{}) }},
		{"conv nil w", func() error { return s.EncodeTensorConv2D(f4, nil, nil, f4B, Conv2DSpec{}) }},
		{"conv broken bias", func() error { return s.EncodeTensorConv2D(f4, f4, &Buffer{}, f4B, Conv2DSpec{HasBias: true}) }},
		{"conv nil dst", func() error { return s.EncodeTensorConv2D(f4, f4, nil, nil, Conv2DSpec{}) }},
		{"conv bad spec", func() error {
			return s.EncodeTensorConv2D(f4, f4, nil, f4B, Conv2DSpec{HasBias: true})
		}},
		{"conv int32 coord", func() error {
			return s.EncodeTensorConv2D(f4, f4, nil, f4B, Conv2DSpec{
				Batch: 1, InChannels: 1, InH: math.MaxInt32 + 1, InW: 1,
				OutChannels: 1, OutH: 1, OutW: 1, KernelH: 1, KernelW: 1,
				StrideH: 1, StrideW: 1, DilationH: 1, DilationW: 1, Groups: 1,
			})
		}},
		{"conv overflow", func() error {
			return s.EncodeTensorConv2D(f4, f4, nil, f4B, Conv2DSpec{
				Batch: 1 << 20, InChannels: 1, InH: 1 << 10, InW: 1 << 10,
				OutChannels: 1, OutH: 1, OutW: 1, KernelH: 1, KernelW: 1,
				StrideH: 1, StrideW: 1, DilationH: 1, DilationW: 1, Groups: 1,
			})
		}},
		{"conv f16 mismatch", func() error {
			return s.EncodeTensorConv2D(b8, b8B, nil, b12, Conv2DSpec{
				Batch: 1, InChannels: 1, InH: 2, InW: 2,
				OutChannels: 1, OutH: 2, OutW: 2, KernelH: 1, KernelW: 1,
				StrideH: 1, StrideW: 1, DilationH: 1, DilationW: 1, Groups: 1, WeightDType: 1, Float16: true,
			})
		}},
		{"conv f32 mismatch", func() error {
			return s.EncodeTensorConv2D(f4, f4, nil, f6, Conv2DSpec{
				Batch: 1, InChannels: 1, InH: 2, InW: 2,
				OutChannels: 1, OutH: 2, OutW: 2, KernelH: 1, KernelW: 1,
				StrideH: 1, StrideW: 1, DilationH: 1, DilationW: 1, Groups: 1,
			})
		}},
		{"conv weight mismatch", func() error {
			return s.EncodeTensorConv2D(f4, b12, nil, f4B, Conv2DSpec{
				Batch: 1, InChannels: 1, InH: 2, InW: 2,
				OutChannels: 1, OutH: 2, OutW: 2, KernelH: 2, KernelW: 2,
				StrideH: 1, StrideW: 1, DilationH: 1, DilationW: 1, Groups: 1, WeightDType: 1,
			})
		}},
		{"conv bias mismatch", func() error {
			return s.EncodeTensorConv2D(f4, f4, b8, f4B, Conv2DSpec{
				Batch: 1, InChannels: 1, InH: 2, InW: 2,
				OutChannels: 1, OutH: 2, OutW: 2, KernelH: 2, KernelW: 2,
				StrideH: 1, StrideW: 1, DilationH: 1, DilationW: 1, Groups: 1, HasBias: true, BiasDType: 1,
			})
		}},
		// EncodeTensorQuantizeDequantize / Float16
		{"qdq bad scale", func() error { return s.EncodeTensorQuantizeDequantize(f4, f4B, 0, 0, -128, 127) }},
		{"qdq bad qmin", func() error { return s.EncodeTensorQuantizeDequantize(f4, f4B, 1, 0, 10, 5) }},
		{"qdq bad zp", func() error {
			return s.EncodeTensorQuantizeDequantizeFloat16(b8, b8B, 1, float32(math.NaN()), -128, 127)
		}},
		{"qdq f16 mismatch", func() error { return s.EncodeTensorQuantizeDequantizeFloat16(b8, b12, 1, 0, -128, 127) }},
		// EncodeTensorDynamicQuantize
		{"dynQuant alias", func() error { return s.EncodeTensorDynamicQuantize(f4, f4, f1, false) }},
		{"dynQuant bad scale", func() error { return s.EncodeTensorDynamicQuantize(f4, f4B, f6, false) }},
		{"dynQuant bad f16 dst", func() error { return s.EncodeTensorDynamicQuantize(f4, b12, f1, true) }},
		// EncodeTensorResizeBilinear2D / Bicubic2D
		{"resize bilinear bad dims", func() error { return s.EncodeTensorResizeBilinear2D(f4, f4B, Resize2DSpec{}) }},
		{"resize bicubic bad coeff", func() error {
			return s.EncodeTensorResizeBicubic2D(f4, f4B, Resize2DSpec{
				Outer: 1, InH: 2, InW: 2, OutH: 2, OutW: 2, CubicCoeffA: float32(math.NaN()),
			})
		}},
		{"resize bilinear f16 mismatch", func() error {
			return s.EncodeTensorResizeBilinear2D(b8, b12, Resize2DSpec{
				Outer: 1, InH: 2, InW: 2, OutH: 2, OutW: 2, Float16: true,
			})
		}},
		// EncodeTensorConvTranspose2D
		{"ct nil in", func() error { return s.EncodeTensorConvTranspose2D(nil, f4, nil, f4B, ConvTranspose2DSpec{}) }},
		{"ct broken bias", func() error {
			return s.EncodeTensorConvTranspose2D(f4, f4, &Buffer{}, f4B, ConvTranspose2DSpec{HasBias: true})
		}},
		{"ct bad spec", func() error {
			return s.EncodeTensorConvTranspose2D(f4, f4, nil, f4B, ConvTranspose2DSpec{HasBias: true})
		}},
		{"ct f16 mismatch", func() error {
			return s.EncodeTensorConvTranspose2D(b8, b8B, nil, b12, ConvTranspose2DSpec{
				Batch: 1, InChannels: 1, InH: 2, InW: 2,
				OutChannels: 1, OutH: 2, OutW: 2, KernelH: 1, KernelW: 1,
				StrideH: 1, StrideW: 1, DilationH: 1, DilationW: 1, Groups: 1, Float16: true,
			})
		}},
		// EncodeTensorTranspose
		{"transpose nil in", func() error { return s.EncodeTensorTranspose(nil, f4B, TransposeSpec{}) }},
		{"transpose nil dst", func() error { return s.EncodeTensorTranspose(f4, nil, TransposeSpec{}) }},
		{"transpose bad rank", func() error { return s.EncodeTensorTranspose(f4, f4B, TransposeSpec{Rank: 0, Count: 4, ElemBytes: 4}) }},
		{"transpose bad bytes", func() error { return s.EncodeTensorTranspose(f4, f6, TransposeSpec{Rank: 1, Count: 4, ElemBytes: 4}) }},
		{"transpose zero dim", func() error {
			return s.EncodeTensorTranspose(f4, f4B, TransposeSpec{Rank: 1, Count: 4, ElemBytes: 4, Dims: [6]uint32{0}})
		}},
		{"transpose overflow", func() error {
			return s.EncodeTensorTranspose(f4, f4B, TransposeSpec{Rank: 2, Count: 4, ElemBytes: 4, Dims: [6]uint32{1 << 20, 1 << 20}})
		}},
		{"transpose bad strides", func() error {
			return s.EncodeTensorTranspose(f4, f4B, TransposeSpec{
				Rank: 1, Count: 4, ElemBytes: 4, Dims: [6]uint32{4}, InStrides: [6]uint32{2},
			})
		}},
		// EncodeTensorConcat
		{"concat empty", func() error { return s.EncodeTensorConcat(nil, f4, ConcatSpec{}) }},
		{"concat nil dst", func() error { return s.EncodeTensorConcat([]*Buffer{f4}, nil, ConcatSpec{SrcAxisLens: []uint32{2}}) }},
		{"concat zero dim", func() error {
			return s.EncodeTensorConcat([]*Buffer{f4}, f4B, ConcatSpec{Outer: 0, Inner: 1, DstAxisLen: 4, ElemBytes: 4, SrcAxisLens: []uint32{4}})
		}},
		{"concat overflow", func() error {
			return s.EncodeTensorConcat([]*Buffer{f4}, f4B, ConcatSpec{Outer: 1 << 20, Inner: 1, DstAxisLen: 1 << 20, ElemBytes: 4, SrcAxisLens: []uint32{4}})
		}},
		{"concat dst mismatch", func() error {
			return s.EncodeTensorConcat([]*Buffer{f4}, f6, ConcatSpec{Outer: 1, Inner: 1, DstAxisLen: 4, ElemBytes: 4, SrcAxisLens: []uint32{4}})
		}},
		{"concat nil input", func() error {
			return s.EncodeTensorConcat([]*Buffer{nil}, f4B, ConcatSpec{Outer: 1, Inner: 1, DstAxisLen: 4, ElemBytes: 4, SrcAxisLens: []uint32{4}})
		}},
		{"concat alias", func() error {
			return s.EncodeTensorConcat([]*Buffer{f4}, f4, ConcatSpec{Outer: 1, Inner: 1, DstAxisLen: 4, ElemBytes: 4, SrcAxisLens: []uint32{4}})
		}},
		{"concat bad axis len", func() error {
			return s.EncodeTensorConcat([]*Buffer{f4}, f4B, ConcatSpec{Outer: 1, Inner: 1, DstAxisLen: 4, ElemBytes: 4, SrcAxisLens: []uint32{0}})
		}},
		{"concat input bytes", func() error {
			return s.EncodeTensorConcat([]*Buffer{f6}, f4B, ConcatSpec{Outer: 1, Inner: 1, DstAxisLen: 4, ElemBytes: 4, SrcAxisLens: []uint32{4}})
		}},
		{"concat axis sum", func() error {
			return s.EncodeTensorConcat([]*Buffer{f4}, f8, ConcatSpec{Outer: 1, Inner: 1, DstAxisLen: 8, ElemBytes: 4, SrcAxisLens: []uint32{4}})
		}},
		// EncodeTensorMatMulLeftTranspose
		{"mmlt nil left", func() error { return s.EncodeTensorMatMulLeftTranspose(nil, f4, f4B, 2, 2, 2, 0) }},
		{"mmlt nil right", func() error { return s.EncodeTensorMatMulLeftTranspose(f4, nil, f4B, 2, 2, 2, 0) }},
		{"mmlt nil dst", func() error { return s.EncodeTensorMatMulLeftTranspose(f4, f4, nil, 2, 2, 2, 0) }},
		{"mmlt alias", func() error { return s.EncodeTensorMatMulLeftTranspose(f4, f4B, f4, 2, 2, 2, 0) }},
		{"mmlt overflow", func() error { return s.EncodeTensorMatMulLeftTranspose(f4, f4, f4B, 1<<20, 2, 1<<20, 0) }},
		{"mmlt length mismatch", func() error { return s.EncodeTensorMatMulLeftTranspose(f4, b16, f4B, 2, 2, 2, 1) }},
		// EncodeTensorBatchedMatMul
		{"bmm nil left", func() error { return s.EncodeTensorBatchedMatMul(nil, f4, f4B, BatchedMatMulSpec{}) }},
		{"bmm nil right", func() error { return s.EncodeTensorBatchedMatMul(f4, nil, f4B, BatchedMatMulSpec{}) }},
		{"bmm nil dst", func() error { return s.EncodeTensorBatchedMatMul(f4, f4, nil, BatchedMatMulSpec{}) }},
		{"bmm alias", func() error {
			return s.EncodeTensorBatchedMatMul(f4, f4B, f4, BatchedMatMulSpec{M: 2, N: 2, K: 2, TotalBatches: 1})
		}},
		{"bmm matrix overflow", func() error {
			return s.EncodeTensorBatchedMatMul(f4, f4, f4B, BatchedMatMulSpec{M: 1 << 20, N: 2, K: 1 << 20, TotalBatches: 1})
		}},
		{"bmm totalOut mismatch", func() error {
			return s.EncodeTensorBatchedMatMul(f4, f4, f6, BatchedMatMulSpec{M: 2, N: 2, K: 2, TotalBatches: 1})
		}},
		{"bmm input mismatch", func() error {
			return s.EncodeTensorBatchedMatMul(f6, b16, f4B, BatchedMatMulSpec{M: 2, N: 2, K: 2, TotalBatches: 1, RightDType: 1})
		}},
		// EncodeKVAppend & Float16
		{"kv nil", func() error { return s.EncodeKVAppend(nil, f4B, f8, 4, 0) }},
		{"kv range", func() error { return s.EncodeKVAppend(f4, f4B, f8, 4, 1) }},
		{"kvF16 nil", func() error { return s.EncodeKVAppendFloat16(nil, f4B, b16, 4, 0) }},
		{"kvF16 range", func() error { return s.EncodeKVAppendFloat16(f4, f4B, b16, 4, 1) }},
		// EncodeAttentionMath
		{"attn bad op", func() error {
			return s.EncodeAttentionMath(AttentionMathOperation(99), f4, f4B, f6, nil, [6]uint32{4}, 1)
		}},
		{"attn extra mismatch", func() error { return s.EncodeAttentionMath(TensorRotatePairs, f4, f4B, f6, nil, [6]uint32{2, 1}, 1) }},
		{"attn nil buf", func() error { return s.EncodeAttentionMath(TensorRMSNorm, nil, f4B, f6, nil, [6]uint32{4}, 1) }},
	}

	for _, tt := range invalidCases {
		t.Run(tt.name, func(t *testing.T) {
			if err = tt.fn(); err == nil {
				t.Fatalf("%s returned nil error", tt.name)
			}
		})
	}

	var f4C *Buffer
	if f4C, err = rt.NewBuffer(4); err != nil {
		t.Fatalf("NewBuffer f4C returned error: %v", err)
	}
	defer f4C.Release()
	var b8C *Buffer
	if b8C, err = rt.NewByteBuffer(8); err != nil {
		t.Fatalf("NewByteBuffer b8C returned error: %v", err)
	}
	defer b8C.Release()

	// Valid calls and backend encodeErr propagation for every tensor Scope method.
	validTensorCalls := []struct {
		name string
		fn   func(*Scope) error
	}{
		{"gather2", func(sc *Scope) error { return sc.EncodeGatherRows(f4, f4B, 4, 2, []int64{0, 1}) }},
		{"gather4", func(sc *Scope) error { return sc.EncodeGatherRows(f8, f4, 4, 4, []int64{1}) }},
		{"gatherMixed1", func(sc *Scope) error { return sc.EncodeGatherRowsMixed(b16, f4, 4, []int64{0}, 1) }},
		{"gatherMixed3", func(sc *Scope) error { return sc.EncodeGatherRowsMixed(b68, q32, 32, []int64{0}, 3) }},
		{"gatherMixed4", func(sc *Scope) error { return sc.EncodeGatherRowsMixed(b36, q32, 32, []int64{0}, 4) }},
		{"gatherMixed5", func(sc *Scope) error { return sc.EncodeGatherRowsMixed(b40, q32, 32, []int64{0}, 5) }},
		{"ewAdd", func(sc *Scope) error { return sc.EncodeElementwise(f4, f4B, f4C, ElementwiseAdd) }},
		{"ewF16Add", func(sc *Scope) error { return sc.EncodeElementwiseFloat16(b8, b8B, b8C, ElementwiseAdd) }},
		{"cast", func(sc *Scope) error { return sc.EncodeTensorCast(f4, b8, 4, 0, 1) }},
		{"clip", func(sc *Scope) error { return sc.EncodeTensorClip(f4, f4B, -1, 1) }},
		{"clipF16", func(sc *Scope) error { return sc.EncodeTensorClipFloat16(b8, b8B, -1, 1) }},
		{"leaky", func(sc *Scope) error { return sc.EncodeTensorLeakyReLU(f4, f4B, 0.1) }},
		{"leakyF16", func(sc *Scope) error { return sc.EncodeTensorLeakyReLUFloat16(b8, b8B, 0.1) }},
		{"qdq", func(sc *Scope) error { return sc.EncodeTensorQuantizeDequantize(f4, f4B, 1, 0, -128, 127) }},
		{"qdqF16", func(sc *Scope) error { return sc.EncodeTensorQuantizeDequantizeFloat16(b8, b8B, 1, 0, -128, 127) }},
		{"dynQuantF32", func(sc *Scope) error { return sc.EncodeTensorDynamicQuantize(f4, f4B, f1, false) }},
		{"dynQuantF16", func(sc *Scope) error { return sc.EncodeTensorDynamicQuantize(f4, b8, f1, true) }},
		{"resizeBilinear", func(sc *Scope) error {
			return sc.EncodeTensorResizeBilinear2D(f4, f4B, Resize2DSpec{Outer: 1, InH: 2, InW: 2, OutH: 2, OutW: 2})
		}},
		{"resizeBicubic", func(sc *Scope) error {
			return sc.EncodeTensorResizeBicubic2D(f4, f4B, Resize2DSpec{Outer: 1, InH: 2, InW: 2, OutH: 2, OutW: 2, CubicCoeffA: -0.75})
		}},
		{"scale", func(sc *Scope) error { return sc.EncodeTensorScale(f4, f4B, 2) }},
		{"bcast", func(sc *Scope) error {
			return sc.EncodeTensorBroadcast(f4, f4B, f6, BroadcastAdd, BroadcastSpec{
				Rank: 2, Count: 6, Dims: [6]uint32{2, 3},
			})
		}},
		{"softmax", func(sc *Scope) error { return sc.EncodeTensorSoftmax(f4, f4B, 1, 2, 2) }},
		{"layernorm", func(sc *Scope) error { return sc.EncodeTensorLayerNorm(f4, f4, f4, f4B, 1, 4, 1e-5, 0, 0) }},
		{"batchnorm", func(sc *Scope) error { return sc.EncodeTensorBatchNorm(f4, f4, f4, f4, f4, f4B, 1, 4, 1, 1e-5) }},
		{"batchnormF16", func(sc *Scope) error { return sc.EncodeTensorBatchNormFloat16(b8, f4, f4, f4, f4, b8B, 1, 4, 1, 1e-5) }},
		{"pool2d", func(sc *Scope) error {
			return sc.EncodeTensorPool2D(f4, f4B, Pool2DSpec{
				ChannelsTotal: 1, InH: 2, InW: 2, OutH: 2, OutW: 2,
				KernelH: 1, KernelW: 1, StrideH: 1, StrideW: 1, DilationH: 1, DilationW: 1,
			})
		}},
		{"conv2d", func(sc *Scope) error {
			return sc.EncodeTensorConv2D(f4, f4, f1, f4B, Conv2DSpec{
				Batch: 1, InChannels: 1, InH: 2, InW: 2,
				OutChannels: 1, OutH: 2, OutW: 2, KernelH: 2, KernelW: 2,
				StrideH: 1, StrideW: 1, DilationH: 1, DilationW: 1, Groups: 1,
				HasBias: true,
			})
		}},
		{"convTranspose2d", func(sc *Scope) error {
			return sc.EncodeTensorConvTranspose2D(f4, f4, f1, f4B, ConvTranspose2DSpec{
				Batch: 1, InChannels: 1, InH: 2, InW: 2,
				OutChannels: 1, OutH: 2, OutW: 2, KernelH: 2, KernelW: 2,
				StrideH: 1, StrideW: 1, DilationH: 1, DilationW: 1, Groups: 1,
				HasBias: true,
			})
		}},
		{"transpose", func(sc *Scope) error {
			return sc.EncodeTensorTranspose(f4, f4B, TransposeSpec{
				Rank: 2, Count: 4, ElemBytes: 4, Dims: [6]uint32{2, 2}, InStrides: [6]uint32{1, 2}, OutStrides: [6]uint32{2, 1},
			})
		}},
		{"concat", func(sc *Scope) error {
			return sc.EncodeTensorConcat([]*Buffer{f4}, f4B, ConcatSpec{
				Outer: 1, Inner: 1, DstAxisLen: 4, ElemBytes: 4, SrcAxisLens: []uint32{4},
			})
		}},
		{"mmlt", func(sc *Scope) error { return sc.EncodeTensorMatMulLeftTranspose(f4, f4, f4B, 2, 2, 2, 0) }},
		{"bmm", func(sc *Scope) error {
			return sc.EncodeTensorBatchedMatMul(f4, f4, f4B, BatchedMatMulSpec{M: 2, N: 2, K: 2, TotalBatches: 1})
		}},
		{"kv", func(sc *Scope) error { return sc.EncodeKVAppend(f4, f4B, f8, 4, 0) }},
		{"kvF16", func(sc *Scope) error { return sc.EncodeKVAppendFloat16(f4, f4B, b16, 4, 0) }},
		{"swigluSplit", func(sc *Scope) error { return sc.EncodeTensorSwiGLUSplit(f8, f4, 1, 4, false) }},
		{"swigluSplitF16", func(sc *Scope) error { return sc.EncodeTensorSwiGLUSplit(b16, b8, 1, 4, true) }},
		{"addRMSNorm", func(sc *Scope) error { return sc.EncodeTensorAddRMSNorm(f4C, f4B, f4, f4, f4, 1, 4, 1e-5, 0, false) }},
		{"addRMSNormInPlace", func(sc *Scope) error { return sc.EncodeTensorAddRMSNorm(f4, f4C, f4, f4B, f4B, 1, 4, 1e-5, 0, false) }},
		{"addRMSNormF16", func(sc *Scope) error { return sc.EncodeTensorAddRMSNorm(b8C, b8B, b8, b8, b8, 1, 4, 1e-5, 1, true) }},
		{"argMax", func(sc *Scope) error { return sc.EncodeTensorArgMax(f4, f1, 1, 4, false) }},
		{"argMaxF16", func(sc *Scope) error { return sc.EncodeTensorArgMax(b8, f1, 1, 4, true) }},
		{"qkvRoPEAppendKV", func(sc *Scope) error {
			return sc.EncodeQKVRoPEAppendKV(f8, f1, f1, f4, f4B, QKVRoPEAppendKVSpec{
				Rows: 1, QHeads: 2, KVHeads: 1, HeadWidth: 2, Plane: 2,
			})
		}},
		{"qkvRoPEAppendKVF16", func(sc *Scope) error {
			return sc.EncodeQKVRoPEAppendKV(f8, f1, f1, f4, b8, QKVRoPEAppendKVSpec{
				Rows: 1, QHeads: 2, KVHeads: 1, HeadWidth: 2, Plane: 2, CacheFloat16: true,
			})
		}},
		{"attn", func(sc *Scope) error {
			return sc.EncodeAttentionMath(TensorRotatePairs, f4, f4B, f6, f8, [6]uint32{2, 1}, 1)
		}},
	}

	for _, call := range validTensorCalls {
		t.Run("ok_and_fail_"+call.name, func(t *testing.T) {
			sc := validScope(t)
			if err = call.fn(sc); err != nil {
				t.Fatalf("%s valid call returned error: %v", call.name, err)
			}
			scFail := validScope(t)
			attBackend.encodeErr = errors.New("tensor encode boom")
			err = call.fn(scFail)
			attBackend.encodeErr = nil
			if err == nil || !strings.Contains(err.Error(), "tensor encode boom") {
				t.Fatalf("%s error = %v, want tensor encode boom", call.name, err)
			}
		})
	}
}
