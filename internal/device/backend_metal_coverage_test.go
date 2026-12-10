//go:build darwin && cgo && metal && !purego

package device

import (
	"slices"
	"strings"
	"testing"
)

func Test_MetalBackendErrorGuardsAndHandles(t *testing.T) {
	var (
		runtime      *Runtime
		backendValue *metalBackend
		buf          *Buffer
		byteBuf      *Buffer
		scope        *Scope
		committed    *Scope
		ok           bool
		err          error
	)

	runtime = requireMetalRuntime(t)
	if backendValue, ok = runtime.backend.(*metalBackend); !ok {
		t.Fatalf("backend type = %T, want *metalBackend", runtime.backend)
	}

	if runtime.MaxBufferLength() == 0 {
		t.Fatal("MaxBufferLength() = 0, want > 0")
	}

	if _, err = backendValue.newBuffer(0); err == nil {
		t.Fatal("newBuffer(0) returned nil error")
	}
	backendValue.releaseBuffer(nil)
	if err = backendValue.testFailScope(nil); err == nil {
		t.Fatal("testFailScope(nil) returned nil error")
	}

	if buf, err = runtime.NewBuffer(4); err != nil {
		t.Fatalf("NewBuffer returned error: %v", err)
	}
	defer buf.Release()
	if byteBuf, err = runtime.NewByteBuffer(8); err != nil {
		t.Fatalf("NewByteBuffer returned error: %v", err)
	}
	defer byteBuf.Release()

	// Empty slice checks and invalid handle checks for upload/download.
	if err = backendValue.upload(nil, []float32{1}); err == nil {
		t.Fatal("upload(nil) returned nil error")
	}
	if err = backendValue.upload(buf.handle, nil); err == nil {
		t.Fatal("upload(empty) returned nil error")
	}
	if err = backendValue.download(nil, []float32{1}); err == nil {
		t.Fatal("download(nil) returned nil error")
	}
	if err = backendValue.download(buf.handle, nil); err == nil {
		t.Fatal("download(empty) returned nil error")
	}
	if err = backendValue.uploadBytes(nil, []byte{1}); err == nil {
		t.Fatal("uploadBytes(nil) returned nil error")
	}
	if err = backendValue.uploadBytes(byteBuf.handle, nil); err == nil {
		t.Fatal("uploadBytes(empty) returned nil error")
	}
	if err = backendValue.downloadBytes(nil, []byte{1}); err == nil {
		t.Fatal("downloadBytes(nil) returned nil error")
	}
	if err = backendValue.downloadBytes(byteBuf.handle, nil); err == nil {
		t.Fatal("downloadBytes(empty) returned nil error")
	}
	if err = backendValue.uploadUint16(nil, []uint16{1}); err == nil {
		t.Fatal("uploadUint16(nil) returned nil error")
	}
	if err = backendValue.uploadUint16(byteBuf.handle, nil); err == nil {
		t.Fatal("uploadUint16(empty) returned nil error")
	}
	if err = backendValue.downloadUint16(nil, []uint16{1}); err == nil {
		t.Fatal("downloadUint16(nil) returned nil error")
	}
	if err = backendValue.downloadUint16(byteBuf.handle, nil); err == nil {
		t.Fatal("downloadUint16(empty) returned nil error")
	}

	// Scope lifecycle invalid handle checks.
	if err = backendValue.commit(nil); err == nil {
		t.Fatal("commit(nil) returned nil error")
	}
	if _, err = backendValue.completed(nil); err == nil {
		t.Fatal("completed(nil) returned nil error")
	}
	if err = backendValue.wait(nil); err == nil {
		t.Fatal("wait(nil) returned nil error")
	}
	if err = backendValue.releaseScope(nil); err == nil {
		t.Fatal("releaseScope(nil) returned nil error")
	}

	if scope, err = runtime.NewScope(); err != nil {
		t.Fatalf("NewScope returned error: %v", err)
	}
	defer scope.Release()
	if committed, err = runtime.NewScope(); err != nil {
		t.Fatalf("NewScope committed returned error: %v", err)
	}
	defer committed.Release()
	if err = committed.Commit(); err != nil {
		t.Fatalf("Commit returned error: %v", err)
	}
	// Completed before wait should be false or true without error.
	if _, err = committed.Completed(); err != nil {
		t.Fatalf("Completed on committed scope returned error: %v", err)
	}
	// Double commit on C scope fails cleanly.
	if err = backendValue.commit(committed.handle); err == nil {
		t.Fatal("second backend commit returned nil error")
	}
	// Wait on uncommitted scope fails cleanly.
	if err = backendValue.wait(scope.handle); err == nil {
		t.Fatal("wait on uncommitted scope returned nil error")
	}

	s := scope.handle
	h := buf.handle
	c := committed.handle
	bad := "invalid"

	guardCalls := []struct {
		name string
		fn   func() error
	}{
		{"copy bad scope", func() error { return backendValue.encodeCopy(bad, h, h, 4) }},
		{"copy bad src", func() error { return backendValue.encodeCopy(s, bad, h, 4) }},
		{"copy bad dst", func() error { return backendValue.encodeCopy(s, h, bad, 4) }},
		{"copy committed", func() error { return backendValue.encodeCopy(c, h, h, 4) }},

		{"gather bad scope", func() error { return backendValue.encodeGatherRows(bad, h, h, 4, []int64{0}) }},
		{"gather bad src", func() error { return backendValue.encodeGatherRows(s, bad, h, 4, []int64{0}) }},
		{"gather bad dst", func() error { return backendValue.encodeGatherRows(s, h, bad, 4, []int64{0}) }},
		{"gather committed", func() error { return backendValue.encodeGatherRows(c, h, h, 4, []int64{0}) }},

		{"gatherMixed bad scope", func() error { return backendValue.encodeGatherRowsMixed(bad, h, h, 4, []int64{0}, 1) }},
		{"gatherMixed bad src", func() error { return backendValue.encodeGatherRowsMixed(s, bad, h, 4, []int64{0}, 1) }},
		{"gatherMixed bad dst", func() error { return backendValue.encodeGatherRowsMixed(s, h, bad, 4, []int64{0}, 1) }},
		{"gatherMixed committed", func() error { return backendValue.encodeGatherRowsMixed(c, h, h, 4, []int64{0}, 1) }},

		{"fill bad scope", func() error { return backendValue.encodeFill(bad, h, 1, 4) }},
		{"fill bad buf", func() error { return backendValue.encodeFill(s, bad, 1, 4) }},
		{"fill committed", func() error { return backendValue.encodeFill(c, h, 1, 4) }},

		{"ew bad scope", func() error { return backendValue.encodeElementwise(bad, h, h, h, 4, ElementwiseAdd) }},
		{"ew bad left", func() error { return backendValue.encodeElementwise(s, bad, h, h, 4, ElementwiseAdd) }},
		{"ew bad right", func() error { return backendValue.encodeElementwise(s, h, bad, h, 4, ElementwiseAdd) }},
		{"ew bad dst", func() error { return backendValue.encodeElementwise(s, h, h, bad, 4, ElementwiseAdd) }},
		{"ew committed", func() error { return backendValue.encodeElementwise(c, h, h, h, 4, ElementwiseAdd) }},

		{"ewF16 bad scope", func() error { return backendValue.encodeElementwiseFloat16(bad, h, h, h, 4, ElementwiseAdd) }},
		{"ewF16 bad left", func() error { return backendValue.encodeElementwiseFloat16(s, bad, h, h, 4, ElementwiseAdd) }},
		{"ewF16 bad right", func() error { return backendValue.encodeElementwiseFloat16(s, h, bad, h, 4, ElementwiseAdd) }},
		{"ewF16 bad dst", func() error { return backendValue.encodeElementwiseFloat16(s, h, h, bad, 4, ElementwiseAdd) }},
		{"ewF16 committed", func() error { return backendValue.encodeElementwiseFloat16(c, h, h, h, 4, ElementwiseAdd) }},

		{"cast bad scope", func() error { return backendValue.encodeTensorCast(bad, h, h, 4, 0, 1) }},
		{"cast bad in", func() error { return backendValue.encodeTensorCast(s, bad, h, 4, 0, 1) }},
		{"cast bad dst", func() error { return backendValue.encodeTensorCast(s, h, bad, 4, 0, 1) }},
		{"cast committed", func() error { return backendValue.encodeTensorCast(c, h, h, 4, 0, 1) }},

		{"clip bad scope", func() error { return backendValue.encodeTensorClip(bad, h, h, 0, 1, 4) }},
		{"clip bad in", func() error { return backendValue.encodeTensorClip(s, bad, h, 0, 1, 4) }},
		{"clip bad dst", func() error { return backendValue.encodeTensorClip(s, h, bad, 0, 1, 4) }},
		{"clip committed", func() error { return backendValue.encodeTensorClip(c, h, h, 0, 1, 4) }},

		{"clipF16 bad scope", func() error { return backendValue.encodeTensorClipFloat16(bad, h, h, 0, 1, 4) }},
		{"clipF16 bad in", func() error { return backendValue.encodeTensorClipFloat16(s, bad, h, 0, 1, 4) }},
		{"clipF16 bad dst", func() error { return backendValue.encodeTensorClipFloat16(s, h, bad, 0, 1, 4) }},
		{"clipF16 committed", func() error { return backendValue.encodeTensorClipFloat16(c, h, h, 0, 1, 4) }},

		{"leaky bad scope", func() error { return backendValue.encodeTensorLeakyReLU(bad, h, h, 0.1, 4) }},
		{"leaky bad in", func() error { return backendValue.encodeTensorLeakyReLU(s, bad, h, 0.1, 4) }},
		{"leaky bad dst", func() error { return backendValue.encodeTensorLeakyReLU(s, h, bad, 0.1, 4) }},
		{"leaky committed", func() error { return backendValue.encodeTensorLeakyReLU(c, h, h, 0.1, 4) }},

		{"leakyF16 bad scope", func() error { return backendValue.encodeTensorLeakyReLUFloat16(bad, h, h, 0.1, 4) }},
		{"leakyF16 bad in", func() error { return backendValue.encodeTensorLeakyReLUFloat16(s, bad, h, 0.1, 4) }},
		{"leakyF16 bad dst", func() error { return backendValue.encodeTensorLeakyReLUFloat16(s, h, bad, 0.1, 4) }},
		{"leakyF16 committed", func() error { return backendValue.encodeTensorLeakyReLUFloat16(c, h, h, 0.1, 4) }},

		{"scale bad scope", func() error { return backendValue.encodeTensorScale(bad, h, h, 2, 4) }},
		{"scale bad in", func() error { return backendValue.encodeTensorScale(s, bad, h, 2, 4) }},
		{"scale bad dst", func() error { return backendValue.encodeTensorScale(s, h, bad, 2, 4) }},
		{"scale committed", func() error { return backendValue.encodeTensorScale(c, h, h, 2, 4) }},

		{"bcast bad scope", func() error { return backendValue.encodeTensorBroadcast(bad, h, h, h, BroadcastAdd, BroadcastSpec{}) }},
		{"bcast bad left", func() error { return backendValue.encodeTensorBroadcast(s, bad, h, h, BroadcastAdd, BroadcastSpec{}) }},
		{"bcast bad right", func() error { return backendValue.encodeTensorBroadcast(s, h, bad, h, BroadcastAdd, BroadcastSpec{}) }},
		{"bcast bad dst", func() error { return backendValue.encodeTensorBroadcast(s, h, h, bad, BroadcastAdd, BroadcastSpec{}) }},
		{"bcast committed", func() error { return backendValue.encodeTensorBroadcast(c, h, h, h, BroadcastAdd, BroadcastSpec{}) }},

		{"softmax bad scope", func() error { return backendValue.encodeTensorSoftmax(bad, h, h, 1, 2, 2) }},
		{"softmax bad in", func() error { return backendValue.encodeTensorSoftmax(s, bad, h, 1, 2, 2) }},
		{"softmax bad dst", func() error { return backendValue.encodeTensorSoftmax(s, h, bad, 1, 2, 2) }},
		{"softmax committed", func() error { return backendValue.encodeTensorSoftmax(c, h, h, 1, 2, 2) }},

		{"ln bad scope", func() error { return backendValue.encodeTensorLayerNorm(bad, h, h, h, h, 1, 4, 1e-5, 0, 0) }},
		{"ln bad in", func() error { return backendValue.encodeTensorLayerNorm(s, bad, h, h, h, 1, 4, 1e-5, 0, 0) }},
		{"ln bad w", func() error { return backendValue.encodeTensorLayerNorm(s, h, bad, h, h, 1, 4, 1e-5, 0, 0) }},
		{"ln bad b", func() error { return backendValue.encodeTensorLayerNorm(s, h, h, bad, h, 1, 4, 1e-5, 0, 0) }},
		{"ln bad dst", func() error { return backendValue.encodeTensorLayerNorm(s, h, h, h, bad, 1, 4, 1e-5, 0, 0) }},
		{"ln committed", func() error { return backendValue.encodeTensorLayerNorm(c, h, h, nil, h, 1, 4, 1e-5, 0, 0) }},

		{"bn bad scope", func() error { return backendValue.encodeTensorBatchNorm(bad, h, h, h, h, h, h, 1, 4, 1, 1e-5) }},
		{"bn bad in", func() error { return backendValue.encodeTensorBatchNorm(s, bad, h, h, h, h, h, 1, 4, 1, 1e-5) }},
		{"bn bad scale", func() error { return backendValue.encodeTensorBatchNorm(s, h, bad, h, h, h, h, 1, 4, 1, 1e-5) }},
		{"bn bad bias", func() error { return backendValue.encodeTensorBatchNorm(s, h, h, bad, h, h, h, 1, 4, 1, 1e-5) }},
		{"bn bad mean", func() error { return backendValue.encodeTensorBatchNorm(s, h, h, h, bad, h, h, 1, 4, 1, 1e-5) }},
		{"bn bad var", func() error { return backendValue.encodeTensorBatchNorm(s, h, h, h, h, bad, h, 1, 4, 1, 1e-5) }},
		{"bn bad dst", func() error { return backendValue.encodeTensorBatchNorm(s, h, h, h, h, h, bad, 1, 4, 1, 1e-5) }},
		{"bn committed", func() error { return backendValue.encodeTensorBatchNorm(c, h, h, h, h, h, h, 1, 4, 1, 1e-5) }},

		{"bnF16 bad scope", func() error {
			return backendValue.encodeTensorBatchNormFloat16(bad, h, h, h, h, h, h, 1, 4, 1, 1e-5)
		}},
		{"bnF16 bad in", func() error {
			return backendValue.encodeTensorBatchNormFloat16(s, bad, h, h, h, h, h, 1, 4, 1, 1e-5)
		}},
		{"bnF16 bad scale", func() error {
			return backendValue.encodeTensorBatchNormFloat16(s, h, bad, h, h, h, h, 1, 4, 1, 1e-5)
		}},
		{"bnF16 bad bias", func() error {
			return backendValue.encodeTensorBatchNormFloat16(s, h, h, bad, h, h, h, 1, 4, 1, 1e-5)
		}},
		{"bnF16 bad mean", func() error {
			return backendValue.encodeTensorBatchNormFloat16(s, h, h, h, bad, h, h, 1, 4, 1, 1e-5)
		}},
		{"bnF16 bad var", func() error {
			return backendValue.encodeTensorBatchNormFloat16(s, h, h, h, h, bad, h, 1, 4, 1, 1e-5)
		}},
		{"bnF16 bad dst", func() error {
			return backendValue.encodeTensorBatchNormFloat16(s, h, h, h, h, h, bad, 1, 4, 1, 1e-5)
		}},
		{"bnF16 committed", func() error {
			return backendValue.encodeTensorBatchNormFloat16(c, h, h, h, h, h, h, 1, 4, 1, 1e-5)
		}},

		{"pool bad scope", func() error { return backendValue.encodeTensorPool2D(bad, h, h, Pool2DSpec{}) }},
		{"pool bad in", func() error { return backendValue.encodeTensorPool2D(s, bad, h, Pool2DSpec{}) }},
		{"pool bad dst", func() error { return backendValue.encodeTensorPool2D(s, h, bad, Pool2DSpec{}) }},
		{"pool committed", func() error { return backendValue.encodeTensorPool2D(c, h, h, Pool2DSpec{}) }},

		{"conv bad scope", func() error { return backendValue.encodeTensorConv2D(bad, h, h, h, h, Conv2DSpec{}) }},
		{"conv bad in", func() error { return backendValue.encodeTensorConv2D(s, bad, h, h, h, Conv2DSpec{}) }},
		{"conv bad w", func() error { return backendValue.encodeTensorConv2D(s, h, bad, h, h, Conv2DSpec{}) }},
		{"conv bad b", func() error { return backendValue.encodeTensorConv2D(s, h, h, bad, h, Conv2DSpec{}) }},
		{"conv bad dst", func() error { return backendValue.encodeTensorConv2D(s, h, h, h, bad, Conv2DSpec{}) }},
		{"conv committed", func() error { return backendValue.encodeTensorConv2D(c, h, h, nil, h, Conv2DSpec{}) }},

		{"transpose bad scope", func() error { return backendValue.encodeTensorTranspose(bad, h, h, TransposeSpec{}) }},
		{"transpose bad in", func() error { return backendValue.encodeTensorTranspose(s, bad, h, TransposeSpec{}) }},
		{"transpose bad dst", func() error { return backendValue.encodeTensorTranspose(s, h, bad, TransposeSpec{}) }},
		{"transpose committed", func() error { return backendValue.encodeTensorTranspose(c, h, h, TransposeSpec{}) }},

		{"concat bad scope", func() error {
			return backendValue.encodeTensorConcat(bad, []any{h}, h, ConcatSpec{SrcAxisLens: []uint32{1}})
		}},
		{"concat bad dst", func() error {
			return backendValue.encodeTensorConcat(s, []any{h}, bad, ConcatSpec{SrcAxisLens: []uint32{1}})
		}},
		{"concat bad in", func() error {
			return backendValue.encodeTensorConcat(s, []any{bad}, h, ConcatSpec{SrcAxisLens: []uint32{1}})
		}},
		{"concat committed", func() error {
			return backendValue.encodeTensorConcat(c, []any{h}, h, ConcatSpec{SrcAxisLens: []uint32{1}})
		}},

		{"mmlt bad scope", func() error { return backendValue.encodeTensorMatMulLeftTranspose(bad, h, h, h, 2, 2, 2, 0) }},
		{"mmlt bad left", func() error { return backendValue.encodeTensorMatMulLeftTranspose(s, bad, h, h, 2, 2, 2, 0) }},
		{"mmlt bad right", func() error { return backendValue.encodeTensorMatMulLeftTranspose(s, h, bad, h, 2, 2, 2, 0) }},
		{"mmlt bad dst", func() error { return backendValue.encodeTensorMatMulLeftTranspose(s, h, h, bad, 2, 2, 2, 0) }},
		{"mmlt committed", func() error { return backendValue.encodeTensorMatMulLeftTranspose(c, h, h, h, 2, 2, 2, 0) }},

		{"bmm bad scope", func() error { return backendValue.encodeTensorBatchedMatMul(bad, h, h, h, BatchedMatMulSpec{}) }},
		{"bmm bad left", func() error { return backendValue.encodeTensorBatchedMatMul(s, bad, h, h, BatchedMatMulSpec{}) }},
		{"bmm bad right", func() error { return backendValue.encodeTensorBatchedMatMul(s, h, bad, h, BatchedMatMulSpec{}) }},
		{"bmm bad dst", func() error { return backendValue.encodeTensorBatchedMatMul(s, h, h, bad, BatchedMatMulSpec{}) }},
		{"bmm committed", func() error { return backendValue.encodeTensorBatchedMatMul(c, h, h, h, BatchedMatMulSpec{}) }},

		{"kv bad scope", func() error { return backendValue.encodeKVAppend(bad, h, h, h, 2, 0) }},
		{"kv bad buf", func() error { return backendValue.encodeKVAppend(s, h, bad, h, 2, 0) }},
		{"kv committed", func() error { return backendValue.encodeKVAppend(c, h, h, h, 2, 0) }},

		{"kvF16 bad scope", func() error { return backendValue.encodeKVAppendFloat16(bad, h, h, h, 2, 0) }},
		{"kvF16 bad buf", func() error { return backendValue.encodeKVAppendFloat16(s, h, bad, h, 2, 0) }},
		{"kvF16 committed", func() error { return backendValue.encodeKVAppendFloat16(c, h, h, h, 2, 0) }},

		{"attn bad scope", func() error {
			return backendValue.encodeAttentionMath(bad, TensorRMSNorm, [4]any{h, h, h, nil}, [6]uint32{4}, 1)
		}},
		{"attn bad buf", func() error {
			return backendValue.encodeAttentionMath(s, TensorRMSNorm, [4]any{h, bad, h, nil}, [6]uint32{4}, 1)
		}},
		{"attn committed", func() error {
			return backendValue.encodeAttentionMath(c, TensorRMSNorm, [4]any{h, h, h, nil}, [6]uint32{4}, 1)
		}},

		{"addRow bad scope", func() error { return backendValue.encodeAddRowVector(bad, h, h, 2, 2) }},
		{"addRow bad vals", func() error { return backendValue.encodeAddRowVector(s, bad, h, 2, 2) }},
		{"addRow bad vec", func() error { return backendValue.encodeAddRowVector(s, h, bad, 2, 2) }},
		{"addRow committed", func() error { return backendValue.encodeAddRowVector(c, h, h, 2, 2) }},

		{"addScaled bad scope", func() error { return backendValue.encodeAddScaled(bad, h, h, h, 1, 4) }},
		{"addScaled bad l", func() error { return backendValue.encodeAddScaled(s, bad, h, h, 1, 4) }},
		{"addScaled bad r", func() error { return backendValue.encodeAddScaled(s, h, bad, h, 1, 4) }},
		{"addScaled bad dst", func() error { return backendValue.encodeAddScaled(s, h, h, bad, 1, 4) }},
		{"addScaled committed", func() error { return backendValue.encodeAddScaled(c, h, h, h, 1, 4) }},

		{"relu bad scope", func() error { return backendValue.encodeReLU(bad, h, h, 4) }},
		{"relu bad in", func() error { return backendValue.encodeReLU(s, bad, h, 4) }},
		{"relu bad dst", func() error { return backendValue.encodeReLU(s, h, bad, 4) }},
		{"relu committed", func() error { return backendValue.encodeReLU(c, h, h, 4) }},

		{"reluBwd bad scope", func() error { return backendValue.encodeReLUBackward(bad, h, h, h, 4) }},
		{"reluBwd bad in", func() error { return backendValue.encodeReLUBackward(s, bad, h, h, 4) }},
		{"reluBwd bad grad", func() error { return backendValue.encodeReLUBackward(s, h, bad, h, 4) }},
		{"reluBwd bad dst", func() error { return backendValue.encodeReLUBackward(s, h, h, bad, 4) }},
		{"reluBwd committed", func() error { return backendValue.encodeReLUBackward(c, h, h, h, 4) }},

		{"smRows bad scope", func() error { return backendValue.encodeSoftmaxRows(bad, h, h, 2, 2) }},
		{"smRows bad in", func() error { return backendValue.encodeSoftmaxRows(s, bad, h, 2, 2) }},
		{"smRows bad dst", func() error { return backendValue.encodeSoftmaxRows(s, h, bad, 2, 2) }},
		{"smRows committed", func() error { return backendValue.encodeSoftmaxRows(c, h, h, 2, 2) }},

		{"smRowsBwd bad scope", func() error { return backendValue.encodeSoftmaxRowsBackward(bad, h, h, h, 2, 2) }},
		{"smRowsBwd bad in", func() error { return backendValue.encodeSoftmaxRowsBackward(s, bad, h, h, 2, 2) }},
		{"smRowsBwd bad grad", func() error { return backendValue.encodeSoftmaxRowsBackward(s, h, bad, h, 2, 2) }},
		{"smRowsBwd bad dst", func() error { return backendValue.encodeSoftmaxRowsBackward(s, h, h, bad, 2, 2) }},
		{"smRowsBwd committed", func() error { return backendValue.encodeSoftmaxRowsBackward(c, h, h, h, 2, 2) }},

		{"colSums bad scope", func() error { return backendValue.encodeColumnSums(bad, h, h, 2, 2, false) }},
		{"colSums bad in", func() error { return backendValue.encodeColumnSums(s, bad, h, 2, 2, false) }},
		{"colSums bad dst", func() error { return backendValue.encodeColumnSums(s, h, bad, 2, 2, false) }},
		{"colSums committed", func() error { return backendValue.encodeColumnSums(c, h, h, 2, 2, false) }},

		{"cce bad scope", func() error { return backendValue.encodeCategoricalCrossEntropy(bad, h, h, h, 2, 2, 0.1) }},
		{"cce bad pred", func() error { return backendValue.encodeCategoricalCrossEntropy(s, bad, h, h, 2, 2, 0.1) }},
		{"cce bad tgt", func() error { return backendValue.encodeCategoricalCrossEntropy(s, h, bad, h, 2, 2, 0.1) }},
		{"cce bad dst", func() error { return backendValue.encodeCategoricalCrossEntropy(s, h, h, bad, 2, 2, 0.1) }},
		{"cce committed", func() error { return backendValue.encodeCategoricalCrossEntropy(c, h, h, h, 2, 2, 0.1) }},

		{"cceGrad bad scope", func() error { return backendValue.encodeCategoricalCrossEntropyGradient(bad, h, h, h, 2, 2, 0.1) }},
		{"cceGrad bad pred", func() error { return backendValue.encodeCategoricalCrossEntropyGradient(s, bad, h, h, 2, 2, 0.1) }},
		{"cceGrad bad tgt", func() error { return backendValue.encodeCategoricalCrossEntropyGradient(s, h, bad, h, 2, 2, 0.1) }},
		{"cceGrad bad dst", func() error { return backendValue.encodeCategoricalCrossEntropyGradient(s, h, h, bad, 2, 2, 0.1) }},
		{"cceGrad committed", func() error { return backendValue.encodeCategoricalCrossEntropyGradient(c, h, h, h, 2, 2, 0.1) }},

		{"matmul bad scope", func() error { return backendValue.encodeMatMul(bad, h, h, h, matMulDimensions{}, OperationMatMul) }},
		{"matmul bad l", func() error { return backendValue.encodeMatMul(s, bad, h, h, matMulDimensions{}, OperationMatMul) }},
		{"matmul bad r", func() error { return backendValue.encodeMatMul(s, h, bad, h, matMulDimensions{}, OperationMatMul) }},
		{"matmul bad dst", func() error { return backendValue.encodeMatMul(s, h, h, bad, matMulDimensions{}, OperationMatMul) }},
		{"matmul committed", func() error { return backendValue.encodeMatMul(c, h, h, h, matMulDimensions{}, OperationMatMul) }},
	}

	for _, tt := range guardCalls {
		t.Run(tt.name, func(t *testing.T) {
			if err = tt.fn(); err == nil {
				t.Fatalf("%s returned nil error", tt.name)
			}
		})
	}
}

func Test_MetalBackendTensorKernelsExecution(t *testing.T) {
	var (
		runtime   *Runtime
		execution *Execution
		available bool
		err       error
	)

	runtime = requireMetalRuntime(t)
	if execution, available, err = NewSharedExecution(); err != nil || !available || execution == nil {
		t.Fatalf("NewSharedExecution = (%v, %t, %v), want valid execution", execution, available, err)
	}
	_ = execution.Abort(nil)

	allocF32 := func(values ...float32) *Buffer {
		t.Helper()
		b, e := runtime.NewBuffer(uint64(len(values)))
		if e != nil {
			t.Fatalf("NewBuffer(%d) error: %v", len(values), e)
		}
		if e = b.Upload(values); e != nil {
			b.Release()
			t.Fatalf("Upload error: %v", e)
		}
		t.Cleanup(b.Release)
		return b
	}
	allocBytes := func(size uint64) *Buffer {
		t.Helper()
		b, e := runtime.NewByteBuffer(size)
		if e != nil {
			t.Fatalf("NewByteBuffer(%d) error: %v", size, e)
		}
		t.Cleanup(b.Release)
		return b
	}

	// UploadBytes / DownloadBytes round-trip.
	rawIn := []byte{1, 2, 3, 4, 5, 6, 7, 8}
	rawBuf := allocBytes(8)
	if err = rawBuf.UploadBytes(rawIn); err != nil {
		t.Fatalf("UploadBytes error: %v", err)
	}
	rawOut := make([]byte, 8)
	if err = rawBuf.DownloadBytes(rawOut); err != nil {
		t.Fatalf("DownloadBytes error: %v", err)
	}
	if !slices.Equal(rawOut, rawIn) {
		t.Fatalf("DownloadBytes = %x, want %x", rawOut, rawIn)
	}

	// Prepare buffers for tensor kernels.
	f4A := allocF32(1, -2, 3, -4)
	f4B := allocF32(0.5, 1.5, -1, 2)
	f4C := allocF32(0, 0, 0, 0)
	f2A := allocF32(1, 2)
	f2B := allocF32(10, 20)
	f1 := allocF32(0)
	f8A := allocF32(1, 2, 3, 4, 5, 6, 7, 8)
	f8B := allocF32(0, 0, 0, 0, 0, 0, 0, 0)
	f8C := allocF32(0, 0, 0, 0, 0, 0, 0, 0)
	f32K := allocF32(make([]float32, 32)...)

	b8A := allocBytes(8)
	b8B := allocBytes(8)
	b8C := allocBytes(8)
	_ = b8A.UploadUint16([]uint16{0x3c00, 0xbc00, 0x4000, 0xc000})
	_ = b8B.UploadUint16([]uint16{0x3c00, 0x3c00, 0x3c00, 0x3c00})
	b16KV := allocBytes(16)
	b34Q8 := allocBytes(34)
	b18Q40 := allocBytes(18)
	b20Q41 := allocBytes(20)

	scope, err := runtime.NewScope()
	if err != nil {
		t.Fatalf("NewScope returned error: %v", err)
	}
	defer scope.Release()

	steps := []struct {
		name string
		fn   func() error
	}{
		{"GatherRows", func() error { return scope.EncodeGatherRows(f4A, f2A, 2, 4, []int64{1}) }},
		{"GatherRowsMixed", func() error { return scope.EncodeGatherRowsMixed(b8A, f4C, 4, []int64{0}, 1) }},
		{"ElementwiseF16Add", func() error { return scope.EncodeElementwiseFloat16(b8A, b8B, b8C, ElementwiseAdd) }},
		{"ElementwiseF16ReLU", func() error { return scope.EncodeElementwiseFloat16(b8A, nil, b8C, ElementwiseReLU) }},
		{"CastF32ToF16", func() error { return scope.EncodeTensorCast(f4A, b8C, 4, 0, 1) }},
		{"CastF16ToF32", func() error { return scope.EncodeTensorCast(b8A, f4C, 4, 1, 0) }},
		{"Clip", func() error { return scope.EncodeTensorClip(f4A, f4C, -1, 1) }},
		{"ClipF16", func() error { return scope.EncodeTensorClipFloat16(b8A, b8C, -1, 1) }},
		{"LeakyReLU", func() error { return scope.EncodeTensorLeakyReLU(f4A, f4C, 0.1) }},
		{"LeakyReLUF16", func() error { return scope.EncodeTensorLeakyReLUFloat16(b8A, b8C, 0.1) }},
		{"Broadcast", func() error {
			return scope.EncodeTensorBroadcast(f2A, f2B, f4C, BroadcastAdd, BroadcastSpec{
				Rank: 2, Count: 4, Dims: [6]uint32{2, 2},
				OutStrides: [6]uint32{2, 1}, LeftStrides: [6]uint32{1, 0}, RightStrides: [6]uint32{0, 1},
			})
		}},
		{"TensorSoftmax", func() error { return scope.EncodeTensorSoftmax(f4A, f4C, 2, 2, 1) }},
		{"LayerNorm", func() error { return scope.EncodeTensorLayerNorm(f4A, f4B, f4B, f4C, 1, 4, 1e-5, 0, 0) }},
		{"LayerNormNoBias", func() error { return scope.EncodeTensorLayerNorm(f4A, f4B, nil, f4C, 1, 4, 1e-5, 0, 0) }},
		{"BatchNorm", func() error { return scope.EncodeTensorBatchNorm(f4A, f4B, f4B, f4B, f4B, f4C, 1, 4, 1, 1e-5) }},
		{"BatchNormF16", func() error { return scope.EncodeTensorBatchNormFloat16(b8A, f4B, f4B, f4B, f4B, b8C, 1, 4, 1, 1e-5) }},
		{"Pool2DMax", func() error {
			return scope.EncodeTensorPool2D(f4A, f1, Pool2DSpec{
				ChannelsTotal: 1, InH: 2, InW: 2, OutH: 1, OutW: 1,
				KernelH: 2, KernelW: 2, StrideH: 1, StrideW: 1, DilationH: 1, DilationW: 1,
			})
		}},
		{"Pool2DAvgF16", func() error {
			return scope.EncodeTensorPool2D(b8A, allocBytes(2), Pool2DSpec{
				ChannelsTotal: 1, InH: 2, InW: 2, OutH: 1, OutW: 1,
				KernelH: 2, KernelW: 2, StrideH: 1, StrideW: 1, DilationH: 1, DilationW: 1,
				CountIncludePad: true, Average: true, Float16: true,
			})
		}},
		{"Conv2DF32", func() error {
			return scope.EncodeTensorConv2D(f4A, f4B, f1, allocF32(0), Conv2DSpec{
				Batch: 1, InChannels: 1, InH: 2, InW: 2,
				OutChannels: 1, OutH: 1, OutW: 1, KernelH: 2, KernelW: 2,
				StrideH: 1, StrideW: 1, DilationH: 1, DilationW: 1, Groups: 1,
				HasBias: true,
			})
		}},
		{"Conv2DF16", func() error {
			return scope.EncodeTensorConv2D(b8A, b8B, nil, allocBytes(2), Conv2DSpec{
				Batch: 1, InChannels: 1, InH: 2, InW: 2,
				OutChannels: 1, OutH: 1, OutW: 1, KernelH: 2, KernelW: 2,
				StrideH: 1, StrideW: 1, DilationH: 1, DilationW: 1, Groups: 1,
				WeightDType: 1, Float16: true,
			})
		}},
		{"Transpose", func() error {
			return scope.EncodeTensorTranspose(f4A, f4C, TransposeSpec{
				Rank: 2, Count: 4, ElemBytes: 4, Dims: [6]uint32{2, 2}, OutStrides: [6]uint32{2, 1}, InStrides: [6]uint32{1, 2},
			})
		}},
		{"Concat", func() error {
			return scope.EncodeTensorConcat([]*Buffer{f4A, f4B}, f8B, ConcatSpec{
				Outer: 2, Inner: 1, DstAxisLen: 4, ElemBytes: 4, SrcAxisLens: []uint32{2, 2},
			})
		}},
		{"MatMulLeftTranspose", func() error { return scope.EncodeTensorMatMulLeftTranspose(f4A, f4B, f4C, 2, 2, 2, 0) }},
		{"BatchedMatMul", func() error {
			return scope.EncodeTensorBatchedMatMul(f8A, f8B, f8C, BatchedMatMulSpec{
				M: 2, N: 2, K: 2, TotalBatches: 2, BatchRank: 1, RightTransposed: true,
				OutBatchStrides: [4]uint32{4}, LeftBatchStrides: [4]uint32{4}, RightBatchStrides: [4]uint32{4},
			})
		}},
		{"KVAppend", func() error { return scope.EncodeKVAppend(f4A, f4B, f8B, 4, 0) }},
		{"KVAppendF16", func() error { return scope.EncodeKVAppendFloat16(f4A, f4B, b16KV, 4, 0) }},
		{"AttentionRMSNorm", func() error {
			return scope.EncodeAttentionMath(TensorRMSNorm, f8A, f4A, f8C, nil, [6]uint32{4, 0x3727c5ac}, 2)
		}},
		{"AttentionRotatePairs", func() error {
			return scope.EncodeAttentionMath(TensorRotatePairs, f8A, f4A, f8C, f4B, [6]uint32{2, 1, 0}, 4)
		}},
		{"AttentionCausal", func() error {
			return scope.EncodeAttentionMath(TensorCausalAttention, f8A, f8B, f8C, nil, [6]uint32{4, 2, 1, 4, 1, 0}, 2)
		}},
		{"MatMulTensor", func() error { return scope.EncodeMatMul(f4A, f4B, f4C, 2, 2, 2, 2, 2, 2, OperationTensorMatMul) }},
		{"MatMulTensorRT", func() error {
			return scope.EncodeMatMul(f4A, f4B, f4C, 2, 2, 2, 2, 2, 2, OperationTensorMatMulRightTranspose)
		}},
		{"MatMulFP16", func() error { return scope.EncodeMatMul(f4A, b8A, f4C, 2, 2, 2, 2, 2, 2, OperationTensorMatMulFloat16) }},
		{"MatMulFP16RT", func() error {
			return scope.EncodeMatMul(f4A, b8A, f4C, 2, 2, 2, 2, 2, 2, OperationTensorMatMulRightTransposeFloat16)
		}},
		{"MatMulBF16", func() error {
			return scope.EncodeMatMul(f4A, b8A, f4C, 2, 2, 2, 2, 2, 2, OperationTensorMatMulBFloat16)
		}},
		{"MatMulBF16RT", func() error {
			return scope.EncodeMatMul(f4A, b8A, f4C, 2, 2, 2, 2, 2, 2, OperationTensorMatMulRightTransposeBFloat16)
		}},
		{"MatMulQ8_0", func() error {
			return scope.EncodeMatMul(f32K, b34Q8, f1, 1, 32, 1, 32, 1, 1, OperationTensorMatMulRightTransposeQ8_0)
		}},
		{"MatMulQ4_0", func() error {
			return scope.EncodeMatMul(f32K, b18Q40, f1, 1, 32, 1, 32, 1, 1, OperationTensorMatMulRightTransposeQ4_0)
		}},
		{"MatMulQ4_1", func() error {
			return scope.EncodeMatMul(f32K, b20Q41, f1, 1, 32, 1, 32, 1, 1, OperationTensorMatMulRightTransposeQ4_1)
		}},
	}

	for _, step := range steps {
		if err = step.fn(); err != nil {
			t.Fatalf("%s encode returned error: %v", step.name, err)
		}
	}
	if err = scope.Commit(); err != nil {
		t.Fatalf("Commit returned error: %v", err)
	}
	if err = scope.Wait(); err != nil {
		t.Fatalf("Wait returned error: %v", err)
	}

	// Verify MatMulEligible reports true when warm on Metal for warm threshold.
	if !MatMulEligible(metalMatMulWarmMinOperations) {
		t.Fatal("MatMulEligible at warm threshold after Metal init = false, want true")
	}

	// Verify runtime.lastError fallback formatting.
	if backendValue, ok := runtime.backend.(*metalBackend); ok {
		if got := backendValue.lastError("op"); !strings.Contains(got.Error(), "op:") {
			t.Fatalf("lastError = %v, want prefixed op:", got)
		}
	}
}
