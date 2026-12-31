//go:build !cgo || !vulkan || purego || (!linux && !darwin)

package vulkan

import (
	"errors"
	"testing"

	"github.com/GopherML/neuralnetwork/internal/device"
)

func TestVulkanStubReturnsUnavailable(t *testing.T) {
	if rt, err := DefaultRuntime(); rt != nil || !errors.Is(err, ErrBackendUnavailable) {
		t.Fatalf("DefaultRuntime = (%v, %v), want (nil, ErrBackendUnavailable)", rt, err)
	}
	if rt, err := Open(); rt != nil || !errors.Is(err, ErrBackendUnavailable) {
		t.Fatalf("Open = (%v, %v), want (nil, ErrBackendUnavailable)", rt, err)
	}

	var rt Runtime
	if rt.DeviceInfo().Name != "" || rt.MaxBufferLength() != 0 || rt.ResourceSnapshot() != (ResourceSnapshot{}) {
		t.Fatal("expected zero values from stub Runtime")
	}
	if err := rt.Close(); err != nil {
		t.Fatalf("Close = %v", err)
	}
	if _, err := rt.NewBuffer(4); !errors.Is(err, ErrBackendUnavailable) {
		t.Fatalf("NewBuffer = %v", err)
	}
	if _, err := rt.NewByteBuffer(4); !errors.Is(err, ErrBackendUnavailable) {
		t.Fatalf("NewByteBuffer = %v", err)
	}
	if _, err := rt.NewScope(); !errors.Is(err, ErrBackendUnavailable) {
		t.Fatalf("NewScope = %v", err)
	}

	var buf Buffer
	if buf.ByteSize() != 0 || buf.Count() != 0 || buf.Offset() != 0 || buf.UsesStaging() {
		t.Fatal("expected zero values from stub Buffer")
	}
	for _, err := range []error{
		buf.Upload(nil),
		buf.Download(nil),
		buf.UploadUint16(nil),
		buf.DownloadUint16(nil),
		buf.UploadBytes(nil),
		buf.DownloadBytes(nil),
	} {
		if !errors.Is(err, ErrBackendUnavailable) {
			t.Fatalf("stub Buffer op = %v, want ErrBackendUnavailable", err)
		}
	}
	buf.Release()

	var sc Scope
	for i, err := range []error{
		sc.EncodeFill(&buf, 0),
		sc.EncodeFillFloat16(&buf, 0),
		sc.EncodeFillInt32(&buf, 0),
		sc.EncodeCopy(&buf, &buf),
		sc.EncodeElementwise(&buf, &buf, &buf, 0),
		sc.EncodeMatMul(&buf, &buf, &buf, 1, 1, 1, false),
		sc.EncodeMatMulTyped(&buf, &buf, &buf, 1, 1, 1, false, 0, 0, 0),
		sc.EncodeMatMulLeftTranspose(&buf, &buf, &buf, 1, 1, 1, 0, 0, 0),
		sc.EncodeBatchedMatMul(&buf, &buf, &buf, device.BatchedMatMulSpec{}),
		sc.EncodeTranspose(&buf, &buf, device.TransposeSpec{}),
		sc.EncodeLayerNorm(&buf, &buf, &buf, &buf, 1, 1, 1e-5, false, 0, 0),
		sc.EncodeLayerNormChannelFirst(&buf, &buf, &buf, &buf, 1, 1, 1, 1e-5, false, 0, 0),
		sc.EncodeSoftmax(&buf, &buf, 1, 1, 1, false),
		sc.EncodeSDPA(&buf, &buf, &buf, &buf, &buf, device.SDPASpec{}),
		sc.EncodeAttentionMath(0, &buf, &buf, &buf, &buf, [6]uint32{}, 1),
		sc.EncodeKVAppend(&buf, &buf, &buf, 1, 1, false),
		sc.EncodeBroadcast(&buf, &buf, &buf, 0, device.BroadcastSpec{}),
		sc.EncodeLogicalNot(&buf, &buf, 1),
		sc.EncodeAddRowVector(&buf, &buf, 1, 1, false),
		sc.EncodeScale(&buf, &buf, 1, false),
		sc.EncodeConcat(nil, &buf, device.ConcatSpec{}),
		sc.EncodeSliceAxis(&buf, &buf, device.SliceAxisSpec{}),
		sc.EncodeClip(&buf, &buf, 0, 1, false),
		sc.EncodeQuantizeDequantize(&buf, &buf, 1, 0, 0, 1, false),
		sc.EncodeDynamicQuantize(&buf, &buf, &buf, false),
		sc.EncodeWhere(&buf, &buf, &buf, &buf, device.WhereSpec{}),
		sc.EncodeCast(&buf, &buf, 1, 0, 0),
		sc.EncodeConv2D(&buf, &buf, &buf, &buf, device.Conv2DSpec{}),
		sc.EncodeConvTranspose2D(&buf, &buf, &buf, &buf, device.ConvTranspose2DSpec{}),
		sc.EncodePool2D(&buf, &buf, device.Pool2DSpec{}),
		sc.EncodeBatchNorm(&buf, &buf, &buf, &buf, &buf, &buf, 1, 1, 1, 1e-5, false),
		sc.EncodeResizeNearest2D(&buf, &buf, 1, 1, 1, 1, 1, false),
		sc.EncodeResizeBilinear2D(&buf, &buf, device.Resize2DSpec{}),
		sc.EncodeResizeBicubic2D(&buf, &buf, device.Resize2DSpec{}),
		sc.EncodePad(&buf, &buf, device.PadSpec{}),
		sc.EncodePadInt32(&buf, &buf, device.PadSpec{}, 0),
		sc.EncodeLeakyReLU(&buf, &buf, 0.1, false),
		sc.EncodeGridSample2D(&buf, &buf, &buf, device.GridSample2DSpec{}),
		sc.EncodeTopK(&buf, &buf, &buf, device.TopKSpec{}),
		sc.EncodeGatherElements(&buf, &buf, &buf, device.GatherElementsSpec{}),
		sc.EncodeGatherRows(&buf, &buf, 1, nil, 0, 0),
		sc.EncodeTile(&buf, &buf, device.TileSpec{}),
		sc.EncodeReduceSum(&buf, &buf, 1, 1, 1, false),
		sc.EncodeReduceSumInt32(&buf, &buf, 1, 1, 1),
		sc.EncodeReduceMinMax(&buf, &buf, 1, 1, 1, false, false),
		sc.EncodeArgMax(&buf, &buf, 1, 1, false),
		sc.EncodeSwiGLUSplit(&buf, &buf, 1, 1, false),
		sc.EncodeBatchedMatMulBiasAct(&buf, &buf, &buf, &buf, device.BatchedMatMulSpec{}),
		sc.EncodeChannelScaleResidualAdd(&buf, &buf, &buf, &buf, 1, 1, false, 0),
		sc.EncodeChannelScaleAddLayerNorm(&buf, &buf, &buf, &buf, &buf, &buf, &buf, 1, 1, 1e-5, false, 0, 0, 0),
		sc.EncodeSplitQKVTranspose4D(&buf, &buf, &buf, &buf, &buf, 1, 1, 1, 1, false, 0),
		sc.EncodeGridSample2DWeightedReduce(&buf, &buf, &buf, &buf, device.GridSample2DWeightedReduceSpec{}),
		sc.EncodeInverseSigmoidAddSigmoid(&buf, &buf, &buf, 1, 1e-4, false),
		sc.Commit(),
		sc.Wait(),
	} {
		if !errors.Is(err, ErrBackendUnavailable) {
			t.Fatalf("stub Scope op #%d = %v, want ErrBackendUnavailable", i, err)
		}
	}
	if err := sc.Release(); err != nil {
		t.Fatalf("Release = %v", err)
	}
}
