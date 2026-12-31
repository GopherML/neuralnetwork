//go:build !darwin || !cgo || !metal || purego

package device

import (
	"errors"
	"testing"
)

func Test_UnavailableBackendContract(t *testing.T) {
	var (
		runtimeBackend backend
		available      bool
		maxBytes       uint64
		handle         any
		complete       bool
		snapshot       ResourceSnapshot
		err            error
	)

	runtimeBackend = newPlatformBackend()
	if runtimeBackend == nil {
		t.Fatal("newPlatformBackend returned nil")
	}

	available, err = runtimeBackend.available()
	if err != nil {
		t.Fatalf("available returned error: %v", err)
	}
	if available {
		t.Fatal("available = true, want false")
	}

	maxBytes = runtimeBackend.maxBufferLength()
	if maxBytes != 0 {
		t.Fatalf("maxBufferLength = %d, want 0", maxBytes)
	}

	if handle, err = runtimeBackend.newBuffer(16); !errors.Is(err, ErrUnavailable) || handle != nil {
		t.Fatalf("newBuffer = (%v, %v), want (nil, ErrUnavailable)", handle, err)
	}
	if handle, err = runtimeBackend.newScope(); !errors.Is(err, ErrUnavailable) || handle != nil {
		t.Fatalf("newScope = (%v, %v), want (nil, ErrUnavailable)", handle, err)
	}

	runtimeBackend.releaseBuffer(nil)

	type stubCall struct {
		name string
		fn   func() error
	}

	calls := []stubCall{
		{name: "upload", fn: func() error { return runtimeBackend.upload(nil, nil) }},
		{name: "download", fn: func() error { return runtimeBackend.download(nil, nil) }},
		{name: "uploadBytes", fn: func() error { return runtimeBackend.uploadBytes(nil, nil) }},
		{name: "downloadBytes", fn: func() error { return runtimeBackend.downloadBytes(nil, nil) }},
		{name: "uploadUint16", fn: func() error { return runtimeBackend.uploadUint16(nil, nil) }},
		{name: "downloadUint16", fn: func() error { return runtimeBackend.downloadUint16(nil, nil) }},
		{name: "encodeCopy", fn: func() error { return runtimeBackend.encodeCopy(nil, nil, nil, 0) }},
		{name: "encodeGatherRows", fn: func() error { return runtimeBackend.encodeGatherRows(nil, nil, nil, 0, nil) }},
		{name: "encodeFill", fn: func() error { return runtimeBackend.encodeFill(nil, nil, 0, 0) }},
		{name: "encodeElementwise", fn: func() error {
			return runtimeBackend.encodeElementwise(nil, nil, nil, nil, 0, ElementwiseAdd)
		}},
		{name: "encodeElementwiseFloat16", fn: func() error {
			return runtimeBackend.encodeElementwiseFloat16(nil, nil, nil, nil, 0, ElementwiseAdd)
		}},
		{name: "encodeTensorCast", fn: func() error { return runtimeBackend.encodeTensorCast(nil, nil, nil, 0, 0, 0) }},
		{name: "encodeTensorClip", fn: func() error { return runtimeBackend.encodeTensorClip(nil, nil, nil, 0, 1, 0) }},
		{name: "encodeTensorClipFloat16", fn: func() error {
			return runtimeBackend.encodeTensorClipFloat16(nil, nil, nil, 0, 1, 0)
		}},
		{name: "encodeTensorLeakyReLU", fn: func() error {
			return runtimeBackend.encodeTensorLeakyReLU(nil, nil, nil, 0.1, 0)
		}},
		{name: "encodeTensorLeakyReLUFloat16", fn: func() error {
			return runtimeBackend.encodeTensorLeakyReLUFloat16(nil, nil, nil, 0.1, 0)
		}},
		{name: "encodeTensorQuantizeDequantize", fn: func() error {
			return runtimeBackend.encodeTensorQuantizeDequantize(nil, nil, nil, 1, 0, 0, 255, 0)
		}},
		{name: "encodeTensorQuantizeDequantizeFloat16", fn: func() error {
			return runtimeBackend.encodeTensorQuantizeDequantizeFloat16(nil, nil, nil, 1, 0, 0, 255, 0)
		}},
		{name: "encodeTensorDynamicQuantize", fn: func() error {
			return runtimeBackend.encodeTensorDynamicQuantize(nil, nil, nil, nil, 0, false)
		}},
		{name: "encodeTensorResizeBilinear2D", fn: func() error {
			return runtimeBackend.encodeTensorResizeBilinear2D(nil, nil, nil, Resize2DSpec{})
		}},
		{name: "encodeTensorResizeBicubic2D", fn: func() error {
			return runtimeBackend.encodeTensorResizeBicubic2D(nil, nil, nil, Resize2DSpec{})
		}},
		{name: "encodeTensorScale", fn: func() error { return runtimeBackend.encodeTensorScale(nil, nil, nil, 1, 0) }},
		{name: "encodeTensorBroadcast", fn: func() error {
			return runtimeBackend.encodeTensorBroadcast(nil, nil, nil, nil, BroadcastAdd, BroadcastSpec{})
		}},
		{name: "encodeTensorReduceSum", fn: func() error {
			return runtimeBackend.encodeTensorReduceSum(nil, nil, nil, 0, 0, 0, false)
		}},
		{name: "encodeTensorReduceMinMax", fn: func() error {
			return runtimeBackend.encodeTensorReduceMinMax(nil, nil, nil, 0, 0, 0, false, false)
		}},
		{name: "encodeTensorGridSample2D", fn: func() error {
			return runtimeBackend.encodeTensorGridSample2D(nil, nil, nil, nil, GridSample2DSpec{})
		}},
		{name: "encodeTensorTopK", fn: func() error {
			return runtimeBackend.encodeTensorTopK(nil, nil, nil, nil, TopKSpec{})
		}},
		{name: "encodeTensorGatherElements", fn: func() error {
			return runtimeBackend.encodeTensorGatherElements(nil, nil, nil, nil, GatherElementsSpec{})
		}},
		{name: "encodeTensorTile", fn: func() error {
			return runtimeBackend.encodeTensorTile(nil, nil, nil, TileSpec{})
		}},
		{name: "encodeTensorSliceAxis", fn: func() error {
			return runtimeBackend.encodeTensorSliceAxis(nil, nil, nil, SliceAxisSpec{})
		}},
		{name: "encodeTensorPad", fn: func() error {
			return runtimeBackend.encodeTensorPad(nil, nil, nil, PadSpec{})
		}},
		{name: "encodeTensorWhere", fn: func() error {
			return runtimeBackend.encodeTensorWhere(nil, nil, nil, nil, nil, WhereSpec{})
		}},
		{name: "encodeTensorSoftmax", fn: func() error { return runtimeBackend.encodeTensorSoftmax(nil, nil, nil, 0, 0, 0) }},
		{name: "encodeTensorLayerNorm", fn: func() error {
			return runtimeBackend.encodeTensorLayerNorm(nil, nil, nil, nil, nil, 0, 0, 0, 0, 0)
		}},
		{name: "encodeTensorAddRMSNorm", fn: func() error {
			return runtimeBackend.encodeTensorAddRMSNorm(nil, nil, nil, nil, nil, nil, 0, 0, 0, 0, false)
		}},
		{name: "encodeTensorAddLayerNorm", fn: func() error {
			return runtimeBackend.encodeTensorAddLayerNorm(nil, nil, nil, nil, nil, nil, nil, 0, 0, 0, 0, 0, false)
		}},
		{name: "encodeMatMulBiasAct", fn: func() error {
			return runtimeBackend.encodeMatMulBiasAct(nil, nil, nil, nil, nil, 0, 0, 0, false, 0, 0, 0, 0)
		}},
		{name: "encodeTensorArgMax", fn: func() error {
			return runtimeBackend.encodeTensorArgMax(nil, nil, nil, 0, 0, false)
		}},
		{name: "encodeTensorBatchNorm", fn: func() error {
			return runtimeBackend.encodeTensorBatchNorm(nil, nil, nil, nil, nil, nil, nil, 0, 0, 0, 0)
		}},
		{name: "encodeTensorBatchNormFloat16", fn: func() error {
			return runtimeBackend.encodeTensorBatchNormFloat16(nil, nil, nil, nil, nil, nil, nil, 0, 0, 0, 0)
		}},
		{name: "encodeTensorPool2D", fn: func() error {
			return runtimeBackend.encodeTensorPool2D(nil, nil, nil, Pool2DSpec{})
		}},
		{name: "encodeTensorConv2D", fn: func() error {
			return runtimeBackend.encodeTensorConv2D(nil, nil, nil, nil, nil, Conv2DSpec{})
		}},
		{name: "encodeTensorConvTranspose2D", fn: func() error {
			return runtimeBackend.encodeTensorConvTranspose2D(nil, nil, nil, nil, nil, ConvTranspose2DSpec{})
		}},
		{name: "encodeTensorTranspose", fn: func() error {
			return runtimeBackend.encodeTensorTranspose(nil, nil, nil, TransposeSpec{})
		}},
		{name: "encodeTensorConcat", fn: func() error {
			return runtimeBackend.encodeTensorConcat(nil, nil, nil, ConcatSpec{})
		}},
		{name: "encodeTensorMatMulLeftTranspose", fn: func() error {
			return runtimeBackend.encodeTensorMatMulLeftTranspose(nil, nil, nil, nil, 0, 0, 0, 0)
		}},
		{name: "encodeTensorBatchedMatMul", fn: func() error {
			return runtimeBackend.encodeTensorBatchedMatMul(nil, nil, nil, nil, BatchedMatMulSpec{})
		}},
		{name: "encodeAddRowVector", fn: func() error { return runtimeBackend.encodeAddRowVector(nil, nil, nil, 0, 0) }},
		{name: "encodeAddScaled", fn: func() error { return runtimeBackend.encodeAddScaled(nil, nil, nil, nil, 1, 0) }},
		{name: "encodeReLU", fn: func() error { return runtimeBackend.encodeReLU(nil, nil, nil, 0) }},
		{name: "encodeReLUBackward", fn: func() error { return runtimeBackend.encodeReLUBackward(nil, nil, nil, nil, 0) }},
		{name: "encodeSoftmaxRows", fn: func() error { return runtimeBackend.encodeSoftmaxRows(nil, nil, nil, 0, 0) }},
		{name: "encodeSoftmaxRowsBackward", fn: func() error {
			return runtimeBackend.encodeSoftmaxRowsBackward(nil, nil, nil, nil, 0, 0)
		}},
		{name: "encodeColumnSums", fn: func() error { return runtimeBackend.encodeColumnSums(nil, nil, nil, 0, 0, false) }},
		{name: "encodeCategoricalCrossEntropy", fn: func() error {
			return runtimeBackend.encodeCategoricalCrossEntropy(nil, nil, nil, nil, 0, 0, 0)
		}},
		{name: "encodeCategoricalCrossEntropyGradient", fn: func() error {
			return runtimeBackend.encodeCategoricalCrossEntropyGradient(nil, nil, nil, nil, 0, 0, 0)
		}},
		{name: "encodeMatMul", fn: func() error {
			return runtimeBackend.encodeMatMul(nil, nil, nil, nil, matMulDimensions{}, OperationMatMul)
		}},
		{name: "encodeTensorBatchedMatMulBiasAct", fn: func() error {
			return runtimeBackend.encodeTensorBatchedMatMulBiasAct(nil, nil, nil, nil, nil, BatchedMatMulSpec{})
		}},
		{name: "encodeTensorChannelScaleResidualAdd", fn: func() error {
			return runtimeBackend.encodeTensorChannelScaleResidualAdd(nil, nil, nil, nil, nil, 1, 1, 0, false)
		}},
		{name: "encodeTensorChannelScaleAddLayerNorm", fn: func() error {
			return runtimeBackend.encodeTensorChannelScaleAddLayerNorm(nil, nil, nil, nil, nil, nil, nil, nil, 1, 1, 1e-5, 0, 0, 0, false)
		}},
		{name: "encodeTensorSplitQKVTranspose4D", fn: func() error {
			return runtimeBackend.encodeTensorSplitQKVTranspose4D(nil, nil, nil, nil, nil, nil, 1, 1, 1, 1, 0, false)
		}},
		{name: "encodeTensorGridSample2DWeightedReduce", fn: func() error {
			return runtimeBackend.encodeTensorGridSample2DWeightedReduce(nil, nil, nil, nil, nil, GridSample2DWeightedReduceSpec{})
		}},
		{name: "encodeTensorInverseSigmoidAddSigmoid", fn: func() error {
			return runtimeBackend.encodeTensorInverseSigmoidAddSigmoid(nil, nil, nil, nil, 1, 1e-4, false)
		}},
		{name: "commit", fn: func() error { return runtimeBackend.commit(nil) }},
		{name: "wait", fn: func() error { return runtimeBackend.wait(nil) }},
	}

	var call stubCall
	for _, call = range calls {
		t.Run(call.name, func(t *testing.T) {
			if callErr := call.fn(); !errors.Is(callErr, ErrUnavailable) {
				t.Fatalf("%s error = %v, want ErrUnavailable", call.name, callErr)
			}
		})
	}

	if complete, err = runtimeBackend.completed(nil); complete || !errors.Is(err, ErrUnavailable) {
		t.Fatalf("completed = (%t, %v), want (false, ErrUnavailable)", complete, err)
	}
	if err = runtimeBackend.releaseScope(nil); err != nil {
		t.Fatalf("releaseScope returned error: %v", err)
	}
	snapshot = runtimeBackend.resourceSnapshot()
	if snapshot != (ResourceSnapshot{}) {
		t.Fatalf("resourceSnapshot = %+v, want zero", snapshot)
	}
	if err = runtimeBackend.resetResourcePeaks(); err != nil {
		t.Fatalf("resetResourcePeaks returned error: %v", err)
	}
}

func Test_SharedRuntimeUnavailableOnCPU(t *testing.T) {
	var (
		runtimeValue *Runtime
		execution    *Execution
		available    bool
		err          error
	)

	runtimeValue, available, err = ExperimentalRuntime()
	if err != nil {
		t.Fatalf("ExperimentalRuntime returned error: %v", err)
	}
	if available || runtimeValue != nil {
		t.Fatalf("ExperimentalRuntime = (%v, %t), want (nil, false)", runtimeValue, available)
	}

	runtimeValue, available, err = SharedRuntime()
	if err != nil {
		t.Fatalf("SharedRuntime returned error: %v", err)
	}
	if available || runtimeValue != nil {
		t.Fatalf("SharedRuntime = (%v, %t), want (nil, false)", runtimeValue, available)
	}

	execution, available, err = NewSharedExecution()
	if err != nil {
		t.Fatalf("NewSharedExecution returned error: %v", err)
	}
	if available || execution != nil {
		t.Fatalf("NewSharedExecution = (%v, %t), want (nil, false)", execution, available)
	}
}
