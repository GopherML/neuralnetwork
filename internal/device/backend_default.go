//go:build !darwin || !cgo || !metal || purego

package device

type unavailableBackend struct{}

func newPlatformBackend() (runtimeBackend backend) {
	runtimeBackend = unavailableBackend{}
	return runtimeBackend
}

func (unavailableBackend) available() (available bool, err error) {
	return false, nil
}

func (unavailableBackend) maxBufferLength() (bytes uint64) {
	return 0
}

func (unavailableBackend) deviceName() string {
	return ""
}

func (unavailableBackend) hasUnifiedMemory() bool {
	return false
}

func (unavailableBackend) maxThreadgroupMemoryLength() uint32 {
	return 0
}

func (unavailableBackend) newBuffer(uint64) (handle any, err error) {
	return nil, ErrUnavailable
}

func (unavailableBackend) upload(any, []float32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) download(any, []float32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) uploadBytes(any, []byte) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) downloadBytes(any, []byte) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) uploadUint16(any, []uint16) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) downloadUint16(any, []uint16) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) releaseBuffer(any) {}

func (unavailableBackend) newScope() (handle any, err error) {
	return nil, ErrUnavailable
}

func (unavailableBackend) encodeCopy(any, any, any, uint64) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeGatherRows(any, any, any, uint64, []int64) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeFill(any, any, float32, uint64) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeFillFloat16(any, any, float32, uint64) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeElementwise(any, any, any, any, uint32, ElementwiseOperation) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeElementwiseFloat16(any, any, any, any, uint32, ElementwiseOperation) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorSwiGLUSplit(any, any, any, uint32, uint32, bool) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorCast(any, any, any, uint32, uint32, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorClip(any, any, any, float32, float32, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorClipFloat16(any, any, any, float32, float32, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorLeakyReLU(any, any, any, float32, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorLeakyReLUFloat16(any, any, any, float32, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorQuantizeDequantize(any, any, any, float32, float32, float32, float32, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorQuantizeDequantizeFloat16(any, any, any, float32, float32, float32, float32, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorDynamicQuantize(any, any, any, any, uint32, bool) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorScale(any, any, any, float32, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorScaleFloat16(any, any, any, float32, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorResizeNearest2D(any, any, any, uint32, uint32, uint32, uint32, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorResizeNearest2DFloat16(any, any, any, uint32, uint32, uint32, uint32, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorResizeBilinear2D(any, any, any, Resize2DSpec) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorResizeBicubic2D(any, any, any, Resize2DSpec) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorBroadcast(any, any, any, any, BroadcastOperation, BroadcastSpec) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorLogicalNot(any, any, any, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorReduceSum(any, any, any, uint32, uint32, uint32, bool) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorReduceSumInt32(any, any, any, uint32, uint32, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorReduceMinMax(any, any, any, uint32, uint32, uint32, bool, bool) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorGridSample2D(any, any, any, any, GridSample2DSpec) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorTopK(any, any, any, any, TopKSpec) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorGatherElements(any, any, any, any, GatherElementsSpec) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorTile(any, any, any, TileSpec) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorSliceAxis(any, any, any, SliceAxisSpec) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorPad(any, any, any, PadSpec) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorWhere(any, any, any, any, any, WhereSpec) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorSoftmax(any, any, any, uint32, uint32, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorSoftmaxFloat16(any, any, any, uint32, uint32, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorLayerNorm(any, any, any, any, any, uint32, uint32, float32, uint32, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorLayerNormFloat16(any, any, any, any, any, uint32, uint32, float32, uint32, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorLayerNormChannelFirst(any, any, any, any, any, uint32, uint32, uint32, float32, uint32, uint32, bool) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorAddRMSNorm(any, any, any, any, any, any, uint32, uint32, float32, uint32, bool) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorAddLayerNorm(any, any, any, any, any, any, any, uint32, uint32, float32, uint32, uint32, bool) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorChannelScaleResidualAdd(any, any, any, any, any, uint32, uint32, uint32, bool) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorChannelScaleAddLayerNorm(any, any, any, any, any, any, any, any, uint32, uint32, float32, uint32, uint32, uint32, bool) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorSplitQKVTranspose4D(any, any, any, any, any, any, uint32, uint32, uint32, uint32, uint32, bool) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorGridSample2DWeightedReduce(any, any, any, any, any, GridSample2DWeightedReduceSpec) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorInverseSigmoidAddSigmoid(any, any, any, any, uint32, float32, bool) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorBatchedMatMulBiasAct(any, any, any, any, any, BatchedMatMulSpec) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeMatMulBiasAct(any, any, any, any, any, uint32, uint32, uint32, bool, uint32, uint32, uint32, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorArgMax(any, any, any, uint32, uint32, bool) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorBatchNorm(any, any, any, any, any, any, any, uint32, uint32, uint32, float32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorBatchNormFloat16(any, any, any, any, any, any, any, uint32, uint32, uint32, float32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorPool2D(any, any, any, Pool2DSpec) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorConv2D(any, any, any, any, any, Conv2DSpec) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorConvTranspose2D(any, any, any, any, any, ConvTranspose2DSpec) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorTranspose(any, any, any, TransposeSpec) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorConcat(any, []any, any, ConcatSpec) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorMatMulLeftTranspose(any, any, any, any, uint32, uint32, uint32, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorBatchedMatMul(any, any, any, any, BatchedMatMulSpec) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeTensorSDPA(any, any, any, any, any, any, SDPASpec) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeAddRowVector(any, any, any, uint32, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeAddRowVectorFloat16(any, any, any, uint32, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeAddScaled(any, any, any, any, float32, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeReLU(any, any, any, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeReLUBackward(any, any, any, any, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeSoftmaxRows(any, any, any, uint32, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeSoftmaxRowsBackward(any, any, any, any, uint32, uint32) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeColumnSums(any, any, any, uint32, uint32, bool) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeCategoricalCrossEntropy(
	any,
	any,
	any,
	any,
	uint32,
	uint32,
	float32,
) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeCategoricalCrossEntropyGradient(
	any,
	any,
	any,
	any,
	uint32,
	uint32,
	float32,
) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) encodeMatMul(
	any,
	any,
	any,
	any,
	matMulDimensions,
	Operation,
) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) commit(any) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) completed(any) (complete bool, err error) {
	return false, ErrUnavailable
}

func (unavailableBackend) wait(any) (err error) {
	return ErrUnavailable
}

func (unavailableBackend) releaseScope(any) (err error) {
	return nil
}

func (unavailableBackend) resourceSnapshot() (snapshot ResourceSnapshot) {
	return snapshot
}

func (unavailableBackend) resetResourcePeaks() (err error) {
	return nil
}
