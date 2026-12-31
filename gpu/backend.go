package gpu

import "github.com/GopherML/neuralnetwork/internal/device"

type backend interface {
	info() DeviceInfo
	newBuffer(count, bytes uint64, dtype DType) (buffer allocation, err error)
	newScope() (scope commandBuffer, err error)
}

type allocation interface {
	Upload(values []float32) (err error)
	Download(destination []float32) (err error)
	UploadUint16(values []uint16) (err error)
	DownloadUint16(destination []uint16) (err error)
	UploadBytes(values []byte) (err error)
	DownloadBytes(destination []byte) (err error)
	Release()
}

type commandBuffer interface {
	encodeFill(destination allocation, value float32, dtype DType) (err error)
	encodeCopy(source, destination allocation) (err error)
	encodeGatherRows(source, destination allocation, columns uint64, rows []int64, sourceDType, destinationDType DType) (err error)
	encodeMatMul(left, right, destination allocation, m, n, k uint32, rightTransposed bool, actDType, rightDType, dstDType DType) (err error)
	encodeMatMulBiasAct(left, right, bias, destination allocation, m, n, k uint32, rightTransposed bool, actDType, rightDType, dstDType DType, activation MatMulActivation) (err error)
	encodeElementwise(left, right, destination allocation, operation device.ElementwiseOperation, dtype DType) (err error)
	encodeSwiGLUSplit(packedGateUp, destination allocation, rows, hiddenDim uint32, dtype DType) (err error)
	encodeCast(input, destination allocation, count uint32, srcDType, dstDType DType) (err error)
	encodeClip(input, destination allocation, minVal, maxVal float32, dtype DType) (err error)
	encodeLeakyReLU(input, destination allocation, alpha float32, dtype DType) (err error)
	encodeQuantizeDequantize(input, destination allocation, scale, zeroPoint, qMin, qMax float32, dtype DType) (err error)
	encodeDynamicQuantize(input, shiftedDst, scaleOut allocation, dstDType DType) (err error)
	encodeScale(input, destination allocation, scale float32, dtype DType) (err error)
	encodeAddRowVector(values, rowVector allocation, rows, cols uint32, dtype DType) (err error)
	encodeResizeNearest2D(input, destination allocation, outer, inH, inW, outH, outW uint32, dtype DType) (err error)
	encodeResizeBilinear2D(input, destination allocation, spec device.Resize2DSpec) (err error)
	encodeResizeBicubic2D(input, destination allocation, spec device.Resize2DSpec) (err error)
	encodeBroadcast(left, right, destination allocation, operation device.BroadcastOperation, spec device.BroadcastSpec) (err error)
	encodeLogicalNot(input, destination allocation, count uint32) (err error)
	encodeReduceSum(input, destination allocation, outer, axisSize, inner uint32, dtype DType) (err error)
	encodeReduceMinMax(input, destination allocation, outer, axisSize, inner uint32, isMin bool, dtype DType) (err error)
	encodeGridSample2D(input, grid, destination allocation, spec device.GridSample2DSpec) (err error)
	encodeTopK(input, valuesDst, indicesDst allocation, spec device.TopKSpec) (err error)
	encodeGatherElements(data, indices, destination allocation, spec device.GatherElementsSpec) (err error)
	encodeTile(input, destination allocation, spec device.TileSpec) (err error)
	encodeSliceAxis(input, destination allocation, spec device.SliceAxisSpec) (err error)
	encodePad(input, destination allocation, spec device.PadSpec) (err error)
	encodeWhere(condition, x, y, destination allocation, spec device.WhereSpec) (err error)
	encodeSoftmax(input, destination allocation, outer, axisSize, inner uint32, dtype DType) (err error)
	encodeLayerNorm(input, weight, bias, destination allocation, rows, width uint32, epsilon float32, ioDType, weightDType, biasDType DType) (err error)
	encodeLayerNormChannelFirst(input, weight, bias, destination allocation, batch, channels, spatial uint32, epsilon float32, ioDType, weightDType, biasDType DType) (err error)
	encodeAddRMSNorm(residualOut, normOut, residual, x, weight allocation, rows, width uint32, epsilon float32, ioDType, weightDType DType) (err error)
	encodeAddLayerNorm(residualOut, normOut, residual, x, weight, bias allocation, rows, width uint32, epsilon float32, ioDType, weightDType, biasDType DType) (err error)
	encodeChannelScaleResidualAdd(residual, x, scale, destination allocation, rows, width uint32, ioDType, scaleDType DType) (err error)
	encodeChannelScaleAddLayerNorm(residualOut, normOut, residual, x, scale, weight, bias allocation, rows, width uint32, epsilon float32, ioDType, scaleDType, weightDType, biasDType DType) (err error)
	encodeSplitQKVTranspose4D(qkv, bias, qDst, kDst, vDst allocation, batch, seqLen, heads, headDim uint32, ioDType, biasDType DType) (err error)
	encodeGridSample2DWeightedReduce(input, grid, weights, destination allocation, spec device.GridSample2DWeightedReduceSpec) (err error)
	encodeInverseSigmoidAddSigmoid(ref, delta, destination allocation, count uint32, eps float32, ioDType DType) (err error)
	encodeBatchedMatMulBiasAct(left, right, bias, destination allocation, spec device.BatchedMatMulSpec) (err error)
	encodeArgMax(input, destination allocation, rows, cols uint32, inputDType DType) (err error)
	encodeBatchNorm(input, scale, bias, mean, variance, destination allocation, batch, channels, spatial uint32, epsilon float32, dtype DType) (err error)
	encodePool2D(input, destination allocation, spec device.Pool2DSpec) (err error)
	encodeConv2D(input, weights, bias, destination allocation, spec device.Conv2DSpec) (err error)
	encodeConvTranspose2D(input, weights, bias, destination allocation, spec device.ConvTranspose2DSpec) (err error)
	encodeTranspose(input, destination allocation, spec device.TransposeSpec) (err error)
	encodeConcat(inputs []allocation, destination allocation, spec device.ConcatSpec) (err error)
	encodeMatMulLeftTranspose(left, right, destination allocation, m, n, k uint32, rightDType DType) (err error)
	encodeBatchedMatMul(left, right, destination allocation, spec device.BatchedMatMulSpec) (err error)
	encodeSDPA(queries, keys, values, mask, destination allocation, spec device.SDPASpec) (err error)
	encodeKVAppend(keys, values, target allocation, plane, prefix uint32, cacheDType DType) (err error)
	encodeQKVRoPEAppendKV(packedQKV, cosine, sine, qDestination, kvCache allocation, spec device.QKVRoPEAppendKVSpec) (err error)
	encodeAttentionMath(operation device.AttentionMathOperation, first, second, target, extra allocation, params [6]uint32, threads uint32) (err error)
	Commit() (err error)
	Wait() (err error)
	Release() (err error)
}

type metalBackend struct {
	runtime *device.Runtime
}

var (
	_ backend       = metalBackend{}
	_ commandBuffer = metalCommandBuffer{}
)

func (m metalBackend) info() DeviceInfo {
	if m.runtime == nil {
		return DeviceInfo{Backend: "metal", DriverInfo: "Metal"}
	}
	return DeviceInfo{
		Backend:           "metal",
		DeviceName:        m.runtime.DeviceName(),
		DriverInfo:        "Metal",
		MaxBufferLength:   m.runtime.MaxBufferLength(),
		SharedMemoryBytes: m.runtime.MaxThreadgroupMemoryLength(),
		UMA:               m.runtime.HasUnifiedMemory(),
	}
}

func (m metalBackend) newBuffer(count, bytes uint64, dtype DType) (buffer allocation, err error) {
	var native *device.Buffer
	if dtype == Float32 {
		if native, err = m.runtime.NewBuffer(count); err != nil {
			return nil, err
		}
		return native, nil
	}
	if native, err = m.runtime.NewByteBuffer(bytes); err != nil {
		return nil, err
	}
	return native, nil
}

func (m metalBackend) newScope() (scope commandBuffer, err error) {
	var native *device.Scope
	if native, err = m.runtime.NewScope(); err != nil {
		return nil, err
	}
	return metalCommandBuffer{Scope: native}, nil
}

type metalCommandBuffer struct {
	*device.Scope
}

func (m metalCommandBuffer) encodeFill(destination allocation, value float32, dtype DType) (err error) {
	if dtype == Float16 {
		return m.EncodeFillFloat16(destination.(*device.Buffer), value)
	}
	return m.EncodeFill(destination.(*device.Buffer), value)
}

func (m metalCommandBuffer) encodeCopy(source, destination allocation) (err error) {
	return m.EncodeCopy(source.(*device.Buffer), destination.(*device.Buffer))
}

func (m metalCommandBuffer) encodeGatherRows(source, destination allocation, columns uint64, rows []int64, sourceDType, destinationDType DType) (err error) {
	if sourceDType == destinationDType {
		return m.EncodeGatherRows(source.(*device.Buffer), destination.(*device.Buffer), columns/sourceDType.BlockSize(), sourceDType.BlockBytes(), rows)
	}
	var nativeDType uint32
	switch sourceDType {
	case Float16:
		nativeDType = 1
	case BFloat16:
		nativeDType = 2
	case Q8_0:
		nativeDType = 3
	case Q4_0:
		nativeDType = 4
	case Q4_1:
		nativeDType = 5
	case Q4_K:
		nativeDType = 6
	case Q6_K:
		nativeDType = 7
	}
	return m.EncodeGatherRowsMixed(source.(*device.Buffer), destination.(*device.Buffer), columns, rows, nativeDType)
}

func (m metalCommandBuffer) encodeElementwise(left, right, destination allocation, operation device.ElementwiseOperation, dtype DType) (err error) {
	var second *device.Buffer
	if right != nil {
		second = right.(*device.Buffer)
	}
	if dtype == Float16 {
		return m.EncodeElementwiseFloat16(left.(*device.Buffer), second, destination.(*device.Buffer), operation)
	}
	return m.EncodeElementwise(left.(*device.Buffer), second, destination.(*device.Buffer), operation)
}

func (m metalCommandBuffer) encodeSwiGLUSplit(packedGateUp, destination allocation, rows, hiddenDim uint32, dtype DType) (err error) {
	return m.EncodeTensorSwiGLUSplit(packedGateUp.(*device.Buffer), destination.(*device.Buffer), rows, hiddenDim, dtype == Float16)
}

func (m metalCommandBuffer) encodeCast(input, destination allocation, count uint32, srcDType, dstDType DType) (err error) {
	return m.EncodeTensorCast(
		input.(*device.Buffer),
		destination.(*device.Buffer),
		count,
		castDTypeTag(srcDType),
		castDTypeTag(dstDType),
	)
}

func castDTypeTag(dtype DType) (tag uint32) {
	switch dtype {
	case Float16:
		return 1
	case BFloat16:
		return 2
	case Int32:
		return 3
	default:
		return 0
	}
}

func (m metalCommandBuffer) encodeClip(input, destination allocation, minVal, maxVal float32, dtype DType) (err error) {
	if dtype == Float16 {
		return m.EncodeTensorClipFloat16(input.(*device.Buffer), destination.(*device.Buffer), minVal, maxVal)
	}
	return m.EncodeTensorClip(input.(*device.Buffer), destination.(*device.Buffer), minVal, maxVal)
}

func (m metalCommandBuffer) encodeLeakyReLU(input, destination allocation, alpha float32, dtype DType) (err error) {
	if dtype == Float16 {
		return m.EncodeTensorLeakyReLUFloat16(input.(*device.Buffer), destination.(*device.Buffer), alpha)
	}
	return m.EncodeTensorLeakyReLU(input.(*device.Buffer), destination.(*device.Buffer), alpha)
}

func (m metalCommandBuffer) encodeQuantizeDequantize(input, destination allocation, scale, zeroPoint, qMin, qMax float32, dtype DType) (err error) {
	if dtype == Float16 {
		return m.EncodeTensorQuantizeDequantizeFloat16(input.(*device.Buffer), destination.(*device.Buffer), scale, zeroPoint, qMin, qMax)
	}
	return m.EncodeTensorQuantizeDequantize(input.(*device.Buffer), destination.(*device.Buffer), scale, zeroPoint, qMin, qMax)
}

func (m metalCommandBuffer) encodeDynamicQuantize(input, shiftedDst, scaleOut allocation, dstDType DType) (err error) {
	return m.EncodeTensorDynamicQuantize(input.(*device.Buffer), shiftedDst.(*device.Buffer), scaleOut.(*device.Buffer), dstDType == Float16)
}

func (m metalCommandBuffer) encodeScale(input, destination allocation, scale float32, dtype DType) (err error) {
	if dtype == Float16 {
		return m.EncodeTensorScaleFloat16(input.(*device.Buffer), destination.(*device.Buffer), scale)
	}
	return m.EncodeTensorScale(input.(*device.Buffer), destination.(*device.Buffer), scale)
}

func (m metalCommandBuffer) encodeAddRowVector(values, rowVector allocation, rows, cols uint32, dtype DType) (err error) {
	if dtype == Float16 {
		return m.EncodeAddRowVectorFloat16(values.(*device.Buffer), rowVector.(*device.Buffer), rows, cols)
	}
	return m.EncodeAddRowVector(values.(*device.Buffer), rowVector.(*device.Buffer), rows, cols)
}

func (m metalCommandBuffer) encodeResizeNearest2D(input, destination allocation, outer, inH, inW, outH, outW uint32, dtype DType) (err error) {
	if dtype == Float16 {
		return m.EncodeTensorResizeNearest2DFloat16(input.(*device.Buffer), destination.(*device.Buffer), outer, inH, inW, outH, outW)
	}
	return m.EncodeTensorResizeNearest2D(input.(*device.Buffer), destination.(*device.Buffer), outer, inH, inW, outH, outW)
}

func (m metalCommandBuffer) encodeResizeBilinear2D(input, destination allocation, spec device.Resize2DSpec) (err error) {
	return m.EncodeTensorResizeBilinear2D(input.(*device.Buffer), destination.(*device.Buffer), spec)
}

func (m metalCommandBuffer) encodeResizeBicubic2D(input, destination allocation, spec device.Resize2DSpec) (err error) {
	return m.EncodeTensorResizeBicubic2D(input.(*device.Buffer), destination.(*device.Buffer), spec)
}

func (m metalCommandBuffer) encodeBroadcast(left, right, destination allocation, operation device.BroadcastOperation, spec device.BroadcastSpec) (err error) {
	return m.EncodeTensorBroadcast(left.(*device.Buffer), right.(*device.Buffer), destination.(*device.Buffer), operation, spec)
}

func (m metalCommandBuffer) encodeLogicalNot(input, destination allocation, count uint32) (err error) {
	return m.EncodeTensorLogicalNot(input.(*device.Buffer), destination.(*device.Buffer), count)
}

func (m metalCommandBuffer) encodeReduceSum(input, destination allocation, outer, axisSize, inner uint32, dtype DType) (err error) {
	if dtype == Int32 {
		return m.EncodeTensorReduceSumInt32(input.(*device.Buffer), destination.(*device.Buffer), outer, axisSize, inner)
	}
	return m.EncodeTensorReduceSum(input.(*device.Buffer), destination.(*device.Buffer), outer, axisSize, inner, dtype == Float16)
}

func (m metalCommandBuffer) encodeReduceMinMax(input, destination allocation, outer, axisSize, inner uint32, isMin bool, dtype DType) (err error) {
	return m.EncodeTensorReduceMinMax(input.(*device.Buffer), destination.(*device.Buffer), outer, axisSize, inner, isMin, dtype == Float16)
}

func (m metalCommandBuffer) encodeGridSample2D(input, grid, destination allocation, spec device.GridSample2DSpec) (err error) {
	return m.EncodeTensorGridSample2D(input.(*device.Buffer), grid.(*device.Buffer), destination.(*device.Buffer), spec)
}

func (m metalCommandBuffer) encodeTopK(input, valuesDst, indicesDst allocation, spec device.TopKSpec) (err error) {
	return m.EncodeTensorTopK(input.(*device.Buffer), valuesDst.(*device.Buffer), indicesDst.(*device.Buffer), spec)
}

func (m metalCommandBuffer) encodeGatherElements(data, indices, destination allocation, spec device.GatherElementsSpec) (err error) {
	return m.EncodeTensorGatherElements(data.(*device.Buffer), indices.(*device.Buffer), destination.(*device.Buffer), spec)
}

func (m metalCommandBuffer) encodeTile(input, destination allocation, spec device.TileSpec) (err error) {
	return m.EncodeTensorTile(input.(*device.Buffer), destination.(*device.Buffer), spec)
}

func (m metalCommandBuffer) encodeSliceAxis(input, destination allocation, spec device.SliceAxisSpec) (err error) {
	return m.EncodeTensorSliceAxis(input.(*device.Buffer), destination.(*device.Buffer), spec)
}

func (m metalCommandBuffer) encodePad(input, destination allocation, spec device.PadSpec) (err error) {
	return m.EncodeTensorPad(input.(*device.Buffer), destination.(*device.Buffer), spec)
}

func (m metalCommandBuffer) encodeWhere(condition, x, y, destination allocation, spec device.WhereSpec) (err error) {
	return m.EncodeTensorWhere(condition.(*device.Buffer), x.(*device.Buffer), y.(*device.Buffer), destination.(*device.Buffer), spec)
}

func (m metalCommandBuffer) encodeSoftmax(input, destination allocation, outer, axisSize, inner uint32, dtype DType) (err error) {
	if dtype == Float16 {
		return m.EncodeTensorSoftmaxFloat16(input.(*device.Buffer), destination.(*device.Buffer), outer, axisSize, inner)
	}
	return m.EncodeTensorSoftmax(input.(*device.Buffer), destination.(*device.Buffer), outer, axisSize, inner)
}

func (m metalCommandBuffer) encodeLayerNorm(input, weight, bias, destination allocation, rows, width uint32, epsilon float32, ioDType, weightDType, biasDType DType) (err error) {
	var biasBuffer *device.Buffer
	if bias != nil {
		biasBuffer = bias.(*device.Buffer)
	}
	if ioDType == Float16 {
		return m.EncodeTensorLayerNormFloat16(
			input.(*device.Buffer),
			weight.(*device.Buffer),
			biasBuffer,
			destination.(*device.Buffer),
			rows,
			width,
			epsilon,
			layerNormDTypeTag(weightDType),
			layerNormDTypeTag(biasDType),
		)
	}
	return m.EncodeTensorLayerNorm(
		input.(*device.Buffer),
		weight.(*device.Buffer),
		biasBuffer,
		destination.(*device.Buffer),
		rows,
		width,
		epsilon,
		layerNormDTypeTag(weightDType),
		layerNormDTypeTag(biasDType),
	)
}

func (m metalCommandBuffer) encodeLayerNormChannelFirst(input, weight, bias, destination allocation, batch, channels, spatial uint32, epsilon float32, ioDType, weightDType, biasDType DType) (err error) {
	var biasBuffer *device.Buffer
	if bias != nil {
		biasBuffer = bias.(*device.Buffer)
	}
	return m.EncodeTensorLayerNormChannelFirst(
		input.(*device.Buffer),
		weight.(*device.Buffer),
		biasBuffer,
		destination.(*device.Buffer),
		batch,
		channels,
		spatial,
		epsilon,
		layerNormDTypeTag(weightDType),
		layerNormDTypeTag(biasDType),
		ioDType == Float16,
	)
}

func (m metalCommandBuffer) encodeAddRMSNorm(residualOut, normOut, residual, x, weight allocation, rows, width uint32, epsilon float32, ioDType, weightDType DType) (err error) {
	return m.EncodeTensorAddRMSNorm(
		residualOut.(*device.Buffer),
		normOut.(*device.Buffer),
		residual.(*device.Buffer),
		x.(*device.Buffer),
		weight.(*device.Buffer),
		rows,
		width,
		epsilon,
		layerNormDTypeTag(weightDType),
		ioDType == Float16,
	)
}

func (m metalCommandBuffer) encodeAddLayerNorm(residualOut, normOut, residual, x, weight, bias allocation, rows, width uint32, epsilon float32, ioDType, weightDType, biasDType DType) (err error) {
	var (
		resOutBuf *device.Buffer
		biasBuf   *device.Buffer
	)
	if residualOut != nil {
		resOutBuf = residualOut.(*device.Buffer)
	}
	if bias != nil {
		biasBuf = bias.(*device.Buffer)
	}
	return m.EncodeTensorAddLayerNorm(
		resOutBuf,
		normOut.(*device.Buffer),
		residual.(*device.Buffer),
		x.(*device.Buffer),
		weight.(*device.Buffer),
		biasBuf,
		rows,
		width,
		epsilon,
		layerNormDTypeTag(weightDType),
		layerNormDTypeTag(biasDType),
		ioDType == Float16,
	)
}

func (m metalCommandBuffer) encodeMatMulBiasAct(left, right, bias, destination allocation, rows, cols, inner uint32, rightTransposed bool, actDType, rightDType, dstDType DType, activation MatMulActivation) (err error) {
	if bias == nil && activation == MatMulActivationNone {
		return m.encodeMatMul(left, right, destination, rows, cols, inner, rightTransposed, actDType, rightDType, dstDType)
	}
	var biasBuf *device.Buffer
	if bias != nil {
		biasBuf = bias.(*device.Buffer)
	}
	return m.EncodeTensorMatMulBiasAct(
		left.(*device.Buffer),
		right.(*device.Buffer),
		biasBuf,
		destination.(*device.Buffer),
		rows, cols, inner,
		rightTransposed,
		layerNormDTypeTag(actDType),
		layerNormDTypeTag(rightDType),
		layerNormDTypeTag(dstDType),
		uint32(activation),
	)
}

func (m metalCommandBuffer) encodeChannelScaleResidualAdd(residual, x, scale, destination allocation, rows, width uint32, ioDType, scaleDType DType) (err error) {
	return m.EncodeTensorChannelScaleResidualAdd(
		residual.(*device.Buffer),
		x.(*device.Buffer),
		scale.(*device.Buffer),
		destination.(*device.Buffer),
		rows,
		width,
		layerNormDTypeTag(scaleDType),
		ioDType == Float16,
	)
}

func (m metalCommandBuffer) encodeChannelScaleAddLayerNorm(residualOut, normOut, residual, x, scale, weight, bias allocation, rows, width uint32, epsilon float32, ioDType, scaleDType, weightDType, biasDType DType) (err error) {
	var (
		resOutBuf *device.Buffer
		biasBuf   *device.Buffer
	)
	if residualOut != nil {
		resOutBuf = residualOut.(*device.Buffer)
	}
	if bias != nil {
		biasBuf = bias.(*device.Buffer)
	}
	return m.EncodeTensorChannelScaleAddLayerNorm(
		resOutBuf,
		normOut.(*device.Buffer),
		residual.(*device.Buffer),
		x.(*device.Buffer),
		scale.(*device.Buffer),
		weight.(*device.Buffer),
		biasBuf,
		rows,
		width,
		epsilon,
		layerNormDTypeTag(scaleDType),
		layerNormDTypeTag(weightDType),
		layerNormDTypeTag(biasDType),
		ioDType == Float16,
	)
}

func (m metalCommandBuffer) encodeSplitQKVTranspose4D(qkv, bias, qDst, kDst, vDst allocation, batch, seqLen, heads, headDim uint32, ioDType, biasDType DType) (err error) {
	var biasBuf *device.Buffer
	if bias != nil {
		biasBuf = bias.(*device.Buffer)
	}
	return m.EncodeTensorSplitQKVTranspose4D(
		qkv.(*device.Buffer),
		biasBuf,
		qDst.(*device.Buffer),
		kDst.(*device.Buffer),
		vDst.(*device.Buffer),
		batch,
		seqLen,
		heads,
		headDim,
		layerNormDTypeTag(biasDType),
		ioDType == Float16,
	)
}

func (m metalCommandBuffer) encodeGridSample2DWeightedReduce(input, grid, weights, destination allocation, spec device.GridSample2DWeightedReduceSpec) (err error) {
	return m.EncodeTensorGridSample2DWeightedReduce(
		input.(*device.Buffer),
		grid.(*device.Buffer),
		weights.(*device.Buffer),
		destination.(*device.Buffer),
		spec,
	)
}

func (m metalCommandBuffer) encodeInverseSigmoidAddSigmoid(ref, delta, destination allocation, count uint32, eps float32, ioDType DType) (err error) {
	return m.EncodeTensorInverseSigmoidAddSigmoid(
		ref.(*device.Buffer),
		delta.(*device.Buffer),
		destination.(*device.Buffer),
		count,
		eps,
		ioDType == Float16,
	)
}

func (m metalCommandBuffer) encodeBatchedMatMulBiasAct(left, right, bias, destination allocation, spec device.BatchedMatMulSpec) (err error) {
	if !spec.HasBias && spec.Activation == 0 {
		return m.encodeBatchedMatMul(left, right, destination, spec)
	}
	var biasBuf *device.Buffer
	if bias != nil {
		biasBuf = bias.(*device.Buffer)
	}
	return m.EncodeTensorBatchedMatMulBiasAct(
		left.(*device.Buffer),
		right.(*device.Buffer),
		biasBuf,
		destination.(*device.Buffer),
		spec,
	)
}

func (m metalCommandBuffer) encodeArgMax(input, destination allocation, rows, cols uint32, inputDType DType) (err error) {
	return m.EncodeTensorArgMax(
		input.(*device.Buffer),
		destination.(*device.Buffer),
		rows,
		cols,
		inputDType == Float16,
	)
}

func layerNormDTypeTag(dtype DType) (tag uint32) {
	switch dtype {
	case Float16:
		return 1
	case BFloat16:
		return 2
	default:
		return 0
	}
}

func (m metalCommandBuffer) encodeBatchNorm(input, scale, bias, mean, variance, destination allocation, batch, channels, spatial uint32, epsilon float32, dtype DType) (err error) {
	if dtype == Float16 {
		return m.EncodeTensorBatchNormFloat16(
			input.(*device.Buffer),
			scale.(*device.Buffer),
			bias.(*device.Buffer),
			mean.(*device.Buffer),
			variance.(*device.Buffer),
			destination.(*device.Buffer),
			batch,
			channels,
			spatial,
			epsilon,
		)
	}
	return m.EncodeTensorBatchNorm(
		input.(*device.Buffer),
		scale.(*device.Buffer),
		bias.(*device.Buffer),
		mean.(*device.Buffer),
		variance.(*device.Buffer),
		destination.(*device.Buffer),
		batch,
		channels,
		spatial,
		epsilon,
	)
}

func (m metalCommandBuffer) encodePool2D(input, destination allocation, spec device.Pool2DSpec) (err error) {
	return m.EncodeTensorPool2D(input.(*device.Buffer), destination.(*device.Buffer), spec)
}

func (m metalCommandBuffer) encodeConv2D(input, weights, bias, destination allocation, spec device.Conv2DSpec) (err error) {
	var biasBuffer *device.Buffer
	if bias != nil {
		biasBuffer = bias.(*device.Buffer)
	}
	return m.EncodeTensorConv2D(
		input.(*device.Buffer),
		weights.(*device.Buffer),
		biasBuffer,
		destination.(*device.Buffer),
		spec,
	)
}

func (m metalCommandBuffer) encodeConvTranspose2D(input, weights, bias, destination allocation, spec device.ConvTranspose2DSpec) (err error) {
	var biasBuffer *device.Buffer
	if bias != nil {
		biasBuffer = bias.(*device.Buffer)
	}
	return m.EncodeTensorConvTranspose2D(
		input.(*device.Buffer),
		weights.(*device.Buffer),
		biasBuffer,
		destination.(*device.Buffer),
		spec,
	)
}

func (m metalCommandBuffer) encodeTranspose(input, destination allocation, spec device.TransposeSpec) (err error) {
	return m.EncodeTensorTranspose(input.(*device.Buffer), destination.(*device.Buffer), spec)
}

func (m metalCommandBuffer) encodeConcat(inputs []allocation, destination allocation, spec device.ConcatSpec) (err error) {
	var buffers = make([]*device.Buffer, len(inputs))
	for i, input := range inputs {
		buffers[i] = input.(*device.Buffer)
	}
	return m.EncodeTensorConcat(buffers, destination.(*device.Buffer), spec)
}

func (m metalCommandBuffer) encodeMatMulLeftTranspose(left, right, destination allocation, rows, cols, inner uint32, rightDType DType) (err error) {
	return m.EncodeTensorMatMulLeftTranspose(
		left.(*device.Buffer),
		right.(*device.Buffer),
		destination.(*device.Buffer),
		rows,
		cols,
		inner,
		layerNormDTypeTag(rightDType),
	)
}

func (m metalCommandBuffer) encodeBatchedMatMul(left, right, destination allocation, spec device.BatchedMatMulSpec) (err error) {
	return m.EncodeTensorBatchedMatMul(left.(*device.Buffer), right.(*device.Buffer), destination.(*device.Buffer), spec)
}

func (m metalCommandBuffer) encodeSDPA(queries, keys, values, mask, destination allocation, spec device.SDPASpec) (err error) {
	var maskBuf *device.Buffer
	if mask != nil {
		maskBuf = mask.(*device.Buffer)
	}
	return m.EncodeTensorSDPA(
		queries.(*device.Buffer),
		keys.(*device.Buffer),
		values.(*device.Buffer),
		maskBuf,
		destination.(*device.Buffer),
		spec,
	)
}

func (m metalCommandBuffer) encodeMatMul(left, right, destination allocation, rows, cols, inner uint32, rightTransposed bool, actDType, rightDType, dstDType DType) (err error) {
	var (
		operation device.Operation
		rightRows = inner
		rightCols = cols
	)
	if rightTransposed {
		rightRows, rightCols = rightCols, rightRows
		if actDType == Float16 {
			if dstDType == Float32 {
				operation = device.OperationTensorMatMulActFloat16RightTransposeFloat32
			} else {
				operation = device.OperationTensorMatMulActFloat16RightTranspose
			}
		} else {
			switch rightDType {
			case Float16:
				operation = device.OperationTensorMatMulRightTransposeFloat16
			case BFloat16:
				operation = device.OperationTensorMatMulRightTransposeBFloat16
			case Q8_0:
				operation = device.OperationTensorMatMulRightTransposeQ8_0
			case Q4_0:
				operation = device.OperationTensorMatMulRightTransposeQ4_0
			case Q4_1:
				operation = device.OperationTensorMatMulRightTransposeQ4_1
			case Q4_K:
				operation = device.OperationTensorMatMulRightTransposeQ4_K
			case Q6_K:
				operation = device.OperationTensorMatMulRightTransposeQ6_K
			default:
				operation = device.OperationTensorMatMulRightTranspose
			}
		}
	} else {
		if actDType == Float16 {
			if dstDType == Float32 {
				operation = device.OperationTensorMatMulActFloat16Float32
			} else {
				operation = device.OperationTensorMatMulActFloat16
			}
		} else {
			switch rightDType {
			case Float16:
				operation = device.OperationTensorMatMulFloat16
			case BFloat16:
				operation = device.OperationTensorMatMulBFloat16
			default:
				operation = device.OperationTensorMatMul
			}
		}
	}
	return m.EncodeMatMul(left.(*device.Buffer), right.(*device.Buffer), destination.(*device.Buffer),
		rows, inner, rightRows, rightCols, rows, cols, operation)
}

func (m metalCommandBuffer) encodeKVAppend(keys, values, target allocation, plane, prefix uint32, cacheDType DType) (err error) {
	if cacheDType == Float16 {
		return m.EncodeKVAppendFloat16(keys.(*device.Buffer), values.(*device.Buffer), target.(*device.Buffer), plane, prefix)
	}
	return m.EncodeKVAppend(keys.(*device.Buffer), values.(*device.Buffer), target.(*device.Buffer), plane, prefix)
}

func (m metalCommandBuffer) encodeQKVRoPEAppendKV(packedQKV, cosine, sine, qDestination, kvCache allocation, spec device.QKVRoPEAppendKVSpec) (err error) {
	return m.EncodeQKVRoPEAppendKV(
		packedQKV.(*device.Buffer),
		cosine.(*device.Buffer),
		sine.(*device.Buffer),
		qDestination.(*device.Buffer),
		kvCache.(*device.Buffer),
		spec,
	)
}

func (m metalCommandBuffer) encodeAttentionMath(operation device.AttentionMathOperation, first, second, target, extra allocation, params [6]uint32, threads uint32) (err error) {
	var additional *device.Buffer
	if extra != nil {
		additional = extra.(*device.Buffer)
	}
	return m.EncodeAttentionMath(operation, first.(*device.Buffer), second.(*device.Buffer), target.(*device.Buffer), additional, params, threads)
}
