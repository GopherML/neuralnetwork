package device

type backend interface {
	available() (available bool, err error)
	maxBufferLength() (bytes uint64)
	deviceName() string
	hasUnifiedMemory() bool
	maxThreadgroupMemoryLength() uint32
	newBuffer(bytes uint64) (handle any, err error)
	upload(handle any, values []float32) (err error)
	download(handle any, values []float32) (err error)
	uploadBytes(handle any, values []byte) (err error)
	downloadBytes(handle any, values []byte) (err error)
	uploadUint16(handle any, values []uint16) (err error)
	downloadUint16(handle any, values []uint16) (err error)
	releaseBuffer(handle any)
	newScope() (handle any, err error)
	encodeCopy(scope, source, destination any, bytes uint64) (err error)
	encodeGatherRows(scope, source, destination any, rowBytes uint64, rows []int64) (err error)
	encodeFill(scope, buffer any, value float32, count uint64) (err error)
	encodeFillFloat16(scope, buffer any, value float32, count uint64) (err error)
	encodeElementwise(scope, left, right, result any, count uint32, operation ElementwiseOperation) (err error)
	encodeElementwiseFloat16(scope, left, right, result any, count uint32, operation ElementwiseOperation) (err error)
	encodeTensorSwiGLUSplit(scope, packedGateUp, result any, rows, hiddenDim uint32, isFloat16 bool) (err error)
	encodeTensorCast(scope, input, result any, count, srcDType, dstDType uint32) (err error)
	encodeTensorClip(scope, input, result any, minVal, maxVal float32, count uint32) (err error)
	encodeTensorClipFloat16(scope, input, result any, minVal, maxVal float32, count uint32) (err error)
	encodeTensorLeakyReLU(scope, input, result any, alpha float32, count uint32) (err error)
	encodeTensorLeakyReLUFloat16(scope, input, result any, alpha float32, count uint32) (err error)
	encodeTensorQuantizeDequantize(scope, input, result any, scale, zeroPoint, qMin, qMax float32, count uint32) (err error)
	encodeTensorQuantizeDequantizeFloat16(scope, input, result any, scale, zeroPoint, qMin, qMax float32, count uint32) (err error)
	encodeTensorDynamicQuantize(scope, input, shiftedDst, scaleOut any, count uint32, dstFloat16 bool) (err error)
	encodeTensorScale(scope, input, result any, scale float32, count uint32) (err error)
	encodeTensorScaleFloat16(scope, input, result any, scale float32, count uint32) (err error)
	encodeTensorResizeNearest2D(scope, input, result any, outer, inH, inW, outH, outW uint32) (err error)
	encodeTensorResizeNearest2DFloat16(scope, input, result any, outer, inH, inW, outH, outW uint32) (err error)
	encodeTensorResizeBilinear2D(scope, input, result any, spec Resize2DSpec) (err error)
	encodeTensorResizeBicubic2D(scope, input, result any, spec Resize2DSpec) (err error)
	encodeTensorBroadcast(scope, left, right, result any, operation BroadcastOperation, spec BroadcastSpec) (err error)
	encodeTensorLogicalNot(scope, input, result any, count uint32) (err error)
	encodeTensorReduceSum(scope, input, result any, outer, axisSize, inner uint32, float16 bool) (err error)
	encodeTensorReduceSumInt32(scope, input, result any, outer, axisSize, inner uint32) (err error)
	encodeTensorReduceMinMax(scope, input, result any, outer, axisSize, inner uint32, isMin, float16 bool) (err error)
	encodeTensorGridSample2D(scope, input, grid, result any, spec GridSample2DSpec) (err error)
	encodeTensorTopK(scope, input, valuesOut, indicesOut any, spec TopKSpec) (err error)
	encodeTensorGatherElements(scope, data, indices, result any, spec GatherElementsSpec) (err error)
	encodeTensorTile(scope, input, result any, spec TileSpec) (err error)
	encodeTensorSliceAxis(scope, input, result any, spec SliceAxisSpec) (err error)
	encodeTensorPad(scope, input, result any, spec PadSpec) (err error)
	encodeTensorWhere(scope, condition, x, y, result any, spec WhereSpec) (err error)
	encodeTensorSoftmax(scope, input, result any, outer, axisSize, inner uint32) (err error)
	encodeTensorSoftmaxFloat16(scope, input, result any, outer, axisSize, inner uint32) (err error)
	encodeTensorLayerNorm(scope, input, weight, bias, result any, rows, width uint32, epsilon float32, weightDType, biasDType uint32) (err error)
	encodeTensorLayerNormFloat16(scope, input, weight, bias, result any, rows, width uint32, epsilon float32, weightDType, biasDType uint32) (err error)
	encodeTensorLayerNormChannelFirst(scope, input, weight, bias, result any, batch, channels, spatial uint32, epsilon float32, weightDType, biasDType uint32, isFloat16 bool) (err error)
	encodeTensorAddRMSNorm(scope, residualOut, normOut, residual, x, weight any, rows, width uint32, epsilon float32, weightDType uint32, isFloat16 bool) (err error)
	encodeTensorAddLayerNorm(scope, residualOut, normOut, residual, x, weight, bias any, rows, width uint32, epsilon float32, weightDType, biasDType uint32, isFloat16 bool) (err error)
	encodeTensorChannelScaleResidualAdd(scope, residual, x, scale, result any, rows, width uint32, scaleDType uint32, isFloat16 bool) (err error)
	encodeTensorChannelScaleAddLayerNorm(scope, residualOut, normOut, residual, x, scale, weight, bias any, rows, width uint32, epsilon float32, scaleDType, weightDType, biasDType uint32, isFloat16 bool) (err error)
	encodeTensorSplitQKVTranspose4D(scope, qkv, bias, qOut, kOut, vOut any, batch, seqLen, heads, headDim, biasDType uint32, isFloat16 bool) (err error)
	encodeTensorGridSample2DWeightedReduce(scope, input, grid, weights, result any, spec GridSample2DWeightedReduceSpec) (err error)
	encodeTensorInverseSigmoidAddSigmoid(scope, refIn, deltaIn, result any, count uint32, eps float32, isFloat16 bool) (err error)
	encodeTensorBatchedMatMulBiasAct(scope, left, right, bias, result any, spec BatchedMatMulSpec) (err error)
	encodeTensorArgMax(scope, input, result any, rows, cols uint32, isFloat16 bool) (err error)
	encodeTensorBatchNorm(scope, input, scale, bias, mean, variance, result any, batch, channels, spatial uint32, epsilon float32) (err error)
	encodeTensorBatchNormFloat16(scope, input, scale, bias, mean, variance, result any, batch, channels, spatial uint32, epsilon float32) (err error)
	encodeTensorPool2D(scope, input, result any, spec Pool2DSpec) (err error)
	encodeTensorConv2D(scope, input, weights, bias, result any, spec Conv2DSpec) (err error)
	encodeTensorConvTranspose2D(scope, input, weights, bias, result any, spec ConvTranspose2DSpec) (err error)
	encodeTensorTranspose(scope, input, result any, spec TransposeSpec) (err error)
	encodeTensorConcat(scope any, inputs []any, result any, spec ConcatSpec) (err error)
	encodeTensorMatMulLeftTranspose(scope, left, right, result any, m, n, k, rightDType uint32) (err error)
	encodeTensorBatchedMatMul(scope, left, right, result any, spec BatchedMatMulSpec) (err error)
	encodeTensorSDPA(scope, queries, keys, values, mask, result any, spec SDPASpec) (err error)
	encodeAddRowVector(scope, values, rowVector any, rows, cols uint32) (err error)
	encodeAddRowVectorFloat16(scope, values, rowVector any, rows, cols uint32) (err error)
	encodeAddScaled(scope, left, right, result any, scale float32, count uint32) (err error)
	encodeReLU(scope, input, result any, count uint32) (err error)
	encodeReLUBackward(scope, input, outputGradient, result any, count uint32) (err error)
	encodeSoftmaxRows(scope, input, result any, rows, cols uint32) (err error)
	encodeSoftmaxRowsBackward(scope, input, outputGradient, result any, rows, cols uint32) (err error)
	encodeColumnSums(scope, input, result any, rows, cols uint32, accumulate bool) (err error)
	encodeCategoricalCrossEntropy(
		scope,
		predictions,
		targets,
		result any,
		rows,
		cols uint32,
		epsilon float32,
	) (err error)
	encodeCategoricalCrossEntropyGradient(
		scope,
		predictions,
		targets,
		result any,
		rows,
		cols uint32,
		epsilon float32,
	) (err error)
	encodeMatMul(scope, left, right, result any, dimensions matMulDimensions, operation Operation) (err error)
	encodeMatMulBiasAct(scope, left, right, bias, result any, m, n, k uint32, rightTransposed bool, actDType, rightDType, dstDType, actType uint32) (err error)
	commit(scope any) (err error)
	completed(scope any) (complete bool, err error)
	wait(scope any) (err error)
	releaseScope(scope any) (err error)
	resourceSnapshot() (snapshot ResourceSnapshot)
	resetResourcePeaks() (err error)
}

type attentionBackend interface {
	encodeKVAppend(scope, keys, values, target any, plane, prefix uint32) (err error)
	encodeKVAppendFloat16(scope, keys, values, target any, plane, prefix uint32) (err error)
	encodeQKVRoPEAppendKV(scope, packedQKV, cosine, sine, qDest, kvCache any, spec QKVRoPEAppendKVSpec) (err error)
	encodeGatherRowsMixed(scope, source, destination any, columns uint64, rows []int64, sourceDType uint32) (err error)
	encodeAttentionMath(scope any, operation AttentionMathOperation, buffers [4]any, params [6]uint32, threads uint32) (err error)
}
