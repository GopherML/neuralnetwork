//go:build cgo && vulkan && !purego && (linux || darwin)

package gpu

import (
	"fmt"

	"github.com/GopherML/neuralnetwork/internal/device"
	"github.com/GopherML/neuralnetwork/internal/vulkan"
)

// OpenVulkan opens a logical handle to the system's default Vulkan compute device.
// It returns ErrBackendUnavailable if no Vulkan loader, ICD, or compute-capable GPU is available.
func OpenVulkan() (out *Device, err error) {
	rt, err := vulkan.DefaultRuntime()
	if err != nil {
		return nil, err
	}
	return newDevice(vulkanBackend{runtime: rt}, rt.MaxBufferLength()), nil
}

func openVulkanIsolated(opts ...vulkan.Option) (*Device, *vulkan.Runtime, error) {
	rt, err := vulkan.Open(opts...)
	if err != nil {
		return nil, nil, err
	}
	return newDevice(vulkanBackend{runtime: rt}, rt.MaxBufferLength()), rt, nil
}

type vulkanBackend struct {
	runtime *vulkan.Runtime
}

func (v vulkanBackend) info() DeviceInfo {
	if v.runtime == nil {
		return DeviceInfo{Backend: "vulkan"}
	}
	di := v.runtime.DeviceInfo()
	cmM, cmN, cmK, cmOK := v.runtime.CoopMatFP16Tile()
	apiMajor := (di.APIVersion >> 22) & 0x7f
	apiMinor := (di.APIVersion >> 12) & 0x3ff
	apiPatch := di.APIVersion & 0xfff
	return DeviceInfo{
		Backend:            "vulkan",
		DeviceName:         di.Name,
		DriverInfo:         fmt.Sprintf("Vulkan %d.%d.%d (driver 0x%x)", apiMajor, apiMinor, apiPatch, di.DriverVersion),
		MaxBufferLength:    v.runtime.MaxBufferLength(),
		SharedMemoryBytes:  di.MaxComputeSharedMemorySize,
		UMA:                di.IsUMA,
		CoopMatFP16Enabled: cmOK,
		CoopMatM:           cmM,
		CoopMatN:           cmN,
		CoopMatK:           cmK,
	}
}

func (v vulkanBackend) newBuffer(count, bytes uint64, dtype DType) (buffer allocation, err error) {
	if dtype == Float32 {
		return v.runtime.NewBuffer(count)
	}
	return v.runtime.NewByteBuffer(bytes)
}

func (v vulkanBackend) newScope() (scope commandBuffer, err error) {
	native, err := v.runtime.NewScope()
	if err != nil {
		return nil, err
	}
	return vulkanCommandBuffer{Scope: native}, nil
}

type vulkanCommandBuffer struct {
	*vulkan.Scope
}

func vulkanUnsupported(op string) error {
	return fmt.Errorf("%w: vulkan: %s not implemented", ErrUnsupported, op)
}

func vulkanDTypeTag(dtype DType) (uint32, bool) {
	switch dtype {
	case Float32:
		return vulkan.DTypeFloat32, true
	case Float16:
		return vulkan.DTypeFloat16, true
	case BFloat16:
		return vulkan.DTypeBFloat16, true
	case Int32:
		return vulkan.DTypeInt32, true
	default:
		return 0, false
	}
}

func (v vulkanCommandBuffer) encodeFill(destination allocation, value float32, dtype DType) error {
	switch dtype {
	case Float32:
		return v.EncodeFill(destination.(*vulkan.Buffer), value)
	case Float16:
		return v.EncodeFillFloat16(destination.(*vulkan.Buffer), value)
	case Int32:
		return v.EncodeFillInt32(destination.(*vulkan.Buffer), int32(value))
	default:
		return vulkanUnsupported(fmt.Sprintf("Fill(%s)", dtype))
	}
}

func (v vulkanCommandBuffer) encodeCopy(source, destination allocation) error {
	return v.EncodeCopy(source.(*vulkan.Buffer), destination.(*vulkan.Buffer))
}

func (v vulkanCommandBuffer) encodeMatMul(left, right, destination allocation, m, n, k uint32, rightTransposed bool, actDType, rightDType, dstDType DType) error {
	actTag, okA := vulkanDTypeTag(actDType)
	rightTag, okB := vulkanDTypeTag(rightDType)
	dstTag, okC := vulkanDTypeTag(dstDType)
	if !okA || !okB || !okC || actDType == Int32 || rightDType == Int32 || dstDType == Int32 {
		return vulkanUnsupported(fmt.Sprintf("MatMul(%s, %s -> %s)", actDType, rightDType, dstDType))
	}
	return v.EncodeMatMulTyped(
		left.(*vulkan.Buffer),
		right.(*vulkan.Buffer),
		destination.(*vulkan.Buffer),
		m, n, k,
		rightTransposed,
		actTag, rightTag, dstTag,
	)
}

func (v vulkanCommandBuffer) encodeMatMulBiasAct(left, right, bias, destination allocation, m, n, k uint32, rightTransposed bool, actDType, rightDType, dstDType DType, activation MatMulActivation) error {
	actTag, okA := vulkanDTypeTag(actDType)
	rightTag, okB := vulkanDTypeTag(rightDType)
	dstTag, okC := vulkanDTypeTag(dstDType)
	if !okA || !okB || !okC || actDType == Int32 || rightDType == Int32 || dstDType == Int32 {
		return vulkanUnsupported(fmt.Sprintf("MatMulBiasAct(%s, %s -> %s)", actDType, rightDType, dstDType))
	}
	var biasBuf *vulkan.Buffer
	if bias != nil {
		biasBuf = bias.(*vulkan.Buffer)
	}
	return v.EncodeMatMulBiasActTyped(
		left.(*vulkan.Buffer),
		right.(*vulkan.Buffer),
		biasBuf,
		destination.(*vulkan.Buffer),
		m, n, k,
		rightTransposed,
		actTag, rightTag, dstTag,
		uint32(activation),
	)
}

func (v vulkanCommandBuffer) encodeElementwise(left, right, destination allocation, operation device.ElementwiseOperation, dtype DType) error {
	if dtype != Float32 && dtype != Float16 {
		return vulkanUnsupported(fmt.Sprintf("Elementwise(%s)", dtype))
	}
	f16 := dtype == Float16
	var op vulkan.Op
	switch operation {
	case device.ElementwiseAdd:
		if f16 {
			op = vulkan.OpAddF16
		} else {
			op = vulkan.OpAdd
		}
	case device.ElementwiseSub:
		if f16 {
			op = vulkan.OpSubF16
		} else {
			op = vulkan.OpSub
		}
	case device.ElementwiseMul:
		if f16 {
			op = vulkan.OpMulF16
		} else {
			op = vulkan.OpMul
		}
	case device.ElementwiseDiv:
		if f16 {
			op = vulkan.OpDivF16
		} else {
			op = vulkan.OpDiv
		}
	case device.ElementwiseSwiGLU:
		if f16 {
			op = vulkan.OpSwiGLUF16
		} else {
			op = vulkan.OpSwiGLU
		}
	case device.ElementwiseReLU:
		if f16 {
			op = vulkan.OpReLUF16
		} else {
			op = vulkan.OpReLU
		}
	case device.ElementwiseSigmoid:
		if f16 {
			op = vulkan.OpSigmoidF16
		} else {
			op = vulkan.OpSigmoid
		}
	case device.ElementwiseGELU:
		if f16 {
			op = vulkan.OpGELUF16
		} else {
			op = vulkan.OpGELU
		}
	case device.ElementwiseGELUTanh:
		if f16 {
			op = vulkan.OpGELUTanhF16
		} else {
			op = vulkan.OpGELUTanh
		}
	case device.ElementwiseErf:
		if f16 {
			op = vulkan.OpErfF16
		} else {
			op = vulkan.OpErf
		}
	case device.ElementwiseExp:
		if f16 {
			op = vulkan.OpExpF16
		} else {
			op = vulkan.OpExp
		}
	case device.ElementwiseSqrt:
		if f16 {
			op = vulkan.OpSqrtF16
		} else {
			op = vulkan.OpSqrt
		}
	case device.ElementwiseSiLU:
		if f16 {
			op = vulkan.OpSiLUF16
		} else {
			op = vulkan.OpSiLU
		}
	case device.ElementwiseTanh:
		if f16 {
			op = vulkan.OpTanhF16
		} else {
			op = vulkan.OpTanh
		}
	case device.ElementwiseAbs:
		if f16 {
			op = vulkan.OpAbsF16
		} else {
			op = vulkan.OpAbs
		}
	case device.ElementwiseSin:
		if f16 {
			op = vulkan.OpSinF16
		} else {
			op = vulkan.OpSin
		}
	case device.ElementwiseCos:
		if f16 {
			op = vulkan.OpCosF16
		} else {
			op = vulkan.OpCos
		}
	default:
		return vulkanUnsupported(fmt.Sprintf("Elementwise(%d)", operation))
	}

	var rightBuf *vulkan.Buffer
	if right != nil {
		rightBuf = right.(*vulkan.Buffer)
	}
	return v.EncodeElementwise(left.(*vulkan.Buffer), rightBuf, destination.(*vulkan.Buffer), op)
}

func (v vulkanCommandBuffer) encodeGatherRows(source, destination allocation, columns uint64, rows []int64, sourceDType, destinationDType DType) error {
	srcTag, okS := vulkanDTypeTag(sourceDType)
	dstTag, okD := vulkanDTypeTag(destinationDType)
	if !okS || !okD {
		return vulkanUnsupported(fmt.Sprintf("GatherRows(%s -> %s)", sourceDType, destinationDType))
	}
	return v.EncodeGatherRows(source.(*vulkan.Buffer), destination.(*vulkan.Buffer), columns, rows, srcTag, dstTag)
}

func (v vulkanCommandBuffer) encodeSwiGLUSplit(packedGateUp, destination allocation, rows, hiddenDim uint32, dtype DType) error {
	if dtype != Float32 && dtype != Float16 {
		return vulkanUnsupported(fmt.Sprintf("SwiGLUSplit(%s)", dtype))
	}
	return v.EncodeSwiGLUSplit(packedGateUp.(*vulkan.Buffer), destination.(*vulkan.Buffer), rows, hiddenDim, dtype == Float16)
}

func (v vulkanCommandBuffer) encodeCast(input, destination allocation, count uint32, srcDType, dstDType DType) error {
	srcTag, okS := vulkanDTypeTag(srcDType)
	dstTag, okD := vulkanDTypeTag(dstDType)
	if !okS || !okD {
		return vulkanUnsupported(fmt.Sprintf("Cast(%s -> %s)", srcDType, dstDType))
	}
	return v.EncodeCast(input.(*vulkan.Buffer), destination.(*vulkan.Buffer), count, srcTag, dstTag)
}

func (v vulkanCommandBuffer) encodeClip(input, destination allocation, minVal, maxVal float32, dtype DType) error {
	if dtype != Float32 && dtype != Float16 {
		return vulkanUnsupported(fmt.Sprintf("Clip(%s)", dtype))
	}
	return v.EncodeClip(input.(*vulkan.Buffer), destination.(*vulkan.Buffer), minVal, maxVal, dtype == Float16)
}

func (v vulkanCommandBuffer) encodeLeakyReLU(input, destination allocation, alpha float32, dtype DType) error {
	if dtype != Float32 && dtype != Float16 {
		return vulkanUnsupported(fmt.Sprintf("LeakyReLU(%s)", dtype))
	}
	return v.EncodeLeakyReLU(input.(*vulkan.Buffer), destination.(*vulkan.Buffer), alpha, dtype == Float16)
}

func (v vulkanCommandBuffer) encodeQuantizeDequantize(input, destination allocation, scale, zeroPoint, qMin, qMax float32, dtype DType) error {
	if dtype != Float32 && dtype != Float16 {
		return vulkanUnsupported(fmt.Sprintf("QuantizeDequantize(%s)", dtype))
	}
	return v.EncodeQuantizeDequantize(input.(*vulkan.Buffer), destination.(*vulkan.Buffer), scale, zeroPoint, qMin, qMax, dtype == Float16)
}

func (v vulkanCommandBuffer) encodeDynamicQuantize(input, shiftedDst, scaleOut allocation, dstDType DType) error {
	if dstDType != Float32 && dstDType != Float16 {
		return vulkanUnsupported(fmt.Sprintf("DynamicQuantize(%s)", dstDType))
	}
	return v.EncodeDynamicQuantize(input.(*vulkan.Buffer), shiftedDst.(*vulkan.Buffer), scaleOut.(*vulkan.Buffer), dstDType == Float16)
}

func (v vulkanCommandBuffer) encodeScale(input, destination allocation, scale float32, dtype DType) error {
	if dtype != Float32 && dtype != Float16 {
		return vulkanUnsupported(fmt.Sprintf("Scale(%s)", dtype))
	}
	return v.EncodeScale(input.(*vulkan.Buffer), destination.(*vulkan.Buffer), scale, dtype == Float16)
}

func (v vulkanCommandBuffer) encodeAddRowVector(values, rowVector allocation, rows, cols uint32, dtype DType) error {
	if dtype != Float32 && dtype != Float16 {
		return vulkanUnsupported(fmt.Sprintf("AddRowVector(%s)", dtype))
	}
	return v.EncodeAddRowVector(values.(*vulkan.Buffer), rowVector.(*vulkan.Buffer), rows, cols, dtype == Float16)
}

func (v vulkanCommandBuffer) encodeResizeNearest2D(input, destination allocation, outer, inH, inW, outH, outW uint32, dtype DType) error {
	if dtype != Float32 && dtype != Float16 {
		return vulkanUnsupported(fmt.Sprintf("ResizeNearest2D(%s)", dtype))
	}
	return v.EncodeResizeNearest2D(input.(*vulkan.Buffer), destination.(*vulkan.Buffer), outer, inH, inW, outH, outW, dtype == Float16)
}

func (v vulkanCommandBuffer) encodeResizeBilinear2D(input, destination allocation, spec device.Resize2DSpec) error {
	return v.EncodeResizeBilinear2D(input.(*vulkan.Buffer), destination.(*vulkan.Buffer), spec)
}

func (v vulkanCommandBuffer) encodeResizeBicubic2D(input, destination allocation, spec device.Resize2DSpec) error {
	return v.EncodeResizeBicubic2D(input.(*vulkan.Buffer), destination.(*vulkan.Buffer), spec)
}

func (v vulkanCommandBuffer) encodeBroadcast(left, right, destination allocation, operation device.BroadcastOperation, spec device.BroadcastSpec) error {
	return v.EncodeBroadcast(left.(*vulkan.Buffer), right.(*vulkan.Buffer), destination.(*vulkan.Buffer), operation, spec)
}

func (v vulkanCommandBuffer) encodeLogicalNot(input, destination allocation, count uint32) error {
	return v.EncodeLogicalNot(input.(*vulkan.Buffer), destination.(*vulkan.Buffer), count)
}

func (v vulkanCommandBuffer) encodeReduceSum(input, destination allocation, outer, axisSize, inner uint32, dtype DType) error {
	if dtype == Int32 {
		return v.EncodeReduceSumInt32(input.(*vulkan.Buffer), destination.(*vulkan.Buffer), outer, axisSize, inner)
	}
	if dtype != Float32 && dtype != Float16 {
		return vulkanUnsupported(fmt.Sprintf("ReduceSum(%s)", dtype))
	}
	return v.EncodeReduceSum(input.(*vulkan.Buffer), destination.(*vulkan.Buffer), outer, axisSize, inner, dtype == Float16)
}

func (v vulkanCommandBuffer) encodeReduceMinMax(input, destination allocation, outer, axisSize, inner uint32, isMin bool, dtype DType) error {
	if dtype != Float32 && dtype != Float16 {
		return vulkanUnsupported(fmt.Sprintf("ReduceMinMax(%s)", dtype))
	}
	return v.EncodeReduceMinMax(input.(*vulkan.Buffer), destination.(*vulkan.Buffer), outer, axisSize, inner, isMin, dtype == Float16)
}

func (v vulkanCommandBuffer) encodeGridSample2D(input, grid, destination allocation, spec device.GridSample2DSpec) error {
	return v.EncodeGridSample2D(input.(*vulkan.Buffer), grid.(*vulkan.Buffer), destination.(*vulkan.Buffer), spec)
}

func (v vulkanCommandBuffer) encodeTopK(input, valuesDst, indicesDst allocation, spec device.TopKSpec) error {
	return v.EncodeTopK(input.(*vulkan.Buffer), valuesDst.(*vulkan.Buffer), indicesDst.(*vulkan.Buffer), spec)
}

func (v vulkanCommandBuffer) encodeGatherElements(data, indices, destination allocation, spec device.GatherElementsSpec) error {
	return v.EncodeGatherElements(data.(*vulkan.Buffer), indices.(*vulkan.Buffer), destination.(*vulkan.Buffer), spec)
}

func (v vulkanCommandBuffer) encodeTile(input, destination allocation, spec device.TileSpec) error {
	return v.EncodeTile(input.(*vulkan.Buffer), destination.(*vulkan.Buffer), spec)
}

func (v vulkanCommandBuffer) encodeSliceAxis(input, destination allocation, spec device.SliceAxisSpec) error {
	return v.EncodeSliceAxis(input.(*vulkan.Buffer), destination.(*vulkan.Buffer), spec)
}

func (v vulkanCommandBuffer) encodePad(input, destination allocation, spec device.PadSpec) error {
	return v.EncodePad(input.(*vulkan.Buffer), destination.(*vulkan.Buffer), spec)
}

func (v vulkanCommandBuffer) encodeWhere(condition, x, y, destination allocation, spec device.WhereSpec) error {
	return v.EncodeWhere(
		condition.(*vulkan.Buffer),
		x.(*vulkan.Buffer),
		y.(*vulkan.Buffer),
		destination.(*vulkan.Buffer),
		spec,
	)
}

func (v vulkanCommandBuffer) encodeSoftmax(input, destination allocation, outer, axisSize, inner uint32, dtype DType) error {
	if dtype != Float32 && dtype != Float16 {
		return vulkanUnsupported(fmt.Sprintf("Softmax(%s)", dtype))
	}
	return v.EncodeSoftmax(input.(*vulkan.Buffer), destination.(*vulkan.Buffer), outer, axisSize, inner, dtype == Float16)
}

func (v vulkanCommandBuffer) encodeLayerNorm(input, weight, bias, destination allocation, rows, width uint32, epsilon float32, ioDType, weightDType, biasDType DType) error {
	if ioDType != Float32 && ioDType != Float16 {
		return vulkanUnsupported(fmt.Sprintf("LayerNorm(%s)", ioDType))
	}
	wTag, okW := vulkanDTypeTag(weightDType)
	if !okW || weightDType == Int32 {
		return vulkanUnsupported(fmt.Sprintf("LayerNorm(weight=%s)", weightDType))
	}
	var biasBuf *vulkan.Buffer
	var bTag uint32
	if bias != nil {
		var okB bool
		bTag, okB = vulkanDTypeTag(biasDType)
		if !okB || biasDType == Int32 {
			return vulkanUnsupported(fmt.Sprintf("LayerNorm(bias=%s)", biasDType))
		}
		biasBuf = bias.(*vulkan.Buffer)
	}
	return v.EncodeLayerNorm(
		input.(*vulkan.Buffer),
		weight.(*vulkan.Buffer),
		biasBuf,
		destination.(*vulkan.Buffer),
		rows, width, epsilon,
		ioDType == Float16,
		wTag, bTag,
	)
}

func (v vulkanCommandBuffer) encodeLayerNormChannelFirst(input, weight, bias, destination allocation, batch, channels, spatial uint32, epsilon float32, ioDType, weightDType, biasDType DType) error {
	if ioDType != Float32 && ioDType != Float16 {
		return vulkanUnsupported(fmt.Sprintf("LayerNormChannelFirst(%s)", ioDType))
	}
	wTag, okW := vulkanDTypeTag(weightDType)
	if !okW || weightDType == Int32 {
		return vulkanUnsupported(fmt.Sprintf("LayerNormChannelFirst(weight=%s)", weightDType))
	}
	var biasBuf *vulkan.Buffer
	var bTag uint32
	if bias != nil {
		var okB bool
		bTag, okB = vulkanDTypeTag(biasDType)
		if !okB || biasDType == Int32 {
			return vulkanUnsupported(fmt.Sprintf("LayerNormChannelFirst(bias=%s)", biasDType))
		}
		biasBuf = bias.(*vulkan.Buffer)
	}
	return v.EncodeLayerNormChannelFirst(
		input.(*vulkan.Buffer),
		weight.(*vulkan.Buffer),
		biasBuf,
		destination.(*vulkan.Buffer),
		batch, channels, spatial, epsilon,
		ioDType == Float16,
		wTag, bTag,
	)
}

func (v vulkanCommandBuffer) encodeAddRMSNorm(residualOut, normOut, residual, x, weight allocation, rows, width uint32, epsilon float32, ioDType, weightDType DType) error {
	if ioDType != Float32 && ioDType != Float16 {
		return vulkanUnsupported(fmt.Sprintf("AddRMSNorm(%s)", ioDType))
	}
	wTag, ok := vulkanDTypeTag(weightDType)
	if !ok || weightDType == Int32 {
		return vulkanUnsupported(fmt.Sprintf("AddRMSNorm(weight=%s)", weightDType))
	}
	return v.EncodeAddRMSNorm(
		residualOut.(*vulkan.Buffer),
		normOut.(*vulkan.Buffer),
		residual.(*vulkan.Buffer),
		x.(*vulkan.Buffer),
		weight.(*vulkan.Buffer),
		rows, width, epsilon,
		ioDType == Float16,
		wTag,
	)
}

func (v vulkanCommandBuffer) encodeAddLayerNorm(residualOut, normOut, residual, x, weight, bias allocation, rows, width uint32, epsilon float32, ioDType, weightDType, biasDType DType) error {
	if ioDType != Float32 && ioDType != Float16 {
		return vulkanUnsupported(fmt.Sprintf("AddLayerNorm(%s)", ioDType))
	}
	wTag, okW := vulkanDTypeTag(weightDType)
	if !okW || weightDType == Int32 {
		return vulkanUnsupported(fmt.Sprintf("AddLayerNorm(weight=%s)", weightDType))
	}
	var (
		bTag    uint32
		biasBuf *vulkan.Buffer
	)
	if bias != nil {
		var okB bool
		bTag, okB = vulkanDTypeTag(biasDType)
		if !okB || biasDType == Int32 {
			return vulkanUnsupported(fmt.Sprintf("AddLayerNorm(bias=%s)", biasDType))
		}
		biasBuf = bias.(*vulkan.Buffer)
	}
	var resOutBuf *vulkan.Buffer
	if residualOut != nil {
		resOutBuf = residualOut.(*vulkan.Buffer)
	}
	return v.EncodeAddLayerNorm(
		resOutBuf,
		normOut.(*vulkan.Buffer),
		residual.(*vulkan.Buffer),
		x.(*vulkan.Buffer),
		weight.(*vulkan.Buffer),
		biasBuf,
		rows, width, epsilon,
		ioDType == Float16,
		wTag, bTag,
	)
}

func (v vulkanCommandBuffer) encodeChannelScaleResidualAdd(residual, x, scale, destination allocation, rows, width uint32, ioDType, scaleDType DType) error {
	if ioDType != Float32 && ioDType != Float16 {
		return vulkanUnsupported(fmt.Sprintf("ChannelScaleResidualAdd(%s)", ioDType))
	}
	sTag, okS := vulkanDTypeTag(scaleDType)
	if !okS || scaleDType == Int32 {
		return vulkanUnsupported(fmt.Sprintf("ChannelScaleResidualAdd(scale=%s)", scaleDType))
	}
	return v.EncodeChannelScaleResidualAdd(
		residual.(*vulkan.Buffer),
		x.(*vulkan.Buffer),
		scale.(*vulkan.Buffer),
		destination.(*vulkan.Buffer),
		rows, width,
		ioDType == Float16,
		sTag,
	)
}

func (v vulkanCommandBuffer) encodeChannelScaleAddLayerNorm(residualOut, normOut, residual, x, scale, weight, bias allocation, rows, width uint32, epsilon float32, ioDType, scaleDType, weightDType, biasDType DType) error {
	if ioDType != Float32 && ioDType != Float16 {
		return vulkanUnsupported(fmt.Sprintf("ChannelScaleAddLayerNorm(%s)", ioDType))
	}
	sTag, okS := vulkanDTypeTag(scaleDType)
	if !okS || scaleDType == Int32 {
		return vulkanUnsupported(fmt.Sprintf("ChannelScaleAddLayerNorm(scale=%s)", scaleDType))
	}
	wTag, okW := vulkanDTypeTag(weightDType)
	if !okW || weightDType == Int32 {
		return vulkanUnsupported(fmt.Sprintf("ChannelScaleAddLayerNorm(weight=%s)", weightDType))
	}
	var (
		bTag    uint32
		biasBuf *vulkan.Buffer
	)
	if bias != nil {
		var okB bool
		bTag, okB = vulkanDTypeTag(biasDType)
		if !okB || biasDType == Int32 {
			return vulkanUnsupported(fmt.Sprintf("ChannelScaleAddLayerNorm(bias=%s)", biasDType))
		}
		biasBuf = bias.(*vulkan.Buffer)
	}
	var resOutBuf *vulkan.Buffer
	if residualOut != nil {
		resOutBuf = residualOut.(*vulkan.Buffer)
	}
	return v.EncodeChannelScaleAddLayerNorm(
		resOutBuf,
		normOut.(*vulkan.Buffer),
		residual.(*vulkan.Buffer),
		x.(*vulkan.Buffer),
		scale.(*vulkan.Buffer),
		weight.(*vulkan.Buffer),
		biasBuf,
		rows, width, epsilon,
		ioDType == Float16,
		sTag, wTag, bTag,
	)
}

func (v vulkanCommandBuffer) encodeSplitQKVTranspose4D(qkv, bias, qDst, kDst, vDst allocation, batch, seqLen, heads, headDim uint32, ioDType, biasDType DType) error {
	if ioDType != Float32 && ioDType != Float16 {
		return vulkanUnsupported(fmt.Sprintf("SplitQKVTranspose4D(%s)", ioDType))
	}
	var (
		bTag    uint32
		biasBuf *vulkan.Buffer
	)
	if bias != nil {
		var okB bool
		bTag, okB = vulkanDTypeTag(biasDType)
		if !okB || (biasDType != Float32 && biasDType != Float16) {
			return vulkanUnsupported(fmt.Sprintf("SplitQKVTranspose4D(bias=%s)", biasDType))
		}
		biasBuf = bias.(*vulkan.Buffer)
	}
	return v.EncodeSplitQKVTranspose4D(
		qkv.(*vulkan.Buffer),
		biasBuf,
		qDst.(*vulkan.Buffer),
		kDst.(*vulkan.Buffer),
		vDst.(*vulkan.Buffer),
		batch, seqLen, heads, headDim,
		ioDType == Float16,
		bTag,
	)
}

func (v vulkanCommandBuffer) encodeGridSample2DWeightedReduce(input, grid, weights, destination allocation, spec device.GridSample2DWeightedReduceSpec) error {
	return v.EncodeGridSample2DWeightedReduce(
		input.(*vulkan.Buffer),
		grid.(*vulkan.Buffer),
		weights.(*vulkan.Buffer),
		destination.(*vulkan.Buffer),
		spec,
	)
}

func (v vulkanCommandBuffer) encodeInverseSigmoidAddSigmoid(ref, delta, destination allocation, count uint32, eps float32, ioDType DType) error {
	if ioDType != Float32 && ioDType != Float16 {
		return vulkanUnsupported(fmt.Sprintf("InverseSigmoidAddSigmoid(%s)", ioDType))
	}
	return v.EncodeInverseSigmoidAddSigmoid(
		ref.(*vulkan.Buffer),
		delta.(*vulkan.Buffer),
		destination.(*vulkan.Buffer),
		count, eps,
		ioDType == Float16,
	)
}

func (v vulkanCommandBuffer) encodeBatchedMatMulBiasAct(left, right, bias, destination allocation, spec device.BatchedMatMulSpec) error {
	var biasBuf *vulkan.Buffer
	if bias != nil {
		biasBuf = bias.(*vulkan.Buffer)
	}
	return v.EncodeBatchedMatMulBiasAct(
		left.(*vulkan.Buffer),
		right.(*vulkan.Buffer),
		biasBuf,
		destination.(*vulkan.Buffer),
		spec,
	)
}

func (v vulkanCommandBuffer) encodeArgMax(input, destination allocation, rows, cols uint32, inputDType DType) error {
	if inputDType != Float32 && inputDType != Float16 {
		return vulkanUnsupported(fmt.Sprintf("ArgMax(%s)", inputDType))
	}
	return v.EncodeArgMax(input.(*vulkan.Buffer), destination.(*vulkan.Buffer), rows, cols, inputDType == Float16)
}

func (v vulkanCommandBuffer) encodeBatchNorm(input, scale, bias, mean, variance, destination allocation, batch, channels, spatial uint32, epsilon float32, dtype DType) error {
	if dtype != Float32 && dtype != Float16 {
		return vulkanUnsupported(fmt.Sprintf("BatchNorm(%s)", dtype))
	}
	return v.EncodeBatchNorm(
		input.(*vulkan.Buffer),
		scale.(*vulkan.Buffer),
		bias.(*vulkan.Buffer),
		mean.(*vulkan.Buffer),
		variance.(*vulkan.Buffer),
		destination.(*vulkan.Buffer),
		batch, channels, spatial, epsilon,
		dtype == Float16,
	)
}

func (v vulkanCommandBuffer) encodePool2D(input, destination allocation, spec device.Pool2DSpec) error {
	return v.EncodePool2D(input.(*vulkan.Buffer), destination.(*vulkan.Buffer), spec)
}

func (v vulkanCommandBuffer) encodeConv2D(input, weights, bias, destination allocation, spec device.Conv2DSpec) error {
	var biasBuf *vulkan.Buffer
	if bias != nil {
		biasBuf = bias.(*vulkan.Buffer)
	}
	return v.EncodeConv2D(
		input.(*vulkan.Buffer),
		weights.(*vulkan.Buffer),
		biasBuf,
		destination.(*vulkan.Buffer),
		spec,
	)
}

func (v vulkanCommandBuffer) encodeConvTranspose2D(input, weights, bias, destination allocation, spec device.ConvTranspose2DSpec) error {
	var biasBuf *vulkan.Buffer
	if bias != nil {
		biasBuf = bias.(*vulkan.Buffer)
	}
	return v.EncodeConvTranspose2D(
		input.(*vulkan.Buffer),
		weights.(*vulkan.Buffer),
		biasBuf,
		destination.(*vulkan.Buffer),
		spec,
	)
}

func (v vulkanCommandBuffer) encodeTranspose(input, destination allocation, spec device.TransposeSpec) error {
	return v.EncodeTranspose(input.(*vulkan.Buffer), destination.(*vulkan.Buffer), spec)
}

func (v vulkanCommandBuffer) encodeConcat(inputs []allocation, destination allocation, spec device.ConcatSpec) error {
	bufs := make([]*vulkan.Buffer, len(inputs))
	for i, in := range inputs {
		bufs[i] = in.(*vulkan.Buffer)
	}
	return v.EncodeConcat(bufs, destination.(*vulkan.Buffer), spec)
}

func (v vulkanCommandBuffer) encodeMatMulLeftTranspose(left, right, destination allocation, m, n, k uint32, rightDType DType) error {
	rTag, ok := vulkanDTypeTag(rightDType)
	if !ok || rightDType == Int32 {
		return vulkanUnsupported(fmt.Sprintf("MatMulLeftTranspose(%s)", rightDType))
	}
	return v.EncodeMatMulLeftTranspose(
		left.(*vulkan.Buffer),
		right.(*vulkan.Buffer),
		destination.(*vulkan.Buffer),
		m, n, k,
		vulkan.DTypeFloat32, rTag, vulkan.DTypeFloat32,
	)
}

func (v vulkanCommandBuffer) encodeBatchedMatMul(left, right, destination allocation, spec device.BatchedMatMulSpec) error {
	return v.EncodeBatchedMatMul(left.(*vulkan.Buffer), right.(*vulkan.Buffer), destination.(*vulkan.Buffer), spec)
}

func (v vulkanCommandBuffer) encodeSDPA(queries, keys, values, mask, destination allocation, spec device.SDPASpec) error {
	var maskBuf *vulkan.Buffer
	if mask != nil {
		maskBuf = mask.(*vulkan.Buffer)
	}
	return v.EncodeSDPA(
		queries.(*vulkan.Buffer),
		keys.(*vulkan.Buffer),
		values.(*vulkan.Buffer),
		maskBuf,
		destination.(*vulkan.Buffer),
		spec,
	)
}

func (v vulkanCommandBuffer) encodeKVAppend(keys, values, target allocation, plane, prefix uint32, cacheDType DType) error {
	if cacheDType != Float32 && cacheDType != Float16 {
		return vulkanUnsupported(fmt.Sprintf("KVAppend(%s)", cacheDType))
	}
	return v.EncodeKVAppend(keys.(*vulkan.Buffer), values.(*vulkan.Buffer), target.(*vulkan.Buffer), plane, prefix, cacheDType == Float16)
}

func (v vulkanCommandBuffer) encodeQKVRoPEAppendKV(packedQKV, cosine, sine, qDestination, kvCache allocation, spec device.QKVRoPEAppendKVSpec) error {
	return v.EncodeQKVRoPEAppendKV(
		packedQKV.(*vulkan.Buffer),
		cosine.(*vulkan.Buffer),
		sine.(*vulkan.Buffer),
		qDestination.(*vulkan.Buffer),
		kvCache.(*vulkan.Buffer),
		spec,
	)
}

func (v vulkanCommandBuffer) encodeAttentionMath(operation device.AttentionMathOperation, first, second, target, extra allocation, params [6]uint32, threads uint32) error {
	var extraBuf *vulkan.Buffer
	if extra != nil {
		extraBuf = extra.(*vulkan.Buffer)
	}
	return v.EncodeAttentionMath(
		operation,
		first.(*vulkan.Buffer),
		second.(*vulkan.Buffer),
		target.(*vulkan.Buffer),
		extraBuf,
		params,
		threads,
	)
}
