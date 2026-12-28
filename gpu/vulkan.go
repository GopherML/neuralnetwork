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
	return fmt.Errorf("%w: vulkan: %s not implemented in Wave V1", ErrUnsupported, op)
}

func (v vulkanCommandBuffer) encodeFill(destination allocation, value float32, dtype DType) error {
	if dtype != Float32 {
		return vulkanUnsupported(fmt.Sprintf("Fill(%s)", dtype))
	}
	return v.EncodeFill(destination.(*vulkan.Buffer), value)
}

func (v vulkanCommandBuffer) encodeCopy(source, destination allocation) error {
	return v.EncodeCopy(source.(*vulkan.Buffer), destination.(*vulkan.Buffer))
}

func (v vulkanCommandBuffer) encodeMatMul(left, right, destination allocation, m, n, k uint32, rightTransposed bool, actDType, rightDType, dstDType DType) error {
	if actDType != Float32 || rightDType != Float32 || dstDType != Float32 {
		return vulkanUnsupported(fmt.Sprintf("MatMul(%s, %s -> %s)", actDType, rightDType, dstDType))
	}
	return v.EncodeMatMul(
		left.(*vulkan.Buffer),
		right.(*vulkan.Buffer),
		destination.(*vulkan.Buffer),
		m, n, k,
		rightTransposed,
	)
}

func (v vulkanCommandBuffer) encodeElementwise(left, right, destination allocation, operation device.ElementwiseOperation, dtype DType) error {
	if dtype != Float32 {
		return vulkanUnsupported(fmt.Sprintf("Elementwise(%s)", dtype))
	}
	var op vulkan.Op
	switch operation {
	case device.ElementwiseAdd:
		op = vulkan.OpAdd
	case device.ElementwiseSub:
		op = vulkan.OpSub
	case device.ElementwiseMul:
		op = vulkan.OpMul
	case device.ElementwiseDiv:
		op = vulkan.OpDiv
	case device.ElementwiseSwiGLU:
		op = vulkan.OpSwiGLU
	case device.ElementwiseReLU:
		op = vulkan.OpReLU
	case device.ElementwiseSigmoid:
		op = vulkan.OpSigmoid
	case device.ElementwiseGELU:
		op = vulkan.OpGELU
	case device.ElementwiseGELUTanh:
		op = vulkan.OpGELUTanh
	case device.ElementwiseErf:
		op = vulkan.OpErf
	case device.ElementwiseExp:
		op = vulkan.OpExp
	case device.ElementwiseSqrt:
		op = vulkan.OpSqrt
	case device.ElementwiseSiLU:
		op = vulkan.OpSiLU
	case device.ElementwiseTanh:
		op = vulkan.OpTanh
	case device.ElementwiseAbs:
		op = vulkan.OpAbs
	case device.ElementwiseSin:
		op = vulkan.OpSin
	case device.ElementwiseCos:
		op = vulkan.OpCos
	default:
		return vulkanUnsupported(fmt.Sprintf("Elementwise(%d)", operation))
	}

	var rightBuf *vulkan.Buffer
	if right != nil {
		rightBuf = right.(*vulkan.Buffer)
	}
	return v.EncodeElementwise(left.(*vulkan.Buffer), rightBuf, destination.(*vulkan.Buffer), op)
}

func (v vulkanCommandBuffer) encodeGatherRows(allocation, allocation, uint64, []int64, DType, DType) error {
	return vulkanUnsupported("GatherRows")
}

func (v vulkanCommandBuffer) encodeSwiGLUSplit(allocation, allocation, uint32, uint32, DType) error {
	return vulkanUnsupported("SwiGLUSplit")
}

func (v vulkanCommandBuffer) encodeCast(allocation, allocation, uint32, DType, DType) error {
	return vulkanUnsupported("Cast")
}

func (v vulkanCommandBuffer) encodeClip(allocation, allocation, float32, float32, DType) error {
	return vulkanUnsupported("Clip")
}

func (v vulkanCommandBuffer) encodeLeakyReLU(allocation, allocation, float32, DType) error {
	return vulkanUnsupported("LeakyReLU")
}

func (v vulkanCommandBuffer) encodeQuantizeDequantize(allocation, allocation, float32, float32, float32, float32, DType) error {
	return vulkanUnsupported("QuantizeDequantize")
}

func (v vulkanCommandBuffer) encodeDynamicQuantize(allocation, allocation, allocation, DType) error {
	return vulkanUnsupported("DynamicQuantize")
}

func (v vulkanCommandBuffer) encodeScale(allocation, allocation, float32, DType) error {
	return vulkanUnsupported("Scale")
}

func (v vulkanCommandBuffer) encodeAddRowVector(allocation, allocation, uint32, uint32, DType) error {
	return vulkanUnsupported("AddRowVector")
}

func (v vulkanCommandBuffer) encodeResizeNearest2D(allocation, allocation, uint32, uint32, uint32, uint32, uint32, DType) error {
	return vulkanUnsupported("ResizeNearest2D")
}

func (v vulkanCommandBuffer) encodeResizeBilinear2D(allocation, allocation, device.Resize2DSpec) error {
	return vulkanUnsupported("ResizeBilinear2D")
}

func (v vulkanCommandBuffer) encodeResizeBicubic2D(allocation, allocation, device.Resize2DSpec) error {
	return vulkanUnsupported("ResizeBicubic2D")
}

func (v vulkanCommandBuffer) encodeBroadcast(allocation, allocation, allocation, device.BroadcastOperation, device.BroadcastSpec) error {
	return vulkanUnsupported("Broadcast")
}

func (v vulkanCommandBuffer) encodeReduceSum(allocation, allocation, uint32, uint32, uint32, DType) error {
	return vulkanUnsupported("ReduceSum")
}

func (v vulkanCommandBuffer) encodeReduceMinMax(allocation, allocation, uint32, uint32, uint32, bool, DType) error {
	return vulkanUnsupported("ReduceMinMax")
}

func (v vulkanCommandBuffer) encodeGridSample2D(allocation, allocation, allocation, device.GridSample2DSpec) error {
	return vulkanUnsupported("GridSample2D")
}

func (v vulkanCommandBuffer) encodeTopK(allocation, allocation, allocation, device.TopKSpec) error {
	return vulkanUnsupported("TopK")
}

func (v vulkanCommandBuffer) encodeGatherElements(allocation, allocation, allocation, device.GatherElementsSpec) error {
	return vulkanUnsupported("GatherElements")
}

func (v vulkanCommandBuffer) encodeTile(allocation, allocation, device.TileSpec) error {
	return vulkanUnsupported("Tile")
}

func (v vulkanCommandBuffer) encodeSliceAxis(allocation, allocation, device.SliceAxisSpec) error {
	return vulkanUnsupported("SliceAxis")
}

func (v vulkanCommandBuffer) encodePad(allocation, allocation, device.PadSpec) error {
	return vulkanUnsupported("Pad")
}

func (v vulkanCommandBuffer) encodeWhere(allocation, allocation, allocation, allocation, device.WhereSpec) error {
	return vulkanUnsupported("Where")
}

func (v vulkanCommandBuffer) encodeSoftmax(allocation, allocation, uint32, uint32, uint32, DType) error {
	return vulkanUnsupported("Softmax")
}

func (v vulkanCommandBuffer) encodeLayerNorm(allocation, allocation, allocation, allocation, uint32, uint32, float32, DType, DType, DType) error {
	return vulkanUnsupported("LayerNorm")
}

func (v vulkanCommandBuffer) encodeLayerNormChannelFirst(allocation, allocation, allocation, allocation, uint32, uint32, uint32, float32, DType, DType, DType) error {
	return vulkanUnsupported("LayerNormChannelFirst")
}

func (v vulkanCommandBuffer) encodeAddRMSNorm(allocation, allocation, allocation, allocation, allocation, uint32, uint32, float32, DType, DType) error {
	return vulkanUnsupported("AddRMSNorm")
}

func (v vulkanCommandBuffer) encodeArgMax(allocation, allocation, uint32, uint32, DType) error {
	return vulkanUnsupported("ArgMax")
}

func (v vulkanCommandBuffer) encodeBatchNorm(allocation, allocation, allocation, allocation, allocation, allocation, uint32, uint32, uint32, float32, DType) error {
	return vulkanUnsupported("BatchNorm")
}

func (v vulkanCommandBuffer) encodePool2D(allocation, allocation, device.Pool2DSpec) error {
	return vulkanUnsupported("Pool2D")
}

func (v vulkanCommandBuffer) encodeConv2D(allocation, allocation, allocation, allocation, device.Conv2DSpec) error {
	return vulkanUnsupported("Conv2D")
}

func (v vulkanCommandBuffer) encodeConvTranspose2D(allocation, allocation, allocation, allocation, device.ConvTranspose2DSpec) error {
	return vulkanUnsupported("ConvTranspose2D")
}

func (v vulkanCommandBuffer) encodeTranspose(allocation, allocation, device.TransposeSpec) error {
	return vulkanUnsupported("Transpose")
}

func (v vulkanCommandBuffer) encodeConcat([]allocation, allocation, device.ConcatSpec) error {
	return vulkanUnsupported("Concat")
}

func (v vulkanCommandBuffer) encodeMatMulLeftTranspose(allocation, allocation, allocation, uint32, uint32, uint32, DType) error {
	return vulkanUnsupported("MatMulLeftTranspose")
}

func (v vulkanCommandBuffer) encodeBatchedMatMul(allocation, allocation, allocation, device.BatchedMatMulSpec) error {
	return vulkanUnsupported("BatchedMatMul")
}

func (v vulkanCommandBuffer) encodeSDPA(allocation, allocation, allocation, allocation, allocation, device.SDPASpec) error {
	return vulkanUnsupported("SDPA")
}

func (v vulkanCommandBuffer) encodeKVAppend(allocation, allocation, allocation, uint32, uint32, DType) error {
	return vulkanUnsupported("KVAppend")
}

func (v vulkanCommandBuffer) encodeQKVRoPEAppendKV(allocation, allocation, allocation, allocation, allocation, device.QKVRoPEAppendKVSpec) error {
	return vulkanUnsupported("QKVRoPEAppendKV")
}

func (v vulkanCommandBuffer) encodeAttentionMath(device.AttentionMathOperation, allocation, allocation, allocation, allocation, [6]uint32, uint32) error {
	return vulkanUnsupported("AttentionMath")
}
