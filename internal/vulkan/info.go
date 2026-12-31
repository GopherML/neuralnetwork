package vulkan

import (
	"fmt"
	"math"
)

// DeviceType mirrors VkPhysicalDeviceType.
type DeviceType uint32

const (
	DeviceTypeOther         DeviceType = 0
	DeviceTypeIntegratedGPU DeviceType = 1
	DeviceTypeDiscreteGPU   DeviceType = 2
	DeviceTypeVirtualGPU    DeviceType = 3
	DeviceTypeCPU           DeviceType = 4
)

func (t DeviceType) String() string {
	switch t {
	case DeviceTypeIntegratedGPU:
		return "IntegratedGPU"
	case DeviceTypeDiscreteGPU:
		return "DiscreteGPU"
	case DeviceTypeVirtualGPU:
		return "VirtualGPU"
	case DeviceTypeCPU:
		return "CPU"
	default:
		return "Other"
	}
}

// DType tag constants shared between internal/vulkan and gpu/vulkan.go.
const (
	DTypeFloat32  uint32 = 0
	DTypeFloat16  uint32 = 1
	DTypeBFloat16 uint32 = 2
	DTypeInt32    uint32 = 3
)

// ComponentType mirrors VkComponentTypeKHR.
type ComponentType uint32

const (
	ComponentTypeFloat16  ComponentType = 0
	ComponentTypeFloat32  ComponentType = 1
	ComponentTypeFloat64  ComponentType = 2
	ComponentTypeSInt8    ComponentType = 3
	ComponentTypeSInt16   ComponentType = 4
	ComponentTypeSInt32   ComponentType = 5
	ComponentTypeSInt64   ComponentType = 6
	ComponentTypeUInt8    ComponentType = 7
	ComponentTypeUInt16   ComponentType = 8
	ComponentTypeUInt32   ComponentType = 9
	ComponentTypeUInt64   ComponentType = 10
	ComponentTypeBFloat16 ComponentType = 1000141000
)

// CoopMatScope mirrors VkScopeKHR.
type CoopMatScope uint32

const (
	CoopMatScopeDevice      CoopMatScope = 1
	CoopMatScopeWorkgroup   CoopMatScope = 2
	CoopMatScopeSubgroup    CoopMatScope = 3
	CoopMatScopeQueueFamily CoopMatScope = 5
)

// CooperativeMatrixProperty mirrors VkCooperativeMatrixPropertiesKHR.
type CooperativeMatrixProperty struct {
	MSize                  uint32
	NSize                  uint32
	KSize                  uint32
	AType                  ComponentType
	BType                  ComponentType
	CType                  ComponentType
	ResultType             ComponentType
	SaturatingAccumulation bool
	Scope                  CoopMatScope
}

// DeviceInfo describes the probed physical Vulkan device capabilities.
type DeviceInfo struct {
	Name                            string
	VendorID                        uint32
	DeviceID                        uint32
	DeviceType                      DeviceType
	APIVersion                      uint32
	DriverVersion                   uint32
	MaxComputeSharedMemorySize      uint32
	MaxMemoryAllocationCount        uint32
	MaxStorageBufferRange           uint32
	MinStorageBufferOffsetAlignment uint64
	SubgroupSize                    uint32
	HasSubgroupShuffle              bool
	HasFloat16                      bool
	Has16BitStorage                 bool
	HasCooperativeMatrix            bool
	IsUMA                           bool
	CooperativeMatrixProperties     []CooperativeMatrixProperty
}

// SelectCoopMatFP16Tile checks whether info supports the Tier-B
// VK_KHR_cooperative_matrix FP16*FP16+FP32->FP32 subgroup Tensor Core path.
// Supported Turing sm_75+ tile shapes are checked in priority order:
// 16x16x16, 16x8x16, 16x8x8.
func SelectCoopMatFP16Tile(info DeviceInfo) (m, n, k uint32, ok bool) {
	if !info.HasCooperativeMatrix || !info.HasFloat16 || !info.Has16BitStorage {
		return 0, 0, 0, false
	}
	if info.SubgroupSize != 32 || info.MaxComputeSharedMemorySize < 24576 {
		return 0, 0, 0, false
	}
	candidates := [3][3]uint32{
		{16, 16, 16},
		{16, 8, 16},
		{16, 8, 8},
	}
	for _, shape := range candidates {
		for _, p := range info.CooperativeMatrixProperties {
			if p.Scope == CoopMatScopeSubgroup &&
				!p.SaturatingAccumulation &&
				p.MSize == shape[0] && p.NSize == shape[1] && p.KSize == shape[2] &&
				p.AType == ComponentTypeFloat16 &&
				p.BType == ComponentTypeFloat16 &&
				p.CType == ComponentTypeFloat32 &&
				p.ResultType == ComponentTypeFloat32 {
				return p.MSize, p.NSize, p.KSize, true
			}
		}
	}
	return 0, 0, 0, false
}

// APIVersionString returns the major.minor.patch representation of APIVersion.
func (d DeviceInfo) APIVersionString() string {
	major := (d.APIVersion >> 22) & 0x7f
	minor := (d.APIVersion >> 12) & 0x3ff
	patch := d.APIVersion & 0xfff
	return fmt.Sprintf("%d.%d.%d", major, minor, patch)
}

// ResourceSnapshot captures live runtime counters for tests and diagnostics.
type ResourceSnapshot struct {
	SlabCount         int
	SlabBytes         uint64
	LiveBuffers       int
	LiveBufferBytes   uint64
	LiveScopes        int
	SubmittedCommands uint64
	CompletedCommands uint64
	StagingUploads    uint64
	StagingDownloads  uint64
	DirectUploads     uint64
	DirectDownloads   uint64
}

// Op identifies a compiled SPIR-V compute pipeline.
type Op uint16

const (
	// Fill
	OpFill Op = iota
	OpFillF16

	// Binary elementwise (FP32)
	OpAdd
	OpAddVec4
	OpSub
	OpMul
	OpMulVec4
	OpDiv
	OpSwiGLU

	// Binary elementwise (FP16)
	OpAddF16
	OpAddF16Vec4
	OpSubF16
	OpMulF16
	OpMulF16Vec4
	OpDivF16
	OpSwiGLUF16

	// Unary elementwise (FP32)
	OpReLU
	OpSigmoid
	OpGELU
	OpGELUVec4
	OpGELUTanh
	OpGELUTanhVec4
	OpErf
	OpErfVec4
	OpExp
	OpSqrt
	OpSiLU
	OpTanh
	OpAbs
	OpSin
	OpCos

	// Unary elementwise (FP16)
	OpReLUF16
	OpSigmoidF16
	OpGELUF16
	OpGELUF16Vec4
	OpGELUTanhF16
	OpGELUTanhF16Vec4
	OpErfF16
	OpErfF16Vec4
	OpExpF16
	OpSqrtF16
	OpSiLUF16
	OpTanhF16
	OpAbsF16
	OpSinF16
	OpCosF16

	// MatMul (2D, 64x64 large tile + 64x128 FP32 vec4 fast-path)
	OpMatMul
	OpMatMulNT
	OpMatMulVec4
	OpMatMulNTVec4
	OpMatMulF16
	OpMatMulNTF16
	OpMatMulF16F32
	OpMatMulNTF16F32
	OpMatMulF32F16
	OpMatMulNTF32F16
	OpMatMulF32BF16
	OpMatMulNTF32BF16

	// MatMul (2D, 32x32 compact tile)
	OpMatMul32
	OpMatMulNT32
	OpMatMul32F16
	OpMatMulNT32F16
	OpMatMul32F16F32
	OpMatMulNT32F16F32
	OpMatMul32F32F16
	OpMatMulNT32F32F16
	OpMatMul32F32BF16
	OpMatMulNT32F32BF16

	// MatMulBiasAct fused epilogue (64x64 + 64x128 FP32 vec4 + 32x32)
	OpMatMulEp
	OpMatMulNTEp
	OpMatMulEpVec4
	OpMatMulNTEpVec4
	OpMatMulEpF16
	OpMatMulNTEpF16
	OpMatMulEpF16F32
	OpMatMulNTEpF16F32
	OpMatMulEpF32F16
	OpMatMulNTEpF32F16
	OpMatMulEpF32BF16
	OpMatMulNTEpF32BF16
	OpMatMulEp32
	OpMatMulNTEp32
	OpMatMulEp32F16
	OpMatMulNTEp32F16
	OpMatMulEp32F16F32
	OpMatMulNTEp32F16F32
	OpMatMulEp32F32F16
	OpMatMulNTEp32F32F16
	OpMatMulEp32F32BF16
	OpMatMulNTEp32F32BF16

	// MatMulLeftTranspose (64x64 large tile + 32x32 compact tile)
	OpMatMulLTF32
	OpMatMulLTF32F16
	OpMatMulLTF32BF16
	OpMatMulLTF16
	OpMatMulLT32F32
	OpMatMulLT32F32F16
	OpMatMulLT32F32BF16
	OpMatMulLT32F16

	// BatchedMatMul (64x64 large tile + 32x32 compact tile)
	OpBatchedMatMulF32
	OpBatchedMatMulF16
	OpBatchedMatMulF32F16
	OpBatchedMatMulF32BF16
	OpBatchedMatMul32F32
	OpBatchedMatMul32F16
	OpBatchedMatMul32F32F16
	OpBatchedMatMul32F32BF16

	// Transpose
	OpTranspose2DU32
	OpTranspose2DU16
	OpTransposeVec4
	OpTransposeGeneralU32
	OpTransposeGeneralU16

	// LayerNorm & LayerNormChannelFirst
	OpLayerNormF32
	OpLayerNormF32Mixed
	OpLayerNormF16
	OpLayerNormVec4F32
	OpLayerNormVec4F16
	OpLayerNormCFF32
	OpLayerNormCFF32Mixed
	OpLayerNormCFF16

	// Fused AddLayerNorm
	OpAddLayerNormF32
	OpAddLayerNormF32Mixed
	OpAddLayerNormF16
	OpAddLayerNormVec4F32
	OpAddLayerNormVec4F16
	OpAddLayerNormVec4F16W32

	// Softmax
	OpSoftmaxLastF32
	OpSoftmaxLastF16
	OpSoftmaxStridedF32
	OpSoftmaxStridedF16

	// SDPA & AttentionMath & KVAppend
	OpSDPAF32
	OpSDPAF16
	OpSDPA32F32
	OpSDPA32D32F32
	OpSDPA32F16
	OpSDPAFA2D32F32
	OpSDPAFA2D64F32
	OpSDPAFA2D128F32
	OpRMSNormF32
	OpRMSNormW16
	OpRotatePairsF32
	OpCausalAttentionF32
	OpCausalAttentionF16
	OpKVAppendF32
	OpKVAppendF16

	// Broadcast, LogicalNot, AddRowVector, Scale, Concat, SliceAxis, Clip, Where, Cast
	OpBroadcastF32
	OpBroadcastF16
	OpBroadcastRowVec4F32
	OpBroadcastRowVec4F16
	OpBroadcastCmpF32I32
	OpBroadcastCmpF16I32
	OpBroadcastI32
	OpLogicalNotI32
	OpAddRowVectorF32
	OpAddRowVectorF16
	OpAddRowVectorVec4F32
	OpAddRowVectorVec4F16
	OpScaleF32
	OpScaleF16
	OpConcatU32
	OpConcatU16
	OpSliceAxisU32
	OpSliceAxisU16
	OpClipF32
	OpClipF16
	OpWhereF32
	OpWhereF16
	OpWhereCondI32F32
	OpWhereCondI32F16
	OpWhereI32
	OpCastF32ToF16
	OpCastF16ToF32
	OpCastF32ToBF16
	OpCastBF16ToF32
	OpCastF16ToBF16
	OpCastBF16ToF16
	OpCastI32ToF32
	OpCastF32ToI32
	OpCastI32ToF16
	OpCastF16ToI32

	// Wave V2-B: Vision & Convolution Suite
	OpConv2DGemmF32
	OpConv2DGemmF32Mixed
	OpConv2DGemmF16
	OpConv2DGemmF16OutF32
	OpConv2DDirectF32
	OpConv2DDirectF32Mixed
	OpConv2DDirectF16
	OpConv2DDirectF16OutF32
	OpConvTranspose2DF32
	OpConvTranspose2DF16
	OpMaxPool2DF32
	OpMaxPool2DF16
	OpAvgPool2DF32
	OpAvgPool2DF16
	OpBatchNormF32
	OpBatchNormF16
	OpResizeNearest2DU32
	OpResizeNearest2DU16
	OpResizeBilinear2DF32
	OpResizeBilinear2DF16
	OpResizeBicubic2DF32
	OpResizeBicubic2DF16
	OpPadU32
	OpPadU16
	OpLeakyReLUF32
	OpLeakyReLUF16

	// Wave V2-C: RF-DETR Deformable Decoder & Proposal Kernels
	OpGridSample2DF32
	OpGridSample2DF16
	OpTopKStreamF32
	OpTopKStreamF16
	OpTopKFullF32
	OpTopKFullF16
	OpTopKGlobalInitF32
	OpTopKGlobalInitF16
	OpTopKGlobalStep
	OpTopKGlobalMerge
	OpTopKGlobalExtractF32
	OpTopKGlobalExtractF16
	OpGatherElements3DU32
	OpGatherElements3DU16
	OpGatherElementsNDU32
	OpGatherElementsNDU16
	OpGatherRowsU32
	OpGatherRowsU16
	OpGatherRowsF16ToF32
	OpGatherRowsBF16ToF32
	OpTileU32
	OpTileU16
	OpReduceSumLastF32
	OpReduceSumLastF16
	OpReduceSumLastI32
	OpReduceSumStridedF32
	OpReduceSumStridedF16
	OpReduceSumStridedI32
	OpReduceMinMaxLastF32
	OpReduceMinMaxLastF16
	OpReduceMinMaxStridedF32
	OpReduceMinMaxStridedF16
	OpArgMaxF32
	OpArgMaxF16
	OpSwiGLUSplitF32
	OpSwiGLUSplitF16

	// Wave V4: QuantizeDequantize & DynamicQuantize
	OpQuantizeDequantizeF32
	OpQuantizeDequantizeF16
	OpDynamicQuantizeReduce1
	OpDynamicQuantizeReduce2
	OpDynamicQuantizeApplyF32
	OpDynamicQuantizeApplyF16

	OpAddRMSNormF32
	OpAddRMSNormF32W16
	OpAddRMSNormF16
	OpAddRMSNormF16W16
	OpQKVRoPEAppendKVF32
	OpQKVRoPEAppendKVF16

	// Wave V3 Tier-B: VK_KHR_cooperative_matrix FP16->FP32 Tensor Core Kernels
	OpMatMulCoopMatF16
	OpMatMulNTCoopMatF16
	OpMatMulCoopMatF16F32
	OpMatMulNTCoopMatF16F32
	OpMatMulCoopMatF32F16F32
	OpMatMulNTCoopMatF32F16F32
	OpMatMulCoopMatV4F16
	OpMatMulNTCoopMatV4F16
	OpMatMulCoopMatV4F16F32
	OpMatMulNTCoopMatV4F16F32
	OpMatMulCoopMatV4F32F16F32
	OpMatMulNTCoopMatV4F32F16F32
	OpMatMulEpCoopMatF16
	OpMatMulNTEpCoopMatF16
	OpMatMulEpCoopMatF16F32
	OpMatMulNTEpCoopMatF16F32
	OpMatMulEpCoopMatF32F16F32
	OpMatMulNTEpCoopMatF32F16F32
	OpMatMulEpCoopMatV4F16
	OpMatMulNTEpCoopMatV4F16
	OpMatMulEpCoopMatV4F16F32
	OpMatMulNTEpCoopMatV4F16F32
	OpMatMulEpCoopMatV4F32F16F32
	OpMatMulNTEpCoopMatV4F32F16F32
	OpBatchedMatMulCoopMatF16
	OpBatchedMatMulCoopMatF16F32
	OpBatchedMatMulCoopMatF32F16F32
	OpBatchedMatMulCoopMatV4F16
	OpBatchedMatMulNTCoopMatV4F16
	OpBatchedMatMulCoopMatV4F16F32
	OpBatchedMatMulNTCoopMatV4F16F32
	OpBatchedMatMulCoopMatV4F32F16F32
	OpBatchedMatMulNTCoopMatV4F32F16F32
	OpConv2DGemmCoopMatF16
	OpConv2DGemmCoopMatF16OutF32
	OpConv2DGemmCoopMatF32F16F32
	OpSDPACoopMatD32F16
	OpSDPACoopMatD64F16
	OpSDPACoopMatF16

	// v0.46.0 W1-W4 Fused Transformer & Deformable Attention Kernels
	OpCSAddLayerNormF32
	OpCSAddLayerNormF32Mixed
	OpCSAddLayerNormF16
	OpCSAddLayerNormVec4F32
	OpCSAddLayerNormVec4F16
	OpCSAddLayerNormVec4F16W32
	OpCSResAddF32
	OpCSResAddF32Mixed
	OpCSResAddF16
	OpCSResAddVec4F32
	OpCSResAddVec4F16
	OpCSResAddVec4F16S32
	OpSplitQKVF32
	OpSplitQKVF16
	OpSplitQKVVec4F32
	OpSplitQKVVec4F16
	OpSplitQKVVec4F16B32
	OpGridSample2DWReduceF32
	OpGridSample2DWReduceF16
	OpInvSigmoidAddSigmoidF32
	OpInvSigmoidAddSigmoidF16

	opCount
)

// UseLargeMatMulTile reports whether Tier-A MatMul/BatchedMatMul/MatMulLT should
// dispatch the 64x64 (4x4/thread) kernel instead of the compact 32x32 (2x2/thread)
// kernel. Requiring m >= 64 and at least 64 64x64 workgroups prevents GPU
// workgroup starvation on small/medium shapes while preserving 64x64 throughput
// on large shapes.
func UseLargeMatMulTile(m, n, batches uint32) bool {
	if m < 64 || n == 0 || batches == 0 {
		return false
	}
	gx := uint64((n + 63) / 64)
	gy := uint64((m + 63) / 64)
	return gx*gy*uint64(batches) >= 64
}

// Option configures Runtime creation in Open.
type Option func(*openConfig)

type openConfig struct {
	forceStaging bool
	slabSize     uint64
}

// WithForceStaging forces allocations onto non-mapped DEVICE_LOCAL slabs so
// uploads and downloads exercise the discrete-GPU staging ring even on UMA hardware.
func WithForceStaging(force bool) Option {
	return func(cfg *openConfig) {
		cfg.forceStaging = force
	}
}

// WithSlabSize overrides the default 64 MiB slab size (primarily for tests).
func WithSlabSize(bytes uint64) Option {
	return func(cfg *openConfig) {
		cfg.slabSize = bytes
	}
}

// float32ToFloat16Bits converts a float32 to IEEE-754 binary16 bits (RNE).
func float32ToFloat16Bits(value float32) uint16 {
	raw := math.Float32bits(value)
	sign := uint16((raw >> 16) & 0x8000)
	exp := int((raw >> 23) & 0xff)
	mant := raw & 0x007fffff

	if exp == 0xff {
		if mant == 0 {
			return sign | 0x7c00
		}
		return sign | 0x7e00 | uint16(mant>>13)
	}
	if exp == 0 {
		return sign
	}

	halfExp := exp - 112
	if halfExp >= 31 {
		return sign | 0x7c00
	}
	if halfExp >= 1 {
		roundBit := (mant >> 13) & 1
		rounded := mant + 0x0fff + roundBit
		if rounded&0x00800000 != 0 {
			rounded = 0
			halfExp++
			if halfExp >= 31 {
				return sign | 0x7c00
			}
		}
		return sign | uint16(halfExp<<10) | uint16(rounded>>13)
	}
	if halfExp < -10 {
		return sign
	}

	sig := uint32(0x00800000) | mant
	shift := uint(14 - halfExp)
	half := uint32(1) << (shift - 1)
	mask := (uint32(1) << shift) - 1
	rem := sig & mask
	quot := sig >> shift
	if rem > half || (rem == half && (quot&1) != 0) {
		quot++
	}
	return sign | uint16(quot)
}
