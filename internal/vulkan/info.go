package vulkan

import "fmt"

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
	HasFloat16                      bool
	Has16BitStorage                 bool
	HasCooperativeMatrix            bool
	IsUMA                           bool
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

// Op identifies a compiled SPIR-V compute pipeline in Wave V1.
type Op uint8

const (
	OpFill Op = iota
	OpAdd
	OpSub
	OpMul
	OpDiv
	OpSwiGLU
	OpReLU
	OpSigmoid
	OpGELU
	OpGELUTanh
	OpErf
	OpExp
	OpSqrt
	OpSiLU
	OpTanh
	OpAbs
	OpSin
	OpCos
	OpMatMul
	OpMatMulNT
	opCount
)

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
