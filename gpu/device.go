package gpu

import (
	"fmt"
	"math"
	"sync"
)

// OpenDefault opens a logical handle to the system's default GPU device
// (Metal when built with -tags=metal on darwin/arm64, or Vulkan when built
// with -tags=vulkan without -tags=metal).
// It returns ErrUnavailable if this build or machine cannot open a default device.
func OpenDefault() (out *Device, err error) {
	return openDefaultBackend()
}

func newDevice(runtimeBackend backend, maxBufferLength uint64) (out *Device) {
	var state deviceState
	state.backend = runtimeBackend
	state.maxBufferLength = maxBufferLength
	return &Device{state: &state}
}

// DeviceInfo describes the underlying hardware and backend capabilities of a Device.
type DeviceInfo struct {
	Backend            string // "metal", "vulkan", or "" when unavailable
	DeviceName         string // e.g., "Apple M3", "NVIDIA Tesla T4"
	DriverInfo         string // e.g., "Vulkan 1.3.280 (driver 0x...)" or "Metal"
	MaxBufferLength    uint64
	SharedMemoryBytes  uint32
	UMA                bool
	CoopMatFP16Enabled bool
	CoopMatM           uint32
	CoopMatN           uint32
	CoopMatK           uint32
}

// String returns a concise human-readable hardware summary suitable for telemetry logs.
func (info DeviceInfo) String() string {
	backendName := info.Backend
	if backendName == "" {
		backendName = "unknown"
	}
	name := info.DeviceName
	if name == "" {
		name = "unnamed"
	}
	summary := fmt.Sprintf("%s: %s", backendName, name)
	if info.CoopMatFP16Enabled {
		summary += fmt.Sprintf(" (CoopMat FP16 %dx%dx%d)", info.CoopMatM, info.CoopMatN, info.CoopMatK)
	}
	if info.UMA {
		summary += " [UMA]"
	}
	return summary
}

// Device owns a logical namespace for tensors and scopes on the default GPU device.
// Copies of a Device handle refer to the same namespace and lifetime.
type Device struct {
	state *deviceState
}

// Info returns a read-only snapshot of the underlying hardware and backend capabilities.
// It returns a zero DeviceInfo if the Device handle is nil.
func (d *Device) Info() DeviceInfo {
	if d == nil || d.state == nil || d.state.backend == nil {
		return DeviceInfo{}
	}
	info := d.state.backend.info()
	if info.MaxBufferLength == 0 {
		info.MaxBufferLength = d.state.maxBufferLength
	}
	return info
}

// BackendName returns the active backend identifier ("metal", "vulkan", or "").
func (d *Device) BackendName() string {
	return d.Info().Backend
}

// DeviceDescription returns a concise human-readable description of the active device.
func (d *Device) DeviceDescription() string {
	return d.Info().String()
}

type deviceState struct {
	mutex           sync.Mutex // Owns tensor leases and child lifetimes.
	backend         backend
	maxBufferLength uint64
	children        int
	closed          bool
	leaseMapsPool   []map[*tensorStorage]tensorAccess
	viewChunksPool  [][]tensorHandle
}

// NewFloat32 allocates an uninitialized contiguous row-major FP32 tensor.
// Its shape is copied and must contain at least one positive dimension.
func (d *Device) NewFloat32(shape []int64) (out *Tensor, err error) {
	return d.NewTensorWithDType(shape, Float32)
}

// NewInt32 allocates an uninitialized contiguous row-major Int32 tensor.
// Its shape is copied and must contain at least one positive dimension.
func (d *Device) NewInt32(shape []int64) (out *Tensor, err error) {
	return d.NewTensorWithDType(shape, Int32)
}

// NewTensorWithDType allocates an uninitialized contiguous row-major tensor
// with the requested element storage DType. Its shape is copied and must
// contain at least one positive dimension.
func (d *Device) NewTensorWithDType(shape []int64, dtype DType) (out *Tensor, err error) {
	if d == nil || d.state == nil {
		return nil, ErrClosed
	}

	var state = d.state
	state.mutex.Lock()
	defer state.mutex.Unlock()
	if state.closed {
		return nil, ErrClosed
	}

	var (
		count  uint64
		bytes  uint64
		buffer allocation
	)
	if count, bytes, err = tensorLayout(shape, dtype, state.maxBufferLength); err != nil {
		return nil, err
	}
	if buffer, err = state.backend.newBuffer(count, bytes, dtype); err != nil {
		return nil, fmt.Errorf("gpu: allocate %s tensor: %w", dtype, err)
	}
	state.children++
	return newTensor(state, dtype, shape, count, bytes, buffer), nil
}

// NewScope creates an independent command scope owned by the device.
func (d *Device) NewScope() (out *Scope, err error) {
	if d == nil || d.state == nil {
		return nil, ErrClosed
	}

	var state = d.state
	state.mutex.Lock()
	defer state.mutex.Unlock()
	if state.closed {
		return nil, ErrClosed
	}

	var commands commandBuffer
	if commands, err = state.backend.newScope(); err != nil {
		return nil, fmt.Errorf("gpu: create scope: %w", err)
	}
	state.children++
	return newScope(state, commands), nil
}

// Close closes the logical handle. It returns ErrBusy while any children remain.
func (d *Device) Close() (err error) {
	if d == nil || d.state == nil {
		return nil
	}

	var state = d.state
	state.mutex.Lock()
	defer state.mutex.Unlock()
	if state.children != 0 {
		return ErrBusy
	}
	state.closed = true
	return nil
}

func float32Count(shape []int64, maxBufferLength uint64) (count uint64, err error) {
	count, _, err = tensorLayout(shape, Float32, maxBufferLength)
	return count, err
}

func tensorLayout(shape []int64, dtype DType, maxBufferLength uint64) (count, bytes uint64, err error) {
	if !dtype.Valid() {
		return 0, 0, fmt.Errorf("%w: unsupported tensor dtype %d", ErrInvalid, dtype)
	}
	if len(shape) == 0 {
		return 0, 0, fmt.Errorf("%w: tensor rank must be positive", ErrInvalid)
	}

	if dtype.IsQuantized() {
		if len(shape) != 2 {
			return 0, 0, fmt.Errorf("%w: %s tensor must be rank-two [N, K]", ErrInvalid, dtype)
		}
		if shape[0] <= 0 || shape[1] <= 0 {
			return 0, 0, fmt.Errorf("%w: %s tensor dimensions must be positive", ErrInvalid, dtype)
		}
		var blockSize = dtype.BlockSize()
		if shape[1]%int64(blockSize) != 0 {
			return 0, 0, fmt.Errorf("%w: %s inner dimension %d must be a multiple of %d", ErrInvalid, dtype, shape[1], blockSize)
		}
		var (
			rows       = uint64(shape[0])
			cols       = uint64(shape[1])
			blockBytes = dtype.BlockBytes()
			maxBytes   = min(uint64(math.MaxInt), maxBufferLength)
			blockLimit = maxBytes / blockBytes
		)
		if rows > math.MaxUint64/cols {
			return 0, 0, fmt.Errorf("%w: %s tensor element count overflows", ErrInvalid, dtype)
		}
		var blocksPerRow = cols / blockSize
		if rows > blockLimit/blocksPerRow {
			return 0, 0, fmt.Errorf("%w: %s tensor exceeds the host or device buffer length limit", ErrInvalid, dtype)
		}
		count = rows * cols
		bytes = rows * blocksPerRow * blockBytes
		return count, bytes, nil
	}

	var (
		elemBytes = dtype.Bytes()
		limit     = min(uint64(math.MaxInt), maxBufferLength) / elemBytes
	)
	count = 1
	for axis, dimension := range shape {
		if dimension <= 0 {
			return 0, 0, fmt.Errorf("%w: tensor dimension %d must be positive", ErrInvalid, axis)
		}
		if count > limit/uint64(dimension) {
			return 0, 0, fmt.Errorf("%w: %s tensor exceeds the host or device buffer length limit", ErrInvalid, dtype)
		}
		count *= uint64(dimension)
	}

	bytes = count * elemBytes
	return count, bytes, nil
}
