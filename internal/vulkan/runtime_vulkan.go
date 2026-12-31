//go:build cgo && vulkan && !purego && (linux || darwin)

package vulkan

/*
#cgo linux LDFLAGS: -ldl
#include <stdlib.h>
#include "vk_runtime.h"
*/
import "C"

import (
	"encoding/binary"
	"fmt"
	"math"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/GopherML/neuralnetwork/internal/device"
)

const (
	errBufLen            = 512
	maxBindings          = 8
	maxPushConstantBytes = 128
	transferSlotCount    = int(C.NN_VK_TRANSFER_SLOTS)
	maxPooledScopes      = 16
)

type transferSlotState struct {
	chunk  C.uint64_t
	errBuf [errBufLen]C.char
}

// scopeCGoScratch holds pure value-type arrays passed across CGo boundaries.
// Keeping it in a separate pointer-free allocation satisfies CGo's pointer
// checking rules (no Go pointers in the pointed-to Go object) while giving
// zero-allocation steady-state dispatches and pooled scopes.
type scopeCGoScratch struct {
	cBufs    [maxBindings]C.uint64_t
	cOffsets [maxBindings]C.uint64_t
	cRanges  [maxBindings]C.uint64_t
	pushBuf  [maxPushConstantBytes]byte
	errBuf   [errBufLen]C.char
}

var (
	defaultOnce    sync.Once
	defaultRuntime *Runtime
	defaultErr     error
)

// DefaultRuntime returns the lazily initialized process-wide Vulkan Runtime.
func DefaultRuntime() (*Runtime, error) {
	defaultOnce.Do(func() {
		defaultRuntime, defaultErr = Open()
	})
	return defaultRuntime, defaultErr
}

// Runtime owns a dynamic Vulkan instance, logical device, compute queue,
// slab sub-allocator, bounded concurrent PCIe transfer pool, pooled command
// scopes, and lock-free compiled SPIR-V pipeline cache.
type Runtime struct {
	mu             sync.Mutex
	scopePoolMu    sync.Mutex
	ctx            *C.nn_vk_context
	info           DeviceInfo
	hasCoopMatFP16 bool
	coopM          uint32
	coopN          uint32
	coopK          uint32
	allocator      *slabAllocator
	pipelines      [opCount]atomic.Uint64
	closed         atomic.Bool

	transferSlots  chan uint32
	transferStates [transferSlotCount]*transferSlotState
	freeScopes     []*Scope

	liveBuffers       int
	liveBufferBytes   uint64
	liveScopes        atomic.Int64
	submittedCommands atomic.Uint64
	completedCommands atomic.Uint64
	stagingUploads    atomic.Uint64
	stagingDownloads  atomic.Uint64
	directUploads     atomic.Uint64
	directDownloads   atomic.Uint64
}

// Open dynamically loads libvulkan, negotiates a headless compute device,
// and returns an initialized Runtime.
func Open(opts ...Option) (*Runtime, error) {
	var cfg openConfig
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}

	var (
		cCtx        *C.nn_vk_context
		cInfo       C.nn_vk_device_info
		unavailable C.int
		errBuf      [errBufLen]C.char
	)
	rc := C.nn_vk_open(&cCtx, &cInfo, &unavailable, &errBuf[0], errBufLen)
	if rc != 0 {
		msg := C.GoString(&errBuf[0])
		if unavailable != 0 {
			return nil, fmt.Errorf("%w: %s", ErrBackendUnavailable, msg)
		}
		return nil, fmt.Errorf("vulkan: open failed: %s", msg)
	}

	var coopProps []CooperativeMatrixProperty
	if n := int(cInfo.coopMatPropCount); n > 0 {
		if n > len(cInfo.coopMatProps) {
			n = len(cInfo.coopMatProps)
		}
		coopProps = make([]CooperativeMatrixProperty, n)
		for i := 0; i < n; i++ {
			p := cInfo.coopMatProps[i]
			coopProps[i] = CooperativeMatrixProperty{
				MSize:                  uint32(p.mSize),
				NSize:                  uint32(p.nSize),
				KSize:                  uint32(p.kSize),
				AType:                  ComponentType(p.aType),
				BType:                  ComponentType(p.bType),
				CType:                  ComponentType(p.cType),
				ResultType:             ComponentType(p.resultType),
				SaturatingAccumulation: p.saturatingAccumulation != 0,
				Scope:                  CoopMatScope(p.scope),
			}
		}
	}

	info := DeviceInfo{
		Name:                            C.GoString(&cInfo.deviceName[0]),
		VendorID:                        uint32(cInfo.vendorID),
		DeviceID:                        uint32(cInfo.deviceID),
		DeviceType:                      DeviceType(cInfo.deviceType),
		APIVersion:                      uint32(cInfo.apiVersion),
		DriverVersion:                   uint32(cInfo.driverVersion),
		MaxComputeSharedMemorySize:      uint32(cInfo.maxComputeSharedMemorySize),
		MaxMemoryAllocationCount:        uint32(cInfo.maxMemoryAllocationCount),
		MaxStorageBufferRange:           uint32(cInfo.maxStorageBufferRange),
		MinStorageBufferOffsetAlignment: uint64(cInfo.minStorageBufferOffsetAlignment),
		SubgroupSize:                    uint32(cInfo.subgroupSize),
		HasSubgroupShuffle:              cInfo.hasSubgroupShuffle != 0,
		HasFloat16:                      cInfo.hasFloat16 != 0,
		Has16BitStorage:                 cInfo.has16BitStorage != 0,
		HasCooperativeMatrix:            cInfo.hasCooperativeMatrix != 0,
		IsUMA:                           cInfo.isUMA != 0,
		CooperativeMatrixProperties:     coopProps,
	}

	coopM, coopN, coopK, hasCoopMatFP16 := SelectCoopMatFP16Tile(info)

	r := &Runtime{
		ctx:            cCtx,
		info:           info,
		hasCoopMatFP16: hasCoopMatFP16,
		coopM:          coopM,
		coopN:          coopN,
		coopK:          coopK,
		transferSlots:  make(chan uint32, transferSlotCount),
		freeScopes:     make([]*Scope, 0, maxPooledScopes),
	}
	for i := 0; i < transferSlotCount; i++ {
		r.transferStates[i] = &transferSlotState{}
		r.transferSlots <- uint32(i)
	}

	hostMap := info.IsUMA && !cfg.forceStaging
	r.allocator = newSlabAllocator(
		info.MinStorageBufferOffsetAlignment,
		info.MaxStorageBufferRange,
		cfg.slabSize,
		hostMap,
		r.allocSlabLocked,
		r.freeSlabLocked,
	)
	return r, nil
}

func (r *Runtime) allocSlabLocked(size uint64, hostMap bool) (uint64, uint64, unsafe.Pointer, uint64, error) {
	var (
		cBuf       C.uint64_t
		cMem       C.uint64_t
		cMapped    unsafe.Pointer
		cAllocSize C.uint64_t
		errBuf     [errBufLen]C.char
		cHostMap   C.int
	)
	if hostMap {
		cHostMap = 1
	}
	rc := C.nn_vk_alloc_slab(r.ctx, C.uint64_t(size), cHostMap, &cBuf, &cMem, &cMapped, &cAllocSize, &errBuf[0], errBufLen)
	if rc != 0 {
		return 0, 0, nil, 0, fmt.Errorf("vulkan: %s", C.GoString(&errBuf[0]))
	}
	return uint64(cBuf), uint64(cMem), cMapped, uint64(cAllocSize), nil
}

func (r *Runtime) freeSlabLocked(buffer, memory uint64, wasMapped bool) {
	var cMapped C.int
	if wasMapped {
		cMapped = 1
	}
	C.nn_vk_free_slab(r.ctx, C.uint64_t(buffer), C.uint64_t(memory), cMapped)
}

// DeviceInfo returns the probed physical device capabilities.
func (r *Runtime) DeviceInfo() DeviceInfo {
	if r == nil {
		return DeviceInfo{}
	}
	return r.info
}

// CoopMatFP16Tile reports the selected Tier-B VK_KHR_cooperative_matrix FP16
// tile dimensions (M, N, K) and whether the Tier-B CoopMat path is active.
func (r *Runtime) CoopMatFP16Tile() (m, n, k uint32, ok bool) {
	if r == nil || !r.hasCoopMatFP16 {
		return 0, 0, 0, false
	}
	return r.coopM, r.coopN, r.coopK, true
}

// MaxBufferLength returns the maximum usable storage buffer byte length.
func (r *Runtime) MaxBufferLength() uint64 {
	if r == nil || r.info.MaxStorageBufferRange == 0 {
		return 256 << 20
	}
	return uint64(r.info.MaxStorageBufferRange)
}

// ResourceSnapshot returns a point-in-time snapshot of live runtime counters.
func (r *Runtime) ResourceSnapshot() ResourceSnapshot {
	if r == nil {
		return ResourceSnapshot{}
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	var slabCount int
	var slabBytes uint64
	if r.allocator != nil {
		slabCount = len(r.allocator.slabs)
		slabBytes = r.allocator.totalBytes
	}
	return ResourceSnapshot{
		SlabCount:         slabCount,
		SlabBytes:         slabBytes,
		LiveBuffers:       r.liveBuffers,
		LiveBufferBytes:   r.liveBufferBytes,
		LiveScopes:        int(r.liveScopes.Load()),
		SubmittedCommands: r.submittedCommands.Load(),
		CompletedCommands: r.completedCommands.Load(),
		StagingUploads:    r.stagingUploads.Load(),
		StagingDownloads:  r.stagingDownloads.Load(),
		DirectUploads:     r.directUploads.Load(),
		DirectDownloads:   r.directDownloads.Load(),
	}
}

// Close destroys all pooled scopes, slabs, pipelines, and the Vulkan device/instance.
func (r *Runtime) Close() error {
	if r == nil {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closed.Swap(true) {
		return nil
	}

	// Drain all transfer slots so no concurrent staging upload/download is in flight.
	if r.transferSlots != nil {
		for i := 0; i < transferSlotCount; i++ {
			<-r.transferSlots
		}
	}

	// Destroy all pooled scopes.
	r.scopePoolMu.Lock()
	for i, s := range r.freeScopes {
		if s != nil && s.cScope != nil {
			C.nn_vk_scope_destroy(r.ctx, s.cScope)
			s.cScope = nil
		}
		r.freeScopes[i] = nil
	}
	r.freeScopes = nil
	r.scopePoolMu.Unlock()

	for i := range r.pipelines {
		if p := r.pipelines[i].Swap(0); p != 0 {
			C.nn_vk_destroy_pipeline(r.ctx, C.uint64_t(p))
		}
	}
	if r.allocator != nil {
		r.allocator.destroyAll()
	}
	C.nn_vk_close(r.ctx)
	r.ctx = nil
	return nil
}

func (r *Runtime) pipelineFor(op Op) (uint64, uint32, error) {
	if op >= opCount {
		return 0, 0, fmt.Errorf("%w: unknown op %d", ErrInvalid, op)
	}
	if r.closed.Load() {
		return 0, 0, ErrClosed
	}
	if p := r.pipelines[op].Load(); p != 0 {
		return p, shaderSpecs[op].bindings, nil
	}
	return r.compilePipelineSlow(op)
}

func (r *Runtime) compilePipelineSlow(op Op) (uint64, uint32, error) {
	spec := shaderSpecs[op]

	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closed.Load() || r.ctx == nil {
		return 0, 0, ErrClosed
	}
	if spec.needsCoopMatFP16 && !r.hasCoopMatFP16 {
		return 0, 0, fmt.Errorf("%w: shader %s requires VK_KHR_cooperative_matrix FP16 support", ErrUnsupported, spec.file)
	}
	if spec.needs16Bit && !r.info.Has16BitStorage {
		return 0, 0, fmt.Errorf("%w: shader %s requires 16-bit storage buffer support", ErrUnsupported, spec.file)
	}
	if p := r.pipelines[op].Load(); p != 0 {
		return p, spec.bindings, nil
	}

	spv, err := shaderFS.ReadFile(spec.file)
	if err != nil {
		return 0, 0, fmt.Errorf("vulkan: read embedded shader %s: %w", spec.file, err)
	}
	if len(spv) == 0 {
		return 0, 0, fmt.Errorf("vulkan: empty embedded shader %s", spec.file)
	}

	var (
		cPipe  C.uint64_t
		errBuf [errBufLen]C.char
		rc     C.int
	)
	if spec.needsCoopMatFP16 {
		specVals := [3]C.uint32_t{
			C.uint32_t(r.coopM),
			C.uint32_t(r.coopN),
			C.uint32_t(r.coopK),
		}
		rc = C.nn_vk_create_pipeline_spec(
			r.ctx,
			C.uint32_t(spec.bindings),
			(*C.uint8_t)(unsafe.Pointer(&spv[0])),
			C.size_t(len(spv)),
			&specVals[0],
			3,
			&cPipe,
			&errBuf[0],
			errBufLen,
		)
	} else {
		rc = C.nn_vk_create_pipeline(
			r.ctx,
			C.uint32_t(spec.bindings),
			(*C.uint8_t)(unsafe.Pointer(&spv[0])),
			C.size_t(len(spv)),
			&cPipe,
			&errBuf[0],
			errBufLen,
		)
	}
	if rc != 0 {
		return 0, 0, fmt.Errorf("vulkan: compile %s: %s", spec.file, C.GoString(&errBuf[0]))
	}
	r.pipelines[op].Store(uint64(cPipe))
	return uint64(cPipe), spec.bindings, nil
}

// Buffer is a sub-allocated GPU storage buffer slice backed by a pooled VkBuffer slab.
type Buffer struct {
	mu          sync.Mutex
	runtime     *Runtime
	slab        *memorySlab
	offset      uint64
	alignedSize uint64
	byteSize    uint64
	count       uint64
	released    bool
}

// NewBuffer allocates a Float32 buffer with count elements.
func (r *Runtime) NewBuffer(count uint64) (*Buffer, error) {
	if count == 0 || count > math.MaxUint64/4 {
		return nil, fmt.Errorf("%w: invalid float32 element count %d", ErrInvalid, count)
	}
	return r.newBuffer(count, count*4)
}

// NewByteBuffer allocates a raw byte buffer with byteSize bytes.
func (r *Runtime) NewByteBuffer(byteSize uint64) (*Buffer, error) {
	if byteSize == 0 {
		return nil, fmt.Errorf("%w: buffer byte size must be positive", ErrInvalid)
	}
	return r.newBuffer(byteSize/4, byteSize)
}

func (r *Runtime) newBuffer(count, byteSize uint64) (*Buffer, error) {
	if r == nil {
		return nil, ErrClosed
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closed.Load() || r.ctx == nil {
		return nil, ErrClosed
	}

	slab, offset, alignedSize, err := r.allocator.alloc(byteSize)
	if err != nil {
		return nil, err
	}
	r.liveBuffers++
	r.liveBufferBytes += byteSize
	return &Buffer{
		runtime:     r,
		slab:        slab,
		offset:      offset,
		alignedSize: alignedSize,
		byteSize:    byteSize,
		count:       count,
	}, nil
}

// ByteSize returns the logical byte size of the buffer.
func (b *Buffer) ByteSize() uint64 {
	if b == nil {
		return 0
	}
	return b.byteSize
}

// Count returns the logical Float32 element count of the buffer.
func (b *Buffer) Count() uint64 {
	if b == nil {
		return 0
	}
	return b.count
}

// Offset returns the byte offset of this buffer inside its backing VkBuffer slab.
func (b *Buffer) Offset() uint64 {
	if b == nil {
		return 0
	}
	return b.offset
}

// UsesStaging reports whether host transfers go through the staging ring.
func (b *Buffer) UsesStaging() bool {
	if b == nil || b.slab == nil {
		return false
	}
	return b.slab.mapped == nil
}

// Upload copies float32 values from host memory to the GPU buffer.
func (b *Buffer) Upload(values []float32) error {
	if uint64(len(values))*4 != b.byteSize {
		return fmt.Errorf("%w: upload float32 length %d (%d bytes) != buffer %d bytes", ErrInvalid, len(values), len(values)*4, b.byteSize)
	}
	if len(values) == 0 {
		return nil
	}
	raw := unsafe.Slice((*byte)(unsafe.Pointer(&values[0])), len(values)*4)
	return b.UploadBytes(raw)
}

// Download copies float32 values from the GPU buffer to host memory.
func (b *Buffer) Download(dst []float32) error {
	if uint64(len(dst))*4 != b.byteSize {
		return fmt.Errorf("%w: download float32 length %d (%d bytes) != buffer %d bytes", ErrInvalid, len(dst), len(dst)*4, b.byteSize)
	}
	if len(dst) == 0 {
		return nil
	}
	raw := unsafe.Slice((*byte)(unsafe.Pointer(&dst[0])), len(dst)*4)
	return b.DownloadBytes(raw)
}

// UploadUint16 copies uint16 values from host memory to the GPU buffer.
func (b *Buffer) UploadUint16(values []uint16) error {
	if uint64(len(values))*2 != b.byteSize {
		return fmt.Errorf("%w: upload uint16 length %d (%d bytes) != buffer %d bytes", ErrInvalid, len(values), len(values)*2, b.byteSize)
	}
	if len(values) == 0 {
		return nil
	}
	raw := unsafe.Slice((*byte)(unsafe.Pointer(&values[0])), len(values)*2)
	return b.UploadBytes(raw)
}

// DownloadUint16 copies uint16 values from the GPU buffer to host memory.
func (b *Buffer) DownloadUint16(dst []uint16) error {
	if uint64(len(dst))*2 != b.byteSize {
		return fmt.Errorf("%w: download uint16 length %d (%d bytes) != buffer %d bytes", ErrInvalid, len(dst), len(dst)*2, b.byteSize)
	}
	if len(dst) == 0 {
		return nil
	}
	raw := unsafe.Slice((*byte)(unsafe.Pointer(&dst[0])), len(dst)*2)
	return b.DownloadBytes(raw)
}

// UploadBytes copies raw bytes from host memory to the GPU buffer.
func (b *Buffer) UploadBytes(values []byte) error {
	if b == nil {
		return ErrClosed
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.released || b.slab == nil {
		return ErrClosed
	}
	if uint64(len(values)) != b.byteSize {
		return fmt.Errorf("%w: upload bytes length %d != buffer %d", ErrInvalid, len(values), b.byteSize)
	}
	if len(values) == 0 {
		return nil
	}

	r := b.runtime
	if r.closed.Load() {
		return ErrClosed
	}
	if b.slab.mapped != nil {
		dst := unsafe.Slice((*byte)(unsafe.Add(b.slab.mapped, b.offset)), b.byteSize)
		copy(dst, values)
		r.directUploads.Add(1)
		return nil
	}

	slotIdx := <-r.transferSlots
	defer func() { r.transferSlots <- slotIdx }()
	if r.closed.Load() {
		return ErrClosed
	}
	st := r.transferStates[slotIdx]

	total := uint64(len(values))
	var copied uint64
	for copied < total {
		remaining := total - copied
		rc := C.nn_vk_transfer_upload_record(
			r.ctx,
			C.uint32_t(slotIdx),
			C.uint64_t(b.slab.buffer),
			C.uint64_t(b.offset+copied),
			unsafe.Pointer(&values[copied]),
			C.uint64_t(remaining),
			&st.chunk,
			&st.errBuf[0],
			errBufLen,
		)
		if rc != 0 {
			return fmt.Errorf("vulkan: staging upload record: %s", C.GoString(&st.errBuf[0]))
		}

		rc = C.nn_vk_transfer_submit(r.ctx, C.uint32_t(slotIdx), &st.errBuf[0], errBufLen)
		if rc != 0 {
			return fmt.Errorf("vulkan: staging upload submit: %s", C.GoString(&st.errBuf[0]))
		}

		rc = C.nn_vk_transfer_wait(r.ctx, C.uint32_t(slotIdx), &st.errBuf[0], errBufLen)
		if rc != 0 {
			return fmt.Errorf("vulkan: staging upload wait: %s", C.GoString(&st.errBuf[0]))
		}
		copied += uint64(st.chunk)
	}
	r.stagingUploads.Add(1)
	return nil
}

// DownloadBytes copies raw bytes from the GPU buffer to host memory.
func (b *Buffer) DownloadBytes(dst []byte) error {
	if b == nil {
		return ErrClosed
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.released || b.slab == nil {
		return ErrClosed
	}
	if uint64(len(dst)) != b.byteSize {
		return fmt.Errorf("%w: download bytes length %d != buffer %d", ErrInvalid, len(dst), b.byteSize)
	}
	if len(dst) == 0 {
		return nil
	}

	r := b.runtime
	if r.closed.Load() {
		return ErrClosed
	}
	if b.slab.mapped != nil {
		src := unsafe.Slice((*byte)(unsafe.Add(b.slab.mapped, b.offset)), b.byteSize)
		copy(dst, src)
		r.directDownloads.Add(1)
		return nil
	}

	slotIdx := <-r.transferSlots
	defer func() { r.transferSlots <- slotIdx }()
	if r.closed.Load() {
		return ErrClosed
	}
	st := r.transferStates[slotIdx]

	total := uint64(len(dst))
	var copied uint64
	for copied < total {
		remaining := total - copied
		rc := C.nn_vk_transfer_download_record(
			r.ctx,
			C.uint32_t(slotIdx),
			C.uint64_t(b.slab.buffer),
			C.uint64_t(b.offset+copied),
			C.uint64_t(remaining),
			&st.chunk,
			&st.errBuf[0],
			errBufLen,
		)
		if rc != 0 {
			return fmt.Errorf("vulkan: staging download record: %s", C.GoString(&st.errBuf[0]))
		}

		rc = C.nn_vk_transfer_submit(r.ctx, C.uint32_t(slotIdx), &st.errBuf[0], errBufLen)
		if rc != 0 {
			return fmt.Errorf("vulkan: staging download submit: %s", C.GoString(&st.errBuf[0]))
		}

		rc = C.nn_vk_transfer_download_wait_copy(
			r.ctx,
			C.uint32_t(slotIdx),
			unsafe.Pointer(&dst[copied]),
			st.chunk,
			&st.errBuf[0],
			errBufLen,
		)
		if rc != 0 {
			return fmt.Errorf("vulkan: staging download wait: %s", C.GoString(&st.errBuf[0]))
		}
		copied += uint64(st.chunk)
	}
	r.stagingDownloads.Add(1)
	return nil
}

// Release returns the buffer's sub-allocated span to its backing slab.
func (b *Buffer) Release() {
	if b == nil {
		return
	}
	b.mu.Lock()
	if b.released {
		b.mu.Unlock()
		return
	}
	b.released = true
	slab := b.slab
	offset := b.offset
	alignedSize := b.alignedSize
	byteSize := b.byteSize
	r := b.runtime
	b.slab = nil
	b.mu.Unlock()

	if r != nil {
		r.mu.Lock()
		if !r.closed.Load() && r.allocator != nil {
			r.allocator.free(slab, offset, alignedSize)
		}
		r.liveBuffers--
		r.liveBufferBytes -= byteSize
		r.mu.Unlock()
	}
}

// Scope records compute dispatches and buffer copies into a single VkCommandBuffer,
// submits once on Commit, and synchronizes via a VkFence on Wait.
type Scope struct {
	mu        sync.Mutex
	runtime   *Runtime
	cScope    *C.nn_vk_scope
	cgo       *scopeCGoScratch
	scratch   []*Buffer
	committed bool
	waited    bool
	released  bool
}

func (s *Scope) addScratch(buf *Buffer) {
	s.mu.Lock()
	s.scratch = append(s.scratch, buf)
	s.mu.Unlock()
}

func grid2D(totalGroups uint32) (gx, gy uint32) {
	const maxDim = 65535
	if totalGroups <= maxDim {
		return totalGroups, 1
	}
	return maxDim, (totalGroups + maxDim - 1) / maxDim
}

func nextPow2U32(v uint32) uint32 {
	if v <= 1 {
		return 1
	}
	v--
	v |= v >> 1
	v |= v >> 2
	v |= v >> 4
	v |= v >> 8
	v |= v >> 16
	return v + 1
}

// NewScope returns a single-command-buffer recording scope, reusing a pooled
// reset scope when available for zero-allocation steady-state execution.
func (r *Runtime) NewScope() (*Scope, error) {
	if r == nil || r.closed.Load() {
		return nil, ErrClosed
	}

	r.scopePoolMu.Lock()
	if n := len(r.freeScopes); n > 0 {
		s := r.freeScopes[n-1]
		r.freeScopes[n-1] = nil
		r.freeScopes = r.freeScopes[:n-1]
		r.scopePoolMu.Unlock()
		if r.closed.Load() {
			C.nn_vk_scope_destroy(r.ctx, s.cScope)
			s.cScope = nil
			return nil, ErrClosed
		}
		r.liveScopes.Add(1)
		return s, nil
	}
	r.scopePoolMu.Unlock()

	r.mu.Lock()
	if r.closed.Load() || r.ctx == nil {
		r.mu.Unlock()
		return nil, ErrClosed
	}
	var cScope *C.nn_vk_scope
	cgoScratch := &scopeCGoScratch{}
	rc := C.nn_vk_scope_create(r.ctx, &cScope, &cgoScratch.errBuf[0], errBufLen)
	if rc != 0 {
		msg := C.GoString(&cgoScratch.errBuf[0])
		r.mu.Unlock()
		return nil, fmt.Errorf("vulkan: create scope: %s", msg)
	}
	r.mu.Unlock()
	r.liveScopes.Add(1)
	return &Scope{
		runtime: r,
		cScope:  cScope,
		cgo:     cgoScratch,
	}, nil
}

// EncodeFill records an FP32 scalar fill dispatch.
func (s *Scope) EncodeFill(dst *Buffer, value float32) error {
	if dst == nil {
		return fmt.Errorf("%w: nil destination buffer", ErrInvalid)
	}
	count := uint32(dst.byteSize / 4)
	if count == 0 {
		return nil
	}
	var push [8]byte
	binary.LittleEndian.PutUint32(push[0:4], count)
	binary.LittleEndian.PutUint32(push[4:8], math.Float32bits(value))
	groups := (count + 255) / 256
	return s.dispatch(OpFill, []*Buffer{dst}, push[:], groups, 1, 1)
}

// EncodeFillFloat16 records an FP16 scalar fill dispatch.
func (s *Scope) EncodeFillFloat16(dst *Buffer, value float32) error {
	if dst == nil {
		return fmt.Errorf("%w: nil destination buffer", ErrInvalid)
	}
	count := uint32(dst.byteSize / 2)
	if count == 0 {
		return nil
	}
	var push [8]byte
	binary.LittleEndian.PutUint32(push[0:4], count)
	binary.LittleEndian.PutUint32(push[4:8], uint32(float32ToFloat16Bits(value)))
	groups := (count + 255) / 256
	return s.dispatch(OpFillF16, []*Buffer{dst}, push[:], groups, 1, 1)
}

// EncodeFillInt32 records an Int32 scalar fill dispatch.
func (s *Scope) EncodeFillInt32(dst *Buffer, value int32) error {
	if dst == nil {
		return fmt.Errorf("%w: nil destination buffer", ErrInvalid)
	}
	count := uint32(dst.byteSize / 4)
	if count == 0 {
		return nil
	}
	var push [8]byte
	binary.LittleEndian.PutUint32(push[0:4], count)
	binary.LittleEndian.PutUint32(push[4:8], uint32(value))
	groups := (count + 255) / 256
	return s.dispatch(OpFill, []*Buffer{dst}, push[:], groups, 1, 1)
}

// EncodeCopy records a device-to-device VkBuffer copy.
func (s *Scope) EncodeCopy(src, dst *Buffer) error {
	if src == nil || dst == nil {
		return fmt.Errorf("%w: nil copy buffer", ErrInvalid)
	}
	if src.byteSize != dst.byteSize {
		return fmt.Errorf("%w: copy size mismatch %d != %d", ErrInvalid, src.byteSize, dst.byteSize)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.released || s.cScope == nil {
		return ErrClosed
	}
	if s.committed {
		return fmt.Errorf("%w: scope already committed", ErrInvalid)
	}
	if src.slab == nil || dst.slab == nil {
		return ErrClosed
	}

	rc := C.nn_vk_scope_copy(
		s.runtime.ctx,
		s.cScope,
		C.uint64_t(src.slab.buffer),
		C.uint64_t(src.offset),
		C.uint64_t(dst.slab.buffer),
		C.uint64_t(dst.offset),
		C.uint64_t(src.byteSize),
		&s.cgo.errBuf[0],
		errBufLen,
	)
	if rc != 0 {
		return fmt.Errorf("vulkan: copy: %s", C.GoString(&s.cgo.errBuf[0]))
	}
	return nil
}

// EncodeElementwise records a unary or binary FP32 or FP16 elementwise dispatch.
func (s *Scope) EncodeElementwise(left, right, dst *Buffer, op Op) error {
	if left == nil || dst == nil {
		return fmt.Errorf("%w: nil elementwise buffer", ErrInvalid)
	}
	if op >= opCount {
		return fmt.Errorf("%w: unknown op %d", ErrInvalid, op)
	}
	elemBytes := uint64(4)
	if shaderSpecs[op].needs16Bit {
		elemBytes = 2
	}
	count := uint32(dst.byteSize / elemBytes)
	if count == 0 {
		return nil
	}

	var bufs []*Buffer
	if right != nil {
		bufs = []*Buffer{left, right, dst}
	} else {
		bufs = []*Buffer{left, dst}
	}

	// Vectorized 4xFP32 (vec4 = 16 bytes/thread) fast-path for hot ViT FP32 elementwise ops.
	if elemBytes == 4 && count%4 == 0 {
		var vecOp Op
		switch op {
		case OpAdd:
			vecOp = OpAddVec4
		case OpMul:
			vecOp = OpMulVec4
		case OpGELU:
			vecOp = OpGELUVec4
		case OpGELUTanh:
			vecOp = OpGELUTanhVec4
		case OpErf:
			vecOp = OpErfVec4
		}
		if vecOp != 0 {
			countVec := count / 4
			groups := (countVec + 255) / 256
			if groups <= 65535 {
				var push [4]byte
				binary.LittleEndian.PutUint32(push[0:4], countVec)
				return s.dispatch(vecOp, bufs, push[:], groups, 1, 1)
			}
		}
	}

	// Packed 4xFP16 (uvec2 = 8 bytes/thread) fast-path for hot ViT FP16 elementwise ops.
	if elemBytes == 2 && count%4 == 0 {
		var vecOp Op
		switch op {
		case OpAddF16:
			vecOp = OpAddF16Vec4
		case OpMulF16:
			vecOp = OpMulF16Vec4
		case OpGELUF16:
			vecOp = OpGELUF16Vec4
		case OpGELUTanhF16:
			vecOp = OpGELUTanhF16Vec4
		case OpErfF16:
			vecOp = OpErfF16Vec4
		}
		if vecOp != 0 {
			countVec := count / 4
			groups := (countVec + 255) / 256
			if groups <= 65535 {
				var push [4]byte
				binary.LittleEndian.PutUint32(push[0:4], countVec)
				return s.dispatch(vecOp, bufs, push[:], groups, 1, 1)
			}
		}
	}

	var push [4]byte
	binary.LittleEndian.PutUint32(push[0:4], count)
	groups := (count + 255) / 256
	return s.dispatch(op, bufs, push[:], groups, 1, 1)
}

// EncodeMatMul records a tiled FP32 matrix multiplication dispatch.
// When transposeB is false: C[M,N] = A[M,K] * B[K,N].
// When transposeB is true:  C[M,N] = A[M,K] * B[N,K]^T.
func (s *Scope) EncodeMatMul(left, right, dst *Buffer, m, n, k uint32, transposeB bool) error {
	return s.EncodeMatMulTyped(left, right, dst, m, n, k, transposeB, DTypeFloat32, DTypeFloat32, DTypeFloat32)
}

func selectMatMulOp(m, n uint32, transposeB bool, actDType, rightDType, dstDType uint32, hasCoopMatFP16 bool) (Op, uint32, error) {
	largeTile := UseLargeMatMulTile(m, n, 1)
	var (
		op       Op
		tileSize uint32 = 32
	)
	if largeTile {
		tileSize = 64
	}
	switch {
	case actDType == DTypeFloat32 && rightDType == DTypeFloat32 && dstDType == DTypeFloat32:
		if largeTile {
			if transposeB {
				op = OpMatMulNT
			} else {
				op = OpMatMul
			}
		} else if transposeB {
			op = OpMatMulNT32
		} else {
			op = OpMatMul32
		}
	case actDType == DTypeFloat16 && rightDType == DTypeFloat16 && dstDType == DTypeFloat16:
		if hasCoopMatFP16 {
			tileSize = 64
			if transposeB {
				op = OpMatMulNTCoopMatF16
			} else {
				op = OpMatMulCoopMatF16
			}
		} else if largeTile {
			if transposeB {
				op = OpMatMulNTF16
			} else {
				op = OpMatMulF16
			}
		} else if transposeB {
			op = OpMatMulNT32F16
		} else {
			op = OpMatMul32F16
		}
	case actDType == DTypeFloat16 && rightDType == DTypeFloat16 && dstDType == DTypeFloat32:
		if hasCoopMatFP16 {
			tileSize = 64
			if transposeB {
				op = OpMatMulNTCoopMatF16F32
			} else {
				op = OpMatMulCoopMatF16F32
			}
		} else if largeTile {
			if transposeB {
				op = OpMatMulNTF16F32
			} else {
				op = OpMatMulF16F32
			}
		} else if transposeB {
			op = OpMatMulNT32F16F32
		} else {
			op = OpMatMul32F16F32
		}
	case actDType == DTypeFloat32 && rightDType == DTypeFloat16 && dstDType == DTypeFloat32:
		if hasCoopMatFP16 {
			tileSize = 64
			if transposeB {
				op = OpMatMulNTCoopMatF32F16F32
			} else {
				op = OpMatMulCoopMatF32F16F32
			}
		} else if largeTile {
			if transposeB {
				op = OpMatMulNTF32F16
			} else {
				op = OpMatMulF32F16
			}
		} else if transposeB {
			op = OpMatMulNT32F32F16
		} else {
			op = OpMatMul32F32F16
		}
	case actDType == DTypeFloat32 && rightDType == DTypeBFloat16 && dstDType == DTypeFloat32:
		if largeTile {
			if transposeB {
				op = OpMatMulNTF32BF16
			} else {
				op = OpMatMulF32BF16
			}
		} else if transposeB {
			op = OpMatMulNT32F32BF16
		} else {
			op = OpMatMul32F32BF16
		}
	default:
		return 0, 0, fmt.Errorf("%w: matmul dtype combination (%d, %d -> %d)", ErrUnsupported, actDType, rightDType, dstDType)
	}
	return op, tileSize, nil
}

// EncodeMatMulTyped records a tiled FP32/FP16/mixed matrix multiplication dispatch.
func (s *Scope) EncodeMatMulTyped(left, right, dst *Buffer, m, n, k uint32, transposeB bool, actDType, rightDType, dstDType uint32) error {
	if left == nil || right == nil || dst == nil {
		return fmt.Errorf("%w: nil matmul buffer", ErrInvalid)
	}
	if m == 0 || n == 0 || k == 0 {
		return nil
	}
	// Vectorized 64x128 FP32 MatMul fast-path (128-bit vec4 loads/stores, 4x8
	// micro-tile/thread, 12.5 KiB shared memory) for large aligned ViT/MLP shapes.
	if actDType == DTypeFloat32 && rightDType == DTypeFloat32 && dstDType == DTypeFloat32 &&
		m >= 256 && n >= 256 && k%4 == 0 && n%4 == 0 {
		op := OpMatMulVec4
		if transposeB {
			op = OpMatMulNTVec4
		}
		var push [12]byte
		binary.LittleEndian.PutUint32(push[0:4], m)
		binary.LittleEndian.PutUint32(push[4:8], n)
		binary.LittleEndian.PutUint32(push[8:12], k)
		groupsX := (n + 127) / 128
		groupsY := (m + 63) / 64
		return s.dispatch(op, []*Buffer{left, right, dst}, push[:], groupsX, groupsY, 1)
	}
	op, tileSize, err := selectMatMulOp(m, n, transposeB, actDType, rightDType, dstDType, s.runtime.hasCoopMatFP16)
	if err != nil {
		return err
	}
	// Upgrade aligned Tier-B CoopMat MatMul shapes (K%8==0, N%8==0) to the 128-bit
	// vectorized + software-pipelined uvec4/vec4 Tensor Core fast-path.
	if s.runtime.hasCoopMatFP16 && k%8 == 0 && n%8 == 0 &&
		left.offset%16 == 0 && right.offset%16 == 0 && dst.offset%16 == 0 {
		switch op {
		case OpMatMulCoopMatF16:
			op = OpMatMulCoopMatV4F16
		case OpMatMulNTCoopMatF16:
			op = OpMatMulNTCoopMatV4F16
		case OpMatMulCoopMatF16F32:
			op = OpMatMulCoopMatV4F16F32
		case OpMatMulNTCoopMatF16F32:
			op = OpMatMulNTCoopMatV4F16F32
		case OpMatMulCoopMatF32F16F32:
			op = OpMatMulCoopMatV4F32F16F32
		case OpMatMulNTCoopMatF32F16F32:
			op = OpMatMulNTCoopMatV4F32F16F32
		}
	}

	var push [12]byte
	binary.LittleEndian.PutUint32(push[0:4], m)
	binary.LittleEndian.PutUint32(push[4:8], n)
	binary.LittleEndian.PutUint32(push[8:12], k)
	groupsX := (n + tileSize - 1) / tileSize
	groupsY := (m + tileSize - 1) / tileSize
	return s.dispatch(op, []*Buffer{left, right, dst}, push[:], groupsX, groupsY, 1)
}

func selectMatMulEpilogueOp(m, n uint32, transposeB bool, actDType, rightDType, dstDType uint32, hasCoopMatFP16 bool) (Op, uint32, error) {
	largeTile := UseLargeMatMulTile(m, n, 1)
	var (
		op       Op
		tileSize uint32 = 32
	)
	if largeTile {
		tileSize = 64
	}
	switch {
	case actDType == DTypeFloat32 && rightDType == DTypeFloat32 && dstDType == DTypeFloat32:
		if largeTile {
			if transposeB {
				op = OpMatMulNTEp
			} else {
				op = OpMatMulEp
			}
		} else if transposeB {
			op = OpMatMulNTEp32
		} else {
			op = OpMatMulEp32
		}
	case actDType == DTypeFloat16 && rightDType == DTypeFloat16 && dstDType == DTypeFloat16:
		if hasCoopMatFP16 {
			tileSize = 64
			if transposeB {
				op = OpMatMulNTEpCoopMatF16
			} else {
				op = OpMatMulEpCoopMatF16
			}
		} else if largeTile {
			if transposeB {
				op = OpMatMulNTEpF16
			} else {
				op = OpMatMulEpF16
			}
		} else if transposeB {
			op = OpMatMulNTEp32F16
		} else {
			op = OpMatMulEp32F16
		}
	case actDType == DTypeFloat16 && rightDType == DTypeFloat16 && dstDType == DTypeFloat32:
		if hasCoopMatFP16 {
			tileSize = 64
			if transposeB {
				op = OpMatMulNTEpCoopMatF16F32
			} else {
				op = OpMatMulEpCoopMatF16F32
			}
		} else if largeTile {
			if transposeB {
				op = OpMatMulNTEpF16F32
			} else {
				op = OpMatMulEpF16F32
			}
		} else if transposeB {
			op = OpMatMulNTEp32F16F32
		} else {
			op = OpMatMulEp32F16F32
		}
	case actDType == DTypeFloat32 && rightDType == DTypeFloat16 && dstDType == DTypeFloat32:
		if hasCoopMatFP16 {
			tileSize = 64
			if transposeB {
				op = OpMatMulNTEpCoopMatF32F16F32
			} else {
				op = OpMatMulEpCoopMatF32F16F32
			}
		} else if largeTile {
			if transposeB {
				op = OpMatMulNTEpF32F16
			} else {
				op = OpMatMulEpF32F16
			}
		} else if transposeB {
			op = OpMatMulNTEp32F32F16
		} else {
			op = OpMatMulEp32F32F16
		}
	case actDType == DTypeFloat32 && rightDType == DTypeBFloat16 && dstDType == DTypeFloat32:
		if largeTile {
			if transposeB {
				op = OpMatMulNTEpF32BF16
			} else {
				op = OpMatMulEpF32BF16
			}
		} else if transposeB {
			op = OpMatMulNTEp32F32BF16
		} else {
			op = OpMatMulEp32F32BF16
		}
	default:
		return 0, 0, fmt.Errorf("%w: matmul bias/act dtype combination (%d, %d -> %d)", ErrUnsupported, actDType, rightDType, dstDType)
	}
	return op, tileSize, nil
}

// EncodeMatMulBiasActTyped records a fused MatMul + optional 1D row bias + optional activation epilogue.
func (s *Scope) EncodeMatMulBiasActTyped(left, right, bias, dst *Buffer, m, n, k uint32, transposeB bool, actDType, rightDType, dstDType, actType uint32) error {
	if left == nil || right == nil || dst == nil {
		return fmt.Errorf("%w: nil matmul buffer", ErrInvalid)
	}
	if m == 0 || n == 0 || k == 0 {
		return nil
	}
	if bias == nil && actType == 0 {
		return s.EncodeMatMulTyped(left, right, dst, m, n, k, transposeB, actDType, rightDType, dstDType)
	}
	hasBias := uint32(0)
	biasBuf := dst
	if bias != nil {
		hasBias = 1
		biasBuf = bias
	}

	var push [20]byte
	binary.LittleEndian.PutUint32(push[0:4], m)
	binary.LittleEndian.PutUint32(push[4:8], n)
	binary.LittleEndian.PutUint32(push[8:12], k)
	binary.LittleEndian.PutUint32(push[12:16], hasBias)
	binary.LittleEndian.PutUint32(push[16:20], actType)

	// Vectorized 64x128 FP32 MatMulBiasAct fast-path.
	if actDType == DTypeFloat32 && rightDType == DTypeFloat32 && dstDType == DTypeFloat32 &&
		m >= 256 && n >= 256 && k%4 == 0 && n%4 == 0 &&
		left.offset%16 == 0 && right.offset%16 == 0 && dst.offset%16 == 0 && (bias == nil || bias.offset%16 == 0) {
		op := OpMatMulEpVec4
		if transposeB {
			op = OpMatMulNTEpVec4
		}
		groupsX := (n + 127) / 128
		groupsY := (m + 63) / 64
		return s.dispatch(op, []*Buffer{left, right, dst, biasBuf}, push[:], groupsX, groupsY, 1)
	}

	op, tileSize, err := selectMatMulEpilogueOp(m, n, transposeB, actDType, rightDType, dstDType, s.runtime.hasCoopMatFP16)
	if err != nil {
		return err
	}
	// Upgrade aligned Tier-B CoopMat shapes to 128-bit vectorized + software-pipelined v4 epilogue.
	if s.runtime.hasCoopMatFP16 && k%8 == 0 && n%8 == 0 &&
		left.offset%16 == 0 && right.offset%16 == 0 && dst.offset%16 == 0 && (bias == nil || bias.offset%16 == 0) {
		switch op {
		case OpMatMulEpCoopMatF16:
			op = OpMatMulEpCoopMatV4F16
		case OpMatMulNTEpCoopMatF16:
			op = OpMatMulNTEpCoopMatV4F16
		case OpMatMulEpCoopMatF16F32:
			op = OpMatMulEpCoopMatV4F16F32
		case OpMatMulNTEpCoopMatF16F32:
			op = OpMatMulNTEpCoopMatV4F16F32
		case OpMatMulEpCoopMatF32F16F32:
			op = OpMatMulEpCoopMatV4F32F16F32
		case OpMatMulNTEpCoopMatF32F16F32:
			op = OpMatMulNTEpCoopMatV4F32F16F32
		}
	}

	groupsX := (n + tileSize - 1) / tileSize
	groupsY := (m + tileSize - 1) / tileSize
	return s.dispatch(op, []*Buffer{left, right, dst, biasBuf}, push[:], groupsX, groupsY, 1)
}

// EncodeMatMulLeftTranspose records C[M,N] = A[K,M]^T * B[K,N].
func (s *Scope) EncodeMatMulLeftTranspose(left, right, dst *Buffer, m, n, k uint32, actDType, rightDType, dstDType uint32) error {
	if left == nil || right == nil || dst == nil {
		return fmt.Errorf("%w: nil matmul left transpose buffer", ErrInvalid)
	}
	if m == 0 || n == 0 || k == 0 {
		return nil
	}
	largeTile := UseLargeMatMulTile(m, n, 1)
	var (
		op       Op
		tileSize uint32 = 32
	)
	if largeTile {
		tileSize = 64
	}
	switch {
	case actDType == DTypeFloat32 && rightDType == DTypeFloat32 && dstDType == DTypeFloat32:
		if largeTile {
			op = OpMatMulLTF32
		} else {
			op = OpMatMulLT32F32
		}
	case actDType == DTypeFloat32 && rightDType == DTypeFloat16 && dstDType == DTypeFloat32:
		if largeTile {
			op = OpMatMulLTF32F16
		} else {
			op = OpMatMulLT32F32F16
		}
	case actDType == DTypeFloat32 && rightDType == DTypeBFloat16 && dstDType == DTypeFloat32:
		if largeTile {
			op = OpMatMulLTF32BF16
		} else {
			op = OpMatMulLT32F32BF16
		}
	case actDType == DTypeFloat16 && rightDType == DTypeFloat16 && dstDType == DTypeFloat16:
		if largeTile {
			op = OpMatMulLTF16
		} else {
			op = OpMatMulLT32F16
		}
	default:
		return fmt.Errorf("%w: matmul left transpose dtype combination (%d, %d -> %d)", ErrUnsupported, actDType, rightDType, dstDType)
	}

	var push [12]byte
	binary.LittleEndian.PutUint32(push[0:4], m)
	binary.LittleEndian.PutUint32(push[4:8], n)
	binary.LittleEndian.PutUint32(push[8:12], k)
	groupsX := (n + tileSize - 1) / tileSize
	groupsY := (m + tileSize - 1) / tileSize
	return s.dispatch(op, []*Buffer{left, right, dst}, push[:], groupsX, groupsY, 1)
}

func selectBatchedMatMulOp(spec device.BatchedMatMulSpec, dstByteSize uint64, hasCoopMatFP16 bool) (Op, uint32, error) {
	largeTile := UseLargeMatMulTile(spec.M, spec.N, spec.TotalBatches)
	var (
		op       Op
		tileSize uint32 = 32
	)
	if largeTile {
		tileSize = 64
	}
	if spec.Float16 {
		totalOut := uint64(spec.TotalBatches) * uint64(spec.M) * uint64(spec.N)
		outF32 := spec.OutFloat32 || dstByteSize == totalOut*4
		if outF32 {
			if hasCoopMatFP16 {
				op = OpBatchedMatMulCoopMatF16F32
				tileSize = 64
			} else {
				return 0, 0, fmt.Errorf("%w: batched matmul float16->float32 requires VK_KHR_cooperative_matrix", ErrUnsupported)
			}
		} else if hasCoopMatFP16 {
			op = OpBatchedMatMulCoopMatF16
			tileSize = 64
		} else if largeTile {
			op = OpBatchedMatMulF16
		} else {
			op = OpBatchedMatMul32F16
		}
	} else {
		switch spec.RightDType {
		case DTypeFloat32:
			if largeTile {
				op = OpBatchedMatMulF32
			} else {
				op = OpBatchedMatMul32F32
			}
		case DTypeFloat16:
			if hasCoopMatFP16 {
				op = OpBatchedMatMulCoopMatF32F16F32
				tileSize = 64
			} else if largeTile {
				op = OpBatchedMatMulF32F16
			} else {
				op = OpBatchedMatMul32F32F16
			}
		case DTypeBFloat16:
			if largeTile {
				op = OpBatchedMatMulF32BF16
			} else {
				op = OpBatchedMatMul32F32BF16
			}
		default:
			return 0, 0, fmt.Errorf("%w: batched matmul right dtype %d", ErrUnsupported, spec.RightDType)
		}
	}
	return op, tileSize, nil
}

// EncodeBatchedMatMul records a broadcast-batched tiled matrix multiplication.
func (s *Scope) EncodeBatchedMatMul(left, right, dst *Buffer, spec device.BatchedMatMulSpec) error {
	spec.HasBias = false
	spec.Activation = 0
	return s.EncodeBatchedMatMulBiasAct(left, right, nil, dst, spec)
}

// EncodeBatchedMatMulBiasAct records a broadcast-batched tiled matrix multiplication
// with optional 1D row bias [N] and optional activation epilogue.
func (s *Scope) EncodeBatchedMatMulBiasAct(left, right, bias, dst *Buffer, spec device.BatchedMatMulSpec) error {
	if left == nil || right == nil || dst == nil {
		return fmt.Errorf("%w: nil batched matmul buffer", ErrInvalid)
	}
	if spec.M == 0 || spec.N == 0 || spec.K == 0 || spec.TotalBatches == 0 {
		return nil
	}
	if spec.Activation > 4 {
		return fmt.Errorf("%w: invalid batched matmul activation %d", ErrInvalid, spec.Activation)
	}
	hasBias := uint32(0)
	biasBuf := dst
	if spec.HasBias && bias != nil {
		hasBias = 1
		biasBuf = bias
	}
	op, tileSize, err := selectBatchedMatMulOp(spec, dst.byteSize, s.runtime.hasCoopMatFP16)
	if err != nil {
		return err
	}
	if s.runtime.hasCoopMatFP16 && spec.K%8 == 0 && spec.N%8 == 0 &&
		left.offset%16 == 0 && right.offset%16 == 0 && dst.offset%16 == 0 &&
		(hasBias == 0 || biasBuf.offset%16 == 0) {
		switch op {
		case OpBatchedMatMulCoopMatF16:
			if spec.RightTransposed {
				op = OpBatchedMatMulNTCoopMatV4F16
			} else {
				op = OpBatchedMatMulCoopMatV4F16
			}
		case OpBatchedMatMulCoopMatF16F32:
			if spec.RightTransposed {
				op = OpBatchedMatMulNTCoopMatV4F16F32
			} else {
				op = OpBatchedMatMulCoopMatV4F16F32
			}
		case OpBatchedMatMulCoopMatF32F16F32:
			if spec.RightTransposed {
				op = OpBatchedMatMulNTCoopMatV4F32F16F32
			} else {
				op = OpBatchedMatMulCoopMatV4F32F16F32
			}
		}
	}

	var push [80]byte
	binary.LittleEndian.PutUint32(push[0:4], spec.M)
	binary.LittleEndian.PutUint32(push[4:8], spec.N)
	binary.LittleEndian.PutUint32(push[8:12], spec.K)
	binary.LittleEndian.PutUint32(push[12:16], spec.TotalBatches)
	binary.LittleEndian.PutUint32(push[16:20], spec.BatchRank)
	if spec.RightTransposed {
		binary.LittleEndian.PutUint32(push[20:24], 1)
	}
	for i := 0; i < 4; i++ {
		binary.LittleEndian.PutUint32(push[24+i*4:28+i*4], spec.OutBatchStrides[i])
		binary.LittleEndian.PutUint32(push[40+i*4:44+i*4], spec.LeftBatchStrides[i])
		binary.LittleEndian.PutUint32(push[56+i*4:60+i*4], spec.RightBatchStrides[i])
	}
	binary.LittleEndian.PutUint32(push[72:76], hasBias)
	binary.LittleEndian.PutUint32(push[76:80], spec.Activation)
	groupsX := (spec.N + tileSize - 1) / tileSize
	groupsY := (spec.M + tileSize - 1) / tileSize
	return s.dispatch(op, []*Buffer{left, right, dst, biasBuf}, push[:], groupsX, groupsY, spec.TotalBatches)
}

// EncodeTranspose records a contiguous row-major axis permutation up to rank 6.
func (s *Scope) EncodeTranspose(src, dst *Buffer, spec device.TransposeSpec) error {
	if src == nil || dst == nil {
		return fmt.Errorf("%w: nil transpose buffer", ErrInvalid)
	}
	if spec.Count == 0 {
		return nil
	}
	if spec.ElemBytes != 4 && spec.ElemBytes != 2 {
		return fmt.Errorf("%w: transpose element width %d bytes", ErrUnsupported, spec.ElemBytes)
	}
	if spec.Rank == 2 && spec.InStrides[0] == 1 && spec.InStrides[1] == spec.Dims[0] && spec.Dims[0] > 0 && spec.Dims[1] > 0 {
		op := OpTranspose2DU32
		if spec.ElemBytes == 2 {
			op = OpTranspose2DU16
		}
		var push [8]byte
		binary.LittleEndian.PutUint32(push[0:4], spec.Dims[0])
		binary.LittleEndian.PutUint32(push[4:8], spec.Dims[1])
		gx := (spec.Dims[0] + 15) / 16
		gy := (spec.Dims[1] + 15) / 16
		return s.dispatch(op, []*Buffer{src, dst}, push[:], gx, gy, 1)
	}

	// Fast-path for inner-contiguous N-D transposes (e.g. 4D attention [B, S, H, D] <-> [B, H, S, D]):
	// pack contiguous inner elements into 16-byte uvec4 (or 4-byte uint for 2B elements).
	if spec.Rank >= 2 && spec.Rank <= 6 && spec.InStrides[spec.Rank-1] == 1 && spec.OutStrides[spec.Rank-1] == 1 {
		vecElems := uint32(16) / spec.ElemBytes
		innerDim := spec.Dims[spec.Rank-1]
		if innerDim > 0 && innerDim%vecElems == 0 && spec.Count%vecElems == 0 &&
			src.byteSize >= uint64(spec.Count)*uint64(spec.ElemBytes) &&
			dst.byteSize >= uint64(spec.Count)*uint64(spec.ElemBytes) {
			aligned := true
			for d := uint32(0); d < spec.Rank-1; d++ {
				if spec.InStrides[d]%vecElems != 0 || spec.OutStrides[d]%vecElems != 0 {
					aligned = false
					break
				}
			}
			if aligned {
				countVec := spec.Count / vecElems
				groups := (countVec + 255) / 256
				gx, gy := grid2D(groups)
				var push [64]byte
				binary.LittleEndian.PutUint32(push[0:4], spec.Rank)
				binary.LittleEndian.PutUint32(push[4:8], countVec)
				binary.LittleEndian.PutUint32(push[8:12], gx)
				binary.LittleEndian.PutUint32(push[12:16], 0)
				for i := uint32(0); i < spec.Rank-1; i++ {
					binary.LittleEndian.PutUint32(push[16+i*4:20+i*4], spec.OutStrides[i]/vecElems)
					binary.LittleEndian.PutUint32(push[40+i*4:44+i*4], spec.InStrides[i]/vecElems)
				}
				binary.LittleEndian.PutUint32(push[16+(spec.Rank-1)*4:20+(spec.Rank-1)*4], 1)
				binary.LittleEndian.PutUint32(push[40+(spec.Rank-1)*4:44+(spec.Rank-1)*4], 1)
				return s.dispatch(OpTransposeVec4, []*Buffer{src, dst}, push[:], gx, gy, 1)
			}
		}
		if spec.ElemBytes == 2 && innerDim > 0 && innerDim%2 == 0 && spec.Count%2 == 0 {
			aligned2 := true
			for d := uint32(0); d < spec.Rank-1; d++ {
				if spec.InStrides[d]%2 != 0 || spec.OutStrides[d]%2 != 0 {
					aligned2 = false
					break
				}
			}
			if aligned2 {
				countU32 := spec.Count / 2
				var push [56]byte
				binary.LittleEndian.PutUint32(push[0:4], spec.Rank)
				binary.LittleEndian.PutUint32(push[4:8], countU32)
				for i := uint32(0); i < spec.Rank-1; i++ {
					binary.LittleEndian.PutUint32(push[8+i*4:12+i*4], spec.OutStrides[i]/2)
					binary.LittleEndian.PutUint32(push[32+i*4:36+i*4], spec.InStrides[i]/2)
				}
				binary.LittleEndian.PutUint32(push[8+(spec.Rank-1)*4:12+(spec.Rank-1)*4], 1)
				binary.LittleEndian.PutUint32(push[32+(spec.Rank-1)*4:36+(spec.Rank-1)*4], 1)
				groups := (countU32 + 255) / 256
				return s.dispatch(OpTransposeGeneralU32, []*Buffer{src, dst}, push[:], groups, 1, 1)
			}
		}
	}

	op := OpTransposeGeneralU32
	if spec.ElemBytes == 2 {
		op = OpTransposeGeneralU16
	}
	var push [56]byte
	binary.LittleEndian.PutUint32(push[0:4], spec.Rank)
	binary.LittleEndian.PutUint32(push[4:8], spec.Count)
	for i := 0; i < 6; i++ {
		binary.LittleEndian.PutUint32(push[8+i*4:12+i*4], spec.OutStrides[i])
		binary.LittleEndian.PutUint32(push[32+i*4:36+i*4], spec.InStrides[i])
	}
	groups := (spec.Count + 255) / 256
	return s.dispatch(op, []*Buffer{src, dst}, push[:], groups, 1, 1)
}

// EncodeLayerNorm records last-axis LayerNorm with FP32 accumulation.
func (s *Scope) EncodeLayerNorm(input, weight, bias, dst *Buffer, rows, width uint32, epsilon float32, ioFloat16 bool, weightDType, biasDType uint32) error {
	if input == nil || weight == nil || dst == nil {
		return fmt.Errorf("%w: nil layernorm buffer", ErrInvalid)
	}
	if rows == 0 || width == 0 {
		return nil
	}
	hasBias := uint32(0)
	biasBuf := weight
	if bias != nil {
		hasBias = 1
		biasBuf = bias
	}

	// Fast-path for homogeneous F32/F16 LayerNorm with width % 4 == 0:
	// 4x vectorized loads/stores, single-read register cache for width <= 512,
	// and 4-barrier shared-memory reduction.
	if width%4 == 0 {
		if ioFloat16 && weightDType == DTypeFloat16 && (hasBias == 0 || biasDType == DTypeFloat16) {
			gx, gy := grid2D(rows)
			var push [20]byte
			binary.LittleEndian.PutUint32(push[0:4], rows)
			binary.LittleEndian.PutUint32(push[4:8], width)
			binary.LittleEndian.PutUint32(push[8:12], math.Float32bits(epsilon))
			binary.LittleEndian.PutUint32(push[12:16], hasBias)
			binary.LittleEndian.PutUint32(push[16:20], gx)
			return s.dispatch(OpLayerNormVec4F16, []*Buffer{input, weight, biasBuf, dst}, push[:], gx, gy, 1)
		}
		if !ioFloat16 && weightDType == DTypeFloat32 && (hasBias == 0 || biasDType == DTypeFloat32) && (width <= 512 || rows >= 256) {
			gx, gy := grid2D(rows)
			var push [20]byte
			binary.LittleEndian.PutUint32(push[0:4], rows)
			binary.LittleEndian.PutUint32(push[4:8], width)
			binary.LittleEndian.PutUint32(push[8:12], math.Float32bits(epsilon))
			binary.LittleEndian.PutUint32(push[12:16], hasBias)
			binary.LittleEndian.PutUint32(push[16:20], gx)
			return s.dispatch(OpLayerNormVec4F32, []*Buffer{input, weight, biasBuf, dst}, push[:], gx, gy, 1)
		}
	}

	var op Op
	if ioFloat16 {
		op = OpLayerNormF16
	} else if weightDType == DTypeFloat32 && (hasBias == 0 || biasDType == DTypeFloat32) {
		op = OpLayerNormF32
	} else {
		op = OpLayerNormF32Mixed
	}

	var push [24]byte
	binary.LittleEndian.PutUint32(push[0:4], rows)
	binary.LittleEndian.PutUint32(push[4:8], width)
	binary.LittleEndian.PutUint32(push[8:12], math.Float32bits(epsilon))
	binary.LittleEndian.PutUint32(push[12:16], weightDType)
	binary.LittleEndian.PutUint32(push[16:20], biasDType)
	binary.LittleEndian.PutUint32(push[20:24], hasBias)
	return s.dispatch(op, []*Buffer{input, weight, biasBuf, dst}, push[:], rows, 1, 1)
}

// EncodeAddLayerNorm records fused residual addition + last-axis LayerNorm in a single dispatch.
// If residualOut is nil, the intermediate sum is not written to global memory.
func (s *Scope) EncodeAddLayerNorm(residualOut, normOut, residual, x, weight, bias *Buffer, rows, width uint32, epsilon float32, ioFloat16 bool, weightDType, biasDType uint32) error {
	if normOut == nil || residual == nil || x == nil || weight == nil {
		return fmt.Errorf("%w: nil AddLayerNorm buffer", ErrInvalid)
	}
	if rows == 0 || width == 0 {
		return nil
	}
	hasBias := uint32(0)
	biasBuf := weight
	if bias != nil {
		hasBias = 1
		biasBuf = bias
	}
	writeResOut := uint32(0)
	resOutBuf := normOut
	if residualOut != nil {
		writeResOut = 1
		resOutBuf = residualOut
	}

	if width%4 == 0 {
		var vecOp Op
		switch {
		case ioFloat16 && weightDType == DTypeFloat16 && (hasBias == 0 || biasDType == DTypeFloat16):
			vecOp = OpAddLayerNormVec4F16
		case ioFloat16 && weightDType == DTypeFloat32 && (hasBias == 0 || biasDType == DTypeFloat32):
			vecOp = OpAddLayerNormVec4F16W32
		case !ioFloat16 && weightDType == DTypeFloat32 && (hasBias == 0 || biasDType == DTypeFloat32) && (width <= 512 || rows >= 256):
			vecOp = OpAddLayerNormVec4F32
		}
		if vecOp != 0 {
			gx, gy := grid2D(rows)
			var push [24]byte
			binary.LittleEndian.PutUint32(push[0:4], rows)
			binary.LittleEndian.PutUint32(push[4:8], width)
			binary.LittleEndian.PutUint32(push[8:12], math.Float32bits(epsilon))
			binary.LittleEndian.PutUint32(push[12:16], hasBias)
			binary.LittleEndian.PutUint32(push[16:20], writeResOut)
			binary.LittleEndian.PutUint32(push[20:24], gx)
			return s.dispatch(vecOp, []*Buffer{residual, x, weight, biasBuf, resOutBuf, normOut}, push[:], gx, gy, 1)
		}
	}

	var op Op
	if ioFloat16 {
		op = OpAddLayerNormF16
	} else if weightDType == DTypeFloat32 && (hasBias == 0 || biasDType == DTypeFloat32) {
		op = OpAddLayerNormF32
	} else {
		op = OpAddLayerNormF32Mixed
	}

	var push [28]byte
	binary.LittleEndian.PutUint32(push[0:4], rows)
	binary.LittleEndian.PutUint32(push[4:8], width)
	binary.LittleEndian.PutUint32(push[8:12], math.Float32bits(epsilon))
	binary.LittleEndian.PutUint32(push[12:16], weightDType)
	binary.LittleEndian.PutUint32(push[16:20], biasDType)
	binary.LittleEndian.PutUint32(push[20:24], hasBias)
	binary.LittleEndian.PutUint32(push[24:28], writeResOut)
	return s.dispatch(op, []*Buffer{residual, x, weight, biasBuf, resOutBuf, normOut}, push[:], rows, 1, 1)
}

// EncodeChannelScaleResidualAdd records dst[r, c] = residual[r, c] + x[r, c] * scale[c].
func (s *Scope) EncodeChannelScaleResidualAdd(residual, x, scale, dst *Buffer, rows, width uint32, ioFloat16 bool, scaleDType uint32) error {
	if residual == nil || x == nil || scale == nil || dst == nil {
		return fmt.Errorf("%w: nil ChannelScaleResidualAdd buffer", ErrInvalid)
	}
	count := uint64(rows) * uint64(width)
	if count == 0 {
		return nil
	}
	if count > math.MaxUint32 {
		return fmt.Errorf("%w: ChannelScaleResidualAdd count exceeds uint32", ErrInvalid)
	}
	if width%4 == 0 {
		var vecOp Op
		switch {
		case ioFloat16 && scaleDType == DTypeFloat16:
			vecOp = OpCSResAddVec4F16
		case ioFloat16 && scaleDType == DTypeFloat32:
			vecOp = OpCSResAddVec4F16S32
		case !ioFloat16 && scaleDType == DTypeFloat32:
			vecOp = OpCSResAddVec4F32
		}
		if vecOp != 0 {
			countVec := uint32(count / 4)
			widthVec := width / 4
			groups := (countVec + 255) / 256
			gx, gy := grid2D(groups)
			var push [12]byte
			binary.LittleEndian.PutUint32(push[0:4], countVec)
			binary.LittleEndian.PutUint32(push[4:8], widthVec)
			binary.LittleEndian.PutUint32(push[8:12], gx)
			return s.dispatch(vecOp, []*Buffer{residual, x, scale, dst}, push[:], gx, gy, 1)
		}
	}
	var op Op
	if ioFloat16 {
		op = OpCSResAddF16
	} else if scaleDType == DTypeFloat32 {
		op = OpCSResAddF32
	} else {
		op = OpCSResAddF32Mixed
	}
	groups := (uint32(count) + 255) / 256
	gx, gy := grid2D(groups)
	var push [16]byte
	binary.LittleEndian.PutUint32(push[0:4], uint32(count))
	binary.LittleEndian.PutUint32(push[4:8], width)
	binary.LittleEndian.PutUint32(push[8:12], scaleDType)
	binary.LittleEndian.PutUint32(push[12:16], gx)
	return s.dispatch(op, []*Buffer{residual, x, scale, dst}, push[:], gx, gy, 1)
}

// EncodeChannelScaleAddLayerNorm records fused res = residual + x * scale[D] and
// normOut = LayerNorm(res, weight, bias, epsilon) in a single dispatch.
func (s *Scope) EncodeChannelScaleAddLayerNorm(residualOut, normOut, residual, x, scale, weight, bias *Buffer, rows, width uint32, epsilon float32, ioFloat16 bool, scaleDType, weightDType, biasDType uint32) error {
	if normOut == nil || residual == nil || x == nil || scale == nil || weight == nil {
		return fmt.Errorf("%w: nil ChannelScaleAddLayerNorm buffer", ErrInvalid)
	}
	if rows == 0 || width == 0 {
		return nil
	}
	hasBias := uint32(0)
	biasBuf := weight
	if bias != nil {
		hasBias = 1
		biasBuf = bias
	}
	writeResOut := uint32(0)
	resOutBuf := normOut
	if residualOut != nil {
		writeResOut = 1
		resOutBuf = residualOut
	}

	if width%4 == 0 {
		var vecOp Op
		switch {
		case ioFloat16 && scaleDType == DTypeFloat16 && weightDType == DTypeFloat16 && (hasBias == 0 || biasDType == DTypeFloat16):
			vecOp = OpCSAddLayerNormVec4F16
		case ioFloat16 && scaleDType == DTypeFloat32 && weightDType == DTypeFloat32 && (hasBias == 0 || biasDType == DTypeFloat32):
			vecOp = OpCSAddLayerNormVec4F16W32
		case !ioFloat16 && scaleDType == DTypeFloat32 && weightDType == DTypeFloat32 && (hasBias == 0 || biasDType == DTypeFloat32) && (width <= 512 || rows >= 256):
			vecOp = OpCSAddLayerNormVec4F32
		}
		if vecOp != 0 {
			gx, gy := grid2D(rows)
			var push [24]byte
			binary.LittleEndian.PutUint32(push[0:4], rows)
			binary.LittleEndian.PutUint32(push[4:8], width)
			binary.LittleEndian.PutUint32(push[8:12], math.Float32bits(epsilon))
			binary.LittleEndian.PutUint32(push[12:16], hasBias)
			binary.LittleEndian.PutUint32(push[16:20], writeResOut)
			binary.LittleEndian.PutUint32(push[20:24], gx)
			return s.dispatch(vecOp, []*Buffer{residual, x, weight, biasBuf, resOutBuf, normOut, scale}, push[:], gx, gy, 1)
		}
	}

	var op Op
	if ioFloat16 {
		op = OpCSAddLayerNormF16
	} else if scaleDType == DTypeFloat32 && weightDType == DTypeFloat32 && (hasBias == 0 || biasDType == DTypeFloat32) {
		op = OpCSAddLayerNormF32
	} else {
		op = OpCSAddLayerNormF32Mixed
	}
	var push [32]byte
	binary.LittleEndian.PutUint32(push[0:4], rows)
	binary.LittleEndian.PutUint32(push[4:8], width)
	binary.LittleEndian.PutUint32(push[8:12], math.Float32bits(epsilon))
	binary.LittleEndian.PutUint32(push[12:16], weightDType)
	binary.LittleEndian.PutUint32(push[16:20], biasDType)
	binary.LittleEndian.PutUint32(push[20:24], hasBias)
	binary.LittleEndian.PutUint32(push[24:28], writeResOut)
	binary.LittleEndian.PutUint32(push[28:32], scaleDType)
	return s.dispatch(op, []*Buffer{residual, x, weight, biasBuf, resOutBuf, normOut, scale}, push[:], rows, 1, 1)
}

// EncodeSplitQKVTranspose4D unpacks [B, S, 3*H*D] (+ optional bias [3*H*D]) into
// Q, K, V [B, H, S, D] in a single dispatch.
func (s *Scope) EncodeSplitQKVTranspose4D(qkv, bias, qDst, kDst, vDst *Buffer, batch, seqLen, heads, headDim uint32, ioFloat16 bool, biasDType uint32) error {
	if qkv == nil || qDst == nil || kDst == nil || vDst == nil {
		return fmt.Errorf("%w: nil SplitQKVTranspose4D buffer", ErrInvalid)
	}
	total := uint64(batch) * uint64(heads) * uint64(seqLen) * uint64(headDim)
	if total == 0 {
		return nil
	}
	if total > math.MaxUint32 {
		return fmt.Errorf("%w: SplitQKVTranspose4D element count exceeds uint32", ErrInvalid)
	}
	hasBias := uint32(0)
	biasBuf := qkv
	if bias != nil {
		hasBias = 1
		biasBuf = bias
	}

	if headDim%4 == 0 {
		var vecOp Op
		switch {
		case !ioFloat16 && (hasBias == 0 || biasDType == DTypeFloat32):
			vecOp = OpSplitQKVVec4F32
		case ioFloat16 && (hasBias == 0 || biasDType == DTypeFloat16):
			vecOp = OpSplitQKVVec4F16
		case ioFloat16 && biasDType == DTypeFloat32:
			vecOp = OpSplitQKVVec4F16B32
		}
		if vecOp != 0 {
			d4 := headDim / 4
			totalVec := uint32(total / 4)
			groups := (totalVec + 255) / 256
			gx, gy := grid2D(groups)
			var push [24]byte
			binary.LittleEndian.PutUint32(push[0:4], batch)
			binary.LittleEndian.PutUint32(push[4:8], seqLen)
			binary.LittleEndian.PutUint32(push[8:12], heads)
			binary.LittleEndian.PutUint32(push[12:16], d4)
			binary.LittleEndian.PutUint32(push[16:20], hasBias)
			binary.LittleEndian.PutUint32(push[20:24], gx)
			return s.dispatch(vecOp, []*Buffer{qkv, biasBuf, qDst, kDst, vDst}, push[:], gx, gy, 1)
		}
	}

	op := OpSplitQKVF32
	if ioFloat16 {
		op = OpSplitQKVF16
	}
	groups := (uint32(total) + 255) / 256
	gx, gy := grid2D(groups)
	var push [28]byte
	binary.LittleEndian.PutUint32(push[0:4], batch)
	binary.LittleEndian.PutUint32(push[4:8], seqLen)
	binary.LittleEndian.PutUint32(push[8:12], heads)
	binary.LittleEndian.PutUint32(push[12:16], headDim)
	binary.LittleEndian.PutUint32(push[16:20], hasBias)
	binary.LittleEndian.PutUint32(push[20:24], biasDType)
	binary.LittleEndian.PutUint32(push[24:28], gx)
	return s.dispatch(op, []*Buffer{qkv, biasBuf, qDst, kDst, vDst}, push[:], gx, gy, 1)
}

// EncodeGridSample2DWeightedReduce records fused deformable cross-attention
// GridSample2D + weight multiply + sum over sampling points.
func (s *Scope) EncodeGridSample2DWeightedReduce(input, grid, weights, dst *Buffer, spec device.GridSample2DWeightedReduceSpec) error {
	if input == nil || grid == nil || weights == nil || dst == nil {
		return fmt.Errorf("%w: nil GridSample2DWeightedReduce buffer", ErrInvalid)
	}
	if spec.Batch == 0 || spec.Channels == 0 || spec.Queries == 0 || spec.Points == 0 {
		return nil
	}
	op := OpGridSample2DWReduceF32
	if spec.Float16 {
		op = OpGridSample2DWReduceF16
	}
	align := uint32(0)
	if spec.AlignCorners {
		align = 1
	}
	trans := uint32(0)
	if spec.TransposeOut {
		trans = 1
	}
	var push [48]byte
	binary.LittleEndian.PutUint32(push[0:4], spec.Batch)
	binary.LittleEndian.PutUint32(push[4:8], spec.Channels)
	binary.LittleEndian.PutUint32(push[8:12], spec.InH)
	binary.LittleEndian.PutUint32(push[12:16], spec.InW)
	binary.LittleEndian.PutUint32(push[16:20], spec.Queries)
	binary.LittleEndian.PutUint32(push[20:24], spec.Points)
	binary.LittleEndian.PutUint32(push[24:28], spec.Mode)
	binary.LittleEndian.PutUint32(push[28:32], spec.PaddingMode)
	binary.LittleEndian.PutUint32(push[32:36], align)
	binary.LittleEndian.PutUint32(push[36:40], math.Float32bits(spec.GridScale))
	binary.LittleEndian.PutUint32(push[40:44], math.Float32bits(spec.GridBias))
	binary.LittleEndian.PutUint32(push[44:48], trans)
	gx := (spec.Queries + 63) / 64
	gy := ((spec.Channels+3)/4 + 3) / 4
	gz := spec.Batch
	return s.dispatch(op, []*Buffer{input, grid, weights, dst}, push[:], gx, gy, gz)
}

// EncodeInverseSigmoidAddSigmoid records fused DETR iterative box refinement:
// dst[i] = sigmoid(log(clamp(ref[i], eps, 1-eps) / (1 - clamp(ref[i], eps, 1-eps))) + delta[i]).
func (s *Scope) EncodeInverseSigmoidAddSigmoid(ref, delta, dst *Buffer, count uint32, eps float32, ioFloat16 bool) error {
	if ref == nil || delta == nil || dst == nil {
		return fmt.Errorf("%w: nil InverseSigmoidAddSigmoid buffer", ErrInvalid)
	}
	if count == 0 {
		return nil
	}
	op := OpInvSigmoidAddSigmoidF32
	if ioFloat16 {
		op = OpInvSigmoidAddSigmoidF16
	}
	groups := (count + 255) / 256
	gx, gy := grid2D(groups)
	var push [12]byte
	binary.LittleEndian.PutUint32(push[0:4], count)
	binary.LittleEndian.PutUint32(push[4:8], math.Float32bits(eps))
	binary.LittleEndian.PutUint32(push[8:12], gx)
	return s.dispatch(op, []*Buffer{ref, delta, dst}, push[:], gx, gy, 1)
}

// EncodeLayerNormChannelFirst records channel-first LayerNorm over [batch, channels, spatial].
func (s *Scope) EncodeLayerNormChannelFirst(input, weight, bias, dst *Buffer, batch, channels, spatial uint32, epsilon float32, ioFloat16 bool, weightDType, biasDType uint32) error {
	if input == nil || weight == nil || dst == nil {
		return fmt.Errorf("%w: nil layernorm channel-first buffer", ErrInvalid)
	}
	totalPos := batch * spatial
	if totalPos == 0 || channels == 0 {
		return nil
	}
	hasBias := uint32(0)
	biasBuf := weight
	if bias != nil {
		hasBias = 1
		biasBuf = bias
	}

	var op Op
	if ioFloat16 {
		op = OpLayerNormCFF16
	} else if weightDType == DTypeFloat32 && (hasBias == 0 || biasDType == DTypeFloat32) {
		op = OpLayerNormCFF32
	} else {
		op = OpLayerNormCFF32Mixed
	}

	var push [28]byte
	binary.LittleEndian.PutUint32(push[0:4], batch)
	binary.LittleEndian.PutUint32(push[4:8], channels)
	binary.LittleEndian.PutUint32(push[8:12], spatial)
	binary.LittleEndian.PutUint32(push[12:16], math.Float32bits(epsilon))
	binary.LittleEndian.PutUint32(push[16:20], weightDType)
	binary.LittleEndian.PutUint32(push[20:24], biasDType)
	binary.LittleEndian.PutUint32(push[24:28], hasBias)
	groups := (totalPos + 255) / 256
	return s.dispatch(op, []*Buffer{input, weight, biasBuf, dst}, push[:], groups, 1, 1)
}

// EncodeSoftmax records numerically stable max-subtracted axis softmax.
func (s *Scope) EncodeSoftmax(input, dst *Buffer, outer, axisSize, inner uint32, float16 bool) error {
	if input == nil || dst == nil {
		return fmt.Errorf("%w: nil softmax buffer", ErrInvalid)
	}
	if outer == 0 || axisSize == 0 || inner == 0 {
		return nil
	}
	if inner == 1 {
		op := OpSoftmaxLastF32
		if float16 {
			op = OpSoftmaxLastF16
		}
		var push [8]byte
		binary.LittleEndian.PutUint32(push[0:4], outer)
		binary.LittleEndian.PutUint32(push[4:8], axisSize)
		return s.dispatch(op, []*Buffer{input, dst}, push[:], outer, 1, 1)
	}

	op := OpSoftmaxStridedF32
	if float16 {
		op = OpSoftmaxStridedF16
	}
	var push [12]byte
	binary.LittleEndian.PutUint32(push[0:4], outer)
	binary.LittleEndian.PutUint32(push[4:8], axisSize)
	binary.LittleEndian.PutUint32(push[8:12], inner)
	groups := (outer*inner + 255) / 256
	return s.dispatch(op, []*Buffer{input, dst}, push[:], groups, 1, 1)
}

// EncodeSDPA records tiled online-softmax scaled dot-product attention.
func (s *Scope) EncodeSDPA(queries, keys, values, mask, dst *Buffer, spec device.SDPASpec) error {
	if queries == nil || keys == nil || values == nil || dst == nil {
		return fmt.Errorf("%w: nil SDPA buffer", ErrInvalid)
	}
	if spec.Batch == 0 || spec.Heads == 0 || spec.SeqQ == 0 || spec.SeqK == 0 || spec.HeadDim == 0 || spec.ValueDim == 0 {
		return nil
	}
	if spec.HeadDim > 256 || spec.ValueDim > 256 {
		return fmt.Errorf("%w: SDPA headDim=%d valueDim=%d exceed 256", ErrInvalid, spec.HeadDim, spec.ValueDim)
	}
	op := OpSDPAF32
	qTile := uint32(16)
	smallHead := spec.SeqQ > 16 && spec.HeadDim <= 64 && spec.ValueDim <= 64
	if spec.Float16 {
		if s.runtime.hasCoopMatFP16 && spec.HeadDim <= 32 && spec.ValueDim <= 32 {
			op = OpSDPACoopMatD32F16
			qTile = 64
		} else if s.runtime.hasCoopMatFP16 && spec.HeadDim <= 64 && spec.ValueDim <= 64 {
			op = OpSDPACoopMatD64F16
			qTile = 64
		} else if s.runtime.hasCoopMatFP16 && spec.HeadDim <= 128 && spec.ValueDim <= 128 {
			op = OpSDPACoopMatF16
			qTile = 32
		} else if smallHead {
			// Packed 2xFP16 BR_32 uses 14,720 bytes (< 16 KiB) shared memory.
			op = OpSDPA32F16
			qTile = 32
		} else {
			op = OpSDPAF16
		}
	} else if s.runtime.info.SubgroupSize == 32 && s.runtime.info.HasSubgroupShuffle &&
		spec.HeadDim%4 == 0 && spec.ValueDim%4 == 0 &&
		queries.offset%16 == 0 && keys.offset%16 == 0 && values.offset%16 == 0 && dst.offset%16 == 0 &&
		spec.HeadDim <= 128 && spec.ValueDim <= 128 {
		if spec.HeadDim <= 32 && spec.ValueDim <= 32 {
			op = OpSDPAFA2D32F32
			qTile = 64
		} else if spec.HeadDim <= 64 && spec.ValueDim <= 64 && s.runtime.info.MaxComputeSharedMemorySize >= 28672 {
			op = OpSDPAFA2D64F32
			qTile = 64
		} else if s.runtime.info.MaxComputeSharedMemorySize >= 36864 {
			op = OpSDPAFA2D128F32
			qTile = 32
		} else if smallHead && s.runtime.info.MaxComputeSharedMemorySize >= 28672 {
			op = OpSDPA32F32
			qTile = 32
		}
	} else if spec.SeqQ > 16 && spec.HeadDim <= 32 && spec.ValueDim <= 32 {
		// Compact D<=32 BR_32 uses 14,720 bytes (< 16 KiB) shared memory.
		op = OpSDPA32D32F32
		qTile = 32
	} else if smallHead && s.runtime.info.MaxComputeSharedMemorySize >= 28672 {
		op = OpSDPA32F32
		qTile = 32
	}
	maskBuf := queries
	hasMask := uint32(0)
	if spec.HasMask && mask != nil {
		maskBuf = mask
		hasMask = 1
	}

	var push [52]byte
	binary.LittleEndian.PutUint32(push[0:4], spec.Batch)
	binary.LittleEndian.PutUint32(push[4:8], spec.Heads)
	binary.LittleEndian.PutUint32(push[8:12], spec.SeqQ)
	binary.LittleEndian.PutUint32(push[12:16], spec.SeqK)
	binary.LittleEndian.PutUint32(push[16:20], spec.HeadDim)
	binary.LittleEndian.PutUint32(push[20:24], spec.ValueDim)
	binary.LittleEndian.PutUint32(push[24:28], math.Float32bits(spec.Scale))
	binary.LittleEndian.PutUint32(push[28:32], hasMask)
	for i := 0; i < 4; i++ {
		binary.LittleEndian.PutUint32(push[32+i*4:36+i*4], spec.MaskStrides[i])
	}
	if spec.TransposeOut {
		binary.LittleEndian.PutUint32(push[48:52], 1)
	}
	groupsX := (spec.SeqQ + qTile - 1) / qTile
	groupsY := spec.Batch * spec.Heads
	return s.dispatch(op, []*Buffer{queries, keys, values, maskBuf, dst}, push[:], groupsX, groupsY, 1)
}

// EncodeAttentionMath records RMSNorm, RotatePairs, or CausalAttention dispatches.
func (s *Scope) EncodeAttentionMath(operation device.AttentionMathOperation, first, second, target, extra *Buffer, params [6]uint32, threads uint32) error {
	if first == nil || second == nil || target == nil {
		return fmt.Errorf("%w: nil attention math buffer", ErrInvalid)
	}
	if threads == 0 {
		return nil
	}
	switch operation {
	case device.TensorRMSNorm, device.TensorRMSNormFloat16, device.TensorRMSNormBFloat16:
		op := OpRMSNormF32
		weightDType := DTypeFloat32
		if operation == device.TensorRMSNormFloat16 {
			op = OpRMSNormW16
			weightDType = DTypeFloat16
		} else if operation == device.TensorRMSNormBFloat16 {
			op = OpRMSNormW16
			weightDType = DTypeBFloat16
		}
		var push [16]byte
		binary.LittleEndian.PutUint32(push[0:4], threads)
		binary.LittleEndian.PutUint32(push[4:8], params[0])
		binary.LittleEndian.PutUint32(push[8:12], params[1])
		binary.LittleEndian.PutUint32(push[12:16], weightDType)
		return s.dispatch(op, []*Buffer{first, second, target}, push[:], threads, 1, 1)

	case device.TensorRotatePairs:
		if extra == nil {
			return fmt.Errorf("%w: rotate pairs requires sine buffer", ErrInvalid)
		}
		var push [16]byte
		binary.LittleEndian.PutUint32(push[0:4], params[0])
		binary.LittleEndian.PutUint32(push[4:8], params[1])
		binary.LittleEndian.PutUint32(push[8:12], params[2])
		binary.LittleEndian.PutUint32(push[12:16], threads)
		groups := (threads + 255) / 256
		return s.dispatch(OpRotatePairsF32, []*Buffer{first, second, target, extra}, push[:], groups, 1, 1)

	case device.TensorCausalAttention, device.TensorCausalAttentionFloat16:
		op := OpCausalAttentionF32
		if operation == device.TensorCausalAttentionFloat16 {
			op = OpCausalAttentionF16
		}
		heads := params[1]
		if heads == 0 {
			return fmt.Errorf("%w: causal attention heads must be positive", ErrInvalid)
		}
		rows := threads / heads
		if rows == 0 {
			return nil
		}
		var push [28]byte
		binary.LittleEndian.PutUint32(push[0:4], params[0])
		binary.LittleEndian.PutUint32(push[4:8], params[1])
		binary.LittleEndian.PutUint32(push[8:12], params[2])
		binary.LittleEndian.PutUint32(push[12:16], params[3])
		binary.LittleEndian.PutUint32(push[16:20], params[4])
		binary.LittleEndian.PutUint32(push[20:24], params[5])
		binary.LittleEndian.PutUint32(push[24:28], rows)
		groupsX := (rows + 15) / 16
		return s.dispatch(op, []*Buffer{first, second, target}, push[:], groupsX, heads, 1)

	default:
		return fmt.Errorf("%w: attention math op %d", ErrUnsupported, operation)
	}
}

// EncodeKVAppend records an append of FP32 keys and values into a Float32 or Float16 KV cache.
func (s *Scope) EncodeKVAppend(keys, values, target *Buffer, plane, prefix uint32, cacheFloat16 bool) error {
	if keys == nil || values == nil || target == nil {
		return fmt.Errorf("%w: nil KV append buffer", ErrInvalid)
	}
	count := uint32(keys.byteSize / 4)
	if count == 0 {
		return nil
	}
	op := OpKVAppendF32
	if cacheFloat16 {
		op = OpKVAppendF16
	}
	var push [12]byte
	binary.LittleEndian.PutUint32(push[0:4], plane)
	binary.LittleEndian.PutUint32(push[4:8], prefix)
	binary.LittleEndian.PutUint32(push[8:12], count)
	groups := (count + 255) / 256
	return s.dispatch(op, []*Buffer{keys, values, target}, push[:], groups, 1, 1)
}

// EncodeAddRMSNorm records fused residual addition + last-axis RMSNorm in a single dispatch.
func (s *Scope) EncodeAddRMSNorm(residualOut, normOut, residual, x, weight *Buffer, rows, width uint32, epsilon float32, ioF16 bool, weightDType uint32) error {
	if residualOut == nil || normOut == nil || residual == nil || x == nil || weight == nil {
		return fmt.Errorf("%w: nil AddRMSNorm buffer", ErrInvalid)
	}
	if rows == 0 || width == 0 {
		return nil
	}
	w16 := weightDType == DTypeFloat16 || weightDType == DTypeBFloat16
	var op Op
	switch {
	case ioF16 && w16:
		op = OpAddRMSNormF16W16
	case ioF16:
		op = OpAddRMSNormF16
	case w16:
		op = OpAddRMSNormF32W16
	default:
		op = OpAddRMSNormF32
	}
	var push [16]byte
	binary.LittleEndian.PutUint32(push[0:4], rows)
	binary.LittleEndian.PutUint32(push[4:8], width)
	binary.LittleEndian.PutUint32(push[8:12], math.Float32bits(epsilon))
	binary.LittleEndian.PutUint32(push[12:16], weightDType)
	return s.dispatch(op, []*Buffer{residual, x, weight, residualOut, normOut}, push[:], rows, 1, 1)
}

// EncodeQKVRoPEAppendKV records fused packed-QKV split, pairwise RoPE, and KV cache append.
func (s *Scope) EncodeQKVRoPEAppendKV(packedQKV, cosine, sine, qDestination, kvCache *Buffer, spec device.QKVRoPEAppendKVSpec) error {
	if packedQKV == nil || cosine == nil || sine == nil || qDestination == nil || kvCache == nil {
		return fmt.Errorf("%w: nil QKVRoPEAppendKV buffer", ErrInvalid)
	}
	if spec.Rows == 0 || spec.HeadWidth == 0 {
		return nil
	}
	if spec.HeadWidth%2 != 0 || spec.Plane%2 != 0 {
		return fmt.Errorf("%w: QKVRoPEAppendKV requires even headWidth=%d and plane=%d", ErrInvalid, spec.HeadWidth, spec.Plane)
	}
	halfHead := spec.HeadWidth / 2
	totalHeads := spec.QHeads + 2*spec.KVHeads
	op := OpQKVRoPEAppendKVF32
	if spec.CacheFloat16 {
		op = OpQKVRoPEAppendKVF16
	}
	var push [28]byte
	binary.LittleEndian.PutUint32(push[0:4], spec.Rows)
	binary.LittleEndian.PutUint32(push[4:8], spec.QHeads)
	binary.LittleEndian.PutUint32(push[8:12], spec.KVHeads)
	binary.LittleEndian.PutUint32(push[12:16], halfHead)
	binary.LittleEndian.PutUint32(push[16:20], spec.Position)
	binary.LittleEndian.PutUint32(push[20:24], spec.TableOffset)
	binary.LittleEndian.PutUint32(push[24:28], spec.Plane/2)
	gx := (halfHead + 15) / 16
	gy := (totalHeads + 3) / 4
	gz := spec.Rows
	return s.dispatch(op, []*Buffer{packedQKV, cosine, sine, qDestination, kvCache}, push[:], gx, gy, gz)
}

// EncodeBroadcast records a multidirectional rank 1..6 binary broadcast dispatch.
func (s *Scope) EncodeBroadcast(left, right, dst *Buffer, operation device.BroadcastOperation, spec device.BroadcastSpec) error {
	if left == nil || right == nil || dst == nil {
		return fmt.Errorf("%w: nil broadcast buffer", ErrInvalid)
	}
	if spec.Count == 0 {
		return nil
	}
	if operation > device.BroadcastLogicalOr {
		return fmt.Errorf("%w: broadcast operation %d", ErrUnsupported, operation)
	}
	if !spec.Int32 && !spec.OutInt32 && operation <= device.BroadcastDiv &&
		spec.Rank == 2 && spec.OutStrides[1] == 1 && spec.Dims[1] >= 64 && spec.Dims[1]%4 == 0 &&
		spec.OutStrides[0] == spec.Dims[1] && spec.Dims[0] > 0 && spec.Dims[0] <= 65535*8 {
		rows := spec.Dims[0]
		colsVec := spec.Dims[1] / 4
		gx := (colsVec + 31) / 32
		gy := (rows + 31) / 32
		if gx <= 65535 && gy <= 65535 {
			leftIsMat := spec.LeftStrides[0] == spec.Dims[1] && spec.LeftStrides[1] == 1 && spec.RightStrides[0] == 0 && spec.RightStrides[1] == 1
			rightIsMat := spec.RightStrides[0] == spec.Dims[1] && spec.RightStrides[1] == 1 && spec.LeftStrides[0] == 0 && spec.LeftStrides[1] == 1
			if leftIsMat || rightIsMat {
				op := OpBroadcastRowVec4F32
				if spec.Float16 {
					op = OpBroadcastRowVec4F16
				}
				matBuf, rowBuf := left, right
				swap := uint32(0)
				if rightIsMat {
					matBuf, rowBuf = right, left
					swap = 1
				}
				var push [16]byte
				binary.LittleEndian.PutUint32(push[0:4], uint32(operation))
				binary.LittleEndian.PutUint32(push[4:8], swap)
				binary.LittleEndian.PutUint32(push[8:12], rows)
				binary.LittleEndian.PutUint32(push[12:16], colsVec)
				return s.dispatch(op, []*Buffer{matBuf, rowBuf, dst}, push[:], gx, gy, 1)
			}
		}
	}

	var op Op
	switch {
	case spec.Int32:
		if operation < device.BroadcastEqual || operation > device.BroadcastLogicalOr {
			return fmt.Errorf("%w: int32 broadcast operation %d", ErrUnsupported, operation)
		}
		op = OpBroadcastI32
	case spec.OutInt32:
		if operation < device.BroadcastEqual || operation > device.BroadcastLessOrEqual {
			return fmt.Errorf("%w: comparison broadcast operation %d", ErrUnsupported, operation)
		}
		if spec.Float16 {
			op = OpBroadcastCmpF16I32
		} else {
			op = OpBroadcastCmpF32I32
		}
	case spec.Float16:
		if operation > device.BroadcastGreater {
			return fmt.Errorf("%w: float16 broadcast operation %d", ErrUnsupported, operation)
		}
		op = OpBroadcastF16
	default:
		if operation > device.BroadcastGreater {
			return fmt.Errorf("%w: float32 broadcast operation %d", ErrUnsupported, operation)
		}
		op = OpBroadcastF32
	}
	var push [84]byte
	binary.LittleEndian.PutUint32(push[0:4], uint32(operation))
	binary.LittleEndian.PutUint32(push[4:8], spec.Rank)
	binary.LittleEndian.PutUint32(push[8:12], spec.Count)
	for i := 0; i < 6; i++ {
		binary.LittleEndian.PutUint32(push[12+i*4:16+i*4], spec.OutStrides[i])
		binary.LittleEndian.PutUint32(push[36+i*4:40+i*4], spec.LeftStrides[i])
		binary.LittleEndian.PutUint32(push[60+i*4:64+i*4], spec.RightStrides[i])
	}
	groups := (spec.Count + 255) / 256
	return s.dispatch(op, []*Buffer{left, right, dst}, push[:], groups, 1, 1)
}

// EncodeLogicalNot records an Int32 elementwise logical NOT (x == 0 ? 1 : 0).
func (s *Scope) EncodeLogicalNot(input, dst *Buffer, count uint32) error {
	if input == nil || dst == nil {
		return fmt.Errorf("%w: nil logical not buffer", ErrInvalid)
	}
	if count == 0 {
		return nil
	}
	var push [4]byte
	binary.LittleEndian.PutUint32(push[0:4], count)
	groups := (count + 255) / 256
	return s.dispatch(OpLogicalNotI32, []*Buffer{input, dst}, push[:], groups, 1, 1)
}

// EncodeAddRowVector records an in-place row-vector addition values[..., c] += rowVector[c].
func (s *Scope) EncodeAddRowVector(values, rowVector *Buffer, rows, cols uint32, float16 bool) error {
	if values == nil || rowVector == nil {
		return fmt.Errorf("%w: nil add row vector buffer", ErrInvalid)
	}
	count := rows * cols
	if count == 0 {
		return nil
	}
	if cols >= 64 && cols%4 == 0 && rows <= 65535*32 {
		colsVec := cols / 4
		gx := (colsVec + 31) / 32
		gy := (rows + 31) / 32
		if gx <= 65535 && gy <= 65535 {
			op := OpAddRowVectorVec4F32
			if float16 {
				op = OpAddRowVectorVec4F16
			}
			var push [8]byte
			binary.LittleEndian.PutUint32(push[0:4], rows)
			binary.LittleEndian.PutUint32(push[4:8], colsVec)
			return s.dispatch(op, []*Buffer{values, rowVector}, push[:], gx, gy, 1)
		}
	}
	op := OpAddRowVectorF32
	if float16 {
		op = OpAddRowVectorF16
	}
	var push [8]byte
	binary.LittleEndian.PutUint32(push[0:4], count)
	binary.LittleEndian.PutUint32(push[4:8], cols)
	groups := (count + 255) / 256
	return s.dispatch(op, []*Buffer{values, rowVector}, push[:], groups, 1, 1)
}

// EncodeScale records an elementwise scalar multiplication dst = input * scale.
func (s *Scope) EncodeScale(input, dst *Buffer, scale float32, float16 bool) error {
	if input == nil || dst == nil {
		return fmt.Errorf("%w: nil scale buffer", ErrInvalid)
	}
	elemBytes := uint64(4)
	op := OpScaleF32
	if float16 {
		elemBytes = 2
		op = OpScaleF16
	}
	count := uint32(dst.byteSize / elemBytes)
	if count == 0 {
		return nil
	}
	var push [8]byte
	binary.LittleEndian.PutUint32(push[0:4], count)
	binary.LittleEndian.PutUint32(push[4:8], math.Float32bits(scale))
	groups := (count + 255) / 256
	return s.dispatch(op, []*Buffer{input, dst}, push[:], groups, 1, 1)
}

// EncodeConcat records bit-exact concatenation along one axis.
func (s *Scope) EncodeConcat(inputs []*Buffer, dst *Buffer, spec device.ConcatSpec) error {
	if dst == nil {
		return fmt.Errorf("%w: nil concat destination buffer", ErrInvalid)
	}
	if len(inputs) != len(spec.SrcAxisLens) {
		return fmt.Errorf("%w: concat input count %d != axis lens %d", ErrInvalid, len(inputs), len(spec.SrcAxisLens))
	}
	if spec.ElemBytes != 4 && spec.ElemBytes != 2 {
		return fmt.Errorf("%w: concat element width %d bytes", ErrUnsupported, spec.ElemBytes)
	}
	op := OpConcatU32
	if spec.ElemBytes == 2 {
		op = OpConcatU16
	}
	var dstOffset uint32
	for i, src := range inputs {
		if src == nil {
			return fmt.Errorf("%w: nil concat input %d", ErrInvalid, i)
		}
		srcAxis := spec.SrcAxisLens[i]
		total := spec.Outer * srcAxis * spec.Inner
		if total > 0 {
			var push [20]byte
			binary.LittleEndian.PutUint32(push[0:4], total)
			binary.LittleEndian.PutUint32(push[4:8], srcAxis)
			binary.LittleEndian.PutUint32(push[8:12], spec.DstAxisLen)
			binary.LittleEndian.PutUint32(push[12:16], dstOffset)
			binary.LittleEndian.PutUint32(push[16:20], spec.Inner)
			groups := (total + 255) / 256
			if err := s.dispatch(op, []*Buffer{src, dst}, push[:], groups, 1, 1); err != nil {
				return err
			}
		}
		dstOffset += srcAxis
	}
	return nil
}

// EncodeSliceAxis records a strided axis slice supporting positive and negative steps.
func (s *Scope) EncodeSliceAxis(input, dst *Buffer, spec device.SliceAxisSpec) error {
	if input == nil || dst == nil {
		return fmt.Errorf("%w: nil slice axis buffer", ErrInvalid)
	}
	total := spec.Outer * spec.OutAxis * spec.Inner
	if total == 0 {
		return nil
	}
	if spec.ElemBytes != 4 && spec.ElemBytes != 2 {
		return fmt.Errorf("%w: slice axis element width %d bytes", ErrUnsupported, spec.ElemBytes)
	}
	op := OpSliceAxisU32
	if spec.ElemBytes == 2 {
		op = OpSliceAxisU16
	}
	var push [24]byte
	binary.LittleEndian.PutUint32(push[0:4], total)
	binary.LittleEndian.PutUint32(push[4:8], spec.InAxis)
	binary.LittleEndian.PutUint32(push[8:12], spec.OutAxis)
	binary.LittleEndian.PutUint32(push[12:16], spec.Inner)
	binary.LittleEndian.PutUint32(push[16:20], uint32(spec.Start))
	binary.LittleEndian.PutUint32(push[20:24], uint32(spec.Step))
	groups := (total + 255) / 256
	return s.dispatch(op, []*Buffer{input, dst}, push[:], groups, 1, 1)
}

// EncodeClip records a NaN-preserving clamp min(max(input, minVal), maxVal).
func (s *Scope) EncodeClip(input, dst *Buffer, minVal, maxVal float32, float16 bool) error {
	if input == nil || dst == nil {
		return fmt.Errorf("%w: nil clip buffer", ErrInvalid)
	}
	elemBytes := uint64(4)
	op := OpClipF32
	if float16 {
		elemBytes = 2
		op = OpClipF16
	}
	count := uint32(dst.byteSize / elemBytes)
	if count == 0 {
		return nil
	}
	var push [12]byte
	binary.LittleEndian.PutUint32(push[0:4], count)
	binary.LittleEndian.PutUint32(push[4:8], math.Float32bits(minVal))
	binary.LittleEndian.PutUint32(push[8:12], math.Float32bits(maxVal))
	groups := (count + 255) / 256
	return s.dispatch(op, []*Buffer{input, dst}, push[:], groups, 1, 1)
}

// EncodeQuantizeDequantize records fused scalar per-tensor fake quantization
// matching Metal: y = (clamp(rint(x / scale) + zeroPoint, qMin, qMax) - zeroPoint) * scale.
func (s *Scope) EncodeQuantizeDequantize(input, dst *Buffer, scale, zeroPoint, qMin, qMax float32, float16 bool) error {
	if input == nil || dst == nil {
		return fmt.Errorf("%w: nil quantize dequantize buffer", ErrInvalid)
	}
	elemBytes := uint64(4)
	op := OpQuantizeDequantizeF32
	if float16 {
		elemBytes = 2
		op = OpQuantizeDequantizeF16
	}
	count := uint32(dst.byteSize / elemBytes)
	if count == 0 {
		return nil
	}
	groups := (count + 255) / 256
	gx, gy := grid2D(groups)
	var push [24]byte
	binary.LittleEndian.PutUint32(push[0:4], count)
	binary.LittleEndian.PutUint32(push[4:8], math.Float32bits(scale))
	binary.LittleEndian.PutUint32(push[8:12], math.Float32bits(zeroPoint))
	binary.LittleEndian.PutUint32(push[12:16], math.Float32bits(qMin))
	binary.LittleEndian.PutUint32(push[16:20], math.Float32bits(qMax))
	binary.LittleEndian.PutUint32(push[20:24], gx)
	return s.dispatch(op, []*Buffer{input, dst}, push[:], gx, gy, 1)
}

// EncodeDynamicQuantize records per-tensor dynamic uint8 quantization matching
// ONNX DynamicQuantizeLinear with zero CPU readback.
func (s *Scope) EncodeDynamicQuantize(input, shiftedDst, scaleOut *Buffer, dstFloat16 bool) error {
	if input == nil || shiftedDst == nil || scaleOut == nil {
		return fmt.Errorf("%w: nil dynamic quantize buffer", ErrInvalid)
	}
	count := uint32(input.byteSize / 4)
	if count == 0 {
		return fmt.Errorf("%w: dynamic quantize requires non-empty input", ErrInvalid)
	}
	numGroups := (count + 1023) / 1024
	if numGroups < 1 {
		numGroups = 1
	} else if numGroups > 1024 {
		numGroups = 1024
	}
	// partials[0..numGroups-1] hold stage-1 (min, max); partials[numGroups] holds (scale, zp).
	partialsBytes := uint64(numGroups+1) * 8
	partialsBuf, err := s.runtime.NewByteBuffer(partialsBytes)
	if err != nil {
		return err
	}
	s.addScratch(partialsBuf)

	var reducePush [8]byte
	binary.LittleEndian.PutUint32(reducePush[0:4], count)
	binary.LittleEndian.PutUint32(reducePush[4:8], numGroups)
	if err := s.dispatch(OpDynamicQuantizeReduce1, []*Buffer{input, partialsBuf, scaleOut}, reducePush[:], numGroups, 1, 1); err != nil {
		return err
	}
	if numGroups > 1 {
		if err := s.dispatch(OpDynamicQuantizeReduce2, []*Buffer{partialsBuf, scaleOut}, reducePush[:], 1, 1, 1); err != nil {
			return err
		}
	}

	applyOp := OpDynamicQuantizeApplyF32
	if dstFloat16 {
		applyOp = OpDynamicQuantizeApplyF16
	}
	groups := (count + 255) / 256
	gx, gy := grid2D(groups)
	var applyPush [12]byte
	binary.LittleEndian.PutUint32(applyPush[0:4], count)
	binary.LittleEndian.PutUint32(applyPush[4:8], numGroups)
	binary.LittleEndian.PutUint32(applyPush[8:12], gx)
	return s.dispatch(applyOp, []*Buffer{input, partialsBuf, shiftedDst}, applyPush[:], gx, gy, 1)
}

// EncodeWhere records a ternary broadcast select (condition != 0 ? x : y).
func (s *Scope) EncodeWhere(condition, x, y, dst *Buffer, spec device.WhereSpec) error {
	if condition == nil || x == nil || y == nil || dst == nil {
		return fmt.Errorf("%w: nil where buffer", ErrInvalid)
	}
	if spec.Count == 0 {
		return nil
	}
	var op Op
	switch {
	case spec.Int32:
		if !spec.CondInt32 {
			return fmt.Errorf("%w: int32 where requires int32 condition", ErrUnsupported)
		}
		op = OpWhereI32
	case spec.CondInt32:
		if spec.Float16 {
			op = OpWhereCondI32F16
		} else {
			op = OpWhereCondI32F32
		}
	case spec.Float16:
		op = OpWhereF16
	default:
		op = OpWhereF32
	}
	var push [104]byte
	binary.LittleEndian.PutUint32(push[0:4], spec.Rank)
	binary.LittleEndian.PutUint32(push[4:8], spec.Count)
	for i := 0; i < 6; i++ {
		binary.LittleEndian.PutUint32(push[8+i*4:12+i*4], spec.OutStrides[i])
		binary.LittleEndian.PutUint32(push[32+i*4:36+i*4], spec.CondStrides[i])
		binary.LittleEndian.PutUint32(push[56+i*4:60+i*4], spec.XStrides[i])
		binary.LittleEndian.PutUint32(push[80+i*4:84+i*4], spec.YStrides[i])
	}
	groups := (spec.Count + 255) / 256
	return s.dispatch(op, []*Buffer{condition, x, y, dst}, push[:], groups, 1, 1)
}

// EncodeCast records an elementwise dtype conversion (FP32, FP16, BF16, Int32).
func (s *Scope) EncodeCast(input, dst *Buffer, count uint32, srcDType, dstDType uint32) error {
	if input == nil || dst == nil {
		return fmt.Errorf("%w: nil cast buffer", ErrInvalid)
	}
	if count == 0 {
		return nil
	}
	if srcDType == dstDType {
		return s.EncodeCopy(input, dst)
	}
	var op Op
	switch {
	case srcDType == DTypeFloat32 && dstDType == DTypeFloat16:
		op = OpCastF32ToF16
	case srcDType == DTypeFloat16 && dstDType == DTypeFloat32:
		op = OpCastF16ToF32
	case srcDType == DTypeFloat32 && dstDType == DTypeBFloat16:
		op = OpCastF32ToBF16
	case srcDType == DTypeBFloat16 && dstDType == DTypeFloat32:
		op = OpCastBF16ToF32
	case srcDType == DTypeFloat16 && dstDType == DTypeBFloat16:
		op = OpCastF16ToBF16
	case srcDType == DTypeBFloat16 && dstDType == DTypeFloat16:
		op = OpCastBF16ToF16
	case srcDType == DTypeInt32 && dstDType == DTypeFloat32:
		op = OpCastI32ToF32
	case srcDType == DTypeFloat32 && dstDType == DTypeInt32:
		op = OpCastF32ToI32
	case srcDType == DTypeInt32 && dstDType == DTypeFloat16:
		op = OpCastI32ToF16
	case srcDType == DTypeFloat16 && dstDType == DTypeInt32:
		op = OpCastF16ToI32
	default:
		return fmt.Errorf("%w: cast %d -> %d", ErrUnsupported, srcDType, dstDType)
	}
	var push [4]byte
	binary.LittleEndian.PutUint32(push[0:4], count)
	groups := (count + 255) / 256
	return s.dispatch(op, []*Buffer{input, dst}, push[:], groups, 1, 1)
}

// EncodeConv2D records an NCHW 2D cross-correlation (standard, grouped, depthwise)
// with FP32 accumulation, optional bias, mixed weight/bias dtypes, and optional fused activation.
func (s *Scope) EncodeConv2D(input, weights, bias, dst *Buffer, spec device.Conv2DSpec) error {
	if input == nil || weights == nil || dst == nil {
		return fmt.Errorf("%w: nil conv2d buffer", ErrInvalid)
	}
	if spec.Batch == 0 || spec.OutChannels == 0 || spec.OutH == 0 || spec.OutW == 0 {
		return nil
	}
	if spec.Groups == 0 || spec.InChannels%spec.Groups != 0 || spec.OutChannels%spec.Groups != 0 {
		return fmt.Errorf("%w: invalid conv2d groups %d for channels (%d, %d)", ErrInvalid, spec.Groups, spec.InChannels, spec.OutChannels)
	}

	hasBias := uint32(0)
	biasBuf := weights
	if spec.HasBias && bias != nil {
		hasBias = 1
		biasBuf = bias
	}

	outChannelsPerGroup := spec.OutChannels / spec.Groups
	inChannelsPerGroup := spec.InChannels / spec.Groups
	outSpatial := spec.OutH * spec.OutW
	useDirect := inChannelsPerGroup == 1 || outChannelsPerGroup < 4 || spec.Batch*spec.Groups > 65535 || (outSpatial+31)/32 > 65535

	weightDType := spec.WeightDType
	var (
		op           Op
		gemmTileSize uint32 = 32
	)
	if spec.Float16 {
		weightDType = DTypeFloat16
		useCoopMat := !useDirect && s.runtime.hasCoopMatFP16 && spec.Groups == 1
		if spec.OutFloat32 {
			if useDirect {
				op = OpConv2DDirectF16OutF32
			} else if useCoopMat {
				op = OpConv2DGemmCoopMatF16OutF32
				gemmTileSize = 64
			} else {
				op = OpConv2DGemmF16OutF32
			}
		} else {
			if useDirect {
				op = OpConv2DDirectF16
			} else if useCoopMat {
				op = OpConv2DGemmCoopMatF16
				gemmTileSize = 64
			} else {
				op = OpConv2DGemmF16
			}
		}
	} else if weightDType == DTypeFloat32 && (hasBias == 0 || spec.BiasDType == DTypeFloat32) {
		if useDirect {
			op = OpConv2DDirectF32
		} else {
			op = OpConv2DGemmF32
		}
	} else {
		if useDirect {
			op = OpConv2DDirectF32Mixed
		} else if s.runtime.hasCoopMatFP16 && weightDType == DTypeFloat16 && spec.Groups == 1 {
			op = OpConv2DGemmCoopMatF32F16F32
			gemmTileSize = 64
		} else {
			op = OpConv2DGemmF32Mixed
		}
	}

	var push [80]byte
	binary.LittleEndian.PutUint32(push[0:4], spec.Batch)
	binary.LittleEndian.PutUint32(push[4:8], spec.InChannels)
	binary.LittleEndian.PutUint32(push[8:12], spec.InH)
	binary.LittleEndian.PutUint32(push[12:16], spec.InW)
	binary.LittleEndian.PutUint32(push[16:20], spec.OutChannels)
	binary.LittleEndian.PutUint32(push[20:24], spec.OutH)
	binary.LittleEndian.PutUint32(push[24:28], spec.OutW)
	binary.LittleEndian.PutUint32(push[28:32], spec.KernelH)
	binary.LittleEndian.PutUint32(push[32:36], spec.KernelW)
	binary.LittleEndian.PutUint32(push[36:40], spec.StrideH)
	binary.LittleEndian.PutUint32(push[40:44], spec.StrideW)
	binary.LittleEndian.PutUint32(push[44:48], spec.PadTop)
	binary.LittleEndian.PutUint32(push[48:52], spec.PadLeft)
	binary.LittleEndian.PutUint32(push[52:56], spec.DilationH)
	binary.LittleEndian.PutUint32(push[56:60], spec.DilationW)
	binary.LittleEndian.PutUint32(push[60:64], spec.Groups)
	binary.LittleEndian.PutUint32(push[64:68], weightDType)
	binary.LittleEndian.PutUint32(push[68:72], spec.BiasDType)
	binary.LittleEndian.PutUint32(push[72:76], hasBias)
	binary.LittleEndian.PutUint32(push[76:80], spec.Activation)

	if useDirect {
		gx := (spec.OutW + 15) / 16
		gy := (spec.OutH + 15) / 16
		gz := spec.Batch * spec.OutChannels
		return s.dispatch(op, []*Buffer{input, weights, biasBuf, dst}, push[:], gx, gy, gz)
	}
	gx := (outChannelsPerGroup + gemmTileSize - 1) / gemmTileSize
	gy := (outSpatial + gemmTileSize - 1) / gemmTileSize
	gz := spec.Batch * spec.Groups
	return s.dispatch(op, []*Buffer{input, weights, biasBuf, dst}, push[:], gx, gy, gz)
}

// EncodeConvTranspose2D records an NCHW 2D transposed convolution (standard or grouped).
func (s *Scope) EncodeConvTranspose2D(input, weights, bias, dst *Buffer, spec device.ConvTranspose2DSpec) error {
	if input == nil || weights == nil || dst == nil {
		return fmt.Errorf("%w: nil conv_transpose2d buffer", ErrInvalid)
	}
	if spec.Batch == 0 || spec.OutChannels == 0 || spec.OutH == 0 || spec.OutW == 0 {
		return nil
	}
	if spec.Groups == 0 || spec.InChannels%spec.Groups != 0 || spec.OutChannels%spec.Groups != 0 {
		return fmt.Errorf("%w: invalid conv_transpose2d groups %d", ErrInvalid, spec.Groups)
	}

	hasBias := uint32(0)
	biasBuf := weights
	if spec.HasBias && bias != nil {
		hasBias = 1
		biasBuf = bias
	}

	op := OpConvTranspose2DF32
	if spec.Float16 {
		op = OpConvTranspose2DF16
	}

	var push [68]byte
	binary.LittleEndian.PutUint32(push[0:4], spec.Batch)
	binary.LittleEndian.PutUint32(push[4:8], spec.InChannels)
	binary.LittleEndian.PutUint32(push[8:12], spec.InH)
	binary.LittleEndian.PutUint32(push[12:16], spec.InW)
	binary.LittleEndian.PutUint32(push[16:20], spec.OutChannels)
	binary.LittleEndian.PutUint32(push[20:24], spec.OutH)
	binary.LittleEndian.PutUint32(push[24:28], spec.OutW)
	binary.LittleEndian.PutUint32(push[28:32], spec.KernelH)
	binary.LittleEndian.PutUint32(push[32:36], spec.KernelW)
	binary.LittleEndian.PutUint32(push[36:40], spec.StrideH)
	binary.LittleEndian.PutUint32(push[40:44], spec.StrideW)
	binary.LittleEndian.PutUint32(push[44:48], spec.PadTop)
	binary.LittleEndian.PutUint32(push[48:52], spec.PadLeft)
	binary.LittleEndian.PutUint32(push[52:56], spec.DilationH)
	binary.LittleEndian.PutUint32(push[56:60], spec.DilationW)
	binary.LittleEndian.PutUint32(push[60:64], spec.Groups)
	binary.LittleEndian.PutUint32(push[64:68], hasBias)

	gx := (spec.OutW + 15) / 16
	gy := (spec.OutH + 15) / 16
	gz := spec.Batch * spec.OutChannels
	return s.dispatch(op, []*Buffer{input, weights, biasBuf, dst}, push[:], gx, gy, gz)
}

// EncodePool2D records an NCHW 2D MaxPool2D or AvgPool2D dispatch.
func (s *Scope) EncodePool2D(input, dst *Buffer, spec device.Pool2DSpec) error {
	if input == nil || dst == nil {
		return fmt.Errorf("%w: nil pool2d buffer", ErrInvalid)
	}
	if spec.ChannelsTotal == 0 || spec.OutH == 0 || spec.OutW == 0 {
		return nil
	}

	var op Op
	if spec.Average {
		op = OpAvgPool2DF32
		if spec.Float16 {
			op = OpAvgPool2DF16
		}
	} else {
		op = OpMaxPool2DF32
		if spec.Float16 {
			op = OpMaxPool2DF16
		}
	}

	countIncludePad := uint32(0)
	if spec.CountIncludePad {
		countIncludePad = 1
	}

	var push [56]byte
	binary.LittleEndian.PutUint32(push[0:4], spec.ChannelsTotal)
	binary.LittleEndian.PutUint32(push[4:8], spec.InH)
	binary.LittleEndian.PutUint32(push[8:12], spec.InW)
	binary.LittleEndian.PutUint32(push[12:16], spec.OutH)
	binary.LittleEndian.PutUint32(push[16:20], spec.OutW)
	binary.LittleEndian.PutUint32(push[20:24], spec.KernelH)
	binary.LittleEndian.PutUint32(push[24:28], spec.KernelW)
	binary.LittleEndian.PutUint32(push[28:32], spec.StrideH)
	binary.LittleEndian.PutUint32(push[32:36], spec.StrideW)
	binary.LittleEndian.PutUint32(push[36:40], spec.PadTop)
	binary.LittleEndian.PutUint32(push[40:44], spec.PadLeft)
	binary.LittleEndian.PutUint32(push[44:48], spec.DilationH)
	binary.LittleEndian.PutUint32(push[48:52], spec.DilationW)
	binary.LittleEndian.PutUint32(push[52:56], countIncludePad)

	gx := (spec.OutW + 15) / 16
	gy := (spec.OutH + 15) / 16
	return s.dispatch(op, []*Buffer{input, dst}, push[:], gx, gy, spec.ChannelsTotal)
}

// EncodeBatchNorm records channel-first BatchNorm with Float32 parameter buffers and Float32/Float16 I/O.
func (s *Scope) EncodeBatchNorm(input, scale, bias, mean, variance, dst *Buffer, batch, channels, spatial uint32, epsilon float32, float16 bool) error {
	if input == nil || scale == nil || bias == nil || mean == nil || variance == nil || dst == nil {
		return fmt.Errorf("%w: nil batchnorm buffer", ErrInvalid)
	}
	count := batch * channels * spatial
	if count == 0 {
		return nil
	}
	op := OpBatchNormF32
	if float16 {
		op = OpBatchNormF16
	}
	var push [16]byte
	binary.LittleEndian.PutUint32(push[0:4], count)
	binary.LittleEndian.PutUint32(push[4:8], channels)
	binary.LittleEndian.PutUint32(push[8:12], spatial)
	binary.LittleEndian.PutUint32(push[12:16], math.Float32bits(epsilon))
	groups := (count + 255) / 256
	return s.dispatch(op, []*Buffer{input, scale, bias, mean, variance, dst}, push[:], groups, 1, 1)
}

// EncodeResizeNearest2D records an NCHW 2D nearest-neighbor spatial resize.
func (s *Scope) EncodeResizeNearest2D(input, dst *Buffer, outer, inH, inW, outH, outW uint32, float16 bool) error {
	if input == nil || dst == nil {
		return fmt.Errorf("%w: nil resize nearest buffer", ErrInvalid)
	}
	count := outer * outH * outW
	if count == 0 {
		return nil
	}
	op := OpResizeNearest2DU32
	if float16 {
		op = OpResizeNearest2DU16
	}
	var push [24]byte
	binary.LittleEndian.PutUint32(push[0:4], outer)
	binary.LittleEndian.PutUint32(push[4:8], inH)
	binary.LittleEndian.PutUint32(push[8:12], inW)
	binary.LittleEndian.PutUint32(push[12:16], outH)
	binary.LittleEndian.PutUint32(push[16:20], outW)
	binary.LittleEndian.PutUint32(push[20:24], count)
	groups := (count + 255) / 256
	return s.dispatch(op, []*Buffer{input, dst}, push[:], groups, 1, 1)
}

// EncodeResizeBilinear2D records an NCHW 2D bilinear spatial resize.
func (s *Scope) EncodeResizeBilinear2D(input, dst *Buffer, spec device.Resize2DSpec) error {
	if input == nil || dst == nil {
		return fmt.Errorf("%w: nil resize bilinear buffer", ErrInvalid)
	}
	count := spec.Outer * spec.OutH * spec.OutW
	if count == 0 {
		return nil
	}
	op := OpResizeBilinear2DF32
	if spec.Float16 {
		op = OpResizeBilinear2DF16
	}
	alignCorners := uint32(0)
	if spec.AlignCorners {
		alignCorners = 1
	}
	var push [28]byte
	binary.LittleEndian.PutUint32(push[0:4], spec.Outer)
	binary.LittleEndian.PutUint32(push[4:8], spec.InH)
	binary.LittleEndian.PutUint32(push[8:12], spec.InW)
	binary.LittleEndian.PutUint32(push[12:16], spec.OutH)
	binary.LittleEndian.PutUint32(push[16:20], spec.OutW)
	binary.LittleEndian.PutUint32(push[20:24], count)
	binary.LittleEndian.PutUint32(push[24:28], alignCorners)
	groups := (count + 255) / 256
	return s.dispatch(op, []*Buffer{input, dst}, push[:], groups, 1, 1)
}

// EncodeResizeBicubic2D records an NCHW 2D Keys bicubic spatial resize.
func (s *Scope) EncodeResizeBicubic2D(input, dst *Buffer, spec device.Resize2DSpec) error {
	if input == nil || dst == nil {
		return fmt.Errorf("%w: nil resize bicubic buffer", ErrInvalid)
	}
	count := spec.Outer * spec.OutH * spec.OutW
	if count == 0 {
		return nil
	}
	op := OpResizeBicubic2DF32
	if spec.Float16 {
		op = OpResizeBicubic2DF16
	}
	alignCorners := uint32(0)
	if spec.AlignCorners {
		alignCorners = 1
	}
	excludeOutside := uint32(0)
	if spec.ExcludeOutside {
		excludeOutside = 1
	}
	var push [36]byte
	binary.LittleEndian.PutUint32(push[0:4], spec.Outer)
	binary.LittleEndian.PutUint32(push[4:8], spec.InH)
	binary.LittleEndian.PutUint32(push[8:12], spec.InW)
	binary.LittleEndian.PutUint32(push[12:16], spec.OutH)
	binary.LittleEndian.PutUint32(push[16:20], spec.OutW)
	binary.LittleEndian.PutUint32(push[20:24], count)
	binary.LittleEndian.PutUint32(push[24:28], alignCorners)
	binary.LittleEndian.PutUint32(push[28:32], math.Float32bits(spec.CubicCoeffA))
	binary.LittleEndian.PutUint32(push[32:36], excludeOutside)
	groups := (count + 255) / 256
	return s.dispatch(op, []*Buffer{input, dst}, push[:], groups, 1, 1)
}

// EncodePad records an N-D tensor pad (constant, reflect, edge) for Float32 or Float16 tensors.
func (s *Scope) EncodePad(input, dst *Buffer, spec device.PadSpec) error {
	if spec.Float16 {
		return s.encodePadRaw(input, dst, spec, uint32(float32ToFloat16Bits(spec.ConstantValue)), true)
	}
	return s.encodePadRaw(input, dst, spec, math.Float32bits(spec.ConstantValue), false)
}

// EncodePadInt32 records an N-D tensor pad (constant, reflect, edge) for Int32 tensors.
func (s *Scope) EncodePadInt32(input, dst *Buffer, spec device.PadSpec, constantValue int32) error {
	return s.encodePadRaw(input, dst, spec, uint32(constantValue), false)
}

func (s *Scope) encodePadRaw(input, dst *Buffer, spec device.PadSpec, constantBits uint32, is16Bit bool) error {
	if input == nil || dst == nil {
		return fmt.Errorf("%w: nil pad buffer", ErrInvalid)
	}
	if spec.Count == 0 {
		return nil
	}
	if spec.Mode > device.PadModeEdge {
		return fmt.Errorf("%w: unsupported pad mode %d", ErrUnsupported, spec.Mode)
	}
	op := OpPadU32
	if is16Bit {
		op = OpPadU16
	}
	var push [112]byte
	binary.LittleEndian.PutUint32(push[0:4], spec.Rank)
	binary.LittleEndian.PutUint32(push[4:8], spec.Count)
	binary.LittleEndian.PutUint32(push[8:12], uint32(spec.Mode))
	binary.LittleEndian.PutUint32(push[12:16], constantBits)
	for i := 0; i < 6; i++ {
		binary.LittleEndian.PutUint32(push[16+i*4:20+i*4], spec.InDims[i])
		binary.LittleEndian.PutUint32(push[40+i*4:44+i*4], spec.InStrides[i])
		binary.LittleEndian.PutUint32(push[64+i*4:68+i*4], spec.OutStrides[i])
		binary.LittleEndian.PutUint32(push[88+i*4:92+i*4], uint32(spec.PadBegin[i]))
	}
	groups := (spec.Count + 255) / 256
	return s.dispatch(op, []*Buffer{input, dst}, push[:], groups, 1, 1)
}

// EncodeLeakyReLU records NaN-preserving LeakyReLU (x > 0 ? x : x * alpha).
func (s *Scope) EncodeLeakyReLU(input, dst *Buffer, alpha float32, float16 bool) error {
	if input == nil || dst == nil {
		return fmt.Errorf("%w: nil leaky relu buffer", ErrInvalid)
	}
	elemBytes := uint64(4)
	op := OpLeakyReLUF32
	if float16 {
		elemBytes = 2
		op = OpLeakyReLUF16
	}
	count := uint32(dst.byteSize / elemBytes)
	if count == 0 {
		return nil
	}
	var push [8]byte
	binary.LittleEndian.PutUint32(push[0:4], count)
	binary.LittleEndian.PutUint32(push[4:8], math.Float32bits(alpha))
	groups := (count + 255) / 256
	return s.dispatch(op, []*Buffer{input, dst}, push[:], groups, 1, 1)
}

// EncodeGridSample2D records a 4D NCHW spatial grid sample (bilinear/nearest,
// zeros/border/reflection, align_corners false/true) with FP32 coordinate math.
func (s *Scope) EncodeGridSample2D(input, grid, dst *Buffer, spec device.GridSample2DSpec) error {
	if input == nil || grid == nil || dst == nil {
		return fmt.Errorf("%w: nil grid sample 2d buffer", ErrInvalid)
	}
	outHW := spec.OutH * spec.OutW
	if spec.Batch == 0 || spec.Channels == 0 || outHW == 0 {
		return nil
	}
	if spec.Mode > device.GridSampleNearest {
		return fmt.Errorf("%w: unsupported grid sample mode %d", ErrUnsupported, spec.Mode)
	}
	if spec.PaddingMode > device.GridSamplePadReflection {
		return fmt.Errorf("%w: unsupported grid sample padding mode %d", ErrUnsupported, spec.PaddingMode)
	}
	op := OpGridSample2DF32
	if spec.Float16 {
		op = OpGridSample2DF16
	}
	alignCorners := uint32(0)
	if spec.AlignCorners {
		alignCorners = 1
	}
	var push [36]byte
	binary.LittleEndian.PutUint32(push[0:4], spec.Batch)
	binary.LittleEndian.PutUint32(push[4:8], spec.Channels)
	binary.LittleEndian.PutUint32(push[8:12], spec.InH)
	binary.LittleEndian.PutUint32(push[12:16], spec.InW)
	binary.LittleEndian.PutUint32(push[16:20], spec.OutH)
	binary.LittleEndian.PutUint32(push[20:24], spec.OutW)
	binary.LittleEndian.PutUint32(push[24:28], uint32(spec.Mode))
	binary.LittleEndian.PutUint32(push[28:32], uint32(spec.PaddingMode))
	binary.LittleEndian.PutUint32(push[32:36], alignCorners)

	gx := (outHW + 63) / 64
	c4 := (spec.Channels + 3) / 4
	gy := (c4 + 3) / 4
	return s.dispatch(op, []*Buffer{input, grid, dst}, push[:], gx, gy, spec.Batch)
}

// EncodeTopK records a parallel bitonic TopK selection producing matching-dtype
// values and GPU-resident Int32 indices with smaller-index-first tie-breaking.
func (s *Scope) EncodeTopK(input, valuesDst, indicesDst *Buffer, spec device.TopKSpec) error {
	if input == nil || valuesDst == nil || indicesDst == nil {
		return fmt.Errorf("%w: nil topk buffer", ErrInvalid)
	}
	totalSlices := spec.Outer * spec.Inner
	if totalSlices == 0 || spec.AxisSize == 0 || spec.K == 0 {
		return nil
	}
	largest := uint32(0)
	if spec.Largest {
		largest = 1
	}

	if spec.K <= 1024 {
		var chunkSize uint32
		if spec.AxisSize <= 1024 {
			chunkSize = nextPow2U32(spec.AxisSize)
			if chunkSize < 2 {
				chunkSize = 2
			}
		} else {
			chunkSize = nextPow2U32(spec.K)
			if chunkSize < 32 {
				chunkSize = 32
			}
			if chunkSize > 1024 {
				chunkSize = 1024
			}
		}
		op := OpTopKStreamF32
		if spec.Float16 {
			op = OpTopKStreamF16
		}
		gx, gy := grid2D(totalSlices)
		var push [32]byte
		binary.LittleEndian.PutUint32(push[0:4], spec.Outer)
		binary.LittleEndian.PutUint32(push[4:8], spec.AxisSize)
		binary.LittleEndian.PutUint32(push[8:12], spec.Inner)
		binary.LittleEndian.PutUint32(push[12:16], spec.K)
		binary.LittleEndian.PutUint32(push[16:20], largest)
		binary.LittleEndian.PutUint32(push[20:24], chunkSize)
		binary.LittleEndian.PutUint32(push[24:28], totalSlices)
		binary.LittleEndian.PutUint32(push[28:32], gx)
		return s.dispatch(op, []*Buffer{input, valuesDst, indicesDst}, push[:], gx, gy, 1)
	}

	if spec.AxisSize <= 2048 {
		op := OpTopKFullF32
		if spec.Float16 {
			op = OpTopKFullF16
		}
		gx, gy := grid2D(totalSlices)
		var push [32]byte
		binary.LittleEndian.PutUint32(push[0:4], spec.Outer)
		binary.LittleEndian.PutUint32(push[4:8], spec.AxisSize)
		binary.LittleEndian.PutUint32(push[8:12], spec.Inner)
		binary.LittleEndian.PutUint32(push[12:16], spec.K)
		binary.LittleEndian.PutUint32(push[16:20], largest)
		binary.LittleEndian.PutUint32(push[20:24], 2048)
		binary.LittleEndian.PutUint32(push[24:28], totalSlices)
		binary.LittleEndian.PutUint32(push[28:32], gx)
		return s.dispatch(op, []*Buffer{input, valuesDst, indicesDst}, push[:], gx, gy, 1)
	}

	// Global bitonic sort in a Scope-owned scratch buffer for K > 1024 && AxisSize > 2048.
	padSize := nextPow2U32(spec.AxisSize)
	if padSize < 4096 {
		padSize = 4096
	}
	numBlocks := padSize / 2048
	pairBytes := uint64(totalSlices) * uint64(padSize) * 8
	pairBuf, err := s.runtime.NewByteBuffer(pairBytes)
	if err != nil {
		return err
	}
	s.addScratch(pairBuf)

	initOp := OpTopKGlobalInitF32
	extractOp := OpTopKGlobalExtractF32
	if spec.Float16 {
		initOp = OpTopKGlobalInitF16
		extractOp = OpTopKGlobalExtractF16
	}

	totalWGs := totalSlices * numBlocks
	gx, gy := grid2D(totalWGs)
	var initPush [28]byte
	binary.LittleEndian.PutUint32(initPush[0:4], spec.AxisSize)
	binary.LittleEndian.PutUint32(initPush[4:8], spec.Inner)
	binary.LittleEndian.PutUint32(initPush[8:12], largest)
	binary.LittleEndian.PutUint32(initPush[12:16], padSize)
	binary.LittleEndian.PutUint32(initPush[16:20], numBlocks)
	binary.LittleEndian.PutUint32(initPush[20:24], totalWGs)
	binary.LittleEndian.PutUint32(initPush[24:28], gx)
	if err := s.dispatch(initOp, []*Buffer{input, pairBuf}, initPush[:], gx, gy, 1); err != nil {
		return err
	}

	totalPairs := totalSlices * (padSize >> 1)
	pairGroups := (totalPairs + 255) / 256
	stepGX, stepGY := grid2D(pairGroups)
	for size := uint32(4096); size <= padSize; size <<= 1 {
		for stepStride := size >> 1; stepStride >= 2048; stepStride >>= 1 {
			var stepPush [24]byte
			binary.LittleEndian.PutUint32(stepPush[0:4], totalPairs)
			binary.LittleEndian.PutUint32(stepPush[4:8], padSize)
			binary.LittleEndian.PutUint32(stepPush[8:12], largest)
			binary.LittleEndian.PutUint32(stepPush[12:16], size)
			binary.LittleEndian.PutUint32(stepPush[16:20], stepStride)
			binary.LittleEndian.PutUint32(stepPush[20:24], stepGX)
			if err := s.dispatch(OpTopKGlobalStep, []*Buffer{pairBuf}, stepPush[:], stepGX, stepGY, 1); err != nil {
				return err
			}
		}
		var mergePush [24]byte
		binary.LittleEndian.PutUint32(mergePush[0:4], padSize)
		binary.LittleEndian.PutUint32(mergePush[4:8], largest)
		binary.LittleEndian.PutUint32(mergePush[8:12], size)
		binary.LittleEndian.PutUint32(mergePush[12:16], numBlocks)
		binary.LittleEndian.PutUint32(mergePush[16:20], totalWGs)
		binary.LittleEndian.PutUint32(mergePush[20:24], gx)
		if err := s.dispatch(OpTopKGlobalMerge, []*Buffer{pairBuf}, mergePush[:], gx, gy, 1); err != nil {
			return err
		}
	}

	totalOut := totalSlices * spec.K
	outGroups := (totalOut + 255) / 256
	outGX, outGY := grid2D(outGroups)
	var extractPush [20]byte
	binary.LittleEndian.PutUint32(extractPush[0:4], spec.Inner)
	binary.LittleEndian.PutUint32(extractPush[4:8], spec.K)
	binary.LittleEndian.PutUint32(extractPush[8:12], padSize)
	binary.LittleEndian.PutUint32(extractPush[12:16], totalOut)
	binary.LittleEndian.PutUint32(extractPush[16:20], outGX)
	return s.dispatch(extractOp, []*Buffer{pairBuf, valuesDst, indicesDst}, extractPush[:], outGX, outGY, 1)
}

// EncodeGatherElements records an ONNX GatherElements dispatch with Int32 GPU indices.
func (s *Scope) EncodeGatherElements(data, indices, dst *Buffer, spec device.GatherElementsSpec) error {
	if data == nil || indices == nil || dst == nil {
		return fmt.Errorf("%w: nil gather elements buffer", ErrInvalid)
	}
	if spec.Count == 0 {
		return nil
	}
	if spec.ElemBytes != 4 && spec.ElemBytes != 2 {
		return fmt.Errorf("%w: gather elements element width %d bytes", ErrUnsupported, spec.ElemBytes)
	}
	if spec.MatchingNonAxisDims && spec.Outer <= 65535 && (spec.OutAxisDim+15)/16 <= 65535 && (spec.Inner+15)/16 <= 65535 {
		op := OpGatherElements3DU32
		if spec.ElemBytes == 2 {
			op = OpGatherElements3DU16
		}
		var push [16]byte
		binary.LittleEndian.PutUint32(push[0:4], spec.Outer)
		binary.LittleEndian.PutUint32(push[4:8], spec.DataAxisDim)
		binary.LittleEndian.PutUint32(push[8:12], spec.OutAxisDim)
		binary.LittleEndian.PutUint32(push[12:16], spec.Inner)
		gx := (spec.Inner + 15) / 16
		gy := (spec.OutAxisDim + 15) / 16
		return s.dispatch(op, []*Buffer{data, indices, dst}, push[:], gx, gy, spec.Outer)
	}

	op := OpGatherElementsNDU32
	if spec.ElemBytes == 2 {
		op = OpGatherElementsNDU16
	}
	var push [64]byte
	binary.LittleEndian.PutUint32(push[0:4], spec.Rank)
	binary.LittleEndian.PutUint32(push[4:8], spec.Axis)
	binary.LittleEndian.PutUint32(push[8:12], spec.Count)
	binary.LittleEndian.PutUint32(push[12:16], spec.DataAxisDim)
	for i := 0; i < 6; i++ {
		binary.LittleEndian.PutUint32(push[16+i*4:20+i*4], spec.DataStrides[i])
		binary.LittleEndian.PutUint32(push[40+i*4:44+i*4], spec.OutStrides[i])
	}
	groups := (spec.Count + 255) / 256
	return s.dispatch(op, []*Buffer{data, indices, dst}, push[:], groups, 1, 1)
}

// EncodeGatherRows records a row gather from source[R, C] into destination[len(rows), C].
func (s *Scope) EncodeGatherRows(src, dst *Buffer, columns uint64, rows []int64, srcDType, dstDType uint32) error {
	if src == nil || dst == nil {
		return fmt.Errorf("%w: nil gather rows buffer", ErrInvalid)
	}
	if columns == 0 || len(rows) == 0 {
		return nil
	}
	if columns > math.MaxUint32 || len(rows) > math.MaxUint32 {
		return fmt.Errorf("%w: gather rows dimensions exceed uint32", ErrInvalid)
	}
	var op Op
	switch {
	case srcDType == dstDType && (srcDType == DTypeFloat32 || srcDType == DTypeInt32):
		op = OpGatherRowsU32
	case srcDType == dstDType && (srcDType == DTypeFloat16 || srcDType == DTypeBFloat16):
		op = OpGatherRowsU16
	case srcDType == DTypeFloat16 && dstDType == DTypeFloat32:
		op = OpGatherRowsF16ToF32
	case srcDType == DTypeBFloat16 && dstDType == DTypeFloat32:
		op = OpGatherRowsBF16ToF32
	default:
		return fmt.Errorf("%w: gather rows dtype conversion (%d -> %d)", ErrUnsupported, srcDType, dstDType)
	}

	// Fast path A: contiguous row slice with matching dtype lowers to a single
	// inline vkCmdCopyBuffer region copy (zero scratch alloc, zero shader dispatch,
	// zero PCIe staging transfer).
	contiguous := true
	firstRow := rows[0]
	for i, r := range rows {
		if r < 0 || r > math.MaxUint32 {
			return fmt.Errorf("%w: gather row index %d out of uint32 range", ErrInvalid, r)
		}
		if r != firstRow+int64(i) {
			contiguous = false
		}
	}
	if contiguous && srcDType == dstDType {
		var elemBytes uint64 = 4
		if srcDType == DTypeFloat16 || srcDType == DTypeBFloat16 {
			elemBytes = 2
		}
		rowBytes := columns * elemBytes
		srcByteOff := uint64(firstRow) * rowBytes
		copyBytes := uint64(len(rows)) * rowBytes
		if srcByteOff+copyBytes <= src.byteSize && copyBytes <= dst.byteSize {
			s.mu.Lock()
			defer s.mu.Unlock()
			if s.released || s.cScope == nil {
				return ErrClosed
			}
			if s.committed {
				return fmt.Errorf("%w: scope already committed", ErrInvalid)
			}
			if src.slab == nil || dst.slab == nil {
				return ErrClosed
			}
			rc := C.nn_vk_scope_copy(
				s.runtime.ctx,
				s.cScope,
				C.uint64_t(src.slab.buffer),
				C.uint64_t(src.offset+srcByteOff),
				C.uint64_t(dst.slab.buffer),
				C.uint64_t(dst.offset),
				C.uint64_t(copyBytes),
				&s.cgo.errBuf[0],
				errBufLen,
			)
			if rc != 0 {
				return fmt.Errorf("vulkan: gather rows copy: %s", C.GoString(&s.cgo.errBuf[0]))
			}
			return nil
		}
	}

	raw := make([]byte, len(rows)*4)
	for i, r := range rows {
		binary.LittleEndian.PutUint32(raw[i*4:i*4+4], uint32(r))
	}
	rowBuf, err := s.runtime.NewByteBuffer(uint64(len(raw)))
	if err != nil {
		return err
	}
	if len(raw) <= 65536 {
		// Fast path B: inline vkCmdUpdateBuffer directly in the scope command buffer
		// (zero PCIe transfer slot acquisition, zero extra queue submit or fence wait).
		s.mu.Lock()
		if s.released || s.cScope == nil {
			s.mu.Unlock()
			rowBuf.Release()
			return ErrClosed
		}
		if s.committed {
			s.mu.Unlock()
			rowBuf.Release()
			return fmt.Errorf("%w: scope already committed", ErrInvalid)
		}
		if rowBuf.slab == nil {
			s.mu.Unlock()
			rowBuf.Release()
			return ErrClosed
		}
		rc := C.nn_vk_scope_update_buffer(
			s.runtime.ctx,
			s.cScope,
			C.uint64_t(rowBuf.slab.buffer),
			C.uint64_t(rowBuf.offset),
			unsafe.Pointer(&raw[0]),
			C.uint64_t(len(raw)),
			&s.cgo.errBuf[0],
			errBufLen,
		)
		s.mu.Unlock()
		if rc != 0 {
			rowBuf.Release()
			return fmt.Errorf("vulkan: gather rows update buffer: %s", C.GoString(&s.cgo.errBuf[0]))
		}
	} else if err := rowBuf.UploadBytes(raw); err != nil {
		rowBuf.Release()
		return err
	}
	s.addScratch(rowBuf)

	var push [8]byte
	binary.LittleEndian.PutUint32(push[0:4], uint32(columns))
	binary.LittleEndian.PutUint32(push[4:8], uint32(len(rows)))
	gx := (uint32(columns) + 255) / 256
	gy := uint32(len(rows))
	if gy > 65535 {
		gy = 65535
	}
	return s.dispatch(op, []*Buffer{src, rowBuf, dst}, push[:], gx, gy, 1)
}

// EncodeTile records an N-D tensor tiling dispatch (up to rank 6).
func (s *Scope) EncodeTile(input, dst *Buffer, spec device.TileSpec) error {
	if input == nil || dst == nil {
		return fmt.Errorf("%w: nil tile buffer", ErrInvalid)
	}
	if spec.Count == 0 {
		return nil
	}
	if spec.ElemBytes != 4 && spec.ElemBytes != 2 {
		return fmt.Errorf("%w: tile element width %d bytes", ErrUnsupported, spec.ElemBytes)
	}
	op := OpTileU32
	if spec.ElemBytes == 2 {
		op = OpTileU16
	}
	var push [80]byte
	binary.LittleEndian.PutUint32(push[0:4], spec.Rank)
	binary.LittleEndian.PutUint32(push[4:8], spec.Count)
	for i := 0; i < 6; i++ {
		binary.LittleEndian.PutUint32(push[8+i*4:12+i*4], spec.InDims[i])
		binary.LittleEndian.PutUint32(push[32+i*4:36+i*4], spec.InStrides[i])
		binary.LittleEndian.PutUint32(push[56+i*4:60+i*4], spec.OutStrides[i])
	}
	groups := (spec.Count + 255) / 256
	return s.dispatch(op, []*Buffer{input, dst}, push[:], groups, 1, 1)
}

// EncodeReduceSum records an axis sum reduction with FP32 accumulation.
func (s *Scope) EncodeReduceSum(input, dst *Buffer, outer, axisSize, inner uint32, float16 bool) error {
	if input == nil || dst == nil {
		return fmt.Errorf("%w: nil reduce sum buffer", ErrInvalid)
	}
	if outer == 0 || axisSize == 0 || inner == 0 {
		return nil
	}
	if inner == 1 {
		op := OpReduceSumLastF32
		if float16 {
			op = OpReduceSumLastF16
		}
		gx, gy := grid2D(outer)
		var push [12]byte
		binary.LittleEndian.PutUint32(push[0:4], outer)
		binary.LittleEndian.PutUint32(push[4:8], axisSize)
		binary.LittleEndian.PutUint32(push[8:12], gx)
		return s.dispatch(op, []*Buffer{input, dst}, push[:], gx, gy, 1)
	}

	op := OpReduceSumStridedF32
	if float16 {
		op = OpReduceSumStridedF16
	}
	totalSlices := outer * inner
	groups := (totalSlices + 255) / 256
	gx, gy := grid2D(groups)
	var push [20]byte
	binary.LittleEndian.PutUint32(push[0:4], outer)
	binary.LittleEndian.PutUint32(push[4:8], axisSize)
	binary.LittleEndian.PutUint32(push[8:12], inner)
	binary.LittleEndian.PutUint32(push[12:16], totalSlices)
	binary.LittleEndian.PutUint32(push[16:20], gx)
	return s.dispatch(op, []*Buffer{input, dst}, push[:], gx, gy, 1)
}

// EncodeReduceSumInt32 records an Int32 axis sum reduction.
func (s *Scope) EncodeReduceSumInt32(input, dst *Buffer, outer, axisSize, inner uint32) error {
	if input == nil || dst == nil {
		return fmt.Errorf("%w: nil reduce sum buffer", ErrInvalid)
	}
	if outer == 0 || axisSize == 0 || inner == 0 {
		return nil
	}
	if inner == 1 {
		gx, gy := grid2D(outer)
		var push [12]byte
		binary.LittleEndian.PutUint32(push[0:4], outer)
		binary.LittleEndian.PutUint32(push[4:8], axisSize)
		binary.LittleEndian.PutUint32(push[8:12], gx)
		return s.dispatch(OpReduceSumLastI32, []*Buffer{input, dst}, push[:], gx, gy, 1)
	}

	totalSlices := outer * inner
	groups := (totalSlices + 255) / 256
	gx, gy := grid2D(groups)
	var push [20]byte
	binary.LittleEndian.PutUint32(push[0:4], outer)
	binary.LittleEndian.PutUint32(push[4:8], axisSize)
	binary.LittleEndian.PutUint32(push[8:12], inner)
	binary.LittleEndian.PutUint32(push[12:16], totalSlices)
	binary.LittleEndian.PutUint32(push[16:20], gx)
	return s.dispatch(OpReduceSumStridedI32, []*Buffer{input, dst}, push[:], gx, gy, 1)
}

// EncodeReduceMinMax records an axis min or max reduction with NaN propagation.
func (s *Scope) EncodeReduceMinMax(input, dst *Buffer, outer, axisSize, inner uint32, isMin, float16 bool) error {
	if input == nil || dst == nil {
		return fmt.Errorf("%w: nil reduce minmax buffer", ErrInvalid)
	}
	if outer == 0 || axisSize == 0 || inner == 0 {
		return nil
	}
	minFlag := uint32(0)
	if isMin {
		minFlag = 1
	}
	if inner == 1 {
		op := OpReduceMinMaxLastF32
		if float16 {
			op = OpReduceMinMaxLastF16
		}
		gx, gy := grid2D(outer)
		var push [16]byte
		binary.LittleEndian.PutUint32(push[0:4], outer)
		binary.LittleEndian.PutUint32(push[4:8], axisSize)
		binary.LittleEndian.PutUint32(push[8:12], minFlag)
		binary.LittleEndian.PutUint32(push[12:16], gx)
		return s.dispatch(op, []*Buffer{input, dst}, push[:], gx, gy, 1)
	}

	op := OpReduceMinMaxStridedF32
	if float16 {
		op = OpReduceMinMaxStridedF16
	}
	totalSlices := outer * inner
	groups := (totalSlices + 255) / 256
	gx, gy := grid2D(groups)
	var push [24]byte
	binary.LittleEndian.PutUint32(push[0:4], outer)
	binary.LittleEndian.PutUint32(push[4:8], axisSize)
	binary.LittleEndian.PutUint32(push[8:12], inner)
	binary.LittleEndian.PutUint32(push[12:16], minFlag)
	binary.LittleEndian.PutUint32(push[16:20], totalSlices)
	binary.LittleEndian.PutUint32(push[20:24], gx)
	return s.dispatch(op, []*Buffer{input, dst}, push[:], gx, gy, 1)
}

// EncodeArgMax records a last-axis ArgMax reduction into an Int32 destination buffer.
func (s *Scope) EncodeArgMax(input, dst *Buffer, rows, cols uint32, float16 bool) error {
	if input == nil || dst == nil {
		return fmt.Errorf("%w: nil argmax buffer", ErrInvalid)
	}
	if rows == 0 || cols == 0 {
		return nil
	}
	op := OpArgMaxF32
	if float16 {
		op = OpArgMaxF16
	}
	gx, gy := grid2D(rows)
	var push [12]byte
	binary.LittleEndian.PutUint32(push[0:4], rows)
	binary.LittleEndian.PutUint32(push[4:8], cols)
	binary.LittleEndian.PutUint32(push[8:12], gx)
	return s.dispatch(op, []*Buffer{input, dst}, push[:], gx, gy, 1)
}

// EncodeSwiGLUSplit records fused SiLU(gate) * up from a packed [rows, 2*hiddenDim] tensor.
func (s *Scope) EncodeSwiGLUSplit(packedGateUp, dst *Buffer, rows, hiddenDim uint32, float16 bool) error {
	if packedGateUp == nil || dst == nil {
		return fmt.Errorf("%w: nil swiglu split buffer", ErrInvalid)
	}
	total := rows * hiddenDim
	if total == 0 {
		return nil
	}
	op := OpSwiGLUSplitF32
	if float16 {
		op = OpSwiGLUSplitF16
	}
	var push [12]byte
	binary.LittleEndian.PutUint32(push[0:4], rows)
	binary.LittleEndian.PutUint32(push[4:8], hiddenDim)
	binary.LittleEndian.PutUint32(push[8:12], total)
	groups := (total + 255) / 256
	return s.dispatch(op, []*Buffer{packedGateUp, dst}, push[:], groups, 1, 1)
}

func (s *Scope) dispatch(op Op, bufs []*Buffer, push []byte, gx, gy, gz uint32) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.released || s.cScope == nil {
		return ErrClosed
	}
	if s.committed {
		return fmt.Errorf("%w: scope already committed", ErrInvalid)
	}
	if len(bufs) == 0 || len(bufs) > maxBindings {
		return fmt.Errorf("%w: invalid binding count %d (max %d)", ErrInvalid, len(bufs), maxBindings)
	}
	if len(push) > maxPushConstantBytes {
		return fmt.Errorf("%w: push constant size %d exceeds %d", ErrInvalid, len(push), maxPushConstantBytes)
	}

	pipeline, expectedBindings, err := s.runtime.pipelineFor(op)
	if err != nil {
		return err
	}
	if uint32(len(bufs)) != expectedBindings {
		return fmt.Errorf("%w: op %d expects %d bindings, got %d", ErrInvalid, op, expectedBindings, len(bufs))
	}

	cgo := s.cgo
	for i, b := range bufs {
		if b == nil || b.slab == nil {
			return ErrClosed
		}
		cgo.cBufs[i] = C.uint64_t(b.slab.buffer)
		cgo.cOffsets[i] = C.uint64_t(b.offset)
		cgo.cRanges[i] = C.uint64_t(b.byteSize)
	}

	var pushPtr unsafe.Pointer
	if len(push) > 0 {
		copy(cgo.pushBuf[:len(push)], push)
		pushPtr = unsafe.Pointer(&cgo.pushBuf[0])
	}

	rc := C.nn_vk_scope_dispatch(
		s.runtime.ctx,
		s.cScope,
		C.uint64_t(pipeline),
		C.uint32_t(len(bufs)),
		&cgo.cBufs[0],
		&cgo.cOffsets[0],
		&cgo.cRanges[0],
		pushPtr,
		C.uint32_t(len(push)),
		C.uint32_t(gx),
		C.uint32_t(gy),
		C.uint32_t(gz),
		&cgo.errBuf[0],
		errBufLen,
	)
	if rc != 0 {
		return fmt.Errorf("vulkan: dispatch: %s", C.GoString(&cgo.errBuf[0]))
	}
	return nil
}

// Commit ends command buffer recording and submits the scope once to the next
// compute queue (per-queue mutex in C guards ONLY vkQueueSubmit).
func (s *Scope) Commit() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.released || s.cScope == nil {
		return ErrClosed
	}
	if s.committed {
		return fmt.Errorf("%w: scope already committed", ErrInvalid)
	}

	rc := C.nn_vk_scope_end(s.runtime.ctx, s.cScope, &s.cgo.errBuf[0], errBufLen)
	if rc != 0 {
		return fmt.Errorf("vulkan: commit end: %s", C.GoString(&s.cgo.errBuf[0]))
	}

	rc = C.nn_vk_scope_submit(s.runtime.ctx, s.cScope, &s.cgo.errBuf[0], errBufLen)
	if rc != 0 {
		return fmt.Errorf("vulkan: commit submit: %s", C.GoString(&s.cgo.errBuf[0]))
	}
	s.committed = true
	s.runtime.submittedCommands.Add(1)
	return nil
}

// Wait blocks until the submitted scope fence signals completion.
func (s *Scope) Wait() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.released || s.cScope == nil {
		return ErrClosed
	}
	if !s.committed {
		return fmt.Errorf("%w: cannot wait on uncommitted scope", ErrInvalid)
	}
	if s.waited {
		return nil
	}

	rc := C.nn_vk_scope_wait(s.runtime.ctx, s.cScope, &s.cgo.errBuf[0], errBufLen)
	if rc != 0 {
		return fmt.Errorf("vulkan: wait: %s", C.GoString(&s.cgo.errBuf[0]))
	}
	s.waited = true
	s.runtime.completedCommands.Add(1)
	return nil
}

// Release resets and returns the scope to the runtime's scope pool (or destroys
// it if the pool is full or the runtime is closing).
func (s *Scope) Release() error {
	s.mu.Lock()
	if s.released {
		s.mu.Unlock()
		return nil
	}
	r := s.runtime
	if s.committed && !s.waited && s.cScope != nil && r != nil {
		_ = C.nn_vk_scope_wait(r.ctx, s.cScope, &s.cgo.errBuf[0], errBufLen)
		s.waited = true
	}
	s.released = true
	s.mu.Unlock()

	for i, buf := range s.scratch {
		if buf != nil {
			buf.Release()
			s.scratch[i] = nil
		}
	}
	s.scratch = s.scratch[:0]

	if s.cScope != nil && r != nil {
		r.liveScopes.Add(-1)
		pooled := false
		if !r.closed.Load() {
			r.scopePoolMu.Lock()
			if !r.closed.Load() && len(r.freeScopes) < maxPooledScopes {
				if C.nn_vk_scope_reset(r.ctx, s.cScope, &s.cgo.errBuf[0], errBufLen) == 0 {
					s.committed = false
					s.waited = false
					s.released = false
					r.freeScopes = append(r.freeScopes, s)
					pooled = true
				}
			}
			r.scopePoolMu.Unlock()
		}
		if !pooled {
			C.nn_vk_scope_destroy(r.ctx, s.cScope)
			s.cScope = nil
		}
	}
	return nil
}
