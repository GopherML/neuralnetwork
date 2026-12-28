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
	"unsafe"
)

const errBufLen = 512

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
// slab sub-allocator, staging ring, and compiled SPIR-V pipeline cache.
type Runtime struct {
	mu        sync.Mutex
	queueMu   sync.Mutex
	ctx       *C.nn_vk_context
	info      DeviceInfo
	allocator *slabAllocator
	pipelines [opCount]uint64
	closed    bool

	liveBuffers       int
	liveBufferBytes   uint64
	liveScopes        int
	submittedCommands uint64
	completedCommands uint64
	stagingUploads    uint64
	stagingDownloads  uint64
	directUploads     uint64
	directDownloads   uint64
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
		HasFloat16:                      cInfo.hasFloat16 != 0,
		Has16BitStorage:                 cInfo.has16BitStorage != 0,
		HasCooperativeMatrix:            cInfo.hasCooperativeMatrix != 0,
		IsUMA:                           cInfo.isUMA != 0,
	}

	r := &Runtime{
		ctx:  cCtx,
		info: info,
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
		LiveScopes:        r.liveScopes,
		SubmittedCommands: r.submittedCommands,
		CompletedCommands: r.completedCommands,
		StagingUploads:    r.stagingUploads,
		StagingDownloads:  r.stagingDownloads,
		DirectUploads:     r.directUploads,
		DirectDownloads:   r.directDownloads,
	}
}

// Close destroys all pooled slabs, pipelines, and the Vulkan device/instance.
func (r *Runtime) Close() error {
	if r == nil {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closed {
		return nil
	}
	r.closed = true

	for i := range r.pipelines {
		if r.pipelines[i] != 0 {
			C.nn_vk_destroy_pipeline(r.ctx, C.uint64_t(r.pipelines[i]))
			r.pipelines[i] = 0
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
	spec := shaderSpecs[op]

	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closed || r.ctx == nil {
		return 0, 0, ErrClosed
	}
	if p := r.pipelines[op]; p != 0 {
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
	)
	rc := C.nn_vk_create_pipeline(
		r.ctx,
		C.uint32_t(spec.bindings),
		(*C.uint8_t)(unsafe.Pointer(&spv[0])),
		C.size_t(len(spv)),
		&cPipe,
		&errBuf[0],
		errBufLen,
	)
	if rc != 0 {
		return 0, 0, fmt.Errorf("vulkan: compile %s: %s", spec.file, C.GoString(&errBuf[0]))
	}
	r.pipelines[op] = uint64(cPipe)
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
	if r.closed || r.ctx == nil {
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
	if b.slab.mapped != nil {
		dst := unsafe.Slice((*byte)(unsafe.Add(b.slab.mapped, b.offset)), b.byteSize)
		copy(dst, values)
		r.mu.Lock()
		r.directUploads++
		r.mu.Unlock()
		return nil
	}

	var errBuf [errBufLen]C.char
	r.queueMu.Lock()
	rc := C.nn_vk_staging_upload(
		r.ctx,
		C.uint64_t(b.slab.buffer),
		C.uint64_t(b.offset),
		unsafe.Pointer(&values[0]),
		C.uint64_t(len(values)),
		&errBuf[0],
		errBufLen,
	)
	r.queueMu.Unlock()
	if rc != 0 {
		return fmt.Errorf("vulkan: staging upload: %s", C.GoString(&errBuf[0]))
	}
	r.mu.Lock()
	r.stagingUploads++
	r.mu.Unlock()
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
	if b.slab.mapped != nil {
		src := unsafe.Slice((*byte)(unsafe.Add(b.slab.mapped, b.offset)), b.byteSize)
		copy(dst, src)
		r.mu.Lock()
		r.directDownloads++
		r.mu.Unlock()
		return nil
	}

	var errBuf [errBufLen]C.char
	r.queueMu.Lock()
	rc := C.nn_vk_staging_download(
		r.ctx,
		C.uint64_t(b.slab.buffer),
		C.uint64_t(b.offset),
		unsafe.Pointer(&dst[0]),
		C.uint64_t(len(dst)),
		&errBuf[0],
		errBufLen,
	)
	r.queueMu.Unlock()
	if rc != 0 {
		return fmt.Errorf("vulkan: staging download: %s", C.GoString(&errBuf[0]))
	}
	r.mu.Lock()
	r.stagingDownloads++
	r.mu.Unlock()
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
		if !r.closed && r.allocator != nil {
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
	committed bool
	waited    bool
	released  bool
}

// NewScope creates a new single-command-buffer recording scope.
func (r *Runtime) NewScope() (*Scope, error) {
	if r == nil {
		return nil, ErrClosed
	}
	r.mu.Lock()
	if r.closed || r.ctx == nil {
		r.mu.Unlock()
		return nil, ErrClosed
	}
	var (
		cScope *C.nn_vk_scope
		errBuf [errBufLen]C.char
	)
	rc := C.nn_vk_scope_create(r.ctx, &cScope, &errBuf[0], errBufLen)
	if rc != 0 {
		r.mu.Unlock()
		return nil, fmt.Errorf("vulkan: create scope: %s", C.GoString(&errBuf[0]))
	}
	r.liveScopes++
	r.mu.Unlock()
	return &Scope{
		runtime: r,
		cScope:  cScope,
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

	var errBuf [errBufLen]C.char
	rc := C.nn_vk_scope_copy(
		s.runtime.ctx,
		s.cScope,
		C.uint64_t(src.slab.buffer),
		C.uint64_t(src.offset),
		C.uint64_t(dst.slab.buffer),
		C.uint64_t(dst.offset),
		C.uint64_t(src.byteSize),
		&errBuf[0],
		errBufLen,
	)
	if rc != 0 {
		return fmt.Errorf("vulkan: copy: %s", C.GoString(&errBuf[0]))
	}
	return nil
}

// EncodeElementwise records a unary or binary FP32 elementwise dispatch.
func (s *Scope) EncodeElementwise(left, right, dst *Buffer, op Op) error {
	if left == nil || dst == nil {
		return fmt.Errorf("%w: nil elementwise buffer", ErrInvalid)
	}
	count := uint32(dst.byteSize / 4)
	if count == 0 {
		return nil
	}
	var push [4]byte
	binary.LittleEndian.PutUint32(push[0:4], count)
	groups := (count + 255) / 256

	var bufs []*Buffer
	if right != nil {
		bufs = []*Buffer{left, right, dst}
	} else {
		bufs = []*Buffer{left, dst}
	}
	return s.dispatch(op, bufs, push[:], groups, 1, 1)
}

// EncodeMatMul records a tiled FP32 matrix multiplication dispatch.
// When transposeB is false: C[M,N] = A[M,K] * B[K,N].
// When transposeB is true:  C[M,N] = A[M,K] * B[N,K]^T.
func (s *Scope) EncodeMatMul(left, right, dst *Buffer, m, n, k uint32, transposeB bool) error {
	if left == nil || right == nil || dst == nil {
		return fmt.Errorf("%w: nil matmul buffer", ErrInvalid)
	}
	if m == 0 || n == 0 || k == 0 {
		return nil
	}
	op := OpMatMul
	if transposeB {
		op = OpMatMulNT
	}
	var push [12]byte
	binary.LittleEndian.PutUint32(push[0:4], m)
	binary.LittleEndian.PutUint32(push[4:8], n)
	binary.LittleEndian.PutUint32(push[8:12], k)
	groupsX := (n + 31) / 32
	groupsY := (m + 31) / 32
	return s.dispatch(op, []*Buffer{left, right, dst}, push[:], groupsX, groupsY, 1)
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

	pipeline, expectedBindings, err := s.runtime.pipelineFor(op)
	if err != nil {
		return err
	}
	if uint32(len(bufs)) != expectedBindings {
		return fmt.Errorf("%w: op %d expects %d bindings, got %d", ErrInvalid, op, expectedBindings, len(bufs))
	}

	var (
		cBufs    [3]C.uint64_t
		cOffsets [3]C.uint64_t
		cRanges  [3]C.uint64_t
		errBuf   [errBufLen]C.char
	)
	for i, b := range bufs {
		if b == nil || b.slab == nil {
			return ErrClosed
		}
		cBufs[i] = C.uint64_t(b.slab.buffer)
		cOffsets[i] = C.uint64_t(b.offset)
		cRanges[i] = C.uint64_t(b.byteSize)
	}

	var pushPtr unsafe.Pointer
	if len(push) > 0 {
		pushPtr = unsafe.Pointer(&push[0])
	}

	rc := C.nn_vk_scope_dispatch(
		s.runtime.ctx,
		s.cScope,
		C.uint64_t(pipeline),
		C.uint32_t(len(bufs)),
		&cBufs[0],
		&cOffsets[0],
		&cRanges[0],
		pushPtr,
		C.uint32_t(len(push)),
		C.uint32_t(gx),
		C.uint32_t(gy),
		C.uint32_t(gz),
		&errBuf[0],
		errBufLen,
	)
	if rc != 0 {
		return fmt.Errorf("vulkan: dispatch: %s", C.GoString(&errBuf[0]))
	}
	return nil
}

// Commit ends command buffer recording and submits the scope once to the compute queue.
func (s *Scope) Commit() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.released || s.cScope == nil {
		return ErrClosed
	}
	if s.committed {
		return fmt.Errorf("%w: scope already committed", ErrInvalid)
	}

	var errBuf [errBufLen]C.char
	s.runtime.queueMu.Lock()
	rc := C.nn_vk_scope_commit(s.runtime.ctx, s.cScope, &errBuf[0], errBufLen)
	s.runtime.queueMu.Unlock()
	if rc != 0 {
		return fmt.Errorf("vulkan: commit: %s", C.GoString(&errBuf[0]))
	}
	s.committed = true
	s.runtime.mu.Lock()
	s.runtime.submittedCommands++
	s.runtime.mu.Unlock()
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

	var errBuf [errBufLen]C.char
	rc := C.nn_vk_scope_wait(s.runtime.ctx, s.cScope, &errBuf[0], errBufLen)
	if rc != 0 {
		return fmt.Errorf("vulkan: wait: %s", C.GoString(&errBuf[0]))
	}
	s.waited = true
	s.runtime.mu.Lock()
	s.runtime.completedCommands++
	s.runtime.mu.Unlock()
	return nil
}

// Release destroys the scope's command pool, descriptor pools, and fence.
func (s *Scope) Release() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.released {
		return nil
	}
	if s.committed && !s.waited && s.cScope != nil && s.runtime != nil {
		var errBuf [errBufLen]C.char
		_ = C.nn_vk_scope_wait(s.runtime.ctx, s.cScope, &errBuf[0], errBufLen)
		s.waited = true
	}
	s.released = true
	if s.cScope != nil && s.runtime != nil {
		C.nn_vk_scope_destroy(s.runtime.ctx, s.cScope)
		s.cScope = nil
		s.runtime.mu.Lock()
		s.runtime.liveScopes--
		s.runtime.mu.Unlock()
	}
	return nil
}
