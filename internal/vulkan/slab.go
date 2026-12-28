//go:build cgo && vulkan && !purego && (linux || darwin)

package vulkan

import (
	"fmt"
	"unsafe"
)

const (
	defaultSlabSize uint64 = 64 << 20  // 64 MiB
	maxPooledSlab   uint64 = 256 << 20 // 256 MiB
	minSubAllocStep uint64 = 256
)

type freeSpan struct {
	offset uint64
	size   uint64
}

type memorySlab struct {
	buffer    uint64
	memory    uint64
	mapped    unsafe.Pointer
	size      uint64
	allocSize uint64
	free      []freeSpan
	liveCount int
}

type slabAllocator struct {
	align       uint64
	initialSize uint64
	maxPoolSize uint64
	hostMap     bool
	slabs       []*memorySlab
	totalBytes  uint64
	allocFn     func(size uint64, hostMap bool) (buffer, memory uint64, mapped unsafe.Pointer, allocSize uint64, err error)
	freeFn      func(buffer, memory uint64, wasMapped bool)
}

func newSlabAllocator(
	minOffsetAlign uint64,
	maxStorageRange uint32,
	initialSize uint64,
	hostMap bool,
	allocFn func(size uint64, hostMap bool) (buffer, memory uint64, mapped unsafe.Pointer, allocSize uint64, err error),
	freeFn func(buffer, memory uint64, wasMapped bool),
) *slabAllocator {
	align := minSubAllocStep
	if minOffsetAlign > align {
		align = nextPowerOfTwo(minOffsetAlign)
	}
	if initialSize == 0 {
		initialSize = defaultSlabSize
	}
	maxPool := maxPooledSlab
	if maxStorageRange > 0 && uint64(maxStorageRange) < maxPool {
		maxPool = uint64(maxStorageRange)
	}
	if initialSize > maxPool {
		initialSize = maxPool
	}
	initialSize = alignUp(initialSize, align)
	return &slabAllocator{
		align:       align,
		initialSize: initialSize,
		maxPoolSize: maxPool,
		hostMap:     hostMap,
		allocFn:     allocFn,
		freeFn:      freeFn,
	}
}

func (a *slabAllocator) alloc(logicalSize uint64) (slab *memorySlab, offset, alignedSize uint64, err error) {
	if logicalSize == 0 {
		return nil, 0, 0, fmt.Errorf("%w: allocation size must be positive", ErrInvalid)
	}
	alignedSize = alignUp(logicalSize, a.align)

	// First-fit search across existing pooled slabs.
	for _, s := range a.slabs {
		for i, sp := range s.free {
			if sp.size >= alignedSize {
				offset = sp.offset
				if sp.size == alignedSize {
					s.free = append(s.free[:i], s.free[i+1:]...)
				} else {
					s.free[i].offset += alignedSize
					s.free[i].size -= alignedSize
				}
				s.liveCount++
				return s, offset, alignedSize, nil
			}
		}
	}

	// Choose next slab size: grow 64 MiB -> 128 MiB -> 256 MiB, or exact aligned size if oversized.
	slabSize := a.initialSize
	if len(a.slabs) > 0 {
		next := a.slabs[len(a.slabs)-1].size * 2
		if next > a.maxPoolSize {
			next = a.maxPoolSize
		}
		if next > slabSize {
			slabSize = next
		}
	}
	if alignedSize > slabSize {
		slabSize = alignedSize
	}
	slabSize = alignUp(slabSize, a.align)

	buf, mem, mapped, allocBytes, err := a.allocFn(slabSize, a.hostMap)
	if err != nil {
		return nil, 0, 0, err
	}

	s := &memorySlab{
		buffer:    buf,
		memory:    mem,
		mapped:    mapped,
		size:      slabSize,
		allocSize: allocBytes,
		liveCount: 1,
	}
	if slabSize > alignedSize {
		s.free = []freeSpan{{offset: alignedSize, size: slabSize - alignedSize}}
	}
	a.slabs = append(a.slabs, s)
	a.totalBytes += allocBytes
	return s, 0, alignedSize, nil
}

func (a *slabAllocator) free(s *memorySlab, offset, alignedSize uint64) {
	if s == nil || alignedSize == 0 {
		return
	}
	s.liveCount--

	// Insert span in ascending offset order and coalesce neighbors.
	idx := 0
	for idx < len(s.free) && s.free[idx].offset < offset {
		idx++
	}
	s.free = append(s.free, freeSpan{})
	copy(s.free[idx+1:], s.free[idx:])
	s.free[idx] = freeSpan{offset: offset, size: alignedSize}

	// Coalesce with next span.
	if idx+1 < len(s.free) && s.free[idx].offset+s.free[idx].size == s.free[idx+1].offset {
		s.free[idx].size += s.free[idx+1].size
		s.free = append(s.free[:idx+1], s.free[idx+2:]...)
	}
	// Coalesce with previous span.
	if idx > 0 && s.free[idx-1].offset+s.free[idx-1].size == s.free[idx].offset {
		s.free[idx-1].size += s.free[idx].size
		s.free = append(s.free[:idx], s.free[idx+1:]...)
	}
}

func (a *slabAllocator) destroyAll() {
	for _, s := range a.slabs {
		a.freeFn(s.buffer, s.memory, s.mapped != nil)
	}
	a.slabs = nil
	a.totalBytes = 0
}

func alignUp(v, align uint64) uint64 {
	if align <= 1 {
		return v
	}
	return (v + align - 1) &^ (align - 1)
}

func nextPowerOfTwo(v uint64) uint64 {
	if v <= 1 {
		return 1
	}
	v--
	v |= v >> 1
	v |= v >> 2
	v |= v >> 4
	v |= v >> 8
	v |= v >> 16
	v |= v >> 32
	return v + 1
}
