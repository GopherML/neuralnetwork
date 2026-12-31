package gpu

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"sync"

	"github.com/GopherML/neuralnetwork/internal/device"
)

const (
	inlineKVAppendSlab  = 32
	maxPooledLeaseMaps  = 16
	defaultLeaseMapCap  = 64
	viewChunkSize       = 64
	maxPooledViewChunks = 32
)

type kvAppendEntry struct {
	handle KVAppend
	state  kvAppendState
}

type scopeHandle struct {
	scope Scope
	state scopeState
}

func newScope(device *deviceState, commands commandBuffer) (out *Scope) {
	var h scopeHandle
	h.state.device = device
	h.state.commands = commands
	if n := len(device.leaseMapsPool); n > 0 {
		h.state.leases = device.leaseMapsPool[n-1]
		device.leaseMapsPool[n-1] = nil
		device.leaseMapsPool = device.leaseMapsPool[:n-1]
	} else {
		h.state.leases = make(map[*tensorStorage]tensorAccess, defaultLeaseMapCap)
	}
	h.scope.state = &h.state
	return &h.scope
}

// Scope records ordered operations for one explicit submission. Close releases
// the scope. Copies of a Scope handle refer to the same recording and lifetime.
type Scope struct {
	state *scopeState
}

type scopeStatus uint8

const (
	scopeRecording scopeStatus = iota
	scopePoisoned
	scopeDiscarded
	scopeSubmitted
	scopeFinished
	scopeClosed
)

type tensorAccess uint8

const (
	readAccess tensorAccess = iota + 1
	writeAccess
)

type scopeCompletion struct {
	done chan struct{}
	err  error
}

type scopeState struct {
	mutex          sync.Mutex // Acquire before the device mutex when both are needed.
	device         *deviceState
	commands       commandBuffer
	leases         map[*tensorStorage]tensorAccess
	kvAppendCount  int
	kvAppendSlab   [inlineKVAppendSlab]kvAppendEntry
	kvAppends      []*kvAppendState
	viewCount      int
	viewSlab       [viewChunkSize]tensorHandle
	viewChunks     [][]tensorHandle
	viewChunksBuf  [16][]tensorHandle
	status         scopeStatus
	completion     *scopeCompletion
	completionSlot scopeCompletion
	result         error
}

func (s *scopeState) allocViewLocked() (h *tensorHandle) {
	if s.viewCount < viewChunkSize {
		h = &s.viewSlab[s.viewCount]
		s.viewCount++
		return h
	}
	var (
		overflowIdx = s.viewCount - viewChunkSize
		chunkIdx    = overflowIdx / viewChunkSize
		slotIdx     = overflowIdx % viewChunkSize
	)
	if chunkIdx == len(s.viewChunks) {
		var chunk []tensorHandle
		if n := len(s.device.viewChunksPool); n > 0 {
			chunk = s.device.viewChunksPool[n-1]
			s.device.viewChunksPool[n-1] = nil
			s.device.viewChunksPool = s.device.viewChunksPool[:n-1]
		} else {
			chunk = make([]tensorHandle, viewChunkSize)
		}
		if s.viewChunks == nil {
			s.viewChunks = s.viewChunksBuf[:0]
		}
		s.viewChunks = append(s.viewChunks, chunk)
	}
	s.viewCount++
	return &s.viewChunks[chunkIdx][slotIdx]
}

// View returns a zero-copy Tensor sharing source's underlying device allocation
// with a new contiguous row-major shape of identical element count. The view
// handle is allocated from this Scope's slab (zero heap allocations for rank <= 6)
// and is owned by the Scope: it may be closed early safely and idempotently, any
// still-open scope-owned views are closed automatically when the Scope finishes
// or closes, and the returned handle must not be used after Scope.Close().
func (s *Scope) View(source *Tensor, shape []int64) (out *Tensor, err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return nil, err
	}
	defer state.mutex.Unlock()

	if source == nil || source.state == nil {
		return nil, ErrClosed
	}

	var (
		srcState = source.state
		storage  = srcState.storage
	)
	state.device.mutex.Lock()
	defer state.device.mutex.Unlock()
	if storage.device != state.device {
		return nil, fmt.Errorf("gpu: view tensor: %w: tensor belongs to another device", ErrInvalid)
	}
	if srcState.closed {
		return nil, ErrClosed
	}
	if err = validateViewLayout(storage, shape); err != nil {
		return nil, err
	}

	var h = state.allocViewLocked()
	storage.liveHandles++
	h.state.storage = storage
	h.state.setShape(shape)
	h.state.closed = false
	h.state.scopeOwned = true
	h.tensor.state = &h.state
	return &h.tensor, nil
}

func (s *scopeState) allocKVAppendLocked(cache *kvCacheState, length int64) (update *kvAppendState, handle *KVAppend) {
	var entry *kvAppendEntry
	if s.kvAppendCount < len(s.kvAppendSlab) {
		entry = &s.kvAppendSlab[s.kvAppendCount]
		s.kvAppendCount++
	} else {
		entry = new(kvAppendEntry)
		s.kvAppends = append(s.kvAppends, &entry.state)
	}
	entry.state = kvAppendState{cache: cache, scope: s, length: length}
	entry.handle.state = &entry.state
	return &entry.state, &entry.handle
}

// Fill records a full FP32 write using the given scalar.
func (s *Scope) Fill(destination *Tensor, value float32) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if destination == nil || destination.state == nil {
		return state.reject("fill", fmt.Errorf("%w: missing destination", ErrInvalid))
	}
	var dstStorage = destination.state.storage
	if dstStorage.dtype != Float32 && dstStorage.dtype != Float16 {
		return state.reject("fill", fmt.Errorf("%w: fill requires float32 or float16 tensor, got %s", ErrInvalid, dstStorage.dtype))
	}
	if dstStorage.count > math.MaxUint32 {
		return state.reject("fill", fmt.Errorf("%w: element count exceeds the Metal fill index range", ErrInvalid))
	}
	if err = state.acquire(destination); err != nil {
		return state.reject("fill", err)
	}
	if err = state.commands.encodeFill(dstStorage.buffer, value, dstStorage.dtype); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode fill: %w", err)
	}
	return nil
}

// Copy records a full transfer between distinct tensors of identical shape and
// DType on this device. An earlier write in the same scope can initialize source.
func (s *Scope) Copy(source, destination *Tensor) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if source == nil || source.state == nil || destination == nil || destination.state == nil {
		return state.reject("copy", fmt.Errorf("%w: missing source or destination", ErrInvalid))
	}
	var (
		srcStorage = source.state.storage
		dstStorage = destination.state.storage
	)
	if srcStorage.dtype != dstStorage.dtype {
		return state.reject("copy", fmt.Errorf("%w: tensor dtypes differ (%s vs %s)", ErrInvalid, srcStorage.dtype, dstStorage.dtype))
	}
	if !slices.Equal(source.state.shape, destination.state.shape) {
		return state.reject("copy", fmt.Errorf("%w: tensor shapes differ", ErrInvalid))
	}
	if err = state.acquire(destination, source); err != nil {
		return state.reject("copy", err)
	}
	if err = state.commands.encodeCopy(srcStorage.buffer, dstStorage.buffer); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode copy: %w", err)
	}
	return nil
}

// Cast records an elementwise conversion between any non-quantized floating-point
// dtypes (Float32, Float16, BFloat16) for tensors of identical shape on this
// device with at most 2³²−1 elements. Matching dtypes fast-path to a device
// blit copy. Cross-dtype conversions follow IEEE-754 round-to-nearest-even
// semantics matching Float32ToFloat16 and Float32ToBFloat16. Destination must
// not alias input (including through Tensor.View).
func (s *Scope) Cast(input, destination *Tensor) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if input == nil || input.state == nil || destination == nil || destination.state == nil {
		return state.reject("cast", fmt.Errorf("%w: missing input or destination", ErrInvalid))
	}
	var (
		srcStorage = input.state.storage
		dstStorage = destination.state.storage
		srcDType   = srcStorage.dtype
		dstDType   = dstStorage.dtype
	)
	var supportedCast = (srcDType.isFloating() && dstDType.isFloating()) ||
		(srcDType == Int32 && dstDType == Int32) ||
		((srcDType == Float32 || srcDType == Float16) && dstDType == Int32) ||
		(srcDType == Int32 && (dstDType == Float32 || dstDType == Float16))
	if !supportedCast {
		return state.reject("cast", fmt.Errorf("%w: unsupported cast dtype pair %s to %s", ErrInvalid, srcDType, dstDType))
	}
	if !slices.Equal(input.state.shape, destination.state.shape) {
		return state.reject("cast", fmt.Errorf("%w: tensor shapes differ", ErrInvalid))
	}
	if dstStorage.count > math.MaxUint32 {
		return state.reject("cast", fmt.Errorf("%w: tensor element count exceeds the Metal cast index range", ErrInvalid))
	}
	if err = state.acquire(destination, input); err != nil {
		return state.reject("cast", err)
	}
	if srcDType == dstDType {
		if err = state.commands.encodeCopy(srcStorage.buffer, dstStorage.buffer); err != nil {
			state.status = scopePoisoned
			return fmt.Errorf("gpu: encode cast copy: %w", err)
		}
		return nil
	}
	if err = state.commands.encodeCast(srcStorage.buffer, dstStorage.buffer, uint32(dstStorage.count), srcDType, dstDType); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode cast: %w", err)
	}
	return nil
}

// GatherRows records a full copy from source[R,C] into destination[len(rows),C].
// Supported DType combinations are matching dtypes (Float32→Float32,
// Float16→Float16, BFloat16→BFloat16, Q8_0→Q8_0, Q4_0→Q4_0, Q4_1→Q4_1,
// Q4_K→Q4_K, Q6_K→Q6_K) and dequantizing gathers into Float32
// (Float16→Float32, BFloat16→Float32, Q8_0→Float32, Q4_0→Float32,
// Q4_1→Float32, Q4_K→Float32, Q6_K→Float32). Each row index is zero-based, and
// repeated indices are allowed. The indices are consumed during recording.
// Source must be initialized or written earlier in this scope. Destination must
// be distinct (including through Tensor.View) and on the same device.
func (s *Scope) GatherRows(source *Tensor, rows []int64, destination *Tensor) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if source == nil || source.state == nil || len(source.state.shape) != 2 ||
		destination == nil || destination.state == nil || len(destination.state.shape) != 2 {
		return state.reject("gather rows", fmt.Errorf("%w: operands must be rank-two tensors", ErrInvalid))
	}
	var (
		srcStorage = source.state.storage
		dstStorage = destination.state.storage
		srcDType   = srcStorage.dtype
		dstDType   = dstStorage.dtype
	)
	var supportedDType = srcDType.Valid() && dstDType.Valid() &&
		(srcDType == dstDType || (dstDType == Float32 && (srcDType.is16Bit() || srcDType.IsQuantized())))
	if !supportedDType {
		return state.reject("gather rows", fmt.Errorf("%w: unsupported gather dtype conversion %s to %s", ErrInvalid, srcDType, dstDType))
	}
	var (
		sourceRows = source.state.shape[0]
		columns    = source.state.shape[1]
	)
	if len(rows) == 0 || destination.state.shape[0] != int64(len(rows)) || destination.state.shape[1] != columns {
		return state.reject("gather rows", fmt.Errorf("%w: destination must match the index count and source width", ErrInvalid))
	}
	if srcDType.IsQuantized() && columns%int64(srcDType.BlockSize()) != 0 {
		return state.reject("gather rows", fmt.Errorf("%w: %s column count %d must be a multiple of %d", ErrInvalid, srcDType, columns, srcDType.BlockSize()))
	}
	if (srcDType != dstDType || srcDType.IsQuantized()) && uint64(columns) > math.MaxUint32 {
		return state.reject("gather rows", fmt.Errorf("%w: column count exceeds the Metal mixed gather index range", ErrInvalid))
	}
	for i, row := range rows {
		if row < 0 || row >= sourceRows {
			return state.reject("gather rows", fmt.Errorf("%w: row index %d at offset %d is outside [0,%d)", ErrInvalid, row, i, sourceRows))
		}
	}
	if err = state.acquire(destination, source); err != nil {
		return state.reject("gather rows", err)
	}
	if err = state.commands.encodeGatherRows(srcStorage.buffer, dstStorage.buffer, uint64(columns), rows, srcDType, dstDType); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode gather rows: %w", err)
	}
	return nil
}

// Add records an elementwise sum for matching Float32 or Float16 tensors.
// Operands must have identical shapes and matching DType, contain at most
// 2³²−1 elements each, and belong to the scope's device. Inputs may share an
// allocation and must be initialized or written earlier in this scope.
// Destination must be distinct from the inputs and is fully overwritten.
// Float16 inputs are summed in FP32 and converted to Float16 on store.
// Addition follows FP32 arithmetic, including NaN for opposing infinities.
// NaN payloads, signed zero and subnormal preservation are unspecified.
func (s *Scope) Add(left, right, destination *Tensor) (err error) {
	return s.elementwise("add", device.ElementwiseAdd, destination, left, right)
}

// Mul records an elementwise FP32 product with the shape and ownership rules
// of Add. NaNs propagate, and zero times infinity produces NaN.
func (s *Scope) Mul(left, right, destination *Tensor) (err error) {
	return s.elementwise("mul", device.ElementwiseMul, destination, left, right)
}

// Sub records an elementwise FP32 difference (left - right) with the shape and
// ownership rules of Add. Subtraction follows IEEE-754 FP32 arithmetic.
func (s *Scope) Sub(left, right, destination *Tensor) (err error) {
	return s.elementwise("sub", device.ElementwiseSub, destination, left, right)
}

// Div records an elementwise FP32 quotient (left / right) with the shape and
// ownership rules of Add. Division follows IEEE-754 FP32 arithmetic, including
// ±Inf for nonzero division by zero and NaN for 0/0 or Inf/Inf.
func (s *Scope) Div(left, right, destination *Tensor) (err error) {
	return s.elementwise("div", device.ElementwiseDiv, destination, left, right)
}

// Scale records input * scale in FP32 into destination with the shape and
// ownership rules of SiLU. Scale may be any float32 value (including zero,
// ±Inf, or NaN), following IEEE-754 multiplication semantics.
func (s *Scope) Scale(input, destination *Tensor, scale float32) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if input == nil || input.state == nil || destination == nil || destination.state == nil {
		return state.reject("scale", fmt.Errorf("%w: missing input or destination", ErrInvalid))
	}
	var (
		srcStorage = input.state.storage
		dstStorage = destination.state.storage
	)
	if srcStorage.dtype != Float32 && srcStorage.dtype != Float16 {
		return state.reject("scale", fmt.Errorf("%w: scale requires float32 or float16 tensors, got %s", ErrInvalid, srcStorage.dtype))
	}
	if dstStorage.dtype != srcStorage.dtype {
		return state.reject("scale", fmt.Errorf("%w: scale requires matching %s tensors, got %s", ErrInvalid, srcStorage.dtype, dstStorage.dtype))
	}
	if !slices.Equal(input.state.shape, destination.state.shape) {
		return state.reject("scale", fmt.Errorf("%w: tensor shapes differ", ErrInvalid))
	}
	if dstStorage.count > math.MaxUint32 {
		return state.reject("scale", fmt.Errorf("%w: tensor element count exceeds the Metal scale index range", ErrInvalid))
	}
	if err = state.acquire(destination, input); err != nil {
		return state.reject("scale", err)
	}
	if err = state.commands.encodeScale(srcStorage.buffer, dstStorage.buffer, scale, dstStorage.dtype); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode scale: %w", err)
	}
	return nil
}

// AddRowVector records an in-place FP32 row-vector addition
// (values[..., c] += rowVector[c]) for a tensor of rank 2 or higher and a
// 1D rowVector matching its trailing dimension. Both tensors must be Float32
// on the scope's device, must not alias each other (including through
// Tensor.View), and must have rows, cols, and element count within uint32.
func (s *Scope) AddRowVector(values, rowVector *Tensor) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if values == nil || values.state == nil || rowVector == nil || rowVector.state == nil {
		return state.reject("add row vector", fmt.Errorf("%w: missing values or row vector", ErrInvalid))
	}
	var (
		valStorage = values.state.storage
		rowStorage = rowVector.state.storage
	)
	if valStorage.dtype != Float32 && valStorage.dtype != Float16 {
		return state.reject("add row vector", fmt.Errorf("%w: add row vector requires float32 or float16 tensors, got %s", ErrInvalid, valStorage.dtype))
	}
	if rowStorage.dtype != valStorage.dtype {
		return state.reject("add row vector", fmt.Errorf("%w: add row vector requires matching %s tensors, got %s", ErrInvalid, valStorage.dtype, rowStorage.dtype))
	}
	if valStorage == rowStorage {
		return state.reject("add row vector", fmt.Errorf("%w: values and row vector must not alias", ErrInvalid))
	}
	if len(values.state.shape) < 2 {
		return state.reject("add row vector", fmt.Errorf("%w: values must have rank at least 2, got %d", ErrInvalid, len(values.state.shape)))
	}
	if len(rowVector.state.shape) != 1 {
		return state.reject("add row vector", fmt.Errorf("%w: row vector must be 1D, got rank %d", ErrInvalid, len(rowVector.state.shape)))
	}
	var (
		cols = values.state.shape[len(values.state.shape)-1]
		rows = int64(1)
	)
	if rowVector.state.shape[0] != cols {
		return state.reject("add row vector", fmt.Errorf("%w: row vector length %d does not match trailing dimension %d", ErrInvalid, rowVector.state.shape[0], cols))
	}
	for _, dim := range values.state.shape[:len(values.state.shape)-1] {
		rows *= dim
	}
	if rows <= 0 || cols <= 0 || rows > math.MaxUint32 || cols > math.MaxUint32 || valStorage.count > math.MaxUint32 {
		return state.reject("add row vector", fmt.Errorf("%w: tensor dimensions exceed the Metal add row vector index range", ErrInvalid))
	}
	if err = state.acquire(values, rowVector); err != nil {
		return state.reject("add row vector", err)
	}
	if err = state.commands.encodeAddRowVector(valStorage.buffer, rowStorage.buffer, uint32(rows), uint32(cols), valStorage.dtype); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode add row vector: %w", err)
	}
	return nil
}

// Sqrt records elementwise FP32 square root into destination with the shape
// and ownership rules of SiLU.
func (s *Scope) Sqrt(input, destination *Tensor) (err error) {
	return s.elementwise("sqrt", device.ElementwiseSqrt, destination, input)
}

// Abs records elementwise absolute value into destination. It uses the shape,
// Float32/Float16 dtype, and ownership rules of Add. NaN propagates and
// signed infinities map to positive infinity.
func (s *Scope) Abs(input, destination *Tensor) (err error) {
	return s.elementwise("abs", device.ElementwiseAbs, destination, input)
}

// Exp records elementwise natural exponential (e^x) into destination. It uses
// the shape, Float32/Float16 dtype, and ownership rules of Add. NaN
// propagates, +Inf yields +Inf, and -Inf yields 0.
func (s *Scope) Exp(input, destination *Tensor) (err error) {
	return s.elementwise("exp", device.ElementwiseExp, destination, input)
}

// Erf records the elementwise Gaussian error function into destination. It
// uses the shape, Float32/Float16 dtype, and ownership rules of Add. NaN
// propagates and ±Inf saturate cleanly to ±1.0.
func (s *Scope) Erf(input, destination *Tensor) (err error) {
	return s.elementwise("erf", device.ElementwiseErf, destination, input)
}

// Sin records elementwise sine into destination. It uses the shape,
// Float32/Float16 dtype, and ownership rules of Add. Float16 inputs are
// evaluated in FP32 and rounded to Float16 on store.
func (s *Scope) Sin(input, destination *Tensor) (err error) {
	return s.elementwise("sin", device.ElementwiseSin, destination, input)
}

// Cos records elementwise cosine into destination. It uses the shape,
// Float32/Float16 dtype, and ownership rules of Add. Float16 inputs are
// evaluated in FP32 and rounded to Float16 on store.
func (s *Scope) Cos(input, destination *Tensor) (err error) {
	return s.elementwise("cos", device.ElementwiseCos, destination, input)
}

// ResizeNearest2D records a 4D NCHW FP32 nearest-neighbor spatial resize
// ([N, C, inH, inW] -> [N, C, outH, outW]) using asymmetric floor coordinate
// mapping (inY = min((outY*inH)/outH, inH-1), inX = min((outX*inW)/outW, inW-1)).
func (s *Scope) ResizeNearest2D(input, destination *Tensor) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if input == nil || input.state == nil || destination == nil || destination.state == nil {
		return state.reject("resize nearest 2d", fmt.Errorf("%w: missing input or destination", ErrInvalid))
	}
	var (
		srcStorage = input.state.storage
		dstStorage = destination.state.storage
	)
	if (srcStorage.dtype != Float32 && srcStorage.dtype != Float16) || dstStorage.dtype != srcStorage.dtype {
		return state.reject("resize nearest 2d", fmt.Errorf("%w: resize nearest 2d requires matching float32 or float16 tensors", ErrInvalid))
	}
	if srcStorage == dstStorage {
		return state.reject("resize nearest 2d", fmt.Errorf("%w: input and destination must not alias", ErrInvalid))
	}
	if len(input.state.shape) != 4 || len(destination.state.shape) != 4 {
		return state.reject("resize nearest 2d", fmt.Errorf("%w: resize nearest 2d requires rank-4 NCHW tensors", ErrInvalid))
	}
	if input.state.shape[0] != destination.state.shape[0] || input.state.shape[1] != destination.state.shape[1] {
		return state.reject("resize nearest 2d", fmt.Errorf("%w: batch and channel dimensions must match", ErrInvalid))
	}
	var (
		outer = input.state.shape[0] * input.state.shape[1]
		inH   = input.state.shape[2]
		inW   = input.state.shape[3]
		outH  = destination.state.shape[2]
		outW  = destination.state.shape[3]
	)
	if outer <= 0 || inH <= 0 || inW <= 0 || outH <= 0 || outW <= 0 ||
		outer > math.MaxUint32 || inH > math.MaxUint32 || inW > math.MaxUint32 ||
		outH > math.MaxUint32 || outW > math.MaxUint32 || dstStorage.count > math.MaxUint32 {
		return state.reject("resize nearest 2d", fmt.Errorf("%w: dimensions exceed Metal resize index range", ErrInvalid))
	}
	if err = state.acquire(destination, input); err != nil {
		return state.reject("resize nearest 2d", err)
	}
	if err = state.commands.encodeResizeNearest2D(
		srcStorage.buffer,
		dstStorage.buffer,
		uint32(outer),
		uint32(inH),
		uint32(inW),
		uint32(outH),
		uint32(outW),
		dstStorage.dtype,
	); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode resize nearest 2d: %w", err)
	}
	return nil
}

// ResizeBilinear2D records a 4D NCHW bilinear spatial resize
// ([N, C, inH, inW] -> [N, C, outH, outW]) for matching Float32 or Float16
// tensors using align_corners or half_pixel coordinate transformation with FP32
// interpolation arithmetic.
func (s *Scope) ResizeBilinear2D(dst, src *Tensor, alignCorners bool) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	var spec device.Resize2DSpec
	if spec, err = acquireResize2D(state, "resize bilinear 2d", dst, src, alignCorners, 0, false); err != nil {
		return err
	}
	if err = state.commands.encodeResizeBilinear2D(src.state.storage.buffer, dst.state.storage.buffer, spec); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode resize bilinear 2d: %w", err)
	}
	return nil
}

// ResizeBicubic2D records a 4D NCHW Keys bicubic spatial resize
// ([N, C, inH, inW] -> [N, C, outH, outW]) for matching Float32 or Float16
// tensors using align_corners or half_pixel coordinate transformation,
// cubicCoeffA, and optional excludeOutside boundary normalization.
func (s *Scope) ResizeBicubic2D(dst, src *Tensor, alignCorners bool, cubicCoeffA float32, excludeOutside bool) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if !isFiniteFloat32(cubicCoeffA) {
		return state.reject("resize bicubic 2d", fmt.Errorf("%w: resize bicubic 2d cubicCoeffA must be finite, got %g", ErrInvalid, cubicCoeffA))
	}
	var spec device.Resize2DSpec
	if spec, err = acquireResize2D(state, "resize bicubic 2d", dst, src, alignCorners, cubicCoeffA, excludeOutside); err != nil {
		return err
	}
	if err = state.commands.encodeResizeBicubic2D(src.state.storage.buffer, dst.state.storage.buffer, spec); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode resize bicubic 2d: %w", err)
	}
	return nil
}

func acquireResize2D(
	state *scopeState,
	name string,
	dst, src *Tensor,
	alignCorners bool,
	cubicCoeffA float32,
	excludeOutside bool,
) (spec device.Resize2DSpec, err error) {
	if dst == nil || dst.state == nil || src == nil || src.state == nil {
		return spec, state.reject(name, fmt.Errorf("%w: missing src or dst", ErrInvalid))
	}
	var (
		srcStorage = src.state.storage
		dstStorage = dst.state.storage
	)
	if (srcStorage.dtype != Float32 && srcStorage.dtype != Float16) || dstStorage.dtype != srcStorage.dtype {
		return spec, state.reject(name, fmt.Errorf("%w: %s requires matching float32 or float16 tensors", ErrInvalid, name))
	}
	if srcStorage == dstStorage {
		return spec, state.reject(name, fmt.Errorf("%w: src and dst must not alias", ErrInvalid))
	}
	if len(src.state.shape) != 4 || len(dst.state.shape) != 4 {
		return spec, state.reject(name, fmt.Errorf("%w: %s requires rank-4 NCHW tensors", ErrInvalid, name))
	}
	if src.state.shape[0] != dst.state.shape[0] || src.state.shape[1] != dst.state.shape[1] {
		return spec, state.reject(name, fmt.Errorf("%w: batch and channel dimensions must match", ErrInvalid))
	}
	var (
		outer = src.state.shape[0] * src.state.shape[1]
		inH   = src.state.shape[2]
		inW   = src.state.shape[3]
		outH  = dst.state.shape[2]
		outW  = dst.state.shape[3]
	)
	if outer <= 0 || inH <= 0 || inW <= 0 || outH <= 0 || outW <= 0 ||
		outer > math.MaxUint32 ||
		inH > math.MaxInt32 || inW > math.MaxInt32 ||
		outH > math.MaxInt32 || outW > math.MaxInt32 ||
		srcStorage.count > math.MaxUint32 || dstStorage.count > math.MaxUint32 {
		return spec, state.reject(name, fmt.Errorf("%w: dimensions exceed Metal resize index range", ErrInvalid))
	}
	if err = state.acquire(dst, src); err != nil {
		return spec, state.reject(name, err)
	}
	spec.Outer = uint32(outer)
	spec.InH = uint32(inH)
	spec.InW = uint32(inW)
	spec.OutH = uint32(outH)
	spec.OutW = uint32(outW)
	spec.AlignCorners = alignCorners
	spec.CubicCoeffA = cubicCoeffA
	spec.ExcludeOutside = excludeOutside
	spec.Float16 = dstStorage.dtype == Float16
	return spec, nil
}

// AddBroadcast records an elementwise FP32 sum using ONNX/NumPy right-aligned
// multidirectional broadcasting for ranks 1 through 6. Operands must be
// Float32 on the scope's device with at most 2³²−1 elements each, and
// destination must have the exact broadcast output shape without aliasing
// either input (including through Tensor.View).
func (s *Scope) AddBroadcast(left, right, destination *Tensor) (err error) {
	return s.broadcast("add broadcast", device.BroadcastAdd, device.ElementwiseAdd, true, left, right, destination)
}

// SubBroadcast records an elementwise FP32 difference (left - right) with the
// multidirectional broadcasting and ownership rules of AddBroadcast.
func (s *Scope) SubBroadcast(left, right, destination *Tensor) (err error) {
	return s.broadcast("sub broadcast", device.BroadcastSub, device.ElementwiseSub, true, left, right, destination)
}

// MulBroadcast records an elementwise FP32 product with the multidirectional
// broadcasting and ownership rules of AddBroadcast.
func (s *Scope) MulBroadcast(left, right, destination *Tensor) (err error) {
	return s.broadcast("mul broadcast", device.BroadcastMul, device.ElementwiseMul, true, left, right, destination)
}

// DivBroadcast records an elementwise FP32 quotient (left / right) with the
// multidirectional broadcasting and ownership rules of AddBroadcast.
func (s *Scope) DivBroadcast(left, right, destination *Tensor) (err error) {
	return s.broadcast("div broadcast", device.BroadcastDiv, device.ElementwiseDiv, true, left, right, destination)
}

// Equal records an elementwise comparison (left == right) with multidirectional
// broadcasting up to rank 6. For Float32, Float16, or Int32 matching inputs,
// destination may be Int32 (writing 1 or 0). For backward compatibility,
// Float32/Float16 inputs also accept a matching Float32/Float16 destination
// (writing 1.0 or 0.0). NaN compares unequal to every value including itself.
func (s *Scope) Equal(left, right, destination *Tensor) (err error) {
	return s.compare("equal", device.BroadcastEqual, true, left, right, destination)
}

// Greater records an elementwise comparison (left > right) with the
// broadcasting, dtype, and ownership rules of Equal.
func (s *Scope) Greater(left, right, destination *Tensor) (err error) {
	return s.compare("greater", device.BroadcastGreater, true, left, right, destination)
}

// GreaterOrEqual records an elementwise comparison (left >= right) with
// multidirectional broadcasting up to rank 6 for matching Float32, Float16, or
// Int32 inputs, writing Int32 (1 or 0) into destination. NaN comparisons
// evaluate to 0.
func (s *Scope) GreaterOrEqual(left, right, destination *Tensor) (err error) {
	return s.compare("greater or equal", device.BroadcastGreaterOrEqual, false, left, right, destination)
}

// Less records an elementwise comparison (left < right) with the broadcasting,
// dtype, and ownership rules of GreaterOrEqual.
func (s *Scope) Less(left, right, destination *Tensor) (err error) {
	return s.compare("less", device.BroadcastLess, false, left, right, destination)
}

// LessOrEqual records an elementwise comparison (left <= right) with the
// broadcasting, dtype, and ownership rules of GreaterOrEqual.
func (s *Scope) LessOrEqual(left, right, destination *Tensor) (err error) {
	return s.compare("less or equal", device.BroadcastLessOrEqual, false, left, right, destination)
}

// LogicalAnd records an elementwise logical AND ((left != 0) && (right != 0))
// with multidirectional broadcasting up to rank 6 for Int32 tensors, writing
// Int32 (1 or 0) into destination.
func (s *Scope) LogicalAnd(left, right, destination *Tensor) (err error) {
	return s.logicalBinary("logical and", device.BroadcastLogicalAnd, left, right, destination)
}

// LogicalOr records an elementwise logical OR ((left != 0) || (right != 0))
// with multidirectional broadcasting up to rank 6 for Int32 tensors, writing
// Int32 (1 or 0) into destination.
func (s *Scope) LogicalOr(left, right, destination *Tensor) (err error) {
	return s.logicalBinary("logical or", device.BroadcastLogicalOr, left, right, destination)
}

// LogicalNot records an elementwise logical NOT (input == 0 ? 1 : 0) for Int32
// tensors of identical shape, writing Int32 (1 or 0) into destination.
func (s *Scope) LogicalNot(input, destination *Tensor) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if input == nil || input.state == nil || destination == nil || destination.state == nil {
		return state.reject("logical not", fmt.Errorf("%w: missing input or destination", ErrInvalid))
	}
	var (
		srcStorage = input.state.storage
		dstStorage = destination.state.storage
	)
	if srcStorage.dtype != Int32 || dstStorage.dtype != Int32 {
		return state.reject("logical not", fmt.Errorf("%w: logical not requires int32 tensors, got %s and %s", ErrInvalid, srcStorage.dtype, dstStorage.dtype))
	}
	if !slices.Equal(input.state.shape, destination.state.shape) {
		return state.reject("logical not", fmt.Errorf("%w: tensor shapes differ", ErrInvalid))
	}
	if dstStorage.count > math.MaxUint32 {
		return state.reject("logical not", fmt.Errorf("%w: tensor element count exceeds the Metal logical not index range", ErrInvalid))
	}
	if err = state.acquire(destination, input); err != nil {
		return state.reject("logical not", err)
	}
	if dstStorage.count == 0 {
		return nil
	}
	if err = state.commands.encodeLogicalNot(srcStorage.buffer, dstStorage.buffer, uint32(dstStorage.count)); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode logical not: %w", err)
	}
	return nil
}

func (s *Scope) compare(
	name string,
	operation device.BroadcastOperation,
	allowFloatOutput bool,
	left, right, destination *Tensor,
) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if left == nil || left.state == nil || right == nil || right.state == nil || destination == nil || destination.state == nil {
		return state.reject(name, fmt.Errorf("%w: missing operand", ErrInvalid))
	}
	var (
		leftStorage  = left.state.storage
		rightStorage = right.state.storage
		dstStorage   = destination.state.storage
		inDType      = leftStorage.dtype
		dstDType     = dstStorage.dtype
	)
	if (inDType != Float32 && inDType != Float16 && inDType != Int32) || rightStorage.dtype != inDType {
		return state.reject(name, fmt.Errorf("%w: %s requires matching float32, float16, or int32 inputs", ErrInvalid, name))
	}
	if dstDType != Int32 {
		if !allowFloatOutput || inDType == Int32 || dstDType != inDType {
			return state.reject(name, fmt.Errorf("%w: %s requires int32 destination (got %s)", ErrInvalid, name, dstDType))
		}
	}
	if leftStorage.count > math.MaxUint32 || rightStorage.count > math.MaxUint32 || dstStorage.count > math.MaxUint32 {
		return state.reject(name, fmt.Errorf("%w: tensor element count exceeds the Metal broadcast index range", ErrInvalid))
	}
	var (
		expectedShape [maxBroadcastRank]int64
		expectedRank  int
		spec          device.BroadcastSpec
	)
	if expectedShape, expectedRank, spec, _, err = buildBroadcastSpec(left.state.shape, right.state.shape); err != nil {
		return state.reject(name, err)
	}
	spec.Float16 = inDType == Float16
	spec.Int32 = inDType == Int32
	spec.OutInt32 = dstDType == Int32
	if !slices.Equal(destination.state.shape, expectedShape[:expectedRank]) {
		return state.reject(name, fmt.Errorf("%w: destination shape %v must match broadcast shape %v", ErrInvalid, destination.state.shape, expectedShape[:expectedRank]))
	}
	if err = state.acquire(destination, left, right); err != nil {
		return state.reject(name, err)
	}
	if err = state.commands.encodeBroadcast(leftStorage.buffer, rightStorage.buffer, dstStorage.buffer, operation, spec); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode %s: %w", name, err)
	}
	return nil
}

func (s *Scope) logicalBinary(
	name string,
	operation device.BroadcastOperation,
	left, right, destination *Tensor,
) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if left == nil || left.state == nil || right == nil || right.state == nil || destination == nil || destination.state == nil {
		return state.reject(name, fmt.Errorf("%w: missing operand", ErrInvalid))
	}
	var (
		leftStorage  = left.state.storage
		rightStorage = right.state.storage
		dstStorage   = destination.state.storage
	)
	if leftStorage.dtype != Int32 || rightStorage.dtype != Int32 || dstStorage.dtype != Int32 {
		return state.reject(name, fmt.Errorf("%w: %s requires int32 tensors", ErrInvalid, name))
	}
	if leftStorage.count > math.MaxUint32 || rightStorage.count > math.MaxUint32 || dstStorage.count > math.MaxUint32 {
		return state.reject(name, fmt.Errorf("%w: tensor element count exceeds the Metal broadcast index range", ErrInvalid))
	}
	var (
		expectedShape [maxBroadcastRank]int64
		expectedRank  int
		spec          device.BroadcastSpec
	)
	if expectedShape, expectedRank, spec, _, err = buildBroadcastSpec(left.state.shape, right.state.shape); err != nil {
		return state.reject(name, err)
	}
	spec.Int32 = true
	spec.OutInt32 = true
	if !slices.Equal(destination.state.shape, expectedShape[:expectedRank]) {
		return state.reject(name, fmt.Errorf("%w: destination shape %v must match broadcast shape %v", ErrInvalid, destination.state.shape, expectedShape[:expectedRank]))
	}
	if err = state.acquire(destination, left, right); err != nil {
		return state.reject(name, err)
	}
	if err = state.commands.encodeBroadcast(leftStorage.buffer, rightStorage.buffer, dstStorage.buffer, operation, spec); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode %s: %w", name, err)
	}
	return nil
}

// Where records an elementwise ternary select (condition != 0 ? x : y) with
// NumPy-style multidirectional broadcasting across condition, x, and y up to
// rank 6. x, y, and destination must share a Float32, Float16, or Int32 dtype;
// condition must be Int32 or match destination's floating-point dtype. All
// tensors must belong to the scope's device, contain at most 2³²−1 elements
// each, and destination must match the broadcast output shape without aliasing
// any input (including through Tensor.View). Duplicate read inputs are permitted.
func (s *Scope) Where(condition, x, y, destination *Tensor) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if condition == nil || condition.state == nil || x == nil || x.state == nil ||
		y == nil || y.state == nil || destination == nil || destination.state == nil {
		return state.reject("where", fmt.Errorf("%w: missing operand", ErrInvalid))
	}
	var (
		condStorage = condition.state.storage
		xStorage    = x.state.storage
		yStorage    = y.state.storage
		dstStorage  = destination.state.storage
		dstDType    = dstStorage.dtype
	)
	if (dstDType != Float32 && dstDType != Float16 && dstDType != Int32) ||
		xStorage.dtype != dstDType || yStorage.dtype != dstDType {
		return state.reject("where", fmt.Errorf("%w: where requires matching float32, float16, or int32 data tensors", ErrInvalid))
	}
	if condStorage.dtype != Int32 && (dstDType == Int32 || condStorage.dtype != dstDType) {
		return state.reject("where", fmt.Errorf("%w: where condition must be int32 or match data dtype %s, got %s", ErrInvalid, dstDType, condStorage.dtype))
	}
	if condStorage.count > math.MaxUint32 || xStorage.count > math.MaxUint32 ||
		yStorage.count > math.MaxUint32 || dstStorage.count > math.MaxUint32 {
		return state.reject("where", fmt.Errorf("%w: tensor element count exceeds the Metal where index range", ErrInvalid))
	}
	var (
		expectedShape [maxBroadcastRank]int64
		expectedRank  int
		spec          device.WhereSpec
	)
	if expectedShape, expectedRank, spec, err = buildWhereSpec(condition.state.shape, x.state.shape, y.state.shape); err != nil {
		return state.reject("where", err)
	}
	spec.Float16 = dstDType == Float16
	spec.Int32 = dstDType == Int32
	spec.CondInt32 = condStorage.dtype == Int32
	if !slices.Equal(destination.state.shape, expectedShape[:expectedRank]) {
		return state.reject("where", fmt.Errorf("%w: destination shape %v must match broadcast shape %v", ErrInvalid, destination.state.shape, expectedShape[:expectedRank]))
	}
	if err = state.acquire(destination, condition, x, y); err != nil {
		return state.reject("where", err)
	}
	if err = state.commands.encodeWhere(condStorage.buffer, xStorage.buffer, yStorage.buffer, dstStorage.buffer, spec); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode where: %w", err)
	}
	return nil
}

const maxBroadcastRank = 6

func (s *Scope) broadcast(
	name string,
	operation device.BroadcastOperation,
	contiguousOp device.ElementwiseOperation,
	useContiguousElementwise bool,
	left, right, destination *Tensor,
) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if left == nil || left.state == nil || right == nil || right.state == nil || destination == nil || destination.state == nil {
		return state.reject(name, fmt.Errorf("%w: missing operand", ErrInvalid))
	}
	var (
		leftStorage  = left.state.storage
		rightStorage = right.state.storage
		dstStorage   = destination.state.storage
	)
	var dstDType = dstStorage.dtype
	if (dstDType != Float32 && dstDType != Float16) || leftStorage.dtype != dstDType || rightStorage.dtype != dstDType {
		return state.reject(name, fmt.Errorf("%w: %s requires matching float32 or float16 tensors", ErrInvalid, name))
	}
	if leftStorage.count > math.MaxUint32 || rightStorage.count > math.MaxUint32 || dstStorage.count > math.MaxUint32 {
		return state.reject(name, fmt.Errorf("%w: tensor element count exceeds the Metal broadcast index range", ErrInvalid))
	}
	var (
		expectedShape [maxBroadcastRank]int64
		expectedRank  int
		spec          device.BroadcastSpec
		contiguous    bool
	)
	if expectedShape, expectedRank, spec, contiguous, err = buildBroadcastSpec(left.state.shape, right.state.shape); err != nil {
		return state.reject(name, err)
	}
	spec.Float16 = dstDType == Float16
	if !slices.Equal(destination.state.shape, expectedShape[:expectedRank]) {
		return state.reject(name, fmt.Errorf("%w: destination shape %v must match broadcast shape %v", ErrInvalid, destination.state.shape, expectedShape[:expectedRank]))
	}
	if err = state.acquire(destination, left, right); err != nil {
		return state.reject(name, err)
	}
	if contiguous && useContiguousElementwise {
		if err = state.commands.encodeElementwise(leftStorage.buffer, rightStorage.buffer, dstStorage.buffer, contiguousOp, dstDType); err != nil {
			state.status = scopePoisoned
			return fmt.Errorf("gpu: encode %s: %w", name, err)
		}
		return nil
	}
	if err = state.commands.encodeBroadcast(leftStorage.buffer, rightStorage.buffer, dstStorage.buffer, operation, spec); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode %s: %w", name, err)
	}
	return nil
}

func buildBroadcastSpec(leftShape, rightShape []int64) (outShape [maxBroadcastRank]int64, outRank int, spec device.BroadcastSpec, contiguous bool, err error) {
	var (
		leftRank  = len(leftShape)
		rightRank = len(rightShape)
	)
	if leftRank == 0 || leftRank > maxBroadcastRank || rightRank == 0 || rightRank > maxBroadcastRank {
		return outShape, 0, spec, false, fmt.Errorf("%w: broadcast operands must have rank 1..%d, got %d and %d",
			ErrInvalid, maxBroadcastRank, leftRank, rightRank)
	}
	outRank = max(leftRank, rightRank)

	var (
		leftRaw  [maxBroadcastRank]uint64
		rightRaw [maxBroadcastRank]uint64
		stride   uint64 = 1
	)
	for i := leftRank - 1; i >= 0; i-- {
		var outIdx = outRank - leftRank + i
		if leftShape[i] == 1 {
			leftRaw[outIdx] = 0
		} else {
			leftRaw[outIdx] = stride
			stride *= uint64(leftShape[i])
		}
	}
	stride = 1
	for i := rightRank - 1; i >= 0; i-- {
		var outIdx = outRank - rightRank + i
		if rightShape[i] == 1 {
			rightRaw[outIdx] = 0
		} else {
			rightRaw[outIdx] = stride
			stride *= uint64(rightShape[i])
		}
	}

	var total uint64 = 1
	for i := range outRank {
		var (
			lDim int64 = 1
			rDim int64 = 1
		)
		if i >= outRank-leftRank {
			lDim = leftShape[i-(outRank-leftRank)]
		}
		if i >= outRank-rightRank {
			rDim = rightShape[i-(outRank-rightRank)]
		}
		if lDim != rDim && lDim != 1 && rDim != 1 {
			return outShape, 0, spec, false, fmt.Errorf("%w: incompatible broadcast shapes %v and %v", ErrInvalid, leftShape, rightShape)
		}
		var outDim = max(lDim, rDim)
		outShape[i] = outDim
		if total > math.MaxUint32/uint64(outDim) {
			return outShape, 0, spec, false, fmt.Errorf("%w: broadcast element count exceeds the Metal index range", ErrInvalid)
		}
		total *= uint64(outDim)
	}

	if slices.Equal(leftShape, rightShape) {
		spec.Rank = 1
		spec.Count = uint32(total)
		spec.Dims[0] = uint32(total)
		spec.OutStrides[0] = 1
		spec.LeftStrides[0] = 1
		spec.RightStrides[0] = 1
		return outShape, outRank, spec, true, nil
	}

	var (
		dims         [maxBroadcastRank]uint64
		leftStrides  [maxBroadcastRank]uint64
		rightStrides [maxBroadcastRank]uint64
		rank         int
	)
	for i := range outRank {
		if outShape[i] == 1 {
			continue
		}
		var (
			dim = uint64(outShape[i])
			ls  = leftRaw[i]
			rs  = rightRaw[i]
		)
		if rank > 0 && leftStrides[rank-1] == ls*dim && rightStrides[rank-1] == rs*dim {
			dims[rank-1] *= dim
			leftStrides[rank-1] = ls
			rightStrides[rank-1] = rs
			continue
		}
		dims[rank] = dim
		leftStrides[rank] = ls
		rightStrides[rank] = rs
		rank++
	}

	if rank == 0 || (rank == 1 && leftStrides[0] == 1 && rightStrides[0] == 1) {
		spec.Rank = 1
		spec.Count = uint32(total)
		spec.Dims[0] = uint32(total)
		spec.OutStrides[0] = 1
		spec.LeftStrides[0] = 1
		spec.RightStrides[0] = 1
		return outShape, outRank, spec, true, nil
	}

	spec.Rank = uint32(rank)
	spec.Count = uint32(total)
	var outStride uint64 = 1
	for i := rank - 1; i >= 0; i-- {
		spec.Dims[i] = uint32(dims[i])
		spec.OutStrides[i] = uint32(outStride)
		spec.LeftStrides[i] = uint32(leftStrides[i])
		spec.RightStrides[i] = uint32(rightStrides[i])
		outStride *= dims[i]
	}
	return outShape, outRank, spec, false, nil
}

func buildWhereSpec(condShape, xShape, yShape []int64) (outShape [maxBroadcastRank]int64, outRank int, spec device.WhereSpec, err error) {
	var (
		condRank = len(condShape)
		xRank    = len(xShape)
		yRank    = len(yShape)
	)
	if condRank == 0 || condRank > maxBroadcastRank ||
		xRank == 0 || xRank > maxBroadcastRank ||
		yRank == 0 || yRank > maxBroadcastRank {
		return outShape, 0, spec, fmt.Errorf("%w: where operands must have rank 1..%d, got %d, %d, and %d",
			ErrInvalid, maxBroadcastRank, condRank, xRank, yRank)
	}
	outRank = max(condRank, max(xRank, yRank))

	var (
		condRaw [maxBroadcastRank]uint64
		xRaw    [maxBroadcastRank]uint64
		yRaw    [maxBroadcastRank]uint64
		stride  uint64 = 1
	)
	for i := condRank - 1; i >= 0; i-- {
		var outIdx = outRank - condRank + i
		if condShape[i] == 1 {
			condRaw[outIdx] = 0
		} else {
			condRaw[outIdx] = stride
			stride *= uint64(condShape[i])
		}
	}
	stride = 1
	for i := xRank - 1; i >= 0; i-- {
		var outIdx = outRank - xRank + i
		if xShape[i] == 1 {
			xRaw[outIdx] = 0
		} else {
			xRaw[outIdx] = stride
			stride *= uint64(xShape[i])
		}
	}
	stride = 1
	for i := yRank - 1; i >= 0; i-- {
		var outIdx = outRank - yRank + i
		if yShape[i] == 1 {
			yRaw[outIdx] = 0
		} else {
			yRaw[outIdx] = stride
			stride *= uint64(yShape[i])
		}
	}

	var total uint64 = 1
	for i := range outRank {
		var (
			cDim int64 = 1
			xDim int64 = 1
			yDim int64 = 1
		)
		if i >= outRank-condRank {
			cDim = condShape[i-(outRank-condRank)]
		}
		if i >= outRank-xRank {
			xDim = xShape[i-(outRank-xRank)]
		}
		if i >= outRank-yRank {
			yDim = yShape[i-(outRank-yRank)]
		}
		var outDim = max(cDim, max(xDim, yDim))
		if (cDim != outDim && cDim != 1) || (xDim != outDim && xDim != 1) || (yDim != outDim && yDim != 1) {
			return outShape, 0, spec, fmt.Errorf("%w: incompatible where broadcast shapes %v, %v, and %v", ErrInvalid, condShape, xShape, yShape)
		}
		outShape[i] = outDim
		if total > math.MaxUint32/uint64(outDim) {
			return outShape, 0, spec, fmt.Errorf("%w: where element count exceeds the Metal index range", ErrInvalid)
		}
		total *= uint64(outDim)
	}

	if slices.Equal(condShape, xShape) && slices.Equal(condShape, yShape) {
		spec.Rank = 1
		spec.Count = uint32(total)
		spec.Dims[0] = uint32(total)
		spec.OutStrides[0] = 1
		spec.CondStrides[0] = 1
		spec.XStrides[0] = 1
		spec.YStrides[0] = 1
		return outShape, outRank, spec, nil
	}

	var (
		dims        [maxBroadcastRank]uint64
		condStrides [maxBroadcastRank]uint64
		xStrides    [maxBroadcastRank]uint64
		yStrides    [maxBroadcastRank]uint64
		rank        int
	)
	for i := range outRank {
		if outShape[i] == 1 {
			continue
		}
		var (
			dim = uint64(outShape[i])
			cs  = condRaw[i]
			xs  = xRaw[i]
			ys  = yRaw[i]
		)
		if rank > 0 &&
			condStrides[rank-1] == cs*dim &&
			xStrides[rank-1] == xs*dim &&
			yStrides[rank-1] == ys*dim {
			dims[rank-1] *= dim
			condStrides[rank-1] = cs
			xStrides[rank-1] = xs
			yStrides[rank-1] = ys
			continue
		}
		dims[rank] = dim
		condStrides[rank] = cs
		xStrides[rank] = xs
		yStrides[rank] = ys
		rank++
	}

	if rank == 0 {
		spec.Rank = 1
		spec.Count = uint32(total)
		spec.Dims[0] = uint32(total)
		spec.OutStrides[0] = 1
		spec.CondStrides[0] = 1
		spec.XStrides[0] = 1
		spec.YStrides[0] = 1
		return outShape, outRank, spec, nil
	}

	spec.Rank = uint32(rank)
	spec.Count = uint32(total)
	var outStride uint64 = 1
	for i := rank - 1; i >= 0; i-- {
		spec.Dims[i] = uint32(dims[i])
		spec.OutStrides[i] = uint32(outStride)
		spec.CondStrides[i] = uint32(condStrides[i])
		spec.XStrides[i] = uint32(xStrides[i])
		spec.YStrides[i] = uint32(yStrides[i])
		outStride *= dims[i]
	}
	return outShape, outRank, spec, nil
}

// SiLU records input times its logistic sigmoid, evaluated in FP32 with a
// stable sigmoid for negative inputs. It uses the shape and ownership rules
// of Add. NaN propagates, positive infinity yields positive infinity, and
// negative infinity times its zero sigmoid yields NaN.
func (s *Scope) SiLU(input, destination *Tensor) (err error) {
	return s.elementwise("silu", device.ElementwiseSiLU, destination, input)
}

// SwiGLU records SiLU(gate) times up in one elementwise FP32 dispatch. It uses
// the shape, ownership and arithmetic rules of SiLU and Mul.
func (s *Scope) SwiGLU(gate, up, destination *Tensor) (err error) {
	return s.elementwise("swiglu", device.ElementwiseSwiGLU, destination, gate, up)
}

// SwiGLUSplit computes SiLU(gate) * up directly from a packed [..., 2*hiddenDim]
// tensor into a disjoint [..., hiddenDim] destination tensor in one vectorized
// dispatch for matching Float32 or Float16 tensors of rank >= 2.
func (s *Scope) SwiGLUSplit(packedGateUp, destination *Tensor) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if packedGateUp == nil || packedGateUp.state == nil || destination == nil || destination.state == nil {
		return state.reject("SwiGLU split", fmt.Errorf("%w: missing input or destination", ErrInvalid))
	}
	var (
		srcStorage = packedGateUp.state.storage
		dstStorage = destination.state.storage
		srcShape   = packedGateUp.state.shape
		dstShape   = destination.state.shape
		rank       = len(srcShape)
	)
	if (srcStorage.dtype != Float32 && srcStorage.dtype != Float16) || dstStorage.dtype != srcStorage.dtype {
		return state.reject("SwiGLU split", fmt.Errorf("%w: SwiGLU split requires matching float32 or float16 tensors", ErrInvalid))
	}
	if rank < 2 || len(dstShape) != rank {
		return state.reject("SwiGLU split", fmt.Errorf("%w: SwiGLU split requires matching tensors of rank >= 2", ErrInvalid))
	}
	for d := range rank - 1 {
		if srcShape[d] != dstShape[d] {
			return state.reject("SwiGLU split", fmt.Errorf("%w: leading shape mismatch along axis %d", ErrInvalid, d))
		}
	}
	var hiddenDim = dstShape[rank-1]
	if srcShape[rank-1] != 2*hiddenDim {
		return state.reject("SwiGLU split", fmt.Errorf("%w: packed last dimension %d must equal 2 * destination last dimension %d", ErrInvalid, srcShape[rank-1], hiddenDim))
	}
	if srcStorage.count > math.MaxUint32 {
		return state.reject("SwiGLU split", fmt.Errorf("%w: tensor element count exceeds the Metal SwiGLU split index range", ErrInvalid))
	}
	if err = state.acquire(destination, packedGateUp); err != nil {
		return state.reject("SwiGLU split", err)
	}
	var rows = dstStorage.count / uint64(hiddenDim)
	if err = state.commands.encodeSwiGLUSplit(srcStorage.buffer, dstStorage.buffer, uint32(rows), uint32(hiddenDim), srcStorage.dtype); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode SwiGLU split: %w", err)
	}
	return nil
}

// ReLU records max(input, 0) while propagating NaN for matching Float32 or
// Float16 tensors (evaluated in FP32 and converted to Float16 on store). It
// uses the shape and ownership rules of SiLU.
func (s *Scope) ReLU(input, destination *Tensor) (err error) {
	return s.elementwise("relu", device.ElementwiseReLU, destination, input)
}

// Sigmoid records the numerically stable FP32 logistic sigmoid
// 1 / (1 + exp(-x)). It uses the shape and ownership rules of SiLU. Positive
// infinity yields 1, negative infinity yields 0, and NaN propagates.
func (s *Scope) Sigmoid(input, destination *Tensor) (err error) {
	return s.elementwise("sigmoid", device.ElementwiseSigmoid, destination, input)
}

// Tanh records the numerically stable FP32 hyperbolic tangent, saturating to
// ±1 for large finite magnitudes and ±Inf while propagating NaN. It uses the
// shape and ownership rules of SiLU.
func (s *Scope) Tanh(input, destination *Tensor) (err error) {
	return s.elementwise("tanh", device.ElementwiseTanh, destination, input)
}

// GELU records the exact-erf FP32 Gaussian error linear unit
// 0.5 * x * (1 + erf(x / sqrt(2))). It uses the shape and ownership rules of
// SiLU. Large positive inputs and +Inf map to x, large negative inputs and -Inf
// map to 0, and NaN propagates.
func (s *Scope) GELU(input, destination *Tensor) (err error) {
	return s.elementwise("gelu", device.ElementwiseGELU, destination, input)
}

// GELUTanh records the tanh-approximate FP32 Gaussian error linear unit
// 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x³))). It uses the shape,
// ownership, and edge-case saturation rules of GELU.
func (s *Scope) GELUTanh(input, destination *Tensor) (err error) {
	return s.elementwise("gelu tanh", device.ElementwiseGELUTanh, destination, input)
}

// Clip records elementwise clamping min(max(input, minVal), maxVal) into
// destination while propagating NaN inputs for matching Float32 or Float16
// tensors (evaluated in FP32 and converted to Float16 on store). It uses the
// shape and ownership rules of Scale. minVal may be -Inf and maxVal may be
// +Inf, but neither bound may be NaN and minVal must not exceed maxVal.
func (s *Scope) Clip(input, destination *Tensor, minVal, maxVal float32) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if math.IsNaN(float64(minVal)) || math.IsNaN(float64(maxVal)) || minVal > maxVal {
		return state.reject("clip", fmt.Errorf("%w: invalid clip bounds [%g, %g]", ErrInvalid, minVal, maxVal))
	}
	var (
		srcBuffer allocation
		dstBuffer allocation
		dtype     DType
	)
	if srcBuffer, dstBuffer, dtype, err = s.acquireUnaryFloat32OrFloat16(state, "clip", input, destination); err != nil {
		return err
	}
	if err = state.commands.encodeClip(srcBuffer, dstBuffer, minVal, maxVal, dtype); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode clip: %w", err)
	}
	return nil
}

// LeakyReLU records elementwise leaky rectified linear activation
// (x > 0 ? x : x * alpha) into destination while propagating NaN inputs for
// matching Float32 or Float16 tensors (evaluated in FP32 and converted to
// Float16 on store). It uses the shape and ownership rules of Scale. alpha
// must be finite (including zero or negative values).
func (s *Scope) LeakyReLU(input, destination *Tensor, alpha float32) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if math.IsNaN(float64(alpha)) || math.IsInf(float64(alpha), 0) {
		return state.reject("leaky relu", fmt.Errorf("%w: leaky relu alpha must be finite, got %g", ErrInvalid, alpha))
	}
	var (
		srcBuffer allocation
		dstBuffer allocation
		dtype     DType
	)
	if srcBuffer, dstBuffer, dtype, err = s.acquireUnaryFloat32OrFloat16(state, "leaky relu", input, destination); err != nil {
		return err
	}
	if err = state.commands.encodeLeakyReLU(srcBuffer, dstBuffer, alpha, dtype); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode leaky relu: %w", err)
	}
	return nil
}

// QuantizeDequantize records fused scalar per-tensor fake quantization
// (clamp(rint(x/scale) + zeroPoint, qMin, qMax) - zeroPoint) * scale into dst
// for matching Float32 or Float16 tensors evaluated in FP32. scale must be
// finite and positive; zeroPoint, qMin, and qMax must be finite with
// qMin <= qMax.
func (s *Scope) QuantizeDequantize(dst, src *Tensor, scale, zeroPoint, qMin, qMax float32) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if !(scale > 0 && scale <= math.MaxFloat32) {
		return state.reject("quantize dequantize", fmt.Errorf("%w: scale must be finite and positive, got %g", ErrInvalid, scale))
	}
	if !isFiniteFloat32(zeroPoint) || !isFiniteFloat32(qMin) || !isFiniteFloat32(qMax) || qMin > qMax {
		return state.reject("quantize dequantize", fmt.Errorf("%w: zeroPoint, qMin, and qMax must be finite with qMin <= qMax", ErrInvalid))
	}
	if dst == nil || dst.state == nil || src == nil || src.state == nil {
		return state.reject("quantize dequantize", fmt.Errorf("%w: missing src or dst", ErrInvalid))
	}
	var (
		srcStorage = src.state.storage
		dstStorage = dst.state.storage
	)
	if srcStorage.dtype != Float32 && srcStorage.dtype != Float16 {
		return state.reject("quantize dequantize", fmt.Errorf("%w: quantize dequantize requires float32 or float16 tensors, got %s", ErrInvalid, srcStorage.dtype))
	}
	if dstStorage.dtype != srcStorage.dtype {
		return state.reject("quantize dequantize", fmt.Errorf("%w: quantize dequantize requires matching tensor dtypes, got %s and %s", ErrInvalid, srcStorage.dtype, dstStorage.dtype))
	}
	if !slices.Equal(src.state.shape, dst.state.shape) {
		return state.reject("quantize dequantize", fmt.Errorf("%w: tensor shapes differ", ErrInvalid))
	}
	if dstStorage.count > math.MaxUint32 {
		return state.reject("quantize dequantize", fmt.Errorf("%w: tensor element count exceeds the Metal quantize dequantize index range", ErrInvalid))
	}
	if err = state.acquire(dst, src); err != nil {
		return state.reject("quantize dequantize", err)
	}
	if dstStorage.count == 0 {
		return nil
	}
	if err = state.commands.encodeQuantizeDequantize(srcStorage.buffer, dstStorage.buffer, scale, zeroPoint, qMin, qMax, dstStorage.dtype); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode quantize dequantize: %w", err)
	}
	return nil
}

// DynamicQuantize records per-tensor dynamic uint8 quantization matching ONNX
// DynamicQuantizeLinear with zero CPU readback. Input must be a non-empty
// Float32 tensor with at most 2³²−1 elements. scaleOut must be a 1-element
// Float32 tensor, and shiftedDst must have the same shape as input with DType
// Float16 or Float32. It computes minVal = min(0, min(input)),
// maxVal = max(0, max(input)), scale = (maxVal - minVal) / 255, and
// zp = clamp(rint(-minVal / scale), 0, 255), writes scale to scaleOut, and
// writes clamp(rint(x / scale) + zp, 0, 255) - zp to shiftedDst (or zeros when
// scale == 0). All three operands must be distinct (including via Tensor.View).
func (s *Scope) DynamicQuantize(input, shiftedDst, scaleOut *Tensor) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if input == nil || input.state == nil || shiftedDst == nil || shiftedDst.state == nil || scaleOut == nil || scaleOut.state == nil {
		return state.reject("dynamic quantize", fmt.Errorf("%w: missing input, shiftedDst, or scaleOut", ErrInvalid))
	}
	var (
		inputStorage   = input.state.storage
		shiftedStorage = shiftedDst.state.storage
		scaleStorage   = scaleOut.state.storage
	)
	if inputStorage.dtype != Float32 {
		return state.reject("dynamic quantize", fmt.Errorf("%w: dynamic quantize requires float32 input, got %s", ErrInvalid, inputStorage.dtype))
	}
	if scaleStorage.dtype != Float32 || scaleStorage.count != 1 {
		return state.reject("dynamic quantize", fmt.Errorf("%w: dynamic quantize requires 1-element float32 scaleOut, got %s with %d elements", ErrInvalid, scaleStorage.dtype, scaleStorage.count))
	}
	if shiftedStorage.dtype != Float16 && shiftedStorage.dtype != Float32 {
		return state.reject("dynamic quantize", fmt.Errorf("%w: dynamic quantize requires float16 or float32 shiftedDst, got %s", ErrInvalid, shiftedStorage.dtype))
	}
	if !slices.Equal(input.state.shape, shiftedDst.state.shape) {
		return state.reject("dynamic quantize", fmt.Errorf("%w: input and shiftedDst shapes differ", ErrInvalid))
	}
	if inputStorage.count == 0 || inputStorage.count > math.MaxUint32 {
		return state.reject("dynamic quantize", fmt.Errorf("%w: input element count must be in [1, 2^32-1], got %d", ErrInvalid, inputStorage.count))
	}
	if err = state.acquireDestinations([]*Tensor{shiftedDst, scaleOut}, input); err != nil {
		return state.reject("dynamic quantize", err)
	}
	if err = state.commands.encodeDynamicQuantize(inputStorage.buffer, shiftedStorage.buffer, scaleStorage.buffer, shiftedStorage.dtype); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode dynamic quantize: %w", err)
	}
	return nil
}

func isFiniteFloat32(value float32) (finite bool) {
	return !math.IsNaN(float64(value)) && !math.IsInf(float64(value), 0)
}

func (s *Scope) acquireUnaryFloat32OrFloat16(state *scopeState, name string, input, destination *Tensor) (srcBuffer, dstBuffer allocation, dtype DType, err error) {
	if input == nil || input.state == nil || destination == nil || destination.state == nil {
		return nil, nil, 0, state.reject(name, fmt.Errorf("%w: missing input or destination", ErrInvalid))
	}
	var (
		srcStorage = input.state.storage
		dstStorage = destination.state.storage
	)
	if srcStorage.dtype != Float32 && srcStorage.dtype != Float16 {
		return nil, nil, 0, state.reject(name, fmt.Errorf("%w: %s requires float32 or float16 tensors, got %s", ErrInvalid, name, srcStorage.dtype))
	}
	if dstStorage.dtype != srcStorage.dtype {
		return nil, nil, 0, state.reject(name, fmt.Errorf("%w: %s requires matching tensor dtypes, got %s and %s", ErrInvalid, name, srcStorage.dtype, dstStorage.dtype))
	}
	if !slices.Equal(input.state.shape, destination.state.shape) {
		return nil, nil, 0, state.reject(name, fmt.Errorf("%w: tensor shapes differ", ErrInvalid))
	}
	if dstStorage.count > math.MaxUint32 {
		return nil, nil, 0, state.reject(name, fmt.Errorf("%w: tensor element count exceeds the Metal %s index range", ErrInvalid, name))
	}
	if err = state.acquire(destination, input); err != nil {
		return nil, nil, 0, state.reject(name, err)
	}
	return srcStorage.buffer, dstStorage.buffer, srcStorage.dtype, nil
}

// Softmax records a numerically stable FP32 softmax along the last axis
// (len(shape)-1). Operands must be Float32 with identical shapes, contain at
// most 2³²−1 elements, belong to the scope's device, and not alias each other
// (including through Tensor.View). For finite inputs, an axis of length 1
// yields 1.0; rows containing NaN, +Inf, or all -Inf produce NaN across the
// row, while finite rows with -Inf entries map -Inf to 0.
func (s *Scope) Softmax(input, destination *Tensor) (err error) {
	return s.softmax("softmax", input, destination, 0, true)
}

// SoftmaxAxis records a numerically stable FP32 softmax along axis, where
// 0 <= axis < len(input.Shape()). It uses the shape, dtype, ownership, and
// edge-case semantics of Softmax.
func (s *Scope) SoftmaxAxis(input, destination *Tensor, axis int) (err error) {
	return s.softmax("softmax", input, destination, axis, false)
}

func (s *Scope) softmax(name string, input, destination *Tensor, axis int, useLastAxis bool) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if input == nil || input.state == nil || destination == nil || destination.state == nil {
		return state.reject(name, fmt.Errorf("%w: missing input or destination", ErrInvalid))
	}
	var (
		srcStorage = input.state.storage
		dstStorage = destination.state.storage
	)
	if srcStorage.dtype != Float32 && srcStorage.dtype != Float16 {
		return state.reject(name, fmt.Errorf("%w: %s requires float32 or float16 tensors, got %s", ErrInvalid, name, srcStorage.dtype))
	}
	if dstStorage.dtype != srcStorage.dtype {
		return state.reject(name, fmt.Errorf("%w: %s requires matching %s tensors, got %s", ErrInvalid, name, srcStorage.dtype, dstStorage.dtype))
	}
	if !slices.Equal(input.state.shape, destination.state.shape) {
		return state.reject(name, fmt.Errorf("%w: tensor shapes differ", ErrInvalid))
	}
	if dstStorage.count > math.MaxUint32 {
		return state.reject(name, fmt.Errorf("%w: tensor element count exceeds the Metal softmax index range", ErrInvalid))
	}
	var (
		shape = input.state.shape
		rank  = len(shape)
	)
	if useLastAxis {
		axis = rank - 1
	}
	if axis < 0 || axis >= rank {
		return state.reject(name, fmt.Errorf("%w: softmax axis %d out of range for rank %d", ErrInvalid, axis, rank))
	}
	var (
		outer    uint64 = 1
		axisSize        = uint64(shape[axis])
		inner    uint64 = 1
	)
	for i := range axis {
		outer *= uint64(shape[i])
	}
	for i := axis + 1; i < rank; i++ {
		inner *= uint64(shape[i])
	}
	if err = state.acquire(destination, input); err != nil {
		return state.reject(name, err)
	}
	if err = state.commands.encodeSoftmax(srcStorage.buffer, dstStorage.buffer, uint32(outer), uint32(axisSize), uint32(inner), dstStorage.dtype); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode %s: %w", name, err)
	}
	return nil
}

// ReduceSum records a sum reduction of input along axis into destination.
// Negative axes normalize as axis + len(input.Shape()). Both Float32 and
// Float16 tensors are supported (Float16 inputs accumulate in FP32 to avoid
// precision loss and overflow). Destination must share input's dtype and
// device, not alias input (including through Tensor.View), and have either the
// keepdims shape (input shape with dim[axis] = 1) or, for rank > 1, the
// squeezed shape (input shape with axis removed).
func (s *Scope) ReduceSum(input, destination *Tensor, axis int) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if input == nil || input.state == nil || destination == nil || destination.state == nil {
		return state.reject("reduce sum", fmt.Errorf("%w: missing input or destination", ErrInvalid))
	}
	var (
		srcStorage = input.state.storage
		dstStorage = destination.state.storage
		srcShape   = input.state.shape
		dstShape   = destination.state.shape
		rank       = len(srcShape)
	)
	if srcStorage.dtype != Float32 && srcStorage.dtype != Float16 && srcStorage.dtype != Int32 {
		return state.reject("reduce sum", fmt.Errorf("%w: reduce sum requires float32, float16, or int32 tensors, got %s", ErrInvalid, srcStorage.dtype))
	}
	if dstStorage.dtype != srcStorage.dtype {
		return state.reject("reduce sum", fmt.Errorf("%w: reduce sum requires matching %s tensors, got %s", ErrInvalid, srcStorage.dtype, dstStorage.dtype))
	}
	if srcStorage.count > math.MaxUint32 || dstStorage.count > math.MaxUint32 {
		return state.reject("reduce sum", fmt.Errorf("%w: tensor element count exceeds the Metal reduce sum index range", ErrInvalid))
	}
	if axis < 0 {
		axis += rank
	}
	if axis < 0 || axis >= rank {
		return state.reject("reduce sum", fmt.Errorf("%w: reduce sum axis %d out of range for rank %d", ErrInvalid, axis, rank))
	}
	if !matchesReducedShape(srcShape, dstShape, axis) {
		return state.reject("reduce sum", fmt.Errorf("%w: destination shape %v must match reduced input shape %v along axis %d", ErrInvalid, dstShape, srcShape, axis))
	}
	var (
		outer    uint64 = 1
		axisSize        = uint64(srcShape[axis])
		inner    uint64 = 1
	)
	for i := range axis {
		outer *= uint64(srcShape[i])
	}
	for i := axis + 1; i < rank; i++ {
		inner *= uint64(srcShape[i])
	}
	if err = state.acquire(destination, input); err != nil {
		return state.reject("reduce sum", err)
	}
	if err = state.commands.encodeReduceSum(srcStorage.buffer, dstStorage.buffer, uint32(outer), uint32(axisSize), uint32(inner), srcStorage.dtype); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode reduce sum: %w", err)
	}
	return nil
}

// ReduceMax records a maximum reduction of input along axis into destination.
// Negative axes normalize as axis + len(input.Shape()). Both Float32 and
// Float16 tensors are supported with NaN propagation. Destination must share
// input's dtype and device, not alias input (including through Tensor.View),
// and have either the keepdims shape or, for rank > 1, the squeezed shape.
func (s *Scope) ReduceMax(input, destination *Tensor, axis int) (err error) {
	return s.reduceMinMax("reduce max", input, destination, axis, false)
}

// ReduceMin records a minimum reduction of input along axis into destination.
// It follows the axis normalization, shape, dtype, NaN propagation, and
// ownership rules of ReduceMax.
func (s *Scope) ReduceMin(input, destination *Tensor, axis int) (err error) {
	return s.reduceMinMax("reduce min", input, destination, axis, true)
}

func (s *Scope) reduceMinMax(name string, input, destination *Tensor, axis int, isMin bool) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if input == nil || input.state == nil || destination == nil || destination.state == nil {
		return state.reject(name, fmt.Errorf("%w: missing input or destination", ErrInvalid))
	}
	var (
		srcStorage = input.state.storage
		dstStorage = destination.state.storage
		srcShape   = input.state.shape
		dstShape   = destination.state.shape
		rank       = len(srcShape)
	)
	if srcStorage.dtype != Float32 && srcStorage.dtype != Float16 {
		return state.reject(name, fmt.Errorf("%w: %s requires float32 or float16 tensors, got %s", ErrInvalid, name, srcStorage.dtype))
	}
	if dstStorage.dtype != srcStorage.dtype {
		return state.reject(name, fmt.Errorf("%w: %s requires matching %s tensors, got %s", ErrInvalid, name, srcStorage.dtype, dstStorage.dtype))
	}
	if srcStorage.count > math.MaxUint32 || dstStorage.count > math.MaxUint32 {
		return state.reject(name, fmt.Errorf("%w: tensor element count exceeds the Metal %s index range", ErrInvalid, name))
	}
	if axis < 0 {
		axis += rank
	}
	if axis < 0 || axis >= rank {
		return state.reject(name, fmt.Errorf("%w: %s axis %d out of range for rank %d", ErrInvalid, name, axis, rank))
	}
	if !matchesReducedShape(srcShape, dstShape, axis) {
		return state.reject(name, fmt.Errorf("%w: destination shape %v must match reduced input shape %v along axis %d", ErrInvalid, dstShape, srcShape, axis))
	}
	var (
		outer    uint64 = 1
		axisSize        = uint64(srcShape[axis])
		inner    uint64 = 1
	)
	for i := range axis {
		outer *= uint64(srcShape[i])
	}
	for i := axis + 1; i < rank; i++ {
		inner *= uint64(srcShape[i])
	}
	if err = state.acquire(destination, input); err != nil {
		return state.reject(name, err)
	}
	if err = state.commands.encodeReduceMinMax(srcStorage.buffer, dstStorage.buffer, uint32(outer), uint32(axisSize), uint32(inner), isMin, srcStorage.dtype); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode %s: %w", name, err)
	}
	return nil
}

// GridSampleMode selects interpolation for Scope.GridSample2D.
type GridSampleMode uint32

const (
	// GridSampleBilinear uses bilinear interpolation over the four surrounding pixels.
	GridSampleBilinear GridSampleMode = iota
	// GridSampleNearest selects the nearest pixel using round-to-nearest-even.
	GridSampleNearest
)

// GridSamplePaddingMode selects out-of-bounds coordinate handling for Scope.GridSample2D.
type GridSamplePaddingMode uint32

const (
	// GridSamplePadZeros treats each out-of-bounds corner independently as zero.
	GridSamplePadZeros GridSamplePaddingMode = iota
	// GridSamplePadBorder clamps out-of-bounds coordinates to [0, dim-1].
	GridSamplePadBorder
	// GridSamplePadReflection reflects out-of-bounds coordinates.
	GridSamplePadReflection
)

// GridSample2D records a 4D NCHW spatial grid sample matching ONNX GridSample
// and PyTorch grid_sample semantics. input has shape [N, C, H_in, W_in], grid
// has shape [N, H_out, W_out, 2] with (x, y) normalized coordinates in [-1, 1],
// and destination has shape [N, C, H_out, W_out]. All three tensors must share
// Float32 or Float16 dtype, and destination must not alias input or grid.
// Coordinate unnormalization, reflection, and interpolation weights always
// execute in FP32 even for Float16 tensors.
func (s *Scope) GridSample2D(
	input, grid, destination *Tensor,
	mode GridSampleMode,
	paddingMode GridSamplePaddingMode,
	alignCorners bool,
) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if input == nil || input.state == nil || grid == nil || grid.state == nil || destination == nil || destination.state == nil {
		return state.reject("grid sample 2d", fmt.Errorf("%w: missing input, grid, or destination", ErrInvalid))
	}
	if mode > GridSampleNearest {
		return state.reject("grid sample 2d", fmt.Errorf("%w: unsupported grid sample mode %d", ErrInvalid, mode))
	}
	if paddingMode > GridSamplePadReflection {
		return state.reject("grid sample 2d", fmt.Errorf("%w: unsupported grid sample padding mode %d", ErrInvalid, paddingMode))
	}
	var (
		inStorage   = input.state.storage
		gridStorage = grid.state.storage
		dstStorage  = destination.state.storage
		inShape     = input.state.shape
		gridShape   = grid.state.shape
		dstShape    = destination.state.shape
	)
	if (inStorage.dtype != Float32 && inStorage.dtype != Float16) ||
		gridStorage.dtype != inStorage.dtype ||
		dstStorage.dtype != inStorage.dtype {
		return state.reject("grid sample 2d", fmt.Errorf("%w: grid sample 2d requires matching float32 or float16 tensors", ErrInvalid))
	}
	if len(inShape) != 4 || len(gridShape) != 4 || len(dstShape) != 4 {
		return state.reject("grid sample 2d", fmt.Errorf("%w: grid sample 2d requires rank-4 tensors, got %d, %d, %d", ErrInvalid, len(inShape), len(gridShape), len(dstShape)))
	}
	var (
		batch    = inShape[0]
		channels = inShape[1]
		inH      = inShape[2]
		inW      = inShape[3]
		outH     = gridShape[1]
		outW     = gridShape[2]
	)
	if gridShape[0] != batch || gridShape[3] != 2 {
		return state.reject("grid sample 2d", fmt.Errorf("%w: grid shape %v incompatible with input batch %d (want [N, H_out, W_out, 2])", ErrInvalid, gridShape, batch))
	}
	if dstShape[0] != batch || dstShape[1] != channels || dstShape[2] != outH || dstShape[3] != outW {
		return state.reject("grid sample 2d", fmt.Errorf("%w: destination shape %v must match [%d, %d, %d, %d]", ErrInvalid, dstShape, batch, channels, outH, outW))
	}
	if inStorage.count > math.MaxUint32 || gridStorage.count > math.MaxUint32 || dstStorage.count > math.MaxUint32 {
		return state.reject("grid sample 2d", fmt.Errorf("%w: tensor element count exceeds uint32", ErrInvalid))
	}
	if err = state.acquire(destination, input, grid); err != nil {
		return state.reject("grid sample 2d", err)
	}
	var spec = device.GridSample2DSpec{
		Batch:        uint32(batch),
		Channels:     uint32(channels),
		InH:          uint32(inH),
		InW:          uint32(inW),
		OutH:         uint32(outH),
		OutW:         uint32(outW),
		Mode:         device.GridSampleMode(mode),
		PaddingMode:  device.GridSamplePaddingMode(paddingMode),
		AlignCorners: alignCorners,
		Float16:      inStorage.dtype == Float16,
	}
	if err = state.commands.encodeGridSample2D(inStorage.buffer, gridStorage.buffer, dstStorage.buffer, spec); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode grid sample 2d: %w", err)
	}
	return nil
}

// TopK records a top-k selection of input along axis, writing the k extreme
// values into valuesDst (matching Float32 or Float16 dtype) and their
// zero-based int32 axis indices into indicesDst (Int32). Negative axes
// normalize as axis + len(input.Shape()). Ties on equal values are broken
// deterministically in favor of the smaller original index along axis.
// valuesDst and indicesDst remain GPU-resident and can feed directly into
// subsequent operations (such as GatherElements) within the same Scope.
func (s *Scope) TopK(
	input, valuesDst, indicesDst *Tensor,
	axis, k int,
	largest, sorted bool,
) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if input == nil || input.state == nil || valuesDst == nil || valuesDst.state == nil || indicesDst == nil || indicesDst.state == nil {
		return state.reject("topk", fmt.Errorf("%w: missing input, valuesDst, or indicesDst", ErrInvalid))
	}
	var (
		inStorage  = input.state.storage
		valStorage = valuesDst.state.storage
		idxStorage = indicesDst.state.storage
		inShape    = input.state.shape
		valShape   = valuesDst.state.shape
		idxShape   = indicesDst.state.shape
		rank       = len(inShape)
	)
	if inStorage.dtype != Float32 && inStorage.dtype != Float16 {
		return state.reject("topk", fmt.Errorf("%w: topk requires float32 or float16 input, got %s", ErrInvalid, inStorage.dtype))
	}
	if valStorage.dtype != inStorage.dtype {
		return state.reject("topk", fmt.Errorf("%w: topk valuesDst dtype %s must match input dtype %s", ErrInvalid, valStorage.dtype, inStorage.dtype))
	}
	if idxStorage.dtype != Int32 {
		return state.reject("topk", fmt.Errorf("%w: topk indicesDst must be int32, got %s", ErrInvalid, idxStorage.dtype))
	}
	if axis < 0 {
		axis += rank
	}
	if axis < 0 || axis >= rank {
		return state.reject("topk", fmt.Errorf("%w: topk axis %d out of range for rank %d", ErrInvalid, axis, rank))
	}
	var axisSize = inShape[axis]
	if axisSize <= 0 || axisSize > math.MaxInt32 {
		return state.reject("topk", fmt.Errorf("%w: topk axis size %d exceeds int32 range", ErrInvalid, axisSize))
	}
	if k <= 0 || int64(k) > axisSize {
		return state.reject("topk", fmt.Errorf("%w: topk k=%d out of range [1, %d]", ErrInvalid, k, axisSize))
	}
	if len(valShape) != rank || len(idxShape) != rank {
		return state.reject("topk", fmt.Errorf("%w: topk destination ranks %d, %d must match input rank %d", ErrInvalid, len(valShape), len(idxShape), rank))
	}
	for d := range rank {
		var want = inShape[d]
		if d == axis {
			want = int64(k)
		}
		if valShape[d] != want || idxShape[d] != want {
			return state.reject("topk", fmt.Errorf("%w: topk destination shapes %v, %v mismatch expected dim %d on axis %d", ErrInvalid, valShape, idxShape, want, d))
		}
	}
	if inStorage.count > math.MaxUint32 || valStorage.count > math.MaxUint32 {
		return state.reject("topk", fmt.Errorf("%w: topk element count exceeds uint32", ErrInvalid))
	}
	var (
		outer uint64 = 1
		inner uint64 = 1
	)
	for d := range axis {
		outer *= uint64(inShape[d])
	}
	for d := axis + 1; d < rank; d++ {
		inner *= uint64(inShape[d])
	}
	if err = state.acquireDestinations([]*Tensor{valuesDst, indicesDst}, input); err != nil {
		return state.reject("topk", err)
	}
	var spec = device.TopKSpec{
		Outer:    uint32(outer),
		AxisSize: uint32(axisSize),
		Inner:    uint32(inner),
		K:        uint32(k),
		Largest:  largest,
		Sorted:   sorted,
		Float16:  inStorage.dtype == Float16,
	}
	if err = state.commands.encodeTopK(inStorage.buffer, valStorage.buffer, idxStorage.buffer, spec); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode topk: %w", err)
	}
	return nil
}

// GatherElements records an ONNX GatherElements operation gathering elements
// from data along axis using GPU-resident Int32 indices into destination.
// data, indices, and destination must share rank in [1, 6], destination.Shape()
// must equal indices.Shape(), and non-axis dimensions of indices must not
// exceed data's corresponding dimensions. Negative axes normalize as
// axis + rank. Negative index values wrap by adding data.Shape()[axis].
// Non-quantized data dtypes (Float32, Float16, BFloat16, Int32) are supported.
func (s *Scope) GatherElements(data, indices, destination *Tensor, axis int) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if data == nil || data.state == nil || indices == nil || indices.state == nil || destination == nil || destination.state == nil {
		return state.reject("gather elements", fmt.Errorf("%w: missing data, indices, or destination", ErrInvalid))
	}
	var (
		dataStorage = data.state.storage
		idxStorage  = indices.state.storage
		dstStorage  = destination.state.storage
		dataShape   = data.state.shape
		idxShape    = indices.state.shape
		dstShape    = destination.state.shape
		rank        = len(dataShape)
	)
	if !dataStorage.dtype.Valid() || dataStorage.dtype.IsQuantized() {
		return state.reject("gather elements", fmt.Errorf("%w: gather elements requires non-quantized data tensor, got %s", ErrInvalid, dataStorage.dtype))
	}
	if dstStorage.dtype != dataStorage.dtype {
		return state.reject("gather elements", fmt.Errorf("%w: gather elements destination dtype %s must match data dtype %s", ErrInvalid, dstStorage.dtype, dataStorage.dtype))
	}
	if idxStorage.dtype != Int32 {
		return state.reject("gather elements", fmt.Errorf("%w: gather elements requires int32 indices, got %s", ErrInvalid, idxStorage.dtype))
	}
	if rank == 0 || rank > device.GatherElementsMaxRank || len(idxShape) != rank || len(dstShape) != rank {
		return state.reject("gather elements", fmt.Errorf("%w: gather elements requires matching rank in [1, %d], got %d, %d, %d", ErrInvalid, device.GatherElementsMaxRank, rank, len(idxShape), len(dstShape)))
	}
	if axis < 0 {
		axis += rank
	}
	if axis < 0 || axis >= rank {
		return state.reject("gather elements", fmt.Errorf("%w: gather elements axis %d out of range for rank %d", ErrInvalid, axis, rank))
	}
	if !slices.Equal(idxShape, dstShape) {
		return state.reject("gather elements", fmt.Errorf("%w: gather elements destination shape %v must match indices shape %v", ErrInvalid, dstShape, idxShape))
	}
	if dataShape[axis] <= 0 || dataShape[axis] > math.MaxInt32 {
		return state.reject("gather elements", fmt.Errorf("%w: gather elements axis size %d exceeds int32 range", ErrInvalid, dataShape[axis]))
	}
	if dataStorage.count > math.MaxUint32 || dstStorage.count > math.MaxUint32 {
		return state.reject("gather elements", fmt.Errorf("%w: gather elements element count exceeds uint32", ErrInvalid))
	}
	var (
		spec = device.GatherElementsSpec{
			Rank:                uint32(rank),
			Axis:                uint32(axis),
			Count:               uint32(dstStorage.count),
			DataAxisDim:         uint32(dataShape[axis]),
			OutAxisDim:          uint32(idxShape[axis]),
			MatchingNonAxisDims: true,
			ElemBytes:           uint32(dataStorage.dtype.Bytes()),
		}
		outer uint64 = 1
		inner uint64 = 1
	)
	for d := range rank {
		if d != axis {
			if idxShape[d] > dataShape[d] {
				return state.reject("gather elements", fmt.Errorf("%w: gather elements indices dim %d (%d) exceeds data dim (%d)", ErrInvalid, d, idxShape[d], dataShape[d]))
			}
			if idxShape[d] != dataShape[d] {
				spec.MatchingNonAxisDims = false
			}
		}
		spec.DataDims[d] = uint32(dataShape[d])
		spec.OutDims[d] = uint32(idxShape[d])
		if d < axis {
			outer *= uint64(idxShape[d])
		} else if d > axis {
			inner *= uint64(idxShape[d])
		}
	}
	spec.Outer = uint32(outer)
	spec.Inner = uint32(inner)
	spec.DataStrides[rank-1] = 1
	spec.OutStrides[rank-1] = 1
	for d := rank - 2; d >= 0; d-- {
		spec.DataStrides[d] = spec.DataStrides[d+1] * spec.DataDims[d+1]
		spec.OutStrides[d] = spec.OutStrides[d+1] * spec.OutDims[d+1]
	}
	if err = state.acquire(destination, data, indices); err != nil {
		return state.reject("gather elements", err)
	}
	if err = state.commands.encodeGatherElements(dataStorage.buffer, idxStorage.buffer, dstStorage.buffer, spec); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode gather elements: %w", err)
	}
	return nil
}

// Tile repeats input along each axis according to repeats into destination,
// matching ONNX Tile semantics for ranks 1..6. Both input and destination must
// share a non-quantized dtype (Float32, Float16, BFloat16, or Int32), have
// identical rank, not alias each other, and satisfy
// destination.Shape()[d] == input.Shape()[d] * repeats[d] with repeats[d] >= 1.
func (s *Scope) Tile(input, destination *Tensor, repeats []int64) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if input == nil || input.state == nil || destination == nil || destination.state == nil {
		return state.reject("tile", fmt.Errorf("%w: missing input or destination", ErrInvalid))
	}
	var (
		srcStorage = input.state.storage
		dstStorage = destination.state.storage
		srcShape   = input.state.shape
		dstShape   = destination.state.shape
		rank       = len(srcShape)
	)
	if !srcStorage.dtype.Valid() || srcStorage.dtype.IsQuantized() {
		return state.reject("tile", fmt.Errorf("%w: tile requires non-quantized tensor, got %s", ErrInvalid, srcStorage.dtype))
	}
	if dstStorage.dtype != srcStorage.dtype {
		return state.reject("tile", fmt.Errorf("%w: tile requires matching %s tensors, got %s", ErrInvalid, srcStorage.dtype, dstStorage.dtype))
	}
	if rank == 0 || rank > device.TileMaxRank || len(dstShape) != rank {
		return state.reject("tile", fmt.Errorf("%w: tile requires matching rank in [1, %d], got %d and %d", ErrInvalid, device.TileMaxRank, rank, len(dstShape)))
	}
	if len(repeats) != rank {
		return state.reject("tile", fmt.Errorf("%w: tile requires %d repeats for rank %d, got %d", ErrInvalid, rank, rank, len(repeats)))
	}
	if srcStorage.count > math.MaxUint32 || dstStorage.count > math.MaxUint32 {
		return state.reject("tile", fmt.Errorf("%w: tile element count exceeds uint32", ErrInvalid))
	}
	var spec = device.TileSpec{
		Rank:      uint32(rank),
		Count:     uint32(dstStorage.count),
		ElemBytes: uint32(srcStorage.dtype.Bytes()),
	}
	for d := range rank {
		if repeats[d] <= 0 || srcShape[d]*repeats[d] != dstShape[d] {
			return state.reject("tile", fmt.Errorf("%w: tile axis %d output dim %d != %d * %d", ErrInvalid, d, dstShape[d], srcShape[d], repeats[d]))
		}
		spec.InDims[d] = uint32(srcShape[d])
	}
	spec.InStrides[rank-1] = 1
	spec.OutStrides[rank-1] = 1
	for d := rank - 2; d >= 0; d-- {
		spec.InStrides[d] = spec.InStrides[d+1] * uint32(srcShape[d+1])
		spec.OutStrides[d] = spec.OutStrides[d+1] * uint32(dstShape[d+1])
	}
	if err = state.acquire(destination, input); err != nil {
		return state.reject("tile", err)
	}
	if err = state.commands.encodeTile(srcStorage.buffer, dstStorage.buffer, spec); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode tile: %w", err)
	}
	return nil
}

func matchesReducedShape(srcShape, dstShape []int64, axis int) (ok bool) {
	var rank = len(srcShape)
	if len(dstShape) == rank {
		for d := range rank {
			var want = srcShape[d]
			if d == axis {
				want = 1
			}
			if dstShape[d] != want {
				return false
			}
		}
		return true
	}
	if rank > 1 && len(dstShape) == rank-1 {
		var dstIdx int
		for d := range rank {
			if d == axis {
				continue
			}
			if dstShape[dstIdx] != srcShape[d] {
				return false
			}
			dstIdx++
		}
		return true
	}
	return false
}

// PadMode selects how out-of-bounds coordinates are resolved by Scope.Pad.
type PadMode uint32

const (
	// PadModeConstant fills out-of-bounds positions with constantValue.
	PadModeConstant PadMode = iota
	// PadModeReflect mirrors input values without repeating edge elements.
	PadModeReflect
	// PadModeEdge clamps out-of-bounds coordinates to the nearest edge element.
	PadModeEdge
)

// Pad records an N-D tensor padding operation (up to 6D) from src into dst
// using ONNX-layout pads [begin_0..begin_{r-1}, end_0..end_{r-1}]. Both src
// and dst must be disjoint, initialized (for src), and have matching Float32 or
// Float16 dtype. Negative pad values (cropping) are supported.
func (s *Scope) Pad(dst, src *Tensor, pads []int64, mode PadMode, constantValue float32) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if src == nil || src.state == nil || dst == nil || dst.state == nil {
		return state.reject("pad", fmt.Errorf("%w: missing source or destination", ErrInvalid))
	}
	if mode > PadModeEdge {
		return state.reject("pad", fmt.Errorf("%w: unsupported pad mode %d", ErrInvalid, mode))
	}
	var (
		srcStorage = src.state.storage
		dstStorage = dst.state.storage
	)
	if srcStorage.dtype != dstStorage.dtype || (srcStorage.dtype != Float32 && srcStorage.dtype != Float16) {
		return state.reject("pad", fmt.Errorf("%w: pad requires matching float32 or float16 tensors", ErrInvalid))
	}
	if srcStorage == dstStorage {
		return state.reject("pad", fmt.Errorf("%w: pad destination must not alias source", ErrInvalid))
	}
	var (
		srcShape = src.state.shape
		dstShape = dst.state.shape
		rank     = len(srcShape)
	)
	if rank == 0 || rank > device.PadMaxRank || len(dstShape) != rank {
		return state.reject("pad", fmt.Errorf("%w: pad requires matching rank in [1, %d], got %d and %d", ErrInvalid, device.PadMaxRank, rank, len(dstShape)))
	}
	if len(pads) != 2*rank {
		return state.reject("pad", fmt.Errorf("%w: pad requires %d pad entries for rank %d, got %d", ErrInvalid, 2*rank, rank, len(pads)))
	}
	var spec = device.PadSpec{
		Rank:          uint32(rank),
		Mode:          device.PadMode(mode),
		ConstantValue: constantValue,
		Float16:       srcStorage.dtype == Float16,
	}
	var outTotal uint64 = 1
	for d := range rank {
		var (
			inDim    = srcShape[d]
			padBegin = pads[d]
			padEnd   = pads[rank+d]
			wantOut  = inDim + padBegin + padEnd
		)
		if inDim <= 0 || inDim > math.MaxUint32 || dstShape[d] <= 0 || dstShape[d] > math.MaxUint32 {
			return state.reject("pad", fmt.Errorf("%w: pad dimension out of uint32 range", ErrInvalid))
		}
		if padBegin < math.MinInt32 || padBegin > math.MaxInt32 || wantOut != dstShape[d] {
			return state.reject("pad", fmt.Errorf("%w: pad axis %d output dim %d != expected %d", ErrInvalid, d, dstShape[d], wantOut))
		}
		spec.InDims[d] = uint32(inDim)
		spec.OutDims[d] = uint32(dstShape[d])
		spec.PadBegin[d] = int32(padBegin)
		outTotal *= uint64(dstShape[d])
		if outTotal > math.MaxUint32 {
			return state.reject("pad", fmt.Errorf("%w: pad output element count exceeds uint32", ErrInvalid))
		}
	}
	spec.Count = uint32(outTotal)
	spec.InStrides[rank-1] = 1
	spec.OutStrides[rank-1] = 1
	for d := rank - 2; d >= 0; d-- {
		spec.InStrides[d] = spec.InStrides[d+1] * spec.InDims[d+1]
		spec.OutStrides[d] = spec.OutStrides[d+1] * spec.OutDims[d+1]
	}
	if err = state.acquire(dst, src); err != nil {
		return state.reject("pad", err)
	}
	if err = state.commands.encodePad(srcStorage.buffer, dstStorage.buffer, spec); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode pad: %w", err)
	}
	return nil
}

// SliceAxis copies destination.Shape()[axis] elements along axis from input
// starting at start with stride step into destination. Negative axes normalize
// as axis + len(input.Shape()). Non-quantized tensors (Float32, Float16,
// BFloat16) of rank 1..6 with matching dtype, rank, and non-slice dimensions
// are supported. step must be non-zero, and both start and
// start + (outAxis-1)*step must lie within [0, input.Shape()[axis]).
// Destination must not alias input (including through Tensor.View).
func (s *Scope) SliceAxis(input, destination *Tensor, axis, start, step int) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if input == nil || input.state == nil || destination == nil || destination.state == nil {
		return state.reject("slice axis", fmt.Errorf("%w: missing input or destination", ErrInvalid))
	}
	var (
		srcStorage = input.state.storage
		dstStorage = destination.state.storage
		srcShape   = input.state.shape
		dstShape   = destination.state.shape
		rank       = len(srcShape)
	)
	if !srcStorage.dtype.Valid() || srcStorage.dtype.IsQuantized() {
		return state.reject("slice axis", fmt.Errorf("%w: slice axis requires non-quantized tensor, got %s", ErrInvalid, srcStorage.dtype))
	}
	if dstStorage.dtype != srcStorage.dtype {
		return state.reject("slice axis", fmt.Errorf("%w: slice axis requires matching %s tensors, got %s", ErrInvalid, srcStorage.dtype, dstStorage.dtype))
	}
	if rank == 0 || rank > maxTensorRank {
		return state.reject("slice axis", fmt.Errorf("%w: slice axis requires rank 1..%d, got %d", ErrInvalid, maxTensorRank, rank))
	}
	if len(dstShape) != rank {
		return state.reject("slice axis", fmt.Errorf("%w: destination rank %d must match input rank %d", ErrInvalid, len(dstShape), rank))
	}
	if axis < 0 {
		axis += rank
	}
	if axis < 0 || axis >= rank {
		return state.reject("slice axis", fmt.Errorf("%w: slice axis %d out of range for rank %d", ErrInvalid, axis, rank))
	}
	if srcStorage.count > math.MaxUint32 || dstStorage.count > math.MaxUint32 {
		return state.reject("slice axis", fmt.Errorf("%w: tensor element count exceeds the Metal slice axis index range", ErrInvalid))
	}
	for d := range rank {
		if d != axis && srcShape[d] != dstShape[d] {
			return state.reject("slice axis", fmt.Errorf("%w: destination shape %v does not match input shape %v along non-slice axis %d", ErrInvalid, dstShape, srcShape, d))
		}
	}
	if step == 0 {
		return state.reject("slice axis", fmt.Errorf("%w: slice axis step must be non-zero", ErrInvalid))
	}
	if start < math.MinInt32 || start > math.MaxInt32 || step < math.MinInt32 || step > math.MaxInt32 {
		return state.reject("slice axis", fmt.Errorf("%w: slice axis start or step exceeds int32 range", ErrInvalid))
	}
	var (
		inAxis  = srcShape[axis]
		outAxis = dstShape[axis]
		start64 = int64(start)
		last64  = start64 + (outAxis-1)*int64(step)
	)
	if start64 < 0 || start64 >= inAxis || last64 < 0 || last64 >= inAxis {
		return state.reject("slice axis", fmt.Errorf("%w: slice range [%d .. %d] (step %d) out of bounds for axis length %d", ErrInvalid, start64, last64, step, inAxis))
	}
	var (
		outer uint64 = 1
		inner uint64 = 1
	)
	for d := range axis {
		outer *= uint64(srcShape[d])
	}
	for d := axis + 1; d < rank; d++ {
		inner *= uint64(srcShape[d])
	}
	if err = state.acquire(destination, input); err != nil {
		return state.reject("slice axis", err)
	}
	var spec = device.SliceAxisSpec{
		Outer:     uint32(outer),
		InAxis:    uint32(inAxis),
		OutAxis:   uint32(outAxis),
		Inner:     uint32(inner),
		Start:     int32(start),
		Step:      int32(step),
		ElemBytes: uint32(srcStorage.dtype.Bytes()),
	}
	if err = state.commands.encodeSliceAxis(srcStorage.buffer, dstStorage.buffer, spec); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode slice axis: %w", err)
	}
	return nil
}

func (s *Scope) elementwise(name string, operation device.ElementwiseOperation, destination *Tensor, inputs ...*Tensor) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if destination == nil || destination.state == nil {
		return state.reject(name, fmt.Errorf("%w: missing destination", ErrInvalid))
	}
	var (
		dstStorage = destination.state.storage
		dstDType   = dstStorage.dtype
	)
	if dstDType != Float32 && dstDType != Float16 {
		return state.reject(name, fmt.Errorf("%w: %s requires float32 or float16 tensors, got %s", ErrInvalid, name, dstDType))
	}
	if dstStorage.count > math.MaxUint32 {
		return state.reject(name, fmt.Errorf("%w: tensor element count exceeds the Metal elementwise index range", ErrInvalid))
	}
	for _, input := range inputs {
		if input == nil || input.state == nil {
			return state.reject(name, fmt.Errorf("%w: missing input", ErrInvalid))
		}
		if input.state.storage.dtype != dstDType {
			return state.reject(name, fmt.Errorf("%w: %s requires matching %s tensors, got %s", ErrInvalid, name, dstDType, input.state.storage.dtype))
		}
		if !slices.Equal(input.state.shape, destination.state.shape) {
			return state.reject(name, fmt.Errorf("%w: tensor shapes differ", ErrInvalid))
		}
	}
	if err = state.acquire(destination, inputs...); err != nil {
		return state.reject(name, err)
	}

	var second allocation
	if len(inputs) == 2 {
		second = inputs[1].state.storage.buffer
	}
	if err = state.commands.encodeElementwise(inputs[0].state.storage.buffer, second, dstStorage.buffer, operation, dstDType); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode %s: %w", name, err)
	}
	return nil
}

// MatMul records destination[M,N] = left[M,K] × right[K,N]. All tensors must
// be contiguous row-major matrices with positive dimensions and at most
// 2³²−1 elements each. For Float32 left, destination must be Float32 and right
// may be Float32, Float16, or BFloat16. For Float16 left, right must be Float16
// and destination may be Float16 or Float32. Use M=1 for a single-row
// projection. Operands must be on this device. The inputs may share an
// allocation. They must already be initialized or written by an earlier
// operation in the same scope. Destination is fully overwritten and must be
// distinct from both inputs.
//
// Each dot product accumulates in FP32 and may use fused multiply-add. For
// Float32 × Float32, accumulation proceeds in contraction order. NaNs
// propagate, and infinite operands follow IEEE arithmetic, including NaN for
// zero times infinity or addition of opposite infinities. NaN payloads, signed
// zero and subnormal preservation are unspecified.
func (s *Scope) MatMul(left, right, destination *Tensor) (err error) {
	return s.matMul(left, right, destination, false)
}

// MatMulRightTranspose records destination[M,N] = left[M,K] × right[N,K]ᵀ
// without moving or transposing the stored right operand. It uses the same
// row-major output, ownership, shape limits, and FP32 accumulation semantics as
// MatMul, and supports Float32, Float16, BFloat16, Q8_0, Q4_0, Q4_1, Q4_K, and
// Q6_K right weights (with K % 32 == 0 required for Q8_0, Q4_0, and Q4_1, and
// K % 256 == 0 required for Q4_K and Q6_K).
func (s *Scope) MatMulRightTranspose(left, right, destination *Tensor) (err error) {
	return s.matMul(left, right, destination, true)
}

func (s *Scope) matMul(left, right, destination *Tensor, rightTransposed bool) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	for _, operand := range [3]*Tensor{left, right, destination} {
		if operand == nil || operand.state == nil || len(operand.state.shape) != 2 {
			return state.reject("matmul", fmt.Errorf("%w: operands must be rank-two tensors", ErrInvalid))
		}
		if operand.state.storage.count > math.MaxUint32 {
			return state.reject("matmul", fmt.Errorf("%w: tensor element count exceeds the Metal matmul index range", ErrInvalid))
		}
	}
	var (
		leftStorage  = left.state.storage
		rightStorage = right.state.storage
		dstStorage   = destination.state.storage
	)
	if leftStorage.dtype != Float32 && leftStorage.dtype != Float16 {
		return state.reject("matmul", fmt.Errorf("%w: matmul requires float32 or float16 left operand, got %s", ErrInvalid, leftStorage.dtype))
	}
	if leftStorage.dtype == Float16 {
		if rightStorage.dtype != Float16 || (dstStorage.dtype != Float16 && dstStorage.dtype != Float32) {
			return state.reject("matmul", fmt.Errorf("%w: float16 matmul requires float16 right and float16 or float32 destination, got right=%s dst=%s", ErrInvalid, rightStorage.dtype, dstStorage.dtype))
		}
	} else {
		if !rightStorage.dtype.Valid() || rightStorage.dtype == Int32 {
			return state.reject("matmul", fmt.Errorf("%w: matmul right operand has unsupported dtype %s", ErrInvalid, rightStorage.dtype))
		}
		if rightStorage.dtype.IsQuantized() && !rightTransposed {
			return state.reject("matmul", fmt.Errorf("%w: %s weights require MatMulRightTranspose", ErrInvalid, rightStorage.dtype))
		}
		if dstStorage.dtype != Float32 {
			return state.reject("matmul", fmt.Errorf("%w: matmul requires float32 destination, got %s", ErrInvalid, dstStorage.dtype))
		}
	}

	var (
		m      = left.state.shape[0]
		k      = left.state.shape[1]
		rightK = right.state.shape[0]
		n      = right.state.shape[1]
	)
	if rightTransposed {
		rightK, n = n, rightK
	}
	if k != rightK || destination.state.shape[0] != m || destination.state.shape[1] != n {
		return state.reject("matmul", fmt.Errorf("%w: incompatible left %v, right %v and destination %v shapes (right transposed: %t)",
			ErrInvalid, left.state.shape, right.state.shape, destination.state.shape, rightTransposed))
	}
	if rightStorage.dtype.IsQuantized() && k%int64(rightStorage.dtype.BlockSize()) != 0 {
		return state.reject("matmul", fmt.Errorf("%w: %s inner dimension %d must be a multiple of %d", ErrInvalid, rightStorage.dtype, k, rightStorage.dtype.BlockSize()))
	}
	if err = state.acquire(destination, left, right); err != nil {
		return state.reject("matmul", err)
	}
	if err = state.commands.encodeMatMul(leftStorage.buffer, rightStorage.buffer, dstStorage.buffer,
		uint32(m), uint32(n), uint32(k), rightTransposed, leftStorage.dtype, rightStorage.dtype, dstStorage.dtype); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode matmul: %w", err)
	}
	return nil
}

// MatMulBiasAct records destination[M,N] = act(left[M,K] × right[K,N] + bias[N])
// in a single fused dispatch. bias is optional (may be nil); when non-nil it must
// be a rank-one tensor of shape [N] matching destination.DType(). Supports
// Float32 and Float16 activations and Float32, Float16, or BFloat16 weights
// (non-quantized).
func (s *Scope) MatMulBiasAct(left, right, bias, destination *Tensor, activation MatMulActivation) (err error) {
	return s.matMulBiasAct(left, right, bias, destination, false, activation)
}

// MatMulRightTransposeBiasAct records destination[M,N] = act(left[M,K] × right[N,K]ᵀ + bias[N])
// in a single fused dispatch without transposing right. bias is optional (may be nil);
// when non-nil it must be a rank-one tensor of shape [N] matching destination.DType().
func (s *Scope) MatMulRightTransposeBiasAct(left, right, bias, destination *Tensor, activation MatMulActivation) (err error) {
	return s.matMulBiasAct(left, right, bias, destination, true, activation)
}

func (s *Scope) matMulBiasAct(left, right, bias, destination *Tensor, rightTransposed bool, activation MatMulActivation) (err error) {
	if !activation.valid() {
		var state *scopeState
		if state, err = s.beginEncoding(); err != nil {
			return err
		}
		defer state.mutex.Unlock()
		return state.reject("matmulBiasAct", fmt.Errorf("%w: invalid matmul activation %d", ErrInvalid, activation))
	}
	if bias == nil && activation == MatMulActivationNone {
		return s.matMul(left, right, destination, rightTransposed)
	}

	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	for _, operand := range [3]*Tensor{left, right, destination} {
		if operand == nil || operand.state == nil || len(operand.state.shape) != 2 {
			return state.reject("matmulBiasAct", fmt.Errorf("%w: operands must be rank-two tensors", ErrInvalid))
		}
		if operand.state.storage.count > math.MaxUint32 {
			return state.reject("matmulBiasAct", fmt.Errorf("%w: tensor element count exceeds the matmul index range", ErrInvalid))
		}
	}
	var (
		leftStorage  = left.state.storage
		rightStorage = right.state.storage
		dstStorage   = destination.state.storage
	)
	if leftStorage.dtype != Float32 && leftStorage.dtype != Float16 {
		return state.reject("matmulBiasAct", fmt.Errorf("%w: matmul requires float32 or float16 left operand, got %s", ErrInvalid, leftStorage.dtype))
	}
	if leftStorage.dtype == Float16 {
		if rightStorage.dtype != Float16 || (dstStorage.dtype != Float16 && dstStorage.dtype != Float32) {
			return state.reject("matmulBiasAct", fmt.Errorf("%w: float16 matmul requires float16 right and float16 or float32 destination, got right=%s dst=%s", ErrInvalid, rightStorage.dtype, dstStorage.dtype))
		}
	} else {
		if rightStorage.dtype != Float32 && rightStorage.dtype != Float16 && rightStorage.dtype != BFloat16 {
			return state.reject("matmulBiasAct", fmt.Errorf("%w: MatMulBiasAct right operand has unsupported dtype %s", ErrInvalid, rightStorage.dtype))
		}
		if dstStorage.dtype != Float32 {
			return state.reject("matmulBiasAct", fmt.Errorf("%w: matmul requires float32 destination, got %s", ErrInvalid, dstStorage.dtype))
		}
	}

	var (
		m      = left.state.shape[0]
		k      = left.state.shape[1]
		rightK = right.state.shape[0]
		n      = right.state.shape[1]
	)
	if rightTransposed {
		rightK, n = n, rightK
	}
	if k != rightK || destination.state.shape[0] != m || destination.state.shape[1] != n {
		return state.reject("matmulBiasAct", fmt.Errorf("%w: incompatible left %v, right %v and destination %v shapes (right transposed: %t)",
			ErrInvalid, left.state.shape, right.state.shape, destination.state.shape, rightTransposed))
	}

	var biasBuf allocation
	if bias != nil {
		if bias.state == nil || !hasShape(bias, n) {
			return state.reject("matmulBiasAct", fmt.Errorf("%w: bias must be rank-one [%d]", ErrInvalid, n))
		}
		if bias.state.storage.dtype != dstStorage.dtype {
			return state.reject("matmulBiasAct", fmt.Errorf("%w: bias dtype %s must match destination dtype %s", ErrInvalid, bias.state.storage.dtype, dstStorage.dtype))
		}
		if err = state.acquire(destination, left, right, bias); err != nil {
			return state.reject("matmulBiasAct", err)
		}
		biasBuf = bias.state.storage.buffer
	} else {
		if err = state.acquire(destination, left, right); err != nil {
			return state.reject("matmulBiasAct", err)
		}
	}

	if err = state.commands.encodeMatMulBiasAct(
		leftStorage.buffer, rightStorage.buffer, biasBuf, dstStorage.buffer,
		uint32(m), uint32(n), uint32(k), rightTransposed,
		leftStorage.dtype, rightStorage.dtype, dstStorage.dtype, activation,
	); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode matmulBiasAct: %w", err)
	}
	return nil
}

const maxTensorRank = 6
const maxBatchDims = 4

// Transpose records a contiguous row-major axis permutation of input into
// destination for any rank 1..6 Float32, Float16, or BFloat16 tensor. perm
// must be a valid permutation of 0..rank-1, destination must have the exact
// permuted shape and matching dtype, and destination must not alias input
// (including through Tensor.View). Contiguous/identity permutations fast-path
// to a device blit copy.
func (s *Scope) Transpose(input, destination *Tensor, perm []int) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if input == nil || input.state == nil || destination == nil || destination.state == nil {
		return state.reject("transpose", fmt.Errorf("%w: missing input or destination", ErrInvalid))
	}
	var (
		srcStorage = input.state.storage
		dstStorage = destination.state.storage
	)
	if !srcStorage.dtype.Valid() || srcStorage.dtype.IsQuantized() {
		return state.reject("transpose", fmt.Errorf("%w: transpose requires non-quantized tensor, got %s", ErrInvalid, srcStorage.dtype))
	}
	if srcStorage.dtype != dstStorage.dtype {
		return state.reject("transpose", fmt.Errorf("%w: tensor dtypes differ (%s vs %s)", ErrInvalid, srcStorage.dtype, dstStorage.dtype))
	}
	var (
		inShape  = input.state.shape
		dstShape = destination.state.shape
		rank     = len(inShape)
	)
	if rank == 0 || rank > maxTensorRank {
		return state.reject("transpose", fmt.Errorf("%w: transpose requires rank 1..%d, got %d", ErrInvalid, maxTensorRank, rank))
	}
	if srcStorage.count > math.MaxUint32 {
		return state.reject("transpose", fmt.Errorf("%w: tensor element count exceeds the Metal transpose index range", ErrInvalid))
	}
	if len(perm) != rank || len(dstShape) != rank {
		return state.reject("transpose", fmt.Errorf("%w: permutation length %d and destination rank %d must match input rank %d", ErrInvalid, len(perm), len(dstShape), rank))
	}
	var seen [maxTensorRank]bool
	for i, axis := range perm {
		if axis < 0 || axis >= rank || seen[axis] {
			return state.reject("transpose", fmt.Errorf("%w: invalid transpose permutation %v for rank %d", ErrInvalid, perm, rank))
		}
		seen[axis] = true
		if dstShape[i] != inShape[axis] {
			return state.reject("transpose", fmt.Errorf("%w: destination shape %v does not match permuted input shape", ErrInvalid, dstShape))
		}
	}
	if err = state.acquire(destination, input); err != nil {
		return state.reject("transpose", err)
	}
	var spec, contiguous = buildTransposeSpec(inShape, perm, uint32(srcStorage.dtype.Bytes()), uint32(srcStorage.count))
	if contiguous {
		if err = state.commands.encodeCopy(srcStorage.buffer, dstStorage.buffer); err != nil {
			state.status = scopePoisoned
			return fmt.Errorf("gpu: encode transpose copy: %w", err)
		}
		return nil
	}
	if err = state.commands.encodeTranspose(srcStorage.buffer, dstStorage.buffer, spec); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode transpose: %w", err)
	}
	return nil
}

// Concat records a bit-exact concatenation of one or more non-quantized tensors
// (Float32, Float16, or BFloat16) along axis into destination. All inputs and
// destination must belong to this device, share the same DType and rank
// (1..6), match along every non-concat dimension, contain at most 2³²−1
// elements each, and have input axis lengths summing to destination.Shape()[axis].
// Duplicate read inputs are permitted; destination must not alias any input
// (including through Tensor.View).
func (s *Scope) Concat(inputs []*Tensor, destination *Tensor, axis int) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if len(inputs) == 0 {
		return state.reject("concat", fmt.Errorf("%w: concat requires at least one input", ErrInvalid))
	}
	if destination == nil || destination.state == nil {
		return state.reject("concat", fmt.Errorf("%w: missing destination", ErrInvalid))
	}
	var (
		dstStorage = destination.state.storage
		dstShape   = destination.state.shape
		rank       = len(dstShape)
	)
	if !dstStorage.dtype.Valid() || dstStorage.dtype.IsQuantized() {
		return state.reject("concat", fmt.Errorf("%w: concat requires non-quantized tensor, got %s", ErrInvalid, dstStorage.dtype))
	}
	if rank == 0 || rank > maxTensorRank {
		return state.reject("concat", fmt.Errorf("%w: concat requires rank 1..%d, got %d", ErrInvalid, maxTensorRank, rank))
	}
	if axis < 0 || axis >= rank {
		return state.reject("concat", fmt.Errorf("%w: concat axis %d out of range for rank %d", ErrInvalid, axis, rank))
	}
	if dstStorage.count > math.MaxUint32 {
		return state.reject("concat", fmt.Errorf("%w: tensor element count exceeds the Metal concat index range", ErrInvalid))
	}

	var (
		outer       uint64 = 1
		inner       uint64 = 1
		dstAxisLen         = uint64(dstShape[axis])
		axisSum     uint64
		srcBuffers  = make([]allocation, len(inputs))
		srcAxisLens = make([]uint32, len(inputs))
	)
	for d := 0; d < axis; d++ {
		outer *= uint64(dstShape[d])
	}
	for d := axis + 1; d < rank; d++ {
		inner *= uint64(dstShape[d])
	}
	for i, input := range inputs {
		if input == nil || input.state == nil {
			return state.reject("concat", fmt.Errorf("%w: missing input at index %d", ErrInvalid, i))
		}
		var srcStorage = input.state.storage
		if srcStorage.dtype != dstStorage.dtype {
			return state.reject("concat", fmt.Errorf("%w: tensor dtypes differ (%s vs %s)", ErrInvalid, srcStorage.dtype, dstStorage.dtype))
		}
		if srcStorage.count > math.MaxUint32 {
			return state.reject("concat", fmt.Errorf("%w: tensor element count exceeds the Metal concat index range", ErrInvalid))
		}
		var srcShape = input.state.shape
		if len(srcShape) != rank {
			return state.reject("concat", fmt.Errorf("%w: input %d rank %d must match destination rank %d", ErrInvalid, i, len(srcShape), rank))
		}
		for d := range rank {
			if d != axis && srcShape[d] != dstShape[d] {
				return state.reject("concat", fmt.Errorf("%w: input %d shape %v does not match destination shape %v along non-concat axis %d", ErrInvalid, i, srcShape, dstShape, d))
			}
		}
		var srcAxis = uint64(srcShape[axis])
		if srcAxis > dstAxisLen-axisSum {
			return state.reject("concat", fmt.Errorf("%w: sum of input concat axes exceeds destination axis %d", ErrInvalid, dstAxisLen))
		}
		axisSum += srcAxis
		srcBuffers[i] = srcStorage.buffer
		srcAxisLens[i] = uint32(srcAxis)
	}
	if axisSum != dstAxisLen {
		return state.reject("concat", fmt.Errorf("%w: sum of input concat axes %d does not match destination axis %d", ErrInvalid, axisSum, dstAxisLen))
	}
	if err = state.acquire(destination, inputs...); err != nil {
		return state.reject("concat", err)
	}
	var spec = device.ConcatSpec{
		Outer:       uint32(outer),
		Inner:       uint32(inner),
		DstAxisLen:  uint32(dstAxisLen),
		ElemBytes:   uint32(dstStorage.dtype.Bytes()),
		SrcAxisLens: srcAxisLens,
	}
	if err = state.commands.encodeConcat(srcBuffers, dstStorage.buffer, spec); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode concat: %w", err)
	}
	return nil
}

func buildTransposeSpec(inShape []int64, perm []int, elemBytes, count uint32) (spec device.TransposeSpec, contiguous bool) {
	var (
		rank   = len(inShape)
		inRaw  [maxTensorRank]uint64
		stride uint64 = 1
	)
	for i := rank - 1; i >= 0; i-- {
		inRaw[i] = stride
		stride *= uint64(inShape[i])
	}

	var (
		dims      [maxTensorRank]uint64
		inStrides [maxTensorRank]uint64
		coalesced int
	)
	for i := range rank {
		var (
			dim = uint64(inShape[perm[i]])
			is  = inRaw[perm[i]]
		)
		if dim == 1 {
			continue
		}
		if coalesced > 0 && inStrides[coalesced-1] == is*dim {
			dims[coalesced-1] *= dim
			inStrides[coalesced-1] = is
			continue
		}
		dims[coalesced] = dim
		inStrides[coalesced] = is
		coalesced++
	}
	if coalesced == 0 || (coalesced == 1 && inStrides[0] == 1) {
		return spec, true
	}

	spec.Rank = uint32(coalesced)
	spec.Count = count
	spec.ElemBytes = elemBytes
	var outStride uint64 = 1
	for i := coalesced - 1; i >= 0; i-- {
		spec.Dims[i] = uint32(dims[i])
		spec.OutStrides[i] = uint32(outStride)
		spec.InStrides[i] = uint32(inStrides[i])
		outStride *= dims[i]
	}
	return spec, false
}

// MatMulLeftTranspose records destination[M,N] = left[K,M]ᵀ × right[K,N]
// without materializing a transposed copy of left. Operands must be rank-two
// tensors with at most 2³²−1 elements each on this device. Left and destination
// must be Float32; right may be Float32, Float16, or BFloat16. Accumulation
// proceeds in FP32. Destination must not alias either input (including through
// Tensor.View).
func (s *Scope) MatMulLeftTranspose(left, right, destination *Tensor) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	for _, operand := range [3]*Tensor{left, right, destination} {
		if operand == nil || operand.state == nil || len(operand.state.shape) != 2 {
			return state.reject("matmul left transpose", fmt.Errorf("%w: operands must be rank-two tensors", ErrInvalid))
		}
		if operand.state.storage.count > math.MaxUint32 {
			return state.reject("matmul left transpose", fmt.Errorf("%w: tensor element count exceeds the Metal matmul index range", ErrInvalid))
		}
	}
	var (
		leftStorage  = left.state.storage
		rightStorage = right.state.storage
		dstStorage   = destination.state.storage
	)
	if leftStorage.dtype != Float32 {
		return state.reject("matmul left transpose", fmt.Errorf("%w: matmul left transpose requires float32 left operand, got %s", ErrInvalid, leftStorage.dtype))
	}
	if rightStorage.dtype != Float32 && rightStorage.dtype != Float16 && rightStorage.dtype != BFloat16 {
		return state.reject("matmul left transpose", fmt.Errorf("%w: matmul left transpose right operand has unsupported dtype %s", ErrInvalid, rightStorage.dtype))
	}
	if dstStorage.dtype != Float32 {
		return state.reject("matmul left transpose", fmt.Errorf("%w: matmul left transpose requires float32 destination, got %s", ErrInvalid, dstStorage.dtype))
	}
	var (
		k      = left.state.shape[0]
		m      = left.state.shape[1]
		rightK = right.state.shape[0]
		n      = right.state.shape[1]
	)
	if k != rightK || destination.state.shape[0] != m || destination.state.shape[1] != n {
		return state.reject("matmul left transpose", fmt.Errorf("%w: incompatible left %v, right %v and destination %v shapes",
			ErrInvalid, left.state.shape, right.state.shape, destination.state.shape))
	}
	if err = state.acquire(destination, left, right); err != nil {
		return state.reject("matmul left transpose", err)
	}
	if err = state.commands.encodeMatMulLeftTranspose(
		leftStorage.buffer,
		rightStorage.buffer,
		dstStorage.buffer,
		uint32(m),
		uint32(n),
		uint32(k),
		rightStorage.dtype,
	); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode matmul left transpose: %w", err)
	}
	return nil
}

// BatchedMatMul records destination[...,M,N] = left[...,M,K] × right[...,K,N]
// for rank 2..6 tensors with ONNX/NumPy right-aligned broadcasting over up to
// 4 leading batch dimensions. Left and destination must be Float32; right may
// be Float32, Float16, or BFloat16. Accumulation proceeds in FP32. Operands
// must contain at most 2³²−1 elements each on this device, and destination
// must not alias either input (including through Tensor.View).
func (s *Scope) BatchedMatMul(left, right, destination *Tensor) (err error) {
	return s.batchedMatMul("batched matmul", left, right, destination, false)
}

// BatchedMatMulRightTranspose records
// destination[...,M,N] = left[...,M,K] × right[...,N,K]ᵀ with the rank,
// broadcast, dtype, ownership, and FP32 accumulation rules of BatchedMatMul.
func (s *Scope) BatchedMatMulRightTranspose(left, right, destination *Tensor) (err error) {
	return s.batchedMatMul("batched matmul right transpose", left, right, destination, true)
}

// BatchedMatMulBiasAct records
// destination[...,M,N] = act(left[...,M,K] × right[...,K,N] + bias[N])
// in a single fused dispatch. bias is optional (nil or rank-1 [N] matching destination DType).
func (s *Scope) BatchedMatMulBiasAct(left, right, bias, destination *Tensor, activation MatMulActivation) (err error) {
	return s.batchedMatMulBiasAct("BatchedMatMulBiasAct", left, right, bias, destination, false, activation)
}

// BatchedMatMulRightTransposeBiasAct records
// destination[...,M,N] = act(left[...,M,K] × right[...,N,K]ᵀ + bias[N])
// in a single fused dispatch. bias is optional (nil or rank-1 [N] matching destination DType).
func (s *Scope) BatchedMatMulRightTransposeBiasAct(left, right, bias, destination *Tensor, activation MatMulActivation) (err error) {
	return s.batchedMatMulBiasAct("BatchedMatMulRightTransposeBiasAct", left, right, bias, destination, true, activation)
}

func (s *Scope) batchedMatMulBiasAct(name string, left, right, bias, destination *Tensor, rightTransposed bool, activation MatMulActivation) (err error) {
	if !activation.valid() {
		var state *scopeState
		if state, err = s.beginEncoding(); err != nil {
			return err
		}
		defer state.mutex.Unlock()
		return state.reject(name, fmt.Errorf("%w: invalid matmul activation %d", ErrInvalid, activation))
	}
	if bias == nil && activation == MatMulActivationNone {
		return s.batchedMatMul(name, left, right, destination, rightTransposed)
	}
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	for _, operand := range [3]*Tensor{left, right, destination} {
		if operand == nil || operand.state == nil {
			return state.reject(name, fmt.Errorf("%w: missing operand", ErrInvalid))
		}
		var rank = len(operand.state.shape)
		if rank < 2 || rank > maxTensorRank {
			return state.reject(name, fmt.Errorf("%w: operands must have rank 2..%d, got %d", ErrInvalid, maxTensorRank, rank))
		}
		if operand.state.storage.count > math.MaxUint32 {
			return state.reject(name, fmt.Errorf("%w: tensor element count exceeds uint32", ErrInvalid))
		}
	}
	var (
		leftStorage  = left.state.storage
		rightStorage = right.state.storage
		dstStorage   = destination.state.storage
	)
	if leftStorage.dtype != Float32 && leftStorage.dtype != Float16 {
		return state.reject(name, fmt.Errorf("%w: %s requires float32 or float16 left operand, got %s", ErrInvalid, name, leftStorage.dtype))
	}
	if leftStorage.dtype == Float16 {
		if rightStorage.dtype != Float16 || (dstStorage.dtype != Float16 && dstStorage.dtype != Float32) {
			return state.reject(name, fmt.Errorf("%w: float16 %s requires float16 right and float16 or float32 destination, got right=%s dst=%s", ErrInvalid, name, rightStorage.dtype, dstStorage.dtype))
		}
	} else {
		if rightStorage.dtype != Float32 && rightStorage.dtype != Float16 && rightStorage.dtype != BFloat16 {
			return state.reject(name, fmt.Errorf("%w: %s right operand has unsupported dtype %s", ErrInvalid, name, rightStorage.dtype))
		}
		if dstStorage.dtype != Float32 {
			return state.reject(name, fmt.Errorf("%w: %s requires float32 destination, got %s", ErrInvalid, name, dstStorage.dtype))
		}
	}
	var (
		leftShape  = left.state.shape
		rightShape = right.state.shape
		dstShape   = destination.state.shape
		leftRank   = len(leftShape)
		rightRank  = len(rightShape)
		m          = leftShape[leftRank-2]
		k          = leftShape[leftRank-1]
		rightK     = rightShape[rightRank-2]
		n          = rightShape[rightRank-1]
	)
	if rightTransposed {
		rightK, n = n, rightK
	}
	if k != rightK {
		return state.reject(name, fmt.Errorf("%w: incompatible inner dimensions %d and %d", ErrInvalid, k, rightK))
	}
	var (
		expectedBatch [maxBatchDims]int64
		batchRank     int
		spec          device.BatchedMatMulSpec
	)
	if expectedBatch, batchRank, spec, err = buildBatchedMatMulSpec(leftShape[:leftRank-2], rightShape[:rightRank-2], m, n, k, rightTransposed, rightStorage.dtype); err != nil {
		return state.reject(name, err)
	}
	spec.Float16 = leftStorage.dtype == Float16
	spec.OutFloat32 = leftStorage.dtype == Float16 && dstStorage.dtype == Float32
	spec.Activation = uint32(activation)
	if len(dstShape) != batchRank+2 || !slices.Equal(dstShape[:batchRank], expectedBatch[:batchRank]) ||
		dstShape[batchRank] != m || dstShape[batchRank+1] != n {
		return state.reject(name, fmt.Errorf("%w: incompatible destination shape %v for left %v and right %v", ErrInvalid, dstShape, leftShape, rightShape))
	}
	var biasBuf allocation
	if bias != nil {
		if bias.state == nil || !hasShape(bias, n) || bias.state.storage.dtype != dstStorage.dtype {
			return state.reject(name, fmt.Errorf("%w: bias must have shape [%d] and dtype %s", ErrInvalid, n, dstStorage.dtype))
		}
		spec.HasBias = true
		biasBuf = bias.state.storage.buffer
		if err = state.acquire(destination, left, right, bias); err != nil {
			return state.reject(name, err)
		}
	} else {
		if err = state.acquire(destination, left, right); err != nil {
			return state.reject(name, err)
		}
	}
	if err = state.commands.encodeBatchedMatMulBiasAct(leftStorage.buffer, rightStorage.buffer, biasBuf, dstStorage.buffer, spec); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode %s: %w", name, err)
	}
	return nil
}

func (s *Scope) batchedMatMul(name string, left, right, destination *Tensor, rightTransposed bool) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	for _, operand := range [3]*Tensor{left, right, destination} {
		if operand == nil || operand.state == nil {
			return state.reject(name, fmt.Errorf("%w: missing operand", ErrInvalid))
		}
		var rank = len(operand.state.shape)
		if rank < 2 || rank > maxTensorRank {
			return state.reject(name, fmt.Errorf("%w: operands must have rank 2..%d, got %d", ErrInvalid, maxTensorRank, rank))
		}
		if operand.state.storage.count > math.MaxUint32 {
			return state.reject(name, fmt.Errorf("%w: tensor element count exceeds the Metal matmul index range", ErrInvalid))
		}
	}
	var (
		leftStorage  = left.state.storage
		rightStorage = right.state.storage
		dstStorage   = destination.state.storage
	)
	if leftStorage.dtype != Float32 && leftStorage.dtype != Float16 {
		return state.reject(name, fmt.Errorf("%w: %s requires float32 or float16 left operand, got %s", ErrInvalid, name, leftStorage.dtype))
	}
	if leftStorage.dtype == Float16 {
		if rightStorage.dtype != Float16 || dstStorage.dtype != Float16 {
			return state.reject(name, fmt.Errorf("%w: float16 %s requires float16 right and destination, got right=%s dst=%s", ErrInvalid, name, rightStorage.dtype, dstStorage.dtype))
		}
	} else {
		if rightStorage.dtype != Float32 && rightStorage.dtype != Float16 && rightStorage.dtype != BFloat16 {
			return state.reject(name, fmt.Errorf("%w: %s right operand has unsupported dtype %s", ErrInvalid, name, rightStorage.dtype))
		}
		if dstStorage.dtype != Float32 {
			return state.reject(name, fmt.Errorf("%w: %s requires float32 destination, got %s", ErrInvalid, name, dstStorage.dtype))
		}
	}
	var (
		leftShape  = left.state.shape
		rightShape = right.state.shape
		dstShape   = destination.state.shape
		leftRank   = len(leftShape)
		rightRank  = len(rightShape)
		m          = leftShape[leftRank-2]
		k          = leftShape[leftRank-1]
		rightK     = rightShape[rightRank-2]
		n          = rightShape[rightRank-1]
	)
	if rightTransposed {
		rightK, n = n, rightK
	}
	if k != rightK {
		return state.reject(name, fmt.Errorf("%w: incompatible inner dimensions %d and %d", ErrInvalid, k, rightK))
	}

	var (
		expectedBatch [maxBatchDims]int64
		batchRank     int
		spec          device.BatchedMatMulSpec
	)
	if expectedBatch, batchRank, spec, err = buildBatchedMatMulSpec(leftShape[:leftRank-2], rightShape[:rightRank-2], m, n, k, rightTransposed, rightStorage.dtype); err != nil {
		return state.reject(name, err)
	}
	spec.Float16 = leftStorage.dtype == Float16
	if len(dstShape) != batchRank+2 || !slices.Equal(dstShape[:batchRank], expectedBatch[:batchRank]) ||
		dstShape[batchRank] != m || dstShape[batchRank+1] != n {
		return state.reject(name, fmt.Errorf("%w: incompatible destination shape %v for left %v and right %v (right transposed: %t)",
			ErrInvalid, dstShape, leftShape, rightShape, rightTransposed))
	}
	if err = state.acquire(destination, left, right); err != nil {
		return state.reject(name, err)
	}
	if err = state.commands.encodeBatchedMatMul(leftStorage.buffer, rightStorage.buffer, dstStorage.buffer, spec); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode %s: %w", name, err)
	}
	return nil
}

// ScaledDotProductAttention records fused multi-head scaled dot-product
// attention softmax(queries * keys^T * scale + mask) * values without
// materializing the [B, H, Sq, Sk] attention matrix. queries is [B, H, Sq, D],
// keys is [B, H, Sk, D], values is [B, H, Sk, Dv], and destination is
// [B, H, Sq, Dv] (all matching Float32 or Float16, D <= 256, Dv <= 256).
// mask is optional (nil for unmasked attention); when non-nil, it must have
// the same DType and rank 1..4 shape broadcastable to [B, H, Sq, Sk].
func (s *Scope) ScaledDotProductAttention(queries, keys, values, mask, destination *Tensor, scale float32) (err error) {
	return s.scaledDotProductAttention(queries, keys, values, mask, destination, scale, false)
}

// ScaledDotProductAttentionTransposeOut records fused online-softmax scaled
// dot-product attention writing directly in head-interleaved [B, Sq, H, Dv]
// (or flattened [B, Sq, H*Dv], or [Sq, H*Dv] when B==1) layout from the
// attention epilogue, eliminating a trailing Transpose([0, 2, 1, 3]) dispatch.
func (s *Scope) ScaledDotProductAttentionTransposeOut(queries, keys, values, mask, destination *Tensor, scale float32) (err error) {
	return s.scaledDotProductAttention(queries, keys, values, mask, destination, scale, true)
}

func (s *Scope) scaledDotProductAttention(queries, keys, values, mask, destination *Tensor, scale float32, transposeOut bool) (err error) {
	opName := "ScaledDotProductAttention"
	if transposeOut {
		opName = "ScaledDotProductAttentionTransposeOut"
	}
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	for _, operand := range [3]*Tensor{queries, keys, values} {
		if operand == nil || operand.state == nil || len(operand.state.shape) != 4 {
			return state.reject(opName, fmt.Errorf("%w: queries, keys, and values must be rank-4 tensors", ErrInvalid))
		}
		if operand.state.storage.count > math.MaxUint32 {
			return state.reject(opName, fmt.Errorf("%w: tensor element count exceeds uint32", ErrInvalid))
		}
	}
	if destination == nil || destination.state == nil {
		return state.reject(opName, fmt.Errorf("%w: destination must be non-nil", ErrInvalid))
	}
	if destination.state.storage.count > math.MaxUint32 {
		return state.reject(opName, fmt.Errorf("%w: tensor element count exceeds uint32", ErrInvalid))
	}
	var (
		qStorage   = queries.state.storage
		kStorage   = keys.state.storage
		vStorage   = values.state.storage
		dstStorage = destination.state.storage
		ioDType    = qStorage.dtype
	)
	if (ioDType != Float32 && ioDType != Float16) ||
		kStorage.dtype != ioDType || vStorage.dtype != ioDType || dstStorage.dtype != ioDType {
		return state.reject(opName, fmt.Errorf("%w: requires matching float32 or float16 tensors", ErrInvalid))
	}
	var (
		qShape   = queries.state.shape
		kShape   = keys.state.shape
		vShape   = values.state.shape
		dstShape = destination.state.shape
		batch    = qShape[0]
		heads    = qShape[1]
		seqQ     = qShape[2]
		headDim  = qShape[3]
		seqK     = kShape[2]
		valDim   = vShape[3]
	)
	dstShapeOK := false
	if transposeOut {
		if len(dstShape) == 4 {
			dstShapeOK = dstShape[0] == batch && dstShape[1] == seqQ && dstShape[2] == heads && dstShape[3] == valDim
		} else if len(dstShape) == 3 {
			dstShapeOK = dstShape[0] == batch && dstShape[1] == seqQ && dstShape[2] == heads*valDim
		} else if len(dstShape) == 2 && batch == 1 {
			dstShapeOK = dstShape[0] == seqQ && dstShape[1] == heads*valDim
		}
	} else {
		dstShapeOK = len(dstShape) == 4 &&
			dstShape[0] == batch && dstShape[1] == heads && dstShape[2] == seqQ && dstShape[3] == valDim
	}
	if kShape[0] != batch || kShape[1] != heads || kShape[3] != headDim ||
		vShape[0] != batch || vShape[1] != heads || vShape[2] != seqK ||
		!dstShapeOK {
		return state.reject(opName, fmt.Errorf("%w: incompatible Q/K/V/destination shapes", ErrInvalid))
	}
	if headDim <= 0 || headDim > 256 || valDim <= 0 || valDim > 256 ||
		batch <= 0 || heads <= 0 || seqQ <= 0 || seqK <= 0 ||
		math.IsNaN(float64(scale)) || math.IsInf(float64(scale), 0) {
		return state.reject(opName, fmt.Errorf("%w: invalid dimensions or scale", ErrInvalid))
	}

	var spec = device.SDPASpec{
		Batch:        uint32(batch),
		Heads:        uint32(heads),
		SeqQ:         uint32(seqQ),
		SeqK:         uint32(seqK),
		HeadDim:      uint32(headDim),
		ValueDim:     uint32(valDim),
		Scale:        scale,
		Float16:      ioDType == Float16,
		TransposeOut: transposeOut,
	}

	var maskBuffer allocation
	if mask != nil {
		if mask.state == nil || mask.state.storage.dtype != ioDType {
			return state.reject(opName, fmt.Errorf("%w: mask must match %s dtype", ErrInvalid, ioDType))
		}
		mShape := mask.state.shape
		if len(mShape) == 0 || len(mShape) > 4 {
			return state.reject(opName, fmt.Errorf("%w: mask rank must be 1..4, got %d", ErrInvalid, len(mShape)))
		}
		targetDims := [4]int64{batch, heads, seqQ, seqK}
		padded := [4]int64{1, 1, 1, 1}
		offset := 4 - len(mShape)
		for i, d := range mShape {
			padded[offset+i] = d
		}
		var strides [4]uint32
		stride := uint32(1)
		for d := 3; d >= 0; d-- {
			if padded[d] != 1 && padded[d] != targetDims[d] {
				return state.reject(opName, fmt.Errorf("%w: mask shape %v not broadcastable to %v", ErrInvalid, mShape, targetDims))
			}
			if padded[d] == 1 {
				strides[d] = 0
			} else {
				strides[d] = stride
			}
			stride *= uint32(padded[d])
		}
		spec.HasMask = true
		spec.MaskStrides = strides
		if err = state.acquire(destination, queries, keys, values, mask); err != nil {
			return state.reject(opName, err)
		}
		maskBuffer = mask.state.storage.buffer
	} else {
		if err = state.acquire(destination, queries, keys, values); err != nil {
			return state.reject(opName, err)
		}
	}

	if err = state.commands.encodeSDPA(
		qStorage.buffer,
		kStorage.buffer,
		vStorage.buffer,
		maskBuffer,
		dstStorage.buffer,
		spec,
	); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode %s: %w", opName, err)
	}
	return nil
}

func buildBatchedMatMulSpec(
	leftBatch, rightBatch []int64,
	m, n, k int64,
	rightTransposed bool,
	rightDType DType,
) (outBatch [maxBatchDims]int64, outBatchRank int, spec device.BatchedMatMulSpec, err error) {
	var (
		leftRank  = len(leftBatch)
		rightRank = len(rightBatch)
	)
	outBatchRank = max(leftRank, rightRank)

	var (
		leftRaw  [maxBatchDims]uint64
		rightRaw [maxBatchDims]uint64
		stride   uint64 = 1
	)
	for i := leftRank - 1; i >= 0; i-- {
		var outIdx = outBatchRank - leftRank + i
		if leftBatch[i] == 1 {
			leftRaw[outIdx] = 0
		} else {
			leftRaw[outIdx] = stride
			stride *= uint64(leftBatch[i])
		}
	}
	stride = 1
	for i := rightRank - 1; i >= 0; i-- {
		var outIdx = outBatchRank - rightRank + i
		if rightBatch[i] == 1 {
			rightRaw[outIdx] = 0
		} else {
			rightRaw[outIdx] = stride
			stride *= uint64(rightBatch[i])
		}
	}

	var totalBatches uint64 = 1
	for i := range outBatchRank {
		var (
			lDim int64 = 1
			rDim int64 = 1
		)
		if i >= outBatchRank-leftRank {
			lDim = leftBatch[i-(outBatchRank-leftRank)]
		}
		if i >= outBatchRank-rightRank {
			rDim = rightBatch[i-(outBatchRank-rightRank)]
		}
		if lDim != rDim && lDim != 1 && rDim != 1 {
			return outBatch, 0, spec, fmt.Errorf("%w: incompatible batch shapes %v and %v", ErrInvalid, leftBatch, rightBatch)
		}
		var outDim = max(lDim, rDim)
		outBatch[i] = outDim
		if totalBatches > math.MaxUint32/uint64(outDim) {
			return outBatch, 0, spec, fmt.Errorf("%w: batched matmul batch count exceeds uint32", ErrInvalid)
		}
		totalBatches *= uint64(outDim)
	}

	var (
		dims         [maxBatchDims]uint64
		leftStrides  [maxBatchDims]uint64
		rightStrides [maxBatchDims]uint64
		coalesced    int
	)
	for i := range outBatchRank {
		if outBatch[i] == 1 {
			continue
		}
		var (
			dim = uint64(outBatch[i])
			ls  = leftRaw[i]
			rs  = rightRaw[i]
		)
		if coalesced > 0 && leftStrides[coalesced-1] == ls*dim && rightStrides[coalesced-1] == rs*dim {
			dims[coalesced-1] *= dim
			leftStrides[coalesced-1] = ls
			rightStrides[coalesced-1] = rs
			continue
		}
		dims[coalesced] = dim
		leftStrides[coalesced] = ls
		rightStrides[coalesced] = rs
		coalesced++
	}

	spec.M = uint32(m)
	spec.N = uint32(n)
	spec.K = uint32(k)
	spec.TotalBatches = uint32(totalBatches)
	spec.BatchRank = uint32(coalesced)
	spec.RightTransposed = rightTransposed
	spec.RightDType = layerNormDTypeTag(rightDType)
	var outStride uint64 = 1
	for i := coalesced - 1; i >= 0; i-- {
		spec.OutBatchStrides[i] = uint32(outStride)
		spec.LeftBatchStrides[i] = uint32(leftStrides[i])
		spec.RightBatchStrides[i] = uint32(rightStrides[i])
		outStride *= dims[i]
	}
	return outBatch, outBatchRank, spec, nil
}

// RMSNorm records input / sqrt(mean(input²) + epsilon) times weight for
// each row of the last axis. Input and destination must be Float32 with
// matching shapes; weight is a rank-one Float32, Float16, or BFloat16 vector
// matching that axis. Variance accumulates in FP32. Epsilon must be finite
// and positive. Destination is fully written and must be distinct from both inputs.
func (s *Scope) RMSNorm(input, weight, destination *Tensor, epsilon float32) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if input == nil || input.state == nil || input.state.storage.count > math.MaxUint32 ||
		!hasShape(destination, input.state.shape...) {
		return state.reject("RMSNorm", fmt.Errorf("%w: invalid input or destination shape or index range", ErrInvalid))
	}
	var width = input.state.shape[len(input.state.shape)-1]
	if !hasShape(weight, width) || !(epsilon > 0 && epsilon <= math.MaxFloat32) {
		return state.reject("RMSNorm", fmt.Errorf("%w: expected a matching last-axis weight and finite positive epsilon", ErrInvalid))
	}
	if err = requireFloat32("RMSNorm", input, destination); err != nil {
		return state.reject("RMSNorm", err)
	}
	var operation device.AttentionMathOperation
	switch weight.state.storage.dtype {
	case Float32:
		operation = device.TensorRMSNorm
	case Float16:
		operation = device.TensorRMSNormFloat16
	case BFloat16:
		operation = device.TensorRMSNormBFloat16
	default:
		return state.reject("RMSNorm", fmt.Errorf("%w: RMSNorm weight has unsupported dtype %s", ErrInvalid, weight.state.storage.dtype))
	}
	if err = state.acquire(destination, input, weight); err != nil {
		return state.reject("RMSNorm", err)
	}
	var rootEpsilon = float32(math.Sqrt(float64(epsilon)))
	var params = [6]uint32{uint32(width), math.Float32bits(rootEpsilon)}
	return state.encodeAttentionMath("RMSNorm", operation, input, weight, destination, nil, params, uint32(input.state.storage.count/uint64(width)))
}

// AddRMSNorm records fused residual addition and last-axis RMSNorm in one
// dispatch:
//
//	residualOut = residual + x
//	normOut     = residualOut / sqrt(mean(residualOut²) + epsilon) * weight
//
// residual, x, residualOut, and normOut must share the same shape (rank >= 1,
// at most 2³²−1 elements) and DType (Float32 or Float16). weight must be a
// rank-one Float32, Float16, or BFloat16 vector matching the last axis.
// Sum-of-squares accumulates in FP32. epsilon must be finite and positive.
// normOut must not alias residualOut, residual, x, or weight (including via
// Tensor.View). residualOut may alias residual for an in-place residual update
// when residual is initialized or written earlier in this scope, but must not
// alias normOut, x, or weight.
func (s *Scope) AddRMSNorm(residualOut, normOut, residual, x, weight *Tensor, epsilon float32) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if residualOut == nil || residualOut.state == nil ||
		normOut == nil || normOut.state == nil ||
		residual == nil || residual.state == nil ||
		x == nil || x.state == nil ||
		weight == nil || weight.state == nil {
		return state.reject("AddRMSNorm", fmt.Errorf("%w: missing operand", ErrInvalid))
	}
	var shape = residual.state.shape
	if residual.state.storage.count > math.MaxUint32 ||
		!hasShape(x, shape...) || !hasShape(residualOut, shape...) || !hasShape(normOut, shape...) {
		return state.reject("AddRMSNorm", fmt.Errorf("%w: invalid operand shape or index range", ErrInvalid))
	}
	var width = shape[len(shape)-1]
	if !hasShape(weight, width) || !(epsilon > 0 && epsilon <= math.MaxFloat32) {
		return state.reject("AddRMSNorm", fmt.Errorf("%w: expected a matching last-axis weight and finite positive epsilon", ErrInvalid))
	}
	var ioDType = residual.state.storage.dtype
	if (ioDType != Float32 && ioDType != Float16) ||
		x.state.storage.dtype != ioDType ||
		residualOut.state.storage.dtype != ioDType ||
		normOut.state.storage.dtype != ioDType {
		return state.reject("AddRMSNorm", fmt.Errorf("%w: AddRMSNorm requires matching float32 or float16 activations", ErrInvalid))
	}
	var weightDType = weight.state.storage.dtype
	if weightDType != Float32 && weightDType != Float16 && weightDType != BFloat16 {
		return state.reject("AddRMSNorm", fmt.Errorf("%w: AddRMSNorm weight has unsupported dtype %s", ErrInvalid, weightDType))
	}
	if err = state.acquireAddRMSNorm(residualOut, normOut, residual, x, weight); err != nil {
		return state.reject("AddRMSNorm", err)
	}
	var rows = uint32(residual.state.storage.count / uint64(width))
	if err = state.commands.encodeAddRMSNorm(
		residualOut.state.storage.buffer,
		normOut.state.storage.buffer,
		residual.state.storage.buffer,
		x.state.storage.buffer,
		weight.state.storage.buffer,
		rows,
		uint32(width),
		epsilon,
		ioDType,
		weightDType,
	); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode AddRMSNorm: %w", err)
	}
	return nil
}

// AddLayerNorm records fused residual addition and last-axis LayerNormalization
// in a single dispatch:
//
//	sum     = residual + x
//	normOut = (sum - mean(sum)) / sqrt(var(sum) + epsilon) * weight + bias
//
// If residualOut is non-nil, sum is written to residualOut (which may alias
// residual for an in-place residual update, matching AddRMSNorm). If
// residualOut is nil, the intermediate sum is not materialized to global memory
// (ideal for single-consumer post-norm layers). Bias is optional (may be nil).
// Weight and optional bias may independently use Float32, Float16, or BFloat16.
func (s *Scope) AddLayerNorm(residualOut, normOut, residual, x, weight, bias *Tensor, epsilon float32) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if normOut == nil || normOut.state == nil ||
		residual == nil || residual.state == nil ||
		x == nil || x.state == nil ||
		weight == nil || weight.state == nil {
		return state.reject("AddLayerNorm", fmt.Errorf("%w: missing operand", ErrInvalid))
	}
	if residualOut != nil && residualOut.state == nil {
		return state.reject("AddLayerNorm", fmt.Errorf("%w: invalid residualOut operand", ErrInvalid))
	}
	var shape = residual.state.shape
	if residual.state.storage.count > math.MaxUint32 ||
		!hasShape(x, shape...) || !hasShape(normOut, shape...) ||
		(residualOut != nil && !hasShape(residualOut, shape...)) {
		return state.reject("AddLayerNorm", fmt.Errorf("%w: invalid operand shape or index range", ErrInvalid))
	}
	var width = shape[len(shape)-1]
	if !hasShape(weight, width) || !(epsilon > 0 && epsilon <= math.MaxFloat32) {
		return state.reject("AddLayerNorm", fmt.Errorf("%w: expected a matching last-axis weight and finite positive epsilon", ErrInvalid))
	}
	if bias != nil && !hasShape(bias, width) {
		return state.reject("AddLayerNorm", fmt.Errorf("%w: expected a matching last-axis bias", ErrInvalid))
	}
	var ioDType = residual.state.storage.dtype
	if (ioDType != Float32 && ioDType != Float16) ||
		x.state.storage.dtype != ioDType ||
		normOut.state.storage.dtype != ioDType ||
		(residualOut != nil && residualOut.state.storage.dtype != ioDType) {
		return state.reject("AddLayerNorm", fmt.Errorf("%w: AddLayerNorm requires matching float32 or float16 activations", ErrInvalid))
	}
	var weightDType = weight.state.storage.dtype
	if weightDType != Float32 && weightDType != Float16 && weightDType != BFloat16 {
		return state.reject("AddLayerNorm", fmt.Errorf("%w: AddLayerNorm weight has unsupported dtype %s", ErrInvalid, weightDType))
	}
	var (
		biasDType  DType
		biasBuffer allocation
	)
	if bias != nil {
		biasDType = bias.state.storage.dtype
		if biasDType != Float32 && biasDType != Float16 && biasDType != BFloat16 {
			return state.reject("AddLayerNorm", fmt.Errorf("%w: AddLayerNorm bias has unsupported dtype %s", ErrInvalid, biasDType))
		}
		biasBuffer = bias.state.storage.buffer
	}
	if err = state.acquireAddLayerNorm(residualOut, normOut, residual, x, weight, bias); err != nil {
		return state.reject("AddLayerNorm", err)
	}
	var resOutBuffer allocation
	if residualOut != nil {
		resOutBuffer = residualOut.state.storage.buffer
	}
	var rows = uint32(residual.state.storage.count / uint64(width))
	if err = state.commands.encodeAddLayerNorm(
		resOutBuffer,
		normOut.state.storage.buffer,
		residual.state.storage.buffer,
		x.state.storage.buffer,
		weight.state.storage.buffer,
		biasBuffer,
		rows,
		uint32(width),
		epsilon,
		ioDType,
		weightDType,
		biasDType,
	); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode AddLayerNorm: %w", err)
	}
	return nil
}

// ChannelScaleResidualAdd records destination = residual + x * scale[D] in one
// dispatch for DINOv2 LayerScale blocks. destination may alias residual or x.
func (s *Scope) ChannelScaleResidualAdd(residual, x, scale, destination *Tensor) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if residual == nil || residual.state == nil || x == nil || x.state == nil ||
		scale == nil || scale.state == nil || destination == nil || destination.state == nil {
		return state.reject("ChannelScaleResidualAdd", fmt.Errorf("%w: missing operand", ErrInvalid))
	}
	shape := residual.state.shape
	if len(shape) == 0 || residual.state.storage.count > math.MaxUint32 ||
		!hasShape(x, shape...) || !hasShape(destination, shape...) {
		return state.reject("ChannelScaleResidualAdd", fmt.Errorf("%w: invalid operand shape or index range", ErrInvalid))
	}
	width := shape[len(shape)-1]
	if !hasShape(scale, width) {
		return state.reject("ChannelScaleResidualAdd", fmt.Errorf("%w: scale must have shape [%d]", ErrInvalid, width))
	}
	ioDType := residual.state.storage.dtype
	if (ioDType != Float32 && ioDType != Float16) || x.state.storage.dtype != ioDType || destination.state.storage.dtype != ioDType {
		return state.reject("ChannelScaleResidualAdd", fmt.Errorf("%w: requires matching float32 or float16 activations", ErrInvalid))
	}
	scaleDType := scale.state.storage.dtype
	if scaleDType != Float32 && scaleDType != Float16 && scaleDType != BFloat16 {
		return state.reject("ChannelScaleResidualAdd", fmt.Errorf("%w: unsupported scale dtype %s", ErrInvalid, scaleDType))
	}
	if err = state.acquireInPlaceSources(destination, []*Tensor{residual, x}, scale); err != nil {
		return state.reject("ChannelScaleResidualAdd", err)
	}
	rows := uint32(residual.state.storage.count / uint64(width))
	if err = state.commands.encodeChannelScaleResidualAdd(
		residual.state.storage.buffer,
		x.state.storage.buffer,
		scale.state.storage.buffer,
		destination.state.storage.buffer,
		rows, uint32(width), ioDType, scaleDType,
	); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode ChannelScaleResidualAdd: %w", err)
	}
	return nil
}

// ChannelScaleAddLayerNorm records fused DINOv2 LayerScale residual addition
// and last-axis LayerNormalization in a single dispatch:
//
//	res     = residual + x * scale[D]
//	normOut = LayerNorm(res, weight, bias, epsilon)
//
// residualOut may be nil (skips storing res) or alias residual. bias may be nil.
func (s *Scope) ChannelScaleAddLayerNorm(residualOut, normOut, residual, x, scale, weight, bias *Tensor, epsilon float32) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if normOut == nil || normOut.state == nil || residual == nil || residual.state == nil ||
		x == nil || x.state == nil || scale == nil || scale.state == nil ||
		weight == nil || weight.state == nil {
		return state.reject("ChannelScaleAddLayerNorm", fmt.Errorf("%w: missing operand", ErrInvalid))
	}
	if residualOut != nil && residualOut.state == nil {
		return state.reject("ChannelScaleAddLayerNorm", fmt.Errorf("%w: invalid residualOut operand", ErrInvalid))
	}
	shape := residual.state.shape
	if len(shape) == 0 || residual.state.storage.count > math.MaxUint32 ||
		!hasShape(x, shape...) || !hasShape(normOut, shape...) ||
		(residualOut != nil && !hasShape(residualOut, shape...)) {
		return state.reject("ChannelScaleAddLayerNorm", fmt.Errorf("%w: invalid operand shape or index range", ErrInvalid))
	}
	width := shape[len(shape)-1]
	if !hasShape(scale, width) || !hasShape(weight, width) || !(epsilon > 0 && epsilon <= math.MaxFloat32) {
		return state.reject("ChannelScaleAddLayerNorm", fmt.Errorf("%w: expected matching last-axis scale/weight and finite positive epsilon", ErrInvalid))
	}
	if bias != nil && !hasShape(bias, width) {
		return state.reject("ChannelScaleAddLayerNorm", fmt.Errorf("%w: expected matching last-axis bias", ErrInvalid))
	}
	ioDType := residual.state.storage.dtype
	if (ioDType != Float32 && ioDType != Float16) ||
		x.state.storage.dtype != ioDType ||
		normOut.state.storage.dtype != ioDType ||
		(residualOut != nil && residualOut.state.storage.dtype != ioDType) {
		return state.reject("ChannelScaleAddLayerNorm", fmt.Errorf("%w: requires matching float32 or float16 activations", ErrInvalid))
	}
	scaleDType := scale.state.storage.dtype
	if scaleDType != Float32 && scaleDType != Float16 && scaleDType != BFloat16 {
		return state.reject("ChannelScaleAddLayerNorm", fmt.Errorf("%w: unsupported scale dtype %s", ErrInvalid, scaleDType))
	}
	weightDType := weight.state.storage.dtype
	if weightDType != Float32 && weightDType != Float16 && weightDType != BFloat16 {
		return state.reject("ChannelScaleAddLayerNorm", fmt.Errorf("%w: unsupported weight dtype %s", ErrInvalid, weightDType))
	}
	var (
		biasDType  DType
		biasBuffer allocation
	)
	if bias != nil {
		biasDType = bias.state.storage.dtype
		if biasDType != Float32 && biasDType != Float16 && biasDType != BFloat16 {
			return state.reject("ChannelScaleAddLayerNorm", fmt.Errorf("%w: unsupported bias dtype %s", ErrInvalid, biasDType))
		}
		biasBuffer = bias.state.storage.buffer
	}
	if err = state.acquireChannelScaleAddLayerNorm(residualOut, normOut, residual, x, scale, weight, bias); err != nil {
		return state.reject("ChannelScaleAddLayerNorm", err)
	}
	var resOutBuffer allocation
	if residualOut != nil {
		resOutBuffer = residualOut.state.storage.buffer
	}
	rows := uint32(residual.state.storage.count / uint64(width))
	if err = state.commands.encodeChannelScaleAddLayerNorm(
		resOutBuffer,
		normOut.state.storage.buffer,
		residual.state.storage.buffer,
		x.state.storage.buffer,
		scale.state.storage.buffer,
		weight.state.storage.buffer,
		biasBuffer,
		rows, uint32(width), epsilon,
		ioDType, scaleDType, weightDType, biasDType,
	); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode ChannelScaleAddLayerNorm: %w", err)
	}
	return nil
}

// SplitQKVTranspose4D unpacks packed QKV [B, S, 3*H*D] (or [S, 3*H*D] with B=1)
// with optional 1D bias [3*H*D] into Q, K, V [B, H, S, D] in one dispatch.
func (s *Scope) SplitQKVTranspose4D(qkv, bias, qDst, kDst, vDst *Tensor, numHeads int) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if qkv == nil || qkv.state == nil || qDst == nil || qDst.state == nil ||
		kDst == nil || kDst.state == nil || vDst == nil || vDst.state == nil {
		return state.reject("SplitQKVTranspose4D", fmt.Errorf("%w: missing operand", ErrInvalid))
	}
	if numHeads <= 0 {
		return state.reject("SplitQKVTranspose4D", fmt.Errorf("%w: numHeads must be positive", ErrInvalid))
	}
	var (
		qkvShape = qkv.state.shape
		batch    int64
		seqLen   int64
		lastDim  int64
	)
	switch len(qkvShape) {
	case 2:
		batch, seqLen, lastDim = 1, qkvShape[0], qkvShape[1]
	case 3:
		batch, seqLen, lastDim = qkvShape[0], qkvShape[1], qkvShape[2]
	default:
		return state.reject("SplitQKVTranspose4D", fmt.Errorf("%w: qkv must be rank 2 or 3, got %d", ErrInvalid, len(qkvShape)))
	}
	heads := int64(numHeads)
	if lastDim%(3*heads) != 0 || lastDim == 0 {
		return state.reject("SplitQKVTranspose4D", fmt.Errorf("%w: qkv last dim %d not divisible by 3*numHeads (%d)", ErrInvalid, lastDim, 3*heads))
	}
	headDim := lastDim / (3 * heads)
	if !hasShape(qDst, batch, heads, seqLen, headDim) ||
		!hasShape(kDst, batch, heads, seqLen, headDim) ||
		!hasShape(vDst, batch, heads, seqLen, headDim) {
		return state.reject("SplitQKVTranspose4D", fmt.Errorf("%w: Q/K/V destinations must have shape [%d %d %d %d]", ErrInvalid, batch, heads, seqLen, headDim))
	}
	if qkv.state.storage.count > math.MaxUint32 {
		return state.reject("SplitQKVTranspose4D", fmt.Errorf("%w: element count exceeds uint32", ErrInvalid))
	}
	ioDType := qkv.state.storage.dtype
	if (ioDType != Float32 && ioDType != Float16) ||
		qDst.state.storage.dtype != ioDType || kDst.state.storage.dtype != ioDType || vDst.state.storage.dtype != ioDType {
		return state.reject("SplitQKVTranspose4D", fmt.Errorf("%w: requires matching float32 or float16 tensors", ErrInvalid))
	}
	var (
		biasDType  DType
		biasBuffer allocation
	)
	if bias != nil {
		if bias.state == nil || !hasShape(bias, lastDim) {
			return state.reject("SplitQKVTranspose4D", fmt.Errorf("%w: bias must have shape [%d]", ErrInvalid, lastDim))
		}
		biasDType = bias.state.storage.dtype
		if (ioDType == Float32 && biasDType != Float32) || (ioDType == Float16 && biasDType != Float16 && biasDType != Float32) {
			return state.reject("SplitQKVTranspose4D", fmt.Errorf("%w: unsupported bias dtype %s for %s qkv", ErrInvalid, biasDType, ioDType))
		}
		biasBuffer = bias.state.storage.buffer
		if err = state.acquireDestinations([]*Tensor{qDst, kDst, vDst}, qkv, bias); err != nil {
			return state.reject("SplitQKVTranspose4D", err)
		}
	} else {
		if err = state.acquireDestinations([]*Tensor{qDst, kDst, vDst}, qkv); err != nil {
			return state.reject("SplitQKVTranspose4D", err)
		}
	}
	if err = state.commands.encodeSplitQKVTranspose4D(
		qkv.state.storage.buffer, biasBuffer,
		qDst.state.storage.buffer, kDst.state.storage.buffer, vDst.state.storage.buffer,
		uint32(batch), uint32(seqLen), uint32(heads), uint32(headDim), ioDType, biasDType,
	); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode SplitQKVTranspose4D: %w", err)
	}
	return nil
}

// GridSample2DWeightedReduce records fused deformable cross-attention:
// bilinear/nearest GridSample2D(input[N,C,H,W], grid[N,Q,P,2]*gridScale+gridBias)
// multiplied by weights[N,1,Q,P] (or [N,Q,P]) and summed over P sampling points
// into destination [N,C,Q] (when !transposeOut) or [Q,N*C] / [1,Q,N*C] (when transposeOut).
func (s *Scope) GridSample2DWeightedReduce(
	input, grid, weights, destination *Tensor,
	mode GridSampleMode,
	paddingMode GridSamplePaddingMode,
	alignCorners bool,
	gridScale, gridBias float32,
	transposeOut bool,
) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if input == nil || input.state == nil || grid == nil || grid.state == nil ||
		weights == nil || weights.state == nil || destination == nil || destination.state == nil {
		return state.reject("GridSample2DWeightedReduce", fmt.Errorf("%w: missing operand", ErrInvalid))
	}
	if mode > GridSampleNearest || paddingMode > GridSamplePadReflection ||
		math.IsNaN(float64(gridScale)) || math.IsInf(float64(gridScale), 0) ||
		math.IsNaN(float64(gridBias)) || math.IsInf(float64(gridBias), 0) {
		return state.reject("GridSample2DWeightedReduce", fmt.Errorf("%w: invalid mode, paddingMode, or grid affine", ErrInvalid))
	}
	inShape := input.state.shape
	gShape := grid.state.shape
	wShape := weights.state.shape
	dstShape := destination.state.shape
	if len(inShape) != 4 || len(gShape) != 4 || gShape[3] != 2 {
		return state.reject("GridSample2DWeightedReduce", fmt.Errorf("%w: expected input [N,C,H,W] and grid [N,Q,P,2]", ErrInvalid))
	}
	n, c, inH, inW := inShape[0], inShape[1], inShape[2], inShape[3]
	q, p := gShape[1], gShape[2]
	if gShape[0] != n {
		return state.reject("GridSample2DWeightedReduce", fmt.Errorf("%w: grid batch %d != input batch %d", ErrInvalid, gShape[0], n))
	}
	wOK := (len(wShape) == 4 && wShape[0] == n && wShape[1] == 1 && wShape[2] == q && wShape[3] == p) ||
		(len(wShape) == 3 && wShape[0] == n && wShape[1] == q && wShape[2] == p)
	if !wOK {
		return state.reject("GridSample2DWeightedReduce", fmt.Errorf("%w: weights shape %v incompatible with [%d,(1,)%d,%d]", ErrInvalid, wShape, n, q, p))
	}
	dstOK := false
	if transposeOut {
		dstOK = (len(dstShape) == 2 && dstShape[0] == q && dstShape[1] == n*c) ||
			(len(dstShape) == 3 && dstShape[0] == 1 && dstShape[1] == q && dstShape[2] == n*c) ||
			(len(dstShape) == 3 && dstShape[0] == q && dstShape[1] == n && dstShape[2] == c)
	} else {
		dstOK = len(dstShape) == 3 && dstShape[0] == n && dstShape[1] == c && dstShape[2] == q
	}
	if !dstOK {
		return state.reject("GridSample2DWeightedReduce", fmt.Errorf("%w: incompatible destination shape %v", ErrInvalid, dstShape))
	}
	ioDType := input.state.storage.dtype
	if (ioDType != Float32 && ioDType != Float16) ||
		grid.state.storage.dtype != ioDType || weights.state.storage.dtype != ioDType || destination.state.storage.dtype != ioDType {
		return state.reject("GridSample2DWeightedReduce", fmt.Errorf("%w: requires matching float32 or float16 tensors", ErrInvalid))
	}
	if input.state.storage.count > math.MaxUint32 || grid.state.storage.count > math.MaxUint32 ||
		weights.state.storage.count > math.MaxUint32 || destination.state.storage.count > math.MaxUint32 {
		return state.reject("GridSample2DWeightedReduce", fmt.Errorf("%w: tensor element count exceeds uint32", ErrInvalid))
	}
	if err = state.acquire(destination, input, grid, weights); err != nil {
		return state.reject("GridSample2DWeightedReduce", err)
	}
	spec := device.GridSample2DWeightedReduceSpec{
		Batch:        uint32(n),
		Channels:     uint32(c),
		InH:          uint32(inH),
		InW:          uint32(inW),
		Queries:      uint32(q),
		Points:       uint32(p),
		Mode:         uint32(mode),
		PaddingMode:  uint32(paddingMode),
		AlignCorners: alignCorners,
		GridScale:    gridScale,
		GridBias:     gridBias,
		TransposeOut: transposeOut,
		Float16:      ioDType == Float16,
	}
	if err = state.commands.encodeGridSample2DWeightedReduce(
		input.state.storage.buffer, grid.state.storage.buffer, weights.state.storage.buffer, destination.state.storage.buffer, spec,
	); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode GridSample2DWeightedReduce: %w", err)
	}
	return nil
}

// InverseSigmoidAddSigmoid records fused DETR iterative box refinement:
// destination[i] = sigmoid(log(clamp(ref[i], eps, 1-eps) / (1 - clamp(ref[i], eps, 1-eps))) + delta[i]).
// destination may alias ref or delta.
func (s *Scope) InverseSigmoidAddSigmoid(ref, delta, destination *Tensor, eps float32) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if ref == nil || ref.state == nil || delta == nil || delta.state == nil || destination == nil || destination.state == nil {
		return state.reject("InverseSigmoidAddSigmoid", fmt.Errorf("%w: missing operand", ErrInvalid))
	}
	if !(eps > 0 && eps < 0.5) || math.IsNaN(float64(eps)) || math.IsInf(float64(eps), 0) {
		return state.reject("InverseSigmoidAddSigmoid", fmt.Errorf("%w: eps must be in (0, 0.5), got %g", ErrInvalid, eps))
	}
	shape := ref.state.shape
	if ref.state.storage.count > math.MaxUint32 || !hasShape(delta, shape...) || !hasShape(destination, shape...) {
		return state.reject("InverseSigmoidAddSigmoid", fmt.Errorf("%w: invalid operand shape or index range", ErrInvalid))
	}
	ioDType := ref.state.storage.dtype
	if (ioDType != Float32 && ioDType != Float16) || delta.state.storage.dtype != ioDType || destination.state.storage.dtype != ioDType {
		return state.reject("InverseSigmoidAddSigmoid", fmt.Errorf("%w: requires matching float32 or float16 tensors", ErrInvalid))
	}
	if err = state.acquireInPlaceSources(destination, []*Tensor{ref, delta}); err != nil {
		return state.reject("InverseSigmoidAddSigmoid", err)
	}
	if err = state.commands.encodeInverseSigmoidAddSigmoid(
		ref.state.storage.buffer, delta.state.storage.buffer, destination.state.storage.buffer,
		uint32(ref.state.storage.count), eps, ioDType,
	); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode InverseSigmoidAddSigmoid: %w", err)
	}
	return nil
}

// ArgMax records an index-of-maximum reduction along the last axis of input
// into an Int32 destination tensor. Input must be a Float32 or Float16 tensor
// of rank >= 1 with at most 2³²−1 elements and a last dimension of at most
// math.MaxInt32. Destination must be an Int32 tensor on the same device, must
// not alias input (including through Tensor.View), and must have either the
// keepdims shape (input shape with the last dimension equal to 1) or, for
// rank > 1, the squeezed shape (input shape with the last axis removed).
// Ties are broken deterministically in favor of the lowest index along the
// last axis. NaN elements are ignored when non-NaN elements are present; a row
// of all NaN values yields index 0.
func (s *Scope) ArgMax(input, destination *Tensor) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if input == nil || input.state == nil || destination == nil || destination.state == nil {
		return state.reject("ArgMax", fmt.Errorf("%w: missing input or destination", ErrInvalid))
	}
	var (
		srcStorage = input.state.storage
		dstStorage = destination.state.storage
		srcShape   = input.state.shape
		dstShape   = destination.state.shape
		lastAxis   = len(srcShape) - 1
	)
	if srcStorage.dtype != Float32 && srcStorage.dtype != Float16 {
		return state.reject("ArgMax", fmt.Errorf("%w: ArgMax requires float32 or float16 input, got %s", ErrInvalid, srcStorage.dtype))
	}
	if dstStorage.dtype != Int32 {
		return state.reject("ArgMax", fmt.Errorf("%w: ArgMax requires int32 destination, got %s", ErrInvalid, dstStorage.dtype))
	}
	if srcStorage.count > math.MaxUint32 || dstStorage.count > math.MaxUint32 {
		return state.reject("ArgMax", fmt.Errorf("%w: tensor element count exceeds the Metal ArgMax index range", ErrInvalid))
	}
	var cols = srcShape[lastAxis]
	if cols <= 0 || cols > math.MaxInt32 {
		return state.reject("ArgMax", fmt.Errorf("%w: ArgMax last axis length %d exceeds int32 range", ErrInvalid, cols))
	}
	if !matchesReducedShape(srcShape, dstShape, lastAxis) {
		return state.reject("ArgMax", fmt.Errorf("%w: destination shape %v must match reduced input shape %v along last axis", ErrInvalid, dstShape, srcShape))
	}
	var rows = srcStorage.count / uint64(cols)
	if rows == 0 || rows > math.MaxUint32 || dstStorage.count != rows {
		return state.reject("ArgMax", fmt.Errorf("%w: invalid ArgMax row count %d", ErrInvalid, rows))
	}
	if err = state.acquire(destination, input); err != nil {
		return state.reject("ArgMax", err)
	}
	if err = state.commands.encodeArgMax(srcStorage.buffer, dstStorage.buffer, uint32(rows), uint32(cols), srcStorage.dtype); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode ArgMax: %w", err)
	}
	return nil
}

// LayerNorm records ONNX opset-17 LayerNormalization along the last axis of
// input: (x - mean(x)) / sqrt(var(x) + epsilon) * weight + bias. Input and
// destination must be Float32 with matching shapes (rank >= 1) and at most
// 2³²−1 elements. Weight is required and must be a rank-one Float32, Float16,
// or BFloat16 vector matching the last axis. Bias is optional; when non-nil,
// it must be a rank-one Float32, Float16, or BFloat16 vector matching the last
// axis (independently of weight dtype). Mean and variance accumulate in FP32
// using a numerically stable two-pass reduction. Epsilon must be finite and
// positive. Destination is fully written and must not alias input, weight, or
// bias (including via Tensor.View).
func (s *Scope) LayerNorm(input, weight, bias, destination *Tensor, epsilon float32) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if input == nil || input.state == nil || input.state.storage.count > math.MaxUint32 ||
		!hasShape(destination, input.state.shape...) {
		return state.reject("LayerNorm", fmt.Errorf("%w: invalid input or destination shape or index range", ErrInvalid))
	}
	var width = input.state.shape[len(input.state.shape)-1]
	if !hasShape(weight, width) || !(epsilon > 0 && epsilon <= math.MaxFloat32) {
		return state.reject("LayerNorm", fmt.Errorf("%w: expected a matching last-axis weight and finite positive epsilon", ErrInvalid))
	}
	if bias != nil && !hasShape(bias, width) {
		return state.reject("LayerNorm", fmt.Errorf("%w: expected a matching last-axis bias", ErrInvalid))
	}
	var ioDType = input.state.storage.dtype
	if (ioDType != Float32 && ioDType != Float16) || destination.state.storage.dtype != ioDType {
		return state.reject("LayerNorm", fmt.Errorf("%w: LayerNorm requires matching float32 or float16 input and destination", ErrInvalid))
	}
	var weightDType = weight.state.storage.dtype
	if weightDType != Float32 && weightDType != Float16 && weightDType != BFloat16 {
		return state.reject("LayerNorm", fmt.Errorf("%w: LayerNorm weight has unsupported dtype %s", ErrInvalid, weightDType))
	}
	var (
		biasDType  DType
		biasBuffer allocation
	)
	if bias != nil {
		biasDType = bias.state.storage.dtype
		if biasDType != Float32 && biasDType != Float16 && biasDType != BFloat16 {
			return state.reject("LayerNorm", fmt.Errorf("%w: LayerNorm bias has unsupported dtype %s", ErrInvalid, biasDType))
		}
		if err = state.acquire(destination, input, weight, bias); err != nil {
			return state.reject("LayerNorm", err)
		}
		biasBuffer = bias.state.storage.buffer
	} else {
		if err = state.acquire(destination, input, weight); err != nil {
			return state.reject("LayerNorm", err)
		}
	}
	var rows = uint32(input.state.storage.count / uint64(width))
	if err = state.commands.encodeLayerNorm(
		input.state.storage.buffer,
		weight.state.storage.buffer,
		biasBuffer,
		destination.state.storage.buffer,
		rows,
		uint32(width),
		epsilon,
		ioDType,
		weightDType,
		biasDType,
	); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode LayerNorm: %w", err)
	}
	return nil
}

// LayerNormChannelFirst records channel-first LayerNorm over [N, C, ...],
// normalizing across the channel axis C at each (batch, spatial) position in
// FP32. Input and destination must share the same shape (rank >= 2) and DType
// (Float32 or Float16). Weight is required ([C], Float32/Float16/BFloat16);
// bias is optional ([C], Float32/Float16/BFloat16).
func (s *Scope) LayerNormChannelFirst(input, weight, bias, destination *Tensor, epsilon float32) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if input == nil || input.state == nil || len(input.state.shape) < 2 || input.state.storage.count > math.MaxUint32 ||
		!hasShape(destination, input.state.shape...) {
		return state.reject("LayerNormChannelFirst", fmt.Errorf("%w: invalid input or destination shape or index range", ErrInvalid))
	}
	var (
		batch    = input.state.shape[0]
		channels = input.state.shape[1]
		spatial  = int64(1)
	)
	for _, dim := range input.state.shape[2:] {
		spatial *= dim
	}
	if !hasShape(weight, channels) || !(epsilon > 0 && epsilon <= math.MaxFloat32) {
		return state.reject("LayerNormChannelFirst", fmt.Errorf("%w: expected a matching channel-axis weight and finite positive epsilon", ErrInvalid))
	}
	if bias != nil && !hasShape(bias, channels) {
		return state.reject("LayerNormChannelFirst", fmt.Errorf("%w: expected a matching channel-axis bias", ErrInvalid))
	}
	var ioDType = input.state.storage.dtype
	if (ioDType != Float32 && ioDType != Float16) || destination.state.storage.dtype != ioDType {
		return state.reject("LayerNormChannelFirst", fmt.Errorf("%w: LayerNormChannelFirst requires matching float32 or float16 input and destination", ErrInvalid))
	}
	var weightDType = weight.state.storage.dtype
	if weightDType != Float32 && weightDType != Float16 && weightDType != BFloat16 {
		return state.reject("LayerNormChannelFirst", fmt.Errorf("%w: LayerNormChannelFirst weight has unsupported dtype %s", ErrInvalid, weightDType))
	}
	var (
		biasDType  DType
		biasBuffer allocation
	)
	if bias != nil {
		biasDType = bias.state.storage.dtype
		if biasDType != Float32 && biasDType != Float16 && biasDType != BFloat16 {
			return state.reject("LayerNormChannelFirst", fmt.Errorf("%w: LayerNormChannelFirst bias has unsupported dtype %s", ErrInvalid, biasDType))
		}
		if err = state.acquire(destination, input, weight, bias); err != nil {
			return state.reject("LayerNormChannelFirst", err)
		}
		biasBuffer = bias.state.storage.buffer
	} else {
		if err = state.acquire(destination, input, weight); err != nil {
			return state.reject("LayerNormChannelFirst", err)
		}
	}
	if err = state.commands.encodeLayerNormChannelFirst(
		input.state.storage.buffer,
		weight.state.storage.buffer,
		biasBuffer,
		destination.state.storage.buffer,
		uint32(batch),
		uint32(channels),
		uint32(spatial),
		epsilon,
		ioDType,
		weightDType,
		biasDType,
	); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode LayerNormChannelFirst: %w", err)
	}
	return nil
}

// BatchNorm records stored-statistics inference batch normalization over
// [N, C, ...]: scale[c] * (x - mean[c]) / sqrt(variance[c] + epsilon) + bias[c],
// matching tensor.BatchNormalizationInto and ONNX opset-15 BatchNormalization.
// Input and destination must share the same DType (Float32 or Float16) with
// matching rank >= 2 shapes and at most 2³²−1 elements. Scale, bias, mean, and
// variance must be rank-one [C] Float32 tensors. Normalization is evaluated in
// FP32 and converted to Float16 on store when input/destination are Float16.
// Epsilon must be finite and nonnegative (0 is permitted). Destination is fully
// written and must not alias any input (including via Tensor.View).
func (s *Scope) BatchNorm(input, scale, bias, mean, variance, destination *Tensor, epsilon float32) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if input == nil || input.state == nil || len(input.state.shape) < 2 ||
		input.state.storage.count > math.MaxUint32 ||
		!hasShape(destination, input.state.shape...) {
		return state.reject("BatchNorm", fmt.Errorf("%w: input and destination must have matching rank >= 2 shape within Metal index range", ErrInvalid))
	}
	var (
		batch    = uint32(input.state.shape[0])
		channels = input.state.shape[1]
		ioDType  = input.state.storage.dtype
	)
	if !(epsilon >= 0 && epsilon <= math.MaxFloat32) {
		return state.reject("BatchNorm", fmt.Errorf("%w: epsilon must be finite and nonnegative, got %g", ErrInvalid, epsilon))
	}
	if !hasShape(scale, channels) || !hasShape(bias, channels) || !hasShape(mean, channels) || !hasShape(variance, channels) {
		return state.reject("BatchNorm", fmt.Errorf("%w: scale, bias, mean and variance must have shape [%d]", ErrInvalid, channels))
	}
	if ioDType != Float32 && ioDType != Float16 {
		return state.reject("BatchNorm", fmt.Errorf("%w: BatchNorm input requires float32 or float16, got %s", ErrInvalid, ioDType))
	}
	if destination.state.storage.dtype != ioDType {
		return state.reject("BatchNorm", fmt.Errorf("%w: BatchNorm destination dtype %s must match input dtype %s", ErrInvalid, destination.state.storage.dtype, ioDType))
	}
	if err = requireFloat32("BatchNorm", scale, bias, mean, variance); err != nil {
		return state.reject("BatchNorm", err)
	}
	if err = state.acquire(destination, input, scale, bias, mean, variance); err != nil {
		return state.reject("BatchNorm", err)
	}
	var spatial = uint32(input.state.storage.count / (uint64(batch) * uint64(channels)))
	if err = state.commands.encodeBatchNorm(
		input.state.storage.buffer,
		scale.state.storage.buffer,
		bias.state.storage.buffer,
		mean.state.storage.buffer,
		variance.state.storage.buffer,
		destination.state.storage.buffer,
		batch,
		uint32(channels),
		spatial,
		epsilon,
		ioDType,
	); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode BatchNorm: %w", err)
	}
	return nil
}

// MaxPool2D records NCHW 2D spatial max pooling from Float32 or Float16 input
// into a disjoint matching-dtype destination matching
// Pool2DShape(input.Shape(), config). Out-of-bounds padded positions are
// excluded; windows with no valid in-bounds samples yield -Inf, and NaN values
// propagate within their windows. config.CountIncludePad is ignored, matching
// tensor.MaxPool2DInto and ONNX MaxPool.
func (s *Scope) MaxPool2D(input, destination *Tensor, config Pool2DConfig) (err error) {
	return s.pool2D("MaxPool2D", input, destination, config, false)
}

// AvgPool2D records NCHW 2D spatial average pooling from Float32 or Float16
// input into a disjoint matching-dtype destination matching
// Pool2DShape(input.Shape(), config). Sums accumulate in FP32 and convert to
// Float16 on store when operands are Float16. When config.CountIncludePad is
// false, each output divides by the count of valid in-bounds samples (yielding
// NaN if zero); when true, each output divides by Kernel[0]*Kernel[1]
// (including padded positions), matching tensor.AveragePool2DInto and ONNX
// AveragePool.
func (s *Scope) AvgPool2D(input, destination *Tensor, config Pool2DConfig) (err error) {
	return s.pool2D("AvgPool2D", input, destination, config, true)
}

func (s *Scope) pool2D(name string, input, destination *Tensor, config Pool2DConfig, average bool) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if input == nil || input.state == nil || destination == nil || destination.state == nil {
		return state.reject(name, fmt.Errorf("%w: missing input or destination", ErrInvalid))
	}
	var (
		srcStorage = input.state.storage
		dstStorage = destination.state.storage
	)
	if srcStorage.dtype != Float32 && srcStorage.dtype != Float16 {
		return state.reject(name, fmt.Errorf("%w: %s requires float32 or float16 tensors, got %s", ErrInvalid, name, srcStorage.dtype))
	}
	if dstStorage.dtype != srcStorage.dtype {
		return state.reject(name, fmt.Errorf("%w: %s requires matching tensor dtypes, got %s and %s", ErrInvalid, name, srcStorage.dtype, dstStorage.dtype))
	}
	var expectedShape []int64
	if expectedShape, err = Pool2DShape(input.state.shape, config); err != nil {
		return state.reject(name, err)
	}
	if !slices.Equal(destination.state.shape, expectedShape) {
		return state.reject(name, fmt.Errorf("%w: destination shape %v must match Pool2D output shape %v", ErrInvalid, destination.state.shape, expectedShape))
	}
	if srcStorage.count > math.MaxUint32 || dstStorage.count > math.MaxUint32 {
		return state.reject(name, fmt.Errorf("%w: tensor element count exceeds the Metal Pool2D index range", ErrInvalid))
	}
	var (
		inH     = input.state.shape[2]
		inW     = input.state.shape[3]
		outH    = expectedShape[2]
		outW    = expectedShape[3]
		kernelH = config.Kernel[0]
		kernelW = config.Kernel[1]
		strideH = config.Strides[0]
		strideW = config.Strides[1]
		padTop  = config.Pads[0]
		padLeft = config.Pads[1]
		dilH    = config.Dilations[0]
		dilW    = config.Dilations[1]
	)
	if inH > math.MaxInt32 || inW > math.MaxInt32 ||
		outH > math.MaxInt32 || outW > math.MaxInt32 ||
		kernelH > math.MaxInt32 || kernelW > math.MaxInt32 ||
		strideH > math.MaxInt32 || strideW > math.MaxInt32 ||
		padTop > math.MaxInt32 || padLeft > math.MaxInt32 ||
		dilH > math.MaxInt32 || dilW > math.MaxInt32 ||
		inH+padTop > math.MaxInt32 || inW+padLeft > math.MaxInt32 ||
		padTop+dilH > math.MaxInt32 || padLeft+dilW > math.MaxInt32 ||
		(outH-1)*strideH+(kernelH-1)*dilH > math.MaxInt32 ||
		(outW-1)*strideW+(kernelW-1)*dilW > math.MaxInt32 {
		return state.reject(name, fmt.Errorf("%w: Pool2D geometry exceeds the Metal int32 coordinate range", ErrInvalid))
	}
	if err = state.acquire(destination, input); err != nil {
		return state.reject(name, err)
	}
	var spec device.Pool2DSpec
	spec.ChannelsTotal = uint32(input.state.shape[0] * input.state.shape[1])
	spec.InH = uint32(inH)
	spec.InW = uint32(inW)
	spec.OutH = uint32(outH)
	spec.OutW = uint32(outW)
	spec.KernelH = uint32(kernelH)
	spec.KernelW = uint32(kernelW)
	spec.StrideH = uint32(strideH)
	spec.StrideW = uint32(strideW)
	spec.PadTop = uint32(padTop)
	spec.PadLeft = uint32(padLeft)
	spec.DilationH = uint32(dilH)
	spec.DilationW = uint32(dilW)
	spec.CountIncludePad = average && config.CountIncludePad
	spec.Average = average
	spec.Float16 = srcStorage.dtype == Float16
	if err = state.commands.encodePool2D(srcStorage.buffer, dstStorage.buffer, spec); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode %s: %w", name, err)
	}
	return nil
}

// Conv2D records NCHW 2D cross-correlation from Float32 or Float16 input
// [N, C, H, W] and weights [M, C/G, kH, kW] with optional bias [M] into a
// disjoint destination matching Conv2DShape(input.Shape(), weights.Shape(),
// config). For Float32 activations, destination must be Float32 and weights and
// optional bias may be Float32, Float16, or BFloat16. For Float16 activations,
// weights must be Float16, destination may be Float16 or Float32, and optional
// bias may be Float16 or Float32. Accumulation is performed in FP32 and
// converted to the destination dtype on store. Destination must not alias
// input, weights, or bias (including via Tensor.View).
func (s *Scope) Conv2D(input, weights, bias, destination *Tensor, config Conv2DConfig) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if input == nil || input.state == nil || weights == nil || weights.state == nil || destination == nil || destination.state == nil {
		return state.reject("Conv2D", fmt.Errorf("%w: missing input, weights or destination", ErrInvalid))
	}
	var (
		inDType  = input.state.storage.dtype
		dstDType = destination.state.storage.dtype
	)
	if inDType != Float32 && inDType != Float16 {
		return state.reject("Conv2D", fmt.Errorf("%w: Conv2D requires float32 or float16 input and destination, got %s", ErrInvalid, inDType))
	}
	if inDType == Float16 {
		if dstDType != Float16 && dstDType != Float32 {
			return state.reject("Conv2D", fmt.Errorf("%w: Float16 Conv2D requires Float16 or Float32 destination, got %s", ErrInvalid, dstDType))
		}
	} else if dstDType != Float32 {
		return state.reject("Conv2D", fmt.Errorf("%w: Conv2D requires matching input and destination dtypes, got %s and %s", ErrInvalid, inDType, dstDType))
	}
	var (
		isFloat16   = inDType == Float16
		weightDType = weights.state.storage.dtype
	)
	if isFloat16 {
		if weightDType != Float16 {
			return state.reject("Conv2D", fmt.Errorf("%w: Float16 Conv2D requires Float16 weights, got %s", ErrInvalid, weightDType))
		}
	} else if weightDType != Float32 && weightDType != Float16 && weightDType != BFloat16 {
		return state.reject("Conv2D", fmt.Errorf("%w: Conv2D weights have unsupported dtype %s", ErrInvalid, weightDType))
	}
	var expectedShape []int64
	if expectedShape, err = Conv2DShape(input.state.shape, weights.state.shape, config); err != nil {
		return state.reject("Conv2D", err)
	}
	if !slices.Equal(destination.state.shape, expectedShape) {
		return state.reject("Conv2D", fmt.Errorf("%w: destination shape %v must match Conv2D output shape %v", ErrInvalid, destination.state.shape, expectedShape))
	}
	var (
		biasDType  DType
		biasBuffer allocation
	)
	if bias != nil {
		if !hasShape(bias, weights.state.shape[0]) {
			return state.reject("Conv2D", fmt.Errorf("%w: Conv2D bias must have shape [%d]", ErrInvalid, weights.state.shape[0]))
		}
		biasDType = bias.state.storage.dtype
		if isFloat16 {
			if biasDType != Float16 && biasDType != Float32 {
				return state.reject("Conv2D", fmt.Errorf("%w: Float16 Conv2D bias must be Float16 or Float32, got %s", ErrInvalid, biasDType))
			}
		} else if biasDType != Float32 && biasDType != Float16 && biasDType != BFloat16 {
			return state.reject("Conv2D", fmt.Errorf("%w: Conv2D bias has unsupported dtype %s", ErrInvalid, biasDType))
		}
	}
	var (
		inH     = input.state.shape[2]
		inW     = input.state.shape[3]
		outH    = expectedShape[2]
		outW    = expectedShape[3]
		kernelH = weights.state.shape[2]
		kernelW = weights.state.shape[3]
		strideH = config.Strides[0]
		strideW = config.Strides[1]
		padTop  = config.Pads[0]
		padLeft = config.Pads[1]
		dilH    = config.Dilations[0]
		dilW    = config.Dilations[1]
	)
	if inH > math.MaxInt32 || inW > math.MaxInt32 ||
		outH > math.MaxInt32 || outW > math.MaxInt32 ||
		kernelH > math.MaxInt32 || kernelW > math.MaxInt32 ||
		strideH > math.MaxInt32 || strideW > math.MaxInt32 ||
		padTop > math.MaxInt32 || padLeft > math.MaxInt32 ||
		dilH > math.MaxInt32 || dilW > math.MaxInt32 ||
		inH+padTop > math.MaxInt32 || inW+padLeft > math.MaxInt32 ||
		padTop+dilH > math.MaxInt32 || padLeft+dilW > math.MaxInt32 ||
		(outH-1)*strideH+(kernelH-1)*dilH > math.MaxInt32 ||
		(outW-1)*strideW+(kernelW-1)*dilW > math.MaxInt32 {
		return state.reject("Conv2D", fmt.Errorf("%w: Conv2D geometry exceeds the Metal int32 coordinate range", ErrInvalid))
	}
	if bias != nil {
		if err = state.acquire(destination, input, weights, bias); err != nil {
			return state.reject("Conv2D", err)
		}
		biasBuffer = bias.state.storage.buffer
	} else {
		if err = state.acquire(destination, input, weights); err != nil {
			return state.reject("Conv2D", err)
		}
	}
	var spec device.Conv2DSpec
	spec.Batch = uint32(input.state.shape[0])
	spec.InChannels = uint32(input.state.shape[1])
	spec.InH = uint32(inH)
	spec.InW = uint32(inW)
	spec.OutChannels = uint32(weights.state.shape[0])
	spec.OutH = uint32(outH)
	spec.OutW = uint32(outW)
	spec.KernelH = uint32(kernelH)
	spec.KernelW = uint32(kernelW)
	spec.StrideH = uint32(strideH)
	spec.StrideW = uint32(strideW)
	spec.PadTop = uint32(padTop)
	spec.PadLeft = uint32(padLeft)
	spec.DilationH = uint32(dilH)
	spec.DilationW = uint32(dilW)
	spec.Groups = uint32(config.Groups)
	spec.WeightDType = layerNormDTypeTag(weightDType)
	spec.BiasDType = layerNormDTypeTag(biasDType)
	if config.Activation > Conv2DActivationGELU {
		return state.reject("Conv2D", fmt.Errorf("%w: unsupported Conv2D activation %d", ErrInvalid, config.Activation))
	}
	spec.HasBias = bias != nil
	spec.Float16 = isFloat16
	spec.OutFloat32 = isFloat16 && dstDType == Float32
	spec.Activation = uint32(config.Activation)
	if err = state.commands.encodeConv2D(
		input.state.storage.buffer,
		weights.state.storage.buffer,
		biasBuffer,
		destination.state.storage.buffer,
		spec,
	); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode Conv2D: %w", err)
	}
	return nil
}

// ConvTranspose2D records NCHW 2D transposed convolution from Float32 or
// Float16 input [N, C_in, Hin, Win] and weight [C_in, C_out/Group, KH, KW]
// with optional bias [C_out] into a disjoint matching-dtype dst
// [N, C_out, Hout, Wout]. Accumulation proceeds in FP32 and converts to
// Float16 on store when operands are Float16.
func (s *Scope) ConvTranspose2D(dst, input, weight, bias *Tensor, cfg ConvTranspose2DConfig) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if dst == nil || dst.state == nil || input == nil || input.state == nil || weight == nil || weight.state == nil {
		return state.reject("ConvTranspose2D", fmt.Errorf("%w: missing dst, input or weight", ErrInvalid))
	}
	var (
		inDType     = input.state.storage.dtype
		weightDType = weight.state.storage.dtype
		dstDType    = dst.state.storage.dtype
	)
	if inDType != Float32 && inDType != Float16 {
		return state.reject("ConvTranspose2D", fmt.Errorf("%w: ConvTranspose2D requires float32 or float16 tensors, got %s", ErrInvalid, inDType))
	}
	if weightDType != inDType || dstDType != inDType {
		return state.reject("ConvTranspose2D", fmt.Errorf("%w: ConvTranspose2D requires matching dtypes, got input=%s weight=%s dst=%s", ErrInvalid, inDType, weightDType, dstDType))
	}
	if len(input.state.shape) != 4 || len(weight.state.shape) != 4 || len(dst.state.shape) != 4 {
		return state.reject("ConvTranspose2D", fmt.Errorf("%w: ConvTranspose2D requires rank-4 NCHW input, weight and dst", ErrInvalid))
	}
	if cfg.StrideH < 1 || cfg.StrideW < 1 || cfg.DilationH < 1 || cfg.DilationW < 1 || cfg.Group < 1 {
		return state.reject("ConvTranspose2D", fmt.Errorf("%w: strides, dilations, and group must be positive", ErrInvalid))
	}
	if cfg.PadTop < 0 || cfg.PadBottom < 0 || cfg.PadLeft < 0 || cfg.PadRight < 0 {
		return state.reject("ConvTranspose2D", fmt.Errorf("%w: pads must be nonnegative", ErrInvalid))
	}
	var (
		batch             = input.state.shape[0]
		inChannels        = input.state.shape[1]
		inH               = input.state.shape[2]
		inW               = input.state.shape[3]
		outChannels       = dst.state.shape[1]
		outH              = dst.state.shape[2]
		outW              = dst.state.shape[3]
		weightInChannels  = weight.state.shape[0]
		weightOutPerGroup = weight.state.shape[1]
		kernelH           = weight.state.shape[2]
		kernelW           = weight.state.shape[3]
		groups            = int64(cfg.Group)
	)
	if batch <= 0 || inChannels <= 0 || inH <= 0 || inW <= 0 ||
		outChannels <= 0 || outH <= 0 || outW <= 0 ||
		kernelH <= 0 || kernelW <= 0 {
		return state.reject("ConvTranspose2D", fmt.Errorf("%w: ConvTranspose2D dimensions must be positive", ErrInvalid))
	}
	if dst.state.shape[0] != batch {
		return state.reject("ConvTranspose2D", fmt.Errorf("%w: batch mismatch (%d vs %d)", ErrInvalid, dst.state.shape[0], batch))
	}
	if inChannels%groups != 0 || outChannels%groups != 0 {
		return state.reject("ConvTranspose2D", fmt.Errorf("%w: channels (%d, %d) must divide evenly by group %d", ErrInvalid, inChannels, outChannels, groups))
	}
	if weightInChannels != inChannels || weightOutPerGroup != outChannels/groups {
		return state.reject("ConvTranspose2D", fmt.Errorf("%w: weight shape %v incompatible with input channels %d, output channels %d, group %d", ErrInvalid, weight.state.shape, inChannels, outChannels, groups))
	}
	var biasBuffer allocation
	if bias != nil {
		if bias.state == nil {
			return state.reject("ConvTranspose2D", fmt.Errorf("%w: invalid bias tensor", ErrInvalid))
		}
		if bias.state.storage.dtype != inDType {
			return state.reject("ConvTranspose2D", fmt.Errorf("%w: ConvTranspose2D bias dtype %s must match %s", ErrInvalid, bias.state.storage.dtype, inDType))
		}
		if !hasShape(bias, outChannels) {
			return state.reject("ConvTranspose2D", fmt.Errorf("%w: ConvTranspose2D bias must have shape [%d]", ErrInvalid, outChannels))
		}
	}
	if input.state.storage.count > math.MaxUint32 || weight.state.storage.count > math.MaxUint32 || dst.state.storage.count > math.MaxUint32 ||
		inH > math.MaxInt32 || inW > math.MaxInt32 || outH > math.MaxInt32 || outW > math.MaxInt32 ||
		kernelH > math.MaxInt32 || kernelW > math.MaxInt32 ||
		int64(cfg.StrideH) > math.MaxInt32 || int64(cfg.StrideW) > math.MaxInt32 ||
		int64(cfg.PadTop) > math.MaxInt32 || int64(cfg.PadLeft) > math.MaxInt32 ||
		int64(cfg.DilationH) > math.MaxInt32 || int64(cfg.DilationW) > math.MaxInt32 ||
		outH+int64(cfg.PadTop) > math.MaxInt32 || outW+int64(cfg.PadLeft) > math.MaxInt32 ||
		(kernelH-1)*int64(cfg.DilationH) > math.MaxInt32 || (kernelW-1)*int64(cfg.DilationW) > math.MaxInt32 {
		return state.reject("ConvTranspose2D", fmt.Errorf("%w: ConvTranspose2D geometry exceeds the Metal int32 coordinate range", ErrInvalid))
	}
	if bias != nil {
		if err = state.acquire(dst, input, weight, bias); err != nil {
			return state.reject("ConvTranspose2D", err)
		}
		biasBuffer = bias.state.storage.buffer
	} else {
		if err = state.acquire(dst, input, weight); err != nil {
			return state.reject("ConvTranspose2D", err)
		}
	}
	var spec device.ConvTranspose2DSpec
	spec.Batch = uint32(batch)
	spec.InChannels = uint32(inChannels)
	spec.InH = uint32(inH)
	spec.InW = uint32(inW)
	spec.OutChannels = uint32(outChannels)
	spec.OutH = uint32(outH)
	spec.OutW = uint32(outW)
	spec.KernelH = uint32(kernelH)
	spec.KernelW = uint32(kernelW)
	spec.StrideH = uint32(cfg.StrideH)
	spec.StrideW = uint32(cfg.StrideW)
	spec.PadTop = uint32(cfg.PadTop)
	spec.PadLeft = uint32(cfg.PadLeft)
	spec.DilationH = uint32(cfg.DilationH)
	spec.DilationW = uint32(cfg.DilationW)
	spec.Groups = uint32(cfg.Group)
	spec.HasBias = bias != nil
	spec.Float16 = inDType == Float16
	if err = state.commands.encodeConvTranspose2D(
		input.state.storage.buffer,
		weight.state.storage.buffer,
		biasBuffer,
		dst.state.storage.buffer,
		spec,
	); err != nil {
		state.status = scopePoisoned
		return fmt.Errorf("gpu: encode ConvTranspose2D: %w", err)
	}
	return nil
}

// RotatePairs applies (x0*cos - x1*sin, x1*cos + x0*sin) to adjacent FP32
// feature pairs within each head. Input and destination are token-major
// [rows, heads*headWidth] or [rows, heads, headWidth] with an even head width.
// The matching coefficient tables [positions, headWidth/2] start at absolute
// tableStart and broadcast over heads. The first input row is at position.
func (s *Scope) RotatePairs(input, cosine, sine, destination *Tensor, headWidth, position, tableStart int64) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	var rows, heads = headRows(input, headWidth)
	if rows == 0 || headWidth%2 != 0 || !hasShape(destination, input.state.shape...) {
		return state.reject("rotate pairs", fmt.Errorf("%w: invalid packed head shape, width or destination", ErrInvalid))
	}
	if cosine == nil || cosine.state == nil || len(cosine.state.shape) != 2 ||
		cosine.state.storage.count > math.MaxUint32 || cosine.state.shape[1] != headWidth/2 ||
		!hasShape(sine, cosine.state.shape...) {
		return state.reject("rotate pairs", fmt.Errorf("%w: invalid cosine or sine table shape", ErrInvalid))
	}
	if err = requireFloat32("rotate pairs", input, cosine, sine, destination); err != nil {
		return state.reject("rotate pairs", err)
	}
	var tableRows = cosine.state.shape[0]
	if tableStart < 0 || position < tableStart || tableStart > math.MaxInt64-(tableRows-1) {
		return state.reject("rotate pairs", fmt.Errorf("%w: invalid absolute coefficient positions", ErrInvalid))
	}
	var offset = position - tableStart
	if offset > tableRows || rows > tableRows-offset {
		return state.reject("rotate pairs", fmt.Errorf("%w: input positions are outside the coefficient table", ErrInvalid))
	}
	if err = state.acquire(destination, input, cosine, sine); err != nil {
		return state.reject("rotate pairs", err)
	}
	var params = [6]uint32{uint32(headWidth / 2), uint32(heads), uint32(offset)}
	return state.encodeAttentionMath("rotate pairs", device.TensorRotatePairs, input, cosine, destination, sine, params, uint32(input.state.storage.count/2))
}

// AppendKV writes positive consecutive rows directly into the uncommitted tail
// starting at the cache's committed position without copying the prior prefix.
// Key and value inputs are token-major [rows, heads*width] or [rows, heads, width].
// AppendKV acquires exclusive write access on the cache storage and returns
// ErrBusy if another scope holds a lease or an append is already pending.
// CausalAttention in this scope can use those rows in encode order. Subsequent
// scopes observe the new rows only after Wait succeeds and Publish is called.
func (s *Scope) AppendKV(cache *KVCache, keys, values *Tensor, position int64) (update *KVAppend, err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return nil, err
	}
	defer state.mutex.Unlock()

	var (
		appendState *kvAppendState
		destination *Tensor
	)
	if appendState, update, destination, err = state.reserveAppend(cache, keys, values, position); err != nil {
		return nil, state.reject("append KV", err)
	}
	var rowWidth = appendState.cache.heads * appendState.cache.width
	if err = state.commands.encodeKVAppend(keys.state.storage.buffer, values.state.storage.buffer, destination.state.storage.buffer,
		uint32(appendState.cache.capacity*rowWidth), uint32(position*rowWidth), appendState.cache.dtype); err != nil {
		state.status = scopePoisoned
		return nil, fmt.Errorf("gpu: encode append KV: %w", err)
	}
	return update, nil
}

// QKVRoPEAppendKV splits a packed FP32 [rows, (qHeads+2*kvHeads)*headWidth]
// projection into Q, K, and V, applies interleaved rotary pair rotation
// (matching RotatePairs) to Q and K, writes rotated Q to qDestination
// ([rows, qHeads*headWidth] or [rows, qHeads, headWidth]), and writes rotated K
// and raw V directly into the uncommitted tail of cache (Float32 or Float16) at
// position..position+rows-1. The returned KVAppend follows AppendKV publication
// semantics.
func (s *Scope) QKVRoPEAppendKV(
	packedQKV, cosine, sine, qDestination *Tensor,
	cache *KVCache,
	qHeads, kvHeads, headWidth, position, tableStart int64,
) (update *KVAppend, err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return nil, err
	}
	defer state.mutex.Unlock()

	var (
		kvSlot *Tensor
		spec   device.QKVRoPEAppendKVSpec
	)
	if update, kvSlot, spec, err = state.reserveQKVRoPEAppend(
		packedQKV, cosine, sine, qDestination, cache,
		qHeads, kvHeads, headWidth, position, tableStart,
	); err != nil {
		return nil, state.reject("QKV RoPE append KV", err)
	}
	if err = state.commands.encodeQKVRoPEAppendKV(
		packedQKV.state.storage.buffer,
		cosine.state.storage.buffer,
		sine.state.storage.buffer,
		qDestination.state.storage.buffer,
		kvSlot.state.storage.buffer,
		spec,
	); err != nil {
		state.status = scopePoisoned
		return nil, fmt.Errorf("gpu: encode QKV RoPE append KV: %w", err)
	}
	return update, nil
}

func (s *scopeState) reserveQKVRoPEAppend(
	packedQKV, cosine, sine, qDestination *Tensor,
	cache *KVCache,
	qHeads, kvHeads, headWidth, position, tableStart int64,
) (handle *KVAppend, kvSlot *Tensor, spec device.QKVRoPEAppendKVSpec, err error) {
	var cacheState *kvCacheState
	if cacheState, err = s.cacheState(cache); err != nil {
		return nil, nil, spec, err
	}
	if qHeads <= 0 || kvHeads <= 0 || headWidth <= 0 || headWidth%2 != 0 ||
		kvHeads != cacheState.heads || headWidth != cacheState.width ||
		kvHeads > (math.MaxInt64-qHeads)/2 {
		return nil, nil, spec, fmt.Errorf("%w: invalid QKV head configuration or cache dimensions", ErrInvalid)
	}
	var totalHeads = qHeads + 2*kvHeads
	if totalHeads > math.MaxInt64/headWidth {
		return nil, nil, spec, fmt.Errorf("%w: QKV row width overflows", ErrInvalid)
	}
	var totalWidth = totalHeads * headWidth
	if packedQKV == nil || packedQKV.state == nil || len(packedQKV.state.shape) != 2 ||
		packedQKV.state.shape[1] != totalWidth || packedQKV.state.storage.count > math.MaxUint32 {
		return nil, nil, spec, fmt.Errorf("%w: invalid packed QKV shape", ErrInvalid)
	}
	var (
		rows             = packedQKV.state.shape[0]
		qRows, qDstHeads = headRows(qDestination, headWidth)
	)
	if qRows != rows || qDstHeads != qHeads {
		return nil, nil, spec, fmt.Errorf("%w: invalid Q destination shape", ErrInvalid)
	}
	if cosine == nil || cosine.state == nil || len(cosine.state.shape) != 2 ||
		cosine.state.storage.count > math.MaxUint32 || cosine.state.shape[1] != headWidth/2 ||
		!hasShape(sine, cosine.state.shape...) {
		return nil, nil, spec, fmt.Errorf("%w: invalid cosine or sine table shape", ErrInvalid)
	}
	if err = requireFloat32("QKV RoPE append KV", packedQKV, cosine, sine, qDestination); err != nil {
		return nil, nil, spec, err
	}
	var tableRows = cosine.state.shape[0]
	if tableStart < 0 || position < tableStart || tableStart > math.MaxInt64-(tableRows-1) {
		return nil, nil, spec, fmt.Errorf("%w: invalid absolute coefficient positions", ErrInvalid)
	}
	var offset = position - tableStart
	if offset > tableRows || rows > tableRows-offset {
		return nil, nil, spec, fmt.Errorf("%w: input positions are outside the coefficient table", ErrInvalid)
	}
	if position < 0 || position > cacheState.capacity || rows > cacheState.capacity-position {
		return nil, nil, spec, fmt.Errorf("%w: invalid append shape or cache bounds", ErrInvalid)
	}

	s.device.mutex.Lock()
	defer s.device.mutex.Unlock()
	if cacheState.closed {
		return nil, nil, spec, ErrClosed
	}
	if cacheState.pending != nil {
		return nil, nil, spec, ErrBusy
	}
	if position != cacheState.length {
		return nil, nil, spec, fmt.Errorf("%w: append position must equal committed KV length", ErrInvalid)
	}
	kvSlot = cacheState.slot
	if err = s.acquireMultiWriteLocked([]*Tensor{qDestination, kvSlot}, packedQKV, cosine, sine); err != nil {
		return nil, nil, spec, err
	}
	var update *kvAppendState
	update, handle = s.allocKVAppendLocked(cacheState, position+rows)
	cacheState.pending = update
	spec = device.QKVRoPEAppendKVSpec{
		Rows:         uint32(rows),
		QHeads:       uint32(qHeads),
		KVHeads:      uint32(kvHeads),
		HeadWidth:    uint32(headWidth),
		Position:     uint32(position),
		TableOffset:  uint32(offset),
		Plane:        uint32(cacheState.capacity * cacheState.heads * cacheState.width),
		CacheFloat16: cacheState.dtype == Float16,
	}
	return handle, kvSlot, spec, nil
}

func (s *scopeState) reserveAppend(cache *KVCache, keys, values *Tensor, position int64) (update *kvAppendState, handle *KVAppend, dest *Tensor, err error) {
	var state *kvCacheState
	if state, err = s.cacheState(cache); err != nil {
		return nil, nil, nil, err
	}
	var (
		rows, keyHeads        = headRows(keys, state.width)
		valueRows, valueHeads = headRows(values, state.width)
	)
	if rows == 0 || keyHeads != state.heads || valueRows != rows || valueHeads != state.heads ||
		position < 0 || position > state.capacity || rows > state.capacity-position {
		return nil, nil, nil, fmt.Errorf("%w: invalid append shape or cache bounds", ErrInvalid)
	}
	if err = requireFloat32("append KV", keys, values); err != nil {
		return nil, nil, nil, err
	}

	s.device.mutex.Lock()
	defer s.device.mutex.Unlock()
	if state.closed {
		return nil, nil, nil, ErrClosed
	}
	if state.pending != nil {
		return nil, nil, nil, ErrBusy
	}
	if position != state.length {
		return nil, nil, nil, fmt.Errorf("%w: append position must equal committed KV length", ErrInvalid)
	}
	dest = state.slot
	if err = s.acquireLocked(dest, keys, values); err != nil {
		return nil, nil, nil, err
	}
	update, handle = s.allocKVAppendLocked(state, position+rows)
	state.pending = update
	return update, handle, dest, nil
}

// CausalAttention records scaled dot-product attention on absolute query
// positions starting at position. Queries and destination use matching
// token-major head shapes as in RotatePairs, with any positive head width.
// The number of query heads must be a multiple of the number of cache heads.
// Each consecutive group of query heads shares one KV head. Only populated
// cache rows at or before the query position contribute. An empty cache
// yields zeros. Use finite inputs with representable FP32 products and dot sums.
func (s *Scope) CausalAttention(queries *Tensor, cache *KVCache, destination *Tensor, position int64) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()
	var cacheState *kvCacheState
	if cacheState, err = state.cacheState(cache); err != nil {
		return state.reject("causal attention", err)
	}
	var rows, heads = headRows(queries, cacheState.width)
	if rows == 0 || heads%cacheState.heads != 0 || !hasShape(destination, queries.state.shape...) ||
		position < 0 || position > math.MaxInt64-(rows-1) {
		return state.reject("causal attention", fmt.Errorf("%w: invalid query shape, groups, destination or positions", ErrInvalid))
	}
	if err = requireFloat32("causal attention", queries, destination); err != nil {
		return state.reject("causal attention", err)
	}
	var (
		history *Tensor
		length  int64
	)
	if history, length, err = state.acquireAttention(cacheState, queries, destination); err != nil {
		return state.reject("causal attention", err)
	}
	if length == 0 {
		if err = state.commands.encodeFill(destination.state.storage.buffer, 0, destination.state.storage.dtype); err != nil {
			state.status = scopePoisoned
			return fmt.Errorf("gpu: encode empty causal attention: %w", err)
		}
		return nil
	}
	var (
		plane     = cacheState.capacity * cacheState.heads * cacheState.width
		params    = [6]uint32{uint32(cacheState.width), uint32(heads), uint32(cacheState.heads), uint32(plane), uint32(length), uint32(min(position, length))}
		operation = device.TensorCausalAttention
	)
	if cacheState.dtype == Float16 {
		operation = device.TensorCausalAttentionFloat16
	}
	return state.encodeAttentionMath("causal attention", operation, queries, history, destination, nil, params, uint32(rows*heads))
}

func (s *scopeState) cacheState(cache *KVCache) (state *kvCacheState, err error) {
	if cache == nil || cache.state == nil {
		return nil, ErrClosed
	}
	if cache.state.device != s.device {
		return nil, fmt.Errorf("%w: KV cache belongs to another device", ErrInvalid)
	}
	return cache.state, nil
}

func (s *scopeState) acquireAttention(cache *kvCacheState, queries, destination *Tensor) (history *Tensor, length int64, err error) {
	s.device.mutex.Lock()
	defer s.device.mutex.Unlock()
	if cache.closed {
		return nil, 0, ErrClosed
	}
	length = cache.length
	if cache.pending != nil && cache.pending.scope == s && !cache.pending.discarded {
		length = cache.pending.length
	}

	if length > 0 {
		history = cache.slot
		err = s.acquireLocked(destination, queries, history)
	} else {
		err = s.acquireLocked(destination, queries)
	}
	if err != nil {
		return nil, 0, err
	}
	return history, length, nil
}

func (s *scopeState) encodeAttentionMath(name string, operation device.AttentionMathOperation, first, second, target, extra *Tensor, params [6]uint32, threads uint32) (err error) {
	var additional allocation
	if extra != nil {
		additional = extra.state.storage.buffer
	}
	if err = s.commands.encodeAttentionMath(operation, first.state.storage.buffer, second.state.storage.buffer, target.state.storage.buffer, additional, params, threads); err != nil {
		s.status = scopePoisoned
		return fmt.Errorf("gpu: encode %s: %w", name, err)
	}
	return nil
}

// Submit commits a nonempty recording once and returns without waiting.
// If ctx is already canceled at the commit boundary, Submit discards the recording.
func (s *Scope) Submit(ctx context.Context) (err error) {
	var state *scopeState
	if state, err = s.beginEncoding(); err != nil {
		return err
	}
	defer state.mutex.Unlock()

	if ctx == nil {
		return ErrInvalid
	}
	if err = ctx.Err(); err != nil {
		return state.finish(scopeDiscarded, err, false)
	}
	if len(state.leases) == 0 {
		return fmt.Errorf("%w: scope has no operations", ErrInvalid)
	}
	if err = state.commands.Commit(); err != nil {
		return state.finish(scopeDiscarded, fmt.Errorf("gpu: submit scope: %w", err), false)
	}

	state.status = scopeSubmitted
	return nil
}

// Wait observes a submitted scope's terminal result. A successful observation
// makes staged KV appends eligible for explicit publication. Cancellation
// while work is outstanding leaves leases held for a later Wait or Close.
func (s *Scope) Wait(ctx context.Context) (err error) {
	if s == nil || s.state == nil {
		return ErrClosed
	}
	if ctx == nil {
		return ErrInvalid
	}

	var state = s.state
	state.mutex.Lock()
	switch state.status {
	case scopeClosed:
		state.mutex.Unlock()
		return ErrClosed
	case scopeFinished:
		err = state.result
		state.mutex.Unlock()
		return err
	case scopeSubmitted:
		if err = ctx.Err(); err != nil {
			state.mutex.Unlock()
			return err
		}
	default:
		state.mutex.Unlock()
		return ErrInvalid
	}

	var completion = state.startWait()
	state.mutex.Unlock()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-completion.done:
		if err = ctx.Err(); err != nil {
			return err
		}
	}

	state.mutex.Lock()
	defer state.mutex.Unlock()
	if state.status == scopeSubmitted {
		state.finish(scopeFinished, completion.err, true)
	}
	return state.result
}

// Close discards unsubmitted work or drains a submission. If Close observes
// the command result first, it returns any execution error and discards
// staged KV appends. Close is idempotent.
func (s *Scope) Close() (err error) {
	if s == nil || s.state == nil {
		return nil
	}

	var state = s.state
	state.mutex.Lock()
	if state.status == scopeSubmitted {
		var completion = state.startWait()
		state.mutex.Unlock()
		<-completion.done
		state.mutex.Lock()
		if state.status == scopeSubmitted {
			err = state.finish(scopeFinished, completion.err, false)
		}
	}

	defer state.mutex.Unlock()
	switch state.status {
	case scopeClosed:
		return nil
	case scopeRecording, scopePoisoned:
		err = state.finish(scopeDiscarded, nil, false)
	}

	state.device.mutex.Lock()
	state.device.children--
	state.device.mutex.Unlock()
	state.status = scopeClosed
	return err
}

func (s *Scope) beginEncoding() (state *scopeState, err error) {
	if s == nil || s.state == nil {
		return nil, ErrClosed
	}

	state = s.state
	state.mutex.Lock()
	if state.status != scopeRecording {
		err = ErrInvalid
		if state.status == scopeClosed {
			err = ErrClosed
		}
		state.mutex.Unlock()
		return nil, err
	}
	return state, nil
}

func (s *scopeState) reject(operation string, cause error) (err error) {
	if len(s.leases) > 0 {
		s.status = scopePoisoned
	}
	return fmt.Errorf("gpu: %s: %w", operation, cause)
}

func requireFloat32(operation string, tensors ...*Tensor) (err error) {
	for _, tensor := range tensors {
		if tensor == nil || tensor.state == nil {
			continue
		}
		if tensor.state.storage.dtype != Float32 {
			return fmt.Errorf("%w: %s requires float32 tensors, got %s", ErrInvalid, operation, tensor.state.storage.dtype)
		}
	}
	return nil
}

// acquire validates every operand before installing any new leases.
func (s *scopeState) acquire(destination *Tensor, sources ...*Tensor) (err error) {
	s.device.mutex.Lock()
	defer s.device.mutex.Unlock()
	return s.acquireLocked(destination, sources...)
}

func (s *scopeState) acquireDestinations(destinations []*Tensor, sources ...*Tensor) (err error) {
	s.device.mutex.Lock()
	defer s.device.mutex.Unlock()
	for i, dst := range destinations {
		var target = dst.state
		if err = s.validateAccess(target, writeAccess); err != nil {
			return err
		}
		for j := i + 1; j < len(destinations); j++ {
			if destinations[j].state.storage == target.storage {
				return fmt.Errorf("%w: destinations alias each other", ErrInvalid)
			}
		}
		for _, source := range sources {
			if source.state.storage == target.storage {
				return fmt.Errorf("%w: destination aliases a source", ErrInvalid)
			}
		}
	}
	for _, source := range sources {
		if err = s.validateAccess(source.state, readAccess); err != nil {
			return err
		}
	}
	for _, dst := range destinations {
		var targetStorage = dst.state.storage
		if s.leases[targetStorage] == readAccess {
			targetStorage.readers--
		}
		targetStorage.writer = s
		s.leases[targetStorage] = writeAccess
	}
	for _, source := range sources {
		var sourceStorage = source.state.storage
		if s.leases[sourceStorage] == 0 {
			sourceStorage.readers++
			s.leases[sourceStorage] = readAccess
		}
	}
	return nil
}

func (s *scopeState) acquireAddRMSNorm(residualOut, normOut, residual, x, weight *Tensor) (err error) {
	s.device.mutex.Lock()
	defer s.device.mutex.Unlock()

	var (
		resOutStorage  = residualOut.state.storage
		normOutStorage = normOut.state.storage
		resStorage     = residual.state.storage
		xStorage       = x.state.storage
		weightStorage  = weight.state.storage
	)
	if resOutStorage == normOutStorage {
		return fmt.Errorf("%w: destinations alias each other", ErrInvalid)
	}
	if normOutStorage == resStorage || normOutStorage == xStorage || normOutStorage == weightStorage ||
		resOutStorage == xStorage || resOutStorage == weightStorage {
		return fmt.Errorf("%w: destination aliases a source", ErrInvalid)
	}
	if err = s.validateAccess(residualOut.state, writeAccess); err != nil {
		return err
	}
	if err = s.validateAccess(normOut.state, writeAccess); err != nil {
		return err
	}
	if err = s.validateAccess(residual.state, readAccess); err != nil {
		return err
	}
	if err = s.validateAccess(x.state, readAccess); err != nil {
		return err
	}
	if err = s.validateAccess(weight.state, readAccess); err != nil {
		return err
	}
	for _, dstStorage := range [2]*tensorStorage{resOutStorage, normOutStorage} {
		if s.leases[dstStorage] == readAccess {
			dstStorage.readers--
		}
		dstStorage.writer = s
		s.leases[dstStorage] = writeAccess
	}
	for _, srcStorage := range [3]*tensorStorage{resStorage, xStorage, weightStorage} {
		if s.leases[srcStorage] == 0 {
			srcStorage.readers++
			s.leases[srcStorage] = readAccess
		}
	}
	return nil
}

func (s *scopeState) acquireAddLayerNorm(residualOut, normOut, residual, x, weight, bias *Tensor) (err error) {
	s.device.mutex.Lock()
	defer s.device.mutex.Unlock()

	var (
		normOutStorage = normOut.state.storage
		resStorage     = residual.state.storage
		xStorage       = x.state.storage
		weightStorage  = weight.state.storage
		resOutStorage  *tensorStorage
		biasStorage    *tensorStorage
	)
	if residualOut != nil {
		resOutStorage = residualOut.state.storage
	}
	if bias != nil {
		biasStorage = bias.state.storage
	}
	if resOutStorage != nil && resOutStorage == normOutStorage {
		return fmt.Errorf("%w: destinations alias each other", ErrInvalid)
	}
	if normOutStorage == resStorage || normOutStorage == xStorage || normOutStorage == weightStorage ||
		(biasStorage != nil && normOutStorage == biasStorage) ||
		(resOutStorage != nil && (resOutStorage == xStorage || resOutStorage == weightStorage || (biasStorage != nil && resOutStorage == biasStorage))) {
		return fmt.Errorf("%w: destination aliases a source", ErrInvalid)
	}
	if residualOut != nil {
		if err = s.validateAccess(residualOut.state, writeAccess); err != nil {
			return err
		}
	}
	if err = s.validateAccess(normOut.state, writeAccess); err != nil {
		return err
	}
	if err = s.validateAccess(residual.state, readAccess); err != nil {
		return err
	}
	if err = s.validateAccess(x.state, readAccess); err != nil {
		return err
	}
	if err = s.validateAccess(weight.state, readAccess); err != nil {
		return err
	}
	if bias != nil {
		if err = s.validateAccess(bias.state, readAccess); err != nil {
			return err
		}
	}
	if resOutStorage != nil {
		if s.leases[resOutStorage] == readAccess {
			resOutStorage.readers--
		}
		resOutStorage.writer = s
		s.leases[resOutStorage] = writeAccess
	}
	if s.leases[normOutStorage] == readAccess {
		normOutStorage.readers--
	}
	normOutStorage.writer = s
	s.leases[normOutStorage] = writeAccess
	for _, srcStorage := range [4]*tensorStorage{resStorage, xStorage, weightStorage, biasStorage} {
		if srcStorage != nil && s.leases[srcStorage] == 0 {
			srcStorage.readers++
			s.leases[srcStorage] = readAccess
		}
	}
	return nil
}

func (s *scopeState) acquireChannelScaleAddLayerNorm(residualOut, normOut, residual, x, scale, weight, bias *Tensor) (err error) {
	s.device.mutex.Lock()
	defer s.device.mutex.Unlock()

	var (
		normOutStorage = normOut.state.storage
		resStorage     = residual.state.storage
		xStorage       = x.state.storage
		scaleStorage   = scale.state.storage
		weightStorage  = weight.state.storage
		resOutStorage  *tensorStorage
		biasStorage    *tensorStorage
	)
	if residualOut != nil {
		resOutStorage = residualOut.state.storage
	}
	if bias != nil {
		biasStorage = bias.state.storage
	}
	if resOutStorage != nil && resOutStorage == normOutStorage {
		return fmt.Errorf("%w: destinations alias each other", ErrInvalid)
	}
	if normOutStorage == resStorage || normOutStorage == xStorage || normOutStorage == scaleStorage ||
		normOutStorage == weightStorage || (biasStorage != nil && normOutStorage == biasStorage) ||
		(resOutStorage != nil && (resOutStorage == xStorage || resOutStorage == scaleStorage || resOutStorage == weightStorage || (biasStorage != nil && resOutStorage == biasStorage))) {
		return fmt.Errorf("%w: destination aliases a source", ErrInvalid)
	}
	if residualOut != nil {
		if err = s.validateAccess(residualOut.state, writeAccess); err != nil {
			return err
		}
	}
	for _, t := range []*Tensor{normOut} {
		if err = s.validateAccess(t.state, writeAccess); err != nil {
			return err
		}
	}
	for _, t := range []*Tensor{residual, x, scale, weight} {
		if err = s.validateAccess(t.state, readAccess); err != nil {
			return err
		}
	}
	if bias != nil {
		if err = s.validateAccess(bias.state, readAccess); err != nil {
			return err
		}
	}
	if resOutStorage != nil {
		if s.leases[resOutStorage] == readAccess {
			resOutStorage.readers--
		}
		resOutStorage.writer = s
		s.leases[resOutStorage] = writeAccess
	}
	if s.leases[normOutStorage] == readAccess {
		normOutStorage.readers--
	}
	normOutStorage.writer = s
	s.leases[normOutStorage] = writeAccess
	for _, srcStorage := range [5]*tensorStorage{resStorage, xStorage, scaleStorage, weightStorage, biasStorage} {
		if srcStorage != nil && s.leases[srcStorage] == 0 {
			srcStorage.readers++
			s.leases[srcStorage] = readAccess
		}
	}
	return nil
}

func (s *scopeState) acquireInPlaceSources(destination *Tensor, inPlaceAllowed []*Tensor, readonlySources ...*Tensor) (err error) {
	s.device.mutex.Lock()
	defer s.device.mutex.Unlock()

	target := destination.state
	targetStorage := target.storage
	for _, ro := range readonlySources {
		if ro.state.storage == targetStorage {
			return fmt.Errorf("%w: destination aliases a source", ErrInvalid)
		}
	}
	if err = s.validateAccess(target, writeAccess); err != nil {
		return err
	}
	for _, src := range inPlaceAllowed {
		if err = s.validateAccess(src.state, readAccess); err != nil {
			return err
		}
	}
	for _, ro := range readonlySources {
		if err = s.validateAccess(ro.state, readAccess); err != nil {
			return err
		}
	}
	if s.leases[targetStorage] == readAccess {
		targetStorage.readers--
	}
	targetStorage.writer = s
	s.leases[targetStorage] = writeAccess
	for _, src := range inPlaceAllowed {
		st := src.state.storage
		if st != targetStorage && s.leases[st] == 0 {
			st.readers++
			s.leases[st] = readAccess
		}
	}
	for _, ro := range readonlySources {
		st := ro.state.storage
		if s.leases[st] == 0 {
			st.readers++
			s.leases[st] = readAccess
		}
	}
	return nil
}

func (s *scopeState) acquireLocked(destination *Tensor, sources ...*Tensor) (err error) {
	var target = destination.state
	if err = s.validateAccess(target, writeAccess); err != nil {
		return err
	}
	for _, source := range sources {
		if source.state.storage == target.storage {
			return fmt.Errorf("%w: destination aliases a source", ErrInvalid)
		}
		if err = s.validateAccess(source.state, readAccess); err != nil {
			return err
		}
	}

	var targetStorage = target.storage
	if s.leases[targetStorage] == readAccess {
		targetStorage.readers--
	}
	targetStorage.writer = s
	s.leases[targetStorage] = writeAccess
	for _, source := range sources {
		var sourceStorage = source.state.storage
		if s.leases[sourceStorage] == 0 {
			sourceStorage.readers++
			s.leases[sourceStorage] = readAccess
		}
	}
	return nil
}

func (s *scopeState) acquireMultiWriteLocked(destinations []*Tensor, sources ...*Tensor) (err error) {
	for i, destination := range destinations {
		var target = destination.state
		if err = s.validateAccess(target, writeAccess); err != nil {
			return err
		}
		for j := i + 1; j < len(destinations); j++ {
			if destinations[j].state.storage == target.storage {
				return fmt.Errorf("%w: destinations alias each other", ErrInvalid)
			}
		}
		for _, source := range sources {
			if source.state.storage == target.storage {
				return fmt.Errorf("%w: destination aliases a source", ErrInvalid)
			}
		}
	}
	for _, source := range sources {
		if err = s.validateAccess(source.state, readAccess); err != nil {
			return err
		}
	}
	for _, destination := range destinations {
		var targetStorage = destination.state.storage
		if s.leases[targetStorage] == readAccess {
			targetStorage.readers--
		}
		targetStorage.writer = s
		s.leases[targetStorage] = writeAccess
	}
	for _, source := range sources {
		var sourceStorage = source.state.storage
		if s.leases[sourceStorage] == 0 {
			sourceStorage.readers++
			s.leases[sourceStorage] = readAccess
		}
	}
	return nil
}

func (s *scopeState) validateAccess(t *tensorState, access tensorAccess) (err error) {
	var storage = t.storage
	if storage.device != s.device {
		return fmt.Errorf("%w: tensor belongs to another device", ErrInvalid)
	}
	if t.closed {
		return ErrClosed
	}
	if storage.hostAccess || (storage.writer != nil && storage.writer != s) {
		return ErrBusy
	}
	if access == writeAccess && (storage.readers > 1 || (storage.readers == 1 && s.leases[storage] != readAccess)) {
		return ErrBusy
	}
	if access == readAccess && !storage.initialized && storage.writer != s {
		return ErrUninitialized
	}
	return nil
}

func (s *scopeState) startWait() (completion *scopeCompletion) {
	if s.completion != nil {
		return s.completion
	}

	s.completionSlot.done = make(chan struct{})
	s.completionSlot.err = nil
	completion = &s.completionSlot
	s.completion = completion
	go completion.wait(s.commands)
	return completion
}

func (c *scopeCompletion) wait(commands commandBuffer) {
	c.err = commands.Wait()
	close(c.done)
}

// finish releases native scope references before dropping tensor leases. A
// discarded recording leaves previous contents intact.
func (s *scopeState) finish(status scopeStatus, commandErr error, observed bool) (err error) {
	err = commandErr
	var releaseErr = s.commands.Release()
	if releaseErr != nil {
		err = errors.Join(err, fmt.Errorf("gpu: release scope: %w", releaseErr))
	}
	s.commands = nil
	s.status = status
	s.result = err

	s.device.mutex.Lock()
	defer s.device.mutex.Unlock()
	for storage, access := range s.leases {
		if access == writeAccess {
			if status == scopeFinished {
				storage.initialized = commandErr == nil
			}
			storage.writer = nil
		} else {
			storage.readers--
		}
		storage.releaseIfIdle()
	}
	var ready = observed && err == nil
	for i := range s.kvAppendCount {
		s.kvAppendSlab[i].state.finish(ready)
	}
	for _, update := range s.kvAppends {
		update.finish(ready)
	}
	s.kvAppends = nil
	for i := range s.viewCount {
		var h *tensorHandle
		if i < viewChunkSize {
			h = &s.viewSlab[i]
		} else {
			var overflowIdx = i - viewChunkSize
			h = &s.viewChunks[overflowIdx/viewChunkSize][overflowIdx%viewChunkSize]
		}
		if !h.state.closed {
			h.state.closed = true
			h.state.storage.liveHandles--
			h.state.storage.releaseIfIdle()
		}
		h.state.storage = nil
		h.state.shape = nil
		h.state.shapeBuf = [inlineTensorShapeRank]int64{}
		h.state.scopeOwned = false
		h.tensor.state = nil
	}
	s.viewCount = 0
	for i, chunk := range s.viewChunks {
		if len(s.device.viewChunksPool) < maxPooledViewChunks {
			s.device.viewChunksPool = append(s.device.viewChunksPool, chunk)
		}
		s.viewChunks[i] = nil
	}
	s.viewChunks = s.viewChunks[:0]
	if s.leases != nil {
		clear(s.leases)
		if len(s.device.leaseMapsPool) < maxPooledLeaseMaps {
			s.device.leaseMapsPool = append(s.device.leaseMapsPool, s.leases)
		}
		s.leases = nil
	}
	return err
}
