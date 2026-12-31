//go:build darwin && cgo && metal && !purego

package device

/*
#cgo LDFLAGS: -framework Foundation -framework Metal
#include <stdlib.h>
#include "metal_backend.h"
*/
import "C"

import (
	"errors"
	"fmt"
	"runtime"
	"unsafe"
)

type metalBackend struct{}

func newPlatformBackend() (runtimeBackend backend) {
	runtimeBackend = &metalBackend{}
	return runtimeBackend
}

func (m *metalBackend) available() (available bool, err error) {
	var status C.int

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_runtime_available()
	switch status {
	case C.NNMetalStatusSuccess:
		return true, nil
	case C.NNMetalStatusUnavailable:
		return false, nil
	default:
		err = m.lastError("initialize Metal runtime")
		return false, err
	}
}

func (m *metalBackend) maxBufferLength() (bytes uint64) {
	return uint64(C.nn_metal_max_buffer_length())
}

func (m *metalBackend) deviceName() string {
	var buf [256]C.char
	n := C.nn_metal_device_name(&buf[0], C.uint64_t(len(buf)))
	if n == 0 {
		return ""
	}
	return C.GoStringN(&buf[0], C.int(n))
}

func (m *metalBackend) hasUnifiedMemory() bool {
	return C.nn_metal_has_unified_memory() != 0
}

func (m *metalBackend) maxThreadgroupMemoryLength() uint32 {
	return uint32(C.nn_metal_max_threadgroup_memory_length())
}

func (m *metalBackend) newBuffer(bytes uint64) (handle any, err error) {
	var buffer C.NNMetalBuffer

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	buffer = C.nn_metal_buffer_new(C.uint64_t(bytes))
	if buffer == nil {
		err = m.lastError("allocate Metal buffer")
		return nil, err
	}

	handle = unsafe.Pointer(buffer)
	return handle, nil
}

func (m *metalBackend) upload(handle any, values []float32) (err error) {
	var (
		buffer C.NNMetalBuffer
		status C.int
	)

	if buffer, err = m.bufferHandle(handle); err != nil {
		return err
	}
	if len(values) == 0 {
		err = errors.New("metal: upload buffer: values are empty")
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_buffer_upload(
		buffer,
		(*C.float)(unsafe.Pointer(&values[0])),
		C.uint64_t(len(values)),
	)
	if status != C.NNMetalStatusSuccess {
		err = m.lastError("upload Metal buffer")
		return err
	}

	return nil
}

func (m *metalBackend) download(handle any, values []float32) (err error) {
	var (
		buffer C.NNMetalBuffer
		status C.int
	)

	if buffer, err = m.bufferHandle(handle); err != nil {
		return err
	}
	if len(values) == 0 {
		err = errors.New("metal: download buffer: destination is empty")
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_buffer_download(
		buffer,
		(*C.float)(unsafe.Pointer(&values[0])),
		C.uint64_t(len(values)),
	)
	if status != C.NNMetalStatusSuccess {
		err = m.lastError("download Metal buffer")
		return err
	}

	return nil
}

func (m *metalBackend) uploadBytes(handle any, values []byte) (err error) {
	var (
		buffer C.NNMetalBuffer
		status C.int
	)

	if buffer, err = m.bufferHandle(handle); err != nil {
		return err
	}
	if len(values) == 0 {
		err = errors.New("metal: upload buffer bytes: values are empty")
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_buffer_upload_bytes(
		buffer,
		unsafe.Pointer(&values[0]),
		C.uint64_t(len(values)),
	)
	if status != C.NNMetalStatusSuccess {
		err = m.lastError("upload Metal buffer bytes")
		return err
	}

	return nil
}

func (m *metalBackend) downloadBytes(handle any, values []byte) (err error) {
	var (
		buffer C.NNMetalBuffer
		status C.int
	)

	if buffer, err = m.bufferHandle(handle); err != nil {
		return err
	}
	if len(values) == 0 {
		err = errors.New("metal: download buffer bytes: destination is empty")
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_buffer_download_bytes(
		buffer,
		unsafe.Pointer(&values[0]),
		C.uint64_t(len(values)),
	)
	if status != C.NNMetalStatusSuccess {
		err = m.lastError("download Metal buffer bytes")
		return err
	}

	return nil
}

func (m *metalBackend) uploadUint16(handle any, values []uint16) (err error) {
	var (
		buffer C.NNMetalBuffer
		status C.int
	)

	if buffer, err = m.bufferHandle(handle); err != nil {
		return err
	}
	if len(values) == 0 {
		err = errors.New("metal: upload uint16 buffer: values are empty")
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_buffer_upload_bytes(
		buffer,
		unsafe.Pointer(&values[0]),
		C.uint64_t(len(values))*2,
	)
	if status != C.NNMetalStatusSuccess {
		err = m.lastError("upload Metal uint16 buffer")
		return err
	}

	return nil
}

func (m *metalBackend) downloadUint16(handle any, values []uint16) (err error) {
	var (
		buffer C.NNMetalBuffer
		status C.int
	)

	if buffer, err = m.bufferHandle(handle); err != nil {
		return err
	}
	if len(values) == 0 {
		err = errors.New("metal: download uint16 buffer: destination is empty")
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_buffer_download_bytes(
		buffer,
		unsafe.Pointer(&values[0]),
		C.uint64_t(len(values))*2,
	)
	if status != C.NNMetalStatusSuccess {
		err = m.lastError("download Metal uint16 buffer")
		return err
	}

	return nil
}

func (m *metalBackend) releaseBuffer(handle any) {
	var (
		buffer C.NNMetalBuffer
		err    error
	)

	if buffer, err = m.bufferHandle(handle); err != nil {
		return
	}

	C.nn_metal_buffer_release(buffer)
}

func (m *metalBackend) newScope() (handle any, err error) {
	var scope C.NNMetalScope

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	scope = C.nn_metal_scope_new()
	if scope == nil {
		err = m.lastError("create Metal command scope")
		return nil, err
	}

	handle = unsafe.Pointer(scope)
	return handle, nil
}

func (m *metalBackend) encodeCopy(scope, source, destination any, bytes uint64) (err error) {
	var (
		scopeHandle       C.NNMetalScope
		sourceHandle      C.NNMetalBuffer
		destinationHandle C.NNMetalBuffer
		status            C.int
	)

	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if sourceHandle, err = m.bufferHandle(source); err != nil {
		return err
	}
	if destinationHandle, err = m.bufferHandle(destination); err != nil {
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_copy(
		scopeHandle,
		sourceHandle,
		destinationHandle,
		C.uint64_t(bytes),
	)
	if status != C.NNMetalStatusSuccess {
		err = m.lastError("encode Metal buffer copy")
		return err
	}

	return nil
}

func (m *metalBackend) encodeGatherRows(scope, source, destination any, rowBytes uint64, rows []int64) (err error) {
	var (
		scopeHandle       C.NNMetalScope
		sourceHandle      C.NNMetalBuffer
		destinationHandle C.NNMetalBuffer
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if sourceHandle, err = m.bufferHandle(source); err != nil {
		return err
	}
	if destinationHandle, err = m.bufferHandle(destination); err != nil {
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	var status = C.nn_metal_scope_encode_gather_rows(scopeHandle, sourceHandle, destinationHandle,
		C.uint64_t(rowBytes), (*C.int64_t)(unsafe.Pointer(unsafe.SliceData(rows))), C.uint64_t(len(rows)))
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal row gather")
	}
	return nil
}

func (m *metalBackend) encodeGatherRowsMixed(scope, source, destination any, columns uint64, rows []int64, sourceDType uint32) (err error) {
	var (
		scopeHandle       C.NNMetalScope
		sourceHandle      C.NNMetalBuffer
		destinationHandle C.NNMetalBuffer
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if sourceHandle, err = m.bufferHandle(source); err != nil {
		return err
	}
	if destinationHandle, err = m.bufferHandle(destination); err != nil {
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	var status = C.nn_metal_scope_encode_gather_rows_mixed(scopeHandle, sourceHandle, destinationHandle,
		C.uint64_t(columns), (*C.int64_t)(unsafe.Pointer(unsafe.SliceData(rows))), C.uint64_t(len(rows)), C.uint32_t(sourceDType))
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal mixed row gather")
	}
	return nil
}

func (m *metalBackend) encodeFill(scope, buffer any, value float32, count uint64) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		bufferHandle C.NNMetalBuffer
		status       C.int
	)

	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if bufferHandle, err = m.bufferHandle(buffer); err != nil {
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_fill(
		scopeHandle,
		bufferHandle,
		C.float(value),
		C.uint64_t(count),
	)
	if status != C.NNMetalStatusSuccess {
		err = m.lastError("encode Metal buffer fill")
		return err
	}

	return nil
}

func (m *metalBackend) encodeFillFloat16(scope, buffer any, value float32, count uint64) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		bufferHandle C.NNMetalBuffer
		status       C.int
	)

	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if bufferHandle, err = m.bufferHandle(buffer); err != nil {
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_fill_f16(
		scopeHandle,
		bufferHandle,
		C.float(value),
		C.uint64_t(count),
	)
	if status != C.NNMetalStatusSuccess {
		err = m.lastError("encode Metal buffer fill float16")
		return err
	}

	return nil
}

func (m *metalBackend) encodeElementwise(scope, left, right, result any, count uint32, operation ElementwiseOperation) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		leftHandle   C.NNMetalBuffer
		rightHandle  C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		status       C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if leftHandle, err = m.bufferHandle(left); err != nil {
		return err
	}
	if right != nil {
		if rightHandle, err = m.bufferHandle(right); err != nil {
			return err
		}
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_tensor_elementwise(scopeHandle, leftHandle, rightHandle, resultHandle,
		C.uint32_t(count), C.uint32_t(operation))
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor elementwise operation")
	}
	return nil
}

func (m *metalBackend) encodeElementwiseFloat16(scope, left, right, result any, count uint32, operation ElementwiseOperation) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		leftHandle   C.NNMetalBuffer
		rightHandle  C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		status       C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if leftHandle, err = m.bufferHandle(left); err != nil {
		return err
	}
	if right != nil {
		if rightHandle, err = m.bufferHandle(right); err != nil {
			return err
		}
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_tensor_elementwise_f16(scopeHandle, leftHandle, rightHandle, resultHandle,
		C.uint32_t(count), C.uint32_t(operation))
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor elementwise float16 operation")
	}
	return nil
}

func (m *metalBackend) encodeTensorSwiGLUSplit(scope, packedGateUp, result any, rows, hiddenDim uint32, isFloat16 bool) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		packedHandle C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		flag         C.uint32_t
		status       C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if packedHandle, err = m.bufferHandle(packedGateUp); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}
	if isFloat16 {
		flag = 1
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_tensor_swiglu_split(
		scopeHandle,
		packedHandle,
		resultHandle,
		C.uint32_t(rows),
		C.uint32_t(hiddenDim),
		flag,
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor SwiGLU split")
	}
	return nil
}

func (m *metalBackend) encodeTensorCast(scope, input, result any, count, srcDType, dstDType uint32) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		inputHandle  C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		status       C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if inputHandle, err = m.bufferHandle(input); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_tensor_cast(
		scopeHandle,
		inputHandle,
		resultHandle,
		C.uint32_t(count),
		C.uint32_t(srcDType),
		C.uint32_t(dstDType),
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor cast")
	}
	return nil
}

func (m *metalBackend) encodeTensorClip(scope, input, result any, minVal, maxVal float32, count uint32) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		inputHandle  C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		status       C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if inputHandle, err = m.bufferHandle(input); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_tensor_clip(
		scopeHandle,
		inputHandle,
		resultHandle,
		C.float(minVal),
		C.float(maxVal),
		C.uint32_t(count),
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor clip")
	}
	return nil
}

func (m *metalBackend) encodeTensorClipFloat16(scope, input, result any, minVal, maxVal float32, count uint32) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		inputHandle  C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		status       C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if inputHandle, err = m.bufferHandle(input); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_tensor_clip_f16(
		scopeHandle,
		inputHandle,
		resultHandle,
		C.float(minVal),
		C.float(maxVal),
		C.uint32_t(count),
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor clip float16")
	}
	return nil
}

func (m *metalBackend) encodeTensorLeakyReLU(scope, input, result any, alpha float32, count uint32) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		inputHandle  C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		status       C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if inputHandle, err = m.bufferHandle(input); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_tensor_leaky_relu(
		scopeHandle,
		inputHandle,
		resultHandle,
		C.float(alpha),
		C.uint32_t(count),
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor leaky relu")
	}
	return nil
}

func (m *metalBackend) encodeTensorLeakyReLUFloat16(scope, input, result any, alpha float32, count uint32) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		inputHandle  C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		status       C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if inputHandle, err = m.bufferHandle(input); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_tensor_leaky_relu_f16(
		scopeHandle,
		inputHandle,
		resultHandle,
		C.float(alpha),
		C.uint32_t(count),
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor leaky relu float16")
	}
	return nil
}

func (m *metalBackend) encodeTensorQuantizeDequantize(scope, input, result any, scale, zeroPoint, qMin, qMax float32, count uint32) (err error) {
	return m.encodeTensorQuantizeDequantizeCommon(scope, input, result, scale, zeroPoint, qMin, qMax, count, false)
}

func (m *metalBackend) encodeTensorQuantizeDequantizeFloat16(scope, input, result any, scale, zeroPoint, qMin, qMax float32, count uint32) (err error) {
	return m.encodeTensorQuantizeDequantizeCommon(scope, input, result, scale, zeroPoint, qMin, qMax, count, true)
}

func (m *metalBackend) encodeTensorDynamicQuantize(scope, input, shiftedDst, scaleOut any, count uint32, dstFloat16 bool) (err error) {
	var (
		scopeHandle   C.NNMetalScope
		inputHandle   C.NNMetalBuffer
		shiftedHandle C.NNMetalBuffer
		scaleHandle   C.NNMetalBuffer
		dstF16Flag    C.uint32_t
		status        C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if inputHandle, err = m.bufferHandle(input); err != nil {
		return err
	}
	if shiftedHandle, err = m.bufferHandle(shiftedDst); err != nil {
		return err
	}
	if scaleHandle, err = m.bufferHandle(scaleOut); err != nil {
		return err
	}
	if dstFloat16 {
		dstF16Flag = 1
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_tensor_dynamic_quantize(
		scopeHandle,
		inputHandle,
		shiftedHandle,
		scaleHandle,
		C.uint32_t(count),
		dstF16Flag,
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor dynamic quantize")
	}
	return nil
}

func (m *metalBackend) encodeTensorQuantizeDequantizeCommon(scope, input, result any, scale, zeroPoint, qMin, qMax float32, count uint32, isFloat16 bool) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		inputHandle  C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		status       C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if inputHandle, err = m.bufferHandle(input); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if isFloat16 {
		status = C.nn_metal_scope_encode_tensor_quantize_dequantize_f16(
			scopeHandle,
			inputHandle,
			resultHandle,
			C.float(scale),
			C.float(zeroPoint),
			C.float(qMin),
			C.float(qMax),
			C.uint32_t(count),
		)
	} else {
		status = C.nn_metal_scope_encode_tensor_quantize_dequantize(
			scopeHandle,
			inputHandle,
			resultHandle,
			C.float(scale),
			C.float(zeroPoint),
			C.float(qMin),
			C.float(qMax),
			C.uint32_t(count),
		)
	}
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor quantize dequantize")
	}
	return nil
}

func (m *metalBackend) encodeTensorScale(scope, input, result any, scale float32, count uint32) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		inputHandle  C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		status       C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if inputHandle, err = m.bufferHandle(input); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_tensor_scale(
		scopeHandle,
		inputHandle,
		resultHandle,
		C.float(scale),
		C.uint32_t(count),
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor scale")
	}
	return nil
}

func (m *metalBackend) encodeTensorScaleFloat16(scope, input, result any, scale float32, count uint32) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		inputHandle  C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		status       C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if inputHandle, err = m.bufferHandle(input); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_tensor_scale_f16(
		scopeHandle,
		inputHandle,
		resultHandle,
		C.float(scale),
		C.uint32_t(count),
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor scale float16")
	}
	return nil
}

func (m *metalBackend) encodeTensorResizeNearest2D(scope, input, result any, outer, inH, inW, outH, outW uint32) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		inputHandle  C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		status       C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if inputHandle, err = m.bufferHandle(input); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_tensor_resize_nearest_2d(
		scopeHandle,
		inputHandle,
		resultHandle,
		C.uint32_t(outer),
		C.uint32_t(inH),
		C.uint32_t(inW),
		C.uint32_t(outH),
		C.uint32_t(outW),
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor resize nearest 2d")
	}
	return nil
}

func (m *metalBackend) encodeTensorResizeNearest2DFloat16(scope, input, result any, outer, inH, inW, outH, outW uint32) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		inputHandle  C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		status       C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if inputHandle, err = m.bufferHandle(input); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_tensor_resize_nearest_2d_f16(
		scopeHandle,
		inputHandle,
		resultHandle,
		C.uint32_t(outer),
		C.uint32_t(inH),
		C.uint32_t(inW),
		C.uint32_t(outH),
		C.uint32_t(outW),
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor resize nearest 2d float16")
	}
	return nil
}

func (m *metalBackend) encodeTensorResizeBilinear2D(scope, input, result any, spec Resize2DSpec) (err error) {
	return m.encodeTensorResize2DCommon(scope, input, result, spec, false)
}

func (m *metalBackend) encodeTensorResizeBicubic2D(scope, input, result any, spec Resize2DSpec) (err error) {
	return m.encodeTensorResize2DCommon(scope, input, result, spec, true)
}

func (m *metalBackend) encodeTensorResize2DCommon(scope, input, result any, spec Resize2DSpec, isBicubic bool) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		inputHandle  C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		params       C.NNMetalResize2DParams
		f16Flag      C.uint32_t
		status       C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if inputHandle, err = m.bufferHandle(input); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}

	params.outer = C.uint32_t(spec.Outer)
	params.inH = C.uint32_t(spec.InH)
	params.inW = C.uint32_t(spec.InW)
	params.outH = C.uint32_t(spec.OutH)
	params.outW = C.uint32_t(spec.OutW)
	params.count = C.uint32_t(uint64(spec.Outer) * uint64(spec.OutH) * uint64(spec.OutW))
	if spec.AlignCorners {
		params.alignCorners = 1
	}
	params.cubicCoeffA = C.float(spec.CubicCoeffA)
	if spec.ExcludeOutside {
		params.excludeOutside = 1
	}
	if spec.Float16 {
		f16Flag = 1
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if isBicubic {
		status = C.nn_metal_scope_encode_tensor_resize_bicubic_2d(scopeHandle, inputHandle, resultHandle, params, f16Flag)
	} else {
		status = C.nn_metal_scope_encode_tensor_resize_bilinear_2d(scopeHandle, inputHandle, resultHandle, params, f16Flag)
	}
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor resize 2d")
	}
	return nil
}

func (m *metalBackend) encodeTensorBroadcast(scope, left, right, result any, operation BroadcastOperation, spec BroadcastSpec) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		leftHandle   C.NNMetalBuffer
		rightHandle  C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		params       C.NNMetalBroadcastParams
		status       C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if leftHandle, err = m.bufferHandle(left); err != nil {
		return err
	}
	if rightHandle, err = m.bufferHandle(right); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}

	params.op = C.uint32_t(operation)
	params.rank = C.uint32_t(spec.Rank)
	params.count = C.uint32_t(spec.Count)
	for i := range 6 {
		params.dims[i] = C.uint32_t(spec.Dims[i])
		params.outStrides[i] = C.uint32_t(spec.OutStrides[i])
		params.leftStrides[i] = C.uint32_t(spec.LeftStrides[i])
		params.rightStrides[i] = C.uint32_t(spec.RightStrides[i])
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if spec.Int32 {
		status = C.nn_metal_scope_encode_tensor_broadcast_i32(scopeHandle, leftHandle, rightHandle, resultHandle, params)
	} else if spec.OutInt32 {
		if spec.Float16 {
			status = C.nn_metal_scope_encode_tensor_broadcast_cmp_f16_i32(scopeHandle, leftHandle, rightHandle, resultHandle, params)
		} else {
			status = C.nn_metal_scope_encode_tensor_broadcast_cmp_f32_i32(scopeHandle, leftHandle, rightHandle, resultHandle, params)
		}
	} else if spec.Float16 {
		status = C.nn_metal_scope_encode_tensor_broadcast_f16(scopeHandle, leftHandle, rightHandle, resultHandle, params)
	} else {
		status = C.nn_metal_scope_encode_tensor_broadcast(scopeHandle, leftHandle, rightHandle, resultHandle, params)
	}
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor broadcast")
	}
	return nil
}

func (m *metalBackend) encodeTensorLogicalNot(scope, input, result any, count uint32) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		inputHandle  C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		status       C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if inputHandle, err = m.bufferHandle(input); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_tensor_logical_not_i32(scopeHandle, inputHandle, resultHandle, C.uint32_t(count))
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor logical not")
	}
	return nil
}

func (m *metalBackend) encodeTensorSoftmax(scope, input, result any, outer, axisSize, inner uint32) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		inputHandle  C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		status       C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if inputHandle, err = m.bufferHandle(input); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_tensor_softmax(
		scopeHandle,
		inputHandle,
		resultHandle,
		C.uint32_t(outer),
		C.uint32_t(axisSize),
		C.uint32_t(inner),
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor softmax")
	}
	return nil
}

func (m *metalBackend) encodeTensorSoftmaxFloat16(scope, input, result any, outer, axisSize, inner uint32) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		inputHandle  C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		status       C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if inputHandle, err = m.bufferHandle(input); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_tensor_softmax_f16(
		scopeHandle,
		inputHandle,
		resultHandle,
		C.uint32_t(outer),
		C.uint32_t(axisSize),
		C.uint32_t(inner),
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor softmax float16")
	}
	return nil
}

func (m *metalBackend) encodeTensorReduceSum(scope, input, result any, outer, axisSize, inner uint32, float16 bool) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		inputHandle  C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		isFloat16    C.uint32_t
		status       C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if inputHandle, err = m.bufferHandle(input); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}
	if float16 {
		isFloat16 = 1
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_tensor_reduce_sum(
		scopeHandle,
		inputHandle,
		resultHandle,
		C.uint32_t(outer),
		C.uint32_t(axisSize),
		C.uint32_t(inner),
		isFloat16,
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor reduce sum")
	}
	return nil
}

func (m *metalBackend) encodeTensorReduceSumInt32(scope, input, result any, outer, axisSize, inner uint32) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		inputHandle  C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		status       C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if inputHandle, err = m.bufferHandle(input); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_tensor_reduce_sum_i32(
		scopeHandle,
		inputHandle,
		resultHandle,
		C.uint32_t(outer),
		C.uint32_t(axisSize),
		C.uint32_t(inner),
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor reduce sum i32")
	}
	return nil
}

func (m *metalBackend) encodeTensorReduceMinMax(scope, input, result any, outer, axisSize, inner uint32, isMin, float16 bool) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		inputHandle  C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		minFlag      C.uint32_t
		isFloat16    C.uint32_t
		status       C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if inputHandle, err = m.bufferHandle(input); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}
	if isMin {
		minFlag = 1
	}
	if float16 {
		isFloat16 = 1
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_tensor_reduce_minmax(
		scopeHandle,
		inputHandle,
		resultHandle,
		C.uint32_t(outer),
		C.uint32_t(axisSize),
		C.uint32_t(inner),
		minFlag,
		isFloat16,
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor reduce minmax")
	}
	return nil
}

func (m *metalBackend) encodeTensorGridSample2D(scope, input, grid, result any, spec GridSample2DSpec) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		inputHandle  C.NNMetalBuffer
		gridHandle   C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		params       C.NNMetalGridSample2DParams
		isFloat16    C.uint32_t
		status       C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if inputHandle, err = m.bufferHandle(input); err != nil {
		return err
	}
	if gridHandle, err = m.bufferHandle(grid); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}
	params.batch = C.uint32_t(spec.Batch)
	params.channels = C.uint32_t(spec.Channels)
	params.inH = C.uint32_t(spec.InH)
	params.inW = C.uint32_t(spec.InW)
	params.outH = C.uint32_t(spec.OutH)
	params.outW = C.uint32_t(spec.OutW)
	params.mode = C.uint32_t(spec.Mode)
	params.paddingMode = C.uint32_t(spec.PaddingMode)
	if spec.AlignCorners {
		params.alignCorners = 1
	}
	if spec.Float16 {
		isFloat16 = 1
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_tensor_grid_sample_2d(
		scopeHandle,
		inputHandle,
		gridHandle,
		resultHandle,
		params,
		isFloat16,
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor grid sample 2d")
	}
	return nil
}

func (m *metalBackend) encodeTensorTopK(scope, input, valuesOut, indicesOut any, spec TopKSpec) (err error) {
	var (
		scopeHandle   C.NNMetalScope
		inputHandle   C.NNMetalBuffer
		valuesHandle  C.NNMetalBuffer
		indicesHandle C.NNMetalBuffer
		largestFlag   C.uint32_t
		isFloat16     C.uint32_t
		status        C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if inputHandle, err = m.bufferHandle(input); err != nil {
		return err
	}
	if valuesHandle, err = m.bufferHandle(valuesOut); err != nil {
		return err
	}
	if indicesHandle, err = m.bufferHandle(indicesOut); err != nil {
		return err
	}
	if spec.Largest {
		largestFlag = 1
	}
	if spec.Float16 {
		isFloat16 = 1
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_tensor_topk(
		scopeHandle,
		inputHandle,
		valuesHandle,
		indicesHandle,
		C.uint32_t(spec.Outer),
		C.uint32_t(spec.AxisSize),
		C.uint32_t(spec.Inner),
		C.uint32_t(spec.K),
		largestFlag,
		isFloat16,
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor topk")
	}
	return nil
}

func (m *metalBackend) encodeTensorGatherElements(scope, data, indices, result any, spec GatherElementsSpec) (err error) {
	var (
		scopeHandle   C.NNMetalScope
		dataHandle    C.NNMetalBuffer
		indicesHandle C.NNMetalBuffer
		resultHandle  C.NNMetalBuffer
		params        C.NNMetalGatherElementsParams
		matchingFlag  C.uint32_t
		status        C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if dataHandle, err = m.bufferHandle(data); err != nil {
		return err
	}
	if indicesHandle, err = m.bufferHandle(indices); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}
	params.rank = C.uint32_t(spec.Rank)
	params.axis = C.uint32_t(spec.Axis)
	params.count = C.uint32_t(spec.Count)
	params.dataAxisDim = C.uint32_t(spec.DataAxisDim)
	for i := range GatherElementsMaxRank {
		params.dataStrides[i] = C.uint32_t(spec.DataStrides[i])
		params.outStrides[i] = C.uint32_t(spec.OutStrides[i])
	}
	params.outer = C.uint32_t(spec.Outer)
	params.outAxisDim = C.uint32_t(spec.OutAxisDim)
	params.inner = C.uint32_t(spec.Inner)
	if spec.MatchingNonAxisDims {
		matchingFlag = 1
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_tensor_gather_elements(
		scopeHandle,
		dataHandle,
		indicesHandle,
		resultHandle,
		params,
		matchingFlag,
		C.uint32_t(spec.ElemBytes),
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor gather elements")
	}
	return nil
}

func (m *metalBackend) encodeTensorTile(scope, input, result any, spec TileSpec) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		inputHandle  C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		params       C.NNMetalTileParams
		status       C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if inputHandle, err = m.bufferHandle(input); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}
	params.rank = C.uint32_t(spec.Rank)
	params.count = C.uint32_t(spec.Count)
	for i := range TileMaxRank {
		params.inDims[i] = C.uint32_t(spec.InDims[i])
		params.inStrides[i] = C.uint32_t(spec.InStrides[i])
		params.outStrides[i] = C.uint32_t(spec.OutStrides[i])
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_tensor_tile(
		scopeHandle,
		inputHandle,
		resultHandle,
		params,
		C.uint32_t(spec.ElemBytes),
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor tile")
	}
	return nil
}

func (m *metalBackend) encodeTensorPad(scope, input, result any, spec PadSpec) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		inputHandle  C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		params       C.NNMetalPadParams
		isFloat16    C.uint32_t
		status       C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if inputHandle, err = m.bufferHandle(input); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}
	params.rank = C.uint32_t(spec.Rank)
	params.count = C.uint32_t(spec.Count)
	params.mode = C.uint32_t(spec.Mode)
	params.constantValue = C.float(spec.ConstantValue)
	for i := range PadMaxRank {
		params.inDims[i] = C.uint32_t(spec.InDims[i])
		params.outDims[i] = C.uint32_t(spec.OutDims[i])
		params.inStrides[i] = C.uint32_t(spec.InStrides[i])
		params.outStrides[i] = C.uint32_t(spec.OutStrides[i])
		params.padBegin[i] = C.int32_t(spec.PadBegin[i])
	}
	if spec.Float16 {
		isFloat16 = 1
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_tensor_pad(
		scopeHandle,
		inputHandle,
		resultHandle,
		params,
		isFloat16,
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor pad")
	}
	return nil
}

func (m *metalBackend) encodeTensorSliceAxis(scope, input, result any, spec SliceAxisSpec) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		inputHandle  C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		params       C.NNMetalSliceAxisParams
		status       C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if inputHandle, err = m.bufferHandle(input); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}
	params.outer = C.uint32_t(spec.Outer)
	params.inAxis = C.uint32_t(spec.InAxis)
	params.outAxis = C.uint32_t(spec.OutAxis)
	params.inner = C.uint32_t(spec.Inner)
	params.start = C.int32_t(spec.Start)
	params.step = C.int32_t(spec.Step)

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_tensor_slice_axis(
		scopeHandle,
		inputHandle,
		resultHandle,
		params,
		C.uint32_t(spec.ElemBytes),
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor slice axis")
	}
	return nil
}

func (m *metalBackend) encodeTensorWhere(scope, condition, x, y, result any, spec WhereSpec) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		condHandle   C.NNMetalBuffer
		xHandle      C.NNMetalBuffer
		yHandle      C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		params       C.NNMetalWhereParams
		status       C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if condHandle, err = m.bufferHandle(condition); err != nil {
		return err
	}
	if xHandle, err = m.bufferHandle(x); err != nil {
		return err
	}
	if yHandle, err = m.bufferHandle(y); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}
	params.rank = C.uint32_t(spec.Rank)
	params.count = C.uint32_t(spec.Count)
	for i := range 6 {
		params.dims[i] = C.uint32_t(spec.Dims[i])
		params.outStrides[i] = C.uint32_t(spec.OutStrides[i])
		params.condStrides[i] = C.uint32_t(spec.CondStrides[i])
		params.xStrides[i] = C.uint32_t(spec.XStrides[i])
		params.yStrides[i] = C.uint32_t(spec.YStrides[i])
	}
	var (
		dataDType C.uint32_t
		condInt32 C.uint32_t
	)
	if spec.Int32 {
		dataDType = 2
	} else if spec.Float16 {
		dataDType = 1
	}
	if spec.CondInt32 {
		condInt32 = 1
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_tensor_where_typed(
		scopeHandle,
		condHandle,
		xHandle,
		yHandle,
		resultHandle,
		params,
		dataDType,
		condInt32,
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor where")
	}
	return nil
}

func (m *metalBackend) encodeTensorLayerNorm(scope, input, weight, bias, result any, rows, width uint32, epsilon float32, weightDType, biasDType uint32) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		inputHandle  C.NNMetalBuffer
		weightHandle C.NNMetalBuffer
		biasHandle   C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		status       C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if inputHandle, err = m.bufferHandle(input); err != nil {
		return err
	}
	if weightHandle, err = m.bufferHandle(weight); err != nil {
		return err
	}
	if bias != nil {
		if biasHandle, err = m.bufferHandle(bias); err != nil {
			return err
		}
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_tensor_layernorm(
		scopeHandle,
		inputHandle,
		weightHandle,
		biasHandle,
		resultHandle,
		C.uint32_t(rows),
		C.uint32_t(width),
		C.float(epsilon),
		C.uint32_t(weightDType),
		C.uint32_t(biasDType),
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor LayerNorm")
	}
	return nil
}

func (m *metalBackend) encodeTensorLayerNormFloat16(scope, input, weight, bias, result any, rows, width uint32, epsilon float32, weightDType, biasDType uint32) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		inputHandle  C.NNMetalBuffer
		weightHandle C.NNMetalBuffer
		biasHandle   C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		status       C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if inputHandle, err = m.bufferHandle(input); err != nil {
		return err
	}
	if weightHandle, err = m.bufferHandle(weight); err != nil {
		return err
	}
	if bias != nil {
		if biasHandle, err = m.bufferHandle(bias); err != nil {
			return err
		}
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_tensor_layernorm_f16(
		scopeHandle,
		inputHandle,
		weightHandle,
		biasHandle,
		resultHandle,
		C.uint32_t(rows),
		C.uint32_t(width),
		C.float(epsilon),
		C.uint32_t(weightDType),
		C.uint32_t(biasDType),
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor LayerNorm float16")
	}
	return nil
}

func (m *metalBackend) encodeTensorLayerNormChannelFirst(scope, input, weight, bias, result any, batch, channels, spatial uint32, epsilon float32, weightDType, biasDType uint32, isFloat16 bool) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		inputHandle  C.NNMetalBuffer
		weightHandle C.NNMetalBuffer
		biasHandle   C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		f16Flag      C.uint32_t
		status       C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if inputHandle, err = m.bufferHandle(input); err != nil {
		return err
	}
	if weightHandle, err = m.bufferHandle(weight); err != nil {
		return err
	}
	if bias != nil {
		if biasHandle, err = m.bufferHandle(bias); err != nil {
			return err
		}
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}
	if isFloat16 {
		f16Flag = 1
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_tensor_layernorm_channel_first(
		scopeHandle,
		inputHandle,
		weightHandle,
		biasHandle,
		resultHandle,
		C.uint32_t(batch),
		C.uint32_t(channels),
		C.uint32_t(spatial),
		C.float(epsilon),
		C.uint32_t(weightDType),
		C.uint32_t(biasDType),
		f16Flag,
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor LayerNorm channel-first")
	}
	return nil
}

func (m *metalBackend) encodeTensorAddRMSNorm(scope, residualOut, normOut, residual, x, weight any, rows, width uint32, epsilon float32, weightDType uint32, isFloat16 bool) (err error) {
	var (
		scopeHandle   C.NNMetalScope
		resOutHandle  C.NNMetalBuffer
		normOutHandle C.NNMetalBuffer
		resHandle     C.NNMetalBuffer
		xHandle       C.NNMetalBuffer
		weightHandle  C.NNMetalBuffer
		f16Flag       C.uint32_t
		status        C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if resOutHandle, err = m.bufferHandle(residualOut); err != nil {
		return err
	}
	if normOutHandle, err = m.bufferHandle(normOut); err != nil {
		return err
	}
	if resHandle, err = m.bufferHandle(residual); err != nil {
		return err
	}
	if xHandle, err = m.bufferHandle(x); err != nil {
		return err
	}
	if weightHandle, err = m.bufferHandle(weight); err != nil {
		return err
	}
	if isFloat16 {
		f16Flag = 1
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_tensor_add_rmsnorm(
		scopeHandle,
		resOutHandle,
		normOutHandle,
		resHandle,
		xHandle,
		weightHandle,
		C.uint32_t(rows),
		C.uint32_t(width),
		C.float(epsilon),
		C.uint32_t(weightDType),
		f16Flag,
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor AddRMSNorm")
	}
	return nil
}

func (m *metalBackend) encodeTensorAddLayerNorm(scope, residualOut, normOut, residual, x, weight, bias any, rows, width uint32, epsilon float32, weightDType, biasDType uint32, isFloat16 bool) (err error) {
	var (
		scopeHandle   C.NNMetalScope
		resOutHandle  C.NNMetalBuffer
		normOutHandle C.NNMetalBuffer
		resHandle     C.NNMetalBuffer
		xHandle       C.NNMetalBuffer
		weightHandle  C.NNMetalBuffer
		biasHandle    C.NNMetalBuffer
		f16Flag       C.uint32_t
		status        C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if residualOut != nil {
		if resOutHandle, err = m.bufferHandle(residualOut); err != nil {
			return err
		}
	}
	if normOutHandle, err = m.bufferHandle(normOut); err != nil {
		return err
	}
	if resHandle, err = m.bufferHandle(residual); err != nil {
		return err
	}
	if xHandle, err = m.bufferHandle(x); err != nil {
		return err
	}
	if weightHandle, err = m.bufferHandle(weight); err != nil {
		return err
	}
	if bias != nil {
		if biasHandle, err = m.bufferHandle(bias); err != nil {
			return err
		}
	}
	if isFloat16 {
		f16Flag = 1
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_tensor_add_layernorm(
		scopeHandle,
		resOutHandle,
		normOutHandle,
		resHandle,
		xHandle,
		weightHandle,
		biasHandle,
		C.uint32_t(rows),
		C.uint32_t(width),
		C.float(epsilon),
		C.uint32_t(weightDType),
		C.uint32_t(biasDType),
		f16Flag,
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor AddLayerNorm")
	}
	return nil
}

func (m *metalBackend) encodeMatMulBiasAct(scope, left, right, bias, result any, rows, cols, inner uint32, rightTransposed bool, actDType, rightDType, dstDType, actType uint32) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		leftHandle   C.NNMetalBuffer
		rightHandle  C.NNMetalBuffer
		biasHandle   C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		rtFlag       C.uint32_t
		status       C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if leftHandle, err = m.bufferHandle(left); err != nil {
		return err
	}
	if rightHandle, err = m.bufferHandle(right); err != nil {
		return err
	}
	if bias != nil {
		if biasHandle, err = m.bufferHandle(bias); err != nil {
			return err
		}
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}
	if rightTransposed {
		rtFlag = 1
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_matmul_bias_act(
		scopeHandle,
		leftHandle,
		rightHandle,
		biasHandle,
		resultHandle,
		C.uint32_t(rows),
		C.uint32_t(cols),
		C.uint32_t(inner),
		rtFlag,
		C.uint32_t(actDType),
		C.uint32_t(rightDType),
		C.uint32_t(dstDType),
		C.uint32_t(actType),
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal MatMulBiasAct")
	}
	return nil
}

func (m *metalBackend) encodeTensorChannelScaleResidualAdd(scope, residual, x, scale, result any, rows, width, scaleDType uint32, isFloat16 bool) (err error) {
	var (
		scopeHandle C.NNMetalScope
		resHandle   C.NNMetalBuffer
		xHandle     C.NNMetalBuffer
		scaleHandle C.NNMetalBuffer
		dstHandle   C.NNMetalBuffer
		f16Flag     C.uint32_t
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if resHandle, err = m.bufferHandle(residual); err != nil {
		return err
	}
	if xHandle, err = m.bufferHandle(x); err != nil {
		return err
	}
	if scaleHandle, err = m.bufferHandle(scale); err != nil {
		return err
	}
	if dstHandle, err = m.bufferHandle(result); err != nil {
		return err
	}
	if isFloat16 {
		f16Flag = 1
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status := C.nn_metal_scope_encode_channel_scale_residual_add(
		scopeHandle, resHandle, xHandle, scaleHandle, dstHandle,
		C.uint32_t(rows), C.uint32_t(width), C.uint32_t(scaleDType), f16Flag,
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal ChannelScaleResidualAdd")
	}
	return nil
}

func (m *metalBackend) encodeTensorChannelScaleAddLayerNorm(scope, residualOut, normOut, residual, x, scale, weight, bias any, rows, width uint32, epsilon float32, scaleDType, weightDType, biasDType uint32, isFloat16 bool) (err error) {
	var (
		scopeHandle   C.NNMetalScope
		resOutHandle  C.NNMetalBuffer
		normOutHandle C.NNMetalBuffer
		resHandle     C.NNMetalBuffer
		xHandle       C.NNMetalBuffer
		scaleHandle   C.NNMetalBuffer
		weightHandle  C.NNMetalBuffer
		biasHandle    C.NNMetalBuffer
		f16Flag       C.uint32_t
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if residualOut != nil {
		if resOutHandle, err = m.bufferHandle(residualOut); err != nil {
			return err
		}
	}
	if normOutHandle, err = m.bufferHandle(normOut); err != nil {
		return err
	}
	if resHandle, err = m.bufferHandle(residual); err != nil {
		return err
	}
	if xHandle, err = m.bufferHandle(x); err != nil {
		return err
	}
	if scaleHandle, err = m.bufferHandle(scale); err != nil {
		return err
	}
	if weightHandle, err = m.bufferHandle(weight); err != nil {
		return err
	}
	if bias != nil {
		if biasHandle, err = m.bufferHandle(bias); err != nil {
			return err
		}
	}
	if isFloat16 {
		f16Flag = 1
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status := C.nn_metal_scope_encode_channel_scale_add_layernorm(
		scopeHandle, resOutHandle, normOutHandle, resHandle, xHandle, scaleHandle, weightHandle, biasHandle,
		C.uint32_t(rows), C.uint32_t(width), C.float(epsilon),
		C.uint32_t(scaleDType), C.uint32_t(weightDType), C.uint32_t(biasDType), f16Flag,
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal ChannelScaleAddLayerNorm")
	}
	return nil
}

func (m *metalBackend) encodeTensorSplitQKVTranspose4D(scope, qkv, bias, qOut, kOut, vOut any, batch, seqLen, heads, headDim, biasDType uint32, isFloat16 bool) (err error) {
	var (
		scopeHandle C.NNMetalScope
		qkvHandle   C.NNMetalBuffer
		biasHandle  C.NNMetalBuffer
		qHandle     C.NNMetalBuffer
		kHandle     C.NNMetalBuffer
		vHandle     C.NNMetalBuffer
		f16Flag     C.uint32_t
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if qkvHandle, err = m.bufferHandle(qkv); err != nil {
		return err
	}
	if bias != nil {
		if biasHandle, err = m.bufferHandle(bias); err != nil {
			return err
		}
	}
	if qHandle, err = m.bufferHandle(qOut); err != nil {
		return err
	}
	if kHandle, err = m.bufferHandle(kOut); err != nil {
		return err
	}
	if vHandle, err = m.bufferHandle(vOut); err != nil {
		return err
	}
	if isFloat16 {
		f16Flag = 1
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status := C.nn_metal_scope_encode_split_qkv_transpose_4d(
		scopeHandle, qkvHandle, biasHandle, qHandle, kHandle, vHandle,
		C.uint32_t(batch), C.uint32_t(seqLen), C.uint32_t(heads), C.uint32_t(headDim),
		C.uint32_t(biasDType), f16Flag,
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal SplitQKVTranspose4D")
	}
	return nil
}

func (m *metalBackend) encodeTensorGridSample2DWeightedReduce(scope, input, grid, weights, result any, spec GridSample2DWeightedReduceSpec) (err error) {
	var (
		scopeHandle C.NNMetalScope
		inHandle    C.NNMetalBuffer
		gridHandle  C.NNMetalBuffer
		wHandle     C.NNMetalBuffer
		dstHandle   C.NNMetalBuffer
		params      C.NNMetalGridSample2DWeightedReduceParams
		f16Flag     C.uint32_t
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if inHandle, err = m.bufferHandle(input); err != nil {
		return err
	}
	if gridHandle, err = m.bufferHandle(grid); err != nil {
		return err
	}
	if wHandle, err = m.bufferHandle(weights); err != nil {
		return err
	}
	if dstHandle, err = m.bufferHandle(result); err != nil {
		return err
	}
	params.batch = C.uint32_t(spec.Batch)
	params.channels = C.uint32_t(spec.Channels)
	params.inH = C.uint32_t(spec.InH)
	params.inW = C.uint32_t(spec.InW)
	params.queries = C.uint32_t(spec.Queries)
	params.points = C.uint32_t(spec.Points)
	params.mode = C.uint32_t(spec.Mode)
	params.paddingMode = C.uint32_t(spec.PaddingMode)
	if spec.AlignCorners {
		params.alignCorners = 1
	}
	params.gridScale = C.float(spec.GridScale)
	params.gridBias = C.float(spec.GridBias)
	if spec.TransposeOut {
		params.transposeOut = 1
	}
	if spec.Float16 {
		f16Flag = 1
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status := C.nn_metal_scope_encode_grid_sample_2d_weighted_reduce(
		scopeHandle, inHandle, gridHandle, wHandle, dstHandle, params, f16Flag,
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal GridSample2DWeightedReduce")
	}
	return nil
}

func (m *metalBackend) encodeTensorInverseSigmoidAddSigmoid(scope, refIn, deltaIn, result any, count uint32, eps float32, isFloat16 bool) (err error) {
	var (
		scopeHandle C.NNMetalScope
		refHandle   C.NNMetalBuffer
		deltaHandle C.NNMetalBuffer
		dstHandle   C.NNMetalBuffer
		f16Flag     C.uint32_t
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if refHandle, err = m.bufferHandle(refIn); err != nil {
		return err
	}
	if deltaHandle, err = m.bufferHandle(deltaIn); err != nil {
		return err
	}
	if dstHandle, err = m.bufferHandle(result); err != nil {
		return err
	}
	if isFloat16 {
		f16Flag = 1
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status := C.nn_metal_scope_encode_inverse_sigmoid_add_sigmoid(
		scopeHandle, refHandle, deltaHandle, dstHandle,
		C.uint32_t(count), C.float(eps), f16Flag,
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal InverseSigmoidAddSigmoid")
	}
	return nil
}

func (m *metalBackend) encodeTensorBatchedMatMulBiasAct(scope, left, right, bias, result any, spec BatchedMatMulSpec) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		leftHandle   C.NNMetalBuffer
		rightHandle  C.NNMetalBuffer
		biasHandle   C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		params       C.NNMetalBatchedMatMulEpParams
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if leftHandle, err = m.bufferHandle(left); err != nil {
		return err
	}
	if rightHandle, err = m.bufferHandle(right); err != nil {
		return err
	}
	if bias != nil {
		if biasHandle, err = m.bufferHandle(bias); err != nil {
			return err
		}
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}
	params.m = C.uint32_t(spec.M)
	params.n = C.uint32_t(spec.N)
	params.k = C.uint32_t(spec.K)
	params.totalBatches = C.uint32_t(spec.TotalBatches)
	params.batchRank = C.uint32_t(spec.BatchRank)
	if spec.RightTransposed {
		params.rightTransposed = 1
	}
	for i := range 4 {
		params.outBatchStrides[i] = C.uint32_t(spec.OutBatchStrides[i])
		params.leftBatchStrides[i] = C.uint32_t(spec.LeftBatchStrides[i])
		params.rightBatchStrides[i] = C.uint32_t(spec.RightBatchStrides[i])
	}
	if spec.HasBias {
		params.hasBias = 1
	}
	params.actType = C.uint32_t(spec.Activation)
	actDType := uint32(0)
	dstDType := uint32(0)
	if spec.Float16 {
		actDType = 1
		if !spec.OutFloat32 {
			dstDType = 1
		}
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status := C.nn_metal_scope_encode_batched_matmul_bias_act(
		scopeHandle, leftHandle, rightHandle, biasHandle, resultHandle, params,
		C.uint32_t(actDType), C.uint32_t(spec.RightDType), C.uint32_t(dstDType),
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal BatchedMatMulBiasAct")
	}
	return nil
}

func (m *metalBackend) encodeTensorArgMax(scope, input, result any, rows, cols uint32, isFloat16 bool) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		inputHandle  C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		f16Flag      C.uint32_t
		status       C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if inputHandle, err = m.bufferHandle(input); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}
	if isFloat16 {
		f16Flag = 1
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_tensor_argmax(
		scopeHandle,
		inputHandle,
		resultHandle,
		C.uint32_t(rows),
		C.uint32_t(cols),
		f16Flag,
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor ArgMax")
	}
	return nil
}

func (m *metalBackend) encodeTensorBatchNorm(scope, input, scale, bias, mean, variance, result any, batch, channels, spatial uint32, epsilon float32) (err error) {
	var (
		scopeHandle    C.NNMetalScope
		inputHandle    C.NNMetalBuffer
		scaleHandle    C.NNMetalBuffer
		biasHandle     C.NNMetalBuffer
		meanHandle     C.NNMetalBuffer
		varianceHandle C.NNMetalBuffer
		resultHandle   C.NNMetalBuffer
		status         C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if inputHandle, err = m.bufferHandle(input); err != nil {
		return err
	}
	if scaleHandle, err = m.bufferHandle(scale); err != nil {
		return err
	}
	if biasHandle, err = m.bufferHandle(bias); err != nil {
		return err
	}
	if meanHandle, err = m.bufferHandle(mean); err != nil {
		return err
	}
	if varianceHandle, err = m.bufferHandle(variance); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_tensor_batchnorm(
		scopeHandle,
		inputHandle,
		scaleHandle,
		biasHandle,
		meanHandle,
		varianceHandle,
		resultHandle,
		C.uint32_t(batch),
		C.uint32_t(channels),
		C.uint32_t(spatial),
		C.float(epsilon),
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor BatchNorm")
	}
	return nil
}

func (m *metalBackend) encodeTensorBatchNormFloat16(scope, input, scale, bias, mean, variance, result any, batch, channels, spatial uint32, epsilon float32) (err error) {
	var (
		scopeHandle    C.NNMetalScope
		inputHandle    C.NNMetalBuffer
		scaleHandle    C.NNMetalBuffer
		biasHandle     C.NNMetalBuffer
		meanHandle     C.NNMetalBuffer
		varianceHandle C.NNMetalBuffer
		resultHandle   C.NNMetalBuffer
		status         C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if inputHandle, err = m.bufferHandle(input); err != nil {
		return err
	}
	if scaleHandle, err = m.bufferHandle(scale); err != nil {
		return err
	}
	if biasHandle, err = m.bufferHandle(bias); err != nil {
		return err
	}
	if meanHandle, err = m.bufferHandle(mean); err != nil {
		return err
	}
	if varianceHandle, err = m.bufferHandle(variance); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_tensor_batchnorm_f16(
		scopeHandle,
		inputHandle,
		scaleHandle,
		biasHandle,
		meanHandle,
		varianceHandle,
		resultHandle,
		C.uint32_t(batch),
		C.uint32_t(channels),
		C.uint32_t(spatial),
		C.float(epsilon),
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor BatchNorm float16")
	}
	return nil
}

func (m *metalBackend) encodeTensorPool2D(scope, input, result any, spec Pool2DSpec) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		inputHandle  C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		params       C.NNMetalPool2DParams
		average      C.uint32_t
		status       C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if inputHandle, err = m.bufferHandle(input); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}
	params.channelsTotal = C.uint32_t(spec.ChannelsTotal)
	params.inH = C.uint32_t(spec.InH)
	params.inW = C.uint32_t(spec.InW)
	params.outH = C.uint32_t(spec.OutH)
	params.outW = C.uint32_t(spec.OutW)
	params.kernelH = C.uint32_t(spec.KernelH)
	params.kernelW = C.uint32_t(spec.KernelW)
	params.strideH = C.uint32_t(spec.StrideH)
	params.strideW = C.uint32_t(spec.StrideW)
	params.padTop = C.uint32_t(spec.PadTop)
	params.padLeft = C.uint32_t(spec.PadLeft)
	params.dilationH = C.uint32_t(spec.DilationH)
	params.dilationW = C.uint32_t(spec.DilationW)
	if spec.CountIncludePad {
		params.countIncludePad = 1
	}
	if spec.Average {
		average = 1
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if spec.Float16 {
		status = C.nn_metal_scope_encode_tensor_pool2d_f16(
			scopeHandle,
			inputHandle,
			resultHandle,
			params,
			average,
		)
	} else {
		status = C.nn_metal_scope_encode_tensor_pool2d(
			scopeHandle,
			inputHandle,
			resultHandle,
			params,
			average,
		)
	}
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor Pool2D")
	}
	return nil
}

func (m *metalBackend) encodeTensorConv2D(scope, input, weights, bias, result any, spec Conv2DSpec) (err error) {
	var (
		scopeHandle   C.NNMetalScope
		inputHandle   C.NNMetalBuffer
		weightsHandle C.NNMetalBuffer
		biasHandle    C.NNMetalBuffer
		resultHandle  C.NNMetalBuffer
		params        C.NNMetalConv2DParams
		status        C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if inputHandle, err = m.bufferHandle(input); err != nil {
		return err
	}
	if weightsHandle, err = m.bufferHandle(weights); err != nil {
		return err
	}
	if bias != nil {
		if biasHandle, err = m.bufferHandle(bias); err != nil {
			return err
		}
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}
	params.batch = C.uint32_t(spec.Batch)
	params.inChannels = C.uint32_t(spec.InChannels)
	params.inH = C.uint32_t(spec.InH)
	params.inW = C.uint32_t(spec.InW)
	params.outChannels = C.uint32_t(spec.OutChannels)
	params.outH = C.uint32_t(spec.OutH)
	params.outW = C.uint32_t(spec.OutW)
	params.kernelH = C.uint32_t(spec.KernelH)
	params.kernelW = C.uint32_t(spec.KernelW)
	params.strideH = C.uint32_t(spec.StrideH)
	params.strideW = C.uint32_t(spec.StrideW)
	params.padTop = C.uint32_t(spec.PadTop)
	params.padLeft = C.uint32_t(spec.PadLeft)
	params.dilationH = C.uint32_t(spec.DilationH)
	params.dilationW = C.uint32_t(spec.DilationW)
	params.groups = C.uint32_t(spec.Groups)
	params.biasDType = C.uint32_t(spec.BiasDType)
	if spec.HasBias {
		params.hasBias = 1
	}
	params.activation = C.uint32_t(spec.Activation)

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if spec.Float16 {
		var outFloat32 C.uint32_t
		if spec.OutFloat32 {
			outFloat32 = 1
		}
		status = C.nn_metal_scope_encode_tensor_conv2d_f16(
			scopeHandle,
			inputHandle,
			weightsHandle,
			biasHandle,
			resultHandle,
			params,
			outFloat32,
		)
	} else {
		status = C.nn_metal_scope_encode_tensor_conv2d(
			scopeHandle,
			inputHandle,
			weightsHandle,
			biasHandle,
			resultHandle,
			params,
			C.uint32_t(spec.WeightDType),
		)
	}
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor Conv2D")
	}
	return nil
}

func (m *metalBackend) encodeTensorConvTranspose2D(scope, input, weights, bias, result any, spec ConvTranspose2DSpec) (err error) {
	var (
		scopeHandle   C.NNMetalScope
		inputHandle   C.NNMetalBuffer
		weightsHandle C.NNMetalBuffer
		biasHandle    C.NNMetalBuffer
		resultHandle  C.NNMetalBuffer
		params        C.NNMetalConvTranspose2DParams
		f16Flag       C.uint32_t
		status        C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if inputHandle, err = m.bufferHandle(input); err != nil {
		return err
	}
	if weightsHandle, err = m.bufferHandle(weights); err != nil {
		return err
	}
	if bias != nil {
		if biasHandle, err = m.bufferHandle(bias); err != nil {
			return err
		}
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}

	params.batch = C.uint32_t(spec.Batch)
	params.inChannels = C.uint32_t(spec.InChannels)
	params.inH = C.uint32_t(spec.InH)
	params.inW = C.uint32_t(spec.InW)
	params.outChannels = C.uint32_t(spec.OutChannels)
	params.outH = C.uint32_t(spec.OutH)
	params.outW = C.uint32_t(spec.OutW)
	params.kernelH = C.uint32_t(spec.KernelH)
	params.kernelW = C.uint32_t(spec.KernelW)
	params.strideH = C.uint32_t(spec.StrideH)
	params.strideW = C.uint32_t(spec.StrideW)
	params.padTop = C.uint32_t(spec.PadTop)
	params.padLeft = C.uint32_t(spec.PadLeft)
	params.dilationH = C.uint32_t(spec.DilationH)
	params.dilationW = C.uint32_t(spec.DilationW)
	params.groups = C.uint32_t(spec.Groups)
	if spec.HasBias {
		params.hasBias = 1
	}
	if spec.Float16 {
		f16Flag = 1
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_tensor_conv_transpose2d(
		scopeHandle,
		inputHandle,
		weightsHandle,
		biasHandle,
		resultHandle,
		params,
		f16Flag,
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor ConvTranspose2D")
	}
	return nil
}

func (m *metalBackend) encodeTensorTranspose(scope, input, result any, spec TransposeSpec) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		inputHandle  C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		params       C.NNMetalTransposeParams
		status       C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if inputHandle, err = m.bufferHandle(input); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}

	params.rank = C.uint32_t(spec.Rank)
	params.count = C.uint32_t(spec.Count)
	for i := range 6 {
		params.dims[i] = C.uint32_t(spec.Dims[i])
		params.outStrides[i] = C.uint32_t(spec.OutStrides[i])
		params.inStrides[i] = C.uint32_t(spec.InStrides[i])
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_tensor_transpose(
		scopeHandle,
		inputHandle,
		resultHandle,
		params,
		C.uint32_t(spec.ElemBytes),
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor transpose")
	}
	return nil
}

func (m *metalBackend) encodeTensorConcat(scope any, inputs []any, result any, spec ConcatSpec) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		resultHandle C.NNMetalBuffer
		inputHandles []C.NNMetalBuffer
		srcAxisLens  []C.uint32_t
		status       C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}
	inputHandles = make([]C.NNMetalBuffer, len(inputs))
	for i, input := range inputs {
		if inputHandles[i], err = m.bufferHandle(input); err != nil {
			return err
		}
	}
	srcAxisLens = make([]C.uint32_t, len(spec.SrcAxisLens))
	for i, length := range spec.SrcAxisLens {
		srcAxisLens[i] = C.uint32_t(length)
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_tensor_concat(
		scopeHandle,
		(*C.NNMetalBuffer)(unsafe.Pointer(unsafe.SliceData(inputHandles))),
		(*C.uint32_t)(unsafe.Pointer(unsafe.SliceData(srcAxisLens))),
		C.uint64_t(len(inputHandles)),
		resultHandle,
		C.uint32_t(spec.Outer),
		C.uint32_t(spec.DstAxisLen),
		C.uint32_t(spec.Inner),
		C.uint32_t(spec.ElemBytes),
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor concat")
	}
	return nil
}

func (m *metalBackend) encodeTensorMatMulLeftTranspose(scope, left, right, result any, rows, cols, inner, rightDType uint32) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		leftHandle   C.NNMetalBuffer
		rightHandle  C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		status       C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if leftHandle, err = m.bufferHandle(left); err != nil {
		return err
	}
	if rightHandle, err = m.bufferHandle(right); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_matmul_left_transpose(
		scopeHandle,
		leftHandle,
		rightHandle,
		resultHandle,
		C.uint32_t(rows),
		C.uint32_t(cols),
		C.uint32_t(inner),
		C.uint32_t(rightDType),
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal left-transposed matrix multiplication")
	}
	return nil
}

func (m *metalBackend) encodeTensorBatchedMatMul(scope, left, right, result any, spec BatchedMatMulSpec) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		leftHandle   C.NNMetalBuffer
		rightHandle  C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		params       C.NNMetalBatchedMatMulParams
		status       C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if leftHandle, err = m.bufferHandle(left); err != nil {
		return err
	}
	if rightHandle, err = m.bufferHandle(right); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}

	params.m = C.uint32_t(spec.M)
	params.n = C.uint32_t(spec.N)
	params.k = C.uint32_t(spec.K)
	params.totalBatches = C.uint32_t(spec.TotalBatches)
	params.batchRank = C.uint32_t(spec.BatchRank)
	if spec.RightTransposed {
		params.rightTransposed = 1
	}
	for i := range 4 {
		params.outBatchStrides[i] = C.uint32_t(spec.OutBatchStrides[i])
		params.leftBatchStrides[i] = C.uint32_t(spec.LeftBatchStrides[i])
		params.rightBatchStrides[i] = C.uint32_t(spec.RightBatchStrides[i])
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if spec.Float16 {
		status = C.nn_metal_scope_encode_batched_matmul_f16_act(
			scopeHandle,
			leftHandle,
			rightHandle,
			resultHandle,
			params,
		)
	} else {
		status = C.nn_metal_scope_encode_batched_matmul(
			scopeHandle,
			leftHandle,
			rightHandle,
			resultHandle,
			params,
			C.uint32_t(spec.RightDType),
		)
	}
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal batched matrix multiplication")
	}
	return nil
}

func (m *metalBackend) encodeTensorSDPA(scope, queries, keys, values, mask, result any, spec SDPASpec) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		qHandle      C.NNMetalBuffer
		kHandle      C.NNMetalBuffer
		vHandle      C.NNMetalBuffer
		mHandle      C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		params       C.NNMetalSDPAParams
		f16Flag      C.uint32_t
		status       C.int
	)
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if qHandle, err = m.bufferHandle(queries); err != nil {
		return err
	}
	if kHandle, err = m.bufferHandle(keys); err != nil {
		return err
	}
	if vHandle, err = m.bufferHandle(values); err != nil {
		return err
	}
	if mask != nil {
		if mHandle, err = m.bufferHandle(mask); err != nil {
			return err
		}
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}
	params.batch = C.uint32_t(spec.Batch)
	params.heads = C.uint32_t(spec.Heads)
	params.seqQ = C.uint32_t(spec.SeqQ)
	params.seqK = C.uint32_t(spec.SeqK)
	params.headDim = C.uint32_t(spec.HeadDim)
	params.valueDim = C.uint32_t(spec.ValueDim)
	params.scale = C.float(spec.Scale)
	if spec.HasMask {
		params.hasMask = 1
		for i := range 4 {
			params.maskStrides[i] = C.uint32_t(spec.MaskStrides[i])
		}
	}
	if spec.TransposeOut {
		params.transposeOut = 1
	}
	if spec.Float16 {
		f16Flag = 1
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_tensor_sdpa(
		scopeHandle,
		qHandle,
		kHandle,
		vHandle,
		mHandle,
		resultHandle,
		params,
		f16Flag,
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal tensor sdpa")
	}
	return nil
}

func (m *metalBackend) encodeKVAppend(scope, keys, values, target any, plane, prefix uint32) (err error) {
	var scopeHandle C.NNMetalScope
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	var handles [3]C.NNMetalBuffer
	for index, buffer := range [3]any{keys, values, target} {
		if handles[index], err = m.bufferHandle(buffer); err != nil {
			return err
		}
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	var status = C.nn_metal_scope_encode_kv_append(scopeHandle, handles[0], handles[1], handles[2],
		C.uint32_t(plane), C.uint32_t(prefix))
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal KV append")
	}
	return nil
}

func (m *metalBackend) encodeKVAppendFloat16(scope, keys, values, target any, plane, prefix uint32) (err error) {
	var scopeHandle C.NNMetalScope
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	var handles [3]C.NNMetalBuffer
	for index, buffer := range [3]any{keys, values, target} {
		if handles[index], err = m.bufferHandle(buffer); err != nil {
			return err
		}
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	var status = C.nn_metal_scope_encode_kv_append_f16(scopeHandle, handles[0], handles[1], handles[2],
		C.uint32_t(plane), C.uint32_t(prefix))
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal FP16 KV append")
	}
	return nil
}

func (m *metalBackend) encodeQKVRoPEAppendKV(scope, packedQKV, cosine, sine, qDest, kvCache any, spec QKVRoPEAppendKVSpec) (err error) {
	var scopeHandle C.NNMetalScope
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	var handles [5]C.NNMetalBuffer
	for index, buffer := range [5]any{packedQKV, cosine, sine, qDest, kvCache} {
		if handles[index], err = m.bufferHandle(buffer); err != nil {
			return err
		}
	}
	var (
		params = C.NNMetalQKVRoPEAppendKVParams{
			rows:        C.uint32_t(spec.Rows),
			qHeads:      C.uint32_t(spec.QHeads),
			kvHeads:     C.uint32_t(spec.KVHeads),
			halfHead:    C.uint32_t(spec.HeadWidth / 2),
			position:    C.uint32_t(spec.Position),
			tableOffset: C.uint32_t(spec.TableOffset),
			planePairs:  C.uint32_t(spec.Plane / 2),
		}
		cacheF16 C.uint32_t
	)
	if spec.CacheFloat16 {
		cacheF16 = 1
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	var status = C.nn_metal_scope_encode_qkv_rope_append_kv(
		scopeHandle,
		handles[0],
		handles[1],
		handles[2],
		handles[3],
		handles[4],
		params,
		cacheF16,
	)
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal QKV RoPE append KV")
	}
	return nil
}

func (m *metalBackend) encodeAttentionMath(scope any, operation AttentionMathOperation, buffers [4]any, params [6]uint32, threads uint32) (err error) {
	var scopeHandle C.NNMetalScope
	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	var handles [4]C.NNMetalBuffer
	for index, buffer := range buffers {
		if index == 3 && buffer == nil {
			break
		}
		if handles[index], err = m.bufferHandle(buffer); err != nil {
			return err
		}
	}

	var cParams C.NNMetalAttentionMathParams
	for index, value := range params {
		cParams.values[index] = C.uint32_t(value)
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	var status = C.nn_metal_scope_encode_attention_math(scopeHandle, C.uint32_t(operation), handles[0], handles[1], handles[2], handles[3],
		cParams, C.uint32_t(threads))
	if status != C.NNMetalStatusSuccess {
		return m.lastError("encode Metal attention math")
	}
	return nil
}

func (m *metalBackend) encodeAddRowVector(
	scope,
	values,
	rowVector any,
	rows,
	cols uint32,
) (err error) {
	var (
		scopeHandle     C.NNMetalScope
		valuesHandle    C.NNMetalBuffer
		rowVectorHandle C.NNMetalBuffer
		status          C.int
	)

	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if valuesHandle, err = m.bufferHandle(values); err != nil {
		return err
	}
	if rowVectorHandle, err = m.bufferHandle(rowVector); err != nil {
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_add_row_vector(
		scopeHandle,
		valuesHandle,
		rowVectorHandle,
		C.uint32_t(rows),
		C.uint32_t(cols),
	)
	if status != C.NNMetalStatusSuccess {
		err = m.lastError("encode Metal row-vector addition")
		return err
	}

	return nil
}

func (m *metalBackend) encodeAddRowVectorFloat16(
	scope,
	values,
	rowVector any,
	rows,
	cols uint32,
) (err error) {
	var (
		scopeHandle     C.NNMetalScope
		valuesHandle    C.NNMetalBuffer
		rowVectorHandle C.NNMetalBuffer
		status          C.int
	)

	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if valuesHandle, err = m.bufferHandle(values); err != nil {
		return err
	}
	if rowVectorHandle, err = m.bufferHandle(rowVector); err != nil {
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_add_row_vector_f16(
		scopeHandle,
		valuesHandle,
		rowVectorHandle,
		C.uint32_t(rows),
		C.uint32_t(cols),
	)
	if status != C.NNMetalStatusSuccess {
		err = m.lastError("encode Metal row-vector addition float16")
		return err
	}

	return nil
}

func (m *metalBackend) encodeAddScaled(
	scope,
	left,
	right,
	result any,
	scale float32,
	count uint32,
) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		leftHandle   C.NNMetalBuffer
		rightHandle  C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		status       C.int
	)

	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if leftHandle, err = m.bufferHandle(left); err != nil {
		return err
	}
	if rightHandle, err = m.bufferHandle(right); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_add_scaled(
		scopeHandle,
		leftHandle,
		rightHandle,
		resultHandle,
		C.float(scale),
		C.uint32_t(count),
	)
	if status != C.NNMetalStatusSuccess {
		err = m.lastError("encode Metal scaled addition")
		return err
	}

	return nil
}

func (m *metalBackend) encodeReLU(scope, input, result any, count uint32) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		inputHandle  C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		status       C.int
	)

	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if inputHandle, err = m.bufferHandle(input); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_relu(
		scopeHandle,
		inputHandle,
		resultHandle,
		C.uint32_t(count),
	)
	if status != C.NNMetalStatusSuccess {
		err = m.lastError("encode Metal ReLU")
		return err
	}

	return nil
}

func (m *metalBackend) encodeReLUBackward(
	scope,
	input,
	outputGradient,
	result any,
	count uint32,
) (err error) {
	var (
		scopeHandle          C.NNMetalScope
		inputHandle          C.NNMetalBuffer
		outputGradientHandle C.NNMetalBuffer
		resultHandle         C.NNMetalBuffer
		status               C.int
	)

	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if inputHandle, err = m.bufferHandle(input); err != nil {
		return err
	}
	if outputGradientHandle, err = m.bufferHandle(outputGradient); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_relu_backward(
		scopeHandle,
		inputHandle,
		outputGradientHandle,
		resultHandle,
		C.uint32_t(count),
	)
	if status != C.NNMetalStatusSuccess {
		err = m.lastError("encode Metal ReLU backward")
		return err
	}

	return nil
}

func (m *metalBackend) encodeSoftmaxRows(
	scope,
	input,
	result any,
	rows,
	cols uint32,
) (err error) {
	var (
		scopeHandle  C.NNMetalScope
		inputHandle  C.NNMetalBuffer
		resultHandle C.NNMetalBuffer
		status       C.int
	)

	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if inputHandle, err = m.bufferHandle(input); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_softmax_rows(
		scopeHandle,
		inputHandle,
		resultHandle,
		C.uint32_t(rows),
		C.uint32_t(cols),
	)
	if status != C.NNMetalStatusSuccess {
		err = m.lastError("encode Metal row-wise Softmax")
		return err
	}

	return nil
}

func (m *metalBackend) encodeSoftmaxRowsBackward(
	scope,
	input,
	outputGradient,
	result any,
	rows,
	cols uint32,
) (err error) {
	var (
		scopeHandle          C.NNMetalScope
		inputHandle          C.NNMetalBuffer
		outputGradientHandle C.NNMetalBuffer
		resultHandle         C.NNMetalBuffer
		status               C.int
	)

	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if inputHandle, err = m.bufferHandle(input); err != nil {
		return err
	}
	if outputGradientHandle, err = m.bufferHandle(outputGradient); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_softmax_rows_backward(
		scopeHandle,
		inputHandle,
		outputGradientHandle,
		resultHandle,
		C.uint32_t(rows),
		C.uint32_t(cols),
	)
	if status != C.NNMetalStatusSuccess {
		err = m.lastError("encode Metal row-wise Softmax backward")
		return err
	}

	return nil
}

func (m *metalBackend) encodeColumnSums(
	scope,
	input,
	result any,
	rows,
	cols uint32,
	accumulate bool,
) (err error) {
	var (
		scopeHandle     C.NNMetalScope
		inputHandle     C.NNMetalBuffer
		resultHandle    C.NNMetalBuffer
		accumulateValue C.uint32_t
		status          C.int
	)

	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if inputHandle, err = m.bufferHandle(input); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}
	if accumulate {
		accumulateValue = 1
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_column_sums(
		scopeHandle,
		inputHandle,
		resultHandle,
		C.uint32_t(rows),
		C.uint32_t(cols),
		accumulateValue,
	)
	if status != C.NNMetalStatusSuccess {
		err = m.lastError("encode Metal column sums")
		return err
	}

	return nil
}

func (m *metalBackend) encodeCategoricalCrossEntropy(
	scope,
	predictions,
	targets,
	result any,
	rows,
	cols uint32,
	epsilon float32,
) (err error) {
	var (
		scopeHandle      C.NNMetalScope
		predictionHandle C.NNMetalBuffer
		targetHandle     C.NNMetalBuffer
		resultHandle     C.NNMetalBuffer
		status           C.int
	)

	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if predictionHandle, err = m.bufferHandle(predictions); err != nil {
		return err
	}
	if targetHandle, err = m.bufferHandle(targets); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_categorical_cross_entropy(
		scopeHandle,
		predictionHandle,
		targetHandle,
		resultHandle,
		C.uint32_t(rows),
		C.uint32_t(cols),
		C.float(epsilon),
	)
	if status != C.NNMetalStatusSuccess {
		err = m.lastError("encode Metal categorical cross entropy")
		return err
	}

	return nil
}

func (m *metalBackend) encodeCategoricalCrossEntropyGradient(
	scope,
	predictions,
	targets,
	result any,
	rows,
	cols uint32,
	epsilon float32,
) (err error) {
	var (
		scopeHandle      C.NNMetalScope
		predictionHandle C.NNMetalBuffer
		targetHandle     C.NNMetalBuffer
		resultHandle     C.NNMetalBuffer
		status           C.int
	)

	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if predictionHandle, err = m.bufferHandle(predictions); err != nil {
		return err
	}
	if targetHandle, err = m.bufferHandle(targets); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_encode_categorical_cross_entropy_gradient(
		scopeHandle,
		predictionHandle,
		targetHandle,
		resultHandle,
		C.uint32_t(rows),
		C.uint32_t(cols),
		C.float(epsilon),
	)
	if status != C.NNMetalStatusSuccess {
		err = m.lastError("encode Metal categorical cross entropy gradient")
		return err
	}

	return nil
}

func (m *metalBackend) encodeMatMul(
	scope,
	left,
	right,
	result any,
	dimensions matMulDimensions,
	operation Operation,
) (err error) {
	var (
		scopeHandle     C.NNMetalScope
		leftHandle      C.NNMetalBuffer
		rightHandle     C.NNMetalBuffer
		resultHandle    C.NNMetalBuffer
		metalDimensions C.NNMetalMatMulDimensions
		tensorPipeline  C.int
		weightDType     C.uint32_t
		status          C.int
	)

	if scopeHandle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	if leftHandle, err = m.bufferHandle(left); err != nil {
		return err
	}
	if rightHandle, err = m.bufferHandle(right); err != nil {
		return err
	}
	if resultHandle, err = m.bufferHandle(result); err != nil {
		return err
	}

	metalDimensions.leftRows = C.uint32_t(dimensions.leftRows)
	metalDimensions.leftCols = C.uint32_t(dimensions.leftCols)
	metalDimensions.rightRows = C.uint32_t(dimensions.rightRows)
	metalDimensions.rightCols = C.uint32_t(dimensions.rightCols)
	metalDimensions.resultRows = C.uint32_t(dimensions.resultRows)
	metalDimensions.resultCols = C.uint32_t(dimensions.resultCols)
	switch operation {
	case OperationTensorMatMul:
		tensorPipeline = 1
		metalDimensions.variant = C.uint32_t(OperationMatMul)
	case OperationTensorMatMulRightTranspose:
		tensorPipeline = 1
		metalDimensions.variant = C.uint32_t(OperationMatMulRightTranspose)
	case OperationTensorMatMulFloat16:
		weightDType = C.NNMetalWeightFloat16
		metalDimensions.variant = C.uint32_t(OperationMatMul)
	case OperationTensorMatMulRightTransposeFloat16:
		weightDType = C.NNMetalWeightFloat16
		metalDimensions.variant = C.uint32_t(OperationMatMulRightTranspose)
	case OperationTensorMatMulBFloat16:
		weightDType = C.NNMetalWeightBFloat16
		metalDimensions.variant = C.uint32_t(OperationMatMul)
	case OperationTensorMatMulRightTransposeBFloat16:
		weightDType = C.NNMetalWeightBFloat16
		metalDimensions.variant = C.uint32_t(OperationMatMulRightTranspose)
	case OperationTensorMatMulRightTransposeQ8_0:
		weightDType = C.NNMetalWeightQ8_0
		metalDimensions.variant = C.uint32_t(OperationMatMulRightTranspose)
	case OperationTensorMatMulRightTransposeQ4_0:
		weightDType = C.NNMetalWeightQ4_0
		metalDimensions.variant = C.uint32_t(OperationMatMulRightTranspose)
	case OperationTensorMatMulRightTransposeQ4_1:
		weightDType = C.NNMetalWeightQ4_1
		metalDimensions.variant = C.uint32_t(OperationMatMulRightTranspose)
	case OperationTensorMatMulRightTransposeQ4_K:
		weightDType = C.NNMetalWeightQ4_K
		metalDimensions.variant = C.uint32_t(OperationMatMulRightTranspose)
	case OperationTensorMatMulRightTransposeQ6_K:
		weightDType = C.NNMetalWeightQ6_K
		metalDimensions.variant = C.uint32_t(OperationMatMulRightTranspose)
	case OperationTensorMatMulActFloat16:
		metalDimensions.variant = C.uint32_t(OperationMatMul)
	case OperationTensorMatMulActFloat16RightTranspose:
		metalDimensions.variant = C.uint32_t(OperationMatMulRightTranspose)
	case OperationTensorMatMulActFloat16Float32:
		metalDimensions.variant = C.uint32_t(OperationMatMul)
	case OperationTensorMatMulActFloat16RightTransposeFloat32:
		metalDimensions.variant = C.uint32_t(OperationMatMulRightTranspose)
	default:
		metalDimensions.variant = C.uint32_t(operation)
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if operation == OperationTensorMatMulActFloat16 ||
		operation == OperationTensorMatMulActFloat16RightTranspose ||
		operation == OperationTensorMatMulActFloat16Float32 ||
		operation == OperationTensorMatMulActFloat16RightTransposeFloat32 {
		var outFloat32 C.uint32_t
		if operation == OperationTensorMatMulActFloat16Float32 ||
			operation == OperationTensorMatMulActFloat16RightTransposeFloat32 {
			outFloat32 = 1
		}
		status = C.nn_metal_scope_encode_matmul_f16_act(
			scopeHandle,
			leftHandle,
			rightHandle,
			resultHandle,
			metalDimensions,
			outFloat32,
		)
	} else if weightDType == C.NNMetalWeightQ8_0 || weightDType == C.NNMetalWeightQ4_0 ||
		weightDType == C.NNMetalWeightQ4_1 || weightDType == C.NNMetalWeightQ4_K ||
		weightDType == C.NNMetalWeightQ6_K {
		status = C.nn_metal_scope_encode_matmul_quant(
			scopeHandle,
			leftHandle,
			rightHandle,
			resultHandle,
			metalDimensions,
			weightDType,
		)
	} else if weightDType != 0 {
		status = C.nn_metal_scope_encode_matmul_mixed(
			scopeHandle,
			leftHandle,
			rightHandle,
			resultHandle,
			metalDimensions,
			weightDType,
		)
	} else {
		status = C.nn_metal_scope_encode_matmul(
			scopeHandle,
			leftHandle,
			rightHandle,
			resultHandle,
			metalDimensions,
			tensorPipeline,
		)
	}
	if status != C.NNMetalStatusSuccess {
		err = m.lastError("encode Metal matrix multiplication")
		return err
	}

	return nil
}

func (m *metalBackend) commit(scope any) (err error) {
	var (
		handle C.NNMetalScope
		status C.int
	)

	if handle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_commit(handle)
	if status != C.NNMetalStatusSuccess {
		err = m.lastError("commit Metal command scope")
		return err
	}

	return nil
}

func (m *metalBackend) completed(scope any) (complete bool, err error) {
	var (
		handle C.NNMetalScope
		status C.int
	)

	if handle, err = m.scopeHandle(scope); err != nil {
		return false, err
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_completed(handle)
	switch status {
	case C.NNMetalStatusSuccess:
		return true, nil
	case C.NNMetalStatusUnavailable:
		return false, nil
	default:
		err = m.lastError("inspect Metal command completion")
		return false, err
	}
}

func (m *metalBackend) wait(scope any) (err error) {
	var (
		handle C.NNMetalScope
		status C.int
	)

	if handle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_scope_wait(handle)
	if status != C.NNMetalStatusSuccess {
		err = m.lastError("wait for Metal command scope")
		return err
	}

	return nil
}

func (m *metalBackend) releaseScope(scope any) (err error) {
	var (
		handle C.NNMetalScope
	)

	if handle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	C.nn_metal_scope_release(handle)
	return nil
}

func (m *metalBackend) resourceSnapshot() (snapshot ResourceSnapshot) {
	var value C.NNMetalResourceSnapshot

	C.nn_metal_resource_snapshot(&value)
	snapshot.LiveBuffers = uint64(value.liveBuffers)
	snapshot.LiveBufferBytes = uint64(value.liveBufferBytes)
	snapshot.PeakBuffers = uint64(value.peakBuffers)
	snapshot.PeakBufferBytes = uint64(value.peakBufferBytes)
	snapshot.LiveScopes = uint64(value.liveScopes)
	snapshot.PeakScopes = uint64(value.peakScopes)
	snapshot.CreatedBuffers = uint64(value.createdBuffers)
	snapshot.ReleasedBuffers = uint64(value.releasedBuffers)
	snapshot.CreatedScopes = uint64(value.createdScopes)
	snapshot.ReleasedScopes = uint64(value.releasedScopes)
	snapshot.SubmittedCommands = uint64(value.submittedCommands)
	snapshot.CompletedCommands = uint64(value.completedCommands)
	return snapshot
}

func (m *metalBackend) resetResourcePeaks() (err error) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if C.nn_metal_resource_reset() != C.NNMetalStatusSuccess {
		err = m.lastError("reset Metal resource counters")
		return err
	}

	return nil
}

func (m *metalBackend) testMissingKernel(name string) (err error) {
	var (
		nameValue *C.char
		status    C.int
	)

	nameValue = C.CString(name)
	defer C.free(unsafe.Pointer(nameValue))
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_test_missing_kernel(nameValue)
	if status != C.NNMetalStatusSuccess {
		err = m.lastError("create Metal test pipeline")
		return err
	}

	return nil
}

func (m *metalBackend) testCompileSource(source string) (err error) {
	var (
		sourceValue *C.char
		status      C.int
	)

	sourceValue = C.CString(source)
	defer C.free(unsafe.Pointer(sourceValue))
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_test_compile_source(sourceValue)
	if status != C.NNMetalStatusSuccess {
		err = m.lastError("compile Metal test shader")
		return err
	}

	return nil
}

func (m *metalBackend) testFailScope(scope any) (err error) {
	var (
		handle C.NNMetalScope
		status C.int
	)

	if handle, err = m.scopeHandle(scope); err != nil {
		return err
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status = C.nn_metal_test_scope_fail(handle)
	if status != C.NNMetalStatusSuccess {
		err = m.lastError("inject Metal command failure")
		return err
	}

	return nil
}

func (m *metalBackend) bufferHandle(handle any) (buffer C.NNMetalBuffer, err error) {
	var (
		pointer unsafe.Pointer
		ok      bool
	)

	if pointer, ok = handle.(unsafe.Pointer); !ok || pointer == nil {
		err = errors.New("metal: buffer handle is nil or invalid")
		return nil, err
	}

	buffer = C.NNMetalBuffer(pointer)
	return buffer, nil
}

func (m *metalBackend) scopeHandle(handle any) (scope C.NNMetalScope, err error) {
	var (
		pointer unsafe.Pointer
		ok      bool
	)

	if pointer, ok = handle.(unsafe.Pointer); !ok || pointer == nil {
		err = errors.New("metal: command scope handle is nil or invalid")
		return nil, err
	}

	scope = C.NNMetalScope(pointer)
	return scope, nil
}

// lastError must run on the same OS thread as the failed native call.
func (m *metalBackend) lastError(operation string) (err error) {
	var message string

	message = C.GoString(C.nn_metal_last_error())
	if message == "" {
		message = "unknown Metal error"
	}
	err = fmt.Errorf("%s: %s", operation, message)
	return err
}
