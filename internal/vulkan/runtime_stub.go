//go:build !cgo || !vulkan || purego || (!linux && !darwin)

package vulkan

import "github.com/GopherML/neuralnetwork/internal/device"

// Runtime is unavailable when built without cgo and the vulkan build tag.
type Runtime struct{}

// Buffer is unavailable when built without cgo and the vulkan build tag.
type Buffer struct{}

// Scope is unavailable when built without cgo and the vulkan build tag.
type Scope struct{}

// DefaultRuntime returns ErrBackendUnavailable in non-Vulkan builds.
func DefaultRuntime() (*Runtime, error) {
	return nil, ErrBackendUnavailable
}

// Open returns ErrBackendUnavailable in non-Vulkan builds.
func Open(...Option) (*Runtime, error) {
	return nil, ErrBackendUnavailable
}

func (*Runtime) DeviceInfo() DeviceInfo                { return DeviceInfo{} }
func (*Runtime) MaxBufferLength() uint64               { return 0 }
func (*Runtime) ResourceSnapshot() ResourceSnapshot    { return ResourceSnapshot{} }
func (*Runtime) Close() error                          { return nil }
func (*Runtime) NewBuffer(uint64) (*Buffer, error)     { return nil, ErrBackendUnavailable }
func (*Runtime) NewByteBuffer(uint64) (*Buffer, error) { return nil, ErrBackendUnavailable }
func (*Runtime) NewScope() (*Scope, error)             { return nil, ErrBackendUnavailable }

func (*Buffer) ByteSize() uint64              { return 0 }
func (*Buffer) Count() uint64                 { return 0 }
func (*Buffer) Offset() uint64                { return 0 }
func (*Buffer) UsesStaging() bool             { return false }
func (*Buffer) Upload([]float32) error        { return ErrBackendUnavailable }
func (*Buffer) Download([]float32) error      { return ErrBackendUnavailable }
func (*Buffer) UploadUint16([]uint16) error   { return ErrBackendUnavailable }
func (*Buffer) DownloadUint16([]uint16) error { return ErrBackendUnavailable }
func (*Buffer) UploadBytes([]byte) error      { return ErrBackendUnavailable }
func (*Buffer) DownloadBytes([]byte) error    { return ErrBackendUnavailable }
func (*Buffer) Release()                      {}

func (*Scope) EncodeFill(*Buffer, float32) error                     { return ErrBackendUnavailable }
func (*Scope) EncodeFillFloat16(*Buffer, float32) error              { return ErrBackendUnavailable }
func (*Scope) EncodeFillInt32(*Buffer, int32) error                  { return ErrBackendUnavailable }
func (*Scope) EncodeCopy(*Buffer, *Buffer) error                     { return ErrBackendUnavailable }
func (*Scope) EncodeElementwise(*Buffer, *Buffer, *Buffer, Op) error { return ErrBackendUnavailable }
func (*Scope) EncodeMatMul(*Buffer, *Buffer, *Buffer, uint32, uint32, uint32, bool) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeMatMulTyped(*Buffer, *Buffer, *Buffer, uint32, uint32, uint32, bool, uint32, uint32, uint32) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeMatMulLeftTranspose(*Buffer, *Buffer, *Buffer, uint32, uint32, uint32, uint32, uint32, uint32) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeBatchedMatMul(*Buffer, *Buffer, *Buffer, device.BatchedMatMulSpec) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeTranspose(*Buffer, *Buffer, device.TransposeSpec) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeLayerNorm(*Buffer, *Buffer, *Buffer, *Buffer, uint32, uint32, float32, bool, uint32, uint32) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeLayerNormChannelFirst(*Buffer, *Buffer, *Buffer, *Buffer, uint32, uint32, uint32, float32, bool, uint32, uint32) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeSoftmax(*Buffer, *Buffer, uint32, uint32, uint32, bool) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeSDPA(*Buffer, *Buffer, *Buffer, *Buffer, *Buffer, device.SDPASpec) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeAttentionMath(device.AttentionMathOperation, *Buffer, *Buffer, *Buffer, *Buffer, [6]uint32, uint32) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeKVAppend(*Buffer, *Buffer, *Buffer, uint32, uint32, bool) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeBroadcast(*Buffer, *Buffer, *Buffer, device.BroadcastOperation, device.BroadcastSpec) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeLogicalNot(*Buffer, *Buffer, uint32) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeAddRowVector(*Buffer, *Buffer, uint32, uint32, bool) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeScale(*Buffer, *Buffer, float32, bool) error { return ErrBackendUnavailable }
func (*Scope) EncodeConcat([]*Buffer, *Buffer, device.ConcatSpec) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeSliceAxis(*Buffer, *Buffer, device.SliceAxisSpec) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeClip(*Buffer, *Buffer, float32, float32, bool) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeQuantizeDequantize(*Buffer, *Buffer, float32, float32, float32, float32, bool) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeDynamicQuantize(*Buffer, *Buffer, *Buffer, bool) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeWhere(*Buffer, *Buffer, *Buffer, *Buffer, device.WhereSpec) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeCast(*Buffer, *Buffer, uint32, uint32, uint32) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeConv2D(*Buffer, *Buffer, *Buffer, *Buffer, device.Conv2DSpec) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeConvTranspose2D(*Buffer, *Buffer, *Buffer, *Buffer, device.ConvTranspose2DSpec) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodePool2D(*Buffer, *Buffer, device.Pool2DSpec) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeBatchNorm(*Buffer, *Buffer, *Buffer, *Buffer, *Buffer, *Buffer, uint32, uint32, uint32, float32, bool) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeResizeNearest2D(*Buffer, *Buffer, uint32, uint32, uint32, uint32, uint32, bool) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeResizeBilinear2D(*Buffer, *Buffer, device.Resize2DSpec) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeResizeBicubic2D(*Buffer, *Buffer, device.Resize2DSpec) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodePad(*Buffer, *Buffer, device.PadSpec) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodePadInt32(*Buffer, *Buffer, device.PadSpec, int32) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeLeakyReLU(*Buffer, *Buffer, float32, bool) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeGridSample2D(*Buffer, *Buffer, *Buffer, device.GridSample2DSpec) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeTopK(*Buffer, *Buffer, *Buffer, device.TopKSpec) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeGatherElements(*Buffer, *Buffer, *Buffer, device.GatherElementsSpec) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeGatherRows(*Buffer, *Buffer, uint64, []int64, uint32, uint32) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeTile(*Buffer, *Buffer, device.TileSpec) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeReduceSum(*Buffer, *Buffer, uint32, uint32, uint32, bool) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeReduceSumInt32(*Buffer, *Buffer, uint32, uint32, uint32) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeReduceMinMax(*Buffer, *Buffer, uint32, uint32, uint32, bool, bool) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeArgMax(*Buffer, *Buffer, uint32, uint32, bool) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeSwiGLUSplit(*Buffer, *Buffer, uint32, uint32, bool) error {
	return ErrBackendUnavailable
}
func (*Scope) Commit() error { return ErrBackendUnavailable }
func (*Scope) Wait() error   { return ErrBackendUnavailable }
func (*Scope) EncodeBatchedMatMulBiasAct(_, _, _, _ *Buffer, _ device.BatchedMatMulSpec) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeChannelScaleResidualAdd(_, _, _, _ *Buffer, _, _ uint32, _ bool, _ uint32) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeChannelScaleAddLayerNorm(_, _, _, _, _, _, _ *Buffer, _, _ uint32, _ float32, _ bool, _, _, _ uint32) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeSplitQKVTranspose4D(_, _, _, _, _ *Buffer, _, _, _, _ uint32, _ bool, _ uint32) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeGridSample2DWeightedReduce(_, _, _, _ *Buffer, _ device.GridSample2DWeightedReduceSpec) error {
	return ErrBackendUnavailable
}
func (*Scope) EncodeInverseSigmoidAddSigmoid(_, _, _ *Buffer, _ uint32, _ float32, _ bool) error {
	return ErrBackendUnavailable
}
func (*Scope) Release() error { return nil }
