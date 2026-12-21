package device

// SliceAxisSpec describes a strided slice along one axis of a non-quantized
// tensor with logical shape [Outer, InAxis, Inner] into [Outer, OutAxis, Inner].
type SliceAxisSpec struct {
	Outer     uint32
	InAxis    uint32
	OutAxis   uint32
	Inner     uint32
	Start     int32
	Step      int32
	ElemBytes uint32
}
