package device

// SDPASpec describes fused multi-head scaled dot-product attention
// softmax(Q * K^T * Scale + Mask) * V over [Batch, Heads, SeqQ, HeadDim] x
// [Batch, Heads, SeqK, HeadDim] x [Batch, Heads, SeqK, ValueDim].
type SDPASpec struct {
	Batch        uint32
	Heads        uint32
	SeqQ         uint32
	SeqK         uint32
	HeadDim      uint32
	ValueDim     uint32
	Scale        float32
	HasMask      bool
	MaskStrides  [4]uint32
	Float16      bool
	TransposeOut bool
}
