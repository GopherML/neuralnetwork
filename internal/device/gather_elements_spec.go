package device

// GatherElementsMaxRank is the maximum tensor rank supported by GatherElements.
const GatherElementsMaxRank = 6

// GatherElementsSpec describes an ONNX GatherElements operation (up to 6D)
// for 4-byte (Float32/Int32) or 2-byte (Float16/BFloat16) data tensors with
// Int32 indices.
type GatherElementsSpec struct {
	Rank                uint32
	Axis                uint32
	Count               uint32
	DataAxisDim         uint32
	DataDims            [GatherElementsMaxRank]uint32
	DataStrides         [GatherElementsMaxRank]uint32
	OutDims             [GatherElementsMaxRank]uint32
	OutStrides          [GatherElementsMaxRank]uint32
	Outer               uint32
	OutAxisDim          uint32
	Inner               uint32
	MatchingNonAxisDims bool
	ElemBytes           uint32
}
