package device

// PadMode selects how out-of-bounds coordinates are resolved during Pad.
type PadMode uint32

const (
	PadModeConstant PadMode = iota
	PadModeReflect
	PadModeEdge
)

// PadMaxRank is the maximum tensor rank supported by Pad.
const PadMaxRank = 6

// PadSpec describes an N-D tensor padding operation (up to PadMaxRank) for
// FP32 or Float16 tensors.
type PadSpec struct {
	Rank          uint32
	Count         uint32
	Mode          PadMode
	ConstantValue float32
	InDims        [PadMaxRank]uint32
	OutDims       [PadMaxRank]uint32
	InStrides     [PadMaxRank]uint32
	OutStrides    [PadMaxRank]uint32
	PadBegin      [PadMaxRank]int32
	Float16       bool
}
