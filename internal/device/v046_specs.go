package device

// GridSample2DWeightedReduceSpec configures a fused 4D NCHW GridSample2D +
// attention-weight multiply + sampling-point sum dispatch.
type GridSample2DWeightedReduceSpec struct {
	Batch        uint32
	Channels     uint32
	InH          uint32
	InW          uint32
	Queries      uint32
	Points       uint32
	Mode         uint32 // 0 = bilinear, 1 = nearest
	PaddingMode  uint32 // 0 = zeros, 1 = border, 2 = reflection
	AlignCorners bool
	GridScale    float32
	GridBias     float32
	TransposeOut bool // false = [N, C, Q], true = [Q, N*C]
	Float16      bool
}
