package device

// GridSampleMode selects interpolation for GridSample2D.
type GridSampleMode uint32

const (
	GridSampleBilinear GridSampleMode = iota
	GridSampleNearest
)

// GridSamplePaddingMode selects out-of-bounds coordinate handling for GridSample2D.
type GridSamplePaddingMode uint32

const (
	GridSamplePadZeros GridSamplePaddingMode = iota
	GridSamplePadBorder
	GridSamplePadReflection
)

// GridSample2DSpec describes a 4D NCHW grid_sample operation for Float32 or
// Float16 tensors.
type GridSample2DSpec struct {
	Batch        uint32
	Channels     uint32
	InH          uint32
	InW          uint32
	OutH         uint32
	OutW         uint32
	Mode         GridSampleMode
	PaddingMode  GridSamplePaddingMode
	AlignCorners bool
	Float16      bool
}
