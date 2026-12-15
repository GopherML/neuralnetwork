package device

// Resize2DSpec describes checked 32-bit NCHW 2D spatial resize geometry for
// bilinear and bicubic Metal kernels.
type Resize2DSpec struct {
	Outer          uint32
	InH            uint32
	InW            uint32
	OutH           uint32
	OutW           uint32
	AlignCorners   bool
	CubicCoeffA    float32
	ExcludeOutside bool
	Float16        bool
}
