package device

// ConvTranspose2DSpec describes checked 32-bit NCHW 2D transposed convolution
// geometry for Metal dispatch. Spatial, kernel, stride, pad, and dilation
// fields must fit within int32 so signed gather coordinate arithmetic in Metal
// cannot overflow.
type ConvTranspose2DSpec struct {
	Batch       uint32
	InChannels  uint32
	InH         uint32
	InW         uint32
	OutChannels uint32
	OutH        uint32
	OutW        uint32
	KernelH     uint32
	KernelW     uint32
	StrideH     uint32
	StrideW     uint32
	PadTop      uint32
	PadLeft     uint32
	DilationH   uint32
	DilationW   uint32
	Groups      uint32
	HasBias     bool
	Float16     bool
}
