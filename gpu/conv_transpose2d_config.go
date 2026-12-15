package gpu

// ConvTranspose2DConfig specifies explicit NCHW 2D transposed convolution
// geometry. StrideH, StrideW, DilationH, DilationW, and Group must be positive;
// PadTop, PadBottom, PadLeft, and PadRight must be nonnegative.
type ConvTranspose2DConfig struct {
	StrideH   int
	StrideW   int
	PadTop    int
	PadBottom int
	PadLeft   int
	PadRight  int
	DilationH int
	DilationW int
	Group     int
}
