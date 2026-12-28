package device

// TopKSpec describes a TopK selection along a single tensor axis.
type TopKSpec struct {
	Outer    uint32
	AxisSize uint32
	Inner    uint32
	K        uint32
	Largest  bool
	Sorted   bool
	Float16  bool
}
