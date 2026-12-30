package device

// WhereSpec describes a coalesced row-major ternary NumPy broadcast up to
// rank 6. Zero input strides denote broadcast axes.
type WhereSpec struct {
	Rank        uint32
	Count       uint32
	Dims        [6]uint32
	OutStrides  [6]uint32
	CondStrides [6]uint32
	XStrides    [6]uint32
	YStrides    [6]uint32
	Float16     bool
	Int32       bool
	CondInt32   bool
}
