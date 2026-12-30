package device

// BroadcastOperation identifies a binary broadcast kernel operation.
type BroadcastOperation uint32

// Keep these values in order with NNMetalBroadcastOperation.
const (
	// BroadcastAdd sums corresponding broadcast elements.
	BroadcastAdd BroadcastOperation = iota
	// BroadcastSub subtracts right from left across broadcast elements.
	BroadcastSub
	// BroadcastMul multiplies corresponding broadcast elements.
	BroadcastMul
	// BroadcastDiv divides left by right across broadcast elements.
	BroadcastDiv
	// BroadcastEqual compares left == right.
	BroadcastEqual
	// BroadcastGreater compares left > right.
	BroadcastGreater
	// BroadcastGreaterOrEqual compares left >= right, writing Int32 0/1.
	BroadcastGreaterOrEqual
	// BroadcastLess compares left < right, writing Int32 0/1.
	BroadcastLess
	// BroadcastLessOrEqual compares left <= right, writing Int32 0/1.
	BroadcastLessOrEqual
	// BroadcastLogicalAnd computes (left != 0) && (right != 0) on Int32 masks.
	BroadcastLogicalAnd
	// BroadcastLogicalOr computes (left != 0) || (right != 0) on Int32 masks.
	BroadcastLogicalOr
)
