package device

// QKVRoPEAppendKVSpec describes a fused packed Q|K|V split, rotary pair
// rotation on Q and K, and KV-cache append operation.
type QKVRoPEAppendKVSpec struct {
	Rows         uint32
	QHeads       uint32
	KVHeads      uint32
	HeadWidth    uint32
	Position     uint32
	TableOffset  uint32
	Plane        uint32
	CacheFloat16 bool
}
