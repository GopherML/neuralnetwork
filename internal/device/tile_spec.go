package device

// TileMaxRank is the maximum tensor rank supported by Tile.
const TileMaxRank = 6

// TileSpec describes an N-D tensor tiling operation (up to 6D) for 4-byte
// (Float32/Int32) or 2-byte (Float16/BFloat16) elements.
type TileSpec struct {
	Rank       uint32
	Count      uint32
	InDims     [TileMaxRank]uint32
	InStrides  [TileMaxRank]uint32
	OutStrides [TileMaxRank]uint32
	ElemBytes  uint32
}
