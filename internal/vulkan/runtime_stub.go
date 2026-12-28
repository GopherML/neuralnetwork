//go:build !cgo || !vulkan || purego || (!linux && !darwin)

package vulkan

// Runtime is unavailable when built without cgo and the vulkan build tag.
type Runtime struct{}

// Buffer is unavailable when built without cgo and the vulkan build tag.
type Buffer struct{}

// Scope is unavailable when built without cgo and the vulkan build tag.
type Scope struct{}

// DefaultRuntime returns ErrBackendUnavailable in non-Vulkan builds.
func DefaultRuntime() (*Runtime, error) {
	return nil, ErrBackendUnavailable
}

// Open returns ErrBackendUnavailable in non-Vulkan builds.
func Open(...Option) (*Runtime, error) {
	return nil, ErrBackendUnavailable
}

func (*Runtime) DeviceInfo() DeviceInfo                { return DeviceInfo{} }
func (*Runtime) MaxBufferLength() uint64               { return 0 }
func (*Runtime) ResourceSnapshot() ResourceSnapshot    { return ResourceSnapshot{} }
func (*Runtime) Close() error                          { return nil }
func (*Runtime) NewBuffer(uint64) (*Buffer, error)     { return nil, ErrBackendUnavailable }
func (*Runtime) NewByteBuffer(uint64) (*Buffer, error) { return nil, ErrBackendUnavailable }
func (*Runtime) NewScope() (*Scope, error)             { return nil, ErrBackendUnavailable }

func (*Buffer) ByteSize() uint64              { return 0 }
func (*Buffer) Count() uint64                 { return 0 }
func (*Buffer) Offset() uint64                { return 0 }
func (*Buffer) UsesStaging() bool             { return false }
func (*Buffer) Upload([]float32) error        { return ErrBackendUnavailable }
func (*Buffer) Download([]float32) error      { return ErrBackendUnavailable }
func (*Buffer) UploadUint16([]uint16) error   { return ErrBackendUnavailable }
func (*Buffer) DownloadUint16([]uint16) error { return ErrBackendUnavailable }
func (*Buffer) UploadBytes([]byte) error      { return ErrBackendUnavailable }
func (*Buffer) DownloadBytes([]byte) error    { return ErrBackendUnavailable }
func (*Buffer) Release()                      {}

func (*Scope) EncodeFill(*Buffer, float32) error                     { return ErrBackendUnavailable }
func (*Scope) EncodeCopy(*Buffer, *Buffer) error                     { return ErrBackendUnavailable }
func (*Scope) EncodeElementwise(*Buffer, *Buffer, *Buffer, Op) error { return ErrBackendUnavailable }
func (*Scope) EncodeMatMul(*Buffer, *Buffer, *Buffer, uint32, uint32, uint32, bool) error {
	return ErrBackendUnavailable
}
func (*Scope) Commit() error  { return ErrBackendUnavailable }
func (*Scope) Wait() error    { return ErrBackendUnavailable }
func (*Scope) Release() error { return nil }
