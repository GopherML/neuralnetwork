//go:build (!darwin || !arm64 || !cgo || !metal || purego) && (!cgo || !vulkan || purego || (!linux && !darwin))

package gpu

func openDefaultBackend() (out *Device, err error) {
	return nil, ErrUnavailable
}
