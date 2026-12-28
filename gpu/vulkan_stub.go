//go:build !cgo || !vulkan || purego || (!linux && !darwin)

package gpu

// OpenVulkan opens a logical handle to the system's default Vulkan compute device.
// Without the vulkan build tag (and CGO on linux/darwin), it returns ErrBackendUnavailable.
func OpenVulkan() (out *Device, err error) {
	return nil, ErrBackendUnavailable
}
