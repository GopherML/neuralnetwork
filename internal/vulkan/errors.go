package vulkan

import "errors"

var (
	// ErrBackendUnavailable indicates that no usable Vulkan loader, ICD, or
	// compute-capable physical device is available in this build or environment.
	ErrBackendUnavailable = errors.New("vulkan: backend unavailable")
	// ErrUnsupported indicates that an operation is not implemented in Vulkan Wave V1.
	ErrUnsupported = errors.New("vulkan: operation unsupported in Wave V1")
	// ErrClosed indicates that the Vulkan runtime, buffer, or scope has been closed.
	ErrClosed = errors.New("vulkan: resource is closed")
	// ErrInvalid indicates an invalid argument or state transition.
	ErrInvalid = errors.New("vulkan: invalid argument")
)
