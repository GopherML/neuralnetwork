package gpu

import (
	"errors"

	"github.com/GopherML/neuralnetwork/internal/vulkan"
)

var (
	// ErrUnavailable indicates that this build or machine cannot open a default GPU device.
	ErrUnavailable = errors.New("gpu: Metal device unavailable")
	// ErrBackendUnavailable indicates that the requested GPU backend (such as Vulkan)
	// has no available loader, driver/ICD, or compute-capable device in this build or environment.
	ErrBackendUnavailable = vulkan.ErrBackendUnavailable
	// ErrUnsupported indicates that an operation is not implemented on the active GPU backend.
	ErrUnsupported = errors.New("gpu: operation unsupported on backend")
	// ErrInvalid indicates an invalid argument or command-scope transition.
	ErrInvalid = errors.New("gpu: invalid argument or scope state")
	// ErrClosed indicates that the handle is closed or uninitialized.
	ErrClosed = errors.New("gpu: handle is closed")
	// ErrBusy indicates a conflicting tensor access or a device with live children.
	ErrBusy = errors.New("gpu: resource is busy")
	// ErrUninitialized indicates that the tensor needs a successful full write before it can be read.
	ErrUninitialized = errors.New("gpu: tensor has no readable values")
)
