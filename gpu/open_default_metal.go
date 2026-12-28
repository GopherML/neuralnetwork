//go:build darwin && arm64 && cgo && metal && !purego

package gpu

import (
	"fmt"
	"runtime"

	"github.com/GopherML/neuralnetwork/internal/device"
)

func openDefaultBackend() (out *Device, err error) {
	if runtime.GOOS != "darwin" || runtime.GOARCH != "arm64" {
		return nil, ErrUnavailable
	}

	var (
		native    *device.Runtime
		available bool
	)

	if native, available, err = device.ExperimentalRuntime(); err != nil {
		return nil, fmt.Errorf("gpu: open default device: %w", err)
	}
	if !available {
		return nil, ErrUnavailable
	}

	return newDevice(metalBackend{runtime: native}, native.MaxBufferLength()), nil
}
