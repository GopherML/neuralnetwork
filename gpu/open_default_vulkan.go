//go:build cgo && vulkan && !metal && !purego && (linux || darwin)

package gpu

import (
	"errors"
	"fmt"
)

func openDefaultBackend() (out *Device, err error) {
	out, err = OpenVulkan()
	if err != nil {
		if errors.Is(err, ErrBackendUnavailable) {
			return nil, fmt.Errorf("%w: %w", ErrUnavailable, err)
		}
		return nil, err
	}
	return out, nil
}
