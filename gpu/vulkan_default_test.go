//go:build cgo && vulkan && !metal && !purego && (linux || darwin)

package gpu

import (
	"errors"
	"testing"
)

func TestVulkanOpenDefaultUsesVulkan(t *testing.T) {
	d, err := OpenDefault()
	if errors.Is(err, ErrBackendUnavailable) || errors.Is(err, ErrUnavailable) {
		t.Skipf("Vulkan backend unavailable: %v", err)
	}
	requireError(t, err, nil)
	defer func() { requireError(t, d.Close(), nil) }()

	if _, ok := d.state.backend.(vulkanBackend); !ok {
		t.Fatalf("OpenDefault() backend = %T, want vulkanBackend", d.state.backend)
	}
}
