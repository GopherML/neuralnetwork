//go:build !cgo || !vulkan || purego || (!linux && !darwin)

package vulkan

import (
	"errors"
	"testing"
)

func TestStubUnavailable(t *testing.T) {
	if rt, err := Open(); !errors.Is(err, ErrBackendUnavailable) || rt != nil {
		t.Fatalf("Open() = (%v, %v), want (nil, ErrBackendUnavailable)", rt, err)
	}
	if rt, err := DefaultRuntime(); !errors.Is(err, ErrBackendUnavailable) || rt != nil {
		t.Fatalf("DefaultRuntime() = (%v, %v), want (nil, ErrBackendUnavailable)", rt, err)
	}
}
