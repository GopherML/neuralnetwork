//go:build cgo && vulkan && !purego && (linux || darwin)

package vulkan

import (
	"errors"
	"math"
	"os"
	"os/exec"
	"testing"
)

func TestDeviceDiscovery(t *testing.T) {
	rt, err := Open()
	if errors.Is(err, ErrBackendUnavailable) {
		t.Skipf("Vulkan backend unavailable: %v", err)
	}
	if err != nil {
		t.Fatalf("Open() failed: %v", err)
	}
	defer func() {
		if closeErr := rt.Close(); closeErr != nil {
			t.Fatalf("Close() failed: %v", closeErr)
		}
	}()

	info := rt.DeviceInfo()
	t.Logf("Vulkan DeviceInfo: name=%q type=%s vendor=0x%04x device=0x%04x api=%s driver=%d maxSharedMem=%d maxMemAllocs=%d maxStorageRange=%d minOffsetAlign=%d subgroupSize=%d fp16=%t storage16=%t coopMat=%t isUMA=%t",
		info.Name,
		info.DeviceType,
		info.VendorID,
		info.DeviceID,
		info.APIVersionString(),
		info.DriverVersion,
		info.MaxComputeSharedMemorySize,
		info.MaxMemoryAllocationCount,
		info.MaxStorageBufferRange,
		info.MinStorageBufferOffsetAlignment,
		info.SubgroupSize,
		info.HasFloat16,
		info.Has16BitStorage,
		info.HasCooperativeMatrix,
		info.IsUMA,
	)

	if info.Name == "" {
		t.Fatal("expected non-empty physical device name")
	}
	if info.MaxComputeSharedMemorySize < 16384 {
		t.Fatalf("unexpectedly small maxComputeSharedMemorySize: %d", info.MaxComputeSharedMemorySize)
	}
	if info.MaxMemoryAllocationCount == 0 {
		t.Fatal("expected non-zero maxMemoryAllocationCount")
	}
}

func TestErrBackendUnavailableFallback(t *testing.T) {
	if os.Getenv("GOPHERML_VULKAN_UNAVAILABLE_CHILD") == "1" {
		rt, err := Open()
		if !errors.Is(err, ErrBackendUnavailable) {
			t.Fatalf("expected ErrBackendUnavailable, got rt=%v err=%v", rt, err)
		}
		if rt != nil {
			_ = rt.Close()
			t.Fatal("expected nil Runtime when unavailable")
		}
		return
	}

	exe, err := os.Executable()
	if err != nil {
		t.Fatalf("os.Executable: %v", err)
	}
	cmd := exec.Command(exe, "-test.run=^TestErrBackendUnavailableFallback$", "-test.v")
	cmd.Env = append(os.Environ(),
		"GOPHERML_VULKAN_UNAVAILABLE_CHILD=1",
		"VK_ICD_FILENAMES=/nonexistent.json",
		"VK_DRIVER_FILES=/nonexistent.json",
	)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("subprocess fallback test failed: %v\noutput:\n%s", err, string(out))
	}
}

func TestSlabAllocator500Plus(t *testing.T) {
	rt, err := Open()
	if errors.Is(err, ErrBackendUnavailable) {
		t.Skipf("Vulkan backend unavailable: %v", err)
	}
	if err != nil {
		t.Fatalf("Open() failed: %v", err)
	}
	defer func() { _ = rt.Close() }()

	align := uint64(256)
	if infoAlign := rt.DeviceInfo().MinStorageBufferOffsetAlignment; infoAlign > align {
		align = nextPowerOfTwo(infoAlign)
	}

	const total = 600
	bufs := make([]*Buffer, 0, total)
	for i := 0; i < total; i++ {
		elemCount := uint64(1 + (i%128)*4)
		b, err := rt.NewBuffer(elemCount)
		if err != nil {
			t.Fatalf("NewBuffer(%d) #%d failed: %v", elemCount, i, err)
		}
		if b.Offset()%align != 0 {
			t.Fatalf("buffer #%d offset %d not aligned to %d", i, b.Offset(), align)
		}
		bufs = append(bufs, b)
	}

	snap := rt.ResourceSnapshot()
	t.Logf("After %d allocations: slabs=%d slabBytes=%d liveBuffers=%d liveBytes=%d",
		total, snap.SlabCount, snap.SlabBytes, snap.LiveBuffers, snap.LiveBufferBytes)
	if snap.SlabCount == 0 || snap.SlabCount > 2 {
		t.Fatalf("expected 1..2 slabs for %d buffers, got %d", total, snap.SlabCount)
	}
	if snap.LiveBuffers != total {
		t.Fatalf("liveBuffers = %d, want %d", snap.LiveBuffers, total)
	}

	// Free half (alternating indices to test coalescing and reuse).
	for i := 0; i < total; i += 2 {
		bufs[i].Release()
		bufs[i] = nil
	}

	// Reallocate 300 buffers and confirm no new slab is needed.
	for i := 0; i < total; i += 2 {
		elemCount := uint64(1 + (i%128)*4)
		b, err := rt.NewBuffer(elemCount)
		if err != nil {
			t.Fatalf("realloc NewBuffer #%d failed: %v", i, err)
		}
		bufs[i] = b
	}

	snapAfterReuse := rt.ResourceSnapshot()
	if snapAfterReuse.SlabCount > snap.SlabCount {
		t.Fatalf("slab count grew during reuse from %d to %d", snap.SlabCount, snapAfterReuse.SlabCount)
	}

	for _, b := range bufs {
		b.Release()
	}
	snapEnd := rt.ResourceSnapshot()
	if snapEnd.LiveBuffers != 0 || snapEnd.LiveBufferBytes != 0 {
		t.Fatalf("expected 0 live buffers after release, got %+v", snapEnd)
	}
}

func TestStagingRingCopyPath(t *testing.T) {
	rt, err := Open(WithForceStaging(true))
	if errors.Is(err, ErrBackendUnavailable) {
		t.Skipf("Vulkan backend unavailable: %v", err)
	}
	if err != nil {
		t.Fatalf("Open(WithForceStaging(true)) failed: %v", err)
	}
	defer func() { _ = rt.Close() }()

	const (
		m = 19
		k = 23
		n = 17
	)
	aBuf, err := rt.NewBuffer(m * k)
	if err != nil {
		t.Fatalf("NewBuffer A: %v", err)
	}
	defer aBuf.Release()
	bBuf, err := rt.NewBuffer(k * n)
	if err != nil {
		t.Fatalf("NewBuffer B: %v", err)
	}
	defer bBuf.Release()
	cBuf, err := rt.NewBuffer(m * n)
	if err != nil {
		t.Fatalf("NewBuffer C: %v", err)
	}
	defer cBuf.Release()

	if !aBuf.UsesStaging() || !bBuf.UsesStaging() || !cBuf.UsesStaging() {
		t.Fatal("expected forced staging ring buffers to report UsesStaging() == true")
	}

	a := make([]float32, m*k)
	b := make([]float32, k*n)
	for i := range a {
		a[i] = float32((i%13)-6) * 0.25
	}
	for i := range b {
		b[i] = float32((i%11)-5) * 0.2
	}
	if err := aBuf.Upload(a); err != nil {
		t.Fatalf("staging upload A: %v", err)
	}
	if err := bBuf.Upload(b); err != nil {
		t.Fatalf("staging upload B: %v", err)
	}

	scope, err := rt.NewScope()
	if err != nil {
		t.Fatalf("NewScope: %v", err)
	}
	defer func() { _ = scope.Release() }()
	if err := scope.EncodeMatMul(aBuf, bBuf, cBuf, m, n, k, false); err != nil {
		t.Fatalf("EncodeMatMul: %v", err)
	}
	if err := scope.Commit(); err != nil {
		t.Fatalf("Commit: %v", err)
	}
	if err := scope.Wait(); err != nil {
		t.Fatalf("Wait: %v", err)
	}

	got := make([]float32, m*n)
	if err := cBuf.Download(got); err != nil {
		t.Fatalf("staging download C: %v", err)
	}

	snap := rt.ResourceSnapshot()
	if snap.StagingUploads < 2 || snap.StagingDownloads < 1 {
		t.Fatalf("expected staging uploads >= 2 and downloads >= 1, got %+v", snap)
	}
	if snap.DirectUploads != 0 || snap.DirectDownloads != 0 {
		t.Fatalf("expected 0 direct uploads/downloads when staging forced, got %+v", snap)
	}
	if snap.SubmittedCommands != 1 || snap.CompletedCommands != 1 {
		t.Fatalf("expected 1 submitted/completed command, got %+v", snap)
	}

	var maxAbs float64
	for row := 0; row < m; row++ {
		for col := 0; col < n; col++ {
			var want float64
			for inner := 0; inner < k; inner++ {
				want += float64(a[row*k+inner]) * float64(b[inner*n+col])
			}
			v := got[row*n+col]
			if math.IsNaN(float64(v)) {
				t.Fatalf("NaN at (%d,%d)", row, col)
			}
			if diff := math.Abs(float64(v) - want); diff > maxAbs {
				maxAbs = diff
			}
		}
	}
	if maxAbs >= 1e-4 {
		t.Fatalf("staging matmul max_abs=%g >= 1e-4", maxAbs)
	}
}
