package device

import (
	"errors"
	"strings"
	"testing"
)

func Test_ResidencyNilAndConstructorErrors(t *testing.T) {
	var (
		nilResidency *Residency
		runtimeValue *Runtime
		err          error
	)

	if _, err = NewResidency(nil, 2); err == nil {
		t.Fatal("NewResidency(nil, 2) returned nil error")
	}
	if _, err = NewResidency(&Runtime{}, 2); err == nil {
		t.Fatal("NewResidency(empty runtime, 2) returned nil error")
	}
	runtimeValue = newRuntime(newTestBackend())
	if _, err = NewResidency(runtimeValue, 0); err == nil {
		t.Fatal("NewResidency(runtime, 0) returned nil error")
	}

	if nilResidency.Runtime() != nil {
		t.Fatal("nil residency Runtime() != nil")
	}
	if err = nilResidency.BindExecution(NewExecution(runtimeValue)); err == nil {
		t.Fatal("nil residency BindExecution returned nil error")
	}
	if nilResidency.Execution() != nil {
		t.Fatal("nil residency Execution() != nil")
	}
	if err = nilResidency.UnbindExecution(nil); err != nil {
		t.Fatalf("nil residency UnbindExecution returned error: %v", err)
	}
	if buf, ok := nilResidency.PendingBuffer(NewExecution(runtimeValue)); ok || buf != nil {
		t.Fatalf("nil residency PendingBuffer = (%v, %t), want (nil, false)", buf, ok)
	}
	if _, _, _, err = nilResidency.EnsureDevice([]float32{1}); err == nil {
		t.Fatal("nil residency EnsureDevice returned nil error")
	}
	if downloaded, err := nilResidency.EnsureHost([]float32{1}); err != nil || downloaded {
		t.Fatalf("nil residency EnsureHost = (%t, %v), want (false, nil)", downloaded, err)
	}
	if err = nilResidency.MarkHostWrite(); err != nil {
		t.Fatalf("nil residency MarkHostWrite returned error: %v", err)
	}
	if _, _, err = nilResidency.BeginDeviceWrite(); err == nil {
		t.Fatal("nil residency BeginDeviceWrite returned nil error")
	}
	if err = nilResidency.PublishDeviceWrite(nil); err == nil {
		t.Fatal("nil residency PublishDeviceWrite returned nil error")
	}
	if err = nilResidency.FailDeviceWrite(nil, nil); err == nil {
		t.Fatal("nil residency FailDeviceWrite returned nil error")
	}
	if err = nilResidency.RestoreCommitted(); err == nil {
		t.Fatal("nil residency RestoreCommitted returned nil error")
	}
	nilResidency.RecordDeviceCopy()
	if err = nilResidency.MarkPooled(); err != nil {
		t.Fatalf("nil residency MarkPooled returned error: %v", err)
	}
	if err = nilResidency.ReusePooled(); err != nil {
		t.Fatalf("nil residency ReusePooled returned error: %v", err)
	}
	if err = nilResidency.Release(); err != nil {
		t.Fatalf("nil residency Release returned error: %v", err)
	}
	if snap := nilResidency.Snapshot(); snap != (ResidencySnapshot{}) {
		t.Fatalf("nil residency Snapshot = %+v, want zero", snap)
	}
	nilResidency.discard()
}

func Test_ResidencyExecutionBindingAndPendingBuffer(t *testing.T) {
	var (
		rt1       *Runtime
		rt2       *Runtime
		exec1     *Execution
		exec2     *Execution
		otherRTEx *Execution
		res       *Residency
		pending   *Buffer
		gotBuf    *Buffer
		ok        bool
		err       error
	)

	rt1 = newRuntime(newTestBackend())
	rt2 = newRuntime(newTestBackend())
	exec1 = NewExecution(rt1)
	exec2 = NewExecution(rt1)
	otherRTEx = NewExecution(rt2)
	if res, err = NewResidency(rt1, 2); err != nil {
		t.Fatalf("NewResidency returned error: %v", err)
	}
	defer res.discard()

	if res.Runtime() != rt1 {
		t.Fatal("Runtime() mismatch")
	}
	if err = res.BindExecution(nil); err == nil {
		t.Fatal("BindExecution(nil) returned nil error")
	}
	if err = res.UnbindExecution(exec1); err != nil {
		t.Fatalf("UnbindExecution on unbound residency returned error: %v", err)
	}
	if err = res.BindExecution(otherRTEx); err == nil || !strings.Contains(err.Error(), "another runtime") {
		t.Fatalf("BindExecution wrong runtime error = %v", err)
	}
	if err = res.BindExecution(exec1); err != nil {
		t.Fatalf("BindExecution exec1 returned error: %v", err)
	}
	if err = res.BindExecution(exec1); err != nil {
		t.Fatalf("idempotent BindExecution exec1 returned error: %v", err)
	}
	if res.Execution() != exec1 {
		t.Fatal("Execution() != exec1")
	}
	if err = res.BindExecution(exec2); err == nil || !strings.Contains(err.Error(), "another execution") {
		t.Fatalf("BindExecution exec2 error = %v", err)
	}
	if err = res.UnbindExecution(exec2); err == nil || !strings.Contains(err.Error(), "mismatch") {
		t.Fatalf("UnbindExecution exec2 error = %v", err)
	}

	if gotBuf, ok = res.PendingBuffer(nil); ok || gotBuf != nil {
		t.Fatalf("PendingBuffer(nil) = (%v, %t), want (nil, false)", gotBuf, ok)
	}
	if gotBuf, ok = res.PendingBuffer(exec1); ok || gotBuf != nil {
		t.Fatalf("PendingBuffer before write = (%v, %t), want (nil, false)", gotBuf, ok)
	}
	if pending, _, err = res.BeginDeviceWrite(); err != nil {
		t.Fatalf("BeginDeviceWrite returned error: %v", err)
	}
	if gotBuf, ok = res.PendingBuffer(exec2); ok || gotBuf != nil {
		t.Fatalf("PendingBuffer wrong execution = (%v, %t), want (nil, false)", gotBuf, ok)
	}
	if gotBuf, ok = res.PendingBuffer(exec1); !ok || gotBuf != pending {
		t.Fatalf("PendingBuffer exec1 = (%v, %t), want (%v, true)", gotBuf, ok, pending)
	}
	if err = res.FailDeviceWrite(pending, nil); err != nil {
		t.Fatalf("FailDeviceWrite(nil cause) returned error: %v", err)
	}
	if snap := res.Snapshot(); snap.LastError == "" {
		t.Fatal("FailDeviceWrite(nil) did not set default LastError")
	}
	if err = res.RestoreCommitted(); err != nil {
		t.Fatalf("RestoreCommitted returned error: %v", err)
	}
	if err = res.UnbindExecution(exec1); err != nil {
		t.Fatalf("UnbindExecution exec1 returned error: %v", err)
	}
	if res.Execution() != nil {
		t.Fatal("Execution() != nil after UnbindExecution")
	}
}

func Test_ResidencyErrorBranchesAndStateCoverage(t *testing.T) {
	var (
		backendValue *testBackend
		rt           *Runtime
		res          *Residency
		pending      *Buffer
		host         []float32
		downloaded   bool
		err          error
	)

	backendValue = newTestBackend()
	rt = newRuntime(backendValue)
	if res, err = NewResidency(rt, 2); err != nil {
		t.Fatalf("NewResidency returned error: %v", err)
	}
	defer res.discard()
	host = []float32{1, 2}

	// Host length mismatches.
	if _, _, _, err = res.EnsureDevice([]float32{1}); err == nil {
		t.Fatal("EnsureDevice wrong length returned nil error")
	}
	if _, err = res.EnsureHost([]float32{1}); err == nil {
		t.Fatal("EnsureHost wrong length returned nil error")
	}

	// EnsureHost when already current is a no-op.
	if downloaded, err = res.EnsureHost(host); err != nil || downloaded {
		t.Fatalf("EnsureHost when host current = (%t, %v), want (false, nil)", downloaded, err)
	}

	// RestoreCommitted when not failed, ReusePooled when not pooled.
	if err = res.RestoreCommitted(); err == nil {
		t.Fatal("RestoreCommitted when not failed returned nil error")
	}
	if err = res.ReusePooled(); err == nil {
		t.Fatal("ReusePooled when not pooled returned nil error")
	}

	// Allocation and upload failures on EnsureDevice.
	backendValue.newBufferErr = errors.New("alloc fail")
	if _, _, _, err = res.EnsureDevice(host); err == nil || !strings.Contains(err.Error(), "alloc fail") {
		t.Fatalf("EnsureDevice alloc error = %v", err)
	}
	if _, _, err = res.BeginDeviceWrite(); err == nil || !strings.Contains(err.Error(), "alloc fail") {
		t.Fatalf("BeginDeviceWrite alloc error = %v", err)
	}
	backendValue.newBufferErr = nil

	backendValue.uploadErr = errors.New("upload fail")
	if _, _, _, err = res.EnsureDevice(host); err == nil || !strings.Contains(err.Error(), "upload fail") {
		t.Fatalf("EnsureDevice upload error = %v", err)
	}
	backendValue.uploadErr = nil

	// Unusable states: pending, failed, pooled.
	if pending, _, err = res.BeginDeviceWrite(); err != nil {
		t.Fatalf("BeginDeviceWrite returned error: %v", err)
	}
	if err = res.PublishDeviceWrite(nil); err == nil {
		t.Fatal("PublishDeviceWrite mismatch returned nil error")
	}
	if err = res.FailDeviceWrite(nil, errors.New("x")); err == nil {
		t.Fatal("FailDeviceWrite mismatch returned nil error")
	}
	if _, _, _, err = res.EnsureDevice(host); err == nil || !strings.Contains(err.Error(), "pending") {
		t.Fatalf("EnsureDevice while pending = %v", err)
	}
	if err = res.MarkPooled(); err == nil || !strings.Contains(err.Error(), "pending") {
		t.Fatalf("MarkPooled while pending = %v", err)
	}
	if err = res.PublishDeviceWrite(pending); err != nil {
		t.Fatalf("PublishDeviceWrite returned error: %v", err)
	}

	// Device-newer: Release must fail because host is stale; EnsureDevice avoids upload and keeps device-newer.
	if err = res.Release(); err == nil || !strings.Contains(err.Error(), "host value is stale") {
		t.Fatalf("Release when device-newer = %v", err)
	}
	if _, allocated, uploaded, err := res.EnsureDevice(host); err != nil || allocated || uploaded {
		t.Fatalf("EnsureDevice on device-newer = (alloc=%t, up=%t, err=%v)", allocated, uploaded, err)
	}
	if res.Snapshot().State != "device-newer" {
		t.Fatalf("state after EnsureDevice on device-newer = %q, want device-newer", res.Snapshot().State)
	}

	// Download failure in EnsureHost.
	backendValue.downloadErr = errors.New("download fail")
	if _, err = res.EnsureHost(host); err == nil || !strings.Contains(err.Error(), "download fail") {
		t.Fatalf("EnsureHost download error = %v", err)
	}
	backendValue.downloadErr = nil

	if downloaded, err = res.EnsureHost(host); err != nil || !downloaded {
		t.Fatalf("EnsureHost returned (%t, %v), want (true, nil)", downloaded, err)
	}
	res.RecordDeviceCopy()
	if res.Snapshot().DeviceCopies != 1 {
		t.Fatalf("DeviceCopies = %d, want 1", res.Snapshot().DeviceCopies)
	}

	// Pooled state checks.
	if err = res.MarkPooled(); err != nil {
		t.Fatalf("MarkPooled returned error: %v", err)
	}
	if err = res.MarkHostWrite(); err == nil || !strings.Contains(err.Error(), "pooled") {
		t.Fatalf("MarkHostWrite while pooled = %v", err)
	}
	if err = res.ReusePooled(); err != nil {
		t.Fatalf("ReusePooled returned error: %v", err)
	}
	if err = res.Release(); err != nil {
		t.Fatalf("Release returned error: %v", err)
	}
}

func Test_ResidencyInternalEdgeStatesAndRebase(t *testing.T) {
	var (
		rt  *Runtime
		res *Residency
		buf *Buffer
		err error
	)

	rt = newRuntime(newTestBackend())
	if res, err = NewResidency(rt, 2); err != nil {
		t.Fatalf("NewResidency returned error: %v", err)
	}
	defer res.discard()

	// Exercise EnsureDevice when neither host nor device matches logical revision.
	res.mutex.Lock()
	res.logicalRevision = 5
	res.hostRevision = 4
	res.deviceRevision = 4
	res.mutex.Unlock()
	if _, _, _, err = res.EnsureDevice([]float32{1, 2}); err == nil || !strings.Contains(err.Error(), "no committed current value") {
		t.Fatalf("EnsureDevice with no committed value = %v", err)
	}

	// Exercise EnsureDevice when buffer is nil (after host write) vs stale host with buffer allocated.
	if buf, err = rt.NewBuffer(2); err != nil {
		t.Fatalf("NewBuffer returned error: %v", err)
	}
	res.mutex.Lock()
	res.buffer = buf
	res.logicalRevision = 5
	res.hostRevision = 4
	res.deviceRevision = 4
	// Bypass initial check by testing stale host branch directly is guarded by line 175,
	// so test EnsureHost when deviceRevision != logicalRevision.
	res.hostRevision = 4
	res.deviceRevision = 3
	res.mutex.Unlock()
	if _, err = res.EnsureHost([]float32{1, 2}); err == nil || !strings.Contains(err.Error(), "not current") {
		t.Fatalf("EnsureHost when device stale = %v", err)
	}

	// Exercise rebaseForAdvance when logicalRevision == ^uint64(0).
	res.mutex.Lock()
	res.logicalRevision = ^uint64(0)
	res.hostRevision = ^uint64(0)
	res.deviceRevision = 10
	res.mutex.Unlock()
	if err = res.MarkHostWrite(); err != nil {
		t.Fatalf("MarkHostWrite at max revision returned error: %v", err)
	}
	if snap := res.Snapshot(); snap.LogicalRevision != 2 || snap.HostRevision != 2 || snap.DeviceRevision != 0 {
		t.Fatalf("rebased snapshot (host max) = %+v, want logical=2 host=2 device=0", snap)
	}

	res.mutex.Lock()
	res.logicalRevision = ^uint64(0)
	res.hostRevision = 10
	res.deviceRevision = ^uint64(0)
	res.mutex.Unlock()
	if err = res.MarkHostWrite(); err != nil {
		t.Fatalf("MarkHostWrite at max device revision returned error: %v", err)
	}
	if snap := res.Snapshot(); snap.LogicalRevision != 2 || snap.HostRevision != 2 || snap.DeviceRevision != 1 {
		t.Fatalf("rebased snapshot (device max) = %+v, want logical=2 host=2 device=1", snap)
	}

	// Exercise currentState() branches and pending buffer cleanup in releaseBuffersLocked().
	res.mutex.Lock()
	res.buffer.Release()
	res.buffer = nil
	res.logicalRevision = 2
	res.hostRevision = 2
	if got := res.currentState(); got != residencyStateHostNewer {
		res.mutex.Unlock()
		t.Fatalf("currentState(nil buffer, host current) = %s, want host-newer", got)
	}
	res.hostRevision = 1
	if got := res.currentState(); got != residencyStateReleased {
		res.mutex.Unlock()
		t.Fatalf("currentState(nil buffer, host stale) = %s, want released", got)
	}
	res.mutex.Unlock()

	if buf, err = rt.NewBuffer(2); err != nil {
		t.Fatalf("NewBuffer returned error: %v", err)
	}
	res.mutex.Lock()
	res.buffer = buf
	res.logicalRevision = 3
	res.hostRevision = 3
	res.deviceRevision = 2
	if got := res.currentState(); got != residencyStateHostNewer {
		res.mutex.Unlock()
		t.Fatalf("currentState(buffer, host current) = %s, want host-newer", got)
	}
	res.hostRevision = 1
	if got := res.currentState(); got != residencyStateReleased {
		res.mutex.Unlock()
		t.Fatalf("currentState(buffer, both stale) = %s, want released", got)
	}
	res.mutex.Unlock()

	// Exercise pendingBuffer cleanup in discard().
	res.mutex.Lock()
	res.state = residencyStateSynchronized
	res.mutex.Unlock()
	if _, _, err = res.BeginDeviceWrite(); err != nil {
		t.Fatalf("BeginDeviceWrite returned error: %v", err)
	}
	res.discard()
	if res.Snapshot().HasPendingBuffer || res.Snapshot().State != "released" {
		t.Fatalf("snapshot after discard = %+v, want released with no pending buffer", res.Snapshot())
	}

	if got := residencyState(99).String(); got != "unknown" {
		t.Fatalf("residencyState(99).String() = %q, want unknown", got)
	}
}
