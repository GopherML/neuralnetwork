package device

import (
	"errors"
	"strings"
	"testing"
)

func Test_ExecutionNilReceiver(t *testing.T) {
	var (
		nilExec *Execution
		rt      *Runtime
		pub     Publication
		err     error
	)

	rt = newRuntime(newTestBackend())
	pub = countingPublication(new(int))

	if NewExecution(nil) != nil {
		t.Fatal("NewExecution(nil) != nil")
	}
	if err = nilExec.Reset(rt); err == nil {
		t.Fatal("nil Reset returned nil error")
	}
	if nilExec.Runtime() != nil {
		t.Fatal("nil Runtime() != nil")
	}
	if err = nilExec.Bind("x"); err != nil {
		t.Fatalf("nil Bind returned error: %v", err)
	}
	if err = nilExec.MarkRead("x"); err != nil {
		t.Fatalf("nil MarkRead returned error: %v", err)
	}
	if used, err := nilExec.Uses("x"); err != nil || used {
		t.Fatalf("nil Uses = (%t, %v), want (false, nil)", used, err)
	}
	if nilExec.Active() || nilExec.Activated() || nilExec.Error() != nil {
		t.Fatal("nil Active/Activated/Error mismatch")
	}
	nilExec.RecordDevicePreparation(true, true, 16)
	nilExec.RecordDownload(16)
	if err = nilExec.RecordValidation("x", 1); err == nil {
		t.Fatal("nil RecordValidation returned nil error")
	}
	if validated, err := nilExec.Validated("x", 1); err != nil || validated {
		t.Fatalf("nil Validated = (%t, %v), want (false, nil)", validated, err)
	}
	if nilExec.CanEncodeAtomic(1, 0) {
		t.Fatal("nil CanEncodeAtomic = true, want false")
	}

	encodeNilChecks := []func() error{
		func() error { return nilExec.EncodeCopy(nil, nil, 0, pub) },
		func() error { return nilExec.EncodeFill(nil, 1, 0, pub) },
		func() error { return nilExec.EncodeDependentFill(nil, 1) },
		func() error { return nilExec.EncodeAddRowVector(nil, nil, 1, 1) },
		func() error { return nilExec.EncodeAddScaled(nil, nil, nil, 1, 0, pub) },
		func() error { return nilExec.EncodeReLU(nil, nil, 0, pub) },
		func() error { return nilExec.EncodeReLUBackward(nil, nil, nil, 0, pub) },
		func() error { return nilExec.EncodeSoftmaxRows(nil, nil, 1, 1, 0, pub) },
		func() error { return nilExec.EncodeSoftmaxRowsBackward(nil, nil, nil, 1, 1, 0, pub) },
		func() error { return nilExec.EncodeColumnSums(nil, nil, 1, 1, 0, pub) },
		func() error { return nilExec.EncodeAccumulateColumnSums(nil, nil, 1, 1) },
		func() error { return nilExec.EncodeCategoricalCrossEntropy(nil, nil, nil, 1, 1, 0.1, 0, pub) },
		func() error { return nilExec.EncodeCategoricalCrossEntropyGradient(nil, nil, nil, 1, 1, 0.1, 0, pub) },
		func() error { return nilExec.EncodeMatMul(nil, nil, nil, 1, 1, 1, 1, 1, 1, OperationMatMul, 0, pub) },
	}
	for index, fn := range encodeNilChecks {
		if err = fn(); err == nil {
			t.Fatalf("nil Encode check %d returned nil error", index)
		}
	}

	if err = nilExec.Barrier(BoundaryTopLevel); err != nil {
		t.Fatalf("nil Barrier returned error: %v", err)
	}
	if err = nilExec.Finish(); err != nil {
		t.Fatalf("nil Finish returned error: %v", err)
	}
	if err = nilExec.Abort(nil); err != nil {
		t.Fatalf("nil Abort returned error: %v", err)
	}
	if nilExec.Snapshot() != (ExecutionSnapshot{}) {
		t.Fatal("nil Snapshot != zero")
	}
}

func Test_ExecutionDiagnosticsResetAndCanEncodeAtomic(t *testing.T) {
	var (
		backendValue *testBackend
		rt           *Runtime
		exec         *Execution
		buf          *Buffer
		published    int
		err          error
	)

	backendValue = newTestBackend()
	rt = newRuntime(backendValue)
	exec = NewExecution(rt)
	if buf, err = rt.NewBuffer(2); err != nil {
		t.Fatalf("NewBuffer returned error: %v", err)
	}
	defer buf.Release()

	exec.RecordDevicePreparation(true, true, 128)
	exec.RecordDevicePreparation(false, true, 64)
	exec.RecordDownload(32)
	snap := exec.Snapshot()
	if snap.BufferCreations != 1 || snap.InputUploads != 2 || snap.InputUploadBytes != 192 ||
		snap.ResultDownloads != 1 || snap.ResultDownloadBytes != 32 {
		t.Fatalf("diagnostics snapshot = %+v", snap)
	}

	if exec.CanEncodeAtomic(0, 0) {
		t.Fatal("CanEncodeAtomic(0, 0) = true, want false")
	}
	if !exec.CanEncodeAtomic(1, executionTransientBytesLimit) {
		t.Fatal("CanEncodeAtomic at transient limit = false, want true")
	}
	if exec.CanEncodeAtomic(executionKernelLimit+1, 0) {
		t.Fatal("CanEncodeAtomic over kernel limit = true, want false")
	}
	if exec.CanEncodeAtomic(1, executionTransientBytesLimit+1) {
		t.Fatal("CanEncodeAtomic over transient limit = true, want false")
	}

	if err = exec.Reset(nil); err == nil {
		t.Fatal("Reset(nil) returned nil error")
	}
	if err = exec.Reset(rt); err == nil || !strings.Contains(err.Error(), "before cleanup completed") {
		t.Fatalf("Reset while active error = %v", err)
	}

	if exec.Activated() {
		t.Fatal("Activated before encode = true, want false")
	}
	if err = exec.EncodeFill(buf, 3, 16, countingPublication(&published)); err != nil {
		t.Fatalf("EncodeFill returned error: %v", err)
	}
	if !exec.Activated() {
		t.Fatal("Activated after encode = false, want true")
	}
	if exec.CanEncodeAtomic(executionKernelLimit, 0) {
		t.Fatal("CanEncodeAtomic over remaining kernels = true, want false")
	}
	if err = exec.Finish(); err != nil {
		t.Fatalf("Finish returned error: %v", err)
	}
	if exec.CanEncodeAtomic(1, 0) {
		t.Fatal("CanEncodeAtomic on closed execution = true, want false")
	}

	if err = exec.Reset(rt); err != nil {
		t.Fatalf("Reset after Finish returned error: %v", err)
	}
	if exec.Activated() || !exec.Active() || exec.Snapshot() != (ExecutionSnapshot{}) {
		t.Fatalf("state after Reset = (activated=%t active=%t snap=%+v)", exec.Activated(), exec.Active(), exec.Snapshot())
	}
}

func Test_ExecutionAllEncodeMethodsAndErrors(t *testing.T) {
	var (
		backendValue *testBackend
		rt           *Runtime
		exec         *Execution
		buf4         *Buffer
		buf4B        *Buffer
		buf4C        *Buffer
		buf2         *Buffer
		bufLoss      *Buffer
		published    int
		discarded    int
		pub          Publication
		invalidPub   Publication
		err          error
	)

	backendValue = newTestBackend()
	rt = newRuntime(backendValue)
	exec = NewExecution(rt)

	for _, pair := range []struct {
		target **Buffer
		count  uint64
	}{
		{&buf4, 4},
		{&buf4B, 4},
		{&buf4C, 4},
		{&buf2, 2},
		{&bufLoss, CategoricalCrossEntropyResultCount},
	} {
		if *pair.target, err = rt.NewBuffer(pair.count); err != nil {
			t.Fatalf("NewBuffer(%d) returned error: %v", pair.count, err)
		}
		defer (*pair.target).Release()
	}

	pub = trackedPublication(&published, &discarded)
	invalidPub = Publication{}

	// Invalid publication checks for every Encode method taking a Publication.
	invalidPubCalls := []func() error{
		func() error { return exec.EncodeCopy(buf4, buf4B, 0, invalidPub) },
		func() error { return exec.EncodeFill(buf4, 1, 0, invalidPub) },
		func() error { return exec.EncodeAddScaled(buf4, buf4B, buf4C, 1, 0, invalidPub) },
		func() error { return exec.EncodeReLU(buf4, buf4B, 0, invalidPub) },
		func() error { return exec.EncodeReLUBackward(buf4, buf4B, buf4C, 0, invalidPub) },
		func() error { return exec.EncodeSoftmaxRows(buf4, buf4B, 2, 2, 0, invalidPub) },
		func() error { return exec.EncodeSoftmaxRowsBackward(buf4, buf4B, buf4C, 2, 2, 0, invalidPub) },
		func() error { return exec.EncodeColumnSums(buf4, buf2, 2, 2, 0, invalidPub) },
		func() error {
			return exec.EncodeCategoricalCrossEntropy(buf4, buf4B, bufLoss, 2, 2, 1e-4, 0, invalidPub)
		},
		func() error {
			return exec.EncodeCategoricalCrossEntropyGradient(buf4, buf4B, buf4C, 2, 2, 1e-4, 0, invalidPub)
		},
		func() error {
			return exec.EncodeMatMul(buf4, buf4B, buf4C, 2, 2, 2, 2, 2, 2, OperationMatMul, 0, invalidPub)
		},
	}
	for index, fn := range invalidPubCalls {
		if err = fn(); !errors.Is(err, ErrInvalidPublication) {
			t.Fatalf("invalid publication check %d = %v, want ErrInvalidPublication", index, err)
		}
	}

	// Dependent calls before any pending publication must fail.
	if err = exec.EncodeDependentFill(buf4, 1); err == nil {
		t.Fatal("EncodeDependentFill without pending publication returned nil error")
	}
	if err = exec.EncodeAddRowVector(buf4, buf2, 2, 2); err == nil {
		t.Fatal("EncodeAddRowVector without pending publication returned nil error")
	}
	if err = exec.EncodeAccumulateColumnSums(buf4, buf2, 2, 2); err == nil {
		t.Fatal("EncodeAccumulateColumnSums without pending publication returned nil error")
	}

	// Happy paths for all Encode* methods.
	if err = buf4.Upload([]float32{1, -1, 2, -2}); err != nil {
		t.Fatalf("Upload buf4 returned error: %v", err)
	}
	if err = buf4B.Upload([]float32{1, 0, 0, 1}); err != nil {
		t.Fatalf("Upload buf4B returned error: %v", err)
	}
	if err = buf2.Upload([]float32{0.5, 0.5}); err != nil {
		t.Fatalf("Upload buf2 returned error: %v", err)
	}

	happyCalls := []struct {
		name string
		fn   func() error
	}{
		{"EncodeFill", func() error { return exec.EncodeFill(buf4C, 1, 4, pub) }},
		{"EncodeDependentFill", func() error { return exec.EncodeDependentFill(buf4C, 2) }},
		{"EncodeAddRowVector", func() error { return exec.EncodeAddRowVector(buf4C, buf2, 2, 2) }},
		{"EncodeCopy", func() error { return exec.EncodeCopy(buf4C, buf4, 4, pub) }},
		{"EncodeAddScaled", func() error { return exec.EncodeAddScaled(buf4, buf4B, buf4C, 0.5, 4, pub) }},
		{"EncodeReLU", func() error { return exec.EncodeReLU(buf4, buf4C, 4, pub) }},
		{"EncodeReLUBackward", func() error { return exec.EncodeReLUBackward(buf4, buf4B, buf4C, 4, pub) }},
		{"EncodeSoftmaxRows", func() error { return exec.EncodeSoftmaxRows(buf4, buf4C, 2, 2, 4, pub) }},
		{"EncodeSoftmaxRowsBackward", func() error { return exec.EncodeSoftmaxRowsBackward(buf4, buf4B, buf4C, 2, 2, 4, pub) }},
		{"EncodeColumnSums", func() error { return exec.EncodeColumnSums(buf4, buf2, 2, 2, 4, pub) }},
		{"EncodeAccumulateColumnSums", func() error { return exec.EncodeAccumulateColumnSums(buf4, buf2, 2, 2) }},
		{"EncodeCategoricalCrossEntropy", func() error {
			return exec.EncodeCategoricalCrossEntropy(buf4, buf4B, bufLoss, 2, 2, 1e-4, 4, pub)
		}},
		{"EncodeCategoricalCrossEntropyGradient", func() error {
			return exec.EncodeCategoricalCrossEntropyGradient(buf4, buf4B, buf4C, 2, 2, 1e-4, 4, pub)
		}},
		{"EncodeMatMul", func() error {
			return exec.EncodeMatMul(buf4, buf4B, buf4C, 2, 2, 2, 2, 2, 2, OperationMatMul, 4, pub)
		}},
	}
	for _, call := range happyCalls {
		if err = call.fn(); err != nil {
			t.Fatalf("%s returned error: %v", call.name, err)
		}
	}

	// Transient bytes limit forces a scope flush.
	if err = exec.EncodeFill(buf4C, 3, executionTransientBytesLimit, pub); err != nil {
		t.Fatalf("EncodeFill at transient limit returned error: %v", err)
	}
	if err = exec.Barrier(BoundaryHostMutation); err != nil {
		t.Fatalf("Barrier(BoundaryHostMutation) returned error: %v", err)
	}
	// Barrier with nil scope is a no-op.
	if err = exec.Barrier(BoundaryTopLevel); err != nil {
		t.Fatalf("Barrier with nil scope returned error: %v", err)
	}
	if err = exec.Finish(); err != nil {
		t.Fatalf("Finish returned error: %v", err)
	}
	if published != 12 || discarded != 0 {
		t.Fatalf("publications = (%d, %d), want (12, 0)", published, discarded)
	}

	// Test scope encode failure propagation for every Encode* method.
	failCalls := []struct {
		name string
		fn   func(*Execution) error
	}{
		{"EncodeCopy", func(e *Execution) error { return e.EncodeCopy(buf4, buf4B, 0, pub) }},
		{"EncodeFill", func(e *Execution) error { return e.EncodeFill(buf4, 1, 0, pub) }},
		{"EncodeAddScaled", func(e *Execution) error { return e.EncodeAddScaled(buf4, buf4B, buf4C, 1, 0, pub) }},
		{"EncodeReLU", func(e *Execution) error { return e.EncodeReLU(buf4, buf4B, 0, pub) }},
		{"EncodeReLUBackward", func(e *Execution) error { return e.EncodeReLUBackward(buf4, buf4B, buf4C, 0, pub) }},
		{"EncodeSoftmaxRows", func(e *Execution) error { return e.EncodeSoftmaxRows(buf4, buf4B, 2, 2, 0, pub) }},
		{"EncodeSoftmaxRowsBackward", func(e *Execution) error { return e.EncodeSoftmaxRowsBackward(buf4, buf4B, buf4C, 2, 2, 0, pub) }},
		{"EncodeColumnSums", func(e *Execution) error { return e.EncodeColumnSums(buf4, buf2, 2, 2, 0, pub) }},
		{"EncodeCategoricalCrossEntropy", func(e *Execution) error {
			return e.EncodeCategoricalCrossEntropy(buf4, buf4B, bufLoss, 2, 2, 1e-4, 0, pub)
		}},
		{"EncodeCategoricalCrossEntropyGradient", func(e *Execution) error {
			return e.EncodeCategoricalCrossEntropyGradient(buf4, buf4B, buf4C, 2, 2, 1e-4, 0, pub)
		}},
		{"EncodeMatMul", func(e *Execution) error {
			return e.EncodeMatMul(buf4, buf4B, buf4C, 2, 2, 2, 2, 2, 2, OperationMatMul, 0, pub)
		}},
	}
	for _, call := range failCalls {
		t.Run("fail_"+call.name, func(t *testing.T) {
			var e = NewExecution(rt)
			backendValue.encodeErr = errors.New("encode fail")
			err = call.fn(e)
			backendValue.encodeErr = nil
			if err == nil || !strings.Contains(err.Error(), "encode fail") {
				t.Fatalf("%s error = %v, want encode fail", call.name, err)
			}
			if e.Error() == nil {
				t.Fatalf("%s did not record execution error", call.name)
			}
			// Subsequent operations observe retained e.err.
			if err = e.EncodeFill(buf4, 1, 0, pub); err == nil {
				t.Fatal("EncodeFill after failure returned nil error")
			}
			if err = e.EncodeDependentFill(buf4, 1); err == nil {
				t.Fatal("EncodeDependentFill after failure returned nil error")
			}
			if err = e.Barrier(BoundaryTopLevel); err == nil {
				t.Fatal("Barrier after failure returned nil error")
			}
			if err = e.Finish(); err == nil {
				t.Fatal("Finish after failure returned nil error")
			}
		})
	}

	// Dependent encode failure paths.
	for _, dep := range []struct {
		name string
		fn   func(*Execution) error
	}{
		{"EncodeDependentFill", func(e *Execution) error { return e.EncodeDependentFill(buf4, 2) }},
		{"EncodeAddRowVector", func(e *Execution) error { return e.EncodeAddRowVector(buf4, buf2, 2, 2) }},
		{"EncodeAccumulateColumnSums", func(e *Execution) error { return e.EncodeAccumulateColumnSums(buf4, buf2, 2, 2) }},
	} {
		t.Run("fail_"+dep.name, func(t *testing.T) {
			var e = NewExecution(rt)
			if err = e.EncodeFill(buf4, 1, 0, pub); err != nil {
				t.Fatalf("EncodeFill returned error: %v", err)
			}
			backendValue.encodeErr = errors.New("dep fail")
			err = dep.fn(e)
			backendValue.encodeErr = nil
			if err == nil || !strings.Contains(err.Error(), "dep fail") {
				t.Fatalf("%s error = %v, want dep fail", dep.name, err)
			}
			_ = e.Abort(err)
		})
	}
}

func Test_ExecutionLifecycleEdgeErrors(t *testing.T) {
	var (
		backendValue *testBackend
		rt           *Runtime
		exec         *Execution
		buf          *Buffer
		err          error
	)

	backendValue = newTestBackend()
	rt = newRuntime(backendValue)
	if buf, err = rt.NewBuffer(2); err != nil {
		t.Fatalf("NewBuffer returned error: %v", err)
	}
	defer buf.Release()

	// Nil runtime execution.
	exec = &Execution{}
	if err = exec.EncodeFill(buf, 1, 0, countingPublication(new(int))); err == nil {
		t.Fatal("EncodeFill with nil runtime returned nil error")
	}
	if err = exec.EncodeDependentFill(buf, 1); err == nil {
		t.Fatal("EncodeDependentFill with nil runtime returned nil error")
	}

	// NewScope failure in prepareLocked.
	backendValue.newScopeErr = errors.New("scope create boom")
	exec = NewExecution(rt)
	if err = exec.EncodeFill(buf, 1, 0, countingPublication(new(int))); err == nil || !strings.Contains(err.Error(), "scope create boom") {
		t.Fatalf("NewScope error = %v", err)
	}
	backendValue.newScopeErr = nil
	_ = exec.Abort(nil)

	// Flush failure during transient rotation in prepareLocked.
	exec = NewExecution(rt)
	if err = exec.EncodeFill(buf, 1, 8, countingPublication(new(int))); err != nil {
		t.Fatalf("EncodeFill returned error: %v", err)
	}
	backendValue.commitErr = errors.New("commit boom")
	if err = exec.EncodeFill(buf, 2, executionTransientBytesLimit, countingPublication(new(int))); err == nil || !strings.Contains(err.Error(), "commit boom") {
		t.Fatalf("rotation commit error = %v", err)
	}
	backendValue.commitErr = nil
	_ = exec.Abort(nil)

	// Publish failure in flushLocked discards remaining publications.
	exec = NewExecution(rt)
	var firstDiscarded, secondDiscarded int
	badPub := Publication{
		Publish: func() error { return errors.New("publish boom") },
		Discard: func(error) error { firstDiscarded++; return nil },
	}
	secondPub := Publication{
		Publish: func() error { return nil },
		Discard: func(error) error { secondDiscarded++; return nil },
	}
	if err = exec.EncodeFill(buf, 1, 0, badPub); err != nil {
		t.Fatalf("EncodeFill badPub returned error: %v", err)
	}
	if err = exec.EncodeFill(buf, 2, 0, secondPub); err != nil {
		t.Fatalf("EncodeFill secondPub returned error: %v", err)
	}
	if err = exec.Finish(); err == nil || !strings.Contains(err.Error(), "publish boom") {
		t.Fatalf("Finish publish error = %v", err)
	}
	if firstDiscarded != 1 || secondDiscarded != 1 {
		t.Fatalf("discarded counts = (%d, %d), want (1, 1)", firstDiscarded, secondDiscarded)
	}

	// Closed execution errors on Encode*, EncodeDependent*, Barrier, Finish, Abort.
	if err = exec.EncodeFill(buf, 1, 0, secondPub); err == nil {
		t.Fatal("EncodeFill on closed execution returned nil error")
	}
	if err = exec.EncodeDependentFill(buf, 1); err == nil {
		t.Fatal("EncodeDependentFill on closed execution returned nil error")
	}
	if err = exec.Barrier(BoundaryTopLevel); err == nil {
		t.Fatal("Barrier on closed execution returned nil error")
	}
	if err = exec.Finish(); err == nil {
		t.Fatal("Finish on closed execution returned nil error")
	}
	if err = exec.Abort(nil); err != nil {
		t.Fatalf("Abort on closed execution returned error: %v", err)
	}

	// Abort with discard error and release error.
	exec = NewExecution(rt)
	errPub := Publication{
		Publish: func() error { return nil },
		Discard: func(error) error { return errors.New("discard boom") },
	}
	if err = exec.EncodeFill(buf, 1, 0, errPub); err != nil {
		t.Fatalf("EncodeFill returned error: %v", err)
	}
	backendValue.releaseErr = errors.New("release boom")
	err = exec.Abort(nil)
	backendValue.releaseErr = nil
	if err == nil || !strings.Contains(err.Error(), "discard boom") || !strings.Contains(err.Error(), "release boom") {
		t.Fatalf("Abort combined error = %v", err)
	}

	// detachBindings when adapter is unregistered.
	saveAndResetExecutionAdapter(t)
	exec = NewExecution(rt)
	exec.bindings = append(exec.bindings, "orphan")
	if err = exec.detachBindings(); err == nil || !strings.Contains(err.Error(), "not registered") {
		t.Fatalf("detachBindings without adapter error = %v", err)
	}
}
