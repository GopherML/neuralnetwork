package device

import (
	"errors"
	"strings"
	"testing"
)

func saveAndResetExecutionAdapter(t *testing.T) {
	t.Helper()

	var (
		prevAdapter    ExecutionAdapter
		prevRegistered bool
	)

	executionAdapterMutex.Lock()
	prevAdapter = registeredAdapter
	prevRegistered = adapterRegistered
	registeredAdapter = ExecutionAdapter{}
	adapterRegistered = false
	executionAdapterMutex.Unlock()

	t.Cleanup(func() {
		executionAdapterMutex.Lock()
		registeredAdapter = prevAdapter
		adapterRegistered = prevRegistered
		executionAdapterMutex.Unlock()
	})
}

func Test_ExecutionAdapterLifecycleAndHooks(t *testing.T) {
	saveAndResetExecutionAdapter(t)

	var (
		err     error
		execVal *Execution
		handled bool
		loss    float32
	)

	// Unregistered state errors.
	if execVal, err = BoundExecution(nil); err != nil || execVal != nil {
		t.Fatalf("BoundExecution(nil) = (%v, %v), want (nil, nil)", execVal, err)
	}
	if _, err = BoundExecution("x"); err == nil {
		t.Fatal("BoundExecution unregistered returned nil error")
	}
	if _, err = ReLUForward("a", "b"); err == nil {
		t.Fatal("ReLUForward unregistered returned nil error")
	}
	if _, err = ReLUBackward("a", "b", "c"); err == nil {
		t.Fatal("ReLUBackward unregistered returned nil error")
	}
	if _, _, err = CategoricalCrossEntropyValue("a", "b", 1e-6); err == nil {
		t.Fatal("CategoricalCrossEntropyValue unregistered returned nil error")
	}
	if _, err = CategoricalCrossEntropyGradient("a", "b", "c", 1e-6); err == nil {
		t.Fatal("CategoricalCrossEntropyGradient unregistered returned nil error")
	}
	if _, err = SGD(nil, 0.01); err == nil {
		t.Fatal("SGD unregistered returned nil error")
	}
	if _, err = Reset("a"); err == nil {
		t.Fatal("Reset unregistered returned nil error")
	}

	// Incomplete adapter rejections.
	incomplete := []ExecutionAdapter{
		{Execution: func(any) (*Execution, error) { return nil, nil }, Unbind: func(any, *Execution) error { return nil }},
		{Bind: func(any, *Execution) (any, error) { return nil, nil }, Unbind: func(any, *Execution) error { return nil }},
		{Bind: func(any, *Execution) (any, error) { return nil, nil }, Execution: func(any) (*Execution, error) { return nil, nil }},
	}
	for index, candidate := range incomplete {
		if err = RegisterExecutionAdapter(candidate); err == nil {
			t.Fatalf("incomplete adapter %d registered without error", index)
		}
	}

	// Minimal adapter with nil optional hooks.
	minimal := ExecutionAdapter{
		Bind:      func(v any, _ *Execution) (any, error) { return v, nil },
		Execution: func(any) (*Execution, error) { return nil, nil },
		Unbind:    func(any, *Execution) error { return nil },
	}
	if err = RegisterExecutionAdapter(minimal); err != nil {
		t.Fatalf("RegisterExecutionAdapter minimal returned error: %v", err)
	}
	if err = RegisterExecutionAdapter(minimal); err == nil || !strings.Contains(err.Error(), "already registered") {
		t.Fatalf("duplicate RegisterExecutionAdapter error = %v", err)
	}
	if handled, err = ReLUForward("a", "b"); err != nil || handled {
		t.Fatalf("minimal ReLUForward = (%t, %v), want (false, nil)", handled, err)
	}
	if handled, err = ReLUBackward("a", "b", "c"); err != nil || handled {
		t.Fatalf("minimal ReLUBackward = (%t, %v), want (false, nil)", handled, err)
	}
	if loss, handled, err = CategoricalCrossEntropyValue("a", "b", 1e-6); err != nil || handled || loss != 0 {
		t.Fatalf("minimal CategoricalCrossEntropyValue = (%g, %t, %v), want (0, false, nil)", loss, handled, err)
	}
	if handled, err = CategoricalCrossEntropyGradient("a", "b", "c", 1e-6); err != nil || handled {
		t.Fatalf("minimal CategoricalCrossEntropyGradient = (%t, %v), want (false, nil)", handled, err)
	}
	if handled, err = SGD(nil, 0.1); err != nil || handled {
		t.Fatalf("minimal SGD = (%t, %v), want (false, nil)", handled, err)
	}
	if handled, err = Reset("a"); err != nil || handled {
		t.Fatalf("minimal Reset = (%t, %v), want (false, nil)", handled, err)
	}

	// Reset and register full adapter with all hooks populated.
	executionAdapterMutex.Lock()
	registeredAdapter = ExecutionAdapter{}
	adapterRegistered = false
	executionAdapterMutex.Unlock()

	var (
		rt       = newRuntime(newTestBackend())
		expected = NewExecution(rt)
		recorded []ExecutionSnapshot
	)
	full := ExecutionAdapter{
		Bind:      func(v any, _ *Execution) (any, error) { return v, nil },
		Execution: func(any) (*Execution, error) { return expected, nil },
		Unbind:    func(any, *Execution) error { return nil },
		ReLUForward: func(any, any) (bool, error) {
			return true, nil
		},
		ReLUBackward: func(any, any, any) (bool, error) {
			return true, nil
		},
		CategoricalCrossEntropyValue: func(any, any, float32) (float32, bool, error) {
			return 0.42, true, nil
		},
		CategoricalCrossEntropyGradient: func(any, any, any, float32) (bool, error) {
			return true, nil
		},
		SGD: func([]ParameterUpdate, float32) (bool, error) {
			return true, nil
		},
		Reset: func(any) (bool, error) {
			return true, nil
		},
		Record: func(snapshot ExecutionSnapshot) {
			recorded = append(recorded, snapshot)
		},
	}
	if err = RegisterExecutionAdapter(full); err != nil {
		t.Fatalf("RegisterExecutionAdapter full returned error: %v", err)
	}

	if execVal, err = BoundExecution("key"); err != nil || execVal != expected {
		t.Fatalf("BoundExecution = (%v, %v), want (%v, nil)", execVal, err, expected)
	}
	if handled, err = ReLUForward("a", "b"); err != nil || !handled {
		t.Fatalf("ReLUForward = (%t, %v), want (true, nil)", handled, err)
	}
	if handled, err = ReLUBackward("a", "b", "c"); err != nil || !handled {
		t.Fatalf("ReLUBackward = (%t, %v), want (true, nil)", handled, err)
	}
	if loss, handled, err = CategoricalCrossEntropyValue("a", "b", 1e-6); err != nil || !handled || loss != 0.42 {
		t.Fatalf("CategoricalCrossEntropyValue = (%g, %t, %v), want (0.42, true, nil)", loss, handled, err)
	}
	if handled, err = CategoricalCrossEntropyGradient("a", "b", "c", 1e-6); err != nil || !handled {
		t.Fatalf("CategoricalCrossEntropyGradient = (%t, %v), want (true, nil)", handled, err)
	}
	if handled, err = SGD([]ParameterUpdate{{}}, 0.01); err != nil || !handled {
		t.Fatalf("SGD = (%t, %v), want (true, nil)", handled, err)
	}
	if handled, err = Reset("a"); err != nil || !handled {
		t.Fatalf("Reset = (%t, %v), want (true, nil)", handled, err)
	}

	if err = expected.Finish(); err != nil {
		t.Fatalf("Finish returned error: %v", err)
	}
	if len(recorded) != 1 {
		t.Fatalf("recorded snapshot count = %d, want 1", len(recorded))
	}
}

func Test_ExecutionBindingReadAndValidation(t *testing.T) {
	saveAndResetExecutionAdapter(t)

	var (
		bindErr     error
		unbindErr   error
		unbindCalls int
		returnKey   func(any) any
	)

	returnKey = func(v any) any { return v }
	if err := RegisterExecutionAdapter(ExecutionAdapter{
		Bind: func(v any, _ *Execution) (any, error) {
			if bindErr != nil {
				return nil, bindErr
			}
			return returnKey(v), nil
		},
		Execution: func(any) (*Execution, error) { return nil, nil },
		Unbind: func(any, *Execution) error {
			unbindCalls++
			return unbindErr
		},
	}); err != nil {
		t.Fatalf("RegisterExecutionAdapter returned error: %v", err)
	}

	var (
		rt   = newRuntime(newTestBackend())
		exec = NewExecution(rt)
		used bool
		ok   bool
		err  error
	)

	// Nil value and adapter failure.
	if err = exec.Bind(nil); err == nil {
		t.Fatal("Bind(nil) returned nil error")
	}
	bindErr = errors.New("bind failed")
	if err = exec.Bind("k1"); err == nil || !strings.Contains(err.Error(), "bind failed") {
		t.Fatalf("Bind adapter error = %v", err)
	}
	bindErr = nil

	// Nil key or non-comparable key rejected and Unbind invoked.
	returnKey = func(any) any { return nil }
	if err = exec.Bind("k1"); err == nil || !strings.Contains(err.Error(), "invalid binding key") {
		t.Fatalf("Bind nil key error = %v", err)
	}
	returnKey = func(any) any { return []int{1} }
	if err = exec.Bind("k1"); err == nil || !strings.Contains(err.Error(), "invalid binding key") {
		t.Fatalf("Bind non-comparable key error = %v", err)
	}
	if unbindCalls != 2 {
		t.Fatalf("unbindCalls = %d, want 2", unbindCalls)
	}
	returnKey = func(v any) any { return v }

	// Bind, duplicate bind, MarkRead, duplicate MarkRead, Uses, RecordValidation, Validated.
	if err = exec.Bind("k1"); err != nil {
		t.Fatalf("Bind k1 returned error: %v", err)
	}
	if err = exec.Bind("k1"); err != nil {
		t.Fatalf("duplicate Bind k1 returned error: %v", err)
	}
	if err = exec.MarkRead("k1"); err != nil {
		t.Fatalf("MarkRead k1 returned error: %v", err)
	}
	if err = exec.MarkRead("k1"); err != nil {
		t.Fatalf("duplicate MarkRead k1 returned error: %v", err)
	}
	if used, err = exec.Uses("k1"); err != nil || !used {
		t.Fatalf("Uses k1 = (%t, %v), want (true, nil)", used, err)
	}
	if used, err = exec.Uses("k2"); err != nil || used {
		t.Fatalf("Uses k2 = (%t, %v), want (false, nil)", used, err)
	}

	if err = exec.RecordValidation("k1", 7); err != nil {
		t.Fatalf("RecordValidation returned error: %v", err)
	}
	if err = exec.RecordValidation("k1", 7); err != nil {
		t.Fatalf("duplicate RecordValidation returned error: %v", err)
	}
	if ok, err = exec.Validated("k1", 7); err != nil || !ok {
		t.Fatalf("Validated(k1, 7) = (%t, %v), want (true, nil)", ok, err)
	}
	if ok, err = exec.Validated("k1", 8); err != nil || ok {
		t.Fatalf("Validated(k1, 8) = (%t, %v), want (false, nil)", ok, err)
	}

	// MarkRead/Uses/RecordValidation error propagation when bind fails.
	if err = exec.MarkRead(nil); err == nil {
		t.Fatal("MarkRead(nil) returned nil error")
	}
	if _, err = exec.Uses(nil); err == nil {
		t.Fatal("Uses(nil) returned nil error")
	}
	if err = exec.RecordValidation(nil, 1); err == nil {
		t.Fatal("RecordValidation(nil) returned nil error")
	}
	if _, err = exec.Validated(nil, 1); err == nil {
		t.Fatal("Validated(nil) returned nil error")
	}

	// Finish with Unbind error propagation, then closed-execution bind error.
	unbindErr = errors.New("unbind boom")
	if err = exec.Finish(); err == nil || !strings.Contains(err.Error(), "unbind boom") {
		t.Fatalf("Finish unbind error = %v", err)
	}
	unbindErr = nil
	if err = exec.Bind("k3"); err == nil || !strings.Contains(err.Error(), "closed execution") {
		t.Fatalf("Bind on closed execution error = %v", err)
	}

	// Abort with Unbind error propagation.
	exec2 := NewExecution(rt)
	if err = exec2.Bind("k4"); err != nil {
		t.Fatalf("Bind k4 returned error: %v", err)
	}
	unbindErr = errors.New("abort unbind boom")
	if err = exec2.Abort(nil); err == nil || !strings.Contains(err.Error(), "abort unbind boom") {
		t.Fatalf("Abort unbind error = %v", err)
	}
}
