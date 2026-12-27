package device

import (
	"errors"
	"math"
	"strings"
	"testing"
)

type testAttentionBackend struct {
	*testBackend
}

func newTestAttentionBackend() (out *testAttentionBackend) {
	var value testAttentionBackend
	value.testBackend = newTestBackend()
	return &value
}

func (b *testAttentionBackend) encodeGatherRows(any, any, any, uint64, []int64) (err error) {
	return b.encodeErr
}

func (b *testAttentionBackend) encodeGatherRowsMixed(any, any, any, uint64, []int64, uint32) (err error) {
	return b.encodeErr
}

func (b *testAttentionBackend) encodeKVAppend(any, any, any, any, uint32, uint32) (err error) {
	return b.encodeErr
}

func (b *testAttentionBackend) encodeKVAppendFloat16(any, any, any, any, uint32, uint32) (err error) {
	return b.encodeErr
}

func (b *testAttentionBackend) encodeQKVRoPEAppendKV(any, any, any, any, any, any, QKVRoPEAppendKVSpec) (err error) {
	return b.encodeErr
}

func (b *testAttentionBackend) encodeAttentionMath(any, AttentionMathOperation, [4]any, [6]uint32, uint32) (err error) {
	return b.encodeErr
}

func syntheticBuffer(rt *Runtime, count, bytes uint64) (out *Buffer) {
	var value Buffer
	value.runtime = rt
	value.handle = &testBuffer{}
	value.count = count
	value.bytes = bytes
	return &value
}

func Test_ScopeLifecycleStatesAndErrors(t *testing.T) {
	var (
		backendValue *testBackend
		rt           *Runtime
		otherRT      *Runtime
		scope        *Scope
		nilScope     *Scope
		buf          *Buffer
		otherBuf     *Buffer
		releasedBuf  *Buffer
		complete     bool
		err          error
	)

	backendValue = newTestBackend()
	rt = newRuntime(backendValue)
	otherRT = newRuntime(newTestBackend())
	if buf, err = rt.NewBuffer(4); err != nil {
		t.Fatalf("NewBuffer returned error: %v", err)
	}
	defer buf.Release()
	if otherBuf, err = otherRT.NewBuffer(4); err != nil {
		t.Fatalf("NewBuffer other returned error: %v", err)
	}
	defer otherBuf.Release()
	if releasedBuf, err = rt.NewBuffer(4); err != nil {
		t.Fatalf("NewBuffer released returned error: %v", err)
	}
	releasedBuf.Release()

	// Nil scope lifecycle checks.
	if err = nilScope.EncodeFill(buf, 1); err == nil {
		t.Fatal("nil scope EncodeFill returned nil error")
	}
	if err = nilScope.Commit(); err == nil {
		t.Fatal("nil scope Commit returned nil error")
	}
	if complete, err = nilScope.Completed(); err == nil || complete {
		t.Fatalf("nil scope Completed = (%t, %v), want error", complete, err)
	}
	if err = nilScope.Wait(); err == nil {
		t.Fatal("nil scope Wait returned nil error")
	}
	if err = nilScope.Release(); err != nil {
		t.Fatalf("nil scope Release returned error: %v", err)
	}

	// Scope with nil runtime or handle.
	brokenScope := &Scope{state: scopeStateEncoding}
	if err = brokenScope.EncodeFill(buf, 1); err == nil || !strings.Contains(err.Error(), "nil runtime or handle") {
		t.Fatalf("brokenScope EncodeFill error = %v", err)
	}

	// State transitions: encoding -> committed -> completed -> released.
	if scope, err = rt.NewScope(); err != nil {
		t.Fatalf("NewScope returned error: %v", err)
	}
	if complete, err = scope.Completed(); !errors.Is(err, ErrInvalidState) || complete {
		t.Fatalf("Completed while encoding = (%t, %v), want ErrInvalidState", complete, err)
	}
	if err = scope.Wait(); !errors.Is(err, ErrInvalidState) {
		t.Fatalf("Wait while encoding = %v, want ErrInvalidState", err)
	}

	// validateBuffer checks.
	if err = scope.validateBuffer(nil, "x"); err == nil {
		t.Fatal("validateBuffer(nil) returned nil error")
	}
	if err = scope.validateBuffer(otherBuf, "x"); err == nil {
		t.Fatal("validateBuffer(other runtime) returned nil error")
	}
	if err = scope.validateBuffer(releasedBuf, "x"); !errors.Is(err, ErrReleased) {
		t.Fatalf("validateBuffer(released) = %v, want ErrReleased", err)
	}

	if err = scope.Commit(); err != nil {
		t.Fatalf("Commit returned error: %v", err)
	}
	if err = scope.EncodeFill(buf, 1); !errors.Is(err, ErrInvalidState) {
		t.Fatalf("EncodeFill while committed = %v, want ErrInvalidState", err)
	}
	if err = scope.Commit(); !errors.Is(err, ErrInvalidState) {
		t.Fatalf("Commit while committed = %v, want ErrInvalidState", err)
	}
	if complete, err = scope.Completed(); err != nil || complete {
		t.Fatalf("Completed before Wait = (%t, %v), want (false, nil)", complete, err)
	}
	if err = scope.Wait(); err != nil {
		t.Fatalf("Wait returned error: %v", err)
	}
	if complete, err = scope.Completed(); err != nil || !complete {
		t.Fatalf("Completed after Wait = (%t, %v), want (true, nil)", complete, err)
	}
	if err = scope.Wait(); err != nil {
		t.Fatalf("second Wait returned error: %v", err)
	}
	if err = scope.Release(); err != nil {
		t.Fatalf("Release returned error: %v", err)
	}
	if err = scope.Release(); err != nil {
		t.Fatalf("second Release returned error: %v", err)
	}

	// Committed -> Completed transitioning directly via backend completed=true.
	if scope, err = rt.NewScope(); err != nil {
		t.Fatalf("NewScope returned error: %v", err)
	}
	if err = scope.Commit(); err != nil {
		t.Fatalf("Commit returned error: %v", err)
	}
	scope.handle.(*testScope).completed = true
	if complete, err = scope.Completed(); err != nil || !complete {
		t.Fatalf("Completed when backend complete = (%t, %v), want (true, nil)", complete, err)
	}
	_ = scope.Release()

	// Backend errors in Commit, Completed, Wait, Release.
	if scope, err = rt.NewScope(); err != nil {
		t.Fatalf("NewScope returned error: %v", err)
	}
	backendValue.commitErr = errors.New("commit fail")
	if err = scope.Commit(); err == nil || !strings.Contains(err.Error(), "commit fail") {
		t.Fatalf("Commit error = %v", err)
	}
	backendValue.commitErr = nil
	if complete, err = scope.Completed(); err == nil || complete || !strings.Contains(err.Error(), "commit fail") {
		t.Fatalf("Completed in failed state = (%t, %v)", complete, err)
	}
	if err = scope.Wait(); err == nil || !strings.Contains(err.Error(), "commit fail") {
		t.Fatalf("Wait in failed state = %v", err)
	}
	_ = scope.Release()

	if scope, err = rt.NewScope(); err != nil {
		t.Fatalf("NewScope returned error: %v", err)
	}
	if err = scope.Commit(); err != nil {
		t.Fatalf("Commit returned error: %v", err)
	}
	backendValue.completedErr = errors.New("completed fail")
	if complete, err = scope.Completed(); err == nil || complete || !strings.Contains(err.Error(), "completed fail") {
		t.Fatalf("Completed backend error = (%t, %v)", complete, err)
	}
	backendValue.completedErr = nil
	_ = scope.Release()

	if scope, err = rt.NewScope(); err != nil {
		t.Fatalf("NewScope returned error: %v", err)
	}
	if err = scope.Commit(); err != nil {
		t.Fatalf("Commit returned error: %v", err)
	}
	backendValue.waitErr = errors.New("wait fail")
	backendValue.releaseErr = errors.New("release fail")
	if err = scope.Release(); err == nil || !strings.Contains(err.Error(), "wait fail") || !strings.Contains(err.Error(), "release fail") {
		t.Fatalf("Release combined error = %v", err)
	}
	backendValue.waitErr = nil
	backendValue.releaseErr = nil

	if got := scopeState(99).String(); got != "unknown" {
		t.Fatalf("scopeState(99).String() = %q, want unknown", got)
	}
}

func Test_ScopeDenseAndMatMulValidationAndErrors(t *testing.T) {
	var (
		backendValue *testBackend
		rt           *Runtime
		scope        *Scope
		b1           *Buffer
		b2           *Buffer
		b4           *Buffer
		b6           *Buffer
		bLoss        *Buffer
		byte16       *Buffer
		huge         *Buffer
		err          error
	)

	backendValue = newTestBackend()
	rt = newRuntime(backendValue)
	for _, item := range []struct {
		dst   **Buffer
		count uint64
	}{
		{&b1, 1},
		{&b2, 2},
		{&b4, 4},
		{&b6, 6},
		{&bLoss, CategoricalCrossEntropyResultCount},
	} {
		if *item.dst, err = rt.NewBuffer(item.count); err != nil {
			t.Fatalf("NewBuffer returned error: %v", err)
		}
		defer (*item.dst).Release()
	}
	if byte16, err = rt.NewByteBuffer(16); err != nil {
		t.Fatalf("NewByteBuffer returned error: %v", err)
	}
	defer byte16.Release()
	huge = syntheticBuffer(rt, uint64(math.MaxUint32)+1, (uint64(math.MaxUint32)+1)*4)

	if scope, err = rt.NewScope(); err != nil {
		t.Fatalf("NewScope returned error: %v", err)
	}
	defer scope.Release()

	tests := []struct {
		name string
		fn   func() error
	}{
		// EncodeCopy
		{"copy nil src", func() error { return scope.EncodeCopy(nil, b4) }},
		{"copy nil dst", func() error { return scope.EncodeCopy(b4, nil) }},
		{"copy alias", func() error { return scope.EncodeCopy(b4, b4) }},
		{"copy length mismatch", func() error { return scope.EncodeCopy(b4, b2) }},
		// EncodeFill
		{"fill nil", func() error { return scope.EncodeFill(nil, 1) }},
		// EncodeAddRowVector
		{"addRow nil values", func() error { return scope.EncodeAddRowVector(nil, b2, 2, 2) }},
		{"addRow nil vec", func() error { return scope.EncodeAddRowVector(b4, nil, 2, 2) }},
		{"addRow zero dims", func() error { return scope.EncodeAddRowVector(b4, b2, 0, 2) }},
		{"addRow length mismatch", func() error { return scope.EncodeAddRowVector(b4, b2, 3, 2) }},
		// EncodeAddScaled
		{"addScaled nil left", func() error { return scope.EncodeAddScaled(nil, b4, b4, 1) }},
		{"addScaled nil right", func() error { return scope.EncodeAddScaled(b4, nil, b4, 1) }},
		{"addScaled nil dst", func() error { return scope.EncodeAddScaled(b4, b4, nil, 1) }},
		{"addScaled length mismatch", func() error { return scope.EncodeAddScaled(b4, b2, b4, 1) }},
		{"addScaled overflow", func() error { return scope.EncodeAddScaled(huge, huge, huge, 1) }},
		// EncodeReLU
		{"relu nil in", func() error { return scope.EncodeReLU(nil, b4) }},
		{"relu nil dst", func() error { return scope.EncodeReLU(b4, nil) }},
		{"relu mismatch", func() error { return scope.EncodeReLU(b4, b2) }},
		{"relu overflow", func() error { return scope.EncodeReLU(huge, huge) }},
		// EncodeReLUBackward
		{"reluBwd nil in", func() error { return scope.EncodeReLUBackward(nil, b4, b4) }},
		{"reluBwd nil grad", func() error { return scope.EncodeReLUBackward(b4, nil, b4) }},
		{"reluBwd nil dst", func() error { return scope.EncodeReLUBackward(b4, b4, nil) }},
		{"reluBwd mismatch", func() error { return scope.EncodeReLUBackward(b4, b2, b4) }},
		{"reluBwd overflow", func() error { return scope.EncodeReLUBackward(huge, huge, huge) }},
		// EncodeSoftmaxRows
		{"softmaxRows nil in", func() error { return scope.EncodeSoftmaxRows(nil, b4, 2, 2) }},
		{"softmaxRows nil dst", func() error { return scope.EncodeSoftmaxRows(b4, nil, 2, 2) }},
		{"softmaxRows zero dim", func() error { return scope.EncodeSoftmaxRows(b4, b4, 0, 2) }},
		{"softmaxRows overflow", func() error { return scope.EncodeSoftmaxRows(b4, b4, 1<<20, 1<<20) }},
		{"softmaxRows mismatch", func() error { return scope.EncodeSoftmaxRows(b4, b2, 2, 2) }},
		// EncodeSoftmaxRowsBackward
		{"softmaxRowsBwd nil in", func() error { return scope.EncodeSoftmaxRowsBackward(nil, b4, b4, 2, 2) }},
		{"softmaxRowsBwd nil grad", func() error { return scope.EncodeSoftmaxRowsBackward(b4, nil, b4, 2, 2) }},
		{"softmaxRowsBwd nil dst", func() error { return scope.EncodeSoftmaxRowsBackward(b4, b4, nil, 2, 2) }},
		{"softmaxRowsBwd zero dim", func() error { return scope.EncodeSoftmaxRowsBackward(b4, b4, b4, 2, 0) }},
		{"softmaxRowsBwd overflow", func() error { return scope.EncodeSoftmaxRowsBackward(b4, b4, b4, 1<<20, 1<<20) }},
		{"softmaxRowsBwd mismatch", func() error { return scope.EncodeSoftmaxRowsBackward(b4, b2, b4, 2, 2) }},
		// EncodeColumnSums
		{"colSums nil in", func() error { return scope.EncodeColumnSums(nil, b2, 2, 2, false) }},
		{"colSums nil dst", func() error { return scope.EncodeColumnSums(b4, nil, 2, 2, false) }},
		{"colSums zero dim", func() error { return scope.EncodeColumnSums(b4, b2, 0, 2, false) }},
		{"colSums mismatch", func() error { return scope.EncodeColumnSums(b4, b1, 2, 2, false) }},
		// EncodeCategoricalCrossEntropy
		{"cce nil pred", func() error { return scope.EncodeCategoricalCrossEntropy(nil, b4, bLoss, 2, 2, 0.1) }},
		{"cce nil tgt", func() error { return scope.EncodeCategoricalCrossEntropy(b4, nil, bLoss, 2, 2, 0.1) }},
		{"cce nil res", func() error { return scope.EncodeCategoricalCrossEntropy(b4, b4, nil, 2, 2, 0.1) }},
		{"cce zero dim", func() error { return scope.EncodeCategoricalCrossEntropy(b4, b4, bLoss, 0, 2, 0.1) }},
		{"cce bad eps", func() error { return scope.EncodeCategoricalCrossEntropy(b4, b4, bLoss, 2, 2, 0.5) }},
		{"cce nan eps", func() error {
			return scope.EncodeCategoricalCrossEntropy(b4, b4, bLoss, 2, 2, float32(math.NaN()))
		}},
		{"cce mismatch", func() error { return scope.EncodeCategoricalCrossEntropy(b4, b2, bLoss, 2, 2, 0.1) }},
		// EncodeCategoricalCrossEntropyGradient
		{"cceGrad nil pred", func() error { return scope.EncodeCategoricalCrossEntropyGradient(nil, b4, b4, 2, 2, 0.1) }},
		{"cceGrad nil tgt", func() error { return scope.EncodeCategoricalCrossEntropyGradient(b4, nil, b4, 2, 2, 0.1) }},
		{"cceGrad nil dst", func() error { return scope.EncodeCategoricalCrossEntropyGradient(b4, b4, nil, 2, 2, 0.1) }},
		{"cceGrad zero dim", func() error { return scope.EncodeCategoricalCrossEntropyGradient(b4, b4, b4, 0, 2, 0.1) }},
		{"cceGrad bad eps", func() error { return scope.EncodeCategoricalCrossEntropyGradient(b4, b4, b4, 2, 2, 0) }},
		{"cceGrad overflow", func() error { return scope.EncodeCategoricalCrossEntropyGradient(b4, b4, b4, 1<<20, 1<<20, 0.1) }},
		{"cceGrad mismatch", func() error { return scope.EncodeCategoricalCrossEntropyGradient(b4, b2, b4, 2, 2, 0.1) }},
		// EncodeMatMul
		{"matmul nil left", func() error { return scope.EncodeMatMul(nil, b4, b4, 2, 2, 2, 2, 2, 2, OperationMatMul) }},
		{"matmul nil right", func() error { return scope.EncodeMatMul(b4, nil, b4, 2, 2, 2, 2, 2, 2, OperationMatMul) }},
		{"matmul nil dst", func() error { return scope.EncodeMatMul(b4, b4, nil, 2, 2, 2, 2, 2, 2, OperationMatMul) }},
		{"matmul alias left", func() error { return scope.EncodeMatMul(b4, b2, b4, 2, 2, 2, 2, 2, 2, OperationMatMul) }},
		{"matmul alias right", func() error { return scope.EncodeMatMul(b2, b4, b4, 2, 2, 2, 2, 2, 2, OperationMatMul) }},
		{"matmul bad op", func() error { return scope.EncodeMatMul(b4, b2, b6, 2, 2, 2, 2, 2, 2, Operation(99)) }},
		{"matmul count mismatch", func() error { return scope.EncodeMatMul(b4, b2, b6, 2, 2, 2, 2, 2, 2, OperationMatMul) }},
		{"matmul tensor bad dims", func() error {
			return scope.EncodeMatMul(b4, b4, b6, 2, 2, 2, 2, 2, 3, OperationTensorMatMul)
		}},
		{"matmul tensor rightT bad dims", func() error {
			return scope.EncodeMatMul(b4, b4, b6, 2, 2, 2, 3, 2, 3, OperationTensorMatMulRightTranspose)
		}},
		{"matmul mixed bad dims", func() error {
			return scope.EncodeMatMul(b4, byte16, b6, 2, 2, 2, 2, 2, 3, OperationTensorMatMulFloat16)
		}},
		{"matmul q8 inner not 32", func() error {
			return scope.EncodeMatMul(b4, byte16, b6, 2, 2, 3, 2, 2, 3, OperationTensorMatMulRightTransposeQ8_0)
		}},
		{"matmul q4_0 inner not 32", func() error {
			return scope.EncodeMatMul(b4, byte16, b6, 2, 2, 3, 2, 2, 3, OperationTensorMatMulRightTransposeQ4_0)
		}},
		{"matmul q4_1 inner not 32", func() error {
			return scope.EncodeMatMul(b4, byte16, b6, 2, 2, 3, 2, 2, 3, OperationTensorMatMulRightTransposeQ4_1)
		}},
		{"matmul q8 length mismatch", func() error {
			var qLeft = syntheticBuffer(rt, 32, 128)
			var qOut = syntheticBuffer(rt, 1, 4)
			return scope.EncodeMatMul(qLeft, byte16, qOut, 1, 32, 1, 32, 1, 1, OperationTensorMatMulRightTransposeQ8_0)
		}},
		{"matmul q4_0 length mismatch", func() error {
			var qLeft = syntheticBuffer(rt, 32, 128)
			var qOut = syntheticBuffer(rt, 1, 4)
			return scope.EncodeMatMul(qLeft, byte16, qOut, 1, 32, 1, 32, 1, 1, OperationTensorMatMulRightTransposeQ4_0)
		}},
		{"matmul q4_1 length mismatch", func() error {
			var qLeft = syntheticBuffer(rt, 32, 128)
			var qOut = syntheticBuffer(rt, 1, 4)
			return scope.EncodeMatMul(qLeft, byte16, qOut, 1, 32, 1, 32, 1, 1, OperationTensorMatMulRightTransposeQ4_1)
		}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if err = tt.fn(); err == nil {
				t.Fatalf("%s returned nil error", tt.name)
			}
		})
	}

	// Backend encodeErr causes scope.fail for each dense op.
	encodeErrCalls := []struct {
		name string
		fn   func(*Scope) error
	}{
		{"copy", func(s *Scope) error { return s.EncodeCopy(b4, b4) }}, // covered below with disjoint buffers
		{"fill", func(s *Scope) error { return s.EncodeFill(b4, 1) }},
		{"addRow", func(s *Scope) error { return s.EncodeAddRowVector(b4, b2, 2, 2) }},
		{"addScaled", func(s *Scope) error { return s.EncodeAddScaled(b4, b4, b2, 1) }}, // disjoint check skipped; use b4/b4/b4? wait: addScaled doesn't check alias!
		{"relu", func(s *Scope) error { return s.EncodeReLU(b4, b4) }},
		{"reluBwd", func(s *Scope) error { return s.EncodeReLUBackward(b4, b4, b4) }},
		{"softmaxRows", func(s *Scope) error { return s.EncodeSoftmaxRows(b4, b4, 2, 2) }},
		{"softmaxRowsBwd", func(s *Scope) error { return s.EncodeSoftmaxRowsBackward(b4, b4, b4, 2, 2) }},
		{"colSums", func(s *Scope) error { return s.EncodeColumnSums(b4, b2, 2, 2, false) }},
		{"cce", func(s *Scope) error { return s.EncodeCategoricalCrossEntropy(b4, b4, bLoss, 2, 2, 0.1) }},
		{"cceGrad", func(s *Scope) error { return s.EncodeCategoricalCrossEntropyGradient(b4, b4, b4, 2, 2, 0.1) }},
		{"matmul", func(s *Scope) error { return s.EncodeMatMul(b4, b4, b4, 2, 2, 2, 2, 2, 2, OperationMatMul) }},
	}

	var b4Other *Buffer
	if b4Other, err = rt.NewBuffer(4); err != nil {
		t.Fatalf("NewBuffer returned error: %v", err)
	}
	defer b4Other.Release()
	encodeErrCalls[0].fn = func(s *Scope) error { return s.EncodeCopy(b4, b4Other) }
	encodeErrCalls[3].fn = func(s *Scope) error { return s.EncodeAddScaled(b4, b4, b4Other, 1) }
	encodeErrCalls[11].fn = func(s *Scope) error { return s.EncodeMatMul(b4, b4, b4Other, 2, 2, 2, 2, 2, 2, OperationMatMul) }

	for _, item := range encodeErrCalls {
		t.Run("backendErr_"+item.name, func(t *testing.T) {
			var s *Scope
			if s, err = rt.NewScope(); err != nil {
				t.Fatalf("NewScope returned error: %v", err)
			}
			defer s.Release()
			backendValue.encodeErr = errors.New("backend encode fail")
			err = item.fn(s)
			backendValue.encodeErr = nil
			if err == nil || !strings.Contains(err.Error(), "backend encode fail") {
				t.Fatalf("%s error = %v, want backend encode fail", item.name, err)
			}
			// Scope is now failed; next encode returns ErrInvalidState.
			if err = s.EncodeFill(b4, 1); !errors.Is(err, ErrInvalidState) {
				t.Fatalf("post-fail EncodeFill = %v, want ErrInvalidState", err)
			}
		})
	}
}
