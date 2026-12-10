package device

import (
	"errors"
	"strings"
	"testing"
)

type nilHandleBackend struct {
	*testBackend
}

func (nilHandleBackend) newBuffer(uint64) (handle any, err error) {
	return nil, nil
}

func (nilHandleBackend) newScope() (handle any, err error) {
	return nil, nil
}

func Test_CategoricalTargetErrorMessages(t *testing.T) {
	type testcase struct {
		name      string
		errValue  CategoricalTargetError
		wantParts []string
	}

	tests := []testcase{
		{
			name: "non binary value",
			errValue: CategoricalTargetError{
				Row:       2,
				Column:    3,
				Value:     0.5,
				NonBinary: true,
			},
			wantParts: []string{"row 2", "column 3", "0.5"},
		},
		{
			name: "wrong ones count",
			errValue: CategoricalTargetError{
				Row:  4,
				Ones: 2,
			},
			wantParts: []string{"row 4", "ones=2"},
		},
	}

	var tt testcase
	for _, tt = range tests {
		t.Run(tt.name, func(t *testing.T) {
			var (
				msg  string
				part string
			)

			msg = tt.errValue.Error()
			for _, part = range tt.wantParts {
				if !strings.Contains(msg, part) {
					t.Fatalf("Error() = %q, want substring %q", msg, part)
				}
			}
		})
	}
}

func Test_MatMulEligible(t *testing.T) {
	if MatMulEligible(0) {
		t.Fatal("MatMulEligible(0) = true, want false")
	}
	if !MatMulEligible(^uint64(0)) {
		t.Fatal("MatMulEligible(max) = false, want true")
	}
}

func Test_ElementwiseOperationIsUnary(t *testing.T) {
	type testcase struct {
		name      string
		operation ElementwiseOperation
		want      bool
	}

	tests := []testcase{
		{name: "add", operation: ElementwiseAdd, want: false},
		{name: "mul", operation: ElementwiseMul, want: false},
		{name: "silu", operation: ElementwiseSiLU, want: true},
		{name: "swiglu", operation: ElementwiseSwiGLU, want: false},
		{name: "relu", operation: ElementwiseReLU, want: true},
		{name: "sigmoid", operation: ElementwiseSigmoid, want: true},
		{name: "tanh", operation: ElementwiseTanh, want: true},
		{name: "sub", operation: ElementwiseSub, want: false},
		{name: "div", operation: ElementwiseDiv, want: false},
		{name: "gelu", operation: ElementwiseGELU, want: true},
		{name: "gelu tanh", operation: ElementwiseGELUTanh, want: true},
		{name: "unknown", operation: ElementwiseOperation(99), want: false},
	}

	var tt testcase
	for _, tt = range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := tt.operation.isUnary(); got != tt.want {
				t.Fatalf("isUnary() = %t, want %t", got, tt.want)
			}
		})
	}
}

func Test_PublicationValidate(t *testing.T) {
	var err error

	if err = (Publication{}).validate(); !errors.Is(err, ErrInvalidPublication) {
		t.Fatalf("empty Publication.validate() = %v, want ErrInvalidPublication", err)
	}
	if err = (Publication{Publish: func() error { return nil }}).validate(); !errors.Is(err, ErrInvalidPublication) {
		t.Fatalf("missing Discard validate() = %v, want ErrInvalidPublication", err)
	}
	if err = (Publication{Discard: func(error) error { return nil }}).validate(); !errors.Is(err, ErrInvalidPublication) {
		t.Fatalf("missing Publish validate() = %v, want ErrInvalidPublication", err)
	}
}

func Test_RuntimeValidationAndErrors(t *testing.T) {
	var (
		nilRuntime   *Runtime
		emptyRuntime *Runtime
		backendValue *testBackend
		runtimeValue *Runtime
		nilBackendRT *Runtime
		snapshot     ResourceSnapshot
		available    bool
		err          error
	)

	emptyRuntime = &Runtime{}
	for _, rt := range []*Runtime{nilRuntime, emptyRuntime} {
		if available, err = rt.Available(); err == nil || available {
			t.Fatalf("Available on %v = (%t, %v), want error", rt, available, err)
		}
		if _, err = rt.NewBuffer(4); err == nil {
			t.Fatalf("NewBuffer on %v returned nil error", rt)
		}
		if _, err = rt.NewByteBuffer(4); err == nil {
			t.Fatalf("NewByteBuffer on %v returned nil error", rt)
		}
		if _, err = rt.NewScope(); err == nil {
			t.Fatalf("NewScope on %v returned nil error", rt)
		}
		if snapshot = rt.ResourceSnapshot(); snapshot != (ResourceSnapshot{}) {
			t.Fatalf("ResourceSnapshot on %v = %+v, want zero", rt, snapshot)
		}
		if err = rt.ResetResourcePeaks(); err == nil {
			t.Fatalf("ResetResourcePeaks on %v returned nil error", rt)
		}
	}

	backendValue = newTestBackend()
	runtimeValue = newRuntime(backendValue)
	if runtimeValue.MaxBufferLength() != ^uint64(0) {
		t.Fatalf("MaxBufferLength = %d, want max uint64", runtimeValue.MaxBufferLength())
	}

	if _, err = runtimeValue.NewBuffer(0); err == nil {
		t.Fatal("NewBuffer(0) returned nil error")
	}

	backendValue.newBufferErr = errors.New("alloc boom")
	if _, err = runtimeValue.NewBuffer(4); err == nil || !strings.Contains(err.Error(), "alloc boom") {
		t.Fatalf("NewBuffer error = %v, want alloc boom", err)
	}
	if _, err = runtimeValue.NewByteBuffer(4); err == nil || !strings.Contains(err.Error(), "alloc boom") {
		t.Fatalf("NewByteBuffer error = %v, want alloc boom", err)
	}
	backendValue.newBufferErr = nil

	backendValue.newScopeErr = errors.New("scope boom")
	if _, err = runtimeValue.NewScope(); err == nil || !strings.Contains(err.Error(), "scope boom") {
		t.Fatalf("NewScope error = %v, want scope boom", err)
	}
	backendValue.newScopeErr = nil

	nilBackendRT = newRuntime(nilHandleBackend{testBackend: newTestBackend()})
	if _, err = nilBackendRT.NewBuffer(4); err == nil || !strings.Contains(err.Error(), "nil handle") {
		t.Fatalf("NewBuffer nil handle error = %v, want nil handle", err)
	}
	if _, err = nilBackendRT.NewByteBuffer(4); err == nil || !strings.Contains(err.Error(), "nil handle") {
		t.Fatalf("NewByteBuffer nil handle error = %v, want nil handle", err)
	}
	if _, err = nilBackendRT.NewScope(); err == nil || !strings.Contains(err.Error(), "nil handle") {
		t.Fatalf("NewScope nil handle error = %v, want nil handle", err)
	}

	var buf *Buffer
	if buf, err = runtimeValue.NewBuffer(2); err != nil {
		t.Fatalf("NewBuffer returned error: %v", err)
	}
	if err = runtimeValue.ResetResourcePeaks(); err == nil || !strings.Contains(err.Error(), "live resources") {
		t.Fatalf("ResetResourcePeaks with live buffer = %v, want live resources error", err)
	}
	buf.Release()
	if err = runtimeValue.ResetResourcePeaks(); err != nil {
		t.Fatalf("ResetResourcePeaks returned error: %v", err)
	}
}

func Test_BufferValidationAndErrors(t *testing.T) {
	var (
		nilBuffer    *Buffer
		brokenBuffer *Buffer
		backendValue *testBackend
		runtimeValue *Runtime
		buffer       *Buffer
		byteBuffer   *Buffer
		err          error
	)

	if nilBuffer.Count() != 0 || nilBuffer.Bytes() != 0 {
		t.Fatalf("nil buffer dimensions = (%d, %d), want (0, 0)", nilBuffer.Count(), nilBuffer.Bytes())
	}
	nilBuffer.Release()
	if err = nilBuffer.Upload([]float32{1}); err == nil {
		t.Fatal("nil buffer Upload returned nil error")
	}
	if err = nilBuffer.Download(make([]float32, 1)); err == nil {
		t.Fatal("nil buffer Download returned nil error")
	}
	if err = nilBuffer.UploadBytes([]byte{1}); err == nil {
		t.Fatal("nil buffer UploadBytes returned nil error")
	}
	if err = nilBuffer.DownloadBytes(make([]byte, 1)); err == nil {
		t.Fatal("nil buffer DownloadBytes returned nil error")
	}
	if err = nilBuffer.UploadUint16([]uint16{1}); err == nil {
		t.Fatal("nil buffer UploadUint16 returned nil error")
	}
	if err = nilBuffer.DownloadUint16(make([]uint16, 1)); err == nil {
		t.Fatal("nil buffer DownloadUint16 returned nil error")
	}

	brokenBuffer = &Buffer{count: 1, bytes: 4}
	if err = brokenBuffer.Upload([]float32{1}); err == nil || !strings.Contains(err.Error(), "nil runtime or handle") {
		t.Fatalf("broken buffer Upload error = %v, want nil runtime or handle", err)
	}

	backendValue = newTestBackend()
	runtimeValue = newRuntime(backendValue)
	if buffer, err = runtimeValue.NewBuffer(2); err != nil {
		t.Fatalf("NewBuffer returned error: %v", err)
	}
	defer buffer.Release()

	if err = buffer.Upload([]float32{1}); err == nil || !strings.Contains(err.Error(), "mismatch") {
		t.Fatalf("Upload length mismatch error = %v", err)
	}
	if err = buffer.Download(make([]float32, 1)); err == nil || !strings.Contains(err.Error(), "mismatch") {
		t.Fatalf("Download length mismatch error = %v", err)
	}

	backendValue.uploadErr = errors.New("upload boom")
	backendValue.downloadErr = errors.New("download boom")

	if err = buffer.Upload([]float32{1, 2}); err == nil || !strings.Contains(err.Error(), "upload boom") {
		t.Fatalf("Upload backend error = %v", err)
	}
	if err = buffer.Download(make([]float32, 2)); err == nil || !strings.Contains(err.Error(), "download boom") {
		t.Fatalf("Download backend error = %v", err)
	}

	if byteBuffer, err = runtimeValue.NewByteBuffer(4); err != nil {
		t.Fatalf("NewByteBuffer returned error: %v", err)
	}
	defer byteBuffer.Release()

	if err = byteBuffer.UploadBytes([]byte{1, 2, 3, 4}); err == nil || !strings.Contains(err.Error(), "upload boom") {
		t.Fatalf("UploadBytes backend error = %v", err)
	}
	if err = byteBuffer.DownloadBytes(make([]byte, 4)); err == nil || !strings.Contains(err.Error(), "download boom") {
		t.Fatalf("DownloadBytes backend error = %v", err)
	}
	if err = byteBuffer.UploadUint16([]uint16{1, 2}); err == nil || !strings.Contains(err.Error(), "upload boom") {
		t.Fatalf("UploadUint16 backend error = %v", err)
	}
	if err = byteBuffer.DownloadUint16(make([]uint16, 2)); err == nil || !strings.Contains(err.Error(), "download boom") {
		t.Fatalf("DownloadUint16 backend error = %v", err)
	}
}
