package matrix

import (
	"errors"
	"testing"

	"github.com/GopherML/neuralnetwork/internal/device"
)

func Test_ExecutionAdapterValidation_Internal(t *testing.T) {
	type testcase struct {
		name string
		run  func() error
	}

	var (
		valid      *Matrix
		other      *Matrix
		wrongShape *Matrix
		corrupt    Matrix
		nilMatrix  *Matrix
		badRuntime device.Runtime
		badExec    *device.Execution
		nilExec    *device.Execution
		tests      []testcase
		tt         testcase
		err        error
	)

	if valid, err = FromSlice(2, 2, []float32{1, 2, 3, 4}); err != nil {
		t.Fatalf("FromSlice returned error: %v", err)
	}
	if other, err = FromSlice(2, 2, []float32{5, 6, 7, 8}); err != nil {
		t.Fatalf("FromSlice returned error: %v", err)
	}
	if wrongShape, err = FromSlice(2, 3, []float32{1, 2, 3, 4, 5, 6}); err != nil {
		t.Fatalf("FromSlice returned error: %v", err)
	}
	corrupt = Matrix{rows: 2, cols: 2, data: []float32{1}}
	badExec = device.NewExecution(&badRuntime)

	tests = []testcase{
		{
			name: "CategoricalCrossEntropyValue bad predictions type",
			run: func() error {
				_, _, err := device.CategoricalCrossEntropyValue("bad", valid, 1e-7)
				return err
			},
		},
		{
			name: "CategoricalCrossEntropyValue bad targets type",
			run: func() error {
				_, _, err := device.CategoricalCrossEntropyValue(valid, "bad", 1e-7)
				return err
			},
		},
		{
			name: "CategoricalCrossEntropyValue shape mismatch",
			run: func() error {
				_, _, err := device.CategoricalCrossEntropyValue(valid, wrongShape, 1e-7)
				return err
			},
		},
		{
			name: "CategoricalCrossEntropyGradient bad predictions type",
			run: func() error {
				_, err := device.CategoricalCrossEntropyGradient("bad", valid, other, 1e-7)
				return err
			},
		},
		{
			name: "CategoricalCrossEntropyGradient bad targets type",
			run: func() error {
				_, err := device.CategoricalCrossEntropyGradient(valid, "bad", other, 1e-7)
				return err
			},
		},
		{
			name: "CategoricalCrossEntropyGradient bad gradient type",
			run: func() error {
				_, err := device.CategoricalCrossEntropyGradient(valid, valid, "bad", 1e-7)
				return err
			},
		},
		{
			name: "CategoricalCrossEntropyGradient shape mismatch",
			run: func() error {
				_, err := device.CategoricalCrossEntropyGradient(valid, wrongShape, other, 1e-7)
				return err
			},
		},
		{
			name: "ReLUForward bad input type",
			run: func() error {
				_, err := device.ReLUForward("bad", valid)
				return err
			},
		},
		{
			name: "ReLUForward bad output type",
			run: func() error {
				_, err := device.ReLUForward(valid, "bad")
				return err
			},
		},
		{
			name: "ReLUForward invalid input",
			run: func() error {
				_, err := device.ReLUForward(&corrupt, valid)
				return err
			},
		},
		{
			name: "ReLUForward output shape mismatch",
			run: func() error {
				_, err := device.ReLUForward(valid, wrongShape)
				return err
			},
		},
		{
			name: "ReLUBackward bad input type",
			run: func() error {
				_, err := device.ReLUBackward("bad", valid, other)
				return err
			},
		},
		{
			name: "ReLUBackward bad output gradient type",
			run: func() error {
				_, err := device.ReLUBackward(valid, "bad", other)
				return err
			},
		},
		{
			name: "ReLUBackward bad input gradient type",
			run: func() error {
				_, err := device.ReLUBackward(valid, valid, "bad")
				return err
			},
		},
		{
			name: "ReLUBackward invalid input",
			run: func() error {
				_, err := device.ReLUBackward(&corrupt, valid, other)
				return err
			},
		},
		{
			name: "ReLUBackward output gradient shape mismatch",
			run: func() error {
				_, err := device.ReLUBackward(valid, wrongShape, other)
				return err
			},
		},
		{
			name: "ReLUBackward input gradient shape mismatch",
			run: func() error {
				_, err := device.ReLUBackward(valid, other, wrongShape)
				return err
			},
		},
		{
			name: "ReLUBackward alias gradients",
			run: func() error {
				_, err := device.ReLUBackward(valid, other, other)
				return err
			},
		},
		{
			name: "Reset bad value type",
			run: func() error {
				_, err := device.Reset("bad")
				return err
			},
		},
		{
			name: "Reset invalid matrix",
			run: func() error {
				_, err := device.Reset(&corrupt)
				return err
			},
		},
		{
			name: "bindMatrixExecution bad type",
			run: func() error {
				_, err := bindMatrixExecution("bad", badExec)
				return err
			},
		},
		{
			name: "bindMatrixExecution nil matrix",
			run: func() error {
				_, err := bindMatrixExecution(nilMatrix, badExec)
				return err
			},
		},
		{
			name: "bindMatrixExecution nil execution",
			run: func() error {
				_, err := bindMatrixExecution(valid, nilExec)
				return err
			},
		},
		{
			name: "bindMatrixExecution uninitialized runtime",
			run: func() error {
				_, err := bindMatrixExecution(valid, badExec)
				return err
			},
		},
		{
			name: "matrixExecutionValue bad type",
			run: func() error {
				_, err := matrixExecutionValue("bad")
				return err
			},
		},
		{
			name: "unbindMatrixExecution bad type",
			run: func() error {
				return unbindMatrixExecution("bad", badExec)
			},
		},
	}

	for _, tt = range tests {
		t.Run(tt.name, func(t *testing.T) {
			if err = tt.run(); err == nil {
				t.Fatalf("%s returned nil error, want error", tt.name)
			}
		})
	}
}

func Test_ExecutionAdapterNoOpAndUnboundPaths_Internal(t *testing.T) {
	var (
		valid     *Matrix
		other     *Matrix
		dest      *Matrix
		nilMatrix *Matrix
		exec      *device.Execution
		handled   bool
		err       error
	)

	if valid, err = FromSlice(2, 2, []float32{1, 2, 3, 4}); err != nil {
		t.Fatalf("FromSlice returned error: %v", err)
	}
	if other, err = FromSlice(2, 2, []float32{1, 0, 0, 1}); err != nil {
		t.Fatalf("FromSlice returned error: %v", err)
	}
	if dest, err = New(2, 2); err != nil {
		t.Fatalf("New returned error: %v", err)
	}

	if exec, err = matrixExecutionValue(nilMatrix); err != nil || exec != nil {
		t.Fatalf("matrixExecutionValue(nil) = (%v, %v), want (nil, nil)", exec, err)
	}
	if exec, err = device.BoundExecution(valid); err != nil || exec != nil {
		t.Fatalf("BoundExecution(unbound) = (%v, %v), want (nil, nil)", exec, err)
	}
	if err = unbindMatrixExecution(nilMatrix, nil); err != nil {
		t.Fatalf("unbindMatrixExecution(nil) returned error: %v", err)
	}
	if err = unbindMatrixExecution(valid, nil); err != nil {
		t.Fatalf("unbindMatrixExecution(unbound) returned error: %v", err)
	}
	if exec = nilMatrix.execution(); exec != nil {
		t.Fatalf("nil.execution() = %v, want nil", exec)
	}
	if exec, err = compatibleExecution(nilMatrix, valid); err != nil || exec != nil {
		t.Fatalf("compatibleExecution(unbound) = (%v, %v), want (nil, nil)", exec, err)
	}
	if err = inheritExecution(dest, valid, other); err != nil {
		t.Fatalf("inheritExecution(unbound) returned error: %v", err)
	}
	if err = valid.executionBarrier(device.BoundaryHostObservation); err != nil {
		t.Fatalf("executionBarrier(unbound) returned error: %v", err)
	}

	if _, handled, err = device.CategoricalCrossEntropyValue(valid, other, 1e-7); err != nil || handled {
		t.Fatalf("CategoricalCrossEntropyValue(unbound) = (%v, %v), want (false, nil)", handled, err)
	}
	if handled, err = device.CategoricalCrossEntropyGradient(valid, other, dest, 1e-7); err != nil || handled {
		t.Fatalf("CategoricalCrossEntropyGradient(unbound) = (%v, %v), want (false, nil)", handled, err)
	}
	if handled, err = device.SGD(nil, 0.1); err != nil || handled {
		t.Fatalf("SGD(nil) = (%v, %v), want (false, nil)", handled, err)
	}
	if handled, err = device.ReLUForward(valid, dest); err != nil || handled {
		t.Fatalf("ReLUForward(unbound) = (%v, %v), want (false, nil)", handled, err)
	}
	if handled, err = device.ReLUBackward(valid, other, dest); err != nil || handled {
		t.Fatalf("ReLUBackward(unbound) = (%v, %v), want (false, nil)", handled, err)
	}
	if handled, err = device.Reset(valid); err != nil || handled {
		t.Fatalf("Reset(unbound) = (%v, %v), want (false, nil)", handled, err)
	}
}

func Test_ResidencyNilAndHostGuards_Internal(t *testing.T) {
	var (
		valid      *Matrix
		dest       *Matrix
		nilMatrix  *Matrix
		badRuntime device.Runtime
		badExec    *device.Execution
		err        error
	)

	if valid, err = FromSlice(2, 2, []float32{1, 2, 3, 4}); err != nil {
		t.Fatalf("FromSlice returned error: %v", err)
	}
	if dest, err = New(2, 2); err != nil {
		t.Fatalf("New returned error: %v", err)
	}
	badExec = device.NewExecution(&badRuntime)

	if err = nilMatrix.ensureHostCurrent(); err != nil {
		t.Fatalf("nil.ensureHostCurrent() = %v, want nil", err)
	}
	if err = nilMatrix.markHostWrite(); err != nil {
		t.Fatalf("nil.markHostWrite() = %v, want nil", err)
	}
	if err = nilMatrix.ensureResidency(&badRuntime); err == nil {
		t.Fatal("nil.ensureResidency returned nil error, want error")
	}
	if err = valid.ensureResidency(nil); err == nil {
		t.Fatal("ensureResidency(nil) returned nil error, want error")
	}
	if _, _, _, err = valid.ensureDeviceBuffer(nil); err == nil {
		t.Fatal("ensureDeviceBuffer(nil) returned nil error, want error")
	}
	if _, _, _, err = valid.ensureExecutionDeviceBuffer(nil); err == nil {
		t.Fatal("ensureExecutionDeviceBuffer(nil) returned nil error, want error")
	}
	if _, _, _, err = valid.ensureExecutionDeviceBuffer(badExec); err == nil {
		t.Fatal("ensureExecutionDeviceBuffer(badExec) returned nil error, want error")
	}
	if _, _, err = valid.beginDeviceWrite(nil); err == nil {
		t.Fatal("beginDeviceWrite(nil) returned nil error, want error")
	}
	if _, _, err = valid.beginExecutionDeviceWrite(nil); err == nil {
		t.Fatal("beginExecutionDeviceWrite(nil) returned nil error, want error")
	}
	if _, _, err = valid.beginExecutionDeviceWrite(badExec); err == nil {
		t.Fatal("beginExecutionDeviceWrite(badExec) returned nil error, want error")
	}
	if err = nilMatrix.publishDeviceWrite(nil); err == nil {
		t.Fatal("nil.publishDeviceWrite returned nil error, want error")
	}
	if err = valid.publishDeviceWrite(nil); err == nil {
		t.Fatal("publishDeviceWrite(nil residency) returned nil error, want error")
	}
	if err = nilMatrix.failDeviceWrite(nil, errors.New("boom")); err != nil {
		t.Fatalf("nil.failDeviceWrite returned error: %v", err)
	}
	if err = valid.failDeviceWrite(nil, errors.New("boom")); err != nil {
		t.Fatalf("failDeviceWrite(nil buffer) returned error: %v", err)
	}
	if err = nilMatrix.detachDevice(); err != nil {
		t.Fatalf("nil.detachDevice returned error: %v", err)
	}
	if err = valid.detachDevice(); err != nil {
		t.Fatalf("valid.detachDevice (nil residency) returned error: %v", err)
	}
	if err = copyMatrixHost(valid, dest); err != nil {
		t.Fatalf("copyMatrixHost returned error: %v", err)
	}
	if dest.data[0] != 1 || dest.data[3] != 4 {
		t.Fatalf("copyMatrixHost copied %v, want [1 2 3 4]", dest.data)
	}
}

func Test_MatrixInternalHelpers_Internal(t *testing.T) {
	var (
		nilMatrix *Matrix
		valid     *Matrix
		corrupt   Matrix
		maxInt    int
		err       error
	)

	maxInt = int(^uint(0) >> 1)
	if _, err = nilMatrix.matrixSize(); err == nil {
		t.Fatal("nil.matrixSize() returned nil error, want error")
	}
	if _, err = rowViewOffset(maxInt, 2); err == nil {
		t.Fatal("rowViewOffset overflow returned nil error, want error")
	}
	if err = expireRowView(nil); err != nil {
		t.Fatalf("expireRowView(nil) returned error: %v", err)
	}

	if valid, err = FromSlice(2, 2, []float32{1, 2, 3, 4}); err != nil {
		t.Fatalf("FromSlice returned error: %v", err)
	}
	corrupt = Matrix{rows: 2, cols: 2, data: []float32{1}}
	if err = valid.sameShape(&corrupt); err == nil {
		t.Fatal("sameShape with corrupt other returned nil error, want error")
	}
	if _, err = valid.MatMul(&corrupt); err == nil {
		t.Fatal("MatMul with corrupt other returned nil error, want error")
	}
	if err = valid.MatMulInto(&corrupt, valid); err == nil {
		t.Fatal("MatMulInto with corrupt other returned nil error, want error")
	}
	if err = valid.MatMulLeftTransposeInto(&corrupt, valid); err == nil {
		t.Fatal("MatMulLeftTransposeInto with corrupt other returned nil error, want error")
	}
	if err = valid.MatMulRightTransposeInto(&corrupt, valid); err == nil {
		t.Fatal("MatMulRightTransposeInto with corrupt other returned nil error, want error")
	}
}
