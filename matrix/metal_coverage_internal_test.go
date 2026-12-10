//go:build darwin && cgo && metal && !purego

package matrix

import (
	"errors"
	"math"
	"testing"

	"github.com/GopherML/neuralnetwork/internal/device"
)

func Test_MetalOperations_ForwardBackwardAndTraining(t *testing.T) {
	requireMetalAvailable(t)

	t.Run("AddRowVectorInPlace pending and fallback", func(t *testing.T) {
		var (
			exec   *device.Execution
			left   *Matrix
			right  *Matrix
			values *Matrix
			rowVec *Matrix
			want   *Matrix
			err    error
		)

		left = metalTestMatrix(t, 128, 128, 0.25)
		right = metalTestMatrix(t, 128, 128, -0.5)
		rowVec = metalTestMatrix(t, 1, 128, 0.125)
		if values, err = New(128, 128); err != nil {
			t.Fatalf("New returned error: %v", err)
		}
		if want, err = New(128, 128); err != nil {
			t.Fatalf("New returned error: %v", err)
		}
		matMulIntoPure(left, right, want)
		if err = want.AddRowVectorInPlace(rowVec); err != nil {
			t.Fatalf("CPU AddRowVectorInPlace returned error: %v", err)
		}

		exec = newActivatedMetalExecution(t)
		if err = exec.Bind(left); err != nil {
			t.Fatalf("Bind returned error: %v", err)
		}
		if err = left.MatMulInto(right, values); err != nil {
			t.Fatalf("MatMulInto returned error: %v", err)
		}
		// values now has a pending buffer inside an activated execution.
		if err = values.AddRowVectorInPlace(rowVec); err != nil {
			t.Fatalf("Metal AddRowVectorInPlace returned error: %v", err)
		}
		if err = exec.Finish(); err != nil {
			t.Fatalf("Finish returned error: %v", err)
		}
		requireMetalMatrixValues(t, values, want, metalMatMulTestEpsilon)

		// Now values is no longer pending; inside a newly activated execution it falls back cleanly.
		exec = newTestMetalExecution(t)
		if err = exec.Bind(left); err != nil {
			t.Fatalf("Bind returned error: %v", err)
		}
		var tmp *Matrix
		if tmp, err = New(128, 128); err != nil {
			t.Fatalf("New returned error: %v", err)
		}
		if err = left.MatMulInto(right, tmp); err != nil {
			t.Fatalf("MatMulInto returned error: %v", err)
		}
		if err = exec.Bind(values); err != nil {
			t.Fatalf("Bind values returned error: %v", err)
		}
		if err = values.AddRowVectorInPlace(rowVec); err != nil {
			t.Fatalf("fallback AddRowVectorInPlace returned error: %v", err)
		}
		if err = exec.Finish(); err != nil {
			t.Fatalf("Finish returned error: %v", err)
		}
	})

	t.Run("ReLU forward and backward", func(t *testing.T) {
		var (
			exec       *device.Execution
			input      *Matrix
			reluOut    *Matrix
			outGrad    *Matrix
			inGrad     *Matrix
			handled    bool
			err        error
			wantOut    []float32
			wantInGrad []float32
			gotOut     []float32
			gotInGrad  []float32
			index      int
		)

		exec = newActivatedMetalExecution(t)
		input = mustFromSlice(t, 2, 4, []float32{-2, -0.5, 0, 1.5, 3, -1, 0.25, -4})
		outGrad = mustFromSlice(t, 2, 4, []float32{1, 2, 3, 4, 5, 6, 7, 8})
		if reluOut, err = New(2, 4); err != nil {
			t.Fatalf("New returned error: %v", err)
		}
		if inGrad, err = New(2, 4); err != nil {
			t.Fatalf("New returned error: %v", err)
		}
		if err = exec.Bind(input); err != nil {
			t.Fatalf("Bind input returned error: %v", err)
		}

		if handled, err = device.ReLUForward(input, reluOut); err != nil || !handled {
			t.Fatalf("ReLUForward = (%v, %v), want (true, nil)", handled, err)
		}
		if handled, err = device.ReLUBackward(input, outGrad, inGrad); err != nil || !handled {
			t.Fatalf("ReLUBackward = (%v, %v), want (true, nil)", handled, err)
		}
		if err = exec.Finish(); err != nil {
			t.Fatalf("Finish returned error: %v", err)
		}

		wantOut = []float32{0, 0, 0, 1.5, 3, 0, 0.25, 0}
		wantInGrad = []float32{0, 0, 0, 4, 5, 0, 7, 0}
		if gotOut, err = reluOut.Values(); err != nil {
			t.Fatalf("reluOut.Values returned error: %v", err)
		}
		if gotInGrad, err = inGrad.Values(); err != nil {
			t.Fatalf("inGrad.Values returned error: %v", err)
		}
		for index = range wantOut {
			requireMetalFloat(t, gotOut[index], wantOut[index], 1e-5)
			requireMetalFloat(t, gotInGrad[index], wantInGrad[index], 1e-5)
		}

		// Also test unactivated execution when input is already device-current.
		exec = newTestMetalExecution(t)
		if err = exec.Bind(reluOut); err != nil {
			t.Fatalf("Bind reluOut returned error: %v", err)
		}
		if handled, err = device.ReLUBackward(reluOut, outGrad, inGrad); err != nil || !handled {
			t.Fatalf("ReLUBackward(device-current, unactivated) = (%v, %v), want (true, nil)", handled, err)
		}
		if err = exec.Finish(); err != nil {
			t.Fatalf("Finish returned error: %v", err)
		}
	})

	t.Run("Add Softmax ColumnSums AccumulateColumnSums and Reset", func(t *testing.T) {
		var (
			exec        *device.Execution
			a           *Matrix
			b           *Matrix
			sum         *Matrix
			softmaxOut  *Matrix
			softmaxGrad *Matrix
			outGrad     *Matrix
			colSum      *Matrix
			accColSum   *Matrix
			wantSum     *Matrix
			wantSoftmax *Matrix
			wantBack    *Matrix
			wantColSum  *Matrix
			wantAcc     *Matrix
			handled     bool
			err         error
		)

		a = mustFromSlice(t, 2, 3, []float32{1, -1, 0.5, 2, 0, -0.5})
		b = mustFromSlice(t, 2, 3, []float32{0.5, 2, -0.5, 1, 1, 1.5})
		outGrad = mustFromSlice(t, 2, 3, []float32{0.2, 0.5, 0.3, 0.1, 0.4, 0.5})
		accColSum = mustFromSlice(t, 1, 3, []float32{10, 20, 30})
		wantAcc = mustFromSlice(t, 1, 3, []float32{10, 20, 30})

		if wantSum, err = a.Add(b); err != nil {
			t.Fatalf("CPU Add returned error: %v", err)
		}
		if wantSoftmax, err = New(2, 3); err != nil {
			t.Fatalf("New returned error: %v", err)
		}
		if err = a.SoftmaxRowsInto(wantSoftmax); err != nil {
			t.Fatalf("CPU SoftmaxRowsInto returned error: %v", err)
		}
		if wantBack, err = New(2, 3); err != nil {
			t.Fatalf("New returned error: %v", err)
		}
		if err = a.SoftmaxRowsBackwardInto(outGrad, wantBack); err != nil {
			t.Fatalf("CPU SoftmaxRowsBackwardInto returned error: %v", err)
		}
		if wantColSum, err = New(1, 3); err != nil {
			t.Fatalf("New returned error: %v", err)
		}
		if err = a.ColumnSumsInto(wantColSum); err != nil {
			t.Fatalf("CPU ColumnSumsInto returned error: %v", err)
		}
		if err = a.AccumulateColumnSumsInto(wantAcc); err != nil {
			t.Fatalf("CPU AccumulateColumnSumsInto returned error: %v", err)
		}

		if sum, err = New(2, 3); err != nil {
			t.Fatalf("New returned error: %v", err)
		}
		if softmaxOut, err = New(2, 3); err != nil {
			t.Fatalf("New returned error: %v", err)
		}
		if softmaxGrad, err = New(2, 3); err != nil {
			t.Fatalf("New returned error: %v", err)
		}
		if colSum, err = New(1, 3); err != nil {
			t.Fatalf("New returned error: %v", err)
		}

		exec = newActivatedMetalExecution(t)
		if err = exec.Bind(a); err != nil {
			t.Fatalf("Bind a returned error: %v", err)
		}
		if err = a.AddInto(b, sum); err != nil {
			t.Fatalf("Metal AddInto returned error: %v", err)
		}
		if err = a.SoftmaxRowsInto(softmaxOut); err != nil {
			t.Fatalf("Metal SoftmaxRowsInto returned error: %v", err)
		}
		if err = a.SoftmaxRowsBackwardInto(outGrad, softmaxGrad); err != nil {
			t.Fatalf("Metal SoftmaxRowsBackwardInto returned error: %v", err)
		}
		if err = a.ColumnSumsInto(colSum); err != nil {
			t.Fatalf("Metal ColumnSumsInto returned error: %v", err)
		}
		if err = a.AccumulateColumnSumsInto(accColSum); err != nil {
			t.Fatalf("Metal AccumulateColumnSumsInto returned error: %v", err)
		}
		if err = exec.Finish(); err != nil {
			t.Fatalf("Finish returned error: %v", err)
		}

		requireMetalMatrixValues(t, sum, wantSum, 1e-5)
		requireMetalMatrixValues(t, softmaxOut, wantSoftmax, 1e-5)
		requireMetalMatrixValues(t, softmaxGrad, wantBack, 1e-5)
		requireMetalMatrixValues(t, colSum, wantColSum, 1e-5)
		requireMetalMatrixValues(t, accColSum, wantAcc, 1e-5)

		// Unactivated execution with device-current input for SoftmaxRowsBackwardInto.
		exec = newTestMetalExecution(t)
		if err = exec.Bind(sum); err != nil {
			t.Fatalf("Bind sum returned error: %v", err)
		}
		var sumGrad *Matrix
		if sumGrad, err = New(2, 3); err != nil {
			t.Fatalf("New returned error: %v", err)
		}
		if err = sum.SoftmaxRowsBackwardInto(outGrad, sumGrad); err != nil {
			t.Fatalf("SoftmaxRowsBackwardInto(device-current, unactivated) returned error: %v", err)
		}
		if err = exec.Finish(); err != nil {
			t.Fatalf("Finish returned error: %v", err)
		}

		// Reset on unbound device-current matrix.
		if handled, err = device.Reset(sumGrad); err != nil || !handled {
			t.Fatalf("device.Reset(device-current) = (%v, %v), want (true, nil)", handled, err)
		}
		var zeroWant *Matrix
		if zeroWant, err = New(2, 3); err != nil {
			t.Fatalf("New returned error: %v", err)
		}
		requireMetalMatrixValues(t, sumGrad, zeroWant, 0)
	})

	t.Run("CategoricalCrossEntropy and SGD", func(t *testing.T) {
		var (
			exec       *device.Execution
			preds      *Matrix
			targets    *Matrix
			grad       *Matrix
			params     *Matrix
			badTargets *Matrix
			loss       float32
			wantLoss   float32
			handled    bool
			err        error
			gotParams  []float32
			gotGrad    []float32
			targetErr  device.CategoricalTargetError
		)

		preds = mustFromSlice(t, 2, 3, []float32{0.7, 0.2, 0.1, 0.1, 0.8, 0.1})
		targets = mustFromSlice(t, 2, 3, []float32{1, 0, 0, 0, 1, 0})
		params = mustFromSlice(t, 2, 3, []float32{1, 2, 3, 4, 5, 6})
		if grad, err = New(2, 3); err != nil {
			t.Fatalf("New returned error: %v", err)
		}
		wantLoss = float32(-(math.Log(0.7) + math.Log(0.8)) / 2)

		exec = newActivatedMetalExecution(t)
		if err = exec.Bind(preds); err != nil {
			t.Fatalf("Bind preds returned error: %v", err)
		}
		// Unvalidated targets -> gradient returns handled=false.
		if handled, err = device.CategoricalCrossEntropyGradient(preds, targets, grad, 1e-7); err != nil || handled {
			t.Fatalf("CategoricalCrossEntropyGradient(unvalidated) = (%v, %v), want (false, nil)", handled, err)
		}
		if loss, handled, err = device.CategoricalCrossEntropyValue(preds, targets, 1e-7); err != nil || !handled {
			t.Fatalf("CategoricalCrossEntropyValue = (%g, %v, %v), want handled=true", loss, handled, err)
		}
		requireMetalFloat(t, loss, wantLoss, 1e-4)

		// Now targets is validated; gradient runs on Metal and leaves grad pending.
		if handled, err = device.CategoricalCrossEntropyGradient(preds, targets, grad, 1e-7); err != nil || !handled {
			t.Fatalf("CategoricalCrossEntropyGradient = (%v, %v), want (true, nil)", handled, err)
		}
		if err = exec.Bind(params); err != nil {
			t.Fatalf("Bind params returned error: %v", err)
		}
		if handled, err = device.SGD([]device.ParameterUpdate{{Values: params, Gradient: grad}}, 0.5); err != nil || !handled {
			t.Fatalf("SGD = (%v, %v), want (true, nil)", handled, err)
		}
		if err = exec.Finish(); err != nil {
			t.Fatalf("Finish returned error: %v", err)
		}

		// Verify grad was reset to 0 by encodeSGDReset and params updated.
		if gotGrad, err = grad.Values(); err != nil {
			t.Fatalf("grad.Values returned error: %v", err)
		}
		for _, v := range gotGrad {
			requireMetalFloat(t, v, 0, 1e-6)
		}
		if gotParams, err = params.Values(); err != nil {
			t.Fatalf("params.Values returned error: %v", err)
		}
		// grad[0,0] = -target[0,0] / (max(pred[0,0], eps) * rows) = -1 / (0.7 * 2) = -0.7142857
		// param[0,0] = 1 - 0.5 * (-0.7142857) = 1.3571429
		requireMetalFloat(t, gotParams[0], float32(1.0+0.5/(0.7*2.0)), 1e-4)

		// Invalid categorical targets: non-binary (status=1) and wrong one-hot count (status=2).
		exec = newActivatedMetalExecution(t)
		badTargets = mustFromSlice(t, 1, 2, []float32{0.5, 0.5})
		var smallPreds *Matrix
		smallPreds = mustFromSlice(t, 1, 2, []float32{0.5, 0.5})
		if err = exec.Bind(smallPreds); err != nil {
			t.Fatalf("Bind smallPreds returned error: %v", err)
		}
		_, handled, err = device.CategoricalCrossEntropyValue(smallPreds, badTargets, 1e-7)
		if !handled || !errors.As(err, &targetErr) || !targetErr.NonBinary {
			t.Fatalf("CategoricalCrossEntropyValue(non-binary) = (%v, %v), want NonBinary target error", handled, err)
		}
		if err = exec.Finish(); err != nil {
			t.Fatalf("Finish returned error: %v", err)
		}

		exec = newActivatedMetalExecution(t)
		badTargets = mustFromSlice(t, 1, 2, []float32{1, 1})
		if err = exec.Bind(smallPreds); err != nil {
			t.Fatalf("Bind smallPreds returned error: %v", err)
		}
		_, handled, err = device.CategoricalCrossEntropyValue(smallPreds, badTargets, 1e-7)
		if !handled || !errors.As(err, &targetErr) || targetErr.NonBinary {
			t.Fatalf("CategoricalCrossEntropyValue(two ones) = (%v, %v), want non-NonBinary target error", handled, err)
		}
		if err = exec.Finish(); err != nil {
			t.Fatalf("Finish returned error: %v", err)
		}
	})
}

func Test_MetalMatMulAndCopyEdges(t *testing.T) {
	requireMetalAvailable(t)

	t.Run("small matmul host fallback and activated Metal path", func(t *testing.T) {
		var (
			exec  *device.Execution
			left  *Matrix
			right *Matrix
			dest  *Matrix
			want  *Matrix
			err   error
		)

		left = mustFromSlice(t, 2, 2, []float32{1, 2, 3, 4})
		right = mustFromSlice(t, 2, 2, []float32{5, 6, 7, 8})
		if dest, err = New(2, 2); err != nil {
			t.Fatalf("New returned error: %v", err)
		}
		if want, err = New(2, 2); err != nil {
			t.Fatalf("New returned error: %v", err)
		}

		// Small matrices outside activated execution hit matMulHost for all 3 variants.
		if err = metalRunMatMul(left, right, dest, metalMatMulStandard); err != nil {
			t.Fatalf("metalRunMatMul(standard host) returned error: %v", err)
		}
		matMulIntoPure(left, right, want)
		requireMetalMatrixValues(t, dest, want, 1e-5)

		if err = metalRunMatMul(left, right, dest, metalMatMulLeftTranspose); err != nil {
			t.Fatalf("metalRunMatMul(leftT host) returned error: %v", err)
		}
		matMulLeftTransposeIntoPure(left, right, want)
		requireMetalMatrixValues(t, dest, want, 1e-5)

		if err = metalRunMatMul(left, right, dest, metalMatMulRightTranspose); err != nil {
			t.Fatalf("metalRunMatMul(rightT host) returned error: %v", err)
		}
		matMulRightTransposeIntoPure(left, right, want)
		requireMetalMatrixValues(t, dest, want, 1e-5)

		// Unsupported variant in matMulHost.
		if err = matMulHost(left, right, dest, 99); err == nil {
			t.Fatal("matMulHost(invalid variant) returned nil error, want error")
		}
		if _, err = metalOperation(99); err == nil {
			t.Fatal("metalOperation(invalid variant) returned nil error, want error")
		}

		// Small matrices inside an activated execution run on Metal.
		exec = newActivatedMetalExecution(t)
		if err = exec.Bind(left); err != nil {
			t.Fatalf("Bind left returned error: %v", err)
		}
		if err = left.MatMulInto(right, dest); err != nil {
			t.Fatalf("activated small MatMulInto returned error: %v", err)
		}
		if err = exec.Finish(); err != nil {
			t.Fatalf("Finish returned error: %v", err)
		}
		matMulIntoPure(left, right, want)
		requireMetalMatrixValues(t, dest, want, 1e-4)
	})

	t.Run("dimension and eligibility guards", func(t *testing.T) {
		var (
			nilMatrix *Matrix
			empty     Matrix
			oversized Matrix
			valid     *Matrix
		)

		valid = mustFromSlice(t, 2, 2, []float32{1, 2, 3, 4})
		empty = Matrix{rows: 1, cols: 1}
		oversized = Matrix{rows: int(maxMetalUint32) + 1, cols: 1, data: []float32{1}}

		if metalMatMulDimensionsSupported(nilMatrix, valid, valid, metalMatMulStandard) {
			t.Fatal("expected nil left to be unsupported")
		}
		if metalMatMulDimensionsSupported(&empty, valid, valid, metalMatMulStandard) {
			t.Fatal("expected empty data to be unsupported")
		}
		if metalMatMulDimensionsSupported(valid, valid, valid, 99) {
			t.Fatal("expected invalid variant to be unsupported")
		}
		if metalMatMulDimensionsSupported(&oversized, valid, valid, metalMatMulStandard) {
			t.Fatal("expected oversized dimension to be unsupported")
		}
		if metalMatMulSupported(valid, valid, valid, 99) {
			t.Fatal("expected invalid variant to be unsupported in metalMatMulSupported")
		}
		if metalElementwiseSupported(nilMatrix) {
			t.Fatal("expected nil to be unsupported by metalElementwiseSupported")
		}
		if metalElementwiseSupported(&oversized) {
			t.Fatal("expected oversized to be unsupported by metalElementwiseSupported")
		}
	})

	t.Run("metalError helpers and metalCallMatMul failure", func(t *testing.T) {
		var (
			prevErr string
			exec    *device.Execution
			left    *Matrix
			right   *Matrix
			dest    *Matrix
			err     error
		)

		prevErr = metalLastError()
		defer func() {
			metalSetError(errors.New(prevErr))
		}()

		metalRecordFailure(errors.New("synthetic metal failure"))
		if got := metalLastError(); got != "synthetic metal failure" {
			t.Fatalf("metalLastError() = %q, want %q", got, "synthetic metal failure")
		}

		left = mustFromSlice(t, 2, 2, []float32{1, 2, 3, 4})
		right = mustFromSlice(t, 2, 2, []float32{5, 6, 7, 8})
		if dest, err = New(2, 2); err != nil {
			t.Fatalf("New returned error: %v", err)
		}
		exec = newTestMetalExecution(t)
		if err = metalCallMatMul(exec, left, right, dest, 99); err == nil {
			t.Fatal("metalCallMatMul(invalid variant) returned nil error, want error")
		}
		if err = exec.Finish(); err != nil {
			t.Fatalf("Finish returned error: %v", err)
		}

		// Closed execution causes metalCallMatMul to fail and trigger discard callback.
		if err = metalCallMatMul(exec, left, right, dest, metalMatMulStandard); err == nil {
			t.Fatal("metalCallMatMul(closed exec) returned nil error, want error")
		}

		// Owned metalRunMatMul failure when buffer byte length mismatches declared shape.
		var mismatched Matrix
		var largeRight *Matrix
		var largeDest *Matrix
		mismatched = Matrix{rows: 256, cols: 128, data: []float32{1}}
		largeRight = metalTestMatrix(t, 128, 128, 0.25)
		if largeDest, err = New(256, 128); err != nil {
			t.Fatalf("New returned error: %v", err)
		}
		if err = metalRunMatMul(&mismatched, largeRight, largeDest, metalMatMulStandard); err == nil {
			t.Fatal("metalRunMatMul(mismatched buffer) returned nil error, want error")
		}

		// matMulHost error paths (closed/failed executions).
		var closedExec *device.Execution
		var failedExec *device.Execution
		closedExec = newTestMetalExecution(t)
		if err = closedExec.Finish(); err != nil {
			t.Fatalf("Finish returned error: %v", err)
		}
		if err = left.ensureResidency(closedExec.Runtime()); err != nil {
			t.Fatalf("ensureResidency returned error: %v", err)
		}
		if err = left.residency.BindExecution(closedExec); err != nil {
			t.Fatalf("BindExecution returned error: %v", err)
		}
		if err = matMulHost(left, right, dest, metalMatMulStandard); err == nil {
			t.Fatal("matMulHost(closed left) expected error")
		}
		_ = left.residency.UnbindExecution(closedExec)

		failedExec = newTestMetalExecution(t)
		if err = failedExec.EncodeFill(nil, 0, 0, deviceWritePublication(dest, nil)); err == nil {
			t.Fatal("EncodeFill(nil) expected error")
		}
		if err = failedExec.Bind(left); err != nil {
			t.Fatalf("Bind left returned error: %v", err)
		}
		if err = matMulHost(left, right, dest, metalMatMulStandard); err == nil {
			t.Fatal("matMulHost(failed left) expected error")
		}
		_ = failedExec.Abort(errors.New("cleanup"))

		failedExec = newTestMetalExecution(t)
		if err = failedExec.EncodeFill(nil, 0, 0, deviceWritePublication(dest, nil)); err == nil {
			t.Fatal("EncodeFill(nil) expected error")
		}
		if err = failedExec.Bind(right); err != nil {
			t.Fatalf("Bind right returned error: %v", err)
		}
		if err = matMulHost(left, right, dest, metalMatMulStandard); err == nil {
			t.Fatal("matMulHost(failed right) expected error")
		}
		_ = failedExec.Abort(errors.New("cleanup"))

		failedExec = newTestMetalExecution(t)
		if err = failedExec.EncodeFill(nil, 0, 0, deviceWritePublication(dest, nil)); err == nil {
			t.Fatal("EncodeFill(nil) expected error")
		}
		if err = failedExec.Bind(dest); err != nil {
			t.Fatalf("Bind dest returned error: %v", err)
		}
		if err = matMulHost(left, right, dest, metalMatMulStandard); err == nil {
			t.Fatal("matMulHost(failed dest) expected error")
		}
		_ = failedExec.Abort(errors.New("cleanup"))
	})

	t.Run("copyMatrix paths", func(t *testing.T) {
		var (
			exec   *device.Execution
			src    *Matrix
			dest   *Matrix
			cloned *Matrix
			err    error
		)

		src = mustFromSlice(t, 2, 2, []float32{1, 2, 3, 4})
		if dest, err = New(2, 2); err != nil {
			t.Fatalf("New returned error: %v", err)
		}

		// Copy inside activated execution uses copyMatrixDevice(owned=false).
		exec = newActivatedMetalExecution(t)
		if err = exec.Bind(src); err != nil {
			t.Fatalf("Bind src returned error: %v", err)
		}
		if err = dest.CopyFrom(src); err != nil {
			t.Fatalf("CopyFrom(activated) returned error: %v", err)
		}
		if cloned, err = src.Clone(); err != nil {
			t.Fatalf("Clone(activated) returned error: %v", err)
		}
		if err = exec.Finish(); err != nil {
			t.Fatalf("Finish returned error: %v", err)
		}
		requireMetalMatrixValues(t, dest, src, 0)
		requireMetalMatrixValues(t, cloned, src, 0)

		// Source has residency with host current -> takes copyMatrixHost.
		if err = src.Set(0, 0, 9); err != nil {
			t.Fatalf("Set returned error: %v", err)
		}
		if err = dest.CopyFrom(src); err != nil {
			t.Fatalf("CopyFrom(host current with residency) returned error: %v", err)
		}
		requireMetalMatrixValues(t, dest, src, 0)
	})
}

func Test_MetalSGD_FallbackAndErrorEdges(t *testing.T) {
	requireMetalAvailable(t)

	var (
		exec1      *device.Execution
		exec2      *device.Execution
		values     *Matrix
		grad       *Matrix
		wrongShape *Matrix
		unbound    *Matrix
		extraGrad  *Matrix
		updates    []device.ParameterUpdate
		handled    bool
		index      int
		err        error
	)

	values = mustFromSlice(t, 2, 2, []float32{1, 2, 3, 4})
	grad = mustFromSlice(t, 2, 2, []float32{0.1, 0.2, 0.3, 0.4})
	wrongShape = mustFromSlice(t, 1, 4, []float32{1, 2, 3, 4})
	unbound = mustFromSlice(t, 2, 2, []float32{1, 2, 3, 4})
	extraGrad = mustFromSlice(t, 2, 2, []float32{1, 1, 1, 1})

	// Error paths.
	if _, err = device.SGD([]device.ParameterUpdate{{Values: "bad", Gradient: grad}}, 0.1); err == nil {
		t.Fatal("expected error for non-matrix Values")
	}
	if _, err = device.SGD([]device.ParameterUpdate{{Values: values, Gradient: "bad"}}, 0.1); err == nil {
		t.Fatal("expected error for non-matrix Gradient")
	}
	if _, err = device.SGD([]device.ParameterUpdate{{Values: values, Gradient: wrongShape}}, 0.1); err == nil {
		t.Fatal("expected error for shape mismatch")
	}

	// Unbound fallback.
	if handled, err = device.SGD([]device.ParameterUpdate{{Values: unbound, Gradient: extraGrad}}, 0.1); err != nil || handled {
		t.Fatalf("SGD(unbound) = (%v, %v), want (false, nil)", handled, err)
	}

	// Incompatible execution within pair.
	exec1 = newActivatedMetalExecution(t)
	exec2 = newActivatedMetalExecution(t)
	if err = exec1.Bind(values); err != nil {
		t.Fatalf("Bind values returned error: %v", err)
	}
	if err = exec2.Bind(grad); err != nil {
		t.Fatalf("Bind grad returned error: %v", err)
	}
	if _, err = device.SGD([]device.ParameterUpdate{{Values: values, Gradient: grad}}, 0.1); err == nil {
		t.Fatal("expected error for pair in different executions")
	}
	// Different executions across two pairs.
	var values2 *Matrix
	var grad2 *Matrix
	values2 = mustFromSlice(t, 2, 2, []float32{1, 2, 3, 4})
	grad2 = mustFromSlice(t, 2, 2, []float32{1, 2, 3, 4})
	if err = exec1.Bind(extraGrad); err != nil {
		t.Fatalf("Bind extraGrad returned error: %v", err)
	}
	if err = exec2.Bind(values2); err != nil {
		t.Fatalf("Bind values2 returned error: %v", err)
	}
	if err = extraGrad.AddInto(extraGrad, extraGrad); err != nil {
		t.Fatalf("AddInto returned error: %v", err)
	}
	if err = grad.AddInto(grad, grad); err != nil {
		t.Fatalf("AddInto returned error: %v", err)
	}
	if _, err = device.SGD([]device.ParameterUpdate{
		{Values: values, Gradient: extraGrad},
		{Values: values2, Gradient: grad},
	}, 0.1); err == nil {
		t.Fatal("expected error for parameters belonging to different executions")
	}
	_ = exec2.Finish()

	// Duplicate Values/Gradient and non-pending gradient fallbacks.
	if handled, err = device.SGD([]device.ParameterUpdate{
		{Values: values, Gradient: extraGrad},
		{Values: values, Gradient: grad2},
	}, 0.1); err != nil || handled {
		t.Fatalf("SGD(duplicate values) = (%v, %v), want (false, nil)", handled, err)
	}
	if handled, err = device.SGD([]device.ParameterUpdate{{Values: values, Gradient: values}}, 0.1); err != nil || handled {
		t.Fatalf("SGD(non-pending grad) = (%v, %v), want (false, nil)", handled, err)
	}
	_ = exec1.Finish()

	// Exceeding atomic kernel limit (> 32 updates => > 64 kernels).
	exec1 = newActivatedMetalExecution(t)
	updates = make([]device.ParameterUpdate, 33)
	for index = range updates {
		var p, g *Matrix
		p = mustFromSlice(t, 1, 2, []float32{1, 2})
		g = mustFromSlice(t, 1, 2, []float32{0.1, 0.2})
		if err = exec1.Bind(p); err != nil {
			t.Fatalf("Bind p returned error: %v", err)
		}
		if err = exec1.Bind(g); err != nil {
			t.Fatalf("Bind g returned error: %v", err)
		}
		if err = g.AddInto(g, g); err != nil {
			t.Fatalf("AddInto returned error: %v", err)
		}
		updates[index] = device.ParameterUpdate{Values: p, Gradient: g}
	}
	if handled, err = device.SGD(updates, 0.1); err != nil || handled {
		t.Fatalf("SGD(>64 kernels) = (%v, %v), want (false, nil)", handled, err)
	}
	if err = exec1.Finish(); err != nil {
		t.Fatalf("Finish returned error: %v", err)
	}
}

func Test_MetalExecutionAndResidencyLifecycleErrors(t *testing.T) {
	requireMetalAvailable(t)

	t.Run("execution mismatch and closed execution errors across Matrix methods", func(t *testing.T) {
		var (
			exec1   *device.Execution
			exec2   *device.Execution
			closed  *device.Execution
			a       *Matrix
			b       *Matrix
			dest    *Matrix
			colDest *Matrix
			rowDest *Matrix
			rowVec  *Matrix
			err     error
		)

		a = mustFromSlice(t, 2, 2, []float32{1, 2, 3, 4})
		b = mustFromSlice(t, 2, 2, []float32{5, 6, 7, 8})
		dest = mustFromSlice(t, 2, 2, []float32{0, 0, 0, 0})
		colDest = mustFromSlice(t, 1, 2, []float32{0, 0})
		rowDest = mustFromSlice(t, 2, 1, []float32{0, 0})
		rowVec = mustFromSlice(t, 1, 2, []float32{1, 1})

		exec1 = newTestMetalExecution(t)
		exec2 = newTestMetalExecution(t)
		if err = exec1.Bind(a); err != nil {
			t.Fatalf("Bind a returned error: %v", err)
		}
		if err = exec2.Bind(b); err != nil {
			t.Fatalf("Bind b returned error: %v", err)
		}

		// Cross-execution errors hit inheritExecution / compatibleExecution error paths.
		if _, err = a.Add(b); err == nil {
			t.Fatal("Add across executions expected error")
		}
		if err = a.AddInto(b, dest); err == nil {
			t.Fatal("AddInto across executions expected error")
		}
		if err = a.AddScaledInPlace(b, 1); err == nil {
			t.Fatal("AddScaledInPlace across executions expected error")
		}
		if err = a.AddMappedInPlace(b, func(v float32) float32 { return v }); err == nil {
			t.Fatal("AddMappedInPlace across executions expected error")
		}
		if err = a.AdamUpdateInPlace(b, dest, mustFromSlice(t, 2, 2, []float32{0, 0, 0, 0}), 0.1, 0.9, 0.99, 1e-8, 1, 1); err == nil {
			t.Fatal("AdamUpdateInPlace across executions expected error")
		}
		if _, err = a.Subtract(b); err == nil {
			t.Fatal("Subtract across executions expected error")
		}
		if err = a.SubtractInto(b, dest); err == nil {
			t.Fatal("SubtractInto across executions expected error")
		}
		if _, err = a.MultiplyElements(b); err == nil {
			t.Fatal("MultiplyElements across executions expected error")
		}
		if err = a.MultiplyElementsInto(b, dest); err == nil {
			t.Fatal("MultiplyElementsInto across executions expected error")
		}
		if _, err = a.DivideElements(b); err == nil {
			t.Fatal("DivideElements across executions expected error")
		}
		if err = a.DivideElementsInto(b, dest); err == nil {
			t.Fatal("DivideElementsInto across executions expected error")
		}
		if err = a.SoftmaxRowsInto(b); err == nil {
			t.Fatal("SoftmaxRowsInto across executions expected error")
		}
		if err = a.SoftmaxRowsBackwardInto(b, dest); err == nil {
			t.Fatal("SoftmaxRowsBackwardInto across executions expected error")
		}
		if err = a.SegmentedSoftmaxRowsInto([]int{2}, b); err == nil {
			t.Fatal("SegmentedSoftmaxRowsInto across executions expected error")
		}
		if err = a.SegmentedSoftmaxRowsBackwardInto([]int{2}, b, dest); err == nil {
			t.Fatal("SegmentedSoftmaxRowsBackwardInto across executions expected error")
		}
		if err = a.MatMulInto(b, dest); err == nil {
			t.Fatal("MatMulInto across executions expected error")
		}
		if err = a.MatMulLeftTransposeInto(b, dest); err == nil {
			t.Fatal("MatMulLeftTransposeInto across executions expected error")
		}
		if err = a.MatMulRightTransposeInto(b, dest); err == nil {
			t.Fatal("MatMulRightTransposeInto across executions expected error")
		}
		if err = a.TransposeInto(b); err == nil {
			t.Fatal("TransposeInto across executions expected error")
		}
		if err = a.PairwiseInto(b, dest, func(_, _ int, x, y float32) (float32, error) { return x + y, nil }); err == nil {
			t.Fatal("PairwiseInto across executions expected error")
		}
		if err = a.CopyFrom(b); err == nil {
			t.Fatal("CopyFrom across executions expected error")
		}
		if err = a.SelectRowsInto([]int{0}, b); err == nil {
			t.Fatal("SelectRowsInto across executions expected error")
		}
		if err = exec2.Bind(colDest); err != nil {
			t.Fatalf("Bind colDest returned error: %v", err)
		}
		if err = exec2.Bind(rowDest); err != nil {
			t.Fatalf("Bind rowDest returned error: %v", err)
		}
		if err = exec2.Bind(rowVec); err != nil {
			t.Fatalf("Bind rowVec returned error: %v", err)
		}
		if err = a.RowSumsInto(rowDest); err == nil {
			t.Fatal("RowSumsInto across executions expected error")
		}
		if err = a.ColumnSumsInto(colDest); err == nil {
			t.Fatal("ColumnSumsInto across executions expected error")
		}
		if err = a.AccumulateColumnSumsInto(colDest); err == nil {
			t.Fatal("AccumulateColumnSumsInto across executions expected error")
		}
		if err = a.AddRowVectorInPlace(rowVec); err == nil {
			t.Fatal("AddRowVectorInPlace across executions expected error")
		}
		if err = a.ApplyInto(func(v float32) float32 { return v }, b); err == nil {
			t.Fatal("ApplyInto across executions expected error")
		}

		// Device ops return errors when incompatible.
		if _, _, err = device.CategoricalCrossEntropyValue(a, b, 1e-7); err == nil {
			t.Fatal("CategoricalCrossEntropyValue across executions expected error")
		}
		if _, err = device.CategoricalCrossEntropyGradient(a, b, dest, 1e-7); err == nil {
			t.Fatal("CategoricalCrossEntropyGradient across executions expected error")
		}
		if _, err = device.ReLUForward(a, b); err == nil {
			t.Fatal("ReLUForward across executions expected error")
		}
		if _, err = device.ReLUBackward(a, b, dest); err == nil {
			t.Fatal("ReLUBackward across executions expected error")
		}

		_ = exec1.Finish()
		_ = exec2.Finish()

		// Bind directly to a closed execution to trigger !Active() guards.
		closed = newTestMetalExecution(t)
		if err = closed.Finish(); err != nil {
			t.Fatalf("Finish closed returned error: %v", err)
		}
		if err = a.residency.BindExecution(closed); err != nil {
			t.Fatalf("BindExecution(closed) returned error: %v", err)
		}
		defer func() {
			_ = a.residency.UnbindExecution(closed)
		}()
		if _, err = compatibleExecution(a); err == nil {
			t.Fatal("compatibleExecution(closed) expected error")
		}
		if err = inheritExecution(a); err == nil {
			t.Fatal("inheritExecution(closed dest) expected error")
		}
		if err = inheritExecution(dest, a); err == nil {
			t.Fatal("inheritExecution(closed source) expected error")
		}
		if err = a.AddScalarInto(1, dest); err == nil {
			t.Fatal("AddScalarInto(closed source) expected error")
		}
		if _, err = a.AddScalar(1); err == nil {
			t.Fatal("AddScalar(closed) expected error")
		}
		if _, err = a.MultiplyScalar(2); err == nil {
			t.Fatal("MultiplyScalar(closed) expected error")
		}
		if err = a.MultiplyScalarInto(2, dest); err == nil {
			t.Fatal("MultiplyScalarInto(closed) expected error")
		}
		if _, err = a.DivideScalar(2); err == nil {
			t.Fatal("DivideScalar(closed) expected error")
		}
		if err = a.DivideScalarInto(2, dest); err == nil {
			t.Fatal("DivideScalarInto(closed) expected error")
		}
		if _, err = a.Transpose(); err == nil {
			t.Fatal("Transpose(closed) expected error")
		}
		if _, err = a.SelectRows([]int{0}); err == nil {
			t.Fatal("SelectRows(closed) expected error")
		}
		if _, err = a.Apply(func(v float32) float32 { return v }); err == nil {
			t.Fatal("Apply(closed) expected error")
		}
	})

	t.Run("failed execution and residency abort recovery", func(t *testing.T) {
		var (
			exec       *device.Execution
			m          *Matrix
			other      *Matrix
			dest       *Matrix
			corruptBuf *device.Buffer
			err        error
		)

		m = mustFromSlice(t, 2, 2, []float32{1, 2, 3, 4})
		other = mustFromSlice(t, 2, 2, []float32{5, 6, 7, 8})
		dest = mustFromSlice(t, 2, 2, []float32{0, 0, 0, 0})

		// Host mutation on a matrix read by a pending scope triggers executionBarrier(BoundaryHostMutation).
		exec = newActivatedMetalExecution(t)
		if err = exec.Bind(m); err != nil {
			t.Fatalf("Bind m returned error: %v", err)
		}
		if err = m.AddInto(other, dest); err != nil {
			t.Fatalf("AddInto returned error: %v", err)
		}
		// m was marked read; Set calls markHostWrite -> barrier.
		if err = m.Set(0, 0, 9); err != nil {
			t.Fatalf("Set on read-pending matrix returned error: %v", err)
		}
		// dest has a pending write in a subsequent operation.
		if err = m.AddInto(other, dest); err != nil {
			t.Fatalf("AddInto returned error: %v", err)
		}
		// Ensure host current on pending dest triggers BoundaryHostObservation barrier.
		if _, err = dest.Values(); err != nil {
			t.Fatalf("Values on pending dest returned error: %v", err)
		}
		// Abort pending write discards write and restores committed device value.
		if err = m.AddInto(other, dest); err != nil {
			t.Fatalf("AddInto returned error: %v", err)
		}
		if err = exec.Abort(errors.New("abort test")); err != nil {
			t.Fatalf("Abort returned error: %v", err)
		}
		requireMetalMatrixValues(t, dest, mustFromSlice(t, 2, 2, []float32{14, 8, 10, 12}), 1e-5)

		// Put an execution into an error state to exercise ensureHostCurrent / markHostWrite / WithRowView error paths.
		exec = newTestMetalExecution(t)
		if err = exec.Bind(m); err != nil {
			t.Fatalf("Bind m returned error: %v", err)
		}
		if corruptBuf, _, _, err = m.ensureDeviceBuffer(exec.Runtime()); err != nil {
			t.Fatalf("ensureDeviceBuffer returned error: %v", err)
		}
		_ = corruptBuf
		// Trigger execution failure by calling EncodeDependentFill without a pending publication, wait:
		// EncodeDependentFill fails before recording e.err; EncodeFill with nil buffer records e.err via failBatchLocked!
		if err = exec.EncodeFill(nil, 0, 0, deviceWritePublication(dest, nil)); err == nil {
			t.Fatal("EncodeFill(nil) expected error")
		}
		if err = m.ensureHostCurrent(); err == nil {
			t.Fatal("ensureHostCurrent on failed execution expected error")
		}
		if err = m.markHostWrite(); err == nil {
			t.Fatal("markHostWrite on failed execution expected error")
		}
		if err = m.WithRowView(0, 1, func(*Matrix) error { return nil }); err == nil {
			t.Fatal("WithRowView on failed execution expected error")
		}
		if err = m.CopyFrom(m); err == nil {
			t.Fatal("CopyFrom(self) on failed execution expected error")
		}
		// detachDevice on failed execution fails.
		if err = m.detachDevice(); err == nil {
			t.Fatal("detachDevice on failed execution expected error")
		}
		_ = exec.Abort(errors.New("cleanup"))

		// detachDevice on healthy device-current matrix succeeds and clears residency.
		if err = m.detachDevice(); err != nil {
			t.Fatalf("detachDevice returned error: %v", err)
		}
		if m.residency != nil {
			t.Fatal("m.residency != nil after detachDevice")
		}

		// WithRowView cleanup error when view residency is bound to a failed execution.
		var failedExec *device.Execution
		failedExec = newTestMetalExecution(t)
		if err = failedExec.EncodeFill(nil, 0, 0, deviceWritePublication(dest, nil)); err == nil {
			t.Fatal("EncodeFill(nil) expected error")
		}
		err = other.WithRowView(0, 1, func(view *Matrix) error {
			return failedExec.Bind(view)
		})
		if err == nil {
			t.Fatal("WithRowView with failed view residency expected cleanup error")
		}
		_ = failedExec.Abort(errors.New("cleanup"))
	})
}

func Test_MetalDeviceErrorAndEdgePaths(t *testing.T) {
	requireMetalAvailable(t)

	t.Run("execution bind unbind barrier and residency released errors", func(t *testing.T) {
		var (
			exec1     *device.Execution
			exec2     *device.Execution
			closed    *device.Execution
			boundExec *device.Execution
			m         *Matrix
			other     *Matrix
			buf       *device.Buffer
			err       error
		)

		m = mustFromSlice(t, 2, 2, []float32{1, 2, 3, 4})
		other = mustFromSlice(t, 2, 2, []float32{5, 6, 7, 8})
		exec1 = newTestMetalExecution(t)
		exec2 = newTestMetalExecution(t)
		if err = exec1.Bind(m); err != nil {
			t.Fatalf("Bind m returned error: %v", err)
		}
		if boundExec, err = device.BoundExecution(m); err != nil || boundExec != exec1 {
			t.Fatalf("BoundExecution(m) = (%v, %v), want (%v, nil)", boundExec, err, exec1)
		}
		if _, err = bindMatrixExecution(m, exec2); err == nil {
			t.Fatal("bindMatrixExecution(conflicting exec) expected error")
		}
		if err = unbindMatrixExecution(m, exec2); err == nil {
			t.Fatal("unbindMatrixExecution(owner mismatch) expected error")
		}
		if err = exec1.Finish(); err != nil {
			t.Fatalf("Finish exec1 returned error: %v", err)
		}
		_ = exec2.Finish()

		closed = newTestMetalExecution(t)
		if err = closed.Finish(); err != nil {
			t.Fatalf("Finish closed returned error: %v", err)
		}
		if err = m.residency.BindExecution(closed); err != nil {
			t.Fatalf("BindExecution(closed) returned error: %v", err)
		}
		if err = m.executionBarrier(device.BoundaryHostObservation); err == nil {
			t.Fatal("executionBarrier(closed) expected error")
		}
		_ = m.residency.UnbindExecution(closed)

		// Wrong buffer on publishDeviceWrite / failDeviceWrite.
		exec1 = newTestMetalExecution(t)
		if buf, err = exec1.Runtime().NewBuffer(4); err != nil {
			t.Fatalf("NewBuffer returned error: %v", err)
		}
		defer buf.Release()
		if err = m.publishDeviceWrite(buf); err == nil {
			t.Fatal("publishDeviceWrite(non-pending) expected error")
		}
		if err = m.failDeviceWrite(buf, errors.New("cause")); err == nil {
			t.Fatal("failDeviceWrite(non-pending) expected error")
		}
		_ = exec1.Finish()

		// Pooled residency triggers errors on ensureHostCurrent, markHostWrite, ensureDeviceBuffer, beginDeviceWrite, detachDevice, copyMatrixHost.
		if err = m.residency.MarkPooled(); err != nil {
			t.Fatalf("residency.MarkPooled returned error: %v", err)
		}
		if err = m.ensureHostCurrent(); err == nil {
			t.Fatal("ensureHostCurrent(pooled) expected error")
		}
		if err = m.markHostWrite(); err == nil {
			t.Fatal("markHostWrite(pooled) expected error")
		}
		if _, _, _, err = m.ensureDeviceBuffer(exec1.Runtime()); err == nil {
			t.Fatal("ensureDeviceBuffer(pooled) expected error")
		}
		if _, _, err = m.beginDeviceWrite(exec1.Runtime()); err == nil {
			t.Fatal("beginDeviceWrite(pooled) expected error")
		}
		if err = m.detachDevice(); err == nil {
			t.Fatal("detachDevice(pooled) expected error")
		}
		if err = copyMatrixHost(m, other); err == nil {
			t.Fatal("copyMatrixHost(pooled source) expected error")
		}
		if err = copyMatrixHost(other, m); err == nil {
			t.Fatal("copyMatrixHost(pooled dest) expected error")
		}
		if err = m.residency.ReusePooled(); err != nil {
			t.Fatalf("residency.ReusePooled returned error: %v", err)
		}
		if err = copyMatrixHost(other, mustFromSlice(t, 2, 2, []float32{0, 0, 0, 0})); err != nil {
			t.Fatalf("copyMatrixHost(valid) returned error: %v", err)
		}
	})

	t.Run("forward backward copy and training device error branches", func(t *testing.T) {
		var (
			exec1     *device.Execution
			exec2     *device.Execution
			a         *Matrix
			b         *Matrix
			c         *Matrix
			rowVec    *Matrix
			colDest   *Matrix
			wrongGrad *Matrix
			emptyMat  Matrix
			err       error
		)

		a = mustFromSlice(t, 2, 2, []float32{1, 2, 3, 4})
		b = mustFromSlice(t, 2, 2, []float32{1, 0, 0, 1})
		c = mustFromSlice(t, 2, 2, []float32{0, 0, 0, 0})
		rowVec = mustFromSlice(t, 1, 2, []float32{1, 1})
		colDest = mustFromSlice(t, 1, 2, []float32{0, 0})
		wrongGrad = mustFromSlice(t, 1, 4, []float32{0, 0, 0, 0})

		exec1 = newActivatedMetalExecution(t)
		exec2 = newActivatedMetalExecution(t)
		if err = exec1.Bind(a); err != nil {
			t.Fatalf("Bind a returned error: %v", err)
		}
		if err = exec2.Bind(b); err != nil {
			t.Fatalf("Bind b returned error: %v", err)
		}
		if err = exec2.Bind(rowVec); err != nil {
			t.Fatalf("Bind rowVec returned error: %v", err)
		}
		if err = exec2.Bind(colDest); err != nil {
			t.Fatalf("Bind colDest returned error: %v", err)
		}

		if err = copyMatrix(a, b); err == nil {
			t.Fatal("copyMatrix(incompatible) expected error")
		}
		if _, err = addRowVectorInPlaceDevice(a, rowVec); err == nil {
			t.Fatal("addRowVectorInPlaceDevice(incompatible) expected error")
		}
		if _, err = reluForwardDevice(a, b); err == nil {
			t.Fatal("reluForwardDevice(incompatible) expected error")
		}
		if _, err = softmaxRowsIntoDevice(a, b); err == nil {
			t.Fatal("softmaxRowsIntoDevice(incompatible) expected error")
		}
		if _, err = addIntoDevice(a, b, c); err == nil {
			t.Fatal("addIntoDevice(incompatible) expected error")
		}
		if _, err = reluBackwardDevice(a, b, c); err == nil {
			t.Fatal("reluBackwardDevice(incompatible) expected error")
		}
		if _, err = softmaxRowsBackwardIntoDevice(a, b, c); err == nil {
			t.Fatal("softmaxRowsBackwardIntoDevice(incompatible) expected error")
		}
		if _, err = columnSumsIntoDevice(a, colDest); err == nil {
			t.Fatal("columnSumsIntoDevice(incompatible) expected error")
		}
		if _, err = accumulateColumnSumsIntoDevice(a, colDest); err == nil {
			t.Fatal("accumulateColumnSumsIntoDevice(incompatible) expected error")
		}

		// Validated targets followed by wrong gradient shape in categoricalCrossEntropyGradientDevice.
		var preds, targets *Matrix
		preds = mustFromSlice(t, 2, 2, []float32{0.8, 0.2, 0.3, 0.7})
		targets = mustFromSlice(t, 2, 2, []float32{1, 0, 0, 1})
		if err = exec1.Bind(preds); err != nil {
			t.Fatalf("Bind preds returned error: %v", err)
		}
		if _, _, err = device.CategoricalCrossEntropyValue(preds, targets, 1e-7); err != nil {
			t.Fatalf("CategoricalCrossEntropyValue returned error: %v", err)
		}
		if _, err = device.CategoricalCrossEntropyGradient(preds, targets, wrongGrad, 1e-7); err == nil {
			t.Fatal("CategoricalCrossEntropyGradient(wrong shape) expected error")
		}

		// Trigger Discard callbacks on copyMatrixDevice / reluForwardDevice / softmaxRowsIntoDevice.
		if err = exec1.Bind(c); err != nil {
			t.Fatalf("Bind c returned error: %v", err)
		}
		if err = c.CopyFrom(a); err != nil {
			t.Fatalf("CopyFrom(activated) returned error: %v", err)
		}
		if _, err = reluForwardDevice(a, c); err != nil {
			t.Fatalf("reluForwardDevice returned error: %v", err)
		}
		if _, err = softmaxRowsIntoDevice(a, c); err != nil {
			t.Fatalf("softmaxRowsIntoDevice returned error: %v", err)
		}
		if err = exec1.Abort(errors.New("abort discard test")); err != nil {
			t.Fatalf("Abort exec1 returned error: %v", err)
		}
		_ = exec2.Finish()

		// Owned copyMatrixDevice failure path.
		var noRes *Matrix
		noRes = mustFromSlice(t, 2, 2, []float32{1, 2, 3, 4})
		var closedDest *Matrix
		closedDest = mustFromSlice(t, 2, 2, []float32{0, 0, 0, 0})
		var closedExec *device.Execution
		closedExec = newTestMetalExecution(t)
		if err = closedExec.Finish(); err != nil {
			t.Fatalf("Finish closedExec returned error: %v", err)
		}
		if err = closedDest.ensureResidency(closedExec.Runtime()); err != nil {
			t.Fatalf("ensureResidency returned error: %v", err)
		}
		if err = closedDest.residency.BindExecution(closedExec); err != nil {
			t.Fatalf("BindExecution returned error: %v", err)
		}
		if err = noRes.ensureResidency(closedExec.Runtime()); err != nil {
			t.Fatalf("ensureResidency returned error: %v", err)
		}
		if err = copyMatrixDevice(noRes, closedDest, nil, true); err == nil {
			t.Fatal("copyMatrixDevice(closed dest, owned=true) expected error")
		}
		_ = closedDest.residency.UnbindExecution(closedExec)

		// SGD invalid shape / nil / non-pending reset edges.
		emptyMat = Matrix{rows: 1, cols: 1}
		if handled, err := sgdDevice([]device.ParameterUpdate{{Values: &emptyMat, Gradient: &emptyMat}}, 0.1); err == nil || handled {
			t.Fatalf("sgdDevice(empty) = (%v, %v), want (false, error)", handled, err)
		}
		exec1 = newActivatedMetalExecution(t)
		var unboundGrad *Matrix
		unboundGrad = mustFromSlice(t, 2, 2, []float32{1, 1, 1, 1})
		if err = exec1.Bind(a); err != nil {
			t.Fatalf("Bind a returned error: %v", err)
		}
		if handled, err := sgdDevice([]device.ParameterUpdate{{Values: a, Gradient: unboundGrad}}, 0.1); err != nil || handled {
			t.Fatalf("sgdDevice(nil grad residency) = (%v, %v), want (false, nil)", handled, err)
		}
		if err = encodeSGDReset(exec1, nil); err == nil {
			t.Fatal("encodeSGDReset(nil) expected error")
		}
		if err = encodeSGDReset(exec1, a); err == nil {
			t.Fatal("encodeSGDReset(non-pending) expected error")
		}
		_ = exec1.Finish()

		// resetDevice error when residency is pooled while device-current.
		var pooledMat *Matrix
		pooledMat = mustFromSlice(t, 2, 2, []float32{1, 2, 3, 4})
		exec1 = newActivatedMetalExecution(t)
		if err = exec1.Bind(pooledMat); err != nil {
			t.Fatalf("Bind pooledMat returned error: %v", err)
		}
		if err = pooledMat.AddInto(pooledMat, pooledMat); err != nil {
			t.Fatalf("AddInto returned error: %v", err)
		}
		if err = exec1.Finish(); err != nil {
			t.Fatalf("Finish returned error: %v", err)
		}
		if err = pooledMat.residency.MarkPooled(); err != nil {
			t.Fatalf("MarkPooled returned error: %v", err)
		}
		if _, err = resetDevice(pooledMat); err == nil {
			t.Fatal("resetDevice(pooled) expected error")
		}
		if err = pooledMat.residency.ReusePooled(); err != nil {
			t.Fatalf("ReusePooled returned error: %v", err)
		}
	})

	t.Run("prepare buffer errors via pooled residency", func(t *testing.T) {
		var (
			exec    *device.Execution
			a       *Matrix
			b       *Matrix
			c       *Matrix
			rowVec  *Matrix
			colDest *Matrix
			preds   *Matrix
			targets *Matrix
			err     error
		)

		a = mustFromSlice(t, 2, 2, []float32{1, 2, 3, 4})
		b = mustFromSlice(t, 2, 2, []float32{1, 0, 0, 1})
		c = mustFromSlice(t, 2, 2, []float32{0, 0, 0, 0})
		rowVec = mustFromSlice(t, 1, 2, []float32{1, 1})
		colDest = mustFromSlice(t, 1, 2, []float32{0, 0})
		preds = mustFromSlice(t, 2, 2, []float32{0.8, 0.2, 0.3, 0.7})
		targets = mustFromSlice(t, 2, 2, []float32{1, 0, 0, 1})

		exec = newActivatedMetalExecution(t)
		for _, m := range []*Matrix{a, b, c, rowVec, colDest, preds, targets} {
			if err = exec.Bind(m); err != nil {
				t.Fatalf("Bind returned error: %v", err)
			}
		}
		if _, _, err = device.CategoricalCrossEntropyValue(preds, targets, 1e-7); err != nil {
			t.Fatalf("CategoricalCrossEntropyValue returned error: %v", err)
		}
		// Give c a pending buffer for addRowVectorInPlaceDevice.
		if err = a.AddInto(b, c); err != nil {
			t.Fatalf("AddInto returned error: %v", err)
		}

		requireErr := func(name string, callErr error) {
			t.Helper()
			if callErr == nil {
				t.Fatalf("%s returned nil error, want error", name)
			}
		}

		// Pool first operand (a / preds).
		if err = a.residency.MarkPooled(); err != nil {
			t.Fatalf("MarkPooled(a) returned error: %v", err)
		}
		if err = preds.residency.MarkPooled(); err != nil {
			t.Fatalf("MarkPooled(preds) returned error: %v", err)
		}
		_, err = addIntoDevice(a, b, c)
		requireErr("addIntoDevice(pooled left)", err)
		_, err = reluForwardDevice(a, c)
		requireErr("reluForwardDevice(pooled input)", err)
		_, err = softmaxRowsIntoDevice(a, c)
		requireErr("softmaxRowsIntoDevice(pooled input)", err)
		_, err = reluBackwardDevice(a, b, c)
		requireErr("reluBackwardDevice(pooled input)", err)
		_, err = softmaxRowsBackwardIntoDevice(a, b, c)
		requireErr("softmaxRowsBackwardIntoDevice(pooled input)", err)
		_, err = columnSumsIntoDevice(a, colDest)
		requireErr("columnSumsIntoDevice(pooled input)", err)
		_, err = accumulateColumnSumsIntoDevice(a, colDest)
		requireErr("accumulateColumnSumsIntoDevice(pooled input)", err)
		requireErr("copyMatrixDevice(pooled source)", copyMatrixDevice(a, c, exec, false))
		requireErr("encodeSGDValue(pooled values)", encodeSGDValue(exec, a, b, 0.1))
		_, err = categoricalCrossEntropyValueMetal(exec, preds, targets, 1e-7)
		requireErr("categoricalCrossEntropyValueMetal(pooled preds)", err)
		_, err = categoricalCrossEntropyGradientDevice(preds, targets, c, 1e-7)
		requireErr("categoricalCrossEntropyGradientDevice(pooled preds)", err)
		_ = a.residency.ReusePooled()
		_ = preds.residency.ReusePooled()

		// Pool second operand (b / targets / rowVec / colDest).
		if err = b.residency.MarkPooled(); err != nil {
			t.Fatalf("MarkPooled(b) returned error: %v", err)
		}
		if err = targets.residency.MarkPooled(); err != nil {
			t.Fatalf("MarkPooled(targets) returned error: %v", err)
		}
		if err = rowVec.residency.MarkPooled(); err != nil {
			t.Fatalf("MarkPooled(rowVec) returned error: %v", err)
		}
		if err = colDest.residency.MarkPooled(); err != nil {
			t.Fatalf("MarkPooled(colDest) returned error: %v", err)
		}
		_, err = addRowVectorInPlaceDevice(c, rowVec)
		requireErr("addRowVectorInPlaceDevice(pooled rowVec)", err)
		_, err = addIntoDevice(a, b, c)
		requireErr("addIntoDevice(pooled right)", err)
		_, err = reluBackwardDevice(a, b, c)
		requireErr("reluBackwardDevice(pooled outGrad)", err)
		_, err = softmaxRowsBackwardIntoDevice(a, b, c)
		requireErr("softmaxRowsBackwardIntoDevice(pooled outGrad)", err)
		_, err = accumulateColumnSumsIntoDevice(a, colDest)
		requireErr("accumulateColumnSumsIntoDevice(pooled currentResult)", err)
		_, err = columnSumsIntoDevice(a, colDest)
		requireErr("columnSumsIntoDevice(pooled dest)", err)
		requireErr("encodeSGDValue(pooled grad)", encodeSGDValue(exec, a, b, 0.1))
		_, err = categoricalCrossEntropyValueMetal(exec, preds, targets, 1e-7)
		requireErr("categoricalCrossEntropyValueMetal(pooled targets)", err)
		_, err = categoricalCrossEntropyGradientDevice(preds, targets, c, 1e-7)
		requireErr("categoricalCrossEntropyGradientDevice(pooled targets)", err)
		_ = b.residency.ReusePooled()
		_ = targets.residency.ReusePooled()
		_ = rowVec.residency.ReusePooled()
		_ = colDest.residency.ReusePooled()

		// Pool destination operand (c), ensuring c is not pending first via barrier.
		if err = exec.Barrier(device.BoundaryHostObservation); err != nil {
			t.Fatalf("Barrier returned error: %v", err)
		}
		if err = c.residency.MarkPooled(); err != nil {
			t.Fatalf("MarkPooled(c) returned error: %v", err)
		}
		_, err = addIntoDevice(a, b, c)
		requireErr("addIntoDevice(pooled dest)", err)
		_, err = reluForwardDevice(a, c)
		requireErr("reluForwardDevice(pooled dest)", err)
		_, err = softmaxRowsIntoDevice(a, c)
		requireErr("softmaxRowsIntoDevice(pooled dest)", err)
		_, err = reluBackwardDevice(a, b, c)
		requireErr("reluBackwardDevice(pooled dest)", err)
		_, err = softmaxRowsBackwardIntoDevice(a, b, c)
		requireErr("softmaxRowsBackwardIntoDevice(pooled dest)", err)
		requireErr("copyMatrixDevice(pooled dest)", copyMatrixDevice(a, c, exec, false))
		_, err = categoricalCrossEntropyGradientDevice(preds, targets, c, 1e-7)
		requireErr("categoricalCrossEntropyGradientDevice(pooled dest)", err)
		_ = c.residency.ReusePooled()
		_ = exec.Abort(errors.New("cleanup"))
	})
}

func newTestMetalExecution(tb testing.TB) (exec *device.Execution) {
	tb.Helper()

	var (
		available bool
		err       error
	)

	if exec, available, err = device.NewSharedExecution(); err != nil {
		tb.Fatalf("NewSharedExecution returned error: %v", err)
	}
	if !available {
		tb.Fatal("Metal reported unavailable after requireMetalAvailable")
	}
	return exec
}

func newActivatedMetalExecution(tb testing.TB) (exec *device.Execution) {
	tb.Helper()

	var (
		seed *Matrix
		buf  *device.Buffer
		err  error
	)

	exec = newTestMetalExecution(tb)
	seed = mustFromSlice(tb, 1, 1, []float32{0})
	if err = exec.Bind(seed); err != nil {
		tb.Fatalf("Bind seed returned error: %v", err)
	}
	if buf, _, err = seed.beginExecutionDeviceWrite(exec); err != nil {
		tb.Fatalf("beginExecutionDeviceWrite seed returned error: %v", err)
	}
	if err = exec.EncodeFill(buf, 0, 4, deviceWritePublication(seed, buf)); err != nil {
		tb.Fatalf("EncodeFill seed returned error: %v", err)
	}
	return exec
}

func mustFromSlice(tb testing.TB, rows, cols int, values []float32) (m *Matrix) {
	tb.Helper()

	var err error
	if m, err = FromSlice(rows, cols, values); err != nil {
		tb.Fatalf("FromSlice returned error: %v", err)
	}
	return m
}
