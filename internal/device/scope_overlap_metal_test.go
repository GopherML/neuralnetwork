//go:build darwin && cgo && metal && !purego

package device

import (
	"math"
	"testing"
)

func Test_MetalScopeIndependentTowers(t *testing.T) {
	const (
		rows       = 32
		cols       = 32
		iterations = 16
	)

	var (
		runtime  *Runtime
		baseline ResourceSnapshot
		after    ResourceSnapshot
		aIn      *Buffer
		aW1      *Buffer
		aB1      *Buffer
		aMid     *Buffer
		aAct     *Buffer
		aW2      *Buffer
		aOut     *Buffer
		bIn      *Buffer
		bW1      *Buffer
		bB1      *Buffer
		bMid     *Buffer
		bAct     *Buffer
		bW2      *Buffer
		bOut     *Buffer
		merged   *Buffer
		scope    *Scope
		aInHost  []float32
		aW1Host  []float32
		aB1Host  []float32
		aW2Host  []float32
		bInHost  []float32
		bW1Host  []float32
		bB1Host  []float32
		bW2Host  []float32
		want     []float32
		got      []float32
		iter     int
		i        int
		err      error
	)

	runtime = requireMetalRuntime(t)
	baseline = runtime.ResourceSnapshot()

	aInHost = make([]float32, rows*cols)
	aW1Host = make([]float32, cols*cols)
	aB1Host = make([]float32, cols)
	aW2Host = make([]float32, cols*cols)
	bInHost = make([]float32, rows*cols)
	bW1Host = make([]float32, cols*cols)
	bB1Host = make([]float32, cols)
	bW2Host = make([]float32, cols*cols)

	for i = 0; i < rows*cols; i++ {
		aInHost[i] = float32((i%11)-5) * 0.25
		bInHost[i] = float32((i%13)-6) * 0.25
	}
	for i = 0; i < cols*cols; i++ {
		aW1Host[i] = float32(((i*3)%9)-4) * 0.125
		aW2Host[i] = float32(((i*5)%7)-3) * 0.125
		bW1Host[i] = float32(((i*7)%9)-4) * 0.125
		bW2Host[i] = float32(((i*11)%7)-3) * 0.125
	}
	for i = 0; i < cols; i++ {
		aB1Host[i] = float32((i%5)-2) * 0.5
		bB1Host[i] = float32((i%7)-3) * 0.5
	}

	wantA := refMatMul(refReLU(refAddRow(refMatMul(aInHost, aW1Host, rows, cols, cols), aB1Host, rows, cols)), aW2Host, rows, cols, cols)
	wantB := refMatMul(refReLU(refAddRow(refMatMul(bInHost, bW1Host, rows, cols, cols), bB1Host, rows, cols)), bW2Host, rows, cols, cols)
	want = make([]float32, rows*cols)
	for i = 0; i < rows*cols; i++ {
		want[i] = wantA[i] + wantB[i]
	}

	allocAndUpload := func(data []float32) *Buffer {
		var (
			buf *Buffer
			e   error
		)
		if buf, e = runtime.NewBuffer(uint64(len(data))); e != nil {
			t.Fatalf("NewBuffer(%d) returned error: %v", len(data), e)
		}
		if e = buf.Upload(data); e != nil {
			buf.Release()
			t.Fatalf("Upload returned error: %v", e)
		}
		return buf
	}
	allocEmpty := func(n int) *Buffer {
		var (
			buf *Buffer
			e   error
		)
		if buf, e = runtime.NewBuffer(uint64(n)); e != nil {
			t.Fatalf("NewBuffer(%d) returned error: %v", n, e)
		}
		return buf
	}

	aIn = allocAndUpload(aInHost)
	defer aIn.Release()
	aW1 = allocAndUpload(aW1Host)
	defer aW1.Release()
	aB1 = allocAndUpload(aB1Host)
	defer aB1.Release()
	aW2 = allocAndUpload(aW2Host)
	defer aW2.Release()
	aMid = allocEmpty(rows * cols)
	defer aMid.Release()
	aAct = allocEmpty(rows * cols)
	defer aAct.Release()
	aOut = allocEmpty(rows * cols)
	defer aOut.Release()

	bIn = allocAndUpload(bInHost)
	defer bIn.Release()
	bW1 = allocAndUpload(bW1Host)
	defer bW1.Release()
	bB1 = allocAndUpload(bB1Host)
	defer bB1.Release()
	bW2 = allocAndUpload(bW2Host)
	defer bW2.Release()
	bMid = allocEmpty(rows * cols)
	defer bMid.Release()
	bAct = allocEmpty(rows * cols)
	defer bAct.Release()
	bOut = allocEmpty(rows * cols)
	defer bOut.Release()

	merged = allocEmpty(rows * cols)
	defer merged.Release()

	got = make([]float32, rows*cols)

	for iter = 0; iter < iterations; iter++ {
		if scope, err = runtime.NewScope(); err != nil {
			t.Fatalf("iter %d NewScope returned error: %v", iter, err)
		}
		// Interleave independent Tower A and Tower B dispatches inside one scope.
		if err = scope.EncodeMatMul(aIn, aW1, aMid, rows, cols, cols, cols, rows, cols, OperationMatMul); err != nil {
			scope.Release()
			t.Fatalf("iter %d Tower A matmul1: %v", iter, err)
		}
		if err = scope.EncodeMatMul(bIn, bW1, bMid, rows, cols, cols, cols, rows, cols, OperationMatMul); err != nil {
			scope.Release()
			t.Fatalf("iter %d Tower B matmul1: %v", iter, err)
		}
		if err = scope.EncodeAddRowVector(aMid, aB1, rows, cols); err != nil {
			scope.Release()
			t.Fatalf("iter %d Tower A addRow: %v", iter, err)
		}
		if err = scope.EncodeAddRowVector(bMid, bB1, rows, cols); err != nil {
			scope.Release()
			t.Fatalf("iter %d Tower B addRow: %v", iter, err)
		}
		if err = scope.EncodeReLU(aMid, aAct); err != nil {
			scope.Release()
			t.Fatalf("iter %d Tower A relu: %v", iter, err)
		}
		if err = scope.EncodeReLU(bMid, bAct); err != nil {
			scope.Release()
			t.Fatalf("iter %d Tower B relu: %v", iter, err)
		}
		if err = scope.EncodeMatMul(aAct, aW2, aOut, rows, cols, cols, cols, rows, cols, OperationMatMul); err != nil {
			scope.Release()
			t.Fatalf("iter %d Tower A matmul2: %v", iter, err)
		}
		if err = scope.EncodeMatMul(bAct, bW2, bOut, rows, cols, cols, cols, rows, cols, OperationMatMul); err != nil {
			scope.Release()
			t.Fatalf("iter %d Tower B matmul2: %v", iter, err)
		}
		if err = scope.EncodeElementwise(aOut, bOut, merged, ElementwiseAdd); err != nil {
			scope.Release()
			t.Fatalf("iter %d merge add: %v", iter, err)
		}
		if err = scope.Commit(); err != nil {
			scope.Release()
			t.Fatalf("iter %d Commit: %v", iter, err)
		}
		if err = scope.Wait(); err != nil {
			scope.Release()
			t.Fatalf("iter %d Wait: %v", iter, err)
		}
		if err = scope.Release(); err != nil {
			t.Fatalf("iter %d Release: %v", iter, err)
		}

		if err = merged.Download(got); err != nil {
			t.Fatalf("iter %d Download merged: %v", iter, err)
		}
		for i = 0; i < rows*cols; i++ {
			diff := math.Abs(float64(got[i] - want[i]))
			if diff > 1e-4 {
				t.Fatalf("iter %d merged[%d] = %g, want %g (diff=%g)", iter, i, got[i], want[i], diff)
			}
		}
	}

	after = runtime.ResourceSnapshot()
	if after.LiveScopes != baseline.LiveScopes {
		t.Fatalf("live scopes changed from %d to %d", baseline.LiveScopes, after.LiveScopes)
	}
	if after.SubmittedCommands != baseline.SubmittedCommands+iterations ||
		after.CompletedCommands != baseline.CompletedCommands+iterations {
		t.Fatalf("want %d submitted/completed commands, before=%+v after=%+v", iterations, baseline, after)
	}
}

func Test_MetalScopeGatherRowsAndHazardChains(t *testing.T) {
	const (
		rows       = 16
		cols       = 32
		count      = rows * cols
		gatherBig  = 300
		iterations = 32
	)

	var (
		runtime       *Runtime
		baseline      ResourceSnapshot
		after         ResourceSnapshot
		bufA          *Buffer
		bufB          *Buffer
		bufC          *Buffer
		bias          *Buffer
		colSum        *Buffer
		redOut        *Buffer
		gatherSrc     *Buffer
		gatherSmall   *Buffer
		gatherLarge   *Buffer
		dqShift1      *Buffer
		dqScale1      *Buffer
		dqShift2      *Buffer
		dqScale2      *Buffer
		scope         *Scope
		initA         []float32
		initB         []float32
		biasHost      []float32
		gatherSrcHost []float32
		smallRows     []int64
		largeRows     []int64
		gotA          []float32
		gotColSum     []float32
		gotRed        []float32
		gotSmall      []float32
		gotLarge      []float32
		gotScale1     []float32
		gotScale2     []float32
		iter          int
		i             int
		err           error
	)

	runtime = requireMetalRuntime(t)
	baseline = runtime.ResourceSnapshot()

	initA = make([]float32, count)
	initB = make([]float32, count)
	biasHost = make([]float32, cols)
	gatherSrcHost = make([]float32, rows*cols)
	for i = 0; i < count; i++ {
		initA[i] = float32((i%17)-8) * 0.5
		initB[i] = float32((i%13)-6) * 0.25
		gatherSrcHost[i] = float32(i) * 0.125
	}
	for i = 0; i < cols; i++ {
		biasHost[i] = float32(i+1) * 0.25
	}
	smallRows = make([]int64, rows)
	for i = 0; i < rows; i++ {
		smallRows[i] = int64((i * 5) % rows)
	}
	largeRows = make([]int64, gatherBig)
	for i = 0; i < gatherBig; i++ {
		largeRows[i] = int64((i * 7) % rows)
	}

	mustAlloc := func(n int) *Buffer {
		var (
			buf *Buffer
			e   error
		)
		if buf, e = runtime.NewBuffer(uint64(n)); e != nil {
			t.Fatalf("NewBuffer(%d): %v", n, e)
		}
		return buf
	}

	bufA = mustAlloc(count)
	defer bufA.Release()
	bufB = mustAlloc(count)
	defer bufB.Release()
	bufC = mustAlloc(count)
	defer bufC.Release()
	bias = mustAlloc(cols)
	defer bias.Release()
	colSum = mustAlloc(cols)
	defer colSum.Release()
	redOut = mustAlloc(rows)
	defer redOut.Release()
	gatherSrc = mustAlloc(count)
	defer gatherSrc.Release()
	gatherSmall = mustAlloc(rows * cols)
	defer gatherSmall.Release()
	gatherLarge = mustAlloc(gatherBig * cols)
	defer gatherLarge.Release()
	dqShift1 = mustAlloc(count)
	defer dqShift1.Release()
	dqScale1 = mustAlloc(1)
	defer dqScale1.Release()
	dqShift2 = mustAlloc(count)
	defer dqShift2.Release()
	dqScale2 = mustAlloc(1)
	defer dqScale2.Release()

	if err = bias.Upload(biasHost); err != nil {
		t.Fatalf("Upload bias: %v", err)
	}
	if err = gatherSrc.Upload(gatherSrcHost); err != nil {
		t.Fatalf("Upload gatherSrc: %v", err)
	}

	// Compute expected values for the hazard chain:
	// 1. C = A + B                   (write C)
	// 2. B = 2.0 * C                 (RAW C, WAR B)
	// 3. B = B + bias (in-place)     (RAW+WAW B)
	// 4. A = A + 0.5 * B (in-place)  (RAW A, RAW B, WAW+WAR A)
	// 5. C = copy(A)                 (RAW A, WAW+WAR C)
	// 6. C = 3.0 * A                 (WAW C)
	// 7. A = C - B                   (RAW C, RAW B, WAW+WAR A)
	// 8. colSum = sum_rows(A)        (RAW A, write colSum)
	// 9. colSum += sum_rows(B)       (RAW B, in-place accumulate colSum)
	// 10. redOut = reduce_sum(A, axis=1)
	// 11. gatherSmall (<=256 blit path) and gatherLarge (>256 compute path)
	// 12. two back-to-back DynamicQuantize ops reusing scope->scratchBuffer
	wantB := make([]float32, count)
	wantA := make([]float32, count)
	wantColSum := make([]float32, cols)
	wantRed := make([]float32, rows)
	for i = 0; i < count; i++ {
		c1 := initA[i] + initB[i]
		b1 := 2.0*c1 + biasHost[i%cols]
		a1 := initA[i] + 0.5*b1
		c2 := 3.0 * a1
		a2 := c2 - b1
		wantB[i] = b1
		wantA[i] = a2
	}
	for r := 0; r < rows; r++ {
		var rowTotal float32
		for c := 0; c < cols; c++ {
			idx := r*cols + c
			wantColSum[c] += wantA[idx] + wantB[idx]
			rowTotal += wantA[idx]
		}
		wantRed[r] = rowTotal
	}

	gotA = make([]float32, count)
	gotColSum = make([]float32, cols)
	gotRed = make([]float32, rows)
	gotSmall = make([]float32, rows*cols)
	gotLarge = make([]float32, gatherBig*cols)
	gotScale1 = make([]float32, 1)
	gotScale2 = make([]float32, 1)

	for iter = 0; iter < iterations; iter++ {
		if err = bufA.Upload(initA); err != nil {
			t.Fatalf("iter %d Upload bufA: %v", iter, err)
		}
		if err = bufB.Upload(initB); err != nil {
			t.Fatalf("iter %d Upload bufB: %v", iter, err)
		}
		if scope, err = runtime.NewScope(); err != nil {
			t.Fatalf("iter %d NewScope: %v", iter, err)
		}
		if err = scope.EncodeElementwise(bufA, bufB, bufC, ElementwiseAdd); err != nil {
			scope.Release()
			t.Fatalf("iter %d Add: %v", iter, err)
		}
		if err = scope.EncodeTensorScale(bufC, bufB, 2.0); err != nil {
			scope.Release()
			t.Fatalf("iter %d Scale1: %v", iter, err)
		}
		if err = scope.EncodeAddRowVector(bufB, bias, rows, cols); err != nil {
			scope.Release()
			t.Fatalf("iter %d AddRowVector: %v", iter, err)
		}
		if err = scope.EncodeAddScaled(bufA, bufB, bufA, 0.5); err != nil {
			scope.Release()
			t.Fatalf("iter %d AddScaled in-place: %v", iter, err)
		}
		if err = scope.EncodeCopy(bufA, bufC); err != nil {
			scope.Release()
			t.Fatalf("iter %d Copy: %v", iter, err)
		}
		if err = scope.EncodeTensorScale(bufA, bufC, 3.0); err != nil {
			scope.Release()
			t.Fatalf("iter %d Scale2 (WAW on bufC): %v", iter, err)
		}
		if err = scope.EncodeElementwise(bufC, bufB, bufA, ElementwiseSub); err != nil {
			scope.Release()
			t.Fatalf("iter %d Sub: %v", iter, err)
		}
		if err = scope.EncodeColumnSums(bufA, colSum, rows, cols, false); err != nil {
			scope.Release()
			t.Fatalf("iter %d ColumnSums write: %v", iter, err)
		}
		if err = scope.EncodeColumnSums(bufB, colSum, rows, cols, true); err != nil {
			scope.Release()
			t.Fatalf("iter %d ColumnSums accumulate: %v", iter, err)
		}
		if err = scope.EncodeTensorReduceSum(bufA, redOut, rows, cols, 1, false); err != nil {
			scope.Release()
			t.Fatalf("iter %d ReduceSum: %v", iter, err)
		}
		if err = scope.EncodeGatherRows(gatherSrc, gatherSmall, cols, 4, smallRows); err != nil {
			scope.Release()
			t.Fatalf("iter %d GatherRows small: %v", iter, err)
		}
		if err = scope.EncodeGatherRows(gatherSrc, gatherLarge, cols, 4, largeRows); err != nil {
			scope.Release()
			t.Fatalf("iter %d GatherRows large: %v", iter, err)
		}
		if err = scope.EncodeTensorDynamicQuantize(bufA, dqShift1, dqScale1, false); err != nil {
			scope.Release()
			t.Fatalf("iter %d DynamicQuantize1: %v", iter, err)
		}
		if err = scope.EncodeTensorDynamicQuantize(bufB, dqShift2, dqScale2, false); err != nil {
			scope.Release()
			t.Fatalf("iter %d DynamicQuantize2: %v", iter, err)
		}
		if err = scope.Commit(); err != nil {
			scope.Release()
			t.Fatalf("iter %d Commit: %v", iter, err)
		}
		if err = scope.Wait(); err != nil {
			scope.Release()
			t.Fatalf("iter %d Wait: %v", iter, err)
		}
		if err = scope.Release(); err != nil {
			t.Fatalf("iter %d Release: %v", iter, err)
		}

		if err = bufA.Download(gotA); err != nil {
			t.Fatalf("iter %d Download bufA: %v", iter, err)
		}
		if err = colSum.Download(gotColSum); err != nil {
			t.Fatalf("iter %d Download colSum: %v", iter, err)
		}
		if err = redOut.Download(gotRed); err != nil {
			t.Fatalf("iter %d Download redOut: %v", iter, err)
		}
		if err = gatherSmall.Download(gotSmall); err != nil {
			t.Fatalf("iter %d Download gatherSmall: %v", iter, err)
		}
		if err = gatherLarge.Download(gotLarge); err != nil {
			t.Fatalf("iter %d Download gatherLarge: %v", iter, err)
		}
		if err = dqScale1.Download(gotScale1); err != nil {
			t.Fatalf("iter %d Download dqScale1: %v", iter, err)
		}
		if err = dqScale2.Download(gotScale2); err != nil {
			t.Fatalf("iter %d Download dqScale2: %v", iter, err)
		}

		for i = 0; i < count; i++ {
			if math.Float32bits(gotA[i]) != math.Float32bits(wantA[i]) {
				t.Fatalf("iter %d bufA[%d] = %g, want %g", iter, i, gotA[i], wantA[i])
			}
		}
		for i = 0; i < cols; i++ {
			if math.Abs(float64(gotColSum[i]-wantColSum[i])) > 1e-4 {
				t.Fatalf("iter %d colSum[%d] = %g, want %g", iter, i, gotColSum[i], wantColSum[i])
			}
		}
		for i = 0; i < rows; i++ {
			if math.Abs(float64(gotRed[i]-wantRed[i])) > 1e-4 {
				t.Fatalf("iter %d redOut[%d] = %g, want %g", iter, i, gotRed[i], wantRed[i])
			}
		}
		for r := 0; r < rows; r++ {
			srcRow := int(smallRows[r])
			for c := 0; c < cols; c++ {
				if gotSmall[r*cols+c] != gatherSrcHost[srcRow*cols+c] {
					t.Fatalf("iter %d gatherSmall[%d,%d] = %g, want %g", iter, r, c, gotSmall[r*cols+c], gatherSrcHost[srcRow*cols+c])
				}
			}
		}
		for r := 0; r < gatherBig; r++ {
			srcRow := int(largeRows[r])
			for c := 0; c < cols; c++ {
				if gotLarge[r*cols+c] != gatherSrcHost[srcRow*cols+c] {
					t.Fatalf("iter %d gatherLarge[%d,%d] = %g, want %g", iter, r, c, gotLarge[r*cols+c], gatherSrcHost[srcRow*cols+c])
				}
			}
		}
		if !(gotScale1[0] > 0) || !(gotScale2[0] > 0) || gotScale1[0] == gotScale2[0] {
			t.Fatalf("iter %d unexpected dynamic quantize scales: scale1=%g scale2=%g", iter, gotScale1[0], gotScale2[0])
		}
	}

	after = runtime.ResourceSnapshot()
	if after.LiveScopes != baseline.LiveScopes {
		t.Fatalf("live scopes changed from %d to %d", baseline.LiveScopes, after.LiveScopes)
	}
	if after.SubmittedCommands != baseline.SubmittedCommands+iterations ||
		after.CompletedCommands != baseline.CompletedCommands+iterations {
		t.Fatalf("want %d submitted/completed commands, before=%+v after=%+v", iterations, baseline, after)
	}
}

func refMatMul(a, b []float32, m, k, n int) (out []float32) {
	out = make([]float32, m*n)
	for r := 0; r < m; r++ {
		for c := 0; c < n; c++ {
			var sum float32
			for p := 0; p < k; p++ {
				sum += a[r*k+p] * b[p*n+c]
			}
			out[r*n+c] = sum
		}
	}
	return out
}

func refAddRow(a, row []float32, m, n int) (out []float32) {
	out = make([]float32, len(a))
	for r := 0; r < m; r++ {
		for c := 0; c < n; c++ {
			out[r*n+c] = a[r*n+c] + row[c]
		}
	}
	return out
}

func refReLU(a []float32) (out []float32) {
	out = make([]float32, len(a))
	for i, v := range a {
		if v > 0 {
			out[i] = v
		}
	}
	return out
}
