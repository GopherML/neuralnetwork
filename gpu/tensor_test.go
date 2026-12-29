package gpu

import (
	"runtime"
	"slices"
	"testing"
)

func Test_TensorTransferOwnership(t *testing.T) {
	var (
		b      fakeBackend
		d      = newDevice(&b, 128)
		shape  = []int64{2, 2}
		tensor = requireTensor(t, d, shape...)
		values = []float32{-3, 0, 4, 1.5}
		result [4]float32
	)

	shape[0] = 1
	tensor.Shape()[1] = 3
	if !slices.Equal(tensor.Shape(), []int64{2, 2}) {
		t.Fatalf("shape was changed: %v", tensor.Shape())
	}
	requireError(t, tensor.DownloadInto(result[:]), ErrUninitialized)
	requireError(t, tensor.DownloadInto(result[:3]), ErrInvalid)
	requireError(t, tensor.Upload(values[:3]), ErrInvalid)
	requireError(t, tensor.Upload(values), nil)
	values[0] = 99
	requireError(t, tensor.DownloadInto(result[:]), nil)
	if result != [4]float32{-3, 0, 4, 1.5} {
		t.Fatalf("host upload alias: %v", result)
	}
	result[1] = 22
	requireError(t, tensor.DownloadInto(result[:]), nil)
	if result != [4]float32{-3, 0, 4, 1.5} {
		t.Fatalf("host download alias: %v", result)
	}

	var alias = *tensor
	requireError(t, alias.Close(), nil)
	requireError(t, tensor.Close(), nil)
	requireError(t, tensor.DownloadInto(result[:]), ErrClosed)
	requireError(t, alias.Upload(values), ErrClosed)
	if !slices.Equal(tensor.Shape(), []int64{2, 2}) {
		t.Fatalf("closed tensor lost shape: %v", tensor.Shape())
	}
	requireError(t, d.Close(), nil)
}

func Test_TensorCloseDuringHostTransfer(t *testing.T) {
	var (
		b      fakeBackend
		d      = newDevice(&b, 128)
		tensor = requireTensor(t, d, 1)
		target = requireTensor(t, d, 1)
		scope  = requireScope(t, d)
		buffer = tensor.state.storage.buffer.(*fakeAllocation)
		gate   = make(chan struct{})
		result = make(chan error, 1)
	)
	buffer.uploadStarted = make(chan struct{})
	buffer.uploadGate = gate
	var unblock = unblockAtCleanup(t, gate)
	go func() { result <- tensor.Upload([]float32{4}) }()
	waitSignal(t, buffer.uploadStarted)

	requireError(t, tensor.DownloadInto(make([]float32, 1)), ErrBusy)
	requireError(t, scope.Copy(tensor, target), ErrBusy)
	requireError(t, tensor.Close(), nil)
	requireError(t, tensor.Upload([]float32{1}), ErrClosed)
	if got := b.liveBuffers.Load(); got != 2 {
		t.Fatalf("live buffers during upload = %d, want 2", got)
	}

	unblock()
	requireError(t, <-result, nil)
	if got := b.liveBuffers.Load(); got != 1 {
		t.Fatalf("live buffers after upload = %d, want 1", got)
	}
	requireError(t, scope.Close(), nil)
	requireError(t, target.Close(), nil)
	requireError(t, d.Close(), nil)
}

func Test_TensorStandaloneViewLifetimeAndShape(t *testing.T) {
	var (
		b      fakeBackend
		d      = newDevice(&b, 4096)
		source = requireTensor(t, d, 2, 3, 4)
		shape  = []int64{4, 6}
	)
	requireError(t, source.Upload(make([]float32, 24)), nil)

	view, err := source.View(shape)
	requireError(t, err, nil)
	shape[0] = 99
	view.Shape()[1] = 88
	if !slices.Equal(view.Shape(), []int64{4, 6}) {
		t.Fatalf("standalone view shape mutated: %v", view.Shape())
	}
	if view.DType() != Float32 || view.Bytes() != 24*4 {
		t.Fatalf("unexpected standalone view metadata: dtype=%v bytes=%d", view.DType(), view.Bytes())
	}

	// Closing source keeps the buffer alive while view is open.
	requireError(t, source.Close(), nil)
	if got := b.liveBuffers.Load(); got != 1 {
		t.Fatalf("live buffers after source.Close() = %d, want 1", got)
	}

	// Rank > inlineTensorShapeRank (6) uses cloned slice fallback.
	highRankShape := []int64{1, 2, 1, 3, 1, 2, 2}
	highView, err := view.View(highRankShape)
	requireError(t, err, nil)
	highRankShape[1] = 7

	requireError(t, view.Close(), nil)
	requireError(t, view.Close(), nil)
	if got := b.liveBuffers.Load(); got != 1 {
		t.Fatalf("live buffers after view.Close() = %d, want 1", got)
	}
	// Standalone views preserve metadata after Close.
	if !slices.Equal(view.Shape(), []int64{4, 6}) || view.DType() != Float32 || view.Bytes() != 24*4 {
		t.Fatalf("closed standalone view lost metadata: shape=%v dtype=%v bytes=%d", view.Shape(), view.DType(), view.Bytes())
	}

	requireError(t, highView.Close(), nil)
	if got := b.liveBuffers.Load(); got != 0 {
		t.Fatalf("live buffers after highView.Close() = %d, want 0", got)
	}
	if !slices.Equal(highView.Shape(), []int64{1, 2, 1, 3, 1, 2, 2}) {
		t.Fatalf("closed high-rank standalone view lost shape: %v", highView.Shape())
	}
	requireError(t, d.Close(), nil)
}

func Test_ScopeViewLifecycleAndOverflow(t *testing.T) {
	var (
		b      fakeBackend
		d      = newDevice(&b, 4096)
		source = requireTensor(t, d, 2, 4, 8)
		dst    = requireTensor(t, d, 4, 16)
		scope  = requireScope(t, d)
	)
	values := make([]float32, 64)
	for i := range values {
		values[i] = float32(i)
	}
	requireError(t, source.Upload(values), nil)

	// Create a scope view and use it in a scope op.
	v, err := scope.View(source, []int64{4, 16})
	requireError(t, err, nil)
	if !slices.Equal(v.Shape(), []int64{4, 16}) || v.DType() != Float32 || v.Bytes() != 64*4 {
		t.Fatalf("unexpected scope view metadata: shape=%v dtype=%v bytes=%d", v.Shape(), v.DType(), v.Bytes())
	}
	requireError(t, scope.Copy(v, dst), nil)

	// Create > viewChunkSize (64) views to exercise overflow chunks.
	const totalViews = 200
	var views = make([]*Tensor, 0, totalViews)
	views = append(views, v)
	for i := 1; i < totalViews; i++ {
		sv, err := scope.View(source, []int64{8, 8})
		requireError(t, err, nil)
		views = append(views, sv)
	}
	// Early close on a subset of views is safe and idempotent.
	requireError(t, views[10].Close(), nil)
	requireError(t, views[10].Close(), nil)
	requireError(t, views[100].Close(), nil)
	requireError(t, views[100].Close(), nil)

	// Close source while scope views remain open; buffer stays alive.
	requireError(t, source.Close(), nil)
	if got := b.liveBuffers.Load(); got != 2 {
		t.Fatalf("live buffers with live scope views = %d, want 2", got)
	}

	requireError(t, scope.Submit(t.Context()), nil)
	requireError(t, scope.Wait(t.Context()), nil)
	requireError(t, scope.Close(), nil)

	// All still-open scope views were closed automatically, releasing source buffer.
	if got := b.liveBuffers.Load(); got != 1 {
		t.Fatalf("live buffers after scope.Close() = %d, want 1", got)
	}
	// Overflow chunks were returned to deviceState pool.
	d.state.mutex.Lock()
	pooled := len(d.state.viewChunksPool)
	d.state.mutex.Unlock()
	wantChunks := (totalViews - viewChunkSize + viewChunkSize - 1) / viewChunkSize
	if pooled != wantChunks {
		t.Fatalf("pooled view chunks = %d, want %d", pooled, wantChunks)
	}

	// Verify dst received data copied through scope view.
	got := make([]float32, 64)
	requireError(t, dst.DownloadInto(got), nil)
	if !slices.Equal(got, values) {
		t.Fatalf("scope copy through view mismatch")
	}

	// Reuse pooled chunks in a new scope and verify early close + discard cleanup.
	scope2 := requireScope(t, d)
	for range totalViews {
		_, err := scope2.View(dst, []int64{16, 4})
		requireError(t, err, nil)
	}
	requireError(t, scope2.Close(), nil)
	requireError(t, dst.Close(), nil)
	if got := b.liveBuffers.Load(); got != 0 {
		t.Fatalf("live buffers after dst.Close() = %d, want 0", got)
	}
	requireError(t, d.Close(), nil)
}

func Test_ScopeViewValidation(t *testing.T) {
	var (
		b1     fakeBackend
		b2     fakeBackend
		d1     = newDevice(&b1, 4096)
		d2     = newDevice(&b2, 4096)
		src    = requireTensor(t, d1, 2, 4)
		other  = requireTensor(t, d2, 2, 4)
		closed = requireTensor(t, d1, 2, 4)
		scope  = requireScope(t, d1)
	)
	requireError(t, closed.Close(), nil)

	quant, err := d1.NewTensorWithDType([]int64{1, 32}, Q8_0)
	requireError(t, err, nil)

	// Cross-device, closed, nil, quantized, mismatched count, invalid shape.
	if _, err := scope.View(other, []int64{8}); err == nil {
		t.Fatal("expected error for cross-device source")
	}
	if _, err := scope.View(closed, []int64{8}); err != ErrClosed {
		t.Fatalf("closed source error = %v, want %v", err, ErrClosed)
	}
	if _, err := scope.View(nil, []int64{8}); err != ErrClosed {
		t.Fatalf("nil source error = %v, want %v", err, ErrClosed)
	}
	if _, err := scope.View(quant, []int64{32}); err == nil {
		t.Fatal("expected error for quantized source")
	}
	if _, err := scope.View(src, []int64{3, 3}); err == nil {
		t.Fatal("expected error for mismatched element count")
	}
	if _, err := scope.View(src, []int64{0, 8}); err == nil {
		t.Fatal("expected error for invalid shape")
	}

	// Alias detection between scope view and source.
	v, err := scope.View(src, []int64{8})
	requireError(t, err, nil)
	if err := scope.Copy(src, v); err == nil {
		t.Fatal("expected alias error when copying source into its scope view")
	}

	requireError(t, scope.Close(), nil)
	// Closed scope rejects new views.
	if _, err := scope.View(src, []int64{8}); err != ErrClosed {
		t.Fatalf("closed scope error = %v, want %v", err, ErrClosed)
	}
	requireError(t, quant.Close(), nil)
	requireError(t, src.Close(), nil)
	requireError(t, other.Close(), nil)
	requireError(t, d1.Close(), nil)
	requireError(t, d2.Close(), nil)
}

func Test_ScopeViewZeroAllocs(t *testing.T) {
	var (
		b     fakeBackend
		d     = newDevice(&b, 4096)
		src   = requireTensor(t, d, 2, 4, 8)
		shape = []int64{4, 16}
	)
	// Warm up pooled overflow chunks so 1000 views need zero allocations.
	warm := requireScope(t, d)
	for range 1000 {
		if _, err := warm.View(src, shape); err != nil {
			t.Fatalf("warm scope.View: %v", err)
		}
	}
	requireError(t, warm.Close(), nil)

	// Inline slab: 64 views with 0 allocs on a completely cold scope (no pool needed).
	// Note: testing.AllocsPerRun runs its closure once before measuring, so we
	// verify the exact 1000-view sequence using BenchmarkTensorViewInScope's pattern
	// (finish + reuse pool) and also check AllocsPerRun on 32 inline views.
	cold := requireScope(t, d)
	coldAllocs := testing.AllocsPerRun(1, func() {
		for range 32 {
			if _, err := cold.View(src, shape); err != nil {
				t.Fatalf("cold scope.View: %v", err)
			}
		}
	})
	if coldAllocs != 0 {
		t.Fatalf("cold inline scope.View 32x allocated %.0f times, want 0", coldAllocs)
	}
	requireError(t, cold.Close(), nil)

	// Verify 1000 views in a fresh scope using pooled overflow chunks do 0 allocs.
	scope := requireScope(t, d)
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	for range 1000 {
		if _, err := scope.View(src, shape); err != nil {
			t.Fatalf("scope.View: %v", err)
		}
	}
	runtime.ReadMemStats(&after)
	if got := after.Mallocs - before.Mallocs; got != 0 {
		t.Fatalf("scope.View 1000x allocated %d objects (%d bytes), want 0", got, after.TotalAlloc-before.TotalAlloc)
	}
	requireError(t, scope.Close(), nil)
	requireError(t, src.Close(), nil)
	requireError(t, d.Close(), nil)
}

func BenchmarkTensorViewStandalone(b *testing.B) {
	var (
		fb    fakeBackend
		d     = newDevice(&fb, 4096)
		src   = mustBenchmarkTensor(b, d, 2, 4, 8)
		shape = []int64{4, 16}
	)
	defer func() {
		_ = src.Close()
		_ = d.Close()
	}()

	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		v, err := src.View(shape)
		if err != nil {
			b.Fatal(err)
		}
		_ = v.Close()
	}
}

func BenchmarkTensorViewInScope(b *testing.B) {
	var (
		fb    fakeBackend
		d     = newDevice(&fb, 4096)
		src   = mustBenchmarkTensor(b, d, 2, 4, 8)
		shape = []int64{4, 16}
	)
	defer func() {
		_ = src.Close()
		_ = d.Close()
	}()

	// Warm up overflow view chunks in the device pool.
	warm, err := d.NewScope()
	if err != nil {
		b.Fatal(err)
	}
	for range 1000 {
		if _, err := warm.View(src, shape); err != nil {
			b.Fatal(err)
		}
	}
	_ = warm.Close()

	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		b.StopTimer()
		scope, err := d.NewScope()
		if err != nil {
			b.Fatal(err)
		}
		b.StartTimer()
		for range 1000 {
			if _, err := scope.View(src, shape); err != nil {
				b.Fatal(err)
			}
		}
		b.StopTimer()
		_ = scope.Close()
		b.StartTimer()
	}
}

func mustBenchmarkTensor(b *testing.B, d *Device, shape ...int64) *Tensor {
	b.Helper()
	t, err := d.NewFloat32(shape)
	if err != nil {
		b.Fatal(err)
	}
	return t
}
