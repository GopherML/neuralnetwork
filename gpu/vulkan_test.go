//go:build cgo && vulkan && !purego && (linux || darwin)

package gpu

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"os/exec"
	"testing"

	"github.com/GopherML/neuralnetwork/internal/vulkan"
)

func requireVulkanDevice(t testing.TB) (*Device, *vulkan.Runtime) {
	t.Helper()
	d, err := OpenVulkan()
	if errors.Is(err, ErrBackendUnavailable) {
		t.Skipf("Vulkan backend unavailable: %v", err)
	}
	requireError(t, err, nil)
	t.Cleanup(func() { requireError(t, d.Close(), nil) })
	return d, d.state.backend.(vulkanBackend).runtime
}

func assertParity(t testing.TB, name string, got, want []float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: length mismatch got=%d want=%d", name, len(got), len(want))
	}
	var maxAbs float64
	var worstIdx int
	for i := range got {
		if math.IsNaN(float64(got[i])) {
			t.Fatalf("%s: NaN at index %d (want %g)", name, i, want[i])
		}
		diff := math.Abs(float64(got[i]) - float64(want[i]))
		if diff > maxAbs {
			maxAbs = diff
			worstIdx = i
		}
	}
	if maxAbs >= tol {
		t.Fatalf("%s: max_abs=%g >= %g at index %d (got=%g want=%g)",
			name, maxAbs, tol, worstIdx, got[worstIdx], want[worstIdx])
	}
}

func TestVulkanOpenAndUnsupportedOp(t *testing.T) {
	d, rt := requireVulkanDevice(t)
	info := rt.DeviceInfo()
	t.Logf("gpu.OpenVulkan: %s (%s, API %s, isUMA=%t, sharedMem=%d)",
		info.Name, info.DeviceType, info.APIVersionString(), info.IsUMA, info.MaxComputeSharedMemorySize)
	devInfo := d.Info()
	if devInfo.Backend != "vulkan" || devInfo.DeviceName == "" || devInfo.MaxBufferLength == 0 {
		t.Fatalf("unexpected Device.Info(): %+v", devInfo)
	}
	if d.BackendName() != "vulkan" || d.DeviceDescription() == "" {
		t.Fatalf("unexpected BackendName/DeviceDescription: %q / %q", d.BackendName(), d.DeviceDescription())
	}
	t.Logf("gpu.Device.Info(): %s (driver=%s, sharedMem=%d)", d.DeviceDescription(), devInfo.DriverInfo, devInfo.SharedMemoryBytes)

	// Verify unimplemented op returns ErrUnsupported rather than panicking.
	in := requireTensor(t, d, 4, 8)
	res := requireTensor(t, d, 4, 8)
	w := requireTensor(t, d, 8)
	out := requireTensor(t, d, 4, 8)
	resOut := requireTensor(t, d, 4, 8)
	requireError(t, in.Upload(make([]float32, 32)), nil)
	requireError(t, res.Upload(make([]float32, 32)), nil)
	requireError(t, w.Upload(make([]float32, 8)), nil)
	scope := requireScope(t, d)
	err := scope.AddRMSNorm(out, resOut, in, res, w, 1e-5)
	if !errors.Is(err, ErrUnsupported) {
		t.Fatalf("expected ErrUnsupported for AddRMSNorm, got %v", err)
	}
}

func TestVulkanOpenUnavailableSubprocess(t *testing.T) {
	if os.Getenv("GOPHERML_GPU_VULKAN_UNAVAILABLE_CHILD") == "1" {
		d, err := OpenVulkan()
		if !errors.Is(err, ErrBackendUnavailable) {
			t.Fatalf("OpenVulkan() = (%v, %v), want ErrBackendUnavailable", d, err)
		}
		if d != nil {
			_ = d.Close()
			t.Fatal("expected nil Device when Vulkan unavailable")
		}
		return
	}

	exe, err := os.Executable()
	if err != nil {
		t.Fatalf("os.Executable: %v", err)
	}
	cmd := exec.Command(exe, "-test.run=^TestVulkanOpenUnavailableSubprocess$", "-test.v")
	cmd.Env = append(os.Environ(),
		"GOPHERML_GPU_VULKAN_UNAVAILABLE_CHILD=1",
		"VK_ICD_FILENAMES=/nonexistent.json",
		"VK_DRIVER_FILES=/nonexistent.json",
	)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("subprocess OpenVulkan fallback failed: %v\noutput:\n%s", err, string(out))
	}
}

func TestVulkanFillCopyAndSingleSubmitChain(t *testing.T) {
	d, rt := requireVulkanDevice(t)
	ctx := context.Background()

	const n = 1027
	x := requireTensor(t, d, n)
	y := requireTensor(t, d, n)
	tmp1 := requireTensor(t, d, n)
	tmp2 := requireTensor(t, d, n)
	out := requireTensor(t, d, n)

	xVals := make([]float32, n)
	for i := range xVals {
		xVals[i] = float32((i%41)-20) * 0.125
	}
	requireError(t, x.Upload(xVals), nil)

	before := rt.ResourceSnapshot()
	scope := requireScope(t, d)
	// Chain: y = Fill(1.5), tmp1 = Add(x, y), tmp2 = Mul(tmp1, y), tmp1 = GELU(tmp2), out = Copy(tmp1)
	requireError(t, scope.Fill(y, 1.5), nil)
	requireError(t, scope.Add(x, y, tmp1), nil)
	requireError(t, scope.Mul(tmp1, y, tmp2), nil)
	requireError(t, scope.GELU(tmp2, tmp1), nil)
	requireError(t, scope.Copy(tmp1, out), nil)

	requireError(t, scope.Submit(ctx), nil)
	requireError(t, scope.Wait(ctx), nil)

	after := rt.ResourceSnapshot()
	if after.SubmittedCommands != before.SubmittedCommands+1 {
		t.Fatalf("expected ScopeSubmits == 1, got %d", after.SubmittedCommands-before.SubmittedCommands)
	}
	if after.CompletedCommands != before.CompletedCommands+1 {
		t.Fatalf("expected 1 completed submit, got %d", after.CompletedCommands-before.CompletedCommands)
	}

	got := make([]float32, n)
	requireError(t, out.DownloadInto(got), nil)

	want := make([]float32, n)
	for i, xv := range xVals {
		v := (xv + 1.5) * 1.5
		want[i] = float32(0.5 * float64(v) * (1.0 + math.Erf(float64(v)/math.Sqrt2)))
	}
	assertParity(t, "single-submit chain", got, want, 1e-4)
}

func TestVulkanElementwiseParity(t *testing.T) {
	d, _ := requireVulkanDevice(t)
	ctx := context.Background()

	const n = 2053
	aVals := make([]float32, n)
	bVals := make([]float32, n)
	posVals := make([]float32, n)
	for i := range aVals {
		aVals[i] = float32((i%81)-40) * 0.1
		b := float32((i%37)-18) * 0.15
		if math.Abs(float64(b)) < 0.2 {
			b = 0.75
		}
		bVals[i] = b
		posVals[i] = float32(i%200)*0.05 + 0.01
	}

	a := requireTensor(t, d, n)
	b := requireTensor(t, d, n)
	pos := requireTensor(t, d, n)
	dst := requireTensor(t, d, n)
	requireError(t, a.Upload(aVals), nil)
	requireError(t, b.Upload(bVals), nil)
	requireError(t, pos.Upload(posVals), nil)

	binaryCases := []struct {
		name   string
		encode func(*Scope) error
		ref    func(x, y float64) float64
	}{
		{"Add", func(s *Scope) error { return s.Add(a, b, dst) }, func(x, y float64) float64 { return x + y }},
		{"Sub", func(s *Scope) error { return s.Sub(a, b, dst) }, func(x, y float64) float64 { return x - y }},
		{"Mul", func(s *Scope) error { return s.Mul(a, b, dst) }, func(x, y float64) float64 { return x * y }},
		{"Div", func(s *Scope) error { return s.Div(a, b, dst) }, func(x, y float64) float64 { return x / y }},
		{"SwiGLU", func(s *Scope) error { return s.SwiGLU(a, b, dst) }, func(x, y float64) float64 { return (x / (1.0 + math.Exp(-x))) * y }},
	}

	for _, tc := range binaryCases {
		t.Run(tc.name, func(t *testing.T) {
			scope := requireScope(t, d)
			requireError(t, tc.encode(scope), nil)
			requireError(t, scope.Submit(ctx), nil)
			requireError(t, scope.Wait(ctx), nil)

			got := make([]float32, n)
			requireError(t, dst.DownloadInto(got), nil)
			want := make([]float32, n)
			for i := range want {
				want[i] = float32(tc.ref(float64(aVals[i]), float64(bVals[i])))
			}
			assertParity(t, tc.name, got, want, 1e-4)
		})
	}

	unaryCases := []struct {
		name   string
		src    *Tensor
		srcVal []float32
		encode func(*Scope) error
		ref    func(x float64) float64
	}{
		{"ReLU", a, aVals, func(s *Scope) error { return s.ReLU(a, dst) }, func(x float64) float64 { return math.Max(0, x) }},
		{"Sigmoid", a, aVals, func(s *Scope) error { return s.Sigmoid(a, dst) }, func(x float64) float64 { return 1.0 / (1.0 + math.Exp(-x)) }},
		{"GELU", a, aVals, func(s *Scope) error { return s.GELU(a, dst) }, func(x float64) float64 { return 0.5 * x * (1.0 + math.Erf(x/math.Sqrt2)) }},
		{"GELUTanh", a, aVals, func(s *Scope) error { return s.GELUTanh(a, dst) }, func(x float64) float64 {
			inner := math.Sqrt(2.0/math.Pi) * (x + 0.044715*x*x*x)
			return 0.5 * x * (1.0 + math.Tanh(inner))
		}},
		{"Erf", a, aVals, func(s *Scope) error { return s.Erf(a, dst) }, math.Erf},
		{"Exp", a, aVals, func(s *Scope) error { return s.Exp(a, dst) }, math.Exp},
		{"Sqrt", pos, posVals, func(s *Scope) error { return s.Sqrt(pos, dst) }, math.Sqrt},
		{"SiLU", a, aVals, func(s *Scope) error { return s.SiLU(a, dst) }, func(x float64) float64 { return x / (1.0 + math.Exp(-x)) }},
		{"Tanh", a, aVals, func(s *Scope) error { return s.Tanh(a, dst) }, math.Tanh},
		{"Abs", a, aVals, func(s *Scope) error { return s.Abs(a, dst) }, math.Abs},
		{"Sin", a, aVals, func(s *Scope) error { return s.Sin(a, dst) }, math.Sin},
		{"Cos", a, aVals, func(s *Scope) error { return s.Cos(a, dst) }, math.Cos},
	}

	for _, tc := range unaryCases {
		t.Run(tc.name, func(t *testing.T) {
			scope := requireScope(t, d)
			requireError(t, tc.encode(scope), nil)
			requireError(t, scope.Submit(ctx), nil)
			requireError(t, scope.Wait(ctx), nil)

			got := make([]float32, n)
			requireError(t, dst.DownloadInto(got), nil)
			want := make([]float32, n)
			for i := range want {
				want[i] = float32(tc.ref(float64(tc.srcVal[i])))
			}
			assertParity(t, tc.name, got, want, 1e-4)
		})
	}
}

func TestVulkanMatMulParity(t *testing.T) {
	d, _ := requireVulkanDevice(t)
	ctx := context.Background()

	shapes := []struct {
		m, n, k    int
		transposeB bool
	}{
		{17, 33, 19, false},
		{17, 33, 19, true},
		{128, 256, 192, false},
		{128, 256, 192, true},
		{512, 512, 512, false},
	}

	for _, sh := range shapes {
		label := fmt.Sprintf("%dx%dx%d_tB=%t", sh.m, sh.n, sh.k, sh.transposeB)
		t.Run(label, func(t *testing.T) {
			aVals := make([]float32, sh.m*sh.k)
			bVals := make([]float32, sh.k*sh.n)
			for i := range aVals {
				aVals[i] = float32((i%19)-9) * 0.03
			}
			for i := range bVals {
				bVals[i] = float32((i%17)-8) * 0.03
			}

			a := requireTensor(t, d, int64(sh.m), int64(sh.k))
			var b *Tensor
			if sh.transposeB {
				b = requireTensor(t, d, int64(sh.n), int64(sh.k))
			} else {
				b = requireTensor(t, d, int64(sh.k), int64(sh.n))
			}
			c := requireTensor(t, d, int64(sh.m), int64(sh.n))

			requireError(t, a.Upload(aVals), nil)
			requireError(t, b.Upload(bVals), nil)

			scope := requireScope(t, d)
			if sh.transposeB {
				requireError(t, scope.MatMulRightTranspose(a, b, c), nil)
			} else {
				requireError(t, scope.MatMul(a, b, c), nil)
			}
			requireError(t, scope.Submit(ctx), nil)
			requireError(t, scope.Wait(ctx), nil)

			got := make([]float32, sh.m*sh.n)
			requireError(t, c.DownloadInto(got), nil)

			want := make([]float32, sh.m*sh.n)
			for row := 0; row < sh.m; row++ {
				for col := 0; col < sh.n; col++ {
					var acc float64
					for inner := 0; inner < sh.k; inner++ {
						av := float64(aVals[row*sh.k+inner])
						var bv float64
						if sh.transposeB {
							bv = float64(bVals[col*sh.k+inner])
						} else {
							bv = float64(bVals[inner*sh.n+col])
						}
						acc += av * bv
					}
					want[row*sh.n+col] = float32(acc)
				}
			}
			assertParity(t, label, got, want, 1e-4)
		})
	}
}

func TestVulkanStagingRingViaGPU(t *testing.T) {
	d, rt, err := openVulkanIsolated(vulkan.WithForceStaging(true))
	if errors.Is(err, ErrBackendUnavailable) {
		t.Skipf("Vulkan backend unavailable: %v", err)
	}
	requireError(t, err, nil)
	t.Cleanup(func() {
		requireError(t, d.Close(), nil)
		requireError(t, rt.Close(), nil)
	})

	ctx := context.Background()
	const (
		m = 35
		n = 47
		k = 29
	)
	aVals := make([]float32, m*k)
	bVals := make([]float32, k*n)
	for i := range aVals {
		aVals[i] = float32((i%13)-6) * 0.05
	}
	for i := range bVals {
		bVals[i] = float32((i%11)-5) * 0.05
	}

	a := requireTensor(t, d, m, k)
	b := requireTensor(t, d, k, n)
	tmp := requireTensor(t, d, m, n)
	out := requireTensor(t, d, m, n)
	requireError(t, a.Upload(aVals), nil)
	requireError(t, b.Upload(bVals), nil)

	scope := requireScope(t, d)
	requireError(t, scope.MatMul(a, b, tmp), nil)
	requireError(t, scope.GELU(tmp, out), nil)
	requireError(t, scope.Submit(ctx), nil)
	requireError(t, scope.Wait(ctx), nil)

	got := make([]float32, m*n)
	requireError(t, out.DownloadInto(got), nil)

	snap := rt.ResourceSnapshot()
	if snap.StagingUploads < 2 || snap.StagingDownloads < 1 || snap.DirectUploads != 0 || snap.DirectDownloads != 0 {
		t.Fatalf("unexpected staging counters: %+v", snap)
	}

	want := make([]float32, m*n)
	for row := 0; row < m; row++ {
		for col := 0; col < n; col++ {
			var acc float64
			for inner := 0; inner < k; inner++ {
				acc += float64(aVals[row*k+inner]) * float64(bVals[inner*n+col])
			}
			want[row*n+col] = float32(0.5 * acc * (1.0 + math.Erf(acc/math.Sqrt2)))
		}
	}
	assertParity(t, "gpu staging matmul+gelu", got, want, 1e-4)
}
