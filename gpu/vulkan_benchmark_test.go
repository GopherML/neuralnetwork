//go:build cgo && vulkan && !purego && (linux || darwin)

package gpu

import (
	"context"
	"fmt"
	"testing"
)

func BenchmarkVulkanMatMul(b *testing.B) {
	d, _ := requireVulkanDevice(b)
	ctx := context.Background()

	shapes := []struct{ m, n, k int64 }{
		{128, 256, 192},
		{300, 256, 256},
		{512, 512, 512},
		{1297, 768, 2304},
	}
	for _, sh := range shapes {
		b.Run(fmt.Sprintf("%dx%dx%d", sh.m, sh.n, sh.k), func(b *testing.B) {
			a := requireTensor(b, d, sh.m, sh.k)
			w := requireTensor(b, d, sh.k, sh.n)
			c := requireTensor(b, d, sh.m, sh.n)

			aVals := make([]float32, sh.m*sh.k)
			wVals := make([]float32, sh.k*sh.n)
			for i := range aVals {
				aVals[i] = float32(i%17) * 0.01
			}
			for i := range wVals {
				wVals[i] = float32(i%13) * 0.01
			}
			requireError(b, a.Upload(aVals), nil)
			requireError(b, w.Upload(wVals), nil)

			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				scope, err := d.NewScope()
				requireError(b, err, nil)
				requireError(b, scope.MatMul(a, w, c), nil)
				requireError(b, scope.Submit(ctx), nil)
				requireError(b, scope.Wait(ctx), nil)
				requireError(b, scope.Close(), nil)
			}
		})
	}
}

func BenchmarkVulkanElementwise(b *testing.B) {
	d, _ := requireVulkanDevice(b)
	ctx := context.Background()

	const n int64 = 1 << 20 // 1M elements
	x := requireTensor(b, d, n)
	y := requireTensor(b, d, n)
	dst := requireTensor(b, d, n)

	vals := make([]float32, n)
	for i := range vals {
		vals[i] = float32((i%31)-15) * 0.1
	}
	requireError(b, x.Upload(vals), nil)
	requireError(b, y.Upload(vals), nil)

	b.Run("Add_1M", func(b *testing.B) {
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			scope, err := d.NewScope()
			requireError(b, err, nil)
			requireError(b, scope.Add(x, y, dst), nil)
			requireError(b, scope.Submit(ctx), nil)
			requireError(b, scope.Wait(ctx), nil)
			requireError(b, scope.Close(), nil)
		}
	})

	b.Run("GELU_1M", func(b *testing.B) {
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			scope, err := d.NewScope()
			requireError(b, err, nil)
			requireError(b, scope.GELU(x, dst), nil)
			requireError(b, scope.Submit(ctx), nil)
			requireError(b, scope.Wait(ctx), nil)
			requireError(b, scope.Close(), nil)
		}
	})
}
