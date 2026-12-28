//go:build darwin && arm64 && cgo && metal && !purego

package gpu

import (
	"context"
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
)

func cpuMatMulRefF32(m, k, n int64, left, right []float32, rightTransposed bool) []float32 {
	out := make([]float32, m*n)
	for r := range m {
		lOff := r * k
		oOff := r * n
		for c := range n {
			var acc float64
			if rightTransposed {
				rOff := c * k
				for j := range k {
					acc += float64(left[lOff+j]) * float64(right[rOff+j])
				}
			} else {
				for j := range k {
					acc += float64(left[lOff+j]) * float64(right[j*n+c])
				}
			}
			out[oOff+c] = float32(acc)
		}
	}
	return out
}

func TestMetalMatMulF16ActSmallMParity(t *testing.T) {
	var (
		dev     = requireMetalDevice(t)
		native  = dev.state.backend.(metalBackend).runtime
		initial = native.ResourceSnapshot()
		ctx     = context.Background()
	)

	type shapeCase struct {
		name      string
		m, k, n   int64
	}
	// Covers M=1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 32, 64
	// with aligned and non-aligned K/N tails plus MiniLM M=8 shapes.
	cases := []shapeCase{
		// M=1 (row_nt fast path + scalar nn)
		{name: "M1_K32_N32", m: 1, k: 32, n: 32},
		{name: "M1_K35_N19", m: 1, k: 35, n: 19},
		// M=2..7 (small_m_nt vec4/scalar GEMV for NT; small_m_tiled for NN; tiny fallback for K<8/N<8)
		{name: "M2_K8_N8", m: 2, k: 8, n: 8},
		{name: "M2_K7_N5", m: 2, k: 7, n: 5},
		{name: "M2_K35_N19", m: 2, k: 35, n: 19},
		{name: "M3_K32_N33", m: 3, k: 32, n: 33},
		{name: "M4_K8_N1", m: 4, k: 8, n: 1},
		{name: "M4_K64_N64", m: 4, k: 64, n: 64},
		{name: "M4_K33_N29", m: 4, k: 33, n: 29},
		{name: "M5_K16_N17", m: 5, k: 16, n: 17},
		{name: "M6_K40_N31", m: 6, k: 40, n: 31},
		{name: "M7_K33_N65", m: 7, k: 33, n: 65},
		{name: "M7_K128_N9", m: 7, k: 128, n: 9},
		// M=8 (MiniLM shapes + odd tails)
		{name: "M8_K384_N384", m: 8, k: 384, n: 384},
		{name: "M8_K384_N1536", m: 8, k: 384, n: 1536},
		{name: "M8_K1536_N384", m: 8, k: 1536, n: 384},
		{name: "M8_K9_N7", m: 8, k: 9, n: 7},
		{name: "M8_K257_N33", m: 8, k: 257, n: 33},
		// M=9..16 (small_m_tiled 16x16 simdgroup path for both NT and NN)
		{name: "M9_K32_N32", m: 9, k: 32, n: 32},
		{name: "M9_K35_N19", m: 9, k: 35, n: 19},
		{name: "M12_K48_N44", m: 12, k: 48, n: 44},
		{name: "M15_K19_N31", m: 15, k: 19, n: 31},
		{name: "M16_K32_N32", m: 16, k: 32, n: 32},
		{name: "M16_K65_N33", m: 16, k: 65, n: 33},
		{name: "M16_K384_N128", m: 16, k: 384, n: 128},
		// M>16 (64x64 tiled path boundary and large-M guard)
		{name: "M17_K33_N33", m: 17, k: 33, n: 33},
		{name: "M17_K64_N64", m: 17, k: 64, n: 64},
		{name: "M32_K64_N64", m: 32, k: 64, n: 64},
		{name: "M32_K65_N67", m: 32, k: 65, n: 67},
		{name: "M64_K128_N128", m: 64, k: 128, n: 128},
		{name: "M64_K129_N67", m: 64, k: 129, n: 67},
	}

	for _, rightTransposed := range []bool{true, false} {
		orient := "NN"
		if rightTransposed {
			orient = "NT"
		}
		for _, outDType := range []DType{Float16, Float32} {
			for _, tc := range cases {
				name := fmt.Sprintf("%s/%s/%s", orient, outDType, tc.name)
				t.Run(name, func(t *testing.T) {
					rng := rand.New(rand.NewPCG(0x5a11f16, uint64(tc.m*1000003+tc.k*1009+tc.n)))
					scale := float32(1.0 / math.Sqrt(float64(tc.k)))
					leftRaw := make([]float32, tc.m*tc.k)
					leftQ := make([]float32, tc.m*tc.k)
					for i := range leftRaw {
						v := (2*rng.Float32() - 1) * scale
						leftRaw[i] = v
						leftQ[i] = Float16ToFloat32(Float32ToFloat16(v))
					}
					rightRaw := make([]float32, tc.k*tc.n)
					rightQ := make([]float32, tc.k*tc.n)
					for i := range rightRaw {
						v := 2*rng.Float32() - 1
						rightRaw[i] = v
						rightQ[i] = Float16ToFloat32(Float32ToFloat16(v))
					}

					rightShape := []int64{tc.k, tc.n}
					if rightTransposed {
						rightShape = []int64{tc.n, tc.k}
					}

					leftT := requireTensorWithDType(t, dev, Float16, tc.m, tc.k)
					rightT := requireTensorWithDType(t, dev, Float16, rightShape...)
					dstT := requireTensorWithDType(t, dev, outDType, tc.m, tc.n)
					requireError(t, leftT.UploadFloat32As(leftRaw), nil)
					requireError(t, rightT.UploadFloat32As(rightRaw), nil)

					scope := requireScope(t, dev)
					if rightTransposed {
						requireError(t, scope.MatMulRightTranspose(leftT, rightT, dstT), nil)
					} else {
						requireError(t, scope.MatMul(leftT, rightT, dstT), nil)
					}
					requireError(t, scope.Submit(ctx), nil)
					requireError(t, scope.Wait(ctx), nil)
					requireError(t, scope.Close(), nil)

					got := make([]float32, tc.m*tc.n)
					requireError(t, dstT.DownloadFloat32Into(got), nil)

					wantF32 := cpuMatMulRefF32(tc.m, tc.k, tc.n, leftQ, rightQ, rightTransposed)

					nanCount := 0
					var maxDiff float64
					for i, w := range wantF32 {
						g := got[i]
						if math.IsNaN(float64(g)) || math.IsInf(float64(g), 0) {
							nanCount++
							continue
						}
						target := w
						if outDType == Float16 {
							target = Float16ToFloat32(Float32ToFloat16(w))
						}
						diff := math.Abs(float64(g - target))
						if diff > maxDiff {
							maxDiff = diff
						}
						// Tight tolerance: FP32 output checks FP32 accumulation parity;
						// FP16 output allows 1 ULP of FP16 rounding plus FP32 accumulation eps.
						var tol float64
						if outDType == Float32 {
							tol = 1e-4 + 1e-4*math.Abs(float64(target))
						} else {
							tol = 2e-3 + 2e-3*math.Abs(float64(target))
						}
						if diff > tol {
							t.Fatalf("%s idx=%d: got=%v want=%v (ref32=%v) diff=%g > tol=%g", name, i, g, target, w, diff, tol)
						}
					}
					if nanCount != 0 {
						t.Fatalf("%s: got %d NaN/Inf outputs (want 0)", name, nanCount)
					}
				})
			}
		}
	}

	after := native.ResourceSnapshot()
	if after.LiveBuffers != initial.LiveBuffers || after.LiveBufferBytes != initial.LiveBufferBytes || after.LiveScopes != initial.LiveScopes {
		t.Fatalf("small-M FP16 matmul leaked native resources: before %+v; after %+v", initial, after)
	}
}

func TestMetalMatMulF16ActSmallMSpecialValues(t *testing.T) {
	var (
		dev = requireMetalDevice(t)
		ctx = context.Background()
		inf = float32(math.Inf(1))
		nan = float32(math.NaN())
	)
	type specialCase struct {
		name        string
		left, right []float32
		want        float32
	}
	specialCases := []specialCase{
		{name: "nan", left: []float32{1, 2}, right: []float32{nan, 3}, want: nan},
		{name: "pos_inf", left: []float32{1, 2}, right: []float32{inf, 3}, want: inf},
		{name: "neg_inf", left: []float32{-1, 2}, right: []float32{inf, 3}, want: -inf},
		{name: "zero_times_inf", left: []float32{0, 2}, right: []float32{inf, 3}, want: nan},
	}

	// Exercise small_m_nt (M=4, M=8), small_m_tiled (M=9, M=16), and 64x64 tiled (M=17),
	// with both aligned and unaligned K/N tails.
	shapes := [][3]int64{
		{4, 8, 8},
		{8, 9, 9},
		{9, 9, 9},
		{16, 12, 16},
		{17, 9, 9},
	}

	for _, sc := range specialCases {
		for _, sh := range shapes {
			m, k, n := sh[0], sh[1], sh[2]
			for _, rightTransposed := range []bool{true, false} {
				leftVals := make([]float32, m*k)
				for r := range m {
					copy(leftVals[r*k:], sc.left)
				}
				rightVals := make([]float32, k*n)
				if rightTransposed {
					for c := range n {
						copy(rightVals[c*k:], sc.right)
					}
				} else {
					for j := range len(sc.right) {
						for c := range n {
							rightVals[int64(j)*n+c] = sc.right[j]
						}
					}
				}
				rightShape := []int64{k, n}
				if rightTransposed {
					rightShape = []int64{n, k}
				}

				leftT := requireTensorWithDType(t, dev, Float16, m, k)
				rightT := requireTensorWithDType(t, dev, Float16, rightShape...)
				dstT := requireTensorWithDType(t, dev, Float32, m, n)
				requireError(t, leftT.UploadFloat32As(leftVals), nil)
				requireError(t, rightT.UploadFloat32As(rightVals), nil)

				scope := requireScope(t, dev)
				if rightTransposed {
					requireError(t, scope.MatMulRightTranspose(leftT, rightT, dstT), nil)
				} else {
					requireError(t, scope.MatMul(leftT, rightT, dstT), nil)
				}
				requireError(t, scope.Submit(ctx), nil)
				requireError(t, scope.Wait(ctx), nil)
				requireError(t, scope.Close(), nil)

				got := make([]float32, m*n)
				requireError(t, dstT.DownloadFloat32Into(got), nil)
				for idx, v := range got {
					if !sameSpecialFloat32(v, sc.want) {
						t.Fatalf("%s M=%d K=%d N=%d NT=%t idx=%d: got=%v want=%v",
							sc.name, m, k, n, rightTransposed, idx, v, sc.want)
					}
				}
			}
		}
	}
}
