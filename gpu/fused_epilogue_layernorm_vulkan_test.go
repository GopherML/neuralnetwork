//go:build cgo && vulkan && !purego && (linux || darwin)

package gpu

import (
	"context"
	"fmt"
	"math"
	"os"
	"sync"
	"testing"
	"time"
)

func TestVulkanMatMulBiasActParity(t *testing.T) {
	dev, _ := requireVulkanDevice(t)
	ctx := context.Background()

	shapes := []struct {
		name    string
		m, n, k int
	}{
		{"small_odd", 7, 19, 13},
		{"aligned_64", 64, 128, 64},
		{"vec4_256", 260, 256, 64},
		{"detr_ffn_small", 33, 128, 64},
	}

	dtypes := []struct {
		name          string
		aDT, bDT, cDT DType
		tol           float64
	}{
		{"f32", Float32, Float32, Float32, 1e-4},
		{"w16a32", Float32, Float16, Float32, 5e-3},
		{"bf16", Float32, BFloat16, Float32, 2e-2},
		{"f16", Float16, Float16, Float16, 2e-2},
		{"f16_f32", Float16, Float16, Float32, 5e-3},
	}

	for _, sh := range shapes {
		aVals := make([]float32, sh.m*sh.k)
		bVals := make([]float32, sh.k*sh.n)
		bRTVals := make([]float32, sh.n*sh.k)
		biasVals := make([]float32, sh.n)
		for i := range aVals {
			aVals[i] = float32(((i*13)%31)-15) * 0.05
		}
		for i := range sh.k {
			for j := range sh.n {
				v := float32((((i*17 + j*11) % 29) - 14)) * 0.04
				bVals[i*sh.n+j] = v
				bRTVals[j*sh.k+i] = v
			}
		}
		for j := range biasVals {
			biasVals[j] = float32(((j*7)%23)-11) * 0.06
		}

		for _, dt := range dtypes {
			for _, transB := range []bool{false, true} {
				for _, withBias := range []bool{true, false} {
					for _, act := range []MatMulActivation{MatMulActivationNone, MatMulActivationGELU, MatMulActivationReLU, MatMulActivationGELUTanh} {
						if !withBias && act == MatMulActivationNone {
							continue
						}
						if !withBias && sh.name != "aligned_64" {
							continue
						}
						label := fmt.Sprintf("%s/%s/nt=%v/bias=%v/act=%d", sh.name, dt.name, transB, withBias, act)
						t.Run(label, func(t *testing.T) {
							aT := requireTypedTensorVulkan(t, dev, dt.aDT, int64(sh.m), int64(sh.k))
							defer func() { _ = aT.Close() }()
							var bT *Tensor
							if transB {
								bT = requireTypedTensorVulkan(t, dev, dt.bDT, int64(sh.n), int64(sh.k))
							} else {
								bT = requireTypedTensorVulkan(t, dev, dt.bDT, int64(sh.k), int64(sh.n))
							}
							defer func() { _ = bT.Close() }()
							var biasT *Tensor
							if withBias {
								biasT = requireTypedTensorVulkan(t, dev, dt.cDT, int64(sh.n))
								defer func() { _ = biasT.Close() }()
								uploadTyped(t, biasT, biasVals)
							}
							dstT := requireTypedTensorVulkan(t, dev, dt.cDT, int64(sh.m), int64(sh.n))
							defer func() { _ = dstT.Close() }()

							uploadTyped(t, aT, aVals)
							if transB {
								uploadTyped(t, bT, bRTVals)
							} else {
								uploadTyped(t, bT, bVals)
							}

							sc := requireScope(t, dev)
							defer func() { _ = sc.Close() }()
							if transB {
								requireError(t, sc.MatMulRightTransposeBiasAct(aT, bT, biasT, dstT, act), nil)
							} else {
								requireError(t, sc.MatMulBiasAct(aT, bT, biasT, dstT, act), nil)
							}
							requireError(t, sc.Submit(ctx), nil)
							requireError(t, sc.Wait(ctx), nil)

							got := downloadTyped(t, dstT)
							refA := roundVulkanRef(aVals, dt.aDT)
							var refB []float32
							if transB {
								refB = roundVulkanRef(bRTVals, dt.bDT)
							} else {
								refB = roundVulkanRef(bVals, dt.bDT)
							}
							var refBias []float32
							if withBias {
								refBias = roundVulkanRef(biasVals, dt.cDT)
							}
							want := cpuRefMatMulBiasAct(refA, refB, refBias, sh.m, sh.n, sh.k, transB, act)
							if dt.cDT == Float16 {
								want = roundVulkanRef(want, Float16)
							}
							assertParity(t, label, got, want, dt.tol)
						})
					}
				}
			}
		}
	}
}

func TestVulkanAddLayerNormParity(t *testing.T) {
	dev, _ := requireVulkanDevice(t)
	ctx := context.Background()

	cases := []struct {
		name               string
		rows, width        int
		ioDT, wDT, bDT     DType
		nilResOut, inPlace bool
		nilBias            bool
		tol                float64
	}{
		{"f32_384_oop", 5, 384, Float32, Float32, Float32, false, false, false, 1e-4},
		{"f32_384_nil_resout", 5, 384, Float32, Float32, Float32, true, false, false, 1e-4},
		{"f32_256_inplace_nobias", 4, 256, Float32, Float32, Float32, false, true, true, 1e-4},
		{"f32_odd_width", 3, 137, Float32, Float16, BFloat16, false, false, false, 1e-2},
		{"f32_wide_1024", 2, 1024, Float32, Float32, Float32, true, false, false, 1e-4},
		{"f32_wide_1024_oop", 260, 768, Float32, Float32, Float32, false, false, false, 1e-4},
		{"f16_384_w16", 5, 384, Float16, Float16, Float16, false, false, false, 1e-2},
		{"f16_384_w32_detr", 5, 384, Float16, Float32, Float32, false, false, false, 1e-2},
		{"f16_256_nil_resout", 4, 256, Float16, Float32, Float32, true, false, false, 1e-2},
		{"f16_odd_width", 3, 137, Float16, Float32, Float16, false, false, false, 1e-2},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			resVals := make([]float32, tc.rows*tc.width)
			xVals := make([]float32, tc.rows*tc.width)
			wVals := make([]float32, tc.width)
			bVals := make([]float32, tc.width)
			for i := range resVals {
				resVals[i] = float32(((i*13)%41)-20) * 0.05
				xVals[i] = float32(((i*17)%37)-18) * 0.04
			}
			for i := range wVals {
				wVals[i] = 0.75 + float32(i%11)*0.05
				bVals[i] = -0.3 + float32(i%9)*0.04
			}

			resT := requireTypedTensorVulkan(t, dev, tc.ioDT, int64(tc.rows), int64(tc.width))
			defer func() { _ = resT.Close() }()
			xT := requireTypedTensorVulkan(t, dev, tc.ioDT, int64(tc.rows), int64(tc.width))
			defer func() { _ = xT.Close() }()
			wT := requireTypedTensorVulkan(t, dev, tc.wDT, int64(tc.width))
			defer func() { _ = wT.Close() }()
			normOutT := requireTypedTensorVulkan(t, dev, tc.ioDT, int64(tc.rows), int64(tc.width))
			defer func() { _ = normOutT.Close() }()

			var bT *Tensor
			if !tc.nilBias {
				bT = requireTypedTensorVulkan(t, dev, tc.bDT, int64(tc.width))
				defer func() { _ = bT.Close() }()
				uploadTyped(t, bT, bVals)
			}
			var resOutT *Tensor
			if tc.inPlace {
				resOutT = resT
			} else if !tc.nilResOut {
				resOutT = requireTypedTensorVulkan(t, dev, tc.ioDT, int64(tc.rows), int64(tc.width))
				defer func() { _ = resOutT.Close() }()
			}

			uploadTyped(t, resT, resVals)
			uploadTyped(t, xT, xVals)
			uploadTyped(t, wT, wVals)

			sc := requireScope(t, dev)
			defer func() { _ = sc.Close() }()
			requireError(t, sc.AddLayerNorm(resOutT, normOutT, resT, xT, wT, bT, 1e-6), nil)
			requireError(t, sc.Submit(ctx), nil)
			requireError(t, sc.Wait(ctx), nil)

			refRes := roundVulkanRef(resVals, tc.ioDT)
			refX := roundVulkanRef(xVals, tc.ioDT)
			refW := roundVulkanRef(wVals, tc.wDT)
			var refB []float32
			if !tc.nilBias {
				refB = roundVulkanRef(bVals, tc.bDT)
			}
			wantRes, wantNorm := cpuRefAddLayerNorm(refRes, refX, refW, refB, tc.rows, tc.width, 1e-6)
			if tc.ioDT == Float16 {
				wantRes = roundVulkanRef(wantRes, Float16)
				wantNorm = roundVulkanRef(wantNorm, Float16)
			}
			gotNorm := downloadTyped(t, normOutT)
			assertParity(t, tc.name+"/norm", gotNorm, wantNorm, tc.tol)
			if resOutT != nil {
				gotRes := downloadTyped(t, resOutT)
				assertParity(t, tc.name+"/res", gotRes, wantRes, tc.tol)
			}
		})
	}
}

func TestVulkanSDPAFA2FP32Parity(t *testing.T) {
	dev, _ := requireVulkanDevice(t)
	ctx := context.Background()

	cases := []struct {
		name                           string
		batch, heads, seqQ, seqK, d, v int
		withMask                       bool
	}{
		{"d32_nomask", 1, 4, 77, 83, 32, 32, false},
		{"d32_masked", 2, 3, 69, 45, 32, 32, true},
		{"d64_nomask", 1, 6, 131, 131, 64, 64, false},
		{"d64_masked", 1, 4, 70, 99, 64, 64, true},
		{"d64_v32", 1, 2, 65, 50, 64, 32, false},
		{"d128_nomask", 1, 2, 67, 71, 128, 128, false},
		{"d128_masked", 1, 2, 35, 65, 128, 128, true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			qVals := make([]float32, tc.batch*tc.heads*tc.seqQ*tc.d)
			kVals := make([]float32, tc.batch*tc.heads*tc.seqK*tc.d)
			vVals := make([]float32, tc.batch*tc.heads*tc.seqK*tc.v)
			for i := range qVals {
				qVals[i] = float32(((i*11)%29)-14) * 0.08
			}
			for i := range kVals {
				kVals[i] = float32(((i*17)%31)-15) * 0.08
			}
			for i := range vVals {
				vVals[i] = float32(((i*19)%27)-13) * 0.07
			}

			qT := requireTensor(t, dev, int64(tc.batch), int64(tc.heads), int64(tc.seqQ), int64(tc.d))
			defer func() { _ = qT.Close() }()
			kT := requireTensor(t, dev, int64(tc.batch), int64(tc.heads), int64(tc.seqK), int64(tc.d))
			defer func() { _ = kT.Close() }()
			vT := requireTensor(t, dev, int64(tc.batch), int64(tc.heads), int64(tc.seqK), int64(tc.v))
			defer func() { _ = vT.Close() }()
			outT := requireTensor(t, dev, int64(tc.batch), int64(tc.heads), int64(tc.seqQ), int64(tc.v))
			defer func() { _ = outT.Close() }()
			requireError(t, qT.Upload(qVals), nil)
			requireError(t, kT.Upload(kVals), nil)
			requireError(t, vT.Upload(vVals), nil)

			var maskT *Tensor
			var maskVals []float32
			if tc.withMask {
				maskVals = make([]float32, tc.seqQ*tc.seqK)
				for qr := range tc.seqQ {
					for kc := range tc.seqK {
						if kc > qr+5 {
							maskVals[qr*tc.seqK+kc] = -1e4
						}
					}
				}
				maskT = requireTensor(t, dev, 1, 1, int64(tc.seqQ), int64(tc.seqK))
				defer func() { _ = maskT.Close() }()
				requireError(t, maskT.Upload(maskVals), nil)
			}

			scale := float32(1.0 / math.Sqrt(float64(tc.d)))
			sc := requireScope(t, dev)
			defer func() { _ = sc.Close() }()
			requireError(t, sc.ScaledDotProductAttention(qT, kT, vT, maskT, outT, scale), nil)
			requireError(t, sc.Submit(ctx), nil)
			requireError(t, sc.Wait(ctx), nil)

			got := make([]float32, len(qVals)/tc.d*tc.v)
			requireError(t, outT.DownloadInto(got), nil)

			// CPU FP64 reference
			want := make([]float32, len(got))
			for bh := range tc.batch * tc.heads {
				qBase := bh * tc.seqQ * tc.d
				kBase := bh * tc.seqK * tc.d
				vBase := bh * tc.seqK * tc.v
				oBase := bh * tc.seqQ * tc.v
				scores := make([]float64, tc.seqK)
				for qr := range tc.seqQ {
					maxS := math.Inf(-1)
					for kc := range tc.seqK {
						var dot float64
						for d := range tc.d {
							dot += float64(qVals[qBase+qr*tc.d+d]) * float64(kVals[kBase+kc*tc.d+d])
						}
						scVal := dot * float64(scale)
						if tc.withMask {
							scVal += float64(maskVals[qr*tc.seqK+kc])
						}
						scores[kc] = scVal
						if scVal > maxS {
							maxS = scVal
						}
					}
					var sumExp float64
					for kc := range tc.seqK {
						scores[kc] = math.Exp(scores[kc] - maxS)
						sumExp += scores[kc]
					}
					for vc := range tc.v {
						var acc float64
						for kc := range tc.seqK {
							acc += (scores[kc] / sumExp) * float64(vVals[vBase+kc*tc.v+vc])
						}
						want[oBase+qr*tc.v+vc] = float32(acc)
					}
				}
			}
			assertParity(t, tc.name, got, want, 1e-4)
		})
	}
}

func TestVulkanBatchedMatMulCoopMatV4Parity(t *testing.T) {
	dev, _ := requireVulkanDevice(t)
	ctx := context.Background()

	cases := []struct {
		name          string
		batches       int
		m, n, k       int
		transB        bool
		aDT, bDT, cDT DType
		tol           float64
	}{
		{"f16_nn_detr", 8, 300, 64, 64, false, Float16, Float16, Float16, 2e-2},
		{"f16_nt_detr", 8, 300, 64, 64, true, Float16, Float16, Float16, 2e-2},
		{"w16a32_nn_detr", 6, 300, 256, 256, false, Float32, Float16, Float32, 1e-2},
		{"w16a32_nt_detr", 6, 300, 256, 256, true, Float32, Float16, Float32, 1e-2},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			aVals := make([]float32, tc.batches*tc.m*tc.k)
			bVals := make([]float32, tc.batches*tc.k*tc.n)
			for i := range aVals {
				aVals[i] = float32(((i*11)%29)-14) * 0.04
			}
			for i := range bVals {
				bVals[i] = float32(((i*13)%31)-15) * 0.03
			}

			aT := requireTypedTensorVulkan(t, dev, tc.aDT, int64(tc.batches), int64(tc.m), int64(tc.k))
			defer func() { _ = aT.Close() }()
			var bT *Tensor
			if tc.transB {
				bT = requireTypedTensorVulkan(t, dev, tc.bDT, int64(tc.batches), int64(tc.n), int64(tc.k))
			} else {
				bT = requireTypedTensorVulkan(t, dev, tc.bDT, int64(tc.batches), int64(tc.k), int64(tc.n))
			}
			defer func() { _ = bT.Close() }()
			cT := requireTypedTensorVulkan(t, dev, tc.cDT, int64(tc.batches), int64(tc.m), int64(tc.n))
			defer func() { _ = cT.Close() }()

			uploadTyped(t, aT, aVals)
			uploadTyped(t, bT, bVals)

			sc := requireScope(t, dev)
			defer func() { _ = sc.Close() }()
			if tc.transB {
				requireError(t, sc.BatchedMatMulRightTranspose(aT, bT, cT), nil)
			} else {
				requireError(t, sc.BatchedMatMul(aT, bT, cT), nil)
			}
			requireError(t, sc.Submit(ctx), nil)
			requireError(t, sc.Wait(ctx), nil)

			got := downloadTyped(t, cT)
			refA := roundVulkanRef(aVals, tc.aDT)
			refB := roundVulkanRef(bVals, tc.bDT)
			want := make([]float32, tc.batches*tc.m*tc.n)
			for b := range tc.batches {
				sub := cpuRefMatMulBiasAct(
					refA[b*tc.m*tc.k:(b+1)*tc.m*tc.k],
					refB[b*tc.k*tc.n:(b+1)*tc.k*tc.n],
					nil, tc.m, tc.n, tc.k, tc.transB, MatMulActivationNone,
				)
				copy(want[b*tc.m*tc.n:], sub)
			}
			if tc.cDT == Float16 {
				want = roundVulkanRef(want, Float16)
			}
			assertParity(t, tc.name, got, want, tc.tol)
		})
	}
}

func roundVulkanRef(vals []float32, dt DType) []float32 {
	out := make([]float32, len(vals))
	switch dt {
	case Float16:
		for i, v := range vals {
			out[i] = Float16ToFloat32(Float32ToFloat16(v))
		}
	case BFloat16:
		for i, v := range vals {
			out[i] = BFloat16ToFloat32(Float32ToBFloat16(v))
		}
	default:
		copy(out, vals)
	}
	return out
}

// Microbenchmarks for K1, K2, K3, K4 (run on both MoltenVK and Tesla T4).

func requireScopeTB(tb testing.TB, dev *Device) *Scope {
	tb.Helper()
	sc, err := dev.NewScope()
	if err != nil {
		tb.Fatalf("NewScope: %v", err)
	}
	return sc
}

func BenchmarkVulkanV045_SDPA_F32(b *testing.B) {
	dev, _ := requireVulkanDevice(b)
	ctx := context.Background()
	shapes := []struct {
		name       string
		B, H, S, D int64
	}{
		{"1x6x2501x64", 1, 6, 2501, 64},
		{"1x12x2501x32", 1, 12, 2501, 32},
		{"1x6x626x64", 1, 6, 626, 64},
	}
	for _, sh := range shapes {
		b.Run(sh.name, func(b *testing.B) {
			q := requireTypedTensorTB(b, dev, Float32, sh.B, sh.H, sh.S, sh.D)
			defer func() { _ = q.Close() }()
			k := requireTypedTensorTB(b, dev, Float32, sh.B, sh.H, sh.S, sh.D)
			defer func() { _ = k.Close() }()
			v := requireTypedTensorTB(b, dev, Float32, sh.B, sh.H, sh.S, sh.D)
			defer func() { _ = v.Close() }()
			o := requireTypedTensorTB(b, dev, Float32, sh.B, sh.H, sh.S, sh.D)
			defer func() { _ = o.Close() }()
			sc0 := requireScopeTB(b, dev)
			_ = sc0.Fill(q, 0.1)
			_ = sc0.Fill(k, 0.1)
			_ = sc0.Fill(v, 0.1)
			_ = sc0.Submit(ctx)
			_ = sc0.Wait(ctx)
			_ = sc0.Close()
			scale := float32(1.0 / math.Sqrt(float64(sh.D)))

			b.ResetTimer()
			for b.Loop() {
				sc := requireScopeTB(b, dev)
				if err := sc.ScaledDotProductAttention(q, k, v, nil, o, scale); err != nil {
					b.Fatal(err)
				}
				if err := sc.Submit(ctx); err != nil {
					b.Fatal(err)
				}
				if err := sc.Wait(ctx); err != nil {
					b.Fatal(err)
				}
				_ = sc.Close()
			}
		})
	}
}

func BenchmarkVulkanV045_MatMulBiasGELU(b *testing.B) {
	dev, _ := requireVulkanDevice(b)
	ctx := context.Background()
	const M, K, N int64 = 2501, 384, 1536

	modes := []struct {
		name          string
		aDT, bDT, cDT DType
	}{
		{"FP32", Float32, Float32, Float32},
		{"W16A32", Float32, Float16, Float32},
		{"FP16", Float16, Float16, Float16},
	}

	for _, md := range modes {
		b.Run(md.name+"/Unfused", func(b *testing.B) {
			a := requireTypedTensorVulkan(b, dev, md.aDT, M, K)
			defer func() { _ = a.Close() }()
			w := requireTypedTensorVulkan(b, dev, md.bDT, N, K)
			defer func() { _ = w.Close() }()
			bias := requireTypedTensorVulkan(b, dev, md.cDT, N)
			defer func() { _ = bias.Close() }()
			tmp := requireTypedTensorVulkan(b, dev, md.cDT, M, N)
			defer func() { _ = tmp.Close() }()
			out := requireTypedTensorVulkan(b, dev, md.cDT, M, N)
			defer func() { _ = out.Close() }()
			sc0 := requireScopeTB(b, dev)
			_ = sc0.Fill(a, 0.1)
			_ = sc0.Fill(w, 0.05)
			_ = sc0.Fill(bias, 0.01)
			_ = sc0.Submit(ctx)
			_ = sc0.Wait(ctx)
			_ = sc0.Close()

			b.ResetTimer()
			for b.Loop() {
				sc := requireScopeTB(b, dev)
				if err := sc.MatMulRightTranspose(a, w, tmp); err != nil {
					b.Fatal(err)
				}
				if err := sc.AddRowVector(tmp, bias); err != nil {
					b.Fatal(err)
				}
				if err := sc.GELU(tmp, out); err != nil {
					b.Fatal(err)
				}
				if err := sc.Submit(ctx); err != nil {
					b.Fatal(err)
				}
				if err := sc.Wait(ctx); err != nil {
					b.Fatal(err)
				}
				_ = sc.Close()
			}
		})

		b.Run(md.name+"/Fused", func(b *testing.B) {
			a := requireTypedTensorVulkan(b, dev, md.aDT, M, K)
			defer func() { _ = a.Close() }()
			w := requireTypedTensorVulkan(b, dev, md.bDT, N, K)
			defer func() { _ = w.Close() }()
			bias := requireTypedTensorVulkan(b, dev, md.cDT, N)
			defer func() { _ = bias.Close() }()
			out := requireTypedTensorVulkan(b, dev, md.cDT, M, N)
			defer func() { _ = out.Close() }()
			sc0 := requireScopeTB(b, dev)
			_ = sc0.Fill(a, 0.1)
			_ = sc0.Fill(w, 0.05)
			_ = sc0.Fill(bias, 0.01)
			_ = sc0.Submit(ctx)
			_ = sc0.Wait(ctx)
			_ = sc0.Close()

			b.ResetTimer()
			for b.Loop() {
				sc := requireScopeTB(b, dev)
				if err := sc.MatMulRightTransposeBiasAct(a, w, bias, out, MatMulActivationGELU); err != nil {
					b.Fatal(err)
				}
				if err := sc.Submit(ctx); err != nil {
					b.Fatal(err)
				}
				if err := sc.Wait(ctx); err != nil {
					b.Fatal(err)
				}
				_ = sc.Close()
			}
		})
	}
}

func BenchmarkVulkanV045_AddLayerNorm(b *testing.B) {
	dev, _ := requireVulkanDevice(b)
	ctx := context.Background()
	const rows, width int64 = 2501, 384

	res := requireTypedTensorTB(b, dev, Float32, rows, width)
	defer func() { _ = res.Close() }()
	x := requireTypedTensorTB(b, dev, Float32, rows, width)
	defer func() { _ = x.Close() }()
	w := requireTypedTensorTB(b, dev, Float32, width)
	defer func() { _ = w.Close() }()
	bias := requireTypedTensorTB(b, dev, Float32, width)
	defer func() { _ = bias.Close() }()
	sum := requireTypedTensorTB(b, dev, Float32, rows, width)
	defer func() { _ = sum.Close() }()
	out := requireTypedTensorTB(b, dev, Float32, rows, width)
	defer func() { _ = out.Close() }()

	sc0 := requireScopeTB(b, dev)
	_ = sc0.Fill(res, 0.2)
	_ = sc0.Fill(x, 0.1)
	_ = sc0.Fill(w, 1.0)
	_ = sc0.Fill(bias, 0.0)
	_ = sc0.Submit(ctx)
	_ = sc0.Wait(ctx)
	_ = sc0.Close()

	b.Run("Unfused", func(b *testing.B) {
		b.ResetTimer()
		for b.Loop() {
			sc := requireScopeTB(b, dev)
			if err := sc.Add(res, x, sum); err != nil {
				b.Fatal(err)
			}
			if err := sc.LayerNorm(sum, w, bias, out, 1e-6); err != nil {
				b.Fatal(err)
			}
			if err := sc.Submit(ctx); err != nil {
				b.Fatal(err)
			}
			if err := sc.Wait(ctx); err != nil {
				b.Fatal(err)
			}
			_ = sc.Close()
		}
	})

	b.Run("Fused_WithResOut", func(b *testing.B) {
		b.ResetTimer()
		for b.Loop() {
			sc := requireScopeTB(b, dev)
			if err := sc.AddLayerNorm(sum, out, res, x, w, bias, 1e-6); err != nil {
				b.Fatal(err)
			}
			if err := sc.Submit(ctx); err != nil {
				b.Fatal(err)
			}
			if err := sc.Wait(ctx); err != nil {
				b.Fatal(err)
			}
			_ = sc.Close()
		}
	})

	b.Run("Fused_NoResOut", func(b *testing.B) {
		b.ResetTimer()
		for b.Loop() {
			sc := requireScopeTB(b, dev)
			if err := sc.AddLayerNorm(nil, out, res, x, w, bias, 1e-6); err != nil {
				b.Fatal(err)
			}
			if err := sc.Submit(ctx); err != nil {
				b.Fatal(err)
			}
			if err := sc.Wait(ctx); err != nil {
				b.Fatal(err)
			}
			_ = sc.Close()
		}
	})
}

func BenchmarkVulkanV045_BatchedMatMul_CoopMat(b *testing.B) {
	dev, _ := requireVulkanDevice(b)
	ctx := context.Background()
	const B, M, K, N int64 = 8, 300, 256, 256

	for _, md := range []struct {
		name          string
		aDT, bDT, cDT DType
	}{
		{"FP16", Float16, Float16, Float16},
		{"W16A32", Float32, Float16, Float32},
	} {
		b.Run(md.name, func(b *testing.B) {
			a := requireTypedTensorVulkan(b, dev, md.aDT, B, M, K)
			defer func() { _ = a.Close() }()
			w := requireTypedTensorVulkan(b, dev, md.bDT, B, N, K)
			defer func() { _ = w.Close() }()
			c := requireTypedTensorVulkan(b, dev, md.cDT, B, M, N)
			defer func() { _ = c.Close() }()
			sc0 := requireScopeTB(b, dev)
			_ = sc0.Fill(a, 0.1)
			_ = sc0.Fill(w, 0.05)
			_ = sc0.Submit(ctx)
			_ = sc0.Wait(ctx)
			_ = sc0.Close()

			b.ResetTimer()
			for b.Loop() {
				sc := requireScopeTB(b, dev)
				if err := sc.BatchedMatMulRightTranspose(a, w, c); err != nil {
					b.Fatal(err)
				}
				if err := sc.Submit(ctx); err != nil {
					b.Fatal(err)
				}
				if err := sc.Wait(ctx); err != nil {
					b.Fatal(err)
				}
				_ = sc.Close()
			}
		})
	}
}

// TestVulkanV045_Sim5StageViT384Pipeline benchmarks a 5-stage ViT-384 simulated
// pipeline (1x S=2501 + 6x S=626, C=384, H=6, D=64, MLP=1536) at w=4 concurrent
// workers comparing Unfused (v0.44 ops) vs Fused (v0.45 MatMulBiasAct + AddLayerNorm).
// Gated behind GOPHERML_BENCH_VIT384=1 so default unit test runs stay fast.
func TestVulkanV045_Sim5StageViT384Pipeline(t *testing.T) {
	if os.Getenv("GOPHERML_BENCH_VIT384") != "1" {
		t.Skip("set GOPHERML_BENCH_VIT384=1 to run 5-stage ViT-384 pipeline benchmark")
	}
	dev, _ := requireVulkanDevice(t)
	ctx := context.Background()

	const (
		C   int64 = 384
		H   int64 = 6
		D   int64 = 64
		MLP int64 = 1536
		W         = 4
		IT        = 12
	)
	seqs := []int64{2501, 626, 626, 626, 626, 626, 626}

	for _, md := range []struct {
		name          string
		aDT, wDT, cDT DType
	}{
		{"FP32", Float32, Float32, Float32},
		{"W16A32", Float32, Float16, Float32},
		{"FP16", Float16, Float16, Float16},
	} {
		// Shared immutable weights
		wQKV := requireTypedTensorVulkan(t, dev, md.wDT, 3*C, C)
		bQKV := requireTypedTensorVulkan(t, dev, md.cDT, 3*C)
		wOut := requireTypedTensorVulkan(t, dev, md.wDT, C, C)
		bOut := requireTypedTensorVulkan(t, dev, md.cDT, C)
		wUp := requireTypedTensorVulkan(t, dev, md.wDT, MLP, C)
		bUp := requireTypedTensorVulkan(t, dev, md.cDT, MLP)
		wDn := requireTypedTensorVulkan(t, dev, md.wDT, C, MLP)
		bDn := requireTypedTensorVulkan(t, dev, md.cDT, C)
		lnW := requireTypedTensorVulkan(t, dev, Float32, C)
		lnB := requireTypedTensorVulkan(t, dev, Float32, C)

		scInit := requireScopeTB(t, dev)
		for _, ten := range []*Tensor{wQKV, bQKV, wOut, bOut, wUp, bUp, wDn, bDn, lnW, lnB} {
			_ = scInit.Fill(ten, 0.02)
		}
		requireError(t, scInit.Submit(ctx), nil)
		requireError(t, scInit.Wait(ctx), nil)
		_ = scInit.Close()

		type workerBufs struct {
			x, res, norm, qkv, q, k, v, attn, proj, up, act, dn *Tensor
		}
		makeStageBufs := func(s int64) workerBufs {
			wb := workerBufs{
				x:    requireTypedTensorVulkan(t, dev, md.aDT, s, C),
				res:  requireTypedTensorVulkan(t, dev, md.aDT, s, C),
				norm: requireTypedTensorVulkan(t, dev, md.aDT, s, C),
				qkv:  requireTypedTensorVulkan(t, dev, md.cDT, s, 3*C),
				q:    requireTypedTensorVulkan(t, dev, md.aDT, 1, H, s, D),
				k:    requireTypedTensorVulkan(t, dev, md.aDT, 1, H, s, D),
				v:    requireTypedTensorVulkan(t, dev, md.aDT, 1, H, s, D),
				attn: requireTypedTensorVulkan(t, dev, md.aDT, 1, H, s, D),
				proj: requireTypedTensorVulkan(t, dev, md.cDT, s, C),
				up:   requireTypedTensorVulkan(t, dev, md.cDT, s, MLP),
				act:  requireTypedTensorVulkan(t, dev, md.cDT, s, MLP),
				dn:   requireTypedTensorVulkan(t, dev, md.cDT, s, C),
			}
			sc0 := requireScopeTB(t, dev)
			_ = sc0.Fill(wb.x, 0.1)
			_ = sc0.Fill(wb.res, 0.1)
			_ = sc0.Fill(wb.q, 0.1)
			_ = sc0.Fill(wb.k, 0.1)
			_ = sc0.Fill(wb.v, 0.1)
			_ = sc0.Submit(ctx)
			_ = sc0.Wait(ctx)
			_ = sc0.Close()
			return wb
		}
		closeBufs := func(wb workerBufs) {
			for _, ten := range []*Tensor{wb.x, wb.res, wb.norm, wb.qkv, wb.q, wb.k, wb.v, wb.attn, wb.proj, wb.up, wb.act, wb.dn} {
				_ = ten.Close()
			}
		}

		// Each worker owns 2 buffer sets: S=2501 and S=626 (reused across the 6 S=626 stages).
		workers2501 := make([]workerBufs, W)
		workers626 := make([]workerBufs, W)
		for w := range W {
			workers2501[w] = makeStageBufs(2501)
			workers626[w] = makeStageBufs(626)
		}

		scale := float32(1.0 / math.Sqrt(float64(D)))
		runPipeline := func(fused bool) float64 {
			execOne := func(wIdx int) error {
				sc := requireScopeTB(t, dev)
				defer func() { _ = sc.Close() }()
				for _, s := range seqs {
					wb := workers626[wIdx]
					if s == 2501 {
						wb = workers2501[wIdx]
					}
					if fused {
						if err := sc.MatMulRightTransposeBiasAct(wb.x, wQKV, bQKV, wb.qkv, MatMulActivationNone); err != nil {
							return err
						}
						if err := sc.ScaledDotProductAttention(wb.q, wb.k, wb.v, nil, wb.attn, scale); err != nil {
							return err
						}
						if err := sc.MatMulRightTransposeBiasAct(wb.x, wOut, bOut, wb.proj, MatMulActivationNone); err != nil {
							return err
						}
						if err := sc.AddLayerNorm(wb.res, wb.norm, wb.x, wb.proj, lnW, lnB, 1e-6); err != nil {
							return err
						}
						if err := sc.MatMulRightTransposeBiasAct(wb.norm, wUp, bUp, wb.act, MatMulActivationGELU); err != nil {
							return err
						}
						if err := sc.MatMulRightTransposeBiasAct(wb.act, wDn, bDn, wb.dn, MatMulActivationNone); err != nil {
							return err
						}
						if err := sc.AddLayerNorm(wb.res, wb.norm, wb.res, wb.dn, lnW, lnB, 1e-6); err != nil {
							return err
						}
					} else {
						if err := sc.MatMulRightTranspose(wb.x, wQKV, wb.qkv); err != nil {
							return err
						}
						if err := sc.AddRowVector(wb.qkv, bQKV); err != nil {
							return err
						}
						if err := sc.ScaledDotProductAttention(wb.q, wb.k, wb.v, nil, wb.attn, scale); err != nil {
							return err
						}
						if err := sc.MatMulRightTranspose(wb.x, wOut, wb.proj); err != nil {
							return err
						}
						if err := sc.AddRowVector(wb.proj, bOut); err != nil {
							return err
						}
						if err := sc.Add(wb.x, wb.proj, wb.res); err != nil {
							return err
						}
						if err := sc.LayerNorm(wb.res, lnW, lnB, wb.norm, 1e-6); err != nil {
							return err
						}
						if err := sc.MatMulRightTranspose(wb.norm, wUp, wb.up); err != nil {
							return err
						}
						if err := sc.AddRowVector(wb.up, bUp); err != nil {
							return err
						}
						if err := sc.GELU(wb.up, wb.act); err != nil {
							return err
						}
						if err := sc.MatMulRightTranspose(wb.act, wDn, wb.dn); err != nil {
							return err
						}
						if err := sc.AddRowVector(wb.dn, bDn); err != nil {
							return err
						}
						if err := sc.Add(wb.res, wb.dn, wb.x); err != nil {
							return err
						}
						if err := sc.LayerNorm(wb.x, lnW, lnB, wb.norm, 1e-6); err != nil {
							return err
						}
					}
				}
				if err := sc.Submit(ctx); err != nil {
					return err
				}
				return sc.Wait(ctx)
			}

			// Warmup
			for w := range W {
				requireError(t, execOne(w), nil)
			}
			t0 := time.Now()
			var wg sync.WaitGroup
			errCh := make(chan error, W)
			for w := range W {
				wg.Add(1)
				go func(idx int) {
					defer wg.Done()
					for range IT {
						if err := execOne(idx); err != nil {
							errCh <- err
							return
						}
					}
				}(w)
			}
			wg.Wait()
			elapsed := time.Since(t0)
			close(errCh)
			for err := range errCh {
				t.Fatal(err)
			}
			return float64(W*IT) / elapsed.Seconds()
		}

		unfusedFPS := runPipeline(false)
		fusedFPS := runPipeline(true)
		t.Logf("SIM_5STAGE_VIT384 mode=%s w=%d unfused_fps=%.2f fused_fps=%.2f speedup=%.2fx",
			md.name, W, unfusedFPS, fusedFPS, fusedFPS/unfusedFPS)

		for w := range W {
			closeBufs(workers2501[w])
			closeBufs(workers626[w])
		}
		for _, ten := range []*Tensor{wQKV, bQKV, wOut, bOut, wUp, bUp, wDn, bDn, lnW, lnB} {
			_ = ten.Close()
		}
	}
}
