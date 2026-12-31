//go:build cgo && vulkan && !purego && (linux || darwin)

package gpu

import (
	"context"
	"fmt"
	"math"
	"os"
	"testing"
	"time"
)

func TestVulkanV046FusionsParity(t *testing.T) {
	dev, _ := requireVulkanDevice(t)
	ctx := context.Background()

	// 1. MatMulBiasAct SiLU across all dtypes & shapes (including Tier-B CoopMat v4)
	t.Run("MatMulBiasAct_SiLU", func(t *testing.T) {
		for _, sh := range []struct {
			name    string
			m, n, k int
		}{
			{"small_odd", 7, 19, 13},
			{"aligned_64", 64, 128, 64},
		} {
			aVals := makeSeqFloat32(sh.m * sh.k)
			bVals := makeSeqFloat32(sh.k * sh.n)
			biasVals := makeSeqFloat32(sh.n)
			for _, dt := range []struct {
				name          string
				aDT, bDT, cDT DType
				tol           float64
			}{
				{"f32", Float32, Float32, Float32, 1e-4},
				{"w16a32", Float32, Float16, Float32, 5e-3},
				{"f16", Float16, Float16, Float16, 1.5e-2},
			} {
				a := requireTypedTensorVulkan(t, dev, dt.aDT, int64(sh.m), int64(sh.k))
				b := requireTypedTensorVulkan(t, dev, dt.bDT, int64(sh.k), int64(sh.n))
				bias := requireTypedTensorVulkan(t, dev, dt.cDT, int64(sh.n))
				dst := requireTypedTensorVulkan(t, dev, dt.cDT, int64(sh.m), int64(sh.n))
				uploadTyped(t, a, aVals)
				uploadTyped(t, b, bVals)
				uploadTyped(t, bias, biasVals)
				sc, err := dev.NewScope()
				requireError(t, err, nil)
				requireError(t, sc.MatMulBiasAct(a, b, bias, dst, MatMulActivationSiLU), nil)
				requireError(t, sc.Submit(ctx), nil)
				requireError(t, sc.Wait(ctx), nil)
				got := downloadTyped(t, dst)
				for i := range sh.m {
					for j := range sh.n {
						sum := float64(biasVals[j])
						for kk := range sh.k {
							sum += float64(aVals[i*sh.k+kk]) * float64(bVals[kk*sh.n+j])
						}
						want := sum / (1.0 + math.Exp(-sum))
						if diff := math.Abs(float64(got[i*sh.n+j]) - want); diff > dt.tol {
							t.Fatalf("%s/%s [%d,%d]: got=%g want=%g diff=%g", sh.name, dt.name, i, j, got[i*sh.n+j], want, diff)
						}
					}
				}
				_ = sc.Close()
				_ = a.Close()
				_ = b.Close()
				_ = bias.Close()
				_ = dst.Close()
			}
		}
	})

	// 2. BatchedMatMulBiasAct (NN & NT, F32/W16A32/F16, all activations)
	t.Run("BatchedMatMulBiasAct", func(t *testing.T) {
		B, M, N, K := 2, 16, 32, 32
		aVals := makeSeqFloat32(B * M * K)
		bVals := makeSeqFloat32(B * K * N)
		bNTVals := make([]float32, B*N*K)
		for b := range B {
			for k := range K {
				for n := range N {
					bNTVals[(b*N+n)*K+k] = bVals[(b*K+k)*N+n]
				}
			}
		}
		biasVals := makeSeqFloat32(N)
		for _, dt := range []struct {
			name          string
			aDT, bDT, cDT DType
			tol           float64
		}{
			{"f32", Float32, Float32, Float32, 1e-4},
			{"w16a32", Float32, Float16, Float32, 5e-3},
			{"f16", Float16, Float16, Float16, 1.5e-2},
		} {
			for _, act := range []MatMulActivation{MatMulActivationNone, MatMulActivationGELU, MatMulActivationReLU, MatMulActivationGELUTanh, MatMulActivationSiLU} {
				a := requireTypedTensorVulkan(t, dev, dt.aDT, int64(B), int64(M), int64(K))
				bT := requireTypedTensorVulkan(t, dev, dt.bDT, int64(B), int64(K), int64(N))
				bNT := requireTypedTensorVulkan(t, dev, dt.bDT, int64(B), int64(N), int64(K))
				bias := requireTypedTensorVulkan(t, dev, dt.cDT, int64(N))
				dstNN := requireTypedTensorVulkan(t, dev, dt.cDT, int64(B), int64(M), int64(N))
				dstNT := requireTypedTensorVulkan(t, dev, dt.cDT, int64(B), int64(M), int64(N))
				uploadTyped(t, a, aVals)
				uploadTyped(t, bT, bVals)
				uploadTyped(t, bNT, bNTVals)
				uploadTyped(t, bias, biasVals)
				sc, err := dev.NewScope()
				requireError(t, err, nil)
				requireError(t, sc.BatchedMatMulBiasAct(a, bT, bias, dstNN, act), nil)
				requireError(t, sc.BatchedMatMulRightTransposeBiasAct(a, bNT, bias, dstNT, act), nil)
				requireError(t, sc.Submit(ctx), nil)
				requireError(t, sc.Wait(ctx), nil)
				gNN := downloadTyped(t, dstNN)
				gNT := downloadTyped(t, dstNT)
				for b := range B {
					for i := range M {
						for j := range N {
							sum := float64(biasVals[j])
							for kk := range K {
								sum += float64(aVals[(b*M+i)*K+kk]) * float64(bVals[(b*K+kk)*N+j])
							}
							want := fakeMatMulAct(sum, act)
							idx := (b*M+i)*N + j
							if diff := math.Abs(float64(gNN[idx]) - want); diff > dt.tol {
								t.Fatalf("BMM NN %s act=%d [%d]: got=%g want=%g diff=%g", dt.name, act, idx, gNN[idx], want, diff)
							}
							if diff := math.Abs(float64(gNT[idx]) - want); diff > dt.tol {
								t.Fatalf("BMM NT %s act=%d [%d]: got=%g want=%g diff=%g", dt.name, act, idx, gNT[idx], want, diff)
							}
						}
					}
				}
				_ = sc.Close()
				_ = a.Close()
				_ = bT.Close()
				_ = bNT.Close()
				_ = bias.Close()
				_ = dstNN.Close()
				_ = dstNT.Close()
			}
		}
	})

	// 3. Conv2DActivationGELU (F32, W16A32, F16)
	t.Run("Conv2D_GELU", func(t *testing.T) {
		inVals := makeSeqFloat32(1 * 8 * 8 * 8)
		wVals := makeSeqFloat32(16 * 8 * 3 * 3)
		bVals := makeSeqFloat32(16)
		cfgNone := Conv2DConfig{Strides: [2]int64{1, 1}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}, Groups: 1}
		cfgGELU := cfgNone
		cfgGELU.Activation = Conv2DActivationGELU
		for _, tc := range []struct {
			name      string
			inDT, wDT DType
			tol       float64
		}{
			{"f32", Float32, Float32, 1e-4},
			{"w16a32", Float32, Float16, 5e-3},
			{"f16", Float16, Float16, 1.5e-2},
		} {
			in := requireTypedTensorVulkan(t, dev, tc.inDT, 1, 8, 8, 8)
			w := requireTypedTensorVulkan(t, dev, tc.wDT, 16, 8, 3, 3)
			b := requireTypedTensorVulkan(t, dev, tc.inDT, 16)
			refConv := requireTypedTensorVulkan(t, dev, tc.inDT, 1, 16, 8, 8)
			refGELU := requireTypedTensorVulkan(t, dev, tc.inDT, 1, 16, 8, 8)
			fused := requireTypedTensorVulkan(t, dev, tc.inDT, 1, 16, 8, 8)
			uploadTyped(t, in, inVals)
			uploadTyped(t, w, wVals)
			uploadTyped(t, b, bVals)
			sc, err := dev.NewScope()
			requireError(t, err, nil)
			requireError(t, sc.Conv2D(in, w, b, refConv, cfgNone), nil)
			requireError(t, sc.GELU(refConv, refGELU), nil)
			requireError(t, sc.Conv2D(in, w, b, fused, cfgGELU), nil)
			requireError(t, sc.Submit(ctx), nil)
			requireError(t, sc.Wait(ctx), nil)
			got := downloadTyped(t, fused)
			want := downloadTyped(t, refGELU)
			for i := range got {
				if diff := math.Abs(float64(got[i] - want[i])); diff > tc.tol {
					t.Fatalf("Conv2D_GELU %s [%d]: got=%g want=%g diff=%g", tc.name, i, got[i], want[i], diff)
				}
			}
			_ = sc.Close()
			_ = in.Close()
			_ = w.Close()
			_ = b.Close()
			_ = refConv.Close()
			_ = refGELU.Close()
			_ = fused.Close()
		}
	})

	// 4. ChannelScaleResidualAdd & ChannelScaleAddLayerNorm (vec4 & scalar, in-place & out-of-place, F32/F16/mixed)
	t.Run("LayerScale_ResidualAdd_And_AddLayerNorm", func(t *testing.T) {
		for _, tc := range []struct {
			rows, width int
			ioDT, pDT   DType
			tol         float64
		}{
			{4, 384, Float32, Float32, 1e-4},
			{4, 384, Float16, Float32, 1e-2},
			{4, 384, Float16, Float16, 1e-2},
			{2, 600, Float32, Float32, 1e-4}, // width > 512 path
			{3, 19, Float32, Float32, 1e-4},  // non-vec4 path
			{3, 19, Float16, Float32, 1e-2},  // non-vec4 F16 mixed path
		} {
			n := tc.rows * tc.width
			resVals := makeSeqFloat32(n)
			xVals := makeSeqFloat32(n)
			scVals := makeSeqFloat32(tc.width)
			wVals := makeSeqFloat32(tc.width)
			bVals := makeSeqFloat32(tc.width)

			res := requireTypedTensorVulkan(t, dev, tc.ioDT, int64(tc.rows), int64(tc.width))
			resInPlace := requireTypedTensorVulkan(t, dev, tc.ioDT, int64(tc.rows), int64(tc.width))
			x := requireTypedTensorVulkan(t, dev, tc.ioDT, int64(tc.rows), int64(tc.width))
			scale := requireTypedTensorVulkan(t, dev, tc.pDT, int64(tc.width))
			weight := requireTypedTensorVulkan(t, dev, tc.pDT, int64(tc.width))
			bias := requireTypedTensorVulkan(t, dev, tc.pDT, int64(tc.width))
			csAddOut := requireTypedTensorVulkan(t, dev, tc.ioDT, int64(tc.rows), int64(tc.width))
			refLN := requireTypedTensorVulkan(t, dev, tc.ioDT, int64(tc.rows), int64(tc.width))
			resOut := requireTypedTensorVulkan(t, dev, tc.ioDT, int64(tc.rows), int64(tc.width))
			normOut := requireTypedTensorVulkan(t, dev, tc.ioDT, int64(tc.rows), int64(tc.width))
			normOutNoRes := requireTypedTensorVulkan(t, dev, tc.ioDT, int64(tc.rows), int64(tc.width))
			normOutInPlace := requireTypedTensorVulkan(t, dev, tc.ioDT, int64(tc.rows), int64(tc.width))
			uploadTyped(t, res, resVals)
			uploadTyped(t, resInPlace, resVals)
			uploadTyped(t, x, xVals)
			uploadTyped(t, scale, scVals)
			uploadTyped(t, weight, wVals)
			uploadTyped(t, bias, bVals)

			sc, err := dev.NewScope()
			requireError(t, err, nil)
			requireError(t, sc.ChannelScaleResidualAdd(res, x, scale, csAddOut), nil)
			requireError(t, sc.LayerNorm(csAddOut, weight, bias, refLN, 1e-5), nil)
			requireError(t, sc.ChannelScaleAddLayerNorm(resOut, normOut, res, x, scale, weight, bias, 1e-5), nil)
			requireError(t, sc.ChannelScaleAddLayerNorm(nil, normOutNoRes, res, x, scale, weight, bias, 1e-5), nil)
			requireError(t, sc.ChannelScaleAddLayerNorm(resInPlace, normOutInPlace, resInPlace, x, scale, weight, bias, 1e-5), nil)
			requireError(t, sc.Submit(ctx), nil)
			requireError(t, sc.Wait(ctx), nil)

			wantAdd := downloadTyped(t, csAddOut)
			wantLN := downloadTyped(t, refLN)
			gotRes := downloadTyped(t, resOut)
			gotResIP := downloadTyped(t, resInPlace)
			gotLN := downloadTyped(t, normOut)
			gotLNNoRes := downloadTyped(t, normOutNoRes)
			gotLNIP := downloadTyped(t, normOutInPlace)
			for i := range wantLN {
				if diff := math.Abs(float64(gotRes[i] - wantAdd[i])); diff > tc.tol {
					t.Fatalf("CSResOut %dx%d %s/%s [%d]: got=%g want=%g", tc.rows, tc.width, tc.ioDT, tc.pDT, i, gotRes[i], wantAdd[i])
				}
				if diff := math.Abs(float64(gotResIP[i] - wantAdd[i])); diff > tc.tol {
					t.Fatalf("CSResIP %dx%d %s/%s [%d]: got=%g want=%g", tc.rows, tc.width, tc.ioDT, tc.pDT, i, gotResIP[i], wantAdd[i])
				}
				if diff := math.Abs(float64(gotLN[i] - wantLN[i])); diff > tc.tol {
					t.Fatalf("CSLN %dx%d %s/%s [%d]: got=%g want=%g", tc.rows, tc.width, tc.ioDT, tc.pDT, i, gotLN[i], wantLN[i])
				}
				if diff := math.Abs(float64(gotLNNoRes[i] - wantLN[i])); diff > tc.tol {
					t.Fatalf("CSLNNoRes %dx%d %s/%s [%d]: got=%g want=%g", tc.rows, tc.width, tc.ioDT, tc.pDT, i, gotLNNoRes[i], wantLN[i])
				}
				if diff := math.Abs(float64(gotLNIP[i] - wantLN[i])); diff > tc.tol {
					t.Fatalf("CSLNIP %dx%d %s/%s [%d]: got=%g want=%g", tc.rows, tc.width, tc.ioDT, tc.pDT, i, gotLNIP[i], wantLN[i])
				}
			}
			_ = sc.Close()
			_ = res.Close()
			_ = resInPlace.Close()
			_ = x.Close()
			_ = scale.Close()
			_ = weight.Close()
			_ = bias.Close()
			_ = csAddOut.Close()
			_ = refLN.Close()
			_ = resOut.Close()
			_ = normOut.Close()
			_ = normOutNoRes.Close()
			_ = normOutInPlace.Close()
		}
	})

	// 5. SplitQKVTranspose4D + ScaledDotProductAttentionTransposeOut (D=32, 64, 128, and odd D=10)
	t.Run("SplitQKV_And_SDPATransposeOut", func(t *testing.T) {
		for _, cfg := range []struct {
			B, S, H, D int
			dt         DType
			tol        float64
		}{
			{4, 33, 6, 64, Float32, 1e-4},
			{4, 33, 6, 64, Float16, 5e-3},
			{1, 35, 8, 32, Float32, 1e-4},
			{1, 35, 8, 32, Float16, 5e-3},
			{1, 20, 4, 128, Float32, 1e-4},
			{1, 20, 4, 128, Float16, 5e-3},
			{2, 11, 3, 10, Float32, 1e-4}, // non-vec4 D=10
		} {
			qkvVals := makeSeqFloat32(cfg.B * cfg.S * 3 * cfg.H * cfg.D)
			biasVals := makeSeqFloat32(3 * cfg.H * cfg.D)
			qkv := requireTypedTensorVulkan(t, dev, cfg.dt, int64(cfg.B), int64(cfg.S), int64(3*cfg.H*cfg.D))
			bias := requireTypedTensorVulkan(t, dev, cfg.dt, int64(3*cfg.H*cfg.D))
			q := requireTypedTensorVulkan(t, dev, cfg.dt, int64(cfg.B), int64(cfg.H), int64(cfg.S), int64(cfg.D))
			k := requireTypedTensorVulkan(t, dev, cfg.dt, int64(cfg.B), int64(cfg.H), int64(cfg.S), int64(cfg.D))
			v := requireTypedTensorVulkan(t, dev, cfg.dt, int64(cfg.B), int64(cfg.H), int64(cfg.S), int64(cfg.D))
			sdpaStd := requireTypedTensorVulkan(t, dev, cfg.dt, int64(cfg.B), int64(cfg.H), int64(cfg.S), int64(cfg.D))
			sdpaTrRef := requireTypedTensorVulkan(t, dev, cfg.dt, int64(cfg.B), int64(cfg.S), int64(cfg.H), int64(cfg.D))
			sdpaTrFused := requireTypedTensorVulkan(t, dev, cfg.dt, int64(cfg.B), int64(cfg.S), int64(cfg.H*cfg.D))
			uploadTyped(t, qkv, qkvVals)
			uploadTyped(t, bias, biasVals)

			sc, err := dev.NewScope()
			requireError(t, err, nil)
			requireError(t, sc.SplitQKVTranspose4D(qkv, bias, q, k, v, cfg.H), nil)
			scale := float32(1.0 / math.Sqrt(float64(cfg.D)))
			requireError(t, sc.ScaledDotProductAttention(q, k, v, nil, sdpaStd, scale), nil)
			requireError(t, sc.Transpose(sdpaStd, sdpaTrRef, []int{0, 2, 1, 3}), nil)
			requireError(t, sc.ScaledDotProductAttentionTransposeOut(q, k, v, nil, sdpaTrFused, scale), nil)
			requireError(t, sc.Submit(ctx), nil)
			requireError(t, sc.Wait(ctx), nil)

			// Verify Q against CPU unpack
			gotQ := downloadTyped(t, q)
			HD := cfg.H * cfg.D
			for b := range cfg.B {
				for h := range cfg.H {
					for s := range cfg.S {
						for d := range cfg.D {
							want := qkvVals[(b*cfg.S+s)*3*HD+h*cfg.D+d] + biasVals[h*cfg.D+d]
							got := gotQ[((b*cfg.H+h)*cfg.S+s)*cfg.D+d]
							if diff := math.Abs(float64(got - want)); diff > cfg.tol {
								t.Fatalf("SplitQKV %s D=%d [%d,%d,%d,%d]: got=%g want=%g", cfg.dt, cfg.D, b, h, s, d, got, want)
							}
						}
					}
				}
			}
			gotOut := downloadTyped(t, sdpaTrFused)
			wantOut := downloadTyped(t, sdpaTrRef)
			for i := range gotOut {
				if diff := math.Abs(float64(gotOut[i] - wantOut[i])); diff > cfg.tol {
					t.Fatalf("SDPATransposeOut %s D=%d [%d]: got=%g want=%g diff=%g", cfg.dt, cfg.D, i, gotOut[i], wantOut[i], diff)
				}
			}
			_ = sc.Close()
			_ = qkv.Close()
			_ = bias.Close()
			_ = q.Close()
			_ = k.Close()
			_ = v.Close()
			_ = sdpaStd.Close()
			_ = sdpaTrRef.Close()
			_ = sdpaTrFused.Close()
		}
	})

	// 6. GridSample2DWeightedReduce & InverseSigmoidAddSigmoid
	t.Run("GridSample2DWeightedReduce_And_InvSigmoidAddSigmoid", func(t *testing.T) {
		N, C, H, W, Q, P := 16, 16, 18, 18, 30, 2
		inVals := makeSeqFloat32(N * C * H * W)
		rawGrid := make([]float32, N*Q*P*2)
		normGrid := make([]float32, N*Q*P*2)
		for i := range rawGrid {
			rawGrid[i] = float32((i*13)%97) / 96.0
			normGrid[i] = 2.0*rawGrid[i] - 1.0
		}
		wVals := make([]float32, N*Q*P)
		for i := range wVals {
			wVals[i] = 0.25 + 0.5*float32(i%2)
		}
		for _, dt := range []DType{Float32, Float16} {
			in := requireTypedTensorVulkan(t, dev, dt, int64(N), int64(C), int64(H), int64(W))
			gRaw := requireTypedTensorVulkan(t, dev, dt, int64(N), int64(Q), int64(P), 2)
			gNorm := requireTypedTensorVulkan(t, dev, dt, int64(N), int64(Q), int64(P), 2)
			wt := requireTypedTensorVulkan(t, dev, dt, int64(N), 1, int64(Q), int64(P))
			sampled := requireTypedTensorVulkan(t, dev, dt, int64(N), int64(C), int64(Q), int64(P))
			weighted := requireTypedTensorVulkan(t, dev, dt, int64(N), int64(C), int64(Q), int64(P))
			ref := requireTypedTensorVulkan(t, dev, dt, int64(N), int64(C), int64(Q))
			fused := requireTypedTensorVulkan(t, dev, dt, int64(N), int64(C), int64(Q))
			fusedT := requireTypedTensorVulkan(t, dev, dt, 1, int64(Q), int64(N*C))
			uploadTyped(t, in, inVals)
			uploadTyped(t, gRaw, rawGrid)
			uploadTyped(t, gNorm, normGrid)
			uploadTyped(t, wt, wVals)

			sc, err := dev.NewScope()
			requireError(t, err, nil)
			requireError(t, sc.GridSample2D(in, gNorm, sampled, GridSampleBilinear, GridSamplePadZeros, false), nil)
			requireError(t, sc.MulBroadcast(sampled, wt, weighted), nil)
			requireError(t, sc.ReduceSum(weighted, ref, 3), nil)
			requireError(t, sc.GridSample2DWeightedReduce(in, gRaw, wt, fused, GridSampleBilinear, GridSamplePadZeros, false, 2.0, -1.0, false), nil)
			requireError(t, sc.GridSample2DWeightedReduce(in, gRaw, wt, fusedT, GridSampleBilinear, GridSamplePadZeros, false, 2.0, -1.0, true), nil)
			requireError(t, sc.Submit(ctx), nil)
			requireError(t, sc.Wait(ctx), nil)

			got := downloadTyped(t, fused)
			gotT := downloadTyped(t, fusedT)
			want := downloadTyped(t, ref)
			tol := 1e-4
			if dt == Float16 {
				tol = 5e-3
			}
			for n := range N {
				for c := range C {
					for q := range Q {
						idx := (n*C+c)*Q + q
						idxT := q*(N*C) + n*C + c
						if diff := math.Abs(float64(got[idx] - want[idx])); diff > tol {
							t.Fatalf("GS2DWReduce %s [%d,%d,%d]: got=%g want=%g diff=%g", dt, n, c, q, got[idx], want[idx], diff)
						}
						if diff := math.Abs(float64(gotT[idxT] - want[idx])); diff > tol {
							t.Fatalf("GS2DWReduceT %s [%d,%d,%d]: got=%g want=%g diff=%g", dt, n, c, q, gotT[idxT], want[idx], diff)
						}
					}
				}
			}
			_ = sc.Close()
			_ = in.Close()
			_ = gRaw.Close()
			_ = gNorm.Close()
			_ = wt.Close()
			_ = sampled.Close()
			_ = weighted.Close()
			_ = ref.Close()
			_ = fused.Close()
			_ = fusedT.Close()
		}

		refVals := []float32{0.00001, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99999, 0.42}
		deltaVals := []float32{0.3, -0.4, 0.1, 0.0, -0.2, 0.5, -0.3, 1.2}
		for _, dt := range []DType{Float32, Float16} {
			ref := requireTypedTensorVulkan(t, dev, dt, 8)
			delta := requireTypedTensorVulkan(t, dev, dt, 8)
			dst := requireTypedTensorVulkan(t, dev, dt, 8)
			uploadTyped(t, ref, refVals)
			uploadTyped(t, delta, deltaVals)
			sc, err := dev.NewScope()
			requireError(t, err, nil)
			requireError(t, sc.InverseSigmoidAddSigmoid(ref, delta, dst, 1e-4), nil)
			requireError(t, sc.Submit(ctx), nil)
			requireError(t, sc.Wait(ctx), nil)
			got := downloadTyped(t, dst)
			tol := 1e-4
			if dt == Float16 {
				tol = 5e-3
			}
			for i := range refVals {
				cl := math.Max(1e-4, math.Min(1.0-1e-4, float64(refVals[i])))
				want := 1.0 / (1.0 + math.Exp(-(math.Log(cl/(1.0-cl)) + float64(deltaVals[i]))))
				if diff := math.Abs(float64(got[i]) - want); diff > tol {
					t.Fatalf("InvSigAddSig %s [%d]: got=%g want=%g diff=%g", dt, i, got[i], want, diff)
				}
			}
			_ = sc.Close()
			_ = ref.Close()
			_ = delta.Close()
			_ = dst.Close()
		}
	})
}

// TestVulkanV046_KernelMicrobenchmarks measures before (unfused) vs after (v0.46.0 fused)
// latencies for W1-W4 kernels when GOPHERML_BENCH_V046=1 is set.
func TestVulkanV046_KernelMicrobenchmarks(t *testing.T) {
	if os.Getenv("GOPHERML_BENCH_V046") != "1" {
		t.Skip("set GOPHERML_BENCH_V046=1 to run v0.46.0 kernel microbenchmarks")
	}
	dev, _ := requireVulkanDevice(t)
	ctx := context.Background()

	benchFn := func(name string, run func(*Scope) error) float64 {
		for range 5 {
			sc, err := dev.NewScope()
			requireError(t, err, nil)
			requireError(t, run(sc), nil)
			requireError(t, sc.Submit(ctx), nil)
			requireError(t, sc.Wait(ctx), nil)
			_ = sc.Close()
		}
		const iters = 20
		t0 := time.Now()
		for range iters {
			sc, err := dev.NewScope()
			requireError(t, err, nil)
			requireError(t, run(sc), nil)
			requireError(t, sc.Submit(ctx), nil)
			requireError(t, sc.Wait(ctx), nil)
			_ = sc.Close()
		}
		ms := float64(time.Since(t0).Microseconds()) / (1000.0 * iters)
		t.Logf("MICROBENCH %-42s %.4f ms", name, ms)
		return ms
	}

	fillAll := func(tensors ...*Tensor) {
		sc, err := dev.NewScope()
		requireError(t, err, nil)
		for _, ten := range tensors {
			requireError(t, sc.Fill(ten, 0.05), nil)
		}
		requireError(t, sc.Submit(ctx), nil)
		requireError(t, sc.Wait(ctx), nil)
		_ = sc.Close()
	}

	// W1: LayerScale + AddLayerNorm [1300 x 384]
	for _, dt := range []DType{Float32, Float16} {
		res := requireTypedTensorVulkan(t, dev, dt, 1300, 384)
		x := requireTypedTensorVulkan(t, dev, dt, 1300, 384)
		scT := requireTypedTensorVulkan(t, dev, Float32, 384)
		wT := requireTypedTensorVulkan(t, dev, Float32, 384)
		bT := requireTypedTensorVulkan(t, dev, Float32, 384)
		scaled := requireTypedTensorVulkan(t, dev, dt, 1300, 384)
		resOut := requireTypedTensorVulkan(t, dev, dt, 1300, 384)
		normOut := requireTypedTensorVulkan(t, dev, dt, 1300, 384)
		scCompat := scT
		if dt == Float16 {
			scCompat = requireTypedTensorVulkan(t, dev, Float16, 384)
		}
		fillAll(res, x, scT, wT, bT, scCompat)
		b0 := benchFn(fmt.Sprintf("W1_LayerScaleAddLN_%s_unfused", dt), func(s *Scope) error {
			if err := s.MulBroadcast(x, scCompat, scaled); err != nil {
				return err
			}
			return s.AddLayerNorm(resOut, normOut, res, scaled, wT, bT, 1e-5)
		})
		b1 := benchFn(fmt.Sprintf("W1_LayerScaleAddLN_%s_fused", dt), func(s *Scope) error {
			return s.ChannelScaleAddLayerNorm(resOut, normOut, res, x, scT, wT, bT, 1e-5)
		})
		t.Logf("SPEEDUP W1_LayerScaleAddLN_%s: %.4f -> %.4f ms (%.2fx)", dt, b0, b1, b0/b1)
		if scCompat != scT {
			_ = scCompat.Close()
		}
		_ = res.Close()
		_ = x.Close()
		_ = scT.Close()
		_ = wT.Close()
		_ = bT.Close()
		_ = scaled.Close()
		_ = resOut.Close()
		_ = normOut.Close()
	}

	// W2: SplitQKVTranspose4D [4, 325, 1152] -> 3 x [4, 6, 325, 64]
	for _, dt := range []DType{Float32, Float16} {
		qkv := requireTypedTensorVulkan(t, dev, dt, 4, 325, 1152)
		bias := requireTypedTensorVulkan(t, dev, dt, 1152)
		q := requireTypedTensorVulkan(t, dev, dt, 4, 6, 325, 64)
		k := requireTypedTensorVulkan(t, dev, dt, 4, 6, 325, 64)
		v := requireTypedTensorVulkan(t, dev, dt, 4, 6, 325, 64)
		q3 := requireTypedTensorVulkan(t, dev, dt, 4, 325, 384)
		k3 := requireTypedTensorVulkan(t, dev, dt, 4, 325, 384)
		v3 := requireTypedTensorVulkan(t, dev, dt, 4, 325, 384)
		b3 := requireTypedTensorVulkan(t, dev, dt, 384)
		q4, _ := q3.View([]int64{4, 325, 6, 64})
		k4, _ := k3.View([]int64{4, 325, 6, 64})
		v4, _ := v3.View([]int64{4, 325, 6, 64})
		fillAll(qkv, bias, b3)
		b0 := benchFn(fmt.Sprintf("W2_SplitQKV_%s_unfused", dt), func(s *Scope) error {
			if err := s.SliceAxis(qkv, q3, 2, 0, 1); err != nil {
				return err
			}
			if err := s.SliceAxis(qkv, k3, 2, 384, 1); err != nil {
				return err
			}
			if err := s.SliceAxis(qkv, v3, 2, 768, 1); err != nil {
				return err
			}
			if err := s.AddRowVector(q3, b3); err != nil {
				return err
			}
			if err := s.AddRowVector(k3, b3); err != nil {
				return err
			}
			if err := s.AddRowVector(v3, b3); err != nil {
				return err
			}
			if err := s.Transpose(q4, q, []int{0, 2, 1, 3}); err != nil {
				return err
			}
			if err := s.Transpose(k4, k, []int{0, 2, 1, 3}); err != nil {
				return err
			}
			return s.Transpose(v4, v, []int{0, 2, 1, 3})
		})
		b1 := benchFn(fmt.Sprintf("W2_SplitQKV_%s_fused", dt), func(s *Scope) error {
			return s.SplitQKVTranspose4D(qkv, bias, q, k, v, 6)
		})
		t.Logf("SPEEDUP W2_SplitQKV_%s: %.4f -> %.4f ms (%.2fx)", dt, b0, b1, b0/b1)
		_ = q4.Close()
		_ = k4.Close()
		_ = v4.Close()
		_ = qkv.Close()
		_ = bias.Close()
		_ = q.Close()
		_ = k.Close()
		_ = v.Close()
		_ = q3.Close()
		_ = k3.Close()
		_ = v3.Close()
		_ = b3.Close()
	}

	// W2: SDPA + TransposeOut [1, 6, 1300, 64] -> [1, 1300, 384]
	for _, dt := range []DType{Float32, Float16} {
		q := requireTypedTensorVulkan(t, dev, dt, 1, 6, 1300, 64)
		k := requireTypedTensorVulkan(t, dev, dt, 1, 6, 1300, 64)
		v := requireTypedTensorVulkan(t, dev, dt, 1, 6, 1300, 64)
		std := requireTypedTensorVulkan(t, dev, dt, 1, 6, 1300, 64)
		tr := requireTypedTensorVulkan(t, dev, dt, 1, 1300, 6, 64)
		fused := requireTypedTensorVulkan(t, dev, dt, 1, 1300, 384)
		fillAll(q, k, v)
		b0 := benchFn(fmt.Sprintf("W2_SDPA_TrOut_%s_unfused", dt), func(s *Scope) error {
			if err := s.ScaledDotProductAttention(q, k, v, nil, std, 0.125); err != nil {
				return err
			}
			return s.Transpose(std, tr, []int{0, 2, 1, 3})
		})
		b1 := benchFn(fmt.Sprintf("W2_SDPA_TrOut_%s_fused", dt), func(s *Scope) error {
			return s.ScaledDotProductAttentionTransposeOut(q, k, v, nil, fused, 0.125)
		})
		t.Logf("SPEEDUP W2_SDPA_TrOut_%s: %.4f -> %.4f ms (%.2fx)", dt, b0, b1, b0/b1)
		_ = q.Close()
		_ = k.Close()
		_ = v.Close()
		_ = std.Close()
		_ = tr.Close()
		_ = fused.Close()
	}

	// W3: GridSample2DWeightedReduce [16, 16, 36, 36] x [16, 300, 2, 2] -> [1, 300, 256]
	{
		in := requireTypedTensorVulkan(t, dev, Float32, 16, 16, 36, 36)
		grid := requireTypedTensorVulkan(t, dev, Float32, 16, 300, 2, 2)
		wt := requireTypedTensorVulkan(t, dev, Float32, 16, 1, 300, 2)
		sampled := requireTypedTensorVulkan(t, dev, Float32, 16, 16, 300, 2)
		weighted := requireTypedTensorVulkan(t, dev, Float32, 16, 16, 300, 2)
		reduced := requireTypedTensorVulkan(t, dev, Float32, 16, 16, 300)
		redView, _ := reduced.View([]int64{1, 256, 300})
		trOut := requireTypedTensorVulkan(t, dev, Float32, 1, 300, 256)
		fused := requireTypedTensorVulkan(t, dev, Float32, 1, 300, 256)
		fillAll(in, grid, wt)
		b0 := benchFn("W3_GridSampleWReduce_f32_unfused", func(s *Scope) error {
			if err := s.GridSample2D(in, grid, sampled, GridSampleBilinear, GridSamplePadZeros, false); err != nil {
				return err
			}
			if err := s.MulBroadcast(sampled, wt, weighted); err != nil {
				return err
			}
			if err := s.ReduceSum(weighted, reduced, 3); err != nil {
				return err
			}
			return s.Transpose(redView, trOut, []int{0, 2, 1})
		})
		b1 := benchFn("W3_GridSampleWReduce_f32_fused", func(s *Scope) error {
			return s.GridSample2DWeightedReduce(in, grid, wt, fused, GridSampleBilinear, GridSamplePadZeros, false, 2.0, -1.0, true)
		})
		t.Logf("SPEEDUP W3_GridSampleWReduce_f32: %.4f -> %.4f ms (%.2fx)", b0, b1, b0/b1)
		_ = redView.Close()
		_ = in.Close()
		_ = grid.Close()
		_ = wt.Close()
		_ = sampled.Close()
		_ = weighted.Close()
		_ = reduced.Close()
		_ = trOut.Close()
		_ = fused.Close()
	}

	// W4: InverseSigmoidAddSigmoid [1, 300, 4]
	{
		ref := requireTypedTensorVulkan(t, dev, Float32, 1200)
		delta := requireTypedTensorVulkan(t, dev, Float32, 1200)
		dst := requireTypedTensorVulkan(t, dev, Float32, 1200)
		fillAll(ref, delta)
		b1 := benchFn("W4_InvSigmoidAddSigmoid_f32_fused", func(s *Scope) error {
			return s.InverseSigmoidAddSigmoid(ref, delta, dst, 1e-4)
		})
		t.Logf("MICROBENCH W4_InvSigmoidAddSigmoid_f32: %.4f ms", b1)
		_ = ref.Close()
		_ = delta.Close()
		_ = dst.Close()
	}
}

// TestVulkanV046_Sim5StageViT384Pipeline benchmarks the full DINOv2-style 5-stage
// ViT-384 simulated pipeline (1x S=2501 + 6x S=626, C=384, H=6, D=64, MLP=1536) at
// w=4 concurrent workers comparing v0.45.0 ops (unfused QKV unpack + SDPA + post-Transpose
// + LayerScale Mul + AddLayerNorm) vs v0.46.0 fused (SplitQKVTranspose4D +
// ScaledDotProductAttentionTransposeOut + ChannelScaleAddLayerNorm).
func TestVulkanV046_Sim5StageViT384Pipeline(t *testing.T) {
	if os.Getenv("GOPHERML_BENCH_V046") != "1" {
		t.Skip("set GOPHERML_BENCH_V046=1 to run v0.46.0 5-stage ViT-384 pipeline benchmark")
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
	scale := float32(1.0 / math.Sqrt(float64(D)))

	for _, md := range []struct {
		name          string
		aDT, wDT, cDT DType
	}{
		{"FP32", Float32, Float32, Float32},
		{"W16A32", Float32, Float16, Float32},
		{"FP16", Float16, Float16, Float16},
	} {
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
		lsF32 := requireTypedTensorVulkan(t, dev, Float32, C)
		lsAct := requireTypedTensorVulkan(t, dev, md.aDT, C)

		scInit, err := dev.NewScope()
		requireError(t, err, nil)
		for _, ten := range []*Tensor{wQKV, bQKV, wOut, bOut, wUp, bUp, wDn, bDn, lnW, lnB, lsF32, lsAct} {
			_ = scInit.Fill(ten, 0.02)
		}
		requireError(t, scInit.Submit(ctx), nil)
		requireError(t, scInit.Wait(ctx), nil)
		_ = scInit.Close()

		type wBufs struct {
			x, res, norm, qkv, q3, k3, v3, q4, k4, v4, q, k, v, attn, attnTr, proj, scaled, act, dn *Tensor
		}
		makeStage := func(s int64) wBufs {
			qkv := requireTypedTensorVulkan(t, dev, md.cDT, s, 3*C)
			q3 := requireTypedTensorVulkan(t, dev, md.aDT, s, C)
			k3 := requireTypedTensorVulkan(t, dev, md.aDT, s, C)
			v3 := requireTypedTensorVulkan(t, dev, md.aDT, s, C)
			q4, _ := q3.View([]int64{1, s, H, D})
			k4, _ := k3.View([]int64{1, s, H, D})
			v4, _ := v3.View([]int64{1, s, H, D})
			wb := wBufs{
				x:      requireTypedTensorVulkan(t, dev, md.aDT, s, C),
				res:    requireTypedTensorVulkan(t, dev, md.aDT, s, C),
				norm:   requireTypedTensorVulkan(t, dev, md.aDT, s, C),
				qkv:    qkv,
				q3:     q3,
				k3:     k3,
				v3:     v3,
				q4:     q4,
				k4:     k4,
				v4:     v4,
				q:      requireTypedTensorVulkan(t, dev, md.aDT, 1, H, s, D),
				k:      requireTypedTensorVulkan(t, dev, md.aDT, 1, H, s, D),
				v:      requireTypedTensorVulkan(t, dev, md.aDT, 1, H, s, D),
				attn:   requireTypedTensorVulkan(t, dev, md.aDT, 1, H, s, D),
				attnTr: requireTypedTensorVulkan(t, dev, md.aDT, s, C),
				proj:   requireTypedTensorVulkan(t, dev, md.cDT, s, C),
				scaled: requireTypedTensorVulkan(t, dev, md.aDT, s, C),
				act:    requireTypedTensorVulkan(t, dev, md.cDT, s, MLP),
				dn:     requireTypedTensorVulkan(t, dev, md.cDT, s, C),
			}
			sc0, _ := dev.NewScope()
			_ = sc0.Fill(wb.x, 0.1)
			_ = sc0.Fill(wb.res, 0.1)
			_ = sc0.Submit(ctx)
			_ = sc0.Wait(ctx)
			_ = sc0.Close()
			return wb
		}
		closeStage := func(wb wBufs) {
			for _, ten := range []*Tensor{wb.q4, wb.k4, wb.v4, wb.x, wb.res, wb.norm, wb.qkv, wb.q3, wb.k3, wb.v3, wb.q, wb.k, wb.v, wb.attn, wb.attnTr, wb.proj, wb.scaled, wb.act, wb.dn} {
				_ = ten.Close()
			}
		}

		w2501 := make([]wBufs, W)
		w626 := make([]wBufs, W)
		for w := range W {
			w2501[w] = makeStage(2501)
			w626[w] = makeStage(626)
		}

		runMode := func(v046 bool) float64 {
			execOne := func(wIdx int) error {
				sc, sErr := dev.NewScope()
				if sErr != nil {
					return sErr
				}
				defer func() { _ = sc.Close() }()
				for _, s := range seqs {
					wb := w626[wIdx]
					if s == 2501 {
						wb = w2501[wIdx]
					}
					if v046 {
						if err := sc.MatMulRightTransposeBiasAct(wb.x, wQKV, bQKV, wb.qkv, MatMulActivationNone); err != nil {
							return err
						}
						if err := sc.SplitQKVTranspose4D(wb.qkv, nil, wb.q, wb.k, wb.v, int(H)); err != nil {
							return err
						}
						if err := sc.ScaledDotProductAttentionTransposeOut(wb.q, wb.k, wb.v, nil, wb.attnTr, scale); err != nil {
							return err
						}
						if err := sc.MatMulRightTransposeBiasAct(wb.attnTr, wOut, bOut, wb.proj, MatMulActivationNone); err != nil {
							return err
						}
						if err := sc.ChannelScaleAddLayerNorm(wb.res, wb.norm, wb.x, wb.proj, lsF32, lnW, lnB, 1e-6); err != nil {
							return err
						}
						if err := sc.MatMulRightTransposeBiasAct(wb.norm, wUp, bUp, wb.act, MatMulActivationGELU); err != nil {
							return err
						}
						if err := sc.MatMulRightTransposeBiasAct(wb.act, wDn, bDn, wb.dn, MatMulActivationNone); err != nil {
							return err
						}
						if err := sc.ChannelScaleAddLayerNorm(wb.res, wb.norm, wb.res, wb.dn, lsF32, lnW, lnB, 1e-6); err != nil {
							return err
						}
					} else {
						if err := sc.MatMulRightTransposeBiasAct(wb.x, wQKV, bQKV, wb.qkv, MatMulActivationNone); err != nil {
							return err
						}
						if err := sc.SliceAxis(wb.qkv, wb.q3, 1, 0, 1); err != nil {
							return err
						}
						if err := sc.SliceAxis(wb.qkv, wb.k3, 1, int(C), 1); err != nil {
							return err
						}
						if err := sc.SliceAxis(wb.qkv, wb.v3, 1, int(2*C), 1); err != nil {
							return err
						}
						if err := sc.Transpose(wb.q4, wb.q, []int{0, 2, 1, 3}); err != nil {
							return err
						}
						if err := sc.Transpose(wb.k4, wb.k, []int{0, 2, 1, 3}); err != nil {
							return err
						}
						if err := sc.Transpose(wb.v4, wb.v, []int{0, 2, 1, 3}); err != nil {
							return err
						}
						if err := sc.ScaledDotProductAttention(wb.q, wb.k, wb.v, nil, wb.attn, scale); err != nil {
							return err
						}
						attn4D, _ := wb.attnTr.View([]int64{1, s, H, D})
						if err := sc.Transpose(wb.attn, attn4D, []int{0, 2, 1, 3}); err != nil {
							_ = attn4D.Close()
							return err
						}
						_ = attn4D.Close()
						if err := sc.MatMulRightTransposeBiasAct(wb.attnTr, wOut, bOut, wb.proj, MatMulActivationNone); err != nil {
							return err
						}
						if err := sc.MulBroadcast(wb.proj, lsAct, wb.scaled); err != nil {
							return err
						}
						if err := sc.AddLayerNorm(wb.res, wb.norm, wb.x, wb.scaled, lnW, lnB, 1e-6); err != nil {
							return err
						}
						if err := sc.MatMulRightTransposeBiasAct(wb.norm, wUp, bUp, wb.act, MatMulActivationGELU); err != nil {
							return err
						}
						if err := sc.MatMulRightTransposeBiasAct(wb.act, wDn, bDn, wb.dn, MatMulActivationNone); err != nil {
							return err
						}
						if err := sc.MulBroadcast(wb.dn, lsAct, wb.scaled); err != nil {
							return err
						}
						if err := sc.AddLayerNorm(wb.res, wb.norm, wb.res, wb.scaled, lnW, lnB, 1e-6); err != nil {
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
			errCh := make(chan error, W)
			t0 := time.Now()
			for w := range W {
				go func(idx int) {
					for range IT {
						if err := execOne(idx); err != nil {
							errCh <- err
							return
						}
					}
					errCh <- nil
				}(w)
			}
			for range W {
				requireError(t, <-errCh, nil)
			}
			elapsed := time.Since(t0).Seconds()
			return float64(W*IT) / elapsed
		}

		fpsV045 := runMode(false)
		fpsV046 := runMode(true)
		t.Logf("SIM_5STAGE_VIT384_W4 mode=%s v045_fps=%.2f v046_fps=%.2f speedup=%.2fx", md.name, fpsV045, fpsV046, fpsV046/fpsV045)

		for w := range W {
			closeStage(w2501[w])
			closeStage(w626[w])
		}
		for _, ten := range []*Tensor{wQKV, bQKV, wOut, bOut, wUp, bUp, wDn, bDn, lnW, lnB, lsF32, lsAct} {
			_ = ten.Close()
		}
	}
}
