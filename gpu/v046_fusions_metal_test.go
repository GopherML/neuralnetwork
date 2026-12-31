//go:build darwin && cgo && metal && !purego

package gpu

import (
	"context"
	"math"
	"testing"
)

func Test_MetalV046FusionsParity(t *testing.T) {
	dev := requireMetalDevice(t)
	ctx := context.Background()

	// 1. MatMulBiasAct SiLU (F32, W16A32, F16)
	t.Run("MatMulBiasAct_SiLU", func(t *testing.T) {
		m, n, k := 17, 24, 16
		aVals := makeSeqFloat32(m * k)
		bVals := makeSeqFloat32(k * n)
		biasVals := makeSeqFloat32(n)
		for _, dt := range []struct {
			name          string
			aDT, bDT, cDT DType
			tol           float64
		}{
			{"f32", Float32, Float32, Float32, 1e-4},
			{"w16a32", Float32, Float16, Float32, 5e-3},
			{"f16", Float16, Float16, Float16, 1e-2},
		} {
			a := mustFakeTensor(t, dev, dt.aDT, []int64{int64(m), int64(k)}, aVals)
			b := mustFakeTensor(t, dev, dt.bDT, []int64{int64(k), int64(n)}, bVals)
			bias := mustFakeTensor(t, dev, dt.cDT, []int64{int64(n)}, biasVals)
			dst := mustFakeTensor(t, dev, dt.cDT, []int64{int64(m), int64(n)}, nil)
			sc, err := dev.NewScope()
			requireError(t, err, nil)
			requireError(t, sc.MatMulBiasAct(a, b, bias, dst, MatMulActivationSiLU), nil)
			requireError(t, sc.Submit(ctx), nil)
			requireError(t, sc.Wait(ctx), nil)
			got := downloadFloat32(t, dst)
			for i := range m {
				for j := range n {
					sum := float64(biasVals[j])
					for kk := range k {
						sum += float64(aVals[i*k+kk]) * float64(bVals[kk*n+j])
					}
					want := sum / (1.0 + math.Exp(-sum))
					if diff := math.Abs(float64(got[i*n+j]) - want); diff > dt.tol {
						t.Fatalf("%s [%d,%d]: got=%g want=%g diff=%g", dt.name, i, j, got[i*n+j], want, diff)
					}
				}
			}
			_ = sc.Close()
			_ = a.Close()
			_ = b.Close()
			_ = bias.Close()
			_ = dst.Close()
		}
	})

	// 2. Conv2DActivationGELU (F32 & F16)
	t.Run("Conv2D_GELU", func(t *testing.T) {
		inVals := makeSeqFloat32(1 * 4 * 6 * 6)
		wVals := makeSeqFloat32(8 * 4 * 3 * 3)
		bVals := makeSeqFloat32(8)
		cfgNone := Conv2DConfig{Strides: [2]int64{1, 1}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}, Groups: 1}
		cfgGELU := cfgNone
		cfgGELU.Activation = Conv2DActivationGELU
		for _, dt := range []DType{Float32, Float16} {
			in := mustFakeTensor(t, dev, dt, []int64{1, 4, 6, 6}, inVals)
			w := mustFakeTensor(t, dev, dt, []int64{8, 4, 3, 3}, wVals)
			b := mustFakeTensor(t, dev, dt, []int64{8}, bVals)
			refConv := mustFakeTensor(t, dev, dt, []int64{1, 8, 6, 6}, nil)
			refGELU := mustFakeTensor(t, dev, dt, []int64{1, 8, 6, 6}, nil)
			fused := mustFakeTensor(t, dev, dt, []int64{1, 8, 6, 6}, nil)
			sc, err := dev.NewScope()
			requireError(t, err, nil)
			requireError(t, sc.Conv2D(in, w, b, refConv, cfgNone), nil)
			requireError(t, sc.GELU(refConv, refGELU), nil)
			requireError(t, sc.Conv2D(in, w, b, fused, cfgGELU), nil)
			requireError(t, sc.Submit(ctx), nil)
			requireError(t, sc.Wait(ctx), nil)
			got := downloadFloat32(t, fused)
			want := downloadFloat32(t, refGELU)
			tol := 1e-4
			if dt == Float16 {
				tol = 5e-3
			}
			for i := range got {
				if diff := math.Abs(float64(got[i] - want[i])); diff > tol {
					t.Fatalf("Conv2D_GELU %s [%d]: got=%g want=%g diff=%g", dt, i, got[i], want[i], diff)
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

	// 3. ChannelScaleResidualAdd & ChannelScaleAddLayerNorm
	t.Run("LayerScale_ResidualAdd_And_AddLayerNorm", func(t *testing.T) {
		for _, tc := range []struct {
			rows, width int
			ioDT, pDT   DType
			tol         float64
		}{
			{4, 384, Float32, Float32, 1e-4},
			{4, 384, Float16, Float32, 1e-2},
			{4, 384, Float16, Float16, 1e-2},
			{3, 19, Float32, Float32, 1e-4},
		} {
			n := tc.rows * tc.width
			resVals := makeSeqFloat32(n)
			xVals := makeSeqFloat32(n)
			scVals := makeSeqFloat32(tc.width)
			wVals := makeSeqFloat32(tc.width)
			bVals := makeSeqFloat32(tc.width)

			res := mustFakeTensor(t, dev, tc.ioDT, []int64{int64(tc.rows), int64(tc.width)}, resVals)
			x := mustFakeTensor(t, dev, tc.ioDT, []int64{int64(tc.rows), int64(tc.width)}, xVals)
			scale := mustFakeTensor(t, dev, tc.pDT, []int64{int64(tc.width)}, scVals)
			weight := mustFakeTensor(t, dev, tc.pDT, []int64{int64(tc.width)}, wVals)
			bias := mustFakeTensor(t, dev, tc.pDT, []int64{int64(tc.width)}, bVals)
			resOut := mustFakeTensor(t, dev, tc.ioDT, []int64{int64(tc.rows), int64(tc.width)}, nil)
			normOut := mustFakeTensor(t, dev, tc.ioDT, []int64{int64(tc.rows), int64(tc.width)}, nil)
			normOutNoRes := mustFakeTensor(t, dev, tc.ioDT, []int64{int64(tc.rows), int64(tc.width)}, nil)
			csAddOut := mustFakeTensor(t, dev, tc.ioDT, []int64{int64(tc.rows), int64(tc.width)}, nil)

			sc, err := dev.NewScope()
			requireError(t, err, nil)
			requireError(t, sc.ChannelScaleResidualAdd(res, x, scale, csAddOut), nil)
			requireError(t, sc.ChannelScaleAddLayerNorm(resOut, normOut, res, x, scale, weight, bias, 1e-5), nil)
			requireError(t, sc.ChannelScaleAddLayerNorm(nil, normOutNoRes, res, x, scale, weight, bias, 1e-5), nil)
			requireError(t, sc.Submit(ctx), nil)
			requireError(t, sc.Wait(ctx), nil)

			gotRes := downloadFloat32(t, resOut)
			gotAdd := downloadFloat32(t, csAddOut)
			gotN1 := downloadFloat32(t, normOut)
			gotN2 := downloadFloat32(t, normOutNoRes)
			for i := range gotRes {
				if diff := math.Abs(float64(gotRes[i] - gotAdd[i])); diff > tc.tol {
					t.Fatalf("LayerScale res mismatch at %d: %g vs %g", i, gotRes[i], gotAdd[i])
				}
				if diff := math.Abs(float64(gotN1[i] - gotN2[i])); diff > tc.tol {
					t.Fatalf("LayerScale normOut vs noResOut mismatch at %d: %g vs %g", i, gotN1[i], gotN2[i])
				}
			}
			_ = sc.Close()
			_ = res.Close()
			_ = x.Close()
			_ = scale.Close()
			_ = weight.Close()
			_ = bias.Close()
			_ = resOut.Close()
			_ = normOut.Close()
			_ = normOutNoRes.Close()
			_ = csAddOut.Close()
		}
	})

	// 4. SplitQKVTranspose4D + ScaledDotProductAttentionTransposeOut
	t.Run("SplitQKV_And_SDPATransposeOut", func(t *testing.T) {
		B, S, H, D := 2, 19, 6, 64
		qkvVals := makeSeqFloat32(B * S * 3 * H * D)
		biasVals := makeSeqFloat32(3 * H * D)
		for _, dt := range []DType{Float32, Float16} {
			qkv := mustFakeTensor(t, dev, dt, []int64{int64(B), int64(S), int64(3 * H * D)}, qkvVals)
			bias := mustFakeTensor(t, dev, dt, []int64{int64(3 * H * D)}, biasVals)
			q := mustFakeTensor(t, dev, dt, []int64{int64(B), int64(H), int64(S), int64(D)}, nil)
			k := mustFakeTensor(t, dev, dt, []int64{int64(B), int64(H), int64(S), int64(D)}, nil)
			v := mustFakeTensor(t, dev, dt, []int64{int64(B), int64(H), int64(S), int64(D)}, nil)
			sdpaStd := mustFakeTensor(t, dev, dt, []int64{int64(B), int64(H), int64(S), int64(D)}, nil)
			sdpaTrRef := mustFakeTensor(t, dev, dt, []int64{int64(B), int64(S), int64(H), int64(D)}, nil)
			sdpaTrFused := mustFakeTensor(t, dev, dt, []int64{int64(B), int64(S), int64(H * D)}, nil)

			sc, err := dev.NewScope()
			requireError(t, err, nil)
			requireError(t, sc.SplitQKVTranspose4D(qkv, bias, q, k, v, H), nil)
			scale := float32(1.0 / math.Sqrt(float64(D)))
			requireError(t, sc.ScaledDotProductAttention(q, k, v, nil, sdpaStd, scale), nil)
			requireError(t, sc.Transpose(sdpaStd, sdpaTrRef, []int{0, 2, 1, 3}), nil)
			requireError(t, sc.ScaledDotProductAttentionTransposeOut(q, k, v, nil, sdpaTrFused, scale), nil)
			requireError(t, sc.Submit(ctx), nil)
			requireError(t, sc.Wait(ctx), nil)

			got := downloadFloat32(t, sdpaTrFused)
			want := downloadFloat32(t, sdpaTrRef)
			tol := 1e-4
			if dt == Float16 {
				tol = 5e-3
			}
			for i := range got {
				if diff := math.Abs(float64(got[i] - want[i])); diff > tol {
					t.Fatalf("SDPATransposeOut %s [%d]: got=%g want=%g diff=%g", dt, i, got[i], want[i], diff)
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

	// 5. GridSample2DWeightedReduce vs unfused GridSample2D + Mul + ReduceSum
	t.Run("GridSample2DWeightedReduce", func(t *testing.T) {
		N, C, H, W, Q, P := 4, 16, 12, 12, 20, 2
		inVals := makeSeqFloat32(N * C * H * W)
		rawGrid := make([]float32, N*Q*P*2)
		normGrid := make([]float32, N*Q*P*2)
		for i := range rawGrid {
			rawGrid[i] = float32((i*13)%97) / 96.0 // [0, 1]
			normGrid[i] = 2.0*rawGrid[i] - 1.0
		}
		wVals := make([]float32, N*Q*P)
		for i := range wVals {
			wVals[i] = 0.5
		}
		for _, dt := range []DType{Float32, Float16} {
			in := mustFakeTensor(t, dev, dt, []int64{int64(N), int64(C), int64(H), int64(W)}, inVals)
			gRaw := mustFakeTensor(t, dev, dt, []int64{int64(N), int64(Q), int64(P), 2}, rawGrid)
			gNorm := mustFakeTensor(t, dev, dt, []int64{int64(N), int64(Q), int64(P), 2}, normGrid)
			wt := mustFakeTensor(t, dev, dt, []int64{int64(N), 1, int64(Q), int64(P)}, wVals)
			sampled := mustFakeTensor(t, dev, dt, []int64{int64(N), int64(C), int64(Q), int64(P)}, nil)
			weighted := mustFakeTensor(t, dev, dt, []int64{int64(N), int64(C), int64(Q), int64(P)}, nil)
			ref := mustFakeTensor(t, dev, dt, []int64{int64(N), int64(C), int64(Q)}, nil)
			fused := mustFakeTensor(t, dev, dt, []int64{int64(N), int64(C), int64(Q)}, nil)
			fusedT := mustFakeTensor(t, dev, dt, []int64{1, int64(Q), int64(N * C)}, nil)

			sc, err := dev.NewScope()
			requireError(t, err, nil)
			requireError(t, sc.GridSample2D(in, gNorm, sampled, GridSampleBilinear, GridSamplePadZeros, false), nil)
			requireError(t, sc.MulBroadcast(sampled, wt, weighted), nil)
			requireError(t, sc.ReduceSum(weighted, ref, 3), nil)
			requireError(t, sc.GridSample2DWeightedReduce(in, gRaw, wt, fused, GridSampleBilinear, GridSamplePadZeros, false, 2.0, -1.0, false), nil)
			requireError(t, sc.GridSample2DWeightedReduce(in, gRaw, wt, fusedT, GridSampleBilinear, GridSamplePadZeros, false, 2.0, -1.0, true), nil)
			requireError(t, sc.Submit(ctx), nil)
			requireError(t, sc.Wait(ctx), nil)

			got := downloadFloat32(t, fused)
			gotT := downloadFloat32(t, fusedT)
			want := downloadFloat32(t, ref)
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
	})

	// 6. InverseSigmoidAddSigmoid & BatchedMatMulBiasAct
	t.Run("InverseSigmoidAddSigmoid_And_BatchedMatMulBiasAct", func(t *testing.T) {
		refVals := []float32{0.00001, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99999, 0.42}
		deltaVals := []float32{0.3, -0.4, 0.1, 0.0, -0.2, 0.5, -0.3, 1.2}
		for _, dt := range []DType{Float32, Float16} {
			ref := mustFakeTensor(t, dev, dt, []int64{8}, refVals)
			delta := mustFakeTensor(t, dev, dt, []int64{8}, deltaVals)
			dst := mustFakeTensor(t, dev, dt, []int64{8}, nil)
			sc, err := dev.NewScope()
			requireError(t, err, nil)
			requireError(t, sc.InverseSigmoidAddSigmoid(ref, delta, dst, 1e-4), nil)
			requireError(t, sc.Submit(ctx), nil)
			requireError(t, sc.Wait(ctx), nil)
			got := downloadFloat32(t, dst)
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

		// BatchedMatMulBiasAct
		a := mustFakeTensor(t, dev, Float32, []int64{2, 5, 8}, makeSeqFloat32(2*5*8))
		b := mustFakeTensor(t, dev, Float32, []int64{2, 8, 6}, makeSeqFloat32(2*8*6))
		bias := mustFakeTensor(t, dev, Float32, []int64{6}, makeSeqFloat32(6))
		dst := mustFakeTensor(t, dev, Float32, []int64{2, 5, 6}, nil)
		ref := mustFakeTensor(t, dev, Float32, []int64{2, 5, 6}, nil)
		refAct := mustFakeTensor(t, dev, Float32, []int64{2, 5, 6}, nil)
		sc, err := dev.NewScope()
		requireError(t, err, nil)
		requireError(t, sc.BatchedMatMul(a, b, ref), nil)
		requireError(t, sc.AddRowVector(ref, bias), nil)
		requireError(t, sc.SiLU(ref, refAct), nil)
		requireError(t, sc.BatchedMatMulBiasAct(a, b, bias, dst, MatMulActivationSiLU), nil)
		requireError(t, sc.Submit(ctx), nil)
		requireError(t, sc.Wait(ctx), nil)
		got := downloadFloat32(t, dst)
		want := downloadFloat32(t, refAct)
		for i := range got {
			if diff := math.Abs(float64(got[i] - want[i])); diff > 1e-4 {
				t.Fatalf("BatchedMatMulBiasAct [%d]: got=%g want=%g diff=%g", i, got[i], want[i], diff)
			}
		}
		_ = sc.Close()
		_ = a.Close()
		_ = b.Close()
		_ = bias.Close()
		_ = dst.Close()
		_ = ref.Close()
		_ = refAct.Close()
	})
}
