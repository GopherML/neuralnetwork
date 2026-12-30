//go:build darwin && cgo && metal && !purego

package gpu

import (
	"context"
	"math"
	"testing"
)

func Test_MetalMatMulBiasActParity(t *testing.T) {
	dev := requireMetalDevice(t)
	ctx := context.Background()

	shapes := []struct {
		name    string
		m, n, k int
	}{
		{"small_odd", 7, 19, 13},
		{"vit_mlp", 65, 192, 64},
		{"detr_ffn", 33, 128, 64},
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
				for _, act := range []MatMulActivation{MatMulActivationNone, MatMulActivationGELU, MatMulActivationReLU, MatMulActivationGELUTanh} {
					name := sh.name + "/" + dt.name
					if transB {
						name += "/NT"
					} else {
						name += "/NN"
					}
					t.Run(name, func(t *testing.T) {
						aT := requireTypedTensorTB(t, dev, dt.aDT, int64(sh.m), int64(sh.k))
						defer func() { _ = aT.Close() }()
						var bT *Tensor
						if transB {
							bT = requireTypedTensorTB(t, dev, dt.bDT, int64(sh.n), int64(sh.k))
						} else {
							bT = requireTypedTensorTB(t, dev, dt.bDT, int64(sh.k), int64(sh.n))
						}
						defer func() { _ = bT.Close() }()
						biasT := requireTypedTensorTB(t, dev, dt.cDT, int64(sh.n))
						defer func() { _ = biasT.Close() }()
						dstT := requireTypedTensorTB(t, dev, dt.cDT, int64(sh.m), int64(sh.n))
						defer func() { _ = dstT.Close() }()

						uploadMetalTyped(t, aT, aVals)
						if transB {
							uploadMetalTyped(t, bT, bRTVals)
						} else {
							uploadMetalTyped(t, bT, bVals)
						}
						uploadMetalTyped(t, biasT, biasVals)

						sc := requireScope(t, dev)
						defer func() { _ = sc.Close() }()
						if transB {
							requireError(t, sc.MatMulRightTransposeBiasAct(aT, bT, biasT, dstT, act), nil)
						} else {
							requireError(t, sc.MatMulBiasAct(aT, bT, biasT, dstT, act), nil)
						}
						requireError(t, sc.Submit(ctx), nil)
						requireError(t, sc.Wait(ctx), nil)

						got := downloadMetalTyped(t, dstT)
						refA := roundMetalRef(aVals, dt.aDT)
						var refB []float32
						if transB {
							refB = roundMetalRef(bRTVals, dt.bDT)
						} else {
							refB = roundMetalRef(bVals, dt.bDT)
						}
						refBias := roundMetalRef(biasVals, dt.cDT)
						want := cpuRefMatMulBiasAct(refA, refB, refBias, sh.m, sh.n, sh.k, transB, act)
						if dt.cDT == Float16 {
							want = roundMetalRef(want, Float16)
						}
						for i := range want {
							if diff := math.Abs(float64(got[i] - want[i])); diff > dt.tol {
								t.Fatalf("act=%d idx=%d got=%v want=%v diff=%v > %v", act, i, got[i], want[i], diff, dt.tol)
							}
						}
					})
				}
			}
		}
	}
}

func Test_MetalAddLayerNormParity(t *testing.T) {
	dev := requireMetalDevice(t)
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
		{"f16_384_w16", 5, 384, Float16, Float16, Float16, false, false, false, 1e-2},
		{"f16_384_w32_detr", 5, 384, Float16, Float32, Float32, false, false, false, 1e-2},
		{"f16_256_nil_resout", 4, 256, Float16, Float32, Float32, true, false, false, 1e-2},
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

			resT := requireTypedTensorTB(t, dev, tc.ioDT, int64(tc.rows), int64(tc.width))
			defer func() { _ = resT.Close() }()
			xT := requireTypedTensorTB(t, dev, tc.ioDT, int64(tc.rows), int64(tc.width))
			defer func() { _ = xT.Close() }()
			wT := requireTypedTensorTB(t, dev, tc.wDT, int64(tc.width))
			defer func() { _ = wT.Close() }()
			normOutT := requireTypedTensorTB(t, dev, tc.ioDT, int64(tc.rows), int64(tc.width))
			defer func() { _ = normOutT.Close() }()

			var bT *Tensor
			if !tc.nilBias {
				bT = requireTypedTensorTB(t, dev, tc.bDT, int64(tc.width))
				defer func() { _ = bT.Close() }()
				uploadMetalTyped(t, bT, bVals)
			}
			var resOutT *Tensor
			if tc.inPlace {
				resOutT = resT
			} else if !tc.nilResOut {
				resOutT = requireTypedTensorTB(t, dev, tc.ioDT, int64(tc.rows), int64(tc.width))
				defer func() { _ = resOutT.Close() }()
			}

			uploadMetalTyped(t, resT, resVals)
			uploadMetalTyped(t, xT, xVals)
			uploadMetalTyped(t, wT, wVals)

			sc := requireScope(t, dev)
			defer func() { _ = sc.Close() }()
			requireError(t, sc.AddLayerNorm(resOutT, normOutT, resT, xT, wT, bT, 1e-6), nil)
			requireError(t, sc.Submit(ctx), nil)
			requireError(t, sc.Wait(ctx), nil)

			refRes := roundMetalRef(resVals, tc.ioDT)
			refX := roundMetalRef(xVals, tc.ioDT)
			refW := roundMetalRef(wVals, tc.wDT)
			var refB []float32
			if !tc.nilBias {
				refB = roundMetalRef(bVals, tc.bDT)
			}
			wantRes, wantNorm := cpuRefAddLayerNorm(refRes, refX, refW, refB, tc.rows, tc.width, 1e-6)
			if tc.ioDT == Float16 {
				wantRes = roundMetalRef(wantRes, Float16)
				wantNorm = roundMetalRef(wantNorm, Float16)
			}
			gotNorm := downloadMetalTyped(t, normOutT)
			for i := range wantNorm {
				if diff := math.Abs(float64(gotNorm[i] - wantNorm[i])); diff > tc.tol {
					t.Fatalf("norm[%d] got=%v want=%v diff=%v > %v", i, gotNorm[i], wantNorm[i], diff, tc.tol)
				}
			}
			if resOutT != nil {
				gotRes := downloadMetalTyped(t, resOutT)
				for i := range wantRes {
					if diff := math.Abs(float64(gotRes[i] - wantRes[i])); diff > tc.tol {
						t.Fatalf("res[%d] got=%v want=%v diff=%v > %v", i, gotRes[i], wantRes[i], diff, tc.tol)
					}
				}
			}
		})
	}
}

func uploadMetalTyped(t *testing.T, dst *Tensor, vals []float32) {
	t.Helper()
	requireError(t, dst.UploadFloat32As(vals), nil)
}

func downloadMetalTyped(t *testing.T, src *Tensor) []float32 {
	t.Helper()
	n := int(src.Bytes() / src.DType().Bytes())
	out := make([]float32, n)
	requireError(t, src.DownloadFloat32Into(out), nil)
	return out
}

func roundMetalRef(vals []float32, dt DType) []float32 {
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
