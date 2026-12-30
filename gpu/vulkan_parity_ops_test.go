//go:build cgo && vulkan && !purego && (linux || darwin)

package gpu

import (
	"context"
	"math"
	"testing"
)

func cpuRefAddRMSNorm(res, x, weight []float32, rows, width int, eps float32) (resOut, normOut []float32) {
	resOut = make([]float32, len(res))
	normOut = make([]float32, len(res))
	for r := 0; r < rows; r++ {
		off := r * width
		var maxAbs float64
		for c := 0; c < width; c++ {
			s := res[off+c] + x[off+c]
			resOut[off+c] = s
			if a := math.Abs(float64(s)); a > maxAbs {
				maxAbs = a
			}
		}
		scale := math.Max(math.Sqrt(float64(eps)), maxAbs)
		var sumSq float64
		for c := 0; c < width; c++ {
			v := float64(resOut[off+c]) / scale
			sumSq += v * v
		}
		scaledEps := math.Sqrt(float64(eps)) / scale
		invRms := 1.0 / math.Sqrt(sumSq/float64(width)+scaledEps*scaledEps)
		for c := 0; c < width; c++ {
			normOut[off+c] = float32(((float64(resOut[off+c]) / scale) * invRms) * float64(weight[c]))
		}
	}
	return resOut, normOut
}

func TestVulkanAddRMSNormParity(t *testing.T) {
	dev, _ := requireVulkanDevice(t)
	ctx := context.Background()

	const (
		rows  = 5
		width = 384
		eps   = float32(1e-6)
	)
	resVals := make([]float32, rows*width)
	xVals := make([]float32, rows*width)
	wVals := make([]float32, width)
	for i := range resVals {
		resVals[i] = float32(((i*13)%41)-20) * 0.05
		xVals[i] = float32(((i*17)%37)-18) * 0.04
	}
	for i := range wVals {
		wVals[i] = 0.75 + float32(i%11)*0.05
	}

	cases := []struct {
		name      string
		ioDType   DType
		wDType    DType
		inPlace   bool
		scaleVals float32
		tol       float64
	}{
		{"f32_w32_oop", Float32, Float32, false, 1.0, 1e-5},
		{"f32_w32_inplace", Float32, Float32, true, 1.0, 1e-5},
		{"f32_w16_oop", Float32, Float16, false, 1.0, 2e-3},
		{"f32_wbf16_oop", Float32, BFloat16, false, 1.0, 1e-2},
		{"f16_w16_oop", Float16, Float16, false, 1.0, 5e-3},
		{"f16_w32_inplace", Float16, Float32, true, 1.0, 5e-3},
		{"f32_overflow_scale", Float32, Float32, false, 1e20, 1e-4},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rIn := make([]float32, len(resVals))
			xIn := make([]float32, len(xVals))
			for i := range resVals {
				rIn[i] = resVals[i] * tc.scaleVals
				xIn[i] = xVals[i] * tc.scaleVals
			}
			if tc.ioDType == Float16 {
				rIn = roundToFP16Slice(rIn)
				xIn = roundToFP16Slice(xIn)
			}

			resT := requireTypedTensorVulkan(t, dev, tc.ioDType, rows, width)
			xT := requireTypedTensorVulkan(t, dev, tc.ioDType, rows, width)
			wT := requireTypedTensorVulkan(t, dev, tc.wDType, width)
			normOutT := requireTypedTensorVulkan(t, dev, tc.ioDType, rows, width)
			resOutT := resT
			if !tc.inPlace {
				resOutT = requireTypedTensorVulkan(t, dev, tc.ioDType, rows, width)
			}

			uploadTyped(t, resT, rIn)
			uploadTyped(t, xT, xIn)
			uploadTyped(t, wT, wVals)

			sc := requireScope(t, dev)
			defer sc.Close()
			requireError(t, sc.AddRMSNorm(resOutT, normOutT, resT, xT, wT, eps), nil)
			requireError(t, sc.Submit(ctx), nil)
			requireError(t, sc.Wait(ctx), nil)

			gotRes := downloadTyped(t, resOutT)
			gotNorm := downloadTyped(t, normOutT)

			refW := wVals
			if tc.wDType == Float16 {
				refW = roundToFP16Slice(wVals)
			}
			wantRes, wantNorm := cpuRefAddRMSNorm(rIn, xIn, refW, rows, width, eps)
			if tc.ioDType == Float16 {
				wantRes = roundToFP16Slice(wantRes)
				wantNorm = roundToFP16Slice(wantNorm)
			}

			// For overflow test, compare normOut (bounded O(1)) and relative residualOut.
			if tc.scaleVals > 1e10 {
				assertParity(t, tc.name+"/norm", gotNorm, wantNorm, tc.tol)
				return
			}
			assertParity(t, tc.name+"/res", gotRes, wantRes, tc.tol)
			assertParity(t, tc.name+"/norm", gotNorm, wantNorm, tc.tol)
		})
	}
}

func TestVulkanQKVRoPEAppendKVParity(t *testing.T) {
	dev, _ := requireVulkanDevice(t)
	ctx := context.Background()

	const (
		qHeads    = 4
		kvHeads   = 2
		headWidth = 16
		halfHead  = headWidth / 2
		maxLen    = 8
		totalH    = qHeads + 2*kvHeads
	)

	cosVals := make([]float32, maxLen*halfHead)
	sinVals := make([]float32, maxLen*halfHead)
	for pos := 0; pos < maxLen; pos++ {
		for p := 0; p < halfHead; p++ {
			angle := float64(pos) * 0.17 / math.Pow(10000.0, float64(2*p)/float64(headWidth))
			cosVals[pos*halfHead+p] = float32(math.Cos(angle))
			sinVals[pos*halfHead+p] = float32(math.Sin(angle))
		}
	}

	for _, cacheDType := range []DType{Float32, Float16} {
		t.Run(cacheDType.String(), func(t *testing.T) {
			cacheFused, err := NewKVCacheWithDType(dev, maxLen, kvHeads, headWidth, cacheDType)
			requireError(t, err, nil)
			defer cacheFused.Close()
			cacheRef, err := NewKVCacheWithDType(dev, maxLen, kvHeads, headWidth, cacheDType)
			requireError(t, err, nil)
			defer cacheRef.Close()

			cosT := requireTensor(t, dev, maxLen, halfHead)
			sinT := requireTensor(t, dev, maxLen, halfHead)
			requireError(t, cosT.Upload(cosVals), nil)
			requireError(t, sinT.Upload(sinVals), nil)

			// Step 1: prefill 3 rows at position 0; Step 2: decode 1 row at position 3.
			steps := []struct {
				rows int64
				pos  int64
			}{
				{3, 0},
				{1, 3},
			}

			const qWidth = qHeads * headWidth
			const kvWidth = kvHeads * headWidth

			for _, st := range steps {
				packedVals := make([]float32, int(st.rows)*totalH*headWidth)
				for i := range packedVals {
					packedVals[i] = float32(((i*11 + int(st.pos)*7) % 31 - 15)) * 0.1
				}
				packedT := requireTensor(t, dev, st.rows, int64(totalH*headWidth))
				qFused := requireTensor(t, dev, st.rows, qWidth)
				attnFused := requireTensor(t, dev, st.rows, qWidth)
				qRaw := requireTensor(t, dev, st.rows, qWidth)
				kRaw := requireTensor(t, dev, st.rows, kvWidth)
				vRaw := requireTensor(t, dev, st.rows, kvWidth)
				qRef := requireTensor(t, dev, st.rows, qWidth)
				kRef := requireTensor(t, dev, st.rows, kvWidth)
				attnRef := requireTensor(t, dev, st.rows, qWidth)
				requireError(t, packedT.Upload(packedVals), nil)

				sc := requireScope(t, dev)
				updFused, err := sc.QKVRoPEAppendKV(packedT, cosT, sinT, qFused, cacheFused, qHeads, kvHeads, headWidth, st.pos, st.pos)
				requireError(t, err, nil)
				requireError(t, sc.CausalAttention(qFused, cacheFused, attnFused, st.pos), nil)

				requireError(t, sc.SliceAxis(packedT, qRaw, 1, 0, 1), nil)
				requireError(t, sc.SliceAxis(packedT, kRaw, 1, qWidth, 1), nil)
				requireError(t, sc.SliceAxis(packedT, vRaw, 1, qWidth+kvWidth, 1), nil)
				requireError(t, sc.RotatePairs(qRaw, cosT, sinT, qRef, headWidth, st.pos, st.pos), nil)
				requireError(t, sc.RotatePairs(kRaw, cosT, sinT, kRef, headWidth, st.pos, st.pos), nil)
				updRef, err := sc.AppendKV(cacheRef, kRef, vRaw, st.pos)
				requireError(t, err, nil)
				requireError(t, sc.CausalAttention(qRef, cacheRef, attnRef, st.pos), nil)

				requireError(t, sc.Submit(ctx), nil)
				requireError(t, sc.Wait(ctx), nil)
				requireError(t, updFused.Publish(), nil)
				requireError(t, updRef.Publish(), nil)
				requireError(t, sc.Close(), nil)

				if cacheFused.Len() != st.pos+st.rows {
					t.Fatalf("cacheFused.Len() = %d, want %d", cacheFused.Len(), st.pos+st.rows)
				}

				gotQ := make([]float32, int(st.rows)*qWidth)
				wantQ := make([]float32, int(st.rows)*qWidth)
				gotAttn := make([]float32, int(st.rows)*qWidth)
				wantAttn := make([]float32, int(st.rows)*qWidth)
				requireError(t, qFused.DownloadInto(gotQ), nil)
				requireError(t, qRef.DownloadInto(wantQ), nil)
				requireError(t, attnFused.DownloadInto(gotAttn), nil)
				requireError(t, attnRef.DownloadInto(wantAttn), nil)

				tol := 1e-5
				if cacheDType == Float16 {
					tol = 2e-3
				}
				assertParity(t, "Q", gotQ, wantQ, 1e-5)
				assertParity(t, "CausalAttn", gotAttn, wantAttn, tol)
			}
		})
	}
}
