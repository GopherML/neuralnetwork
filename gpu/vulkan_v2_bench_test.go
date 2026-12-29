//go:build cgo && vulkan && !purego && (linux || darwin)

package gpu

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/GopherML/neuralnetwork/internal/vulkan"
)

func BenchmarkVulkanWaveV2_Conv2D(b *testing.B) {
	d, _ := requireVulkanDevice(b)
	ctx := context.Background()

	const (
		batch = 1
		inC   = 64
		outC  = 128
		h     = 32
		w     = 32
	)
	inRaw := makePattern(batch*inC*h*w, 0.1, 1)
	wRaw := makePattern(outC*inC*3*3, 0.05, 2)
	bRaw := makePattern(outC, 0.02, 3)

	for _, dt := range []DType{Float32, Float16} {
		b.Run(dt.String()+"_64to128_32x32_k3", func(b *testing.B) {
			inT := requireTypedTensorVulkan(b, d, dt, batch, inC, h, w)
			wT := requireTypedTensorVulkan(b, d, dt, outC, inC, 3, 3)
			biasT := requireTypedTensorVulkan(b, d, dt, outC)
			dstT := requireTypedTensorVulkan(b, d, dt, batch, outC, h, w)
			uploadTyped(b, inT, inRaw)
			uploadTyped(b, wT, wRaw)
			uploadTyped(b, biasT, bRaw)

			cfg := Conv2DConfig{
				Strides: [2]int64{1, 1}, Pads: [4]int64{1, 1, 1, 1},
				Dilations: [2]int64{1, 1}, Groups: 1, Activation: Conv2DActivationSiLU,
			}

			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				scope, err := d.NewScope()
				requireError(b, err, nil)
				requireError(b, scope.Conv2D(inT, wT, biasT, dstT, cfg), nil)
				requireError(b, scope.Submit(ctx), nil)
				requireError(b, scope.Wait(ctx), nil)
				requireError(b, scope.Close(), nil)
			}
		})
	}
}

func BenchmarkVulkanWaveV2_SDPA(b *testing.B) {
	d, _ := requireVulkanDevice(b)
	ctx := context.Background()

	const (
		batch   = 1
		heads   = 8
		seqLen  = 256
		headDim = 64
	)
	scale := float32(1.0 / math.Sqrt(float64(headDim)))
	qRaw := makePattern(batch*heads*seqLen*headDim, 0.1, 11)
	kRaw := makePattern(batch*heads*seqLen*headDim, 0.1, 12)
	vRaw := makePattern(batch*heads*seqLen*headDim, 0.1, 13)

	for _, dt := range []DType{Float32, Float16} {
		b.Run(dt.String()+"_H8_S256_D64", func(b *testing.B) {
			qT := requireTypedTensorVulkan(b, d, dt, batch, heads, seqLen, headDim)
			kT := requireTypedTensorVulkan(b, d, dt, batch, heads, seqLen, headDim)
			vT := requireTypedTensorVulkan(b, d, dt, batch, heads, seqLen, headDim)
			dstT := requireTypedTensorVulkan(b, d, dt, batch, heads, seqLen, headDim)
			uploadTyped(b, qT, qRaw)
			uploadTyped(b, kT, kRaw)
			uploadTyped(b, vT, vRaw)

			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				scope, err := d.NewScope()
				requireError(b, err, nil)
				requireError(b, scope.ScaledDotProductAttention(qT, kT, vT, nil, dstT, scale), nil)
				requireError(b, scope.Submit(ctx), nil)
				requireError(b, scope.Wait(ctx), nil)
				requireError(b, scope.Close(), nil)
			}
		})
	}
}

func BenchmarkVulkanWaveV2_LayerNorm(b *testing.B) {
	d, _ := requireVulkanDevice(b)
	ctx := context.Background()

	const (
		rows  = 1024
		width = 256
	)
	inRaw := makePattern(rows*width, 0.2, 21)
	wRaw := makePattern(width, 0.1, 22)
	bRaw := makePattern(width, 0.05, 23)

	for _, dt := range []DType{Float32, Float16} {
		b.Run(dt.String()+"_1024x256", func(b *testing.B) {
			inT := requireTypedTensorVulkan(b, d, dt, rows, width)
			wT := requireTypedTensorVulkan(b, d, dt, width)
			biasT := requireTypedTensorVulkan(b, d, dt, width)
			dstT := requireTypedTensorVulkan(b, d, dt, rows, width)
			uploadTyped(b, inT, inRaw)
			uploadTyped(b, wT, wRaw)
			uploadTyped(b, biasT, bRaw)

			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				scope, err := d.NewScope()
				requireError(b, err, nil)
				requireError(b, scope.LayerNorm(inT, wT, biasT, dstT, 1e-5), nil)
				requireError(b, scope.Submit(ctx), nil)
				requireError(b, scope.Wait(ctx), nil)
				requireError(b, scope.Close(), nil)
			}
		})
	}
}

func BenchmarkVulkanWaveV2_GridSample2D(b *testing.B) {
	d, _ := requireVulkanDevice(b)
	ctx := context.Background()

	const (
		batch    = 8
		channels = 32
		inH      = 32
		inW      = 32
		outH     = 300
		outW     = 4
	)
	inRaw := makePattern(batch*channels*inH*inW, 0.2, 31)
	gridRaw := make([]float32, batch*outH*outW*2)
	for i := range gridRaw {
		gridRaw[i] = float32(((i*37)%199)-99) * 0.009
	}

	for _, dt := range []DType{Float32, Float16} {
		b.Run(dt.String()+"_B8_C32_32x32_Q300x4", func(b *testing.B) {
			inT := requireTypedTensorVulkan(b, d, dt, batch, channels, inH, inW)
			gridT := requireTypedTensorVulkan(b, d, dt, batch, outH, outW, 2)
			dstT := requireTypedTensorVulkan(b, d, dt, batch, channels, outH, outW)
			uploadTyped(b, inT, inRaw)
			uploadTyped(b, gridT, gridRaw)

			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				scope, err := d.NewScope()
				requireError(b, err, nil)
				requireError(b, scope.GridSample2D(inT, gridT, dstT, GridSampleBilinear, GridSamplePadZeros, false), nil)
				requireError(b, scope.Submit(ctx), nil)
				requireError(b, scope.Wait(ctx), nil)
				requireError(b, scope.Close(), nil)
			}
		})
	}
}

func BenchmarkVulkanWaveV2_TopK_GatherElements(b *testing.B) {
	d, _ := requireVulkanDevice(b)
	ctx := context.Background()

	const (
		batch = 1
		nCand = 3600
		topK  = 300
		dim   = 256
	)
	scoresRaw := makePattern(batch*nCand, 0.1, 41)
	featsRaw := makePattern(batch*nCand*dim, 0.1, 42)

	for _, dt := range []DType{Float32, Float16} {
		b.Run(dt.String()+"_N3600_K300_D256", func(b *testing.B) {
			scoresT := requireTypedTensorVulkan(b, d, dt, batch, nCand)
			featsT := requireTypedTensorVulkan(b, d, dt, batch, nCand, dim)
			topValsT := requireTypedTensorVulkan(b, d, dt, batch, topK)
			topIdxT := requireTypedTensorVulkan(b, d, Int32, batch, topK)
			tiledIdxT := requireTypedTensorVulkan(b, d, Int32, batch, topK, dim)
			gatheredT := requireTypedTensorVulkan(b, d, dt, batch, topK, dim)
			uploadTyped(b, scoresT, scoresRaw)
			uploadTyped(b, featsT, featsRaw)

			topIdxView := requireViewVulkan(b, topIdxT, batch, topK, 1)

			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				scope, err := d.NewScope()
				requireError(b, err, nil)
				requireError(b, scope.TopK(scoresT, topValsT, topIdxT, -1, topK, true, true), nil)
				requireError(b, scope.Tile(topIdxView, tiledIdxT, []int64{1, 1, dim}), nil)
				requireError(b, scope.GatherElements(featsT, tiledIdxT, gatheredT, 1), nil)
				requireError(b, scope.Submit(ctx), nil)
				requireError(b, scope.Wait(ctx), nil)
				requireError(b, scope.Close(), nil)
			}
		})
	}
}

func BenchmarkVulkanWaveV2_RFDETR_Pipeline(b *testing.B) {
	// Skip cleanly if Vulkan is unavailable.
	dCheck, _ := requireVulkanDevice(b)
	_ = dCheck

	const (
		batch   = 1
		inC     = 32
		featC   = 64
		featH   = 16
		featW   = 16
		numTok  = featH * featW // 256
		heads   = 4
		headDim = featC / heads // 16
		numCls  = 80
		topK    = 64
		outDim  = 64
	)
	scale := float32(1.0 / math.Sqrt(float64(headDim)))

	imgRaw := makePattern(batch*inC*featH*featW, 0.15, 51)
	convWRaw := makePattern(featC*inC*3*3, 0.05, 52)
	convBRaw := makePattern(featC, 0.02, 53)
	lnWRaw := make([]float32, featC)
	lnBRaw := make([]float32, featC)
	for i := range lnWRaw {
		lnWRaw[i] = 1.0
	}
	clsWRaw := makePattern(featC*numCls, 0.08, 54)
	refPtsRaw := make([]float32, batch*numTok*2)
	for i := 0; i < numTok; i++ {
		refPtsRaw[i*2] = float32(i%featW)/float32(featW)*1.8 - 0.9
		refPtsRaw[i*2+1] = float32(i/featW)/float32(featH)*1.8 - 0.9
	}
	decWRaw := makePattern(batch*featC*outDim, 0.08, 55)

	configs := []struct {
		name         string
		dt           DType
		forceStaging bool
	}{
		{"F32_Default", Float32, false},
		{"F32_ForceStaging", Float32, true},
		{"F16_Default", Float16, false},
		{"F16_ForceStaging", Float16, true},
	}

	ctx := context.Background()
	for _, cfg := range configs {
		b.Run(cfg.name, func(b *testing.B) {
			var opts []vulkan.Option
			if cfg.forceStaging {
				opts = append(opts, vulkan.WithForceStaging(true))
			}
			d, rt, err := openVulkanIsolated(opts...)
			if errors.Is(err, ErrBackendUnavailable) {
				b.Skipf("Vulkan unavailable: %v", err)
			}
			requireError(b, err, nil)
			b.Cleanup(func() {
				requireError(b, d.Close(), nil)
				requireError(b, rt.Close(), nil)
			})

			dt := cfg.dt
			imgT := requireTypedTensorVulkan(b, d, dt, batch, inC, featH, featW)
			convWT := requireTypedTensorVulkan(b, d, dt, featC, inC, 3, 3)
			convBT := requireTypedTensorVulkan(b, d, dt, featC)
			featMapT := requireTypedTensorVulkan(b, d, dt, batch, featC, featH, featW)
			tokTransT := requireTypedTensorVulkan(b, d, dt, batch, numTok, featC)
			lnWT := requireTypedTensorVulkan(b, d, dt, featC)
			lnBT := requireTypedTensorVulkan(b, d, dt, featC)
			lnOutT := requireTypedTensorVulkan(b, d, dt, batch, numTok, featC)
			qkvHeadsT := requireTypedTensorVulkan(b, d, dt, batch, heads, numTok, headDim)
			sdpaOutT := requireTypedTensorVulkan(b, d, dt, batch, heads, numTok, headDim)
			sdpaFlatT := requireTypedTensorVulkan(b, d, dt, batch, numTok, featC)
			clsWT := requireTypedTensorVulkan(b, d, dt, featC, numCls)
			logitsT := requireTypedTensorVulkan(b, d, dt, numTok, numCls)
			maxScoresT := requireTypedTensorVulkan(b, d, dt, batch, numTok)
			topValsT := requireTypedTensorVulkan(b, d, dt, batch, topK)
			topIdxT := requireTypedTensorVulkan(b, d, Int32, batch, topK)
			tiledIdxT := requireTypedTensorVulkan(b, d, Int32, batch, topK, 2)
			refPtsT := requireTypedTensorVulkan(b, d, dt, batch, numTok, 2)
			selGridT := requireTypedTensorVulkan(b, d, dt, batch, topK, 2)
			sampledT := requireTypedTensorVulkan(b, d, dt, batch, featC, topK, 1)
			sampledTransT := requireTypedTensorVulkan(b, d, dt, batch, topK, featC)
			decWT := requireTypedTensorVulkan(b, d, dt, batch, featC, outDim)
			finalOutT := requireTypedTensorVulkan(b, d, dt, batch, topK, outDim)

			uploadTyped(b, imgT, imgRaw)
			uploadTyped(b, convWT, convWRaw)
			uploadTyped(b, convBT, convBRaw)
			uploadTyped(b, lnWT, lnWRaw)
			uploadTyped(b, lnBT, lnBRaw)
			uploadTyped(b, clsWT, clsWRaw)
			uploadTyped(b, refPtsT, refPtsRaw)
			uploadTyped(b, decWT, decWRaw)

			featMapFlatView := requireViewVulkan(b, featMapT, batch, featC, numTok)
			lnHeadsView := requireViewVulkan(b, lnOutT, batch, numTok, heads, headDim)
			sdpaTransView := requireViewVulkan(b, sdpaFlatT, batch, numTok, heads, headDim)
			sdpa2DView := requireViewVulkan(b, sdpaFlatT, numTok, featC)
			logits3DView := requireViewVulkan(b, logitsT, batch, numTok, numCls)
			topIdx3DView := requireViewVulkan(b, topIdxT, batch, topK, 1)
			selGrid4DView := requireViewVulkan(b, selGridT, batch, topK, 1, 2)
			sampled3DView := requireViewVulkan(b, sampledT, batch, featC, topK)

			convCfg := Conv2DConfig{
				Strides: [2]int64{1, 1}, Pads: [4]int64{1, 1, 1, 1},
				Dilations: [2]int64{1, 1}, Groups: 1, Activation: Conv2DActivationSiLU,
			}

			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				scope, err := d.NewScope()
				requireError(b, err, nil)
				requireError(b, scope.Conv2D(imgT, convWT, convBT, featMapT, convCfg), nil)
				requireError(b, scope.Transpose(featMapFlatView, tokTransT, []int{0, 2, 1}), nil)
				requireError(b, scope.LayerNorm(tokTransT, lnWT, lnBT, lnOutT, 1e-5), nil)
				requireError(b, scope.Transpose(lnHeadsView, qkvHeadsT, []int{0, 2, 1, 3}), nil)
				requireError(b, scope.ScaledDotProductAttention(qkvHeadsT, qkvHeadsT, qkvHeadsT, nil, sdpaOutT, scale), nil)
				requireError(b, scope.Transpose(sdpaOutT, sdpaTransView, []int{0, 2, 1, 3}), nil)
				requireError(b, scope.MatMul(sdpa2DView, clsWT, logitsT), nil)
				requireError(b, scope.ReduceMax(logits3DView, maxScoresT, -1), nil)
				requireError(b, scope.TopK(maxScoresT, topValsT, topIdxT, -1, topK, true, true), nil)
				requireError(b, scope.Tile(topIdx3DView, tiledIdxT, []int64{1, 1, 2}), nil)
				requireError(b, scope.GatherElements(refPtsT, tiledIdxT, selGridT, 1), nil)
				requireError(b, scope.GridSample2D(featMapT, selGrid4DView, sampledT, GridSampleBilinear, GridSamplePadZeros, false), nil)
				requireError(b, scope.Transpose(sampled3DView, sampledTransT, []int{0, 2, 1}), nil)
				requireError(b, scope.BatchedMatMul(sampledTransT, decWT, finalOutT), nil)
				requireError(b, scope.Submit(ctx), nil)
				requireError(b, scope.Wait(ctx), nil)
				requireError(b, scope.Close(), nil)
			}
		})
	}
}
