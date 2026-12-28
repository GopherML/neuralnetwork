//go:build darwin && arm64 && cgo && metal && !purego

package gpu

import (
	"context"
	"fmt"
	"math"
	"testing"
	"time"
)

// Benchmark_FusedLLM16LayerMetal compares baseline unfused QKV/RoPE/KVAppend +
// Gate/Up SwiGLU (9 dispatches/layer = 144 dispatches/scope) against fused
// QKVRoPEAppendKV + SwiGLUSplit (2 dispatches/layer = 32 dispatches/scope)
// across 16 Llama-3.2-1B layers (qHeads=32, kvHeads=8, headWidth=64,
// hiddenDim=8192) for decode (rows=1) and prefill (rows=64, rows=128).
func Benchmark_FusedLLM16LayerMetal(b *testing.B) {
	const (
		layers    = 16
		qHeads    = int64(32)
		kvHeads   = int64(8)
		headWidth = int64(64)
		hiddenDim = int64(8192)
		capacity  = int64(256)
	)
	type modeCase struct {
		name     string
		rows     int64
		position int64
	}
	var modes = []modeCase{
		{name: "Decode_M1_Pos128", rows: 1, position: 128},
		{name: "Prefill_M64_Pos0", rows: 64, position: 0},
		{name: "Prefill_M128_Pos0", rows: 128, position: 0},
	}

	for _, mode := range modes {
		for _, kvDType := range []DType{Float32, Float16} {
			var (
				qWidth     = qHeads * headWidth
				kvWidth    = kvHeads * headWidth
				totalQKV   = qWidth + 2*kvWidth
				halfHead   = headWidth / 2
				prefixName = fmt.Sprintf("%s/KV_%s", mode.name, kvDType)
			)

			b.Run(prefixName+"/Baseline_144disp", func(b *testing.B) {
				var (
					dev    = requireMetalDevice(b)
					ctx    = context.Background()
					packed = requireTensor(b, dev, mode.rows, totalQKV)
					gateUp = requireTensor(b, dev, mode.rows, 2*hiddenDim)
					cosTab = requireTensor(b, dev, capacity, halfHead)
					sinTab = requireTensor(b, dev, capacity, halfHead)
					qRaw   = requireTensor(b, dev, mode.rows, qWidth)
					kRaw   = requireTensor(b, dev, mode.rows, kvWidth)
					vRaw   = requireTensor(b, dev, mode.rows, kvWidth)
					qRot   = requireTensor(b, dev, mode.rows, qWidth)
					kRot   = requireTensor(b, dev, mode.rows, kvWidth)
					gSlice = requireTensor(b, dev, mode.rows, hiddenDim)
					uSlice = requireTensor(b, dev, mode.rows, hiddenDim)
					ffnOut = requireTensor(b, dev, mode.rows, hiddenDim)
					caches = make([]*KVCache, layers)
					err    error
				)
				for i := range caches {
					if caches[i], err = NewKVCacheWithDType(dev, capacity, kvHeads, headWidth, kvDType); err != nil {
						b.Fatalf("NewKVCacheWithDType: %v", err)
					}
					var c = caches[i]
					b.Cleanup(func() { requireError(b, c.Close(), nil) })
				}
				var (
					cosData = make([]float32, capacity*halfHead)
					sinData = make([]float32, capacity*halfHead)
				)
				for i := range cosData {
					var theta = float64(i) * 0.017
					cosData[i] = float32(math.Cos(theta))
					sinData[i] = float32(math.Sin(theta))
				}
				requireError(b, packed.Upload(attentionValues(mode.rows*totalQKV, 901, 0.5)), nil)
				requireError(b, gateUp.Upload(attentionValues(mode.rows*2*hiddenDim, 902, 0.5)), nil)
				requireError(b, cosTab.Upload(cosData), nil)
				requireError(b, sinTab.Upload(sinData), nil)

				if mode.position > 0 {
					var (
						kSeed   = requireTensor(b, dev, mode.position, kvWidth)
						vSeed   = requireTensor(b, dev, mode.position, kvWidth)
						sSeed   *Scope
						seedUpd = make([]*KVAppend, layers)
					)
					sSeed, err = dev.NewScope()
					requireError(b, err, nil)
					requireError(b, kSeed.Upload(attentionValues(mode.position*kvWidth, 903, 0.5)), nil)
					requireError(b, vSeed.Upload(attentionValues(mode.position*kvWidth, 904, 0.5)), nil)
					for i, c := range caches {
						seedUpd[i], err = sSeed.AppendKV(c, kSeed, vSeed, 0)
						requireError(b, err, nil)
					}
					requireError(b, sSeed.Submit(ctx), nil)
					requireError(b, sSeed.Wait(ctx), nil)
					requireError(b, sSeed.Close(), nil)
					for _, u := range seedUpd {
						requireError(b, u.Publish(), nil)
					}
				}

				var updates = make([]*KVAppend, layers)
				runOnce := func() (elapsed time.Duration) {
					var (
						start    = time.Now()
						scope, e = dev.NewScope()
					)
					requireError(b, e, nil)
					defer scope.Close()
					for i, cache := range caches {
						requireError(b, scope.SliceAxis(packed, qRaw, 1, 0, 1), nil)
						requireError(b, scope.SliceAxis(packed, kRaw, 1, int(qWidth), 1), nil)
						requireError(b, scope.SliceAxis(packed, vRaw, 1, int(qWidth+kvWidth), 1), nil)
						requireError(b, scope.RotatePairs(qRaw, cosTab, sinTab, qRot, headWidth, mode.position, 0), nil)
						requireError(b, scope.RotatePairs(kRaw, cosTab, sinTab, kRot, headWidth, mode.position, 0), nil)
						if updates[i], e = scope.AppendKV(cache, kRot, vRaw, mode.position); e != nil {
							b.Fatalf("AppendKV: %v", e)
						}
						requireError(b, scope.SliceAxis(gateUp, gSlice, 1, 0, 1), nil)
						requireError(b, scope.SliceAxis(gateUp, uSlice, 1, int(hiddenDim), 1), nil)
						requireError(b, scope.SwiGLU(gSlice, uSlice, ffnOut), nil)
					}
					requireError(b, scope.Submit(ctx), nil)
					requireError(b, scope.Wait(ctx), nil)
					requireError(b, scope.Close(), nil)
					for i, upd := range updates {
						requireError(b, upd.Close(), nil)
						updates[i] = nil
					}
					return time.Since(start)
				}
				for range 3 {
					runOnce()
				}
				var total time.Duration
				b.ReportAllocs()
				b.ResetTimer()
				for b.Loop() {
					total += runOnce()
				}
				b.StopTimer()
				b.ReportMetric(float64(total.Nanoseconds())/float64(b.N)/1e3, "us/op")
				b.ReportMetric(float64(layers*9), "dispatches/op")
			})

			b.Run(prefixName+"/Fused_32disp", func(b *testing.B) {
				var (
					dev    = requireMetalDevice(b)
					ctx    = context.Background()
					packed = requireTensor(b, dev, mode.rows, totalQKV)
					gateUp = requireTensor(b, dev, mode.rows, 2*hiddenDim)
					cosTab = requireTensor(b, dev, capacity, halfHead)
					sinTab = requireTensor(b, dev, capacity, halfHead)
					qRot   = requireTensor(b, dev, mode.rows, qWidth)
					ffnOut = requireTensor(b, dev, mode.rows, hiddenDim)
					caches = make([]*KVCache, layers)
					err    error
				)
				for i := range caches {
					if caches[i], err = NewKVCacheWithDType(dev, capacity, kvHeads, headWidth, kvDType); err != nil {
						b.Fatalf("NewKVCacheWithDType: %v", err)
					}
					var c = caches[i]
					b.Cleanup(func() { requireError(b, c.Close(), nil) })
				}
				var (
					cosData = make([]float32, capacity*halfHead)
					sinData = make([]float32, capacity*halfHead)
				)
				for i := range cosData {
					var theta = float64(i) * 0.017
					cosData[i] = float32(math.Cos(theta))
					sinData[i] = float32(math.Sin(theta))
				}
				requireError(b, packed.Upload(attentionValues(mode.rows*totalQKV, 901, 0.5)), nil)
				requireError(b, gateUp.Upload(attentionValues(mode.rows*2*hiddenDim, 902, 0.5)), nil)
				requireError(b, cosTab.Upload(cosData), nil)
				requireError(b, sinTab.Upload(sinData), nil)

				if mode.position > 0 {
					var (
						kSeed   = requireTensor(b, dev, mode.position, kvWidth)
						vSeed   = requireTensor(b, dev, mode.position, kvWidth)
						sSeed   *Scope
						seedUpd = make([]*KVAppend, layers)
					)
					sSeed, err = dev.NewScope()
					requireError(b, err, nil)
					requireError(b, kSeed.Upload(attentionValues(mode.position*kvWidth, 903, 0.5)), nil)
					requireError(b, vSeed.Upload(attentionValues(mode.position*kvWidth, 904, 0.5)), nil)
					for i, c := range caches {
						seedUpd[i], err = sSeed.AppendKV(c, kSeed, vSeed, 0)
						requireError(b, err, nil)
					}
					requireError(b, sSeed.Submit(ctx), nil)
					requireError(b, sSeed.Wait(ctx), nil)
					requireError(b, sSeed.Close(), nil)
					for _, u := range seedUpd {
						requireError(b, u.Publish(), nil)
					}
				}

				var updates = make([]*KVAppend, layers)
				runOnce := func() (elapsed time.Duration) {
					var (
						start    = time.Now()
						scope, e = dev.NewScope()
					)
					requireError(b, e, nil)
					defer scope.Close()
					for i, cache := range caches {
						if updates[i], e = scope.QKVRoPEAppendKV(
							packed, cosTab, sinTab, qRot, cache,
							qHeads, kvHeads, headWidth, mode.position, 0,
						); e != nil {
							b.Fatalf("QKVRoPEAppendKV: %v", e)
						}
						requireError(b, scope.SwiGLUSplit(gateUp, ffnOut), nil)
					}
					requireError(b, scope.Submit(ctx), nil)
					requireError(b, scope.Wait(ctx), nil)
					requireError(b, scope.Close(), nil)
					for i, upd := range updates {
						requireError(b, upd.Close(), nil)
						updates[i] = nil
					}
					return time.Since(start)
				}
				for range 3 {
					runOnce()
				}
				var total time.Duration
				b.ReportAllocs()
				b.ResetTimer()
				for b.Loop() {
					total += runOnce()
				}
				b.StopTimer()
				b.ReportMetric(float64(total.Nanoseconds())/float64(b.N)/1e3, "us/op")
				b.ReportMetric(float64(layers*2), "dispatches/op")
			})
		}
	}
}

// Benchmark_DecodeStep16LayerAllocsMetal exercises a realistic 16-layer single-token
// decode step inside one gpu.Scope (QKVRoPEAppendKV, CausalAttention, AddRMSNorm,
// SwiGLUSplit, MatMulRightTranspose, and ArgMax) to guard steady-state heap
// allocations against regressions.
func Benchmark_DecodeStep16LayerAllocsMetal(b *testing.B) {
	const (
		layers    = 16
		qHeads    = int64(32)
		kvHeads   = int64(8)
		headWidth = int64(64)
		modelDim  = qHeads * headWidth // 2048
		hiddenDim = int64(8192)
		vocabSize = int64(1024)
		capacity  = int64(256)
		position  = int64(128)
		epsilon   = float32(1e-5)
	)
	var (
		dev       = requireMetalDevice(b)
		ctx       = context.Background()
		kvWidth   = kvHeads * headWidth
		totalQKV  = modelDim + 2*kvWidth
		halfHead  = headWidth / 2
		packed    = requireTensor(b, dev, 1, totalQKV)
		qRot      = requireTensor(b, dev, 1, modelDim)
		attnOut   = requireTensor(b, dev, 1, modelDim)
		residual  = requireTensor(b, dev, 1, modelDim)
		resOut    = requireTensor(b, dev, 1, modelDim)
		normOut   = requireTensor(b, dev, 1, modelDim)
		normW     = requireTensor(b, dev, modelDim)
		gateUp    = requireTensor(b, dev, 1, 2*hiddenDim)
		ffnOut    = requireTensor(b, dev, 1, hiddenDim)
		cosTab    = requireTensor(b, dev, capacity, halfHead)
		sinTab    = requireTensor(b, dev, capacity, halfHead)
		lmHeadW   = requireTensor(b, dev, vocabSize, modelDim)
		logits    = requireTensor(b, dev, 1, vocabSize)
		argmaxDst *Tensor
		caches    = make([]*KVCache, layers)
		err       error
	)
	if argmaxDst, err = dev.NewInt32([]int64{1, 1}); err != nil {
		b.Fatalf("NewInt32: %v", err)
	}
	b.Cleanup(func() { requireError(b, argmaxDst.Close(), nil) })
	for i := range caches {
		if caches[i], err = NewKVCacheWithDType(dev, capacity, kvHeads, headWidth, Float16); err != nil {
			b.Fatalf("NewKVCacheWithDType: %v", err)
		}
		var c = caches[i]
		b.Cleanup(func() { requireError(b, c.Close(), nil) })
	}

	var (
		cosData = make([]float32, capacity*halfHead)
		sinData = make([]float32, capacity*halfHead)
	)
	for i := range cosData {
		var theta = float64(i) * 0.017
		cosData[i] = float32(math.Cos(theta))
		sinData[i] = float32(math.Sin(theta))
	}
	requireError(b, packed.Upload(attentionValues(totalQKV, 911, 0.5)), nil)
	requireError(b, residual.Upload(attentionValues(modelDim, 912, 0.5)), nil)
	requireError(b, normW.Upload(attentionValues(modelDim, 913, 0.5)), nil)
	requireError(b, gateUp.Upload(attentionValues(2*hiddenDim, 914, 0.5)), nil)
	requireError(b, cosTab.Upload(cosData), nil)
	requireError(b, sinTab.Upload(sinData), nil)
	requireError(b, lmHeadW.Upload(attentionValues(vocabSize*modelDim, 915, 0.1)), nil)

	var (
		kSeed   = requireTensor(b, dev, position, kvWidth)
		vSeed   = requireTensor(b, dev, position, kvWidth)
		seedUpd = make([]*KVAppend, layers)
		sSeed   *Scope
	)
	sSeed, err = dev.NewScope()
	requireError(b, err, nil)
	requireError(b, kSeed.Upload(attentionValues(position*kvWidth, 916, 0.5)), nil)
	requireError(b, vSeed.Upload(attentionValues(position*kvWidth, 917, 0.5)), nil)
	for i, c := range caches {
		seedUpd[i], err = sSeed.AppendKV(c, kSeed, vSeed, 0)
		requireError(b, err, nil)
	}
	requireError(b, sSeed.Submit(ctx), nil)
	requireError(b, sSeed.Wait(ctx), nil)
	requireError(b, sSeed.Close(), nil)
	for _, u := range seedUpd {
		requireError(b, u.Publish(), nil)
	}

	var updates = make([]*KVAppend, layers)
	runOnce := func() {
		var scope, e = dev.NewScope()
		requireError(b, e, nil)
		for i, cache := range caches {
			if updates[i], e = scope.QKVRoPEAppendKV(
				packed, cosTab, sinTab, qRot, cache,
				qHeads, kvHeads, headWidth, position, 0,
			); e != nil {
				b.Fatalf("QKVRoPEAppendKV: %v", e)
			}
			requireError(b, scope.CausalAttention(qRot, cache, attnOut, position), nil)
			requireError(b, scope.AddRMSNorm(resOut, normOut, residual, attnOut, normW, epsilon), nil)
			requireError(b, scope.SwiGLUSplit(gateUp, ffnOut), nil)
		}
		requireError(b, scope.MatMulRightTranspose(normOut, lmHeadW, logits), nil)
		requireError(b, scope.ArgMax(logits, argmaxDst), nil)
		requireError(b, scope.Submit(ctx), nil)
		requireError(b, scope.Wait(ctx), nil)
		requireError(b, scope.Close(), nil)
		for i, upd := range updates {
			requireError(b, upd.Close(), nil)
			updates[i] = nil
		}
	}

	for range 3 {
		runOnce()
	}
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		runOnce()
	}
}
