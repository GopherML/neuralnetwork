//go:build darwin && arm64 && cgo && metal && !purego

package gpu

import (
	"context"
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
	"time"
)

// BenchmarkMetalMiniLMSmallMFP16vsFP32 compares FP16 vs FP32 on small-M
// MiniLM-L6-v2 projections (M=8: 384x384, 384x1536, 1536x384), additional
// small-M and large-M guard shapes (both NT and NN), and a 6-layer simulated
// MiniLM-L6-v2 encoder forward pass.
func BenchmarkMetalMiniLMSmallMFP16vsFP32(b *testing.B) {
	const dispatchesPerScope = 10

	type matmulCase struct {
		name              string
		rows, inner, cols int64
		transposed        bool
	}
	var cases = []matmulCase{
		{name: "MatMulRT_M8_K384_N384", rows: 8, inner: 384, cols: 384, transposed: true},
		{name: "MatMulRT_M8_K384_N1536", rows: 8, inner: 384, cols: 1536, transposed: true},
		{name: "MatMulRT_M8_K1536_N384", rows: 8, inner: 1536, cols: 384, transposed: true},
		{name: "MatMulRT_M4_K384_N384", rows: 4, inner: 384, cols: 384, transposed: true},
		{name: "MatMulRT_M16_K384_N1536", rows: 16, inner: 384, cols: 1536, transposed: true},
		{name: "MatMulRT_M32_K384_N1536", rows: 32, inner: 384, cols: 1536, transposed: true},
		{name: "MatMulRT_M64_K384_N1536", rows: 64, inner: 384, cols: 1536, transposed: true},
		{name: "MatMulRT_M32_K2048_N8192", rows: 32, inner: 2048, cols: 8192, transposed: true},
		{name: "MatMulRT_M64_K2048_N8192", rows: 64, inner: 2048, cols: 8192, transposed: true},
		{name: "MatMulNN_M8_K384_N384", rows: 8, inner: 384, cols: 384, transposed: false},
		{name: "MatMulNN_M8_K384_N1536", rows: 8, inner: 384, cols: 1536, transposed: false},
		{name: "MatMulNN_M8_K1536_N384", rows: 8, inner: 1536, cols: 384, transposed: false},
	}

	for _, tc := range cases {
		for _, dtype := range []DType{Float32, Float16} {
			b.Run(fmt.Sprintf("%s/%s", tc.name, dtype), func(b *testing.B) {
				var (
					dev    = requireMetalDevice(b)
					ctx    = context.Background()
					left   = requireTensorWithDType(b, dev, dtype, tc.rows, tc.inner)
					output = requireTensorWithDType(b, dev, dtype, tc.rows, tc.cols)
					random = rand.New(rand.NewPCG(0x6e6e33, uint64(tc.rows*1000003+tc.inner*1009+tc.cols)))
					right  *Tensor
				)
				if tc.transposed {
					right = requireTensorWithDType(b, dev, dtype, tc.cols, tc.inner)
				} else {
					right = requireTensorWithDType(b, dev, dtype, tc.inner, tc.cols)
				}
				var (
					leftValues  = make([]float32, tc.rows*tc.inner)
					rightValues = make([]float32, tc.inner*tc.cols)
				)
				for i := range leftValues {
					leftValues[i] = 0.25 * (2*random.Float32() - 1)
				}
				for i := range rightValues {
					rightValues[i] = 0.25 * (2*random.Float32() - 1)
				}
				requireError(b, left.UploadFloat32As(leftValues), nil)
				requireError(b, right.UploadFloat32As(rightValues), nil)
				leftValues = nil
				rightValues = nil

				runBatch := func() (elapsed time.Duration) {
					var (
						start    = time.Now()
						scope, e = dev.NewScope()
					)
					requireError(b, e, nil)
					defer scope.Close()
					for range dispatchesPerScope {
						if tc.transposed {
							requireError(b, scope.MatMulRightTranspose(left, right, output), nil)
						} else {
							requireError(b, scope.MatMul(left, right, output), nil)
						}
					}
					requireError(b, scope.Submit(ctx), nil)
					requireError(b, scope.Wait(ctx), nil)
					requireError(b, scope.Close(), nil)
					return time.Since(start)
				}
				for range 3 {
					runBatch()
				}
				var total time.Duration
				b.ReportAllocs()
				b.ResetTimer()
				for b.Loop() {
					total += runBatch()
				}
				b.StopTimer()
				var (
					usPerDisp = float64(total.Nanoseconds()) / float64(b.N*dispatchesPerScope) / 1e3
					bytes     = float64(left.Bytes() + right.Bytes() + output.Bytes())
					gbPerSec  = (bytes / 1e9) / (usPerDisp / 1e6)
				)
				b.ReportMetric(usPerDisp, "us/disp")
				b.ReportMetric(gbPerSec, "GB/s")
			})
		}
	}

	// Simulated 6-layer all-MiniLM-L6-v2 forward pass (M=8, hidden=384, heads=12, headDim=32, FFN=1536).
	for _, dtype := range []DType{Float32, Float16} {
		b.Run(fmt.Sprintf("MiniLM_6Layer_M8/%s", dtype), func(b *testing.B) {
			benchmarkMetalMiniLM6Layer(b, dtype, 8)
		})
	}
}

func benchmarkMetalMiniLM6Layer(b *testing.B, dtype DType, seqLen int64) {
	const (
		layers    = 6
		hidden    = int64(384)
		heads     = int64(12)
		headDim   = int64(32)
		ffnDim    = int64(1536)
		lnEpsilon = float32(1e-12)
	)
	var (
		dev    = requireMetalDevice(b)
		ctx    = context.Background()
		random = rand.New(rand.NewPCG(0x6e6e34, uint64(seqLen*1009+int64(dtype))))
		scale  = float32(1.0 / math.Sqrt(float64(headDim)))
	)
	makeFilled := func(shape ...int64) *Tensor {
		var t = requireTensorWithDType(b, dev, dtype, shape...)
		var vals = make([]float32, t.state.storage.count)
		for i := range vals {
			vals[i] = 0.05 * (2*random.Float32() - 1)
		}
		requireError(b, t.UploadFloat32As(vals), nil)
		return t
	}
	makeOnes := func(shape ...int64) *Tensor {
		var t = requireTensorWithDType(b, dev, dtype, shape...)
		var vals = make([]float32, t.state.storage.count)
		for i := range vals {
			vals[i] = 1.0
		}
		requireError(b, t.UploadFloat32As(vals), nil)
		return t
	}
	makeView := func(src *Tensor, shape ...int64) *Tensor {
		var v, err = src.View(shape)
		requireError(b, err, nil)
		b.Cleanup(func() { requireError(b, v.Close(), nil) })
		return v
	}

	type layerWeights struct {
		wQ, bQ     *Tensor
		wK, bK     *Tensor
		wV, bV     *Tensor
		wO, bO     *Tensor
		ln1W, ln1B *Tensor
		wUp, bUp   *Tensor
		wDn, bDn   *Tensor
		ln2W, ln2B *Tensor
	}
	var weights = make([]layerWeights, layers)
	for i := range weights {
		weights[i] = layerWeights{
			wQ:   makeFilled(hidden, hidden),
			bQ:   makeFilled(hidden),
			wK:   makeFilled(hidden, hidden),
			bK:   makeFilled(hidden),
			wV:   makeFilled(hidden, hidden),
			bV:   makeFilled(hidden),
			wO:   makeFilled(hidden, hidden),
			bO:   makeFilled(hidden),
			ln1W: makeOnes(hidden),
			ln1B: makeFilled(hidden),
			wUp:  makeFilled(ffnDim, hidden),
			bUp:  makeFilled(ffnDim),
			wDn:  makeFilled(hidden, ffnDim),
			bDn:  makeFilled(hidden),
			ln2W: makeOnes(hidden),
			ln2B: makeFilled(hidden),
		}
	}

	var (
		xIn        = makeFilled(seqLen, hidden)
		xCur       = requireTensorWithDType(b, dev, dtype, seqLen, hidden)
		xNext      = requireTensorWithDType(b, dev, dtype, seqLen, hidden)
		qProj      = requireTensorWithDType(b, dev, dtype, seqLen, hidden)
		kProj      = requireTensorWithDType(b, dev, dtype, seqLen, hidden)
		vProj      = requireTensorWithDType(b, dev, dtype, seqLen, hidden)
		qProj4D    = makeView(qProj, 1, seqLen, heads, headDim)
		kProj4D    = makeView(kProj, 1, seqLen, heads, headDim)
		vProj4D    = makeView(vProj, 1, seqLen, heads, headDim)
		qHeads     = requireTensorWithDType(b, dev, dtype, 1, heads, seqLen, headDim)
		kHeads     = requireTensorWithDType(b, dev, dtype, 1, heads, seqLen, headDim)
		vHeads     = requireTensorWithDType(b, dev, dtype, 1, heads, seqLen, headDim)
		attnHeads  = requireTensorWithDType(b, dev, dtype, 1, heads, seqLen, headDim)
		attnPerm   = requireTensorWithDType(b, dev, dtype, 1, seqLen, heads, headDim)
		attnFlat   = makeView(attnPerm, seqLen, hidden)
		attnOut    = requireTensorWithDType(b, dev, dtype, seqLen, hidden)
		resid1     = requireTensorWithDType(b, dev, dtype, seqLen, hidden)
		norm1      = requireTensorWithDType(b, dev, dtype, seqLen, hidden)
		ffnMid     = requireTensorWithDType(b, dev, dtype, seqLen, ffnDim)
		ffnAct     = requireTensorWithDType(b, dev, dtype, seqLen, ffnDim)
		ffnOut     = requireTensorWithDType(b, dev, dtype, seqLen, hidden)
		resid2     = requireTensorWithDType(b, dev, dtype, seqLen, hidden)
		permToHead = []int{0, 2, 1, 3}
	)

	runOnce := func() (elapsed time.Duration) {
		var (
			start    = time.Now()
			scope, e = dev.NewScope()
		)
		requireError(b, e, nil)
		defer scope.Close()
		requireError(b, scope.Copy(xIn, xCur), nil)
		var cur, next = xCur, xNext
		for i := range weights {
			var w = &weights[i]
			requireError(b, scope.MatMulRightTranspose(cur, w.wQ, qProj), nil)
			requireError(b, scope.AddRowVector(qProj, w.bQ), nil)
			requireError(b, scope.MatMulRightTranspose(cur, w.wK, kProj), nil)
			requireError(b, scope.AddRowVector(kProj, w.bK), nil)
			requireError(b, scope.MatMulRightTranspose(cur, w.wV, vProj), nil)
			requireError(b, scope.AddRowVector(vProj, w.bV), nil)
			requireError(b, scope.Transpose(qProj4D, qHeads, permToHead), nil)
			requireError(b, scope.Transpose(kProj4D, kHeads, permToHead), nil)
			requireError(b, scope.Transpose(vProj4D, vHeads, permToHead), nil)
			requireError(b, scope.ScaledDotProductAttention(qHeads, kHeads, vHeads, nil, attnHeads, scale), nil)
			requireError(b, scope.Transpose(attnHeads, attnPerm, permToHead), nil)
			requireError(b, scope.MatMulRightTranspose(attnFlat, w.wO, attnOut), nil)
			requireError(b, scope.AddRowVector(attnOut, w.bO), nil)
			requireError(b, scope.Add(cur, attnOut, resid1), nil)
			requireError(b, scope.LayerNorm(resid1, w.ln1W, w.ln1B, norm1, lnEpsilon), nil)
			requireError(b, scope.MatMulRightTranspose(norm1, w.wUp, ffnMid), nil)
			requireError(b, scope.AddRowVector(ffnMid, w.bUp), nil)
			requireError(b, scope.GELU(ffnMid, ffnAct), nil)
			requireError(b, scope.MatMulRightTranspose(ffnAct, w.wDn, ffnOut), nil)
			requireError(b, scope.AddRowVector(ffnOut, w.bDn), nil)
			requireError(b, scope.Add(norm1, ffnOut, resid2), nil)
			requireError(b, scope.LayerNorm(resid2, w.ln2W, w.ln2B, next, lnEpsilon), nil)
			cur, next = next, cur
		}
		requireError(b, scope.Submit(ctx), nil)
		requireError(b, scope.Wait(ctx), nil)
		requireError(b, scope.Close(), nil)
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
}
