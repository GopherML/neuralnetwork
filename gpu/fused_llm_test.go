package gpu

import (
	"context"
	"errors"
	"math"
	"testing"
)

func Test_Scope_SwiGLUSplit_ValidationAndCPUParity(t *testing.T) {
	var (
		dev   = newDevice(&fakeBackend{}, 1<<20)
		other = newDevice(&fakeBackend{}, 1<<20)
		ctx   = context.Background()
	)
	t.Cleanup(func() {
		requireError(t, dev.Close(), nil)
		requireError(t, other.Close(), nil)
	})

	t.Run("validation", func(t *testing.T) {
		var (
			inF32    = requireTensor(t, dev, 3, 16)
			outF32   = requireTensor(t, dev, 3, 8)
			inF16    = requireTensorWithDType(t, dev, Float16, 3, 16)
			outF16   = requireTensorWithDType(t, dev, Float16, 3, 8)
			inBF16   = requireTensorWithDType(t, dev, BFloat16, 3, 16)
			outBF16  = requireTensorWithDType(t, dev, BFloat16, 3, 8)
			in1D     = requireTensor(t, dev, 16)
			out1D    = requireTensor(t, dev, 8)
			badRows  = requireTensor(t, dev, 2, 8)
			badWidth = requireTensor(t, dev, 3, 6)
			badRank  = requireTensor(t, dev, 1, 3, 8)
			uninit   = requireTensor(t, dev, 3, 16)
			foreign  = requireTensor(t, other, 3, 16)
			closed   = requireTensor(t, dev, 3, 16)
		)
		requireError(t, inF32.Upload(make([]float32, 48)), nil)
		requireError(t, inF16.UploadFloat32As(make([]float32, 48)), nil)
		requireError(t, inBF16.UploadFloat32As(make([]float32, 48)), nil)
		requireError(t, in1D.Upload(make([]float32, 16)), nil)
		requireError(t, foreign.Upload(make([]float32, 48)), nil)
		requireError(t, closed.Upload(make([]float32, 48)), nil)
		requireError(t, closed.Close(), nil)

		type testcase struct {
			name string
			in   *Tensor
			out  *Tensor
			want error
		}
		var tests = []testcase{
			{name: "nil input", in: nil, out: outF32, want: ErrInvalid},
			{name: "nil destination", in: inF32, out: nil, want: ErrInvalid},
			{name: "dtype mismatch f32/f16", in: inF32, out: outF16, want: ErrInvalid},
			{name: "dtype mismatch f16/f32", in: inF16, out: outF32, want: ErrInvalid},
			{name: "unsupported bf16", in: inBF16, out: outBF16, want: ErrInvalid},
			{name: "rank 1", in: in1D, out: out1D, want: ErrInvalid},
			{name: "rank mismatch", in: inF32, out: badRank, want: ErrInvalid},
			{name: "leading dim mismatch", in: inF32, out: badRows, want: ErrInvalid},
			{name: "last dim not 2x", in: inF32, out: badWidth, want: ErrInvalid},
			{name: "uninitialized input", in: uninit, out: outF32, want: ErrUninitialized},
			{name: "foreign input", in: foreign, out: outF32, want: ErrInvalid},
			{name: "closed input", in: closed, out: outF32, want: ErrClosed},
		}
		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				var scope = requireScope(t, dev)
				var err = scope.SwiGLUSplit(tc.in, tc.out)
				if !errors.Is(err, tc.want) {
					t.Fatalf("SwiGLUSplit(%s) = %v, want %v", tc.name, err, tc.want)
				}
			})
		}

		// Alias check via View.
		var (
			aliasSrc, _ = dev.NewFloat32([]int64{2, 8})
			aliasDst, _ = aliasSrc.View([]int64{4, 4})
		)
		requireError(t, aliasSrc.Upload(make([]float32, 16)), nil)
		defer aliasSrc.Close()
		defer aliasDst.Close()
		var scope = requireScope(t, dev)
		if err := scope.SwiGLUSplit(aliasSrc, aliasDst); !errors.Is(err, ErrInvalid) {
			t.Fatalf("SwiGLUSplit(alias) = %v, want ErrInvalid", err)
		}
	})

	t.Run("cpu_parity_f32_and_f16", func(t *testing.T) {
		type testcase struct {
			name     string
			inShape  []int64
			outShape []int64
			dtype    DType
		}
		var tests = []testcase{
			{name: "2d_f32_vec4", inShape: []int64{3, 16}, outShape: []int64{3, 8}, dtype: Float32},
			{name: "2d_f32_tail", inShape: []int64{3, 14}, outShape: []int64{3, 7}, dtype: Float32},
			{name: "3d_f32_tail", inShape: []int64{2, 3, 10}, outShape: []int64{2, 3, 5}, dtype: Float32},
			{name: "2d_f16_vec4", inShape: []int64{3, 16}, outShape: []int64{3, 8}, dtype: Float16},
			{name: "3d_f16_tail", inShape: []int64{2, 3, 14}, outShape: []int64{2, 3, 7}, dtype: Float16},
		}
		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				var (
					inT    = requireTensorWithDType(t, dev, tc.dtype, tc.inShape...)
					outT   = requireTensorWithDType(t, dev, tc.dtype, tc.outShape...)
					n      = int(inT.state.storage.count)
					inVals = make([]float32, n)
				)
				for i := range inVals {
					inVals[i] = float32((i%13)-6) * 0.25
				}
				requireError(t, inT.UploadFloat32As(inVals), nil)

				var scope = requireScope(t, dev)
				requireError(t, scope.SwiGLUSplit(inT, outT), nil)
				requireError(t, scope.Submit(ctx), nil)
				requireError(t, scope.Wait(ctx), nil)

				var (
					hidden = int(tc.outShape[len(tc.outShape)-1])
					rows   = int(outT.state.storage.count) / hidden
					got    = make([]float32, rows*hidden)
				)
				requireError(t, outT.DownloadFloat32Into(got), nil)
				for r := range rows {
					for c := range hidden {
						var (
							g = inVals[r*2*hidden+c]
							u = inVals[r*2*hidden+hidden+c]
						)
						if tc.dtype == Float16 {
							g = Float16ToFloat32(Float32ToFloat16(g))
							u = Float16ToFloat32(Float32ToFloat16(u))
						}
						var want = fakeSiLU(g) * u
						if tc.dtype == Float16 {
							want = Float16ToFloat32(Float32ToFloat16(want))
						}
						if math.Abs(float64(got[r*hidden+c]-want)) > 1e-6 {
							t.Fatalf("row %d col %d: got %v, want %v", r, c, got[r*hidden+c], want)
						}
					}
				}
			})
		}
	})
}

func Test_Scope_QKVRoPEAppendKV_ValidationAndCPUParity(t *testing.T) {
	var (
		dev   = newDevice(&fakeBackend{}, 1<<20)
		other = newDevice(&fakeBackend{}, 1<<20)
		ctx   = context.Background()
	)
	t.Cleanup(func() {
		requireError(t, dev.Close(), nil)
		requireError(t, other.Close(), nil)
	})

	t.Run("validation", func(t *testing.T) {
		const (
			qHeads    int64 = 4
			kvHeads   int64 = 2
			headWidth int64 = 4
			capacity  int64 = 8
			rows      int64 = 2
		)
		var (
			cache, e1       = NewKVCache(dev, capacity, kvHeads, headWidth)
			otherCache, e2  = NewKVCache(other, capacity, kvHeads, headWidth)
			closedCache, e3 = NewKVCache(dev, capacity, kvHeads, headWidth)
			packed          = requireTensor(t, dev, rows, (qHeads+2*kvHeads)*headWidth)
			packedF16       = requireTensorWithDType(t, dev, Float16, rows, (qHeads+2*kvHeads)*headWidth)
			packedBadW      = requireTensor(t, dev, rows, (qHeads+2*kvHeads)*headWidth-2)
			cosTab          = requireTensor(t, dev, 8, headWidth/2)
			sinTab          = requireTensor(t, dev, 8, headWidth/2)
			sinBad          = requireTensor(t, dev, 6, headWidth/2)
			qDst            = requireTensor(t, dev, rows, qHeads*headWidth)
			qDstBad         = requireTensor(t, dev, rows, (qHeads-1)*headWidth)
		)
		requireError(t, e1, nil)
		requireError(t, e2, nil)
		requireError(t, e3, nil)
		t.Cleanup(func() {
			_ = cache.Close()
			_ = otherCache.Close()
		})
		requireError(t, closedCache.Close(), nil)
		requireError(t, packed.Upload(make([]float32, rows*(qHeads+2*kvHeads)*headWidth)), nil)
		requireError(t, packedF16.UploadFloat32As(make([]float32, rows*(qHeads+2*kvHeads)*headWidth)), nil)
		requireError(t, packedBadW.Upload(make([]float32, rows*((qHeads+2*kvHeads)*headWidth-2))), nil)
		requireError(t, cosTab.Upload(make([]float32, 8*(headWidth/2))), nil)
		requireError(t, sinTab.Upload(make([]float32, 8*(headWidth/2))), nil)
		requireError(t, sinBad.Upload(make([]float32, 6*(headWidth/2))), nil)

		type testcase struct {
			name string
			run  func(s *Scope) (*KVAppend, error)
			want error
		}
		var tests = []testcase{
			{
				name: "nil cache",
				run: func(s *Scope) (*KVAppend, error) {
					return s.QKVRoPEAppendKV(packed, cosTab, sinTab, qDst, nil, qHeads, kvHeads, headWidth, 0, 0)
				},
				want: ErrClosed,
			},
			{
				name: "closed cache",
				run: func(s *Scope) (*KVAppend, error) {
					return s.QKVRoPEAppendKV(packed, cosTab, sinTab, qDst, closedCache, qHeads, kvHeads, headWidth, 0, 0)
				},
				want: ErrClosed,
			},
			{
				name: "foreign cache",
				run: func(s *Scope) (*KVAppend, error) {
					return s.QKVRoPEAppendKV(packed, cosTab, sinTab, qDst, otherCache, qHeads, kvHeads, headWidth, 0, 0)
				},
				want: ErrInvalid,
			},
			{
				name: "zero qHeads",
				run: func(s *Scope) (*KVAppend, error) {
					return s.QKVRoPEAppendKV(packed, cosTab, sinTab, qDst, cache, 0, kvHeads, headWidth, 0, 0)
				},
				want: ErrInvalid,
			},
			{
				name: "kvHeads mismatch",
				run: func(s *Scope) (*KVAppend, error) {
					return s.QKVRoPEAppendKV(packed, cosTab, sinTab, qDst, cache, qHeads, kvHeads+1, headWidth, 0, 0)
				},
				want: ErrInvalid,
			},
			{
				name: "odd headWidth",
				run: func(s *Scope) (*KVAppend, error) {
					return s.QKVRoPEAppendKV(packed, cosTab, sinTab, qDst, cache, qHeads, kvHeads, 3, 0, 0)
				},
				want: ErrInvalid,
			},
			{
				name: "bad packed width",
				run: func(s *Scope) (*KVAppend, error) {
					return s.QKVRoPEAppendKV(packedBadW, cosTab, sinTab, qDst, cache, qHeads, kvHeads, headWidth, 0, 0)
				},
				want: ErrInvalid,
			},
			{
				name: "packed f16 rejected",
				run: func(s *Scope) (*KVAppend, error) {
					return s.QKVRoPEAppendKV(packedF16, cosTab, sinTab, qDst, cache, qHeads, kvHeads, headWidth, 0, 0)
				},
				want: ErrInvalid,
			},
			{
				name: "bad qDestination shape",
				run: func(s *Scope) (*KVAppend, error) {
					return s.QKVRoPEAppendKV(packed, cosTab, sinTab, qDstBad, cache, qHeads, kvHeads, headWidth, 0, 0)
				},
				want: ErrInvalid,
			},
			{
				name: "mismatched sine shape",
				run: func(s *Scope) (*KVAppend, error) {
					return s.QKVRoPEAppendKV(packed, cosTab, sinBad, qDst, cache, qHeads, kvHeads, headWidth, 0, 0)
				},
				want: ErrInvalid,
			},
			{
				name: "position before tableStart",
				run: func(s *Scope) (*KVAppend, error) {
					return s.QKVRoPEAppendKV(packed, cosTab, sinTab, qDst, cache, qHeads, kvHeads, headWidth, 0, 1)
				},
				want: ErrInvalid,
			},
			{
				name: "position not equal to cache length",
				run: func(s *Scope) (*KVAppend, error) {
					return s.QKVRoPEAppendKV(packed, cosTab, sinTab, qDst, cache, qHeads, kvHeads, headWidth, 1, 0)
				},
				want: ErrInvalid,
			},
			{
				name: "table out of bounds",
				run: func(s *Scope) (*KVAppend, error) {
					return s.QKVRoPEAppendKV(packed, cosTab, sinTab, qDst, cache, qHeads, kvHeads, headWidth, 7, 0)
				},
				want: ErrInvalid,
			},
		}
		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				var scope = requireScope(t, dev)
				var _, err = tc.run(scope)
				if !errors.Is(err, tc.want) {
					t.Fatalf("QKVRoPEAppendKV(%s) = %v, want %v", tc.name, err, tc.want)
				}
			})
		}
	})

	t.Run("cpu_parity_and_publish_lifecycle", func(t *testing.T) {
		for _, kvDType := range []DType{Float32, Float16} {
			t.Run(kvDType.String(), func(t *testing.T) {
				const (
					qHeads     int64 = 4
					kvHeads    int64 = 2
					headWidth  int64 = 6
					capacity   int64 = 8
					rows       int64 = 2
					tableStart int64 = 0
				)
				var (
					cache, err = NewKVCacheWithDType(dev, capacity, kvHeads, headWidth, kvDType)
					packed     = requireTensor(t, dev, rows, (qHeads+2*kvHeads)*headWidth)
					cosTab     = requireTensor(t, dev, 8, headWidth/2)
					sinTab     = requireTensor(t, dev, 8, headWidth/2)
					qDst       = requireTensor(t, dev, rows, qHeads, headWidth)
					packedVals = make([]float32, rows*(qHeads+2*kvHeads)*headWidth)
					cosVals    = make([]float32, 8*(headWidth/2))
					sinVals    = make([]float32, 8*(headWidth/2))
				)
				requireError(t, err, nil)
				t.Cleanup(func() { _ = cache.Close() })
				for i := range packedVals {
					packedVals[i] = float32((i%11)-5) * 0.25
				}
				for i := range cosVals {
					var theta = float64(i) * 0.17
					cosVals[i] = float32(math.Cos(theta))
					sinVals[i] = float32(math.Sin(theta))
				}
				requireError(t, packed.Upload(packedVals), nil)
				requireError(t, cosTab.Upload(cosVals), nil)
				requireError(t, sinTab.Upload(sinVals), nil)

				var scope = requireScope(t, dev)
				var upd *KVAppend
				upd, err = scope.QKVRoPEAppendKV(packed, cosTab, sinTab, qDst, cache, qHeads, kvHeads, headWidth, 0, tableStart)
				requireError(t, err, nil)
				// Second append to same cache while pending must fail with ErrBusy.
				if _, err = scope.QKVRoPEAppendKV(packed, cosTab, sinTab, qDst, cache, qHeads, kvHeads, headWidth, 0, tableStart); !errors.Is(err, ErrBusy) {
					t.Fatalf("second pending QKVRoPEAppendKV = %v, want ErrBusy", err)
				}
				// Wait/Publish lifecycle: Publish before Wait fails with ErrBusy.
				if err = upd.Publish(); !errors.Is(err, ErrBusy) {
					t.Fatalf("Publish before Wait = %v, want ErrBusy", err)
				}
				// Re-open clean scope since previous failed encode rejected scope.
				requireError(t, scope.Close(), nil)
				requireError(t, upd.Close(), nil)

				scope = requireScope(t, dev)
				upd, err = scope.QKVRoPEAppendKV(packed, cosTab, sinTab, qDst, cache, qHeads, kvHeads, headWidth, 0, tableStart)
				requireError(t, err, nil)
				requireError(t, scope.Submit(ctx), nil)
				requireError(t, scope.Wait(ctx), nil)
				requireError(t, upd.Publish(), nil)
				if cache.Len() != rows {
					t.Fatalf("cache.Len() = %d, want %d", cache.Len(), rows)
				}

				var gotQ = make([]float32, rows*qHeads*headWidth)
				requireError(t, qDst.DownloadInto(gotQ), nil)
				var totalWidth = (qHeads + 2*kvHeads) * headWidth
				for r := range rows {
					for h := range qHeads {
						for p := range headWidth / 2 {
							var (
								x0 = packedVals[r*totalWidth+h*headWidth+2*p]
								x1 = packedVals[r*totalWidth+h*headWidth+2*p+1]
								c  = cosVals[r*(headWidth/2)+p]
								s  = sinVals[r*(headWidth/2)+p]
								w0 = x0*c - x1*s
								w1 = x1*c + x0*s
							)
							if math.Abs(float64(gotQ[r*qHeads*headWidth+h*headWidth+2*p]-w0)) > 1e-6 ||
								math.Abs(float64(gotQ[r*qHeads*headWidth+h*headWidth+2*p+1]-w1)) > 1e-6 {
								t.Fatalf("Q mismatch at r=%d h=%d p=%d", r, h, p)
							}
						}
					}
				}
			})
		}
	})
}
