package gpu

import (
	"context"
	"errors"
	"math"
	"slices"
	"testing"
)

func Test_Int32DTypeAndTransfers(t *testing.T) {
	if !Int32.Valid() || Int32.IsQuantized() || Int32.is16Bit() || Int32.isFloating() {
		t.Fatalf("unexpected Int32 flags: valid=%t quant=%t 16bit=%t float=%t",
			Int32.Valid(), Int32.IsQuantized(), Int32.is16Bit(), Int32.isFloating())
	}
	if Int32.Bytes() != 4 || Int32.BlockSize() != 1 || Int32.BlockBytes() != 4 || Int32.String() != "int32" {
		t.Fatalf("unexpected Int32 metadata: bytes=%d blockSize=%d blockBytes=%d str=%q",
			Int32.Bytes(), Int32.BlockSize(), Int32.BlockBytes(), Int32.String())
	}

	var (
		b   fakeBackend
		dev = newDevice(&b, 4096)
	)
	t.Cleanup(func() { requireError(t, dev.Close(), nil) })

	var (
		i32, err = dev.NewInt32([]int64{4})
		f32      = requireTensor(t, dev, 4)
	)
	requireError(t, err, nil)
	t.Cleanup(func() { requireError(t, i32.Close(), nil) })

	if i32.DType() != Int32 || i32.Bytes() != 16 {
		t.Fatalf("i32 metadata = (%s, %d), want (int32, 16)", i32.DType(), i32.Bytes())
	}
	// Reject wrong transfer APIs.
	requireError(t, i32.DownloadInt32Into(make([]int32, 4)), ErrUninitialized)
	requireError(t, i32.Upload([]float32{1, 2, 3, 4}), ErrInvalid)
	requireError(t, i32.UploadBits([]uint16{1, 2, 3, 4}), ErrInvalid)
	requireError(t, i32.UploadFloat32As([]float32{1, 2, 3, 4}), ErrInvalid)
	requireError(t, f32.UploadInt32([]int32{1, 2, 3, 4}), ErrInvalid)
	requireError(t, i32.UploadInt32([]int32{1, 2}), ErrInvalid)

	var want = []int32{0, 128255, -7, math.MaxInt32}
	requireError(t, i32.UploadInt32(want), nil)
	requireError(t, i32.DownloadInto(make([]float32, 4)), ErrInvalid)
	requireError(t, i32.DownloadFloat32Into(make([]float32, 4)), ErrInvalid)

	var got = make([]int32, 4)
	requireError(t, i32.DownloadInt32Into(got), nil)
	if !slices.Equal(got, want) {
		t.Fatalf("DownloadInt32Into = %v, want %v", got, want)
	}

	// Verify >16 elements heap fallback path.
	var large, largeErr = dev.NewInt32([]int64{24})
	requireError(t, largeErr, nil)
	t.Cleanup(func() { requireError(t, large.Close(), nil) })
	var largeWant = make([]int32, 24)
	for i := range largeWant {
		largeWant[i] = int32(i*17 - 10)
	}
	requireError(t, large.UploadInt32(largeWant), nil)
	var largeGot = make([]int32, 24)
	requireError(t, large.DownloadInt32Into(largeGot), nil)
	if !slices.Equal(largeGot, largeWant) {
		t.Fatalf("large DownloadInt32Into = %v, want %v", largeGot, largeWant)
	}

	// Verify float-only ops reject Int32 tensors.
	var (
		i32Mat  = requireTensorWithDType(t, dev, Int32, 2, 2)
		f32Mat  = requireTensor(t, dev, 2, 2)
		f32Dst  = requireTensor(t, dev, 2, 2)
		bf16Mat = requireTensorWithDType(t, dev, BFloat16, 2, 2)
	)
	requireError(t, i32Mat.UploadInt32([]int32{1, 2, 3, 4}), nil)
	requireError(t, f32Mat.Upload([]float32{1, 2, 3, 4}), nil)
	requireError(t, bf16Mat.UploadBits([]uint16{0x3f80, 0x4000, 0x4040, 0x4080}), nil)
	var rejectCases = []struct {
		name string
		run  func(s *Scope) error
	}{
		{name: "Cast src int32 to bf16", run: func(s *Scope) error { return s.Cast(i32Mat, bf16Mat) }},
		{name: "Cast dst int32 from bf16", run: func(s *Scope) error { return s.Cast(bf16Mat, i32Mat) }},
		{name: "MatMul right int32", run: func(s *Scope) error { return s.MatMul(f32Mat, i32Mat, f32Dst) }},
		{name: "Add int32", run: func(s *Scope) error { return s.Add(i32Mat, i32Mat, f32Dst) }},
	}
	for _, tc := range rejectCases {
		t.Run(tc.name, func(t *testing.T) {
			var scope = requireScope(t, dev)
			defer scope.Close()
			requireError(t, tc.run(scope), ErrInvalid)
		})
	}
}

func Test_Scope_AddRMSNorm_ValidationAndCPUParity(t *testing.T) {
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
			resF32     = requireTensor(t, dev, 2, 8)
			xF32       = requireTensor(t, dev, 2, 8)
			resOutF32  = requireTensor(t, dev, 2, 8)
			normOutF32 = requireTensor(t, dev, 2, 8)
			wF32       = requireTensor(t, dev, 8)
			wBadShape  = requireTensor(t, dev, 6)
			wBadRank   = requireTensor(t, dev, 1, 8)
			wInt32     = requireTensorWithDType(t, dev, Int32, 8)
			resF16     = requireTensorWithDType(t, dev, Float16, 2, 8)
			xBF16      = requireTensorWithDType(t, dev, BFloat16, 2, 8)
			badShape   = requireTensor(t, dev, 2, 6)
			uninit     = requireTensor(t, dev, 2, 8)
			foreign    = requireTensor(t, other, 2, 8)
			closed     = requireTensor(t, dev, 2, 8)
			res1D      = requireTensor(t, dev, 8)
			x1D        = requireTensor(t, dev, 8)
			norm1D     = requireTensor(t, dev, 8)
		)
		requireError(t, resF32.Upload(make([]float32, 16)), nil)
		requireError(t, xF32.Upload(make([]float32, 16)), nil)
		requireError(t, wF32.Upload(make([]float32, 8)), nil)
		requireError(t, wBadShape.Upload(make([]float32, 6)), nil)
		requireError(t, wBadRank.Upload(make([]float32, 8)), nil)
		requireError(t, wInt32.UploadInt32(make([]int32, 8)), nil)
		requireError(t, resF16.UploadFloat32As(make([]float32, 16)), nil)
		requireError(t, xBF16.UploadFloat32As(make([]float32, 16)), nil)
		requireError(t, badShape.Upload(make([]float32, 12)), nil)
		requireError(t, foreign.Upload(make([]float32, 16)), nil)
		requireError(t, closed.Upload(make([]float32, 16)), nil)
		requireError(t, closed.Close(), nil)
		requireError(t, res1D.Upload(make([]float32, 8)), nil)
		requireError(t, x1D.Upload(make([]float32, 8)), nil)

		var resView, viewErr = resF32.View([]int64{2, 8})
		requireError(t, viewErr, nil)
		t.Cleanup(func() { requireError(t, resView.Close(), nil) })

		type testcase struct {
			name string
			run  func(s *Scope) error
			want error
		}
		var tests = []testcase{
			{name: "nil residualOut", run: func(s *Scope) error { return s.AddRMSNorm(nil, normOutF32, resF32, xF32, wF32, 1e-5) }, want: ErrInvalid},
			{name: "nil normOut", run: func(s *Scope) error { return s.AddRMSNorm(resOutF32, nil, resF32, xF32, wF32, 1e-5) }, want: ErrInvalid},
			{name: "nil residual", run: func(s *Scope) error { return s.AddRMSNorm(resOutF32, normOutF32, nil, xF32, wF32, 1e-5) }, want: ErrInvalid},
			{name: "nil x", run: func(s *Scope) error { return s.AddRMSNorm(resOutF32, normOutF32, resF32, nil, wF32, 1e-5) }, want: ErrInvalid},
			{name: "nil weight", run: func(s *Scope) error { return s.AddRMSNorm(resOutF32, normOutF32, resF32, xF32, nil, 1e-5) }, want: ErrInvalid},
			{name: "shape mismatch x", run: func(s *Scope) error { return s.AddRMSNorm(resOutF32, normOutF32, resF32, badShape, wF32, 1e-5) }, want: ErrInvalid},
			{name: "shape mismatch resOut", run: func(s *Scope) error { return s.AddRMSNorm(badShape, normOutF32, resF32, xF32, wF32, 1e-5) }, want: ErrInvalid},
			{name: "shape mismatch normOut", run: func(s *Scope) error { return s.AddRMSNorm(resOutF32, badShape, resF32, xF32, wF32, 1e-5) }, want: ErrInvalid},
			{name: "weight width mismatch", run: func(s *Scope) error { return s.AddRMSNorm(resOutF32, normOutF32, resF32, xF32, wBadShape, 1e-5) }, want: ErrInvalid},
			{name: "weight rank 2 rejected", run: func(s *Scope) error { return s.AddRMSNorm(resOutF32, normOutF32, resF32, xF32, wBadRank, 1e-5) }, want: ErrInvalid},
			{name: "weight int32 rejected", run: func(s *Scope) error { return s.AddRMSNorm(resOutF32, normOutF32, resF32, xF32, wInt32, 1e-5) }, want: ErrInvalid},
			{name: "dtype mismatch res f16", run: func(s *Scope) error { return s.AddRMSNorm(resOutF32, normOutF32, resF16, xF32, wF32, 1e-5) }, want: ErrInvalid},
			{name: "unsupported bf16 activation", run: func(s *Scope) error { return s.AddRMSNorm(xBF16, xBF16, xBF16, xBF16, wF32, 1e-5) }, want: ErrInvalid},
			{name: "zero epsilon", run: func(s *Scope) error { return s.AddRMSNorm(resOutF32, normOutF32, resF32, xF32, wF32, 0) }, want: ErrInvalid},
			{name: "negative epsilon", run: func(s *Scope) error { return s.AddRMSNorm(resOutF32, normOutF32, resF32, xF32, wF32, -1e-5) }, want: ErrInvalid},
			{name: "nan epsilon", run: func(s *Scope) error {
				return s.AddRMSNorm(resOutF32, normOutF32, resF32, xF32, wF32, float32(math.NaN()))
			}, want: ErrInvalid},
			{name: "inf epsilon", run: func(s *Scope) error {
				return s.AddRMSNorm(resOutF32, normOutF32, resF32, xF32, wF32, float32(math.Inf(1)))
			}, want: ErrInvalid},
			{name: "alias resOut == normOut", run: func(s *Scope) error { return s.AddRMSNorm(resOutF32, resOutF32, resF32, xF32, wF32, 1e-5) }, want: ErrInvalid},
			{name: "alias normOut == residual", run: func(s *Scope) error { return s.AddRMSNorm(resOutF32, resF32, resF32, xF32, wF32, 1e-5) }, want: ErrInvalid},
			{name: "alias normOut == residual view", run: func(s *Scope) error { return s.AddRMSNorm(resOutF32, resView, resF32, xF32, wF32, 1e-5) }, want: ErrInvalid},
			{name: "alias normOut == x", run: func(s *Scope) error { return s.AddRMSNorm(resOutF32, xF32, resF32, xF32, wF32, 1e-5) }, want: ErrInvalid},
			{name: "alias resOut == x", run: func(s *Scope) error { return s.AddRMSNorm(xF32, normOutF32, resF32, xF32, wF32, 1e-5) }, want: ErrInvalid},
			{name: "alias normOut == weight", run: func(s *Scope) error { return s.AddRMSNorm(res1D, wF32, res1D, x1D, wF32, 1e-5) }, want: ErrInvalid},
			{name: "alias resOut == weight", run: func(s *Scope) error { return s.AddRMSNorm(wF32, norm1D, res1D, x1D, wF32, 1e-5) }, want: ErrInvalid},
			{name: "uninitialized residual", run: func(s *Scope) error { return s.AddRMSNorm(resOutF32, normOutF32, uninit, xF32, wF32, 1e-5) }, want: ErrUninitialized},
			{name: "uninitialized in-place residual", run: func(s *Scope) error { return s.AddRMSNorm(uninit, normOutF32, uninit, xF32, wF32, 1e-5) }, want: ErrUninitialized},
			{name: "uninitialized x", run: func(s *Scope) error { return s.AddRMSNorm(resOutF32, normOutF32, resF32, uninit, wF32, 1e-5) }, want: ErrUninitialized},
			{name: "foreign residual", run: func(s *Scope) error { return s.AddRMSNorm(resOutF32, normOutF32, foreign, xF32, wF32, 1e-5) }, want: ErrInvalid},
			{name: "closed x", run: func(s *Scope) error { return s.AddRMSNorm(resOutF32, normOutF32, resF32, closed, wF32, 1e-5) }, want: ErrClosed},
		}
		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				var scope = requireScope(t, dev)
				defer scope.Close()
				var err = tc.run(scope)
				if !errors.Is(err, tc.want) {
					t.Fatalf("AddRMSNorm(%s) = %v, want %v", tc.name, err, tc.want)
				}
			})
		}
	})

	t.Run("cpu_parity_f32_f16_and_inplace", func(t *testing.T) {
		type testcase struct {
			name        string
			shape       []int64
			ioDType     DType
			weightDType DType
			inPlace     bool
			eps         float32
		}
		var tests = []testcase{
			{name: "f32_aligned_outofplace", shape: []int64{3, 16}, ioDType: Float32, weightDType: Float32, inPlace: false, eps: 1e-5},
			{name: "f32_tail_inplace", shape: []int64{4, 13}, ioDType: Float32, weightDType: Float16, inPlace: true, eps: 1e-6},
			{name: "f32_3d_bf16w", shape: []int64{2, 3, 7}, ioDType: Float32, weightDType: BFloat16, inPlace: false, eps: 1e-5},
			{name: "f16_aligned_outofplace", shape: []int64{3, 16}, ioDType: Float16, weightDType: Float16, inPlace: false, eps: 1e-5},
			{name: "f16_tail_inplace_f32w", shape: []int64{3, 11}, ioDType: Float16, weightDType: Float32, inPlace: true, eps: 1e-5},
			{name: "f32_1d_single", shape: []int64{5}, ioDType: Float32, weightDType: Float32, inPlace: true, eps: 1e-5},
		}
		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				var (
					resT   = requireTensorWithDType(t, dev, tc.ioDType, tc.shape...)
					xT     = requireTensorWithDType(t, dev, tc.ioDType, tc.shape...)
					normT  = requireTensorWithDType(t, dev, tc.ioDType, tc.shape...)
					width  = tc.shape[len(tc.shape)-1]
					wT     = requireTensorWithDType(t, dev, tc.weightDType, width)
					resOut = resT
				)
				if !tc.inPlace {
					resOut = requireTensorWithDType(t, dev, tc.ioDType, tc.shape...)
				}
				var (
					n       = int(resT.state.storage.count)
					resVals = make([]float32, n)
					xVals   = make([]float32, n)
					wVals   = make([]float32, width)
				)
				for i := range n {
					resVals[i] = float32((i%13)-6) * 0.25
					xVals[i] = float32((i%11)-5) * 0.125
				}
				for i := range wVals {
					wVals[i] = 0.5 + float32(i%7)*0.25
				}
				requireError(t, resT.UploadFloat32As(resVals), nil)
				requireError(t, xT.UploadFloat32As(xVals), nil)
				requireError(t, wT.UploadFloat32As(wVals), nil)

				var scope = requireScope(t, dev)
				requireError(t, scope.AddRMSNorm(resOut, normT, resT, xT, wT, tc.eps), nil)
				requireError(t, scope.Submit(ctx), nil)
				requireError(t, scope.Wait(ctx), nil)

				var (
					gotRes  = make([]float32, n)
					gotNorm = make([]float32, n)
				)
				requireError(t, resOut.DownloadFloat32Into(gotRes), nil)
				requireError(t, normT.DownloadFloat32Into(gotNorm), nil)

				var wantRes, wantNorm = referenceAddRMSNorm(resVals, xVals, wVals, int(width), tc.eps, tc.ioDType, tc.weightDType)
				var tol = 1e-6
				if tc.ioDType == Float16 {
					tol = 1e-3
				}
				for i := range n {
					if math.Abs(float64(gotRes[i]-wantRes[i])) > tol {
						t.Fatalf("res[%d]: got %v, want %v", i, gotRes[i], wantRes[i])
					}
					if math.Abs(float64(gotNorm[i]-wantNorm[i])) > tol {
						t.Fatalf("norm[%d]: got %v, want %v", i, gotNorm[i], wantNorm[i])
					}
				}
			})
		}
	})
}

func Test_Scope_ArgMax_ValidationAndCPUParity(t *testing.T) {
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
			inBF16   = requireTensorWithDType(t, dev, BFloat16, 3, 16)
			inInt32  = requireTensorWithDType(t, dev, Int32, 3, 16)
			dstI32   = requireTensorWithDType(t, dev, Int32, 3)
			dstF32   = requireTensor(t, dev, 3)
			dstBadSh = requireTensorWithDType(t, dev, Int32, 2)
			in1D     = requireTensor(t, dev, 16)
			dst1DBad = requireTensorWithDType(t, dev, Int32, 2)
			uninit   = requireTensor(t, dev, 3, 16)
			foreign  = requireTensor(t, other, 3, 16)
			closed   = requireTensor(t, dev, 3, 16)
		)
		requireError(t, inF32.Upload(make([]float32, 48)), nil)
		requireError(t, inBF16.UploadFloat32As(make([]float32, 48)), nil)
		requireError(t, inInt32.UploadInt32(make([]int32, 48)), nil)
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
			{name: "nil input", in: nil, out: dstI32, want: ErrInvalid},
			{name: "nil destination", in: inF32, out: nil, want: ErrInvalid},
			{name: "bf16 input rejected", in: inBF16, out: dstI32, want: ErrInvalid},
			{name: "int32 input rejected", in: inInt32, out: dstI32, want: ErrInvalid},
			{name: "float32 destination rejected", in: inF32, out: dstF32, want: ErrInvalid},
			{name: "bad destination shape", in: inF32, out: dstBadSh, want: ErrInvalid},
			{name: "1d bad destination shape", in: in1D, out: dst1DBad, want: ErrInvalid},
			{name: "uninitialized input", in: uninit, out: dstI32, want: ErrUninitialized},
			{name: "foreign input", in: foreign, out: dstI32, want: ErrInvalid},
			{name: "closed input", in: closed, out: dstI32, want: ErrClosed},
		}
		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				var scope = requireScope(t, dev)
				defer scope.Close()
				var err = scope.ArgMax(tc.in, tc.out)
				if !errors.Is(err, tc.want) {
					t.Fatalf("ArgMax(%s) = %v, want %v", tc.name, err, tc.want)
				}
			})
		}
	})

	t.Run("cpu_parity_f32_and_f16", func(t *testing.T) {
		type testcase struct {
			name     string
			inShape  []int64
			outShape []int64
			dtype    DType
			data     []float32
			want     []int32
		}
		var (
			negInf = float32(math.Inf(-1))
			posInf = float32(math.Inf(1))
			nanVal = float32(math.NaN())
		)
		var tests = []testcase{
			{
				name:     "vocab1_f32",
				inShape:  []int64{1, 1},
				outShape: []int64{1},
				dtype:    Float32,
				data:     []float32{-42.5},
				want:     []int32{0},
			},
			{
				name:     "ties_lowest_index_f32",
				inShape:  []int64{2, 7},
				outShape: []int64{2},
				dtype:    Float32,
				data: []float32{
					1, 5, 5, 2, 5, 0, -1,
					-9, -3, -3, -8, -3, -10, -4,
				},
				want: []int32{1, 1},
			},
			{
				name:     "keepdims_and_inf_nan_f32",
				inShape:  []int64{4, 5},
				outShape: []int64{4, 1},
				dtype:    Float32,
				data: []float32{
					negInf, negInf, negInf, negInf, negInf,
					negInf, -100, -50, -50, negInf,
					1, posInf, posInf, 2, 3,
					nanVal, nanVal, nanVal, nanVal, nanVal,
				},
				want: []int32{0, 2, 1, 0},
			},
			{
				name:     "1d_f16",
				inShape:  []int64{9},
				outShape: []int64{1},
				dtype:    Float16,
				data:     []float32{-8, -4, -1, -2, -1, -3, -9, -10, -1},
				want:     []int32{2},
			},
			{
				name:     "multi_row_f16_255",
				inShape:  []int64{2, 255},
				outShape: []int64{2},
				dtype:    Float16,
				data: func() []float32 {
					var v = make([]float32, 2*255)
					for i := range v {
						v[i] = -10.0
					}
					v[0*255+254] = 3.5
					v[1*255+129] = 4.0
					v[1*255+200] = 4.0
					return v
				}(),
				want: []int32{254, 129},
			},
		}
		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				var (
					inT  = requireTensorWithDType(t, dev, tc.dtype, tc.inShape...)
					outT = requireTensorWithDType(t, dev, Int32, tc.outShape...)
				)
				requireError(t, inT.UploadFloat32As(tc.data), nil)
				var scope = requireScope(t, dev)
				requireError(t, scope.ArgMax(inT, outT), nil)
				requireError(t, scope.Submit(ctx), nil)
				requireError(t, scope.Wait(ctx), nil)

				var got = make([]int32, len(tc.want))
				requireError(t, outT.DownloadInt32Into(got), nil)
				if !slices.Equal(got, tc.want) {
					t.Fatalf("ArgMax(%s) = %v, want %v", tc.name, got, tc.want)
				}
			})
		}
	})
}

func referenceAddRMSNorm(residual, x, weight []float32, width int, epsilon float32, ioDType, weightDType DType) (resOut, normOut []float32) {
	var rows = len(residual) / width
	resOut = make([]float32, len(residual))
	normOut = make([]float32, len(residual))

	quantizeIO := func(v float32) float32 {
		if ioDType == Float16 {
			return Float16ToFloat32(Float32ToFloat16(v))
		}
		return v
	}
	quantizeW := func(v float32) float32 {
		switch weightDType {
		case Float16:
			return Float16ToFloat32(Float32ToFloat16(v))
		case BFloat16:
			return BFloat16ToFloat32(Float32ToBFloat16(v))
		default:
			return v
		}
	}

	for r := range rows {
		var (
			base   = r * width
			maxAbs float64
			vals   = make([]float64, width)
		)
		for c := range width {
			var s = quantizeIO(quantizeIO(residual[base+c]) + quantizeIO(x[base+c]))
			resOut[base+c] = s
			vals[c] = float64(s)
			if a := math.Abs(vals[c]); a > maxAbs {
				maxAbs = a
			}
		}
		var scale = math.Max(math.Sqrt(float64(epsilon)), maxAbs)
		var scaledSum float64
		for c := range width {
			var v = vals[c] / scale
			scaledSum += v * v
		}
		var scaledEps = math.Sqrt(float64(epsilon)) / scale
		var invRms = 1.0 / math.Sqrt(scaledSum/float64(width)+scaledEps*scaledEps)
		for c := range width {
			var out = float32(((vals[c] / scale) * invRms) * float64(quantizeW(weight[c])))
			normOut[base+c] = quantizeIO(out)
		}
	}
	return resOut, normOut
}

func referenceArgMax(data []float32, rows, cols int, dtype DType) (want []int32) {
	want = make([]int32, rows)
	for r := range rows {
		var (
			base    = r * cols
			bestVal = float32(math.Inf(-1))
			bestIdx = -1
		)
		for c := range cols {
			var v = data[base+c]
			if dtype == Float16 {
				v = Float16ToFloat32(Float32ToFloat16(v))
			}
			if math.IsNaN(float64(v)) {
				continue
			}
			if bestIdx < 0 || v > bestVal {
				bestVal = v
				bestIdx = c
			}
		}
		if bestIdx < 0 {
			bestIdx = 0
		}
		want[r] = int32(bestIdx)
	}
	return want
}
