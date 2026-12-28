//go:build cgo && vulkan && !purego && (linux || darwin)

package gpu

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"testing"

	"github.com/GopherML/neuralnetwork/internal/vulkan"
)

func uploadTyped(t testing.TB, dst *Tensor, vals []float32) {
	t.Helper()
	switch dst.DType() {
	case Float32:
		requireError(t, dst.Upload(vals), nil)
	case Float16:
		bits := make([]uint16, len(vals))
		for i, v := range vals {
			bits[i] = Float32ToFloat16(v)
		}
		requireError(t, dst.UploadBits(bits), nil)
	case BFloat16:
		bits := make([]uint16, len(vals))
		for i, v := range vals {
			bits[i] = Float32ToBFloat16(v)
		}
		requireError(t, dst.UploadBits(bits), nil)
	default:
		t.Fatalf("uploadTyped unsupported dtype %s", dst.DType())
	}
}

func downloadTyped(t testing.TB, src *Tensor) []float32 {
	t.Helper()
	n := int(src.state.storage.count)
	switch src.DType() {
	case Float32:
		out := make([]float32, n)
		requireError(t, src.DownloadInto(out), nil)
		return out
	case Float16:
		bits := make([]uint16, n)
		requireError(t, src.DownloadBitsInto(bits), nil)
		out := make([]float32, n)
		for i, b := range bits {
			out[i] = Float16ToFloat32(b)
		}
		return out
	case BFloat16:
		bits := make([]uint16, n)
		requireError(t, src.DownloadBitsInto(bits), nil)
		out := make([]float32, n)
		for i, b := range bits {
			out[i] = BFloat16ToFloat32(b)
		}
		return out
	default:
		t.Fatalf("downloadTyped unsupported dtype %s", src.DType())
		return nil
	}
}

func quantizeRef(vals []float32, dt DType) []float32 {
	out := make([]float32, len(vals))
	for i, v := range vals {
		switch dt {
		case Float16:
			out[i] = Float16ToFloat32(Float32ToFloat16(v))
		case BFloat16:
			out[i] = BFloat16ToFloat32(Float32ToBFloat16(v))
		default:
			out[i] = v
		}
	}
	return out
}

func runScopeOnce(t *testing.T, d *Device, fn func(*Scope)) {
	t.Helper()
	ctx := context.Background()
	scope := requireScope(t, d)
	fn(scope)
	requireError(t, scope.Submit(ctx), nil)
	requireError(t, scope.Wait(ctx), nil)
}

func requireTypedTensorVulkan(t testing.TB, d *Device, dt DType, shape ...int64) *Tensor {
	t.Helper()
	ten, err := d.NewTensorWithDType(shape, dt)
	requireError(t, err, nil)
	t.Cleanup(func() { requireError(t, ten.Close(), nil) })
	return ten
}

func TestVulkanV2AFillAndElementwiseFP16(t *testing.T) {
	d, rt := requireVulkanDevice(t)
	if !rt.DeviceInfo().Has16BitStorage {
		t.Skip("device lacks 16-bit storage")
	}

	const n = 523
	aVals := make([]float32, n)
	bVals := make([]float32, n)
	posVals := make([]float32, n)
	for i := range aVals {
		aVals[i] = float32((i%41)-20) * 0.1
		b := float32((i%29)-14) * 0.15
		if math.Abs(float64(b)) < 0.25 {
			b = 0.5
		}
		bVals[i] = b
		posVals[i] = float32(i%100)*0.05 + 0.05
	}
	aRef := quantizeRef(aVals, Float16)
	bRef := quantizeRef(bVals, Float16)
	posRef := quantizeRef(posVals, Float16)

	a := requireTypedTensorVulkan(t, d, Float16, n)
	b := requireTypedTensorVulkan(t, d, Float16, n)
	pos := requireTypedTensorVulkan(t, d, Float16, n)
	dst := requireTypedTensorVulkan(t, d, Float16, n)
	uploadTyped(t, a, aVals)
	uploadTyped(t, b, bVals)
	uploadTyped(t, pos, posVals)

	// Fill FP16
	runScopeOnce(t, d, func(s *Scope) {
		requireError(t, s.Fill(dst, -3.25), nil)
	})
	gotFill := downloadTyped(t, dst)
	wantFill := make([]float32, n)
	for i := range wantFill {
		wantFill[i] = -3.25
	}
	assertParity(t, "Fill FP16", gotFill, wantFill, 1e-3)

	binaryCases := []struct {
		name   string
		encode func(*Scope) error
		ref    func(x, y float64) float64
	}{
		{"Add", func(s *Scope) error { return s.Add(a, b, dst) }, func(x, y float64) float64 { return x + y }},
		{"Sub", func(s *Scope) error { return s.Sub(a, b, dst) }, func(x, y float64) float64 { return x - y }},
		{"Mul", func(s *Scope) error { return s.Mul(a, b, dst) }, func(x, y float64) float64 { return x * y }},
		{"Div", func(s *Scope) error { return s.Div(a, b, dst) }, func(x, y float64) float64 { return x / y }},
		{"SwiGLU", func(s *Scope) error { return s.SwiGLU(a, b, dst) }, func(x, y float64) float64 { return (x / (1.0 + math.Exp(-x))) * y }},
	}
	for _, tc := range binaryCases {
		t.Run("BinaryFP16/"+tc.name, func(t *testing.T) {
			runScopeOnce(t, d, func(s *Scope) { requireError(t, tc.encode(s), nil) })
			got := downloadTyped(t, dst)
			want := make([]float32, n)
			for i := range want {
				want[i] = float32(tc.ref(float64(aRef[i]), float64(bRef[i])))
			}
			assertParity(t, tc.name+" FP16", got, want, 2e-2)
		})
	}

	unaryCases := []struct {
		name   string
		srcRef []float32
		encode func(*Scope) error
		ref    func(x float64) float64
	}{
		{"ReLU", aRef, func(s *Scope) error { return s.ReLU(a, dst) }, func(x float64) float64 { return math.Max(0, x) }},
		{"Sigmoid", aRef, func(s *Scope) error { return s.Sigmoid(a, dst) }, func(x float64) float64 { return 1.0 / (1.0 + math.Exp(-x)) }},
		{"GELU", aRef, func(s *Scope) error { return s.GELU(a, dst) }, func(x float64) float64 { return 0.5 * x * (1.0 + math.Erf(x/math.Sqrt2)) }},
		{"GELUTanh", aRef, func(s *Scope) error { return s.GELUTanh(a, dst) }, func(x float64) float64 {
			inner := math.Sqrt(2.0/math.Pi) * (x + 0.044715*x*x*x)
			return 0.5 * x * (1.0 + math.Tanh(inner))
		}},
		{"Erf", aRef, func(s *Scope) error { return s.Erf(a, dst) }, math.Erf},
		{"Exp", aRef, func(s *Scope) error { return s.Exp(a, dst) }, math.Exp},
		{"Sqrt", posRef, func(s *Scope) error { return s.Sqrt(pos, dst) }, math.Sqrt},
		{"SiLU", aRef, func(s *Scope) error { return s.SiLU(a, dst) }, func(x float64) float64 { return x / (1.0 + math.Exp(-x)) }},
		{"Tanh", aRef, func(s *Scope) error { return s.Tanh(a, dst) }, math.Tanh},
		{"Abs", aRef, func(s *Scope) error { return s.Abs(a, dst) }, math.Abs},
		{"Sin", aRef, func(s *Scope) error { return s.Sin(a, dst) }, math.Sin},
		{"Cos", aRef, func(s *Scope) error { return s.Cos(a, dst) }, math.Cos},
	}
	for _, tc := range unaryCases {
		t.Run("UnaryFP16/"+tc.name, func(t *testing.T) {
			runScopeOnce(t, d, func(s *Scope) { requireError(t, tc.encode(s), nil) })
			got := downloadTyped(t, dst)
			want := make([]float32, n)
			for i := range want {
				want[i] = float32(tc.ref(float64(tc.srcRef[i])))
			}
			assertParity(t, tc.name+" FP16", got, want, 2e-2)
		})
	}
}

func TestVulkanV2AMatMulFP16AndLeftTranspose(t *testing.T) {
	d, rt := requireVulkanDevice(t)
	if !rt.DeviceInfo().Has16BitStorage {
		t.Skip("device lacks 16-bit storage")
	}

	combos := []struct {
		name              string
		actDT, wDT, dstDT DType
		m, n, k           int
		transposeB        bool
		tol               float64
	}{
		{"F16xF16_F16_odd", Float16, Float16, Float16, 17, 33, 19, false, 1e-2},
		{"F16xF16_F16_NT", Float16, Float16, Float16, 35, 29, 41, true, 1e-2},
		{"F16xF16_F32", Float16, Float16, Float32, 23, 37, 27, false, 1e-4},
		{"F16xF16_F32_NT", Float16, Float16, Float32, 23, 37, 27, true, 1e-4},
		{"F32xF16_F32", Float32, Float16, Float32, 19, 25, 31, false, 1e-4},
		{"F32xF16_F32_NT", Float32, Float16, Float32, 19, 25, 31, true, 1e-4},
		{"F32xBF16_F32_NT", Float32, BFloat16, Float32, 19, 25, 31, true, 1e-4},
	}

	for _, tc := range combos {
		t.Run(tc.name, func(t *testing.T) {
			aVals := make([]float32, tc.m*tc.k)
			bVals := make([]float32, tc.k*tc.n)
			for i := range aVals {
				aVals[i] = float32((i%13)-6) * 0.0625
			}
			for i := range bVals {
				bVals[i] = float32((i%11)-5) * 0.0625
			}
			aRef := quantizeRef(aVals, tc.actDT)
			bRef := quantizeRef(bVals, tc.wDT)

			a := requireTypedTensorVulkan(t, d, tc.actDT, int64(tc.m), int64(tc.k))
			var b *Tensor
			if tc.transposeB {
				b = requireTypedTensorVulkan(t, d, tc.wDT, int64(tc.n), int64(tc.k))
			} else {
				b = requireTypedTensorVulkan(t, d, tc.wDT, int64(tc.k), int64(tc.n))
			}
			c := requireTypedTensorVulkan(t, d, tc.dstDT, int64(tc.m), int64(tc.n))
			uploadTyped(t, a, aVals)
			uploadTyped(t, b, bVals)

			runScopeOnce(t, d, func(s *Scope) {
				if tc.transposeB {
					requireError(t, s.MatMulRightTranspose(a, b, c), nil)
				} else {
					requireError(t, s.MatMul(a, b, c), nil)
				}
			})
			got := downloadTyped(t, c)
			want := make([]float32, tc.m*tc.n)
			for row := 0; row < tc.m; row++ {
				for col := 0; col < tc.n; col++ {
					var acc float64
					for inner := 0; inner < tc.k; inner++ {
						bv := bRef[inner*tc.n+col]
						if tc.transposeB {
							bv = bRef[col*tc.k+inner]
						}
						acc += float64(aRef[row*tc.k+inner]) * float64(bv)
					}
					want[row*tc.n+col] = float32(acc)
				}
			}
			assertParity(t, tc.name, got, want, tc.tol)
		})
	}

	// MatMulLeftTranspose: C[M, N] = A[K, M]^T * B[K, N]
	for _, rDT := range []DType{Float32, Float16, BFloat16} {
		t.Run("LeftTranspose/"+rDT.String(), func(t *testing.T) {
			const (
				m = 21
				n = 35
				k = 29
			)
			aVals := make([]float32, k*m)
			bVals := make([]float32, k*n)
			for i := range aVals {
				aVals[i] = float32((i%15)-7) * 0.05
			}
			for i := range bVals {
				bVals[i] = float32((i%13)-6) * 0.05
			}
			bRef := quantizeRef(bVals, rDT)

			a := requireTypedTensorVulkan(t, d, Float32, k, m)
			b := requireTypedTensorVulkan(t, d, rDT, k, n)
			c := requireTypedTensorVulkan(t, d, Float32, m, n)
			uploadTyped(t, a, aVals)
			uploadTyped(t, b, bVals)

			runScopeOnce(t, d, func(s *Scope) {
				requireError(t, s.MatMulLeftTranspose(a, b, c), nil)
			})
			got := downloadTyped(t, c)
			want := make([]float32, m*n)
			for row := 0; row < m; row++ {
				for col := 0; col < n; col++ {
					var acc float64
					for inner := 0; inner < k; inner++ {
						acc += float64(aVals[inner*m+row]) * float64(bRef[inner*n+col])
					}
					want[row*n+col] = float32(acc)
				}
			}
			assertParity(t, "MatMulLeftTranspose/"+rDT.String(), got, want, 1e-4)
		})
	}
}

func TestVulkanV2ABatchedMatMulParity(t *testing.T) {
	d, _ := requireVulkanDevice(t)

	cases := []struct {
		name            string
		lDT, rDT, dDT   DType
		lShape, rShape  []int64
		dShape          []int64
		rightTransposed bool
		tol             float64
	}{
		{"3D_F32", Float32, Float32, Float32, []int64{3, 19, 23}, []int64{3, 23, 17}, []int64{3, 19, 17}, false, 1e-4},
		{"3D_F16_NT", Float16, Float16, Float16, []int64{3, 19, 23}, []int64{3, 17, 23}, []int64{3, 19, 17}, true, 2e-2},
		{"4D_Bcast_F32", Float32, Float32, Float32, []int64{2, 1, 17, 19}, []int64{1, 3, 19, 13}, []int64{2, 3, 17, 13}, false, 1e-4},
		{"4D_Bcast_F16_NT", Float16, Float16, Float16, []int64{2, 1, 17, 19}, []int64{1, 3, 13, 19}, []int64{2, 3, 17, 13}, true, 2e-2},
		{"4D_Mixed_F32xF16", Float32, Float16, Float32, []int64{2, 2, 15, 21}, []int64{1, 2, 21, 11}, []int64{2, 2, 15, 11}, false, 1e-4},
	}

	shapeCount := func(s []int64) int {
		c := 1
		for _, d := range s {
			c *= int(d)
		}
		return c
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			lVals := make([]float32, shapeCount(tc.lShape))
			rVals := make([]float32, shapeCount(tc.rShape))
			for i := range lVals {
				lVals[i] = float32((i%13)-6) * 0.05
			}
			for i := range rVals {
				rVals[i] = float32((i%11)-5) * 0.05
			}
			lRef := quantizeRef(lVals, tc.lDT)
			rRef := quantizeRef(rVals, tc.rDT)

			lTen := requireTypedTensorVulkan(t, d, tc.lDT, tc.lShape...)
			rTen := requireTypedTensorVulkan(t, d, tc.rDT, tc.rShape...)
			dTen := requireTypedTensorVulkan(t, d, tc.dDT, tc.dShape...)
			uploadTyped(t, lTen, lVals)
			uploadTyped(t, rTen, rVals)

			runScopeOnce(t, d, func(s *Scope) {
				if tc.rightTransposed {
					requireError(t, s.BatchedMatMulRightTranspose(lTen, rTen, dTen), nil)
				} else {
					requireError(t, s.BatchedMatMul(lTen, rTen, dTen), nil)
				}
			})

			got := downloadTyped(t, dTen)
			rank := len(tc.dShape)
			m := int(tc.dShape[rank-2])
			n := int(tc.dShape[rank-1])
			k := int(tc.lShape[len(tc.lShape)-1])
			totalBatches := shapeCount(tc.dShape[:rank-2])

			// Compute batch strides for reference
			lBatchDims := tc.lShape[:len(tc.lShape)-2]
			rBatchDims := tc.rShape[:len(tc.rShape)-2]
			oBatchDims := tc.dShape[:rank-2]
			batchRank := len(oBatchDims)

			want := make([]float32, len(got))
			for b := 0; b < totalBatches; b++ {
				rem := b
				lb, rb := 0, 0
				lStride, rStride := 1, 1
				var coords [4]int
				for i := batchRank - 1; i >= 0; i-- {
					coords[i] = rem % int(oBatchDims[i])
					rem /= int(oBatchDims[i])
				}
				for i := len(lBatchDims) - 1; i >= 0; i-- {
					oi := batchRank - len(lBatchDims) + i
					if lBatchDims[i] > 1 {
						lb += coords[oi] * lStride
					}
					lStride *= int(lBatchDims[i])
				}
				for i := len(rBatchDims) - 1; i >= 0; i-- {
					oi := batchRank - len(rBatchDims) + i
					if rBatchDims[i] > 1 {
						rb += coords[oi] * rStride
					}
					rStride *= int(rBatchDims[i])
				}
				lOff := lb * m * k
				rOff := rb * k * n
				oOff := b * m * n
				for row := 0; row < m; row++ {
					for col := 0; col < n; col++ {
						var acc float64
						for inner := 0; inner < k; inner++ {
							av := float64(lRef[lOff+row*k+inner])
							var bv float64
							if tc.rightTransposed {
								bv = float64(rRef[rOff+col*k+inner])
							} else {
								bv = float64(rRef[rOff+inner*n+col])
							}
							acc += av * bv
						}
						want[oOff+row*n+col] = float32(acc)
					}
				}
			}
			assertParity(t, tc.name, got, want, tc.tol)
		})
	}
}

func TestVulkanV2ATransposeParity(t *testing.T) {
	d, _ := requireVulkanDevice(t)

	// 2D transpose across Float32, Float16, Int32
	for _, dt := range []DType{Float32, Float16, Int32} {
		t.Run("2D/"+dt.String(), func(t *testing.T) {
			const rows, cols = 19, 37
			src := requireTypedTensorVulkan(t, d, dt, rows, cols)
			dst := requireTypedTensorVulkan(t, d, dt, cols, rows)

			if dt == Int32 {
				raw := make([]byte, rows*cols*4)
				for i := 0; i < rows*cols; i++ {
					binary.LittleEndian.PutUint32(raw[i*4:], uint32(int32(i*7-500)))
				}
				requireError(t, src.UploadBytes(raw), nil)
				runScopeOnce(t, d, func(s *Scope) { requireError(t, s.Transpose(src, dst, []int{1, 0}), nil) })
				got := make([]byte, rows*cols*4)
				requireError(t, dst.DownloadBytesInto(got), nil)
				for r := 0; r < rows; r++ {
					for c := 0; c < cols; c++ {
						want := int32((r*cols+c)*7 - 500)
						g := int32(binary.LittleEndian.Uint32(got[(c*rows+r)*4:]))
						if g != want {
							t.Fatalf("Transpose2D Int32 (%d,%d): got %d want %d", c, r, g, want)
						}
					}
				}
				return
			}

			vals := make([]float32, rows*cols)
			for i := range vals {
				vals[i] = float32((i%97)-48) * 0.25
			}
			ref := quantizeRef(vals, dt)
			uploadTyped(t, src, vals)
			runScopeOnce(t, d, func(s *Scope) { requireError(t, s.Transpose(src, dst, []int{1, 0}), nil) })
			got := downloadTyped(t, dst)
			want := make([]float32, rows*cols)
			for r := 0; r < rows; r++ {
				for c := 0; c < cols; c++ {
					want[c*rows+r] = ref[r*cols+c]
				}
			}
			assertParity(t, "Transpose2D/"+dt.String(), got, want, 1e-6)
		})
	}

	// 4D general transpose [2, 3, 5, 7] perm [2, 0, 3, 1] -> [5, 2, 7, 3]
	for _, dt := range []DType{Float32, Float16, Int32} {
		t.Run("4D/"+dt.String(), func(t *testing.T) {
			inShape := []int64{2, 3, 5, 7}
			outShape := []int64{5, 2, 7, 3}
			perm := []int{2, 0, 3, 1}
			total := 2 * 3 * 5 * 7

			src := requireTypedTensorVulkan(t, d, dt, inShape...)
			dst := requireTypedTensorVulkan(t, d, dt, outShape...)

			if dt == Int32 {
				raw := make([]byte, total*4)
				for i := 0; i < total; i++ {
					binary.LittleEndian.PutUint32(raw[i*4:], uint32(int32(i+1000)))
				}
				requireError(t, src.UploadBytes(raw), nil)
				runScopeOnce(t, d, func(s *Scope) { requireError(t, s.Transpose(src, dst, perm), nil) })
				got := make([]byte, total*4)
				requireError(t, dst.DownloadBytesInto(got), nil)
				for d0 := 0; d0 < 2; d0++ {
					for d1 := 0; d1 < 3; d1++ {
						for d2 := 0; d2 < 5; d2++ {
							for d3 := 0; d3 < 7; d3++ {
								inIdx := ((d0*3+d1)*5+d2)*7 + d3
								outIdx := ((d2*2+d0)*7+d3)*3 + d1
								g := int32(binary.LittleEndian.Uint32(got[outIdx*4:]))
								if g != int32(inIdx+1000) {
									t.Fatalf("Transpose4D Int32 out=%d got=%d want=%d", outIdx, g, inIdx+1000)
								}
							}
						}
					}
				}
				return
			}

			vals := make([]float32, total)
			for i := range vals {
				vals[i] = float32(i-100) * 0.125
			}
			ref := quantizeRef(vals, dt)
			uploadTyped(t, src, vals)
			runScopeOnce(t, d, func(s *Scope) { requireError(t, s.Transpose(src, dst, perm), nil) })
			got := downloadTyped(t, dst)
			want := make([]float32, total)
			for d0 := 0; d0 < 2; d0++ {
				for d1 := 0; d1 < 3; d1++ {
					for d2 := 0; d2 < 5; d2++ {
						for d3 := 0; d3 < 7; d3++ {
							inIdx := ((d0*3+d1)*5+d2)*7 + d3
							outIdx := ((d2*2+d0)*7+d3)*3 + d1
							want[outIdx] = ref[inIdx]
						}
					}
				}
			}
			assertParity(t, "Transpose4D/"+dt.String(), got, want, 1e-6)
		})
	}
}

func TestVulkanV2ALayerNormParity(t *testing.T) {
	d, _ := requireVulkanDevice(t)

	// Last-axis LayerNorm (widths < 256 and > 256, with/without bias, FP32 & FP16 & mixed weights)
	lnCases := []struct {
		name           string
		ioDT, wDT, bDT DType
		withBias       bool
		rows, width    int
		tol            float64
	}{
		{"F32_w387_bias", Float32, Float32, Float32, true, 5, 387, 1e-4},
		{"F32_w17_nobias", Float32, Float32, Float32, false, 7, 17, 1e-4},
		{"F32_wF16_bBF16", Float32, Float16, BFloat16, true, 4, 65, 1e-4},
		{"F16_w300_bias", Float16, Float16, Float16, true, 6, 300, 1e-2},
		{"F16_wF32_nobias", Float16, Float32, Float32, false, 5, 43, 1e-2},
	}

	const eps = float32(1e-5)
	for _, tc := range lnCases {
		t.Run("LastAxis/"+tc.name, func(t *testing.T) {
			inVals := make([]float32, tc.rows*tc.width)
			wVals := make([]float32, tc.width)
			bVals := make([]float32, tc.width)
			for i := range inVals {
				inVals[i] = float32((i%43)-21)*0.15 + 10.0 // offset tests shifted-mean stability
			}
			for i := range wVals {
				wVals[i] = 0.75 + float32(i%11)*0.05
				bVals[i] = float32((i%7)-3) * 0.1
			}
			inRef := quantizeRef(inVals, tc.ioDT)
			wRef := quantizeRef(wVals, tc.wDT)
			bRef := quantizeRef(bVals, tc.bDT)

			inT := requireTypedTensorVulkan(t, d, tc.ioDT, int64(tc.rows), int64(tc.width))
			wT := requireTypedTensorVulkan(t, d, tc.wDT, int64(tc.width))
			outT := requireTypedTensorVulkan(t, d, tc.ioDT, int64(tc.rows), int64(tc.width))
			uploadTyped(t, inT, inVals)
			uploadTyped(t, wT, wVals)

			var bT *Tensor
			if tc.withBias {
				bT = requireTypedTensorVulkan(t, d, tc.bDT, int64(tc.width))
				uploadTyped(t, bT, bVals)
			}

			runScopeOnce(t, d, func(s *Scope) {
				requireError(t, s.LayerNorm(inT, wT, bT, outT, eps), nil)
			})
			got := downloadTyped(t, outT)
			want := make([]float32, len(inVals))
			for r := 0; r < tc.rows; r++ {
				var mean float64
				for c := 0; c < tc.width; c++ {
					mean += float64(inRef[r*tc.width+c])
				}
				mean /= float64(tc.width)
				var variance float64
				for c := 0; c < tc.width; c++ {
					diff := float64(inRef[r*tc.width+c]) - mean
					variance += diff * diff
				}
				variance /= float64(tc.width)
				invStd := 1.0 / math.Sqrt(variance+float64(eps))
				for c := 0; c < tc.width; c++ {
					v := (float64(inRef[r*tc.width+c]) - mean) * invStd * float64(wRef[c])
					if tc.withBias {
						v += float64(bRef[c])
					}
					want[r*tc.width+c] = float32(v)
				}
			}
			assertParity(t, tc.name, got, want, tc.tol)
		})
	}

	// ChannelFirst LayerNorm over [N, C, H, W]
	for _, ioDT := range []DType{Float32, Float16} {
		t.Run("ChannelFirst/"+ioDT.String(), func(t *testing.T) {
			const N, C, H, W = 2, 19, 5, 7
			spatial := H * W
			inVals := make([]float32, N*C*spatial)
			wVals := make([]float32, C)
			bVals := make([]float32, C)
			for i := range inVals {
				inVals[i] = float32((i%37)-18) * 0.2
			}
			for i := range wVals {
				wVals[i] = 0.8 + float32(i%5)*0.1
				bVals[i] = float32((i%5)-2) * 0.05
			}
			inRef := quantizeRef(inVals, ioDT)
			wRef := quantizeRef(wVals, ioDT)
			bRef := quantizeRef(bVals, ioDT)

			inT := requireTypedTensorVulkan(t, d, ioDT, N, C, H, W)
			wT := requireTypedTensorVulkan(t, d, ioDT, C)
			bT := requireTypedTensorVulkan(t, d, ioDT, C)
			outT := requireTypedTensorVulkan(t, d, ioDT, N, C, H, W)
			uploadTyped(t, inT, inVals)
			uploadTyped(t, wT, wVals)
			uploadTyped(t, bT, bVals)

			runScopeOnce(t, d, func(s *Scope) {
				requireError(t, s.LayerNormChannelFirst(inT, wT, bT, outT, eps), nil)
			})
			got := downloadTyped(t, outT)
			want := make([]float32, len(inVals))
			for n := 0; n < N; n++ {
				for sp := 0; sp < spatial; sp++ {
					var mean float64
					for c := 0; c < C; c++ {
						mean += float64(inRef[(n*C+c)*spatial+sp])
					}
					mean /= float64(C)
					var variance float64
					for c := 0; c < C; c++ {
						diff := float64(inRef[(n*C+c)*spatial+sp]) - mean
						variance += diff * diff
					}
					variance /= float64(C)
					invStd := 1.0 / math.Sqrt(variance+float64(eps))
					for c := 0; c < C; c++ {
						idx := (n*C+c)*spatial + sp
						want[idx] = float32((float64(inRef[idx])-mean)*invStd*float64(wRef[c]) + float64(bRef[c]))
					}
				}
			}
			tol := 1e-4
			if ioDT == Float16 {
				tol = 1e-2
			}
			assertParity(t, "LayerNormChannelFirst/"+ioDT.String(), got, want, tol)
		})
	}
}

func TestVulkanV2ASoftmaxParity(t *testing.T) {
	d, _ := requireVulkanDevice(t)

	cases := []struct {
		name  string
		dt    DType
		shape []int64
		axis  int
		tol   float64
	}{
		{"LastAxis_F32_w300", Float32, []int64{4, 300}, 1, 1e-5},
		{"LastAxis_F16_w300", Float16, []int64{4, 300}, 1, 2e-3},
		{"Strided_F32_axis1", Float32, []int64{3, 19, 7}, 1, 1e-5},
		{"Strided_F16_axis1", Float16, []int64{3, 19, 7}, 1, 2e-3},
		{"Strided_F32_axis0", Float32, []int64{11, 5, 3}, 0, 1e-5},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			total := 1
			for _, dim := range tc.shape {
				total *= int(dim)
			}
			vals := make([]float32, total)
			for i := range vals {
				// Include large offset (+50) to verify max-subtraction numerical stability
				vals[i] = float32((i%23)-11)*0.3 + 50.0
			}
			ref := quantizeRef(vals, tc.dt)

			inT := requireTypedTensorVulkan(t, d, tc.dt, tc.shape...)
			outT := requireTypedTensorVulkan(t, d, tc.dt, tc.shape...)
			uploadTyped(t, inT, vals)

			runScopeOnce(t, d, func(s *Scope) {
				requireError(t, s.SoftmaxAxis(inT, outT, tc.axis), nil)
			})
			got := downloadTyped(t, outT)

			outer, axisSize, inner := 1, int(tc.shape[tc.axis]), 1
			for i := 0; i < tc.axis; i++ {
				outer *= int(tc.shape[i])
			}
			for i := tc.axis + 1; i < len(tc.shape); i++ {
				inner *= int(tc.shape[i])
			}
			want := make([]float32, total)
			for o := 0; o < outer; o++ {
				for inIdx := 0; inIdx < inner; inIdx++ {
					maxV := math.Inf(-1)
					for a := 0; a < axisSize; a++ {
						v := float64(ref[(o*axisSize+a)*inner+inIdx])
						if v > maxV {
							maxV = v
						}
					}
					sum := 0.0
					for a := 0; a < axisSize; a++ {
						sum += math.Exp(float64(ref[(o*axisSize+a)*inner+inIdx]) - maxV)
					}
					for a := 0; a < axisSize; a++ {
						idx := (o*axisSize+a)*inner + inIdx
						want[idx] = float32(math.Exp(float64(ref[idx])-maxV) / sum)
					}
				}
			}
			assertParity(t, tc.name, got, want, tc.tol)
		})
	}
}

func TestVulkanV2ASDPAParity(t *testing.T) {
	d, _ := requireVulkanDevice(t)

	cases := []struct {
		name                string
		dt                  DType
		B, H, Sq, Sk, D, Dv int
		maskMode            string // "none", "causal", "custom"
		tol                 float64
	}{
		{"F32_odd_D37_Dv29_nomask", Float32, 2, 3, 23, 35, 37, 29, "none", 1e-4},
		{"F16_odd_D37_Dv29_nomask", Float16, 2, 3, 23, 35, 37, 29, "none", 2e-2},
		{"F32_D64_causal", Float32, 2, 4, 33, 33, 64, 64, "causal", 1e-4},
		{"F16_D64_causal", Float16, 2, 4, 33, 33, 64, 64, "causal", 2e-2},
		{"F32_D128_custom_mask", Float32, 1, 2, 19, 37, 128, 128, "custom", 1e-4},
		{"F16_D128_custom_mask", Float16, 1, 2, 19, 37, 128, 128, "custom", 2e-2},
		{"F32_D192_Dv160_nomask", Float32, 1, 2, 17, 21, 192, 160, "none", 1e-4},
		{"F32_decode_Sq1_Sk65_D64", Float32, 2, 4, 1, 65, 64, 64, "none", 1e-4},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			qVals := make([]float32, tc.B*tc.H*tc.Sq*tc.D)
			kVals := make([]float32, tc.B*tc.H*tc.Sk*tc.D)
			vVals := make([]float32, tc.B*tc.H*tc.Sk*tc.Dv)
			for i := range qVals {
				qVals[i] = float32((i%19)-9) * 0.08
			}
			for i := range kVals {
				kVals[i] = float32((i%17)-8) * 0.08
			}
			for i := range vVals {
				vVals[i] = float32((i%13)-6) * 0.1
			}
			qRef := quantizeRef(qVals, tc.dt)
			kRef := quantizeRef(kVals, tc.dt)
			vRef := quantizeRef(vVals, tc.dt)

			qT := requireTypedTensorVulkan(t, d, tc.dt, int64(tc.B), int64(tc.H), int64(tc.Sq), int64(tc.D))
			kT := requireTypedTensorVulkan(t, d, tc.dt, int64(tc.B), int64(tc.H), int64(tc.Sk), int64(tc.D))
			vT := requireTypedTensorVulkan(t, d, tc.dt, int64(tc.B), int64(tc.H), int64(tc.Sk), int64(tc.Dv))
			oT := requireTypedTensorVulkan(t, d, tc.dt, int64(tc.B), int64(tc.H), int64(tc.Sq), int64(tc.Dv))
			uploadTyped(t, qT, qVals)
			uploadTyped(t, kT, kVals)
			uploadTyped(t, vT, vVals)

			var maskT *Tensor
			var maskRef []float32
			negInf := float32(math.Inf(-1))
			switch tc.maskMode {
			case "causal":
				maskVals := make([]float32, tc.Sq*tc.Sk)
				for q := 0; q < tc.Sq; q++ {
					for k := 0; k < tc.Sk; k++ {
						if k > q {
							maskVals[q*tc.Sk+k] = negInf
						}
					}
				}
				maskRef = quantizeRef(maskVals, tc.dt)
				maskT = requireTypedTensorVulkan(t, d, tc.dt, 1, 1, int64(tc.Sq), int64(tc.Sk))
				uploadTyped(t, maskT, maskVals)
			case "custom":
				maskVals := make([]float32, tc.B*tc.H*tc.Sq*tc.Sk)
				for i := range maskVals {
					if i%7 == 0 {
						maskVals[i] = -2.5
					} else {
						maskVals[i] = float32((i%5)-2) * 0.25
					}
				}
				maskRef = quantizeRef(maskVals, tc.dt)
				maskT = requireTypedTensorVulkan(t, d, tc.dt, int64(tc.B), int64(tc.H), int64(tc.Sq), int64(tc.Sk))
				uploadTyped(t, maskT, maskVals)
			}

			scale := float32(1.0 / math.Sqrt(float64(tc.D)))
			runScopeOnce(t, d, func(s *Scope) {
				requireError(t, s.ScaledDotProductAttention(qT, kT, vT, maskT, oT, scale), nil)
			})
			got := downloadTyped(t, oT)

			// CPU FP64 reference
			want := make([]float32, tc.B*tc.H*tc.Sq*tc.Dv)
			scores := make([]float64, tc.Sk)
			for b := 0; b < tc.B; b++ {
				for h := 0; h < tc.H; h++ {
					bh := b*tc.H + h
					for q := 0; q < tc.Sq; q++ {
						maxS := math.Inf(-1)
						for k := 0; k < tc.Sk; k++ {
							dot := 0.0
							for di := 0; di < tc.D; di++ {
								dot += float64(qRef[(bh*tc.Sq+q)*tc.D+di]) * float64(kRef[(bh*tc.Sk+k)*tc.D+di])
							}
							s := dot * float64(scale)
							switch tc.maskMode {
							case "causal":
								s += float64(maskRef[q*tc.Sk+k])
							case "custom":
								s += float64(maskRef[((bh*tc.Sq+q)*tc.Sk)+k])
							}
							scores[k] = s
							if s > maxS {
								maxS = s
							}
						}
						sum := 0.0
						for k := 0; k < tc.Sk; k++ {
							if math.IsInf(scores[k], -1) && math.IsInf(maxS, -1) {
								scores[k] = 0
							} else {
								scores[k] = math.Exp(scores[k] - maxS)
							}
							sum += scores[k]
						}
						for dv := 0; dv < tc.Dv; dv++ {
							acc := 0.0
							for k := 0; k < tc.Sk; k++ {
								acc += (scores[k] / sum) * float64(vRef[(bh*tc.Sk+k)*tc.Dv+dv])
							}
							want[(bh*tc.Sq+q)*tc.Dv+dv] = float32(acc)
						}
					}
				}
			}
			assertParity(t, tc.name, got, want, tc.tol)
		})
	}
}

func TestVulkanV2AAttentionMathParity(t *testing.T) {
	d, _ := requireVulkanDevice(t)

	// 1) RMSNorm (FP32, FP16, BF16 weights)
	for _, wDT := range []DType{Float32, Float16, BFloat16} {
		t.Run("RMSNorm/"+wDT.String(), func(t *testing.T) {
			const rows, width = 5, 307
			const eps = float32(1e-5)
			inVals := make([]float32, rows*width)
			wVals := make([]float32, width)
			for i := range inVals {
				inVals[i] = float32((i%29)-14) * 0.2
			}
			for i := range wVals {
				wVals[i] = 0.5 + float32(i%9)*0.1
			}
			wRef := quantizeRef(wVals, wDT)

			inT := requireTypedTensorVulkan(t, d, Float32, rows, width)
			wT := requireTypedTensorVulkan(t, d, wDT, width)
			outT := requireTypedTensorVulkan(t, d, Float32, rows, width)
			uploadTyped(t, inT, inVals)
			uploadTyped(t, wT, wVals)

			runScopeOnce(t, d, func(s *Scope) {
				requireError(t, s.RMSNorm(inT, wT, outT, eps), nil)
			})
			got := downloadTyped(t, outT)
			want := make([]float32, rows*width)
			for r := 0; r < rows; r++ {
				var sumSq float64
				for c := 0; c < width; c++ {
					v := float64(inVals[r*width+c])
					sumSq += v * v
				}
				inv := 1.0 / math.Sqrt(sumSq/float64(width)+float64(eps))
				for c := 0; c < width; c++ {
					want[r*width+c] = float32(float64(inVals[r*width+c]) * inv * float64(wRef[c]))
				}
			}
			assertParity(t, "RMSNorm/"+wDT.String(), got, want, 1e-4)
		})
	}

	// 2) RotatePairs (RoPE)
	t.Run("RotatePairs", func(t *testing.T) {
		const rows, heads, headWidth = 5, 4, 16
		const tableRows, position, tableStart = 12, 3, 1
		inVals := make([]float32, rows*heads*headWidth)
		cosVals := make([]float32, tableRows*(headWidth/2))
		sinVals := make([]float32, tableRows*(headWidth/2))
		for i := range inVals {
			inVals[i] = float32((i%23)-11) * 0.15
		}
		for r := 0; r < tableRows; r++ {
			for p := 0; p < headWidth/2; p++ {
				angle := float64(r+tableStart) / math.Pow(10000.0, float64(2*p)/float64(headWidth))
				cosVals[r*(headWidth/2)+p] = float32(math.Cos(angle))
				sinVals[r*(headWidth/2)+p] = float32(math.Sin(angle))
			}
		}

		inT := requireTypedTensorVulkan(t, d, Float32, rows, heads, headWidth)
		cosT := requireTypedTensorVulkan(t, d, Float32, tableRows, headWidth/2)
		sinT := requireTypedTensorVulkan(t, d, Float32, tableRows, headWidth/2)
		outT := requireTypedTensorVulkan(t, d, Float32, rows, heads, headWidth)
		uploadTyped(t, inT, inVals)
		uploadTyped(t, cosT, cosVals)
		uploadTyped(t, sinT, sinVals)

		runScopeOnce(t, d, func(s *Scope) {
			requireError(t, s.RotatePairs(inT, cosT, sinT, outT, headWidth, position, tableStart), nil)
		})
		got := downloadTyped(t, outT)
		want := make([]float32, len(inVals))
		pairs := headWidth / 2
		offset := position - tableStart
		for pair := 0; pair < len(inVals)/2; pair++ {
			row := pair / (pairs * heads)
			coeff := (offset+row)*pairs + pair%pairs
			c := float64(cosVals[coeff])
			s := float64(sinVals[coeff])
			x0 := float64(inVals[2*pair])
			x1 := float64(inVals[2*pair+1])
			want[2*pair] = float32(x0*c - x1*s)
			want[2*pair+1] = float32(x1*c + x0*s)
		}
		assertParity(t, "RotatePairs", got, want, 1e-5)
	})

	// 3) CausalAttention (GQA, prefill & decode, width <= 256 and > 256, FP32 & FP16 KV cache)
	caCases := []struct {
		name                        string
		kvDT                        DType
		rows, heads, kvHeads, width int64
		history, pos                int64
		tol                         float64
	}{
		{"GQA_Prefill_D64_F32", Float32, 21, 8, 2, 64, 21, 0, 1e-4},
		{"GQA_Prefill_D64_F16", Float16, 21, 8, 2, 64, 21, 0, 2e-2},
		{"GQA_Decode_D128_F32", Float32, 1, 8, 2, 128, 37, 36, 1e-4},
		{"GQA_Decode_D128_F16", Float16, 1, 8, 2, 128, 37, 36, 2e-2},
		{"MHA_LargeWidth_D280_F32", Float32, 3, 2, 2, 280, 19, 16, 1e-4},
	}

	for _, tc := range caCases {
		t.Run("CausalAttention/"+tc.name, func(t *testing.T) {
			qVals := make([]float32, tc.rows*tc.heads*tc.width)
			kVals := make([]float32, tc.history*tc.kvHeads*tc.width)
			vVals := make([]float32, tc.history*tc.kvHeads*tc.width)
			for i := range qVals {
				qVals[i] = float32((i%17)-8) * 0.08
			}
			for i := range kVals {
				kVals[i] = float32((i%19)-9) * 0.08
			}
			for i := range vVals {
				vVals[i] = float32((i%13)-6) * 0.1
			}

			qT := requireTypedTensorVulkan(t, d, Float32, tc.rows, tc.heads, tc.width)
			kT := requireTypedTensorVulkan(t, d, Float32, tc.history, tc.kvHeads, tc.width)
			vT := requireTypedTensorVulkan(t, d, Float32, tc.history, tc.kvHeads, tc.width)
			oT := requireTypedTensorVulkan(t, d, Float32, tc.rows, tc.heads, tc.width)
			uploadTyped(t, qT, qVals)
			uploadTyped(t, kT, kVals)
			uploadTyped(t, vT, vVals)

			cache, err := NewKVCacheWithDType(d, tc.history, tc.kvHeads, tc.width, tc.kvDT)
			requireError(t, err, nil)
			t.Cleanup(func() { requireError(t, cache.Close(), nil) })

			var upd *KVAppend
			runScopeOnce(t, d, func(s *Scope) {
				var aErr error
				upd, aErr = s.AppendKV(cache, kT, vT, 0)
				requireError(t, aErr, nil)
			})
			requireError(t, upd.Publish(), nil)

			runScopeOnce(t, d, func(s *Scope) {
				requireError(t, s.CausalAttention(qT, cache, oT, tc.pos), nil)
			})
			got := downloadTyped(t, oT)

			kRef := quantizeRef(kVals, tc.kvDT)
			vRef := quantizeRef(vVals, tc.kvDT)
			scale := 1.0 / math.Sqrt(float64(tc.width))
			want := make([]float32, len(qVals))
			for r := int64(0); r < tc.rows; r++ {
				visible := min(tc.history, tc.pos+r+1)
				for h := int64(0); h < tc.heads; h++ {
					kvh := h / (tc.heads / tc.kvHeads)
					scores := make([]float64, visible)
					maxS := math.Inf(-1)
					for tIdx := int64(0); tIdx < visible; tIdx++ {
						dot := 0.0
						for wi := int64(0); wi < tc.width; wi++ {
							qIdx := (r*tc.heads+h)*tc.width + wi
							kIdx := (tIdx*tc.kvHeads+kvh)*tc.width + wi
							dot += float64(qVals[qIdx]) * float64(kRef[kIdx])
						}
						scores[tIdx] = dot * scale
						if scores[tIdx] > maxS {
							maxS = scores[tIdx]
						}
					}
					sum := 0.0
					for tIdx := int64(0); tIdx < visible; tIdx++ {
						scores[tIdx] = math.Exp(scores[tIdx] - maxS)
						sum += scores[tIdx]
					}
					for wi := int64(0); wi < tc.width; wi++ {
						acc := 0.0
						for tIdx := int64(0); tIdx < visible; tIdx++ {
							vIdx := (tIdx*tc.kvHeads+kvh)*tc.width + wi
							acc += (scores[tIdx] / sum) * float64(vRef[vIdx])
						}
						want[(r*tc.heads+h)*tc.width+wi] = float32(acc)
					}
				}
			}
			assertParity(t, tc.name, got, want, tc.tol)
		})
	}
}

func TestVulkanV2ABroadcastAndUtilityOps(t *testing.T) {
	d, _ := requireVulkanDevice(t)

	// 1) Broadcast all 6 ops in FP32 and FP16
	for _, dt := range []DType{Float32, Float16} {
		lVals := make([]float32, 2*1*5*1)
		rVals := make([]float32, 1*3*1*7)
		for i := range lVals {
			lVals[i] = float32(i-4) * 0.5
		}
		for i := range rVals {
			v := float32((i%7)-3) * 0.5
			if v == 0 {
				v = 0.5
			}
			rVals[i] = v
		}
		lRef := quantizeRef(lVals, dt)
		rRef := quantizeRef(rVals, dt)

		lT := requireTypedTensorVulkan(t, d, dt, 2, 1, 5, 1)
		rT := requireTypedTensorVulkan(t, d, dt, 1, 3, 1, 7)
		oT := requireTypedTensorVulkan(t, d, dt, 2, 3, 5, 7)
		uploadTyped(t, lT, lVals)
		uploadTyped(t, rT, rVals)

		ops := []struct {
			name string
			call func(*Scope) error
			ref  func(a, b float64) float64
		}{
			{"Add", func(s *Scope) error { return s.AddBroadcast(lT, rT, oT) }, func(a, b float64) float64 { return a + b }},
			{"Sub", func(s *Scope) error { return s.SubBroadcast(lT, rT, oT) }, func(a, b float64) float64 { return a - b }},
			{"Mul", func(s *Scope) error { return s.MulBroadcast(lT, rT, oT) }, func(a, b float64) float64 { return a * b }},
			{"Div", func(s *Scope) error { return s.DivBroadcast(lT, rT, oT) }, func(a, b float64) float64 { return a / b }},
			{"Equal", func(s *Scope) error { return s.Equal(lT, rT, oT) }, func(a, b float64) float64 {
				if a == b {
					return 1
				}
				return 0
			}},
			{"Greater", func(s *Scope) error { return s.Greater(lT, rT, oT) }, func(a, b float64) float64 {
				if a > b {
					return 1
				}
				return 0
			}},
		}
		tol := 1e-4
		if dt == Float16 {
			tol = 2e-2
		}
		for _, op := range ops {
			t.Run(fmt.Sprintf("Broadcast/%s/%s", dt, op.name), func(t *testing.T) {
				runScopeOnce(t, d, func(s *Scope) { requireError(t, op.call(s), nil) })
				got := downloadTyped(t, oT)
				want := make([]float32, 2*3*5*7)
				idx := 0
				for i0 := 0; i0 < 2; i0++ {
					for i1 := 0; i1 < 3; i1++ {
						for i2 := 0; i2 < 5; i2++ {
							for i3 := 0; i3 < 7; i3++ {
								a := float64(lRef[i0*5+i2])
								b := float64(rRef[i1*7+i3])
								want[idx] = float32(op.ref(a, b))
								idx++
							}
						}
					}
				}
				assertParity(t, op.name, got, want, tol)
			})
		}
	}

	// 2) AddRowVector, Scale, Clip, Where, Concat, SliceAxis, Cast
	for _, dt := range []DType{Float32, Float16} {
		tol := 1e-5
		if dt == Float16 {
			tol = 1e-2
		}

		t.Run("AddRowVector/"+dt.String(), func(t *testing.T) {
			const b, r, c = 2, 7, 19
			vals := make([]float32, b*r*c)
			row := make([]float32, c)
			for i := range vals {
				vals[i] = float32((i%23)-11) * 0.25
			}
			for i := range row {
				row[i] = float32(i-9) * 0.125
			}
			vRef := quantizeRef(vals, dt)
			rRef := quantizeRef(row, dt)
			vT := requireTypedTensorVulkan(t, d, dt, b, r, c)
			rT := requireTypedTensorVulkan(t, d, dt, c)
			uploadTyped(t, vT, vals)
			uploadTyped(t, rT, row)

			runScopeOnce(t, d, func(s *Scope) { requireError(t, s.AddRowVector(vT, rT), nil) })
			got := downloadTyped(t, vT)
			want := make([]float32, len(vals))
			for i := range want {
				want[i] = vRef[i] + rRef[i%c]
			}
			assertParity(t, "AddRowVector", got, want, tol)
		})

		t.Run("Scale/"+dt.String(), func(t *testing.T) {
			const n = 277
			vals := make([]float32, n)
			for i := range vals {
				vals[i] = float32((i%31)-15) * 0.2
			}
			ref := quantizeRef(vals, dt)
			src := requireTypedTensorVulkan(t, d, dt, n)
			dst := requireTypedTensorVulkan(t, d, dt, n)
			uploadTyped(t, src, vals)

			runScopeOnce(t, d, func(s *Scope) { requireError(t, s.Scale(src, dst, -2.5), nil) })
			got := downloadTyped(t, dst)
			want := make([]float32, n)
			for i := range want {
				want[i] = ref[i] * -2.5
			}
			assertParity(t, "Scale", got, want, tol)
		})

		t.Run("Clip/"+dt.String(), func(t *testing.T) {
			const n = 131
			vals := make([]float32, n)
			for i := range vals {
				vals[i] = float32(i-65) * 0.1
			}
			ref := quantizeRef(vals, dt)
			src := requireTypedTensorVulkan(t, d, dt, n)
			dst := requireTypedTensorVulkan(t, d, dt, n)
			uploadTyped(t, src, vals)

			runScopeOnce(t, d, func(s *Scope) { requireError(t, s.Clip(src, dst, -1.5, 2.0), nil) })
			got := downloadTyped(t, dst)
			want := make([]float32, n)
			for i, v := range ref {
				if v < -1.5 {
					v = -1.5
				} else if v > 2.0 {
					v = 2.0
				}
				want[i] = v
			}
			assertParity(t, "Clip", got, want, tol)
		})

		t.Run("Where/"+dt.String(), func(t *testing.T) {
			cVals := make([]float32, 2*1*5)
			xVals := make([]float32, 1*3*5)
			yVals := make([]float32, 2*3*1)
			for i := range cVals {
				if i%2 == 0 {
					cVals[i] = 1.0
				}
			}
			for i := range xVals {
				xVals[i] = float32(i+1) * 0.5
			}
			for i := range yVals {
				yVals[i] = -float32(i+1) * 0.25
			}
			xRef := quantizeRef(xVals, dt)
			yRef := quantizeRef(yVals, dt)

			cT := requireTypedTensorVulkan(t, d, dt, 2, 1, 5)
			xT := requireTypedTensorVulkan(t, d, dt, 1, 3, 5)
			yT := requireTypedTensorVulkan(t, d, dt, 2, 3, 1)
			oT := requireTypedTensorVulkan(t, d, dt, 2, 3, 5)
			uploadTyped(t, cT, cVals)
			uploadTyped(t, xT, xVals)
			uploadTyped(t, yT, yVals)

			runScopeOnce(t, d, func(s *Scope) { requireError(t, s.Where(cT, xT, yT, oT), nil) })
			got := downloadTyped(t, oT)
			want := make([]float32, 2*3*5)
			idx := 0
			for i0 := 0; i0 < 2; i0++ {
				for i1 := 0; i1 < 3; i1++ {
					for i2 := 0; i2 < 5; i2++ {
						if cVals[i0*5+i2] != 0 {
							want[idx] = xRef[i1*5+i2]
						} else {
							want[idx] = yRef[i0*3+i1]
						}
						idx++
					}
				}
			}
			assertParity(t, "Where", got, want, 1e-6)
		})

		t.Run("Concat/"+dt.String(), func(t *testing.T) {
			t0 := requireTypedTensorVulkan(t, d, dt, 2, 3, 5)
			t1 := requireTypedTensorVulkan(t, d, dt, 2, 4, 5)
			t2 := requireTypedTensorVulkan(t, d, dt, 2, 2, 5)
			dst := requireTypedTensorVulkan(t, d, dt, 2, 9, 5)

			v0 := make([]float32, 2*3*5)
			v1 := make([]float32, 2*4*5)
			v2 := make([]float32, 2*2*5)
			for i := range v0 {
				v0[i] = float32(i) * 0.25
			}
			for i := range v1 {
				v1[i] = float32(100+i) * 0.25
			}
			for i := range v2 {
				v2[i] = float32(200+i) * 0.25
			}
			r0, r1, r2 := quantizeRef(v0, dt), quantizeRef(v1, dt), quantizeRef(v2, dt)
			uploadTyped(t, t0, v0)
			uploadTyped(t, t1, v1)
			uploadTyped(t, t2, v2)

			runScopeOnce(t, d, func(s *Scope) { requireError(t, s.Concat([]*Tensor{t0, t1, t2}, dst, 1), nil) })
			got := downloadTyped(t, dst)
			want := make([]float32, 2*9*5)
			for o := 0; o < 2; o++ {
				for in := 0; in < 5; in++ {
					for a := 0; a < 3; a++ {
						want[(o*9+a)*5+in] = r0[(o*3+a)*5+in]
					}
					for a := 0; a < 4; a++ {
						want[(o*9+3+a)*5+in] = r1[(o*4+a)*5+in]
					}
					for a := 0; a < 2; a++ {
						want[(o*9+7+a)*5+in] = r2[(o*2+a)*5+in]
					}
				}
			}
			assertParity(t, "Concat", got, want, 1e-6)
		})

		t.Run("SliceAxis/"+dt.String(), func(t *testing.T) {
			src := requireTypedTensorVulkan(t, d, dt, 2, 10, 4)
			dstPos := requireTypedTensorVulkan(t, d, dt, 2, 4, 4)
			dstNeg := requireTypedTensorVulkan(t, d, dt, 2, 4, 4)
			vals := make([]float32, 2*10*4)
			for i := range vals {
				vals[i] = float32(i-40) * 0.25
			}
			ref := quantizeRef(vals, dt)
			uploadTyped(t, src, vals)

			runScopeOnce(t, d, func(s *Scope) {
				requireError(t, s.SliceAxis(src, dstPos, 1, 1, 2), nil)  // indices 1, 3, 5, 7
				requireError(t, s.SliceAxis(src, dstNeg, 1, 8, -2), nil) // indices 8, 6, 4, 2
			})
			gotPos := downloadTyped(t, dstPos)
			gotNeg := downloadTyped(t, dstNeg)
			wantPos := make([]float32, 2*4*4)
			wantNeg := make([]float32, 2*4*4)
			for o := 0; o < 2; o++ {
				for y := 0; y < 4; y++ {
					for in := 0; in < 4; in++ {
						wantPos[(o*4+y)*4+in] = ref[(o*10+(1+y*2))*4+in]
						wantNeg[(o*4+y)*4+in] = ref[(o*10+(8-y*2))*4+in]
					}
				}
			}
			assertParity(t, "SliceAxis pos", gotPos, wantPos, 1e-6)
			assertParity(t, "SliceAxis neg", gotNeg, wantNeg, 1e-6)
		})
	}

	// 3) Cast across Float32, Float16, BFloat16
	castPairs := [][2]DType{
		{Float32, Float16},
		{Float16, Float32},
		{Float32, BFloat16},
		{BFloat16, Float32},
		{Float16, BFloat16},
		{BFloat16, Float16},
	}
	for _, pair := range castPairs {
		srcDT, dstDT := pair[0], pair[1]
		t.Run(fmt.Sprintf("Cast/%s_to_%s", srcDT, dstDT), func(t *testing.T) {
			const n = 259
			vals := make([]float32, n)
			for i := range vals {
				vals[i] = float32((i%41)-20) * 0.375
			}
			src := requireTypedTensorVulkan(t, d, srcDT, n)
			dst := requireTypedTensorVulkan(t, d, dstDT, n)
			uploadTyped(t, src, vals)

			runScopeOnce(t, d, func(s *Scope) { requireError(t, s.Cast(src, dst), nil) })
			got := downloadTyped(t, dst)
			want := quantizeRef(quantizeRef(vals, srcDT), dstDT)
			assertParity(t, fmt.Sprintf("Cast %s->%s", srcDT, dstDT), got, want, 1e-6)
		})
	}
}

func TestVulkanV2AStagingRingEndToEnd(t *testing.T) {
	d, rt, err := openVulkanIsolated(vulkan.WithForceStaging(true))
	if errors.Is(err, ErrBackendUnavailable) {
		t.Skipf("Vulkan backend unavailable: %v", err)
	}
	requireError(t, err, nil)
	t.Cleanup(func() {
		requireError(t, d.Close(), nil)
		requireError(t, rt.Close(), nil)
	})

	// Single-submit FP16 transformer sub-chain under forced staging ring:
	// xF32 -> Cast(FP16) -> LayerNorm -> SDPA(causal mask) -> Cast(FP32)
	const B, H, S, D = 1, 2, 17, 32
	xVals := make([]float32, B*H*S*D)
	wVals := make([]float32, D)
	bVals := make([]float32, D)
	maskVals := make([]float32, S*S)
	for i := range xVals {
		xVals[i] = float32((i%23)-11) * 0.1
	}
	for i := range wVals {
		wVals[i] = 1.0
		bVals[i] = 0.0
	}
	negInf := float32(math.Inf(-1))
	for q := 0; q < S; q++ {
		for k := 0; k < S; k++ {
			if k > q {
				maskVals[q*S+k] = negInf
			}
		}
	}

	xF32 := requireTypedTensorVulkan(t, d, Float32, B, H, S, D)
	xF16 := requireTypedTensorVulkan(t, d, Float16, B, H, S, D)
	lnF16 := requireTypedTensorVulkan(t, d, Float16, B, H, S, D)
	wF16 := requireTypedTensorVulkan(t, d, Float16, D)
	bF16 := requireTypedTensorVulkan(t, d, Float16, D)
	maskF16 := requireTypedTensorVulkan(t, d, Float16, 1, 1, S, S)
	attnF16 := requireTypedTensorVulkan(t, d, Float16, B, H, S, D)
	outF32 := requireTypedTensorVulkan(t, d, Float32, B, H, S, D)

	uploadTyped(t, xF32, xVals)
	uploadTyped(t, wF16, wVals)
	uploadTyped(t, bF16, bVals)
	uploadTyped(t, maskF16, maskVals)

	scale := float32(1.0 / math.Sqrt(float64(D)))
	runScopeOnce(t, d, func(s *Scope) {
		requireError(t, s.Cast(xF32, xF16), nil)
		requireError(t, s.LayerNorm(xF16, wF16, bF16, lnF16, 1e-5), nil)
		requireError(t, s.ScaledDotProductAttention(lnF16, lnF16, lnF16, maskF16, attnF16, scale), nil)
		requireError(t, s.Cast(attnF16, outF32), nil)
	})

	got := downloadTyped(t, outF32)
	snap := rt.ResourceSnapshot()
	if snap.StagingUploads < 4 || snap.StagingDownloads < 1 || snap.DirectUploads != 0 || snap.DirectDownloads != 0 {
		t.Fatalf("expected staging-only transfers, got %+v", snap)
	}
	if snap.SubmittedCommands != 1 || snap.CompletedCommands != 1 {
		t.Fatalf("expected 1 single-submit command buffer, got %+v", snap)
	}

	// Verify zero NaNs and finite output matching CPU reference
	lnRef := make([]float32, len(xVals))
	for r := 0; r < B*H*S; r++ {
		var mean float64
		for c := 0; c < D; c++ {
			mean += float64(Float16ToFloat32(Float32ToFloat16(xVals[r*D+c])))
		}
		mean /= float64(D)
		var variance float64
		for c := 0; c < D; c++ {
			diff := float64(Float16ToFloat32(Float32ToFloat16(xVals[r*D+c]))) - mean
			variance += diff * diff
		}
		invStd := 1.0 / math.Sqrt(variance/float64(D)+1e-5)
		for c := 0; c < D; c++ {
			v := (float64(Float16ToFloat32(Float32ToFloat16(xVals[r*D+c]))) - mean) * invStd
			lnRef[r*D+c] = Float16ToFloat32(Float32ToFloat16(float32(v)))
		}
	}
	want := make([]float32, len(xVals))
	for h := 0; h < H; h++ {
		for q := 0; q < S; q++ {
			scores := make([]float64, q+1)
			maxS := math.Inf(-1)
			for k := 0; k <= q; k++ {
				dot := 0.0
				for di := 0; di < D; di++ {
					dot += float64(lnRef[(h*S+q)*D+di]) * float64(lnRef[(h*S+k)*D+di])
				}
				scores[k] = dot * float64(scale)
				if scores[k] > maxS {
					maxS = scores[k]
				}
			}
			sum := 0.0
			for k := 0; k <= q; k++ {
				scores[k] = math.Exp(scores[k] - maxS)
				sum += scores[k]
			}
			for di := 0; di < D; di++ {
				acc := 0.0
				for k := 0; k <= q; k++ {
					acc += (scores[k] / sum) * float64(lnRef[(h*S+k)*D+di])
				}
				want[(h*S+q)*D+di] = float32(acc)
			}
		}
	}
	assertParity(t, "StagingRing FP16 LN+SDPA", got, want, 2e-2)
}
