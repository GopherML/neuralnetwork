package float32elementwise_test

import (
	"fmt"
	"math"
	"testing"

	"github.com/GopherML/neuralnetwork/internal/float32elementwise"
)

func Test_BinaryOps_EdgeLengthsAndEmpty(t *testing.T) {
	type opCase struct {
		name string
		fast func(left, right, result []float32)
		pure func(left, right, result []float32)
	}

	var (
		ops     []opCase
		lengths []int
		op      opCase
		length  int
	)

	ops = []opCase{
		{
			name: "Add",
			fast: float32elementwise.Add,
			pure: float32elementwise.AddPure,
		},
		{
			name: "Subtract",
			fast: float32elementwise.Subtract,
			pure: float32elementwise.SubtractPure,
		},
		{
			name: "Multiply",
			fast: float32elementwise.Multiply,
			pure: float32elementwise.MultiplyPure,
		},
	}

	lengths = []int{0, 1, 3, 4, 7, 8, 9, 15, 16, 17, 33, 65}

	for _, op = range ops {
		t.Run(op.name, func(t *testing.T) {
			t.Run("nil empty slices", func(t *testing.T) {
				op.fast(nil, nil, nil)
				op.pure(nil, nil, nil)
			})

			for _, length = range lengths {
				t.Run(fmt.Sprintf("len_%d", length), func(t *testing.T) {
					var (
						left       []float32
						right      []float32
						gotFast    []float32
						gotPure    []float32
						leftBefore []float32
						rightAfter []float32
						index      int
					)

					left = make([]float32, length)
					right = make([]float32, length)
					gotFast = make([]float32, length)
					gotPure = make([]float32, length)

					for index = 0; index < length; index++ {
						left[index] = float32(index-length/2)*0.5 + 0.25
						right[index] = float32((index%7)-3)*1.25 - 0.5
						gotFast[index] = -999
						gotPure[index] = -999
					}

					leftBefore = append([]float32(nil), left...)
					rightAfter = append([]float32(nil), right...)

					op.fast(left, right, gotFast)
					op.pure(left, right, gotPure)

					requireFloat32SlicesBitOrApproxEqual(t, gotFast, gotPure)
					requireFloat32SlicesBitOrApproxEqual(t, left, leftBefore)
					requireFloat32SlicesBitOrApproxEqual(t, right, rightAfter)
				})
			}
		})
	}
}

func Test_BinaryOps_AliasingAndInPlace(t *testing.T) {
	type opCase struct {
		name string
		fast func(left, right, result []float32)
		pure func(left, right, result []float32)
	}

	type aliasMode struct {
		name string
		run  func(op opCase, left, right []float32) (got []float32)
	}

	var (
		ops     []opCase
		modes   []aliasMode
		lengths []int
		op      opCase
		mode    aliasMode
		length  int
	)

	ops = []opCase{
		{
			name: "Add",
			fast: float32elementwise.Add,
			pure: float32elementwise.AddPure,
		},
		{
			name: "Subtract",
			fast: float32elementwise.Subtract,
			pure: float32elementwise.SubtractPure,
		},
		{
			name: "Multiply",
			fast: float32elementwise.Multiply,
			pure: float32elementwise.MultiplyPure,
		},
	}

	modes = []aliasMode{
		{
			name: "alias_left",
			run: func(op opCase, left, right []float32) (got []float32) {
				op.fast(left, right, left)
				return left
			},
		},
		{
			name: "alias_right",
			run: func(op opCase, left, right []float32) (got []float32) {
				op.fast(left, right, right)
				return right
			},
		},
		{
			name: "alias_all",
			run: func(op opCase, left, _ []float32) (got []float32) {
				op.fast(left, left, left)
				return left
			},
		},
	}

	lengths = []int{0, 1, 3, 4, 7, 8, 9, 15, 16, 17, 65}

	for _, op = range ops {
		for _, mode = range modes {
			for _, length = range lengths {
				t.Run(fmt.Sprintf("%s/%s/len_%d", op.name, mode.name, length), func(t *testing.T) {
					var (
						left      []float32
						right     []float32
						want      []float32
						got       []float32
						pureRight []float32
						index     int
					)

					left = make([]float32, length)
					right = make([]float32, length)
					want = make([]float32, length)

					for index = 0; index < length; index++ {
						left[index] = float32(index+1) * 0.75
						right[index] = float32((index%5)-2) * 1.5
					}

					pureRight = right
					if mode.name == "alias_all" {
						pureRight = left
					}
					op.pure(left, pureRight, want)

					got = mode.run(op, left, right)
					requireFloat32SlicesBitOrApproxEqual(t, got, want)
				})
			}
		}
	}
}

func Test_BinaryOps_SpecialValues(t *testing.T) {
	type opCase struct {
		name string
		fast func(left, right, result []float32)
		pure func(left, right, result []float32)
	}

	var (
		negZero float32
		posInf  float32
		negInf  float32
		nanVal  float32
		ops     []opCase
		lengths []int
		op      opCase
		length  int
	)

	negZero = float32(math.Copysign(0, -1))
	posInf = float32(math.Inf(1))
	negInf = float32(math.Inf(-1))
	nanVal = float32(math.NaN())

	ops = []opCase{
		{name: "Add", fast: float32elementwise.Add, pure: float32elementwise.AddPure},
		{name: "Subtract", fast: float32elementwise.Subtract, pure: float32elementwise.SubtractPure},
		{name: "Multiply", fast: float32elementwise.Multiply, pure: float32elementwise.MultiplyPure},
	}
	lengths = []int{8, 17}

	for _, op = range ops {
		for _, length = range lengths {
			t.Run(fmt.Sprintf("%s/len_%d", op.name, length), func(t *testing.T) {
				var (
					leftPattern  []float32
					rightPattern []float32
					left         []float32
					right        []float32
					gotFast      []float32
					gotPure      []float32
					index        int
				)

				leftPattern = []float32{nanVal, 1, posInf, negInf, posInf, negZero, negZero, 0}
				rightPattern = []float32{1, nanVal, 1, -1, negInf, negZero, 0, -1}

				left = make([]float32, length)
				right = make([]float32, length)
				gotFast = make([]float32, length)
				gotPure = make([]float32, length)

				for index = 0; index < length; index++ {
					left[index] = leftPattern[index%len(leftPattern)]
					right[index] = rightPattern[index%len(rightPattern)]
				}

				op.fast(left, right, gotFast)
				op.pure(left, right, gotPure)

				requireFloat32SlicesBitOrApproxEqual(t, gotFast, gotPure)
			})
		}
	}
}

func requireFloat32SlicesBitOrApproxEqual(tb testing.TB, got, want []float32) {
	var index int

	tb.Helper()

	if len(got) != len(want) {
		tb.Fatalf("slice length = %d, want %d", len(got), len(want))
	}

	for index = range want {
		if math.IsNaN(float64(want[index])) {
			if !math.IsNaN(float64(got[index])) {
				tb.Fatalf("index %d: got %v, want NaN", index, got[index])
			}
			continue
		}
		if math.IsInf(float64(want[index]), 0) {
			if math.Float32bits(got[index]) != math.Float32bits(want[index]) {
				tb.Fatalf("index %d: got %v, want %v", index, got[index], want[index])
			}
			continue
		}
		if want[index] == 0 {
			if math.Float32bits(got[index]) != math.Float32bits(want[index]) {
				tb.Fatalf("index %d: got zero bits %#x, want %#x", index, math.Float32bits(got[index]), math.Float32bits(want[index]))
			}
			continue
		}
		if got[index] != want[index] {
			tb.Fatalf("index %d: got %v, want %v", index, got[index], want[index])
		}
	}
}
