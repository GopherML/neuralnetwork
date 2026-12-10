package f32_test

import (
	"math"
	"testing"

	"github.com/GopherML/neuralnetwork/internal/f32"
)

func Test_Math_UnaryFunctions(t *testing.T) {
	type testcase struct {
		name   string
		input  float32
		fn     func(float32) float32
		want   float32
		wantFn func(float32) bool
		tol    float32
	}

	var (
		negZero float32
		posInf  float32
		negInf  float32
		nanVal  float32
		tests   []testcase
	)

	negZero = float32(math.Copysign(0, -1))
	posInf = f32.Inf(1)
	negInf = f32.Inf(-1)
	nanVal = f32.NaN()

	tests = []testcase{
		{
			name:  "Abs positive",
			input: 3.5,
			fn:    f32.Abs,
			want:  3.5,
		},
		{
			name:  "Abs negative",
			input: -3.5,
			fn:    f32.Abs,
			want:  3.5,
		},
		{
			name:  "Abs negative zero clears sign bit",
			input: negZero,
			fn:    f32.Abs,
			wantFn: func(got float32) bool {
				return got == 0 && !math.Signbit(float64(got))
			},
		},
		{
			name:  "Abs negative inf",
			input: negInf,
			fn:    f32.Abs,
			wantFn: func(got float32) bool {
				return f32.IsInf(got, 1)
			},
		},
		{
			name:   "Abs NaN",
			input:  nanVal,
			fn:     f32.Abs,
			wantFn: f32.IsNaN,
		},
		{
			name:  "Erf zero",
			input: 0,
			fn:    f32.Erf,
			want:  0,
		},
		{
			name:  "Erf positive",
			input: 1,
			fn:    f32.Erf,
			want:  float32(math.Erf(1)),
			tol:   1e-6,
		},
		{
			name:  "Erf negative",
			input: -1,
			fn:    f32.Erf,
			want:  float32(math.Erf(-1)),
			tol:   1e-6,
		},
		{
			name:  "Erf positive inf",
			input: posInf,
			fn:    f32.Erf,
			want:  1,
		},
		{
			name:  "Erf negative inf",
			input: negInf,
			fn:    f32.Erf,
			want:  -1,
		},
		{
			name:   "Erf NaN",
			input:  nanVal,
			fn:     f32.Erf,
			wantFn: f32.IsNaN,
		},
		{
			name:  "Exp zero",
			input: 0,
			fn:    f32.Exp,
			want:  1,
		},
		{
			name:  "Exp negative",
			input: -1,
			fn:    f32.Exp,
			want:  float32(math.Exp(-1)),
			tol:   1e-6,
		},
		{
			name:  "Exp positive",
			input: 2,
			fn:    f32.Exp,
			want:  float32(math.Exp(2)),
			tol:   1e-5,
		},
		{
			name:  "Exp negative inf",
			input: negInf,
			fn:    f32.Exp,
			want:  0,
		},
		{
			name:  "Exp positive inf",
			input: posInf,
			fn:    f32.Exp,
			wantFn: func(got float32) bool {
				return f32.IsInf(got, 1)
			},
		},
		{
			name:   "Exp NaN",
			input:  nanVal,
			fn:     f32.Exp,
			wantFn: f32.IsNaN,
		},
		{
			name:  "Log one",
			input: 1,
			fn:    f32.Log,
			want:  0,
		},
		{
			name:  "Log e",
			input: float32(math.E),
			fn:    f32.Log,
			want:  1,
			tol:   1e-6,
		},
		{
			name:  "Log zero",
			input: 0,
			fn:    f32.Log,
			wantFn: func(got float32) bool {
				return f32.IsInf(got, -1)
			},
		},
		{
			name:   "Log negative",
			input:  -1,
			fn:     f32.Log,
			wantFn: f32.IsNaN,
		},
		{
			name:   "Log NaN",
			input:  nanVal,
			fn:     f32.Log,
			wantFn: f32.IsNaN,
		},
		{
			name:  "Sqrt zero",
			input: 0,
			fn:    f32.Sqrt,
			want:  0,
		},
		{
			name:  "Sqrt four",
			input: 4,
			fn:    f32.Sqrt,
			want:  2,
		},
		{
			name:   "Sqrt negative",
			input:  -1,
			fn:     f32.Sqrt,
			wantFn: f32.IsNaN,
		},
		{
			name:  "Sqrt positive inf",
			input: posInf,
			fn:    f32.Sqrt,
			wantFn: func(got float32) bool {
				return f32.IsInf(got, 1)
			},
		},
		{
			name:   "Sqrt NaN",
			input:  nanVal,
			fn:     f32.Sqrt,
			wantFn: f32.IsNaN,
		},
		{
			name:  "Tanh zero",
			input: 0,
			fn:    f32.Tanh,
			want:  0,
		},
		{
			name:  "Tanh positive",
			input: 1,
			fn:    f32.Tanh,
			want:  float32(math.Tanh(1)),
			tol:   1e-6,
		},
		{
			name:  "Tanh negative",
			input: -1,
			fn:    f32.Tanh,
			want:  float32(math.Tanh(-1)),
			tol:   1e-6,
		},
		{
			name:  "Tanh positive inf",
			input: posInf,
			fn:    f32.Tanh,
			want:  1,
		},
		{
			name:  "Tanh negative inf",
			input: negInf,
			fn:    f32.Tanh,
			want:  -1,
		},
		{
			name:   "Tanh NaN",
			input:  nanVal,
			fn:     f32.Tanh,
			wantFn: f32.IsNaN,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var (
				got  float32
				diff float32
			)

			got = tt.fn(tt.input)
			if tt.wantFn != nil {
				if !tt.wantFn(got) {
					t.Fatalf("got = %v, predicate failed", got)
				}
				return
			}

			diff = got - tt.want
			if diff < 0 {
				diff = -diff
			}
			if diff > tt.tol || f32.IsNaN(diff) {
				t.Fatalf("got = %v, want %v (tol %v)", got, tt.want, tt.tol)
			}
		})
	}
}

func Test_Math_Pow(t *testing.T) {
	type testcase struct {
		name   string
		x      float32
		y      float32
		want   float32
		wantFn func(float32) bool
		tol    float32
	}

	var tests []testcase

	tests = []testcase{
		{
			name: "positive integer exponent",
			x:    2,
			y:    3,
			want: 8,
		},
		{
			name: "negative exponent",
			x:    2,
			y:    -1,
			want: 0.5,
		},
		{
			name: "zero exponent",
			x:    -3.5,
			y:    0,
			want: 1,
		},
		{
			name:   "negative base fractional exponent",
			x:      -2,
			y:      0.5,
			wantFn: f32.IsNaN,
		},
		{
			name: "inf exponent",
			x:    2,
			y:    f32.Inf(1),
			wantFn: func(got float32) bool {
				return f32.IsInf(got, 1)
			},
		},
		{
			name:   "NaN base",
			x:      f32.NaN(),
			y:      2,
			wantFn: f32.IsNaN,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var (
				got  float32
				diff float32
			)

			got = f32.Pow(tt.x, tt.y)
			if tt.wantFn != nil {
				if !tt.wantFn(got) {
					t.Fatalf("Pow(%v, %v) = %v, predicate failed", tt.x, tt.y, got)
				}
				return
			}

			diff = f32.Abs(got - tt.want)
			if diff > tt.tol || f32.IsNaN(diff) {
				t.Fatalf("Pow(%v, %v) = %v, want %v", tt.x, tt.y, got, tt.want)
			}
		})
	}
}

func Test_Math_InfAndNaNPredicates(t *testing.T) {
	type infCase struct {
		name  string
		value float32
		sign  int
		want  bool
	}

	type nanCase struct {
		name  string
		value float32
		want  bool
	}

	var (
		infTests []infCase
		nanTests []nanCase
	)

	infTests = []infCase{
		{name: "pos inf matches 1", value: f32.Inf(1), sign: 1, want: true},
		{name: "pos inf matches 0", value: f32.Inf(0), sign: 0, want: true},
		{name: "pos inf rejects -1", value: f32.Inf(1), sign: -1, want: false},
		{name: "neg inf matches -1", value: f32.Inf(-1), sign: -1, want: true},
		{name: "neg inf matches 0", value: f32.Inf(-1), sign: 0, want: true},
		{name: "neg inf rejects 1", value: f32.Inf(-1), sign: 1, want: false},
		{name: "finite rejects 0", value: 42, sign: 0, want: false},
		{name: "zero rejects 0", value: 0, sign: 0, want: false},
		{name: "NaN rejects 0", value: f32.NaN(), sign: 0, want: false},
	}

	for _, tt := range infTests {
		t.Run(tt.name, func(t *testing.T) {
			if got := f32.IsInf(tt.value, tt.sign); got != tt.want {
				t.Fatalf("IsInf(%v, %d) = %v, want %v", tt.value, tt.sign, got, tt.want)
			}
		})
	}

	nanTests = []nanCase{
		{name: "NaN is true", value: f32.NaN(), want: true},
		{name: "zero is false", value: 0, want: false},
		{name: "negative is false", value: -1.25, want: false},
		{name: "pos inf is false", value: f32.Inf(1), want: false},
		{name: "neg inf is false", value: f32.Inf(-1), want: false},
	}

	for _, tt := range nanTests {
		t.Run(tt.name, func(t *testing.T) {
			if got := f32.IsNaN(tt.value); got != tt.want {
				t.Fatalf("IsNaN(%v) = %v, want %v", tt.value, got, tt.want)
			}
		})
	}
}

func Test_Math_EdgeLengthsBatchConsistency(t *testing.T) {
	var (
		lengths []int
		length  int
	)

	lengths = []int{0, 1, 3, 4, 7, 8, 15, 16, 33}
	for _, length = range lengths {
		t.Run("len", func(t *testing.T) {
			var (
				index int
				value float32
			)

			for index = 0; index < length; index++ {
				value = float32(index-length/2) * 0.25
				if got := f32.Abs(value); got < 0 {
					t.Fatalf("Abs(%v) = %v < 0 at length %d", value, got, length)
				}
				if got := f32.Tanh(value); got < -1 || got > 1 {
					t.Fatalf("Tanh(%v) = %v out of [-1, 1] at length %d", value, got, length)
				}
			}
		})
	}
}
