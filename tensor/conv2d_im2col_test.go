package tensor

import (
	"math"
	"testing"
)

func TestConv2DIm2ColMatchesScalarReference(t *testing.T) {
	tests := []struct {
		name    string
		inShape []int64
		wShape  []int64
		cfg     Conv2DConfig
		withB   bool
	}{
		{
			name:    "stride1_pad1_3x3",
			inShape: []int64{1, 32, 24, 24},
			wShape:  []int64{32, 32, 3, 3},
			cfg:     Conv2DConfig{Strides: [2]int64{1, 1}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}, Groups: 1},
			withB:   true,
		},
		{
			name:    "stride2_pad1_3x3_batch2",
			inShape: []int64{2, 32, 32, 32},
			wShape:  []int64{32, 32, 3, 3},
			cfg:     Conv2DConfig{Strides: [2]int64{2, 2}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}, Groups: 1},
			withB:   true,
		},
		{
			name:    "dilated_2_no_bias",
			inShape: []int64{1, 32, 24, 24},
			wShape:  []int64{32, 32, 3, 3},
			cfg:     Conv2DConfig{Strides: [2]int64{1, 1}, Pads: [4]int64{2, 2, 2, 2}, Dilations: [2]int64{2, 2}, Groups: 1},
			withB:   false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			inElems := int(tc.inShape[0] * tc.inShape[1] * tc.inShape[2] * tc.inShape[3])
			wElems := int(tc.wShape[0] * tc.wShape[1] * tc.wShape[2] * tc.wShape[3])
			inVals := make([]float32, inElems)
			for i := range inVals {
				inVals[i] = float32((i%19)-9) * 0.125
			}
			wVals := make([]float32, wElems)
			for i := range wVals {
				wVals[i] = float32((i%13)-6) * 0.0625
			}

			input, err := FromFloat32(tc.inShape, inVals)
			if err != nil {
				t.Fatal(err)
			}
			weights, err := FromFloat32(tc.wShape, wVals)
			if err != nil {
				t.Fatal(err)
			}

			var bias *Tensor
			if tc.withB {
				bVals := make([]float32, tc.wShape[0])
				for i := range bVals {
					bVals[i] = float32(i)*0.1 - 0.5
				}
				if bias, err = FromFloat32([]int64{tc.wShape[0]}, bVals); err != nil {
					t.Fatal(err)
				}
			}

			outShape, err := Conv2DShape(tc.inShape, tc.wShape, tc.cfg)
			if err != nil {
				t.Fatal(err)
			}
			got, err := New(Float32, outShape)
			if err != nil {
				t.Fatal(err)
			}
			want, err := New(Float32, outShape)
			if err != nil {
				t.Fatal(err)
			}

			if !conv2DCanUseIm2Col(weights, got, tc.cfg) {
				t.Fatalf("expected conv2DCanUseIm2Col == true for %s", tc.name)
			}

			if err = Conv2DInto(input, weights, bias, got, tc.cfg); err != nil {
				t.Fatal(err)
			}
			conv2DScalarInto(input, weights, bias, want, tc.cfg)

			gotVals, err := got.Float32Values()
			if err != nil {
				t.Fatal(err)
			}
			wantVals, err := want.Float32Values()
			if err != nil {
				t.Fatal(err)
			}
			for i := range wantVals {
				if diff := math.Abs(float64(gotVals[i] - wantVals[i])); diff > 1e-4 {
					t.Fatalf("idx %d: got %v, want %v (diff %v)", i, gotVals[i], wantVals[i], diff)
				}
			}
		})
	}

	t.Run("nonfinite_weights_bypass_im2col_when_padded", func(t *testing.T) {
		wVals := make([]float32, 16*16*3*3)
		wVals[0] = float32(math.Inf(1))
		weights, err := FromFloat32([]int64{16, 16, 3, 3}, wVals)
		if err != nil {
			t.Fatal(err)
		}
		dst, err := New(Float32, []int64{1, 16, 24, 24})
		if err != nil {
			t.Fatal(err)
		}
		cfg := Conv2DConfig{Strides: [2]int64{1, 1}, Pads: [4]int64{1, 1, 1, 1}, Dilations: [2]int64{1, 1}, Groups: 1}
		if conv2DCanUseIm2Col(weights, dst, cfg) {
			t.Fatal("expected nonfinite padded weights to bypass im2col")
		}
	})
}
