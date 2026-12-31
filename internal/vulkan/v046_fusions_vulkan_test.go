//go:build cgo && vulkan && !purego && (linux || darwin)

package vulkan

import (
	"errors"
	"testing"

	"github.com/GopherML/neuralnetwork/internal/device"
)

func TestVulkanRuntimeV046KernelsDirect(t *testing.T) {
	rt, err := Open()
	if errors.Is(err, ErrBackendUnavailable) {
		t.Skipf("Vulkan backend unavailable: %v", err)
	}
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer func() { _ = rt.Close() }()

	newBuf := func(bytes uint64) *Buffer {
		t.Helper()
		b, bErr := rt.NewByteBuffer(bytes)
		if bErr != nil {
			t.Fatalf("NewByteBuffer(%d): %v", bytes, bErr)
		}
		return b
	}

	sc, err := rt.NewScope()
	if err != nil {
		t.Fatalf("NewScope: %v", err)
	}
	defer func() { _ = sc.Release() }()

	// Nil / invalid guards
	if err = sc.EncodeBatchedMatMulBiasAct(nil, nil, nil, nil, device.BatchedMatMulSpec{}); !errors.Is(err, ErrInvalid) {
		t.Fatalf("BMMBA nil: got %v, want ErrInvalid", err)
	}
	if err = sc.EncodeChannelScaleResidualAdd(nil, nil, nil, nil, 2, 4, false, DTypeFloat32); !errors.Is(err, ErrInvalid) {
		t.Fatalf("CSRA nil: got %v, want ErrInvalid", err)
	}
	if err = sc.EncodeChannelScaleAddLayerNorm(nil, nil, nil, nil, nil, nil, nil, 2, 4, 1e-5, false, DTypeFloat32, DTypeFloat32, DTypeFloat32); !errors.Is(err, ErrInvalid) {
		t.Fatalf("CSALN nil: got %v, want ErrInvalid", err)
	}
	if err = sc.EncodeSplitQKVTranspose4D(nil, nil, nil, nil, nil, 1, 2, 2, 4, false, DTypeFloat32); !errors.Is(err, ErrInvalid) {
		t.Fatalf("SQKV nil: got %v, want ErrInvalid", err)
	}
	if err = sc.EncodeGridSample2DWeightedReduce(nil, nil, nil, nil, device.GridSample2DWeightedReduceSpec{}); !errors.Is(err, ErrInvalid) {
		t.Fatalf("GSWR nil: got %v, want ErrInvalid", err)
	}
	if err = sc.EncodeInverseSigmoidAddSigmoid(nil, nil, nil, 4, 1e-4, false); !errors.Is(err, ErrInvalid) {
		t.Fatalf("ISAS nil: got %v, want ErrInvalid", err)
	}

	bF32 := newBuf(65536)
	defer bF32.Release()
	bF16 := newBuf(65536)
	defer bF16.Release()
	bOut1 := newBuf(65536)
	defer bOut1.Release()
	bOut2 := newBuf(65536)
	defer bOut2.Release()
	bOut3 := newBuf(65536)
	defer bOut3.Release()
	bScale := newBuf(4096)
	defer bScale.Release()
	bWeight := newBuf(4096)
	defer bWeight.Release()
	bBias := newBuf(4096)
	defer bBias.Release()

	// Zero-dim no-ops
	if err = sc.EncodeBatchedMatMulBiasAct(bF32, bF32, bBias, bOut1, device.BatchedMatMulSpec{M: 0, N: 4, K: 4, TotalBatches: 1}); err != nil {
		t.Fatalf("BMMBA zero: %v", err)
	}
	if err = sc.EncodeChannelScaleResidualAdd(bF32, bF32, bScale, bOut1, 0, 4, false, DTypeFloat32); err != nil {
		t.Fatalf("CSRA zero: %v", err)
	}
	if err = sc.EncodeChannelScaleAddLayerNorm(bOut1, bOut2, bF32, bF32, bScale, bWeight, bBias, 0, 4, 1e-5, false, DTypeFloat32, DTypeFloat32, DTypeFloat32); err != nil {
		t.Fatalf("CSALN zero: %v", err)
	}
	if err = sc.EncodeSplitQKVTranspose4D(bF32, bBias, bOut1, bOut2, bOut3, 0, 2, 2, 4, false, DTypeFloat32); err != nil {
		t.Fatalf("SQKV zero: %v", err)
	}
	if err = sc.EncodeGridSample2DWeightedReduce(bF32, bF32, bScale, bOut1, device.GridSample2DWeightedReduceSpec{Batch: 0, Channels: 2, InH: 4, InW: 4, Queries: 2, Points: 2}); err != nil {
		t.Fatalf("GSWR zero: %v", err)
	}
	if err = sc.EncodeInverseSigmoidAddSigmoid(bF32, bF32, bOut1, 0, 1e-4, false); err != nil {
		t.Fatalf("ISAS zero: %v", err)
	}

	// BatchedMatMulBiasAct across F32, W16A32, F16, with & without bias, NN & NT
	for _, tc := range []struct {
		float16    bool
		rightDType uint32
		outFloat32 bool
		transB     bool
		bias       *Buffer
		act        uint32
	}{
		{false, DTypeFloat32, false, false, bBias, 1},
		{false, DTypeFloat32, false, true, nil, 4},
		{false, DTypeFloat16, false, false, bBias, 2},
		{false, DTypeFloat16, false, true, nil, 3},
		{true, DTypeFloat16, false, false, bBias, 4},
		{true, DTypeFloat16, false, true, nil, 1},
		{true, DTypeFloat16, true, false, bBias, 2},
	} {
		if (tc.float16 || tc.rightDType == DTypeFloat16) && !rt.DeviceInfo().Has16BitStorage {
			continue
		}
		spec := device.BatchedMatMulSpec{
			M: 16, N: 16, K: 16, TotalBatches: 2, BatchRank: 1,
			OutBatchStrides:   [4]uint32{1},
			LeftBatchStrides:  [4]uint32{1},
			RightBatchStrides: [4]uint32{1},
			RightTransposed:   tc.transB,
			RightDType:        tc.rightDType,
			Float16:           tc.float16,
			OutFloat32:        tc.outFloat32,
			HasBias:           tc.bias != nil,
			Activation:        tc.act,
		}
		err = sc.EncodeBatchedMatMulBiasAct(bF32, bF16, tc.bias, bOut1, spec)
		if tc.float16 && tc.outFloat32 && !rt.DeviceInfo().HasCooperativeMatrix {
			if !errors.Is(err, ErrUnsupported) {
				t.Fatalf("BMMBA F16->F32 without CoopMat: got %v, want ErrUnsupported", err)
			}
			continue
		}
		if err != nil {
			t.Fatalf("BMMBA %+v: %v", tc, err)
		}
	}

	// ChannelScaleResidualAdd & ChannelScaleAddLayerNorm across vec4/scalar, F32/F16, mixed params, nil resOut/bias
	for _, width := range []uint32{16, 17} {
		if err = sc.EncodeChannelScaleResidualAdd(bF32, bF32, bScale, bOut1, 2, width, false, DTypeFloat32); err != nil {
			t.Fatalf("CSRA F32 w=%d: %v", width, err)
		}
		if err = sc.EncodeChannelScaleAddLayerNorm(bOut1, bOut2, bF32, bF32, bScale, bWeight, bBias, 2, width, 1e-5, false, DTypeFloat32, DTypeFloat32, DTypeFloat32); err != nil {
			t.Fatalf("CSALN F32 w=%d: %v", width, err)
		}
		if err = sc.EncodeChannelScaleAddLayerNorm(nil, bOut2, bF32, bF32, bScale, bWeight, nil, 2, width, 1e-5, false, DTypeFloat32, DTypeFloat32, DTypeFloat32); err != nil {
			t.Fatalf("CSALN F32 nil w=%d: %v", width, err)
		}
		if rt.DeviceInfo().Has16BitStorage {
			if err = sc.EncodeChannelScaleResidualAdd(bF16, bF16, bScale, bOut1, 2, width, true, DTypeFloat32); err != nil {
				t.Fatalf("CSRA F16/F32 w=%d: %v", width, err)
			}
			if err = sc.EncodeChannelScaleResidualAdd(bF16, bF16, bScale, bOut1, 2, width, true, DTypeFloat16); err != nil {
				t.Fatalf("CSRA F16/F16 w=%d: %v", width, err)
			}
			if err = sc.EncodeChannelScaleAddLayerNorm(bOut1, bOut2, bF16, bF16, bScale, bWeight, bBias, 2, width, 1e-5, true, DTypeFloat32, DTypeFloat32, DTypeFloat32); err != nil {
				t.Fatalf("CSALN F16/F32 w=%d: %v", width, err)
			}
			if err = sc.EncodeChannelScaleAddLayerNorm(nil, bOut2, bF16, bF16, bScale, bWeight, nil, 2, width, 1e-5, true, DTypeFloat16, DTypeFloat16, DTypeFloat16); err != nil {
				t.Fatalf("CSALN F16/F16 nil w=%d: %v", width, err)
			}
			if err = sc.EncodeChannelScaleAddLayerNorm(bOut1, bOut2, bF32, bF32, bScale, bWeight, bBias, 2, width, 1e-5, false, DTypeFloat16, DTypeFloat16, DTypeFloat16); err != nil {
				t.Fatalf("CSALN F32/F16 mixed w=%d: %v", width, err)
			}
		}
	}

	// SplitQKVTranspose4D across vec4 (D=16) and scalar (D=6), F32 & F16, with & without bias
	for _, headDim := range []uint32{16, 6} {
		if err = sc.EncodeSplitQKVTranspose4D(bF32, bBias, bOut1, bOut2, bOut3, 2, 4, 2, headDim, false, DTypeFloat32); err != nil {
			t.Fatalf("SQKV F32 d=%d: %v", headDim, err)
		}
		if err = sc.EncodeSplitQKVTranspose4D(bF32, nil, bOut1, bOut2, bOut3, 2, 4, 2, headDim, false, DTypeFloat32); err != nil {
			t.Fatalf("SQKV F32 nobias d=%d: %v", headDim, err)
		}
		if rt.DeviceInfo().Has16BitStorage {
			if err = sc.EncodeSplitQKVTranspose4D(bF16, bBias, bOut1, bOut2, bOut3, 2, 4, 2, headDim, true, DTypeFloat16); err != nil {
				t.Fatalf("SQKV F16/F16 d=%d: %v", headDim, err)
			}
			if err = sc.EncodeSplitQKVTranspose4D(bF16, bBias, bOut1, bOut2, bOut3, 2, 4, 2, headDim, true, DTypeFloat32); err != nil {
				t.Fatalf("SQKV F16/F32 d=%d: %v", headDim, err)
			}
			if err = sc.EncodeSplitQKVTranspose4D(bF16, nil, bOut1, bOut2, bOut3, 2, 4, 2, headDim, true, DTypeFloat16); err != nil {
				t.Fatalf("SQKV F16 nobias d=%d: %v", headDim, err)
			}
		}
	}

	// GridSample2DWeightedReduce & InverseSigmoidAddSigmoid (F32 & F16)
	gsSpec := device.GridSample2DWeightedReduceSpec{
		Batch: 2, Channels: 4, InH: 4, InW: 4, Queries: 4, Points: 2,
		GridScale: 2, GridBias: -1, TransposeOut: true,
	}
	if err = sc.EncodeGridSample2DWeightedReduce(bF32, bF32, bScale, bOut1, gsSpec); err != nil {
		t.Fatalf("GSWR F32: %v", err)
	}
	if err = sc.EncodeInverseSigmoidAddSigmoid(bF32, bF32, bOut1, 32, 1e-4, false); err != nil {
		t.Fatalf("ISAS F32: %v", err)
	}
	if rt.DeviceInfo().Has16BitStorage {
		gsF16 := gsSpec
		gsF16.Float16 = true
		gsF16.TransposeOut = false
		if err = sc.EncodeGridSample2DWeightedReduce(bF16, bF16, bScale, bOut1, gsF16); err != nil {
			t.Fatalf("GSWR F16: %v", err)
		}
		if err = sc.EncodeInverseSigmoidAddSigmoid(bF16, bF16, bOut1, 32, 1e-4, true); err != nil {
			t.Fatalf("ISAS F16: %v", err)
		}
	}

	if err = sc.Commit(); err != nil {
		t.Fatalf("Commit: %v", err)
	}
	if err = sc.Wait(); err != nil {
		t.Fatalf("Wait: %v", err)
	}
}
