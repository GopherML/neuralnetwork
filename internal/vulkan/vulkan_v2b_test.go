//go:build cgo && vulkan && !purego && (linux || darwin)

package vulkan

import (
	"encoding/binary"
	"errors"
	"testing"

	"github.com/GopherML/neuralnetwork/internal/device"
)

func TestPadInt32Modes(t *testing.T) {
	rt, err := Open()
	if errors.Is(err, ErrBackendUnavailable) {
		t.Skipf("Vulkan backend unavailable: %v", err)
	}
	if err != nil {
		t.Fatalf("Open() failed: %v", err)
	}
	defer func() { _ = rt.Close() }()

	// Input [2, 3] = [[10, -20, 30], [40, -50, 60]]
	inVals := []int32{10, -20, 30, 40, -50, 60}
	inBytes := make([]byte, len(inVals)*4)
	for i, v := range inVals {
		binary.LittleEndian.PutUint32(inBytes[i*4:], uint32(v))
	}

	inBuf, err := rt.NewByteBuffer(uint64(len(inBytes)))
	if err != nil {
		t.Fatalf("NewByteBuffer in: %v", err)
	}
	defer inBuf.Release()
	if err := inBuf.UploadBytes(inBytes); err != nil {
		t.Fatalf("UploadBytes: %v", err)
	}

	// Pad [begin=(1,2), end=(1,1)] -> out [4, 6]
	outCount := 4 * 6
	outBuf, err := rt.NewByteBuffer(uint64(outCount * 4))
	if err != nil {
		t.Fatalf("NewByteBuffer out: %v", err)
	}
	defer outBuf.Release()

	baseSpec := device.PadSpec{
		Rank:       2,
		Count:      uint32(outCount),
		InDims:     [device.PadMaxRank]uint32{2, 3},
		OutDims:    [device.PadMaxRank]uint32{4, 6},
		InStrides:  [device.PadMaxRank]uint32{3, 1},
		OutStrides: [device.PadMaxRank]uint32{6, 1},
		PadBegin:   [device.PadMaxRank]int32{1, 2},
	}

	cases := []struct {
		name string
		mode device.PadMode
		cval int32
		want []int32
	}{
		{
			name: "constant",
			mode: device.PadModeConstant,
			cval: -999,
			want: []int32{
				-999, -999, -999, -999, -999, -999,
				-999, -999, 10, -20, 30, -999,
				-999, -999, 40, -50, 60, -999,
				-999, -999, -999, -999, -999, -999,
			},
		},
		{
			name: "edge",
			mode: device.PadModeEdge,
			want: []int32{
				10, 10, 10, -20, 30, 30,
				10, 10, 10, -20, 30, 30,
				40, 40, 40, -50, 60, 60,
				40, 40, 40, -50, 60, 60,
			},
		},
		{
			name: "reflect",
			mode: device.PadModeReflect,
			want: []int32{
				60, -50, 40, -50, 60, -50,
				30, -20, 10, -20, 30, -20,
				60, -50, 40, -50, 60, -50,
				30, -20, 10, -20, 30, -20,
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			spec := baseSpec
			spec.Mode = tc.mode

			scope, err := rt.NewScope()
			if err != nil {
				t.Fatalf("NewScope: %v", err)
			}
			if err := scope.EncodePadInt32(inBuf, outBuf, spec, tc.cval); err != nil {
				_ = scope.Release()
				t.Fatalf("EncodePadInt32: %v", err)
			}
			if err := scope.Commit(); err != nil {
				_ = scope.Release()
				t.Fatalf("Commit: %v", err)
			}
			if err := scope.Wait(); err != nil {
				_ = scope.Release()
				t.Fatalf("Wait: %v", err)
			}
			_ = scope.Release()

			raw := make([]byte, outCount*4)
			if err := outBuf.DownloadBytes(raw); err != nil {
				t.Fatalf("DownloadBytes: %v", err)
			}
			for i, w := range tc.want {
				got := int32(binary.LittleEndian.Uint32(raw[i*4:]))
				if got != w {
					t.Fatalf("PadInt32(%s)[%d] = %d, want %d", tc.name, i, got, w)
				}
			}
		})
	}
}
