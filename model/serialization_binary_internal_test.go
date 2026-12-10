package model

import (
	"bytes"
	"crypto/sha256"
	"errors"
	"io"
	"strings"
	"testing"

	"github.com/GopherML/neuralnetwork/activation"
	"github.com/GopherML/neuralnetwork/layer"
)

func TestDecodeBinaryDocumentRejectsOversizedCounts(t *testing.T) {
	t.Run("layers", func(t *testing.T) {
		var (
			document sequentialDocument
			encoded  bytes.Buffer
			err      error
		)

		if err = writeBinaryUint(&encoded, binarySerializationMaxLayers+1); err != nil {
			t.Fatalf("writeBinaryUint returned error: %v", err)
		}
		if document, err = decodeBinaryDocument(&encoded); err == nil {
			t.Fatal("decodeBinaryDocument error = nil, want layer limit error")
		}
		if len(document.Layers) != 0 {
			t.Fatal("decodeBinaryDocument allocated layers on limit error")
		}
		if !strings.Contains(err.Error(), "layer count") || !strings.Contains(err.Error(), "exceeds limit") {
			t.Fatalf("decodeBinaryDocument error = %q, want layer limit context", err)
		}
	})

	t.Run("activation widths", func(t *testing.T) {
		var (
			document sequentialDocument
			encoded  bytes.Buffer
			err      error
			index    int
		)

		if err = writeBinaryUint(&encoded, 1); err != nil {
			t.Fatalf("write layer count returned error: %v", err)
		}
		if err = writeBinaryString(&encoded, serializationLayerActivation); err != nil {
			t.Fatalf("write type returned error: %v", err)
		}
		for index = 0; index < 5; index++ {
			if err = writeBinaryUint(&encoded, 0); err != nil {
				t.Fatalf("write integer returned error: %v", err)
			}
		}
		if err = writeBinaryString(&encoded, "segmented_softmax"); err != nil {
			t.Fatalf("write activation returned error: %v", err)
		}
		if err = writeBinaryUint(&encoded, binarySerializationMaxWidths+1); err != nil {
			t.Fatalf("write width count returned error: %v", err)
		}
		if document, err = decodeBinaryDocument(&encoded); err == nil {
			t.Fatal("decodeBinaryDocument error = nil, want width limit error")
		}
		if len(document.Layers) != 0 {
			t.Fatal("decodeBinaryDocument returned partial document on error")
		}
		if !strings.Contains(err.Error(), "activation width count") || !strings.Contains(err.Error(), "exceeds limit") {
			t.Fatalf("decodeBinaryDocument error = %q, want width limit context", err)
		}
	})
}

func TestDecodeBinaryMatrixRejectsOversizedAndMalformedRecords(t *testing.T) {
	type testcase struct {
		name      string
		presence  byte
		rows      uint64
		cols      uint64
		wantError string
	}

	var tests []testcase
	tests = []testcase{
		{
			name:      "invalid presence",
			presence:  2,
			wantError: "presence marker",
		},
		{
			name:      "zero rows",
			presence:  1,
			cols:      1,
			wantError: "dimensions must be positive",
		},
		{
			name:      "value limit",
			presence:  1,
			rows:      binarySerializationMaxValues + 1,
			cols:      1,
			wantError: "values exceed limit",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var (
				buffer      [binarySerializationBuffer]byte
				encoded     bytes.Buffer
				totalValues uint64
				current     *serializedMatrix
				err         error
			)

			encoded.WriteByte(tt.presence)
			if tt.presence == 1 {
				if err = writeBinaryUint(&encoded, tt.rows); err != nil {
					t.Fatalf("write rows returned error: %v", err)
				}
				if err = writeBinaryUint(&encoded, tt.cols); err != nil {
					t.Fatalf("write cols returned error: %v", err)
				}
			}
			if current, err = decodeBinaryMatrix(&encoded, buffer[:], &totalValues); err == nil {
				t.Fatal("decodeBinaryMatrix error = nil, want error")
			}
			if current != nil {
				t.Fatal("decodeBinaryMatrix returned matrix on error")
			}
			if !strings.Contains(err.Error(), tt.wantError) {
				t.Fatalf("decodeBinaryMatrix error = %q, want substring %q", err, tt.wantError)
			}
		})
	}
}

func TestDecodeSequentialBinaryRejectsUnknownLayerWithValidChecksum(t *testing.T) {
	var (
		document sequentialDocument
		artifact bytes.Buffer
		payload  bytes.Buffer
		digest   [sha256.Size]byte
		loaded   *Sequential
		checksum ModelChecksum
		err      error
	)

	document.Format = serializationFormatSequential
	document.Version = serializationVersion
	document.Layers = []serializedLayer{{Type: "future_layer"}}
	if err = encodeBinaryDocument(&payload, document); err != nil {
		t.Fatalf("encodeBinaryDocument returned error: %v", err)
	}
	if err = writeBinaryBytes(&artifact, []byte(binarySerializationMagic)); err != nil {
		t.Fatalf("write magic returned error: %v", err)
	}
	if err = writeBinaryUint16(&artifact, binarySerializationVersion); err != nil {
		t.Fatalf("write version returned error: %v", err)
	}
	if err = writeBinaryBytes(&artifact, payload.Bytes()); err != nil {
		t.Fatalf("write payload returned error: %v", err)
	}
	digest = sha256.Sum256(payload.Bytes())
	if err = writeBinaryBytes(&artifact, digest[:]); err != nil {
		t.Fatalf("write checksum returned error: %v", err)
	}

	loaded, checksum, err = decodeSequentialBinary(&artifact)
	if err == nil {
		t.Fatal("decodeSequentialBinary error = nil, want unknown layer error")
	}
	if loaded != nil || checksum != (ModelChecksum{}) {
		t.Fatal("decodeSequentialBinary returned output on error")
	}
	if !strings.Contains(err.Error(), "unknown layer type") {
		t.Fatalf("decodeSequentialBinary error = %q, want unknown layer type", err)
	}
}

func TestEncodeSequentialBinaryPropagatesWriterAndValidationErrors(t *testing.T) {
	var (
		network     *Sequential
		dense       *layer.Dense
		segmented   *activation.SegmentedSoftmax
		actLayer    *layer.Activation
		adaptPool   *layer.AdaptiveAveragePool2D
		spatial     layer.SpatialShape
		adaptCfg    layer.AdaptiveAveragePool2DConfig
		fullBytes   bytes.Buffer
		limit       int
		failAt      int
		shortWriter *limitedFailWriter
		writeErr    = errors.New("disk full")
		err         error
	)

	if dense, err = layer.NewDense(2, 2, layer.ZeroWeights); err != nil {
		t.Fatalf("NewDense returned error: %v", err)
	}
	if segmented, err = activation.NewSegmentedSoftmax(1, 1); err != nil {
		t.Fatalf("NewSegmentedSoftmax returned error: %v", err)
	}
	if actLayer, err = layer.NewActivation(segmented); err != nil {
		t.Fatalf("NewActivation returned error: %v", err)
	}
	if spatial, err = layer.NewSpatialShape(1, 2, 2); err != nil {
		t.Fatalf("NewSpatialShape returned error: %v", err)
	}
	if adaptCfg, err = layer.NewAdaptiveAveragePool2DConfig(spatial, 1, 1); err != nil {
		t.Fatalf("NewAdaptiveAveragePool2DConfig returned error: %v", err)
	}
	if adaptPool, err = layer.NewAdaptiveAveragePool2D(adaptCfg); err != nil {
		t.Fatalf("NewAdaptiveAveragePool2D returned error: %v", err)
	}
	if network, err = NewSequential(dense, actLayer, adaptPool); err != nil {
		t.Fatalf("NewSequential returned error: %v", err)
	}
	if _, err = encodeSequentialBinary(&fullBytes, network); err != nil {
		t.Fatalf("encodeSequentialBinary baseline returned error: %v", err)
	}

	if _, err = encodeSequentialBinary(&fullBytes, nil); err == nil {
		t.Fatal("encodeSequentialBinary(nil) error = nil, want error")
	}

	limit = fullBytes.Len()
	for failAt = 0; failAt < limit; failAt++ {
		shortWriter = &limitedFailWriter{remaining: failAt, err: writeErr}
		if _, err = encodeSequentialBinary(shortWriter, network); err == nil {
			t.Fatalf("encodeSequentialBinary failAt=%d error = nil, want write error", failAt)
		}
	}

	shortWriter = &limitedFailWriter{remaining: 0, shortWrite: true}
	if _, err = encodeSequentialBinary(shortWriter, network); !errors.Is(err, io.ErrShortWrite) {
		t.Fatalf("encodeSequentialBinary shortWrite error = %v, want io.ErrShortWrite", err)
	}

	// Truncate valid binary at every byte offset to exercise all read EOF paths.
	for cut := 0; cut < limit; cut++ {
		if _, _, err = decodeSequentialBinary(bytes.NewReader(fullBytes.Bytes()[:cut])); err == nil {
			t.Fatalf("decodeSequentialBinary cut=%d error = nil, want error", cut)
		}
	}
}

func TestValidateAndEncodeBinaryDocumentErrors(t *testing.T) {
	t.Run("validateBinaryDocument limits", func(t *testing.T) {
		oversizedLayers := make([]serializedLayer, binarySerializationMaxLayers+1)
		oversizedWidths := make([]int, binarySerializationMaxWidths+1)
		halfPlusOne := int(binarySerializationMaxValues/2) + 1
		docTwoMatrices := sequentialDocument{
			Layers: []serializedLayer{
				{
					Type:    serializationLayerDense,
					Weights: &serializedMatrix{Rows: halfPlusOne, Cols: 1, Values: make([]float32, halfPlusOne)},
					Biases:  &serializedMatrix{Rows: halfPlusOne, Cols: 1, Values: make([]float32, halfPlusOne)},
				},
			},
		}

		tests := []struct {
			name     string
			doc      sequentialDocument
			wantText string
		}{
			{
				name:     "too many layers",
				doc:      sequentialDocument{Layers: oversizedLayers},
				wantText: "exceeds limit",
			},
			{
				name:     "oversized type string",
				doc:      sequentialDocument{Layers: []serializedLayer{{Type: strings.Repeat("a", binarySerializationMaxString+1)}}},
				wantText: "string exceeds limit",
			},
			{
				name:     "oversized activation string",
				doc:      sequentialDocument{Layers: []serializedLayer{{Type: "activation", Activation: strings.Repeat("b", binarySerializationMaxString+1)}}},
				wantText: "string exceeds limit",
			},
			{
				name:     "oversized activation widths",
				doc:      sequentialDocument{Layers: []serializedLayer{{Type: "activation", ActivationWidths: oversizedWidths}}},
				wantText: "activation width count",
			},
			{
				name:     "invalid matrix",
				doc:      sequentialDocument{Layers: []serializedLayer{{Type: "dense", Weights: &serializedMatrix{Rows: 0, Cols: 1}}}},
				wantText: "dimensions must be positive",
			},
			{
				name:     "total values exceed limit",
				doc:      docTwoMatrices,
				wantText: "matrix values exceed limit",
			},
		}

		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				err := validateBinaryDocument(tt.doc)
				if err == nil || !strings.Contains(err.Error(), tt.wantText) {
					t.Fatalf("validateBinaryDocument error = %v, want substring %q", err, tt.wantText)
				}
			})
		}
	})

	t.Run("encodeBinaryLayer and encodeBinaryMatrix errors", func(t *testing.T) {
		var (
			buf    [binarySerializationBuffer]byte
			out    bytes.Buffer
			long   = strings.Repeat("x", binarySerializationMaxString+1)
			layers = []struct {
				name  string
				layer serializedLayer
			}{
				{name: "long type", layer: serializedLayer{Type: long}},
				{name: "negative input size", layer: serializedLayer{Type: "dense", InputSize: -1}},
				{name: "long activation", layer: serializedLayer{Type: "activation", Activation: long}},
				{name: "negative width", layer: serializedLayer{Type: "activation", ActivationWidths: []int{-1}}},
				{name: "invalid matrix", layer: serializedLayer{Type: "dense", Weights: &serializedMatrix{Rows: 0, Cols: 1}}},
				{name: "negative stride", layer: serializedLayer{Type: "conv2d", StrideHeight: -1}},
			}
		)

		for _, tt := range layers {
			t.Run(tt.name, func(t *testing.T) {
				out.Reset()
				if err := encodeBinaryLayer(&out, tt.layer, buf[:]); err == nil {
					t.Fatal("encodeBinaryLayer error = nil, want error")
				}
			})
		}

		if err := writeBinaryString(&out, long); err == nil {
			t.Fatal("writeBinaryString error = nil for oversized string")
		}
		if err := encodeBinaryMatrix(&out, &serializedMatrix{Rows: 1, Cols: 2, Values: []float32{1}}, buf[:]); err == nil {
			t.Fatal("encodeBinaryMatrix error = nil for invalid matrix")
		}
		if _, err := encodeSequentialBinary(&out, mustBadBinarySequential(t)); err == nil {
			t.Fatal("encodeSequentialBinary error = nil for oversized document")
		}
	})
}

func TestDecodeBinaryPrimitivesRejectMalformedInputs(t *testing.T) {
	t.Run("readBinaryString exceeds limit", func(t *testing.T) {
		var buf bytes.Buffer
		if err := writeBinaryUint(&buf, binarySerializationMaxString+1); err != nil {
			t.Fatalf("writeBinaryUint returned error: %v", err)
		}
		if _, err := readBinaryString(&buf); err == nil || !strings.Contains(err.Error(), "exceeds limit") {
			t.Fatalf("readBinaryString error = %v, want limit error", err)
		}
	})

	t.Run("readBinaryInt exceeds platform limit", func(t *testing.T) {
		var buf bytes.Buffer
		if err := writeBinaryUint(&buf, uint64(maxIntValue())+1); err != nil {
			t.Fatalf("writeBinaryUint returned error: %v", err)
		}
		if _, err := readBinaryInt(&buf); err == nil || !strings.Contains(err.Error(), "platform limit") {
			t.Fatalf("readBinaryInt error = %v, want platform limit error", err)
		}
	})

	t.Run("readBinaryUint malformed varints", func(t *testing.T) {
		overflowLast := []byte{0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x02}
		overflowTen := []byte{0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x01}
		nonCanonical := []byte{0x80, 0x00}

		for _, tc := range []struct {
			name string
			data []byte
			want string
		}{
			{name: "10th byte > 1", data: overflowLast, want: "overflows uint64"},
			{name: "more than 10 bytes", data: overflowTen, want: "overflows uint64"},
			{name: "non-canonical", data: nonCanonical, want: "not canonical"},
		} {
			t.Run(tc.name, func(t *testing.T) {
				if _, err := readBinaryUint(bytes.NewReader(tc.data)); err == nil || !strings.Contains(err.Error(), tc.want) {
					t.Fatalf("readBinaryUint error = %v, want %q", err, tc.want)
				}
			})
		}
	})

	t.Run("decodeBinaryMatrix uint64 overflow", func(t *testing.T) {
		var (
			buf         [binarySerializationBuffer]byte
			encoded     bytes.Buffer
			totalValues uint64
		)
		encoded.WriteByte(1)
		_ = writeBinaryUint(&encoded, uint64(maxIntValue()))
		_ = writeBinaryUint(&encoded, 3)
		if _, err := decodeBinaryMatrix(&encoded, buf[:], &totalValues); err == nil || !strings.Contains(err.Error(), "too large") {
			t.Fatalf("decodeBinaryMatrix error = %v, want too large", err)
		}
	})

	t.Run("ensureBinaryEOF reader error", func(t *testing.T) {
		readErr := errors.New("io boom")
		if err := ensureBinaryEOF(errReader{err: readErr}); !errors.Is(err, readErr) {
			t.Fatalf("ensureBinaryEOF error = %v, want %v", err, readErr)
		}
	})

	t.Run("decodeBinaryDocument layer validation error", func(t *testing.T) {
		var encoded bytes.Buffer
		_ = writeBinaryUint(&encoded, 1)
		_ = writeBinaryString(&encoded, "dense")
		for i := 0; i < 5; i++ {
			_ = writeBinaryUint(&encoded, 0)
		}
		_ = writeBinaryString(&encoded, "")
		_ = writeBinaryUint(&encoded, 0)
		_ = writeBinaryFloat32(&encoded, 0)
		_ = writeBinaryFloat32(&encoded, 0)
		_ = writeBinaryFloat32(&encoded, 0)
		for i := 0; i < 8; i++ {
			encoded.WriteByte(0)
		}
		// Omit trailing ints -> truncated inside decodeBinaryLayer
		if _, err := decodeBinaryDocument(&encoded); err == nil || !strings.Contains(err.Error(), "read layer 0") {
			t.Fatalf("decodeBinaryDocument error = %v, want read layer 0", err)
		}
	})
}

func mustBadBinarySequential(t *testing.T) *Sequential {
	t.Helper()
	widths := make([]int, binarySerializationMaxWidths+1)
	for i := range widths {
		widths[i] = 1
	}
	longAct, err := activation.NewSegmentedSoftmax(widths...)
	if err != nil {
		t.Fatalf("NewSegmentedSoftmax returned error: %v", err)
	}
	actLayer, err := layer.NewActivation(longAct)
	if err != nil {
		t.Fatalf("NewActivation returned error: %v", err)
	}
	seq, err := NewSequential(actLayer)
	if err != nil {
		t.Fatalf("NewSequential returned error: %v", err)
	}
	return seq
}

type limitedFailWriter struct {
	remaining  int
	shortWrite bool
	err        error
}

func (w *limitedFailWriter) Write(p []byte) (int, error) {
	if w.shortWrite {
		if len(p) == 0 {
			return 0, nil
		}
		return len(p) - 1, nil
	}
	if w.remaining <= 0 {
		return 0, w.err
	}
	if len(p) <= w.remaining {
		w.remaining -= len(p)
		return len(p), nil
	}
	n := w.remaining
	w.remaining = 0
	return n, w.err
}

type errReader struct {
	err error
}

func (r errReader) Read([]byte) (int, error) {
	return 0, r.err
}
