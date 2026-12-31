package gpu

import (
	"encoding/binary"
	"math"
	"slices"
	"sync/atomic"

	"github.com/GopherML/neuralnetwork/internal/device"
)

type fakeBackend struct {
	bufferErr           error
	scopeErr            error
	liveBuffers         atomic.Int32
	liveScopes          atomic.Int32
	submissions         atomic.Int32
	waits               atomic.Int32
	uploads             atomic.Int32
	downloads           atomic.Int32
	matmuls             atomic.Int32
	elementwise         atomic.Int32
	swigluSplits        atomic.Int32
	qkvRoPEAppends      atomic.Int32
	casts               atomic.Int32
	clips               atomic.Int32
	leakyReLUs          atomic.Int32
	quantizeDequantizes atomic.Int32
	dynamicQuantizes    atomic.Int32
	scales              atomic.Int32
	addRowVectors       atomic.Int32
	resizeNearest2Ds    atomic.Int32
	resizeBilinear2Ds   atomic.Int32
	resizeBicubic2Ds    atomic.Int32
	broadcasts          atomic.Int32
	reduceSums          atomic.Int32
	reduceMinMaxes      atomic.Int32
	gridSample2Ds       atomic.Int32
	topKs               atomic.Int32
	gatherElements      atomic.Int32
	tiles               atomic.Int32
	sliceAxes           atomic.Int32
	wheres              atomic.Int32
	softmaxes           atomic.Int32
	layerNorms          atomic.Int32
	addRMSNorms         atomic.Int32
	addLayerNorms       atomic.Int32
	matMulBiasActs      atomic.Int32
	argMaxes            atomic.Int32
	batchNorms          atomic.Int32
	pool2Ds             atomic.Int32
	conv2Ds             atomic.Int32
	convTranspose2Ds    atomic.Int32
	transposes          atomic.Int32
	concats             atomic.Int32
	copies              atomic.Int32
	matMulLeftTranspose atomic.Int32
	batchedMatMuls      atomic.Int32
}

func (b *fakeBackend) newBuffer(count, bytes uint64, dtype DType) (buffer allocation, err error) {
	if b.bufferErr != nil {
		return nil, b.bufferErr
	}

	var value fakeAllocation
	value.backend = b
	// Large logical allocations let tests validate shader limits without reserving memory.
	if count < 1024 {
		switch {
		case dtype == Float32:
			value.values = make([]float32, count)
		case dtype.is16Bit():
			value.bits16 = make([]uint16, count)
		default:
			value.raw = make([]byte, bytes)
		}
	}
	b.liveBuffers.Add(1)
	return &value, nil
}

func (b *fakeBackend) info() DeviceInfo {
	return DeviceInfo{
		Backend:           "fake",
		DeviceName:        "fake-gpu",
		DriverInfo:        "fake-driver",
		SharedMemoryBytes: 32768,
		UMA:               true,
	}
}

func (b *fakeBackend) newScope() (scope commandBuffer, err error) {
	if b.scopeErr != nil {
		return nil, b.scopeErr
	}

	var value fakeCommandBuffer
	value.backend = b
	b.liveScopes.Add(1)
	return &value, nil
}

type fakeAllocation struct {
	backend       *fakeBackend
	values        []float32
	bits16        []uint16
	raw           []byte
	uploadStarted chan struct{}
	uploadGate    <-chan struct{}
}

func (a *fakeAllocation) Upload(values []float32) (err error) {
	a.backend.uploads.Add(1)
	if a.uploadStarted != nil {
		close(a.uploadStarted)
		<-a.uploadGate
	}
	copy(a.values, values)
	return nil
}

func (a *fakeAllocation) Download(destination []float32) (err error) {
	a.backend.downloads.Add(1)
	copy(destination, a.values)
	return nil
}

func (a *fakeAllocation) UploadUint16(values []uint16) (err error) {
	a.backend.uploads.Add(1)
	if a.uploadStarted != nil {
		close(a.uploadStarted)
		<-a.uploadGate
	}
	copy(a.bits16, values)
	return nil
}

func (a *fakeAllocation) DownloadUint16(destination []uint16) (err error) {
	a.backend.downloads.Add(1)
	copy(destination, a.bits16)
	return nil
}

func (a *fakeAllocation) UploadBytes(values []byte) (err error) {
	a.backend.uploads.Add(1)
	if a.uploadStarted != nil {
		close(a.uploadStarted)
		<-a.uploadGate
	}
	if a.raw == nil {
		a.raw = make([]byte, len(values))
	}
	copy(a.raw, values)
	return nil
}

func (a *fakeAllocation) DownloadBytes(destination []byte) (err error) {
	a.backend.downloads.Add(1)
	copy(destination, a.raw)
	return nil
}

func (a *fakeAllocation) Release() {
	a.backend.liveBuffers.Add(-1)
	a.values = nil
	a.bits16 = nil
	a.raw = nil
}

type fakeCommandBuffer struct {
	backend     *fakeBackend
	commands    []func()
	encodeErr   error
	commitErr   error
	waitErr     error
	waitStarted chan struct{}
	waitGate    <-chan struct{}
}

func (c *fakeCommandBuffer) encodeFill(destination allocation, value float32, _ DType) (err error) {
	var target = destination.(*fakeAllocation)
	c.commands = append(c.commands, func() {
		for i := range target.values {
			target.values[i] = value
		}
	})
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeCopy(source, destination allocation) (err error) {
	c.backend.copies.Add(1)
	var (
		input  = source.(*fakeAllocation)
		output = destination.(*fakeAllocation)
	)
	c.commands = append(c.commands, func() {
		copy(output.values, input.values)
		copy(output.bits16, input.bits16)
		copy(output.raw, input.raw)
	})
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeGatherRows(source, destination allocation, columns uint64, rows []int64, sourceDType, destinationDType DType) (err error) {
	var (
		input   = source.(*fakeAllocation)
		output  = destination.(*fakeAllocation)
		width   = int(columns)
		indices = slices.Clone(rows)
	)
	c.commands = append(c.commands, func() {
		for i, row := range indices {
			var start = int(row) * width
			switch {
			case sourceDType == Float32 && destinationDType == Float32:
				copy(output.values[i*width:(i+1)*width], input.values[start:start+width])
			case sourceDType == destinationDType && sourceDType.IsQuantized():
				var rowBytes = int((columns / sourceDType.BlockSize()) * sourceDType.BlockBytes())
				copy(output.raw[i*rowBytes:(i+1)*rowBytes], input.raw[int(row)*rowBytes:(int(row)+1)*rowBytes])
			case sourceDType == destinationDType:
				copy(output.bits16[i*width:(i+1)*width], input.bits16[start:start+width])
			case sourceDType == Float16 && destinationDType == Float32:
				for col := range width {
					output.values[i*width+col] = Float16ToFloat32(input.bits16[start+col])
				}
			case sourceDType == BFloat16 && destinationDType == Float32:
				for col := range width {
					output.values[i*width+col] = BFloat16ToFloat32(input.bits16[start+col])
				}
			case sourceDType == Q8_0 && destinationDType == Float32:
				var rowBytes = int((columns / QuantBlockSize) * QuantBlockBytesQ8_0)
				dequantizeQ8_0Into(input.raw[int(row)*rowBytes:(int(row)+1)*rowBytes], output.values[i*width:(i+1)*width])
			case sourceDType == Q4_0 && destinationDType == Float32:
				var rowBytes = int((columns / QuantBlockSize) * QuantBlockBytesQ4_0)
				dequantizeQ4_0Into(input.raw[int(row)*rowBytes:(int(row)+1)*rowBytes], output.values[i*width:(i+1)*width])
			case sourceDType == Q4_1 && destinationDType == Float32:
				var rowBytes = int((columns / QuantBlockSize) * QuantBlockBytesQ4_1)
				dequantizeQ4_1Into(input.raw[int(row)*rowBytes:(int(row)+1)*rowBytes], output.values[i*width:(i+1)*width])
			case sourceDType == Q4_K && destinationDType == Float32:
				var rowBytes = int((columns / QuantBlockSizeK) * QuantBlockBytesQ4_K)
				dequantizeQ4_KInto(input.raw[int(row)*rowBytes:(int(row)+1)*rowBytes], output.values[i*width:(i+1)*width])
			case sourceDType == Q6_K && destinationDType == Float32:
				var rowBytes = int((columns / QuantBlockSizeK) * QuantBlockBytesQ6_K)
				dequantizeQ6_KInto(input.raw[int(row)*rowBytes:(int(row)+1)*rowBytes], output.values[i*width:(i+1)*width])
			}
		}
	})
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeMatMul(left, right, destination allocation, m, n, k uint32, rightTransposed bool, actDType, rightDType, dstDType DType) (err error) {
	c.backend.matmuls.Add(1)
	if rightTransposed && actDType == Float32 && dstDType == Float32 && (rightDType == Q4_K || rightDType == Q6_K) {
		var (
			leftBuf  = left.(*fakeAllocation)
			rightBuf = right.(*fakeAllocation)
			dstBuf   = destination.(*fakeAllocation)
		)
		c.commands = append(c.commands, func() {
			if len(leftBuf.values) == 0 || len(rightBuf.raw) == 0 || len(dstBuf.values) == 0 {
				return
			}
			if rightDType == Q4_K {
				matMulRightTransposeQ4_KCPU(leftBuf.values, rightBuf.raw, dstBuf.values, int(m), int(n), int(k))
			} else {
				matMulRightTransposeQ6_KCPU(leftBuf.values, rightBuf.raw, dstBuf.values, int(m), int(n), int(k))
			}
		})
	}
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeElementwise(left, _ allocation, destination allocation, operation device.ElementwiseOperation, dtype DType) (err error) {
	c.backend.elementwise.Add(1)
	if operation == device.ElementwiseSin || operation == device.ElementwiseCos {
		var (
			src = left.(*fakeAllocation)
			dst = destination.(*fakeAllocation)
		)
		c.commands = append(c.commands, func() {
			apply := func(v float32) float32 {
				if operation == device.ElementwiseSin {
					return float32(math.Sin(float64(v)))
				}
				return float32(math.Cos(float64(v)))
			}
			if dtype == Float16 {
				if len(src.bits16) == 0 || len(dst.bits16) == 0 {
					return
				}
				for i, bits := range src.bits16 {
					dst.bits16[i] = Float32ToFloat16(apply(Float16ToFloat32(bits)))
				}
				return
			}
			if len(src.values) == 0 || len(dst.values) == 0 {
				return
			}
			for i, v := range src.values {
				dst.values[i] = apply(v)
			}
		})
	}
	return c.encodeErr
}

func fakeSiLU(x float32) (out float32) {
	if math.IsNaN(float64(x)) {
		return x
	}
	var e = float32(math.Exp(-math.Abs(float64(x))))
	if x < 0 {
		return x * (e / (1 + e))
	}
	return x * (1 / (1 + e))
}

func (c *fakeCommandBuffer) encodeSwiGLUSplit(packedGateUp, destination allocation, rows, hiddenDim uint32, dtype DType) (err error) {
	c.backend.swigluSplits.Add(1)
	var (
		src = packedGateUp.(*fakeAllocation)
		dst = destination.(*fakeAllocation)
	)
	c.commands = append(c.commands, func() {
		var (
			rCount = int(rows)
			hDim   = int(hiddenDim)
		)
		if dtype == Float16 {
			if len(src.bits16) == 0 || len(dst.bits16) == 0 {
				return
			}
			for r := range rCount {
				var (
					gateBase = r * 2 * hDim
					upBase   = gateBase + hDim
					dstBase  = r * hDim
				)
				for col := range hDim {
					var (
						g = Float16ToFloat32(src.bits16[gateBase+col])
						u = Float16ToFloat32(src.bits16[upBase+col])
					)
					dst.bits16[dstBase+col] = Float32ToFloat16(fakeSiLU(g) * u)
				}
			}
			return
		}
		if len(src.values) == 0 || len(dst.values) == 0 {
			return
		}
		for r := range rCount {
			var (
				gateBase = r * 2 * hDim
				upBase   = gateBase + hDim
				dstBase  = r * hDim
			)
			for col := range hDim {
				dst.values[dstBase+col] = fakeSiLU(src.values[gateBase+col]) * src.values[upBase+col]
			}
		}
	})
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeCast(_, _ allocation, _ uint32, _, _ DType) (err error) {
	c.backend.casts.Add(1)
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeClip(_, _ allocation, _, _ float32, _ DType) (err error) {
	c.backend.clips.Add(1)
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeLeakyReLU(_, _ allocation, _ float32, _ DType) (err error) {
	c.backend.leakyReLUs.Add(1)
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeQuantizeDequantize(_, _ allocation, _, _, _, _ float32, _ DType) (err error) {
	c.backend.quantizeDequantizes.Add(1)
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeDynamicQuantize(_, _, _ allocation, _ DType) (err error) {
	c.backend.dynamicQuantizes.Add(1)
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeScale(_, _ allocation, _ float32, _ DType) (err error) {
	c.backend.scales.Add(1)
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeAddRowVector(_, _ allocation, _, _ uint32, _ DType) (err error) {
	c.backend.addRowVectors.Add(1)
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeResizeNearest2D(_, _ allocation, _, _, _, _, _ uint32, _ DType) (err error) {
	c.backend.resizeNearest2Ds.Add(1)
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeResizeBilinear2D(_, _ allocation, _ device.Resize2DSpec) (err error) {
	c.backend.resizeBilinear2Ds.Add(1)
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeResizeBicubic2D(_, _ allocation, _ device.Resize2DSpec) (err error) {
	c.backend.resizeBicubic2Ds.Add(1)
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeBroadcast(_, _, _ allocation, _ device.BroadcastOperation, _ device.BroadcastSpec) (err error) {
	c.backend.broadcasts.Add(1)
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeLogicalNot(_, _ allocation, _ uint32) (err error) {
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeReduceSum(_, _ allocation, _, _, _ uint32, _ DType) (err error) {
	c.backend.reduceSums.Add(1)
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeReduceMinMax(input, destination allocation, outer, axisSize, inner uint32, isMin bool, dtype DType) (err error) {
	c.backend.reduceMinMaxes.Add(1)
	var (
		src = input.(*fakeAllocation)
		dst = destination.(*fakeAllocation)
	)
	c.commands = append(c.commands, func() {
		if dtype == Float16 {
			if len(src.bits16) == 0 || len(dst.bits16) == 0 {
				return
			}
		} else if len(src.values) == 0 || len(dst.values) == 0 {
			return
		}
		var (
			oCount = int(outer)
			aCount = int(axisSize)
			iCount = int(inner)
		)
		for o := range oCount {
			for in := range iCount {
				var (
					acc    float32
					hasNaN bool
				)
				if isMin {
					acc = float32(math.Inf(1))
				} else {
					acc = float32(math.Inf(-1))
				}
				for a := range aCount {
					var (
						idx = (o*aCount+a)*iCount + in
						v   float32
					)
					if dtype == Float16 {
						v = Float16ToFloat32(src.bits16[idx])
					} else {
						v = src.values[idx]
					}
					if math.IsNaN(float64(v)) {
						hasNaN = true
					} else if isMin {
						if v < acc {
							acc = v
						}
					} else {
						if v > acc {
							acc = v
						}
					}
				}
				var out = acc
				if hasNaN {
					out = float32(math.NaN())
				}
				var outIdx = o*iCount + in
				if dtype == Float16 {
					dst.bits16[outIdx] = Float32ToFloat16(out)
				} else {
					dst.values[outIdx] = out
				}
			}
		}
	})
	return c.encodeErr
}

func fakeGridSampleReflect(coord, low, high float32) (out float32) {
	if low == high || math.IsNaN(float64(coord)) || math.IsInf(float64(coord), 0) {
		return 0
	}
	var (
		span  = high - low
		rel   = float32(math.Abs(float64(coord - low)))
		extra = float32(math.Mod(float64(rel), float64(span)))
		q     = math.Floor(float64(rel) / float64(span))
	)
	if math.Mod(q, 2.0) == 0 {
		return low + extra
	}
	return high - extra
}

func (c *fakeCommandBuffer) encodeGridSample2D(input, grid, destination allocation, spec device.GridSample2DSpec) (err error) {
	c.backend.gridSample2Ds.Add(1)
	var (
		src  = input.(*fakeAllocation)
		gBuf = grid.(*fakeAllocation)
		dst  = destination.(*fakeAllocation)
	)
	c.commands = append(c.commands, func() {
		if spec.Float16 {
			if len(src.bits16) == 0 || len(gBuf.bits16) == 0 || len(dst.bits16) == 0 {
				return
			}
		} else if len(src.values) == 0 || len(gBuf.values) == 0 || len(dst.values) == 0 {
			return
		}
		load := func(buf *fakeAllocation, idx int) float32 {
			if spec.Float16 {
				return Float16ToFloat32(buf.bits16[idx])
			}
			return buf.values[idx]
		}
		store := func(buf *fakeAllocation, idx int, v float32) {
			if spec.Float16 {
				buf.bits16[idx] = Float32ToFloat16(v)
				return
			}
			buf.values[idx] = v
		}
		unnorm := func(coord float32, size uint32) float32 {
			if spec.AlignCorners {
				return (coord + 1.0) * 0.5 * float32(size-1)
			}
			return ((coord+1.0)*float32(size) - 1.0) * 0.5
		}
		applyPad := func(coord float32, size uint32) float32 {
			var maxC = float32(size - 1)
			switch spec.PaddingMode {
			case device.GridSamplePadBorder:
				if coord < 0 {
					return 0
				}
				if coord > maxC {
					return maxC
				}
				return coord
			case device.GridSamplePadReflection:
				var (
					low  = float32(-0.5)
					high = float32(size) - 0.5
				)
				if spec.AlignCorners {
					low = 0
					high = maxC
				}
				var r = fakeGridSampleReflect(coord, low, high)
				if r < 0 {
					return 0
				}
				if r > maxC {
					return maxC
				}
				return r
			default:
				return coord
			}
		}
		var (
			batch = int(spec.Batch)
			chans = int(spec.Channels)
			inH   = int(spec.InH)
			inW   = int(spec.InW)
			outH  = int(spec.OutH)
			outW  = int(spec.OutW)
			outHW = outH * outW
			inHW  = inH * inW
		)
		for n := range batch {
			for hw := range outHW {
				var (
					gBase = (n*outHW + hw) * 2
					ix    = unnorm(load(gBuf, gBase), spec.InW)
					iy    = unnorm(load(gBuf, gBase+1), spec.InH)
				)
				if spec.PaddingMode != device.GridSamplePadZeros {
					ix = applyPad(ix, spec.InW)
					iy = applyPad(iy, spec.InH)
				}
				for ch := range chans {
					var (
						inBase = (n*chans + ch) * inHW
						outIdx = (n*chans+ch)*outHW + hw
						val    float32
					)
					if spec.Mode == device.GridSampleNearest {
						if !math.IsNaN(float64(ix)) && !math.IsInf(float64(ix), 0) &&
							!math.IsNaN(float64(iy)) && !math.IsInf(float64(iy), 0) {
							var (
								nx = int(math.RoundToEven(float64(ix)))
								ny = int(math.RoundToEven(float64(iy)))
							)
							if spec.PaddingMode != device.GridSamplePadZeros {
								if nx < 0 {
									nx = 0
								} else if nx >= inW {
									nx = inW - 1
								}
								if ny < 0 {
									ny = 0
								} else if ny >= inH {
									ny = inH - 1
								}
							}
							if nx >= 0 && nx < inW && ny >= 0 && ny < inH {
								val = load(src, inBase+ny*inW+nx)
							}
						}
					} else if ix > -1.0 && ix < float32(inW) && iy > -1.0 && iy < float32(inH) {
						var (
							x0  = int(math.Floor(float64(ix)))
							y0  = int(math.Floor(float64(iy)))
							x1  = x0 + 1
							y1  = y0 + 1
							wx1 = ix - float32(x0)
							wy1 = iy - float32(y0)
							wx0 = 1.0 - wx1
							wy0 = 1.0 - wy1
						)
						if spec.PaddingMode != device.GridSamplePadZeros {
							if x0 < 0 {
								x0 = 0
							} else if x0 >= inW {
								x0 = inW - 1
							}
							if y0 < 0 {
								y0 = 0
							} else if y0 >= inH {
								y0 = inH - 1
							}
							if x1 >= inW {
								x1 = inW - 1
							}
							if y1 >= inH {
								y1 = inH - 1
							}
						}
						if y0 >= 0 && y0 < inH && x0 >= 0 && x0 < inW {
							val += (wy0 * wx0) * load(src, inBase+y0*inW+x0)
						}
						if y0 >= 0 && y0 < inH && x1 >= 0 && x1 < inW {
							val += (wy0 * wx1) * load(src, inBase+y0*inW+x1)
						}
						if y1 >= 0 && y1 < inH && x0 >= 0 && x0 < inW {
							val += (wy1 * wx0) * load(src, inBase+y1*inW+x0)
						}
						if y1 >= 0 && y1 < inH && x1 >= 0 && x1 < inW {
							val += (wy1 * wx1) * load(src, inBase+y1*inW+x1)
						}
					}
					store(dst, outIdx, val)
				}
			}
		}
	})
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeTopK(input, valuesDst, indicesDst allocation, spec device.TopKSpec) (err error) {
	c.backend.topKs.Add(1)
	var (
		src    = input.(*fakeAllocation)
		valOut = valuesDst.(*fakeAllocation)
		idxOut = indicesDst.(*fakeAllocation)
	)
	c.commands = append(c.commands, func() {
		if spec.Float16 {
			if len(src.bits16) == 0 || len(valOut.bits16) == 0 {
				return
			}
		} else if len(src.values) == 0 || len(valOut.values) == 0 {
			return
		}
		if len(idxOut.raw) == 0 {
			return
		}
		type pair struct {
			val float32
			idx int32
		}
		var (
			outer    = int(spec.Outer)
			axisSize = int(spec.AxisSize)
			inner    = int(spec.Inner)
			k        = int(spec.K)
			buf      = make([]pair, axisSize)
		)
		for o := range outer {
			for in := range inner {
				for a := range axisSize {
					var (
						off = (o*axisSize+a)*inner + in
						v   float32
					)
					if spec.Float16 {
						v = Float16ToFloat32(src.bits16[off])
					} else {
						v = src.values[off]
					}
					buf[a] = pair{val: v, idx: int32(a)}
				}
				slices.SortFunc(buf, func(a, b pair) int {
					var (
						aNaN = math.IsNaN(float64(a.val))
						bNaN = math.IsNaN(float64(b.val))
					)
					if aNaN != bNaN {
						if !aNaN {
							return -1
						}
						return 1
					}
					if !aNaN && a.val != b.val {
						if spec.Largest {
							if a.val > b.val {
								return -1
							}
							return 1
						}
						if a.val < b.val {
							return -1
						}
						return 1
					}
					if a.idx < b.idx {
						return -1
					}
					if a.idx > b.idx {
						return 1
					}
					return 0
				})
				for i := range k {
					var outOff = (o*k+i)*inner + in
					if spec.Float16 {
						valOut.bits16[outOff] = Float32ToFloat16(buf[i].val)
					} else {
						valOut.values[outOff] = buf[i].val
					}
					binary.LittleEndian.PutUint32(idxOut.raw[outOff*4:], uint32(buf[i].idx))
				}
			}
		}
	})
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeGatherElements(data, indices, destination allocation, spec device.GatherElementsSpec) (err error) {
	c.backend.gatherElements.Add(1)
	var (
		src  = data.(*fakeAllocation)
		iBuf = indices.(*fakeAllocation)
		dst  = destination.(*fakeAllocation)
	)
	c.commands = append(c.commands, func() {
		if len(iBuf.raw) == 0 {
			return
		}
		var (
			count   = int(spec.Count)
			rank    = int(spec.Rank)
			axis    = int(spec.Axis)
			axisDim = int(spec.DataAxisDim)
		)
		for outIdx := range count {
			var (
				rem    = outIdx
				srcIdx int
			)
			for d := range rank {
				var (
					stride = int(spec.OutStrides[d])
					coord  = rem / stride
				)
				rem %= stride
				if d == axis {
					var idx = int(int32(binary.LittleEndian.Uint32(iBuf.raw[outIdx*4:])))
					if idx < 0 {
						idx += axisDim
					}
					if idx < 0 {
						idx = 0
					} else if idx >= axisDim {
						idx = axisDim - 1
					}
					srcIdx += idx * int(spec.DataStrides[d])
				} else {
					srcIdx += coord * int(spec.DataStrides[d])
				}
			}
			if spec.ElemBytes == 2 {
				if len(src.bits16) == 0 || len(dst.bits16) == 0 {
					return
				}
				dst.bits16[outIdx] = src.bits16[srcIdx]
			} else if len(src.values) > 0 && len(dst.values) > 0 {
				dst.values[outIdx] = src.values[srcIdx]
			} else if len(src.raw) > 0 && len(dst.raw) > 0 {
				copy(dst.raw[outIdx*4:outIdx*4+4], src.raw[srcIdx*4:srcIdx*4+4])
			}
		}
	})
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeTile(input, destination allocation, spec device.TileSpec) (err error) {
	c.backend.tiles.Add(1)
	var (
		src = input.(*fakeAllocation)
		dst = destination.(*fakeAllocation)
	)
	c.commands = append(c.commands, func() {
		var (
			count = int(spec.Count)
			rank  = int(spec.Rank)
		)
		for outIdx := range count {
			var (
				rem    = outIdx
				srcIdx int
			)
			for d := range rank {
				var (
					stride   = int(spec.OutStrides[d])
					outCoord = rem / stride
				)
				rem %= stride
				var inCoord = outCoord % int(spec.InDims[d])
				srcIdx += inCoord * int(spec.InStrides[d])
			}
			if spec.ElemBytes == 2 {
				if len(src.bits16) == 0 || len(dst.bits16) == 0 {
					return
				}
				dst.bits16[outIdx] = src.bits16[srcIdx]
			} else if len(src.values) > 0 && len(dst.values) > 0 {
				dst.values[outIdx] = src.values[srcIdx]
			} else if len(src.raw) > 0 && len(dst.raw) > 0 {
				copy(dst.raw[outIdx*4:outIdx*4+4], src.raw[srcIdx*4:srcIdx*4+4])
			}
		}
	})
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeSliceAxis(_, _ allocation, _ device.SliceAxisSpec) (err error) {
	c.backend.sliceAxes.Add(1)
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodePad(_, _ allocation, _ device.PadSpec) (err error) {
	c.backend.sliceAxes.Add(1)
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeWhere(_, _, _, _ allocation, _ device.WhereSpec) (err error) {
	c.backend.wheres.Add(1)
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeSoftmax(_, _ allocation, _, _, _ uint32, _ DType) (err error) {
	c.backend.softmaxes.Add(1)
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeLayerNorm(_, _, _, _ allocation, _, _ uint32, _ float32, _, _, _ DType) (err error) {
	c.backend.layerNorms.Add(1)
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeLayerNormChannelFirst(_, _, _, _ allocation, _, _, _ uint32, _ float32, _, _, _ DType) (err error) {
	c.backend.layerNorms.Add(1)
	return c.encodeErr
}

func fakeMatMulAct(x float64, act MatMulActivation) float64 {
	switch act {
	case MatMulActivationReLU:
		if math.IsNaN(x) {
			return x
		}
		if x > 0 {
			return x
		}
		return 0
	case MatMulActivationGELU:
		if math.IsNaN(x) {
			return x
		}
		return 0.5 * x * (1.0 + math.Erf(x/math.Sqrt2))
	case MatMulActivationGELUTanh:
		if math.IsNaN(x) {
			return x
		}
		inner := math.Sqrt(2.0/math.Pi) * (x + 0.044715*x*x*x)
		return 0.5 * x * (1.0 + math.Tanh(inner))
	case MatMulActivationSiLU:
		if math.IsNaN(x) {
			return x
		}
		return x / (1.0 + math.Exp(-x))
	default:
		return x
	}
}

func (c *fakeCommandBuffer) encodeMatMulBiasAct(left, right, bias, destination allocation, m, n, k uint32, rightTransposed bool, actDType, rightDType, dstDType DType, activation MatMulActivation) (err error) {
	c.backend.matMulBiasActs.Add(1)
	var (
		lBuf = left.(*fakeAllocation)
		rBuf = right.(*fakeAllocation)
		dBuf = destination.(*fakeAllocation)
		bBuf *fakeAllocation
	)
	if bias != nil {
		bBuf = bias.(*fakeAllocation)
	}
	c.commands = append(c.commands, func() {
		loadVal := func(buf *fakeAllocation, idx int, dt DType) float32 {
			switch dt {
			case Float16:
				return Float16ToFloat32(buf.bits16[idx])
			case BFloat16:
				return BFloat16ToFloat32(buf.bits16[idx])
			default:
				return buf.values[idx]
			}
		}
		hasBuf := func(buf *fakeAllocation, dt DType) bool {
			if dt == Float32 {
				return len(buf.values) > 0
			}
			return len(buf.bits16) > 0
		}
		if !hasBuf(lBuf, actDType) || !hasBuf(rBuf, rightDType) || !hasBuf(dBuf, dstDType) {
			return
		}
		if bBuf != nil && !hasBuf(bBuf, dstDType) {
			return
		}
		mm, nn, kk := int(m), int(n), int(k)
		for i := range mm {
			for j := range nn {
				var sum float64
				for p := range kk {
					var a = float64(loadVal(lBuf, i*kk+p, actDType))
					var rIdx = p*nn + j
					if rightTransposed {
						rIdx = j*kk + p
					}
					var b = float64(loadVal(rBuf, rIdx, rightDType))
					sum += a * b
				}
				if bBuf != nil {
					sum += float64(loadVal(bBuf, j, dstDType))
				}
				sum = fakeMatMulAct(sum, activation)
				if dstDType == Float16 {
					dBuf.bits16[i*nn+j] = Float32ToFloat16(float32(sum))
				} else {
					dBuf.values[i*nn+j] = float32(sum)
				}
			}
		}
	})
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeAddLayerNorm(residualOut, normOut, residual, x, weight, bias allocation, rows, width uint32, epsilon float32, ioDType, weightDType, biasDType DType) (err error) {
	c.backend.addLayerNorms.Add(1)
	var (
		normOutBuf = normOut.(*fakeAllocation)
		resBuf     = residual.(*fakeAllocation)
		xBuf       = x.(*fakeAllocation)
		wBuf       = weight.(*fakeAllocation)
		resOutBuf  *fakeAllocation
		bBuf       *fakeAllocation
	)
	if residualOut != nil {
		resOutBuf = residualOut.(*fakeAllocation)
	}
	if bias != nil {
		bBuf = bias.(*fakeAllocation)
	}
	c.commands = append(c.commands, func() {
		loadIO := func(buf *fakeAllocation, idx int) float32 {
			if ioDType == Float16 {
				return Float16ToFloat32(buf.bits16[idx])
			}
			return buf.values[idx]
		}
		storeIO := func(buf *fakeAllocation, idx int, v float32) {
			if ioDType == Float16 {
				buf.bits16[idx] = Float32ToFloat16(v)
				return
			}
			buf.values[idx] = v
		}
		loadWB := func(buf *fakeAllocation, idx int, dt DType) float32 {
			switch dt {
			case Float16:
				return Float16ToFloat32(buf.bits16[idx])
			case BFloat16:
				return BFloat16ToFloat32(buf.bits16[idx])
			default:
				return buf.values[idx]
			}
		}
		hasIO := func(buf *fakeAllocation) bool {
			if ioDType == Float16 {
				return len(buf.bits16) > 0
			}
			return len(buf.values) > 0
		}
		if !hasIO(resBuf) || !hasIO(xBuf) || !hasIO(normOutBuf) || (resOutBuf != nil && !hasIO(resOutBuf)) {
			return
		}
		if (weightDType == Float32 && len(wBuf.values) == 0) || (weightDType != Float32 && len(wBuf.bits16) == 0) {
			return
		}
		if bBuf != nil && ((biasDType == Float32 && len(bBuf.values) == 0) || (biasDType != Float32 && len(bBuf.bits16) == 0)) {
			return
		}
		rCount, cols := int(rows), int(width)
		vals := make([]float64, cols)
		for r := range rCount {
			base := r * cols
			var sum float64
			for col := range cols {
				s := loadIO(resBuf, base+col) + loadIO(xBuf, base+col)
				if ioDType == Float16 {
					h := Float32ToFloat16(s)
					if resOutBuf != nil {
						resOutBuf.bits16[base+col] = h
					}
					s = Float16ToFloat32(h)
				} else if resOutBuf != nil {
					resOutBuf.values[base+col] = s
				}
				vals[col] = float64(s)
				sum += vals[col]
			}
			mean := sum / float64(cols)
			var varSum float64
			for col := range cols {
				d := vals[col] - mean
				varSum += d * d
			}
			invStd := 1.0 / math.Sqrt(varSum/float64(cols)+float64(epsilon))
			for col := range cols {
				out := (vals[col] - mean) * invStd * float64(loadWB(wBuf, col, weightDType))
				if bBuf != nil {
					out += float64(loadWB(bBuf, col, biasDType))
				}
				storeIO(normOutBuf, base+col, float32(out))
			}
		}
	})
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeAddRMSNorm(residualOut, normOut, residual, x, weight allocation, rows, width uint32, epsilon float32, ioDType, weightDType DType) (err error) {
	c.backend.addRMSNorms.Add(1)
	var (
		resOutBuf  = residualOut.(*fakeAllocation)
		normOutBuf = normOut.(*fakeAllocation)
		resBuf     = residual.(*fakeAllocation)
		xBuf       = x.(*fakeAllocation)
		wBuf       = weight.(*fakeAllocation)
	)
	c.commands = append(c.commands, func() {
		var (
			rCount = int(rows)
			cols   = int(width)
		)
		loadIO := func(buf *fakeAllocation, idx int) float32 {
			if ioDType == Float16 {
				return Float16ToFloat32(buf.bits16[idx])
			}
			return buf.values[idx]
		}
		storeIO := func(buf *fakeAllocation, idx int, v float32) {
			if ioDType == Float16 {
				buf.bits16[idx] = Float32ToFloat16(v)
				return
			}
			buf.values[idx] = v
		}
		loadWeight := func(idx int) float32 {
			switch weightDType {
			case Float16:
				return Float16ToFloat32(wBuf.bits16[idx])
			case BFloat16:
				return BFloat16ToFloat32(wBuf.bits16[idx])
			default:
				return wBuf.values[idx]
			}
		}
		if ioDType == Float16 {
			if len(resBuf.bits16) == 0 || len(xBuf.bits16) == 0 || len(resOutBuf.bits16) == 0 || len(normOutBuf.bits16) == 0 {
				return
			}
		} else {
			if len(resBuf.values) == 0 || len(xBuf.values) == 0 || len(resOutBuf.values) == 0 || len(normOutBuf.values) == 0 {
				return
			}
		}
		if (weightDType == Float32 && len(wBuf.values) == 0) || (weightDType != Float32 && len(wBuf.bits16) == 0) {
			return
		}
		for r := range rCount {
			var (
				base   = r * cols
				sumSq  float64
				maxAbs float64
				vals   = make([]float32, cols)
			)
			for col := range cols {
				var s = loadIO(resBuf, base+col) + loadIO(xBuf, base+col)
				if ioDType == Float16 {
					var h = Float32ToFloat16(s)
					resOutBuf.bits16[base+col] = h
					s = Float16ToFloat32(h)
				} else {
					resOutBuf.values[base+col] = s
				}
				vals[col] = s
				var a = math.Abs(float64(s))
				if a > maxAbs {
					maxAbs = a
				}
				sumSq += float64(s) * float64(s)
			}
			var scale = math.Max(math.Sqrt(float64(epsilon)), maxAbs)
			var invRms float64
			if math.IsInf(sumSq, 0) || (sumSq == 0 && epsilon < 1e-30) {
				var scaledSum float64
				for col := range cols {
					var v = float64(vals[col]) / scale
					scaledSum += v * v
				}
				var scaledEps = math.Sqrt(float64(epsilon)) / scale
				invRms = 1.0 / math.Sqrt(scaledSum/float64(cols)+scaledEps*scaledEps)
				for col := range cols {
					var out = float32(((float64(vals[col]) / scale) * invRms) * float64(loadWeight(col)))
					storeIO(normOutBuf, base+col, out)
				}
			} else {
				invRms = 1.0 / math.Sqrt(sumSq/float64(cols)+float64(epsilon))
				for col := range cols {
					var out = float32(float64(vals[col]) * invRms * float64(loadWeight(col)))
					storeIO(normOutBuf, base+col, out)
				}
			}
		}
	})
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeArgMax(input, destination allocation, rows, cols uint32, inputDType DType) (err error) {
	c.backend.argMaxes.Add(1)
	var (
		src = input.(*fakeAllocation)
		dst = destination.(*fakeAllocation)
	)
	c.commands = append(c.commands, func() {
		if len(dst.raw) == 0 {
			return
		}
		if inputDType == Float16 && len(src.bits16) == 0 {
			return
		}
		if inputDType == Float32 && len(src.values) == 0 {
			return
		}
		var (
			rCount = int(rows)
			cCount = int(cols)
		)
		for r := range rCount {
			var (
				base    = r * cCount
				bestVal = float32(math.Inf(-1))
				bestIdx = -1
			)
			for col := range cCount {
				var v float32
				if inputDType == Float16 {
					v = Float16ToFloat32(src.bits16[base+col])
				} else {
					v = src.values[base+col]
				}
				if math.IsNaN(float64(v)) {
					continue
				}
				if bestIdx < 0 || v > bestVal {
					bestVal = v
					bestIdx = col
				}
			}
			if bestIdx < 0 {
				bestIdx = 0
			}
			binary.LittleEndian.PutUint32(dst.raw[r*4:], uint32(int32(bestIdx)))
		}
	})
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeBatchNorm(_, _, _, _, _, _ allocation, _, _, _ uint32, _ float32, _ DType) (err error) {
	c.backend.batchNorms.Add(1)
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodePool2D(_, _ allocation, _ device.Pool2DSpec) (err error) {
	c.backend.pool2Ds.Add(1)
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeConv2D(_, _, _, _ allocation, _ device.Conv2DSpec) (err error) {
	c.backend.conv2Ds.Add(1)
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeConvTranspose2D(_, _, _, _ allocation, _ device.ConvTranspose2DSpec) (err error) {
	c.backend.convTranspose2Ds.Add(1)
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeTranspose(_, _ allocation, _ device.TransposeSpec) (err error) {
	c.backend.transposes.Add(1)
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeConcat(inputs []allocation, destination allocation, spec device.ConcatSpec) (err error) {
	c.backend.concats.Add(1)
	var (
		output      = destination.(*fakeAllocation)
		sources     = make([]*fakeAllocation, len(inputs))
		srcAxisLens = slices.Clone(spec.SrcAxisLens)
	)
	for i, input := range inputs {
		sources[i] = input.(*fakeAllocation)
	}
	c.commands = append(c.commands, func() {
		var (
			outer      = int(spec.Outer)
			inner      = int(spec.Inner)
			dstAxisLen = int(spec.DstAxisLen)
			axisOffset int
		)
		for i, src := range sources {
			var srcAxisLen = int(srcAxisLens[i])
			for o := range outer {
				for a := range srcAxisLen {
					var (
						srcStart = (o*srcAxisLen + a) * inner
						dstStart = (o*dstAxisLen + axisOffset + a) * inner
					)
					if spec.ElemBytes == 4 && len(output.values) > 0 && len(src.values) > 0 {
						copy(output.values[dstStart:dstStart+inner], src.values[srcStart:srcStart+inner])
					}
					if spec.ElemBytes == 2 && len(output.bits16) > 0 && len(src.bits16) > 0 {
						copy(output.bits16[dstStart:dstStart+inner], src.bits16[srcStart:srcStart+inner])
					}
				}
			}
			axisOffset += srcAxisLen
		}
	})
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeMatMulLeftTranspose(_, _, _ allocation, _, _, _ uint32, _ DType) (err error) {
	c.backend.matMulLeftTranspose.Add(1)
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeBatchedMatMul(_, _, _ allocation, _ device.BatchedMatMulSpec) (err error) {
	c.backend.batchedMatMuls.Add(1)
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeSDPA(_, _, _, _, _ allocation, _ device.SDPASpec) (err error) {
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeChannelScaleResidualAdd(residual, x, scale, destination allocation, rows, width uint32, ioDType, scaleDType DType) (err error) {
	var (
		rBuf = residual.(*fakeAllocation)
		xBuf = x.(*fakeAllocation)
		sBuf = scale.(*fakeAllocation)
		dBuf = destination.(*fakeAllocation)
	)
	c.commands = append(c.commands, func() {
		loadVal := func(buf *fakeAllocation, idx int, dt DType) float32 {
			switch dt {
			case Float16:
				return Float16ToFloat32(buf.bits16[idx])
			case BFloat16:
				return BFloat16ToFloat32(buf.bits16[idx])
			default:
				return buf.values[idx]
			}
		}
		rr, ww := int(rows), int(width)
		for r := range rr {
			for col := range ww {
				idx := r*ww + col
				v := loadVal(rBuf, idx, ioDType) + loadVal(xBuf, idx, ioDType)*loadVal(sBuf, col, scaleDType)
				if ioDType == Float16 {
					dBuf.bits16[idx] = Float32ToFloat16(v)
				} else {
					dBuf.values[idx] = v
				}
			}
		}
	})
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeChannelScaleAddLayerNorm(residualOut, normOut, residual, x, scale, weight, bias allocation, rows, width uint32, epsilon float32, ioDType, scaleDType, weightDType, biasDType DType) (err error) {
	var (
		rBuf = residual.(*fakeAllocation)
		xBuf = x.(*fakeAllocation)
		sBuf = scale.(*fakeAllocation)
		wBuf = weight.(*fakeAllocation)
		nBuf = normOut.(*fakeAllocation)
		bBuf *fakeAllocation
		oBuf *fakeAllocation
	)
	if bias != nil {
		bBuf = bias.(*fakeAllocation)
	}
	if residualOut != nil {
		oBuf = residualOut.(*fakeAllocation)
	}
	c.commands = append(c.commands, func() {
		loadVal := func(buf *fakeAllocation, idx int, dt DType) float32 {
			switch dt {
			case Float16:
				return Float16ToFloat32(buf.bits16[idx])
			case BFloat16:
				return BFloat16ToFloat32(buf.bits16[idx])
			default:
				return buf.values[idx]
			}
		}
		rr, ww := int(rows), int(width)
		rowVals := make([]float64, ww)
		for r := range rr {
			mean := 0.0
			for col := range ww {
				idx := r*ww + col
				sum := float32(float64(loadVal(rBuf, idx, ioDType)) + float64(loadVal(xBuf, idx, ioDType))*float64(loadVal(sBuf, col, scaleDType)))
				if ioDType == Float16 {
					bits := Float32ToFloat16(sum)
					if oBuf != nil {
						oBuf.bits16[idx] = bits
					}
					sum = Float16ToFloat32(bits)
				} else if oBuf != nil {
					oBuf.values[idx] = sum
				}
				rowVals[col] = float64(sum)
				mean += float64(sum)
			}
			mean /= float64(ww)
			varSum := 0.0
			for col := range ww {
				d := rowVals[col] - mean
				varSum += d * d
			}
			invStd := 1.0 / math.Sqrt(varSum/float64(ww)+float64(epsilon))
			for col := range ww {
				idx := r*ww + col
				val := (rowVals[col] - mean) * invStd * float64(loadVal(wBuf, col, weightDType))
				if bBuf != nil {
					val += float64(loadVal(bBuf, col, biasDType))
				}
				if ioDType == Float16 {
					nBuf.bits16[idx] = Float32ToFloat16(float32(val))
				} else {
					nBuf.values[idx] = float32(val)
				}
			}
		}
	})
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeSplitQKVTranspose4D(qkv, bias, qDst, kDst, vDst allocation, batch, seqLen, heads, headDim uint32, ioDType, biasDType DType) (err error) {
	var (
		inBuf = qkv.(*fakeAllocation)
		qBuf  = qDst.(*fakeAllocation)
		kBuf  = kDst.(*fakeAllocation)
		vBuf  = vDst.(*fakeAllocation)
		bBuf  *fakeAllocation
	)
	if bias != nil {
		bBuf = bias.(*fakeAllocation)
	}
	c.commands = append(c.commands, func() {
		loadVal := func(buf *fakeAllocation, idx int, dt DType) float32 {
			if dt == Float16 {
				return Float16ToFloat32(buf.bits16[idx])
			}
			return buf.values[idx]
		}
		storeVal := func(buf *fakeAllocation, idx int, val float32) {
			if ioDType == Float16 {
				buf.bits16[idx] = Float32ToFloat16(val)
			} else {
				buf.values[idx] = val
			}
		}
		B, S, H, D := int(batch), int(seqLen), int(heads), int(headDim)
		HD := H * D
		for b := range B {
			for s := range S {
				inRow := (b*S + s) * 3 * HD
				for h := range H {
					outBase := ((b*H+h)*S + s) * D
					for d := range D {
						colQ := h*D + d
						colK := HD + colQ
						colV := 2*HD + colQ
						qv := loadVal(inBuf, inRow+colQ, ioDType)
						kv := loadVal(inBuf, inRow+colK, ioDType)
						vv := loadVal(inBuf, inRow+colV, ioDType)
						if bBuf != nil {
							qv += loadVal(bBuf, colQ, biasDType)
							kv += loadVal(bBuf, colK, biasDType)
							vv += loadVal(bBuf, colV, biasDType)
						}
						storeVal(qBuf, outBase+d, qv)
						storeVal(kBuf, outBase+d, kv)
						storeVal(vBuf, outBase+d, vv)
					}
				}
			}
		}
	})
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeGridSample2DWeightedReduce(_, _, _, _ allocation, _ device.GridSample2DWeightedReduceSpec) (err error) {
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeInverseSigmoidAddSigmoid(ref, delta, destination allocation, count uint32, eps float32, ioDType DType) (err error) {
	var (
		rBuf = ref.(*fakeAllocation)
		dBuf = delta.(*fakeAllocation)
		oBuf = destination.(*fakeAllocation)
	)
	c.commands = append(c.commands, func() {
		for i := range int(count) {
			var r, d float64
			if ioDType == Float16 {
				r = float64(Float16ToFloat32(rBuf.bits16[i]))
				d = float64(Float16ToFloat32(dBuf.bits16[i]))
			} else {
				r = float64(rBuf.values[i])
				d = float64(dBuf.values[i])
			}
			cl := math.Max(float64(eps), math.Min(1.0-float64(eps), r))
			z := math.Log(cl/(1.0-cl)) + d
			sig := 1.0 / (1.0 + math.Exp(-z))
			if ioDType == Float16 {
				oBuf.bits16[i] = Float32ToFloat16(float32(sig))
			} else {
				oBuf.values[i] = float32(sig)
			}
		}
	})
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeBatchedMatMulBiasAct(left, right, bias, destination allocation, spec device.BatchedMatMulSpec) (err error) {
	var (
		lBuf = left.(*fakeAllocation)
		rBuf = right.(*fakeAllocation)
		dBuf = destination.(*fakeAllocation)
		bBuf *fakeAllocation
	)
	if bias != nil {
		bBuf = bias.(*fakeAllocation)
	}
	c.commands = append(c.commands, func() {
		actDT := Float32
		dstDT := Float32
		if spec.Float16 {
			actDT = Float16
			if !spec.OutFloat32 {
				dstDT = Float16
			}
		}
		rightDT := Float32
		switch spec.RightDType {
		case 1:
			rightDT = Float16
		case 2:
			rightDT = BFloat16
		}
		loadVal := func(buf *fakeAllocation, idx int, dt DType) float32 {
			switch dt {
			case Float16:
				return Float16ToFloat32(buf.bits16[idx])
			case BFloat16:
				return BFloat16ToFloat32(buf.bits16[idx])
			default:
				return buf.values[idx]
			}
		}
		M, N, K := int(spec.M), int(spec.N), int(spec.K)
		for b := range int(spec.TotalBatches) {
			lBatch, rBatch, rem := 0, 0, b
			for d := range int(spec.BatchRank) {
				st := int(spec.OutBatchStrides[d])
				coord := rem / st
				rem -= coord * st
				lBatch += coord * int(spec.LeftBatchStrides[d])
				rBatch += coord * int(spec.RightBatchStrides[d])
			}
			for i := range M {
				for j := range N {
					sum := 0.0
					for kk := range K {
						a := float64(loadVal(lBuf, (lBatch*M+i)*K+kk, actDT))
						var bv float64
						if spec.RightTransposed {
							bv = float64(loadVal(rBuf, (rBatch*N+j)*K+kk, rightDT))
						} else {
							bv = float64(loadVal(rBuf, (rBatch*K+kk)*N+j, rightDT))
						}
						sum += a * bv
					}
					if spec.HasBias && bBuf != nil {
						sum += float64(loadVal(bBuf, j, dstDT))
					}
					sum = fakeMatMulAct(sum, MatMulActivation(spec.Activation))
					outIdx := (b*M+i)*N + j
					if dstDT == Float16 {
						dBuf.bits16[outIdx] = Float32ToFloat16(float32(sum))
					} else {
						dBuf.values[outIdx] = float32(sum)
					}
				}
			}
		}
	})
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeKVAppend(keys, values, target allocation, plane, prefix uint32, cacheDType DType) (err error) {
	var (
		output    = target.(*fakeAllocation)
		keyRows   = keys.(*fakeAllocation)
		valueRows = values.(*fakeAllocation)
	)
	c.commands = append(c.commands, func() {
		if cacheDType == Float16 {
			for i, v := range keyRows.values {
				output.bits16[int(prefix)+i] = Float32ToFloat16(v)
			}
			for i, v := range valueRows.values {
				output.bits16[int(plane+prefix)+i] = Float32ToFloat16(v)
			}
			return
		}
		copy(output.values[prefix:plane], keyRows.values)
		copy(output.values[plane+prefix:], valueRows.values)
	})
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeQKVRoPEAppendKV(packedQKV, cosine, sine, qDestination, kvCache allocation, spec device.QKVRoPEAppendKVSpec) (err error) {
	c.backend.qkvRoPEAppends.Add(1)
	var (
		src    = packedQKV.(*fakeAllocation)
		cosTab = cosine.(*fakeAllocation)
		sinTab = sine.(*fakeAllocation)
		qOut   = qDestination.(*fakeAllocation)
		kvOut  = kvCache.(*fakeAllocation)
	)
	c.commands = append(c.commands, func() {
		if len(src.values) == 0 || len(cosTab.values) == 0 || len(sinTab.values) == 0 || len(qOut.values) == 0 {
			return
		}
		var (
			rows        = int(spec.Rows)
			qHeads      = int(spec.QHeads)
			kvHeads     = int(spec.KVHeads)
			headWidth   = int(spec.HeadWidth)
			halfHead    = headWidth / 2
			totalWidth  = (qHeads + 2*kvHeads) * headWidth
			qWidth      = qHeads * headWidth
			kvWidth     = kvHeads * headWidth
			position    = int(spec.Position)
			tableOffset = int(spec.TableOffset)
			plane       = int(spec.Plane)
		)
		for r := range rows {
			var (
				srcRow  = r * totalWidth
				coefRow = (tableOffset + r) * halfHead
				qRow    = r * qWidth
				kvRow   = (position + r) * kvWidth
			)
			for h := range qHeads {
				var (
					srcH = srcRow + h*headWidth
					dstH = qRow + h*headWidth
				)
				for p := range halfHead {
					var (
						x0 = src.values[srcH+2*p]
						x1 = src.values[srcH+2*p+1]
						co = cosTab.values[coefRow+p]
						si = sinTab.values[coefRow+p]
					)
					qOut.values[dstH+2*p] = x0*co - x1*si
					qOut.values[dstH+2*p+1] = x1*co + x0*si
				}
			}
			for h := range kvHeads {
				var (
					kSrc = srcRow + qWidth + h*headWidth
					vSrc = srcRow + qWidth + kvWidth + h*headWidth
					kDst = kvRow + h*headWidth
					vDst = plane + kvRow + h*headWidth
				)
				for p := range halfHead {
					var (
						x0 = src.values[kSrc+2*p]
						x1 = src.values[kSrc+2*p+1]
						co = cosTab.values[coefRow+p]
						si = sinTab.values[coefRow+p]
						k0 = x0*co - x1*si
						k1 = x1*co + x0*si
						v0 = src.values[vSrc+2*p]
						v1 = src.values[vSrc+2*p+1]
					)
					if spec.CacheFloat16 {
						if len(kvOut.bits16) > 0 {
							kvOut.bits16[kDst+2*p] = Float32ToFloat16(k0)
							kvOut.bits16[kDst+2*p+1] = Float32ToFloat16(k1)
							kvOut.bits16[vDst+2*p] = Float32ToFloat16(v0)
							kvOut.bits16[vDst+2*p+1] = Float32ToFloat16(v1)
						}
					} else if len(kvOut.values) > 0 {
						kvOut.values[kDst+2*p] = k0
						kvOut.values[kDst+2*p+1] = k1
						kvOut.values[vDst+2*p] = v0
						kvOut.values[vDst+2*p+1] = v1
					}
				}
			}
		}
	})
	return c.encodeErr
}

func (c *fakeCommandBuffer) encodeAttentionMath(_ device.AttentionMathOperation, _, _, _, _ allocation, _ [6]uint32, _ uint32) (err error) {
	return c.encodeErr
}

func (c *fakeCommandBuffer) Commit() (err error) {
	if c.commitErr != nil {
		return c.commitErr
	}
	c.backend.submissions.Add(1)
	return nil
}

func (c *fakeCommandBuffer) Wait() (err error) {
	c.backend.waits.Add(1)
	if c.waitStarted != nil {
		close(c.waitStarted)
		<-c.waitGate
	}
	for _, command := range c.commands {
		command()
	}
	return c.waitErr
}

func (c *fakeCommandBuffer) Release() (err error) {
	c.commands = nil
	c.backend.liveScopes.Add(-1)
	return nil
}
