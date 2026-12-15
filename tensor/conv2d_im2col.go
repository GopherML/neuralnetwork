package tensor

import (
	"runtime"
	"sync"

	"github.com/GopherML/neuralnetwork/internal/float32product"
)

const (
	conv2DIm2ColMinOps        = 1 << 21  // 2M MACs: preserves exact small/MNIST kernels, accelerates CNN layers
	conv2DIm2ColMaxElems      = 16 << 20 // 64 MiB cap per batch im2col buffer
	conv2DIm2ColParallelElems = 65536
)

var conv2DIm2ColPool = sync.Pool{
	New: func() any {
		return new([]float32)
	},
}

func conv2DCanUseIm2Col(weights, destination *Tensor, config Conv2DConfig) (ok bool) {
	if config.Groups != 1 {
		return false
	}
	var (
		outChannels = destination.shape[1]
		outH        = destination.shape[2]
		outW        = destination.shape[3]
		inChannels  = weights.shape[1]
		kH          = weights.shape[2]
		kW          = weights.shape[3]
		spatialOut  = outH * outW
		patchSize   = inChannels * kH * kW
	)
	if kH*kW <= 1 || outChannels < 8 || spatialOut < 16 {
		return false
	}
	if conv2DTotalOps(weights, destination) < conv2DIm2ColMinOps {
		return false
	}
	if patchSize <= 0 || spatialOut > conv2DIm2ColMaxElems/patchSize {
		return false
	}
	if config.Pads != [4]int64{0, 0, 0, 0} && !floatsAllFinite(weights.floats) {
		return false
	}
	return true
}

func floatsAllFinite(values []float32) (finite bool) {
	for _, v := range values {
		// NaN or Inf has exponent bits all 1 (0x7f800000); v-v != 0 catches both cheaply.
		if v-v != 0 {
			return false
		}
	}
	return true
}

func conv2DIm2ColInto(input, weights, bias, destination *Tensor, config Conv2DConfig) {
	var (
		batches     = int(destination.shape[0])
		outChannels = int(destination.shape[1])
		outH        = int(destination.shape[2])
		outW        = int(destination.shape[3])
		inChannels  = int(weights.shape[1])
		inH         = int(input.shape[2])
		inW         = int(input.shape[3])
		kH          = int(weights.shape[2])
		kW          = int(weights.shape[3])
		spatialIn   = inH * inW
		spatialOut  = outH * outW
		patchSize   = inChannels * kH * kW
		colElems    = patchSize * spatialOut
		inStride    = inChannels * spatialIn
		outStride   = outChannels * spatialOut
	)

	bufPtr := conv2DIm2ColPool.Get().(*[]float32)
	col := *bufPtr
	if cap(col) < colElems {
		col = make([]float32, colElems)
	} else {
		col = col[:colElems]
	}
	defer func() {
		*bufPtr = col
		conv2DIm2ColPool.Put(bufPtr)
	}()

	for batch := 0; batch < batches; batch++ {
		inSlice := input.floats[batch*inStride : (batch+1)*inStride]
		outSlice := destination.floats[batch*outStride : (batch+1)*outStride]
		conv2DFillIm2Col(inSlice, col, inChannels, inH, inW, kH, kW, outH, outW, config)
		float32product.Standard(weights.floats, col, outSlice, outChannels, patchSize, spatialOut)
		if bias != nil {
			conv2DAddChannelBias(outSlice, bias.floats, outChannels, spatialOut)
		}
	}
}

func conv2DFillIm2Col(
	inSlice, col []float32,
	inChannels, inH, inW, kH, kW, outH, outW int,
	config Conv2DConfig,
) {
	var (
		totalRows  = inChannels * kH * kW
		spatialOut = outH * outW
		workers    = 1
	)
	if totalRows*spatialOut >= conv2DIm2ColParallelElems {
		workers = min(conv2DParallelMaxCPU, runtime.GOMAXPROCS(0), totalRows)
	}
	if workers <= 1 {
		conv2DFillIm2ColRange(inSlice, col, 0, totalRows, inH, inW, kH, kW, outH, outW, config)
		return
	}

	var (
		chunk = (totalRows + workers - 1) / workers
		wg    sync.WaitGroup
	)
	for w := 1; w < workers; w++ {
		start := w * chunk
		if start >= totalRows {
			break
		}
		end := min(start+chunk, totalRows)
		wg.Add(1)
		go func(s, e int) {
			defer wg.Done()
			conv2DFillIm2ColRange(inSlice, col, s, e, inH, inW, kH, kW, outH, outW, config)
		}(start, end)
	}
	conv2DFillIm2ColRange(inSlice, col, 0, min(chunk, totalRows), inH, inW, kH, kW, outH, outW, config)
	wg.Wait()
}

func conv2DFillIm2ColRange(
	inSlice, col []float32,
	rowStart, rowEnd int,
	inH, inW, kH, kW, outH, outW int,
	config Conv2DConfig,
) {
	var (
		strideH    = int(config.Strides[0])
		strideW    = int(config.Strides[1])
		padTop     = int(config.Pads[0])
		padLeft    = int(config.Pads[1])
		dilH       = int(config.Dilations[0])
		dilW       = int(config.Dilations[1])
		kernelSize = kH * kW
		spatialIn  = inH * inW
		spatialOut = outH * outW
	)

	for row := rowStart; row < rowEnd; row++ {
		ic := row / kernelSize
		rem := row % kernelSize
		ky := rem / kW
		kx := rem % kW
		inPlane := inSlice[ic*spatialIn : (ic+1)*spatialIn]
		colRow := col[row*spatialOut : (row+1)*spatialOut]
		kxOff := kx*dilW - padLeft

		if strideW == 1 {
			oxStart := 0
			if kxOff < 0 {
				oxStart = -kxOff
			}
			oxEnd := outW
			if maxOx := inW - kxOff; maxOx < oxEnd {
				oxEnd = maxOx
			}
			if oxStart > oxEnd {
				clear(colRow)
				continue
			}
			for oy := 0; oy < outH; oy++ {
				iy := oy*strideH - padTop + ky*dilH
				dstRow := colRow[oy*outW : (oy+1)*outW]
				if iy < 0 || iy >= inH {
					clear(dstRow)
					continue
				}
				if oxStart > 0 {
					clear(dstRow[:oxStart])
				}
				srcRow := inPlane[iy*inW:]
				copy(dstRow[oxStart:oxEnd], srcRow[oxStart+kxOff:oxEnd+kxOff])
				if oxEnd < outW {
					clear(dstRow[oxEnd:])
				}
			}
		} else {
			for oy := 0; oy < outH; oy++ {
				iy := oy*strideH - padTop + ky*dilH
				dstRow := colRow[oy*outW : (oy+1)*outW]
				if iy < 0 || iy >= inH {
					clear(dstRow)
					continue
				}
				srcRow := inPlane[iy*inW : (iy+1)*inW]
				ix := kxOff
				for ox := 0; ox < outW; ox++ {
					if ix >= 0 && ix < inW {
						dstRow[ox] = srcRow[ix]
					} else {
						dstRow[ox] = 0
					}
					ix += strideW
				}
			}
		}
	}
}
