package device

// ElementwiseOperation identifies a contiguous FP32 tensor kernel.
type ElementwiseOperation uint32

// Keep these values in order with NNMetalTensorElementwiseOperation.
const (
	// ElementwiseAdd sums corresponding elements.
	ElementwiseAdd ElementwiseOperation = iota
	// ElementwiseMul multiplies corresponding elements.
	ElementwiseMul
	// ElementwiseSiLU applies the sigmoid linear unit.
	ElementwiseSiLU
	// ElementwiseSwiGLU multiplies a SiLU-activated input by a second input.
	ElementwiseSwiGLU
	// ElementwiseReLU applies the rectified linear unit.
	ElementwiseReLU
	// ElementwiseSigmoid applies the logistic sigmoid.
	ElementwiseSigmoid
	// ElementwiseTanh applies the hyperbolic tangent.
	ElementwiseTanh
	// ElementwiseSub subtracts corresponding elements.
	ElementwiseSub
	// ElementwiseDiv divides corresponding elements.
	ElementwiseDiv
	// ElementwiseGELU applies the exact erf Gaussian error linear unit.
	ElementwiseGELU
	// ElementwiseGELUTanh applies the tanh-approximate Gaussian error linear unit.
	ElementwiseGELUTanh
	// ElementwiseSqrt applies elementwise IEEE-754 square root.
	ElementwiseSqrt
	// ElementwiseAbs applies elementwise absolute value.
	ElementwiseAbs
	// ElementwiseExp applies elementwise natural exponential.
	ElementwiseExp
	// ElementwiseErf applies elementwise Gaussian error function.
	ElementwiseErf
	// ElementwiseSin applies elementwise sine.
	ElementwiseSin
	// ElementwiseCos applies elementwise cosine.
	ElementwiseCos
)

func (o ElementwiseOperation) isUnary() (unary bool) {
	switch o {
	case ElementwiseSiLU, ElementwiseReLU, ElementwiseSigmoid, ElementwiseTanh, ElementwiseGELU, ElementwiseGELUTanh, ElementwiseSqrt, ElementwiseAbs, ElementwiseExp, ElementwiseErf, ElementwiseSin, ElementwiseCos:
		return true
	default:
		return false
	}
}
