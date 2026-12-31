package gpu

// MatMulActivation selects an optional fused elementwise activation epilogue
// applied after matrix multiplication and optional bias addition.
type MatMulActivation uint32

const (
	// MatMulActivationNone applies no post-matmul activation.
	MatMulActivationNone MatMulActivation = iota
	// MatMulActivationGELU applies fused exact erf-based GELU (matching Scope.GELU).
	MatMulActivationGELU
	// MatMulActivationReLU applies fused ReLU (max(x, 0), matching Scope.ReLU).
	MatMulActivationReLU
	// MatMulActivationGELUTanh applies fused tanh-approximate GELU (matching Scope.GELUTanh).
	MatMulActivationGELUTanh
	// MatMulActivationSiLU applies fused SiLU (x * sigmoid(x), matching Scope.SiLU).
	MatMulActivationSiLU
)

func (a MatMulActivation) valid() bool {
	return a <= MatMulActivationSiLU
}
