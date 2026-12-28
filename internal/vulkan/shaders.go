//go:build cgo && vulkan && !purego && (linux || darwin)

package vulkan

import "embed"

//go:generate bash shaders/compile.sh

//go:embed shaders/*.spv
var shaderFS embed.FS

type shaderSpec struct {
	file     string
	bindings uint32
}

var shaderSpecs = [opCount]shaderSpec{
	OpFill:     {file: "shaders/fill_f32.spv", bindings: 1},
	OpAdd:      {file: "shaders/add_f32.spv", bindings: 3},
	OpSub:      {file: "shaders/sub_f32.spv", bindings: 3},
	OpMul:      {file: "shaders/mul_f32.spv", bindings: 3},
	OpDiv:      {file: "shaders/div_f32.spv", bindings: 3},
	OpSwiGLU:   {file: "shaders/swiglu_f32.spv", bindings: 3},
	OpReLU:     {file: "shaders/relu_f32.spv", bindings: 2},
	OpSigmoid:  {file: "shaders/sigmoid_f32.spv", bindings: 2},
	OpGELU:     {file: "shaders/gelu_f32.spv", bindings: 2},
	OpGELUTanh: {file: "shaders/gelu_tanh_f32.spv", bindings: 2},
	OpErf:      {file: "shaders/erf_f32.spv", bindings: 2},
	OpExp:      {file: "shaders/exp_f32.spv", bindings: 2},
	OpSqrt:     {file: "shaders/sqrt_f32.spv", bindings: 2},
	OpSiLU:     {file: "shaders/silu_f32.spv", bindings: 2},
	OpTanh:     {file: "shaders/tanh_f32.spv", bindings: 2},
	OpAbs:      {file: "shaders/abs_f32.spv", bindings: 2},
	OpSin:      {file: "shaders/sin_f32.spv", bindings: 2},
	OpCos:      {file: "shaders/cos_f32.spv", bindings: 2},
	OpMatMul:   {file: "shaders/matmul_f32.spv", bindings: 3},
	OpMatMulNT: {file: "shaders/matmul_nt_f32.spv", bindings: 3},
}
