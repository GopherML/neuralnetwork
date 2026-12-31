#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GLSLC="${GLSLC:-$(command -v glslc || echo /opt/homebrew/bin/glslc)}"
FLAGS=(--target-env=vulkan1.2 -O)

# Fill (FP32/Int32 raw u32 + FP16)
"${GLSLC}" "${FLAGS[@]}" "${DIR}/fill_f32.comp" -o "${DIR}/fill_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DUSE_F16 "${DIR}/fill_f32.comp" -o "${DIR}/fill_f16.spv"

# Binary elementwise (FP32 + FP16 + packed 4xFP16 fast-path for Add/Mul)
for pair in \
  "add:OP_ADD" \
  "sub:OP_SUB" \
  "mul:OP_MUL" \
  "div:OP_DIV" \
  "swiglu:OP_SWIGLU"
do
  name="${pair%%:*}"
  macro="${pair##*:}"
  "${GLSLC}" "${FLAGS[@]}" "-D${macro}" "${DIR}/binary_f32.comp" -o "${DIR}/${name}_f32.spv"
  "${GLSLC}" "${FLAGS[@]}" "-D${macro}" -DUSE_F16 "${DIR}/binary_f32.comp" -o "${DIR}/${name}_f16.spv"
done
"${GLSLC}" "${FLAGS[@]}" -DOP_ADD -DUSE_F32_VEC4 "${DIR}/binary_f32.comp" -o "${DIR}/add_f32_v4.spv"
"${GLSLC}" "${FLAGS[@]}" -DOP_MUL -DUSE_F32_VEC4 "${DIR}/binary_f32.comp" -o "${DIR}/mul_f32_v4.spv"
"${GLSLC}" "${FLAGS[@]}" -DOP_ADD -DUSE_F16_VEC4 "${DIR}/binary_f32.comp" -o "${DIR}/add_f16_v4.spv"
"${GLSLC}" "${FLAGS[@]}" -DOP_MUL -DUSE_F16_VEC4 "${DIR}/binary_f32.comp" -o "${DIR}/mul_f16_v4.spv"

# Unary elementwise (FP32 + FP16 + packed 4xFP16 fast-path for GELU/GELUTanh/Erf)
for pair in \
  "relu:OP_RELU" \
  "sigmoid:OP_SIGMOID" \
  "gelu:OP_GELU" \
  "gelu_tanh:OP_GELU_TANH" \
  "erf:OP_ERF" \
  "exp:OP_EXP" \
  "sqrt:OP_SQRT" \
  "silu:OP_SILU" \
  "tanh:OP_TANH" \
  "abs:OP_ABS" \
  "sin:OP_SIN" \
  "cos:OP_COS"
do
  name="${pair%%:*}"
  macro="${pair##*:}"
  "${GLSLC}" "${FLAGS[@]}" "-D${macro}" "${DIR}/unary_f32.comp" -o "${DIR}/${name}_f32.spv"
  "${GLSLC}" "${FLAGS[@]}" "-D${macro}" -DUSE_F16 "${DIR}/unary_f32.comp" -o "${DIR}/${name}_f16.spv"
done
"${GLSLC}" "${FLAGS[@]}" -DOP_GELU -DUSE_F32_VEC4 "${DIR}/unary_f32.comp" -o "${DIR}/gelu_f32_v4.spv"
"${GLSLC}" "${FLAGS[@]}" -DOP_GELU_TANH -DUSE_F32_VEC4 "${DIR}/unary_f32.comp" -o "${DIR}/gelu_tanh_f32_v4.spv"
"${GLSLC}" "${FLAGS[@]}" -DOP_ERF -DUSE_F32_VEC4 "${DIR}/unary_f32.comp" -o "${DIR}/erf_f32_v4.spv"
"${GLSLC}" "${FLAGS[@]}" -DOP_GELU -DUSE_F16_VEC4 "${DIR}/unary_f32.comp" -o "${DIR}/gelu_f16_v4.spv"
"${GLSLC}" "${FLAGS[@]}" -DOP_GELU_TANH -DUSE_F16_VEC4 "${DIR}/unary_f32.comp" -o "${DIR}/gelu_tanh_f16_v4.spv"
"${GLSLC}" "${FLAGS[@]}" -DOP_ERF -DUSE_F16_VEC4 "${DIR}/unary_f32.comp" -o "${DIR}/erf_f16_v4.spv"

# MatMul (64x64 large tile + 32x32 compact tile; FP32, FP16, mixed F16->F32, F32xF16->F32, F32xBF16->F32; normal + right-transposed)
"${GLSLC}" "${FLAGS[@]}" -DTRANSPOSE_B=0 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DTRANSPOSE_B=1 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_nt_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DTRANSPOSE_B=0 "${DIR}/matmul_f32_vec4.comp" -o "${DIR}/matmul_f32_v4.spv"
"${GLSLC}" "${FLAGS[@]}" -DTRANSPOSE_B=1 "${DIR}/matmul_f32_vec4.comp" -o "${DIR}/matmul_nt_f32_v4.spv"
"${GLSLC}" "${FLAGS[@]}" -DTRANSPOSE_B=0 -DA_F16 -DB_F16 -DC_F16 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DTRANSPOSE_B=1 -DA_F16 -DB_F16 -DC_F16 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_nt_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DTRANSPOSE_B=0 -DA_F16 -DB_F16 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_f16_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DTRANSPOSE_B=1 -DA_F16 -DB_F16 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_nt_f16_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DTRANSPOSE_B=0 -DB_F16 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_f32_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DTRANSPOSE_B=1 -DB_F16 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_nt_f32_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DTRANSPOSE_B=0 -DB_BF16 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_f32_bf16.spv"
"${GLSLC}" "${FLAGS[@]}" -DTRANSPOSE_B=1 -DB_BF16 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_nt_f32_bf16.spv"

"${GLSLC}" "${FLAGS[@]}" -DTILE_32 -DTRANSPOSE_B=0 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_32_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DTILE_32 -DTRANSPOSE_B=1 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_nt_32_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DTILE_32 -DTRANSPOSE_B=0 -DA_F16 -DB_F16 -DC_F16 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_32_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DTILE_32 -DTRANSPOSE_B=1 -DA_F16 -DB_F16 -DC_F16 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_nt_32_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DTILE_32 -DTRANSPOSE_B=0 -DA_F16 -DB_F16 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_32_f16_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DTILE_32 -DTRANSPOSE_B=1 -DA_F16 -DB_F16 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_nt_32_f16_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DTILE_32 -DTRANSPOSE_B=0 -DB_F16 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_32_f32_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DTILE_32 -DTRANSPOSE_B=1 -DB_F16 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_nt_32_f32_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DTILE_32 -DTRANSPOSE_B=0 -DB_BF16 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_32_f32_bf16.spv"
"${GLSLC}" "${FLAGS[@]}" -DTILE_32 -DTRANSPOSE_B=1 -DB_BF16 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_nt_32_f32_bf16.spv"

# MatMulBiasAct fused epilogue (Tier-A 64x128 vec4, 64x64, 32x32)
"${GLSLC}" "${FLAGS[@]}" -DFUSED_EPILOGUE -DTRANSPOSE_B=0 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_ep_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DFUSED_EPILOGUE -DTRANSPOSE_B=1 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_nt_ep_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DFUSED_EPILOGUE -DTRANSPOSE_B=0 "${DIR}/matmul_f32_vec4.comp" -o "${DIR}/matmul_ep_f32_v4.spv"
"${GLSLC}" "${FLAGS[@]}" -DFUSED_EPILOGUE -DTRANSPOSE_B=1 "${DIR}/matmul_f32_vec4.comp" -o "${DIR}/matmul_nt_ep_f32_v4.spv"
"${GLSLC}" "${FLAGS[@]}" -DFUSED_EPILOGUE -DTRANSPOSE_B=0 -DA_F16 -DB_F16 -DC_F16 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_ep_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DFUSED_EPILOGUE -DTRANSPOSE_B=1 -DA_F16 -DB_F16 -DC_F16 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_nt_ep_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DFUSED_EPILOGUE -DTRANSPOSE_B=0 -DA_F16 -DB_F16 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_ep_f16_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DFUSED_EPILOGUE -DTRANSPOSE_B=1 -DA_F16 -DB_F16 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_nt_ep_f16_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DFUSED_EPILOGUE -DTRANSPOSE_B=0 -DB_F16 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_ep_f32_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DFUSED_EPILOGUE -DTRANSPOSE_B=1 -DB_F16 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_nt_ep_f32_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DFUSED_EPILOGUE -DTRANSPOSE_B=0 -DB_BF16 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_ep_f32_bf16.spv"
"${GLSLC}" "${FLAGS[@]}" -DFUSED_EPILOGUE -DTRANSPOSE_B=1 -DB_BF16 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_nt_ep_f32_bf16.spv"

"${GLSLC}" "${FLAGS[@]}" -DFUSED_EPILOGUE -DTILE_32 -DTRANSPOSE_B=0 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_ep_32_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DFUSED_EPILOGUE -DTILE_32 -DTRANSPOSE_B=1 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_nt_ep_32_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DFUSED_EPILOGUE -DTILE_32 -DTRANSPOSE_B=0 -DA_F16 -DB_F16 -DC_F16 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_ep_32_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DFUSED_EPILOGUE -DTILE_32 -DTRANSPOSE_B=1 -DA_F16 -DB_F16 -DC_F16 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_nt_ep_32_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DFUSED_EPILOGUE -DTILE_32 -DTRANSPOSE_B=0 -DA_F16 -DB_F16 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_ep_32_f16_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DFUSED_EPILOGUE -DTILE_32 -DTRANSPOSE_B=1 -DA_F16 -DB_F16 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_nt_ep_32_f16_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DFUSED_EPILOGUE -DTILE_32 -DTRANSPOSE_B=0 -DB_F16 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_ep_32_f32_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DFUSED_EPILOGUE -DTILE_32 -DTRANSPOSE_B=1 -DB_F16 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_nt_ep_32_f32_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DFUSED_EPILOGUE -DTILE_32 -DTRANSPOSE_B=0 -DB_BF16 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_ep_32_f32_bf16.spv"
"${GLSLC}" "${FLAGS[@]}" -DFUSED_EPILOGUE -DTILE_32 -DTRANSPOSE_B=1 -DB_BF16 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_nt_ep_32_f32_bf16.spv"

# MatMulLeftTranspose (64x64 + 32x32; FP32, F32xF16->F32, F32xBF16->F32, FP16)
"${GLSLC}" "${FLAGS[@]}" "${DIR}/matmul_lt.comp" -o "${DIR}/matmul_lt_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DB_F16 "${DIR}/matmul_lt.comp" -o "${DIR}/matmul_lt_f32_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DB_BF16 "${DIR}/matmul_lt.comp" -o "${DIR}/matmul_lt_f32_bf16.spv"
"${GLSLC}" "${FLAGS[@]}" -DA_F16 -DB_F16 -DC_F16 "${DIR}/matmul_lt.comp" -o "${DIR}/matmul_lt_f16.spv"

"${GLSLC}" "${FLAGS[@]}" -DTILE_32 "${DIR}/matmul_lt.comp" -o "${DIR}/matmul_lt_32_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DTILE_32 -DB_F16 "${DIR}/matmul_lt.comp" -o "${DIR}/matmul_lt_32_f32_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DTILE_32 -DB_BF16 "${DIR}/matmul_lt.comp" -o "${DIR}/matmul_lt_32_f32_bf16.spv"
"${GLSLC}" "${FLAGS[@]}" -DTILE_32 -DA_F16 -DB_F16 -DC_F16 "${DIR}/matmul_lt.comp" -o "${DIR}/matmul_lt_32_f16.spv"

# BatchedMatMul (64x64 + 32x32; FP32, FP16, F32xF16->F32, F32xBF16->F32)
"${GLSLC}" "${FLAGS[@]}" "${DIR}/batched_matmul.comp" -o "${DIR}/batched_matmul_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DA_F16 -DB_F16 -DC_F16 "${DIR}/batched_matmul.comp" -o "${DIR}/batched_matmul_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DB_F16 "${DIR}/batched_matmul.comp" -o "${DIR}/batched_matmul_f32_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DB_BF16 "${DIR}/batched_matmul.comp" -o "${DIR}/batched_matmul_f32_bf16.spv"

"${GLSLC}" "${FLAGS[@]}" -DTILE_32 "${DIR}/batched_matmul.comp" -o "${DIR}/batched_matmul_32_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DTILE_32 -DA_F16 -DB_F16 -DC_F16 "${DIR}/batched_matmul.comp" -o "${DIR}/batched_matmul_32_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DTILE_32 -DB_F16 "${DIR}/batched_matmul.comp" -o "${DIR}/batched_matmul_32_f32_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DTILE_32 -DB_BF16 "${DIR}/batched_matmul.comp" -o "${DIR}/batched_matmul_32_f32_bf16.spv"

# Transpose (2D tiled + inner-contiguous 16B uvec4 + general rank 1..6; u32 for FP32/Int32, u16 for FP16/BF16)
"${GLSLC}" "${FLAGS[@]}" -DMODE_2D "${DIR}/transpose.comp" -o "${DIR}/transpose_2d_u32.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_2D -DUSE_U16 "${DIR}/transpose.comp" -o "${DIR}/transpose_2d_u16.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_VEC4 "${DIR}/transpose.comp" -o "${DIR}/transpose_vec4.spv"
"${GLSLC}" "${FLAGS[@]}" "${DIR}/transpose.comp" -o "${DIR}/transpose_general_u32.spv"
"${GLSLC}" "${FLAGS[@]}" -DUSE_U16 "${DIR}/transpose.comp" -o "${DIR}/transpose_general_u16.spv"

# LayerNorm & LayerNormChannelFirst
"${GLSLC}" "${FLAGS[@]}" "${DIR}/layernorm.comp" -o "${DIR}/layernorm_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DMIXED_WB "${DIR}/layernorm.comp" -o "${DIR}/layernorm_f32_mixed.spv"
"${GLSLC}" "${FLAGS[@]}" -DUSE_F16 "${DIR}/layernorm.comp" -o "${DIR}/layernorm_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_VEC4 "${DIR}/layernorm.comp" -o "${DIR}/layernorm_vec4_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_VEC4 -DUSE_F16 "${DIR}/layernorm.comp" -o "${DIR}/layernorm_vec4_f16.spv"
"${GLSLC}" "${FLAGS[@]}" "${DIR}/layernorm_cf.comp" -o "${DIR}/layernorm_cf_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DMIXED_WB "${DIR}/layernorm_cf.comp" -o "${DIR}/layernorm_cf_f32_mixed.spv"
"${GLSLC}" "${FLAGS[@]}" -DUSE_F16 "${DIR}/layernorm_cf.comp" -o "${DIR}/layernorm_cf_f16.spv"

# Fused AddLayerNorm (vectorized 1-warp + general 256-thread)
"${GLSLC}" "${FLAGS[@]}" "${DIR}/add_layernorm.comp" -o "${DIR}/add_layernorm_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DMIXED_WB "${DIR}/add_layernorm.comp" -o "${DIR}/add_layernorm_f32_mixed.spv"
"${GLSLC}" "${FLAGS[@]}" -DUSE_F16 "${DIR}/add_layernorm.comp" -o "${DIR}/add_layernorm_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_VEC4 "${DIR}/add_layernorm.comp" -o "${DIR}/add_layernorm_vec4_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_VEC4 -DUSE_F16 "${DIR}/add_layernorm.comp" -o "${DIR}/add_layernorm_vec4_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_VEC4 -DUSE_F16 -DWB_F32 "${DIR}/add_layernorm.comp" -o "${DIR}/add_layernorm_vec4_f16_w32.spv"

# Fused ChannelScaleAddLayerNorm & ChannelScaleResidualAdd (v0.46.0 W1 DINOv2 LayerScale)
"${GLSLC}" "${FLAGS[@]}" -DWITH_SCALE "${DIR}/add_layernorm.comp" -o "${DIR}/cs_add_layernorm_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DWITH_SCALE -DMIXED_WB "${DIR}/add_layernorm.comp" -o "${DIR}/cs_add_layernorm_f32_mixed.spv"
"${GLSLC}" "${FLAGS[@]}" -DWITH_SCALE -DUSE_F16 "${DIR}/add_layernorm.comp" -o "${DIR}/cs_add_layernorm_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DWITH_SCALE -DMODE_VEC4 "${DIR}/add_layernorm.comp" -o "${DIR}/cs_add_layernorm_vec4_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DWITH_SCALE -DMODE_VEC4 -DUSE_F16 "${DIR}/add_layernorm.comp" -o "${DIR}/cs_add_layernorm_vec4_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DWITH_SCALE -DMODE_VEC4 -DUSE_F16 -DWB_F32 "${DIR}/add_layernorm.comp" -o "${DIR}/cs_add_layernorm_vec4_f16_w32.spv"

"${GLSLC}" "${FLAGS[@]}" "${DIR}/channel_scale_residual_add.comp" -o "${DIR}/cs_res_add_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DMIXED_SCALE "${DIR}/channel_scale_residual_add.comp" -o "${DIR}/cs_res_add_f32_mixed.spv"
"${GLSLC}" "${FLAGS[@]}" -DUSE_F16 "${DIR}/channel_scale_residual_add.comp" -o "${DIR}/cs_res_add_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_VEC4 "${DIR}/channel_scale_residual_add.comp" -o "${DIR}/cs_res_add_vec4_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_VEC4 -DUSE_F16 "${DIR}/channel_scale_residual_add.comp" -o "${DIR}/cs_res_add_vec4_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_VEC4 -DUSE_F16 -DSCALE_F32 "${DIR}/channel_scale_residual_add.comp" -o "${DIR}/cs_res_add_vec4_f16_s32.spv"

# Fused SplitQKVTranspose4D (v0.46.0 W2)
"${GLSLC}" "${FLAGS[@]}" "${DIR}/split_qkv_transpose4d.comp" -o "${DIR}/split_qkv_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DUSE_F16 "${DIR}/split_qkv_transpose4d.comp" -o "${DIR}/split_qkv_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_VEC4 "${DIR}/split_qkv_transpose4d.comp" -o "${DIR}/split_qkv_vec4_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_VEC4 -DUSE_F16 "${DIR}/split_qkv_transpose4d.comp" -o "${DIR}/split_qkv_vec4_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_VEC4 -DUSE_F16 -DBIAS_F32 "${DIR}/split_qkv_transpose4d.comp" -o "${DIR}/split_qkv_vec4_f16_b32.spv"

# Fused GridSample2DWeightedReduce & InverseSigmoidAddSigmoid (v0.46.0 W3-W4)
"${GLSLC}" "${FLAGS[@]}" "${DIR}/grid_sample2d_weighted_reduce.comp" -o "${DIR}/grid_sample2d_wreduce_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DUSE_F16 "${DIR}/grid_sample2d_weighted_reduce.comp" -o "${DIR}/grid_sample2d_wreduce_f16.spv"
"${GLSLC}" "${FLAGS[@]}" "${DIR}/inverse_sigmoid_add_sigmoid.comp" -o "${DIR}/inv_sigmoid_add_sigmoid_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DUSE_F16 "${DIR}/inverse_sigmoid_add_sigmoid.comp" -o "${DIR}/inv_sigmoid_add_sigmoid_f16.spv"

# Softmax (last axis + strided; FP32 + FP16)
"${GLSLC}" "${FLAGS[@]}" -DMODE_LAST_AXIS "${DIR}/softmax.comp" -o "${DIR}/softmax_last_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_LAST_AXIS -DUSE_F16 "${DIR}/softmax.comp" -o "${DIR}/softmax_last_f16.spv"
"${GLSLC}" "${FLAGS[@]}" "${DIR}/softmax.comp" -o "${DIR}/softmax_strided_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DUSE_F16 "${DIR}/softmax.comp" -o "${DIR}/softmax_strided_f16.spv"

# Tiled SDPA & AttentionMath (RMSNorm, RotatePairs, CausalAttention)
"${GLSLC}" "${FLAGS[@]}" "${DIR}/sdpa.comp" -o "${DIR}/sdpa_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DUSE_F16 "${DIR}/sdpa.comp" -o "${DIR}/sdpa_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DBR_32 "${DIR}/sdpa.comp" -o "${DIR}/sdpa_br32_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DBR_32 -DD_32 "${DIR}/sdpa.comp" -o "${DIR}/sdpa_br32_d32_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DBR_32 -DUSE_F16 "${DIR}/sdpa.comp" -o "${DIR}/sdpa_br32_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DMAX_D=32 "${DIR}/sdpa_fa2_f32.comp" -o "${DIR}/sdpa_fa2_d32_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DMAX_D=64 "${DIR}/sdpa_fa2_f32.comp" -o "${DIR}/sdpa_fa2_d64_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DMAX_D=128 "${DIR}/sdpa_fa2_f32.comp" -o "${DIR}/sdpa_fa2_d128_f32.spv"
"${GLSLC}" "${FLAGS[@]}" "${DIR}/rmsnorm.comp" -o "${DIR}/rmsnorm_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DWEIGHT_16BIT "${DIR}/rmsnorm.comp" -o "${DIR}/rmsnorm_w16.spv"
"${GLSLC}" "${FLAGS[@]}" "${DIR}/add_rmsnorm.comp" -o "${DIR}/add_rmsnorm_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DWEIGHT_16BIT "${DIR}/add_rmsnorm.comp" -o "${DIR}/add_rmsnorm_f32_w16.spv"
"${GLSLC}" "${FLAGS[@]}" -DIO_F16 "${DIR}/add_rmsnorm.comp" -o "${DIR}/add_rmsnorm_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DIO_F16 -DWEIGHT_16BIT "${DIR}/add_rmsnorm.comp" -o "${DIR}/add_rmsnorm_f16_w16.spv"
"${GLSLC}" "${FLAGS[@]}" "${DIR}/rotate_pairs.comp" -o "${DIR}/rotate_pairs_f32.spv"
"${GLSLC}" "${FLAGS[@]}" "${DIR}/causal_attention.comp" -o "${DIR}/causal_attention_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DKV_F16 "${DIR}/causal_attention.comp" -o "${DIR}/causal_attention_f16.spv"
"${GLSLC}" "${FLAGS[@]}" "${DIR}/kv_append.comp" -o "${DIR}/kv_append_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DCACHE_F16 "${DIR}/kv_append.comp" -o "${DIR}/kv_append_f16.spv"
"${GLSLC}" "${FLAGS[@]}" "${DIR}/qkv_rope_append_kv.comp" -o "${DIR}/qkv_rope_append_kv_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DCACHE_F16 "${DIR}/qkv_rope_append_kv.comp" -o "${DIR}/qkv_rope_append_kv_f16.spv"

# Broadcast, LogicalNot, AddRowVector, Scale, Concat, SliceAxis, Clip, Where, Cast
"${GLSLC}" "${FLAGS[@]}" "${DIR}/broadcast.comp" -o "${DIR}/broadcast_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DUSE_F16 "${DIR}/broadcast.comp" -o "${DIR}/broadcast_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_ROW_VEC4 "${DIR}/broadcast.comp" -o "${DIR}/broadcast_row_vec4_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_ROW_VEC4 -DUSE_F16 "${DIR}/broadcast.comp" -o "${DIR}/broadcast_row_vec4_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DCMP_I32 "${DIR}/broadcast.comp" -o "${DIR}/broadcast_cmp_f32_i32.spv"
"${GLSLC}" "${FLAGS[@]}" -DUSE_F16 -DCMP_I32 "${DIR}/broadcast.comp" -o "${DIR}/broadcast_cmp_f16_i32.spv"
"${GLSLC}" "${FLAGS[@]}" -DUSE_I32 "${DIR}/broadcast.comp" -o "${DIR}/broadcast_i32.spv"
"${GLSLC}" "${FLAGS[@]}" "${DIR}/logical_not.comp" -o "${DIR}/logical_not_i32.spv"
"${GLSLC}" "${FLAGS[@]}" "${DIR}/add_row_vector.comp" -o "${DIR}/add_row_vector_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DUSE_F16 "${DIR}/add_row_vector.comp" -o "${DIR}/add_row_vector_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_VEC4 "${DIR}/add_row_vector.comp" -o "${DIR}/add_row_vector_vec4_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_VEC4 -DUSE_F16 "${DIR}/add_row_vector.comp" -o "${DIR}/add_row_vector_vec4_f16.spv"
"${GLSLC}" "${FLAGS[@]}" "${DIR}/scale.comp" -o "${DIR}/scale_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DUSE_F16 "${DIR}/scale.comp" -o "${DIR}/scale_f16.spv"
"${GLSLC}" "${FLAGS[@]}" "${DIR}/concat.comp" -o "${DIR}/concat_u32.spv"
"${GLSLC}" "${FLAGS[@]}" -DUSE_U16 "${DIR}/concat.comp" -o "${DIR}/concat_u16.spv"
"${GLSLC}" "${FLAGS[@]}" "${DIR}/slice_axis.comp" -o "${DIR}/slice_axis_u32.spv"
"${GLSLC}" "${FLAGS[@]}" -DUSE_U16 "${DIR}/slice_axis.comp" -o "${DIR}/slice_axis_u16.spv"
"${GLSLC}" "${FLAGS[@]}" "${DIR}/clip.comp" -o "${DIR}/clip_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DUSE_F16 "${DIR}/clip.comp" -o "${DIR}/clip_f16.spv"
"${GLSLC}" "${FLAGS[@]}" "${DIR}/where.comp" -o "${DIR}/where_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DUSE_F16 "${DIR}/where.comp" -o "${DIR}/where_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DCOND_I32 "${DIR}/where.comp" -o "${DIR}/where_cond_i32_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DUSE_F16 -DCOND_I32 "${DIR}/where.comp" -o "${DIR}/where_cond_i32_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DUSE_I32 "${DIR}/where.comp" -o "${DIR}/where_i32.spv"

for pair in \
  "cast_f32_to_f16:CAST_F32_TO_F16" \
  "cast_f16_to_f32:CAST_F16_TO_F32" \
  "cast_f32_to_bf16:CAST_F32_TO_BF16" \
  "cast_bf16_to_f32:CAST_BF16_TO_F32" \
  "cast_f16_to_bf16:CAST_F16_TO_BF16" \
  "cast_bf16_to_f16:CAST_BF16_TO_F16" \
  "cast_i32_to_f32:CAST_I32_TO_F32" \
  "cast_f32_to_i32:CAST_F32_TO_I32" \
  "cast_i32_to_f16:CAST_I32_TO_F16" \
  "cast_f16_to_i32:CAST_F16_TO_I32"
do
  name="${pair%%:*}"
  macro="${pair##*:}"
  "${GLSLC}" "${FLAGS[@]}" "-D${macro}" "${DIR}/cast.comp" -o "${DIR}/${name}.spv"
done

# Wave V2-B: Conv2D (tiled implicit-GEMM + direct/depthwise)
"${GLSLC}" "${FLAGS[@]}" "${DIR}/conv2d_gemm.comp" -o "${DIR}/conv2d_gemm_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DMIXED_WB "${DIR}/conv2d_gemm.comp" -o "${DIR}/conv2d_gemm_f32_mixed.spv"
"${GLSLC}" "${FLAGS[@]}" -DIN_F16 -DOUT_F16 "${DIR}/conv2d_gemm.comp" -o "${DIR}/conv2d_gemm_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DIN_F16 "${DIR}/conv2d_gemm.comp" -o "${DIR}/conv2d_gemm_f16_out_f32.spv"

"${GLSLC}" "${FLAGS[@]}" "${DIR}/conv2d_direct.comp" -o "${DIR}/conv2d_direct_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DMIXED_WB "${DIR}/conv2d_direct.comp" -o "${DIR}/conv2d_direct_f32_mixed.spv"
"${GLSLC}" "${FLAGS[@]}" -DIN_F16 -DOUT_F16 "${DIR}/conv2d_direct.comp" -o "${DIR}/conv2d_direct_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DIN_F16 "${DIR}/conv2d_direct.comp" -o "${DIR}/conv2d_direct_f16_out_f32.spv"

# Wave V2-B: ConvTranspose2D (FP32 + FP16)
"${GLSLC}" "${FLAGS[@]}" "${DIR}/conv_transpose2d.comp" -o "${DIR}/conv_transpose2d_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DUSE_F16 "${DIR}/conv_transpose2d.comp" -o "${DIR}/conv_transpose2d_f16.spv"

# Wave V2-B: Pool2D (MaxPool2D + AvgPool2D; FP32 + FP16)
"${GLSLC}" "${FLAGS[@]}" "${DIR}/pool2d.comp" -o "${DIR}/max_pool2d_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DUSE_F16 "${DIR}/pool2d.comp" -o "${DIR}/max_pool2d_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_AVG "${DIR}/pool2d.comp" -o "${DIR}/avg_pool2d_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_AVG -DUSE_F16 "${DIR}/pool2d.comp" -o "${DIR}/avg_pool2d_f16.spv"

# Wave V2-B: BatchNorm (FP32 + FP16)
"${GLSLC}" "${FLAGS[@]}" "${DIR}/batchnorm.comp" -o "${DIR}/batchnorm_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DUSE_F16 "${DIR}/batchnorm.comp" -o "${DIR}/batchnorm_f16.spv"

# Wave V2-B: Resize2D (Nearest, Bilinear, Bicubic; FP32 + FP16)
"${GLSLC}" "${FLAGS[@]}" "${DIR}/resize_nearest2d.comp" -o "${DIR}/resize_nearest2d_u32.spv"
"${GLSLC}" "${FLAGS[@]}" -DUSE_U16 "${DIR}/resize_nearest2d.comp" -o "${DIR}/resize_nearest2d_u16.spv"
"${GLSLC}" "${FLAGS[@]}" "${DIR}/resize_bilinear2d.comp" -o "${DIR}/resize_bilinear2d_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DUSE_F16 "${DIR}/resize_bilinear2d.comp" -o "${DIR}/resize_bilinear2d_f16.spv"
"${GLSLC}" "${FLAGS[@]}" "${DIR}/resize_bicubic2d.comp" -o "${DIR}/resize_bicubic2d_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DUSE_F16 "${DIR}/resize_bicubic2d.comp" -o "${DIR}/resize_bicubic2d_f16.spv"

# Wave V2-B: Pad (u32 for FP32/Int32, u16 for FP16) & LeakyReLU (FP32 + FP16)
"${GLSLC}" "${FLAGS[@]}" "${DIR}/pad.comp" -o "${DIR}/pad_u32.spv"
"${GLSLC}" "${FLAGS[@]}" -DUSE_U16 "${DIR}/pad.comp" -o "${DIR}/pad_u16.spv"
"${GLSLC}" "${FLAGS[@]}" "${DIR}/leaky_relu.comp" -o "${DIR}/leaky_relu_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DUSE_F16 "${DIR}/leaky_relu.comp" -o "${DIR}/leaky_relu_f16.spv"

# Wave V2-C: RF-DETR Deformable Decoder & Proposal Kernels
"${GLSLC}" "${FLAGS[@]}" "${DIR}/grid_sample2d.comp" -o "${DIR}/grid_sample2d_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DUSE_F16 "${DIR}/grid_sample2d.comp" -o "${DIR}/grid_sample2d_f16.spv"

"${GLSLC}" "${FLAGS[@]}" -DMODE_STREAM "${DIR}/topk.comp" -o "${DIR}/topk_stream_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_STREAM -DUSE_F16 "${DIR}/topk.comp" -o "${DIR}/topk_stream_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_FULL "${DIR}/topk.comp" -o "${DIR}/topk_full_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_FULL -DUSE_F16 "${DIR}/topk.comp" -o "${DIR}/topk_full_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_GLOBAL_INIT "${DIR}/topk.comp" -o "${DIR}/topk_global_init_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_GLOBAL_INIT -DUSE_F16 "${DIR}/topk.comp" -o "${DIR}/topk_global_init_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_GLOBAL_STEP "${DIR}/topk.comp" -o "${DIR}/topk_global_step.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_GLOBAL_MERGE "${DIR}/topk.comp" -o "${DIR}/topk_global_merge.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_GLOBAL_EXTRACT "${DIR}/topk.comp" -o "${DIR}/topk_global_extract_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_GLOBAL_EXTRACT -DUSE_F16 "${DIR}/topk.comp" -o "${DIR}/topk_global_extract_f16.spv"

"${GLSLC}" "${FLAGS[@]}" -DMODE_3D "${DIR}/gather_elements.comp" -o "${DIR}/gather_elements_3d_u32.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_3D -DUSE_U16 "${DIR}/gather_elements.comp" -o "${DIR}/gather_elements_3d_u16.spv"
"${GLSLC}" "${FLAGS[@]}" "${DIR}/gather_elements.comp" -o "${DIR}/gather_elements_nd_u32.spv"
"${GLSLC}" "${FLAGS[@]}" -DUSE_U16 "${DIR}/gather_elements.comp" -o "${DIR}/gather_elements_nd_u16.spv"

"${GLSLC}" "${FLAGS[@]}" -DMODE_U32 "${DIR}/gather_rows.comp" -o "${DIR}/gather_rows_u32.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_U16 "${DIR}/gather_rows.comp" -o "${DIR}/gather_rows_u16.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_F16_TO_F32 "${DIR}/gather_rows.comp" -o "${DIR}/gather_rows_f16_to_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_BF16_TO_F32 "${DIR}/gather_rows.comp" -o "${DIR}/gather_rows_bf16_to_f32.spv"

"${GLSLC}" "${FLAGS[@]}" "${DIR}/tile.comp" -o "${DIR}/tile_u32.spv"
"${GLSLC}" "${FLAGS[@]}" -DUSE_U16 "${DIR}/tile.comp" -o "${DIR}/tile_u16.spv"

"${GLSLC}" "${FLAGS[@]}" -DMODE_LAST_AXIS "${DIR}/reduce_sum.comp" -o "${DIR}/reduce_sum_last_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_LAST_AXIS -DUSE_F16 "${DIR}/reduce_sum.comp" -o "${DIR}/reduce_sum_last_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_LAST_AXIS -DUSE_I32 "${DIR}/reduce_sum.comp" -o "${DIR}/reduce_sum_last_i32.spv"
"${GLSLC}" "${FLAGS[@]}" "${DIR}/reduce_sum.comp" -o "${DIR}/reduce_sum_strided_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DUSE_F16 "${DIR}/reduce_sum.comp" -o "${DIR}/reduce_sum_strided_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DUSE_I32 "${DIR}/reduce_sum.comp" -o "${DIR}/reduce_sum_strided_i32.spv"

"${GLSLC}" "${FLAGS[@]}" -DMODE_LAST_AXIS "${DIR}/reduce_minmax.comp" -o "${DIR}/reduce_minmax_last_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_LAST_AXIS -DUSE_F16 "${DIR}/reduce_minmax.comp" -o "${DIR}/reduce_minmax_last_f16.spv"
"${GLSLC}" "${FLAGS[@]}" "${DIR}/reduce_minmax.comp" -o "${DIR}/reduce_minmax_strided_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DUSE_F16 "${DIR}/reduce_minmax.comp" -o "${DIR}/reduce_minmax_strided_f16.spv"

"${GLSLC}" "${FLAGS[@]}" "${DIR}/argmax.comp" -o "${DIR}/argmax_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DUSE_F16 "${DIR}/argmax.comp" -o "${DIR}/argmax_f16.spv"

"${GLSLC}" "${FLAGS[@]}" "${DIR}/swiglu_split.comp" -o "${DIR}/swiglu_split_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DUSE_F16 "${DIR}/swiglu_split.comp" -o "${DIR}/swiglu_split_f16.spv"

# Wave V4: QuantizeDequantize & DynamicQuantize
"${GLSLC}" "${FLAGS[@]}" "${DIR}/quantize_dequantize.comp" -o "${DIR}/quantize_dequantize_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DUSE_F16 "${DIR}/quantize_dequantize.comp" -o "${DIR}/quantize_dequantize_f16.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_REDUCE1 "${DIR}/dynamic_quantize.comp" -o "${DIR}/dynamic_quantize_reduce1.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_REDUCE2 "${DIR}/dynamic_quantize.comp" -o "${DIR}/dynamic_quantize_reduce2.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_APPLY "${DIR}/dynamic_quantize.comp" -o "${DIR}/dynamic_quantize_apply_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DMODE_APPLY -DUSE_F16 "${DIR}/dynamic_quantize.comp" -o "${DIR}/dynamic_quantize_apply_f16.spv"

# Wave V3 Tier-B: VK_KHR_cooperative_matrix FP16->FP32 Tensor Core Kernels (Vulkan 1.3, specialized 16x16x16 / 16x8x16 / 16x8x8)
FLAGS_V13=(--target-env=vulkan1.3 -O)
"${GLSLC}" "${FLAGS_V13[@]}" -DTRANSPOSE_B=0 -DC_F16 "${DIR}/matmul_coopmat_f16.comp" -o "${DIR}/matmul_coopmat_f16.spv"
"${GLSLC}" "${FLAGS_V13[@]}" -DTRANSPOSE_B=1 -DC_F16 "${DIR}/matmul_coopmat_f16.comp" -o "${DIR}/matmul_nt_coopmat_f16.spv"
"${GLSLC}" "${FLAGS_V13[@]}" -DTRANSPOSE_B=0 "${DIR}/matmul_coopmat_f16.comp" -o "${DIR}/matmul_coopmat_f16_f32.spv"
"${GLSLC}" "${FLAGS_V13[@]}" -DTRANSPOSE_B=1 "${DIR}/matmul_coopmat_f16.comp" -o "${DIR}/matmul_nt_coopmat_f16_f32.spv"
"${GLSLC}" "${FLAGS_V13[@]}" -DTRANSPOSE_B=0 -DA_F32 "${DIR}/matmul_coopmat_f16.comp" -o "${DIR}/matmul_coopmat_f32_f16_f32.spv"
"${GLSLC}" "${FLAGS_V13[@]}" -DTRANSPOSE_B=1 -DA_F32 "${DIR}/matmul_coopmat_f16.comp" -o "${DIR}/matmul_nt_coopmat_f32_f16_f32.spv"
"${GLSLC}" "${FLAGS_V13[@]}" -DTRANSPOSE_B=0 -DC_F16 "${DIR}/matmul_coopmat_v4.comp" -o "${DIR}/matmul_coopmat_v4_f16.spv"
"${GLSLC}" "${FLAGS_V13[@]}" -DTRANSPOSE_B=1 -DC_F16 "${DIR}/matmul_coopmat_v4.comp" -o "${DIR}/matmul_nt_coopmat_v4_f16.spv"
"${GLSLC}" "${FLAGS_V13[@]}" -DTRANSPOSE_B=0 "${DIR}/matmul_coopmat_v4.comp" -o "${DIR}/matmul_coopmat_v4_f16_f32.spv"
"${GLSLC}" "${FLAGS_V13[@]}" -DTRANSPOSE_B=1 "${DIR}/matmul_coopmat_v4.comp" -o "${DIR}/matmul_nt_coopmat_v4_f16_f32.spv"
"${GLSLC}" "${FLAGS_V13[@]}" -DTRANSPOSE_B=0 -DA_F32 "${DIR}/matmul_coopmat_v4.comp" -o "${DIR}/matmul_coopmat_v4_f32_f16_f32.spv"
"${GLSLC}" "${FLAGS_V13[@]}" -DTRANSPOSE_B=1 -DA_F32 "${DIR}/matmul_coopmat_v4.comp" -o "${DIR}/matmul_nt_coopmat_v4_f32_f16_f32.spv"
"${GLSLC}" "${FLAGS_V13[@]}" -DFUSED_EPILOGUE -DTRANSPOSE_B=0 -DC_F16 "${DIR}/matmul_coopmat_f16.comp" -o "${DIR}/matmul_ep_coopmat_f16.spv"
"${GLSLC}" "${FLAGS_V13[@]}" -DFUSED_EPILOGUE -DTRANSPOSE_B=1 -DC_F16 "${DIR}/matmul_coopmat_f16.comp" -o "${DIR}/matmul_nt_ep_coopmat_f16.spv"
"${GLSLC}" "${FLAGS_V13[@]}" -DFUSED_EPILOGUE -DTRANSPOSE_B=0 "${DIR}/matmul_coopmat_f16.comp" -o "${DIR}/matmul_ep_coopmat_f16_f32.spv"
"${GLSLC}" "${FLAGS_V13[@]}" -DFUSED_EPILOGUE -DTRANSPOSE_B=1 "${DIR}/matmul_coopmat_f16.comp" -o "${DIR}/matmul_nt_ep_coopmat_f16_f32.spv"
"${GLSLC}" "${FLAGS_V13[@]}" -DFUSED_EPILOGUE -DTRANSPOSE_B=0 -DA_F32 "${DIR}/matmul_coopmat_f16.comp" -o "${DIR}/matmul_ep_coopmat_f32_f16_f32.spv"
"${GLSLC}" "${FLAGS_V13[@]}" -DFUSED_EPILOGUE -DTRANSPOSE_B=1 -DA_F32 "${DIR}/matmul_coopmat_f16.comp" -o "${DIR}/matmul_nt_ep_coopmat_f32_f16_f32.spv"
"${GLSLC}" "${FLAGS_V13[@]}" -DFUSED_EPILOGUE -DTRANSPOSE_B=0 -DC_F16 "${DIR}/matmul_coopmat_v4.comp" -o "${DIR}/matmul_ep_coopmat_v4_f16.spv"
"${GLSLC}" "${FLAGS_V13[@]}" -DFUSED_EPILOGUE -DTRANSPOSE_B=1 -DC_F16 "${DIR}/matmul_coopmat_v4.comp" -o "${DIR}/matmul_nt_ep_coopmat_v4_f16.spv"
"${GLSLC}" "${FLAGS_V13[@]}" -DFUSED_EPILOGUE -DTRANSPOSE_B=0 "${DIR}/matmul_coopmat_v4.comp" -o "${DIR}/matmul_ep_coopmat_v4_f16_f32.spv"
"${GLSLC}" "${FLAGS_V13[@]}" -DFUSED_EPILOGUE -DTRANSPOSE_B=1 "${DIR}/matmul_coopmat_v4.comp" -o "${DIR}/matmul_nt_ep_coopmat_v4_f16_f32.spv"
"${GLSLC}" "${FLAGS_V13[@]}" -DFUSED_EPILOGUE -DTRANSPOSE_B=0 -DA_F32 "${DIR}/matmul_coopmat_v4.comp" -o "${DIR}/matmul_ep_coopmat_v4_f32_f16_f32.spv"
"${GLSLC}" "${FLAGS_V13[@]}" -DFUSED_EPILOGUE -DTRANSPOSE_B=1 -DA_F32 "${DIR}/matmul_coopmat_v4.comp" -o "${DIR}/matmul_nt_ep_coopmat_v4_f32_f16_f32.spv"
"${GLSLC}" "${FLAGS_V13[@]}" "${DIR}/batched_matmul_coopmat_f16.comp" -o "${DIR}/batched_matmul_coopmat_f16.spv"
"${GLSLC}" "${FLAGS_V13[@]}" -DC_F32 "${DIR}/batched_matmul_coopmat_f16.comp" -o "${DIR}/batched_matmul_coopmat_f16_f32.spv"
"${GLSLC}" "${FLAGS_V13[@]}" -DA_F32 -DC_F32 "${DIR}/batched_matmul_coopmat_f16.comp" -o "${DIR}/batched_matmul_coopmat_f32_f16_f32.spv"
"${GLSLC}" "${FLAGS_V13[@]}" -DTRANSPOSE_B=0 "${DIR}/batched_matmul_coopmat_v4.comp" -o "${DIR}/batched_matmul_coopmat_v4_f16.spv"
"${GLSLC}" "${FLAGS_V13[@]}" -DTRANSPOSE_B=1 "${DIR}/batched_matmul_coopmat_v4.comp" -o "${DIR}/batched_matmul_nt_coopmat_v4_f16.spv"
"${GLSLC}" "${FLAGS_V13[@]}" -DTRANSPOSE_B=0 -DC_F32 "${DIR}/batched_matmul_coopmat_v4.comp" -o "${DIR}/batched_matmul_coopmat_v4_f16_f32.spv"
"${GLSLC}" "${FLAGS_V13[@]}" -DTRANSPOSE_B=1 -DC_F32 "${DIR}/batched_matmul_coopmat_v4.comp" -o "${DIR}/batched_matmul_nt_coopmat_v4_f16_f32.spv"
"${GLSLC}" "${FLAGS_V13[@]}" -DTRANSPOSE_B=0 -DA_F32 -DC_F32 "${DIR}/batched_matmul_coopmat_v4.comp" -o "${DIR}/batched_matmul_coopmat_v4_f32_f16_f32.spv"
"${GLSLC}" "${FLAGS_V13[@]}" -DTRANSPOSE_B=1 -DA_F32 -DC_F32 "${DIR}/batched_matmul_coopmat_v4.comp" -o "${DIR}/batched_matmul_nt_coopmat_v4_f32_f16_f32.spv"
"${GLSLC}" "${FLAGS_V13[@]}" -DOUT_F16 "${DIR}/conv2d_gemm_coopmat_f16.comp" -o "${DIR}/conv2d_gemm_coopmat_f16.spv"
"${GLSLC}" "${FLAGS_V13[@]}" "${DIR}/conv2d_gemm_coopmat_f16.comp" -o "${DIR}/conv2d_gemm_coopmat_f16_out_f32.spv"
"${GLSLC}" "${FLAGS_V13[@]}" -DIN_F32 "${DIR}/conv2d_gemm_coopmat_f16.comp" -o "${DIR}/conv2d_gemm_coopmat_f32_f16_f32.spv"
"${GLSLC}" "${FLAGS_V13[@]}" -DMAX_D=32 "${DIR}/sdpa_coopmat_f16.comp" -o "${DIR}/sdpa_coopmat_d32_f16.spv"
"${GLSLC}" "${FLAGS_V13[@]}" -DMAX_D=64 "${DIR}/sdpa_coopmat_f16.comp" -o "${DIR}/sdpa_coopmat_d64_f16.spv"
"${GLSLC}" "${FLAGS_V13[@]}" -DMAX_D=128 "${DIR}/sdpa_coopmat_f16.comp" -o "${DIR}/sdpa_coopmat_f16.spv"

if command -v spirv-val >/dev/null 2>&1; then
  for spv in "${DIR}"/*.spv; do
    case "$(basename "${spv}")" in
      *_coopmat_*.spv)
        spirv-val --target-env vulkan1.3 "${spv}"
        ;;
      *)
        spirv-val --target-env vulkan1.2 "${spv}"
        ;;
    esac
  done
fi

ls -lh "${DIR}"/*.spv
