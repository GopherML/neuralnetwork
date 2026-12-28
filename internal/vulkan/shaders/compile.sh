#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GLSLC="${GLSLC:-$(command -v glslc || echo /opt/homebrew/bin/glslc)}"
FLAGS=(--target-env=vulkan1.2 -O)

"${GLSLC}" "${FLAGS[@]}" "${DIR}/fill_f32.comp" -o "${DIR}/fill_f32.spv"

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
done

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
done

"${GLSLC}" "${FLAGS[@]}" -DTRANSPOSE_B=0 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_f32.spv"
"${GLSLC}" "${FLAGS[@]}" -DTRANSPOSE_B=1 "${DIR}/matmul_f32.comp" -o "${DIR}/matmul_nt_f32.spv"

ls -lh "${DIR}"/*.spv
