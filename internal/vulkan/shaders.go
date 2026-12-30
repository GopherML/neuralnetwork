//go:build cgo && vulkan && !purego && (linux || darwin)

package vulkan

import "embed"

//go:generate bash shaders/compile.sh

//go:embed shaders/*.spv
var shaderFS embed.FS

type shaderSpec struct {
	file             string
	bindings         uint32
	needs16Bit       bool
	needsCoopMatFP16 bool
}

var shaderSpecs = [opCount]shaderSpec{
	// Fill
	OpFill:    {file: "shaders/fill_f32.spv", bindings: 1},
	OpFillF16: {file: "shaders/fill_f16.spv", bindings: 1, needs16Bit: true},

	// Binary elementwise (FP32)
	OpAdd:    {file: "shaders/add_f32.spv", bindings: 3},
	OpSub:    {file: "shaders/sub_f32.spv", bindings: 3},
	OpMul:    {file: "shaders/mul_f32.spv", bindings: 3},
	OpDiv:    {file: "shaders/div_f32.spv", bindings: 3},
	OpSwiGLU: {file: "shaders/swiglu_f32.spv", bindings: 3},

	// Binary elementwise (FP16)
	OpAddF16:     {file: "shaders/add_f16.spv", bindings: 3, needs16Bit: true},
	OpAddF16Vec4: {file: "shaders/add_f16_v4.spv", bindings: 3},
	OpSubF16:     {file: "shaders/sub_f16.spv", bindings: 3, needs16Bit: true},
	OpMulF16:     {file: "shaders/mul_f16.spv", bindings: 3, needs16Bit: true},
	OpMulF16Vec4: {file: "shaders/mul_f16_v4.spv", bindings: 3},
	OpDivF16:     {file: "shaders/div_f16.spv", bindings: 3, needs16Bit: true},
	OpSwiGLUF16:  {file: "shaders/swiglu_f16.spv", bindings: 3, needs16Bit: true},

	// Unary elementwise (FP32)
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

	// Unary elementwise (FP16)
	OpReLUF16:         {file: "shaders/relu_f16.spv", bindings: 2, needs16Bit: true},
	OpSigmoidF16:      {file: "shaders/sigmoid_f16.spv", bindings: 2, needs16Bit: true},
	OpGELUF16:         {file: "shaders/gelu_f16.spv", bindings: 2, needs16Bit: true},
	OpGELUF16Vec4:     {file: "shaders/gelu_f16_v4.spv", bindings: 2},
	OpGELUTanhF16:     {file: "shaders/gelu_tanh_f16.spv", bindings: 2, needs16Bit: true},
	OpGELUTanhF16Vec4: {file: "shaders/gelu_tanh_f16_v4.spv", bindings: 2},
	OpErfF16:          {file: "shaders/erf_f16.spv", bindings: 2, needs16Bit: true},
	OpErfF16Vec4:      {file: "shaders/erf_f16_v4.spv", bindings: 2},
	OpExpF16:          {file: "shaders/exp_f16.spv", bindings: 2, needs16Bit: true},
	OpSqrtF16:         {file: "shaders/sqrt_f16.spv", bindings: 2, needs16Bit: true},
	OpSiLUF16:         {file: "shaders/silu_f16.spv", bindings: 2, needs16Bit: true},
	OpTanhF16:         {file: "shaders/tanh_f16.spv", bindings: 2, needs16Bit: true},
	OpAbsF16:          {file: "shaders/abs_f16.spv", bindings: 2, needs16Bit: true},
	OpSinF16:          {file: "shaders/sin_f16.spv", bindings: 2, needs16Bit: true},
	OpCosF16:          {file: "shaders/cos_f16.spv", bindings: 2, needs16Bit: true},

	// MatMul (2D, 64x64 large tile)
	OpMatMul:          {file: "shaders/matmul_f32.spv", bindings: 3},
	OpMatMulNT:        {file: "shaders/matmul_nt_f32.spv", bindings: 3},
	OpMatMulF16:       {file: "shaders/matmul_f16.spv", bindings: 3, needs16Bit: true},
	OpMatMulNTF16:     {file: "shaders/matmul_nt_f16.spv", bindings: 3, needs16Bit: true},
	OpMatMulF16F32:    {file: "shaders/matmul_f16_f32.spv", bindings: 3, needs16Bit: true},
	OpMatMulNTF16F32:  {file: "shaders/matmul_nt_f16_f32.spv", bindings: 3, needs16Bit: true},
	OpMatMulF32F16:    {file: "shaders/matmul_f32_f16.spv", bindings: 3, needs16Bit: true},
	OpMatMulNTF32F16:  {file: "shaders/matmul_nt_f32_f16.spv", bindings: 3, needs16Bit: true},
	OpMatMulF32BF16:   {file: "shaders/matmul_f32_bf16.spv", bindings: 3, needs16Bit: true},
	OpMatMulNTF32BF16: {file: "shaders/matmul_nt_f32_bf16.spv", bindings: 3, needs16Bit: true},

	// MatMul (2D, 32x32 compact tile)
	OpMatMul32:          {file: "shaders/matmul_32_f32.spv", bindings: 3},
	OpMatMulNT32:        {file: "shaders/matmul_nt_32_f32.spv", bindings: 3},
	OpMatMul32F16:       {file: "shaders/matmul_32_f16.spv", bindings: 3, needs16Bit: true},
	OpMatMulNT32F16:     {file: "shaders/matmul_nt_32_f16.spv", bindings: 3, needs16Bit: true},
	OpMatMul32F16F32:    {file: "shaders/matmul_32_f16_f32.spv", bindings: 3, needs16Bit: true},
	OpMatMulNT32F16F32:  {file: "shaders/matmul_nt_32_f16_f32.spv", bindings: 3, needs16Bit: true},
	OpMatMul32F32F16:    {file: "shaders/matmul_32_f32_f16.spv", bindings: 3, needs16Bit: true},
	OpMatMulNT32F32F16:  {file: "shaders/matmul_nt_32_f32_f16.spv", bindings: 3, needs16Bit: true},
	OpMatMul32F32BF16:   {file: "shaders/matmul_32_f32_bf16.spv", bindings: 3, needs16Bit: true},
	OpMatMulNT32F32BF16: {file: "shaders/matmul_nt_32_f32_bf16.spv", bindings: 3, needs16Bit: true},

	// MatMulLeftTranspose (64x64 large tile + 32x32 compact tile)
	OpMatMulLTF32:       {file: "shaders/matmul_lt_f32.spv", bindings: 3},
	OpMatMulLTF32F16:    {file: "shaders/matmul_lt_f32_f16.spv", bindings: 3, needs16Bit: true},
	OpMatMulLTF32BF16:   {file: "shaders/matmul_lt_f32_bf16.spv", bindings: 3, needs16Bit: true},
	OpMatMulLTF16:       {file: "shaders/matmul_lt_f16.spv", bindings: 3, needs16Bit: true},
	OpMatMulLT32F32:     {file: "shaders/matmul_lt_32_f32.spv", bindings: 3},
	OpMatMulLT32F32F16:  {file: "shaders/matmul_lt_32_f32_f16.spv", bindings: 3, needs16Bit: true},
	OpMatMulLT32F32BF16: {file: "shaders/matmul_lt_32_f32_bf16.spv", bindings: 3, needs16Bit: true},
	OpMatMulLT32F16:     {file: "shaders/matmul_lt_32_f16.spv", bindings: 3, needs16Bit: true},

	// BatchedMatMul (64x64 large tile + 32x32 compact tile)
	OpBatchedMatMulF32:       {file: "shaders/batched_matmul_f32.spv", bindings: 3},
	OpBatchedMatMulF16:       {file: "shaders/batched_matmul_f16.spv", bindings: 3, needs16Bit: true},
	OpBatchedMatMulF32F16:    {file: "shaders/batched_matmul_f32_f16.spv", bindings: 3, needs16Bit: true},
	OpBatchedMatMulF32BF16:   {file: "shaders/batched_matmul_f32_bf16.spv", bindings: 3, needs16Bit: true},
	OpBatchedMatMul32F32:     {file: "shaders/batched_matmul_32_f32.spv", bindings: 3},
	OpBatchedMatMul32F16:     {file: "shaders/batched_matmul_32_f16.spv", bindings: 3, needs16Bit: true},
	OpBatchedMatMul32F32F16:  {file: "shaders/batched_matmul_32_f32_f16.spv", bindings: 3, needs16Bit: true},
	OpBatchedMatMul32F32BF16: {file: "shaders/batched_matmul_32_f32_bf16.spv", bindings: 3, needs16Bit: true},

	// Transpose
	OpTranspose2DU32:      {file: "shaders/transpose_2d_u32.spv", bindings: 2},
	OpTranspose2DU16:      {file: "shaders/transpose_2d_u16.spv", bindings: 2, needs16Bit: true},
	OpTransposeVec4:       {file: "shaders/transpose_vec4.spv", bindings: 2},
	OpTransposeGeneralU32: {file: "shaders/transpose_general_u32.spv", bindings: 2},
	OpTransposeGeneralU16: {file: "shaders/transpose_general_u16.spv", bindings: 2, needs16Bit: true},

	// LayerNorm & LayerNormChannelFirst
	OpLayerNormF32:        {file: "shaders/layernorm_f32.spv", bindings: 4},
	OpLayerNormF32Mixed:   {file: "shaders/layernorm_f32_mixed.spv", bindings: 4, needs16Bit: true},
	OpLayerNormF16:        {file: "shaders/layernorm_f16.spv", bindings: 4, needs16Bit: true},
	OpLayerNormVec4F32:    {file: "shaders/layernorm_vec4_f32.spv", bindings: 4},
	OpLayerNormVec4F16:    {file: "shaders/layernorm_vec4_f16.spv", bindings: 4},
	OpLayerNormCFF32:      {file: "shaders/layernorm_cf_f32.spv", bindings: 4},
	OpLayerNormCFF32Mixed: {file: "shaders/layernorm_cf_f32_mixed.spv", bindings: 4, needs16Bit: true},
	OpLayerNormCFF16:      {file: "shaders/layernorm_cf_f16.spv", bindings: 4, needs16Bit: true},

	// Softmax
	OpSoftmaxLastF32:    {file: "shaders/softmax_last_f32.spv", bindings: 2},
	OpSoftmaxLastF16:    {file: "shaders/softmax_last_f16.spv", bindings: 2, needs16Bit: true},
	OpSoftmaxStridedF32: {file: "shaders/softmax_strided_f32.spv", bindings: 2},
	OpSoftmaxStridedF16: {file: "shaders/softmax_strided_f16.spv", bindings: 2, needs16Bit: true},

	// SDPA & AttentionMath & KVAppend
	OpSDPAF32:            {file: "shaders/sdpa_f32.spv", bindings: 5},
	OpSDPAF16:            {file: "shaders/sdpa_f16.spv", bindings: 5, needs16Bit: true},
	OpSDPA32F32:          {file: "shaders/sdpa_br32_f32.spv", bindings: 5},
	OpSDPA32D32F32:       {file: "shaders/sdpa_br32_d32_f32.spv", bindings: 5},
	OpSDPA32F16:          {file: "shaders/sdpa_br32_f16.spv", bindings: 5, needs16Bit: true},
	OpRMSNormF32:         {file: "shaders/rmsnorm_f32.spv", bindings: 3},
	OpRMSNormW16:         {file: "shaders/rmsnorm_w16.spv", bindings: 3, needs16Bit: true},
	OpRotatePairsF32:     {file: "shaders/rotate_pairs_f32.spv", bindings: 4},
	OpCausalAttentionF32: {file: "shaders/causal_attention_f32.spv", bindings: 3},
	OpCausalAttentionF16: {file: "shaders/causal_attention_f16.spv", bindings: 3, needs16Bit: true},
	OpKVAppendF32:        {file: "shaders/kv_append_f32.spv", bindings: 3},
	OpKVAppendF16:        {file: "shaders/kv_append_f16.spv", bindings: 3, needs16Bit: true},

	// Broadcast, LogicalNot, AddRowVector, Scale, Concat, SliceAxis, Clip, Where, Cast
	OpBroadcastF32:        {file: "shaders/broadcast_f32.spv", bindings: 3},
	OpBroadcastF16:        {file: "shaders/broadcast_f16.spv", bindings: 3, needs16Bit: true},
	OpBroadcastRowVec4F32: {file: "shaders/broadcast_row_vec4_f32.spv", bindings: 3},
	OpBroadcastRowVec4F16: {file: "shaders/broadcast_row_vec4_f16.spv", bindings: 3},
	OpBroadcastCmpF32I32:  {file: "shaders/broadcast_cmp_f32_i32.spv", bindings: 3},
	OpBroadcastCmpF16I32:  {file: "shaders/broadcast_cmp_f16_i32.spv", bindings: 3, needs16Bit: true},
	OpBroadcastI32:        {file: "shaders/broadcast_i32.spv", bindings: 3},
	OpLogicalNotI32:       {file: "shaders/logical_not_i32.spv", bindings: 2},
	OpAddRowVectorF32:     {file: "shaders/add_row_vector_f32.spv", bindings: 2},
	OpAddRowVectorF16:     {file: "shaders/add_row_vector_f16.spv", bindings: 2, needs16Bit: true},
	OpAddRowVectorVec4F32: {file: "shaders/add_row_vector_vec4_f32.spv", bindings: 2},
	OpAddRowVectorVec4F16: {file: "shaders/add_row_vector_vec4_f16.spv", bindings: 2},
	OpScaleF32:            {file: "shaders/scale_f32.spv", bindings: 2},
	OpScaleF16:            {file: "shaders/scale_f16.spv", bindings: 2, needs16Bit: true},
	OpConcatU32:           {file: "shaders/concat_u32.spv", bindings: 2},
	OpConcatU16:           {file: "shaders/concat_u16.spv", bindings: 2, needs16Bit: true},
	OpSliceAxisU32:        {file: "shaders/slice_axis_u32.spv", bindings: 2},
	OpSliceAxisU16:        {file: "shaders/slice_axis_u16.spv", bindings: 2, needs16Bit: true},
	OpClipF32:             {file: "shaders/clip_f32.spv", bindings: 2},
	OpClipF16:             {file: "shaders/clip_f16.spv", bindings: 2, needs16Bit: true},
	OpWhereF32:            {file: "shaders/where_f32.spv", bindings: 4},
	OpWhereF16:            {file: "shaders/where_f16.spv", bindings: 4, needs16Bit: true},
	OpWhereCondI32F32:     {file: "shaders/where_cond_i32_f32.spv", bindings: 4},
	OpWhereCondI32F16:     {file: "shaders/where_cond_i32_f16.spv", bindings: 4, needs16Bit: true},
	OpWhereI32:            {file: "shaders/where_i32.spv", bindings: 4},
	OpCastF32ToF16:        {file: "shaders/cast_f32_to_f16.spv", bindings: 2, needs16Bit: true},
	OpCastF16ToF32:        {file: "shaders/cast_f16_to_f32.spv", bindings: 2, needs16Bit: true},
	OpCastF32ToBF16:       {file: "shaders/cast_f32_to_bf16.spv", bindings: 2, needs16Bit: true},
	OpCastBF16ToF32:       {file: "shaders/cast_bf16_to_f32.spv", bindings: 2, needs16Bit: true},
	OpCastF16ToBF16:       {file: "shaders/cast_f16_to_bf16.spv", bindings: 2, needs16Bit: true},
	OpCastBF16ToF16:       {file: "shaders/cast_bf16_to_f16.spv", bindings: 2, needs16Bit: true},
	OpCastI32ToF32:        {file: "shaders/cast_i32_to_f32.spv", bindings: 2},
	OpCastF32ToI32:        {file: "shaders/cast_f32_to_i32.spv", bindings: 2},
	OpCastI32ToF16:        {file: "shaders/cast_i32_to_f16.spv", bindings: 2, needs16Bit: true},
	OpCastF16ToI32:        {file: "shaders/cast_f16_to_i32.spv", bindings: 2, needs16Bit: true},

	// Wave V2-B: Vision & Convolution Suite
	OpConv2DGemmF32:         {file: "shaders/conv2d_gemm_f32.spv", bindings: 4},
	OpConv2DGemmF32Mixed:    {file: "shaders/conv2d_gemm_f32_mixed.spv", bindings: 4, needs16Bit: true},
	OpConv2DGemmF16:         {file: "shaders/conv2d_gemm_f16.spv", bindings: 4, needs16Bit: true},
	OpConv2DGemmF16OutF32:   {file: "shaders/conv2d_gemm_f16_out_f32.spv", bindings: 4, needs16Bit: true},
	OpConv2DDirectF32:       {file: "shaders/conv2d_direct_f32.spv", bindings: 4},
	OpConv2DDirectF32Mixed:  {file: "shaders/conv2d_direct_f32_mixed.spv", bindings: 4, needs16Bit: true},
	OpConv2DDirectF16:       {file: "shaders/conv2d_direct_f16.spv", bindings: 4, needs16Bit: true},
	OpConv2DDirectF16OutF32: {file: "shaders/conv2d_direct_f16_out_f32.spv", bindings: 4, needs16Bit: true},
	OpConvTranspose2DF32:    {file: "shaders/conv_transpose2d_f32.spv", bindings: 4},
	OpConvTranspose2DF16:    {file: "shaders/conv_transpose2d_f16.spv", bindings: 4, needs16Bit: true},
	OpMaxPool2DF32:          {file: "shaders/max_pool2d_f32.spv", bindings: 2},
	OpMaxPool2DF16:          {file: "shaders/max_pool2d_f16.spv", bindings: 2, needs16Bit: true},
	OpAvgPool2DF32:          {file: "shaders/avg_pool2d_f32.spv", bindings: 2},
	OpAvgPool2DF16:          {file: "shaders/avg_pool2d_f16.spv", bindings: 2, needs16Bit: true},
	OpBatchNormF32:          {file: "shaders/batchnorm_f32.spv", bindings: 6},
	OpBatchNormF16:          {file: "shaders/batchnorm_f16.spv", bindings: 6, needs16Bit: true},
	OpResizeNearest2DU32:    {file: "shaders/resize_nearest2d_u32.spv", bindings: 2},
	OpResizeNearest2DU16:    {file: "shaders/resize_nearest2d_u16.spv", bindings: 2, needs16Bit: true},
	OpResizeBilinear2DF32:   {file: "shaders/resize_bilinear2d_f32.spv", bindings: 2},
	OpResizeBilinear2DF16:   {file: "shaders/resize_bilinear2d_f16.spv", bindings: 2, needs16Bit: true},
	OpResizeBicubic2DF32:    {file: "shaders/resize_bicubic2d_f32.spv", bindings: 2},
	OpResizeBicubic2DF16:    {file: "shaders/resize_bicubic2d_f16.spv", bindings: 2, needs16Bit: true},
	OpPadU32:                {file: "shaders/pad_u32.spv", bindings: 2},
	OpPadU16:                {file: "shaders/pad_u16.spv", bindings: 2, needs16Bit: true},
	OpLeakyReLUF32:          {file: "shaders/leaky_relu_f32.spv", bindings: 2},
	OpLeakyReLUF16:          {file: "shaders/leaky_relu_f16.spv", bindings: 2, needs16Bit: true},

	// Wave V2-C: RF-DETR Deformable Decoder & Proposal Kernels
	OpGridSample2DF32:        {file: "shaders/grid_sample2d_f32.spv", bindings: 3},
	OpGridSample2DF16:        {file: "shaders/grid_sample2d_f16.spv", bindings: 3, needs16Bit: true},
	OpTopKStreamF32:          {file: "shaders/topk_stream_f32.spv", bindings: 3},
	OpTopKStreamF16:          {file: "shaders/topk_stream_f16.spv", bindings: 3, needs16Bit: true},
	OpTopKFullF32:            {file: "shaders/topk_full_f32.spv", bindings: 3},
	OpTopKFullF16:            {file: "shaders/topk_full_f16.spv", bindings: 3, needs16Bit: true},
	OpTopKGlobalInitF32:      {file: "shaders/topk_global_init_f32.spv", bindings: 2},
	OpTopKGlobalInitF16:      {file: "shaders/topk_global_init_f16.spv", bindings: 2, needs16Bit: true},
	OpTopKGlobalStep:         {file: "shaders/topk_global_step.spv", bindings: 1},
	OpTopKGlobalMerge:        {file: "shaders/topk_global_merge.spv", bindings: 1},
	OpTopKGlobalExtractF32:   {file: "shaders/topk_global_extract_f32.spv", bindings: 3},
	OpTopKGlobalExtractF16:   {file: "shaders/topk_global_extract_f16.spv", bindings: 3, needs16Bit: true},
	OpGatherElements3DU32:    {file: "shaders/gather_elements_3d_u32.spv", bindings: 3},
	OpGatherElements3DU16:    {file: "shaders/gather_elements_3d_u16.spv", bindings: 3, needs16Bit: true},
	OpGatherElementsNDU32:    {file: "shaders/gather_elements_nd_u32.spv", bindings: 3},
	OpGatherElementsNDU16:    {file: "shaders/gather_elements_nd_u16.spv", bindings: 3, needs16Bit: true},
	OpGatherRowsU32:          {file: "shaders/gather_rows_u32.spv", bindings: 3},
	OpGatherRowsU16:          {file: "shaders/gather_rows_u16.spv", bindings: 3, needs16Bit: true},
	OpGatherRowsF16ToF32:     {file: "shaders/gather_rows_f16_to_f32.spv", bindings: 3, needs16Bit: true},
	OpGatherRowsBF16ToF32:    {file: "shaders/gather_rows_bf16_to_f32.spv", bindings: 3, needs16Bit: true},
	OpTileU32:                {file: "shaders/tile_u32.spv", bindings: 2},
	OpTileU16:                {file: "shaders/tile_u16.spv", bindings: 2, needs16Bit: true},
	OpReduceSumLastF32:       {file: "shaders/reduce_sum_last_f32.spv", bindings: 2},
	OpReduceSumLastF16:       {file: "shaders/reduce_sum_last_f16.spv", bindings: 2, needs16Bit: true},
	OpReduceSumLastI32:       {file: "shaders/reduce_sum_last_i32.spv", bindings: 2},
	OpReduceSumStridedF32:    {file: "shaders/reduce_sum_strided_f32.spv", bindings: 2},
	OpReduceSumStridedF16:    {file: "shaders/reduce_sum_strided_f16.spv", bindings: 2, needs16Bit: true},
	OpReduceSumStridedI32:    {file: "shaders/reduce_sum_strided_i32.spv", bindings: 2},
	OpReduceMinMaxLastF32:    {file: "shaders/reduce_minmax_last_f32.spv", bindings: 2},
	OpReduceMinMaxLastF16:    {file: "shaders/reduce_minmax_last_f16.spv", bindings: 2, needs16Bit: true},
	OpReduceMinMaxStridedF32: {file: "shaders/reduce_minmax_strided_f32.spv", bindings: 2},
	OpReduceMinMaxStridedF16: {file: "shaders/reduce_minmax_strided_f16.spv", bindings: 2, needs16Bit: true},
	OpArgMaxF32:              {file: "shaders/argmax_f32.spv", bindings: 2},
	OpArgMaxF16:              {file: "shaders/argmax_f16.spv", bindings: 2, needs16Bit: true},
	OpSwiGLUSplitF32:         {file: "shaders/swiglu_split_f32.spv", bindings: 2},
	OpSwiGLUSplitF16:         {file: "shaders/swiglu_split_f16.spv", bindings: 2, needs16Bit: true},

	// Wave V4: QuantizeDequantize & DynamicQuantize
	OpQuantizeDequantizeF32:   {file: "shaders/quantize_dequantize_f32.spv", bindings: 2},
	OpQuantizeDequantizeF16:   {file: "shaders/quantize_dequantize_f16.spv", bindings: 2, needs16Bit: true},
	OpDynamicQuantizeReduce1:  {file: "shaders/dynamic_quantize_reduce1.spv", bindings: 3},
	OpDynamicQuantizeReduce2:  {file: "shaders/dynamic_quantize_reduce2.spv", bindings: 2},
	OpDynamicQuantizeApplyF32: {file: "shaders/dynamic_quantize_apply_f32.spv", bindings: 3},
	OpDynamicQuantizeApplyF16: {file: "shaders/dynamic_quantize_apply_f16.spv", bindings: 3, needs16Bit: true},

	// Wave V3 Tier-B: VK_KHR_cooperative_matrix FP16->FP32 Tensor Core Kernels
	OpMatMulCoopMatF16:              {file: "shaders/matmul_coopmat_f16.spv", bindings: 3, needs16Bit: true, needsCoopMatFP16: true},
	OpMatMulNTCoopMatF16:            {file: "shaders/matmul_nt_coopmat_f16.spv", bindings: 3, needs16Bit: true, needsCoopMatFP16: true},
	OpMatMulCoopMatF16F32:           {file: "shaders/matmul_coopmat_f16_f32.spv", bindings: 3, needs16Bit: true, needsCoopMatFP16: true},
	OpMatMulNTCoopMatF16F32:         {file: "shaders/matmul_nt_coopmat_f16_f32.spv", bindings: 3, needs16Bit: true, needsCoopMatFP16: true},
	OpMatMulCoopMatF32F16F32:        {file: "shaders/matmul_coopmat_f32_f16_f32.spv", bindings: 3, needs16Bit: true, needsCoopMatFP16: true},
	OpMatMulNTCoopMatF32F16F32:      {file: "shaders/matmul_nt_coopmat_f32_f16_f32.spv", bindings: 3, needs16Bit: true, needsCoopMatFP16: true},
	OpBatchedMatMulCoopMatF16:       {file: "shaders/batched_matmul_coopmat_f16.spv", bindings: 3, needs16Bit: true, needsCoopMatFP16: true},
	OpBatchedMatMulCoopMatF16F32:    {file: "shaders/batched_matmul_coopmat_f16_f32.spv", bindings: 3, needs16Bit: true, needsCoopMatFP16: true},
	OpBatchedMatMulCoopMatF32F16F32: {file: "shaders/batched_matmul_coopmat_f32_f16_f32.spv", bindings: 3, needs16Bit: true, needsCoopMatFP16: true},
	OpConv2DGemmCoopMatF16:          {file: "shaders/conv2d_gemm_coopmat_f16.spv", bindings: 4, needs16Bit: true, needsCoopMatFP16: true},
	OpConv2DGemmCoopMatF16OutF32:    {file: "shaders/conv2d_gemm_coopmat_f16_out_f32.spv", bindings: 4, needs16Bit: true, needsCoopMatFP16: true},
	OpSDPACoopMatF16:                {file: "shaders/sdpa_coopmat_f16.spv", bindings: 5, needs16Bit: true, needsCoopMatFP16: true},
}
