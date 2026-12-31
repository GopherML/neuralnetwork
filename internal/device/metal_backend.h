#ifndef NN_INTERNAL_DEVICE_METAL_BACKEND_H
#define NN_INTERNAL_DEVICE_METAL_BACKEND_H

#include <stdint.h>

enum {
	NNMetalStatusError = -1,
	NNMetalStatusUnavailable = 0,
	NNMetalStatusSuccess = 1,
};

typedef void *NNMetalBuffer;
typedef void *NNMetalScope;

typedef struct {
	uint32_t leftRows;
	uint32_t leftCols;
	uint32_t rightRows;
	uint32_t rightCols;
	uint32_t resultRows;
	uint32_t resultCols;
	uint32_t variant;
} NNMetalMatMulDimensions;

typedef struct {
	uint64_t liveBuffers;
	uint64_t liveBufferBytes;
	uint64_t peakBuffers;
	uint64_t peakBufferBytes;
	uint64_t liveScopes;
	uint64_t peakScopes;
	uint64_t createdBuffers;
	uint64_t releasedBuffers;
	uint64_t createdScopes;
	uint64_t releasedScopes;
	uint64_t submittedCommands;
	uint64_t completedCommands;
} NNMetalResourceSnapshot;

int nn_metal_runtime_available(void);
uint64_t nn_metal_max_buffer_length(void);
uint64_t nn_metal_device_name(char *buf, uint64_t cap);
int nn_metal_has_unified_memory(void);
uint32_t nn_metal_max_threadgroup_memory_length(void);
NNMetalBuffer nn_metal_buffer_new(uint64_t bytes);
int nn_metal_buffer_upload(NNMetalBuffer buffer, const float *values, uint64_t count);
int nn_metal_buffer_download(NNMetalBuffer buffer, float *values, uint64_t count);
int nn_metal_buffer_upload_bytes(NNMetalBuffer buffer, const void *values, uint64_t bytes);
int nn_metal_buffer_download_bytes(NNMetalBuffer buffer, void *values, uint64_t bytes);
void nn_metal_buffer_release(NNMetalBuffer buffer);
NNMetalScope nn_metal_scope_new(void);
int nn_metal_scope_encode_copy(
	NNMetalScope scope,
	NNMetalBuffer source,
	NNMetalBuffer destination,
	uint64_t bytes
);
int nn_metal_scope_encode_gather_rows(
	NNMetalScope scope,
	NNMetalBuffer source,
	NNMetalBuffer destination,
	uint64_t rowBytes,
	const int64_t *rows,
	uint64_t count
);
int nn_metal_scope_encode_gather_rows_mixed(
	NNMetalScope scope,
	NNMetalBuffer source,
	NNMetalBuffer destination,
	uint64_t columns,
	const int64_t *rows,
	uint64_t count,
	uint32_t sourceDType
);
int nn_metal_scope_encode_fill(
	NNMetalScope scope,
	NNMetalBuffer buffer,
	float value,
	uint64_t count
);
int nn_metal_scope_encode_fill_f16(
	NNMetalScope scope,
	NNMetalBuffer buffer,
	float value,
	uint64_t count
);
int nn_metal_scope_encode_tensor_elementwise(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	uint32_t count,
	uint32_t operation
);
int nn_metal_scope_encode_tensor_elementwise_f16(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	uint32_t count,
	uint32_t operation
);
int nn_metal_scope_encode_tensor_swiglu_split(
	NNMetalScope scope,
	NNMetalBuffer packedGateUp,
	NNMetalBuffer result,
	uint32_t rows,
	uint32_t hiddenDim,
	uint32_t isFloat16
);
int nn_metal_scope_encode_tensor_cast(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	uint32_t count,
	uint32_t srcDType,
	uint32_t dstDType
);
int nn_metal_scope_encode_tensor_clip(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	float minVal,
	float maxVal,
	uint32_t count
);
int nn_metal_scope_encode_tensor_clip_f16(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	float minVal,
	float maxVal,
	uint32_t count
);
int nn_metal_scope_encode_tensor_leaky_relu(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	float alpha,
	uint32_t count
);
int nn_metal_scope_encode_tensor_leaky_relu_f16(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	float alpha,
	uint32_t count
);
int nn_metal_scope_encode_tensor_quantize_dequantize(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	float scale,
	float zeroPoint,
	float qMin,
	float qMax,
	uint32_t count
);
int nn_metal_scope_encode_tensor_quantize_dequantize_f16(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	float scale,
	float zeroPoint,
	float qMin,
	float qMax,
	uint32_t count
);
int nn_metal_scope_encode_tensor_dynamic_quantize(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer shiftedDst,
	NNMetalBuffer scaleOut,
	uint32_t count,
	uint32_t dstFloat16
);
int nn_metal_scope_encode_tensor_softmax(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	uint32_t outer,
	uint32_t axisSize,
	uint32_t inner
);
int nn_metal_scope_encode_tensor_softmax_f16(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	uint32_t outer,
	uint32_t axisSize,
	uint32_t inner
);
int nn_metal_scope_encode_tensor_reduce_sum(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	uint32_t outer,
	uint32_t axisSize,
	uint32_t inner,
	uint32_t isFloat16
);
int nn_metal_scope_encode_tensor_reduce_sum_i32(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	uint32_t outer,
	uint32_t axisSize,
	uint32_t inner
);
int nn_metal_scope_encode_tensor_reduce_minmax(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	uint32_t outer,
	uint32_t axisSize,
	uint32_t inner,
	uint32_t isMin,
	uint32_t isFloat16
);
typedef struct {
	uint32_t batch;
	uint32_t channels;
	uint32_t inH;
	uint32_t inW;
	uint32_t outH;
	uint32_t outW;
	uint32_t mode;
	uint32_t paddingMode;
	uint32_t alignCorners;
} NNMetalGridSample2DParams;
int nn_metal_scope_encode_tensor_grid_sample_2d(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer grid,
	NNMetalBuffer result,
	NNMetalGridSample2DParams params,
	uint32_t isFloat16
);
int nn_metal_scope_encode_tensor_topk(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer valuesOut,
	NNMetalBuffer indicesOut,
	uint32_t outer,
	uint32_t axisSize,
	uint32_t inner,
	uint32_t k,
	uint32_t largest,
	uint32_t isFloat16
);
typedef struct {
	uint32_t rank;
	uint32_t axis;
	uint32_t count;
	uint32_t dataAxisDim;
	uint32_t dataStrides[6];
	uint32_t outStrides[6];
	uint32_t outer;
	uint32_t outAxisDim;
	uint32_t inner;
} NNMetalGatherElementsParams;
int nn_metal_scope_encode_tensor_gather_elements(
	NNMetalScope scope,
	NNMetalBuffer data,
	NNMetalBuffer indices,
	NNMetalBuffer result,
	NNMetalGatherElementsParams params,
	uint32_t matchingNonAxisDims,
	uint32_t elemBytes
);
typedef struct {
	uint32_t rank;
	uint32_t count;
	uint32_t inDims[6];
	uint32_t inStrides[6];
	uint32_t outStrides[6];
} NNMetalTileParams;
int nn_metal_scope_encode_tensor_tile(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	NNMetalTileParams params,
	uint32_t elemBytes
);
typedef struct {
	uint32_t outer;
	uint32_t inAxis;
	uint32_t outAxis;
	uint32_t inner;
	int32_t start;
	int32_t step;
} NNMetalSliceAxisParams;
int nn_metal_scope_encode_tensor_slice_axis(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	NNMetalSliceAxisParams params,
	uint32_t elemBytes
);
typedef struct {
	uint32_t rank;
	uint32_t count;
	uint32_t mode;
	float constantValue;
	uint32_t inDims[6];
	uint32_t outDims[6];
	uint32_t inStrides[6];
	uint32_t outStrides[6];
	int32_t padBegin[6];
} NNMetalPadParams;
int nn_metal_scope_encode_tensor_pad(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	NNMetalPadParams params,
	uint32_t isFloat16
);
typedef struct {
	uint32_t rank;
	uint32_t count;
	uint32_t dims[6];
	uint32_t outStrides[6];
	uint32_t condStrides[6];
	uint32_t xStrides[6];
	uint32_t yStrides[6];
} NNMetalWhereParams;
int nn_metal_scope_encode_tensor_where(
	NNMetalScope scope,
	NNMetalBuffer condition,
	NNMetalBuffer x,
	NNMetalBuffer y,
	NNMetalBuffer result,
	NNMetalWhereParams params,
	uint32_t isFloat16
);
int nn_metal_scope_encode_tensor_where_typed(
	NNMetalScope scope,
	NNMetalBuffer condition,
	NNMetalBuffer x,
	NNMetalBuffer y,
	NNMetalBuffer result,
	NNMetalWhereParams params,
	uint32_t dataDType,
	uint32_t condInt32
);
int nn_metal_scope_encode_tensor_layernorm(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer weight,
	NNMetalBuffer bias,
	NNMetalBuffer result,
	uint32_t rows,
	uint32_t width,
	float epsilon,
	uint32_t weightDType,
	uint32_t biasDType
);
int nn_metal_scope_encode_tensor_layernorm_f16(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer weight,
	NNMetalBuffer bias,
	NNMetalBuffer result,
	uint32_t rows,
	uint32_t width,
	float epsilon,
	uint32_t weightDType,
	uint32_t biasDType
);
int nn_metal_scope_encode_tensor_layernorm_channel_first(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer weight,
	NNMetalBuffer bias,
	NNMetalBuffer result,
	uint32_t batch,
	uint32_t channels,
	uint32_t spatial,
	float epsilon,
	uint32_t weightDType,
	uint32_t biasDType,
	uint32_t isFloat16
);
int nn_metal_scope_encode_tensor_add_rmsnorm(
	NNMetalScope scope,
	NNMetalBuffer residualOut,
	NNMetalBuffer normOut,
	NNMetalBuffer residual,
	NNMetalBuffer x,
	NNMetalBuffer weight,
	uint32_t rows,
	uint32_t width,
	float epsilon,
	uint32_t weightDType,
	uint32_t isFloat16
);
int nn_metal_scope_encode_tensor_argmax(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	uint32_t rows,
	uint32_t cols,
	uint32_t isFloat16
);
int nn_metal_scope_encode_tensor_batchnorm(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer scale,
	NNMetalBuffer bias,
	NNMetalBuffer mean,
	NNMetalBuffer variance,
	NNMetalBuffer result,
	uint32_t batch,
	uint32_t channels,
	uint32_t spatial,
	float epsilon
);
int nn_metal_scope_encode_tensor_batchnorm_f16(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer scale,
	NNMetalBuffer bias,
	NNMetalBuffer mean,
	NNMetalBuffer variance,
	NNMetalBuffer result,
	uint32_t batch,
	uint32_t channels,
	uint32_t spatial,
	float epsilon
);
typedef struct {
	uint32_t channelsTotal;
	uint32_t inH;
	uint32_t inW;
	uint32_t outH;
	uint32_t outW;
	uint32_t kernelH;
	uint32_t kernelW;
	uint32_t strideH;
	uint32_t strideW;
	uint32_t padTop;
	uint32_t padLeft;
	uint32_t dilationH;
	uint32_t dilationW;
	uint32_t countIncludePad;
} NNMetalPool2DParams;
int nn_metal_scope_encode_tensor_pool2d(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	NNMetalPool2DParams params,
	uint32_t average
);
int nn_metal_scope_encode_tensor_pool2d_f16(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	NNMetalPool2DParams params,
	uint32_t average
);
typedef struct {
	uint32_t batch;
	uint32_t inChannels;
	uint32_t inH;
	uint32_t inW;
	uint32_t outChannels;
	uint32_t outH;
	uint32_t outW;
	uint32_t kernelH;
	uint32_t kernelW;
	uint32_t strideH;
	uint32_t strideW;
	uint32_t padTop;
	uint32_t padLeft;
	uint32_t dilationH;
	uint32_t dilationW;
	uint32_t groups;
	uint32_t biasDType;
	uint32_t hasBias;
	uint32_t activation;
} NNMetalConv2DParams;
int nn_metal_scope_encode_tensor_conv2d(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer weights,
	NNMetalBuffer bias,
	NNMetalBuffer result,
	NNMetalConv2DParams params,
	uint32_t weightDType
);
int nn_metal_scope_encode_tensor_conv2d_f16(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer weights,
	NNMetalBuffer bias,
	NNMetalBuffer result,
	NNMetalConv2DParams params,
	uint32_t outFloat32
);
typedef struct {
	uint32_t batch;
	uint32_t inChannels;
	uint32_t inH;
	uint32_t inW;
	uint32_t outChannels;
	uint32_t outH;
	uint32_t outW;
	uint32_t kernelH;
	uint32_t kernelW;
	uint32_t strideH;
	uint32_t strideW;
	uint32_t padTop;
	uint32_t padLeft;
	uint32_t dilationH;
	uint32_t dilationW;
	uint32_t groups;
	uint32_t hasBias;
} NNMetalConvTranspose2DParams;
int nn_metal_scope_encode_tensor_conv_transpose2d(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer weights,
	NNMetalBuffer bias,
	NNMetalBuffer result,
	NNMetalConvTranspose2DParams params,
	uint32_t isFloat16
);
typedef struct {
	uint32_t rank;
	uint32_t count;
	uint32_t dims[6];
	uint32_t outStrides[6];
	uint32_t inStrides[6];
} NNMetalTransposeParams;
int nn_metal_scope_encode_tensor_transpose(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	NNMetalTransposeParams params,
	uint32_t elemBytes
);
int nn_metal_scope_encode_tensor_concat(
	NNMetalScope scope,
	const NNMetalBuffer *inputs,
	const uint32_t *srcAxisLens,
	uint64_t inputCount,
	NNMetalBuffer result,
	uint32_t outer,
	uint32_t dstAxisLen,
	uint32_t inner,
	uint32_t elemBytes
);
typedef struct {
	uint32_t m;
	uint32_t n;
	uint32_t k;
	uint32_t totalBatches;
	uint32_t batchRank;
	uint32_t rightTransposed;
	uint32_t outBatchStrides[4];
	uint32_t leftBatchStrides[4];
	uint32_t rightBatchStrides[4];
} NNMetalBatchedMatMulParams;
int nn_metal_scope_encode_matmul_left_transpose(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	uint32_t m,
	uint32_t n,
	uint32_t k,
	uint32_t rightDType
);
int nn_metal_scope_encode_batched_matmul(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	NNMetalBatchedMatMulParams params,
	uint32_t rightDType
);
int nn_metal_scope_encode_batched_matmul_f16_act(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	NNMetalBatchedMatMulParams params
);
typedef struct {
	uint32_t op;
	uint32_t rank;
	uint32_t count;
	uint32_t mode;
	uint32_t dims[6];
	uint32_t outStrides[6];
	uint32_t leftStrides[6];
	uint32_t rightStrides[6];
} NNMetalBroadcastParams;
int nn_metal_scope_encode_tensor_scale(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	float scale,
	uint32_t count
);
int nn_metal_scope_encode_tensor_scale_f16(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	float scale,
	uint32_t count
);
int nn_metal_scope_encode_tensor_resize_nearest_2d(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	uint32_t outer,
	uint32_t inH,
	uint32_t inW,
	uint32_t outH,
	uint32_t outW
);
int nn_metal_scope_encode_tensor_resize_nearest_2d_f16(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	uint32_t outer,
	uint32_t inH,
	uint32_t inW,
	uint32_t outH,
	uint32_t outW
);
typedef struct {
	uint32_t outer;
	uint32_t inH;
	uint32_t inW;
	uint32_t outH;
	uint32_t outW;
	uint32_t count;
	uint32_t alignCorners;
	float cubicCoeffA;
	uint32_t excludeOutside;
} NNMetalResize2DParams;
int nn_metal_scope_encode_tensor_resize_bilinear_2d(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	NNMetalResize2DParams params,
	uint32_t isFloat16
);
int nn_metal_scope_encode_tensor_resize_bicubic_2d(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	NNMetalResize2DParams params,
	uint32_t isFloat16
);
int nn_metal_scope_encode_tensor_broadcast(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	NNMetalBroadcastParams params
);
int nn_metal_scope_encode_tensor_broadcast_f16(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	NNMetalBroadcastParams params
);
int nn_metal_scope_encode_tensor_broadcast_cmp_f32_i32(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	NNMetalBroadcastParams params
);
int nn_metal_scope_encode_tensor_broadcast_cmp_f16_i32(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	NNMetalBroadcastParams params
);
int nn_metal_scope_encode_tensor_broadcast_i32(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	NNMetalBroadcastParams params
);
int nn_metal_scope_encode_tensor_logical_not_i32(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	uint32_t count
);
int nn_metal_scope_encode_kv_append(
	NNMetalScope scope, NNMetalBuffer keys, NNMetalBuffer values,
	NNMetalBuffer target, uint32_t plane, uint32_t prefix
);
int nn_metal_scope_encode_kv_append_f16(
	NNMetalScope scope, NNMetalBuffer keys, NNMetalBuffer values,
	NNMetalBuffer target, uint32_t plane, uint32_t prefix
);
typedef struct {
	uint32_t rows;
	uint32_t qHeads;
	uint32_t kvHeads;
	uint32_t halfHead;
	uint32_t position;
	uint32_t tableOffset;
	uint32_t planePairs;
} NNMetalQKVRoPEAppendKVParams;
int nn_metal_scope_encode_qkv_rope_append_kv(
	NNMetalScope scope,
	NNMetalBuffer packedQKV,
	NNMetalBuffer cosine,
	NNMetalBuffer sine,
	NNMetalBuffer qDest,
	NNMetalBuffer kvCache,
	NNMetalQKVRoPEAppendKVParams params,
	uint32_t cacheFloat16
);
typedef struct {
	uint32_t values[6];
} NNMetalAttentionMathParams;
int nn_metal_scope_encode_attention_math(
	NNMetalScope scope, uint32_t operation, NNMetalBuffer first, NNMetalBuffer second,
	NNMetalBuffer target, NNMetalBuffer extra, NNMetalAttentionMathParams params, uint32_t threads
);
typedef struct {
	uint32_t batch;
	uint32_t heads;
	uint32_t seqQ;
	uint32_t seqK;
	uint32_t headDim;
	uint32_t valueDim;
	float scale;
	uint32_t hasMask;
	uint32_t maskStrides[4];
	uint32_t transposeOut;
} NNMetalSDPAParams;
int nn_metal_scope_encode_tensor_sdpa(
	NNMetalScope scope,
	NNMetalBuffer queries,
	NNMetalBuffer keys,
	NNMetalBuffer values,
	NNMetalBuffer mask,
	NNMetalBuffer result,
	NNMetalSDPAParams params,
	uint32_t isFloat16
);
int nn_metal_scope_encode_add_row_vector(
	NNMetalScope scope,
	NNMetalBuffer values,
	NNMetalBuffer rowVector,
	uint32_t rows,
	uint32_t cols
);
int nn_metal_scope_encode_add_row_vector_f16(
	NNMetalScope scope,
	NNMetalBuffer values,
	NNMetalBuffer rowVector,
	uint32_t rows,
	uint32_t cols
);
int nn_metal_scope_encode_add_scaled(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	float scale,
	uint32_t count
);
int nn_metal_scope_encode_relu(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	uint32_t count
);
int nn_metal_scope_encode_relu_backward(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer outputGradient,
	NNMetalBuffer result,
	uint32_t count
);
int nn_metal_scope_encode_softmax_rows(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	uint32_t rows,
	uint32_t cols
);
int nn_metal_scope_encode_softmax_rows_backward(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer outputGradient,
	NNMetalBuffer result,
	uint32_t rows,
	uint32_t cols
);
int nn_metal_scope_encode_column_sums(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	uint32_t rows,
	uint32_t cols,
	uint32_t accumulate
);
int nn_metal_scope_encode_categorical_cross_entropy(
	NNMetalScope scope,
	NNMetalBuffer predictions,
	NNMetalBuffer targets,
	NNMetalBuffer result,
	uint32_t rows,
	uint32_t cols,
	float epsilon
);
int nn_metal_scope_encode_categorical_cross_entropy_gradient(
	NNMetalScope scope,
	NNMetalBuffer predictions,
	NNMetalBuffer targets,
	NNMetalBuffer result,
	uint32_t rows,
	uint32_t cols,
	float epsilon
);
enum {
	NNMetalWeightFloat16 = 1,
	NNMetalWeightBFloat16 = 2,
	NNMetalWeightQ8_0 = 3,
	NNMetalWeightQ4_0 = 4,
	NNMetalWeightQ4_1 = 5,
	NNMetalWeightQ4_K = 6,
	NNMetalWeightQ6_K = 7,
};

int nn_metal_scope_encode_matmul(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	NNMetalMatMulDimensions dimensions,
	int tensorPipeline
);
int nn_metal_scope_encode_matmul_mixed(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	NNMetalMatMulDimensions dimensions,
	uint32_t weightDType
);
int nn_metal_scope_encode_matmul_f16_act(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	NNMetalMatMulDimensions dimensions,
	uint32_t outFloat32
);
int nn_metal_scope_encode_matmul_quant(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	NNMetalMatMulDimensions dimensions,
	uint32_t weightDType
);
int nn_metal_scope_encode_matmul_bias_act(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer bias,
	NNMetalBuffer result,
	uint32_t rows,
	uint32_t cols,
	uint32_t inner,
	uint32_t rightTransposed,
	uint32_t actDType,
	uint32_t rightDType,
	uint32_t dstDType,
	uint32_t actType
);
int nn_metal_scope_encode_tensor_add_layernorm(
	NNMetalScope scope,
	NNMetalBuffer residualOut,
	NNMetalBuffer normOut,
	NNMetalBuffer residual,
	NNMetalBuffer x,
	NNMetalBuffer weight,
	NNMetalBuffer bias,
	uint32_t rows,
	uint32_t width,
	float epsilon,
	uint32_t weightDType,
	uint32_t biasDType,
	uint32_t isFloat16
);
int nn_metal_scope_encode_channel_scale_residual_add(
	NNMetalScope scope,
	NNMetalBuffer residual,
	NNMetalBuffer x,
	NNMetalBuffer scale,
	NNMetalBuffer result,
	uint32_t rows,
	uint32_t width,
	uint32_t scaleDType,
	uint32_t isFloat16
);
int nn_metal_scope_encode_channel_scale_add_layernorm(
	NNMetalScope scope,
	NNMetalBuffer residualOut,
	NNMetalBuffer normOut,
	NNMetalBuffer residual,
	NNMetalBuffer x,
	NNMetalBuffer scale,
	NNMetalBuffer weight,
	NNMetalBuffer bias,
	uint32_t rows,
	uint32_t width,
	float epsilon,
	uint32_t scaleDType,
	uint32_t weightDType,
	uint32_t biasDType,
	uint32_t isFloat16
);
int nn_metal_scope_encode_split_qkv_transpose_4d(
	NNMetalScope scope,
	NNMetalBuffer qkv,
	NNMetalBuffer bias,
	NNMetalBuffer qOut,
	NNMetalBuffer kOut,
	NNMetalBuffer vOut,
	uint32_t batch,
	uint32_t seqLen,
	uint32_t heads,
	uint32_t headDim,
	uint32_t biasDType,
	uint32_t isFloat16
);
typedef struct {
	uint32_t batch;
	uint32_t channels;
	uint32_t inH;
	uint32_t inW;
	uint32_t queries;
	uint32_t points;
	uint32_t mode;
	uint32_t paddingMode;
	uint32_t alignCorners;
	float gridScale;
	float gridBias;
	uint32_t transposeOut;
} NNMetalGridSample2DWeightedReduceParams;
int nn_metal_scope_encode_grid_sample_2d_weighted_reduce(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer grid,
	NNMetalBuffer weights,
	NNMetalBuffer result,
	NNMetalGridSample2DWeightedReduceParams params,
	uint32_t isFloat16
);
int nn_metal_scope_encode_inverse_sigmoid_add_sigmoid(
	NNMetalScope scope,
	NNMetalBuffer refIn,
	NNMetalBuffer deltaIn,
	NNMetalBuffer result,
	uint32_t count,
	float eps,
	uint32_t isFloat16
);
typedef struct {
	uint32_t m;
	uint32_t n;
	uint32_t k;
	uint32_t totalBatches;
	uint32_t batchRank;
	uint32_t rightTransposed;
	uint32_t outBatchStrides[4];
	uint32_t leftBatchStrides[4];
	uint32_t rightBatchStrides[4];
	uint32_t hasBias;
	uint32_t actType;
} NNMetalBatchedMatMulEpParams;
int nn_metal_scope_encode_batched_matmul_bias_act(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer bias,
	NNMetalBuffer result,
	NNMetalBatchedMatMulEpParams params,
	uint32_t actDType,
	uint32_t rightDType,
	uint32_t dstDType
);
int nn_metal_scope_commit(NNMetalScope scope);
int nn_metal_scope_completed(NNMetalScope scope);
int nn_metal_scope_wait(NNMetalScope scope);
void nn_metal_scope_release(NNMetalScope scope);
void nn_metal_resource_snapshot(NNMetalResourceSnapshot *snapshot);
int nn_metal_resource_reset(void);
const char *nn_metal_last_error(void);

int nn_metal_test_missing_kernel(const char *name);
int nn_metal_test_compile_source(const char *source);
int nn_metal_test_scope_fail(NNMetalScope scope);

#endif
