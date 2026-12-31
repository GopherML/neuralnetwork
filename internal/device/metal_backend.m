//go:build darwin && cgo && metal && !purego

#include "metal_backend.h"
#include "add_layernorm_metal_source.h"
#include "v046_fusions_metal_source.h"
#include "add_rmsnorm_metal_source.h"
#include "argmax_metal_source.h"
#include "attention_metal_source.h"
#include "batched_matmul_metal_source.h"
#include "batchnorm_metal_source.h"
#include "broadcast_metal_source.h"
#include "cast_metal_source.h"
#include "concat_metal_source.h"
#include "conv2d_metal_source.h"
#include "conv_transpose2d_metal_source.h"
#include "dynamic_quantize_metal_source.h"
#include "elementwise_metal_source.h"
#include "gather_elements_metal_source.h"
#include "grid_sample2d_metal_source.h"
#include "layernorm_metal_source.h"
#include "matmul_epilogue_metal_source.h"
#include "matmul_f32_metal_source.h"
#include "matmul_mixed_metal_source.h"
#include "matmul_quant_metal_source.h"
#include "pad_metal_source.h"
#include "pool2d_metal_source.h"
#include "reduce_minmax_metal_source.h"
#include "reduce_sum_metal_source.h"
#include "resize_metal_source.h"
#include "slice_axis_metal_source.h"
#include "softmax_metal_source.h"
#include "tile_metal_source.h"
#include "topk_metal_source.h"
#include "transpose_metal_source.h"
#include "where_metal_source.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
	id<MTLBuffer> value;
	uint64_t bytes;
	uint64_t bucketBytes;
	int32_t refCount;
} NNMetalBufferRecord;

typedef struct {
	id<MTLCommandBuffer> commandBuffer;
	id<MTLComputeCommandEncoder> computeEncoder;
	NSMutableArray *retainedScratch;
	NNMetalBufferRecord **retainedBuffers;
	size_t retainedCapacity;
	size_t retainedCount;
	id<MTLBuffer> scratchBuffer;
	uint64_t scratchBytes;
	int committed;
	int completionRecorded;
	int forcedFailure;
} NNMetalScopeRecord;

static const char *nnMetalShaderHeader =
	"#include <metal_stdlib>\n"
	"using namespace metal;\n";

typedef enum {
	NNMetalTensorAdd,
	NNMetalTensorMul,
	NNMetalTensorSiLU,
	NNMetalTensorSwiGLU,
	NNMetalTensorReLU,
	NNMetalTensorSigmoid,
	NNMetalTensorTanh,
	NNMetalTensorSub,
	NNMetalTensorDiv,
	NNMetalTensorGELU,
	NNMetalTensorGELUTanh,
	NNMetalTensorSqrt,
	NNMetalTensorAbs,
	NNMetalTensorExp,
	NNMetalTensorErf,
	NNMetalTensorSin,
	NNMetalTensorCos,
	NNMetalTensorClip,
	NNMetalTensorLeakyReLU,
	NNMetalTensorQuantizeDequantize,
	NNMetalTensorAddF16,
	NNMetalTensorAddF16Vec4,
	NNMetalTensorSubF16,
	NNMetalTensorSubF16Vec4,
	NNMetalTensorMulF16,
	NNMetalTensorMulF16Vec4,
	NNMetalTensorDivF16,
	NNMetalTensorDivF16Vec4,
	NNMetalTensorSiLUF16,
	NNMetalTensorSiLUF16Vec4,
	NNMetalTensorSwiGLUF16,
	NNMetalTensorReLUF16,
	NNMetalTensorReLUF16Vec4,
	NNMetalTensorSigmoidF16,
	NNMetalTensorTanhF16,
	NNMetalTensorGELUF16,
	NNMetalTensorGELUF16Vec4,
	NNMetalTensorGELUTanhF16,
	NNMetalTensorSqrtF16,
	NNMetalTensorSqrtF16Vec4,
	NNMetalTensorAbsF16,
	NNMetalTensorAbsF16Vec4,
	NNMetalTensorExpF16,
	NNMetalTensorExpF16Vec4,
	NNMetalTensorErfF16,
	NNMetalTensorErfF16Vec4,
	NNMetalTensorSinF16,
	NNMetalTensorSinF16Vec4,
	NNMetalTensorCosF16,
	NNMetalTensorCosF16Vec4,
	NNMetalTensorClipF16,
	NNMetalTensorClipF16Vec4,
	NNMetalTensorLeakyReLUF16,
	NNMetalTensorLeakyReLUF16Vec4,
	NNMetalTensorQuantizeDequantizeF16,
	NNMetalTensorQuantizeDequantizeF16Vec4,
	NNMetalTensorAddVec4,
	NNMetalTensorSubVec4,
	NNMetalTensorMulVec4,
	NNMetalTensorDivVec4,
	NNMetalTensorSiLUVec4,
	NNMetalTensorSwiGLUVec4,
	NNMetalTensorReLUVec4,
	NNMetalTensorSigmoidVec4,
	NNMetalTensorTanhVec4,
	NNMetalTensorGELUVec4,
	NNMetalTensorGELUTanhVec4,
	NNMetalTensorSqrtVec4,
	NNMetalTensorAbsVec4,
	NNMetalTensorExpVec4,
	NNMetalTensorErfVec4,
	NNMetalTensorSinVec4,
	NNMetalTensorCosVec4,
	NNMetalTensorClipVec4,
	NNMetalTensorLeakyReLUVec4,
	NNMetalTensorQuantizeDequantizeVec4,
	NNMetalTensorSwiGLUF16Vec4,
	NNMetalTensorSigmoidF16Vec4,
	NNMetalTensorTanhF16Vec4,
	NNMetalTensorGELUTanhF16Vec4,
	NNMetalTensorSwiGLUSplit,
	NNMetalTensorSwiGLUSplitVec4,
	NNMetalTensorSwiGLUSplitF16,
	NNMetalTensorSwiGLUSplitF16Vec4,
	NNMetalTensorElementwiseCount,
} NNMetalTensorElementwiseOperation;

static int nn_metal_tensor_elementwise_is_unary(uint32_t operation) {
	return operation == NNMetalTensorSiLU ||
		operation == NNMetalTensorReLU ||
		operation == NNMetalTensorSigmoid ||
		operation == NNMetalTensorTanh ||
		operation == NNMetalTensorGELU ||
		operation == NNMetalTensorGELUTanh ||
		operation == NNMetalTensorSqrt ||
		operation == NNMetalTensorAbs ||
		operation == NNMetalTensorExp ||
		operation == NNMetalTensorErf ||
		operation == NNMetalTensorSin ||
		operation == NNMetalTensorCos;
}

static const char *nnMetalMatMulDimensionsSource =
	"struct NNMetalMatMulDimensions {\n"
	"    uint leftRows;\n"
	"    uint leftCols;\n"
	"    uint rightRows;\n"
	"    uint rightCols;\n"
	"    uint resultRows;\n"
	"    uint resultCols;\n"
	"    uint variant;\n"
	"};\n";

static const char *nnMetalShaderSource =
	"kernel void nn_fill(\n"
	"    device float *values [[buffer(0)]],\n"
	"    constant float &value [[buffer(1)]],\n"
	"    constant uint &count [[buffer(2)]],\n"
	"    uint index [[thread_position_in_grid]]\n"
	") {\n"
	"    uint base = index * 4u;\n"
	"    if (base + 4u <= count) {\n"
	"        *(device float4 *)(values + base) = float4(value);\n"
	"    } else {\n"
	"        for (uint i = base; i < count; i++) {\n"
	"            values[i] = value;\n"
	"        }\n"
	"    }\n"
	"}\n"
	"kernel void nn_add_row_vector(\n"
	"    device float *values [[buffer(0)]],\n"
	"    const device float *rowVector [[buffer(1)]],\n"
	"    constant uint &count [[buffer(2)]],\n"
	"    constant uint &cols [[buffer(3)]],\n"
	"    uint index [[thread_position_in_grid]]\n"
	") {\n"
	"    if (index < count) {\n"
	"        values[index] += rowVector[index % cols];\n"
	"    }\n"
	"}\n"
	"kernel void nn_add_scaled(\n"
	"    const device float *left [[buffer(0)]],\n"
	"    const device float *right [[buffer(1)]],\n"
	"    device float *result [[buffer(2)]],\n"
	"    constant float &scale [[buffer(3)]],\n"
	"    constant uint &count [[buffer(4)]],\n"
	"    uint index [[thread_position_in_grid]]\n"
	") {\n"
	"    if (index < count) {\n"
	"        result[index] = left[index] + scale * right[index];\n"
	"    }\n"
	"}\n"
	"kernel void nn_relu(\n"
	"    const device float *input [[buffer(0)]],\n"
	"    device float *result [[buffer(1)]],\n"
	"    constant uint &count [[buffer(2)]],\n"
	"    uint index [[thread_position_in_grid]]\n"
	") {\n"
	"    if (index < count) {\n"
	"        float value = input[index];\n"
	"        result[index] = value > 0.0f ? value : 0.0f;\n"
	"    }\n"
	"}\n"
	"kernel void nn_relu_backward(\n"
	"    const device float *input [[buffer(0)]],\n"
	"    const device float *outputGradient [[buffer(1)]],\n"
	"    device float *result [[buffer(2)]],\n"
	"    constant uint &count [[buffer(3)]],\n"
	"    uint index [[thread_position_in_grid]]\n"
	") {\n"
	"    if (index < count) {\n"
	"        float derivative = input[index] > 0.0f ? 1.0f : 0.0f;\n"
	"        result[index] = derivative * outputGradient[index];\n"
	"    }\n"
	"}\n"
	"kernel void nn_softmax_rows(\n"
	"    const device float *input [[buffer(0)]],\n"
	"    device float *result [[buffer(1)]],\n"
	"    constant uint &rows [[buffer(2)]],\n"
	"    constant uint &cols [[buffer(3)]],\n"
	"    uint row [[thread_position_in_grid]]\n"
	") {\n"
	"    if (row >= rows) {\n"
	"        return;\n"
	"    }\n"
	"    uint offset = row * cols;\n"
	"    float maxValue = input[offset];\n"
	"    for (uint col = 1; col < cols; col++) {\n"
	"        float value = input[offset + col];\n"
	"        if (value > maxValue) {\n"
	"            maxValue = value;\n"
	"        }\n"
	"    }\n"
	"    float sum = 0.0f;\n"
	"    for (uint col = 0; col < cols; col++) {\n"
	"        float value = exp(input[offset + col] - maxValue);\n"
	"        result[offset + col] = value;\n"
	"        sum += value;\n"
	"    }\n"
	"    for (uint col = 0; col < cols; col++) {\n"
	"        result[offset + col] /= sum;\n"
	"    }\n"
	"}\n"
	"kernel void nn_softmax_rows_backward(\n"
	"    const device float *input [[buffer(0)]],\n"
	"    const device float *outputGradient [[buffer(1)]],\n"
	"    device float *result [[buffer(2)]],\n"
	"    constant uint &rows [[buffer(3)]],\n"
	"    constant uint &cols [[buffer(4)]],\n"
	"    uint row [[thread_position_in_grid]]\n"
	") {\n"
	"    if (row >= rows) {\n"
	"        return;\n"
	"    }\n"
	"    uint offset = row * cols;\n"
	"    float maxValue = input[offset];\n"
	"    for (uint col = 1; col < cols; col++) {\n"
	"        float value = input[offset + col];\n"
	"        if (value > maxValue) {\n"
	"            maxValue = value;\n"
	"        }\n"
	"    }\n"
	"    float sum = 0.0f;\n"
	"    for (uint col = 0; col < cols; col++) {\n"
	"        float probability = exp(input[offset + col] - maxValue);\n"
	"        result[offset + col] = probability;\n"
	"        sum += probability;\n"
	"    }\n"
	"    float dot = 0.0f;\n"
	"    for (uint col = 0; col < cols; col++) {\n"
	"        float probability = result[offset + col] / sum;\n"
	"        result[offset + col] = probability;\n"
	"        dot += outputGradient[offset + col] * probability;\n"
	"    }\n"
	"    for (uint col = 0; col < cols; col++) {\n"
	"        result[offset + col] *= outputGradient[offset + col] - dot;\n"
	"    }\n"
	"}\n"
	"kernel void nn_column_sums(\n"
	"    const device float *input [[buffer(0)]],\n"
	"    device float *result [[buffer(1)]],\n"
	"    constant uint &rows [[buffer(2)]],\n"
	"    constant uint &cols [[buffer(3)]],\n"
	"    constant uint &accumulate [[buffer(4)]],\n"
	"    uint col [[thread_position_in_grid]]\n"
	") {\n"
	"    if (col >= cols) {\n"
	"        return;\n"
	"    }\n"
	"    float sum = 0.0f;\n"
	"    for (uint row = 0; row < rows; row++) {\n"
	"        sum += input[row * cols + col];\n"
	"    }\n"
	"    result[col] = accumulate != 0 ? result[col] + sum : sum;\n"
	"}\n"
	"kernel void nn_categorical_cross_entropy(\n"
	"    const device float *predictions [[buffer(0)]],\n"
	"    const device float *targets [[buffer(1)]],\n"
	"    device float *result [[buffer(2)]],\n"
	"    constant uint &rows [[buffer(3)]],\n"
	"    constant uint &cols [[buffer(4)]],\n"
	"    constant float &epsilon [[buffer(5)]],\n"
	"    uint index [[thread_position_in_grid]]\n"
	") {\n"
	"    if (index != 0) {\n"
	"        return;\n"
	"    }\n"
	"    result[0] = 0.0f;\n"
	"    result[1] = as_type<float>(0u);\n"
	"    result[2] = as_type<float>(0u);\n"
	"    result[3] = as_type<float>(0u);\n"
	"    result[4] = 0.0f;\n"
	"    float loss = 0.0f;\n"
	"    for (uint row = 0; row < rows; row++) {\n"
	"        uint offset = row * cols;\n"
	"        uint ones = 0;\n"
	"        for (uint col = 0; col < cols; col++) {\n"
	"            float target = targets[offset + col];\n"
	"            if (target == 1.0f) {\n"
	"                ones++;\n"
	"                float prediction = predictions[offset + col];\n"
	"                if (prediction < epsilon) {\n"
	"                    prediction = epsilon;\n"
	"                } else if (prediction > 1.0f - epsilon) {\n"
	"                    prediction = 1.0f - epsilon;\n"
	"                }\n"
	"                loss -= log(prediction);\n"
	"            } else if (target != 0.0f) {\n"
	"                result[1] = as_type<float>(1u);\n"
	"                result[2] = as_type<float>(row);\n"
	"                result[3] = as_type<float>(col);\n"
	"                result[4] = target;\n"
	"                return;\n"
	"            }\n"
	"        }\n"
	"        if (ones != 1) {\n"
	"            result[1] = as_type<float>(2u);\n"
	"            result[2] = as_type<float>(row);\n"
	"            result[3] = as_type<float>(ones);\n"
	"            return;\n"
	"        }\n"
	"    }\n"
	"    result[0] = loss / float(rows);\n"
	"}\n"
	"kernel void nn_categorical_cross_entropy_gradient(\n"
	"    const device float *predictions [[buffer(0)]],\n"
	"    const device float *targets [[buffer(1)]],\n"
	"    device float *result [[buffer(2)]],\n"
	"    constant uint &count [[buffer(3)]],\n"
	"    constant uint &rows [[buffer(4)]],\n"
	"    constant float &epsilon [[buffer(5)]],\n"
	"    uint index [[thread_position_in_grid]]\n"
	") {\n"
	"    if (index >= count) {\n"
	"        return;\n"
	"    }\n"
	"    float target = targets[index];\n"
	"    if (target == 0.0f) {\n"
	"        result[index] = 0.0f;\n"
	"        return;\n"
	"    }\n"
	"    float prediction = predictions[index];\n"
	"    if (prediction < epsilon) {\n"
	"        prediction = epsilon;\n"
	"    } else if (prediction > 1.0f - epsilon) {\n"
	"        prediction = 1.0f - epsilon;\n"
	"    }\n"
	"    result[index] = -target / prediction / float(rows);\n"
	"}\n";

static const char *nnMetalMatMulSource =
	"kernel void nn_matmul(\n"
	"    const device float *left [[buffer(0)]],\n"
	"    const device float *right [[buffer(1)]],\n"
	"    device float *result [[buffer(2)]],\n"
	"    constant NNMetalMatMulDimensions &params [[buffer(3)]],\n"
	"    uint2 gid [[thread_position_in_grid]]\n"
	") {\n"
	"    uint col = gid.x;\n"
	"    uint row = gid.y;\n"
	"    if (row >= params.resultRows || col >= params.resultCols) {\n"
	"        return;\n"
	"    }\n"
	"    float sum = 0.0;\n"
	"    if (params.variant == 0) {\n"
	"        for (uint inner = 0; inner < params.leftCols; inner++) {\n"
	"            sum += left[row * params.leftCols + inner] * right[inner * params.rightCols + col];\n"
	"        }\n"
	"    } else if (params.variant == 1) {\n"
	"        for (uint inner = 0; inner < params.leftRows; inner++) {\n"
	"            sum += left[inner * params.leftCols + row] * right[inner * params.rightCols + col];\n"
	"        }\n"
	"    } else {\n"
	"        for (uint inner = 0; inner < params.leftCols; inner++) {\n"
	"            sum += left[row * params.leftCols + inner] * right[col * params.rightCols + inner];\n"
	"        }\n"
	"    }\n"
	"    result[row * params.resultCols + col] = sum;\n"
	"}\n";

enum {
	NNMetalRuntimeUninitialized = 0,
	NNMetalRuntimeReady = 1,
	NNMetalRuntimeUnavailable = 2,
	NNMetalRuntimeFailed = 3,
};

static pthread_mutex_t nnMetalRuntimeMutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t nnMetalResourceMutex = PTHREAD_MUTEX_INITIALIZER;
static int nnMetalRuntimeState = NNMetalRuntimeUninitialized;
static char nnMetalRuntimeError[1024];
static _Thread_local char nnMetalLastError[1024];
static id<MTLDevice> nnMetalDevice = nil;
static id<MTLCommandQueue> nnMetalCommandQueue = nil;
static id<MTLLibrary> nnMetalLibrary = nil;
static id<MTLComputePipelineState> nnMetalFillPipeline = nil;
static id<MTLComputePipelineState> nnMetalAddRowVectorPipeline = nil;
static id<MTLComputePipelineState> nnMetalAddScaledPipeline = nil;
static id<MTLComputePipelineState> nnMetalReLUPipeline = nil;
static id<MTLComputePipelineState> nnMetalReLUBackwardPipeline = nil;
static id<MTLComputePipelineState> nnMetalSoftmaxRowsPipeline = nil;
static id<MTLComputePipelineState> nnMetalSoftmaxRowsBackwardPipeline = nil;
static id<MTLComputePipelineState> nnMetalColumnSumsPipeline = nil;
static id<MTLComputePipelineState> nnMetalCategoricalCrossEntropyPipeline = nil;
static id<MTLComputePipelineState> nnMetalCategoricalCrossEntropyGradientPipeline = nil;
static id<MTLComputePipelineState> nnMetalMatMulPipeline = nil;
typedef enum {
	NNMetalMatMulF32Fallback,
	NNMetalMatMulF32RowRT,
	NNMetalMatMulF32TiledNN,
	NNMetalMatMulF32TiledNT,
	NNMetalMatMulF32Count,
} NNMetalMatMulF32Pipeline;
static pthread_once_t nnMetalTensorMatMulOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorMatMulPipelines[NNMetalMatMulF32Count];
static char nnMetalTensorMatMulError[1024];
typedef enum {
	NNMetalMatMulMixedF16,
	NNMetalMatMulMixedF16RowRT,
	NNMetalMatMulMixedF16TiledNN,
	NNMetalMatMulMixedF16TiledNT,
	NNMetalMatMulMixedBF16,
	NNMetalMatMulMixedBF16RowRT,
	NNMetalMatMulMixedBF16TiledNN,
	NNMetalMatMulMixedBF16TiledNT,
	NNMetalMatMulF16Act,
	NNMetalMatMulF16ActRowRT,
	NNMetalMatMulF16ActTiledNN,
	NNMetalMatMulF16ActTiledNT,
	NNMetalMatMulF16ActF32,
	NNMetalMatMulF16ActRowRTF32,
	NNMetalMatMulF16ActTiledNNF32,
	NNMetalMatMulF16ActTiledNTF32,
	NNMetalMatMulF16ActSmallMNT,
	NNMetalMatMulF16ActSmallMNTF32,
	NNMetalMatMulF16ActSmallMTiledNN,
	NNMetalMatMulF16ActSmallMTiledNNF32,
	NNMetalMatMulF16ActSmallMTiledNT,
	NNMetalMatMulF16ActSmallMTiledNTF32,
	NNMetalMatMulMixedCount,
} NNMetalMatMulMixedPipeline;
static pthread_once_t nnMetalTensorMatMulMixedOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorMatMulMixedPipelines[NNMetalMatMulMixedCount];
static char nnMetalTensorMatMulMixedError[1024];
typedef enum {
	NNMetalMatMulQuantQ8_0,
	NNMetalMatMulQuantQ8_0RowRT,
	NNMetalMatMulQuantQ8_0Tiled,
	NNMetalMatMulQuantQ4_0,
	NNMetalMatMulQuantQ4_0RowRT,
	NNMetalMatMulQuantQ4_0Tiled,
	NNMetalMatMulQuantQ4_1,
	NNMetalMatMulQuantQ4_1RowRT,
	NNMetalMatMulQuantQ4_1Tiled,
	NNMetalMatMulQuantQ4_KRowRT,
	NNMetalMatMulQuantQ4_KSmallM,
	NNMetalMatMulQuantQ4_KTiled,
	NNMetalMatMulQuantQ6_KRowRT,
	NNMetalMatMulQuantQ6_KSmallM,
	NNMetalMatMulQuantQ6_KTiled,
	NNMetalMatMulQuantCount,
} NNMetalMatMulQuantPipeline;
static pthread_once_t nnMetalTensorMatMulQuantOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorMatMulQuantPipelines[NNMetalMatMulQuantCount];
static char nnMetalTensorMatMulQuantError[1024];
static pthread_once_t nnMetalTensorElementwiseOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorElementwisePipelines[NNMetalTensorElementwiseCount];
static char nnMetalTensorElementwiseError[1024];
typedef enum {
	NNMetalTensorSoftmaxLastAxis,
	NNMetalTensorSoftmaxStrided,
	NNMetalTensorSoftmaxLastAxisF16,
	NNMetalTensorSoftmaxStridedF16,
	NNMetalTensorSoftmaxCount,
} NNMetalTensorSoftmaxPipeline;
static pthread_once_t nnMetalTensorSoftmaxOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorSoftmaxPipelines[NNMetalTensorSoftmaxCount];
static char nnMetalTensorSoftmaxError[1024];
static pthread_once_t nnMetalTensorLayerNormOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorLayerNormPipeline = nil;
static id<MTLComputePipelineState> nnMetalTensorLayerNormF16Pipeline = nil;
static id<MTLComputePipelineState> nnMetalTensorLayerNormChFirstPipeline = nil;
static id<MTLComputePipelineState> nnMetalTensorLayerNormChFirstF16Pipeline = nil;
typedef enum {
	NNMetalTensorPadF32,
	NNMetalTensorPadF16,
	NNMetalTensorPadCount,
} NNMetalTensorPadPipeline;
static pthread_once_t nnMetalTensorPadOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorPadPipelines[NNMetalTensorPadCount];
static char nnMetalTensorPadError[1024];
static char nnMetalTensorLayerNormError[1024];
typedef enum {
	NNMetalTensorBatchNorm,
	NNMetalTensorBatchNormVec4,
	NNMetalTensorBatchNormF16,
	NNMetalTensorBatchNormF16Vec4,
	NNMetalTensorBatchNormCount,
} NNMetalTensorBatchNormPipeline;
static pthread_once_t nnMetalTensorBatchNormOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorBatchNormPipelines[NNMetalTensorBatchNormCount];
static char nnMetalTensorBatchNormError[1024];
typedef enum {
	NNMetalTensorMaxPool2D,
	NNMetalTensorAvgPool2D,
	NNMetalTensorMaxPool2DF16,
	NNMetalTensorAvgPool2DF16,
	NNMetalTensorPool2DCount,
} NNMetalTensorPool2DPipeline;
static pthread_once_t nnMetalTensorPool2DOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorPool2DPipelines[NNMetalTensorPool2DCount];
static char nnMetalTensorPool2DError[1024];
typedef enum {
	NNMetalTensorCastF32ToF16,
	NNMetalTensorCastF32ToF16Vec4,
	NNMetalTensorCastF16ToF32,
	NNMetalTensorCastF16ToF32Vec4,
	NNMetalTensorCastF32ToBF16,
	NNMetalTensorCastF32ToBF16Vec4,
	NNMetalTensorCastBF16ToF32,
	NNMetalTensorCastBF16ToF32Vec4,
	NNMetalTensorCastF16ToBF16,
	NNMetalTensorCastF16ToBF16Vec4,
	NNMetalTensorCastBF16ToF16,
	NNMetalTensorCastBF16ToF16Vec4,
	NNMetalTensorCastF32ToI32,
	NNMetalTensorCastF32ToI32Vec4,
	NNMetalTensorCastI32ToF32,
	NNMetalTensorCastI32ToF32Vec4,
	NNMetalTensorCastF16ToI32,
	NNMetalTensorCastF16ToI32Vec4,
	NNMetalTensorCastI32ToF16,
	NNMetalTensorCastI32ToF16Vec4,
	NNMetalTensorCastCount,
} NNMetalTensorCastPipeline;
static pthread_once_t nnMetalTensorCastOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorCastPipelines[NNMetalTensorCastCount];
static char nnMetalTensorCastError[1024];
typedef enum {
	NNMetalTensorConv2DDirectF32,
	NNMetalTensorConv2DDirectF16,
	NNMetalTensorConv2DDirectBF16,
	NNMetalTensorConv2DImplicitGEMMF32,
	NNMetalTensorConv2DImplicitGEMMF16,
	NNMetalTensorConv2DImplicitGEMMBF16,
	NNMetalTensorConv2D1x1F32,
	NNMetalTensorConv2D1x1F16,
	NNMetalTensorConv2D1x1BF16,
	NNMetalTensorConv2DDirectIOF16,
	NNMetalTensorConv2DImplicitGEMMIOF16,
	NNMetalTensorConv2D1x1IOF16,
	NNMetalTensorConv2DDirectIOF16OutF32,
	NNMetalTensorConv2DImplicitGEMMIOF16OutF32,
	NNMetalTensorConv2D1x1IOF16OutF32,
	NNMetalTensorConv2D1x1IOF16BM32,
	NNMetalTensorConv2D1x1IOF16BM32OutF32,
	NNMetalTensorConv2D1x1IOF16BM16BN32,
	NNMetalTensorConv2D1x1IOF16BM16BN32OutF32,
	NNMetalTensorConv2DImplicitGEMMIOF16BN32,
	NNMetalTensorConv2DImplicitGEMMIOF16BN32OutF32,
	NNMetalTensorConv2DImplicitGEMMIOF16BM32,
	NNMetalTensorConv2DImplicitGEMMIOF16BM32OutF32,
	NNMetalTensorConv2DDW3x3S1IOF16,
	NNMetalTensorConv2DDW3x3S1IOF16OutF32,
	NNMetalTensorConv2DDW3x3S2IOF16,
	NNMetalTensorConv2DDW3x3S2IOF16OutF32,
	NNMetalTensorConv2DCount,
} NNMetalTensorConv2DPipeline;
static pthread_once_t nnMetalTensorConv2DOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorConv2DPipelines[NNMetalTensorConv2DCount];
static char nnMetalTensorConv2DError[1024];
typedef enum {
	NNMetalTensorConvTranspose2DF32,
	NNMetalTensorConvTranspose2DF16,
	NNMetalTensorConvTranspose2DGEMMF32,
	NNMetalTensorConvTranspose2DGEMMF16,
	NNMetalTensorConvTranspose2DCount,
} NNMetalTensorConvTranspose2DPipeline;
static pthread_once_t nnMetalTensorConvTranspose2DOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorConvTranspose2DPipelines[NNMetalTensorConvTranspose2DCount];
static char nnMetalTensorConvTranspose2DError[1024];
typedef enum {
	NNMetalTensorResizeBilinear2DF32,
	NNMetalTensorResizeBilinear2DF16,
	NNMetalTensorResizeBicubic2DF32,
	NNMetalTensorResizeBicubic2DF16,
	NNMetalTensorResizeCount,
} NNMetalTensorResizePipeline;
static pthread_once_t nnMetalTensorResizeOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorResizePipelines[NNMetalTensorResizeCount];
static char nnMetalTensorResizeError[1024];
typedef enum {
	NNMetalDynamicQuantizeStage1,
	NNMetalDynamicQuantizeStage2,
	NNMetalDynamicQuantizeApplyF32,
	NNMetalDynamicQuantizeApplyF16,
	NNMetalDynamicQuantizeCount,
} NNMetalDynamicQuantizePipeline;
static pthread_once_t nnMetalDynamicQuantizeOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalDynamicQuantizePipelines[NNMetalDynamicQuantizeCount];
static char nnMetalDynamicQuantizeError[1024];
typedef enum {
	NNMetalTensorTranspose2DU32,
	NNMetalTensorTranspose2DU16,
	NNMetalTensorTransposeGeneralU32,
	NNMetalTensorTransposeGeneralU16,
	NNMetalTensorTransposeCount,
} NNMetalTensorTransposePipeline;
static pthread_once_t nnMetalTensorTransposeOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorTransposePipelines[NNMetalTensorTransposeCount];
static char nnMetalTensorTransposeError[1024];
typedef enum {
	NNMetalTensorConcatU32,
	NNMetalTensorConcatU16,
	NNMetalTensorConcatCount,
} NNMetalTensorConcatPipeline;
static pthread_once_t nnMetalTensorConcatOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorConcatPipelines[NNMetalTensorConcatCount];
static char nnMetalTensorConcatError[1024];
typedef enum {
	NNMetalTensorAddRMSNormF32,
	NNMetalTensorAddRMSNormF16,
	NNMetalTensorAddRMSNormCount,
} NNMetalTensorAddRMSNormPipeline;
static pthread_once_t nnMetalTensorAddRMSNormOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorAddRMSNormPipelines[NNMetalTensorAddRMSNormCount];
static char nnMetalTensorAddRMSNormError[1024];
typedef enum {
	NNMetalTensorAddLayerNormF32,
	NNMetalTensorAddLayerNormF16,
	NNMetalTensorAddLayerNormCount,
} NNMetalTensorAddLayerNormPipeline;
static pthread_once_t nnMetalTensorAddLayerNormOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorAddLayerNormPipelines[NNMetalTensorAddLayerNormCount];
static char nnMetalTensorAddLayerNormError[1024];
typedef enum {
	NNMetalMatMulEpF32NN,
	NNMetalMatMulEpF32NT,
	NNMetalMatMulEpF32F16NN,
	NNMetalMatMulEpF32F16NT,
	NNMetalMatMulEpF32BF16NN,
	NNMetalMatMulEpF32BF16NT,
	NNMetalMatMulEpF16NN,
	NNMetalMatMulEpF16NT,
	NNMetalMatMulEpF16F32NN,
	NNMetalMatMulEpF16F32NT,
	NNMetalMatMulEpCount,
} NNMetalMatMulEpPipeline;
static pthread_once_t nnMetalMatMulEpOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalMatMulEpPipelines[NNMetalMatMulEpCount];
static char nnMetalMatMulEpError[1024];
typedef enum {
	NNMetalV046CSResAddF32,
	NNMetalV046CSResAddF16,
	NNMetalV046CSAddLNF32,
	NNMetalV046CSAddLNF16,
	NNMetalV046SplitQKVF32,
	NNMetalV046SplitQKVF16,
	NNMetalV046GS2DWReduceF32,
	NNMetalV046GS2DWReduceF16,
	NNMetalV046InvSigAddSigF32,
	NNMetalV046InvSigAddSigF16,
	NNMetalV046BMMEpF32F32,
	NNMetalV046BMMEpF32F16,
	NNMetalV046BMMEpF32BF16,
	NNMetalV046BMMEpF16F16,
	NNMetalV046BMMEpF16F32,
	NNMetalV046Count,
} NNMetalV046Pipeline;
static pthread_once_t nnMetalV046Once = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalV046Pipelines[NNMetalV046Count];
static char nnMetalV046Error[1024];
typedef enum {
	NNMetalTensorArgMaxF32,
	NNMetalTensorArgMaxF16,
	NNMetalTensorArgMaxStage1F32,
	NNMetalTensorArgMaxStage1F16,
	NNMetalTensorArgMaxStage2,
	NNMetalTensorArgMaxCount,
} NNMetalTensorArgMaxPipeline;
static pthread_once_t nnMetalTensorArgMaxOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorArgMaxPipelines[NNMetalTensorArgMaxCount];
static char nnMetalTensorArgMaxError[1024];
typedef enum {
	NNMetalTensorReduceSumLastAxis,
	NNMetalTensorReduceSumLastAxisF16,
	NNMetalTensorReduceSumStridedTG,
	NNMetalTensorReduceSumStridedTGF16,
	NNMetalTensorReduceSumStrided,
	NNMetalTensorReduceSumStridedF16,
	NNMetalTensorReduceSumLastAxisI32,
	NNMetalTensorReduceSumStridedTGI32,
	NNMetalTensorReduceSumStridedI32,
	NNMetalTensorReduceSumCount,
} NNMetalTensorReduceSumPipeline;
static pthread_once_t nnMetalTensorReduceSumOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorReduceSumPipelines[NNMetalTensorReduceSumCount];
static char nnMetalTensorReduceSumError[1024];

typedef enum {
	NNMetalTensorReduceMinMaxLastAxis,
	NNMetalTensorReduceMinMaxLastAxisF16,
	NNMetalTensorReduceMinMaxStridedTG,
	NNMetalTensorReduceMinMaxStridedTGF16,
	NNMetalTensorReduceMinMaxStrided,
	NNMetalTensorReduceMinMaxStridedF16,
	NNMetalTensorReduceMinMaxCount,
} NNMetalTensorReduceMinMaxPipeline;
static pthread_once_t nnMetalTensorReduceMinMaxOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorReduceMinMaxPipelines[NNMetalTensorReduceMinMaxCount];
static char nnMetalTensorReduceMinMaxError[1024];

typedef enum {
	NNMetalTensorGridSample2DF32,
	NNMetalTensorGridSample2DF16,
	NNMetalTensorGridSample2DCount,
} NNMetalTensorGridSample2DPipeline;
static pthread_once_t nnMetalTensorGridSample2DOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorGridSample2DPipelines[NNMetalTensorGridSample2DCount];
static char nnMetalTensorGridSample2DError[1024];

typedef enum {
	NNMetalTensorTopKStreamF32,
	NNMetalTensorTopKStreamF16,
	NNMetalTensorTopKFullF32,
	NNMetalTensorTopKFullF16,
	NNMetalTensorTopKStage1F32,
	NNMetalTensorTopKStage1F16,
	NNMetalTensorTopKStage2F32,
	NNMetalTensorTopKStage2F16,
	NNMetalTensorTopKGlobalInitF32,
	NNMetalTensorTopKGlobalInitF16,
	NNMetalTensorTopKGlobalStep,
	NNMetalTensorTopKGlobalLocalMerge,
	NNMetalTensorTopKGlobalExtractF32,
	NNMetalTensorTopKGlobalExtractF16,
	NNMetalTensorTopKCount,
} NNMetalTensorTopKPipeline;
static pthread_once_t nnMetalTensorTopKOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorTopKPipelines[NNMetalTensorTopKCount];
static char nnMetalTensorTopKError[1024];

typedef enum {
	NNMetalTensorGatherElements3DU32,
	NNMetalTensorGatherElements3DU16,
	NNMetalTensorGatherElementsNDU32,
	NNMetalTensorGatherElementsNDU16,
	NNMetalTensorGatherElementsCount,
} NNMetalTensorGatherElementsPipeline;
static pthread_once_t nnMetalTensorGatherElementsOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorGatherElementsPipelines[NNMetalTensorGatherElementsCount];
static char nnMetalTensorGatherElementsError[1024];

typedef enum {
	NNMetalTensorTileU32,
	NNMetalTensorTileU16,
	NNMetalTensorTileCount,
} NNMetalTensorTilePipeline;
static pthread_once_t nnMetalTensorTileOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorTilePipelines[NNMetalTensorTileCount];
static char nnMetalTensorTileError[1024];
typedef enum {
	NNMetalTensorSliceAxisU32,
	NNMetalTensorSliceAxisU16,
	NNMetalTensorSliceAxisCount,
} NNMetalTensorSliceAxisPipeline;
static pthread_once_t nnMetalTensorSliceAxisOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorSliceAxisPipelines[NNMetalTensorSliceAxisCount];
static char nnMetalTensorSliceAxisError[1024];
typedef enum {
	NNMetalTensorWhereContiguous,
	NNMetalTensorWhereGeneral,
	NNMetalTensorWhereContiguousF16,
	NNMetalTensorWhereGeneralF16,
	NNMetalTensorWhereContiguousCondI32F32,
	NNMetalTensorWhereGeneralCondI32F32,
	NNMetalTensorWhereContiguousCondI32F16,
	NNMetalTensorWhereGeneralCondI32F16,
	NNMetalTensorWhereContiguousI32,
	NNMetalTensorWhereGeneralI32,
	NNMetalTensorWhereCount,
} NNMetalTensorWherePipeline;
static pthread_once_t nnMetalTensorWhereOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorWherePipelines[NNMetalTensorWhereCount];
static char nnMetalTensorWhereError[1024];
typedef enum {
	NNMetalMatMulLeftTransposeF32,
	NNMetalMatMulLeftTransposeF16,
	NNMetalMatMulLeftTransposeBF16,
	NNMetalMatMulLeftTransposeF32Tiled,
	NNMetalMatMulLeftTransposeF16Tiled,
	NNMetalMatMulLeftTransposeBF16Tiled,
	NNMetalBatchedMatMulF32,
	NNMetalBatchedMatMulF16,
	NNMetalBatchedMatMulBF16,
	NNMetalBatchedMatMulF32TiledNN,
	NNMetalBatchedMatMulF32TiledNT,
	NNMetalBatchedMatMulF16TiledNN,
	NNMetalBatchedMatMulF16TiledNT,
	NNMetalBatchedMatMulBF16TiledNN,
	NNMetalBatchedMatMulBF16TiledNT,
	NNMetalBatchedMatMulF16Act,
	NNMetalBatchedMatMulF16ActTiledNN,
	NNMetalBatchedMatMulF16ActTiledNT,
	NNMetalBatchedMatMulF32GemvNN,
	NNMetalBatchedMatMulF32GemvNT,
	NNMetalBatchedMatMulF16GemvNN,
	NNMetalBatchedMatMulF16GemvNT,
	NNMetalBatchedMatMulBF16GemvNN,
	NNMetalBatchedMatMulBF16GemvNT,
	NNMetalBatchedMatMulF16ActGemvNN,
	NNMetalBatchedMatMulF16ActGemvNT,
	NNMetalBatchedMatMulCount,
} NNMetalBatchedMatMulPipeline;
static pthread_once_t nnMetalBatchedMatMulOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalBatchedMatMulPipelines[NNMetalBatchedMatMulCount];
static char nnMetalBatchedMatMulError[1024];
typedef enum {
	NNMetalTensorScale,
	NNMetalTensorBroadcastScalar,
	NNMetalTensorBroadcastLastAxis,
	NNMetalTensorBroadcastGeneral,
	NNMetalTensorResizeNearest2D,
	NNMetalTensorScaleF16,
	NNMetalTensorBroadcastScalarF16,
	NNMetalTensorBroadcastLastAxisF16,
	NNMetalTensorBroadcastGeneralF16,
	NNMetalTensorResizeNearest2DF16,
	NNMetalTensorFillF16,
	NNMetalTensorAddRowVectorF16,
	NNMetalTensorBroadcastLastAxisVec4,
	NNMetalTensorBroadcastLastAxisF16Vec4,
	NNMetalTensorAddRowVectorVec4,
	NNMetalTensorAddRowVectorF16Vec4,
	NNMetalTensorBroadcastCmpF32I32,
	NNMetalTensorBroadcastCmpF16I32,
	NNMetalTensorBroadcastI32,
	NNMetalTensorLogicalNotI32,
	NNMetalTensorBroadcastCount,
} NNMetalTensorBroadcastPipeline;
static pthread_once_t nnMetalTensorBroadcastOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalTensorBroadcastPipelines[NNMetalTensorBroadcastCount];
static char nnMetalTensorBroadcastError[1024];
typedef enum {
	NNMetalTensorRMSNorm,
	NNMetalTensorRMSNormFloat16,
	NNMetalTensorRMSNormBFloat16,
	NNMetalTensorRotatePairs,
	NNMetalTensorCausalAttention,
	NNMetalTensorCausalAttentionFloat16,
	NNMetalTensorGatherRowsFloat16ToFloat32,
	NNMetalTensorGatherRowsBFloat16ToFloat32,
	NNMetalTensorGatherRowsQ8_0ToFloat32,
	NNMetalTensorGatherRowsQ4_0ToFloat32,
	NNMetalTensorGatherRowsQ4_1ToFloat32,
	NNMetalTensorGatherRowsQ4_KToFloat32,
	NNMetalTensorGatherRowsQ6_KToFloat32,
	NNMetalTensorCopyU32,
	NNMetalTensorCopyU16,
	NNMetalTensorCopyU8,
	NNMetalTensorGatherRowsU32,
	NNMetalTensorGatherRowsU16,
	NNMetalTensorKVAppendFloat32,
	NNMetalTensorKVAppendFloat16,
	NNMetalTensorSDPA,
	NNMetalTensorSDPAFloat16,
	NNMetalTensorSDPATiledD64,
	NNMetalTensorSDPAFloat16TiledD64,
	NNMetalTensorSDPATiledD128,
	NNMetalTensorSDPAFloat16TiledD128,
	NNMetalTensorSDPADecode,
	NNMetalTensorSDPAFloat16Decode,
	NNMetalTensorCausalAttentionTiledD64,
	NNMetalTensorCausalAttentionFloat16TiledD64,
	NNMetalTensorCausalAttentionTiledD128,
	NNMetalTensorCausalAttentionFloat16TiledD128,
	NNMetalTensorQKVRoPEAppendKVFloat32,
	NNMetalTensorQKVRoPEAppendKVFloat16,
	NNMetalAttentionMathCount,
} NNMetalAttentionMathOperation;

static pthread_once_t nnMetalAttentionMathOnce = PTHREAD_ONCE_INIT;
static id<MTLComputePipelineState> nnMetalAttentionMathPipelines[NNMetalAttentionMathCount];
static char nnMetalAttentionMathError[1024];
static NNMetalResourceSnapshot nnMetalResources;

static void nn_metal_set_error(const char *message) {
	if (message == NULL || message[0] == '\0') {
		message = "metal: unknown error";
	}

	strncpy(nnMetalLastError, message, sizeof(nnMetalLastError) - 1);
	nnMetalLastError[sizeof(nnMetalLastError) - 1] = '\0';
}

static void nn_metal_set_error_ns(NSString *message) {
	const char *text = NULL;

	if (message != nil) {
		text = [message UTF8String];
	}

	nn_metal_set_error(text);
}

static void nn_metal_cache_runtime_error(void) {
	strncpy(nnMetalRuntimeError, nnMetalLastError, sizeof(nnMetalRuntimeError) - 1);
	nnMetalRuntimeError[sizeof(nnMetalRuntimeError) - 1] = '\0';
}

static void nn_metal_release_runtime_resources(void) {
	[nnMetalMatMulPipeline release];
	[nnMetalCategoricalCrossEntropyGradientPipeline release];
	[nnMetalCategoricalCrossEntropyPipeline release];
	[nnMetalColumnSumsPipeline release];
	[nnMetalSoftmaxRowsBackwardPipeline release];
	[nnMetalSoftmaxRowsPipeline release];
	[nnMetalReLUBackwardPipeline release];
	[nnMetalReLUPipeline release];
	[nnMetalAddScaledPipeline release];
	[nnMetalAddRowVectorPipeline release];
	[nnMetalFillPipeline release];
	[nnMetalLibrary release];
	[nnMetalCommandQueue release];
	[nnMetalDevice release];
	nnMetalMatMulPipeline = nil;
	nnMetalCategoricalCrossEntropyGradientPipeline = nil;
	nnMetalCategoricalCrossEntropyPipeline = nil;
	nnMetalColumnSumsPipeline = nil;
	nnMetalSoftmaxRowsBackwardPipeline = nil;
	nnMetalSoftmaxRowsPipeline = nil;
	nnMetalReLUBackwardPipeline = nil;
	nnMetalReLUPipeline = nil;
	nnMetalAddScaledPipeline = nil;
	nnMetalAddRowVectorPipeline = nil;
	nnMetalFillPipeline = nil;
	nnMetalLibrary = nil;
	nnMetalCommandQueue = nil;
	nnMetalDevice = nil;
}

static id<MTLComputePipelineState> nn_metal_new_pipeline(id<MTLLibrary> library, NSString *name) {
	NSError *error = nil;
	id<MTLFunction> function = nil;
	id<MTLComputePipelineState> pipeline = nil;

	function = [library newFunctionWithName:name];
	if (function == nil) {
		nn_metal_set_error_ns([NSString stringWithFormat:@"metal: kernel %@ not found", name]);
		return nil;
	}

	pipeline = [nnMetalDevice newComputePipelineStateWithFunction:function error:&error];
	[function release];
	if (pipeline == nil) {
		nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile pipeline %@: %@", name, [error localizedDescription]]);
		return nil;
	}

	return pipeline;
}

static MTLCompileOptions *nn_metal_new_compile_options(void) {
	MTLCompileOptions *options = [[MTLCompileOptions alloc] init];
#if defined(__MAC_15_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_15_0
	if (@available(macOS 15.0, *)) {
		[options setMathMode:MTLMathModeSafe];
		[options setMathFloatingPointFunctions:MTLMathFloatingPointFunctionsPrecise];
		return options;
	}
#endif
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
	[options setFastMathEnabled:NO];
#pragma clang diagnostic pop
	return options;
}

// This pipeline shares the runtime owner and is compiled only on first tensor matmul.
static void nn_metal_initialize_tensor_matmul(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s%s%s",
			nnMetalShaderHeader, nnMetalMatMulDimensionsSource, nnMetalMatMulSource, nnMetalMatMulF32Source];
		MTLCompileOptions *options = nn_metal_new_compile_options();
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile tensor matmul library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorMatMulError, nnMetalLastError, sizeof(nnMetalTensorMatMulError));
			return;
		}

		NSString *names[NNMetalMatMulF32Count] = {
			[NNMetalMatMulF32Fallback] = @"nn_matmul",
			[NNMetalMatMulF32RowRT] = @"nn_matmul_f32_row_right_transpose",
			[NNMetalMatMulF32TiledNN] = @"nn_matmul_f32_tiled_nn",
			[NNMetalMatMulF32TiledNT] = @"nn_matmul_f32_tiled_nt",
		};
		for (NSUInteger i = 0; i < NNMetalMatMulF32Count; i++) {
			nnMetalTensorMatMulPipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalTensorMatMulPipelines[i] == nil) {
				strlcpy(nnMetalTensorMatMulError, nnMetalLastError, sizeof(nnMetalTensorMatMulError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalTensorMatMulPipelines[j] release];
					nnMetalTensorMatMulPipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

// Mixed-precision FP16/BF16 matmul pipelines compile lazily with fastMathEnabled = NO.
static void nn_metal_initialize_tensor_matmul_mixed(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s%s",
			nnMetalShaderHeader, nnMetalMatMulDimensionsSource, nnMetalMatMulMixedSource];
		MTLCompileOptions *options = nn_metal_new_compile_options();
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile mixed matmul library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorMatMulMixedError, nnMetalLastError, sizeof(nnMetalTensorMatMulMixedError));
			return;
		}

		NSString *names[NNMetalMatMulMixedCount] = {
			[NNMetalMatMulMixedF16] = @"nn_matmul_f16",
			[NNMetalMatMulMixedF16RowRT] = @"nn_matmul_f16_row_right_transpose",
			[NNMetalMatMulMixedF16TiledNN] = @"nn_matmul_f16_tiled_nn",
			[NNMetalMatMulMixedF16TiledNT] = @"nn_matmul_f16_tiled_nt",
			[NNMetalMatMulMixedBF16] = @"nn_matmul_bf16",
			[NNMetalMatMulMixedBF16RowRT] = @"nn_matmul_bf16_row_right_transpose",
			[NNMetalMatMulMixedBF16TiledNN] = @"nn_matmul_bf16_tiled_nn",
			[NNMetalMatMulMixedBF16TiledNT] = @"nn_matmul_bf16_tiled_nt",
			[NNMetalMatMulF16Act] = @"nn_matmul_f16_act",
			[NNMetalMatMulF16ActRowRT] = @"nn_matmul_f16_act_row_nt",
			[NNMetalMatMulF16ActTiledNN] = @"nn_matmul_f16_act_tiled_nn",
			[NNMetalMatMulF16ActTiledNT] = @"nn_matmul_f16_act_tiled_nt",
			[NNMetalMatMulF16ActF32] = @"nn_matmul_f16_act_f32",
			[NNMetalMatMulF16ActRowRTF32] = @"nn_matmul_f16_act_row_nt_f32",
			[NNMetalMatMulF16ActTiledNNF32] = @"nn_matmul_f16_act_tiled_nn_f32",
			[NNMetalMatMulF16ActTiledNTF32] = @"nn_matmul_f16_act_tiled_nt_f32",
			[NNMetalMatMulF16ActSmallMNT] = @"nn_matmul_f16_act_small_m_nt",
			[NNMetalMatMulF16ActSmallMNTF32] = @"nn_matmul_f16_act_small_m_nt_f32",
			[NNMetalMatMulF16ActSmallMTiledNN] = @"nn_matmul_f16_act_small_m_tiled_nn",
			[NNMetalMatMulF16ActSmallMTiledNNF32] = @"nn_matmul_f16_act_small_m_tiled_nn_f32",
			[NNMetalMatMulF16ActSmallMTiledNT] = @"nn_matmul_f16_act_small_m_tiled_nt",
			[NNMetalMatMulF16ActSmallMTiledNTF32] = @"nn_matmul_f16_act_small_m_tiled_nt_f32",
		};
		for (NSUInteger i = 0; i < NNMetalMatMulMixedCount; i++) {
			nnMetalTensorMatMulMixedPipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalTensorMatMulMixedPipelines[i] == nil) {
				strlcpy(nnMetalTensorMatMulMixedError, nnMetalLastError, sizeof(nnMetalTensorMatMulMixedError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalTensorMatMulMixedPipelines[j] release];
					nnMetalTensorMatMulMixedPipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

// Block-quantized Q8_0/Q4_0/Q4_1 matmul pipelines compile lazily with fastMathEnabled = NO.
static void nn_metal_initialize_tensor_matmul_quant(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s%s",
			nnMetalShaderHeader, nnMetalMatMulDimensionsSource, nnMetalMatMulQuantSource];
		MTLCompileOptions *options = nn_metal_new_compile_options();
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile quantized matmul library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorMatMulQuantError, nnMetalLastError, sizeof(nnMetalTensorMatMulQuantError));
			return;
		}

		NSString *names[NNMetalMatMulQuantCount] = {
			[NNMetalMatMulQuantQ8_0] = @"nn_matmul_q8_0",
			[NNMetalMatMulQuantQ8_0RowRT] = @"nn_matmul_q8_0_row_right_transpose",
			[NNMetalMatMulQuantQ8_0Tiled] = @"nn_matmul_q8_0_tiled",
			[NNMetalMatMulQuantQ4_0] = @"nn_matmul_q4_0",
			[NNMetalMatMulQuantQ4_0RowRT] = @"nn_matmul_q4_0_row_right_transpose",
			[NNMetalMatMulQuantQ4_0Tiled] = @"nn_matmul_q4_0_tiled",
			[NNMetalMatMulQuantQ4_1] = @"nn_matmul_q4_1",
			[NNMetalMatMulQuantQ4_1RowRT] = @"nn_matmul_q4_1_row_right_transpose",
			[NNMetalMatMulQuantQ4_1Tiled] = @"nn_matmul_q4_1_tiled",
			[NNMetalMatMulQuantQ4_KRowRT] = @"nn_matmul_q4_k_row_right_transpose",
			[NNMetalMatMulQuantQ4_KSmallM] = @"nn_matmul_q4_k_gemv_small_m",
			[NNMetalMatMulQuantQ4_KTiled] = @"nn_matmul_q4_k_tiled",
			[NNMetalMatMulQuantQ6_KRowRT] = @"nn_matmul_q6_k_row_right_transpose",
			[NNMetalMatMulQuantQ6_KSmallM] = @"nn_matmul_q6_k_gemv_small_m",
			[NNMetalMatMulQuantQ6_KTiled] = @"nn_matmul_q6_k_tiled",
		};
		for (NSUInteger i = 0; i < NNMetalMatMulQuantCount; i++) {
			nnMetalTensorMatMulQuantPipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalTensorMatMulQuantPipelines[i] == nil) {
				strlcpy(nnMetalTensorMatMulQuantError, nnMetalLastError, sizeof(nnMetalTensorMatMulQuantError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalTensorMatMulQuantPipelines[j] release];
					nnMetalTensorMatMulQuantPipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

// Tensor elementwise pipelines share the device and compile only on first use.
static void nn_metal_initialize_tensor_elementwise(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalTensorElementwiseSource];
		MTLCompileOptions *options = nn_metal_new_compile_options();
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile tensor elementwise library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorElementwiseError, nnMetalLastError, sizeof(nnMetalTensorElementwiseError));
			return;
		}

		NSString *names[NNMetalTensorElementwiseCount] = {
			[NNMetalTensorAdd] = @"nn_tensor_add",
			[NNMetalTensorMul] = @"nn_tensor_mul",
			[NNMetalTensorSiLU] = @"nn_tensor_silu",
			[NNMetalTensorSwiGLU] = @"nn_tensor_swiglu",
			[NNMetalTensorReLU] = @"nn_tensor_relu",
			[NNMetalTensorSigmoid] = @"nn_tensor_sigmoid",
			[NNMetalTensorTanh] = @"nn_tensor_tanh",
			[NNMetalTensorSub] = @"nn_tensor_sub",
			[NNMetalTensorDiv] = @"nn_tensor_div",
			[NNMetalTensorGELU] = @"nn_tensor_gelu",
			[NNMetalTensorGELUTanh] = @"nn_tensor_gelu_tanh",
			[NNMetalTensorSqrt] = @"nn_tensor_sqrt",
			[NNMetalTensorAbs] = @"nn_tensor_abs",
			[NNMetalTensorExp] = @"nn_tensor_exp",
			[NNMetalTensorErf] = @"nn_tensor_erf",
			[NNMetalTensorSin] = @"nn_tensor_sin",
			[NNMetalTensorCos] = @"nn_tensor_cos",
			[NNMetalTensorClip] = @"nn_tensor_clip",
			[NNMetalTensorLeakyReLU] = @"nn_tensor_leaky_relu",
			[NNMetalTensorQuantizeDequantize] = @"nn_tensor_quantize_dequantize",
			[NNMetalTensorAddF16] = @"nn_tensor_add_f16",
			[NNMetalTensorAddF16Vec4] = @"nn_tensor_add_f16_vec4",
			[NNMetalTensorSubF16] = @"nn_tensor_sub_f16",
			[NNMetalTensorSubF16Vec4] = @"nn_tensor_sub_f16_vec4",
			[NNMetalTensorMulF16] = @"nn_tensor_mul_f16",
			[NNMetalTensorMulF16Vec4] = @"nn_tensor_mul_f16_vec4",
			[NNMetalTensorDivF16] = @"nn_tensor_div_f16",
			[NNMetalTensorDivF16Vec4] = @"nn_tensor_div_f16_vec4",
			[NNMetalTensorSiLUF16] = @"nn_tensor_silu_f16",
			[NNMetalTensorSiLUF16Vec4] = @"nn_tensor_silu_f16_vec4",
			[NNMetalTensorSwiGLUF16] = @"nn_tensor_swiglu_f16",
			[NNMetalTensorReLUF16] = @"nn_tensor_relu_f16",
			[NNMetalTensorReLUF16Vec4] = @"nn_tensor_relu_f16_vec4",
			[NNMetalTensorSigmoidF16] = @"nn_tensor_sigmoid_f16",
			[NNMetalTensorTanhF16] = @"nn_tensor_tanh_f16",
			[NNMetalTensorGELUF16] = @"nn_tensor_gelu_f16",
			[NNMetalTensorGELUF16Vec4] = @"nn_tensor_gelu_f16_vec4",
			[NNMetalTensorGELUTanhF16] = @"nn_tensor_gelu_tanh_f16",
			[NNMetalTensorSqrtF16] = @"nn_tensor_sqrt_f16",
			[NNMetalTensorSqrtF16Vec4] = @"nn_tensor_sqrt_f16_vec4",
			[NNMetalTensorAbsF16] = @"nn_tensor_abs_f16",
			[NNMetalTensorAbsF16Vec4] = @"nn_tensor_abs_f16_vec4",
			[NNMetalTensorExpF16] = @"nn_tensor_exp_f16",
			[NNMetalTensorExpF16Vec4] = @"nn_tensor_exp_f16_vec4",
			[NNMetalTensorErfF16] = @"nn_tensor_erf_f16",
			[NNMetalTensorErfF16Vec4] = @"nn_tensor_erf_f16_vec4",
			[NNMetalTensorSinF16] = @"nn_tensor_sin_f16",
			[NNMetalTensorSinF16Vec4] = @"nn_tensor_sin_f16_vec4",
			[NNMetalTensorCosF16] = @"nn_tensor_cos_f16",
			[NNMetalTensorCosF16Vec4] = @"nn_tensor_cos_f16_vec4",
			[NNMetalTensorClipF16] = @"nn_tensor_clip_f16",
			[NNMetalTensorClipF16Vec4] = @"nn_tensor_clip_f16_vec4",
			[NNMetalTensorLeakyReLUF16] = @"nn_tensor_leaky_relu_f16",
			[NNMetalTensorLeakyReLUF16Vec4] = @"nn_tensor_leaky_relu_f16_vec4",
			[NNMetalTensorQuantizeDequantizeF16] = @"nn_tensor_quantize_dequantize_f16",
			[NNMetalTensorQuantizeDequantizeF16Vec4] = @"nn_tensor_quantize_dequantize_f16_vec4",
			[NNMetalTensorAddVec4] = @"nn_tensor_add_vec4",
			[NNMetalTensorSubVec4] = @"nn_tensor_sub_vec4",
			[NNMetalTensorMulVec4] = @"nn_tensor_mul_vec4",
			[NNMetalTensorDivVec4] = @"nn_tensor_div_vec4",
			[NNMetalTensorSiLUVec4] = @"nn_tensor_silu_vec4",
			[NNMetalTensorSwiGLUVec4] = @"nn_tensor_swiglu_vec4",
			[NNMetalTensorReLUVec4] = @"nn_tensor_relu_vec4",
			[NNMetalTensorSigmoidVec4] = @"nn_tensor_sigmoid_vec4",
			[NNMetalTensorTanhVec4] = @"nn_tensor_tanh_vec4",
			[NNMetalTensorGELUVec4] = @"nn_tensor_gelu_vec4",
			[NNMetalTensorGELUTanhVec4] = @"nn_tensor_gelu_tanh_vec4",
			[NNMetalTensorSqrtVec4] = @"nn_tensor_sqrt_vec4",
			[NNMetalTensorAbsVec4] = @"nn_tensor_abs_vec4",
			[NNMetalTensorExpVec4] = @"nn_tensor_exp_vec4",
			[NNMetalTensorErfVec4] = @"nn_tensor_erf_vec4",
			[NNMetalTensorSinVec4] = @"nn_tensor_sin_vec4",
			[NNMetalTensorCosVec4] = @"nn_tensor_cos_vec4",
			[NNMetalTensorClipVec4] = @"nn_tensor_clip_vec4",
			[NNMetalTensorLeakyReLUVec4] = @"nn_tensor_leaky_relu_vec4",
			[NNMetalTensorQuantizeDequantizeVec4] = @"nn_tensor_quantize_dequantize_vec4",
			[NNMetalTensorSwiGLUF16Vec4] = @"nn_tensor_swiglu_f16_vec4",
			[NNMetalTensorSigmoidF16Vec4] = @"nn_tensor_sigmoid_f16_vec4",
			[NNMetalTensorTanhF16Vec4] = @"nn_tensor_tanh_f16_vec4",
			[NNMetalTensorGELUTanhF16Vec4] = @"nn_tensor_gelu_tanh_f16_vec4",
			[NNMetalTensorSwiGLUSplit] = @"nn_tensor_swiglu_split",
			[NNMetalTensorSwiGLUSplitVec4] = @"nn_tensor_swiglu_split_vec4",
			[NNMetalTensorSwiGLUSplitF16] = @"nn_tensor_swiglu_split_f16",
			[NNMetalTensorSwiGLUSplitF16Vec4] = @"nn_tensor_swiglu_split_f16_vec4",
		};
		for (NSUInteger i = 0; i < NNMetalTensorElementwiseCount; i++) {
			nnMetalTensorElementwisePipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalTensorElementwisePipelines[i] == nil) {
				strlcpy(nnMetalTensorElementwiseError, nnMetalLastError, sizeof(nnMetalTensorElementwiseError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalTensorElementwisePipelines[j] release];
					nnMetalTensorElementwisePipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

// Tensor scale and broadcast pipelines compile lazily with fastMathEnabled = NO.
static void nn_metal_initialize_tensor_broadcast(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalTensorBroadcastSource];
		MTLCompileOptions *options = nn_metal_new_compile_options();
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile tensor broadcast library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorBroadcastError, nnMetalLastError, sizeof(nnMetalTensorBroadcastError));
			return;
		}

		NSString *names[NNMetalTensorBroadcastCount] = {
			[NNMetalTensorScale] = @"nn_tensor_scale",
			[NNMetalTensorBroadcastScalar] = @"nn_tensor_broadcast_scalar",
			[NNMetalTensorBroadcastLastAxis] = @"nn_tensor_broadcast_last_axis",
			[NNMetalTensorBroadcastGeneral] = @"nn_tensor_broadcast_general",
			[NNMetalTensorResizeNearest2D] = @"nn_tensor_resize_nearest_2d",
			[NNMetalTensorScaleF16] = @"nn_tensor_scale_f16",
			[NNMetalTensorBroadcastScalarF16] = @"nn_tensor_broadcast_scalar_f16",
			[NNMetalTensorBroadcastLastAxisF16] = @"nn_tensor_broadcast_last_axis_f16",
			[NNMetalTensorBroadcastGeneralF16] = @"nn_tensor_broadcast_general_f16",
			[NNMetalTensorResizeNearest2DF16] = @"nn_tensor_resize_nearest_2d_f16",
			[NNMetalTensorFillF16] = @"nn_tensor_fill_f16",
			[NNMetalTensorAddRowVectorF16] = @"nn_add_row_vector_f16",
			[NNMetalTensorBroadcastLastAxisVec4] = @"nn_tensor_broadcast_last_axis_vec4",
			[NNMetalTensorBroadcastLastAxisF16Vec4] = @"nn_tensor_broadcast_last_axis_f16_vec4",
			[NNMetalTensorAddRowVectorVec4] = @"nn_add_row_vector_vec4",
			[NNMetalTensorAddRowVectorF16Vec4] = @"nn_add_row_vector_f16_vec4",
			[NNMetalTensorBroadcastCmpF32I32] = @"nn_tensor_broadcast_cmp_f32_i32",
			[NNMetalTensorBroadcastCmpF16I32] = @"nn_tensor_broadcast_cmp_f16_i32",
			[NNMetalTensorBroadcastI32] = @"nn_tensor_broadcast_i32",
			[NNMetalTensorLogicalNotI32] = @"nn_tensor_logical_not_i32",
		};
		for (NSUInteger i = 0; i < NNMetalTensorBroadcastCount; i++) {
			nnMetalTensorBroadcastPipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalTensorBroadcastPipelines[i] == nil) {
				strlcpy(nnMetalTensorBroadcastError, nnMetalLastError, sizeof(nnMetalTensorBroadcastError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalTensorBroadcastPipelines[j] release];
					nnMetalTensorBroadcastPipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

// Tensor reduce-sum pipelines compile lazily with fastMathEnabled = NO.
static void nn_metal_initialize_tensor_reduce_sum(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalTensorReduceSumSource];
		MTLCompileOptions *options = nn_metal_new_compile_options();
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile tensor reduce sum library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorReduceSumError, nnMetalLastError, sizeof(nnMetalTensorReduceSumError));
			return;
		}

		NSString *names[NNMetalTensorReduceSumCount] = {
			[NNMetalTensorReduceSumLastAxis] = @"nn_tensor_reduce_sum_last_axis",
			[NNMetalTensorReduceSumLastAxisF16] = @"nn_tensor_reduce_sum_last_axis_f16",
			[NNMetalTensorReduceSumStridedTG] = @"nn_tensor_reduce_sum_strided_tg",
			[NNMetalTensorReduceSumStridedTGF16] = @"nn_tensor_reduce_sum_strided_tg_f16",
			[NNMetalTensorReduceSumStrided] = @"nn_tensor_reduce_sum_strided",
			[NNMetalTensorReduceSumStridedF16] = @"nn_tensor_reduce_sum_strided_f16",
			[NNMetalTensorReduceSumLastAxisI32] = @"nn_tensor_reduce_sum_last_axis_i32",
			[NNMetalTensorReduceSumStridedTGI32] = @"nn_tensor_reduce_sum_strided_tg_i32",
			[NNMetalTensorReduceSumStridedI32] = @"nn_tensor_reduce_sum_strided_i32",
		};
		for (NSUInteger i = 0; i < NNMetalTensorReduceSumCount; i++) {
			nnMetalTensorReduceSumPipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalTensorReduceSumPipelines[i] == nil) {
				strlcpy(nnMetalTensorReduceSumError, nnMetalLastError, sizeof(nnMetalTensorReduceSumError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalTensorReduceSumPipelines[j] release];
					nnMetalTensorReduceSumPipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

// Tensor reduce-minmax pipelines compile lazily with fastMathEnabled = NO.
static void nn_metal_initialize_tensor_reduce_minmax(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalTensorReduceMinMaxSource];
		MTLCompileOptions *options = nn_metal_new_compile_options();
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile tensor reduce minmax library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorReduceMinMaxError, nnMetalLastError, sizeof(nnMetalTensorReduceMinMaxError));
			return;
		}
		NSString *names[NNMetalTensorReduceMinMaxCount] = {
			[NNMetalTensorReduceMinMaxLastAxis] = @"nn_tensor_reduce_minmax_last_axis",
			[NNMetalTensorReduceMinMaxLastAxisF16] = @"nn_tensor_reduce_minmax_last_axis_f16",
			[NNMetalTensorReduceMinMaxStridedTG] = @"nn_tensor_reduce_minmax_strided_tg",
			[NNMetalTensorReduceMinMaxStridedTGF16] = @"nn_tensor_reduce_minmax_strided_tg_f16",
			[NNMetalTensorReduceMinMaxStrided] = @"nn_tensor_reduce_minmax_strided",
			[NNMetalTensorReduceMinMaxStridedF16] = @"nn_tensor_reduce_minmax_strided_f16",
		};
		for (NSUInteger i = 0; i < NNMetalTensorReduceMinMaxCount; i++) {
			nnMetalTensorReduceMinMaxPipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalTensorReduceMinMaxPipelines[i] == nil) {
				strlcpy(nnMetalTensorReduceMinMaxError, nnMetalLastError, sizeof(nnMetalTensorReduceMinMaxError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalTensorReduceMinMaxPipelines[j] release];
					nnMetalTensorReduceMinMaxPipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

// Tensor grid_sample_2d pipelines compile lazily with fastMathEnabled = NO.
static void nn_metal_initialize_tensor_grid_sample_2d(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalTensorGridSample2DSource];
		MTLCompileOptions *options = nn_metal_new_compile_options();
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile tensor grid sample 2d library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorGridSample2DError, nnMetalLastError, sizeof(nnMetalTensorGridSample2DError));
			return;
		}
		NSString *names[NNMetalTensorGridSample2DCount] = {
			[NNMetalTensorGridSample2DF32] = @"nn_tensor_grid_sample_2d_f32",
			[NNMetalTensorGridSample2DF16] = @"nn_tensor_grid_sample_2d_f16",
		};
		for (NSUInteger i = 0; i < NNMetalTensorGridSample2DCount; i++) {
			nnMetalTensorGridSample2DPipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalTensorGridSample2DPipelines[i] == nil) {
				strlcpy(nnMetalTensorGridSample2DError, nnMetalLastError, sizeof(nnMetalTensorGridSample2DError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalTensorGridSample2DPipelines[j] release];
					nnMetalTensorGridSample2DPipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

// Tensor topk pipelines compile lazily with fastMathEnabled = NO.
static void nn_metal_initialize_tensor_topk(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalTensorTopKSource];
		MTLCompileOptions *options = nn_metal_new_compile_options();
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile tensor topk library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorTopKError, nnMetalLastError, sizeof(nnMetalTensorTopKError));
			return;
		}
		NSString *names[NNMetalTensorTopKCount] = {
			[NNMetalTensorTopKStreamF32] = @"nn_tensor_topk_stream_f32",
			[NNMetalTensorTopKStreamF16] = @"nn_tensor_topk_stream_f16",
			[NNMetalTensorTopKFullF32] = @"nn_tensor_topk_full_f32",
			[NNMetalTensorTopKFullF16] = @"nn_tensor_topk_full_f16",
			[NNMetalTensorTopKStage1F32] = @"nn_tensor_topk_stage1_f32",
			[NNMetalTensorTopKStage1F16] = @"nn_tensor_topk_stage1_f16",
			[NNMetalTensorTopKStage2F32] = @"nn_tensor_topk_stage2_f32",
			[NNMetalTensorTopKStage2F16] = @"nn_tensor_topk_stage2_f16",
			[NNMetalTensorTopKGlobalInitF32] = @"nn_tensor_topk_global_init_f32",
			[NNMetalTensorTopKGlobalInitF16] = @"nn_tensor_topk_global_init_f16",
			[NNMetalTensorTopKGlobalStep] = @"nn_tensor_topk_global_step",
			[NNMetalTensorTopKGlobalLocalMerge] = @"nn_tensor_topk_global_local_merge",
			[NNMetalTensorTopKGlobalExtractF32] = @"nn_tensor_topk_global_extract_f32",
			[NNMetalTensorTopKGlobalExtractF16] = @"nn_tensor_topk_global_extract_f16",
		};
		for (NSUInteger i = 0; i < NNMetalTensorTopKCount; i++) {
			nnMetalTensorTopKPipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalTensorTopKPipelines[i] == nil) {
				strlcpy(nnMetalTensorTopKError, nnMetalLastError, sizeof(nnMetalTensorTopKError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalTensorTopKPipelines[j] release];
					nnMetalTensorTopKPipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

// Tensor gather_elements pipelines compile lazily with fastMathEnabled = NO.
static void nn_metal_initialize_tensor_gather_elements(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalTensorGatherElementsSource];
		MTLCompileOptions *options = nn_metal_new_compile_options();
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile tensor gather elements library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorGatherElementsError, nnMetalLastError, sizeof(nnMetalTensorGatherElementsError));
			return;
		}
		NSString *names[NNMetalTensorGatherElementsCount] = {
			[NNMetalTensorGatherElements3DU32] = @"nn_tensor_gather_elements_3d_u32",
			[NNMetalTensorGatherElements3DU16] = @"nn_tensor_gather_elements_3d_u16",
			[NNMetalTensorGatherElementsNDU32] = @"nn_tensor_gather_elements_nd_u32",
			[NNMetalTensorGatherElementsNDU16] = @"nn_tensor_gather_elements_nd_u16",
		};
		for (NSUInteger i = 0; i < NNMetalTensorGatherElementsCount; i++) {
			nnMetalTensorGatherElementsPipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalTensorGatherElementsPipelines[i] == nil) {
				strlcpy(nnMetalTensorGatherElementsError, nnMetalLastError, sizeof(nnMetalTensorGatherElementsError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalTensorGatherElementsPipelines[j] release];
					nnMetalTensorGatherElementsPipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

// Tensor tile pipelines compile lazily with fastMathEnabled = NO.
static void nn_metal_initialize_tensor_tile(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalTensorTileSource];
		MTLCompileOptions *options = nn_metal_new_compile_options();
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile tensor tile library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorTileError, nnMetalLastError, sizeof(nnMetalTensorTileError));
			return;
		}
		NSString *names[NNMetalTensorTileCount] = {
			[NNMetalTensorTileU32] = @"nn_tensor_tile_u32",
			[NNMetalTensorTileU16] = @"nn_tensor_tile_u16",
		};
		for (NSUInteger i = 0; i < NNMetalTensorTileCount; i++) {
			nnMetalTensorTilePipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalTensorTilePipelines[i] == nil) {
				strlcpy(nnMetalTensorTileError, nnMetalLastError, sizeof(nnMetalTensorTileError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalTensorTilePipelines[j] release];
					nnMetalTensorTilePipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

// Tensor slice-axis pipelines compile lazily with fastMathEnabled = NO.
static void nn_metal_initialize_tensor_slice_axis(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalTensorSliceAxisSource];
		MTLCompileOptions *options = nn_metal_new_compile_options();
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile tensor slice axis library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorSliceAxisError, nnMetalLastError, sizeof(nnMetalTensorSliceAxisError));
			return;
		}

		NSString *names[NNMetalTensorSliceAxisCount] = {
			[NNMetalTensorSliceAxisU32] = @"nn_tensor_slice_axis_u32",
			[NNMetalTensorSliceAxisU16] = @"nn_tensor_slice_axis_u16",
		};
		for (NSUInteger i = 0; i < NNMetalTensorSliceAxisCount; i++) {
			nnMetalTensorSliceAxisPipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalTensorSliceAxisPipelines[i] == nil) {
				strlcpy(nnMetalTensorSliceAxisError, nnMetalLastError, sizeof(nnMetalTensorSliceAxisError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalTensorSliceAxisPipelines[j] release];
					nnMetalTensorSliceAxisPipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

// Tensor pad pipelines compile lazily with fastMathEnabled = NO.
static void nn_metal_initialize_tensor_pad(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalTensorPadSource];
		MTLCompileOptions *options = nn_metal_new_compile_options();
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile tensor pad library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorPadError, nnMetalLastError, sizeof(nnMetalTensorPadError));
			return;
		}
		NSString *names[NNMetalTensorPadCount] = {
			[NNMetalTensorPadF32] = @"nn_tensor_pad_f32",
			[NNMetalTensorPadF16] = @"nn_tensor_pad_f16",
		};
		for (NSUInteger i = 0; i < NNMetalTensorPadCount; i++) {
			nnMetalTensorPadPipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalTensorPadPipelines[i] == nil) {
				strlcpy(nnMetalTensorPadError, nnMetalLastError, sizeof(nnMetalTensorPadError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalTensorPadPipelines[j] release];
					nnMetalTensorPadPipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

// Tensor where pipelines compile lazily with fastMathEnabled = NO.
static void nn_metal_initialize_tensor_where(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalTensorWhereSource];
		MTLCompileOptions *options = nn_metal_new_compile_options();
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile tensor where library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorWhereError, nnMetalLastError, sizeof(nnMetalTensorWhereError));
			return;
		}

		NSString *names[NNMetalTensorWhereCount] = {
			[NNMetalTensorWhereContiguous] = @"nn_tensor_where_contiguous",
			[NNMetalTensorWhereGeneral] = @"nn_tensor_where_general",
			[NNMetalTensorWhereContiguousF16] = @"nn_tensor_where_contiguous_f16",
			[NNMetalTensorWhereGeneralF16] = @"nn_tensor_where_general_f16",
			[NNMetalTensorWhereContiguousCondI32F32] = @"nn_tensor_where_contiguous_cond_i32_f32",
			[NNMetalTensorWhereGeneralCondI32F32] = @"nn_tensor_where_general_cond_i32_f32",
			[NNMetalTensorWhereContiguousCondI32F16] = @"nn_tensor_where_contiguous_cond_i32_f16",
			[NNMetalTensorWhereGeneralCondI32F16] = @"nn_tensor_where_general_cond_i32_f16",
			[NNMetalTensorWhereContiguousI32] = @"nn_tensor_where_contiguous_i32",
			[NNMetalTensorWhereGeneralI32] = @"nn_tensor_where_general_i32",
		};
		for (NSUInteger i = 0; i < NNMetalTensorWhereCount; i++) {
			nnMetalTensorWherePipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalTensorWherePipelines[i] == nil) {
				strlcpy(nnMetalTensorWhereError, nnMetalLastError, sizeof(nnMetalTensorWhereError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalTensorWherePipelines[j] release];
					nnMetalTensorWherePipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

// Tensor softmax pipelines compile lazily with fastMathEnabled = NO.
static void nn_metal_initialize_tensor_softmax(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalTensorSoftmaxSource];
		MTLCompileOptions *options = nn_metal_new_compile_options();
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile tensor softmax library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorSoftmaxError, nnMetalLastError, sizeof(nnMetalTensorSoftmaxError));
			return;
		}

		NSString *names[NNMetalTensorSoftmaxCount] = {
			[NNMetalTensorSoftmaxLastAxis] = @"nn_tensor_softmax_last_axis",
			[NNMetalTensorSoftmaxStrided] = @"nn_tensor_softmax_strided",
			[NNMetalTensorSoftmaxLastAxisF16] = @"nn_tensor_softmax_last_axis_f16",
			[NNMetalTensorSoftmaxStridedF16] = @"nn_tensor_softmax_strided_f16",
		};
		for (NSUInteger i = 0; i < NNMetalTensorSoftmaxCount; i++) {
			nnMetalTensorSoftmaxPipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalTensorSoftmaxPipelines[i] == nil) {
				strlcpy(nnMetalTensorSoftmaxError, nnMetalLastError, sizeof(nnMetalTensorSoftmaxError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalTensorSoftmaxPipelines[j] release];
					nnMetalTensorSoftmaxPipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

// Tensor LayerNorm pipeline compiles lazily with fastMathEnabled = NO.
static void nn_metal_initialize_tensor_layernorm(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalTensorLayerNormSource];
		MTLCompileOptions *options = nn_metal_new_compile_options();
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile tensor LayerNorm library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorLayerNormError, nnMetalLastError, sizeof(nnMetalTensorLayerNormError));
			return;
		}
		nnMetalTensorLayerNormPipeline = nn_metal_new_pipeline(library, @"nn_tensor_layer_norm");
		if (nnMetalTensorLayerNormPipeline == nil) {
			strlcpy(nnMetalTensorLayerNormError, nnMetalLastError, sizeof(nnMetalTensorLayerNormError));
		} else {
			nnMetalTensorLayerNormF16Pipeline = nn_metal_new_pipeline(library, @"nn_tensor_layer_norm_f16");
			nnMetalTensorLayerNormChFirstPipeline = nn_metal_new_pipeline(library, @"nn_tensor_layer_norm_channel_first");
			nnMetalTensorLayerNormChFirstF16Pipeline = nn_metal_new_pipeline(library, @"nn_tensor_layer_norm_channel_first_f16");
			if (nnMetalTensorLayerNormF16Pipeline == nil ||
				nnMetalTensorLayerNormChFirstPipeline == nil ||
				nnMetalTensorLayerNormChFirstF16Pipeline == nil) {
				strlcpy(nnMetalTensorLayerNormError, nnMetalLastError, sizeof(nnMetalTensorLayerNormError));
				[nnMetalTensorLayerNormPipeline release];
				nnMetalTensorLayerNormPipeline = nil;
				[nnMetalTensorLayerNormF16Pipeline release];
				nnMetalTensorLayerNormF16Pipeline = nil;
				[nnMetalTensorLayerNormChFirstPipeline release];
				nnMetalTensorLayerNormChFirstPipeline = nil;
				[nnMetalTensorLayerNormChFirstF16Pipeline release];
				nnMetalTensorLayerNormChFirstF16Pipeline = nil;
				nnMetalTensorLayerNormChFirstF16Pipeline = nil;
			}
		}
		[library release];
	}
}

// Tensor AddRMSNorm pipelines compile lazily with fastMathEnabled = NO.
static void nn_metal_initialize_tensor_add_rmsnorm(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalTensorAddRMSNormSource];
		MTLCompileOptions *options = nn_metal_new_compile_options();
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile tensor AddRMSNorm library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorAddRMSNormError, nnMetalLastError, sizeof(nnMetalTensorAddRMSNormError));
			return;
		}
		NSString *names[NNMetalTensorAddRMSNormCount] = {
			[NNMetalTensorAddRMSNormF32] = @"nn_tensor_add_rms_norm",
			[NNMetalTensorAddRMSNormF16] = @"nn_tensor_add_rms_norm_f16",
		};
		for (NSUInteger i = 0; i < NNMetalTensorAddRMSNormCount; i++) {
			nnMetalTensorAddRMSNormPipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalTensorAddRMSNormPipelines[i] == nil) {
				strlcpy(nnMetalTensorAddRMSNormError, nnMetalLastError, sizeof(nnMetalTensorAddRMSNormError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalTensorAddRMSNormPipelines[j] release];
					nnMetalTensorAddRMSNormPipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

static void nn_metal_initialize_v046_fusions(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalV046FusionsSource];
		MTLCompileOptions *options = nn_metal_new_compile_options();
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile v0.46 fusions library: %@", [error localizedDescription]]);
			strlcpy(nnMetalV046Error, nnMetalLastError, sizeof(nnMetalV046Error));
			return;
		}
		NSString *names[NNMetalV046Count] = {
			[NNMetalV046CSResAddF32] = @"nn_v46_cs_res_add_f32",
			[NNMetalV046CSResAddF16] = @"nn_v46_cs_res_add_f16",
			[NNMetalV046CSAddLNF32] = @"nn_v46_cs_add_ln_f32",
			[NNMetalV046CSAddLNF16] = @"nn_v46_cs_add_ln_f16",
			[NNMetalV046SplitQKVF32] = @"nn_v46_split_qkv_f32",
			[NNMetalV046SplitQKVF16] = @"nn_v46_split_qkv_f16",
			[NNMetalV046GS2DWReduceF32] = @"nn_v46_gs2d_wreduce_f32",
			[NNMetalV046GS2DWReduceF16] = @"nn_v46_gs2d_wreduce_f16",
			[NNMetalV046InvSigAddSigF32] = @"nn_v46_inv_sig_add_sig_f32",
			[NNMetalV046InvSigAddSigF16] = @"nn_v46_inv_sig_add_sig_f16",
			[NNMetalV046BMMEpF32F32] = @"nn_v46_bmm_ep_f32_f32",
			[NNMetalV046BMMEpF32F16] = @"nn_v46_bmm_ep_f32_f16",
			[NNMetalV046BMMEpF32BF16] = @"nn_v46_bmm_ep_f32_bf16",
			[NNMetalV046BMMEpF16F16] = @"nn_v46_bmm_ep_f16_f16",
			[NNMetalV046BMMEpF16F32] = @"nn_v46_bmm_ep_f16_f32",
		};
		for (NSUInteger i = 0; i < NNMetalV046Count; i++) {
			nnMetalV046Pipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalV046Pipelines[i] == nil) {
				strlcpy(nnMetalV046Error, nnMetalLastError, sizeof(nnMetalV046Error));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalV046Pipelines[j] release];
					nnMetalV046Pipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

static void nn_metal_initialize_tensor_add_layernorm(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalTensorAddLayerNormSource];
		MTLCompileOptions *options = nn_metal_new_compile_options();
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile tensor AddLayerNorm library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorAddLayerNormError, nnMetalLastError, sizeof(nnMetalTensorAddLayerNormError));
			return;
		}
		NSString *names[NNMetalTensorAddLayerNormCount] = {
			[NNMetalTensorAddLayerNormF32] = @"nn_tensor_add_layer_norm",
			[NNMetalTensorAddLayerNormF16] = @"nn_tensor_add_layer_norm_f16",
		};
		for (NSUInteger i = 0; i < NNMetalTensorAddLayerNormCount; i++) {
			nnMetalTensorAddLayerNormPipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalTensorAddLayerNormPipelines[i] == nil) {
				strlcpy(nnMetalTensorAddLayerNormError, nnMetalLastError, sizeof(nnMetalTensorAddLayerNormError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalTensorAddLayerNormPipelines[j] release];
					nnMetalTensorAddLayerNormPipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

static void nn_metal_initialize_matmul_epilogue(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalMatMulEpilogueSource];
		MTLCompileOptions *options = nn_metal_new_compile_options();
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile MatMulBiasAct library: %@", [error localizedDescription]]);
			strlcpy(nnMetalMatMulEpError, nnMetalLastError, sizeof(nnMetalMatMulEpError));
			return;
		}
		NSString *names[NNMetalMatMulEpCount] = {
			[NNMetalMatMulEpF32NN] = @"nn_matmul_ep_f32_nn",
			[NNMetalMatMulEpF32NT] = @"nn_matmul_ep_f32_nt",
			[NNMetalMatMulEpF32F16NN] = @"nn_matmul_ep_f32_f16_nn",
			[NNMetalMatMulEpF32F16NT] = @"nn_matmul_ep_f32_f16_nt",
			[NNMetalMatMulEpF32BF16NN] = @"nn_matmul_ep_f32_bf16_nn",
			[NNMetalMatMulEpF32BF16NT] = @"nn_matmul_ep_f32_bf16_nt",
			[NNMetalMatMulEpF16NN] = @"nn_matmul_ep_f16_nn",
			[NNMetalMatMulEpF16NT] = @"nn_matmul_ep_f16_nt",
			[NNMetalMatMulEpF16F32NN] = @"nn_matmul_ep_f16_f32_nn",
			[NNMetalMatMulEpF16F32NT] = @"nn_matmul_ep_f16_f32_nt",
		};
		for (NSUInteger i = 0; i < NNMetalMatMulEpCount; i++) {
			nnMetalMatMulEpPipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalMatMulEpPipelines[i] == nil) {
				strlcpy(nnMetalMatMulEpError, nnMetalLastError, sizeof(nnMetalMatMulEpError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalMatMulEpPipelines[j] release];
					nnMetalMatMulEpPipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

// Tensor ArgMax pipelines compile lazily with fastMathEnabled = NO.
static void nn_metal_initialize_tensor_argmax(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalTensorArgMaxSource];
		MTLCompileOptions *options = nn_metal_new_compile_options();
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile tensor ArgMax library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorArgMaxError, nnMetalLastError, sizeof(nnMetalTensorArgMaxError));
			return;
		}
		NSString *names[NNMetalTensorArgMaxCount] = {
			[NNMetalTensorArgMaxF32] = @"nn_tensor_argmax_f32",
			[NNMetalTensorArgMaxF16] = @"nn_tensor_argmax_f16",
			[NNMetalTensorArgMaxStage1F32] = @"nn_tensor_argmax_stage1_f32",
			[NNMetalTensorArgMaxStage1F16] = @"nn_tensor_argmax_stage1_f16",
			[NNMetalTensorArgMaxStage2] = @"nn_tensor_argmax_stage2",
		};
		for (NSUInteger i = 0; i < NNMetalTensorArgMaxCount; i++) {
			nnMetalTensorArgMaxPipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalTensorArgMaxPipelines[i] == nil) {
				strlcpy(nnMetalTensorArgMaxError, nnMetalLastError, sizeof(nnMetalTensorArgMaxError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalTensorArgMaxPipelines[j] release];
					nnMetalTensorArgMaxPipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

// Tensor BatchNorm pipelines compile lazily with fastMathEnabled = NO.
static void nn_metal_initialize_tensor_batchnorm(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalTensorBatchNormSource];
		MTLCompileOptions *options = nn_metal_new_compile_options();
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile tensor BatchNorm library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorBatchNormError, nnMetalLastError, sizeof(nnMetalTensorBatchNormError));
			return;
		}
		NSString *names[NNMetalTensorBatchNormCount] = {
			[NNMetalTensorBatchNorm] = @"nn_tensor_batch_norm",
			[NNMetalTensorBatchNormVec4] = @"nn_tensor_batch_norm_vec4",
			[NNMetalTensorBatchNormF16] = @"nn_tensor_batch_norm_f16",
			[NNMetalTensorBatchNormF16Vec4] = @"nn_tensor_batch_norm_f16_vec4",
		};
		for (NSUInteger i = 0; i < NNMetalTensorBatchNormCount; i++) {
			nnMetalTensorBatchNormPipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalTensorBatchNormPipelines[i] == nil) {
				strlcpy(nnMetalTensorBatchNormError, nnMetalLastError, sizeof(nnMetalTensorBatchNormError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalTensorBatchNormPipelines[j] release];
					nnMetalTensorBatchNormPipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

// Tensor Pool2D pipelines compile lazily with fastMathEnabled = NO.
static void nn_metal_initialize_tensor_pool2d(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalTensorPool2DSource];
		MTLCompileOptions *options = nn_metal_new_compile_options();
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile tensor Pool2D library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorPool2DError, nnMetalLastError, sizeof(nnMetalTensorPool2DError));
			return;
		}
		NSString *names[NNMetalTensorPool2DCount] = {
			[NNMetalTensorMaxPool2D] = @"nn_tensor_max_pool2d",
			[NNMetalTensorAvgPool2D] = @"nn_tensor_avg_pool2d",
			[NNMetalTensorMaxPool2DF16] = @"nn_tensor_max_pool2d_f16",
			[NNMetalTensorAvgPool2DF16] = @"nn_tensor_avg_pool2d_f16",
		};
		for (NSUInteger i = 0; i < NNMetalTensorPool2DCount; i++) {
			nnMetalTensorPool2DPipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalTensorPool2DPipelines[i] == nil) {
				strlcpy(nnMetalTensorPool2DError, nnMetalLastError, sizeof(nnMetalTensorPool2DError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalTensorPool2DPipelines[j] release];
					nnMetalTensorPool2DPipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

// Tensor Cast pipelines compile lazily with fastMathEnabled = NO.
static void nn_metal_initialize_tensor_cast(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalTensorCastSource];
		MTLCompileOptions *options = nn_metal_new_compile_options();
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile tensor Cast library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorCastError, nnMetalLastError, sizeof(nnMetalTensorCastError));
			return;
		}
		NSString *names[NNMetalTensorCastCount] = {
			[NNMetalTensorCastF32ToF16] = @"nn_tensor_cast_f32_to_f16",
			[NNMetalTensorCastF32ToF16Vec4] = @"nn_tensor_cast_f32_to_f16_vec4",
			[NNMetalTensorCastF16ToF32] = @"nn_tensor_cast_f16_to_f32",
			[NNMetalTensorCastF16ToF32Vec4] = @"nn_tensor_cast_f16_to_f32_vec4",
			[NNMetalTensorCastF32ToBF16] = @"nn_tensor_cast_f32_to_bf16",
			[NNMetalTensorCastF32ToBF16Vec4] = @"nn_tensor_cast_f32_to_bf16_vec4",
			[NNMetalTensorCastBF16ToF32] = @"nn_tensor_cast_bf16_to_f32",
			[NNMetalTensorCastBF16ToF32Vec4] = @"nn_tensor_cast_bf16_to_f32_vec4",
			[NNMetalTensorCastF16ToBF16] = @"nn_tensor_cast_f16_to_bf16",
			[NNMetalTensorCastF16ToBF16Vec4] = @"nn_tensor_cast_f16_to_bf16_vec4",
			[NNMetalTensorCastBF16ToF16] = @"nn_tensor_cast_bf16_to_f16",
			[NNMetalTensorCastBF16ToF16Vec4] = @"nn_tensor_cast_bf16_to_f16_vec4",
			[NNMetalTensorCastF32ToI32] = @"nn_tensor_cast_f32_to_i32",
			[NNMetalTensorCastF32ToI32Vec4] = @"nn_tensor_cast_f32_to_i32_vec4",
			[NNMetalTensorCastI32ToF32] = @"nn_tensor_cast_i32_to_f32",
			[NNMetalTensorCastI32ToF32Vec4] = @"nn_tensor_cast_i32_to_f32_vec4",
			[NNMetalTensorCastF16ToI32] = @"nn_tensor_cast_f16_to_i32",
			[NNMetalTensorCastF16ToI32Vec4] = @"nn_tensor_cast_f16_to_i32_vec4",
			[NNMetalTensorCastI32ToF16] = @"nn_tensor_cast_i32_to_f16",
			[NNMetalTensorCastI32ToF16Vec4] = @"nn_tensor_cast_i32_to_f16_vec4",
		};
		for (NSUInteger i = 0; i < NNMetalTensorCastCount; i++) {
			nnMetalTensorCastPipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalTensorCastPipelines[i] == nil) {
				strlcpy(nnMetalTensorCastError, nnMetalLastError, sizeof(nnMetalTensorCastError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalTensorCastPipelines[j] release];
					nnMetalTensorCastPipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

// Tensor Conv2D pipelines compile lazily with fastMathEnabled = NO.
static void nn_metal_initialize_tensor_conv2d(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalTensorConv2DSource];
		MTLCompileOptions *options = nn_metal_new_compile_options();
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile tensor Conv2D library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorConv2DError, nnMetalLastError, sizeof(nnMetalTensorConv2DError));
			return;
		}
		NSString *names[NNMetalTensorConv2DCount] = {
			[NNMetalTensorConv2DDirectF32] = @"nn_conv2d_direct_f32",
			[NNMetalTensorConv2DDirectF16] = @"nn_conv2d_direct_f16",
			[NNMetalTensorConv2DDirectBF16] = @"nn_conv2d_direct_bf16",
			[NNMetalTensorConv2DImplicitGEMMF32] = @"nn_conv2d_implicit_gemm_f32",
			[NNMetalTensorConv2DImplicitGEMMF16] = @"nn_conv2d_implicit_gemm_f16",
			[NNMetalTensorConv2DImplicitGEMMBF16] = @"nn_conv2d_implicit_gemm_bf16",
			[NNMetalTensorConv2D1x1F32] = @"nn_conv2d_1x1_f32",
			[NNMetalTensorConv2D1x1F16] = @"nn_conv2d_1x1_f16",
			[NNMetalTensorConv2D1x1BF16] = @"nn_conv2d_1x1_bf16",
			[NNMetalTensorConv2DDirectIOF16] = @"nn_conv2d_direct_io_f16",
			[NNMetalTensorConv2DImplicitGEMMIOF16] = @"nn_conv2d_implicit_gemm_io_f16",
			[NNMetalTensorConv2D1x1IOF16] = @"nn_conv2d_1x1_io_f16",
			[NNMetalTensorConv2DDirectIOF16OutF32] = @"nn_conv2d_direct_io_f16_out_f32",
			[NNMetalTensorConv2DImplicitGEMMIOF16OutF32] = @"nn_conv2d_implicit_gemm_io_f16_out_f32",
			[NNMetalTensorConv2D1x1IOF16OutF32] = @"nn_conv2d_1x1_io_f16_out_f32",
			[NNMetalTensorConv2D1x1IOF16BM32] = @"nn_conv2d_1x1_io_f16_bm32",
			[NNMetalTensorConv2D1x1IOF16BM32OutF32] = @"nn_conv2d_1x1_io_f16_bm32_out_f32",
			[NNMetalTensorConv2D1x1IOF16BM16BN32] = @"nn_conv2d_1x1_io_f16_bm16_bn32",
			[NNMetalTensorConv2D1x1IOF16BM16BN32OutF32] = @"nn_conv2d_1x1_io_f16_bm16_bn32_out_f32",
			[NNMetalTensorConv2DImplicitGEMMIOF16BN32] = @"nn_conv2d_implicit_gemm_io_f16_bn32",
			[NNMetalTensorConv2DImplicitGEMMIOF16BN32OutF32] = @"nn_conv2d_implicit_gemm_io_f16_bn32_out_f32",
			[NNMetalTensorConv2DImplicitGEMMIOF16BM32] = @"nn_conv2d_implicit_gemm_io_f16_bm32",
			[NNMetalTensorConv2DImplicitGEMMIOF16BM32OutF32] = @"nn_conv2d_implicit_gemm_io_f16_bm32_out_f32",
			[NNMetalTensorConv2DDW3x3S1IOF16] = @"nn_conv2d_dw3x3_s1_io_f16",
			[NNMetalTensorConv2DDW3x3S1IOF16OutF32] = @"nn_conv2d_dw3x3_s1_io_f16_out_f32",
			[NNMetalTensorConv2DDW3x3S2IOF16] = @"nn_conv2d_dw3x3_s2_io_f16",
			[NNMetalTensorConv2DDW3x3S2IOF16OutF32] = @"nn_conv2d_dw3x3_s2_io_f16_out_f32",
		};
		for (NSUInteger i = 0; i < NNMetalTensorConv2DCount; i++) {
			nnMetalTensorConv2DPipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalTensorConv2DPipelines[i] == nil) {
				strlcpy(nnMetalTensorConv2DError, nnMetalLastError, sizeof(nnMetalTensorConv2DError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalTensorConv2DPipelines[j] release];
					nnMetalTensorConv2DPipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

// Tensor ConvTranspose2D pipelines compile lazily with fastMathEnabled = NO.
static void nn_metal_initialize_tensor_conv_transpose2d(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalTensorConvTranspose2DSource];
		MTLCompileOptions *options = nn_metal_new_compile_options();
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile tensor ConvTranspose2D library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorConvTranspose2DError, nnMetalLastError, sizeof(nnMetalTensorConvTranspose2DError));
			return;
		}
		NSString *names[NNMetalTensorConvTranspose2DCount] = {
			[NNMetalTensorConvTranspose2DF32] = @"nn_conv_transpose2d_f32",
			[NNMetalTensorConvTranspose2DF16] = @"nn_conv_transpose2d_f16",
			[NNMetalTensorConvTranspose2DGEMMF32] = @"nn_conv_transpose2d_gemm_f32",
			[NNMetalTensorConvTranspose2DGEMMF16] = @"nn_conv_transpose2d_gemm_f16",
		};
		for (NSUInteger i = 0; i < NNMetalTensorConvTranspose2DCount; i++) {
			nnMetalTensorConvTranspose2DPipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalTensorConvTranspose2DPipelines[i] == nil) {
				strlcpy(nnMetalTensorConvTranspose2DError, nnMetalLastError, sizeof(nnMetalTensorConvTranspose2DError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalTensorConvTranspose2DPipelines[j] release];
					nnMetalTensorConvTranspose2DPipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

// Tensor 2D bilinear/bicubic resize pipelines compile lazily with fastMathEnabled = NO.
static void nn_metal_initialize_dynamic_quantize(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalDynamicQuantizeSource];
		MTLCompileOptions *options = nn_metal_new_compile_options();
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile dynamic quantize library: %@", [error localizedDescription]]);
			strlcpy(nnMetalDynamicQuantizeError, nnMetalLastError, sizeof(nnMetalDynamicQuantizeError));
			return;
		}
		NSString *names[NNMetalDynamicQuantizeCount] = {
			[NNMetalDynamicQuantizeStage1] = @"nn_dynamic_quantize_reduce_stage1",
			[NNMetalDynamicQuantizeStage2] = @"nn_dynamic_quantize_reduce_stage2",
			[NNMetalDynamicQuantizeApplyF32] = @"nn_dynamic_quantize_apply_f32",
			[NNMetalDynamicQuantizeApplyF16] = @"nn_dynamic_quantize_apply_f16",
		};
		for (NSUInteger i = 0; i < NNMetalDynamicQuantizeCount; i++) {
			nnMetalDynamicQuantizePipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalDynamicQuantizePipelines[i] == nil) {
				strlcpy(nnMetalDynamicQuantizeError, nnMetalLastError, sizeof(nnMetalDynamicQuantizeError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalDynamicQuantizePipelines[j] release];
					nnMetalDynamicQuantizePipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

static void nn_metal_initialize_tensor_resize(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalTensorResizeSource];
		MTLCompileOptions *options = nn_metal_new_compile_options();
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile tensor resize library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorResizeError, nnMetalLastError, sizeof(nnMetalTensorResizeError));
			return;
		}
		NSString *names[NNMetalTensorResizeCount] = {
			[NNMetalTensorResizeBilinear2DF32] = @"nn_tensor_resize_bilinear_2d",
			[NNMetalTensorResizeBilinear2DF16] = @"nn_tensor_resize_bilinear_2d_f16",
			[NNMetalTensorResizeBicubic2DF32] = @"nn_tensor_resize_bicubic_2d",
			[NNMetalTensorResizeBicubic2DF16] = @"nn_tensor_resize_bicubic_2d_f16",
		};
		for (NSUInteger i = 0; i < NNMetalTensorResizeCount; i++) {
			nnMetalTensorResizePipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalTensorResizePipelines[i] == nil) {
				strlcpy(nnMetalTensorResizeError, nnMetalLastError, sizeof(nnMetalTensorResizeError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalTensorResizePipelines[j] release];
					nnMetalTensorResizePipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

// Tensor transpose pipelines compile lazily with fastMathEnabled = NO.
static void nn_metal_initialize_tensor_transpose(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalTensorTransposeSource];
		MTLCompileOptions *options = nn_metal_new_compile_options();
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile tensor transpose library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorTransposeError, nnMetalLastError, sizeof(nnMetalTensorTransposeError));
			return;
		}

		NSString *names[NNMetalTensorTransposeCount] = {
			[NNMetalTensorTranspose2DU32] = @"nn_tensor_transpose_2d_u32",
			[NNMetalTensorTranspose2DU16] = @"nn_tensor_transpose_2d_u16",
			[NNMetalTensorTransposeGeneralU32] = @"nn_tensor_transpose_general_u32",
			[NNMetalTensorTransposeGeneralU16] = @"nn_tensor_transpose_general_u16",
		};
		for (NSUInteger i = 0; i < NNMetalTensorTransposeCount; i++) {
			nnMetalTensorTransposePipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalTensorTransposePipelines[i] == nil) {
				strlcpy(nnMetalTensorTransposeError, nnMetalLastError, sizeof(nnMetalTensorTransposeError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalTensorTransposePipelines[j] release];
					nnMetalTensorTransposePipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

// Tensor concat pipelines compile lazily with fastMathEnabled = NO.
static void nn_metal_initialize_tensor_concat(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalTensorConcatSource];
		MTLCompileOptions *options = nn_metal_new_compile_options();
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile tensor concat library: %@", [error localizedDescription]]);
			strlcpy(nnMetalTensorConcatError, nnMetalLastError, sizeof(nnMetalTensorConcatError));
			return;
		}

		NSString *names[NNMetalTensorConcatCount] = {
			[NNMetalTensorConcatU32] = @"nn_tensor_concat_u32",
			[NNMetalTensorConcatU16] = @"nn_tensor_concat_u16",
		};
		for (NSUInteger i = 0; i < NNMetalTensorConcatCount; i++) {
			nnMetalTensorConcatPipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalTensorConcatPipelines[i] == nil) {
				strlcpy(nnMetalTensorConcatError, nnMetalLastError, sizeof(nnMetalTensorConcatError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalTensorConcatPipelines[j] release];
					nnMetalTensorConcatPipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

// MatMulLeftTranspose and batched MatMul pipelines compile lazily with fastMathEnabled = NO.
static void nn_metal_initialize_batched_matmul(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalBatchedMatMulSource];
		MTLCompileOptions *options = nn_metal_new_compile_options();
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile batched matmul library: %@", [error localizedDescription]]);
			strlcpy(nnMetalBatchedMatMulError, nnMetalLastError, sizeof(nnMetalBatchedMatMulError));
			return;
		}

		NSString *names[NNMetalBatchedMatMulCount] = {
			[NNMetalMatMulLeftTransposeF32] = @"nn_matmul_left_transpose_f32",
			[NNMetalMatMulLeftTransposeF16] = @"nn_matmul_left_transpose_f16",
			[NNMetalMatMulLeftTransposeBF16] = @"nn_matmul_left_transpose_bf16",
			[NNMetalMatMulLeftTransposeF32Tiled] = @"nn_matmul_left_transpose_f32_tiled",
			[NNMetalMatMulLeftTransposeF16Tiled] = @"nn_matmul_left_transpose_f16_tiled",
			[NNMetalMatMulLeftTransposeBF16Tiled] = @"nn_matmul_left_transpose_bf16_tiled",
			[NNMetalBatchedMatMulF32] = @"nn_batched_matmul_f32",
			[NNMetalBatchedMatMulF16] = @"nn_batched_matmul_f16",
			[NNMetalBatchedMatMulBF16] = @"nn_batched_matmul_bf16",
			[NNMetalBatchedMatMulF32TiledNN] = @"nn_batched_matmul_f32_tiled_nn",
			[NNMetalBatchedMatMulF32TiledNT] = @"nn_batched_matmul_f32_tiled_nt",
			[NNMetalBatchedMatMulF16TiledNN] = @"nn_batched_matmul_f16_tiled_nn",
			[NNMetalBatchedMatMulF16TiledNT] = @"nn_batched_matmul_f16_tiled_nt",
			[NNMetalBatchedMatMulBF16TiledNN] = @"nn_batched_matmul_bf16_tiled_nn",
			[NNMetalBatchedMatMulBF16TiledNT] = @"nn_batched_matmul_bf16_tiled_nt",
			[NNMetalBatchedMatMulF16Act] = @"nn_batched_matmul_f16_act",
			[NNMetalBatchedMatMulF16ActTiledNN] = @"nn_batched_matmul_f16_act_tiled_nn",
			[NNMetalBatchedMatMulF16ActTiledNT] = @"nn_batched_matmul_f16_act_tiled_nt",
			[NNMetalBatchedMatMulF32GemvNN] = @"nn_batched_matmul_f32_gemv_nn",
			[NNMetalBatchedMatMulF32GemvNT] = @"nn_batched_matmul_f32_gemv_nt",
			[NNMetalBatchedMatMulF16GemvNN] = @"nn_batched_matmul_f16_gemv_nn",
			[NNMetalBatchedMatMulF16GemvNT] = @"nn_batched_matmul_f16_gemv_nt",
			[NNMetalBatchedMatMulBF16GemvNN] = @"nn_batched_matmul_bf16_gemv_nn",
			[NNMetalBatchedMatMulBF16GemvNT] = @"nn_batched_matmul_bf16_gemv_nt",
			[NNMetalBatchedMatMulF16ActGemvNN] = @"nn_batched_matmul_f16_act_gemv_nn",
			[NNMetalBatchedMatMulF16ActGemvNT] = @"nn_batched_matmul_f16_act_gemv_nt",
		};
		for (NSUInteger i = 0; i < NNMetalBatchedMatMulCount; i++) {
			nnMetalBatchedMatMulPipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalBatchedMatMulPipelines[i] == nil) {
				strlcpy(nnMetalBatchedMatMulError, nnMetalLastError, sizeof(nnMetalBatchedMatMulError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalBatchedMatMulPipelines[j] release];
					nnMetalBatchedMatMulPipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

// These kernels compile lazily on the existing device, outside ANN startup.
static void nn_metal_initialize_attention_math(void) {
	@autoreleasepool {
		NSError *error = nil;
		NSString *source = [NSString stringWithFormat:@"%s%s", nnMetalShaderHeader, nnMetalAttentionMathSource];
		MTLCompileOptions *options = nn_metal_new_compile_options();
		id<MTLLibrary> library = [nnMetalDevice newLibraryWithSource:source options:options error:&error];
		[options release];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile attention math library: %@", [error localizedDescription]]);
			strlcpy(nnMetalAttentionMathError, nnMetalLastError, sizeof(nnMetalAttentionMathError));
			return;
		}

		NSString *names[NNMetalAttentionMathCount] = {
			[NNMetalTensorRMSNorm] = @"nn_tensor_rms_norm",
			[NNMetalTensorRMSNormFloat16] = @"nn_tensor_rms_norm_f16",
			[NNMetalTensorRMSNormBFloat16] = @"nn_tensor_rms_norm_bf16",
			[NNMetalTensorRotatePairs] = @"nn_tensor_rotate_pairs",
			[NNMetalTensorCausalAttention] = @"nn_tensor_causal_attention",
			[NNMetalTensorCausalAttentionFloat16] = @"nn_tensor_causal_attention_f16",
			[NNMetalTensorGatherRowsFloat16ToFloat32] = @"nn_tensor_gather_rows_f16_to_f32",
			[NNMetalTensorGatherRowsBFloat16ToFloat32] = @"nn_tensor_gather_rows_bf16_to_f32",
			[NNMetalTensorGatherRowsQ8_0ToFloat32] = @"nn_tensor_gather_rows_q8_0_to_f32",
			[NNMetalTensorGatherRowsQ4_0ToFloat32] = @"nn_tensor_gather_rows_q4_0_to_f32",
			[NNMetalTensorGatherRowsQ4_1ToFloat32] = @"nn_tensor_gather_rows_q4_1_to_f32",
			[NNMetalTensorGatherRowsQ4_KToFloat32] = @"nn_tensor_gather_rows_q4_k_to_f32",
			[NNMetalTensorGatherRowsQ6_KToFloat32] = @"nn_tensor_gather_rows_q6_k_to_f32",
			[NNMetalTensorCopyU32] = @"nn_tensor_copy_u32",
			[NNMetalTensorCopyU16] = @"nn_tensor_copy_u16",
			[NNMetalTensorCopyU8] = @"nn_tensor_copy_u8",
			[NNMetalTensorGatherRowsU32] = @"nn_tensor_gather_rows_u32",
			[NNMetalTensorGatherRowsU16] = @"nn_tensor_gather_rows_u16",
			[NNMetalTensorKVAppendFloat32] = @"nn_tensor_kv_append_f32",
			[NNMetalTensorKVAppendFloat16] = @"nn_tensor_kv_append_f16",
			[NNMetalTensorSDPA] = @"nn_tensor_sdpa",
			[NNMetalTensorSDPAFloat16] = @"nn_tensor_sdpa_f16",
			[NNMetalTensorSDPATiledD64] = @"nn_tensor_sdpa_tiled_d64",
			[NNMetalTensorSDPAFloat16TiledD64] = @"nn_tensor_sdpa_f16_tiled_d64",
			[NNMetalTensorSDPATiledD128] = @"nn_tensor_sdpa_tiled_d128",
			[NNMetalTensorSDPAFloat16TiledD128] = @"nn_tensor_sdpa_f16_tiled_d128",
			[NNMetalTensorSDPADecode] = @"nn_tensor_sdpa_decode",
			[NNMetalTensorSDPAFloat16Decode] = @"nn_tensor_sdpa_f16_decode",
			[NNMetalTensorCausalAttentionTiledD64] = @"nn_tensor_causal_attention_tiled_d64",
			[NNMetalTensorCausalAttentionFloat16TiledD64] = @"nn_tensor_causal_attention_f16_tiled_d64",
			[NNMetalTensorCausalAttentionTiledD128] = @"nn_tensor_causal_attention_tiled_d128",
			[NNMetalTensorCausalAttentionFloat16TiledD128] = @"nn_tensor_causal_attention_f16_tiled_d128",
			[NNMetalTensorQKVRoPEAppendKVFloat32] = @"nn_tensor_qkv_rope_append_kv_f32",
			[NNMetalTensorQKVRoPEAppendKVFloat16] = @"nn_tensor_qkv_rope_append_kv_f16",
		};
		for (NSUInteger i = 0; i < NNMetalAttentionMathCount; i++) {
			nnMetalAttentionMathPipelines[i] = nn_metal_new_pipeline(library, names[i]);
			if (nnMetalAttentionMathPipelines[i] == nil) {
				strlcpy(nnMetalAttentionMathError, nnMetalLastError, sizeof(nnMetalAttentionMathError));
				for (NSUInteger j = 0; j < i; j++) {
					[nnMetalAttentionMathPipelines[j] release];
					nnMetalAttentionMathPipelines[j] = nil;
				}
				break;
			}
		}
		[library release];
	}
}

static int nn_metal_initialize(void) {
	int status = NNMetalStatusError;

	pthread_mutex_lock(&nnMetalRuntimeMutex);
	if (nnMetalRuntimeState != NNMetalRuntimeUninitialized) {
		if (nnMetalRuntimeState == NNMetalRuntimeReady) {
			status = NNMetalStatusSuccess;
		} else if (nnMetalRuntimeState == NNMetalRuntimeUnavailable) {
			nn_metal_set_error(nnMetalRuntimeError);
			status = NNMetalStatusUnavailable;
		} else {
			nn_metal_set_error(nnMetalRuntimeError);
			status = NNMetalStatusError;
		}
		pthread_mutex_unlock(&nnMetalRuntimeMutex);
		return status;
	}

	@autoreleasepool {
		NSError *error = nil;
		NSString *source = nil;

		nnMetalDevice = MTLCreateSystemDefaultDevice();
		if (nnMetalDevice == nil) {
			nn_metal_set_error("metal: no default device");
			nn_metal_cache_runtime_error();
			nnMetalRuntimeState = NNMetalRuntimeUnavailable;
			status = NNMetalStatusUnavailable;
		} else {
			nnMetalCommandQueue = [nnMetalDevice newCommandQueue];
			if (nnMetalCommandQueue == nil) {
				nn_metal_set_error("metal: create command queue: returned nil");
			}

			if (nnMetalCommandQueue != nil) {
				source = [NSString stringWithFormat:@"%s%s%s%s",
					nnMetalShaderHeader, nnMetalMatMulDimensionsSource, nnMetalShaderSource, nnMetalMatMulSource];
				nnMetalLibrary = [nnMetalDevice newLibraryWithSource:source options:nil error:&error];
				if (nnMetalLibrary == nil) {
					nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile shader library: %@", [error localizedDescription]]);
				}
			}

			if (nnMetalLibrary != nil) {
				nnMetalFillPipeline = nn_metal_new_pipeline(nnMetalLibrary, @"nn_fill");
			}
			if (nnMetalFillPipeline != nil) {
				nnMetalAddRowVectorPipeline = nn_metal_new_pipeline(nnMetalLibrary, @"nn_add_row_vector");
			}
			if (nnMetalAddRowVectorPipeline != nil) {
				nnMetalAddScaledPipeline = nn_metal_new_pipeline(nnMetalLibrary, @"nn_add_scaled");
			}
			if (nnMetalAddScaledPipeline != nil) {
				nnMetalReLUPipeline = nn_metal_new_pipeline(nnMetalLibrary, @"nn_relu");
			}
			if (nnMetalReLUPipeline != nil) {
				nnMetalReLUBackwardPipeline = nn_metal_new_pipeline(nnMetalLibrary, @"nn_relu_backward");
			}
			if (nnMetalReLUBackwardPipeline != nil) {
				nnMetalSoftmaxRowsPipeline = nn_metal_new_pipeline(nnMetalLibrary, @"nn_softmax_rows");
			}
			if (nnMetalSoftmaxRowsPipeline != nil) {
				nnMetalSoftmaxRowsBackwardPipeline = nn_metal_new_pipeline(nnMetalLibrary, @"nn_softmax_rows_backward");
			}
			if (nnMetalSoftmaxRowsBackwardPipeline != nil) {
				nnMetalColumnSumsPipeline = nn_metal_new_pipeline(nnMetalLibrary, @"nn_column_sums");
			}
			if (nnMetalColumnSumsPipeline != nil) {
				nnMetalCategoricalCrossEntropyPipeline = nn_metal_new_pipeline(nnMetalLibrary, @"nn_categorical_cross_entropy");
			}
			if (nnMetalCategoricalCrossEntropyPipeline != nil) {
				nnMetalCategoricalCrossEntropyGradientPipeline =
					nn_metal_new_pipeline(nnMetalLibrary, @"nn_categorical_cross_entropy_gradient");
			}
			if (nnMetalCategoricalCrossEntropyGradientPipeline != nil) {
				nnMetalMatMulPipeline = nn_metal_new_pipeline(nnMetalLibrary, @"nn_matmul");
			}

			if (nnMetalCommandQueue != nil && nnMetalLibrary != nil &&
				nnMetalFillPipeline != nil && nnMetalAddRowVectorPipeline != nil &&
				nnMetalAddScaledPipeline != nil && nnMetalReLUPipeline != nil &&
				nnMetalReLUBackwardPipeline != nil && nnMetalSoftmaxRowsPipeline != nil &&
				nnMetalSoftmaxRowsBackwardPipeline != nil && nnMetalColumnSumsPipeline != nil &&
				nnMetalCategoricalCrossEntropyPipeline != nil &&
				nnMetalCategoricalCrossEntropyGradientPipeline != nil &&
				nnMetalMatMulPipeline != nil) {
				nnMetalRuntimeState = NNMetalRuntimeReady;
				status = NNMetalStatusSuccess;
			} else {
				nn_metal_cache_runtime_error();
				nn_metal_release_runtime_resources();
				nnMetalRuntimeState = NNMetalRuntimeFailed;
				status = NNMetalStatusError;
			}
		}
	}

	pthread_mutex_unlock(&nnMetalRuntimeMutex);
	return status;
}

static NNMetalBufferRecord *nn_metal_buffer_record(NNMetalBuffer buffer) {
	return (NNMetalBufferRecord *)buffer;
}

static NNMetalScopeRecord *nn_metal_scope_record(NNMetalScope scope) {
	return (NNMetalScopeRecord *)scope;
}

static id<MTLComputeCommandEncoder> nn_metal_scope_compute_encoder(
	NNMetalScopeRecord *record,
	const char *context
) {
	if (record == NULL || record->commandBuffer == nil) {
		nn_metal_set_error_ns([NSString stringWithFormat:@"%s: nil command buffer", context]);
		return nil;
	}
	if (record->computeEncoder != nil) {
		return record->computeEncoder;
	}
	id<MTLComputeCommandEncoder> encoder = [record->commandBuffer computeCommandEncoder];
	if (encoder == nil) {
		nn_metal_set_error_ns([NSString stringWithFormat:@"%s: create compute encoder returned nil", context]);
		return nil;
	}
	record->computeEncoder = [encoder retain];
	return record->computeEncoder;
}

static void nn_metal_scope_end_compute_encoder(NNMetalScopeRecord *record) {
	if (record == NULL || record->computeEncoder == nil) {
		return;
	}
	[record->computeEncoder endEncoding];
	[record->computeEncoder release];
	record->computeEncoder = nil;
}

static void nn_metal_record_buffer_created(uint64_t bytes) {
	pthread_mutex_lock(&nnMetalResourceMutex);
	nnMetalResources.liveBuffers++;
	nnMetalResources.liveBufferBytes += bytes;
	nnMetalResources.createdBuffers++;
	if (nnMetalResources.liveBuffers > nnMetalResources.peakBuffers) {
		nnMetalResources.peakBuffers = nnMetalResources.liveBuffers;
	}
	if (nnMetalResources.liveBufferBytes > nnMetalResources.peakBufferBytes) {
		nnMetalResources.peakBufferBytes = nnMetalResources.liveBufferBytes;
	}
	pthread_mutex_unlock(&nnMetalResourceMutex);
}

static void nn_metal_record_buffer_released(uint64_t bytes) {
	pthread_mutex_lock(&nnMetalResourceMutex);
	if (nnMetalResources.liveBuffers > 0) {
		nnMetalResources.liveBuffers--;
	}
	if (nnMetalResources.liveBufferBytes >= bytes) {
		nnMetalResources.liveBufferBytes -= bytes;
	} else {
		nnMetalResources.liveBufferBytes = 0;
	}
	nnMetalResources.releasedBuffers++;
	pthread_mutex_unlock(&nnMetalResourceMutex);
}

static void nn_metal_record_scope_created(void) {
	pthread_mutex_lock(&nnMetalResourceMutex);
	nnMetalResources.liveScopes++;
	nnMetalResources.createdScopes++;
	if (nnMetalResources.liveScopes > nnMetalResources.peakScopes) {
		nnMetalResources.peakScopes = nnMetalResources.liveScopes;
	}
	pthread_mutex_unlock(&nnMetalResourceMutex);
}

static void nn_metal_record_scope_released(void) {
	pthread_mutex_lock(&nnMetalResourceMutex);
	if (nnMetalResources.liveScopes > 0) {
		nnMetalResources.liveScopes--;
	}
	nnMetalResources.releasedScopes++;
	pthread_mutex_unlock(&nnMetalResourceMutex);
}

static void nn_metal_record_command_submitted(void) {
	pthread_mutex_lock(&nnMetalResourceMutex);
	nnMetalResources.submittedCommands++;
	pthread_mutex_unlock(&nnMetalResourceMutex);
}

static void nn_metal_record_command_completed(NNMetalScopeRecord *record) {
	if (record->completionRecorded) {
		return;
	}

	record->completionRecorded = 1;
	pthread_mutex_lock(&nnMetalResourceMutex);
	nnMetalResources.completedCommands++;
	pthread_mutex_unlock(&nnMetalResourceMutex);
}

static int nn_metal_scope_completion_status(NNMetalScopeRecord *record, int wait) {
	NSError *error = nil;
	MTLCommandBufferStatus status;

	if (record == NULL || record->commandBuffer == nil) {
		nn_metal_set_error("metal: inspect command scope: nil handle");
		return NNMetalStatusError;
	}
	if (!record->committed) {
		nn_metal_set_error("metal: inspect command scope: command not committed");
		return NNMetalStatusError;
	}

	if (wait) {
		[record->commandBuffer waitUntilCompleted];
	}
	status = [record->commandBuffer status];
	if (status == MTLCommandBufferStatusCompleted) {
		nn_metal_record_command_completed(record);
		if (record->forcedFailure) {
			nn_metal_set_error("metal: execute command scope: injected failure");
			return NNMetalStatusError;
		}
		return NNMetalStatusSuccess;
	}
	if (!wait && (status == MTLCommandBufferStatusCommitted || status == MTLCommandBufferStatusScheduled)) {
		return NNMetalStatusUnavailable;
	}

	nn_metal_record_command_completed(record);
	error = [record->commandBuffer error];
	if (error != nil) {
		nn_metal_set_error_ns([NSString stringWithFormat:@"metal: execute command scope: %@", [error localizedDescription]]);
	} else {
		nn_metal_set_error("metal: execute command scope: command failed");
	}
	return NNMetalStatusError;
}

int nn_metal_runtime_available(void) {
	return nn_metal_initialize();
}

uint64_t nn_metal_max_buffer_length(void) {
	if (nn_metal_initialize() != NNMetalStatusSuccess) {
		return 0;
	}
	return (uint64_t)[nnMetalDevice maxBufferLength];
}

uint64_t nn_metal_device_name(char *buf, uint64_t cap) {
	if (buf == NULL || cap == 0 || nn_metal_initialize() != NNMetalStatusSuccess) {
		return 0;
	}
	@autoreleasepool {
		NSString *name = [nnMetalDevice name];
		if (name == nil) {
			buf[0] = '\0';
			return 0;
		}
		const char *utf8 = [name UTF8String];
		if (utf8 == NULL) {
			buf[0] = '\0';
			return 0;
		}
		size_t n = strlen(utf8);
		if (n >= (size_t)cap) {
			n = (size_t)cap - 1;
		}
		memcpy(buf, utf8, n);
		buf[n] = '\0';
		return (uint64_t)n;
	}
}

int nn_metal_has_unified_memory(void) {
	if (nn_metal_initialize() != NNMetalStatusSuccess) {
		return 0;
	}
	return [nnMetalDevice hasUnifiedMemory] ? 1 : 0;
}

uint32_t nn_metal_max_threadgroup_memory_length(void) {
	if (nn_metal_initialize() != NNMetalStatusSuccess) {
		return 0;
	}
	return (uint32_t)[nnMetalDevice maxThreadgroupMemoryLength];
}

enum {
	NNMetalPoolMinShift = 8,
	NNMetalPoolMaxShift = 25,
	NNMetalPoolNumBuckets = NNMetalPoolMaxShift - NNMetalPoolMinShift + 1,
	NNMetalPoolMaxPerBucket = 16,
};

static const uint64_t NNMetalPoolMaxTotalBytes = 256ULL * 1024ULL * 1024ULL;

typedef struct {
	id<MTLBuffer> items[NNMetalPoolMaxPerBucket];
	uint32_t count;
} NNMetalPoolBucket;

static pthread_mutex_t nnMetalBufferPoolMutex = PTHREAD_MUTEX_INITIALIZER;
static NNMetalPoolBucket nnMetalBufferPool[NNMetalPoolNumBuckets];
static uint64_t nnMetalBufferPoolTotalBytes = 0;

static int nn_metal_pool_bucket_for_bytes(uint64_t bytes, uint64_t *bucketBytesOut) {
	uint64_t maxBucket = 1ULL << NNMetalPoolMaxShift;
	if (bytes == 0 || bytes > maxBucket) {
		*bucketBytesOut = 0;
		return -1;
	}
	uint64_t minBucket = 1ULL << NNMetalPoolMinShift;
	if (bytes <= minBucket) {
		*bucketBytesOut = minBucket;
		return 0;
	}
	uint32_t shift = 64u - (uint32_t)__builtin_clzll(bytes - 1ULL);
	if (shift < NNMetalPoolMinShift) {
		shift = NNMetalPoolMinShift;
	}
	if (shift > NNMetalPoolMaxShift) {
		*bucketBytesOut = 0;
		return -1;
	}
	*bucketBytesOut = 1ULL << shift;
	return (int)(shift - NNMetalPoolMinShift);
}

static id<MTLBuffer> nn_metal_pool_acquire(uint64_t bytes, uint64_t *bucketBytesOut) {
	uint64_t bucketBytes = 0;
	int bucketIdx = nn_metal_pool_bucket_for_bytes(bytes, &bucketBytes);
	if (bucketIdx < 0) {
		*bucketBytesOut = 0;
		return nil;
	}
	*bucketBytesOut = bucketBytes;
	id<MTLBuffer> recycled = nil;
	pthread_mutex_lock(&nnMetalBufferPoolMutex);
	NNMetalPoolBucket *bucket = &nnMetalBufferPool[bucketIdx];
	if (bucket->count > 0) {
		bucket->count--;
		recycled = bucket->items[bucket->count];
		bucket->items[bucket->count] = nil;
		if (nnMetalBufferPoolTotalBytes >= bucketBytes) {
			nnMetalBufferPoolTotalBytes -= bucketBytes;
		} else {
			nnMetalBufferPoolTotalBytes = 0;
		}
	}
	pthread_mutex_unlock(&nnMetalBufferPoolMutex);
	return recycled;
}

static void nn_metal_pool_return_or_release(id<MTLBuffer> buffer, uint64_t bucketBytes) {
	if (buffer == nil) {
		return;
	}
	if (bucketBytes > 0) {
		uint64_t checkBytes = 0;
		int bucketIdx = nn_metal_pool_bucket_for_bytes(bucketBytes, &checkBytes);
		if (bucketIdx >= 0 && checkBytes == bucketBytes) {
			pthread_mutex_lock(&nnMetalBufferPoolMutex);
			NNMetalPoolBucket *bucket = &nnMetalBufferPool[bucketIdx];
			if (bucket->count < NNMetalPoolMaxPerBucket &&
				nnMetalBufferPoolTotalBytes + bucketBytes <= NNMetalPoolMaxTotalBytes) {
				bucket->items[bucket->count] = buffer;
				bucket->count++;
				nnMetalBufferPoolTotalBytes += bucketBytes;
				pthread_mutex_unlock(&nnMetalBufferPoolMutex);
				return;
			}
			pthread_mutex_unlock(&nnMetalBufferPoolMutex);
		}
	}
	[buffer release];
}

static void nn_metal_buffer_record_unref(NNMetalBufferRecord *record) {
	if (record == NULL) {
		return;
	}
	if (__atomic_sub_fetch(&record->refCount, 1, __ATOMIC_ACQ_REL) == 0) {
		@autoreleasepool {
			nn_metal_pool_return_or_release(record->value, record->bucketBytes);
			record->value = nil;
		}
		free(record);
	}
}

static void nn_metal_scope_retain_buffer(NNMetalScopeRecord *scope, NNMetalBufferRecord *buf) {
	if (scope == NULL || buf == NULL) {
		return;
	}
	if (scope->retainedCapacity == 0) {
		size_t initialCap = 64;
		scope->retainedBuffers = calloc(initialCap, sizeof(NNMetalBufferRecord *));
		if (scope->retainedBuffers == NULL) {
			return;
		}
		scope->retainedCapacity = initialCap;
	}
	if ((scope->retainedCount + 1) * 2 >= scope->retainedCapacity) {
		size_t newCap = scope->retainedCapacity * 2;
		NNMetalBufferRecord **newTable = calloc(newCap, sizeof(NNMetalBufferRecord *));
		if (newTable != NULL) {
			size_t mask = newCap - 1;
			for (size_t i = 0; i < scope->retainedCapacity; i++) {
				NNMetalBufferRecord *entry = scope->retainedBuffers[i];
				if (entry == NULL) {
					continue;
				}
				uintptr_t ptr = (uintptr_t)entry;
				size_t idx = ((ptr >> 4) ^ (ptr >> 13)) & mask;
				while (newTable[idx] != NULL) {
					idx = (idx + 1) & mask;
				}
				newTable[idx] = entry;
			}
			free(scope->retainedBuffers);
			scope->retainedBuffers = newTable;
			scope->retainedCapacity = newCap;
		}
	}
	size_t mask = scope->retainedCapacity - 1;
	uintptr_t ptr = (uintptr_t)buf;
	size_t idx = ((ptr >> 4) ^ (ptr >> 13)) & mask;
	while (scope->retainedBuffers[idx] != NULL) {
		if (scope->retainedBuffers[idx] == buf) {
			return;
		}
		idx = (idx + 1) & mask;
	}
	scope->retainedBuffers[idx] = buf;
	scope->retainedCount++;
	__atomic_fetch_add(&buf->refCount, 1, __ATOMIC_RELAXED);
}

NNMetalBuffer nn_metal_buffer_new(uint64_t bytes) {
	NNMetalBufferRecord *record = NULL;
	id<MTLBuffer> buffer = nil;
	uint64_t bucketBytes = 0;
	uint64_t allocBytes = bytes;

	if (bytes == 0 || bytes > (uint64_t)NSUIntegerMax) {
		nn_metal_set_error("metal: allocate buffer: invalid byte length");
		return NULL;
	}
	if (nn_metal_initialize() != NNMetalStatusSuccess) {
		return NULL;
	}
	uint64_t maxLen = (uint64_t)[nnMetalDevice maxBufferLength];
	if (bytes > maxLen) {
		nn_metal_set_error("metal: allocate buffer: byte length exceeds device limit");
		return NULL;
	}

	buffer = nn_metal_pool_acquire(bytes, &bucketBytes);
	if (bucketBytes > maxLen) {
		bucketBytes = 0;
	}
	if (bucketBytes > 0) {
		allocBytes = bucketBytes;
	}

	@autoreleasepool {
		if (buffer == nil) {
			buffer = [nnMetalDevice newBufferWithLength:(NSUInteger)allocBytes options:MTLResourceStorageModeShared];
			if (buffer == nil) {
				nn_metal_set_error("metal: allocate buffer: returned nil");
				return NULL;
			}
		}

		record = calloc(1, sizeof(*record));
		if (record == NULL) {
			nn_metal_pool_return_or_release(buffer, bucketBytes);
			nn_metal_set_error("metal: allocate buffer record: out of memory");
			return NULL;
		}
		record->value = buffer;
		record->bytes = bytes;
		record->bucketBytes = bucketBytes;
		record->refCount = 1;
	}

	nn_metal_record_buffer_created(bytes);
	return (NNMetalBuffer)record;
}

int nn_metal_buffer_upload(NNMetalBuffer buffer, const float *values, uint64_t count) {
	NNMetalBufferRecord *record = nn_metal_buffer_record(buffer);
	uint64_t bytes = 0;

	if (record == NULL || record->value == nil || values == NULL) {
		nn_metal_set_error("metal: upload buffer: nil handle or values");
		return NNMetalStatusError;
	}
	if (count > UINT64_MAX / sizeof(float)) {
		nn_metal_set_error("metal: upload buffer: byte length overflow");
		return NNMetalStatusError;
	}
	bytes = count * sizeof(float);
	if (bytes != record->bytes) {
		nn_metal_set_error("metal: upload buffer: length mismatch");
		return NNMetalStatusError;
	}

	@autoreleasepool {
		memcpy([record->value contents], values, (size_t)bytes);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_buffer_download(NNMetalBuffer buffer, float *values, uint64_t count) {
	NNMetalBufferRecord *record = nn_metal_buffer_record(buffer);
	uint64_t bytes = 0;

	if (record == NULL || record->value == nil || values == NULL) {
		nn_metal_set_error("metal: download buffer: nil handle or destination");
		return NNMetalStatusError;
	}
	if (count > UINT64_MAX / sizeof(float)) {
		nn_metal_set_error("metal: download buffer: byte length overflow");
		return NNMetalStatusError;
	}
	bytes = count * sizeof(float);
	if (bytes != record->bytes) {
		nn_metal_set_error("metal: download buffer: length mismatch");
		return NNMetalStatusError;
	}

	@autoreleasepool {
		memcpy(values, [record->value contents], (size_t)bytes);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_buffer_upload_bytes(NNMetalBuffer buffer, const void *values, uint64_t bytes) {
	NNMetalBufferRecord *record = nn_metal_buffer_record(buffer);

	if (record == NULL || record->value == nil || values == NULL) {
		nn_metal_set_error("metal: upload buffer bytes: nil handle or values");
		return NNMetalStatusError;
	}
	if (bytes == 0 || bytes != record->bytes) {
		nn_metal_set_error("metal: upload buffer bytes: length mismatch");
		return NNMetalStatusError;
	}

	@autoreleasepool {
		memcpy([record->value contents], values, (size_t)bytes);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_buffer_download_bytes(NNMetalBuffer buffer, void *values, uint64_t bytes) {
	NNMetalBufferRecord *record = nn_metal_buffer_record(buffer);

	if (record == NULL || record->value == nil || values == NULL) {
		nn_metal_set_error("metal: download buffer bytes: nil handle or destination");
		return NNMetalStatusError;
	}
	if (bytes == 0 || bytes != record->bytes) {
		nn_metal_set_error("metal: download buffer bytes: length mismatch");
		return NNMetalStatusError;
	}

	@autoreleasepool {
		memcpy(values, [record->value contents], (size_t)bytes);
	}
	return NNMetalStatusSuccess;
}

void nn_metal_buffer_release(NNMetalBuffer buffer) {
	NNMetalBufferRecord *record = nn_metal_buffer_record(buffer);

	if (record == NULL) {
		return;
	}

	nn_metal_record_buffer_released(record->bytes);
	nn_metal_buffer_record_unref(record);
}

NNMetalScope nn_metal_scope_new(void) {
	NNMetalScopeRecord *record = NULL;
	id<MTLCommandBuffer> commandBuffer = nil;

	if (nn_metal_initialize() != NNMetalStatusSuccess) {
		return NULL;
	}

	@autoreleasepool {
		commandBuffer = [nnMetalCommandQueue commandBuffer];
		if (commandBuffer == nil) {
			nn_metal_set_error("metal: create command scope: returned nil command buffer");
			return NULL;
		}

		record = calloc(1, sizeof(*record));
		if (record == NULL) {
			nn_metal_set_error("metal: allocate command scope record: out of memory");
			return NULL;
		}
		record->commandBuffer = [commandBuffer retain];
		record->retainedCapacity = 64;
		record->retainedBuffers = calloc(record->retainedCapacity, sizeof(NNMetalBufferRecord *));
		if (record->retainedBuffers == NULL) {
			[record->commandBuffer release];
			free(record);
			nn_metal_set_error("metal: allocate command scope resources: out of memory");
			return NULL;
		}
	}

	nn_metal_record_scope_created();
	return (NNMetalScope)record;
}

int nn_metal_scope_encode_copy(
	NNMetalScope scope,
	NNMetalBuffer source,
	NNMetalBuffer destination,
	uint64_t bytes
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *sourceRecord = nn_metal_buffer_record(source);
	NNMetalBufferRecord *destinationRecord = nn_metal_buffer_record(destination);

	if (scopeRecord == NULL || sourceRecord == NULL || destinationRecord == NULL) {
		nn_metal_set_error("metal: encode copy: nil handle");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || bytes == 0 || bytes > sourceRecord->bytes || bytes > destinationRecord->bytes) {
		nn_metal_set_error("metal: encode copy: invalid state or byte length");
		return NNMetalStatusError;
	}
	if (sourceRecord == destinationRecord) {
		nn_metal_scope_retain_buffer(scopeRecord, sourceRecord);
		return NNMetalStatusSuccess;
	}

	pthread_once(&nnMetalAttentionMathOnce, nn_metal_initialize_attention_math);
	NSUInteger pipelineIndex = NNMetalTensorCopyU8;
	uint64_t elemCount = bytes;
	uint64_t dispatchThreads = bytes;
	if ((bytes & 3ULL) == 0) {
		pipelineIndex = NNMetalTensorCopyU32;
		elemCount = bytes >> 2;
		dispatchThreads = (elemCount + 3ULL) >> 2;
	} else if ((bytes & 1ULL) == 0) {
		pipelineIndex = NNMetalTensorCopyU16;
		elemCount = bytes >> 1;
		dispatchThreads = elemCount;
	}
	id<MTLComputePipelineState> pipeline = nnMetalAttentionMathPipelines[pipelineIndex];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalAttentionMathError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode copy");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		if (dispatchThreads < (uint64_t)threadWidth) {
			threadWidth = (NSUInteger)dispatchThreads;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:sourceRecord->value offset:0 atIndex:0];
		[encoder setBuffer:destinationRecord->value offset:0 atIndex:1];
		[encoder setBytes:&elemCount length:sizeof(elemCount) atIndex:2];
		[encoder dispatchThreads:MTLSizeMake((NSUInteger)dispatchThreads, 1, 1)
			threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, sourceRecord);
		nn_metal_scope_retain_buffer(scopeRecord, destinationRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_gather_rows(
	NNMetalScope scope,
	NNMetalBuffer source,
	NNMetalBuffer destination,
	uint64_t rowBytes,
	const int64_t *rows,
	uint64_t count
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *sourceRecord = nn_metal_buffer_record(source);
	NNMetalBufferRecord *destinationRecord = nn_metal_buffer_record(destination);

	if (scopeRecord == NULL || sourceRecord == NULL || destinationRecord == NULL || rows == NULL) {
		nn_metal_set_error("metal: encode gather rows: nil handle or indices");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || sourceRecord == destinationRecord || rowBytes == 0 ||
		rowBytes % sizeof(uint16_t) != 0 || sourceRecord->bytes % rowBytes != 0 ||
		count == 0 || destinationRecord->bytes % rowBytes != 0 || destinationRecord->bytes / rowBytes != count) {
		nn_metal_set_error("metal: encode gather rows: invalid state or row size");
		return NNMetalStatusError;
	}
	uint64_t sourceRows = sourceRecord->bytes / rowBytes;
	for (uint64_t i = 0; i < count; i++) {
		if (rows[i] < 0 || (uint64_t)rows[i] >= sourceRows) {
			nn_metal_set_error("metal: encode gather rows: row index outside source");
			return NNMetalStatusError;
		}
	}

	// Small row gathers run on the DMA blit engine so independent compute passes
	// (such as multi-tower Vision + Text encoders) can overlap across encoder boundaries.
	if (count <= 256) {
		@autoreleasepool {
			nn_metal_scope_end_compute_encoder(scopeRecord);
			id<MTLBlitCommandEncoder> encoder = [scopeRecord->commandBuffer blitCommandEncoder];
			if (encoder == nil) {
				nn_metal_set_error("metal: encode gather rows: create blit encoder returned nil");
				return NNMetalStatusError;
			}
			for (uint64_t i = 0; i < count; i++) {
				[encoder copyFromBuffer:sourceRecord->value
					sourceOffset:(NSUInteger)((uint64_t)rows[i] * rowBytes)
					toBuffer:destinationRecord->value
					destinationOffset:(NSUInteger)(i * rowBytes)
					size:(NSUInteger)rowBytes];
			}
			[encoder endEncoding];
			nn_metal_scope_retain_buffer(scopeRecord, sourceRecord);
			nn_metal_scope_retain_buffer(scopeRecord, destinationRecord);
		}
		return NNMetalStatusSuccess;
	}

	NSUInteger pipelineIndex = NNMetalTensorGatherRowsU16;
	uint64_t columns = rowBytes / sizeof(uint16_t);
	if ((rowBytes & 3ULL) == 0) {
		pipelineIndex = NNMetalTensorGatherRowsU32;
		columns = rowBytes / sizeof(uint32_t);
	}
	if (columns > UINT32_MAX) {
		nn_metal_set_error("metal: encode gather rows: row width exceeds uint32");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalAttentionMathOnce, nn_metal_initialize_attention_math);
	id<MTLComputePipelineState> pipeline = nnMetalAttentionMathPipelines[pipelineIndex];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalAttentionMathError);
		return NNMetalStatusError;
	}

	const uint64_t maxChunkRows = 512; // 512 * sizeof(uint64_t) == 4096 bytes (Metal setBytes limit).
	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode gather rows");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:sourceRecord->value offset:0 atIndex:0];
		NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		if ((NSUInteger)columns < threadWidth) {
			threadWidth = (NSUInteger)columns;
		}
		for (uint64_t offset = 0; offset < count; offset += maxChunkRows) {
			uint64_t chunk = count - offset;
			if (chunk > maxChunkRows) {
				chunk = maxChunkRows;
			}
			uint32_t params[2] = { (uint32_t)columns, (uint32_t)chunk };
			[encoder setBuffer:destinationRecord->value offset:(NSUInteger)(offset * rowBytes) atIndex:1];
			[encoder setBytes:params length:sizeof(params) atIndex:2];
			[encoder setBytes:(rows + offset) length:(NSUInteger)(chunk * sizeof(uint64_t)) atIndex:3];
			[encoder dispatchThreads:MTLSizeMake((NSUInteger)columns, (NSUInteger)chunk, 1)
				threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		}
		nn_metal_scope_retain_buffer(scopeRecord, sourceRecord);
		nn_metal_scope_retain_buffer(scopeRecord, destinationRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_gather_rows_mixed(
	NNMetalScope scope,
	NNMetalBuffer source,
	NNMetalBuffer destination,
	uint64_t columns,
	const int64_t *rows,
	uint64_t count,
	uint32_t sourceDType
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *sourceRecord = nn_metal_buffer_record(source);
	NNMetalBufferRecord *destinationRecord = nn_metal_buffer_record(destination);

	if (scopeRecord == NULL || sourceRecord == NULL || destinationRecord == NULL || rows == NULL) {
		nn_metal_set_error("metal: encode mixed gather rows: nil handle or indices");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || sourceRecord == destinationRecord ||
		columns == 0 || columns > UINT32_MAX || count == 0 ||
		(sourceDType != NNMetalWeightFloat16 && sourceDType != NNMetalWeightBFloat16 &&
		 sourceDType != NNMetalWeightQ8_0 && sourceDType != NNMetalWeightQ4_0 &&
		 sourceDType != NNMetalWeightQ4_1 && sourceDType != NNMetalWeightQ4_K &&
		 sourceDType != NNMetalWeightQ6_K)) {
		nn_metal_set_error("metal: encode mixed gather rows: invalid state, dtype, or dimensions");
		return NNMetalStatusError;
	}
	uint64_t srcRowBytes = 0;
	NSUInteger pipelineIndex = 0;
	switch (sourceDType) {
	case NNMetalWeightFloat16:
		srcRowBytes = columns * sizeof(uint16_t);
		pipelineIndex = NNMetalTensorGatherRowsFloat16ToFloat32;
		break;
	case NNMetalWeightBFloat16:
		srcRowBytes = columns * sizeof(uint16_t);
		pipelineIndex = NNMetalTensorGatherRowsBFloat16ToFloat32;
		break;
	case NNMetalWeightQ8_0:
		if (columns % 32 != 0) {
			nn_metal_set_error("metal: encode mixed gather rows: Q8_0 columns must be a multiple of 32");
			return NNMetalStatusError;
		}
		srcRowBytes = (columns / 32) * 34;
		pipelineIndex = NNMetalTensorGatherRowsQ8_0ToFloat32;
		break;
	case NNMetalWeightQ4_0:
		if (columns % 32 != 0) {
			nn_metal_set_error("metal: encode mixed gather rows: Q4_0 columns must be a multiple of 32");
			return NNMetalStatusError;
		}
		srcRowBytes = (columns / 32) * 18;
		pipelineIndex = NNMetalTensorGatherRowsQ4_0ToFloat32;
		break;
	case NNMetalWeightQ4_1:
		if (columns % 32 != 0) {
			nn_metal_set_error("metal: encode mixed gather rows: Q4_1 columns must be a multiple of 32");
			return NNMetalStatusError;
		}
		srcRowBytes = (columns / 32) * 20;
		pipelineIndex = NNMetalTensorGatherRowsQ4_1ToFloat32;
		break;
	case NNMetalWeightQ4_K:
		if (columns % 256 != 0) {
			nn_metal_set_error("metal: encode mixed gather rows: Q4_K columns must be a multiple of 256");
			return NNMetalStatusError;
		}
		srcRowBytes = (columns / 256) * 144;
		pipelineIndex = NNMetalTensorGatherRowsQ4_KToFloat32;
		break;
	case NNMetalWeightQ6_K:
		if (columns % 256 != 0) {
			nn_metal_set_error("metal: encode mixed gather rows: Q6_K columns must be a multiple of 256");
			return NNMetalStatusError;
		}
		srcRowBytes = (columns / 256) * 210;
		pipelineIndex = NNMetalTensorGatherRowsQ6_KToFloat32;
		break;
	default:
		nn_metal_set_error("metal: encode mixed gather rows: unsupported dtype");
		return NNMetalStatusError;
	}
	uint64_t dstRowBytes = columns * sizeof(float);
	if (sourceRecord->bytes % srcRowBytes != 0 ||
		destinationRecord->bytes % dstRowBytes != 0 ||
		destinationRecord->bytes / dstRowBytes != count) {
		nn_metal_set_error("metal: encode mixed gather rows: buffer length mismatch");
		return NNMetalStatusError;
	}
	uint64_t sourceRows = sourceRecord->bytes / srcRowBytes;
	for (uint64_t i = 0; i < count; i++) {
		if (rows[i] < 0 || (uint64_t)rows[i] >= sourceRows) {
			nn_metal_set_error("metal: encode mixed gather rows: row index outside source");
			return NNMetalStatusError;
		}
	}

	pthread_once(&nnMetalAttentionMathOnce, nn_metal_initialize_attention_math);
	id<MTLComputePipelineState> pipeline = nnMetalAttentionMathPipelines[pipelineIndex];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalAttentionMathError);
		return NNMetalStatusError;
	}

	const uint64_t maxChunkRows = 512; // 512 * sizeof(uint64_t) == 4096 bytes (Metal setBytes limit).
	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode mixed gather rows");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:sourceRecord->value offset:0 atIndex:0];
		NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		if ((NSUInteger)columns < threadWidth) {
			threadWidth = (NSUInteger)columns;
		}
		for (uint64_t offset = 0; offset < count; offset += maxChunkRows) {
			uint64_t chunk = count - offset;
			if (chunk > maxChunkRows) {
				chunk = maxChunkRows;
			}
			uint32_t params[2] = { (uint32_t)columns, (uint32_t)chunk };
			[encoder setBuffer:destinationRecord->value offset:(NSUInteger)(offset * dstRowBytes) atIndex:1];
			[encoder setBytes:params length:sizeof(params) atIndex:2];
			[encoder setBytes:(rows + offset) length:(NSUInteger)(chunk * sizeof(uint64_t)) atIndex:3];
			[encoder dispatchThreads:MTLSizeMake((NSUInteger)columns, (NSUInteger)chunk, 1)
				threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		}
		nn_metal_scope_retain_buffer(scopeRecord, sourceRecord);
		nn_metal_scope_retain_buffer(scopeRecord, destinationRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_fill(
	NNMetalScope scope,
	NNMetalBuffer buffer,
	float value,
	uint64_t count
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *bufferRecord = nn_metal_buffer_record(buffer);
	id<MTLComputeCommandEncoder> encoder = nil;
	NSUInteger threadWidth = 0;
	NSUInteger groupCount = 0;
	uint32_t shaderCount = 0;

	if (scopeRecord == NULL || bufferRecord == NULL) {
		nn_metal_set_error("metal: encode fill: nil handle");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || count == 0 || count > UINT32_MAX || count * sizeof(float) != bufferRecord->bytes) {
		nn_metal_set_error("metal: encode fill: invalid state or element count");
		return NNMetalStatusError;
	}

	@autoreleasepool {
		encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode fill");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		shaderCount = (uint32_t)count;
		NSUInteger vecCount = ((NSUInteger)count + 3u) / 4u;
		threadWidth = MIN((NSUInteger)256, [nnMetalFillPipeline maxTotalThreadsPerThreadgroup]);
		groupCount = (vecCount + threadWidth - 1) / threadWidth;
		[encoder setComputePipelineState:nnMetalFillPipeline];
		[encoder setBuffer:bufferRecord->value offset:0 atIndex:0];
		[encoder setBytes:&value length:sizeof(value) atIndex:1];
		[encoder setBytes:&shaderCount length:sizeof(shaderCount) atIndex:2];
		[encoder dispatchThreadgroups:MTLSizeMake(groupCount, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, bufferRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_fill_f16(
	NNMetalScope scope,
	NNMetalBuffer buffer,
	float value,
	uint64_t count
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *bufferRecord = nn_metal_buffer_record(buffer);
	id<MTLComputeCommandEncoder> encoder = nil;
	NSUInteger threadWidth = 0;
	NSUInteger groupCount = 0;
	uint32_t shaderCount = 0;

	if (scopeRecord == NULL || bufferRecord == NULL) {
		nn_metal_set_error("metal: encode fill f16: nil handle");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || count == 0 || count > UINT32_MAX || count * sizeof(uint16_t) != bufferRecord->bytes) {
		nn_metal_set_error("metal: encode fill f16: invalid state or element count");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorBroadcastOnce, nn_metal_initialize_tensor_broadcast);
	id<MTLComputePipelineState> pipeline = nnMetalTensorBroadcastPipelines[NNMetalTensorFillF16];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorBroadcastError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode fill f16");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		shaderCount = (uint32_t)count;
		NSUInteger vecCount = ((NSUInteger)count + 3u) / 4u;
		threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		groupCount = (vecCount + threadWidth - 1) / threadWidth;
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:bufferRecord->value offset:0 atIndex:0];
		[encoder setBytes:&value length:sizeof(value) atIndex:1];
		[encoder setBytes:&shaderCount length:sizeof(shaderCount) atIndex:2];
		[encoder dispatchThreadgroups:MTLSizeMake(groupCount, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, bufferRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_elementwise(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	uint32_t count,
	uint32_t operation
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *leftRecord = nn_metal_buffer_record(left);
	NNMetalBufferRecord *rightRecord = nn_metal_buffer_record(right);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	uint64_t bytes = (uint64_t)count * sizeof(float);

	if (scopeRecord == NULL || leftRecord == NULL || resultRecord == NULL ||
		(rightRecord == NULL) != nn_metal_tensor_elementwise_is_unary(operation)) {
		nn_metal_set_error("metal: encode tensor elementwise operation: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || operation >= NNMetalTensorClip ||
		count == 0 || bytes != leftRecord->bytes || bytes != resultRecord->bytes ||
		(rightRecord != NULL && bytes != rightRecord->bytes) ||
		leftRecord == resultRecord || rightRecord == resultRecord) {
		nn_metal_set_error("metal: encode tensor elementwise operation: invalid state, operation or buffer length");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorElementwiseOnce, nn_metal_initialize_tensor_elementwise);
	int useVec4 = (count >= 4u);
	NNMetalTensorElementwiseOperation pipelineIdx = (NNMetalTensorElementwiseOperation)operation;
	if (useVec4) {
		switch (operation) {
		case NNMetalTensorAdd: pipelineIdx = NNMetalTensorAddVec4; break;
		case NNMetalTensorSub: pipelineIdx = NNMetalTensorSubVec4; break;
		case NNMetalTensorMul: pipelineIdx = NNMetalTensorMulVec4; break;
		case NNMetalTensorDiv: pipelineIdx = NNMetalTensorDivVec4; break;
		case NNMetalTensorSiLU: pipelineIdx = NNMetalTensorSiLUVec4; break;
		case NNMetalTensorSwiGLU: pipelineIdx = NNMetalTensorSwiGLUVec4; break;
		case NNMetalTensorReLU: pipelineIdx = NNMetalTensorReLUVec4; break;
		case NNMetalTensorSigmoid: pipelineIdx = NNMetalTensorSigmoidVec4; break;
		case NNMetalTensorTanh: pipelineIdx = NNMetalTensorTanhVec4; break;
		case NNMetalTensorGELU: pipelineIdx = NNMetalTensorGELUVec4; break;
		case NNMetalTensorGELUTanh: pipelineIdx = NNMetalTensorGELUTanhVec4; break;
		case NNMetalTensorSqrt: pipelineIdx = NNMetalTensorSqrtVec4; break;
		case NNMetalTensorAbs: pipelineIdx = NNMetalTensorAbsVec4; break;
		case NNMetalTensorExp: pipelineIdx = NNMetalTensorExpVec4; break;
		case NNMetalTensorErf: pipelineIdx = NNMetalTensorErfVec4; break;
		case NNMetalTensorSin: pipelineIdx = NNMetalTensorSinVec4; break;
		case NNMetalTensorCos: pipelineIdx = NNMetalTensorCosVec4; break;
		default: useVec4 = 0; break;
		}
	}
	id<MTLComputePipelineState> pipeline = nnMetalTensorElementwisePipelines[pipelineIdx];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorElementwiseError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor elementwise operation");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		uint32_t threads = useVec4 ? ((count + 3u) / 4u) : count;
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
		if (rightRecord != NULL) {
			[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
		}
		[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
		if (useVec4) {
			[encoder setBytes:&count length:sizeof(count) atIndex:3];
		}
		NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		[encoder dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, leftRecord);
		if (rightRecord != NULL) {
			nn_metal_scope_retain_buffer(scopeRecord, rightRecord);
		}
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_elementwise_f16(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	uint32_t count,
	uint32_t operation
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *leftRecord = nn_metal_buffer_record(left);
	NNMetalBufferRecord *rightRecord = nn_metal_buffer_record(right);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	uint64_t bytes = (uint64_t)count * sizeof(uint16_t);
	int isUnary = nn_metal_tensor_elementwise_is_unary(operation);

	if (scopeRecord == NULL || leftRecord == NULL || resultRecord == NULL ||
		operation > NNMetalTensorCos ||
		(rightRecord == NULL) != isUnary) {
		nn_metal_set_error("metal: encode tensor elementwise f16: invalid handles or operation");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || count == 0 ||
		bytes != leftRecord->bytes || bytes != resultRecord->bytes ||
		(rightRecord != NULL && bytes != rightRecord->bytes) ||
		leftRecord == resultRecord || rightRecord == resultRecord) {
		nn_metal_set_error("metal: encode tensor elementwise f16: invalid state, alias or buffer length");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorElementwiseOnce, nn_metal_initialize_tensor_elementwise);
	int useVec4 = 0;
	NNMetalTensorElementwiseOperation pipelineIdx = NNMetalTensorAddF16;
	switch (operation) {
	case NNMetalTensorAdd:
		useVec4 = (count % 4u == 0u);
		pipelineIdx = useVec4 ? NNMetalTensorAddF16Vec4 : NNMetalTensorAddF16;
		break;
	case NNMetalTensorSub:
		useVec4 = (count % 4u == 0u);
		pipelineIdx = useVec4 ? NNMetalTensorSubF16Vec4 : NNMetalTensorSubF16;
		break;
	case NNMetalTensorMul:
		useVec4 = (count % 4u == 0u);
		pipelineIdx = useVec4 ? NNMetalTensorMulF16Vec4 : NNMetalTensorMulF16;
		break;
	case NNMetalTensorDiv:
		useVec4 = (count % 4u == 0u);
		pipelineIdx = useVec4 ? NNMetalTensorDivF16Vec4 : NNMetalTensorDivF16;
		break;
	case NNMetalTensorSiLU:
		useVec4 = (count % 4u == 0u);
		pipelineIdx = useVec4 ? NNMetalTensorSiLUF16Vec4 : NNMetalTensorSiLUF16;
		break;
	case NNMetalTensorSwiGLU:
		useVec4 = (count % 4u == 0u);
		pipelineIdx = useVec4 ? NNMetalTensorSwiGLUF16Vec4 : NNMetalTensorSwiGLUF16;
		break;
	case NNMetalTensorReLU:
		useVec4 = (count % 4u == 0u);
		pipelineIdx = useVec4 ? NNMetalTensorReLUF16Vec4 : NNMetalTensorReLUF16;
		break;
	case NNMetalTensorSigmoid:
		useVec4 = (count % 4u == 0u);
		pipelineIdx = useVec4 ? NNMetalTensorSigmoidF16Vec4 : NNMetalTensorSigmoidF16;
		break;
	case NNMetalTensorTanh:
		useVec4 = (count % 4u == 0u);
		pipelineIdx = useVec4 ? NNMetalTensorTanhF16Vec4 : NNMetalTensorTanhF16;
		break;
	case NNMetalTensorGELU:
		useVec4 = (count % 4u == 0u);
		pipelineIdx = useVec4 ? NNMetalTensorGELUF16Vec4 : NNMetalTensorGELUF16;
		break;
	case NNMetalTensorGELUTanh:
		useVec4 = (count % 4u == 0u);
		pipelineIdx = useVec4 ? NNMetalTensorGELUTanhF16Vec4 : NNMetalTensorGELUTanhF16;
		break;
	case NNMetalTensorSqrt:
		useVec4 = (count % 4u == 0u);
		pipelineIdx = useVec4 ? NNMetalTensorSqrtF16Vec4 : NNMetalTensorSqrtF16;
		break;
	case NNMetalTensorAbs:
		useVec4 = (count % 4u == 0u);
		pipelineIdx = useVec4 ? NNMetalTensorAbsF16Vec4 : NNMetalTensorAbsF16;
		break;
	case NNMetalTensorExp:
		useVec4 = (count % 4u == 0u);
		pipelineIdx = useVec4 ? NNMetalTensorExpF16Vec4 : NNMetalTensorExpF16;
		break;
	case NNMetalTensorErf:
		useVec4 = (count % 4u == 0u);
		pipelineIdx = useVec4 ? NNMetalTensorErfF16Vec4 : NNMetalTensorErfF16;
		break;
	case NNMetalTensorSin:
		useVec4 = (count % 4u == 0u);
		pipelineIdx = useVec4 ? NNMetalTensorSinF16Vec4 : NNMetalTensorSinF16;
		break;
	case NNMetalTensorCos:
		useVec4 = (count % 4u == 0u);
		pipelineIdx = useVec4 ? NNMetalTensorCosF16Vec4 : NNMetalTensorCosF16;
		break;
	default:
		nn_metal_set_error("metal: encode tensor elementwise f16: unsupported operation");
		return NNMetalStatusError;
	}
	id<MTLComputePipelineState> pipeline = nnMetalTensorElementwisePipelines[pipelineIdx];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorElementwiseError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor elementwise f16");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		uint32_t threads = useVec4 ? (count / 4u) : count;
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
		if (rightRecord != NULL) {
			[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
		}
		[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
		NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		[encoder dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, leftRecord);
		if (rightRecord != NULL) {
			nn_metal_scope_retain_buffer(scopeRecord, rightRecord);
		}
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_swiglu_split(
	NNMetalScope scope,
	NNMetalBuffer packedGateUp,
	NNMetalBuffer result,
	uint32_t rows,
	uint32_t hiddenDim,
	uint32_t isFloat16
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *packedRecord = nn_metal_buffer_record(packedGateUp);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || packedRecord == NULL || resultRecord == NULL ||
		scopeRecord->committed || packedRecord == resultRecord ||
		rows == 0 || hiddenDim == 0 || isFloat16 > 1u) {
		nn_metal_set_error("metal: encode tensor swiglu split: invalid state, alias or dimensions");
		return NNMetalStatusError;
	}
	uint64_t elemBytes = isFloat16 ? sizeof(uint16_t) : sizeof(float);
	uint64_t dstCount = (uint64_t)rows * (uint64_t)hiddenDim;
	uint64_t srcCount = dstCount * 2ULL;
	if (srcCount > UINT32_MAX ||
		packedRecord->bytes != srcCount * elemBytes ||
		resultRecord->bytes != dstCount * elemBytes) {
		nn_metal_set_error("metal: encode tensor swiglu split: buffer length or index range mismatch");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorElementwiseOnce, nn_metal_initialize_tensor_elementwise);
	int useVec4 = ((hiddenDim & 3u) == 0u);
	NNMetalTensorElementwiseOperation pipelineIdx;
	if (isFloat16) {
		pipelineIdx = useVec4 ? NNMetalTensorSwiGLUSplitF16Vec4 : NNMetalTensorSwiGLUSplitF16;
	} else {
		pipelineIdx = useVec4 ? NNMetalTensorSwiGLUSplitVec4 : NNMetalTensorSwiGLUSplit;
	}
	id<MTLComputePipelineState> pipeline = nnMetalTensorElementwisePipelines[pipelineIdx];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorElementwiseError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor swiglu split");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		uint32_t gridX = (hiddenDim + 3u) / 4u;
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:packedRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		[encoder setBytes:&rows length:sizeof(rows) atIndex:2];
		[encoder setBytes:&hiddenDim length:sizeof(hiddenDim) atIndex:3];
		MTLSize limits = [nnMetalDevice maxThreadsPerThreadgroup];
		NSUInteger maxTG = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		NSUInteger tgX = MIN((NSUInteger)gridX, MIN(maxTG, limits.width));
		NSUInteger tgY = MIN((NSUInteger)rows, MIN(maxTG / tgX, limits.height));
		[encoder dispatchThreads:MTLSizeMake(gridX, rows, 1)
			threadsPerThreadgroup:MTLSizeMake(tgX, tgY, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, packedRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_cast(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	uint32_t count,
	uint32_t srcDType,
	uint32_t dstDType
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor cast: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || count == 0 || inputRecord == resultRecord ||
		srcDType > 3u || dstDType > 3u || srcDType == dstDType ||
		(srcDType == 2u && dstDType == 3u) || (srcDType == 3u && dstDType == 2u)) {
		nn_metal_set_error("metal: encode tensor cast: invalid state, alias or dtype pair");
		return NNMetalStatusError;
	}
	uint64_t srcElemBytes = (srcDType == 0u || srcDType == 3u) ? sizeof(float) : sizeof(uint16_t);
	uint64_t dstElemBytes = (dstDType == 0u || dstDType == 3u) ? sizeof(float) : sizeof(uint16_t);
	if ((uint64_t)count * srcElemBytes != inputRecord->bytes ||
		(uint64_t)count * dstElemBytes != resultRecord->bytes) {
		nn_metal_set_error("metal: encode tensor cast: buffer length mismatch");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorCastOnce, nn_metal_initialize_tensor_cast);
	int useVec4 = (count % 4u == 0u);
	NNMetalTensorCastPipeline pipelineIdx;
	if (srcDType == 0u && dstDType == 1u) {
		pipelineIdx = useVec4 ? NNMetalTensorCastF32ToF16Vec4 : NNMetalTensorCastF32ToF16;
	} else if (srcDType == 1u && dstDType == 0u) {
		pipelineIdx = useVec4 ? NNMetalTensorCastF16ToF32Vec4 : NNMetalTensorCastF16ToF32;
	} else if (srcDType == 0u && dstDType == 2u) {
		pipelineIdx = useVec4 ? NNMetalTensorCastF32ToBF16Vec4 : NNMetalTensorCastF32ToBF16;
	} else if (srcDType == 2u && dstDType == 0u) {
		pipelineIdx = useVec4 ? NNMetalTensorCastBF16ToF32Vec4 : NNMetalTensorCastBF16ToF32;
	} else if (srcDType == 1u && dstDType == 2u) {
		pipelineIdx = useVec4 ? NNMetalTensorCastF16ToBF16Vec4 : NNMetalTensorCastF16ToBF16;
	} else if (srcDType == 2u && dstDType == 1u) {
		pipelineIdx = useVec4 ? NNMetalTensorCastBF16ToF16Vec4 : NNMetalTensorCastBF16ToF16;
	} else if (srcDType == 0u && dstDType == 3u) {
		pipelineIdx = useVec4 ? NNMetalTensorCastF32ToI32Vec4 : NNMetalTensorCastF32ToI32;
	} else if (srcDType == 3u && dstDType == 0u) {
		pipelineIdx = useVec4 ? NNMetalTensorCastI32ToF32Vec4 : NNMetalTensorCastI32ToF32;
	} else if (srcDType == 1u && dstDType == 3u) {
		pipelineIdx = useVec4 ? NNMetalTensorCastF16ToI32Vec4 : NNMetalTensorCastF16ToI32;
	} else {
		pipelineIdx = useVec4 ? NNMetalTensorCastI32ToF16Vec4 : NNMetalTensorCastI32ToF16;
	}
	id<MTLComputePipelineState> pipeline = nnMetalTensorCastPipelines[pipelineIdx];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorCastError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor cast");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		uint32_t threads = useVec4 ? (count / 4u) : count;
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		[encoder dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_clip(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	float minVal,
	float maxVal,
	uint32_t count
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	uint64_t bytes = (uint64_t)count * sizeof(float);

	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor clip: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || count == 0 || inputRecord == resultRecord ||
		bytes != inputRecord->bytes || bytes != resultRecord->bytes ||
		isnan(minVal) || isnan(maxVal) || minVal > maxVal) {
		nn_metal_set_error("metal: encode tensor clip: invalid state, bounds, alias or buffer length");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorElementwiseOnce, nn_metal_initialize_tensor_elementwise);
	int useVec4 = (count >= 4u);
	id<MTLComputePipelineState> pipeline = nnMetalTensorElementwisePipelines[useVec4 ? NNMetalTensorClipVec4 : NNMetalTensorClip];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorElementwiseError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor clip");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		uint32_t threads = useVec4 ? ((count + 3u) / 4u) : count;
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		[encoder setBytes:&minVal length:sizeof(minVal) atIndex:2];
		[encoder setBytes:&maxVal length:sizeof(maxVal) atIndex:3];
		if (useVec4) {
			[encoder setBytes:&count length:sizeof(count) atIndex:4];
		}
		NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		[encoder dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_clip_f16(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	float minVal,
	float maxVal,
	uint32_t count
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	uint64_t bytes = (uint64_t)count * sizeof(uint16_t);

	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor clip f16: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || count == 0 || inputRecord == resultRecord ||
		bytes != inputRecord->bytes || bytes != resultRecord->bytes ||
		isnan(minVal) || isnan(maxVal) || minVal > maxVal) {
		nn_metal_set_error("metal: encode tensor clip f16: invalid state, bounds, alias or buffer length");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorElementwiseOnce, nn_metal_initialize_tensor_elementwise);
	int useVec4 = (count % 4u == 0u);
	id<MTLComputePipelineState> pipeline = nnMetalTensorElementwisePipelines[useVec4 ? NNMetalTensorClipF16Vec4 : NNMetalTensorClipF16];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorElementwiseError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor clip f16");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		uint32_t threads = useVec4 ? (count / 4u) : count;
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		[encoder setBytes:&minVal length:sizeof(minVal) atIndex:2];
		[encoder setBytes:&maxVal length:sizeof(maxVal) atIndex:3];
		NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		[encoder dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_leaky_relu(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	float alpha,
	uint32_t count
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	uint64_t bytes = (uint64_t)count * sizeof(float);

	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor leaky relu: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || count == 0 || inputRecord == resultRecord ||
		bytes != inputRecord->bytes || bytes != resultRecord->bytes ||
		!isfinite(alpha)) {
		nn_metal_set_error("metal: encode tensor leaky relu: invalid state, alpha, alias or buffer length");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorElementwiseOnce, nn_metal_initialize_tensor_elementwise);
	int useVec4 = (count >= 4u);
	id<MTLComputePipelineState> pipeline = nnMetalTensorElementwisePipelines[useVec4 ? NNMetalTensorLeakyReLUVec4 : NNMetalTensorLeakyReLU];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorElementwiseError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor leaky relu");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		uint32_t threads = useVec4 ? ((count + 3u) / 4u) : count;
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		[encoder setBytes:&alpha length:sizeof(alpha) atIndex:2];
		if (useVec4) {
			[encoder setBytes:&count length:sizeof(count) atIndex:3];
		}
		NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		[encoder dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_leaky_relu_f16(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	float alpha,
	uint32_t count
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	uint64_t bytes = (uint64_t)count * sizeof(uint16_t);

	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor leaky relu f16: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || count == 0 || inputRecord == resultRecord ||
		bytes != inputRecord->bytes || bytes != resultRecord->bytes ||
		!isfinite(alpha)) {
		nn_metal_set_error("metal: encode tensor leaky relu f16: invalid state, alpha, alias or buffer length");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorElementwiseOnce, nn_metal_initialize_tensor_elementwise);
	int useVec4 = (count % 4u == 0u);
	id<MTLComputePipelineState> pipeline = nnMetalTensorElementwisePipelines[useVec4 ? NNMetalTensorLeakyReLUF16Vec4 : NNMetalTensorLeakyReLUF16];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorElementwiseError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor leaky relu f16");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		uint32_t threads = useVec4 ? (count / 4u) : count;
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		[encoder setBytes:&alpha length:sizeof(alpha) atIndex:2];
		NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		[encoder dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

typedef struct {
	float scale;
	float zeroPoint;
	float qMin;
	float qMax;
} NNMetalQuantizeDequantizeParams;

static int nn_metal_scope_encode_tensor_quantize_dequantize_common(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	float scale,
	float zeroPoint,
	float qMin,
	float qMax,
	uint32_t count,
	uint32_t isFloat16
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	uint64_t elemBytes = isFloat16 ? sizeof(uint16_t) : sizeof(float);
	uint64_t bytes = (uint64_t)count * elemBytes;

	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor quantize dequantize: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || count == 0 || inputRecord == resultRecord ||
		bytes != inputRecord->bytes || bytes != resultRecord->bytes ||
		!(scale > 0.0f && isfinite(scale)) ||
		!isfinite(zeroPoint) || !isfinite(qMin) || !isfinite(qMax) || qMin > qMax) {
		nn_metal_set_error("metal: encode tensor quantize dequantize: invalid state, params, alias or buffer length");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorElementwiseOnce, nn_metal_initialize_tensor_elementwise);
	int useVec4 = isFloat16 ? (count % 4u == 0u) : (count >= 4u);
	NSUInteger pipelineIndex = useVec4 ? NNMetalTensorQuantizeDequantizeVec4 : NNMetalTensorQuantizeDequantize;
	if (isFloat16) {
		pipelineIndex = useVec4 ? NNMetalTensorQuantizeDequantizeF16Vec4 : NNMetalTensorQuantizeDequantizeF16;
	}
	id<MTLComputePipelineState> pipeline = nnMetalTensorElementwisePipelines[pipelineIndex];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorElementwiseError);
		return NNMetalStatusError;
	}

	NNMetalQuantizeDequantizeParams params = {
		.scale = scale,
		.zeroPoint = zeroPoint,
		.qMin = qMin,
		.qMax = qMax,
	};

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor quantize dequantize");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		uint32_t threads = useVec4 ? ((count + 3u) / 4u) : count;
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		[encoder setBytes:&params length:sizeof(params) atIndex:2];
		if (!isFloat16 && useVec4) {
			[encoder setBytes:&count length:sizeof(count) atIndex:3];
		}
		NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		[encoder dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_quantize_dequantize(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	float scale,
	float zeroPoint,
	float qMin,
	float qMax,
	uint32_t count
) {
	return nn_metal_scope_encode_tensor_quantize_dequantize_common(
		scope, input, result, scale, zeroPoint, qMin, qMax, count, 0u
	);
}

int nn_metal_scope_encode_tensor_quantize_dequantize_f16(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	float scale,
	float zeroPoint,
	float qMin,
	float qMax,
	uint32_t count
) {
	return nn_metal_scope_encode_tensor_quantize_dequantize_common(
		scope, input, result, scale, zeroPoint, qMin, qMax, count, 1u
	);
}

int nn_metal_scope_encode_tensor_dynamic_quantize(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer shiftedDst,
	NNMetalBuffer scaleOut,
	uint32_t count,
	uint32_t dstFloat16
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *shiftedRecord = nn_metal_buffer_record(shiftedDst);
	NNMetalBufferRecord *scaleRecord = nn_metal_buffer_record(scaleOut);
	uint64_t inputBytes = (uint64_t)count * sizeof(float);
	uint64_t dstElemBytes = (dstFloat16 != 0u) ? sizeof(uint16_t) : sizeof(float);
	uint64_t dstBytes = (uint64_t)count * dstElemBytes;

	if (scopeRecord == NULL || inputRecord == NULL || shiftedRecord == NULL || scaleRecord == NULL ||
		scopeRecord->committed || count == 0u ||
		inputRecord == shiftedRecord || inputRecord == scaleRecord || shiftedRecord == scaleRecord ||
		inputRecord->bytes != inputBytes || shiftedRecord->bytes != dstBytes || scaleRecord->bytes != sizeof(float)) {
		nn_metal_set_error("metal: encode dynamic quantize: invalid arguments or buffer length mismatch");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalDynamicQuantizeOnce, nn_metal_initialize_dynamic_quantize);
	id<MTLComputePipelineState> stage1 = nnMetalDynamicQuantizePipelines[NNMetalDynamicQuantizeStage1];
	id<MTLComputePipelineState> stage2 = nnMetalDynamicQuantizePipelines[NNMetalDynamicQuantizeStage2];
	id<MTLComputePipelineState> apply = nnMetalDynamicQuantizePipelines[dstFloat16 != 0u ? NNMetalDynamicQuantizeApplyF16 : NNMetalDynamicQuantizeApplyF32];
	if (stage1 == nil || stage2 == nil || apply == nil) {
		nn_metal_set_error(nnMetalDynamicQuantizeError[0] != '\0' ? nnMetalDynamicQuantizeError : "metal: dynamic quantize pipeline is unavailable");
		return NNMetalStatusError;
	}

	typedef struct {
		uint32_t count;
		uint32_t numGroups;
	} NNDynamicQuantizeParams;

	uint32_t numGroups = (uint32_t)(((uint64_t)count + 4095ull) / 4096ull);
	if (numGroups == 0u) {
		numGroups = 1u;
	}
	if (numGroups > 1024u) {
		numGroups = 1024u;
	}
	uint64_t neededScratch = (uint64_t)(numGroups + 1u) * sizeof(float) * 2ull;
	const uint64_t defaultScratch = 1025ull * sizeof(float) * 2ull;
	if (neededScratch < defaultScratch) {
		neededScratch = defaultScratch;
	}

	@autoreleasepool {
		if (scopeRecord->scratchBuffer == nil || scopeRecord->scratchBytes < neededScratch) {
			id<MTLBuffer> scratch = [nnMetalDevice newBufferWithLength:(NSUInteger)neededScratch options:MTLResourceStorageModePrivate];
			if (scratch == nil) {
				nn_metal_set_error("metal: encode dynamic quantize: allocate scratch buffer failed");
				return NNMetalStatusError;
			}
			if (scopeRecord->retainedScratch == nil) {
				scopeRecord->retainedScratch = [[NSMutableArray alloc] init];
			}
			[scopeRecord->retainedScratch addObject:scratch];
			scopeRecord->scratchBuffer = scratch;
			scopeRecord->scratchBytes = neededScratch;
			[scratch release];
		}

		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode dynamic quantize");
		if (encoder == nil) {
			return NNMetalStatusError;
		}

		NNDynamicQuantizeParams params;
		params.count = count;
		params.numGroups = numGroups;

		// Stage 1: parallel block reduction of min(0, x) and max(0, x) with float4 loads.
		// When numGroups == 1, stage1 writes (scale, zp) directly and stage2 is skipped.
		[encoder setComputePipelineState:stage1];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:scopeRecord->scratchBuffer offset:0 atIndex:1];
		[encoder setBytes:&params length:sizeof(params) atIndex:2];
		[encoder setBuffer:scaleRecord->value offset:0 atIndex:3];
		[encoder dispatchThreadgroups:MTLSizeMake(numGroups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

		if (numGroups > 1u) {
			// Stage 2: final reduction + compute scale and zero-point.
			[encoder setComputePipelineState:stage2];
			[encoder setBuffer:scopeRecord->scratchBuffer offset:0 atIndex:0];
			[encoder setBuffer:scaleRecord->value offset:0 atIndex:1];
			[encoder setBytes:&params length:sizeof(params) atIndex:2];
			[encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
		}

		// Stage 3: vectorized quantize and shift into shiftedDst (4 elements/thread).
		uint32_t applyThreads = (count + 3u) / 4u;
		NSUInteger tgWidth = [apply maxTotalThreadsPerThreadgroup];
		if (tgWidth > 256) {
			tgWidth = 256;
		}
		if (tgWidth > applyThreads) {
			tgWidth = applyThreads;
		}
		if (tgWidth == 0) {
			tgWidth = 1;
		}
		[encoder setComputePipelineState:apply];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:scopeRecord->scratchBuffer offset:0 atIndex:1];
		[encoder setBuffer:shiftedRecord->value offset:0 atIndex:2];
		[encoder setBytes:&params length:sizeof(params) atIndex:3];
		[encoder dispatchThreads:MTLSizeMake(applyThreads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgWidth, 1, 1)];

		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, shiftedRecord);
		nn_metal_scope_retain_buffer(scopeRecord, scaleRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_scale(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	float scale,
	uint32_t count
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	uint64_t bytes = (uint64_t)count * sizeof(float);

	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor scale: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || count == 0 || inputRecord == resultRecord ||
		bytes != inputRecord->bytes || bytes != resultRecord->bytes) {
		nn_metal_set_error("metal: encode tensor scale: invalid state, alias or buffer length");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorBroadcastOnce, nn_metal_initialize_tensor_broadcast);
	id<MTLComputePipelineState> pipeline = nnMetalTensorBroadcastPipelines[NNMetalTensorScale];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorBroadcastError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor scale");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		uint32_t threads = (count + 3u) / 4u;
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		[encoder setBytes:&scale length:sizeof(scale) atIndex:2];
		[encoder setBytes:&count length:sizeof(count) atIndex:3];
		NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		[encoder dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_scale_f16(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	float scale,
	uint32_t count
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	uint64_t bytes = (uint64_t)count * sizeof(uint16_t);

	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor scale f16: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || count == 0 || inputRecord == resultRecord ||
		bytes != inputRecord->bytes || bytes != resultRecord->bytes) {
		nn_metal_set_error("metal: encode tensor scale f16: invalid state, alias or buffer length");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorBroadcastOnce, nn_metal_initialize_tensor_broadcast);
	id<MTLComputePipelineState> pipeline = nnMetalTensorBroadcastPipelines[NNMetalTensorScaleF16];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorBroadcastError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor scale f16");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		uint32_t threads = (count + 3u) / 4u;
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		[encoder setBytes:&scale length:sizeof(scale) atIndex:2];
		[encoder setBytes:&count length:sizeof(count) atIndex:3];
		NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		[encoder dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

typedef struct {
	uint32_t outer;
	uint32_t inH;
	uint32_t inW;
	uint32_t outH;
	uint32_t outW;
	uint32_t count;
} NNMetalResizeNearest2DParams;

int nn_metal_scope_encode_tensor_resize_nearest_2d(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	uint32_t outer,
	uint32_t inH,
	uint32_t inW,
	uint32_t outH,
	uint32_t outW
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor resize nearest 2d: invalid handles");
		return NNMetalStatusError;
	}
	uint64_t inCount = (uint64_t)outer * (uint64_t)inH * (uint64_t)inW;
	uint64_t outCount = (uint64_t)outer * (uint64_t)outH * (uint64_t)outW;
	if (scopeRecord->committed || outer == 0 || inH == 0 || inW == 0 || outH == 0 || outW == 0 ||
		outCount > UINT32_MAX || inputRecord == resultRecord ||
		inCount * sizeof(float) != inputRecord->bytes || outCount * sizeof(float) != resultRecord->bytes) {
		nn_metal_set_error("metal: encode tensor resize nearest 2d: invalid state, alias, or dimensions");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorBroadcastOnce, nn_metal_initialize_tensor_broadcast);
	id<MTLComputePipelineState> pipeline = nnMetalTensorBroadcastPipelines[NNMetalTensorResizeNearest2D];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorBroadcastError);
		return NNMetalStatusError;
	}

	NNMetalResizeNearest2DParams params = {
		.outer = outer,
		.inH = inH,
		.inW = inW,
		.outH = outH,
		.outW = outW,
		.count = (uint32_t)outCount,
	};

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor resize nearest 2d");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		[encoder setBytes:&params length:sizeof(params) atIndex:2];
		NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		[encoder dispatchThreads:MTLSizeMake(params.count, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_resize_nearest_2d_f16(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	uint32_t outer,
	uint32_t inH,
	uint32_t inW,
	uint32_t outH,
	uint32_t outW
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor resize nearest 2d f16: invalid handles");
		return NNMetalStatusError;
	}
	uint64_t inCount = (uint64_t)outer * (uint64_t)inH * (uint64_t)inW;
	uint64_t outCount = (uint64_t)outer * (uint64_t)outH * (uint64_t)outW;
	if (scopeRecord->committed || outer == 0 || inH == 0 || inW == 0 || outH == 0 || outW == 0 ||
		outCount > UINT32_MAX || inputRecord == resultRecord ||
		inCount * sizeof(uint16_t) != inputRecord->bytes || outCount * sizeof(uint16_t) != resultRecord->bytes) {
		nn_metal_set_error("metal: encode tensor resize nearest 2d f16: invalid state, alias, or dimensions");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorBroadcastOnce, nn_metal_initialize_tensor_broadcast);
	id<MTLComputePipelineState> pipeline = nnMetalTensorBroadcastPipelines[NNMetalTensorResizeNearest2DF16];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorBroadcastError);
		return NNMetalStatusError;
	}

	NNMetalResizeNearest2DParams params = {
		.outer = outer,
		.inH = inH,
		.inW = inW,
		.outH = outH,
		.outW = outW,
		.count = (uint32_t)outCount,
	};

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor resize nearest 2d f16");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		[encoder setBytes:&params length:sizeof(params) atIndex:2];
		MTLSize limits = [nnMetalDevice maxThreadsPerThreadgroup];
		uint32_t gridX = (outW + 3u) / 4u;
		NSUInteger maxTG = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		NSUInteger targetX = (outH > 1u) ? (NSUInteger)32 : maxTG;
		NSUInteger tgX = MIN((NSUInteger)gridX, MIN(targetX, MIN(maxTG, limits.width)));
		NSUInteger tgY = MIN((NSUInteger)outH, MIN(maxTG / tgX, limits.height));
		NSUInteger tgZ = MIN((NSUInteger)outer, MIN(maxTG / (tgX * tgY), limits.depth));
		[encoder dispatchThreads:MTLSizeMake(gridX, outH, outer)
			threadsPerThreadgroup:MTLSizeMake(tgX, tgY, tgZ)];
		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

static int nn_metal_scope_encode_tensor_resize_2d_common(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	NNMetalResize2DParams params,
	uint32_t isFloat16,
	int isBicubic
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor resize 2d: invalid handles");
		return NNMetalStatusError;
	}
	uint64_t inCount = (uint64_t)params.outer * (uint64_t)params.inH * (uint64_t)params.inW;
	uint64_t outCount = (uint64_t)params.outer * (uint64_t)params.outH * (uint64_t)params.outW;
	uint64_t elemBytes = isFloat16 ? sizeof(uint16_t) : sizeof(float);
	if (scopeRecord->committed || params.outer == 0 || params.inH == 0 || params.inW == 0 ||
		params.outH == 0 || params.outW == 0 ||
		inCount > UINT32_MAX || outCount > UINT32_MAX || params.count != (uint32_t)outCount ||
		inputRecord == resultRecord ||
		inCount * elemBytes != inputRecord->bytes || outCount * elemBytes != resultRecord->bytes ||
		(isBicubic && !isfinite(params.cubicCoeffA))) {
		nn_metal_set_error("metal: encode tensor resize 2d: invalid state, alias, params or dimensions");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorResizeOnce, nn_metal_initialize_tensor_resize);
	NSUInteger pipelineIndex = isBicubic
		? (isFloat16 ? NNMetalTensorResizeBicubic2DF16 : NNMetalTensorResizeBicubic2DF32)
		: (isFloat16 ? NNMetalTensorResizeBilinear2DF16 : NNMetalTensorResizeBilinear2DF32);
	id<MTLComputePipelineState> pipeline = nnMetalTensorResizePipelines[pipelineIndex];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorResizeError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor resize 2d");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		[encoder setBytes:&params length:sizeof(params) atIndex:2];
		if (!isBicubic && isFloat16) {
			MTLSize limits = [nnMetalDevice maxThreadsPerThreadgroup];
			uint32_t gridX = (params.outW + 3u) / 4u;
			NSUInteger maxTG = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
			NSUInteger targetX = (params.outH > 1u) ? (NSUInteger)32 : maxTG;
			NSUInteger tgX = MIN((NSUInteger)gridX, MIN(targetX, MIN(maxTG, limits.width)));
			NSUInteger tgY = MIN((NSUInteger)params.outH, MIN(maxTG / tgX, limits.height));
			NSUInteger tgZ = MIN((NSUInteger)params.outer, MIN(maxTG / (tgX * tgY), limits.depth));
			[encoder dispatchThreads:MTLSizeMake(gridX, params.outH, params.outer)
				threadsPerThreadgroup:MTLSizeMake(tgX, tgY, tgZ)];
		} else {
			NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
			[encoder dispatchThreads:MTLSizeMake(params.count, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		}
		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_resize_bilinear_2d(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	NNMetalResize2DParams params,
	uint32_t isFloat16
) {
	return nn_metal_scope_encode_tensor_resize_2d_common(scope, input, result, params, isFloat16, 0);
}

int nn_metal_scope_encode_tensor_resize_bicubic_2d(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	NNMetalResize2DParams params,
	uint32_t isFloat16
) {
	return nn_metal_scope_encode_tensor_resize_2d_common(scope, input, result, params, isFloat16, 1);
}

int nn_metal_scope_encode_tensor_broadcast(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	NNMetalBroadcastParams params
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *leftRecord = nn_metal_buffer_record(left);
	NNMetalBufferRecord *rightRecord = nn_metal_buffer_record(right);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || leftRecord == NULL || rightRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor broadcast: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || leftRecord == resultRecord || rightRecord == resultRecord ||
		params.op > 5u || params.rank == 0u || params.rank > 6u || params.count == 0u) {
		nn_metal_set_error("metal: encode tensor broadcast: invalid state, operation, alias or rank");
		return NNMetalStatusError;
	}
	uint64_t outBytes = (uint64_t)params.count * sizeof(float);
	if (outBytes != resultRecord->bytes ||
		leftRecord->bytes == 0 || (leftRecord->bytes % sizeof(float)) != 0 ||
		rightRecord->bytes == 0 || (rightRecord->bytes % sizeof(float)) != 0) {
		nn_metal_set_error("metal: encode tensor broadcast: buffer length mismatch");
		return NNMetalStatusError;
	}
	uint64_t leftCount = leftRecord->bytes / sizeof(float);
	uint64_t rightCount = rightRecord->bytes / sizeof(float);
	uint64_t product = 1;
	uint64_t maxLeft = 0;
	uint64_t maxRight = 0;
	for (uint32_t d = 0; d < params.rank; d++) {
		if (params.dims[d] == 0u) {
			nn_metal_set_error("metal: encode tensor broadcast: zero dimension");
			return NNMetalStatusError;
		}
		product *= (uint64_t)params.dims[d];
		if (product > UINT32_MAX) {
			nn_metal_set_error("metal: encode tensor broadcast: element count exceeds uint32");
			return NNMetalStatusError;
		}
		maxLeft += (uint64_t)(params.dims[d] - 1u) * (uint64_t)params.leftStrides[d];
		maxRight += (uint64_t)(params.dims[d] - 1u) * (uint64_t)params.rightStrides[d];
	}
	if (product != (uint64_t)params.count || maxLeft >= leftCount || maxRight >= rightCount) {
		nn_metal_set_error("metal: encode tensor broadcast: strides exceed input buffer length");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorBroadcastOnce, nn_metal_initialize_tensor_broadcast);
	NSUInteger pipelineIndex = NNMetalTensorBroadcastGeneral;
	if (params.rank == 1u) {
		if (params.leftStrides[0] == 1u && params.rightStrides[0] == 0u) {
			params.mode = 0u;
			pipelineIndex = NNMetalTensorBroadcastScalar;
		} else if (params.leftStrides[0] == 0u && params.rightStrides[0] == 1u) {
			params.mode = 1u;
			pipelineIndex = NNMetalTensorBroadcastScalar;
		} else if (params.leftStrides[0] == 0u && params.rightStrides[0] == 0u) {
			params.mode = 2u;
			pipelineIndex = NNMetalTensorBroadcastScalar;
		} else if (params.leftStrides[0] == 1u && params.rightStrides[0] == 1u) {
			params.mode = 3u;
			pipelineIndex = NNMetalTensorBroadcastScalar;
		}
	} else if (params.rank == 2u) {
		uint32_t cols = params.dims[1];
		if (params.leftStrides[0] == cols && params.leftStrides[1] == 1u &&
			params.rightStrides[0] == 0u && params.rightStrides[1] == 1u) {
			params.mode = 0u;
			pipelineIndex = (cols % 4u == 0u) ? NNMetalTensorBroadcastLastAxisVec4 : NNMetalTensorBroadcastLastAxis;
		} else if (params.rightStrides[0] == cols && params.rightStrides[1] == 1u &&
			params.leftStrides[0] == 0u && params.leftStrides[1] == 1u) {
			params.mode = 1u;
			pipelineIndex = (cols % 4u == 0u) ? NNMetalTensorBroadcastLastAxisVec4 : NNMetalTensorBroadcastLastAxis;
		}
	}

	id<MTLComputePipelineState> pipeline = nnMetalTensorBroadcastPipelines[pipelineIndex];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorBroadcastError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor broadcast");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
		[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
		[encoder setBytes:&params length:sizeof(params) atIndex:3];
		NSUInteger maxThreads = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		if (pipelineIndex == NNMetalTensorBroadcastLastAxis || pipelineIndex == NNMetalTensorBroadcastLastAxisVec4) {
			NSUInteger rows = (NSUInteger)params.dims[0];
			NSUInteger cols = (pipelineIndex == NNMetalTensorBroadcastLastAxisVec4)
				? ((NSUInteger)params.dims[1] / 4u)
				: (NSUInteger)params.dims[1];
			NSUInteger tgX = MIN(cols, maxThreads);
			NSUInteger tgY = MIN(rows, MAX((NSUInteger)1, maxThreads / tgX));
			[encoder dispatchThreads:MTLSizeMake(cols, rows, 1) threadsPerThreadgroup:MTLSizeMake(tgX, tgY, 1)];
		} else if (pipelineIndex == NNMetalTensorBroadcastScalar) {
			NSUInteger threads = ((NSUInteger)params.count + 3u) / 4u;
			[encoder dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(maxThreads, 1, 1)];
		} else {
			[encoder dispatchThreads:MTLSizeMake(params.count, 1, 1) threadsPerThreadgroup:MTLSizeMake(maxThreads, 1, 1)];
		}
		nn_metal_scope_retain_buffer(scopeRecord, leftRecord);
		nn_metal_scope_retain_buffer(scopeRecord, rightRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_broadcast_f16(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	NNMetalBroadcastParams params
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *leftRecord = nn_metal_buffer_record(left);
	NNMetalBufferRecord *rightRecord = nn_metal_buffer_record(right);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || leftRecord == NULL || rightRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor broadcast f16: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || leftRecord == resultRecord || rightRecord == resultRecord ||
		params.op > 5u || params.rank == 0u || params.rank > 6u || params.count == 0u) {
		nn_metal_set_error("metal: encode tensor broadcast f16: invalid state, operation, alias or rank");
		return NNMetalStatusError;
	}
	uint64_t outBytes = (uint64_t)params.count * sizeof(uint16_t);
	if (outBytes != resultRecord->bytes ||
		leftRecord->bytes == 0 || (leftRecord->bytes % sizeof(uint16_t)) != 0 ||
		rightRecord->bytes == 0 || (rightRecord->bytes % sizeof(uint16_t)) != 0) {
		nn_metal_set_error("metal: encode tensor broadcast f16: buffer length mismatch");
		return NNMetalStatusError;
	}
	uint64_t leftCount = leftRecord->bytes / sizeof(uint16_t);
	uint64_t rightCount = rightRecord->bytes / sizeof(uint16_t);
	uint64_t product = 1;
	uint64_t maxLeft = 0;
	uint64_t maxRight = 0;
	for (uint32_t d = 0; d < params.rank; d++) {
		if (params.dims[d] == 0u) {
			nn_metal_set_error("metal: encode tensor broadcast f16: zero dimension");
			return NNMetalStatusError;
		}
		product *= (uint64_t)params.dims[d];
		if (product > UINT32_MAX) {
			nn_metal_set_error("metal: encode tensor broadcast f16: element count exceeds uint32");
			return NNMetalStatusError;
		}
		maxLeft += (uint64_t)(params.dims[d] - 1u) * (uint64_t)params.leftStrides[d];
		maxRight += (uint64_t)(params.dims[d] - 1u) * (uint64_t)params.rightStrides[d];
	}
	if (product != (uint64_t)params.count || maxLeft >= leftCount || maxRight >= rightCount) {
		nn_metal_set_error("metal: encode tensor broadcast f16: strides exceed input buffer length");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorBroadcastOnce, nn_metal_initialize_tensor_broadcast);
	NSUInteger pipelineIndex = NNMetalTensorBroadcastGeneralF16;
	if (params.rank == 1u) {
		if (params.leftStrides[0] == 1u && params.rightStrides[0] == 0u) {
			params.mode = 0u;
			pipelineIndex = NNMetalTensorBroadcastScalarF16;
		} else if (params.leftStrides[0] == 0u && params.rightStrides[0] == 1u) {
			params.mode = 1u;
			pipelineIndex = NNMetalTensorBroadcastScalarF16;
		} else if (params.leftStrides[0] == 0u && params.rightStrides[0] == 0u) {
			params.mode = 2u;
			pipelineIndex = NNMetalTensorBroadcastScalarF16;
		} else if (params.leftStrides[0] == 1u && params.rightStrides[0] == 1u) {
			params.mode = 3u;
			pipelineIndex = NNMetalTensorBroadcastScalarF16;
		}
	} else if (params.rank == 2u) {
		uint32_t cols = params.dims[1];
		if (params.leftStrides[0] == cols && params.leftStrides[1] == 1u &&
			params.rightStrides[0] == 0u && params.rightStrides[1] == 1u) {
			params.mode = 0u;
			pipelineIndex = (cols % 4u == 0u) ? NNMetalTensorBroadcastLastAxisF16Vec4 : NNMetalTensorBroadcastLastAxisF16;
		} else if (params.rightStrides[0] == cols && params.rightStrides[1] == 1u &&
			params.leftStrides[0] == 0u && params.leftStrides[1] == 1u) {
			params.mode = 1u;
			pipelineIndex = (cols % 4u == 0u) ? NNMetalTensorBroadcastLastAxisF16Vec4 : NNMetalTensorBroadcastLastAxisF16;
		}
	}

	id<MTLComputePipelineState> pipeline = nnMetalTensorBroadcastPipelines[pipelineIndex];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorBroadcastError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor broadcast f16");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
		[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
		[encoder setBytes:&params length:sizeof(params) atIndex:3];
		NSUInteger maxThreads = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		if (pipelineIndex == NNMetalTensorBroadcastLastAxisF16 || pipelineIndex == NNMetalTensorBroadcastLastAxisF16Vec4) {
			NSUInteger rows = (NSUInteger)params.dims[0];
			NSUInteger cols = (pipelineIndex == NNMetalTensorBroadcastLastAxisF16Vec4)
				? ((NSUInteger)params.dims[1] / 4u)
				: (NSUInteger)params.dims[1];
			NSUInteger tgX = MIN(cols, maxThreads);
			NSUInteger tgY = MIN(rows, MAX((NSUInteger)1, maxThreads / tgX));
			[encoder dispatchThreads:MTLSizeMake(cols, rows, 1) threadsPerThreadgroup:MTLSizeMake(tgX, tgY, 1)];
		} else if (pipelineIndex == NNMetalTensorBroadcastScalarF16) {
			NSUInteger threads = ((NSUInteger)params.count + 3u) / 4u;
			[encoder dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(maxThreads, 1, 1)];
		} else {
			[encoder dispatchThreads:MTLSizeMake(params.count, 1, 1) threadsPerThreadgroup:MTLSizeMake(maxThreads, 1, 1)];
		}
		nn_metal_scope_retain_buffer(scopeRecord, leftRecord);
		nn_metal_scope_retain_buffer(scopeRecord, rightRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

static int nn_metal_scope_encode_tensor_broadcast_to_i32_common(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	NNMetalBroadcastParams params,
	uint64_t inElemBytes,
	NNMetalTensorBroadcastPipeline pipelineIdx,
	uint32_t minOp,
	uint32_t maxOp
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *leftRecord = nn_metal_buffer_record(left);
	NNMetalBufferRecord *rightRecord = nn_metal_buffer_record(right);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || leftRecord == NULL || rightRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor broadcast i32: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || leftRecord == resultRecord || rightRecord == resultRecord ||
		params.op < minOp || params.op > maxOp || params.rank == 0u || params.rank > 6u || params.count == 0u) {
		nn_metal_set_error("metal: encode tensor broadcast i32: invalid state, alias, op or rank");
		return NNMetalStatusError;
	}
	if (resultRecord->bytes != (uint64_t)params.count * sizeof(int32_t) ||
		leftRecord->bytes == 0 || (leftRecord->bytes % inElemBytes) != 0 ||
		rightRecord->bytes == 0 || (rightRecord->bytes % inElemBytes) != 0) {
		nn_metal_set_error("metal: encode tensor broadcast i32: buffer length mismatch");
		return NNMetalStatusError;
	}
	uint64_t leftCount = leftRecord->bytes / inElemBytes;
	uint64_t rightCount = rightRecord->bytes / inElemBytes;
	uint64_t product = 1;
	uint64_t maxLeft = 0;
	uint64_t maxRight = 0;
	for (uint32_t d = 0; d < params.rank; d++) {
		if (params.dims[d] == 0u) {
			nn_metal_set_error("metal: encode tensor broadcast i32: zero dimension");
			return NNMetalStatusError;
		}
		product *= (uint64_t)params.dims[d];
		if (product > UINT32_MAX) {
			nn_metal_set_error("metal: encode tensor broadcast i32: element count exceeds uint32");
			return NNMetalStatusError;
		}
		maxLeft += (uint64_t)(params.dims[d] - 1u) * (uint64_t)params.leftStrides[d];
		maxRight += (uint64_t)(params.dims[d] - 1u) * (uint64_t)params.rightStrides[d];
	}
	if (product != (uint64_t)params.count || maxLeft >= leftCount || maxRight >= rightCount) {
		nn_metal_set_error("metal: encode tensor broadcast i32: strides exceed input buffer length");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorBroadcastOnce, nn_metal_initialize_tensor_broadcast);
	id<MTLComputePipelineState> pipeline = nnMetalTensorBroadcastPipelines[pipelineIdx];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorBroadcastError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor broadcast i32");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
		[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
		[encoder setBytes:&params length:sizeof(params) atIndex:3];
		NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		[encoder dispatchThreads:MTLSizeMake(params.count, 1, 1)
			threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, leftRecord);
		nn_metal_scope_retain_buffer(scopeRecord, rightRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_broadcast_cmp_f32_i32(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	NNMetalBroadcastParams params
) {
	return nn_metal_scope_encode_tensor_broadcast_to_i32_common(
		scope, left, right, result, params, sizeof(float), NNMetalTensorBroadcastCmpF32I32, 4u, 8u
	);
}

int nn_metal_scope_encode_tensor_broadcast_cmp_f16_i32(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	NNMetalBroadcastParams params
) {
	return nn_metal_scope_encode_tensor_broadcast_to_i32_common(
		scope, left, right, result, params, sizeof(uint16_t), NNMetalTensorBroadcastCmpF16I32, 4u, 8u
	);
}

int nn_metal_scope_encode_tensor_broadcast_i32(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	NNMetalBroadcastParams params
) {
	return nn_metal_scope_encode_tensor_broadcast_to_i32_common(
		scope, left, right, result, params, sizeof(int32_t), NNMetalTensorBroadcastI32, 4u, 10u
	);
}

int nn_metal_scope_encode_tensor_logical_not_i32(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	uint32_t count
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor logical not i32: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || count == 0 || inputRecord == resultRecord) {
		nn_metal_set_error("metal: encode tensor logical not i32: invalid state or alias");
		return NNMetalStatusError;
	}
	uint64_t bytes = (uint64_t)count * sizeof(int32_t);
	if (inputRecord->bytes != bytes || resultRecord->bytes != bytes) {
		nn_metal_set_error("metal: encode tensor logical not i32: buffer length mismatch");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorBroadcastOnce, nn_metal_initialize_tensor_broadcast);
	id<MTLComputePipelineState> pipeline = nnMetalTensorBroadcastPipelines[NNMetalTensorLogicalNotI32];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorBroadcastError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor logical not i32");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		[encoder setBytes:&count length:sizeof(count) atIndex:2];
		NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		[encoder dispatchThreads:MTLSizeMake(count, 1, 1)
			threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_reduce_sum(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	uint32_t outer,
	uint32_t axisSize,
	uint32_t inner,
	uint32_t isFloat16
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor reduce sum: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || inputRecord == resultRecord ||
		outer == 0 || axisSize == 0 || inner == 0) {
		nn_metal_set_error("metal: encode tensor reduce sum: invalid state, alias or dimensions");
		return NNMetalStatusError;
	}
	uint64_t totalIn = (uint64_t)outer * (uint64_t)axisSize;
	if (totalIn > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor reduce sum: input element count exceeds uint32");
		return NNMetalStatusError;
	}
	totalIn *= (uint64_t)inner;
	uint64_t totalOut = (uint64_t)outer * (uint64_t)inner;
	if (totalIn > UINT32_MAX || totalOut > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor reduce sum: element count exceeds uint32");
		return NNMetalStatusError;
	}
	uint64_t elemBytes = isFloat16 ? sizeof(uint16_t) : sizeof(float);
	if (inputRecord->bytes != totalIn * elemBytes || resultRecord->bytes != totalOut * elemBytes) {
		nn_metal_set_error("metal: encode tensor reduce sum: buffer length mismatch");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorReduceSumOnce, nn_metal_initialize_tensor_reduce_sum);
	int useLastAxisTG = (inner == 1u && axisSize >= 64u);
	int useStridedTG = (!useLastAxisTG && axisSize >= 256u && totalOut <= 4096u);
	NSUInteger pipelineIndex;
	if (useLastAxisTG) {
		pipelineIndex = isFloat16 ? NNMetalTensorReduceSumLastAxisF16 : NNMetalTensorReduceSumLastAxis;
	} else if (useStridedTG) {
		pipelineIndex = isFloat16 ? NNMetalTensorReduceSumStridedTGF16 : NNMetalTensorReduceSumStridedTG;
	} else {
		pipelineIndex = isFloat16 ? NNMetalTensorReduceSumStridedF16 : NNMetalTensorReduceSumStrided;
	}
	id<MTLComputePipelineState> pipeline = nnMetalTensorReduceSumPipelines[pipelineIndex];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorReduceSumError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor reduce sum");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		uint32_t params[3] = { outer, axisSize, inner };
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		[encoder setBytes:params length:sizeof(params) atIndex:2];
		if (useLastAxisTG || useStridedTG) {
			NSUInteger tgSize = 256;
			if (axisSize <= 64u) {
				tgSize = 64;
			} else if (axisSize <= 128u) {
				tgSize = 128;
			}
			tgSize = MIN(tgSize, [pipeline maxTotalThreadsPerThreadgroup]);
			[encoder dispatchThreadgroups:MTLSizeMake((NSUInteger)totalOut, 1, 1)
				threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
		} else {
			NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
			[encoder dispatchThreads:MTLSizeMake((NSUInteger)totalOut, 1, 1)
				threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		}
		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_reduce_sum_i32(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	uint32_t outer,
	uint32_t axisSize,
	uint32_t inner
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor reduce sum i32: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || inputRecord == resultRecord ||
		outer == 0 || axisSize == 0 || inner == 0) {
		nn_metal_set_error("metal: encode tensor reduce sum i32: invalid state, alias or dimensions");
		return NNMetalStatusError;
	}
	uint64_t totalIn = (uint64_t)outer * (uint64_t)axisSize;
	if (totalIn > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor reduce sum i32: input element count exceeds uint32");
		return NNMetalStatusError;
	}
	totalIn *= (uint64_t)inner;
	uint64_t totalOut = (uint64_t)outer * (uint64_t)inner;
	if (totalIn > UINT32_MAX || totalOut > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor reduce sum i32: element count exceeds uint32");
		return NNMetalStatusError;
	}
	uint64_t elemBytes = sizeof(int32_t);
	if (inputRecord->bytes != totalIn * elemBytes || resultRecord->bytes != totalOut * elemBytes) {
		nn_metal_set_error("metal: encode tensor reduce sum i32: buffer length mismatch");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorReduceSumOnce, nn_metal_initialize_tensor_reduce_sum);
	int useLastAxisTG = (inner == 1u && axisSize >= 64u);
	int useStridedTG = (!useLastAxisTG && axisSize >= 256u && totalOut <= 4096u);
	NSUInteger pipelineIndex;
	if (useLastAxisTG) {
		pipelineIndex = NNMetalTensorReduceSumLastAxisI32;
	} else if (useStridedTG) {
		pipelineIndex = NNMetalTensorReduceSumStridedTGI32;
	} else {
		pipelineIndex = NNMetalTensorReduceSumStridedI32;
	}
	id<MTLComputePipelineState> pipeline = nnMetalTensorReduceSumPipelines[pipelineIndex];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorReduceSumError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor reduce sum i32");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		uint32_t params[3] = { outer, axisSize, inner };
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		[encoder setBytes:params length:sizeof(params) atIndex:2];
		if (useLastAxisTG || useStridedTG) {
			NSUInteger tgSize = 256;
			if (axisSize <= 64u) {
				tgSize = 64;
			} else if (axisSize <= 128u) {
				tgSize = 128;
			}
			tgSize = MIN(tgSize, [pipeline maxTotalThreadsPerThreadgroup]);
			[encoder dispatchThreadgroups:MTLSizeMake((NSUInteger)totalOut, 1, 1)
				threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
		} else {
			NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
			[encoder dispatchThreads:MTLSizeMake((NSUInteger)totalOut, 1, 1)
				threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		}
		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

static uint32_t nn_next_pow2_u32(uint32_t v) {
	if (v <= 1u) {
		return 1u;
	}
	v--;
	v |= v >> 1;
	v |= v >> 2;
	v |= v >> 4;
	v |= v >> 8;
	v |= v >> 16;
	return v + 1u;
}

static int nn_metal_scope_ensure_scratch(NNMetalScopeRecord *scopeRecord, uint64_t neededScratch, const char *errPrefix) {
	if (scopeRecord->scratchBuffer != nil && scopeRecord->scratchBytes >= neededScratch) {
		return NNMetalStatusSuccess;
	}
	id<MTLBuffer> scratch = [nnMetalDevice newBufferWithLength:(NSUInteger)neededScratch options:MTLResourceStorageModePrivate];
	if (scratch == nil) {
		nn_metal_set_error(errPrefix);
		return NNMetalStatusError;
	}
	if (scopeRecord->retainedScratch == nil) {
		scopeRecord->retainedScratch = [[NSMutableArray alloc] init];
	}
	[scopeRecord->retainedScratch addObject:scratch];
	scopeRecord->scratchBuffer = scratch;
	scopeRecord->scratchBytes = neededScratch;
	[scratch release];
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_reduce_minmax(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	uint32_t outer,
	uint32_t axisSize,
	uint32_t inner,
	uint32_t isMin,
	uint32_t isFloat16
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor reduce minmax: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || inputRecord == resultRecord ||
		outer == 0u || axisSize == 0u || inner == 0u) {
		nn_metal_set_error("metal: encode tensor reduce minmax: invalid state, alias or dimensions");
		return NNMetalStatusError;
	}
	uint64_t totalIn = (uint64_t)outer * (uint64_t)axisSize;
	if (totalIn > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor reduce minmax: input element count exceeds uint32");
		return NNMetalStatusError;
	}
	totalIn *= (uint64_t)inner;
	uint64_t totalOut = (uint64_t)outer * (uint64_t)inner;
	if (totalIn > UINT32_MAX || totalOut > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor reduce minmax: element count exceeds uint32");
		return NNMetalStatusError;
	}
	uint64_t elemBytes = isFloat16 ? sizeof(uint16_t) : sizeof(float);
	if (inputRecord->bytes != totalIn * elemBytes || resultRecord->bytes != totalOut * elemBytes) {
		nn_metal_set_error("metal: encode tensor reduce minmax: buffer length mismatch");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorReduceMinMaxOnce, nn_metal_initialize_tensor_reduce_minmax);
	int useLastAxisTG = (inner == 1u && axisSize >= 64u);
	int useStridedTG = (!useLastAxisTG && axisSize >= 256u && totalOut <= 4096u);
	NSUInteger pipelineIndex;
	if (useLastAxisTG) {
		pipelineIndex = isFloat16 ? NNMetalTensorReduceMinMaxLastAxisF16 : NNMetalTensorReduceMinMaxLastAxis;
	} else if (useStridedTG) {
		pipelineIndex = isFloat16 ? NNMetalTensorReduceMinMaxStridedTGF16 : NNMetalTensorReduceMinMaxStridedTG;
	} else {
		pipelineIndex = isFloat16 ? NNMetalTensorReduceMinMaxStridedF16 : NNMetalTensorReduceMinMaxStrided;
	}
	id<MTLComputePipelineState> pipeline = nnMetalTensorReduceMinMaxPipelines[pipelineIndex];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorReduceMinMaxError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor reduce minmax");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		uint32_t params[4] = { outer, axisSize, inner, isMin != 0u ? 1u : 0u };
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		[encoder setBytes:params length:sizeof(params) atIndex:2];
		if (useLastAxisTG || useStridedTG) {
			NSUInteger tgSize = 256;
			if (axisSize <= 64u) {
				tgSize = 64;
			} else if (axisSize <= 128u) {
				tgSize = 128;
			}
			tgSize = MIN(tgSize, [pipeline maxTotalThreadsPerThreadgroup]);
			[encoder dispatchThreadgroups:MTLSizeMake((NSUInteger)totalOut, 1, 1)
				threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
		} else {
			NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
			[encoder dispatchThreads:MTLSizeMake((NSUInteger)totalOut, 1, 1)
				threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		}
		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_grid_sample_2d(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer grid,
	NNMetalBuffer result,
	NNMetalGridSample2DParams params,
	uint32_t isFloat16
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *gridRecord = nn_metal_buffer_record(grid);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || inputRecord == NULL || gridRecord == NULL || resultRecord == NULL ||
		scopeRecord->committed || inputRecord == resultRecord || gridRecord == resultRecord ||
		params.batch == 0u || params.channels == 0u || params.inH == 0u || params.inW == 0u ||
		params.outH == 0u || params.outW == 0u || params.mode > 1u || params.paddingMode > 2u) {
		nn_metal_set_error("metal: encode tensor grid sample 2d: invalid handles, dimensions or mode");
		return NNMetalStatusError;
	}
	uint64_t inCount = (uint64_t)params.batch * (uint64_t)params.channels * (uint64_t)params.inH * (uint64_t)params.inW;
	uint64_t outHW = (uint64_t)params.outH * (uint64_t)params.outW;
	uint64_t gridCount = (uint64_t)params.batch * outHW * 2ull;
	uint64_t outCount = (uint64_t)params.batch * (uint64_t)params.channels * outHW;
	if (inCount > UINT32_MAX || gridCount > UINT32_MAX || outCount > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor grid sample 2d: element count exceeds uint32");
		return NNMetalStatusError;
	}
	uint64_t elemBytes = (isFloat16 != 0u) ? sizeof(uint16_t) : sizeof(float);
	if (inputRecord->bytes != inCount * elemBytes ||
		gridRecord->bytes != gridCount * elemBytes ||
		resultRecord->bytes != outCount * elemBytes) {
		nn_metal_set_error("metal: encode tensor grid sample 2d: buffer length mismatch");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorGridSample2DOnce, nn_metal_initialize_tensor_grid_sample_2d);
	id<MTLComputePipelineState> pipeline = nnMetalTensorGridSample2DPipelines[isFloat16 != 0u ? NNMetalTensorGridSample2DF16 : NNMetalTensorGridSample2DF32];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorGridSample2DError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor grid sample 2d");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:gridRecord->value offset:0 atIndex:1];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
		[encoder setBytes:&params length:sizeof(params) atIndex:3];
		NSUInteger cBlocks = ((NSUInteger)params.channels + 3u) / 4u;
		NSUInteger maxTG = [pipeline maxTotalThreadsPerThreadgroup];
		NSUInteger tgX = MIN((NSUInteger)64, (NSUInteger)outHW);
		if (tgX == 0) tgX = 1;
		NSUInteger tgY = MIN((NSUInteger)4, cBlocks);
		if (tgY == 0) tgY = 1;
		while (tgX * tgY > maxTG && tgY > 1) {
			tgY >>= 1;
		}
		while (tgX * tgY > maxTG && tgX > 1) {
			tgX >>= 1;
		}
		[encoder dispatchThreads:MTLSizeMake((NSUInteger)outHW, cBlocks, (NSUInteger)params.batch)
			threadsPerThreadgroup:MTLSizeMake(tgX, tgY, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, gridRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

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
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *valuesRecord = nn_metal_buffer_record(valuesOut);
	NNMetalBufferRecord *indicesRecord = nn_metal_buffer_record(indicesOut);

	if (scopeRecord == NULL || inputRecord == NULL || valuesRecord == NULL || indicesRecord == NULL ||
		scopeRecord->committed || inputRecord == valuesRecord || inputRecord == indicesRecord ||
		valuesRecord == indicesRecord || outer == 0u || axisSize == 0u || inner == 0u ||
		k == 0u || k > axisSize || axisSize > (uint32_t)INT32_MAX) {
		nn_metal_set_error("metal: encode tensor topk: invalid handles, state, alias or dimensions");
		return NNMetalStatusError;
	}
	uint64_t numSlices = (uint64_t)outer * (uint64_t)inner;
	uint64_t totalIn = numSlices * (uint64_t)axisSize;
	uint64_t totalOut = numSlices * (uint64_t)k;
	if (numSlices > UINT32_MAX || totalIn > UINT32_MAX || totalOut > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor topk: element count exceeds uint32");
		return NNMetalStatusError;
	}
	uint64_t elemBytes = (isFloat16 != 0u) ? sizeof(uint16_t) : sizeof(float);
	if (inputRecord->bytes != totalIn * elemBytes ||
		valuesRecord->bytes != totalOut * elemBytes ||
		indicesRecord->bytes != totalOut * sizeof(int32_t)) {
		nn_metal_set_error("metal: encode tensor topk: buffer length mismatch");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorTopKOnce, nn_metal_initialize_tensor_topk);
	typedef struct {
		uint32_t outer;
		uint32_t axisSize;
		uint32_t inner;
		uint32_t k;
		uint32_t largest;
		uint32_t chunkSize;
		uint32_t numGroups;
		uint32_t padSize;
		uint32_t stepSize;
		uint32_t stepStride;
	} NNMetalTopKParams;

	// Path 1: Small axisSize <= 2048 with large k > 1024 -> single full bitonic sort (16 KB TG mem).
	if (axisSize <= 2048u && k > 1024u) {
		id<MTLComputePipelineState> pipeline = nnMetalTensorTopKPipelines[isFloat16 != 0u ? NNMetalTensorTopKFullF16 : NNMetalTensorTopKFullF32];
		if (pipeline == nil) {
			nn_metal_set_error(nnMetalTensorTopKError);
			return NNMetalStatusError;
		}
		uint32_t padSize = nn_next_pow2_u32(axisSize);
		@autoreleasepool {
			id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor topk");
			if (encoder == nil) {
				return NNMetalStatusError;
			}
			NNMetalTopKParams params = { outer, axisSize, inner, k, largest != 0u ? 1u : 0u, padSize, 1u, padSize, 0u, 0u };
			NSUInteger tgSize = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
			NSUInteger tgBytes = (NSUInteger)padSize * sizeof(float);
			[encoder setComputePipelineState:pipeline];
			[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
			[encoder setBuffer:valuesRecord->value offset:0 atIndex:1];
			[encoder setBuffer:indicesRecord->value offset:0 atIndex:2];
			[encoder setBytes:&params length:sizeof(params) atIndex:3];
			[encoder setThreadgroupMemoryLength:tgBytes atIndex:0];
			[encoder setThreadgroupMemoryLength:tgBytes atIndex:1];
			[encoder dispatchThreadgroups:MTLSizeMake((NSUInteger)numSlices, 1, 1)
				threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
			nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
			nn_metal_scope_retain_buffer(scopeRecord, valuesRecord);
			nn_metal_scope_retain_buffer(scopeRecord, indicesRecord);
		}
		return NNMetalStatusSuccess;
	}

	// Path 2: Two-stage parallel streaming bitonic TopK for large N, small slice count, k <= 512.
	if (numSlices <= 8ull && axisSize >= 2048u && k <= 512u) {
		id<MTLComputePipelineState> stage1 = nnMetalTensorTopKPipelines[isFloat16 != 0u ? NNMetalTensorTopKStage1F16 : NNMetalTensorTopKStage1F32];
		id<MTLComputePipelineState> stage2 = nnMetalTensorTopKPipelines[isFloat16 != 0u ? NNMetalTensorTopKStage2F16 : NNMetalTensorTopKStage2F32];
		if (stage1 == nil || stage2 == nil) {
			nn_metal_set_error(nnMetalTensorTopKError);
			return NNMetalStatusError;
		}
		uint32_t chunkSize = nn_next_pow2_u32(k);
		if (chunkSize < 32u) {
			chunkSize = 32u;
		}
		uint32_t minPerGroup = chunkSize > 256u ? chunkSize : 256u;
		uint32_t numGroups = (axisSize + minPerGroup - 1u) / minPerGroup;
		if (numGroups < 2u) {
			numGroups = 2u;
		}
		if (numGroups > 16u) {
			numGroups = 16u;
		}
		uint64_t neededScratch = numSlices * (uint64_t)numGroups * (uint64_t)k * 8ull;
		if (neededScratch < 16384ull) {
			neededScratch = 16384ull;
		}
		@autoreleasepool {
			if (nn_metal_scope_ensure_scratch(scopeRecord, neededScratch, "metal: encode tensor topk: allocate scratch buffer failed") != NNMetalStatusSuccess) {
				return NNMetalStatusError;
			}
			id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor topk");
			if (encoder == nil) {
				return NNMetalStatusError;
			}
			NNMetalTopKParams params = { outer, axisSize, inner, k, largest != 0u ? 1u : 0u, chunkSize, numGroups, 0u, 0u, 0u };
			NSUInteger tgBytes = (NSUInteger)(2u * chunkSize) * sizeof(float);
			NSUInteger desiredTG = (NSUInteger)(chunkSize / 2u);
			if (desiredTG < 32u) desiredTG = 32u;
			if (desiredTG > 256u) desiredTG = 256u;

			NSUInteger tg1 = MIN(desiredTG, [stage1 maxTotalThreadsPerThreadgroup]);
			[encoder setComputePipelineState:stage1];
			[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
			[encoder setBuffer:scopeRecord->scratchBuffer offset:0 atIndex:1];
			[encoder setBytes:&params length:sizeof(params) atIndex:2];
			[encoder setThreadgroupMemoryLength:tgBytes atIndex:0];
			[encoder setThreadgroupMemoryLength:tgBytes atIndex:1];
			[encoder dispatchThreadgroups:MTLSizeMake(numGroups, (NSUInteger)numSlices, 1)
				threadsPerThreadgroup:MTLSizeMake(tg1, 1, 1)];

			NSUInteger tg2 = MIN(desiredTG, [stage2 maxTotalThreadsPerThreadgroup]);
			[encoder setComputePipelineState:stage2];
			[encoder setBuffer:scopeRecord->scratchBuffer offset:0 atIndex:0];
			[encoder setBuffer:valuesRecord->value offset:0 atIndex:1];
			[encoder setBuffer:indicesRecord->value offset:0 atIndex:2];
			[encoder setBytes:&params length:sizeof(params) atIndex:3];
			[encoder setThreadgroupMemoryLength:tgBytes atIndex:0];
			[encoder setThreadgroupMemoryLength:tgBytes atIndex:1];
			[encoder dispatchThreadgroups:MTLSizeMake((NSUInteger)numSlices, 1, 1)
				threadsPerThreadgroup:MTLSizeMake(tg2, 1, 1)];

			nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
			nn_metal_scope_retain_buffer(scopeRecord, valuesRecord);
			nn_metal_scope_retain_buffer(scopeRecord, indicesRecord);
		}
		return NNMetalStatusSuccess;
	}

	// Path 3: Single-stage streaming bitonic TopK for k <= 1024 (any N, <= 16 KB TG mem).
	if (k <= 1024u) {
		id<MTLComputePipelineState> pipeline = nnMetalTensorTopKPipelines[isFloat16 != 0u ? NNMetalTensorTopKStreamF16 : NNMetalTensorTopKStreamF32];
		if (pipeline == nil) {
			nn_metal_set_error(nnMetalTensorTopKError);
			return NNMetalStatusError;
		}
		uint32_t chunkSize = nn_next_pow2_u32(k);
		if (chunkSize < 32u) {
			chunkSize = 32u;
		}
		@autoreleasepool {
			id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor topk");
			if (encoder == nil) {
				return NNMetalStatusError;
			}
			NNMetalTopKParams params = { outer, axisSize, inner, k, largest != 0u ? 1u : 0u, chunkSize, 1u, 0u, 0u, 0u };
			NSUInteger tgBytes = (NSUInteger)(2u * chunkSize) * sizeof(float);
			NSUInteger tgSize = (NSUInteger)(chunkSize / 2u);
			if (tgSize < 32u) tgSize = 32u;
			if (tgSize > 256u) tgSize = 256u;
			tgSize = MIN(tgSize, [pipeline maxTotalThreadsPerThreadgroup]);
			[encoder setComputePipelineState:pipeline];
			[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
			[encoder setBuffer:valuesRecord->value offset:0 atIndex:1];
			[encoder setBuffer:indicesRecord->value offset:0 atIndex:2];
			[encoder setBytes:&params length:sizeof(params) atIndex:3];
			[encoder setThreadgroupMemoryLength:tgBytes atIndex:0];
			[encoder setThreadgroupMemoryLength:tgBytes atIndex:1];
			[encoder dispatchThreadgroups:MTLSizeMake((NSUInteger)numSlices, 1, 1)
				threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
			nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
			nn_metal_scope_retain_buffer(scopeRecord, valuesRecord);
			nn_metal_scope_retain_buffer(scopeRecord, indicesRecord);
		}
		return NNMetalStatusSuccess;
	}

	// Path 4: General fallback for axisSize > 2048 and k > 1024 (global bitonic sort in scratch).
	if (axisSize > (1u << 30)) {
		nn_metal_set_error("metal: encode tensor topk: axisSize exceeds bitonic sort limit");
		return NNMetalStatusError;
	}
	uint32_t padSize = nn_next_pow2_u32(axisSize);
	if (padSize < 4096u) {
		padSize = 4096u;
	}
	uint64_t neededScratch = numSlices * (uint64_t)padSize * 8ull;
	id<MTLComputePipelineState> initPipe = nnMetalTensorTopKPipelines[isFloat16 != 0u ? NNMetalTensorTopKGlobalInitF16 : NNMetalTensorTopKGlobalInitF32];
	id<MTLComputePipelineState> stepPipe = nnMetalTensorTopKPipelines[NNMetalTensorTopKGlobalStep];
	id<MTLComputePipelineState> mergePipe = nnMetalTensorTopKPipelines[NNMetalTensorTopKGlobalLocalMerge];
	id<MTLComputePipelineState> extractPipe = nnMetalTensorTopKPipelines[isFloat16 != 0u ? NNMetalTensorTopKGlobalExtractF16 : NNMetalTensorTopKGlobalExtractF32];
	if (initPipe == nil || stepPipe == nil || mergePipe == nil || extractPipe == nil) {
		nn_metal_set_error(nnMetalTensorTopKError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		if (nn_metal_scope_ensure_scratch(scopeRecord, neededScratch, "metal: encode tensor topk: allocate global sort scratch failed") != NNMetalStatusSuccess) {
			return NNMetalStatusError;
		}
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor topk");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		NNMetalTopKParams params = { outer, axisSize, inner, k, largest != 0u ? 1u : 0u, 2048u, 1u, padSize, 0u, 0u };
		uint32_t numBlocks = padSize / 2048u;

		NSUInteger tgInit = MIN((NSUInteger)256, [initPipe maxTotalThreadsPerThreadgroup]);
		[encoder setComputePipelineState:initPipe];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:scopeRecord->scratchBuffer offset:0 atIndex:1];
		[encoder setBytes:&params length:sizeof(params) atIndex:2];
		[encoder dispatchThreadgroups:MTLSizeMake(numBlocks, (NSUInteger)numSlices, 1)
			threadsPerThreadgroup:MTLSizeMake(tgInit, 1, 1)];

		NSUInteger tgStep = MIN((NSUInteger)256, [stepPipe maxTotalThreadsPerThreadgroup]);
		NSUInteger tgMerge = MIN((NSUInteger)256, [mergePipe maxTotalThreadsPerThreadgroup]);
		for (uint32_t size = 4096u; size <= padSize && size != 0u; size <<= 1) {
			params.stepSize = size;
			for (uint32_t stride = size >> 1; stride >= 2048u; stride >>= 1) {
				params.stepStride = stride;
				[encoder setComputePipelineState:stepPipe];
				[encoder setBuffer:scopeRecord->scratchBuffer offset:0 atIndex:0];
				[encoder setBytes:&params length:sizeof(params) atIndex:1];
				[encoder dispatchThreads:MTLSizeMake(padSize >> 1, (NSUInteger)numSlices, 1)
					threadsPerThreadgroup:MTLSizeMake(tgStep, 1, 1)];
			}
			[encoder setComputePipelineState:mergePipe];
			[encoder setBuffer:scopeRecord->scratchBuffer offset:0 atIndex:0];
			[encoder setBytes:&params length:sizeof(params) atIndex:1];
			[encoder dispatchThreadgroups:MTLSizeMake(numBlocks, (NSUInteger)numSlices, 1)
				threadsPerThreadgroup:MTLSizeMake(tgMerge, 1, 1)];
		}

		NSUInteger tgExtract = MIN((NSUInteger)256, [extractPipe maxTotalThreadsPerThreadgroup]);
		[encoder setComputePipelineState:extractPipe];
		[encoder setBuffer:scopeRecord->scratchBuffer offset:0 atIndex:0];
		[encoder setBuffer:valuesRecord->value offset:0 atIndex:1];
		[encoder setBuffer:indicesRecord->value offset:0 atIndex:2];
		[encoder setBytes:&params length:sizeof(params) atIndex:3];
		[encoder dispatchThreads:MTLSizeMake(k, (NSUInteger)numSlices, 1)
			threadsPerThreadgroup:MTLSizeMake(MIN(tgExtract, (NSUInteger)k), 1, 1)];

		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, valuesRecord);
		nn_metal_scope_retain_buffer(scopeRecord, indicesRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_gather_elements(
	NNMetalScope scope,
	NNMetalBuffer data,
	NNMetalBuffer indices,
	NNMetalBuffer result,
	NNMetalGatherElementsParams params,
	uint32_t matchingNonAxisDims,
	uint32_t elemBytes
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *dataRecord = nn_metal_buffer_record(data);
	NNMetalBufferRecord *indicesRecord = nn_metal_buffer_record(indices);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || dataRecord == NULL || indicesRecord == NULL || resultRecord == NULL ||
		scopeRecord->committed || dataRecord == resultRecord || indicesRecord == resultRecord ||
		params.rank == 0u || params.rank > 6u || params.axis >= params.rank ||
		params.count == 0u || params.dataAxisDim == 0u || (elemBytes != 4u && elemBytes != 2u)) {
		nn_metal_set_error("metal: encode tensor gather elements: invalid handles, rank, axis or element width");
		return NNMetalStatusError;
	}
	if (indicesRecord->bytes != (uint64_t)params.count * sizeof(int32_t) ||
		resultRecord->bytes != (uint64_t)params.count * (uint64_t)elemBytes) {
		nn_metal_set_error("metal: encode tensor gather elements: buffer length mismatch");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorGatherElementsOnce, nn_metal_initialize_tensor_gather_elements);
	NSUInteger pipeIdx;
	if (matchingNonAxisDims != 0u) {
		pipeIdx = (elemBytes == 2u) ? NNMetalTensorGatherElements3DU16 : NNMetalTensorGatherElements3DU32;
	} else {
		pipeIdx = (elemBytes == 2u) ? NNMetalTensorGatherElementsNDU16 : NNMetalTensorGatherElementsNDU32;
	}
	id<MTLComputePipelineState> pipeline = nnMetalTensorGatherElementsPipelines[pipeIdx];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorGatherElementsError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor gather elements");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:dataRecord->value offset:0 atIndex:0];
		[encoder setBuffer:indicesRecord->value offset:0 atIndex:1];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
		[encoder setBytes:&params length:sizeof(params) atIndex:3];
		if (matchingNonAxisDims != 0u) {
			NSUInteger maxTG = [pipeline maxTotalThreadsPerThreadgroup];
			NSUInteger tgX = MIN((NSUInteger)64, (NSUInteger)params.inner);
			if (tgX == 0) tgX = 1;
			NSUInteger tgY = MIN((NSUInteger)4, (NSUInteger)params.outAxisDim);
			if (tgY == 0) tgY = 1;
			while (tgX * tgY > maxTG && tgY > 1) tgY >>= 1;
			while (tgX * tgY > maxTG && tgX > 1) tgX >>= 1;
			[encoder dispatchThreads:MTLSizeMake(params.inner, params.outAxisDim, params.outer)
				threadsPerThreadgroup:MTLSizeMake(tgX, tgY, 1)];
		} else {
			NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
			if (threadWidth > (NSUInteger)params.count) threadWidth = (NSUInteger)params.count;
			if (threadWidth == 0) threadWidth = 1;
			[encoder dispatchThreads:MTLSizeMake(params.count, 1, 1)
				threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		}
		nn_metal_scope_retain_buffer(scopeRecord, dataRecord);
		nn_metal_scope_retain_buffer(scopeRecord, indicesRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_tile(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	NNMetalTileParams params,
	uint32_t elemBytes
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL ||
		scopeRecord->committed || inputRecord == resultRecord ||
		params.rank == 0u || params.rank > 6u || params.count == 0u ||
		(elemBytes != 4u && elemBytes != 2u)) {
		nn_metal_set_error("metal: encode tensor tile: invalid handles, rank, count or element width");
		return NNMetalStatusError;
	}
	if (resultRecord->bytes != (uint64_t)params.count * (uint64_t)elemBytes) {
		nn_metal_set_error("metal: encode tensor tile: destination buffer length mismatch");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorTileOnce, nn_metal_initialize_tensor_tile);
	id<MTLComputePipelineState> pipeline = nnMetalTensorTilePipelines[elemBytes == 2u ? NNMetalTensorTileU16 : NNMetalTensorTileU32];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorTileError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor tile");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		[encoder setBytes:&params length:sizeof(params) atIndex:2];
		NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		if (threadWidth > (NSUInteger)params.count) threadWidth = (NSUInteger)params.count;
		if (threadWidth == 0) threadWidth = 1;
		[encoder dispatchThreads:MTLSizeMake(params.count, 1, 1)
			threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_pad(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	NNMetalPadParams params,
	uint32_t isFloat16
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL ||
		scopeRecord->committed || inputRecord == resultRecord ||
		params.rank == 0u || params.rank > 6u || params.count == 0u || params.mode > 2u) {
		nn_metal_set_error("metal: encode tensor pad: invalid handles, rank, count or mode");
		return NNMetalStatusError;
	}
	uint64_t elemBytes = (isFloat16 != 0u) ? sizeof(uint16_t) : sizeof(float);
	if (resultRecord->bytes != (uint64_t)params.count * elemBytes) {
		nn_metal_set_error("metal: encode tensor pad: destination buffer length mismatch");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorPadOnce, nn_metal_initialize_tensor_pad);
	id<MTLComputePipelineState> pipeline = nnMetalTensorPadPipelines[isFloat16 != 0u ? NNMetalTensorPadF16 : NNMetalTensorPadF32];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorPadError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor pad");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		[encoder setBytes:&params length:sizeof(params) atIndex:2];
		NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		if (threadWidth > (NSUInteger)params.count) {
			threadWidth = (NSUInteger)params.count;
		}
		if (threadWidth == 0) {
			threadWidth = 1;
		}
		[encoder dispatchThreads:MTLSizeMake(params.count, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_slice_axis(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	NNMetalSliceAxisParams params,
	uint32_t elemBytes
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor slice axis: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || inputRecord == resultRecord ||
		params.outer == 0u || params.inAxis == 0u || params.outAxis == 0u || params.inner == 0u ||
		params.step == 0 || (elemBytes != 2u && elemBytes != 4u)) {
		nn_metal_set_error("metal: encode tensor slice axis: invalid state, alias, dimensions or step");
		return NNMetalStatusError;
	}
	int64_t start = (int64_t)params.start;
	int64_t last = start + (int64_t)(params.outAxis - 1u) * (int64_t)params.step;
	if (start < 0 || start >= (int64_t)params.inAxis || last < 0 || last >= (int64_t)params.inAxis) {
		nn_metal_set_error("metal: encode tensor slice axis: slice range out of bounds");
		return NNMetalStatusError;
	}
	uint64_t inTotal = (uint64_t)params.outer * (uint64_t)params.inAxis;
	uint64_t outTotal = (uint64_t)params.outer * (uint64_t)params.outAxis;
	if (inTotal > UINT32_MAX || outTotal > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor slice axis: element count exceeds uint32");
		return NNMetalStatusError;
	}
	inTotal *= (uint64_t)params.inner;
	outTotal *= (uint64_t)params.inner;
	if (inTotal > UINT32_MAX || outTotal > UINT32_MAX ||
		inputRecord->bytes != inTotal * (uint64_t)elemBytes ||
		resultRecord->bytes != outTotal * (uint64_t)elemBytes) {
		nn_metal_set_error("metal: encode tensor slice axis: buffer length mismatch");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorSliceAxisOnce, nn_metal_initialize_tensor_slice_axis);
	NSUInteger pipelineIndex = (elemBytes == 4u) ? NNMetalTensorSliceAxisU32 : NNMetalTensorSliceAxisU16;
	id<MTLComputePipelineState> pipeline = nnMetalTensorSliceAxisPipelines[pipelineIndex];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorSliceAxisError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor slice axis");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		[encoder setBytes:&params length:sizeof(params) atIndex:2];

		MTLSize limits = [nnMetalDevice maxThreadsPerThreadgroup];
		NSUInteger maxTG = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		NSUInteger tgX = MIN((NSUInteger)params.inner, MIN(maxTG, limits.width));
		NSUInteger tgY = MIN((NSUInteger)params.outAxis, MIN(maxTG / tgX, limits.height));
		NSUInteger tgZ = MIN((NSUInteger)params.outer, MIN(maxTG / (tgX * tgY), limits.depth));
		[encoder dispatchThreads:MTLSizeMake(params.inner, params.outAxis, params.outer)
			threadsPerThreadgroup:MTLSizeMake(tgX, tgY, tgZ)];
		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_where(
	NNMetalScope scope,
	NNMetalBuffer condition,
	NNMetalBuffer x,
	NNMetalBuffer y,
	NNMetalBuffer result,
	NNMetalWhereParams params,
	uint32_t isFloat16
) {
	return nn_metal_scope_encode_tensor_where_typed(
		scope, condition, x, y, result, params, isFloat16 ? 1u : 0u, 0u
	);
}

int nn_metal_scope_encode_tensor_where_typed(
	NNMetalScope scope,
	NNMetalBuffer condition,
	NNMetalBuffer x,
	NNMetalBuffer y,
	NNMetalBuffer result,
	NNMetalWhereParams params,
	uint32_t dataDType,
	uint32_t condInt32
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *condRecord = nn_metal_buffer_record(condition);
	NNMetalBufferRecord *xRecord = nn_metal_buffer_record(x);
	NNMetalBufferRecord *yRecord = nn_metal_buffer_record(y);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || condRecord == NULL || xRecord == NULL || yRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor where: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || condRecord == resultRecord || xRecord == resultRecord || yRecord == resultRecord ||
		params.rank == 0u || params.rank > 6u || params.count == 0u || dataDType > 2u ||
		(dataDType == 2u && !condInt32)) {
		nn_metal_set_error("metal: encode tensor where: invalid state, alias, dtype or rank");
		return NNMetalStatusError;
	}
	uint64_t dataElemBytes = (dataDType == 1u) ? sizeof(uint16_t) : sizeof(float);
	uint64_t condElemBytes = condInt32 ? sizeof(int32_t) : dataElemBytes;
	if (resultRecord->bytes != (uint64_t)params.count * dataElemBytes ||
		condRecord->bytes == 0 || (condRecord->bytes % condElemBytes) != 0 ||
		xRecord->bytes == 0 || (xRecord->bytes % dataElemBytes) != 0 ||
		yRecord->bytes == 0 || (yRecord->bytes % dataElemBytes) != 0) {
		nn_metal_set_error("metal: encode tensor where: buffer length mismatch");
		return NNMetalStatusError;
	}
	uint64_t condCount = condRecord->bytes / condElemBytes;
	uint64_t xCount = xRecord->bytes / dataElemBytes;
	uint64_t yCount = yRecord->bytes / dataElemBytes;
	uint64_t product = 1;
	uint64_t maxCond = 0;
	uint64_t maxX = 0;
	uint64_t maxY = 0;
	for (uint32_t d = 0; d < params.rank; d++) {
		if (params.dims[d] == 0u) {
			nn_metal_set_error("metal: encode tensor where: zero dimension");
			return NNMetalStatusError;
		}
		product *= (uint64_t)params.dims[d];
		if (product > UINT32_MAX) {
			nn_metal_set_error("metal: encode tensor where: element count exceeds uint32");
			return NNMetalStatusError;
		}
		maxCond += (uint64_t)(params.dims[d] - 1u) * (uint64_t)params.condStrides[d];
		maxX += (uint64_t)(params.dims[d] - 1u) * (uint64_t)params.xStrides[d];
		maxY += (uint64_t)(params.dims[d] - 1u) * (uint64_t)params.yStrides[d];
	}
	if (product != (uint64_t)params.count || maxCond >= condCount || maxX >= xCount || maxY >= yCount) {
		nn_metal_set_error("metal: encode tensor where: strides exceed input buffer length");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorWhereOnce, nn_metal_initialize_tensor_where);
	int contiguous = (params.rank == 1u &&
		params.condStrides[0] == 1u && params.xStrides[0] == 1u && params.yStrides[0] == 1u);
	NSUInteger pipelineIndex;
	if (dataDType == 2u) {
		pipelineIndex = contiguous ? NNMetalTensorWhereContiguousI32 : NNMetalTensorWhereGeneralI32;
	} else if (condInt32) {
		if (dataDType == 1u) {
			pipelineIndex = contiguous ? NNMetalTensorWhereContiguousCondI32F16 : NNMetalTensorWhereGeneralCondI32F16;
		} else {
			pipelineIndex = contiguous ? NNMetalTensorWhereContiguousCondI32F32 : NNMetalTensorWhereGeneralCondI32F32;
		}
	} else if (dataDType == 1u) {
		pipelineIndex = contiguous ? NNMetalTensorWhereContiguousF16 : NNMetalTensorWhereGeneralF16;
	} else {
		pipelineIndex = contiguous ? NNMetalTensorWhereContiguous : NNMetalTensorWhereGeneral;
	}
	id<MTLComputePipelineState> pipeline = nnMetalTensorWherePipelines[pipelineIndex];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorWhereError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor where");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:condRecord->value offset:0 atIndex:0];
		[encoder setBuffer:xRecord->value offset:0 atIndex:1];
		[encoder setBuffer:yRecord->value offset:0 atIndex:2];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:3];
		[encoder setBytes:&params length:sizeof(params) atIndex:4];
		NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		[encoder dispatchThreads:MTLSizeMake(params.count, 1, 1)
			threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, condRecord);
		nn_metal_scope_retain_buffer(scopeRecord, xRecord);
		nn_metal_scope_retain_buffer(scopeRecord, yRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_softmax(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	uint32_t outer,
	uint32_t axisSize,
	uint32_t inner
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor softmax: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || inputRecord == resultRecord ||
		outer == 0 || axisSize == 0 || inner == 0) {
		nn_metal_set_error("metal: encode tensor softmax: invalid state, alias or dimensions");
		return NNMetalStatusError;
	}
	uint64_t total = (uint64_t)outer * (uint64_t)axisSize;
	if (total > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor softmax: element count exceeds uint32");
		return NNMetalStatusError;
	}
	total *= (uint64_t)inner;
	if (total > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor softmax: element count exceeds uint32");
		return NNMetalStatusError;
	}
	uint64_t bytes = total * sizeof(float);
	if (bytes != inputRecord->bytes || bytes != resultRecord->bytes) {
		nn_metal_set_error("metal: encode tensor softmax: buffer length mismatch");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorSoftmaxOnce, nn_metal_initialize_tensor_softmax);
	NSUInteger pipelineIndex = (inner == 1) ? NNMetalTensorSoftmaxLastAxis : NNMetalTensorSoftmaxStrided;
	id<MTLComputePipelineState> pipeline = nnMetalTensorSoftmaxPipelines[pipelineIndex];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorSoftmaxError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor softmax");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		if (inner == 1) {
			uint32_t params[1] = { axisSize };
			[encoder setBytes:params length:sizeof(params) atIndex:2];
			NSUInteger tgSize = 256;
			if (axisSize <= 32) {
				tgSize = 32;
			} else if (axisSize <= 64) {
				tgSize = 64;
			} else if (axisSize <= 128) {
				tgSize = 128;
			}
			tgSize = MIN(tgSize, [pipeline maxTotalThreadsPerThreadgroup]);
			[encoder dispatchThreadgroups:MTLSizeMake(outer, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
		} else {
			uint32_t params[3] = { outer, axisSize, inner };
			[encoder setBytes:params length:sizeof(params) atIndex:2];
			NSUInteger totalSlices = (NSUInteger)outer * (NSUInteger)inner;
			NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
			[encoder dispatchThreads:MTLSizeMake(totalSlices, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		}
		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_softmax_f16(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	uint32_t outer,
	uint32_t axisSize,
	uint32_t inner
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor softmax f16: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || inputRecord == resultRecord ||
		outer == 0 || axisSize == 0 || inner == 0) {
		nn_metal_set_error("metal: encode tensor softmax f16: invalid state, alias or dimensions");
		return NNMetalStatusError;
	}
	uint64_t total = (uint64_t)outer * (uint64_t)axisSize;
	if (total > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor softmax f16: element count exceeds uint32");
		return NNMetalStatusError;
	}
	total *= (uint64_t)inner;
	if (total > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor softmax f16: element count exceeds uint32");
		return NNMetalStatusError;
	}
	uint64_t bytes = total * sizeof(uint16_t);
	if (bytes != inputRecord->bytes || bytes != resultRecord->bytes) {
		nn_metal_set_error("metal: encode tensor softmax f16: buffer length mismatch");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorSoftmaxOnce, nn_metal_initialize_tensor_softmax);
	NSUInteger pipelineIndex = (inner == 1) ? NNMetalTensorSoftmaxLastAxisF16 : NNMetalTensorSoftmaxStridedF16;
	id<MTLComputePipelineState> pipeline = nnMetalTensorSoftmaxPipelines[pipelineIndex];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorSoftmaxError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor softmax f16");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		if (inner == 1) {
			uint32_t params[1] = { axisSize };
			[encoder setBytes:params length:sizeof(params) atIndex:2];
			NSUInteger tgSize = 256;
			if (axisSize <= 32) {
				tgSize = 32;
			} else if (axisSize <= 64) {
				tgSize = 64;
			} else if (axisSize <= 128) {
				tgSize = 128;
			}
			tgSize = MIN(tgSize, [pipeline maxTotalThreadsPerThreadgroup]);
			[encoder dispatchThreadgroups:MTLSizeMake(outer, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
		} else {
			uint32_t params[3] = { outer, axisSize, inner };
			[encoder setBytes:params length:sizeof(params) atIndex:2];
			NSUInteger totalSlices = (NSUInteger)outer * (NSUInteger)inner;
			NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
			[encoder dispatchThreads:MTLSizeMake(totalSlices, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		}
		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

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
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *weightRecord = nn_metal_buffer_record(weight);
	NNMetalBufferRecord *biasRecord = nn_metal_buffer_record(bias);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || inputRecord == NULL || weightRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor LayerNorm: invalid handles");
		return NNMetalStatusError;
	}
	if (bias != NULL && biasRecord == NULL) {
		nn_metal_set_error("metal: encode tensor LayerNorm: invalid bias handle");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || rows == 0 || width == 0 ||
		!(epsilon > 0.0f && epsilon <= FLT_MAX) ||
		weightDType > 2 || (biasRecord != NULL && biasDType > 2) ||
		inputRecord == resultRecord || weightRecord == resultRecord ||
		(biasRecord != NULL && biasRecord == resultRecord)) {
		nn_metal_set_error("metal: encode tensor LayerNorm: invalid state, alias, dimensions, epsilon or dtype");
		return NNMetalStatusError;
	}
	uint64_t total = (uint64_t)rows * (uint64_t)width;
	if (total > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor LayerNorm: element count exceeds uint32");
		return NNMetalStatusError;
	}
	uint64_t bytes = total * sizeof(float);
	if (bytes != inputRecord->bytes || bytes != resultRecord->bytes) {
		nn_metal_set_error("metal: encode tensor LayerNorm: input or destination buffer length mismatch");
		return NNMetalStatusError;
	}
	uint64_t weightElemBytes = (weightDType == 0) ? sizeof(float) : sizeof(uint16_t);
	if ((uint64_t)width * weightElemBytes != weightRecord->bytes) {
		nn_metal_set_error("metal: encode tensor LayerNorm: weight buffer length mismatch");
		return NNMetalStatusError;
	}
	if (biasRecord != NULL) {
		uint64_t biasElemBytes = (biasDType == 0) ? sizeof(float) : sizeof(uint16_t);
		if ((uint64_t)width * biasElemBytes != biasRecord->bytes) {
			nn_metal_set_error("metal: encode tensor LayerNorm: bias buffer length mismatch");
			return NNMetalStatusError;
		}
	}

	pthread_once(&nnMetalTensorLayerNormOnce, nn_metal_initialize_tensor_layernorm);
	id<MTLComputePipelineState> pipeline = nnMetalTensorLayerNormPipeline;
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorLayerNormError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor LayerNorm");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		uint32_t epsilonBits = 0;
		memcpy(&epsilonBits, &epsilon, sizeof(epsilonBits));
		uint32_t hasBias = (biasRecord != NULL) ? 1u : 0u;
		uint32_t params[5] = { width, epsilonBits, weightDType, biasDType, hasBias };
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:weightRecord->value offset:0 atIndex:1];
		[encoder setBuffer:(biasRecord != NULL ? biasRecord->value : weightRecord->value) offset:0 atIndex:2];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:3];
		[encoder setBytes:params length:sizeof(params) atIndex:4];
		NSUInteger tgSize = 256;
		if (width <= 32) {
			tgSize = 32;
		} else if (width <= 64) {
			tgSize = 64;
		} else if (width <= 128) {
			tgSize = 128;
		}
		tgSize = MIN(tgSize, [pipeline maxTotalThreadsPerThreadgroup]);
		[encoder dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, weightRecord);
		if (biasRecord != NULL) {
			nn_metal_scope_retain_buffer(scopeRecord, biasRecord);
		}
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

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
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *weightRecord = nn_metal_buffer_record(weight);
	NNMetalBufferRecord *biasRecord = nn_metal_buffer_record(bias);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || inputRecord == NULL || weightRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor LayerNorm f16: invalid handles");
		return NNMetalStatusError;
	}
	if (bias != NULL && biasRecord == NULL) {
		nn_metal_set_error("metal: encode tensor LayerNorm f16: invalid bias handle");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || rows == 0 || width == 0 ||
		!(epsilon > 0.0f && epsilon <= FLT_MAX) ||
		weightDType > 2 || (biasRecord != NULL && biasDType > 2) ||
		inputRecord == resultRecord || weightRecord == resultRecord ||
		(biasRecord != NULL && biasRecord == resultRecord)) {
		nn_metal_set_error("metal: encode tensor LayerNorm f16: invalid state, alias, dimensions, epsilon or dtype");
		return NNMetalStatusError;
	}
	uint64_t total = (uint64_t)rows * (uint64_t)width;
	if (total > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor LayerNorm f16: element count exceeds uint32");
		return NNMetalStatusError;
	}
	uint64_t bytes = total * sizeof(uint16_t);
	if (bytes != inputRecord->bytes || bytes != resultRecord->bytes) {
		nn_metal_set_error("metal: encode tensor LayerNorm f16: input or destination buffer length mismatch");
		return NNMetalStatusError;
	}
	uint64_t weightElemBytes = (weightDType == 0) ? sizeof(float) : sizeof(uint16_t);
	if ((uint64_t)width * weightElemBytes != weightRecord->bytes) {
		nn_metal_set_error("metal: encode tensor LayerNorm f16: weight buffer length mismatch");
		return NNMetalStatusError;
	}
	if (biasRecord != NULL) {
		uint64_t biasElemBytes = (biasDType == 0) ? sizeof(float) : sizeof(uint16_t);
		if ((uint64_t)width * biasElemBytes != biasRecord->bytes) {
			nn_metal_set_error("metal: encode tensor LayerNorm f16: bias buffer length mismatch");
			return NNMetalStatusError;
		}
	}

	pthread_once(&nnMetalTensorLayerNormOnce, nn_metal_initialize_tensor_layernorm);
	id<MTLComputePipelineState> pipeline = nnMetalTensorLayerNormF16Pipeline;
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorLayerNormError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor LayerNorm f16");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		uint32_t epsilonBits = 0;
		memcpy(&epsilonBits, &epsilon, sizeof(epsilonBits));
		uint32_t hasBias = (biasRecord != NULL) ? 1u : 0u;
		uint32_t params[5] = { width, epsilonBits, weightDType, biasDType, hasBias };
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:weightRecord->value offset:0 atIndex:1];
		[encoder setBuffer:(biasRecord != NULL ? biasRecord->value : weightRecord->value) offset:0 atIndex:2];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:3];
		[encoder setBytes:params length:sizeof(params) atIndex:4];
		NSUInteger tgSize = 256;
		if (width <= 32) {
			tgSize = 32;
		} else if (width <= 64) {
			tgSize = 64;
		} else if (width <= 128) {
			tgSize = 128;
		}
		tgSize = MIN(tgSize, [pipeline maxTotalThreadsPerThreadgroup]);
		[encoder dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, weightRecord);
		if (biasRecord != NULL) {
			nn_metal_scope_retain_buffer(scopeRecord, biasRecord);
		}
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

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
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *weightRecord = nn_metal_buffer_record(weight);
	NNMetalBufferRecord *biasRecord = nn_metal_buffer_record(bias);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || inputRecord == NULL || weightRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor LayerNorm channel-first: invalid handles");
		return NNMetalStatusError;
	}
	if (bias != NULL && biasRecord == NULL) {
		nn_metal_set_error("metal: encode tensor LayerNorm channel-first: invalid bias handle");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || batch == 0 || channels == 0 || spatial == 0 ||
		!(epsilon > 0.0f && epsilon <= FLT_MAX) ||
		weightDType > 2 || (biasRecord != NULL && biasDType > 2) ||
		inputRecord == resultRecord || weightRecord == resultRecord ||
		(biasRecord != NULL && biasRecord == resultRecord)) {
		nn_metal_set_error("metal: encode tensor LayerNorm channel-first: invalid state, alias, dimensions, epsilon or dtype");
		return NNMetalStatusError;
	}
	uint64_t total = (uint64_t)batch * (uint64_t)channels;
	if (total > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor LayerNorm channel-first: element count exceeds uint32");
		return NNMetalStatusError;
	}
	total *= (uint64_t)spatial;
	if (total > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor LayerNorm channel-first: element count exceeds uint32");
		return NNMetalStatusError;
	}
	uint64_t ioElemBytes = (isFloat16 != 0u) ? sizeof(uint16_t) : sizeof(float);
	if (total * ioElemBytes != inputRecord->bytes || total * ioElemBytes != resultRecord->bytes) {
		nn_metal_set_error("metal: encode tensor LayerNorm channel-first: input or destination buffer length mismatch");
		return NNMetalStatusError;
	}
	uint64_t weightElemBytes = (weightDType == 0) ? sizeof(float) : sizeof(uint16_t);
	if ((uint64_t)channels * weightElemBytes != weightRecord->bytes) {
		nn_metal_set_error("metal: encode tensor LayerNorm channel-first: weight buffer length mismatch");
		return NNMetalStatusError;
	}
	if (biasRecord != NULL) {
		uint64_t biasElemBytes = (biasDType == 0) ? sizeof(float) : sizeof(uint16_t);
		if ((uint64_t)channels * biasElemBytes != biasRecord->bytes) {
			nn_metal_set_error("metal: encode tensor LayerNorm channel-first: bias buffer length mismatch");
			return NNMetalStatusError;
		}
	}

	pthread_once(&nnMetalTensorLayerNormOnce, nn_metal_initialize_tensor_layernorm);
	id<MTLComputePipelineState> pipeline = (isFloat16 != 0u)
		? nnMetalTensorLayerNormChFirstF16Pipeline
		: nnMetalTensorLayerNormChFirstPipeline;
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorLayerNormError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor LayerNorm channel-first");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		uint32_t epsilonBits = 0;
		memcpy(&epsilonBits, &epsilon, sizeof(epsilonBits));
		uint32_t hasBias = (biasRecord != NULL) ? 1u : 0u;
		uint32_t params[7] = { batch, channels, spatial, epsilonBits, weightDType, biasDType, hasBias };
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:weightRecord->value offset:0 atIndex:1];
		[encoder setBuffer:(biasRecord != NULL ? biasRecord->value : weightRecord->value) offset:0 atIndex:2];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:3];
		[encoder setBytes:params length:sizeof(params) atIndex:4];
		NSUInteger totalPos = (NSUInteger)batch * (NSUInteger)spatial;
		NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		[encoder dispatchThreads:MTLSizeMake(totalPos, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, weightRecord);
		if (biasRecord != NULL) {
			nn_metal_scope_retain_buffer(scopeRecord, biasRecord);
		}
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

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
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *resOutRecord = nn_metal_buffer_record(residualOut);
	NNMetalBufferRecord *normOutRecord = nn_metal_buffer_record(normOut);
	NNMetalBufferRecord *resRecord = nn_metal_buffer_record(residual);
	NNMetalBufferRecord *xRecord = nn_metal_buffer_record(x);
	NNMetalBufferRecord *weightRecord = nn_metal_buffer_record(weight);

	if (scopeRecord == NULL || resOutRecord == NULL || normOutRecord == NULL ||
		resRecord == NULL || xRecord == NULL || weightRecord == NULL) {
		nn_metal_set_error("metal: encode tensor AddRMSNorm: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || rows == 0u || width == 0u ||
		!(epsilon > 0.0f && epsilon <= FLT_MAX) ||
		weightDType > 2u || isFloat16 > 1u ||
		resOutRecord == normOutRecord ||
		normOutRecord == resRecord || normOutRecord == xRecord || normOutRecord == weightRecord ||
		resOutRecord == xRecord || resOutRecord == weightRecord) {
		nn_metal_set_error("metal: encode tensor AddRMSNorm: invalid state, alias, dimensions, epsilon or dtype");
		return NNMetalStatusError;
	}
	uint64_t total = (uint64_t)rows * (uint64_t)width;
	if (total > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor AddRMSNorm: element count exceeds uint32");
		return NNMetalStatusError;
	}
	uint64_t elemBytes = isFloat16 ? sizeof(uint16_t) : sizeof(float);
	uint64_t bytes = total * elemBytes;
	if (bytes != resRecord->bytes || bytes != xRecord->bytes ||
		bytes != resOutRecord->bytes || bytes != normOutRecord->bytes) {
		nn_metal_set_error("metal: encode tensor AddRMSNorm: buffer length mismatch");
		return NNMetalStatusError;
	}
	uint64_t weightElemBytes = (weightDType == 0u) ? sizeof(float) : sizeof(uint16_t);
	if ((uint64_t)width * weightElemBytes != weightRecord->bytes) {
		nn_metal_set_error("metal: encode tensor AddRMSNorm: weight buffer length mismatch");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorAddRMSNormOnce, nn_metal_initialize_tensor_add_rmsnorm);
	id<MTLComputePipelineState> pipeline = nnMetalTensorAddRMSNormPipelines[isFloat16 ? NNMetalTensorAddRMSNormF16 : NNMetalTensorAddRMSNormF32];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorAddRMSNormError[0] != '\0' ? nnMetalTensorAddRMSNormError : "metal: AddRMSNorm pipeline is unavailable");
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor AddRMSNorm");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		uint32_t epsilonBits = 0;
		memcpy(&epsilonBits, &epsilon, sizeof(epsilonBits));
		uint32_t params[3] = { width, epsilonBits, weightDType };
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:resRecord->value offset:0 atIndex:0];
		[encoder setBuffer:xRecord->value offset:0 atIndex:1];
		[encoder setBuffer:weightRecord->value offset:0 atIndex:2];
		[encoder setBuffer:resOutRecord->value offset:0 atIndex:3];
		[encoder setBuffer:normOutRecord->value offset:0 atIndex:4];
		[encoder setBytes:params length:sizeof(params) atIndex:5];
		NSUInteger tgSize = 256;
		if (width <= 32u) {
			tgSize = 32;
		} else if (width <= 64u) {
			tgSize = 64;
		} else if (width <= 128u) {
			tgSize = 128;
		}
		tgSize = MIN(tgSize, [pipeline maxTotalThreadsPerThreadgroup]);
		[encoder dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, resRecord);
		nn_metal_scope_retain_buffer(scopeRecord, xRecord);
		nn_metal_scope_retain_buffer(scopeRecord, weightRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resOutRecord);
		nn_metal_scope_retain_buffer(scopeRecord, normOutRecord);
	}
	return NNMetalStatusSuccess;
}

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
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *resOutRecord = (residualOut != NULL) ? nn_metal_buffer_record(residualOut) : NULL;
	NNMetalBufferRecord *normOutRecord = nn_metal_buffer_record(normOut);
	NNMetalBufferRecord *resRecord = nn_metal_buffer_record(residual);
	NNMetalBufferRecord *xRecord = nn_metal_buffer_record(x);
	NNMetalBufferRecord *weightRecord = nn_metal_buffer_record(weight);
	NNMetalBufferRecord *biasRecord = (bias != NULL) ? nn_metal_buffer_record(bias) : NULL;

	if (scopeRecord == NULL || normOutRecord == NULL ||
		resRecord == NULL || xRecord == NULL || weightRecord == NULL) {
		nn_metal_set_error("metal: encode tensor AddLayerNorm: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || rows == 0u || width == 0u ||
		!(epsilon > 0.0f && epsilon <= FLT_MAX) ||
		weightDType > 2u || (biasRecord != NULL && biasDType > 2u) || isFloat16 > 1u ||
		normOutRecord == resRecord || normOutRecord == xRecord || normOutRecord == weightRecord ||
		(biasRecord != NULL && normOutRecord == biasRecord) ||
		(resOutRecord != NULL && (resOutRecord == normOutRecord || resOutRecord == xRecord || resOutRecord == weightRecord || (biasRecord != NULL && resOutRecord == biasRecord)))) {
		nn_metal_set_error("metal: encode tensor AddLayerNorm: invalid state, alias, dimensions, epsilon or dtype");
		return NNMetalStatusError;
	}
	uint64_t total = (uint64_t)rows * (uint64_t)width;
	if (total > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor AddLayerNorm: element count exceeds uint32");
		return NNMetalStatusError;
	}
	uint64_t elemBytes = isFloat16 ? sizeof(uint16_t) : sizeof(float);
	uint64_t bytes = total * elemBytes;
	if (bytes != resRecord->bytes || bytes != xRecord->bytes || bytes != normOutRecord->bytes ||
		(resOutRecord != NULL && bytes != resOutRecord->bytes)) {
		nn_metal_set_error("metal: encode tensor AddLayerNorm: buffer length mismatch");
		return NNMetalStatusError;
	}
	uint64_t weightElemBytes = (weightDType == 0u) ? sizeof(float) : sizeof(uint16_t);
	if ((uint64_t)width * weightElemBytes != weightRecord->bytes) {
		nn_metal_set_error("metal: encode tensor AddLayerNorm: weight buffer length mismatch");
		return NNMetalStatusError;
	}
	if (biasRecord != NULL) {
		uint64_t biasElemBytes = (biasDType == 0u) ? sizeof(float) : sizeof(uint16_t);
		if ((uint64_t)width * biasElemBytes != biasRecord->bytes) {
			nn_metal_set_error("metal: encode tensor AddLayerNorm: bias buffer length mismatch");
			return NNMetalStatusError;
		}
	}

	pthread_once(&nnMetalTensorAddLayerNormOnce, nn_metal_initialize_tensor_add_layernorm);
	id<MTLComputePipelineState> pipeline = nnMetalTensorAddLayerNormPipelines[isFloat16 ? NNMetalTensorAddLayerNormF16 : NNMetalTensorAddLayerNormF32];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorAddLayerNormError[0] != '\0' ? nnMetalTensorAddLayerNormError : "metal: AddLayerNorm pipeline is unavailable");
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor AddLayerNorm");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		uint32_t epsilonBits = 0;
		memcpy(&epsilonBits, &epsilon, sizeof(epsilonBits));
		uint32_t hasBias = (biasRecord != NULL) ? 1u : 0u;
		uint32_t writeResOut = (resOutRecord != NULL) ? 1u : 0u;
		uint32_t params[6] = { width, epsilonBits, weightDType, biasDType, hasBias, writeResOut };
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:resRecord->value offset:0 atIndex:0];
		[encoder setBuffer:xRecord->value offset:0 atIndex:1];
		[encoder setBuffer:weightRecord->value offset:0 atIndex:2];
		[encoder setBuffer:(biasRecord != NULL ? biasRecord->value : weightRecord->value) offset:0 atIndex:3];
		[encoder setBuffer:(resOutRecord != NULL ? resOutRecord->value : normOutRecord->value) offset:0 atIndex:4];
		[encoder setBuffer:normOutRecord->value offset:0 atIndex:5];
		[encoder setBytes:params length:sizeof(params) atIndex:6];
		NSUInteger tgSize = 256;
		if (width <= 32u) {
			tgSize = 32;
		} else if (width <= 64u) {
			tgSize = 64;
		} else if (width <= 128u) {
			tgSize = 128;
		}
		tgSize = MIN(tgSize, [pipeline maxTotalThreadsPerThreadgroup]);
		[encoder dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, resRecord);
		nn_metal_scope_retain_buffer(scopeRecord, xRecord);
		nn_metal_scope_retain_buffer(scopeRecord, weightRecord);
		if (biasRecord != NULL) {
			nn_metal_scope_retain_buffer(scopeRecord, biasRecord);
		}
		if (resOutRecord != NULL) {
			nn_metal_scope_retain_buffer(scopeRecord, resOutRecord);
		}
		nn_metal_scope_retain_buffer(scopeRecord, normOutRecord);
	}
	return NNMetalStatusSuccess;
}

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
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *leftRecord = nn_metal_buffer_record(left);
	NNMetalBufferRecord *rightRecord = nn_metal_buffer_record(right);
	NNMetalBufferRecord *biasRecord = (bias != NULL) ? nn_metal_buffer_record(bias) : NULL;
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || leftRecord == NULL || rightRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode MatMulBiasAct: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || rows == 0u || cols == 0u || inner == 0u || actType > 4u ||
		resultRecord == leftRecord || resultRecord == rightRecord || (biasRecord != NULL && resultRecord == biasRecord)) {
		nn_metal_set_error("metal: encode MatMulBiasAct: invalid state, alias, dimensions or activation");
		return NNMetalStatusError;
	}

	NNMetalMatMulEpPipeline kind = NNMetalMatMulEpCount;
	if (actDType == 0u && rightDType == 0u && dstDType == 0u) {
		kind = rightTransposed ? NNMetalMatMulEpF32NT : NNMetalMatMulEpF32NN;
	} else if (actDType == 0u && rightDType == 1u && dstDType == 0u) {
		kind = rightTransposed ? NNMetalMatMulEpF32F16NT : NNMetalMatMulEpF32F16NN;
	} else if (actDType == 0u && rightDType == 2u && dstDType == 0u) {
		kind = rightTransposed ? NNMetalMatMulEpF32BF16NT : NNMetalMatMulEpF32BF16NN;
	} else if (actDType == 1u && rightDType == 1u && dstDType == 1u) {
		kind = rightTransposed ? NNMetalMatMulEpF16NT : NNMetalMatMulEpF16NN;
	} else if (actDType == 1u && rightDType == 1u && dstDType == 0u) {
		kind = rightTransposed ? NNMetalMatMulEpF16F32NT : NNMetalMatMulEpF16F32NN;
	} else {
		nn_metal_set_error("metal: encode MatMulBiasAct: unsupported dtype combination");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalMatMulEpOnce, nn_metal_initialize_matmul_epilogue);
	id<MTLComputePipelineState> pipeline = nnMetalMatMulEpPipelines[kind];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalMatMulEpError[0] != '\0' ? nnMetalMatMulEpError : "metal: MatMulBiasAct pipeline is unavailable");
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode MatMulBiasAct");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		uint32_t hasBias = (biasRecord != NULL) ? 1u : 0u;
		uint32_t params[5] = { rows, cols, inner, hasBias, actType };
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
		[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
		[encoder setBuffer:(biasRecord != NULL ? biasRecord->value : resultRecord->value) offset:0 atIndex:2];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:3];
		[encoder setBytes:params length:sizeof(params) atIndex:4];
		NSUInteger groupsX = ((NSUInteger)cols + 63u) / 64u;
		NSUInteger groupsY = ((NSUInteger)rows + 31u) / 32u;
		[encoder dispatchThreadgroups:MTLSizeMake(groupsX, groupsY, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, leftRecord);
		nn_metal_scope_retain_buffer(scopeRecord, rightRecord);
		if (biasRecord != NULL) {
			nn_metal_scope_retain_buffer(scopeRecord, biasRecord);
		}
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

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
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *resRecord = nn_metal_buffer_record(residual);
	NNMetalBufferRecord *xRecord = nn_metal_buffer_record(x);
	NNMetalBufferRecord *scaleRecord = nn_metal_buffer_record(scale);
	NNMetalBufferRecord *dstRecord = nn_metal_buffer_record(result);
	if (scopeRecord == NULL || resRecord == NULL || xRecord == NULL || scaleRecord == NULL || dstRecord == NULL) {
		nn_metal_set_error("metal: encode ChannelScaleResidualAdd: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || rows == 0u || width == 0u || scaleDType > 2u || isFloat16 > 1u) {
		nn_metal_set_error("metal: encode ChannelScaleResidualAdd: invalid state, dimensions or dtype");
		return NNMetalStatusError;
	}
	uint64_t total = (uint64_t)rows * (uint64_t)width;
	if (total > UINT32_MAX) {
		nn_metal_set_error("metal: encode ChannelScaleResidualAdd: element count exceeds uint32");
		return NNMetalStatusError;
	}
	pthread_once(&nnMetalV046Once, nn_metal_initialize_v046_fusions);
	id<MTLComputePipelineState> pipeline = nnMetalV046Pipelines[isFloat16 ? NNMetalV046CSResAddF16 : NNMetalV046CSResAddF32];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalV046Error[0] != '\0' ? nnMetalV046Error : "metal: ChannelScaleResidualAdd pipeline is unavailable");
		return NNMetalStatusError;
	}
	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode ChannelScaleResidualAdd");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		uint32_t params[3] = { (uint32_t)total, width, scaleDType };
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:resRecord->value offset:0 atIndex:0];
		[encoder setBuffer:xRecord->value offset:0 atIndex:1];
		[encoder setBuffer:scaleRecord->value offset:0 atIndex:2];
		[encoder setBuffer:dstRecord->value offset:0 atIndex:3];
		[encoder setBytes:params length:sizeof(params) atIndex:4];
		NSUInteger tgSize = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		NSUInteger groups = ((NSUInteger)total + tgSize - 1) / tgSize;
		[encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, resRecord);
		nn_metal_scope_retain_buffer(scopeRecord, xRecord);
		nn_metal_scope_retain_buffer(scopeRecord, scaleRecord);
		nn_metal_scope_retain_buffer(scopeRecord, dstRecord);
	}
	return NNMetalStatusSuccess;
}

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
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *resOutRecord = (residualOut != NULL) ? nn_metal_buffer_record(residualOut) : NULL;
	NNMetalBufferRecord *normOutRecord = nn_metal_buffer_record(normOut);
	NNMetalBufferRecord *resRecord = nn_metal_buffer_record(residual);
	NNMetalBufferRecord *xRecord = nn_metal_buffer_record(x);
	NNMetalBufferRecord *scaleRecord = nn_metal_buffer_record(scale);
	NNMetalBufferRecord *weightRecord = nn_metal_buffer_record(weight);
	NNMetalBufferRecord *biasRecord = (bias != NULL) ? nn_metal_buffer_record(bias) : NULL;
	if (scopeRecord == NULL || normOutRecord == NULL || resRecord == NULL || xRecord == NULL || scaleRecord == NULL || weightRecord == NULL) {
		nn_metal_set_error("metal: encode ChannelScaleAddLayerNorm: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || rows == 0u || width == 0u || !(epsilon > 0.0f) ||
		scaleDType > 2u || weightDType > 2u || biasDType > 2u || isFloat16 > 1u ||
		normOutRecord == resRecord || normOutRecord == xRecord || normOutRecord == resOutRecord) {
		nn_metal_set_error("metal: encode ChannelScaleAddLayerNorm: invalid state, alias, dimensions or dtype");
		return NNMetalStatusError;
	}
	pthread_once(&nnMetalV046Once, nn_metal_initialize_v046_fusions);
	id<MTLComputePipelineState> pipeline = nnMetalV046Pipelines[isFloat16 ? NNMetalV046CSAddLNF16 : NNMetalV046CSAddLNF32];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalV046Error[0] != '\0' ? nnMetalV046Error : "metal: ChannelScaleAddLayerNorm pipeline is unavailable");
		return NNMetalStatusError;
	}
	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode ChannelScaleAddLayerNorm");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		uint32_t epsBits = 0;
		memcpy(&epsBits, &epsilon, sizeof(epsBits));
		uint32_t hasBias = (biasRecord != NULL) ? 1u : 0u;
		uint32_t writeResOut = (resOutRecord != NULL) ? 1u : 0u;
		uint32_t params[7] = { width, epsBits, scaleDType, weightDType, biasDType, hasBias, writeResOut };
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:resRecord->value offset:0 atIndex:0];
		[encoder setBuffer:xRecord->value offset:0 atIndex:1];
		[encoder setBuffer:scaleRecord->value offset:0 atIndex:2];
		[encoder setBuffer:weightRecord->value offset:0 atIndex:3];
		[encoder setBuffer:(biasRecord != NULL ? biasRecord->value : weightRecord->value) offset:0 atIndex:4];
		[encoder setBuffer:(resOutRecord != NULL ? resOutRecord->value : normOutRecord->value) offset:0 atIndex:5];
		[encoder setBuffer:normOutRecord->value offset:0 atIndex:6];
		[encoder setBytes:params length:sizeof(params) atIndex:7];
		NSUInteger tgSize = 256;
		if (width <= 128u) {
			tgSize = 32;
		} else if (width <= 256u) {
			tgSize = 64;
		} else if (width <= 512u) {
			tgSize = 128;
		}
		tgSize = MIN(tgSize, [pipeline maxTotalThreadsPerThreadgroup]);
		[encoder dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, resRecord);
		nn_metal_scope_retain_buffer(scopeRecord, xRecord);
		nn_metal_scope_retain_buffer(scopeRecord, scaleRecord);
		nn_metal_scope_retain_buffer(scopeRecord, weightRecord);
		if (biasRecord != NULL) {
			nn_metal_scope_retain_buffer(scopeRecord, biasRecord);
		}
		if (resOutRecord != NULL) {
			nn_metal_scope_retain_buffer(scopeRecord, resOutRecord);
		}
		nn_metal_scope_retain_buffer(scopeRecord, normOutRecord);
	}
	return NNMetalStatusSuccess;
}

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
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *qkvRecord = nn_metal_buffer_record(qkv);
	NNMetalBufferRecord *biasRecord = (bias != NULL) ? nn_metal_buffer_record(bias) : NULL;
	NNMetalBufferRecord *qRecord = nn_metal_buffer_record(qOut);
	NNMetalBufferRecord *kRecord = nn_metal_buffer_record(kOut);
	NNMetalBufferRecord *vRecord = nn_metal_buffer_record(vOut);
	if (scopeRecord == NULL || qkvRecord == NULL || qRecord == NULL || kRecord == NULL || vRecord == NULL) {
		nn_metal_set_error("metal: encode SplitQKVTranspose4D: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || batch == 0u || seqLen == 0u || heads == 0u || headDim == 0u || isFloat16 > 1u || biasDType > 1u) {
		nn_metal_set_error("metal: encode SplitQKVTranspose4D: invalid state, dimensions or dtype");
		return NNMetalStatusError;
	}
	uint64_t total = (uint64_t)batch * (uint64_t)heads * (uint64_t)seqLen * (uint64_t)headDim;
	if (total > UINT32_MAX) {
		nn_metal_set_error("metal: encode SplitQKVTranspose4D: element count exceeds uint32");
		return NNMetalStatusError;
	}
	pthread_once(&nnMetalV046Once, nn_metal_initialize_v046_fusions);
	id<MTLComputePipelineState> pipeline = nnMetalV046Pipelines[isFloat16 ? NNMetalV046SplitQKVF16 : NNMetalV046SplitQKVF32];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalV046Error[0] != '\0' ? nnMetalV046Error : "metal: SplitQKVTranspose4D pipeline is unavailable");
		return NNMetalStatusError;
	}
	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode SplitQKVTranspose4D");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		uint32_t hasBias = (biasRecord != NULL) ? 1u : 0u;
		uint32_t params[6] = { batch, seqLen, heads, headDim, hasBias, biasDType };
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:qkvRecord->value offset:0 atIndex:0];
		[encoder setBuffer:(biasRecord != NULL ? biasRecord->value : qkvRecord->value) offset:0 atIndex:1];
		[encoder setBuffer:qRecord->value offset:0 atIndex:2];
		[encoder setBuffer:kRecord->value offset:0 atIndex:3];
		[encoder setBuffer:vRecord->value offset:0 atIndex:4];
		[encoder setBytes:params length:sizeof(params) atIndex:5];
		NSUInteger tgSize = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		NSUInteger groups = ((NSUInteger)total + tgSize - 1) / tgSize;
		[encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, qkvRecord);
		if (biasRecord != NULL) {
			nn_metal_scope_retain_buffer(scopeRecord, biasRecord);
		}
		nn_metal_scope_retain_buffer(scopeRecord, qRecord);
		nn_metal_scope_retain_buffer(scopeRecord, kRecord);
		nn_metal_scope_retain_buffer(scopeRecord, vRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_grid_sample_2d_weighted_reduce(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer grid,
	NNMetalBuffer weights,
	NNMetalBuffer result,
	NNMetalGridSample2DWeightedReduceParams params,
	uint32_t isFloat16
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *gridRecord = nn_metal_buffer_record(grid);
	NNMetalBufferRecord *wRecord = nn_metal_buffer_record(weights);
	NNMetalBufferRecord *dstRecord = nn_metal_buffer_record(result);
	if (scopeRecord == NULL || inRecord == NULL || gridRecord == NULL || wRecord == NULL || dstRecord == NULL) {
		nn_metal_set_error("metal: encode GridSample2DWeightedReduce: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || params.batch == 0u || params.channels == 0u || params.inH == 0u || params.inW == 0u ||
		params.queries == 0u || params.points == 0u || params.mode > 1u || params.paddingMode > 2u || isFloat16 > 1u) {
		nn_metal_set_error("metal: encode GridSample2DWeightedReduce: invalid state or parameters");
		return NNMetalStatusError;
	}
	pthread_once(&nnMetalV046Once, nn_metal_initialize_v046_fusions);
	id<MTLComputePipelineState> pipeline = nnMetalV046Pipelines[isFloat16 ? NNMetalV046GS2DWReduceF16 : NNMetalV046GS2DWReduceF32];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalV046Error[0] != '\0' ? nnMetalV046Error : "metal: GridSample2DWeightedReduce pipeline is unavailable");
		return NNMetalStatusError;
	}
	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode GridSample2DWeightedReduce");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inRecord->value offset:0 atIndex:0];
		[encoder setBuffer:gridRecord->value offset:0 atIndex:1];
		[encoder setBuffer:wRecord->value offset:0 atIndex:2];
		[encoder setBuffer:dstRecord->value offset:0 atIndex:3];
		[encoder setBytes:&params length:sizeof(params) atIndex:4];
		NSUInteger cBlocks = ((NSUInteger)params.channels + 3) / 4;
		NSUInteger gx = ((NSUInteger)params.queries + 63) / 64;
		NSUInteger gy = (cBlocks + 3) / 4;
		[encoder dispatchThreadgroups:MTLSizeMake(gx, gy, params.batch) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, inRecord);
		nn_metal_scope_retain_buffer(scopeRecord, gridRecord);
		nn_metal_scope_retain_buffer(scopeRecord, wRecord);
		nn_metal_scope_retain_buffer(scopeRecord, dstRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_inverse_sigmoid_add_sigmoid(
	NNMetalScope scope,
	NNMetalBuffer refIn,
	NNMetalBuffer deltaIn,
	NNMetalBuffer result,
	uint32_t count,
	float eps,
	uint32_t isFloat16
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *refRecord = nn_metal_buffer_record(refIn);
	NNMetalBufferRecord *deltaRecord = nn_metal_buffer_record(deltaIn);
	NNMetalBufferRecord *dstRecord = nn_metal_buffer_record(result);
	if (scopeRecord == NULL || refRecord == NULL || deltaRecord == NULL || dstRecord == NULL) {
		nn_metal_set_error("metal: encode InverseSigmoidAddSigmoid: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || count == 0u || !(eps > 0.0f && eps < 0.5f) || isFloat16 > 1u) {
		nn_metal_set_error("metal: encode InverseSigmoidAddSigmoid: invalid state or parameters");
		return NNMetalStatusError;
	}
	pthread_once(&nnMetalV046Once, nn_metal_initialize_v046_fusions);
	id<MTLComputePipelineState> pipeline = nnMetalV046Pipelines[isFloat16 ? NNMetalV046InvSigAddSigF16 : NNMetalV046InvSigAddSigF32];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalV046Error[0] != '\0' ? nnMetalV046Error : "metal: InverseSigmoidAddSigmoid pipeline is unavailable");
		return NNMetalStatusError;
	}
	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode InverseSigmoidAddSigmoid");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		uint32_t epsBits = 0;
		memcpy(&epsBits, &eps, sizeof(epsBits));
		uint32_t params[2] = { count, epsBits };
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:refRecord->value offset:0 atIndex:0];
		[encoder setBuffer:deltaRecord->value offset:0 atIndex:1];
		[encoder setBuffer:dstRecord->value offset:0 atIndex:2];
		[encoder setBytes:params length:sizeof(params) atIndex:3];
		NSUInteger tgSize = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		NSUInteger groups = ((NSUInteger)count + tgSize - 1) / tgSize;
		[encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, refRecord);
		nn_metal_scope_retain_buffer(scopeRecord, deltaRecord);
		nn_metal_scope_retain_buffer(scopeRecord, dstRecord);
	}
	return NNMetalStatusSuccess;
}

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
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *leftRecord = nn_metal_buffer_record(left);
	NNMetalBufferRecord *rightRecord = nn_metal_buffer_record(right);
	NNMetalBufferRecord *biasRecord = (bias != NULL) ? nn_metal_buffer_record(bias) : NULL;
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	if (scopeRecord == NULL || leftRecord == NULL || rightRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode BatchedMatMulBiasAct: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || params.m == 0u || params.n == 0u || params.k == 0u || params.totalBatches == 0u || params.actType > 4u) {
		nn_metal_set_error("metal: encode BatchedMatMulBiasAct: invalid state or dimensions");
		return NNMetalStatusError;
	}
	NNMetalV046Pipeline kind = NNMetalV046Count;
	if (actDType == 0u && rightDType == 0u && dstDType == 0u) {
		kind = NNMetalV046BMMEpF32F32;
	} else if (actDType == 0u && rightDType == 1u && dstDType == 0u) {
		kind = NNMetalV046BMMEpF32F16;
	} else if (actDType == 0u && rightDType == 2u && dstDType == 0u) {
		kind = NNMetalV046BMMEpF32BF16;
	} else if (actDType == 1u && rightDType == 1u && dstDType == 1u) {
		kind = NNMetalV046BMMEpF16F16;
	} else if (actDType == 1u && rightDType == 1u && dstDType == 0u) {
		kind = NNMetalV046BMMEpF16F32;
	} else {
		nn_metal_set_error("metal: encode BatchedMatMulBiasAct: unsupported dtype combination");
		return NNMetalStatusError;
	}
	pthread_once(&nnMetalV046Once, nn_metal_initialize_v046_fusions);
	id<MTLComputePipelineState> pipeline = nnMetalV046Pipelines[kind];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalV046Error[0] != '\0' ? nnMetalV046Error : "metal: BatchedMatMulBiasAct pipeline is unavailable");
		return NNMetalStatusError;
	}
	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode BatchedMatMulBiasAct");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		params.hasBias = (biasRecord != NULL) ? 1u : 0u;
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
		[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
		[encoder setBuffer:(biasRecord != NULL ? biasRecord->value : resultRecord->value) offset:0 atIndex:2];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:3];
		[encoder setBytes:&params length:sizeof(params) atIndex:4];
		NSUInteger gx = ((NSUInteger)params.n + 15) / 16;
		NSUInteger gy = ((NSUInteger)params.m + 15) / 16;
		[encoder dispatchThreadgroups:MTLSizeMake(gx, gy, params.totalBatches) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, leftRecord);
		nn_metal_scope_retain_buffer(scopeRecord, rightRecord);
		if (biasRecord != NULL) {
			nn_metal_scope_retain_buffer(scopeRecord, biasRecord);
		}
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_argmax(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	uint32_t rows,
	uint32_t cols,
	uint32_t isFloat16
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor ArgMax: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || inputRecord == resultRecord ||
		rows == 0u || cols == 0u || cols > (uint32_t)INT32_MAX || isFloat16 > 1u) {
		nn_metal_set_error("metal: encode tensor ArgMax: invalid state, alias, dimensions or dtype");
		return NNMetalStatusError;
	}
	uint64_t total = (uint64_t)rows * (uint64_t)cols;
	if (total > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor ArgMax: element count exceeds uint32");
		return NNMetalStatusError;
	}
	uint64_t elemBytes = isFloat16 ? sizeof(uint16_t) : sizeof(float);
	if (inputRecord->bytes != total * elemBytes || resultRecord->bytes != (uint64_t)rows * sizeof(int32_t)) {
		nn_metal_set_error("metal: encode tensor ArgMax: buffer length mismatch");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorArgMaxOnce, nn_metal_initialize_tensor_argmax);
	typedef struct {
		uint32_t rows;
		uint32_t cols;
		uint32_t numGroups;
	} NNArgMaxParams;

	int useTwoStage = (cols >= 8192u && rows <= 8u);
	if (!useTwoStage) {
		id<MTLComputePipelineState> pipeline = nnMetalTensorArgMaxPipelines[isFloat16 ? NNMetalTensorArgMaxF16 : NNMetalTensorArgMaxF32];
		if (pipeline == nil) {
			nn_metal_set_error(nnMetalTensorArgMaxError[0] != '\0' ? nnMetalTensorArgMaxError : "metal: ArgMax pipeline is unavailable");
			return NNMetalStatusError;
		}
		@autoreleasepool {
			id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor ArgMax");
			if (encoder == nil) {
				return NNMetalStatusError;
			}
			NNArgMaxParams params = { rows, cols, 1u };
			[encoder setComputePipelineState:pipeline];
			[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
			[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
			[encoder setBytes:&params length:sizeof(params) atIndex:2];
			NSUInteger tgSize = 256;
			if (cols <= 32u) {
				tgSize = 32;
			} else if (cols <= 64u) {
				tgSize = 64;
			} else if (cols <= 128u) {
				tgSize = 128;
			}
			tgSize = MIN(tgSize, [pipeline maxTotalThreadsPerThreadgroup]);
			[encoder dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
			nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
			nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
		}
		return NNMetalStatusSuccess;
	}

	id<MTLComputePipelineState> stage1 = nnMetalTensorArgMaxPipelines[isFloat16 ? NNMetalTensorArgMaxStage1F16 : NNMetalTensorArgMaxStage1F32];
	id<MTLComputePipelineState> stage2 = nnMetalTensorArgMaxPipelines[NNMetalTensorArgMaxStage2];
	if (stage1 == nil || stage2 == nil) {
		nn_metal_set_error(nnMetalTensorArgMaxError[0] != '\0' ? nnMetalTensorArgMaxError : "metal: ArgMax pipeline is unavailable");
		return NNMetalStatusError;
	}

	uint32_t workItems = ((cols & 3u) == 0u) ? (cols >> 2) : cols;
	uint32_t numGroups = (workItems + 511u) / 512u;
	if (numGroups < 2u) {
		numGroups = 2u;
	}
	if (numGroups > 64u) {
		numGroups = 64u;
	}
	uint64_t neededScratch = (uint64_t)rows * (uint64_t)numGroups * 8ull;
	const uint64_t defaultScratch = 1025ull * sizeof(float) * 2ull;
	if (neededScratch < defaultScratch) {
		neededScratch = defaultScratch;
	}

	@autoreleasepool {
		if (scopeRecord->scratchBuffer == nil || scopeRecord->scratchBytes < neededScratch) {
			id<MTLBuffer> scratch = [nnMetalDevice newBufferWithLength:(NSUInteger)neededScratch options:MTLResourceStorageModePrivate];
			if (scratch == nil) {
				nn_metal_set_error("metal: encode tensor ArgMax: allocate scratch buffer failed");
				return NNMetalStatusError;
			}
			if (scopeRecord->retainedScratch == nil) {
				scopeRecord->retainedScratch = [[NSMutableArray alloc] init];
			}
			[scopeRecord->retainedScratch addObject:scratch];
			scopeRecord->scratchBuffer = scratch;
			scopeRecord->scratchBytes = neededScratch;
			[scratch release];
		}

		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor ArgMax");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		NNArgMaxParams params = { rows, cols, numGroups };

		NSUInteger tg1 = MIN((NSUInteger)256, [stage1 maxTotalThreadsPerThreadgroup]);
		[encoder setComputePipelineState:stage1];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:scopeRecord->scratchBuffer offset:0 atIndex:1];
		[encoder setBytes:&params length:sizeof(params) atIndex:2];
		[encoder dispatchThreadgroups:MTLSizeMake(numGroups, rows, 1) threadsPerThreadgroup:MTLSizeMake(tg1, 1, 1)];

		NSUInteger tg2 = ((NSUInteger)numGroups + 31u) & ~(NSUInteger)31u;
		if (tg2 < 32u) {
			tg2 = 32u;
		}
		if (tg2 > 256u) {
			tg2 = 256u;
		}
		tg2 = MIN(tg2, [stage2 maxTotalThreadsPerThreadgroup]);
		[encoder setComputePipelineState:stage2];
		[encoder setBuffer:scopeRecord->scratchBuffer offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		[encoder setBytes:&params length:sizeof(params) atIndex:2];
		[encoder dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg2, 1, 1)];

		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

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
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *scaleRecord = nn_metal_buffer_record(scale);
	NNMetalBufferRecord *biasRecord = nn_metal_buffer_record(bias);
	NNMetalBufferRecord *meanRecord = nn_metal_buffer_record(mean);
	NNMetalBufferRecord *varianceRecord = nn_metal_buffer_record(variance);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || inputRecord == NULL || scaleRecord == NULL ||
		biasRecord == NULL || meanRecord == NULL || varianceRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor BatchNorm: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || batch == 0 || channels == 0 || spatial == 0 ||
		!(epsilon >= 0.0f && epsilon <= FLT_MAX) ||
		inputRecord == resultRecord || scaleRecord == resultRecord || biasRecord == resultRecord ||
		meanRecord == resultRecord || varianceRecord == resultRecord) {
		nn_metal_set_error("metal: encode tensor BatchNorm: invalid state, alias, dimensions or epsilon");
		return NNMetalStatusError;
	}
	uint64_t total = (uint64_t)batch * (uint64_t)channels;
	if (total > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor BatchNorm: element count exceeds uint32");
		return NNMetalStatusError;
	}
	total *= (uint64_t)spatial;
	if (total > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor BatchNorm: element count exceeds uint32");
		return NNMetalStatusError;
	}
	uint64_t dataBytes = total * sizeof(float);
	uint64_t paramBytes = (uint64_t)channels * sizeof(float);
	if (dataBytes != inputRecord->bytes || dataBytes != resultRecord->bytes ||
		paramBytes != scaleRecord->bytes || paramBytes != biasRecord->bytes ||
		paramBytes != meanRecord->bytes || paramBytes != varianceRecord->bytes) {
		nn_metal_set_error("metal: encode tensor BatchNorm: buffer length mismatch");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorBatchNormOnce, nn_metal_initialize_tensor_batchnorm);
	int useVec4 = (spatial % 4u == 0u);
	id<MTLComputePipelineState> pipeline = nnMetalTensorBatchNormPipelines[useVec4 ? NNMetalTensorBatchNormVec4 : NNMetalTensorBatchNorm];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorBatchNormError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor BatchNorm");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		uint32_t epsilonBits = 0;
		memcpy(&epsilonBits, &epsilon, sizeof(epsilonBits));
		uint32_t gridX = useVec4 ? (spatial / 4u) : spatial;
		uint32_t params[3] = { channels, gridX, epsilonBits };
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:scaleRecord->value offset:0 atIndex:1];
		[encoder setBuffer:biasRecord->value offset:0 atIndex:2];
		[encoder setBuffer:meanRecord->value offset:0 atIndex:3];
		[encoder setBuffer:varianceRecord->value offset:0 atIndex:4];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:5];
		[encoder setBytes:params length:sizeof(params) atIndex:6];

		MTLSize limits = [nnMetalDevice maxThreadsPerThreadgroup];
		NSUInteger maxTG = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		NSUInteger tgX = MIN((NSUInteger)gridX, MIN(maxTG, limits.width));
		NSUInteger tgY = MIN((NSUInteger)channels, MIN(maxTG / tgX, limits.height));
		NSUInteger tgZ = MIN((NSUInteger)batch, MIN(maxTG / (tgX * tgY), limits.depth));
		[encoder dispatchThreads:MTLSizeMake(gridX, channels, batch)
			threadsPerThreadgroup:MTLSizeMake(tgX, tgY, tgZ)];
		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, scaleRecord);
		nn_metal_scope_retain_buffer(scopeRecord, biasRecord);
		nn_metal_scope_retain_buffer(scopeRecord, meanRecord);
		nn_metal_scope_retain_buffer(scopeRecord, varianceRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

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
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *scaleRecord = nn_metal_buffer_record(scale);
	NNMetalBufferRecord *biasRecord = nn_metal_buffer_record(bias);
	NNMetalBufferRecord *meanRecord = nn_metal_buffer_record(mean);
	NNMetalBufferRecord *varianceRecord = nn_metal_buffer_record(variance);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || inputRecord == NULL || scaleRecord == NULL ||
		biasRecord == NULL || meanRecord == NULL || varianceRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor BatchNorm f16: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || batch == 0 || channels == 0 || spatial == 0 ||
		!(epsilon >= 0.0f && epsilon <= FLT_MAX) ||
		inputRecord == resultRecord || scaleRecord == resultRecord || biasRecord == resultRecord ||
		meanRecord == resultRecord || varianceRecord == resultRecord) {
		nn_metal_set_error("metal: encode tensor BatchNorm f16: invalid state, alias, dimensions or epsilon");
		return NNMetalStatusError;
	}
	uint64_t total = (uint64_t)batch * (uint64_t)channels;
	if (total > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor BatchNorm f16: element count exceeds uint32");
		return NNMetalStatusError;
	}
	total *= (uint64_t)spatial;
	if (total > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor BatchNorm f16: element count exceeds uint32");
		return NNMetalStatusError;
	}
	uint64_t dataBytes = total * sizeof(uint16_t);
	uint64_t paramBytes = (uint64_t)channels * sizeof(float);
	if (dataBytes != inputRecord->bytes || dataBytes != resultRecord->bytes ||
		paramBytes != scaleRecord->bytes || paramBytes != biasRecord->bytes ||
		paramBytes != meanRecord->bytes || paramBytes != varianceRecord->bytes) {
		nn_metal_set_error("metal: encode tensor BatchNorm f16: buffer length mismatch");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorBatchNormOnce, nn_metal_initialize_tensor_batchnorm);
	int useVec4 = (spatial % 4u == 0u);
	id<MTLComputePipelineState> pipeline = nnMetalTensorBatchNormPipelines[useVec4 ? NNMetalTensorBatchNormF16Vec4 : NNMetalTensorBatchNormF16];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorBatchNormError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor BatchNorm f16");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		uint32_t epsilonBits = 0;
		memcpy(&epsilonBits, &epsilon, sizeof(epsilonBits));
		uint32_t gridX = useVec4 ? (spatial / 4u) : spatial;
		uint32_t params[3] = { channels, gridX, epsilonBits };
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:scaleRecord->value offset:0 atIndex:1];
		[encoder setBuffer:biasRecord->value offset:0 atIndex:2];
		[encoder setBuffer:meanRecord->value offset:0 atIndex:3];
		[encoder setBuffer:varianceRecord->value offset:0 atIndex:4];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:5];
		[encoder setBytes:params length:sizeof(params) atIndex:6];

		MTLSize limits = [nnMetalDevice maxThreadsPerThreadgroup];
		NSUInteger maxTG = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		NSUInteger tgX = MIN((NSUInteger)gridX, MIN(maxTG, limits.width));
		NSUInteger tgY = MIN((NSUInteger)channels, MIN(maxTG / tgX, limits.height));
		NSUInteger tgZ = MIN((NSUInteger)batch, MIN(maxTG / (tgX * tgY), limits.depth));
		[encoder dispatchThreads:MTLSizeMake(gridX, channels, batch)
			threadsPerThreadgroup:MTLSizeMake(tgX, tgY, tgZ)];
		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, scaleRecord);
		nn_metal_scope_retain_buffer(scopeRecord, biasRecord);
		nn_metal_scope_retain_buffer(scopeRecord, meanRecord);
		nn_metal_scope_retain_buffer(scopeRecord, varianceRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_pool2d(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	NNMetalPool2DParams params,
	uint32_t average
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor Pool2D: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || inputRecord == resultRecord ||
		params.channelsTotal == 0 || params.inH == 0 || params.inW == 0 ||
		params.outH == 0 || params.outW == 0 ||
		params.kernelH == 0 || params.kernelW == 0 ||
		params.strideH == 0 || params.strideW == 0 ||
		params.dilationH == 0 || params.dilationW == 0 ||
		average > 1u) {
		nn_metal_set_error("metal: encode tensor Pool2D: invalid state, alias, dimensions or mode");
		return NNMetalStatusError;
	}
	uint64_t inSpatial = (uint64_t)params.inH * (uint64_t)params.inW;
	uint64_t outSpatial = (uint64_t)params.outH * (uint64_t)params.outW;
	if (inSpatial > UINT32_MAX || outSpatial > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor Pool2D: spatial extent exceeds uint32");
		return NNMetalStatusError;
	}
	uint64_t inTotal = (uint64_t)params.channelsTotal * inSpatial;
	uint64_t outTotal = (uint64_t)params.channelsTotal * outSpatial;
	if (inTotal > UINT32_MAX || outTotal > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor Pool2D: element count exceeds uint32");
		return NNMetalStatusError;
	}
	if (inTotal * sizeof(float) != inputRecord->bytes || outTotal * sizeof(float) != resultRecord->bytes) {
		nn_metal_set_error("metal: encode tensor Pool2D: buffer length mismatch");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorPool2DOnce, nn_metal_initialize_tensor_pool2d);
	id<MTLComputePipelineState> pipeline = nnMetalTensorPool2DPipelines[average ? NNMetalTensorAvgPool2D : NNMetalTensorMaxPool2D];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorPool2DError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor Pool2D");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		[encoder setBytes:&params length:sizeof(params) atIndex:2];

		MTLSize limits = [nnMetalDevice maxThreadsPerThreadgroup];
		NSUInteger maxTG = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		NSUInteger targetX = (params.outH > 1u) ? (NSUInteger)16 : maxTG;
		NSUInteger tgX = MIN((NSUInteger)params.outW, MIN(targetX, MIN(maxTG, limits.width)));
		NSUInteger tgY = MIN((NSUInteger)params.outH, MIN(maxTG / tgX, limits.height));
		NSUInteger tgZ = MIN((NSUInteger)params.channelsTotal, MIN(maxTG / (tgX * tgY), limits.depth));
		[encoder dispatchThreads:MTLSizeMake(params.outW, params.outH, params.channelsTotal)
			threadsPerThreadgroup:MTLSizeMake(tgX, tgY, tgZ)];
		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_pool2d_f16(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	NNMetalPool2DParams params,
	uint32_t average
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor Pool2D f16: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || inputRecord == resultRecord ||
		params.channelsTotal == 0 || params.inH == 0 || params.inW == 0 ||
		params.outH == 0 || params.outW == 0 ||
		params.kernelH == 0 || params.kernelW == 0 ||
		params.strideH == 0 || params.strideW == 0 ||
		params.dilationH == 0 || params.dilationW == 0 ||
		average > 1u) {
		nn_metal_set_error("metal: encode tensor Pool2D f16: invalid state, alias, dimensions or mode");
		return NNMetalStatusError;
	}
	uint64_t inSpatial = (uint64_t)params.inH * (uint64_t)params.inW;
	uint64_t outSpatial = (uint64_t)params.outH * (uint64_t)params.outW;
	if (inSpatial > UINT32_MAX || outSpatial > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor Pool2D f16: spatial extent exceeds uint32");
		return NNMetalStatusError;
	}
	uint64_t inTotal = (uint64_t)params.channelsTotal * inSpatial;
	uint64_t outTotal = (uint64_t)params.channelsTotal * outSpatial;
	if (inTotal > UINT32_MAX || outTotal > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor Pool2D f16: element count exceeds uint32");
		return NNMetalStatusError;
	}
	if (inTotal * sizeof(uint16_t) != inputRecord->bytes || outTotal * sizeof(uint16_t) != resultRecord->bytes) {
		nn_metal_set_error("metal: encode tensor Pool2D f16: buffer length mismatch");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorPool2DOnce, nn_metal_initialize_tensor_pool2d);
	id<MTLComputePipelineState> pipeline = nnMetalTensorPool2DPipelines[average ? NNMetalTensorAvgPool2DF16 : NNMetalTensorMaxPool2DF16];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorPool2DError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor Pool2D f16");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		[encoder setBytes:&params length:sizeof(params) atIndex:2];

		MTLSize limits = [nnMetalDevice maxThreadsPerThreadgroup];
		uint32_t gridX = average ? params.outW : ((params.outW + 3u) / 4u);
		NSUInteger maxTG = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		NSUInteger targetX = (params.outH > 1u) ? (NSUInteger)32 : maxTG;
		NSUInteger tgX = MIN((NSUInteger)gridX, MIN(targetX, MIN(maxTG, limits.width)));
		NSUInteger tgY = MIN((NSUInteger)params.outH, MIN(maxTG / tgX, limits.height));
		NSUInteger tgZ = MIN((NSUInteger)params.channelsTotal, MIN(maxTG / (tgX * tgY), limits.depth));
		[encoder dispatchThreads:MTLSizeMake(gridX, params.outH, params.channelsTotal)
			threadsPerThreadgroup:MTLSizeMake(tgX, tgY, tgZ)];
		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_conv2d(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer weights,
	NNMetalBuffer bias,
	NNMetalBuffer result,
	NNMetalConv2DParams params,
	uint32_t weightDType
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *weightsRecord = nn_metal_buffer_record(weights);
	NNMetalBufferRecord *biasRecord = (bias != NULL) ? nn_metal_buffer_record(bias) : NULL;
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || inputRecord == NULL || weightsRecord == NULL || resultRecord == NULL ||
		(bias != NULL && biasRecord == NULL)) {
		nn_metal_set_error("metal: encode tensor Conv2D: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || inputRecord == resultRecord || weightsRecord == resultRecord ||
		(biasRecord != NULL && biasRecord == resultRecord) ||
		(params.hasBias != 0u) != (biasRecord != NULL) ||
		params.batch == 0 || params.inChannels == 0 || params.inH == 0 || params.inW == 0 ||
		params.outChannels == 0 || params.outH == 0 || params.outW == 0 ||
		params.kernelH == 0 || params.kernelW == 0 ||
		params.strideH == 0 || params.strideW == 0 ||
		params.dilationH == 0 || params.dilationW == 0 ||
		params.groups == 0 || params.inChannels % params.groups != 0 || params.outChannels % params.groups != 0 ||
		weightDType > 2u || (biasRecord != NULL && params.biasDType > 2u)) {
		nn_metal_set_error("metal: encode tensor Conv2D: invalid state, alias, dimensions, groups or dtype");
		return NNMetalStatusError;
	}
	uint64_t inSpatial = (uint64_t)params.inH * (uint64_t)params.inW;
	uint64_t outSpatial = (uint64_t)params.outH * (uint64_t)params.outW;
	uint64_t kernelSpatial = (uint64_t)params.kernelH * (uint64_t)params.kernelW;
	uint64_t inChannelsPerGroup = (uint64_t)(params.inChannels / params.groups);
	uint64_t outChannelsPerGroup = (uint64_t)(params.outChannels / params.groups);
	if (inSpatial > UINT32_MAX || outSpatial > UINT32_MAX || kernelSpatial > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor Conv2D: spatial extent exceeds uint32");
		return NNMetalStatusError;
	}
	uint64_t inTotal = (uint64_t)params.batch * (uint64_t)params.inChannels * inSpatial;
	uint64_t outTotal = (uint64_t)params.batch * (uint64_t)params.outChannels * outSpatial;
	uint64_t weightTotal = (uint64_t)params.outChannels * inChannelsPerGroup * kernelSpatial;
	if (inTotal > UINT32_MAX || outTotal > UINT32_MAX || weightTotal > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor Conv2D: element count exceeds uint32");
		return NNMetalStatusError;
	}
	uint64_t weightElemBytes = (weightDType == 0u) ? sizeof(float) : sizeof(uint16_t);
	if (inTotal * sizeof(float) != inputRecord->bytes ||
		outTotal * sizeof(float) != resultRecord->bytes ||
		weightTotal * weightElemBytes != weightsRecord->bytes) {
		nn_metal_set_error("metal: encode tensor Conv2D: buffer length mismatch");
		return NNMetalStatusError;
	}
	if (biasRecord != NULL) {
		uint64_t biasElemBytes = (params.biasDType == 0u) ? sizeof(float) : sizeof(uint16_t);
		if ((uint64_t)params.outChannels * biasElemBytes != biasRecord->bytes) {
			nn_metal_set_error("metal: encode tensor Conv2D: bias buffer length mismatch");
			return NNMetalStatusError;
		}
	}

	pthread_once(&nnMetalTensorConv2DOnce, nn_metal_initialize_tensor_conv2d);
	uint64_t gemmM = (uint64_t)params.batch * outSpatial;
	uint64_t gemmN = outChannelsPerGroup;
	uint64_t gemmK = inChannelsPerGroup * kernelSpatial;
	int use1x1FastPath = (
		params.kernelH == 1u && params.kernelW == 1u &&
		params.strideH == 1u && params.strideW == 1u &&
		params.padTop == 0u && params.padLeft == 0u &&
		params.outH == params.inH && params.outW == params.inW &&
		params.groups == 1u &&
		params.outChannels >= 8u && params.inChannels >= 8u && inSpatial >= 8u
	);
	int useImplicitGEMM = (!use1x1FastPath && gemmN >= 8u && gemmM >= 8u && gemmK >= 8u);
	NSUInteger pipelineBase = NNMetalTensorConv2DDirectF32;
	if (use1x1FastPath) {
		pipelineBase = NNMetalTensorConv2D1x1F32;
	} else if (useImplicitGEMM) {
		pipelineBase = NNMetalTensorConv2DImplicitGEMMF32;
	}
	id<MTLComputePipelineState> pipeline = nnMetalTensorConv2DPipelines[pipelineBase + weightDType];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorConv2DError);
		return NNMetalStatusError;
	}

	MTLSize limits = [nnMetalDevice maxThreadsPerThreadgroup];
	if (use1x1FastPath || useImplicitGEMM) {
		if (128u > limits.width || 128u > [pipeline maxTotalThreadsPerThreadgroup]) {
			nn_metal_set_error("metal: encode tensor Conv2D: threadgroup size exceeds Metal limits");
			return NNMetalStatusError;
		}
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor Conv2D");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:weightsRecord->value offset:0 atIndex:1];
		[encoder setBuffer:(biasRecord != NULL ? biasRecord->value : weightsRecord->value) offset:0 atIndex:2];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:3];
		[encoder setBytes:&params length:sizeof(params) atIndex:4];

		if (use1x1FastPath) {
			NSUInteger gridX = ((NSUInteger)inSpatial + 63u) / 64u;
			NSUInteger gridY = ((NSUInteger)params.outChannels + 31u) / 32u;
			NSUInteger gridZ = (NSUInteger)params.batch;
			[encoder dispatchThreadgroups:MTLSizeMake(gridX, gridY, gridZ)
				threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
		} else if (useImplicitGEMM) {
			NSUInteger gridX = ((NSUInteger)gemmN + 63u) / 64u;
			NSUInteger gridY = ((NSUInteger)gemmM + 31u) / 32u;
			NSUInteger gridZ = (NSUInteger)params.groups;
			[encoder dispatchThreadgroups:MTLSizeMake(gridX, gridY, gridZ)
				threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
		} else {
			NSUInteger totalNM = (NSUInteger)params.batch * (NSUInteger)params.outChannels;
			NSUInteger maxTG = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
			NSUInteger targetX = (params.outH > 1u) ? (NSUInteger)16 : maxTG;
			NSUInteger tgX = MIN((NSUInteger)params.outW, MIN(targetX, MIN(maxTG, limits.width)));
			NSUInteger tgY = MIN((NSUInteger)params.outH, MIN(maxTG / tgX, limits.height));
			NSUInteger tgZ = MIN(totalNM, MIN(maxTG / (tgX * tgY), limits.depth));
			[encoder dispatchThreads:MTLSizeMake(params.outW, params.outH, totalNM)
				threadsPerThreadgroup:MTLSizeMake(tgX, tgY, tgZ)];
		}
		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, weightsRecord);
		if (biasRecord != NULL) {
			nn_metal_scope_retain_buffer(scopeRecord, biasRecord);
		}
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_conv2d_f16(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer weights,
	NNMetalBuffer bias,
	NNMetalBuffer result,
	NNMetalConv2DParams params,
	uint32_t outFloat32
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *weightsRecord = nn_metal_buffer_record(weights);
	NNMetalBufferRecord *biasRecord = (bias != NULL) ? nn_metal_buffer_record(bias) : NULL;
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || inputRecord == NULL || weightsRecord == NULL || resultRecord == NULL ||
		(bias != NULL && biasRecord == NULL)) {
		nn_metal_set_error("metal: encode tensor Conv2D f16: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || inputRecord == resultRecord || weightsRecord == resultRecord ||
		(biasRecord != NULL && biasRecord == resultRecord) ||
		(params.hasBias != 0u) != (biasRecord != NULL) ||
		params.batch == 0 || params.inChannels == 0 || params.inH == 0 || params.inW == 0 ||
		params.outChannels == 0 || params.outH == 0 || params.outW == 0 ||
		params.kernelH == 0 || params.kernelW == 0 ||
		params.strideH == 0 || params.strideW == 0 ||
		params.dilationH == 0 || params.dilationW == 0 ||
		params.groups == 0 || params.inChannels % params.groups != 0 || params.outChannels % params.groups != 0 ||
		(biasRecord != NULL && params.biasDType > 1u)) {
		nn_metal_set_error("metal: encode tensor Conv2D f16: invalid state, alias, dimensions, groups or dtype");
		return NNMetalStatusError;
	}
	uint64_t inSpatial = (uint64_t)params.inH * (uint64_t)params.inW;
	uint64_t outSpatial = (uint64_t)params.outH * (uint64_t)params.outW;
	uint64_t kernelSpatial = (uint64_t)params.kernelH * (uint64_t)params.kernelW;
	uint64_t inChannelsPerGroup = (uint64_t)(params.inChannels / params.groups);
	uint64_t outChannelsPerGroup = (uint64_t)(params.outChannels / params.groups);
	if (inSpatial > UINT32_MAX || outSpatial > UINT32_MAX || kernelSpatial > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor Conv2D f16: spatial extent exceeds uint32");
		return NNMetalStatusError;
	}
	uint64_t inTotal = (uint64_t)params.batch * (uint64_t)params.inChannels * inSpatial;
	uint64_t outTotal = (uint64_t)params.batch * (uint64_t)params.outChannels * outSpatial;
	uint64_t weightTotal = (uint64_t)params.outChannels * inChannelsPerGroup * kernelSpatial;
	if (inTotal > UINT32_MAX || outTotal > UINT32_MAX || weightTotal > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor Conv2D f16: element count exceeds uint32");
		return NNMetalStatusError;
	}
	uint64_t outElemBytes = (outFloat32 != 0u) ? sizeof(float) : sizeof(uint16_t);
	if (inTotal * sizeof(uint16_t) != inputRecord->bytes ||
		outTotal * outElemBytes != resultRecord->bytes ||
		weightTotal * sizeof(uint16_t) != weightsRecord->bytes) {
		nn_metal_set_error("metal: encode tensor Conv2D f16: buffer length mismatch");
		return NNMetalStatusError;
	}
	if (biasRecord != NULL) {
		uint64_t biasElemBytes = (params.biasDType == 0u) ? sizeof(float) : sizeof(uint16_t);
		if ((uint64_t)params.outChannels * biasElemBytes != biasRecord->bytes) {
			nn_metal_set_error("metal: encode tensor Conv2D f16: bias buffer length mismatch");
			return NNMetalStatusError;
		}
	}

	pthread_once(&nnMetalTensorConv2DOnce, nn_metal_initialize_tensor_conv2d);
	uint64_t gemmM = (uint64_t)params.batch * outSpatial;
	uint64_t gemmN = outChannelsPerGroup;
	uint64_t gemmK = inChannelsPerGroup * kernelSpatial;
	int use1x1FastPath = (
		params.kernelH == 1u && params.kernelW == 1u &&
		params.strideH == 1u && params.strideW == 1u &&
		params.padTop == 0u && params.padLeft == 0u &&
		params.outH == params.inH && params.outW == params.inW &&
		params.groups == 1u &&
		params.outChannels >= 8u && params.inChannels >= 8u && inSpatial >= 8u
	);
	int use1x1BM16BN32 = (use1x1FastPath && params.outChannels <= 64u && (params.outChannels <= 32u || (uint64_t)params.batch * ((inSpatial + 63u) / 64u) * ((params.outChannels + 31u) / 32u) < 32u));
	int use1x1BM32 = (use1x1FastPath && !use1x1BM16BN32 && params.outChannels <= 64u);
	int useImplicitGEMM = (!use1x1FastPath && gemmN >= 8u && gemmM >= 8u && gemmK >= 8u);
	int useImplicitBN32 = (useImplicitGEMM && gemmN <= 32u);
	int useImplicitBM32 = (useImplicitGEMM && !useImplicitBN32 && gemmM <= 1024u);
	uint64_t totalNM64 = (uint64_t)params.batch * (uint64_t)params.outChannels;
	int useDW3x3 = (
		!use1x1FastPath && !useImplicitGEMM &&
		params.groups == params.inChannels &&
		params.groups == params.outChannels &&
		params.kernelH == 3u && params.kernelW == 3u &&
		params.dilationH == 1u && params.dilationW == 1u &&
		params.strideH <= 2u && params.strideW <= 2u &&
		totalNM64 <= 65535u
	);
	int useDW3x3S1 = (useDW3x3 && params.strideH == 1u && params.strideW == 1u);
	NSUInteger pipelineIndex = (outFloat32 != 0u) ? NNMetalTensorConv2DDirectIOF16OutF32 : NNMetalTensorConv2DDirectIOF16;
	if (use1x1FastPath) {
		if (use1x1BM16BN32) {
			pipelineIndex = (outFloat32 != 0u) ? NNMetalTensorConv2D1x1IOF16BM16BN32OutF32 : NNMetalTensorConv2D1x1IOF16BM16BN32;
		} else if (use1x1BM32) {
			pipelineIndex = (outFloat32 != 0u) ? NNMetalTensorConv2D1x1IOF16BM32OutF32 : NNMetalTensorConv2D1x1IOF16BM32;
		} else {
			pipelineIndex = (outFloat32 != 0u) ? NNMetalTensorConv2D1x1IOF16OutF32 : NNMetalTensorConv2D1x1IOF16;
		}
	} else if (useImplicitGEMM) {
		if (useImplicitBN32) {
			pipelineIndex = (outFloat32 != 0u) ? NNMetalTensorConv2DImplicitGEMMIOF16BN32OutF32 : NNMetalTensorConv2DImplicitGEMMIOF16BN32;
		} else if (useImplicitBM32) {
			pipelineIndex = (outFloat32 != 0u) ? NNMetalTensorConv2DImplicitGEMMIOF16BM32OutF32 : NNMetalTensorConv2DImplicitGEMMIOF16BM32;
		} else {
			pipelineIndex = (outFloat32 != 0u) ? NNMetalTensorConv2DImplicitGEMMIOF16OutF32 : NNMetalTensorConv2DImplicitGEMMIOF16;
		}
	} else if (useDW3x3) {
		if (useDW3x3S1) {
			pipelineIndex = (outFloat32 != 0u) ? NNMetalTensorConv2DDW3x3S1IOF16OutF32 : NNMetalTensorConv2DDW3x3S1IOF16;
		} else {
			pipelineIndex = (outFloat32 != 0u) ? NNMetalTensorConv2DDW3x3S2IOF16OutF32 : NNMetalTensorConv2DDW3x3S2IOF16;
		}
	}
	id<MTLComputePipelineState> pipeline = nnMetalTensorConv2DPipelines[pipelineIndex];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorConv2DError);
		return NNMetalStatusError;
	}

	MTLSize limits = [nnMetalDevice maxThreadsPerThreadgroup];
	if (use1x1FastPath || useImplicitGEMM) {
		NSUInteger tgThreads = use1x1BM16BN32 ? 64u : 128u;
		if (tgThreads > limits.width || tgThreads > [pipeline maxTotalThreadsPerThreadgroup]) {
			nn_metal_set_error("metal: encode tensor Conv2D f16: threadgroup size exceeds Metal limits");
			return NNMetalStatusError;
		}
	} else if (useDW3x3) {
		if (16u > limits.width || 4u > limits.height || 64u > [pipeline maxTotalThreadsPerThreadgroup]) {
			nn_metal_set_error("metal: encode tensor Conv2D f16: depthwise threadgroup size exceeds Metal limits");
			return NNMetalStatusError;
		}
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor Conv2D f16");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:weightsRecord->value offset:0 atIndex:1];
		[encoder setBuffer:(biasRecord != NULL ? biasRecord->value : weightsRecord->value) offset:0 atIndex:2];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:3];
		[encoder setBytes:&params length:sizeof(params) atIndex:4];

		if (use1x1FastPath) {
			NSUInteger bm = use1x1BM16BN32 ? 16u : (use1x1BM32 ? 32u : 64u);
			NSUInteger bn = use1x1BM16BN32 ? 32u : 64u;
			NSUInteger tgThreads = use1x1BM16BN32 ? 64u : 128u;
			NSUInteger gridX = ((NSUInteger)inSpatial + bn - 1u) / bn;
			NSUInteger gridY = ((NSUInteger)params.outChannels + bm - 1u) / bm;
			NSUInteger gridZ = (NSUInteger)params.batch;
			[encoder dispatchThreadgroups:MTLSizeMake(gridX, gridY, gridZ)
				threadsPerThreadgroup:MTLSizeMake(tgThreads, 1, 1)];
		} else if (useImplicitGEMM) {
			NSUInteger bm = useImplicitBM32 ? 32u : 64u;
			NSUInteger bn = useImplicitBN32 ? 32u : 64u;
			NSUInteger gridX = ((NSUInteger)gemmN + bn - 1u) / bn;
			NSUInteger gridY = ((NSUInteger)gemmM + bm - 1u) / bm;
			NSUInteger gridZ = (NSUInteger)params.groups;
			[encoder dispatchThreadgroups:MTLSizeMake(gridX, gridY, gridZ)
				threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
		} else if (useDW3x3) {
			NSUInteger tileH = useDW3x3S1 ? 16u : 8u;
			NSUInteger gridX = ((NSUInteger)params.outW + 15u) / 16u;
			NSUInteger gridY = ((NSUInteger)params.outH + tileH - 1u) / tileH;
			NSUInteger gridZ = (NSUInteger)totalNM64;
			[encoder dispatchThreadgroups:MTLSizeMake(gridX, gridY, gridZ)
				threadsPerThreadgroup:MTLSizeMake(16, 4, 1)];
		} else {
			NSUInteger totalNM = (NSUInteger)params.batch * (NSUInteger)params.outChannels;
			NSUInteger maxTG = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
			NSUInteger targetX = (params.outH > 1u) ? (NSUInteger)16 : maxTG;
			NSUInteger tgX = MIN((NSUInteger)params.outW, MIN(targetX, MIN(maxTG, limits.width)));
			NSUInteger tgY = MIN((NSUInteger)params.outH, MIN(maxTG / tgX, limits.height));
			NSUInteger tgZ = MIN(totalNM, MIN(maxTG / (tgX * tgY), limits.depth));
			[encoder dispatchThreads:MTLSizeMake(params.outW, params.outH, totalNM)
				threadsPerThreadgroup:MTLSizeMake(tgX, tgY, tgZ)];
		}
		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, weightsRecord);
		if (biasRecord != NULL) {
			nn_metal_scope_retain_buffer(scopeRecord, biasRecord);
		}
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_conv_transpose2d(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer weights,
	NNMetalBuffer bias,
	NNMetalBuffer result,
	NNMetalConvTranspose2DParams params,
	uint32_t isFloat16
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *weightsRecord = nn_metal_buffer_record(weights);
	NNMetalBufferRecord *biasRecord = (bias != NULL) ? nn_metal_buffer_record(bias) : NULL;
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || inputRecord == NULL || weightsRecord == NULL || resultRecord == NULL ||
		(bias != NULL && biasRecord == NULL)) {
		nn_metal_set_error("metal: encode tensor ConvTranspose2D: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || inputRecord == resultRecord || weightsRecord == resultRecord ||
		(biasRecord != NULL && biasRecord == resultRecord) ||
		(params.hasBias != 0u) != (biasRecord != NULL) ||
		params.batch == 0 || params.inChannels == 0 || params.inH == 0 || params.inW == 0 ||
		params.outChannels == 0 || params.outH == 0 || params.outW == 0 ||
		params.kernelH == 0 || params.kernelW == 0 ||
		params.strideH == 0 || params.strideW == 0 ||
		params.dilationH == 0 || params.dilationW == 0 ||
		params.groups == 0 || params.inChannels % params.groups != 0 || params.outChannels % params.groups != 0) {
		nn_metal_set_error("metal: encode tensor ConvTranspose2D: invalid state, alias, dimensions, or groups");
		return NNMetalStatusError;
	}
	uint64_t inSpatial = (uint64_t)params.inH * (uint64_t)params.inW;
	uint64_t outSpatial = (uint64_t)params.outH * (uint64_t)params.outW;
	uint64_t kernelSpatial = (uint64_t)params.kernelH * (uint64_t)params.kernelW;
	uint64_t outChannelsPerGroup = (uint64_t)(params.outChannels / params.groups);
	if (inSpatial > UINT32_MAX || outSpatial > UINT32_MAX || kernelSpatial > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor ConvTranspose2D: spatial extent exceeds uint32");
		return NNMetalStatusError;
	}
	uint64_t inTotal = (uint64_t)params.batch * (uint64_t)params.inChannels * inSpatial;
	uint64_t outTotal = (uint64_t)params.batch * (uint64_t)params.outChannels * outSpatial;
	uint64_t weightTotal = (uint64_t)params.inChannels * outChannelsPerGroup * kernelSpatial;
	if (inTotal > UINT32_MAX || outTotal > UINT32_MAX || weightTotal > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor ConvTranspose2D: element count exceeds uint32");
		return NNMetalStatusError;
	}
	uint64_t elemBytes = isFloat16 ? sizeof(uint16_t) : sizeof(float);
	if (inTotal * elemBytes != inputRecord->bytes ||
		outTotal * elemBytes != resultRecord->bytes ||
		weightTotal * elemBytes != weightsRecord->bytes) {
		nn_metal_set_error("metal: encode tensor ConvTranspose2D: buffer length mismatch");
		return NNMetalStatusError;
	}
	if (biasRecord != NULL && (uint64_t)params.outChannels * elemBytes != biasRecord->bytes) {
		nn_metal_set_error("metal: encode tensor ConvTranspose2D: bias buffer length mismatch");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorConvTranspose2DOnce, nn_metal_initialize_tensor_conv_transpose2d);
	uint64_t inChannelsPerGroup = (uint64_t)(params.inChannels / params.groups);
	uint64_t maxPhaseH = ((uint64_t)params.outH + (uint64_t)params.strideH - 1u) / (uint64_t)params.strideH;
	uint64_t maxPhaseW = ((uint64_t)params.outW + (uint64_t)params.strideW - 1u) / (uint64_t)params.strideW;
	uint64_t maxMPhase = (uint64_t)params.batch * maxPhaseH * maxPhaseW;
	uint64_t numPhases = (uint64_t)params.strideH * (uint64_t)params.strideW;
	int useGEMM = (
		params.kernelH <= 16u && params.kernelW <= 16u &&
		params.strideH <= 8u && params.strideW <= 8u &&
		outChannelsPerGroup >= 8u && inChannelsPerGroup >= 8u && maxMPhase >= 8u &&
		(uint64_t)params.groups * numPhases <= 65535u
	);
	NSUInteger pipelineIndex = isFloat16
		? (useGEMM ? NNMetalTensorConvTranspose2DGEMMF16 : NNMetalTensorConvTranspose2DF16)
		: (useGEMM ? NNMetalTensorConvTranspose2DGEMMF32 : NNMetalTensorConvTranspose2DF32);
	id<MTLComputePipelineState> pipeline = nnMetalTensorConvTranspose2DPipelines[pipelineIndex];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorConvTranspose2DError);
		return NNMetalStatusError;
	}

	MTLSize limits = [nnMetalDevice maxThreadsPerThreadgroup];
	if (useGEMM) {
		if (128u > limits.width || 128u > [pipeline maxTotalThreadsPerThreadgroup]) {
			nn_metal_set_error("metal: encode tensor ConvTranspose2D: threadgroup size exceeds Metal limits");
			return NNMetalStatusError;
		}
	}
	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor ConvTranspose2D");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:weightsRecord->value offset:0 atIndex:1];
		[encoder setBuffer:(biasRecord != NULL ? biasRecord->value : weightsRecord->value) offset:0 atIndex:2];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:3];
		[encoder setBytes:&params length:sizeof(params) atIndex:4];

		if (useGEMM) {
			NSUInteger bm = isFloat16 ? 64u : 32u;
			NSUInteger gridX = ((NSUInteger)outChannelsPerGroup + 63u) / 64u;
			NSUInteger gridY = ((NSUInteger)maxMPhase + bm - 1u) / bm;
			NSUInteger gridZ = (NSUInteger)((uint64_t)params.groups * numPhases);
			[encoder dispatchThreadgroups:MTLSizeMake(gridX, gridY, gridZ)
				threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
		} else {
			NSUInteger totalNM = (NSUInteger)params.batch * (NSUInteger)params.outChannels;
			NSUInteger maxTG = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
			NSUInteger targetX = (params.outH > 1u) ? (NSUInteger)16 : maxTG;
			NSUInteger tgX = MIN((NSUInteger)params.outW, MIN(targetX, MIN(maxTG, limits.width)));
			NSUInteger tgY = MIN((NSUInteger)params.outH, MIN(maxTG / tgX, limits.height));
			NSUInteger tgZ = MIN(totalNM, MIN(maxTG / (tgX * tgY), limits.depth));
			[encoder dispatchThreads:MTLSizeMake(params.outW, params.outH, totalNM)
				threadsPerThreadgroup:MTLSizeMake(tgX, tgY, tgZ)];
		}

		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, weightsRecord);
		if (biasRecord != NULL) {
			nn_metal_scope_retain_buffer(scopeRecord, biasRecord);
		}
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_transpose(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	NNMetalTransposeParams params,
	uint32_t elemBytes
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode tensor transpose: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || inputRecord == resultRecord ||
		params.rank == 0 || params.rank > 6 || params.count == 0 ||
		(elemBytes != 2 && elemBytes != 4)) {
		nn_metal_set_error("metal: encode tensor transpose: invalid state, alias, rank, count or element width");
		return NNMetalStatusError;
	}
	uint64_t expectedBytes = (uint64_t)params.count * (uint64_t)elemBytes;
	if (inputRecord->bytes != expectedBytes || resultRecord->bytes != expectedBytes) {
		nn_metal_set_error("metal: encode tensor transpose: buffer length mismatch");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorTransposeOnce, nn_metal_initialize_tensor_transpose);
	int is2D = (params.rank == 2 && params.inStrides[0] == 1 && params.inStrides[1] == params.dims[0]);
	NSUInteger pipelineIndex = 0;
	if (is2D) {
		pipelineIndex = (elemBytes == 4) ? NNMetalTensorTranspose2DU32 : NNMetalTensorTranspose2DU16;
	} else {
		pipelineIndex = (elemBytes == 4) ? NNMetalTensorTransposeGeneralU32 : NNMetalTensorTransposeGeneralU16;
	}
	id<MTLComputePipelineState> pipeline = nnMetalTensorTransposePipelines[pipelineIndex];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorTransposeError);
		return NNMetalStatusError;
	}

	NSUInteger tile = 16;
	if (is2D) {
		MTLSize limits = [nnMetalDevice maxThreadsPerThreadgroup];
		if (tile > limits.width || tile > limits.height ||
			tile * tile > [pipeline maxTotalThreadsPerThreadgroup]) {
			nn_metal_set_error("metal: encode tensor transpose: threadgroup size exceeds Metal limits");
			return NNMetalStatusError;
		}
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor transpose");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		[encoder setBytes:&params length:sizeof(params) atIndex:2];
		if (is2D) {
			NSUInteger groupWidth = ((NSUInteger)params.dims[0] + tile - 1) / tile;
			NSUInteger groupHeight = ((NSUInteger)params.dims[1] + tile - 1) / tile;
			[encoder dispatchThreadgroups:MTLSizeMake(groupWidth, groupHeight, 1) threadsPerThreadgroup:MTLSizeMake(tile, tile, 1)];
		} else {
			NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
			[encoder dispatchThreads:MTLSizeMake(params.count, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		}
		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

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
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || resultRecord == NULL || inputs == NULL || srcAxisLens == NULL) {
		nn_metal_set_error("metal: encode tensor concat: invalid handles");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || inputCount == 0 ||
		outer == 0 || dstAxisLen == 0 || inner == 0 ||
		(elemBytes != 2 && elemBytes != 4)) {
		nn_metal_set_error("metal: encode tensor concat: invalid state, dimensions or element width");
		return NNMetalStatusError;
	}

	uint64_t totalDst = (uint64_t)outer * (uint64_t)dstAxisLen;
	if (totalDst > UINT32_MAX) {
		nn_metal_set_error("metal: encode tensor concat: destination count exceeds uint32");
		return NNMetalStatusError;
	}
	totalDst *= (uint64_t)inner;
	if (totalDst > UINT32_MAX || resultRecord->bytes != totalDst * (uint64_t)elemBytes) {
		nn_metal_set_error("metal: encode tensor concat: destination buffer length mismatch");
		return NNMetalStatusError;
	}

	uint64_t axisSum = 0;
	for (uint64_t i = 0; i < inputCount; i++) {
		NNMetalBufferRecord *inRecord = nn_metal_buffer_record(inputs[i]);
		if (inRecord == NULL || inRecord == resultRecord || srcAxisLens[i] == 0) {
			nn_metal_set_error("metal: encode tensor concat: invalid input handle, alias or axis length");
			return NNMetalStatusError;
		}
		if ((uint64_t)srcAxisLens[i] > (uint64_t)dstAxisLen - axisSum) {
			nn_metal_set_error("metal: encode tensor concat: input axis sum exceeds destination");
			return NNMetalStatusError;
		}
		axisSum += (uint64_t)srcAxisLens[i];
		uint64_t srcBytes = (uint64_t)outer * (uint64_t)srcAxisLens[i] * (uint64_t)inner * (uint64_t)elemBytes;
		if (inRecord->bytes != srcBytes) {
			nn_metal_set_error("metal: encode tensor concat: input buffer length mismatch");
			return NNMetalStatusError;
		}
	}
	if (axisSum != (uint64_t)dstAxisLen) {
		nn_metal_set_error("metal: encode tensor concat: input axis sum does not match destination");
		return NNMetalStatusError;
	}

	if (outer == 1) {
		@autoreleasepool {
			nn_metal_scope_end_compute_encoder(scopeRecord);
			id<MTLBlitCommandEncoder> encoder = [scopeRecord->commandBuffer blitCommandEncoder];
			if (encoder == nil) {
				nn_metal_set_error("metal: encode tensor concat: create blit encoder returned nil");
				return NNMetalStatusError;
			}
			uint64_t dstOffsetBytes = 0;
			for (uint64_t i = 0; i < inputCount; i++) {
				NNMetalBufferRecord *inRecord = nn_metal_buffer_record(inputs[i]);
				[encoder copyFromBuffer:inRecord->value
					sourceOffset:0
					toBuffer:resultRecord->value
					destinationOffset:(NSUInteger)dstOffsetBytes
					size:(NSUInteger)inRecord->bytes];
				dstOffsetBytes += inRecord->bytes;
				nn_metal_scope_retain_buffer(scopeRecord, inRecord);
			}
			[encoder endEncoding];
			nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
		}
		return NNMetalStatusSuccess;
	}

	pthread_once(&nnMetalTensorConcatOnce, nn_metal_initialize_tensor_concat);
	NSUInteger pipelineIndex = (elemBytes == 4) ? NNMetalTensorConcatU32 : NNMetalTensorConcatU16;
	id<MTLComputePipelineState> pipeline = nnMetalTensorConcatPipelines[pipelineIndex];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorConcatError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor concat");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];

		MTLSize limits = [nnMetalDevice maxThreadsPerThreadgroup];
		NSUInteger maxTG = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		uint32_t dstAxisOffset = 0;
		for (uint64_t i = 0; i < inputCount; i++) {
			NNMetalBufferRecord *inRecord = nn_metal_buffer_record(inputs[i]);
			uint32_t srcAxisLen = srcAxisLens[i];
			struct {
				uint32_t outer;
				uint32_t srcAxisLen;
				uint32_t dstAxisLen;
				uint32_t dstAxisOffset;
				uint32_t inner;
			} params = {
				outer,
				srcAxisLen,
				dstAxisLen,
				dstAxisOffset,
				inner,
			};
			[encoder setBuffer:inRecord->value offset:0 atIndex:0];
			[encoder setBytes:&params length:sizeof(params) atIndex:2];
			NSUInteger tgX = MIN((NSUInteger)inner, MIN(maxTG, limits.width));
			NSUInteger tgY = MIN((NSUInteger)srcAxisLen, MIN(maxTG / tgX, limits.height));
			NSUInteger tgZ = MIN((NSUInteger)outer, MIN(maxTG / (tgX * tgY), limits.depth));
			[encoder dispatchThreads:MTLSizeMake(inner, srcAxisLen, outer)
				threadsPerThreadgroup:MTLSizeMake(tgX, tgY, tgZ)];
			nn_metal_scope_retain_buffer(scopeRecord, inRecord);
			dstAxisOffset += srcAxisLen;
		}
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_matmul_left_transpose(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	uint32_t m,
	uint32_t n,
	uint32_t k,
	uint32_t rightDType
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *leftRecord = nn_metal_buffer_record(left);
	NNMetalBufferRecord *rightRecord = nn_metal_buffer_record(right);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || leftRecord == NULL || rightRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode left-transposed matmul: nil handle");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || leftRecord == resultRecord || rightRecord == resultRecord ||
		m == 0 || n == 0 || k == 0 || rightDType > 2) {
		nn_metal_set_error("metal: encode left-transposed matmul: invalid state, alias, dimensions or dtype");
		return NNMetalStatusError;
	}
	uint64_t leftBytes = (uint64_t)k * (uint64_t)m * sizeof(float);
	uint64_t rightElemBytes = (rightDType == 0) ? sizeof(float) : sizeof(uint16_t);
	uint64_t rightBytes = (uint64_t)k * (uint64_t)n * rightElemBytes;
	uint64_t resultBytes = (uint64_t)m * (uint64_t)n * sizeof(float);
	if (leftBytes != leftRecord->bytes || rightBytes != rightRecord->bytes || resultBytes != resultRecord->bytes) {
		nn_metal_set_error("metal: encode left-transposed matmul: buffer length mismatch");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalBatchedMatMulOnce, nn_metal_initialize_batched_matmul);
	int useTiled = (m >= 4 && n >= 8 && k >= 8);
	NSUInteger pipelineIndex = (useTiled ? NNMetalMatMulLeftTransposeF32Tiled : NNMetalMatMulLeftTransposeF32) + rightDType;
	id<MTLComputePipelineState> pipeline = nnMetalBatchedMatMulPipelines[pipelineIndex];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalBatchedMatMulError);
		return NNMetalStatusError;
	}

	MTLSize limits = [nnMetalDevice maxThreadsPerThreadgroup];
	if (useTiled) {
		if (128 > limits.width || 128 > [pipeline maxTotalThreadsPerThreadgroup]) {
			nn_metal_set_error("metal: encode left-transposed matmul: threadgroup size exceeds Metal limits");
			return NNMetalStatusError;
		}
	} else {
		NSUInteger threadWidth = 16;
		NSUInteger threadHeight = 16;
		if (threadWidth > limits.width || threadHeight > limits.height ||
			threadWidth * threadHeight > [pipeline maxTotalThreadsPerThreadgroup]) {
			nn_metal_set_error("metal: encode left-transposed matmul: threadgroup size exceeds Metal limits");
			return NNMetalStatusError;
		}
	}

	NNMetalBatchedMatMulParams params;
	memset(&params, 0, sizeof(params));
	params.m = m;
	params.n = n;
	params.k = k;
	params.totalBatches = 1;

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode left-transposed matmul");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
		[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
		[encoder setBytes:&params length:sizeof(params) atIndex:3];
		if (useTiled) {
			NSUInteger groupWidth = ((NSUInteger)n + 63) / 64;
			NSUInteger groupHeight = ((NSUInteger)m + 31) / 32;
			[encoder dispatchThreadgroups:MTLSizeMake(groupWidth, groupHeight, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
		} else {
			NSUInteger groupWidth = ((NSUInteger)n + 15) / 16;
			NSUInteger groupHeight = ((NSUInteger)m + 15) / 16;
			[encoder dispatchThreadgroups:MTLSizeMake(groupWidth, groupHeight, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
		}
		nn_metal_scope_retain_buffer(scopeRecord, leftRecord);
		nn_metal_scope_retain_buffer(scopeRecord, rightRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_batched_matmul(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	NNMetalBatchedMatMulParams params,
	uint32_t rightDType
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *leftRecord = nn_metal_buffer_record(left);
	NNMetalBufferRecord *rightRecord = nn_metal_buffer_record(right);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || leftRecord == NULL || rightRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode batched matmul: nil handle");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || leftRecord == resultRecord || rightRecord == resultRecord ||
		params.m == 0 || params.n == 0 || params.k == 0 ||
		params.totalBatches == 0 || params.batchRank > 4 || rightDType > 2) {
		nn_metal_set_error("metal: encode batched matmul: invalid state, alias, dimensions or dtype");
		return NNMetalStatusError;
	}
	uint64_t leftMatBytes = (uint64_t)params.m * (uint64_t)params.k * sizeof(float);
	uint64_t rightElemBytes = (rightDType == 0) ? sizeof(float) : sizeof(uint16_t);
	uint64_t rightMatBytes = (uint64_t)params.k * (uint64_t)params.n * rightElemBytes;
	uint64_t resultBytes = (uint64_t)params.totalBatches * (uint64_t)params.m * (uint64_t)params.n * sizeof(float);
	if (leftMatBytes == 0 || rightMatBytes == 0 || resultBytes != resultRecord->bytes ||
		leftRecord->bytes == 0 || leftRecord->bytes % leftMatBytes != 0 ||
		rightRecord->bytes == 0 || rightRecord->bytes % rightMatBytes != 0) {
		nn_metal_set_error("metal: encode batched matmul: buffer length mismatch");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalBatchedMatMulOnce, nn_metal_initialize_batched_matmul);
	int useTiled = (params.n >= 8 && params.k >= 8 &&
		(params.rightTransposed != 0 ? params.m >= 8 : params.m >= 4));
	int useGemv = (!useTiled && (params.m < 4 || (params.rightTransposed != 0 && params.m < 8)));
	NSUInteger pipelineIndex = 0;
	if (useTiled) {
		pipelineIndex = NNMetalBatchedMatMulF32TiledNN + (NSUInteger)rightDType * 2 + (params.rightTransposed != 0 ? 1 : 0);
	} else if (useGemv) {
		pipelineIndex = NNMetalBatchedMatMulF32GemvNN + (NSUInteger)rightDType * 2 + (params.rightTransposed != 0 ? 1 : 0);
	} else {
		pipelineIndex = NNMetalBatchedMatMulF32 + rightDType;
	}
	id<MTLComputePipelineState> pipeline = nnMetalBatchedMatMulPipelines[pipelineIndex];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalBatchedMatMulError);
		return NNMetalStatusError;
	}

	MTLSize limits = [nnMetalDevice maxThreadsPerThreadgroup];
	if (useTiled || useGemv) {
		if (128 > limits.width || 128 > [pipeline maxTotalThreadsPerThreadgroup]) {
			nn_metal_set_error("metal: encode batched matmul: threadgroup size exceeds Metal limits");
			return NNMetalStatusError;
		}
	} else {
		NSUInteger threadWidth = 16;
		NSUInteger threadHeight = 16;
		if (threadWidth > limits.width || threadHeight > limits.height ||
			threadWidth * threadHeight > [pipeline maxTotalThreadsPerThreadgroup]) {
			nn_metal_set_error("metal: encode batched matmul: threadgroup size exceeds Metal limits");
			return NNMetalStatusError;
		}
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode batched matmul");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
		[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
		[encoder setBytes:&params length:sizeof(params) atIndex:3];
		if (useTiled) {
			NSUInteger groupWidth = ((NSUInteger)params.n + 63) / 64;
			NSUInteger groupHeight = ((NSUInteger)params.m + 31) / 32;
			[encoder dispatchThreadgroups:MTLSizeMake(groupWidth, groupHeight, params.totalBatches)
				threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
		} else if (useGemv) {
			NSUInteger groupWidth = (params.rightTransposed != 0)
				? (((NSUInteger)params.n + 3) / 4)
				: (((NSUInteger)params.n + 15) / 16);
			[encoder dispatchThreadgroups:MTLSizeMake(groupWidth, params.m, params.totalBatches)
				threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
		} else {
			NSUInteger groupWidth = ((NSUInteger)params.n + 15) / 16;
			NSUInteger groupHeight = ((NSUInteger)params.m + 15) / 16;
			[encoder dispatchThreadgroups:MTLSizeMake(groupWidth, groupHeight, params.totalBatches)
				threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
		}
		nn_metal_scope_retain_buffer(scopeRecord, leftRecord);
		nn_metal_scope_retain_buffer(scopeRecord, rightRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_batched_matmul_f16_act(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	NNMetalBatchedMatMulParams params
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *leftRecord = nn_metal_buffer_record(left);
	NNMetalBufferRecord *rightRecord = nn_metal_buffer_record(right);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || leftRecord == NULL || rightRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode batched matmul f16 act: nil handle");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || leftRecord == resultRecord || rightRecord == resultRecord ||
		params.m == 0 || params.n == 0 || params.k == 0 ||
		params.totalBatches == 0 || params.batchRank > 4) {
		nn_metal_set_error("metal: encode batched matmul f16 act: invalid state, alias or dimensions");
		return NNMetalStatusError;
	}
	uint64_t leftMatBytes = (uint64_t)params.m * (uint64_t)params.k * sizeof(uint16_t);
	uint64_t rightMatBytes = (uint64_t)params.k * (uint64_t)params.n * sizeof(uint16_t);
	uint64_t resultBytes = (uint64_t)params.totalBatches * (uint64_t)params.m * (uint64_t)params.n * sizeof(uint16_t);
	if (leftMatBytes == 0 || rightMatBytes == 0 || resultBytes != resultRecord->bytes ||
		leftRecord->bytes == 0 || leftRecord->bytes % leftMatBytes != 0 ||
		rightRecord->bytes == 0 || rightRecord->bytes % rightMatBytes != 0) {
		nn_metal_set_error("metal: encode batched matmul f16 act: buffer length mismatch");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalBatchedMatMulOnce, nn_metal_initialize_batched_matmul);
	int useTiled = (params.n >= 8 && params.k >= 8 &&
		(params.rightTransposed != 0 ? params.m >= 8 : params.m >= 4));
	int useGemv = (!useTiled && (params.m < 4 || (params.rightTransposed != 0 && params.m < 8)));
	NSUInteger pipelineIndex = 0;
	if (useTiled) {
		pipelineIndex = (params.rightTransposed != 0) ? NNMetalBatchedMatMulF16ActTiledNT : NNMetalBatchedMatMulF16ActTiledNN;
	} else if (useGemv) {
		pipelineIndex = (params.rightTransposed != 0) ? NNMetalBatchedMatMulF16ActGemvNT : NNMetalBatchedMatMulF16ActGemvNN;
	} else {
		pipelineIndex = NNMetalBatchedMatMulF16Act;
	}
	id<MTLComputePipelineState> pipeline = nnMetalBatchedMatMulPipelines[pipelineIndex];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalBatchedMatMulError);
		return NNMetalStatusError;
	}

	MTLSize limits = [nnMetalDevice maxThreadsPerThreadgroup];
	if (useTiled || useGemv) {
		if (128 > limits.width || 128 > [pipeline maxTotalThreadsPerThreadgroup]) {
			nn_metal_set_error("metal: encode batched matmul f16 act: threadgroup size exceeds Metal limits");
			return NNMetalStatusError;
		}
	} else {
		NSUInteger threadWidth = 16;
		NSUInteger threadHeight = 16;
		if (threadWidth > limits.width || threadHeight > limits.height ||
			threadWidth * threadHeight > [pipeline maxTotalThreadsPerThreadgroup]) {
			nn_metal_set_error("metal: encode batched matmul f16 act: threadgroup size exceeds Metal limits");
			return NNMetalStatusError;
		}
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode batched matmul f16 act");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
		[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
		[encoder setBytes:&params length:sizeof(params) atIndex:3];
		if (useTiled) {
			NSUInteger groupWidth = ((NSUInteger)params.n + 63) / 64;
			NSUInteger groupHeight = ((NSUInteger)params.m + 63) / 64;
			[encoder dispatchThreadgroups:MTLSizeMake(groupWidth, groupHeight, params.totalBatches)
				threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
		} else if (useGemv) {
			NSUInteger groupWidth = (params.rightTransposed != 0)
				? (((NSUInteger)params.n + 3) / 4)
				: (((NSUInteger)params.n + 15) / 16);
			[encoder dispatchThreadgroups:MTLSizeMake(groupWidth, params.m, params.totalBatches)
				threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
		} else {
			NSUInteger groupWidth = ((NSUInteger)params.n + 15) / 16;
			NSUInteger groupHeight = ((NSUInteger)params.m + 15) / 16;
			[encoder dispatchThreadgroups:MTLSizeMake(groupWidth, groupHeight, params.totalBatches)
				threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
		}
		nn_metal_scope_retain_buffer(scopeRecord, leftRecord);
		nn_metal_scope_retain_buffer(scopeRecord, rightRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_kv_append(
	NNMetalScope scope, NNMetalBuffer keys, NNMetalBuffer values,
	NNMetalBuffer target, uint32_t plane, uint32_t prefix
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *keyRows = nn_metal_buffer_record(keys);
	NNMetalBufferRecord *valueRows = nn_metal_buffer_record(values);
	NNMetalBufferRecord *result = nn_metal_buffer_record(target);
	uint64_t planeBytes = (uint64_t)plane * sizeof(float);
	uint64_t prefixBytes = (uint64_t)prefix * sizeof(float);

	if (scopeRecord == NULL || keyRows == NULL || valueRows == NULL || result == NULL ||
		scopeRecord->committed || keyRows == result || valueRows == result ||
		keyRows->bytes == 0 || keyRows->bytes % sizeof(float) != 0 ||
		keyRows->bytes != valueRows->bytes || prefixBytes > planeBytes ||
		keyRows->bytes > planeBytes - prefixBytes || result->bytes != 2 * planeBytes) {
		nn_metal_set_error("metal: encode KV append: invalid state, buffers or range");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalAttentionMathOnce, nn_metal_initialize_attention_math);
	id<MTLComputePipelineState> pipeline = nnMetalAttentionMathPipelines[NNMetalTensorKVAppendFloat32];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalAttentionMathError);
		return NNMetalStatusError;
	}

	uint32_t count = (uint32_t)(keyRows->bytes / sizeof(float));
	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode KV append");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		uint32_t params[3] = { plane, prefix, count };
		NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:keyRows->value offset:0 atIndex:0];
		[encoder setBuffer:valueRows->value offset:0 atIndex:1];
		[encoder setBuffer:result->value offset:0 atIndex:2];
		[encoder setBytes:params length:sizeof(params) atIndex:3];
		[encoder dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, keyRows);
		nn_metal_scope_retain_buffer(scopeRecord, valueRows);
		nn_metal_scope_retain_buffer(scopeRecord, result);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_kv_append_f16(
	NNMetalScope scope, NNMetalBuffer keys, NNMetalBuffer values,
	NNMetalBuffer target, uint32_t plane, uint32_t prefix
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *keyRows = nn_metal_buffer_record(keys);
	NNMetalBufferRecord *valueRows = nn_metal_buffer_record(values);
	NNMetalBufferRecord *result = nn_metal_buffer_record(target);
	uint64_t planeBytes = (uint64_t)plane * sizeof(uint16_t);

	if (scopeRecord == NULL || keyRows == NULL || valueRows == NULL || result == NULL ||
		scopeRecord->committed || keyRows == result || valueRows == result ||
		keyRows->bytes == 0 || keyRows->bytes % sizeof(float) != 0 ||
		keyRows->bytes != valueRows->bytes || prefix > plane ||
		keyRows->bytes / sizeof(float) > (uint64_t)(plane - prefix) ||
		result->bytes != 2 * planeBytes) {
		nn_metal_set_error("metal: encode FP16 KV append: invalid state, buffers or range");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalAttentionMathOnce, nn_metal_initialize_attention_math);
	id<MTLComputePipelineState> pipeline = nnMetalAttentionMathPipelines[NNMetalTensorKVAppendFloat16];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalAttentionMathError);
		return NNMetalStatusError;
	}

	uint32_t count = (uint32_t)(keyRows->bytes / sizeof(float));
	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode FP16 KV append");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		uint32_t params[3] = { plane, prefix, count };
		NSUInteger threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:keyRows->value offset:0 atIndex:0];
		[encoder setBuffer:valueRows->value offset:0 atIndex:1];
		[encoder setBuffer:result->value offset:0 atIndex:2];
		[encoder setBytes:params length:sizeof(params) atIndex:3];
		[encoder dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, keyRows);
		nn_metal_scope_retain_buffer(scopeRecord, valueRows);
		nn_metal_scope_retain_buffer(scopeRecord, result);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_qkv_rope_append_kv(
	NNMetalScope scope,
	NNMetalBuffer packedQKV,
	NNMetalBuffer cosine,
	NNMetalBuffer sine,
	NNMetalBuffer qDest,
	NNMetalBuffer kvCache,
	NNMetalQKVRoPEAppendKVParams params,
	uint32_t cacheFloat16
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *packedRecord = nn_metal_buffer_record(packedQKV);
	NNMetalBufferRecord *cosRecord = nn_metal_buffer_record(cosine);
	NNMetalBufferRecord *sinRecord = nn_metal_buffer_record(sine);
	NNMetalBufferRecord *qDestRecord = nn_metal_buffer_record(qDest);
	NNMetalBufferRecord *kvCacheRecord = nn_metal_buffer_record(kvCache);

	if (scopeRecord == NULL || packedRecord == NULL || cosRecord == NULL || sinRecord == NULL ||
		qDestRecord == NULL || kvCacheRecord == NULL ||
		scopeRecord->committed || cacheFloat16 > 1u ||
		qDestRecord == kvCacheRecord ||
		qDestRecord == packedRecord || qDestRecord == cosRecord || qDestRecord == sinRecord ||
		kvCacheRecord == packedRecord || kvCacheRecord == cosRecord || kvCacheRecord == sinRecord ||
		params.rows == 0 || params.qHeads == 0 || params.kvHeads == 0 ||
		params.halfHead == 0 || params.planePairs == 0) {
		nn_metal_set_error("metal: encode QKV RoPE append KV: invalid state, alias or dimensions");
		return NNMetalStatusError;
	}

	uint64_t headWidth = (uint64_t)params.halfHead * 2ULL;
	uint64_t totalHeads = (uint64_t)params.qHeads + 2ULL * (uint64_t)params.kvHeads;
	uint64_t packedCount = (uint64_t)params.rows * totalHeads * headWidth;
	uint64_t qCount = (uint64_t)params.rows * (uint64_t)params.qHeads * headWidth;
	uint64_t kvElemBytes = cacheFloat16 ? sizeof(uint16_t) : sizeof(float);
	uint64_t kvRowPairs = (uint64_t)params.kvHeads * (uint64_t)params.halfHead;
	uint64_t kvPlanePairs = (uint64_t)params.planePairs;
	if (packedCount > UINT32_MAX ||
		packedRecord->bytes != packedCount * sizeof(float) ||
		qDestRecord->bytes != qCount * sizeof(float) ||
		cosRecord->bytes % sizeof(float) != 0 ||
		cosRecord->bytes != sinRecord->bytes ||
		kvPlanePairs % kvRowPairs != 0 ||
		kvCacheRecord->bytes != 4ULL * kvPlanePairs * kvElemBytes) {
		nn_metal_set_error("metal: encode QKV RoPE append KV: buffer length mismatch");
		return NNMetalStatusError;
	}
	uint64_t cosCount = cosRecord->bytes / sizeof(float);
	if (cosCount > UINT32_MAX || cosCount % params.halfHead != 0) {
		nn_metal_set_error("metal: encode QKV RoPE append KV: invalid rotary table length");
		return NNMetalStatusError;
	}
	uint64_t tableRows = cosCount / params.halfHead;
	uint64_t capacity = kvPlanePairs / kvRowPairs;
	if ((uint64_t)params.tableOffset + (uint64_t)params.rows > tableRows ||
		(uint64_t)params.position + (uint64_t)params.rows > capacity) {
		nn_metal_set_error("metal: encode QKV RoPE append KV: position or table range out of bounds");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalAttentionMathOnce, nn_metal_initialize_attention_math);
	id<MTLComputePipelineState> pipeline = nnMetalAttentionMathPipelines[
		cacheFloat16 ? NNMetalTensorQKVRoPEAppendKVFloat16 : NNMetalTensorQKVRoPEAppendKVFloat32
	];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalAttentionMathError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode QKV RoPE append KV");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:packedRecord->value offset:0 atIndex:0];
		[encoder setBuffer:cosRecord->value offset:0 atIndex:1];
		[encoder setBuffer:sinRecord->value offset:0 atIndex:2];
		[encoder setBuffer:qDestRecord->value offset:0 atIndex:3];
		[encoder setBuffer:kvCacheRecord->value offset:0 atIndex:4];
		[encoder setBytes:&params length:sizeof(params) atIndex:5];
		MTLSize limits = [nnMetalDevice maxThreadsPerThreadgroup];
		NSUInteger maxTG = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
		NSUInteger tgX = MIN((NSUInteger)params.halfHead, MIN(maxTG, limits.width));
		NSUInteger tgY = MIN((NSUInteger)totalHeads, MIN(maxTG / tgX, limits.height));
		NSUInteger tgZ = MIN((NSUInteger)params.rows, MIN(maxTG / (tgX * tgY), limits.depth));
		[encoder dispatchThreads:MTLSizeMake(params.halfHead, totalHeads, params.rows)
			threadsPerThreadgroup:MTLSizeMake(tgX, tgY, tgZ)];
		nn_metal_scope_retain_buffer(scopeRecord, packedRecord);
		nn_metal_scope_retain_buffer(scopeRecord, cosRecord);
		nn_metal_scope_retain_buffer(scopeRecord, sinRecord);
		nn_metal_scope_retain_buffer(scopeRecord, qDestRecord);
		nn_metal_scope_retain_buffer(scopeRecord, kvCacheRecord);
	}
	return NNMetalStatusSuccess;
}

static int nn_metal_attention_math_valid(
	uint32_t operation, NNMetalBufferRecord *first, NNMetalBufferRecord *second,
	NNMetalBufferRecord *target, NNMetalBufferRecord *extra, const uint32_t params[6], uint32_t threads
) {
	if (params[0] == 0 || threads == 0 || first->bytes != target->bytes ||
		first->bytes % sizeof(float) != 0 || target->bytes / sizeof(float) > UINT32_MAX) {
		return 0;
	}
	uint64_t firstCount = first->bytes / sizeof(float);
	switch (operation) {
	case NNMetalTensorRMSNorm:
		return (uint64_t)threads * params[0] == firstCount && second->bytes == (uint64_t)params[0] * sizeof(float);
	case NNMetalTensorRMSNormFloat16:
	case NNMetalTensorRMSNormBFloat16:
		return (uint64_t)threads * params[0] == firstCount && second->bytes == (uint64_t)params[0] * sizeof(uint16_t);
	case NNMetalTensorRotatePairs: {
		uint64_t secondCount = second->bytes / sizeof(float);
		uint64_t rowPairs = (uint64_t)params[0] * params[1];
		return second->bytes % sizeof(float) == 0 && rowPairs > 0 && threads % rowPairs == 0 && threads * (uint64_t)2 == firstCount &&
			second->bytes == extra->bytes && secondCount <= UINT32_MAX &&
			secondCount % params[0] == 0 && (uint64_t)params[2] + threads / rowPairs <= secondCount / params[0];
	}
	case NNMetalTensorCausalAttention:
	case NNMetalTensorCausalAttentionFloat16: {
		uint64_t elemBytes = (operation == NNMetalTensorCausalAttentionFloat16) ? sizeof(uint16_t) : sizeof(float);
		uint64_t kvRow = (uint64_t)params[0] * params[2];
		return kvRow > 0 && params[1] > 0 && params[1] % params[2] == 0 &&
			threads % params[1] == 0 && (uint64_t)threads * params[0] == firstCount &&
			params[3] <= UINT32_MAX / 2 && second->bytes == 2 * (uint64_t)params[3] * elemBytes &&
			params[3] % kvRow == 0 && params[4] > 0 && params[4] <= params[3] / kvRow && params[5] <= params[4];
	}
	default:
		return 0;
	}
}

int nn_metal_scope_encode_attention_math(
	NNMetalScope scope, uint32_t operation, NNMetalBuffer first, NNMetalBuffer second,
	NNMetalBuffer target, NNMetalBuffer extra, NNMetalAttentionMathParams paramsValue, uint32_t threads
) {
	const uint32_t *params = paramsValue.values;
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *buffers[4] = {
		nn_metal_buffer_record(first), nn_metal_buffer_record(second),
		nn_metal_buffer_record(target), nn_metal_buffer_record(extra),
	};
	if (scopeRecord == NULL || scopeRecord->committed || operation >= NNMetalTensorGatherRowsFloat16ToFloat32 ||
		buffers[0] == NULL || buffers[1] == NULL || buffers[2] == NULL ||
		(buffers[3] != NULL) != (operation == NNMetalTensorRotatePairs) ||
		buffers[0] == buffers[2] || buffers[1] == buffers[2] || buffers[3] == buffers[2] ||
		!nn_metal_attention_math_valid(operation, buffers[0], buffers[1], buffers[2], buffers[3], params, threads)) {
		nn_metal_set_error("metal: encode attention math: invalid state, buffers or range");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalAttentionMathOnce, nn_metal_initialize_attention_math);
	NSUInteger pipelineIndex = operation;
	int useCausalTiled = 0;
	uint32_t causalQueryRows = 0;
	if (operation == NNMetalTensorCausalAttention ||
		operation == NNMetalTensorCausalAttentionFloat16) {
		causalQueryRows = threads / params[1];
		if (causalQueryRows >= 8u && params[0] <= 128u) {
			useCausalTiled = 1;
			if (params[0] <= 64u) {
				pipelineIndex = (operation == NNMetalTensorCausalAttentionFloat16)
					? NNMetalTensorCausalAttentionFloat16TiledD64
					: NNMetalTensorCausalAttentionTiledD64;
			} else {
				pipelineIndex = (operation == NNMetalTensorCausalAttentionFloat16)
					? NNMetalTensorCausalAttentionFloat16TiledD128
					: NNMetalTensorCausalAttentionTiledD128;
			}
		}
	}
	id<MTLComputePipelineState> pipeline = nnMetalAttentionMathPipelines[pipelineIndex];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalAttentionMathError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode attention math");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		for (NSUInteger index = 0; index < 4 && buffers[index] != NULL; index++) {
			[encoder setBuffer:buffers[index]->value offset:0 atIndex:index];
			nn_metal_scope_retain_buffer(scopeRecord, buffers[index]);
		}
		if (useCausalTiled) {
			uint32_t tiledParams[7] = {
				params[0], params[1], params[2], params[3], params[4], params[5], causalQueryRows
			};
			[encoder setBytes:tiledParams length:7 * sizeof(uint32_t) atIndex:4];
			NSUInteger qGroups = ((NSUInteger)causalQueryRows + 31) / 32;
			[encoder dispatchThreadgroups:MTLSizeMake((NSUInteger)params[1], qGroups, 1)
				threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
		} else {
			[encoder setBytes:params length:6 * sizeof(uint32_t) atIndex:4];
			if (operation == NNMetalTensorRMSNorm ||
				operation == NNMetalTensorRMSNormFloat16 ||
				operation == NNMetalTensorRMSNormBFloat16) {
				NSUInteger tgSize = 256;
				if (params[0] <= 32) {
					tgSize = 32;
				} else if (params[0] <= 64) {
					tgSize = 64;
				} else if (params[0] <= 128) {
					tgSize = 128;
				}
				tgSize = MIN(tgSize, [pipeline maxTotalThreadsPerThreadgroup]);
				[encoder dispatchThreadgroups:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
			} else if (operation == NNMetalTensorCausalAttention ||
				operation == NNMetalTensorCausalAttentionFloat16) {
				NSUInteger simdWidth = [pipeline threadExecutionWidth];
				if (simdWidth == 0) {
					simdWidth = 32;
				}
				uint64_t queryRows = (uint64_t)threads / params[1];
				uint64_t maxVisible = (uint64_t)params[5] + queryRows;
				if (maxVisible > params[4]) {
					maxVisible = params[4];
				}
				NSUInteger tgSize = simdWidth;
				if (params[0] <= 128) {
					if (maxVisible >= 256) {
						tgSize = simdWidth * 8;
					} else if (maxVisible >= 64) {
						tgSize = simdWidth * 4;
					}
				}
				NSUInteger maxThreads = [pipeline maxTotalThreadsPerThreadgroup];
				if (tgSize > maxThreads) {
					tgSize = (maxThreads / simdWidth) * simdWidth;
				}
				if (tgSize < simdWidth) {
					tgSize = simdWidth;
				}
				[encoder dispatchThreadgroups:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
			} else {
				NSUInteger threadWidth = MIN([pipeline threadExecutionWidth], [pipeline maxTotalThreadsPerThreadgroup]);
				[encoder dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
			}
		}
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_tensor_sdpa(
	NNMetalScope scope,
	NNMetalBuffer queries,
	NNMetalBuffer keys,
	NNMetalBuffer values,
	NNMetalBuffer mask,
	NNMetalBuffer result,
	NNMetalSDPAParams params,
	uint32_t isFloat16
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *qRecord = nn_metal_buffer_record(queries);
	NNMetalBufferRecord *kRecord = nn_metal_buffer_record(keys);
	NNMetalBufferRecord *vRecord = nn_metal_buffer_record(values);
	NNMetalBufferRecord *mRecord = nn_metal_buffer_record(mask);
	NNMetalBufferRecord *rRecord = nn_metal_buffer_record(result);

	if (scopeRecord == NULL || qRecord == NULL || kRecord == NULL || vRecord == NULL || rRecord == NULL) {
		nn_metal_set_error("metal: encode tensor sdpa: invalid handles");
		return NNMetalStatusError;
	}
	if (params.hasMask != 0u && mRecord == NULL) {
		nn_metal_set_error("metal: encode tensor sdpa: missing mask buffer");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed ||
		params.batch == 0 || params.heads == 0 || params.seqQ == 0 || params.seqK == 0 ||
		params.headDim == 0 || params.headDim > 256 || params.valueDim == 0 || params.valueDim > 256 ||
		qRecord == rRecord || kRecord == rRecord || vRecord == rRecord || (mRecord != NULL && mRecord == rRecord)) {
		nn_metal_set_error("metal: encode tensor sdpa: invalid state, alias or dimensions");
		return NNMetalStatusError;
	}
	uint64_t elemBytes = (isFloat16 != 0u) ? sizeof(uint16_t) : sizeof(float);
	uint64_t bh = (uint64_t)params.batch * (uint64_t)params.heads;
	uint64_t qBytes = bh * (uint64_t)params.seqQ * (uint64_t)params.headDim * elemBytes;
	uint64_t kBytes = bh * (uint64_t)params.seqK * (uint64_t)params.headDim * elemBytes;
	uint64_t vBytes = bh * (uint64_t)params.seqK * (uint64_t)params.valueDim * elemBytes;
	uint64_t rBytes = bh * (uint64_t)params.seqQ * (uint64_t)params.valueDim * elemBytes;
	if (qBytes != qRecord->bytes || kBytes != kRecord->bytes || vBytes != vRecord->bytes || rBytes != rRecord->bytes) {
		nn_metal_set_error("metal: encode tensor sdpa: buffer length mismatch");
		return NNMetalStatusError;
	}
	if (params.hasMask != 0u) {
		uint64_t maxMask =
			(uint64_t)(params.batch - 1u) * (uint64_t)params.maskStrides[0] +
			(uint64_t)(params.heads - 1u) * (uint64_t)params.maskStrides[1] +
			(uint64_t)(params.seqQ - 1u) * (uint64_t)params.maskStrides[2] +
			(uint64_t)(params.seqK - 1u) * (uint64_t)params.maskStrides[3];
		if (mRecord->bytes == 0 || (mRecord->bytes % elemBytes) != 0 || maxMask >= (mRecord->bytes / elemBytes)) {
			nn_metal_set_error("metal: encode tensor sdpa: mask strides exceed buffer length");
			return NNMetalStatusError;
		}
	}

	pthread_once(&nnMetalAttentionMathOnce, nn_metal_initialize_attention_math);
	int useTiledD64 = (params.seqQ >= 8 && params.headDim <= 64 && params.valueDim <= 64);
	int useTiledD128 = (!useTiledD64 && params.seqQ >= 8 && params.headDim <= 128 && params.valueDim <= 128);
	int useDecode = (!useTiledD64 && !useTiledD128 && params.seqK >= 64 && params.headDim <= 128 && params.valueDim <= 128);
	NSUInteger pipelineIndex = (isFloat16 != 0u) ? NNMetalTensorSDPAFloat16 : NNMetalTensorSDPA;
	if (useTiledD64) {
		pipelineIndex = (isFloat16 != 0u) ? NNMetalTensorSDPAFloat16TiledD64 : NNMetalTensorSDPATiledD64;
	} else if (useTiledD128) {
		pipelineIndex = (isFloat16 != 0u) ? NNMetalTensorSDPAFloat16TiledD128 : NNMetalTensorSDPATiledD128;
	} else if (useDecode) {
		pipelineIndex = (isFloat16 != 0u) ? NNMetalTensorSDPAFloat16Decode : NNMetalTensorSDPADecode;
	}
	id<MTLComputePipelineState> pipeline = nnMetalAttentionMathPipelines[pipelineIndex];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalAttentionMathError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		id<MTLComputeCommandEncoder> encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor sdpa");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:qRecord->value offset:0 atIndex:0];
		[encoder setBuffer:kRecord->value offset:0 atIndex:1];
		[encoder setBuffer:vRecord->value offset:0 atIndex:2];
		[encoder setBuffer:(mRecord != NULL ? mRecord->value : qRecord->value) offset:0 atIndex:3];
		[encoder setBuffer:rRecord->value offset:0 atIndex:4];
		[encoder setBytes:&params length:sizeof(params) atIndex:5];
		if (useTiledD64 || useTiledD128) {
			NSUInteger qGroups = ((NSUInteger)params.seqQ + 31) / 32;
			[encoder dispatchThreadgroups:MTLSizeMake(qGroups, (NSUInteger)bh, 1)
				threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
		} else if (useDecode) {
			NSUInteger numSG = (params.seqK >= 256) ? 8 : 4;
			NSUInteger tgSize = numSG * 32;
			NSUInteger maxThreads = [pipeline maxTotalThreadsPerThreadgroup];
			if (tgSize > maxThreads) {
				tgSize = (maxThreads / 32) * 32;
			}
			if (tgSize < 32) {
				tgSize = 32;
			}
			[encoder dispatchThreadgroups:MTLSizeMake(params.seqQ, (NSUInteger)bh, 1)
				threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
		} else {
			[encoder dispatchThreadgroups:MTLSizeMake(params.seqQ, (NSUInteger)bh, 1)
				threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
		}
		nn_metal_scope_retain_buffer(scopeRecord, qRecord);
		nn_metal_scope_retain_buffer(scopeRecord, kRecord);
		nn_metal_scope_retain_buffer(scopeRecord, vRecord);
		if (mRecord != NULL) {
			nn_metal_scope_retain_buffer(scopeRecord, mRecord);
		}
		nn_metal_scope_retain_buffer(scopeRecord, rRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_add_row_vector(
	NNMetalScope scope,
	NNMetalBuffer values,
	NNMetalBuffer rowVector,
	uint32_t rows,
	uint32_t cols
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *valuesRecord = nn_metal_buffer_record(values);
	NNMetalBufferRecord *rowVectorRecord = nn_metal_buffer_record(rowVector);
	id<MTLComputeCommandEncoder> encoder = nil;
	NSUInteger threadWidth = 0;
	NSUInteger groupCount = 0;
	uint64_t countValue = (uint64_t)rows * cols;
	uint32_t count = 0;

	if (scopeRecord == NULL || valuesRecord == NULL || rowVectorRecord == NULL) {
		nn_metal_set_error("metal: encode row-vector addition: nil handle");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || rows == 0 || cols == 0 || countValue > UINT32_MAX ||
		countValue * sizeof(float) != valuesRecord->bytes ||
		(uint64_t)cols * sizeof(float) != rowVectorRecord->bytes) {
		nn_metal_set_error("metal: encode row-vector addition: invalid state, dimensions, or buffer length");
		return NNMetalStatusError;
	}

	if (cols % 4u == 0u) {
		pthread_once(&nnMetalTensorBroadcastOnce, nn_metal_initialize_tensor_broadcast);
		id<MTLComputePipelineState> vecPipeline = nnMetalTensorBroadcastPipelines[NNMetalTensorAddRowVectorVec4];
		if (vecPipeline == nil) {
			nn_metal_set_error(nnMetalTensorBroadcastError);
			return NNMetalStatusError;
		}
		@autoreleasepool {
			encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode row-vector addition");
			if (encoder == nil) {
				return NNMetalStatusError;
			}
			NSUInteger maxThreads = MIN((NSUInteger)256, [vecPipeline maxTotalThreadsPerThreadgroup]);
			NSUInteger cols4 = (NSUInteger)(cols / 4u);
			NSUInteger tgX = MIN(cols4, maxThreads);
			NSUInteger tgY = MIN((NSUInteger)rows, MAX((NSUInteger)1, maxThreads / tgX));
			[encoder setComputePipelineState:vecPipeline];
			[encoder setBuffer:valuesRecord->value offset:0 atIndex:0];
			[encoder setBuffer:rowVectorRecord->value offset:0 atIndex:1];
			[encoder setBytes:&rows length:sizeof(rows) atIndex:2];
			[encoder setBytes:&cols length:sizeof(cols) atIndex:3];
			[encoder dispatchThreads:MTLSizeMake(cols4, rows, 1) threadsPerThreadgroup:MTLSizeMake(tgX, tgY, 1)];
			nn_metal_scope_retain_buffer(scopeRecord, valuesRecord);
			nn_metal_scope_retain_buffer(scopeRecord, rowVectorRecord);
		}
		return NNMetalStatusSuccess;
	}

	@autoreleasepool {
		count = (uint32_t)countValue;
		encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode row-vector addition");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		threadWidth = MIN((NSUInteger)256, [nnMetalAddRowVectorPipeline maxTotalThreadsPerThreadgroup]);
		groupCount = ((NSUInteger)count + threadWidth - 1) / threadWidth;
		[encoder setComputePipelineState:nnMetalAddRowVectorPipeline];
		[encoder setBuffer:valuesRecord->value offset:0 atIndex:0];
		[encoder setBuffer:rowVectorRecord->value offset:0 atIndex:1];
		[encoder setBytes:&count length:sizeof(count) atIndex:2];
		[encoder setBytes:&cols length:sizeof(cols) atIndex:3];
		[encoder dispatchThreadgroups:MTLSizeMake(groupCount, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, valuesRecord);
		nn_metal_scope_retain_buffer(scopeRecord, rowVectorRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_add_row_vector_f16(
	NNMetalScope scope,
	NNMetalBuffer values,
	NNMetalBuffer rowVector,
	uint32_t rows,
	uint32_t cols
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *valuesRecord = nn_metal_buffer_record(values);
	NNMetalBufferRecord *rowVectorRecord = nn_metal_buffer_record(rowVector);
	id<MTLComputeCommandEncoder> encoder = nil;
	NSUInteger threadWidth = 0;
	NSUInteger groupCount = 0;
	uint64_t countValue = (uint64_t)rows * cols;
	uint32_t count = 0;

	if (scopeRecord == NULL || valuesRecord == NULL || rowVectorRecord == NULL) {
		nn_metal_set_error("metal: encode row-vector addition f16: nil handle");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || rows == 0 || cols == 0 || countValue > UINT32_MAX ||
		countValue * sizeof(uint16_t) != valuesRecord->bytes ||
		(uint64_t)cols * sizeof(uint16_t) != rowVectorRecord->bytes) {
		nn_metal_set_error("metal: encode row-vector addition f16: invalid state, dimensions, or buffer length");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorBroadcastOnce, nn_metal_initialize_tensor_broadcast);
	int useVec4 = (cols % 4u == 0u);
	id<MTLComputePipelineState> pipeline = nnMetalTensorBroadcastPipelines[
		useVec4 ? NNMetalTensorAddRowVectorF16Vec4 : NNMetalTensorAddRowVectorF16
	];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorBroadcastError);
		return NNMetalStatusError;
	}

	@autoreleasepool {
		count = (uint32_t)countValue;
		encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode row-vector addition f16");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		if (useVec4) {
			NSUInteger maxThreads = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
			NSUInteger cols4 = (NSUInteger)(cols / 4u);
			NSUInteger tgX = MIN(cols4, maxThreads);
			NSUInteger tgY = MIN((NSUInteger)rows, MAX((NSUInteger)1, maxThreads / tgX));
			[encoder setComputePipelineState:pipeline];
			[encoder setBuffer:valuesRecord->value offset:0 atIndex:0];
			[encoder setBuffer:rowVectorRecord->value offset:0 atIndex:1];
			[encoder setBytes:&rows length:sizeof(rows) atIndex:2];
			[encoder setBytes:&cols length:sizeof(cols) atIndex:3];
			[encoder dispatchThreads:MTLSizeMake(cols4, rows, 1) threadsPerThreadgroup:MTLSizeMake(tgX, tgY, 1)];
		} else {
			threadWidth = MIN((NSUInteger)256, [pipeline maxTotalThreadsPerThreadgroup]);
			groupCount = ((NSUInteger)count + threadWidth - 1) / threadWidth;
			[encoder setComputePipelineState:pipeline];
			[encoder setBuffer:valuesRecord->value offset:0 atIndex:0];
			[encoder setBuffer:rowVectorRecord->value offset:0 atIndex:1];
			[encoder setBytes:&count length:sizeof(count) atIndex:2];
			[encoder setBytes:&cols length:sizeof(cols) atIndex:3];
			[encoder dispatchThreadgroups:MTLSizeMake(groupCount, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		}
		nn_metal_scope_retain_buffer(scopeRecord, valuesRecord);
		nn_metal_scope_retain_buffer(scopeRecord, rowVectorRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_add_scaled(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	float scale,
	uint32_t count
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *leftRecord = nn_metal_buffer_record(left);
	NNMetalBufferRecord *rightRecord = nn_metal_buffer_record(right);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	id<MTLComputeCommandEncoder> encoder = nil;
	NSUInteger threadWidth = 0;
	NSUInteger groupCount = 0;
	uint64_t bytes = (uint64_t)count * sizeof(float);

	if (scopeRecord == NULL || leftRecord == NULL || rightRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode scaled addition: nil handle");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || count == 0 || bytes != leftRecord->bytes ||
		bytes != rightRecord->bytes || bytes != resultRecord->bytes) {
		nn_metal_set_error("metal: encode scaled addition: invalid state, element count, or buffer length");
		return NNMetalStatusError;
	}

	@autoreleasepool {
		encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode scaled addition");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		threadWidth = MIN((NSUInteger)256, [nnMetalAddScaledPipeline maxTotalThreadsPerThreadgroup]);
		groupCount = ((NSUInteger)count + threadWidth - 1) / threadWidth;
		[encoder setComputePipelineState:nnMetalAddScaledPipeline];
		[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
		[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
		[encoder setBytes:&scale length:sizeof(scale) atIndex:3];
		[encoder setBytes:&count length:sizeof(count) atIndex:4];
		[encoder dispatchThreadgroups:MTLSizeMake(groupCount, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, leftRecord);
		nn_metal_scope_retain_buffer(scopeRecord, rightRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_relu(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	uint32_t count
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	id<MTLComputeCommandEncoder> encoder = nil;
	NSUInteger threadWidth = 0;
	NSUInteger groupCount = 0;
	uint64_t bytes = (uint64_t)count * sizeof(float);

	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode ReLU: nil handle");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || count == 0 || bytes != inputRecord->bytes || bytes != resultRecord->bytes) {
		nn_metal_set_error("metal: encode ReLU: invalid state, element count, or buffer length");
		return NNMetalStatusError;
	}

	@autoreleasepool {
		encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode ReLU");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		threadWidth = MIN((NSUInteger)256, [nnMetalReLUPipeline maxTotalThreadsPerThreadgroup]);
		groupCount = ((NSUInteger)count + threadWidth - 1) / threadWidth;
		[encoder setComputePipelineState:nnMetalReLUPipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		[encoder setBytes:&count length:sizeof(count) atIndex:2];
		[encoder dispatchThreadgroups:MTLSizeMake(groupCount, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_relu_backward(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer outputGradient,
	NNMetalBuffer result,
	uint32_t count
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *outputGradientRecord = nn_metal_buffer_record(outputGradient);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	id<MTLComputeCommandEncoder> encoder = nil;
	NSUInteger threadWidth = 0;
	NSUInteger groupCount = 0;
	uint64_t bytes = (uint64_t)count * sizeof(float);

	if (scopeRecord == NULL || inputRecord == NULL || outputGradientRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode ReLU backward: nil handle");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || count == 0 || bytes != inputRecord->bytes ||
		bytes != outputGradientRecord->bytes || bytes != resultRecord->bytes) {
		nn_metal_set_error("metal: encode ReLU backward: invalid state, element count, or buffer length");
		return NNMetalStatusError;
	}

	@autoreleasepool {
		encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode ReLU backward");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		threadWidth = MIN((NSUInteger)256, [nnMetalReLUBackwardPipeline maxTotalThreadsPerThreadgroup]);
		groupCount = ((NSUInteger)count + threadWidth - 1) / threadWidth;
		[encoder setComputePipelineState:nnMetalReLUBackwardPipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:outputGradientRecord->value offset:0 atIndex:1];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
		[encoder setBytes:&count length:sizeof(count) atIndex:3];
		[encoder dispatchThreadgroups:MTLSizeMake(groupCount, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, outputGradientRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_softmax_rows(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	uint32_t rows,
	uint32_t cols
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	id<MTLComputeCommandEncoder> encoder = nil;
	NSUInteger threadWidth = 0;
	NSUInteger groupCount = 0;
	uint64_t count = (uint64_t)rows * cols;
	uint64_t bytes = count * sizeof(float);

	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode Softmax: nil handle");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || rows == 0 || cols == 0 || count > UINT32_MAX ||
		bytes != inputRecord->bytes || bytes != resultRecord->bytes) {
		nn_metal_set_error("metal: encode Softmax: invalid state, dimensions, or buffer length");
		return NNMetalStatusError;
	}

	@autoreleasepool {
		encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode Softmax");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		threadWidth = MIN((NSUInteger)256, [nnMetalSoftmaxRowsPipeline maxTotalThreadsPerThreadgroup]);
		groupCount = ((NSUInteger)rows + threadWidth - 1) / threadWidth;
		[encoder setComputePipelineState:nnMetalSoftmaxRowsPipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		[encoder setBytes:&rows length:sizeof(rows) atIndex:2];
		[encoder setBytes:&cols length:sizeof(cols) atIndex:3];
		[encoder dispatchThreadgroups:MTLSizeMake(groupCount, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_softmax_rows_backward(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer outputGradient,
	NNMetalBuffer result,
	uint32_t rows,
	uint32_t cols
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *outputGradientRecord = nn_metal_buffer_record(outputGradient);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	id<MTLComputeCommandEncoder> encoder = nil;
	NSUInteger threadWidth = 0;
	NSUInteger groupCount = 0;
	uint64_t count = (uint64_t)rows * cols;
	uint64_t bytes = count * sizeof(float);

	if (scopeRecord == NULL || inputRecord == NULL || outputGradientRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode Softmax backward: nil handle");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || rows == 0 || cols == 0 || count > UINT32_MAX ||
		bytes != inputRecord->bytes || bytes != outputGradientRecord->bytes ||
		bytes != resultRecord->bytes) {
		nn_metal_set_error("metal: encode Softmax backward: invalid state, dimensions, or buffer length");
		return NNMetalStatusError;
	}

	@autoreleasepool {
		encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode Softmax backward");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		threadWidth = MIN((NSUInteger)256, [nnMetalSoftmaxRowsBackwardPipeline maxTotalThreadsPerThreadgroup]);
		groupCount = ((NSUInteger)rows + threadWidth - 1) / threadWidth;
		[encoder setComputePipelineState:nnMetalSoftmaxRowsBackwardPipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:outputGradientRecord->value offset:0 atIndex:1];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
		[encoder setBytes:&rows length:sizeof(rows) atIndex:3];
		[encoder setBytes:&cols length:sizeof(cols) atIndex:4];
		[encoder dispatchThreadgroups:MTLSizeMake(groupCount, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, outputGradientRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_column_sums(
	NNMetalScope scope,
	NNMetalBuffer input,
	NNMetalBuffer result,
	uint32_t rows,
	uint32_t cols,
	uint32_t accumulate
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *inputRecord = nn_metal_buffer_record(input);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	id<MTLComputeCommandEncoder> encoder = nil;
	NSUInteger threadWidth = 0;
	NSUInteger groupCount = 0;
	uint64_t inputBytes = (uint64_t)rows * cols * sizeof(float);
	uint64_t resultBytes = (uint64_t)cols * sizeof(float);

	if (scopeRecord == NULL || inputRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode column sums: nil handle");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || rows == 0 || cols == 0 || accumulate > 1 ||
		inputBytes != inputRecord->bytes || resultBytes != resultRecord->bytes) {
		nn_metal_set_error("metal: encode column sums: invalid state, dimensions, or buffer length");
		return NNMetalStatusError;
	}

	@autoreleasepool {
		encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode column sums");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		threadWidth = MIN((NSUInteger)256, [nnMetalColumnSumsPipeline maxTotalThreadsPerThreadgroup]);
		groupCount = ((NSUInteger)cols + threadWidth - 1) / threadWidth;
		[encoder setComputePipelineState:nnMetalColumnSumsPipeline];
		[encoder setBuffer:inputRecord->value offset:0 atIndex:0];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:1];
		[encoder setBytes:&rows length:sizeof(rows) atIndex:2];
		[encoder setBytes:&cols length:sizeof(cols) atIndex:3];
		[encoder setBytes:&accumulate length:sizeof(accumulate) atIndex:4];
		[encoder dispatchThreadgroups:MTLSizeMake(groupCount, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, inputRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_categorical_cross_entropy(
	NNMetalScope scope,
	NNMetalBuffer predictions,
	NNMetalBuffer targets,
	NNMetalBuffer result,
	uint32_t rows,
	uint32_t cols,
	float epsilon
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *predictionRecord = nn_metal_buffer_record(predictions);
	NNMetalBufferRecord *targetRecord = nn_metal_buffer_record(targets);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	id<MTLComputeCommandEncoder> encoder = nil;
	uint64_t valueBytes = (uint64_t)rows * cols * sizeof(float);

	if (scopeRecord == NULL || predictionRecord == NULL ||
		targetRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode categorical cross entropy: nil handle");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || rows == 0 || cols == 0 ||
		!(epsilon > 0.0f && epsilon < 0.5f) ||
		valueBytes != predictionRecord->bytes ||
		valueBytes != targetRecord->bytes ||
		5 * sizeof(float) != resultRecord->bytes) {
		nn_metal_set_error("metal: encode categorical cross entropy: invalid state, dimensions, epsilon, or buffer length");
		return NNMetalStatusError;
	}

	@autoreleasepool {
		encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode categorical cross entropy");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		[encoder setComputePipelineState:nnMetalCategoricalCrossEntropyPipeline];
		[encoder setBuffer:predictionRecord->value offset:0 atIndex:0];
		[encoder setBuffer:targetRecord->value offset:0 atIndex:1];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
		[encoder setBytes:&rows length:sizeof(rows) atIndex:3];
		[encoder setBytes:&cols length:sizeof(cols) atIndex:4];
		[encoder setBytes:&epsilon length:sizeof(epsilon) atIndex:5];
		[encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, predictionRecord);
		nn_metal_scope_retain_buffer(scopeRecord, targetRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_categorical_cross_entropy_gradient(
	NNMetalScope scope,
	NNMetalBuffer predictions,
	NNMetalBuffer targets,
	NNMetalBuffer result,
	uint32_t rows,
	uint32_t cols,
	float epsilon
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *predictionRecord = nn_metal_buffer_record(predictions);
	NNMetalBufferRecord *targetRecord = nn_metal_buffer_record(targets);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	id<MTLComputeCommandEncoder> encoder = nil;
	NSUInteger threadWidth = 0;
	NSUInteger groupCount = 0;
	uint64_t countValue = (uint64_t)rows * cols;
	uint64_t bytes = countValue * sizeof(float);
	uint32_t count = 0;

	if (scopeRecord == NULL || predictionRecord == NULL ||
		targetRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode categorical cross entropy gradient: nil handle");
		return NNMetalStatusError;
	}
	if (scopeRecord->committed || rows == 0 || cols == 0 ||
		countValue > UINT32_MAX ||
		!(epsilon > 0.0f && epsilon < 0.5f) ||
		bytes != predictionRecord->bytes ||
		bytes != targetRecord->bytes ||
		bytes != resultRecord->bytes) {
		nn_metal_set_error("metal: encode categorical cross entropy gradient: invalid state, dimensions, epsilon, or buffer length");
		return NNMetalStatusError;
	}

	@autoreleasepool {
		count = (uint32_t)countValue;
		encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode categorical cross entropy gradient");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		threadWidth = MIN(
			(NSUInteger)256,
			[nnMetalCategoricalCrossEntropyGradientPipeline maxTotalThreadsPerThreadgroup]
		);
		groupCount = ((NSUInteger)count + threadWidth - 1) / threadWidth;
		[encoder setComputePipelineState:nnMetalCategoricalCrossEntropyGradientPipeline];
		[encoder setBuffer:predictionRecord->value offset:0 atIndex:0];
		[encoder setBuffer:targetRecord->value offset:0 atIndex:1];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
		[encoder setBytes:&count length:sizeof(count) atIndex:3];
		[encoder setBytes:&rows length:sizeof(rows) atIndex:4];
		[encoder setBytes:&epsilon length:sizeof(epsilon) atIndex:5];
		[encoder dispatchThreadgroups:MTLSizeMake(groupCount, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, 1, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, predictionRecord);
		nn_metal_scope_retain_buffer(scopeRecord, targetRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_matmul(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	NNMetalMatMulDimensions dimensions,
	int tensorPipeline
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *leftRecord = nn_metal_buffer_record(left);
	NNMetalBufferRecord *rightRecord = nn_metal_buffer_record(right);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	id<MTLComputePipelineState> pipeline = nnMetalMatMulPipeline;
	id<MTLComputeCommandEncoder> encoder = nil;
	NSUInteger threadWidth = 16;
	NSUInteger threadHeight = 16;
	NSUInteger groupWidth = 0;
	NSUInteger groupHeight = 0;
	uint64_t leftBytes = 0;
	uint64_t rightBytes = 0;
	uint64_t resultBytes = 0;

	if (scopeRecord == NULL || leftRecord == NULL || rightRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode matrix multiplication: nil handle");
		return NNMetalStatusError;
	}
	leftBytes = (uint64_t)dimensions.leftRows * dimensions.leftCols * sizeof(float);
	rightBytes = (uint64_t)dimensions.rightRows * dimensions.rightCols * sizeof(float);
	resultBytes = (uint64_t)dimensions.resultRows * dimensions.resultCols * sizeof(float);
	if (scopeRecord->committed || dimensions.variant > 2 ||
		leftBytes != leftRecord->bytes || rightBytes != rightRecord->bytes || resultBytes != resultRecord->bytes) {
		nn_metal_set_error("metal: encode matrix multiplication: invalid state, dimensions, or buffer length");
		return NNMetalStatusError;
	}
	if (tensorPipeline) {
		int useRowRT = (dimensions.resultRows == 1 && dimensions.variant == 2);
		int useTiled = (!useRowRT &&
			(dimensions.variant == 0 || dimensions.variant == 2) &&
			dimensions.resultCols >= 8 &&
			dimensions.leftCols >= 8 &&
			dimensions.resultRows >= 4);
		NSUInteger pipelineIndex = NNMetalMatMulF32Fallback;

		pthread_once(&nnMetalTensorMatMulOnce, nn_metal_initialize_tensor_matmul);
		if (useRowRT) {
			pipelineIndex = NNMetalMatMulF32RowRT;
		} else if (useTiled) {
			pipelineIndex = (dimensions.variant == 2) ? NNMetalMatMulF32TiledNT : NNMetalMatMulF32TiledNN;
		}
		pipeline = nnMetalTensorMatMulPipelines[pipelineIndex];
		if (pipeline == nil) {
			nn_metal_set_error(nnMetalTensorMatMulError);
			return NNMetalStatusError;
		}

		MTLSize limits = [nnMetalDevice maxThreadsPerThreadgroup];
		if (useRowRT) {
			NSUInteger threads = 128;
			if (threads > limits.width || threads > [pipeline maxTotalThreadsPerThreadgroup]) {
				nn_metal_set_error("metal: encode tensor row matmul: threadgroup size exceeds Metal limits");
				return NNMetalStatusError;
			}
			@autoreleasepool {
				encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor row matmul");
				if (encoder == nil) {
					return NNMetalStatusError;
				}
				NSUInteger groups = ((NSUInteger)dimensions.resultCols + 7) / 8;
				[encoder setComputePipelineState:pipeline];
				[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
				[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
				[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
				[encoder setBytes:&dimensions length:sizeof(dimensions) atIndex:3];
				[encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
				nn_metal_scope_retain_buffer(scopeRecord, leftRecord);
				nn_metal_scope_retain_buffer(scopeRecord, rightRecord);
				nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
			}
			return NNMetalStatusSuccess;
		}

		if (useTiled) {
			NSUInteger threads = 128;
			if (threads > limits.width || threads > [pipeline maxTotalThreadsPerThreadgroup]) {
				nn_metal_set_error("metal: encode tensor tiled matmul: threadgroup size exceeds Metal limits");
				return NNMetalStatusError;
			}
			@autoreleasepool {
				encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode tensor tiled matmul");
				if (encoder == nil) {
					return NNMetalStatusError;
				}
				groupWidth = ((NSUInteger)dimensions.resultCols + 63) / 64;
				groupHeight = ((NSUInteger)dimensions.resultRows + 31) / 32;
				[encoder setComputePipelineState:pipeline];
				[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
				[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
				[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
				[encoder setBytes:&dimensions length:sizeof(dimensions) atIndex:3];
				[encoder dispatchThreadgroups:MTLSizeMake(groupWidth, groupHeight, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
				nn_metal_scope_retain_buffer(scopeRecord, leftRecord);
				nn_metal_scope_retain_buffer(scopeRecord, rightRecord);
				nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
			}
			return NNMetalStatusSuccess;
		}

		if (threadWidth > limits.width || threadHeight > limits.height ||
			threadWidth * threadHeight > [pipeline maxTotalThreadsPerThreadgroup]) {
			nn_metal_set_error("metal: encode tensor matmul: threadgroup size exceeds Metal limits");
			return NNMetalStatusError;
		}
	}

	@autoreleasepool {
		encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode matrix multiplication");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		groupWidth = ((NSUInteger)dimensions.resultCols + threadWidth - 1) / threadWidth;
		groupHeight = ((NSUInteger)dimensions.resultRows + threadHeight - 1) / threadHeight;
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
		[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
		[encoder setBytes:&dimensions length:sizeof(dimensions) atIndex:3];
		[encoder dispatchThreadgroups:MTLSizeMake(groupWidth, groupHeight, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, threadHeight, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, leftRecord);
		nn_metal_scope_retain_buffer(scopeRecord, rightRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_matmul_mixed(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	NNMetalMatMulDimensions dimensions,
	uint32_t weightDType
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *leftRecord = nn_metal_buffer_record(left);
	NNMetalBufferRecord *rightRecord = nn_metal_buffer_record(right);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	id<MTLComputePipelineState> pipeline = nil;
	id<MTLComputeCommandEncoder> encoder = nil;
	uint64_t leftBytes = 0;
	uint64_t rightBytes = 0;
	uint64_t resultBytes = 0;
	int useRowRT = 0;
	int useTiled = 0;
	NSUInteger pipelineIndex = 0;

	if (scopeRecord == NULL || leftRecord == NULL || rightRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode mixed matrix multiplication: nil handle");
		return NNMetalStatusError;
	}
	leftBytes = (uint64_t)dimensions.leftRows * dimensions.leftCols * sizeof(float);
	rightBytes = (uint64_t)dimensions.rightRows * dimensions.rightCols * sizeof(uint16_t);
	resultBytes = (uint64_t)dimensions.resultRows * dimensions.resultCols * sizeof(float);
	if (scopeRecord->committed ||
		(dimensions.variant != 0 && dimensions.variant != 2) ||
		(weightDType != NNMetalWeightFloat16 && weightDType != NNMetalWeightBFloat16) ||
		leftBytes == 0 || rightBytes == 0 || resultBytes == 0 ||
		leftBytes != leftRecord->bytes || rightBytes != rightRecord->bytes || resultBytes != resultRecord->bytes) {
		nn_metal_set_error("metal: encode mixed matrix multiplication: invalid state, dimensions, dtype, or buffer length");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorMatMulMixedOnce, nn_metal_initialize_tensor_matmul_mixed);
	useRowRT = (dimensions.resultRows == 1 && dimensions.variant == 2);
	useTiled = (!useRowRT &&
		dimensions.resultCols >= 8 &&
		dimensions.leftCols >= 8 &&
		(dimensions.variant == 0 ? dimensions.resultRows >= 4 : dimensions.resultRows >= 8));
	if (weightDType == NNMetalWeightFloat16) {
		if (useRowRT) {
			pipelineIndex = NNMetalMatMulMixedF16RowRT;
		} else if (useTiled) {
			pipelineIndex = (dimensions.variant == 2) ? NNMetalMatMulMixedF16TiledNT : NNMetalMatMulMixedF16TiledNN;
		} else {
			pipelineIndex = NNMetalMatMulMixedF16;
		}
	} else {
		if (useRowRT) {
			pipelineIndex = NNMetalMatMulMixedBF16RowRT;
		} else if (useTiled) {
			pipelineIndex = (dimensions.variant == 2) ? NNMetalMatMulMixedBF16TiledNT : NNMetalMatMulMixedBF16TiledNN;
		} else {
			pipelineIndex = NNMetalMatMulMixedBF16;
		}
	}
	pipeline = nnMetalTensorMatMulMixedPipelines[pipelineIndex];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorMatMulMixedError);
		return NNMetalStatusError;
	}

	MTLSize limits = [nnMetalDevice maxThreadsPerThreadgroup];
	if (useRowRT) {
		NSUInteger threads = 128;
		if (threads > limits.width || threads > [pipeline maxTotalThreadsPerThreadgroup]) {
			nn_metal_set_error("metal: encode mixed row matmul: threadgroup size exceeds Metal limits");
			return NNMetalStatusError;
		}
		@autoreleasepool {
			encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode mixed row matmul");
			if (encoder == nil) {
				return NNMetalStatusError;
			}
			NSUInteger groups = ((NSUInteger)dimensions.resultCols + 7) / 8;
			[encoder setComputePipelineState:pipeline];
			[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
			[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
			[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
			[encoder setBytes:&dimensions length:sizeof(dimensions) atIndex:3];
			[encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
			nn_metal_scope_retain_buffer(scopeRecord, leftRecord);
			nn_metal_scope_retain_buffer(scopeRecord, rightRecord);
			nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
		}
		return NNMetalStatusSuccess;
	}

	if (useTiled) {
		NSUInteger threads = 128;
		if (threads > limits.width || threads > [pipeline maxTotalThreadsPerThreadgroup]) {
			nn_metal_set_error("metal: encode mixed tiled matmul: threadgroup size exceeds Metal limits");
			return NNMetalStatusError;
		}
		@autoreleasepool {
			encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode mixed tiled matmul");
			if (encoder == nil) {
				return NNMetalStatusError;
			}
			NSUInteger groupWidth = ((NSUInteger)dimensions.resultCols + 63) / 64;
			NSUInteger groupHeight = ((NSUInteger)dimensions.resultRows + 31) / 32;
			[encoder setComputePipelineState:pipeline];
			[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
			[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
			[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
			[encoder setBytes:&dimensions length:sizeof(dimensions) atIndex:3];
			[encoder dispatchThreadgroups:MTLSizeMake(groupWidth, groupHeight, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
			nn_metal_scope_retain_buffer(scopeRecord, leftRecord);
			nn_metal_scope_retain_buffer(scopeRecord, rightRecord);
			nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
		}
		return NNMetalStatusSuccess;
	}

	NSUInteger threadWidth = 16;
	NSUInteger threadHeight = 16;
	if (threadWidth > limits.width || threadHeight > limits.height ||
		threadWidth * threadHeight > [pipeline maxTotalThreadsPerThreadgroup]) {
		nn_metal_set_error("metal: encode mixed matmul: threadgroup size exceeds Metal limits");
		return NNMetalStatusError;
	}
	@autoreleasepool {
		encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode mixed matmul");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		NSUInteger groupWidth = ((NSUInteger)dimensions.resultCols + threadWidth - 1) / threadWidth;
		NSUInteger groupHeight = ((NSUInteger)dimensions.resultRows + threadHeight - 1) / threadHeight;
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
		[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
		[encoder setBytes:&dimensions length:sizeof(dimensions) atIndex:3];
		[encoder dispatchThreadgroups:MTLSizeMake(groupWidth, groupHeight, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, threadHeight, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, leftRecord);
		nn_metal_scope_retain_buffer(scopeRecord, rightRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_matmul_f16_act(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	NNMetalMatMulDimensions dimensions,
	uint32_t outFloat32
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *leftRecord = nn_metal_buffer_record(left);
	NNMetalBufferRecord *rightRecord = nn_metal_buffer_record(right);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	id<MTLComputePipelineState> pipeline = nil;
	id<MTLComputeCommandEncoder> encoder = nil;
	uint64_t leftBytes = 0;
	uint64_t rightBytes = 0;
	uint64_t resultBytes = 0;
	int useRowRT = 0;
	int useSmallMNT = 0;
	int useSmallMTiled = 0;
	int useTiled = 0;
	NSUInteger pipelineIndex = 0;

	if (scopeRecord == NULL || leftRecord == NULL || rightRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode f16 act matmul: nil handle");
		return NNMetalStatusError;
	}
	leftBytes = (uint64_t)dimensions.leftRows * dimensions.leftCols * sizeof(uint16_t);
	rightBytes = (uint64_t)dimensions.rightRows * dimensions.rightCols * sizeof(uint16_t);
	resultBytes = (uint64_t)dimensions.resultRows * dimensions.resultCols * ((outFloat32 != 0u) ? sizeof(float) : sizeof(uint16_t));
	if (scopeRecord->committed ||
		(dimensions.variant != 0 && dimensions.variant != 2) ||
		leftBytes == 0 || rightBytes == 0 || resultBytes == 0 ||
		leftBytes != leftRecord->bytes || rightBytes != rightRecord->bytes || resultBytes != resultRecord->bytes) {
		nn_metal_set_error("metal: encode f16 act matmul: invalid state, dimensions, or buffer length");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorMatMulMixedOnce, nn_metal_initialize_tensor_matmul_mixed);
	useRowRT = (dimensions.resultRows == 1 && dimensions.variant == 2);
	useSmallMNT = (!useRowRT &&
		dimensions.variant == 2 &&
		dimensions.resultRows >= 2 &&
		dimensions.resultRows <= 8 &&
		dimensions.leftCols >= 8);
	useSmallMTiled = (!useRowRT && !useSmallMNT &&
		dimensions.resultRows >= 2 &&
		dimensions.resultRows <= 16 &&
		dimensions.resultCols >= 8 &&
		dimensions.leftCols >= 8);
	useTiled = (!useRowRT && !useSmallMNT && !useSmallMTiled &&
		dimensions.resultCols >= 8 &&
		dimensions.leftCols >= 8 &&
		dimensions.resultRows > 16);
	if (useRowRT) {
		pipelineIndex = (outFloat32 != 0u) ? NNMetalMatMulF16ActRowRTF32 : NNMetalMatMulF16ActRowRT;
	} else if (useSmallMNT) {
		pipelineIndex = (outFloat32 != 0u) ? NNMetalMatMulF16ActSmallMNTF32 : NNMetalMatMulF16ActSmallMNT;
	} else if (useSmallMTiled) {
		if (outFloat32 != 0u) {
			pipelineIndex = (dimensions.variant == 2) ? NNMetalMatMulF16ActSmallMTiledNTF32 : NNMetalMatMulF16ActSmallMTiledNNF32;
		} else {
			pipelineIndex = (dimensions.variant == 2) ? NNMetalMatMulF16ActSmallMTiledNT : NNMetalMatMulF16ActSmallMTiledNN;
		}
	} else if (useTiled) {
		if (outFloat32 != 0u) {
			pipelineIndex = (dimensions.variant == 2) ? NNMetalMatMulF16ActTiledNTF32 : NNMetalMatMulF16ActTiledNNF32;
		} else {
			pipelineIndex = (dimensions.variant == 2) ? NNMetalMatMulF16ActTiledNT : NNMetalMatMulF16ActTiledNN;
		}
	} else {
		pipelineIndex = (outFloat32 != 0u) ? NNMetalMatMulF16ActF32 : NNMetalMatMulF16Act;
	}
	pipeline = nnMetalTensorMatMulMixedPipelines[pipelineIndex];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorMatMulMixedError);
		return NNMetalStatusError;
	}

	MTLSize limits = [nnMetalDevice maxThreadsPerThreadgroup];
	if (useRowRT) {
		NSUInteger threads = 128;
		if (threads > limits.width || threads > [pipeline maxTotalThreadsPerThreadgroup]) {
			nn_metal_set_error("metal: encode f16 act row matmul: threadgroup size exceeds Metal limits");
			return NNMetalStatusError;
		}
		@autoreleasepool {
			encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode f16 act row matmul");
			if (encoder == nil) {
				return NNMetalStatusError;
			}
			NSUInteger groups = ((NSUInteger)dimensions.resultCols + 7) / 8;
			[encoder setComputePipelineState:pipeline];
			[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
			[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
			[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
			[encoder setBytes:&dimensions length:sizeof(dimensions) atIndex:3];
			[encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
			nn_metal_scope_retain_buffer(scopeRecord, leftRecord);
			nn_metal_scope_retain_buffer(scopeRecord, rightRecord);
			nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
		}
		return NNMetalStatusSuccess;
	}

	if (useSmallMNT) {
		NSUInteger threads = 128;
		if (threads > limits.width || threads > [pipeline maxTotalThreadsPerThreadgroup]) {
			nn_metal_set_error("metal: encode f16 act small-M NT matmul: threadgroup size exceeds Metal limits");
			return NNMetalStatusError;
		}
		@autoreleasepool {
			encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode f16 act small-M NT matmul");
			if (encoder == nil) {
				return NNMetalStatusError;
			}
			NSUInteger groupWidth = ((NSUInteger)dimensions.resultCols + 3) / 4;
			[encoder setComputePipelineState:pipeline];
			[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
			[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
			[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
			[encoder setBytes:&dimensions length:sizeof(dimensions) atIndex:3];
			[encoder dispatchThreadgroups:MTLSizeMake(groupWidth, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
			nn_metal_scope_retain_buffer(scopeRecord, leftRecord);
			nn_metal_scope_retain_buffer(scopeRecord, rightRecord);
			nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
		}
		return NNMetalStatusSuccess;
	}

	if (useSmallMTiled) {
		NSUInteger threads = 64;
		if (threads > limits.width || threads > [pipeline maxTotalThreadsPerThreadgroup]) {
			nn_metal_set_error("metal: encode f16 act small-M tiled matmul: threadgroup size exceeds Metal limits");
			return NNMetalStatusError;
		}
		@autoreleasepool {
			encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode f16 act small-M tiled matmul");
			if (encoder == nil) {
				return NNMetalStatusError;
			}
			NSUInteger groupWidth = ((NSUInteger)dimensions.resultCols + 15) / 16;
			NSUInteger groupHeight = ((NSUInteger)dimensions.resultRows + 15) / 16;
			[encoder setComputePipelineState:pipeline];
			[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
			[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
			[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
			[encoder setBytes:&dimensions length:sizeof(dimensions) atIndex:3];
			[encoder dispatchThreadgroups:MTLSizeMake(groupWidth, groupHeight, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
			nn_metal_scope_retain_buffer(scopeRecord, leftRecord);
			nn_metal_scope_retain_buffer(scopeRecord, rightRecord);
			nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
		}
		return NNMetalStatusSuccess;
	}

	if (useTiled) {
		NSUInteger threads = 128;
		if (threads > limits.width || threads > [pipeline maxTotalThreadsPerThreadgroup]) {
			nn_metal_set_error("metal: encode f16 act tiled matmul: threadgroup size exceeds Metal limits");
			return NNMetalStatusError;
		}
		@autoreleasepool {
			encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode f16 act tiled matmul");
			if (encoder == nil) {
				return NNMetalStatusError;
			}
			NSUInteger groupWidth = ((NSUInteger)dimensions.resultCols + 63) / 64;
			NSUInteger groupHeight = ((NSUInteger)dimensions.resultRows + 63) / 64;
			[encoder setComputePipelineState:pipeline];
			[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
			[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
			[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
			[encoder setBytes:&dimensions length:sizeof(dimensions) atIndex:3];
			[encoder dispatchThreadgroups:MTLSizeMake(groupWidth, groupHeight, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
			nn_metal_scope_retain_buffer(scopeRecord, leftRecord);
			nn_metal_scope_retain_buffer(scopeRecord, rightRecord);
			nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
		}
		return NNMetalStatusSuccess;
	}

	NSUInteger threadWidth = 16;
	NSUInteger threadHeight = 16;
	if (threadWidth > limits.width || threadHeight > limits.height ||
		threadWidth * threadHeight > [pipeline maxTotalThreadsPerThreadgroup]) {
		nn_metal_set_error("metal: encode f16 act matmul: threadgroup size exceeds Metal limits");
		return NNMetalStatusError;
	}
	@autoreleasepool {
		encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode f16 act matmul");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		NSUInteger groupWidth = ((NSUInteger)dimensions.resultCols + threadWidth - 1) / threadWidth;
		NSUInteger groupHeight = ((NSUInteger)dimensions.resultRows + threadHeight - 1) / threadHeight;
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
		[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
		[encoder setBytes:&dimensions length:sizeof(dimensions) atIndex:3];
		[encoder dispatchThreadgroups:MTLSizeMake(groupWidth, groupHeight, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, threadHeight, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, leftRecord);
		nn_metal_scope_retain_buffer(scopeRecord, rightRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_encode_matmul_quant(
	NNMetalScope scope,
	NNMetalBuffer left,
	NNMetalBuffer right,
	NNMetalBuffer result,
	NNMetalMatMulDimensions dimensions,
	uint32_t weightDType
) {
	NNMetalScopeRecord *scopeRecord = nn_metal_scope_record(scope);
	NNMetalBufferRecord *leftRecord = nn_metal_buffer_record(left);
	NNMetalBufferRecord *rightRecord = nn_metal_buffer_record(right);
	NNMetalBufferRecord *resultRecord = nn_metal_buffer_record(result);
	id<MTLComputePipelineState> pipeline = nil;
	id<MTLComputeCommandEncoder> encoder = nil;
	uint64_t leftBytes = 0;
	uint64_t rightBytes = 0;
	uint64_t resultBytes = 0;
	uint64_t blockSize = 32;
	uint64_t blockBytes = 0;
	int useRowRT = 0;
	int useSmallM = 0;
	int useTiled = 0;
	NSUInteger pipelineIndex = 0;

	if (scopeRecord == NULL || leftRecord == NULL || rightRecord == NULL || resultRecord == NULL) {
		nn_metal_set_error("metal: encode quantized matrix multiplication: nil handle");
		return NNMetalStatusError;
	}
	if (weightDType == NNMetalWeightQ8_0) {
		blockBytes = 34;
	} else if (weightDType == NNMetalWeightQ4_0) {
		blockBytes = 18;
	} else if (weightDType == NNMetalWeightQ4_1) {
		blockBytes = 20;
	} else if (weightDType == NNMetalWeightQ4_K) {
		blockSize = 256;
		blockBytes = 144;
	} else if (weightDType == NNMetalWeightQ6_K) {
		blockSize = 256;
		blockBytes = 210;
	} else {
		nn_metal_set_error("metal: encode quantized matrix multiplication: unsupported weight dtype");
		return NNMetalStatusError;
	}
	if (dimensions.leftCols == 0 || (dimensions.leftCols % blockSize) != 0 || dimensions.rightCols != dimensions.leftCols) {
		nn_metal_set_error("metal: encode quantized matrix multiplication: inner dimension must be a positive multiple of block size");
		return NNMetalStatusError;
	}
	leftBytes = (uint64_t)dimensions.leftRows * dimensions.leftCols * sizeof(float);
	rightBytes = (uint64_t)dimensions.rightRows * ((uint64_t)dimensions.rightCols / blockSize) * blockBytes;
	resultBytes = (uint64_t)dimensions.resultRows * dimensions.resultCols * sizeof(float);
	if (scopeRecord->committed ||
		dimensions.variant != 2 ||
		leftBytes == 0 || rightBytes == 0 || resultBytes == 0 ||
		leftBytes != leftRecord->bytes || rightBytes != rightRecord->bytes || resultBytes != resultRecord->bytes) {
		nn_metal_set_error("metal: encode quantized matrix multiplication: invalid state, dimensions, or buffer length");
		return NNMetalStatusError;
	}

	pthread_once(&nnMetalTensorMatMulQuantOnce, nn_metal_initialize_tensor_matmul_quant);
	useRowRT = (dimensions.resultRows == 1);
	if (weightDType == NNMetalWeightQ4_K || weightDType == NNMetalWeightQ6_K) {
		useSmallM = (!useRowRT && dimensions.resultRows < 8);
		useTiled = (dimensions.resultRows >= 8);
	} else {
		useTiled = (!useRowRT && dimensions.resultRows >= 8 && dimensions.resultCols >= 8);
	}
	if (weightDType == NNMetalWeightQ8_0) {
		if (useRowRT) {
			pipelineIndex = NNMetalMatMulQuantQ8_0RowRT;
		} else if (useTiled) {
			pipelineIndex = NNMetalMatMulQuantQ8_0Tiled;
		} else {
			pipelineIndex = NNMetalMatMulQuantQ8_0;
		}
	} else if (weightDType == NNMetalWeightQ4_0) {
		if (useRowRT) {
			pipelineIndex = NNMetalMatMulQuantQ4_0RowRT;
		} else if (useTiled) {
			pipelineIndex = NNMetalMatMulQuantQ4_0Tiled;
		} else {
			pipelineIndex = NNMetalMatMulQuantQ4_0;
		}
	} else if (weightDType == NNMetalWeightQ4_1) {
		if (useRowRT) {
			pipelineIndex = NNMetalMatMulQuantQ4_1RowRT;
		} else if (useTiled) {
			pipelineIndex = NNMetalMatMulQuantQ4_1Tiled;
		} else {
			pipelineIndex = NNMetalMatMulQuantQ4_1;
		}
	} else if (weightDType == NNMetalWeightQ4_K) {
		if (useRowRT) {
			pipelineIndex = NNMetalMatMulQuantQ4_KRowRT;
		} else if (useSmallM) {
			pipelineIndex = NNMetalMatMulQuantQ4_KSmallM;
		} else {
			pipelineIndex = NNMetalMatMulQuantQ4_KTiled;
		}
	} else {
		if (useRowRT) {
			pipelineIndex = NNMetalMatMulQuantQ6_KRowRT;
		} else if (useSmallM) {
			pipelineIndex = NNMetalMatMulQuantQ6_KSmallM;
		} else {
			pipelineIndex = NNMetalMatMulQuantQ6_KTiled;
		}
	}
	pipeline = nnMetalTensorMatMulQuantPipelines[pipelineIndex];
	if (pipeline == nil) {
		nn_metal_set_error(nnMetalTensorMatMulQuantError);
		return NNMetalStatusError;
	}

	MTLSize limits = [nnMetalDevice maxThreadsPerThreadgroup];
	if (useRowRT) {
		NSUInteger threads = 128;
		if (threads > limits.width || threads > [pipeline maxTotalThreadsPerThreadgroup]) {
			nn_metal_set_error("metal: encode quantized row matmul: threadgroup size exceeds Metal limits");
			return NNMetalStatusError;
		}
		@autoreleasepool {
			encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode quantized row matmul");
			if (encoder == nil) {
				return NNMetalStatusError;
			}
			NSUInteger groups = ((NSUInteger)dimensions.resultCols + 7) / 8;
			[encoder setComputePipelineState:pipeline];
			[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
			[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
			[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
			[encoder setBytes:&dimensions length:sizeof(dimensions) atIndex:3];
			[encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
			nn_metal_scope_retain_buffer(scopeRecord, leftRecord);
			nn_metal_scope_retain_buffer(scopeRecord, rightRecord);
			nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
		}
		return NNMetalStatusSuccess;
	}

	if (useSmallM) {
		NSUInteger threads = 128;
		if (threads > limits.width || threads > [pipeline maxTotalThreadsPerThreadgroup]) {
			nn_metal_set_error("metal: encode quantized small-M matmul: threadgroup size exceeds Metal limits");
			return NNMetalStatusError;
		}
		@autoreleasepool {
			encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode quantized small-M matmul");
			if (encoder == nil) {
				return NNMetalStatusError;
			}
			NSUInteger groups = ((NSUInteger)dimensions.resultCols + 3) / 4;
			[encoder setComputePipelineState:pipeline];
			[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
			[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
			[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
			[encoder setBytes:&dimensions length:sizeof(dimensions) atIndex:3];
			[encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
			nn_metal_scope_retain_buffer(scopeRecord, leftRecord);
			nn_metal_scope_retain_buffer(scopeRecord, rightRecord);
			nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
		}
		return NNMetalStatusSuccess;
	}

	if (useTiled) {
		NSUInteger threads = 128;
		if (threads > limits.width || threads > [pipeline maxTotalThreadsPerThreadgroup]) {
			nn_metal_set_error("metal: encode quantized tiled matmul: threadgroup size exceeds Metal limits");
			return NNMetalStatusError;
		}
		@autoreleasepool {
			encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode quantized tiled matmul");
			if (encoder == nil) {
				return NNMetalStatusError;
			}
			NSUInteger groupWidth = ((NSUInteger)dimensions.resultCols + 63) / 64;
			NSUInteger groupHeight = ((NSUInteger)dimensions.resultRows + 31) / 32;
			[encoder setComputePipelineState:pipeline];
			[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
			[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
			[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
			[encoder setBytes:&dimensions length:sizeof(dimensions) atIndex:3];
			[encoder dispatchThreadgroups:MTLSizeMake(groupWidth, groupHeight, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
			nn_metal_scope_retain_buffer(scopeRecord, leftRecord);
			nn_metal_scope_retain_buffer(scopeRecord, rightRecord);
			nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
		}
		return NNMetalStatusSuccess;
	}

	NSUInteger threadWidth = 16;
	NSUInteger threadHeight = 16;
	if (threadWidth > limits.width || threadHeight > limits.height ||
		threadWidth * threadHeight > [pipeline maxTotalThreadsPerThreadgroup]) {
		nn_metal_set_error("metal: encode quantized matmul: threadgroup size exceeds Metal limits");
		return NNMetalStatusError;
	}
	@autoreleasepool {
		encoder = nn_metal_scope_compute_encoder(scopeRecord, "metal: encode quantized matmul");
		if (encoder == nil) {
			return NNMetalStatusError;
		}
		NSUInteger groupWidth = ((NSUInteger)dimensions.resultCols + threadWidth - 1) / threadWidth;
		NSUInteger groupHeight = ((NSUInteger)dimensions.resultRows + threadHeight - 1) / threadHeight;
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:leftRecord->value offset:0 atIndex:0];
		[encoder setBuffer:rightRecord->value offset:0 atIndex:1];
		[encoder setBuffer:resultRecord->value offset:0 atIndex:2];
		[encoder setBytes:&dimensions length:sizeof(dimensions) atIndex:3];
		[encoder dispatchThreadgroups:MTLSizeMake(groupWidth, groupHeight, 1) threadsPerThreadgroup:MTLSizeMake(threadWidth, threadHeight, 1)];
		nn_metal_scope_retain_buffer(scopeRecord, leftRecord);
		nn_metal_scope_retain_buffer(scopeRecord, rightRecord);
		nn_metal_scope_retain_buffer(scopeRecord, resultRecord);
	}
	return NNMetalStatusSuccess;
}

int nn_metal_scope_commit(NNMetalScope scope) {
	NNMetalScopeRecord *record = nn_metal_scope_record(scope);

	if (record == NULL || record->commandBuffer == nil) {
		nn_metal_set_error("metal: commit command scope: nil handle");
		return NNMetalStatusError;
	}
	if (record->committed) {
		nn_metal_set_error("metal: commit command scope: already committed");
		return NNMetalStatusError;
	}

	@autoreleasepool {
		nn_metal_scope_end_compute_encoder(record);
		[record->commandBuffer commit];
		record->committed = 1;
	}
	nn_metal_record_command_submitted();
	return NNMetalStatusSuccess;
}

int nn_metal_scope_completed(NNMetalScope scope) {
	int status = NNMetalStatusError;

	@autoreleasepool {
		status = nn_metal_scope_completion_status(nn_metal_scope_record(scope), 0);
	}
	return status;
}

int nn_metal_scope_wait(NNMetalScope scope) {
	int status = NNMetalStatusError;

	@autoreleasepool {
		status = nn_metal_scope_completion_status(nn_metal_scope_record(scope), 1);
	}
	return status;
}

void nn_metal_scope_release(NNMetalScope scope) {
	NNMetalScopeRecord *record = nn_metal_scope_record(scope);

	if (record == NULL) {
		return;
	}

	@autoreleasepool {
		nn_metal_scope_end_compute_encoder(record);
		if (record->committed && [record->commandBuffer status] != MTLCommandBufferStatusCompleted &&
			[record->commandBuffer status] != MTLCommandBufferStatusError) {
			[record->commandBuffer waitUntilCompleted];
			nn_metal_record_command_completed(record);
		}
		for (size_t i = 0; i < record->retainedCapacity; i++) {
			if (record->retainedBuffers[i] != NULL) {
				nn_metal_buffer_record_unref(record->retainedBuffers[i]);
			}
		}
		free(record->retainedBuffers);
		record->retainedBuffers = NULL;
		record->retainedCapacity = 0;
		record->retainedCount = 0;
		[record->retainedScratch release];
		[record->commandBuffer release];
		record->retainedScratch = nil;
		record->commandBuffer = nil;
	}
	nn_metal_record_scope_released();
	free(record);
}

void nn_metal_resource_snapshot(NNMetalResourceSnapshot *snapshot) {
	if (snapshot == NULL) {
		return;
	}

	pthread_mutex_lock(&nnMetalResourceMutex);
	memcpy(snapshot, &nnMetalResources, sizeof(*snapshot));
	pthread_mutex_unlock(&nnMetalResourceMutex);
}

int nn_metal_resource_reset(void) {
	pthread_mutex_lock(&nnMetalResourceMutex);
	if (nnMetalResources.liveBuffers != 0 || nnMetalResources.liveScopes != 0) {
		pthread_mutex_unlock(&nnMetalResourceMutex);
		nn_metal_set_error("metal: reset resource counters: runtime has live resources");
		return NNMetalStatusError;
	}
	memset(&nnMetalResources, 0, sizeof(nnMetalResources));
	pthread_mutex_unlock(&nnMetalResourceMutex);
	return NNMetalStatusSuccess;
}

const char *nn_metal_last_error(void) {
	return nnMetalLastError;
}

int nn_metal_test_missing_kernel(const char *name) {
	id<MTLFunction> function = nil;
	NSString *kernelName = nil;

	if (name == NULL || nn_metal_initialize() != NNMetalStatusSuccess) {
		nn_metal_set_error("metal: test missing kernel: invalid name or unavailable runtime");
		return NNMetalStatusError;
	}

	@autoreleasepool {
		kernelName = [NSString stringWithUTF8String:name];
		function = [nnMetalLibrary newFunctionWithName:kernelName];
		if (function == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: kernel %@ not found", kernelName]);
			return NNMetalStatusError;
		}
		[function release];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_test_compile_source(const char *sourceText) {
	NSError *error = nil;
	id<MTLLibrary> library = nil;
	NSString *source = nil;

	if (sourceText == NULL || nn_metal_initialize() != NNMetalStatusSuccess) {
		nn_metal_set_error("metal: test shader compilation: invalid source or unavailable runtime");
		return NNMetalStatusError;
	}

	@autoreleasepool {
		source = [NSString stringWithUTF8String:sourceText];
		library = [nnMetalDevice newLibraryWithSource:source options:nil error:&error];
		if (library == nil) {
			nn_metal_set_error_ns([NSString stringWithFormat:@"metal: compile test shader: %@", [error localizedDescription]]);
			return NNMetalStatusError;
		}
		[library release];
	}
	return NNMetalStatusSuccess;
}

int nn_metal_test_scope_fail(NNMetalScope scope) {
	NNMetalScopeRecord *record = nn_metal_scope_record(scope);

	if (record == NULL || record->committed) {
		nn_metal_set_error("metal: inject command failure: nil or committed scope");
		return NNMetalStatusError;
	}
	record->forcedFailure = 1;
	return NNMetalStatusSuccess;
}
