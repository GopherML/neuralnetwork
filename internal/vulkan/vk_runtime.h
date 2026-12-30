//go:build cgo && vulkan && !purego && (linux || darwin)

#ifndef NN_INTERNAL_VULKAN_VK_RUNTIME_H
#define NN_INTERNAL_VULKAN_VK_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct nn_vk_context nn_vk_context;
typedef struct nn_vk_scope nn_vk_scope;

#define NN_VK_MAX_COOP_MAT_PROPS 128U
#define NN_VK_TRANSFER_SLOTS 8U

typedef struct nn_vk_coop_mat_prop {
    uint32_t mSize;
    uint32_t nSize;
    uint32_t kSize;
    uint32_t aType;
    uint32_t bType;
    uint32_t cType;
    uint32_t resultType;
    uint32_t saturatingAccumulation;
    uint32_t scope;
} nn_vk_coop_mat_prop;

typedef struct nn_vk_device_info {
    char                deviceName[256];
    uint32_t            vendorID;
    uint32_t            deviceID;
    uint32_t            deviceType;
    uint32_t            apiVersion;
    uint32_t            driverVersion;
    uint32_t            maxComputeSharedMemorySize;
    uint32_t            maxMemoryAllocationCount;
    uint32_t            maxStorageBufferRange;
    uint64_t            minStorageBufferOffsetAlignment;
    uint32_t            subgroupSize;
    uint32_t            hasSubgroupShuffle;
    uint32_t            hasFloat16;
    uint32_t            has16BitStorage;
    uint32_t            hasCooperativeMatrix;
    uint32_t            isUMA;
    uint32_t            coopMatPropCount;
    nn_vk_coop_mat_prop coopMatProps[NN_VK_MAX_COOP_MAT_PROPS];
} nn_vk_device_info;

int nn_vk_open(
    nn_vk_context** outCtx,
    nn_vk_device_info* outInfo,
    int* outUnavailable,
    char* errBuf,
    size_t errBufCap
);

void nn_vk_close(nn_vk_context* ctx);

int nn_vk_create_pipeline(
    nn_vk_context* ctx,
    uint32_t bindingCount,
    const uint8_t* spirv,
    size_t spirvLen,
    uint64_t* outPipeline,
    char* errBuf,
    size_t errBufCap
);

int nn_vk_create_pipeline_spec(
    nn_vk_context* ctx,
    uint32_t bindingCount,
    const uint8_t* spirv,
    size_t spirvLen,
    const uint32_t* specValues,
    uint32_t specCount,
    uint64_t* outPipeline,
    char* errBuf,
    size_t errBufCap
);

void nn_vk_destroy_pipeline(nn_vk_context* ctx, uint64_t pipeline);

int nn_vk_alloc_slab(
    nn_vk_context* ctx,
    uint64_t size,
    int hostMap,
    uint64_t* outBuffer,
    uint64_t* outMemory,
    void** outMapped,
    uint64_t* outAllocSize,
    char* errBuf,
    size_t errBufCap
);

void nn_vk_free_slab(
    nn_vk_context* ctx,
    uint64_t buffer,
    uint64_t memory,
    int wasMapped
);

int nn_vk_transfer_upload_record(
    nn_vk_context* ctx,
    uint32_t slotIdx,
    uint64_t dstBuffer,
    uint64_t dstOffset,
    const void* srcData,
    uint64_t size,
    uint64_t* outChunk,
    char* errBuf,
    size_t errBufCap
);

int nn_vk_transfer_download_record(
    nn_vk_context* ctx,
    uint32_t slotIdx,
    uint64_t srcBuffer,
    uint64_t srcOffset,
    uint64_t size,
    uint64_t* outChunk,
    char* errBuf,
    size_t errBufCap
);

int nn_vk_transfer_submit(
    nn_vk_context* ctx,
    uint32_t slotIdx,
    char* errBuf,
    size_t errBufCap
);

int nn_vk_transfer_wait(
    nn_vk_context* ctx,
    uint32_t slotIdx,
    char* errBuf,
    size_t errBufCap
);

int nn_vk_transfer_download_wait_copy(
    nn_vk_context* ctx,
    uint32_t slotIdx,
    void* dstData,
    uint64_t chunk,
    char* errBuf,
    size_t errBufCap
);

int nn_vk_scope_create(
    nn_vk_context* ctx,
    nn_vk_scope** outScope,
    char* errBuf,
    size_t errBufCap
);

int nn_vk_scope_reset(
    nn_vk_context* ctx,
    nn_vk_scope* scope,
    char* errBuf,
    size_t errBufCap
);

int nn_vk_scope_copy(
    nn_vk_context* ctx,
    nn_vk_scope* scope,
    uint64_t srcBuffer,
    uint64_t srcOffset,
    uint64_t dstBuffer,
    uint64_t dstOffset,
    uint64_t size,
    char* errBuf,
    size_t errBufCap
);

int nn_vk_scope_update_buffer(
    nn_vk_context* ctx,
    nn_vk_scope* scope,
    uint64_t dstBuffer,
    uint64_t dstOffset,
    const void* data,
    uint64_t size,
    char* errBuf,
    size_t errBufCap
);

int nn_vk_scope_dispatch(
    nn_vk_context* ctx,
    nn_vk_scope* scope,
    uint64_t pipeline,
    uint32_t bindingCount,
    const uint64_t* buffers,
    const uint64_t* offsets,
    const uint64_t* ranges,
    const void* pushData,
    uint32_t pushSize,
    uint32_t groupCountX,
    uint32_t groupCountY,
    uint32_t groupCountZ,
    char* errBuf,
    size_t errBufCap
);

int nn_vk_scope_end(
    nn_vk_context* ctx,
    nn_vk_scope* scope,
    char* errBuf,
    size_t errBufCap
);

int nn_vk_scope_submit(
    nn_vk_context* ctx,
    nn_vk_scope* scope,
    char* errBuf,
    size_t errBufCap
);

int nn_vk_scope_wait(
    nn_vk_context* ctx,
    nn_vk_scope* scope,
    char* errBuf,
    size_t errBufCap
);

void nn_vk_scope_destroy(nn_vk_context* ctx, nn_vk_scope* scope);

#ifdef __cplusplus
}
#endif

#endif /* NN_INTERNAL_VULKAN_VK_RUNTIME_H */
