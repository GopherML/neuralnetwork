//go:build cgo && vulkan && !purego && (linux || darwin)

#include "vk_minimal.h"
#include "vk_runtime.h"

#include <dlfcn.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NN_VK_MAX_BINDINGS 8U
#define NN_VK_MAX_SPEC_CONSTANTS 16U
#define NN_VK_PUSH_CONSTANT_BYTES 128U
#define NN_VK_STAGING_BYTES (16ULL << 20)
#define NN_VK_DESC_POOL_SETS 1024U

static pthread_mutex_t g_loaderMutex = PTHREAD_MUTEX_INITIALIZER;
static void* g_loaderHandle = NULL;
static PFN_vkGetInstanceProcAddr g_vkGetInstanceProcAddr = NULL;

struct nn_vk_context {
    PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr;
    PFN_vkGetDeviceProcAddr vkGetDeviceProcAddr;

    PFN_vkDestroyInstance vkDestroyInstance;
    PFN_vkEnumeratePhysicalDevices vkEnumeratePhysicalDevices;
    PFN_vkGetPhysicalDeviceProperties vkGetPhysicalDeviceProperties;
    PFN_vkGetPhysicalDeviceProperties2 vkGetPhysicalDeviceProperties2;
    PFN_vkGetPhysicalDeviceFeatures2 vkGetPhysicalDeviceFeatures2;
    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties vkGetPhysicalDeviceQueueFamilyProperties;
    PFN_vkGetPhysicalDeviceMemoryProperties vkGetPhysicalDeviceMemoryProperties;
    PFN_vkEnumerateDeviceExtensionProperties vkEnumerateDeviceExtensionProperties;
    PFN_vkCreateDevice vkCreateDevice;

    PFN_vkDestroyDevice vkDestroyDevice;
    PFN_vkGetDeviceQueue vkGetDeviceQueue;
    PFN_vkQueueSubmit vkQueueSubmit;
    PFN_vkDeviceWaitIdle vkDeviceWaitIdle;
    PFN_vkAllocateMemory vkAllocateMemory;
    PFN_vkFreeMemory vkFreeMemory;
    PFN_vkMapMemory vkMapMemory;
    PFN_vkUnmapMemory vkUnmapMemory;
    PFN_vkCreateBuffer vkCreateBuffer;
    PFN_vkDestroyBuffer vkDestroyBuffer;
    PFN_vkGetBufferMemoryRequirements vkGetBufferMemoryRequirements;
    PFN_vkBindBufferMemory vkBindBufferMemory;
    PFN_vkCreateShaderModule vkCreateShaderModule;
    PFN_vkDestroyShaderModule vkDestroyShaderModule;
    PFN_vkCreateDescriptorSetLayout vkCreateDescriptorSetLayout;
    PFN_vkDestroyDescriptorSetLayout vkDestroyDescriptorSetLayout;
    PFN_vkCreatePipelineLayout vkCreatePipelineLayout;
    PFN_vkDestroyPipelineLayout vkDestroyPipelineLayout;
    PFN_vkCreateComputePipelines vkCreateComputePipelines;
    PFN_vkDestroyPipeline vkDestroyPipeline;
    PFN_vkCreateDescriptorPool vkCreateDescriptorPool;
    PFN_vkDestroyDescriptorPool vkDestroyDescriptorPool;
    PFN_vkResetDescriptorPool vkResetDescriptorPool;
    PFN_vkAllocateDescriptorSets vkAllocateDescriptorSets;
    PFN_vkUpdateDescriptorSets vkUpdateDescriptorSets;
    PFN_vkCreateCommandPool vkCreateCommandPool;
    PFN_vkDestroyCommandPool vkDestroyCommandPool;
    PFN_vkResetCommandPool vkResetCommandPool;
    PFN_vkAllocateCommandBuffers vkAllocateCommandBuffers;
    PFN_vkBeginCommandBuffer vkBeginCommandBuffer;
    PFN_vkEndCommandBuffer vkEndCommandBuffer;
    PFN_vkResetCommandBuffer vkResetCommandBuffer;
    PFN_vkCmdBindPipeline vkCmdBindPipeline;
    PFN_vkCmdBindDescriptorSets vkCmdBindDescriptorSets;
    PFN_vkCmdPushConstants vkCmdPushConstants;
    PFN_vkCmdDispatch vkCmdDispatch;
    PFN_vkCmdCopyBuffer vkCmdCopyBuffer;
    PFN_vkCmdUpdateBuffer vkCmdUpdateBuffer;
    PFN_vkCmdPipelineBarrier vkCmdPipelineBarrier;
    PFN_vkCreateFence vkCreateFence;
    PFN_vkDestroyFence vkDestroyFence;
    PFN_vkWaitForFences vkWaitForFences;
    PFN_vkResetFences vkResetFences;

    VkInstance instance;
    VkPhysicalDevice physicalDevice;
    VkDevice device;
    VkQueue queues[8];
    pthread_mutex_t queueMu[8];
    uint32_t totalQueueCount;
    uint32_t computeQueueCount;
    uint32_t transferQueueStart;
    uint32_t transferQueueCount;
    uint32_t nextComputeQueue;
    uint32_t computeQueueFamily;

    VkPhysicalDeviceMemoryProperties memProps;
    int32_t umaMemType;
    int32_t deviceLocalMemType;
    int32_t hostVisibleMemType;

    VkDescriptorSetLayout setLayouts[NN_VK_MAX_BINDINGS];
    VkPipelineLayout pipelineLayouts[NN_VK_MAX_BINDINGS];

    /* Bounded concurrent pool of independent PCIe transfer slots.
     * Each slot has its own VkCommandPool, VkCommandBuffer, VkFence, and
     * lazily-allocated 16 MiB pinned HOST_VISIBLE|HOST_COHERENT staging buffer.
     * Go leases a slot exclusively via a buffered channel so memcpy, command
     * recording, and vkWaitForFences run concurrently OUTSIDE queueMu, while
     * queueMu guards ONLY the microsecond vkQueueSubmit call. */
    struct {
        VkCommandPool   cmdPool;
        VkCommandBuffer cmdBuf;
        VkFence         fence;
        VkBuffer        stagingBuffer;
        VkDeviceMemory  stagingMemory;
        void*           stagingMapped;
        uint64_t        stagingSize;
    } transferSlots[NN_VK_TRANSFER_SLOTS];
};

struct nn_vk_scope {
    VkCommandPool cmdPool;
    VkCommandBuffer cmdBuf;
    VkFence fence;
    VkDescriptorPool* descPools;
    size_t descPoolCount;
    size_t descPoolCap;
    int hasOps;
    int lastOpKind; /* 0=none, 1=compute, 2=transfer */
    uint64_t boundPipeline;
};

static void set_err(char* errBuf, size_t errBufCap, const char* fmt, ...) {
    if (errBuf == NULL || errBufCap == 0) {
        return;
    }
    va_list args;
    va_start(args, fmt);
    vsnprintf(errBuf, errBufCap, fmt, args);
    va_end(args);
}

static PFN_vkGetInstanceProcAddr load_vulkan_loader(char* errBuf, size_t errBufCap) {
    pthread_mutex_lock(&g_loaderMutex);
    if (g_vkGetInstanceProcAddr != NULL) {
        PFN_vkGetInstanceProcAddr fn = g_vkGetInstanceProcAddr;
        pthread_mutex_unlock(&g_loaderMutex);
        return fn;
    }

#if defined(__APPLE__)
    static const char* candidates[] = {
        "libvulkan.1.dylib",
        "/opt/homebrew/lib/libvulkan.1.dylib",
        "/usr/local/lib/libvulkan.1.dylib",
    };
#else
    static const char* candidates[] = {
        "libvulkan.so.1",
        "libvulkan.so",
    };
#endif

    void* handle = NULL;
    size_t n = sizeof(candidates) / sizeof(candidates[0]);
    for (size_t i = 0; i < n; i++) {
        handle = dlopen(candidates[i], RTLD_NOW | RTLD_LOCAL);
        if (handle != NULL) {
            break;
        }
    }
    if (handle == NULL) {
        const char* dlErr = dlerror();
        set_err(errBuf, errBufCap, "dlopen libvulkan failed: %s", dlErr ? dlErr : "not found");
        pthread_mutex_unlock(&g_loaderMutex);
        return NULL;
    }

    PFN_vkGetInstanceProcAddr getProc = (PFN_vkGetInstanceProcAddr)dlsym(handle, "vkGetInstanceProcAddr");
    if (getProc == NULL) {
        dlclose(handle);
        set_err(errBuf, errBufCap, "dlsym vkGetInstanceProcAddr failed");
        pthread_mutex_unlock(&g_loaderMutex);
        return NULL;
    }

    g_loaderHandle = handle;
    g_vkGetInstanceProcAddr = getProc;
    pthread_mutex_unlock(&g_loaderMutex);
    return getProc;
}

static int device_type_rank(VkPhysicalDeviceType t) {
    switch (t) {
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
            return 4;
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
            return 3;
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
            return 2;
        case VK_PHYSICAL_DEVICE_TYPE_CPU:
            return 1;
        default:
            return 0;
    }
}

static int find_compute_queue_family(
    nn_vk_context* ctx,
    VkPhysicalDevice physDev,
    uint32_t* outFamily
) {
    uint32_t count = 0;
    ctx->vkGetPhysicalDeviceQueueFamilyProperties(physDev, &count, NULL);
    if (count == 0) {
        return 0;
    }
    VkQueueFamilyProperties* families = (VkQueueFamilyProperties*)calloc(count, sizeof(VkQueueFamilyProperties));
    if (families == NULL) {
        return 0;
    }
    ctx->vkGetPhysicalDeviceQueueFamilyProperties(physDev, &count, families);

    int found = 0;
    uint32_t best = 0;
    for (uint32_t i = 0; i < count; i++) {
        if (families[i].queueCount == 0) {
            continue;
        }
        if ((families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
            if (!found) {
                best = i;
                found = 1;
            }
            /* Prefer a dedicated compute queue (compute without graphics) if available. */
            if ((families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0) {
                best = i;
                break;
            }
        }
    }
    free(families);
    if (found) {
        *outFamily = best;
    }
    return found;
}

static int has_extension(const VkExtensionProperties* props, uint32_t count, const char* name) {
    for (uint32_t i = 0; i < count; i++) {
        if (strcmp(props[i].extensionName, name) == 0) {
            return 1;
        }
    }
    return 0;
}

static int32_t find_memory_type(
    const VkPhysicalDeviceMemoryProperties* memProps,
    uint32_t typeBits,
    VkMemoryPropertyFlags required,
    VkMemoryPropertyFlags preferred,
    VkMemoryPropertyFlags avoided
) {
    int32_t best = -1;
    int bestScore = -1;
    for (uint32_t i = 0; i < memProps->memoryTypeCount; i++) {
        if ((typeBits & (1U << i)) == 0) {
            continue;
        }
        VkMemoryPropertyFlags flags = memProps->memoryTypes[i].propertyFlags;
        if ((flags & required) != required) {
            continue;
        }
        int score = 0;
        if ((flags & preferred) == preferred) {
            score += 2;
        }
        if (avoided != 0 && (flags & avoided) == 0) {
            score += 1;
        }
        if (score > bestScore) {
            bestScore = score;
            best = (int32_t)i;
        }
    }
    return best;
}

#define LOAD_INST_FN(ctx, name) \
    do { \
        (ctx)->name = (PFN_##name)(ctx)->vkGetInstanceProcAddr((ctx)->instance, #name); \
        if ((ctx)->name == NULL) { \
            set_err(errBuf, errBufCap, "missing instance function %s", #name); \
            goto fail; \
        } \
    } while (0)

#define LOAD_DEV_FN(ctx, name) \
    do { \
        (ctx)->name = (PFN_##name)(ctx)->vkGetDeviceProcAddr((ctx)->device, #name); \
        if ((ctx)->name == NULL) { \
            set_err(errBuf, errBufCap, "missing device function %s", #name); \
            goto fail; \
        } \
    } while (0)

int nn_vk_open(
    nn_vk_context** outCtx,
    nn_vk_device_info* outInfo,
    int* outUnavailable,
    char* errBuf,
    size_t errBufCap
) {
    *outCtx = NULL;
    *outUnavailable = 0;
    memset(outInfo, 0, sizeof(*outInfo));

    PFN_vkGetInstanceProcAddr getInstProc = load_vulkan_loader(errBuf, errBufCap);
    if (getInstProc == NULL) {
        *outUnavailable = 1;
        return -1;
    }

    nn_vk_context* ctx = (nn_vk_context*)calloc(1, sizeof(nn_vk_context));
    if (ctx == NULL) {
        set_err(errBuf, errBufCap, "out of host memory");
        return -1;
    }
    ctx->vkGetInstanceProcAddr = getInstProc;
    ctx->umaMemType = -1;
    ctx->deviceLocalMemType = -1;
    ctx->hostVisibleMemType = -1;

    PFN_vkEnumerateInstanceVersion enumInstVersion =
        (PFN_vkEnumerateInstanceVersion)getInstProc(NULL, "vkEnumerateInstanceVersion");
    PFN_vkEnumerateInstanceExtensionProperties enumInstExts =
        (PFN_vkEnumerateInstanceExtensionProperties)getInstProc(NULL, "vkEnumerateInstanceExtensionProperties");
    PFN_vkCreateInstance createInstance =
        (PFN_vkCreateInstance)getInstProc(NULL, "vkCreateInstance");
    if (createInstance == NULL) {
        *outUnavailable = 1;
        set_err(errBuf, errBufCap, "vkCreateInstance unavailable");
        free(ctx);
        return -1;
    }

    uint32_t loaderVersion = VK_API_VERSION_1_0;
    if (enumInstVersion != NULL && enumInstVersion(&loaderVersion) == VK_SUCCESS) {
        /* use reported version */
    }
    uint32_t requestedApi = VK_API_VERSION_1_2;
    if (loaderVersion >= VK_API_VERSION_1_3) {
        requestedApi = VK_API_VERSION_1_3;
    } else if (loaderVersion >= VK_API_VERSION_1_2) {
        requestedApi = VK_API_VERSION_1_2;
    } else if (loaderVersion >= VK_API_VERSION_1_1) {
        requestedApi = VK_API_VERSION_1_1;
    } else {
        requestedApi = VK_API_VERSION_1_0;
    }

    const char* enabledInstExts[2];
    uint32_t enabledInstExtCount = 0;
    VkInstanceCreateFlags instFlags = 0;

    if (enumInstExts != NULL) {
        uint32_t extCount = 0;
        if (enumInstExts(NULL, &extCount, NULL) == VK_SUCCESS && extCount > 0) {
            VkExtensionProperties* exts = (VkExtensionProperties*)calloc(extCount, sizeof(VkExtensionProperties));
            if (exts != NULL) {
                if (enumInstExts(NULL, &extCount, exts) == VK_SUCCESS) {
                    if (has_extension(exts, extCount, "VK_KHR_portability_enumeration")) {
                        enabledInstExts[enabledInstExtCount++] = "VK_KHR_portability_enumeration";
                        instFlags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
                    }
                }
                free(exts);
            }
        }
    }

    VkApplicationInfo appInfo;
    memset(&appInfo, 0, sizeof(appInfo));
    appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pApplicationName = "GopherML";
    appInfo.applicationVersion = 1;
    appInfo.pEngineName = "GopherML-Vulkan";
    appInfo.engineVersion = 1;
    appInfo.apiVersion = requestedApi;

    VkInstanceCreateInfo instInfo;
    memset(&instInfo, 0, sizeof(instInfo));
    instInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instInfo.flags = instFlags;
    instInfo.pApplicationInfo = &appInfo;
    instInfo.enabledExtensionCount = enabledInstExtCount;
    instInfo.ppEnabledExtensionNames = enabledInstExtCount > 0 ? enabledInstExts : NULL;

    VkResult res = createInstance(&instInfo, NULL, &ctx->instance);
    if (res != VK_SUCCESS) {
        *outUnavailable = 1;
        set_err(errBuf, errBufCap, "vkCreateInstance failed (VkResult=%d)", (int)res);
        free(ctx);
        return -1;
    }

    LOAD_INST_FN(ctx, vkDestroyInstance);
    LOAD_INST_FN(ctx, vkEnumeratePhysicalDevices);
    LOAD_INST_FN(ctx, vkGetPhysicalDeviceProperties);
    LOAD_INST_FN(ctx, vkGetPhysicalDeviceQueueFamilyProperties);
    LOAD_INST_FN(ctx, vkGetPhysicalDeviceMemoryProperties);
    LOAD_INST_FN(ctx, vkEnumerateDeviceExtensionProperties);
    LOAD_INST_FN(ctx, vkCreateDevice);
    LOAD_INST_FN(ctx, vkGetDeviceProcAddr);
    ctx->vkGetPhysicalDeviceProperties2 =
        (PFN_vkGetPhysicalDeviceProperties2)getInstProc(ctx->instance, "vkGetPhysicalDeviceProperties2");
    ctx->vkGetPhysicalDeviceFeatures2 =
        (PFN_vkGetPhysicalDeviceFeatures2)getInstProc(ctx->instance, "vkGetPhysicalDeviceFeatures2");
    ctx->vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR =
        (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)getInstProc(
            ctx->instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");

    uint32_t devCount = 0;
    res = ctx->vkEnumeratePhysicalDevices(ctx->instance, &devCount, NULL);
    if (res != VK_SUCCESS || devCount == 0) {
        *outUnavailable = 1;
        set_err(errBuf, errBufCap, "no Vulkan physical devices found (VkResult=%d, count=%u)", (int)res, devCount);
        goto fail;
    }

    VkPhysicalDevice* physDevs = (VkPhysicalDevice*)calloc(devCount, sizeof(VkPhysicalDevice));
    if (physDevs == NULL) {
        set_err(errBuf, errBufCap, "out of host memory");
        goto fail;
    }
    res = ctx->vkEnumeratePhysicalDevices(ctx->instance, &devCount, physDevs);
    if (res != VK_SUCCESS || devCount == 0) {
        free(physDevs);
        *outUnavailable = 1;
        set_err(errBuf, errBufCap, "vkEnumeratePhysicalDevices failed (VkResult=%d)", (int)res);
        goto fail;
    }

    int bestRank = -1;
    VkPhysicalDevice chosen = NULL;
    uint32_t chosenFamily = 0;
    VkPhysicalDeviceProperties chosenProps;
    memset(&chosenProps, 0, sizeof(chosenProps));

    for (uint32_t i = 0; i < devCount; i++) {
        uint32_t qFam = 0;
        if (!find_compute_queue_family(ctx, physDevs[i], &qFam)) {
            continue;
        }
        VkPhysicalDeviceProperties props;
        ctx->vkGetPhysicalDeviceProperties(physDevs[i], &props);
        int rank = device_type_rank(props.deviceType);
        if (chosen == NULL || rank > bestRank) {
            chosen = physDevs[i];
            chosenFamily = qFam;
            chosenProps = props;
            bestRank = rank;
        }
    }
    free(physDevs);

    if (chosen == NULL) {
        *outUnavailable = 1;
        set_err(errBuf, errBufCap, "no compute-capable Vulkan physical device found");
        goto fail;
    }

    ctx->physicalDevice = chosen;
    ctx->computeQueueFamily = chosenFamily;

    /* Probe device extensions. */
    uint32_t devExtCount = 0;
    VkExtensionProperties* devExts = NULL;
    if (ctx->vkEnumerateDeviceExtensionProperties(chosen, NULL, &devExtCount, NULL) == VK_SUCCESS && devExtCount > 0) {
        devExts = (VkExtensionProperties*)calloc(devExtCount, sizeof(VkExtensionProperties));
        if (devExts != NULL) {
            if (ctx->vkEnumerateDeviceExtensionProperties(chosen, NULL, &devExtCount, devExts) != VK_SUCCESS) {
                free(devExts);
                devExts = NULL;
                devExtCount = 0;
            }
        }
    }

    const char* enabledDevExts[8];
    uint32_t enabledDevExtCount = 0;
    if (devExts != NULL && has_extension(devExts, devExtCount, "VK_KHR_portability_subset")) {
        enabledDevExts[enabledDevExtCount++] = "VK_KHR_portability_subset";
    }
    uint32_t hasFloat16Ext = (devExts != NULL && has_extension(devExts, devExtCount, "VK_KHR_shader_float16_int8")) ? 1U : 0U;
    uint32_t has16BitExt = (devExts != NULL && has_extension(devExts, devExtCount, "VK_KHR_16bit_storage")) ? 1U : 0U;
    uint32_t hasCoopMatKHRExt = (devExts != NULL && has_extension(devExts, devExtCount, "VK_KHR_cooperative_matrix")) ? 1U : 0U;
    uint32_t hasVmmExt = (devExts != NULL && has_extension(devExts, devExtCount, "VK_KHR_vulkan_memory_model")) ? 1U : 0U;
    free(devExts);

    /* Probe subgroup size, cooperative matrix, and 16-bit capabilities when Vulkan >= 1.1. */
    uint32_t subgroupSize = 0;
    uint32_t hasSubgroupShuffle = 0U;
    uint32_t hasFloat16 = hasFloat16Ext;
    uint32_t has16BitStorage = has16BitExt;
    uint32_t hasCoopMat = 0U;
    uint32_t hasVmm = 0U;
    uint32_t hasVmmDeviceScope = 0U;
    VkShaderStageFlags coopMatStages = 0U;

    if (chosenProps.apiVersion >= VK_API_VERSION_1_1 && ctx->vkGetPhysicalDeviceProperties2 != NULL) {
        VkPhysicalDeviceCooperativeMatrixPropertiesKHR coopMatProps;
        memset(&coopMatProps, 0, sizeof(coopMatProps));
        coopMatProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR;

        VkPhysicalDeviceSubgroupProperties subgroupProps;
        memset(&subgroupProps, 0, sizeof(subgroupProps));
        subgroupProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        if (hasCoopMatKHRExt != 0U) {
            subgroupProps.pNext = &coopMatProps;
        }

        VkPhysicalDeviceProperties2 props2;
        memset(&props2, 0, sizeof(props2));
        props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props2.pNext = &subgroupProps;
        ctx->vkGetPhysicalDeviceProperties2(chosen, &props2);
        subgroupSize = subgroupProps.subgroupSize;
        if ((subgroupProps.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0U) {
            uint32_t wantOps = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
            if ((subgroupProps.supportedOperations & wantOps) == wantOps) {
                hasSubgroupShuffle = 1U;
            }
        }
        if (hasCoopMatKHRExt != 0U) {
            coopMatStages = coopMatProps.cooperativeMatrixSupportedStages;
        }
    }

    if (chosenProps.apiVersion >= VK_API_VERSION_1_1 && ctx->vkGetPhysicalDeviceFeatures2 != NULL) {
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR coopMatFeatures;
        memset(&coopMatFeatures, 0, sizeof(coopMatFeatures));
        coopMatFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;

        VkPhysicalDeviceVulkanMemoryModelFeatures vmmFeatures;
        memset(&vmmFeatures, 0, sizeof(vmmFeatures));
        vmmFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES;

        VkPhysicalDeviceShaderFloat16Int8Features f16Features;
        memset(&f16Features, 0, sizeof(f16Features));
        f16Features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;

        VkPhysicalDevice16BitStorageFeatures s16Features;
        memset(&s16Features, 0, sizeof(s16Features));
        s16Features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;

        void* featNext = &f16Features;
        if (hasCoopMatKHRExt != 0U) {
            coopMatFeatures.pNext = NULL;
            f16Features.pNext = &coopMatFeatures;
            if (chosenProps.apiVersion >= VK_API_VERSION_1_2 || hasVmmExt != 0U) {
                coopMatFeatures.pNext = &vmmFeatures;
            }
        }
        s16Features.pNext = featNext;

        VkPhysicalDeviceFeatures2 features2;
        memset(&features2, 0, sizeof(features2));
        features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        features2.pNext = &s16Features;

        ctx->vkGetPhysicalDeviceFeatures2(chosen, &features2);
        hasFloat16 = (f16Features.shaderFloat16 == VK_TRUE) ? 1U : 0U;
        has16BitStorage = (s16Features.storageBuffer16BitAccess == VK_TRUE) ? 1U : 0U;
        if (hasCoopMatKHRExt != 0U &&
            coopMatFeatures.cooperativeMatrix == VK_TRUE &&
            (coopMatStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0U &&
            vmmFeatures.vulkanMemoryModel == VK_TRUE &&
            ctx->vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR != NULL) {
            hasCoopMat = 1U;
            hasVmm = 1U;
            hasVmmDeviceScope = (vmmFeatures.vulkanMemoryModelDeviceScope == VK_TRUE) ? 1U : 0U;
        }
    }

    /* Probe supported VK_KHR_cooperative_matrix shapes only when supported. */
    uint32_t coopMatPropCount = 0U;
    nn_vk_coop_mat_prop coopMatPropsOut[NN_VK_MAX_COOP_MAT_PROPS];
    memset(coopMatPropsOut, 0, sizeof(coopMatPropsOut));
    if (hasCoopMat != 0U && ctx->vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR != NULL) {
        uint32_t rawCount = 0U;
        VkResult cmRes = ctx->vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(chosen, &rawCount, NULL);
        if (cmRes == VK_SUCCESS && rawCount > 0U) {
            VkCooperativeMatrixPropertiesKHR* rawProps =
                (VkCooperativeMatrixPropertiesKHR*)calloc(rawCount, sizeof(VkCooperativeMatrixPropertiesKHR));
            if (rawProps != NULL) {
                for (uint32_t i = 0; i < rawCount; i++) {
                    rawProps[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                    rawProps[i].pNext = NULL;
                }
                cmRes = ctx->vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(chosen, &rawCount, rawProps);
                if (cmRes == VK_SUCCESS || cmRes == VK_INCOMPLETE) {
                    uint32_t limit = rawCount;
                    if (limit > NN_VK_MAX_COOP_MAT_PROPS) {
                        limit = NN_VK_MAX_COOP_MAT_PROPS;
                    }
                    for (uint32_t i = 0; i < limit; i++) {
                        coopMatPropsOut[i].mSize = rawProps[i].MSize;
                        coopMatPropsOut[i].nSize = rawProps[i].NSize;
                        coopMatPropsOut[i].kSize = rawProps[i].KSize;
                        coopMatPropsOut[i].aType = (uint32_t)rawProps[i].AType;
                        coopMatPropsOut[i].bType = (uint32_t)rawProps[i].BType;
                        coopMatPropsOut[i].cType = (uint32_t)rawProps[i].CType;
                        coopMatPropsOut[i].resultType = (uint32_t)rawProps[i].ResultType;
                        coopMatPropsOut[i].saturatingAccumulation = (rawProps[i].saturatingAccumulation == VK_TRUE) ? 1U : 0U;
                        coopMatPropsOut[i].scope = (uint32_t)rawProps[i].scope;
                    }
                    coopMatPropCount = limit;
                }
                free(rawProps);
            }
        }
    }

    if (has16BitStorage != 0U && has16BitExt != 0U) {
        enabledDevExts[enabledDevExtCount++] = "VK_KHR_16bit_storage";
    }
    if (hasFloat16 != 0U && hasFloat16Ext != 0U) {
        enabledDevExts[enabledDevExtCount++] = "VK_KHR_shader_float16_int8";
    }
    if (hasCoopMat != 0U) {
        enabledDevExts[enabledDevExtCount++] = "VK_KHR_cooperative_matrix";
        if (chosenProps.apiVersion < VK_API_VERSION_1_2 && hasVmmExt != 0U) {
            enabledDevExts[enabledDevExtCount++] = "VK_KHR_vulkan_memory_model";
        }
    }

    /* Probe memory types.
     * Discrete GPUs (e.g. NVIDIA Tesla T4/L4/RTX) expose a small (~256 MiB) PCIe
     * BAR1 heap with DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT alongside main GDDR6.
     * Treating BAR1 as UMA causes slab allocations to OOM at 256 MiB and forces
     * uncached write-combining host reads on Download. Only classify non-discrete
     * (integrated/CPU) devices as UMA. */
    ctx->vkGetPhysicalDeviceMemoryProperties(chosen, &ctx->memProps);
    if (chosenProps.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
        ctx->umaMemType = find_memory_type(
            &ctx->memProps,
            ~0U,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            0
        );
    } else {
        ctx->umaMemType = -1;
    }
    ctx->deviceLocalMemType = find_memory_type(
        &ctx->memProps,
        ~0U,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        0,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
    );
    ctx->hostVisibleMemType = find_memory_type(
        &ctx->memProps,
        ~0U,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    );

    if (ctx->deviceLocalMemType < 0 || ctx->hostVisibleMemType < 0) {
        *outUnavailable = 1;
        set_err(errBuf, errBufCap, "Vulkan device lacks required device-local or host-visible memory type");
        goto fail;
    }

    /* Create logical VkDevice with up to 8 queues from chosenFamily so multi-worker
     * compute scopes and PCIe transfer slots submit to independent hardware queues
     * (4 compute + 4 dedicated transfer on NVIDIA Turing/Ampere/Ada) without FIFO
     * head-of-line blocking, while falling back cleanly to 1 queue on MoltenVK/iGPU. */
    uint32_t qFamCount = 0;
    ctx->vkGetPhysicalDeviceQueueFamilyProperties(chosen, &qFamCount, NULL);
    uint32_t availQueues = 1U;
    if (qFamCount > chosenFamily) {
        VkQueueFamilyProperties* qFams = (VkQueueFamilyProperties*)calloc(qFamCount, sizeof(VkQueueFamilyProperties));
        if (qFams != NULL) {
            ctx->vkGetPhysicalDeviceQueueFamilyProperties(chosen, &qFamCount, qFams);
            if (qFams[chosenFamily].queueCount > 0U) {
                availQueues = qFams[chosenFamily].queueCount;
            }
            free(qFams);
        }
    }
    uint32_t totalQueues = availQueues > 8U ? 8U : availQueues;
    float queuePriorities[8] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    VkDeviceQueueCreateInfo queueInfo;
    memset(&queueInfo, 0, sizeof(queueInfo));
    queueInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queueInfo.queueFamilyIndex = chosenFamily;
    queueInfo.queueCount = totalQueues;
    queueInfo.pQueuePriorities = queuePriorities;

    VkPhysicalDevice16BitStorageFeatures enable16Bit;
    memset(&enable16Bit, 0, sizeof(enable16Bit));
    enable16Bit.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    enable16Bit.storageBuffer16BitAccess = VK_TRUE;

    VkPhysicalDeviceShaderFloat16Int8Features enableF16;
    memset(&enableF16, 0, sizeof(enableF16));
    enableF16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    enableF16.shaderFloat16 = VK_TRUE;

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR enableCoopMat;
    memset(&enableCoopMat, 0, sizeof(enableCoopMat));
    enableCoopMat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    enableCoopMat.cooperativeMatrix = VK_TRUE;

    VkPhysicalDeviceVulkanMemoryModelFeatures enableVMM;
    memset(&enableVMM, 0, sizeof(enableVMM));
    enableVMM.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES;
    enableVMM.vulkanMemoryModel = VK_TRUE;
    enableVMM.vulkanMemoryModelDeviceScope = (hasVmmDeviceScope != 0U) ? VK_TRUE : VK_FALSE;

    const void* devNext = NULL;
    if (hasCoopMat != 0U) {
        if (hasVmm != 0U) {
            enableVMM.pNext = (void*)devNext;
            devNext = &enableVMM;
        }
        enableCoopMat.pNext = (void*)devNext;
        devNext = &enableCoopMat;
    }
    if (hasFloat16 != 0U) {
        enableF16.pNext = (void*)devNext;
        devNext = &enableF16;
    }
    if (has16BitStorage != 0U) {
        enable16Bit.pNext = (void*)devNext;
        devNext = &enable16Bit;
    }

    VkDeviceCreateInfo devInfo;
    memset(&devInfo, 0, sizeof(devInfo));
    devInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    devInfo.pNext = devNext;
    devInfo.queueCreateInfoCount = 1;
    devInfo.pQueueCreateInfos = &queueInfo;
    devInfo.enabledExtensionCount = enabledDevExtCount;
    devInfo.ppEnabledExtensionNames = enabledDevExtCount > 0 ? enabledDevExts : NULL;

    res = ctx->vkCreateDevice(chosen, &devInfo, NULL, &ctx->device);
    if (res != VK_SUCCESS) {
        set_err(errBuf, errBufCap, "vkCreateDevice failed (VkResult=%d)", (int)res);
        goto fail;
    }

    LOAD_DEV_FN(ctx, vkDestroyDevice);
    LOAD_DEV_FN(ctx, vkGetDeviceQueue);
    LOAD_DEV_FN(ctx, vkQueueSubmit);
    LOAD_DEV_FN(ctx, vkDeviceWaitIdle);
    LOAD_DEV_FN(ctx, vkAllocateMemory);
    LOAD_DEV_FN(ctx, vkFreeMemory);
    LOAD_DEV_FN(ctx, vkMapMemory);
    LOAD_DEV_FN(ctx, vkUnmapMemory);
    LOAD_DEV_FN(ctx, vkCreateBuffer);
    LOAD_DEV_FN(ctx, vkDestroyBuffer);
    LOAD_DEV_FN(ctx, vkGetBufferMemoryRequirements);
    LOAD_DEV_FN(ctx, vkBindBufferMemory);
    LOAD_DEV_FN(ctx, vkCreateShaderModule);
    LOAD_DEV_FN(ctx, vkDestroyShaderModule);
    LOAD_DEV_FN(ctx, vkCreateDescriptorSetLayout);
    LOAD_DEV_FN(ctx, vkDestroyDescriptorSetLayout);
    LOAD_DEV_FN(ctx, vkCreatePipelineLayout);
    LOAD_DEV_FN(ctx, vkDestroyPipelineLayout);
    LOAD_DEV_FN(ctx, vkCreateComputePipelines);
    LOAD_DEV_FN(ctx, vkDestroyPipeline);
    LOAD_DEV_FN(ctx, vkCreateDescriptorPool);
    LOAD_DEV_FN(ctx, vkDestroyDescriptorPool);
    LOAD_DEV_FN(ctx, vkResetDescriptorPool);
    LOAD_DEV_FN(ctx, vkAllocateDescriptorSets);
    LOAD_DEV_FN(ctx, vkUpdateDescriptorSets);
    LOAD_DEV_FN(ctx, vkCreateCommandPool);
    LOAD_DEV_FN(ctx, vkDestroyCommandPool);
    LOAD_DEV_FN(ctx, vkResetCommandPool);
    LOAD_DEV_FN(ctx, vkAllocateCommandBuffers);
    LOAD_DEV_FN(ctx, vkBeginCommandBuffer);
    LOAD_DEV_FN(ctx, vkEndCommandBuffer);
    LOAD_DEV_FN(ctx, vkResetCommandBuffer);
    LOAD_DEV_FN(ctx, vkCmdBindPipeline);
    LOAD_DEV_FN(ctx, vkCmdBindDescriptorSets);
    LOAD_DEV_FN(ctx, vkCmdPushConstants);
    LOAD_DEV_FN(ctx, vkCmdDispatch);
    LOAD_DEV_FN(ctx, vkCmdCopyBuffer);
    LOAD_DEV_FN(ctx, vkCmdUpdateBuffer);
    LOAD_DEV_FN(ctx, vkCmdPipelineBarrier);
    LOAD_DEV_FN(ctx, vkCreateFence);
    LOAD_DEV_FN(ctx, vkDestroyFence);
    LOAD_DEV_FN(ctx, vkWaitForFences);
    LOAD_DEV_FN(ctx, vkResetFences);

    ctx->totalQueueCount = totalQueues;
    for (uint32_t i = 0; i < totalQueues; i++) {
        ctx->vkGetDeviceQueue(ctx->device, chosenFamily, i, &ctx->queues[i]);
        pthread_mutex_init(&ctx->queueMu[i], NULL);
    }
    if (totalQueues >= 8U) {
        ctx->computeQueueCount = 4U;
        ctx->transferQueueStart = 4U;
        ctx->transferQueueCount = 4U;
    } else if (totalQueues >= 2U) {
        ctx->computeQueueCount = totalQueues / 2U;
        ctx->transferQueueStart = ctx->computeQueueCount;
        ctx->transferQueueCount = totalQueues - ctx->computeQueueCount;
    } else {
        ctx->computeQueueCount = 1U;
        ctx->transferQueueStart = 0U;
        ctx->transferQueueCount = 1U;
    }

    /* Create descriptor set layouts and pipeline layouts for 1..NN_VK_MAX_BINDINGS storage buffers. */
    for (uint32_t i = 0; i < NN_VK_MAX_BINDINGS; i++) {
        uint32_t bindingCount = i + 1U;
        VkDescriptorSetLayoutBinding bindings[NN_VK_MAX_BINDINGS];
        memset(bindings, 0, sizeof(bindings));
        for (uint32_t b = 0; b < bindingCount; b++) {
            bindings[b].binding = b;
            bindings[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[b].descriptorCount = 1;
            bindings[b].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dslInfo;
        memset(&dslInfo, 0, sizeof(dslInfo));
        dslInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslInfo.bindingCount = bindingCount;
        dslInfo.pBindings = bindings;
        res = ctx->vkCreateDescriptorSetLayout(ctx->device, &dslInfo, NULL, &ctx->setLayouts[i]);
        if (res != VK_SUCCESS) {
            set_err(errBuf, errBufCap, "vkCreateDescriptorSetLayout failed (VkResult=%d)", (int)res);
            goto fail;
        }

        VkPushConstantRange pushRange;
        pushRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pushRange.offset = 0;
        pushRange.size = NN_VK_PUSH_CONSTANT_BYTES;

        VkPipelineLayoutCreateInfo plInfo;
        memset(&plInfo, 0, sizeof(plInfo));
        plInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plInfo.setLayoutCount = 1;
        plInfo.pSetLayouts = &ctx->setLayouts[i];
        plInfo.pushConstantRangeCount = 1;
        plInfo.pPushConstantRanges = &pushRange;
        res = ctx->vkCreatePipelineLayout(ctx->device, &plInfo, NULL, &ctx->pipelineLayouts[i]);
        if (res != VK_SUCCESS) {
            set_err(errBuf, errBufCap, "vkCreatePipelineLayout failed (VkResult=%d)", (int)res);
            goto fail;
        }
    }

    /* Create independent command pool, command buffer, and fence for each transfer slot. */
    for (uint32_t s = 0; s < NN_VK_TRANSFER_SLOTS; s++) {
        VkCommandPoolCreateInfo tPoolInfo;
        memset(&tPoolInfo, 0, sizeof(tPoolInfo));
        tPoolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        tPoolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT | VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        tPoolInfo.queueFamilyIndex = chosenFamily;
        res = ctx->vkCreateCommandPool(ctx->device, &tPoolInfo, NULL, &ctx->transferSlots[s].cmdPool);
        if (res != VK_SUCCESS) {
            set_err(errBuf, errBufCap, "vkCreateCommandPool(transfer slot %u) failed (VkResult=%d)", s, (int)res);
            goto fail;
        }

        VkCommandBufferAllocateInfo tAllocInfo;
        memset(&tAllocInfo, 0, sizeof(tAllocInfo));
        tAllocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        tAllocInfo.commandPool = ctx->transferSlots[s].cmdPool;
        tAllocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        tAllocInfo.commandBufferCount = 1;
        res = ctx->vkAllocateCommandBuffers(ctx->device, &tAllocInfo, &ctx->transferSlots[s].cmdBuf);
        if (res != VK_SUCCESS) {
            set_err(errBuf, errBufCap, "vkAllocateCommandBuffers(transfer slot %u) failed (VkResult=%d)", s, (int)res);
            goto fail;
        }

        VkFenceCreateInfo tFenceInfo;
        memset(&tFenceInfo, 0, sizeof(tFenceInfo));
        tFenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        res = ctx->vkCreateFence(ctx->device, &tFenceInfo, NULL, &ctx->transferSlots[s].fence);
        if (res != VK_SUCCESS) {
            set_err(errBuf, errBufCap, "vkCreateFence(transfer slot %u) failed (VkResult=%d)", s, (int)res);
            goto fail;
        }
    }

    /* Populate DeviceInfo output. */
    strncpy(outInfo->deviceName, chosenProps.deviceName, sizeof(outInfo->deviceName) - 1);
    outInfo->deviceName[sizeof(outInfo->deviceName) - 1] = '\0';
    outInfo->vendorID = chosenProps.vendorID;
    outInfo->deviceID = chosenProps.deviceID;
    outInfo->deviceType = (uint32_t)chosenProps.deviceType;
    outInfo->apiVersion = chosenProps.apiVersion;
    outInfo->driverVersion = chosenProps.driverVersion;
    outInfo->maxComputeSharedMemorySize = chosenProps.limits.maxComputeSharedMemorySize;
    outInfo->maxMemoryAllocationCount = chosenProps.limits.maxMemoryAllocationCount;
    outInfo->maxStorageBufferRange = chosenProps.limits.maxStorageBufferRange;
    outInfo->minStorageBufferOffsetAlignment = (uint64_t)chosenProps.limits.minStorageBufferOffsetAlignment;
    outInfo->subgroupSize = subgroupSize;
    outInfo->hasSubgroupShuffle = hasSubgroupShuffle;
    outInfo->hasFloat16 = hasFloat16;
    outInfo->has16BitStorage = has16BitStorage;
    outInfo->hasCooperativeMatrix = hasCoopMat;
    outInfo->isUMA = (ctx->umaMemType >= 0) ? 1U : 0U;
    outInfo->coopMatPropCount = coopMatPropCount;
    if (coopMatPropCount > 0U) {
        memcpy(outInfo->coopMatProps, coopMatPropsOut, coopMatPropCount * sizeof(nn_vk_coop_mat_prop));
    }

    *outCtx = ctx;
    return 0;

fail:
    nn_vk_close(ctx);
    return -1;
}

void nn_vk_close(nn_vk_context* ctx) {
    if (ctx == NULL) {
        return;
    }
    if (ctx->device != NULL && ctx->vkDeviceWaitIdle != NULL) {
        ctx->vkDeviceWaitIdle(ctx->device);
    }
    if (ctx->device != NULL) {
        for (uint32_t s = 0; s < NN_VK_TRANSFER_SLOTS; s++) {
            if (ctx->transferSlots[s].stagingMapped != NULL && ctx->vkUnmapMemory != NULL) {
                ctx->vkUnmapMemory(ctx->device, ctx->transferSlots[s].stagingMemory);
                ctx->transferSlots[s].stagingMapped = NULL;
            }
            if (ctx->transferSlots[s].stagingBuffer != VK_NULL_HANDLE && ctx->vkDestroyBuffer != NULL) {
                ctx->vkDestroyBuffer(ctx->device, ctx->transferSlots[s].stagingBuffer, NULL);
            }
            if (ctx->transferSlots[s].stagingMemory != VK_NULL_HANDLE && ctx->vkFreeMemory != NULL) {
                ctx->vkFreeMemory(ctx->device, ctx->transferSlots[s].stagingMemory, NULL);
            }
            if (ctx->transferSlots[s].fence != VK_NULL_HANDLE && ctx->vkDestroyFence != NULL) {
                ctx->vkDestroyFence(ctx->device, ctx->transferSlots[s].fence, NULL);
            }
            if (ctx->transferSlots[s].cmdPool != VK_NULL_HANDLE && ctx->vkDestroyCommandPool != NULL) {
                ctx->vkDestroyCommandPool(ctx->device, ctx->transferSlots[s].cmdPool, NULL);
            }
        }
        for (uint32_t i = 0; i < NN_VK_MAX_BINDINGS; i++) {
            if (ctx->pipelineLayouts[i] != VK_NULL_HANDLE && ctx->vkDestroyPipelineLayout != NULL) {
                ctx->vkDestroyPipelineLayout(ctx->device, ctx->pipelineLayouts[i], NULL);
            }
            if (ctx->setLayouts[i] != VK_NULL_HANDLE && ctx->vkDestroyDescriptorSetLayout != NULL) {
                ctx->vkDestroyDescriptorSetLayout(ctx->device, ctx->setLayouts[i], NULL);
            }
        }
        if (ctx->vkDestroyDevice != NULL) {
            ctx->vkDestroyDevice(ctx->device, NULL);
        }
    }
    for (uint32_t i = 0; i < ctx->totalQueueCount; i++) {
        pthread_mutex_destroy(&ctx->queueMu[i]);
    }
    if (ctx->instance != NULL && ctx->vkDestroyInstance != NULL) {
        ctx->vkDestroyInstance(ctx->instance, NULL);
    }
    free(ctx);
}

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
) {
    *outPipeline = VK_NULL_HANDLE;
    if (bindingCount == 0 || bindingCount > NN_VK_MAX_BINDINGS) {
        set_err(errBuf, errBufCap, "invalid binding count %u", bindingCount);
        return -1;
    }
    if (spirv == NULL || spirvLen == 0 || (spirvLen % 4) != 0) {
        set_err(errBuf, errBufCap, "invalid SPIR-V bytecode length %zu", spirvLen);
        return -1;
    }
    if (specCount > NN_VK_MAX_SPEC_CONSTANTS || (specCount > 0 && specValues == NULL)) {
        set_err(errBuf, errBufCap, "invalid specialization constant count %u", specCount);
        return -1;
    }

    /* Copy to uint32-aligned buffer to guarantee alignment on all architectures. */
    uint32_t* aligned = (uint32_t*)malloc(spirvLen);
    if (aligned == NULL) {
        set_err(errBuf, errBufCap, "out of host memory");
        return -1;
    }
    memcpy(aligned, spirv, spirvLen);

    VkShaderModuleCreateInfo smInfo;
    memset(&smInfo, 0, sizeof(smInfo));
    smInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smInfo.codeSize = spirvLen;
    smInfo.pCode = aligned;

    VkShaderModule mod = VK_NULL_HANDLE;
    VkResult res = ctx->vkCreateShaderModule(ctx->device, &smInfo, NULL, &mod);
    free(aligned);
    if (res != VK_SUCCESS) {
        set_err(errBuf, errBufCap, "vkCreateShaderModule failed (VkResult=%d)", (int)res);
        return -1;
    }

    VkSpecializationMapEntry specEntries[NN_VK_MAX_SPEC_CONSTANTS];
    VkSpecializationInfo specInfo;
    memset(&specInfo, 0, sizeof(specInfo));

    VkComputePipelineCreateInfo cpInfo;
    memset(&cpInfo, 0, sizeof(cpInfo));
    cpInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpInfo.stage.module = mod;
    cpInfo.stage.pName = "main";
    if (specCount > 0) {
        for (uint32_t i = 0; i < specCount; i++) {
            specEntries[i].constantID = i;
            specEntries[i].offset = i * (uint32_t)sizeof(uint32_t);
            specEntries[i].size = sizeof(uint32_t);
        }
        specInfo.mapEntryCount = specCount;
        specInfo.pMapEntries = specEntries;
        specInfo.dataSize = (size_t)specCount * sizeof(uint32_t);
        specInfo.pData = specValues;
        cpInfo.stage.pSpecializationInfo = &specInfo;
    }
    cpInfo.layout = ctx->pipelineLayouts[bindingCount - 1U];

    VkPipeline pipeline = VK_NULL_HANDLE;
    res = ctx->vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &cpInfo, NULL, &pipeline);
    ctx->vkDestroyShaderModule(ctx->device, mod, NULL);
    if (res != VK_SUCCESS) {
        set_err(errBuf, errBufCap, "vkCreateComputePipelines failed (VkResult=%d)", (int)res);
        return -1;
    }

    *outPipeline = (uint64_t)pipeline;
    return 0;
}

int nn_vk_create_pipeline(
    nn_vk_context* ctx,
    uint32_t bindingCount,
    const uint8_t* spirv,
    size_t spirvLen,
    uint64_t* outPipeline,
    char* errBuf,
    size_t errBufCap
) {
    return nn_vk_create_pipeline_spec(
        ctx,
        bindingCount,
        spirv,
        spirvLen,
        NULL,
        0,
        outPipeline,
        errBuf,
        errBufCap
    );
}

void nn_vk_destroy_pipeline(nn_vk_context* ctx, uint64_t pipeline) {
    if (ctx != NULL && ctx->device != NULL && pipeline != VK_NULL_HANDLE) {
        ctx->vkDestroyPipeline(ctx->device, (VkPipeline)pipeline, NULL);
    }
}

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
) {
    *outBuffer = VK_NULL_HANDLE;
    *outMemory = VK_NULL_HANDLE;
    *outMapped = NULL;
    *outAllocSize = 0;

    VkBufferCreateInfo bufInfo;
    memset(&bufInfo, 0, sizeof(bufInfo));
    bufInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufInfo.size = size;
    bufInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bufInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VkBuffer buffer = VK_NULL_HANDLE;
    VkResult res = ctx->vkCreateBuffer(ctx->device, &bufInfo, NULL, &buffer);
    if (res != VK_SUCCESS) {
        set_err(errBuf, errBufCap, "vkCreateBuffer(slab %llu) failed (VkResult=%d)", (unsigned long long)size, (int)res);
        return -1;
    }

    VkMemoryRequirements req;
    ctx->vkGetBufferMemoryRequirements(ctx->device, buffer, &req);

    int32_t memType = -1;
    int doMap = 0;
    if (hostMap) {
        memType = find_memory_type(
            &ctx->memProps,
            req.memoryTypeBits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            0
        );
        if (memType >= 0) {
            doMap = 1;
        }
    }
    if (memType < 0) {
        memType = find_memory_type(
            &ctx->memProps,
            req.memoryTypeBits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            0,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
        );
    }
    if (memType < 0) {
        ctx->vkDestroyBuffer(ctx->device, buffer, NULL);
        set_err(errBuf, errBufCap, "no compatible DEVICE_LOCAL memory type for slab");
        return -1;
    }

    VkMemoryAllocateInfo allocInfo;
    memset(&allocInfo, 0, sizeof(allocInfo));
    allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocInfo.allocationSize = req.size;
    allocInfo.memoryTypeIndex = (uint32_t)memType;

    VkDeviceMemory memory = VK_NULL_HANDLE;
    res = ctx->vkAllocateMemory(ctx->device, &allocInfo, NULL, &memory);
    if (res != VK_SUCCESS && doMap) {
        /* If host-visible DEVICE_LOCAL (e.g. small BAR1) is exhausted, fall back
         * cleanly to pure DEVICE_LOCAL VRAM with staging transfers. */
        int32_t fallbackType = find_memory_type(
            &ctx->memProps,
            req.memoryTypeBits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            0,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
        );
        if (fallbackType >= 0 && fallbackType != memType) {
            doMap = 0;
            allocInfo.memoryTypeIndex = (uint32_t)fallbackType;
            res = ctx->vkAllocateMemory(ctx->device, &allocInfo, NULL, &memory);
        }
    }
    if (res != VK_SUCCESS) {
        ctx->vkDestroyBuffer(ctx->device, buffer, NULL);
        set_err(errBuf, errBufCap, "vkAllocateMemory(slab %llu) failed (VkResult=%d)", (unsigned long long)req.size, (int)res);
        return -1;
    }

    res = ctx->vkBindBufferMemory(ctx->device, buffer, memory, 0);
    if (res != VK_SUCCESS) {
        ctx->vkFreeMemory(ctx->device, memory, NULL);
        ctx->vkDestroyBuffer(ctx->device, buffer, NULL);
        set_err(errBuf, errBufCap, "vkBindBufferMemory failed (VkResult=%d)", (int)res);
        return -1;
    }

    void* mapped = NULL;
    if (doMap) {
        res = ctx->vkMapMemory(ctx->device, memory, 0, req.size, 0, &mapped);
        if (res != VK_SUCCESS) {
            ctx->vkFreeMemory(ctx->device, memory, NULL);
            ctx->vkDestroyBuffer(ctx->device, buffer, NULL);
            set_err(errBuf, errBufCap, "vkMapMemory(slab) failed (VkResult=%d)", (int)res);
            return -1;
        }
    }

    *outBuffer = (uint64_t)buffer;
    *outMemory = (uint64_t)memory;
    *outMapped = mapped;
    *outAllocSize = (uint64_t)req.size;
    return 0;
}

void nn_vk_free_slab(
    nn_vk_context* ctx,
    uint64_t buffer,
    uint64_t memory,
    int wasMapped
) {
    if (ctx == NULL || ctx->device == NULL) {
        return;
    }
    if (wasMapped && memory != VK_NULL_HANDLE) {
        ctx->vkUnmapMemory(ctx->device, (VkDeviceMemory)memory);
    }
    if (buffer != VK_NULL_HANDLE) {
        ctx->vkDestroyBuffer(ctx->device, (VkBuffer)buffer, NULL);
    }
    if (memory != VK_NULL_HANDLE) {
        ctx->vkFreeMemory(ctx->device, (VkDeviceMemory)memory, NULL);
    }
}

static int ensure_slot_staging_buffer(nn_vk_context* ctx, uint32_t slotIdx, char* errBuf, size_t errBufCap) {
    if (slotIdx >= NN_VK_TRANSFER_SLOTS) {
        set_err(errBuf, errBufCap, "invalid transfer slot index %u", slotIdx);
        return -1;
    }
    if (ctx->transferSlots[slotIdx].stagingBuffer != VK_NULL_HANDLE) {
        return 0;
    }
    uint64_t size = NN_VK_STAGING_BYTES;

    VkBufferCreateInfo bufInfo;
    memset(&bufInfo, 0, sizeof(bufInfo));
    bufInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufInfo.size = size;
    bufInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bufInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VkBuffer buffer = VK_NULL_HANDLE;
    VkResult res = ctx->vkCreateBuffer(ctx->device, &bufInfo, NULL, &buffer);
    if (res != VK_SUCCESS) {
        set_err(errBuf, errBufCap, "vkCreateBuffer(staging slot %u) failed (VkResult=%d)", slotIdx, (int)res);
        return -1;
    }

    VkMemoryRequirements req;
    ctx->vkGetBufferMemoryRequirements(ctx->device, buffer, &req);

    int32_t memType = find_memory_type(
        &ctx->memProps,
        req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    );
    if (memType < 0) {
        ctx->vkDestroyBuffer(ctx->device, buffer, NULL);
        set_err(errBuf, errBufCap, "no HOST_VISIBLE | HOST_COHERENT memory type for staging buffer");
        return -1;
    }

    VkMemoryAllocateInfo allocInfo;
    memset(&allocInfo, 0, sizeof(allocInfo));
    allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocInfo.allocationSize = req.size;
    allocInfo.memoryTypeIndex = (uint32_t)memType;

    VkDeviceMemory memory = VK_NULL_HANDLE;
    res = ctx->vkAllocateMemory(ctx->device, &allocInfo, NULL, &memory);
    if (res != VK_SUCCESS) {
        ctx->vkDestroyBuffer(ctx->device, buffer, NULL);
        set_err(errBuf, errBufCap, "vkAllocateMemory(staging slot %u) failed (VkResult=%d)", slotIdx, (int)res);
        return -1;
    }

    res = ctx->vkBindBufferMemory(ctx->device, buffer, memory, 0);
    if (res != VK_SUCCESS) {
        ctx->vkFreeMemory(ctx->device, memory, NULL);
        ctx->vkDestroyBuffer(ctx->device, buffer, NULL);
        set_err(errBuf, errBufCap, "vkBindBufferMemory(staging slot %u) failed (VkResult=%d)", slotIdx, (int)res);
        return -1;
    }

    void* mapped = NULL;
    res = ctx->vkMapMemory(ctx->device, memory, 0, req.size, 0, &mapped);
    if (res != VK_SUCCESS) {
        ctx->vkFreeMemory(ctx->device, memory, NULL);
        ctx->vkDestroyBuffer(ctx->device, buffer, NULL);
        set_err(errBuf, errBufCap, "vkMapMemory(staging slot %u) failed (VkResult=%d)", slotIdx, (int)res);
        return -1;
    }

    ctx->transferSlots[slotIdx].stagingBuffer = buffer;
    ctx->transferSlots[slotIdx].stagingMemory = memory;
    ctx->transferSlots[slotIdx].stagingMapped = mapped;
    ctx->transferSlots[slotIdx].stagingSize = size;
    return 0;
}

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
) {
    *outChunk = 0;
    if (size == 0) {
        return 0;
    }
    if (ensure_slot_staging_buffer(ctx, slotIdx, errBuf, errBufCap) != 0) {
        return -1;
    }

    uint64_t chunk = size;
    if (chunk > ctx->transferSlots[slotIdx].stagingSize) {
        chunk = ctx->transferSlots[slotIdx].stagingSize;
    }
    memcpy(ctx->transferSlots[slotIdx].stagingMapped, srcData, (size_t)chunk);

    VkResult res = ctx->vkResetFences(ctx->device, 1, &ctx->transferSlots[slotIdx].fence);
    if (res != VK_SUCCESS) {
        set_err(errBuf, errBufCap, "vkResetFences(upload) failed (VkResult=%d)", (int)res);
        return -1;
    }
    res = ctx->vkResetCommandBuffer(ctx->transferSlots[slotIdx].cmdBuf, 0);
    if (res != VK_SUCCESS) {
        set_err(errBuf, errBufCap, "vkResetCommandBuffer(upload) failed (VkResult=%d)", (int)res);
        return -1;
    }

    VkCommandBufferBeginInfo beginInfo;
    memset(&beginInfo, 0, sizeof(beginInfo));
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    res = ctx->vkBeginCommandBuffer(ctx->transferSlots[slotIdx].cmdBuf, &beginInfo);
    if (res != VK_SUCCESS) {
        set_err(errBuf, errBufCap, "vkBeginCommandBuffer(upload) failed (VkResult=%d)", (int)res);
        return -1;
    }

    VkBufferCopy region;
    region.srcOffset = 0;
    region.dstOffset = dstOffset;
    region.size = chunk;
    ctx->vkCmdCopyBuffer(
        ctx->transferSlots[slotIdx].cmdBuf,
        ctx->transferSlots[slotIdx].stagingBuffer,
        (VkBuffer)dstBuffer,
        1,
        &region
    );

    VkMemoryBarrier barrier;
    memset(&barrier, 0, sizeof(barrier));
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    ctx->vkCmdPipelineBarrier(
        ctx->transferSlots[slotIdx].cmdBuf,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        0,
        1, &barrier,
        0, NULL,
        0, NULL
    );

    res = ctx->vkEndCommandBuffer(ctx->transferSlots[slotIdx].cmdBuf);
    if (res != VK_SUCCESS) {
        set_err(errBuf, errBufCap, "vkEndCommandBuffer(upload) failed (VkResult=%d)", (int)res);
        return -1;
    }

    *outChunk = chunk;
    return 0;
}

int nn_vk_transfer_download_record(
    nn_vk_context* ctx,
    uint32_t slotIdx,
    uint64_t srcBuffer,
    uint64_t srcOffset,
    uint64_t size,
    uint64_t* outChunk,
    char* errBuf,
    size_t errBufCap
) {
    *outChunk = 0;
    if (size == 0) {
        return 0;
    }
    if (ensure_slot_staging_buffer(ctx, slotIdx, errBuf, errBufCap) != 0) {
        return -1;
    }

    uint64_t chunk = size;
    if (chunk > ctx->transferSlots[slotIdx].stagingSize) {
        chunk = ctx->transferSlots[slotIdx].stagingSize;
    }

    VkResult res = ctx->vkResetFences(ctx->device, 1, &ctx->transferSlots[slotIdx].fence);
    if (res != VK_SUCCESS) {
        set_err(errBuf, errBufCap, "vkResetFences(download) failed (VkResult=%d)", (int)res);
        return -1;
    }
    res = ctx->vkResetCommandBuffer(ctx->transferSlots[slotIdx].cmdBuf, 0);
    if (res != VK_SUCCESS) {
        set_err(errBuf, errBufCap, "vkResetCommandBuffer(download) failed (VkResult=%d)", (int)res);
        return -1;
    }

    VkCommandBufferBeginInfo beginInfo;
    memset(&beginInfo, 0, sizeof(beginInfo));
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    res = ctx->vkBeginCommandBuffer(ctx->transferSlots[slotIdx].cmdBuf, &beginInfo);
    if (res != VK_SUCCESS) {
        set_err(errBuf, errBufCap, "vkBeginCommandBuffer(download) failed (VkResult=%d)", (int)res);
        return -1;
    }

    VkMemoryBarrier preBarrier;
    memset(&preBarrier, 0, sizeof(preBarrier));
    preBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    preBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    preBarrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    ctx->vkCmdPipelineBarrier(
        ctx->transferSlots[slotIdx].cmdBuf,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        0,
        1, &preBarrier,
        0, NULL,
        0, NULL
    );

    VkBufferCopy region;
    region.srcOffset = srcOffset;
    region.dstOffset = 0;
    region.size = chunk;
    ctx->vkCmdCopyBuffer(
        ctx->transferSlots[slotIdx].cmdBuf,
        (VkBuffer)srcBuffer,
        ctx->transferSlots[slotIdx].stagingBuffer,
        1,
        &region
    );

    VkMemoryBarrier postBarrier;
    memset(&postBarrier, 0, sizeof(postBarrier));
    postBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    postBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    postBarrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    ctx->vkCmdPipelineBarrier(
        ctx->transferSlots[slotIdx].cmdBuf,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_HOST_BIT,
        0,
        1, &postBarrier,
        0, NULL,
        0, NULL
    );

    res = ctx->vkEndCommandBuffer(ctx->transferSlots[slotIdx].cmdBuf);
    if (res != VK_SUCCESS) {
        set_err(errBuf, errBufCap, "vkEndCommandBuffer(download) failed (VkResult=%d)", (int)res);
        return -1;
    }

    *outChunk = chunk;
    return 0;
}

int nn_vk_transfer_submit(
    nn_vk_context* ctx,
    uint32_t slotIdx,
    char* errBuf,
    size_t errBufCap
) {
    if (slotIdx >= NN_VK_TRANSFER_SLOTS) {
        set_err(errBuf, errBufCap, "invalid transfer slot index %u", slotIdx);
        return -1;
    }
    VkSubmitInfo submitInfo;
    memset(&submitInfo, 0, sizeof(submitInfo));
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &ctx->transferSlots[slotIdx].cmdBuf;
    uint32_t qIdx = ctx->transferQueueStart + (slotIdx % ctx->transferQueueCount);
    pthread_mutex_lock(&ctx->queueMu[qIdx]);
    VkResult res = ctx->vkQueueSubmit(ctx->queues[qIdx], 1, &submitInfo, ctx->transferSlots[slotIdx].fence);
    pthread_mutex_unlock(&ctx->queueMu[qIdx]);
    if (res != VK_SUCCESS) {
        set_err(errBuf, errBufCap, "vkQueueSubmit(transfer slot %u) failed (VkResult=%d)", slotIdx, (int)res);
        return -1;
    }
    return 0;
}

int nn_vk_transfer_wait(
    nn_vk_context* ctx,
    uint32_t slotIdx,
    char* errBuf,
    size_t errBufCap
) {
    if (slotIdx >= NN_VK_TRANSFER_SLOTS) {
        set_err(errBuf, errBufCap, "invalid transfer slot index %u", slotIdx);
        return -1;
    }
    VkResult res = ctx->vkWaitForFences(ctx->device, 1, &ctx->transferSlots[slotIdx].fence, VK_TRUE, ~0ULL);
    if (res != VK_SUCCESS) {
        set_err(errBuf, errBufCap, "vkWaitForFences(transfer slot %u) failed (VkResult=%d)", slotIdx, (int)res);
        return -1;
    }
    return 0;
}

int nn_vk_transfer_download_wait_copy(
    nn_vk_context* ctx,
    uint32_t slotIdx,
    void* dstData,
    uint64_t chunk,
    char* errBuf,
    size_t errBufCap
) {
    if (nn_vk_transfer_wait(ctx, slotIdx, errBuf, errBufCap) != 0) {
        return -1;
    }
    if (chunk > 0) {
        memcpy(dstData, ctx->transferSlots[slotIdx].stagingMapped, (size_t)chunk);
    }
    return 0;
}

static int scope_add_descriptor_pool(
    nn_vk_context* ctx,
    nn_vk_scope* scope,
    char* errBuf,
    size_t errBufCap
) {
    if (scope->descPoolCount == scope->descPoolCap) {
        size_t nextCap = scope->descPoolCap == 0 ? 4 : scope->descPoolCap * 2;
        VkDescriptorPool* next = (VkDescriptorPool*)realloc(scope->descPools, nextCap * sizeof(VkDescriptorPool));
        if (next == NULL) {
            set_err(errBuf, errBufCap, "out of host memory");
            return -1;
        }
        scope->descPools = next;
        scope->descPoolCap = nextCap;
    }

    VkDescriptorPoolSize poolSize;
    poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    poolSize.descriptorCount = NN_VK_DESC_POOL_SETS * NN_VK_MAX_BINDINGS;

    VkDescriptorPoolCreateInfo dpInfo;
    memset(&dpInfo, 0, sizeof(dpInfo));
    dpInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpInfo.maxSets = NN_VK_DESC_POOL_SETS;
    dpInfo.poolSizeCount = 1;
    dpInfo.pPoolSizes = &poolSize;

    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkResult res = ctx->vkCreateDescriptorPool(ctx->device, &dpInfo, NULL, &pool);
    if (res != VK_SUCCESS) {
        set_err(errBuf, errBufCap, "vkCreateDescriptorPool failed (VkResult=%d)", (int)res);
        return -1;
    }
    scope->descPools[scope->descPoolCount++] = pool;
    return 0;
}

static void scope_emit_compute_barrier(nn_vk_context* ctx, nn_vk_scope* scope) {
    if (scope->lastOpKind == 0) {
        return;
    }
    VkMemoryBarrier barrier;
    memset(&barrier, 0, sizeof(barrier));
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    if (scope->lastOpKind == 1) {
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        ctx->vkCmdPipelineBarrier(
            scope->cmdBuf,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0,
            1, &barrier,
            0, NULL,
            0, NULL
        );
    } else {
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        ctx->vkCmdPipelineBarrier(
            scope->cmdBuf,
            VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0,
            1, &barrier,
            0, NULL,
            0, NULL
        );
    }
}

static void scope_emit_transfer_barrier(nn_vk_context* ctx, nn_vk_scope* scope) {
    if (scope->lastOpKind == 0) {
        return;
    }
    VkMemoryBarrier barrier;
    memset(&barrier, 0, sizeof(barrier));
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    ctx->vkCmdPipelineBarrier(
        scope->cmdBuf,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        0,
        1, &barrier,
        0, NULL,
        0, NULL
    );
}

int nn_vk_scope_create(
    nn_vk_context* ctx,
    nn_vk_scope** outScope,
    char* errBuf,
    size_t errBufCap
) {
    *outScope = NULL;
    nn_vk_scope* scope = (nn_vk_scope*)calloc(1, sizeof(nn_vk_scope));
    if (scope == NULL) {
        set_err(errBuf, errBufCap, "out of host memory");
        return -1;
    }

    VkCommandPoolCreateInfo poolInfo;
    memset(&poolInfo, 0, sizeof(poolInfo));
    poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    poolInfo.queueFamilyIndex = ctx->computeQueueFamily;
    VkResult res = ctx->vkCreateCommandPool(ctx->device, &poolInfo, NULL, &scope->cmdPool);
    if (res != VK_SUCCESS) {
        set_err(errBuf, errBufCap, "vkCreateCommandPool(scope) failed (VkResult=%d)", (int)res);
        nn_vk_scope_destroy(ctx, scope);
        return -1;
    }

    VkCommandBufferAllocateInfo allocInfo;
    memset(&allocInfo, 0, sizeof(allocInfo));
    allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocInfo.commandPool = scope->cmdPool;
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = 1;
    res = ctx->vkAllocateCommandBuffers(ctx->device, &allocInfo, &scope->cmdBuf);
    if (res != VK_SUCCESS) {
        set_err(errBuf, errBufCap, "vkAllocateCommandBuffers(scope) failed (VkResult=%d)", (int)res);
        nn_vk_scope_destroy(ctx, scope);
        return -1;
    }

    VkFenceCreateInfo fenceInfo;
    memset(&fenceInfo, 0, sizeof(fenceInfo));
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    res = ctx->vkCreateFence(ctx->device, &fenceInfo, NULL, &scope->fence);
    if (res != VK_SUCCESS) {
        set_err(errBuf, errBufCap, "vkCreateFence(scope) failed (VkResult=%d)", (int)res);
        nn_vk_scope_destroy(ctx, scope);
        return -1;
    }

    if (scope_add_descriptor_pool(ctx, scope, errBuf, errBufCap) != 0) {
        nn_vk_scope_destroy(ctx, scope);
        return -1;
    }

    VkCommandBufferBeginInfo beginInfo;
    memset(&beginInfo, 0, sizeof(beginInfo));
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    res = ctx->vkBeginCommandBuffer(scope->cmdBuf, &beginInfo);
    if (res != VK_SUCCESS) {
        set_err(errBuf, errBufCap, "vkBeginCommandBuffer(scope) failed (VkResult=%d)", (int)res);
        nn_vk_scope_destroy(ctx, scope);
        return -1;
    }

    *outScope = scope;
    return 0;
}

int nn_vk_scope_reset(
    nn_vk_context* ctx,
    nn_vk_scope* scope,
    char* errBuf,
    size_t errBufCap
) {
    if (ctx == NULL || scope == NULL) {
        set_err(errBuf, errBufCap, "null context or scope");
        return -1;
    }
    VkResult res = ctx->vkResetFences(ctx->device, 1, &scope->fence);
    if (res != VK_SUCCESS) {
        set_err(errBuf, errBufCap, "vkResetFences(scope) failed (VkResult=%d)", (int)res);
        return -1;
    }
    res = ctx->vkResetCommandPool(ctx->device, scope->cmdPool, 0);
    if (res != VK_SUCCESS) {
        set_err(errBuf, errBufCap, "vkResetCommandPool(scope) failed (VkResult=%d)", (int)res);
        return -1;
    }
    /* Keep the primary descriptor pool and reset it; destroy any overflow pools. */
    if (scope->descPoolCount > 1) {
        for (size_t i = 1; i < scope->descPoolCount; i++) {
            if (scope->descPools[i] != VK_NULL_HANDLE) {
                ctx->vkDestroyDescriptorPool(ctx->device, scope->descPools[i], NULL);
                scope->descPools[i] = VK_NULL_HANDLE;
            }
        }
        scope->descPoolCount = 1;
    }
    if (scope->descPoolCount == 1 && scope->descPools[0] != VK_NULL_HANDLE) {
        res = ctx->vkResetDescriptorPool(ctx->device, scope->descPools[0], 0);
        if (res != VK_SUCCESS) {
            set_err(errBuf, errBufCap, "vkResetDescriptorPool(scope) failed (VkResult=%d)", (int)res);
            return -1;
        }
    }

    scope->hasOps = 0;
    scope->lastOpKind = 0;
    scope->boundPipeline = 0;

    VkCommandBufferBeginInfo beginInfo;
    memset(&beginInfo, 0, sizeof(beginInfo));
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    res = ctx->vkBeginCommandBuffer(scope->cmdBuf, &beginInfo);
    if (res != VK_SUCCESS) {
        set_err(errBuf, errBufCap, "vkBeginCommandBuffer(scope reset) failed (VkResult=%d)", (int)res);
        return -1;
    }
    return 0;
}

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
) {
    (void)errBuf;
    (void)errBufCap;
    if (size == 0) {
        return 0;
    }
    scope_emit_transfer_barrier(ctx, scope);
    VkBufferCopy region;
    region.srcOffset = srcOffset;
    region.dstOffset = dstOffset;
    region.size = size;
    ctx->vkCmdCopyBuffer(scope->cmdBuf, (VkBuffer)srcBuffer, (VkBuffer)dstBuffer, 1, &region);
    scope->hasOps = 1;
    scope->lastOpKind = 2;
    return 0;
}

int nn_vk_scope_update_buffer(
    nn_vk_context* ctx,
    nn_vk_scope* scope,
    uint64_t dstBuffer,
    uint64_t dstOffset,
    const void* data,
    uint64_t size,
    char* errBuf,
    size_t errBufCap
) {
    if (size == 0) {
        return 0;
    }
    if (data == NULL || (dstOffset & 3ULL) != 0ULL || (size & 3ULL) != 0ULL || size > 65536ULL) {
        set_err(errBuf, errBufCap, "invalid vkCmdUpdateBuffer args (offset=%llu size=%llu)", (unsigned long long)dstOffset, (unsigned long long)size);
        return -1;
    }
    scope_emit_transfer_barrier(ctx, scope);
    ctx->vkCmdUpdateBuffer(scope->cmdBuf, (VkBuffer)dstBuffer, (VkDeviceSize)dstOffset, (VkDeviceSize)size, data);
    scope->hasOps = 1;
    scope->lastOpKind = 2;
    return 0;
}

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
) {
    if (bindingCount == 0 || bindingCount > NN_VK_MAX_BINDINGS) {
        set_err(errBuf, errBufCap, "invalid dispatch binding count %u", bindingCount);
        return -1;
    }
    if (pushSize > NN_VK_PUSH_CONSTANT_BYTES) {
        set_err(errBuf, errBufCap, "push constant size %u exceeds limit %u", pushSize, NN_VK_PUSH_CONSTANT_BYTES);
        return -1;
    }

    VkDescriptorSetLayout layout = ctx->setLayouts[bindingCount - 1U];
    VkPipelineLayout pipeLayout = ctx->pipelineLayouts[bindingCount - 1U];

    VkDescriptorSetAllocateInfo dsAlloc;
    memset(&dsAlloc, 0, sizeof(dsAlloc));
    dsAlloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsAlloc.descriptorPool = scope->descPools[scope->descPoolCount - 1];
    dsAlloc.descriptorSetCount = 1;
    dsAlloc.pSetLayouts = &layout;

    VkDescriptorSet descSet = VK_NULL_HANDLE;
    VkResult res = ctx->vkAllocateDescriptorSets(ctx->device, &dsAlloc, &descSet);
    if (res == VK_ERROR_OUT_OF_POOL_MEMORY || res == VK_ERROR_FRAGMENTED_POOL) {
        if (scope_add_descriptor_pool(ctx, scope, errBuf, errBufCap) != 0) {
            return -1;
        }
        dsAlloc.descriptorPool = scope->descPools[scope->descPoolCount - 1];
        res = ctx->vkAllocateDescriptorSets(ctx->device, &dsAlloc, &descSet);
    }
    if (res != VK_SUCCESS) {
        set_err(errBuf, errBufCap, "vkAllocateDescriptorSets failed (VkResult=%d)", (int)res);
        return -1;
    }

    VkDescriptorBufferInfo bufInfos[NN_VK_MAX_BINDINGS];
    VkWriteDescriptorSet writes[NN_VK_MAX_BINDINGS];
    memset(bufInfos, 0, sizeof(bufInfos));
    memset(writes, 0, sizeof(writes));
    for (uint32_t i = 0; i < bindingCount; i++) {
        bufInfos[i].buffer = (VkBuffer)buffers[i];
        bufInfos[i].offset = offsets[i];
        bufInfos[i].range = ranges[i];

        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = descSet;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &bufInfos[i];
    }
    ctx->vkUpdateDescriptorSets(ctx->device, bindingCount, writes, 0, NULL);

    scope_emit_compute_barrier(ctx, scope);
    if (pipeline != scope->boundPipeline) {
        ctx->vkCmdBindPipeline(scope->cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, (VkPipeline)pipeline);
        scope->boundPipeline = pipeline;
    }
    ctx->vkCmdBindDescriptorSets(scope->cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, pipeLayout, 0, 1, &descSet, 0, NULL);
    if (pushSize > 0 && pushData != NULL) {
        ctx->vkCmdPushConstants(scope->cmdBuf, pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pushSize, pushData);
    }
    ctx->vkCmdDispatch(scope->cmdBuf, groupCountX, groupCountY, groupCountZ);
    scope->hasOps = 1;
    scope->lastOpKind = 1;
    return 0;
}

int nn_vk_scope_end(
    nn_vk_context* ctx,
    nn_vk_scope* scope,
    char* errBuf,
    size_t errBufCap
) {
    if (scope->hasOps) {
        VkMemoryBarrier hostBarrier;
        memset(&hostBarrier, 0, sizeof(hostBarrier));
        hostBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        hostBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        hostBarrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        ctx->vkCmdPipelineBarrier(
            scope->cmdBuf,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_HOST_BIT,
            0,
            1, &hostBarrier,
            0, NULL,
            0, NULL
        );
    }

    VkResult res = ctx->vkEndCommandBuffer(scope->cmdBuf);
    if (res != VK_SUCCESS) {
        set_err(errBuf, errBufCap, "vkEndCommandBuffer(scope) failed (VkResult=%d)", (int)res);
        return -1;
    }
    return 0;
}

int nn_vk_scope_submit(
    nn_vk_context* ctx,
    nn_vk_scope* scope,
    char* errBuf,
    size_t errBufCap
) {
    VkSubmitInfo submitInfo;
    memset(&submitInfo, 0, sizeof(submitInfo));
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &scope->cmdBuf;

    uint32_t qIdx = __sync_fetch_and_add(&ctx->nextComputeQueue, 1U) % ctx->computeQueueCount;
    pthread_mutex_lock(&ctx->queueMu[qIdx]);
    VkResult res = ctx->vkQueueSubmit(ctx->queues[qIdx], 1, &submitInfo, scope->fence);
    pthread_mutex_unlock(&ctx->queueMu[qIdx]);
    if (res != VK_SUCCESS) {
        set_err(errBuf, errBufCap, "vkQueueSubmit(scope) failed (VkResult=%d)", (int)res);
        return -1;
    }
    return 0;
}

int nn_vk_scope_wait(
    nn_vk_context* ctx,
    nn_vk_scope* scope,
    char* errBuf,
    size_t errBufCap
) {
    VkResult res = ctx->vkWaitForFences(ctx->device, 1, &scope->fence, VK_TRUE, ~0ULL);
    if (res != VK_SUCCESS) {
        set_err(errBuf, errBufCap, "vkWaitForFences(scope) failed (VkResult=%d)", (int)res);
        return -1;
    }
    return 0;
}

void nn_vk_scope_destroy(nn_vk_context* ctx, nn_vk_scope* scope) {
    if (scope == NULL) {
        return;
    }
    if (ctx != NULL && ctx->device != NULL) {
        if (scope->fence != VK_NULL_HANDLE) {
            ctx->vkDestroyFence(ctx->device, scope->fence, NULL);
        }
        for (size_t i = 0; i < scope->descPoolCount; i++) {
            if (scope->descPools[i] != VK_NULL_HANDLE) {
                ctx->vkDestroyDescriptorPool(ctx->device, scope->descPools[i], NULL);
            }
        }
        if (scope->cmdPool != VK_NULL_HANDLE) {
            ctx->vkDestroyCommandPool(ctx->device, scope->cmdPool, NULL);
        }
    }
    free(scope->descPools);
    free(scope);
}
