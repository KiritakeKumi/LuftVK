#pragma once

#include <volk.h>

#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 1
#if defined(LUFTVK_VMA_SUBDIR)
#  include <vma/vk_mem_alloc.h>
#else
#  include <vk_mem_alloc.h>
#endif

#include <memory>
#include <string>
#include <vector>

namespace luftvk {

struct DeviceCaps {
    char        deviceName[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE] = {};
    std::string driverVersionStr;
    uint32_t    vendorId          = 0;
    uint32_t    deviceId          = 0;
    uint32_t    driverVersion     = 0;
    uint32_t    apiVersion        = 0;
    VkDriverId  driverId          = {};
    VkPhysicalDeviceType deviceType = VK_PHYSICAL_DEVICE_TYPE_OTHER;

    uint32_t maxComputeSharedMemorySize     = 16384;
    uint32_t maxComputeWorkGroupInvocations = 128;
    uint32_t maxComputeWorkGroupSize[3]     = {128, 128, 64};
    uint32_t maxStorageBufferRange          = 134217728u;
    uint32_t maxPerStageStorageBuffers      = 4;
    VkDeviceSize minStorageBufferOffsetAlignment = 256;
    uint32_t subgroupSize                   = 32;   // corrected where the driver is wrong
    float    timestampPeriod                = 0.0f;
    uint32_t timestampValidBits             = 0;
    bool     timestampComputeAndGraphics    = false;
    bool     unifiedMemory                  = false;

    // Imagination, whose driver other vendors ship under their own ids, and
    // XDX and Moore Threads whose GPUs are built on the same cores. Subgroups are 32
    // wide on Rogue and 128 on Volcanic.
    bool isPowerVR() const
    {
        return vendorId == 0x1010 || vendorId == 0x1ed5 || vendorId == 0x1eed ||
               driverId == VK_DRIVER_ID_IMAGINATION_PROPRIETARY ||
               driverId == VK_DRIVER_ID_IMAGINATION_OPEN_SOURCE_MESA;
    }
};

class VkContext {
public:

    static std::unique_ptr<VkContext> create(int deviceId,
                                             const std::string &deviceTypeHint,
                                             std::string &err);
    ~VkContext();

    VkContext(const VkContext &)            = delete;
    VkContext &operator=(const VkContext &) = delete;

    VolkDeviceTable  vk{};
    VkPhysicalDevice physical      = VK_NULL_HANDLE;
    VkDevice         device        = VK_NULL_HANDLE;
    VkQueue          queue         = VK_NULL_HANDLE;
    uint32_t         queueFamily   = 0;
    VmaAllocator     allocator     = VK_NULL_HANDLE;
    VkCommandPool    commandPool   = VK_NULL_HANDLE;
    int              physicalIndex = -1;
    DeviceCaps       caps{};

private:
    VkContext() = default;
};

}
