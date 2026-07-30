#pragma once

#include "vk_context.h"

#include <string>
#include <vector>

namespace luftvk {

struct Buffer {
    VkBuffer      buffer = VK_NULL_HANDLE;
    VmaAllocation alloc  = VK_NULL_HANDLE;
    void         *mapped = nullptr;
    VkDeviceSize  size   = 0;
};

enum class BufferKind {
    DeviceOnly,
    HostWrite,
    HostRead,
};

bool createBuffer(VkContext &ctx, VkDeviceSize size, BufferKind kind,
                  bool transferDst, Buffer &out, std::string &err);
void destroyBuffer(VkContext &ctx, Buffer &b);

struct ComputeProgram {
    VkDescriptorSetLayout setLayout      = VK_NULL_HANDLE;
    VkPipelineLayout      pipelineLayout = VK_NULL_HANDLE;
    VkPipeline            pipeline       = VK_NULL_HANDLE;
    uint32_t              descriptorCount = 0;

    void destroy(VkContext &ctx);
};

bool createComputeProgram(VkContext &ctx,
                          const uint32_t *spirv, size_t spirvBytes,
                          const std::vector<uint32_t> &bindingCounts,
                          uint32_t pushConstantSize,
                          const VkSpecializationInfo *spec,
                          const char *debugName,
                          ComputeProgram &out, std::string &err);

struct BufRange {
    VkBuffer     buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize range  = 0;
};

void writeDescriptor(VkContext &ctx, VkDescriptorSet set, uint32_t binding,
                     const std::vector<BufRange> &ranges);

void computeBarrier(VkContext &ctx, VkCommandBuffer cmd);

}
