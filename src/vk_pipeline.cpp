#include "vk_pipeline.h"

#include <algorithm>
#include <cstring>
#include <thread>

namespace luftvk {

bool createBuffer(VkContext &ctx, VkDeviceSize size, BufferKind kind,
                  bool transferDst, Buffer &out, std::string &err)
{
    VkBufferCreateInfo bci{};
    bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size        = size;
    bci.usage       = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if (transferDst)
        bci.usage |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo aci{};

    aci.usage = VMA_MEMORY_USAGE_AUTO;
    switch (kind) {
        case BufferKind::DeviceOnly:
            bci.usage |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
            break;
        case BufferKind::HostWrite:
            aci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                        VMA_ALLOCATION_CREATE_MAPPED_BIT;
            break;
        case BufferKind::HostRead:
            aci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
                        VMA_ALLOCATION_CREATE_MAPPED_BIT;
            break;
    }

    VmaAllocationInfo info{};
    VkResult r = vmaCreateBuffer(ctx.allocator, &bci, &aci, &out.buffer, &out.alloc, &info);
    if (r != VK_SUCCESS) {
        err = "vmaCreateBuffer failed (" + std::to_string(size) + " bytes, VkResult " +
              std::to_string((int)r) + ")";
        return false;
    }
    out.mapped = info.pMappedData;
    out.size   = size;

    if (kind != BufferKind::DeviceOnly && !out.mapped) {
        err = "VMA returned an unmapped allocation for a host-visible buffer";
        return false;
    }
    return true;
}

void destroyBuffer(VkContext &ctx, Buffer &b)
{
    if (b.buffer)
        vmaDestroyBuffer(ctx.allocator, b.buffer, b.alloc);
    b = Buffer{};
}

void ComputeProgram::destroy(VkContext &ctx)
{
    if (pipeline)       ctx.vk.vkDestroyPipeline(ctx.device, pipeline, nullptr);
    if (pipelineLayout) ctx.vk.vkDestroyPipelineLayout(ctx.device, pipelineLayout, nullptr);
    if (setLayout)      ctx.vk.vkDestroyDescriptorSetLayout(ctx.device, setLayout, nullptr);
    *this = ComputeProgram{};
}

bool createComputeProgram(VkContext &ctx,
                          const uint32_t *spirv, size_t spirvBytes,
                          const std::vector<uint32_t> &bindingCounts,
                          uint32_t pushConstantSize,
                          const VkSpecializationInfo *spec,
                          const char *debugName,
                          ComputeProgram &out, std::string &err)
{
    std::vector<VkDescriptorSetLayoutBinding> binds(bindingCounts.size());
    for (size_t i = 0; i < bindingCounts.size(); ++i) {
        binds[i].binding         = (uint32_t)i;
        binds[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[i].descriptorCount = bindingCounts[i];
        binds[i].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
        out.descriptorCount     += bindingCounts[i];
    }

    VkDescriptorSetLayoutCreateInfo dslCI{};
    dslCI.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslCI.bindingCount = (uint32_t)binds.size();
    dslCI.pBindings    = binds.data();
    if (ctx.vk.vkCreateDescriptorSetLayout(ctx.device, &dslCI, nullptr, &out.setLayout) != VK_SUCCESS) {
        err = std::string("vkCreateDescriptorSetLayout failed for ") + debugName;
        return false;
    }

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset     = 0;
    pcr.size       = pushConstantSize;

    VkPipelineLayoutCreateInfo plCI{};
    plCI.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plCI.setLayoutCount         = 1;
    plCI.pSetLayouts            = &out.setLayout;
    plCI.pushConstantRangeCount = pushConstantSize ? 1 : 0;
    plCI.pPushConstantRanges    = pushConstantSize ? &pcr : nullptr;
    if (ctx.vk.vkCreatePipelineLayout(ctx.device, &plCI, nullptr, &out.pipelineLayout) != VK_SUCCESS) {
        err = std::string("vkCreatePipelineLayout failed for ") + debugName;
        return false;
    }

    VkShaderModuleCreateInfo smCI{};
    smCI.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smCI.codeSize = spirvBytes;
    smCI.pCode    = spirv;
    VkShaderModule module = VK_NULL_HANDLE;
    if (ctx.vk.vkCreateShaderModule(ctx.device, &smCI, nullptr, &module) != VK_SUCCESS) {
        err = std::string("vkCreateShaderModule failed for ") + debugName;
        return false;
    }

    VkComputePipelineCreateInfo cpCI{};
    cpCI.sType                     = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpCI.stage.sType               = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpCI.stage.stage               = VK_SHADER_STAGE_COMPUTE_BIT;
    cpCI.stage.module              = module;
    cpCI.stage.pName               = "main";
    cpCI.stage.pSpecializationInfo = spec;
    cpCI.layout                    = out.pipelineLayout;

    VkResult r = ctx.vk.vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpCI,
                                                 nullptr, &out.pipeline);
    ctx.vk.vkDestroyShaderModule(ctx.device, module, nullptr);
    if (r != VK_SUCCESS) {

        err = std::string("vkCreateComputePipelines failed for ") + debugName +
              " (VkResult " + std::to_string((int)r) + ")";
        return false;
    }
    return true;
}

void writeDescriptor(VkContext &ctx, VkDescriptorSet set, uint32_t binding,
                     const std::vector<BufRange> &ranges)
{
    std::vector<VkDescriptorBufferInfo> infos(ranges.size());
    for (size_t i = 0; i < ranges.size(); ++i) {
        infos[i].buffer = ranges[i].buffer;
        infos[i].offset = ranges[i].offset;
        infos[i].range  = ranges[i].range;
    }
    VkWriteDescriptorSet w{};
    w.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet          = set;
    w.dstBinding      = binding;
    w.descriptorCount = (uint32_t)infos.size();
    w.descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w.pBufferInfo     = infos.data();
    ctx.vk.vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
}

void computeBarrier(VkContext &ctx, VkCommandBuffer cmd)
{

    VkMemoryBarrier mb{};
    mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    ctx.vk.vkCmdPipelineBarrier(cmd,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                0, 1, &mb, 0, nullptr, 0, nullptr);
}

VkResult FenceWaiter::wait(VkContext &ctx, VkFence fence)
{
    using Clock = std::chrono::steady_clock;
    using std::chrono::milliseconds;
    constexpr milliseconds kMargin{20};             // a timer tick and some slack
    constexpr uint64_t     kTimeoutNs = 10ull * 1000 * 1000 * 1000;

    const auto begin = Clock::now();
    VkResult   r     = VK_NOT_READY;
    if (expected_ > kMargin) {
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(expected_ - kMargin);
        r = ctx.vk.vkWaitForFences(ctx.device, 1, &fence, VK_TRUE, (uint64_t)ns.count());
        if (r == VK_TIMEOUT)
            r = VK_NOT_READY;
    }
    const auto pollUntil = Clock::now() + 2 * kMargin;
    while (r == VK_NOT_READY) {
        r = ctx.vk.vkGetFenceStatus(ctx.device, fence);
        if (r != VK_NOT_READY)
            break;
        if (Clock::now() >= pollUntil) {
            r = ctx.vk.vkWaitForFences(ctx.device, 1, &fence, VK_TRUE, kTimeoutNs);
            break;
        }
        std::this_thread::yield();
    }
    // Bounded, so that one stalled frame does not make the next ones block late.
    expected_ = std::min<Clock::duration>(Clock::now() - begin, milliseconds(1000));
    return r;
}

}
