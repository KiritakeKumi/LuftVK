#include "deint_engine.h"

#include <cstring>

#include "bwdif_spv.h"

namespace luftvk {
namespace {

// 128 invocations is the minimum every Vulkan device guarantees.
constexpr uint32_t kLocalX = 16;
constexpr uint32_t kLocalY = 8;

struct SpecData {
    uint32_t localX;
    uint32_t localY;
    int32_t  bits;
    int32_t  isFloat;
    float    maxVal;
};

const VkSpecializationMapEntry kSpecEntries[] = {
    { 0,  offsetof(SpecData, localX),  sizeof(uint32_t) },
    { 1,  offsetof(SpecData, localY),  sizeof(uint32_t) },
    { 12, offsetof(SpecData, bits),    sizeof(int32_t)  },
    { 13, offsetof(SpecData, isFloat), sizeof(int32_t)  },
    { 14, offsetof(SpecData, maxVal),  sizeof(float)    },
};

struct Push {
    int32_t height;
    int32_t rowWords;
    int32_t keepParity;
    int32_t firstField;
    int32_t intra;
};

}

std::unique_ptr<DeintEngine> DeintEngine::create(const DeintParams &p, std::string &err)
{
    std::unique_ptr<DeintEngine> e(new DeintEngine());
    e->p_ = p;
    if (!e->init(err))
        return nullptr;
    return e;
}

DeintEngine::~DeintEngine()
{
    if (!ctx_)
        return;
    ctx_->vk.vkDeviceWaitIdle(ctx_->device);
    if (fence_) ctx_->vk.vkDestroyFence(ctx_->device, fence_, nullptr);
    if (cmd_)   ctx_->vk.vkFreeCommandBuffers(ctx_->device, ctx_->commandPool, 1, &cmd_);
    if (pool_)  ctx_->vk.vkDestroyDescriptorPool(ctx_->device, pool_, nullptr);
    prog_.destroy(*ctx_);
    for (Buffer &b : slot_)
        destroyBuffer(*ctx_, b);
    destroyBuffer(*ctx_, out_);
}

bool DeintEngine::init(std::string &err)
{
    ctx_ = VkContext::create(p_.deviceId, "AUTO", err);
    if (!ctx_)
        return false;
    auto &vk = ctx_->vk;

    Params fmt;
    fmt.sampleType    = p_.sampleType;
    fmt.bitsPerSample = p_.bitsPerSample;

    const VkDeviceSize align = ctx_->caps.minStorageBufferOffsetAlignment > 4
                                   ? ctx_->caps.minStorageBufferOffsetAlignment : 4;
    VkDeviceSize total = 0;
    for (int c = 0; c < p_.numPlanes; ++c) {
        PlaneLayout &l = plane_[c];
        l.rowCopy  = (size_t)p_.width[c] * (size_t)fmt.bytesPerSample();
        l.rowBytes = (l.rowCopy + 3) / 4 * 4;
        l.bytes    = (VkDeviceSize)l.rowBytes * (VkDeviceSize)p_.height[c];
        l.offset   = total;
        total      = (total + l.bytes + align - 1) / align * align;
        if (l.bytes > ctx_->caps.maxStorageBufferRange) {
            err = "a plane exceeds maxStorageBufferRange on this device";
            return false;
        }
    }
    for (Buffer &b : slot_)
        if (!createBuffer(*ctx_, total, BufferKind::HostWrite, false, b, err)) return false;
    if (!createBuffer(*ctx_, total, BufferKind::HostRead, false, out_, err)) return false;

    SpecData sd{ kLocalX, kLocalY, p_.bitsPerSample, fmt.sampleFormatCode(), fmt.maxSampleValue() };
    VkSpecializationInfo spec{};
    spec.mapEntryCount = (uint32_t)(sizeof(kSpecEntries) / sizeof(kSpecEntries[0]));
    spec.pMapEntries   = kSpecEntries;
    spec.dataSize      = sizeof(sd);
    spec.pData         = &sd;
    if (!createComputeProgram(*ctx_, bwdif_spv, bwdif_spv_size, {1, 1, 1, 1}, sizeof(Push),
                              &spec, "bwdif.comp", prog_, err)) return false;

    VkDescriptorPoolSize poolSize{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                   (uint32_t)p_.numPlanes * prog_.descriptorCount };
    VkDescriptorPoolCreateInfo dpCI{};
    dpCI.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpCI.maxSets       = (uint32_t)p_.numPlanes;
    dpCI.poolSizeCount = 1;
    dpCI.pPoolSizes    = &poolSize;
    if (vk.vkCreateDescriptorPool(ctx_->device, &dpCI, nullptr, &pool_) != VK_SUCCESS) {
        err = "vkCreateDescriptorPool failed";
        return false;
    }
    for (int c = 0; c < p_.numPlanes; ++c) {
        VkDescriptorSetAllocateInfo ai{};
        ai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool     = pool_;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts        = &prog_.setLayout;
        if (vk.vkAllocateDescriptorSets(ctx_->device, &ai, &sets_[c]) != VK_SUCCESS) {
            err = "vkAllocateDescriptorSets failed";
            return false;
        }
        writeDescriptor(*ctx_, sets_[c], 3, { { out_.buffer, plane_[c].offset, plane_[c].bytes } });
    }

    VkCommandBufferAllocateInfo cbAI{};
    cbAI.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbAI.commandPool        = ctx_->commandPool;
    cbAI.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbAI.commandBufferCount = 1;
    if (vk.vkAllocateCommandBuffers(ctx_->device, &cbAI, &cmd_) != VK_SUCCESS) {
        err = "vkAllocateCommandBuffers failed";
        return false;
    }
    VkFenceCreateInfo fCI{};
    fCI.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vk.vkCreateFence(ctx_->device, &fCI, nullptr, &fence_) != VK_SUCCESS) {
        err = "vkCreateFence failed";
        return false;
    }
    return true;
}

int DeintEngine::residentSlot(const DeintJob &job, int which, const bool (&pinned)[3]) const
{
    for (int s = 0; s < 3; ++s)
        if (slotFrame_[s] == job.frame[which])
            return s;
    // Any slot will do that neither holds a frame of this job nor was just
    // assigned one; three slots for at most three frames always leave one.
    for (int s = 0; s < 3; ++s) {
        bool wanted = pinned[s];
        for (int f : job.frame)
            wanted = wanted || slotFrame_[s] == f;
        if (!wanted)
            return s;
    }
    return -1;
}

void DeintEngine::upload(const FrameView &src, Buffer &slot)
{
    for (int c = 0; c < p_.numPlanes; ++c) {
        const PlaneLayout &l = plane_[c];
        const uint8_t *s = (const uint8_t *)src.plane[c].data;
        uint8_t       *d = (uint8_t *)slot.mapped + l.offset;
        for (int y = 0; y < p_.height[c]; ++y)
            std::memcpy(d + l.rowBytes * (size_t)y, s + src.plane[c].stride * (ptrdiff_t)y, l.rowCopy);
    }
    vmaFlushAllocation(ctx_->allocator, slot.alloc, 0, VK_WHOLE_SIZE);
}

bool DeintEngine::process(const DeintJob &job, const FrameOut &dst, std::string &err)
{
    std::lock_guard<std::mutex> lock(mutex_);
    auto &vk = ctx_->vk;

    int  slotOf[3];
    bool pinned[3] = {false, false, false};
    for (int i = 0; i < 3; ++i) {
        const int s = residentSlot(job, i, pinned);
        if (s < 0) {
            err = "internal error: no free upload slot";
            return false;
        }
        if (slotFrame_[s] != job.frame[i]) {
            upload(job.view[i], slot_[s]);
            slotFrame_[s] = job.frame[i];
        }
        pinned[s] = true;
        slotOf[i] = s;
    }

    vk.vkResetCommandPool(ctx_->device, ctx_->commandPool, 0);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vk.vkBeginCommandBuffer(cmd_, &bi) != VK_SUCCESS) {
        err = "vkBeginCommandBuffer failed";
        return false;
    }
    vk.vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, prog_.pipeline);
    for (int c = 0; c < p_.numPlanes; ++c) {
        const PlaneLayout &l = plane_[c];
        for (uint32_t i = 0; i < 3; ++i)
            writeDescriptor(*ctx_, sets_[c], i, { { slot_[slotOf[i]].buffer, l.offset, l.bytes } });
        const Push push{ p_.height[c], (int32_t)(l.rowBytes / 4), job.keepTop ? 0 : 1,
                         job.firstField ? 1 : 0, job.intra ? 1 : 0 };
        vk.vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, prog_.pipelineLayout,
                                   0, 1, &sets_[c], 0, nullptr);
        vk.vkCmdPushConstants(cmd_, prog_.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                              0, sizeof(push), &push);
        vk.vkCmdDispatch(cmd_, ((uint32_t)push.rowWords + kLocalX - 1) / kLocalX,
                         ((uint32_t)push.height + kLocalY - 1) / kLocalY, 1);
    }
    VkMemoryBarrier readback{};
    readback.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    readback.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    readback.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vk.vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                            0, 1, &readback, 0, nullptr, 0, nullptr);
    if (vk.vkEndCommandBuffer(cmd_) != VK_SUCCESS) {
        err = "vkEndCommandBuffer failed";
        return false;
    }

    vk.vkResetFences(ctx_->device, 1, &fence_);
    VkSubmitInfo si{};
    si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers    = &cmd_;
    VkResult r = vk.vkQueueSubmit(ctx_->queue, 1, &si, fence_);
    if (r != VK_SUCCESS) {
        err = "vkQueueSubmit failed (VkResult " + std::to_string((int)r) + ")";
        return false;
    }
    r = fenceWaiter_.wait(*ctx_, fence_);
    if (r != VK_SUCCESS) {
        err = (r == VK_TIMEOUT)
                  ? "GPU did not finish within 10 s (device lost or driver hang?)"
                  : "vkWaitForFences failed (VkResult " + std::to_string((int)r) + ")";
        return false;
    }

    vmaInvalidateAllocation(ctx_->allocator, out_.alloc, 0, VK_WHOLE_SIZE);
    for (int c = 0; c < p_.numPlanes; ++c) {
        const PlaneLayout &l = plane_[c];
        const uint8_t *s = (const uint8_t *)out_.mapped + l.offset;
        uint8_t       *d = (uint8_t *)dst.plane[c].data;
        for (int y = 0; y < p_.height[c]; ++y)
            std::memcpy(d + dst.plane[c].stride * (ptrdiff_t)y, s + l.rowBytes * (size_t)y, l.rowCopy);
    }
    return true;
}

}
