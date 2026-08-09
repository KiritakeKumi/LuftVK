#include "nlm_engine.h"

#include <cfloat>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "pack_spv.h"
#include "distance_spv.h"
#include "hblur_spv.h"
#include "vblur_spv.h"
#include "accum_spv.h"
#include "finish_spv.h"
#include "unpack_spv.h"

namespace luftvk {
namespace {

VkDeviceSize alignUp(VkDeviceSize v, VkDeviceSize a)
{
    return a ? ((v + a - 1) / a) * a : v;
}

uint32_t ceilDiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

bool wantProfiling()
{
    const char *e = std::getenv("LUFTVK_PROFILE");
    return e && e[0] && e[0] != '0';
}

uint64_t elapsedUs(std::chrono::steady_clock::time_point begin,
                   std::chrono::steady_clock::time_point end)
{
    return (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(end - begin).count();
}

uint64_t timestampDelta(uint64_t begin, uint64_t end, uint32_t validBits)
{
    if (validBits >= 64)
        return end - begin;
    const uint64_t mask = (1ull << validBits) - 1ull;
    return (end - begin) & mask;
}

struct SpecData {
    uint32_t localX;
    uint32_t localY;
    int32_t  dimX;
    int32_t  dimY;
    int32_t  s;
    int32_t  channels;
    int32_t  ref;
    int32_t  wmode;
    float    h2InvNorm;
    float    wref;
    uint32_t blockResult;
    int32_t  rowWords;
    int32_t  bits;
    int32_t  isFloat;
    float    maxVal;
};

const VkSpecializationMapEntry kSpecEntries[] = {
    { 0,  offsetof(SpecData, localX),      sizeof(uint32_t) },
    { 1,  offsetof(SpecData, localY),      sizeof(uint32_t) },
    { 2,  offsetof(SpecData, dimX),        sizeof(int32_t)  },
    { 3,  offsetof(SpecData, dimY),        sizeof(int32_t)  },
    { 4,  offsetof(SpecData, s),           sizeof(int32_t)  },
    { 5,  offsetof(SpecData, channels),    sizeof(int32_t)  },
    { 6,  offsetof(SpecData, ref),         sizeof(int32_t)  },
    { 7,  offsetof(SpecData, wmode),       sizeof(int32_t)  },
    { 8,  offsetof(SpecData, h2InvNorm),   sizeof(float)    },
    { 9,  offsetof(SpecData, wref),        sizeof(float)    },
    { 10, offsetof(SpecData, blockResult), sizeof(uint32_t) },
    { 11, offsetof(SpecData, rowWords),    sizeof(int32_t)  },
    { 12, offsetof(SpecData, bits),        sizeof(int32_t)  },
    { 13, offsetof(SpecData, isFloat),     sizeof(int32_t)  },
    { 14, offsetof(SpecData, maxVal),      sizeof(float)    },
};

struct PushQ {
    int32_t qx;
    int32_t qy;
};

}

std::unique_ptr<NlmEngine> NlmEngine::create(const Params &p, std::string &err)
{
    std::unique_ptr<NlmEngine> e(new NlmEngine());
    e->p_ = p;
    if (!e->init(err))
        return nullptr;
    return e;
}

NlmEngine::~NlmEngine()
{
    if (!ctx_)
        return;
    ctx_->vk.vkDeviceWaitIdle(ctx_->device);

    if (fence_) ctx_->vk.vkDestroyFence(ctx_->device, fence_, nullptr);
    if (profileQueries_)
        ctx_->vk.vkDestroyQueryPool(ctx_->device, profileQueries_, nullptr);
    if (profileCmd_)
        ctx_->vk.vkFreeCommandBuffers(ctx_->device, ctx_->commandPool, 1, &profileCmd_);
    if (cmd_)   ctx_->vk.vkFreeCommandBuffers(ctx_->device, ctx_->commandPool, 1, &cmd_);
    if (pool_)  ctx_->vk.vkDestroyDescriptorPool(ctx_->device, pool_, nullptr);

    progPack_.destroy(*ctx_);
    progDist_.destroy(*ctx_);
    progHblur_.destroy(*ctx_);
    progVblur_.destroy(*ctx_);
    progAccum_.destroy(*ctx_);
    progFinish_.destroy(*ctx_);
    progUnpack_.destroy(*ctx_);

    for (int c = 0; c < 3; ++c) {
        destroyBuffer(*ctx_, u1s_[c]);
        destroyBuffer(*ctx_, u1r_[c]);
        destroyBuffer(*ctx_, u2_[c]);
        destroyBuffer(*ctx_, uz_[c]);
        destroyBuffer(*ctx_, raw_[c]);
        destroyBuffer(*ctx_, rawRef_[c]);
        destroyBuffer(*ctx_, out_[c]);
    }
    destroyBuffer(*ctx_, u4a_);
    destroyBuffer(*ctx_, u4b_);
    destroyBuffer(*ctx_, u2w_);
    destroyBuffer(*ctx_, u5_);
}

bool NlmEngine::init(std::string &err)
{
    channels_ = p_.numChannels();
    slices_   = p_.numSlices();
    profileEnabled_ = wantProfiling();

    {
        const int fmt = p_.sampleFormatCode();
        if (fmt == 1)
            u1Slots_ = channels_;
        else if (fmt == 2 || p_.bitsPerSample > 8)
            u1Slots_ = (channels_ + 1) / 2;
        else
            u1Slots_ = 1;
    }

    ctx_ = VkContext::create(p_.deviceId, p_.deviceType, err);
    if (!ctx_)
        return false;

    const DeviceCaps &caps = ctx_->caps;

    const uint64_t pixels = (uint64_t)p_.width * (uint64_t)p_.height;
    planeBytes_ = pixels * 4;
    if (planeBytes_ > caps.maxStorageBufferRange) {
        err = "resolution " + std::to_string(p_.width) + "x" + std::to_string(p_.height) +
              " needs a " + std::to_string(planeBytes_ / (1024 * 1024)) +
              " MB storage buffer binding, but this device's maxStorageBufferRange is " +
              std::to_string(caps.maxStorageBufferRange / (1024 * 1024)) + " MB";
        return false;
    }

    const VkDeviceSize align = caps.minStorageBufferOffsetAlignment
                                   ? caps.minStorageBufferOffsetAlignment : 4;
    slicePitch_ = alignUp(planeBytes_, align < 4 ? 4 : align);

    const int bps  = p_.bytesPerSample();
    rowCopyBytes_  = (size_t)p_.width * (size_t)bps;
    rowWords_      = (int)((rowCopyBytes_ + 3) / 4);
    rawRowBytes_   = (VkDeviceSize)rowWords_ * 4;
    rawPlaneBytes_ = rawRowBytes_ * (VkDeviceSize)p_.height;
    rawSlicePitch_ = alignUp(rawPlaneBytes_, align < 4 ? 4 : align);
    if (rawPlaneBytes_ > caps.maxStorageBufferRange) {
        err = "staging plane exceeds maxStorageBufferRange on this device";
        return false;
    }

    const uint32_t kMaxSetDescriptors = 13;
    if (caps.maxPerStageStorageBuffers < kMaxSetDescriptors) {
        err = std::string("device '") + caps.deviceName + "' reports "
              "maxPerStageDescriptorStorageBuffers=" +
              std::to_string(caps.maxPerStageStorageBuffers) +
              ", LuftVK needs at least " + std::to_string(kMaxSetDescriptors);
        return false;
    }

    if (!chooseBlocks(err))   return false;
    if (!createBuffers(err))  return false;
    if (!createPrograms(err)) return false;
    if (!createDescriptors(err)) return false;
    if (!recordCommands(err)) return false;

    info_.deviceName    = caps.deviceName;
    info_.driverVersion = caps.driverVersionStr;
    info_.vendorId      = caps.vendorId;
    info_.memoryPath    = caps.unifiedMemory ? "unified (device-local host-visible)"
                                             : "host-visible (PCIe)";
    info_.blockX        = (int)blurX_;
    info_.blockY        = (int)blurY_;
    info_.blockResult   = (int)blurR_;
    return true;
}

bool NlmEngine::chooseBlocks(std::string &err)
{
    const DeviceCaps &caps = ctx_->caps;
    const uint32_t maxInv  = caps.maxComputeWorkGroupInvocations;
    const uint32_t maxX    = caps.maxComputeWorkGroupSize[0];
    const uint32_t maxY    = caps.maxComputeWorkGroupSize[1];
    const uint32_t sU      = (uint32_t)p_.s;

    dstX_ = 16; dstY_ = 16;
    while (dstX_ > 1 && dstX_ > maxX) dstX_ /= 2;
    while (dstY_ > 1 && dstY_ > maxY) dstY_ /= 2;
    while (dstX_ * dstY_ > maxInv && dstY_ > 1) dstY_ /= 2;
    while (dstX_ * dstY_ > maxInv && dstX_ > 1) dstX_ /= 2;

    if (p_.oclX > 0 && p_.oclY > 0 && p_.oclR > 0) {
        blurX_ = (uint32_t)p_.oclX;
        blurY_ = (uint32_t)p_.oclY;
        blurR_ = (uint32_t)p_.oclR;
    } else {
        blurX_ = 32; blurY_ = 8; blurR_ = 3;
        while (blurX_ <= sU) blurX_ *= 2;
        while (blurY_ <= sU) blurY_ *= 2;
        while (blurX_ > maxX && blurX_ / 2 > sU) blurX_ /= 2;
        while (blurY_ > maxY && blurY_ / 2 > sU) blurY_ /= 2;
        while (blurX_ * blurY_ > maxInv && blurY_ / 2 > sU) blurY_ /= 2;
        while (blurX_ * blurY_ > maxInv && blurX_ / 2 > sU) blurX_ /= 2;
    }

    if (blurX_ <= sU || blurY_ <= sU) {
        err = "workgroup " + std::to_string(blurX_) + "x" + std::to_string(blurY_) +
              " is too small for s=" + std::to_string(p_.s) +
              " (both dimensions must exceed s); lower 's' or set ocl_x/ocl_y explicitly";
        return false;
    }
    if (blurX_ > maxX || blurY_ > maxY || blurX_ * blurY_ > maxInv) {
        err = "workgroup " + std::to_string(blurX_) + "x" + std::to_string(blurY_) +
              " exceeds device limits (max invocations " + std::to_string(maxInv) + ")";
        return false;
    }

    auto sharedBytes = [&](uint32_t r) -> uint32_t {
        uint32_t h = blurY_ * (r + 2) * blurX_ * 4;
        uint32_t v = blurX_ * ((r + 2) * blurY_ + 1) * 4;
        return h > v ? h : v;
    };
    while (blurR_ > 1 && sharedBytes(blurR_) > caps.maxComputeSharedMemorySize)
        --blurR_;
    if (sharedBytes(blurR_) > caps.maxComputeSharedMemorySize) {
        err = "even the smallest tile needs " + std::to_string(sharedBytes(1)) +
              " bytes of shared memory, device offers only " +
              std::to_string(caps.maxComputeSharedMemorySize);
        return false;
    }
    return true;
}

bool NlmEngine::createBuffers(std::string &err)
{
    const VkDeviceSize u1Size  = slicePitch_ * (VkDeviceSize)slices_;
    const VkDeviceSize rawSize = rawSlicePitch_ * (VkDeviceSize)slices_;

    for (int c = 0; c < u1Slots_; ++c) {
        if (!createBuffer(*ctx_, u1Size, BufferKind::DeviceOnly, false, u1s_[c], err)) return false;
        if (p_.hasRef && !createBuffer(*ctx_, u1Size, BufferKind::DeviceOnly, false, u1r_[c], err))
            return false;
    }

    for (int c = 0; c < channels_; ++c) {
        if (!createBuffer(*ctx_, planeBytes_, BufferKind::DeviceOnly, true,  u2_[c], err)) return false;
        if (!createBuffer(*ctx_, planeBytes_, BufferKind::DeviceOnly, false, uz_[c], err)) return false;
        if (!createBuffer(*ctx_, rawSize, BufferKind::HostWrite, false, raw_[c], err)) return false;
        if (p_.hasRef && !createBuffer(*ctx_, rawSize, BufferKind::HostWrite, false, rawRef_[c], err))
            return false;
        if (!createBuffer(*ctx_, rawPlaneBytes_, BufferKind::HostRead, false, out_[c], err))
            return false;
    }
    if (!createBuffer(*ctx_, slicePitch_ * (VkDeviceSize)slices_, BufferKind::DeviceOnly, false, u4a_, err))
        return false;
    if (!createBuffer(*ctx_, slicePitch_ * (VkDeviceSize)slices_, BufferKind::DeviceOnly, false, u4b_, err))
        return false;
    if (!createBuffer(*ctx_, planeBytes_, BufferKind::DeviceOnly, true, u2w_, err)) return false;
    if (!createBuffer(*ctx_, planeBytes_, BufferKind::DeviceOnly, true, u5_,  err)) return false;
    return true;
}

bool NlmEngine::createPrograms(std::string &err)
{
    SpecData base{};
    base.localX      = dstX_;
    base.localY      = dstY_;
    base.dimX        = p_.width;
    base.dimY        = p_.height;
    base.s           = p_.s;
    base.channels    = channels_;
    base.ref         = channelModeToRef(p_.channels);
    base.wmode       = p_.wmode;
    base.h2InvNorm   = p_.h2InvNorm();
    base.wref        = p_.wref;
    base.blockResult = blurR_;
    base.rowWords    = rowWords_;
    base.bits        = p_.bitsPerSample;
    base.isFloat     = p_.sampleFormatCode();
    base.maxVal      = p_.maxSampleValue();

    SpecData blur = base;
    blur.localX = blurX_;
    blur.localY = blurY_;

    VkSpecializationInfo specDst{};
    specDst.mapEntryCount = (uint32_t)(sizeof(kSpecEntries) / sizeof(kSpecEntries[0]));
    specDst.pMapEntries   = kSpecEntries;
    specDst.dataSize      = sizeof(SpecData);
    specDst.pData         = &base;

    VkSpecializationInfo specBlur = specDst;
    specBlur.pData = &blur;

    const uint32_t pushSize = (uint32_t)sizeof(PushQ);

    if (!createComputeProgram(*ctx_, pack_spv, pack_spv_size, {3, 3}, 0,
                              &specDst, "pack.comp", progPack_, err)) return false;
    if (!createComputeProgram(*ctx_, distance_spv, distance_spv_size, {3, 3, 1}, pushSize,
                              &specDst, "distance.comp", progDist_, err)) return false;
    if (!createComputeProgram(*ctx_, hblur_spv, hblur_spv_size, {1, 1}, 0,
                              &specBlur, "hblur.comp", progHblur_, err)) return false;
    if (!createComputeProgram(*ctx_, vblur_spv, vblur_spv_size, {1, 1}, 0,
                              &specBlur, "vblur.comp", progVblur_, err)) return false;
    if (!createComputeProgram(*ctx_, accum_spv, accum_spv_size, {3, 3, 1, 1, 3, 1, 1}, pushSize,
                              &specDst, "accum.comp", progAccum_, err)) return false;
    if (!createComputeProgram(*ctx_, finish_spv, finish_spv_size, {3, 3, 1, 1, 3}, 0,
                              &specDst, "finish.comp", progFinish_, err)) return false;
    if (!createComputeProgram(*ctx_, unpack_spv, unpack_spv_size, {3, 3}, 0,
                              &specDst, "unpack.comp", progUnpack_, err)) return false;
    return true;
}

bool NlmEngine::createDescriptors(std::string &err)
{
    const int d = p_.d;

    const uint32_t packSets  = (uint32_t)slices_ * (p_.hasRef ? 2u : 1u);
    const uint32_t distSets  = (uint32_t)(d + 1) + (uint32_t)d;
    const uint32_t blurSets  = (uint32_t)(d + 1) * 2;
    const uint32_t accumSets = (uint32_t)(d + 1);
    const uint32_t totalSets = packSets + distSets + blurSets + accumSets + 2;

    const uint32_t totalDescriptors =
        packSets  * progPack_.descriptorCount  +
        distSets  * progDist_.descriptorCount  +
        (uint32_t)(d + 1) * progHblur_.descriptorCount +
        (uint32_t)(d + 1) * progVblur_.descriptorCount +
        accumSets * progAccum_.descriptorCount +
        progFinish_.descriptorCount + progUnpack_.descriptorCount;

    VkDescriptorPoolSize poolSize{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, totalDescriptors };
    VkDescriptorPoolCreateInfo dpCI{};
    dpCI.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpCI.maxSets       = totalSets;
    dpCI.poolSizeCount = 1;
    dpCI.pPoolSizes    = &poolSize;
    if (ctx_->vk.vkCreateDescriptorPool(ctx_->device, &dpCI, nullptr, &pool_) != VK_SUCCESS) {
        err = "vkCreateDescriptorPool failed";
        return false;
    }

    auto alloc = [&](VkDescriptorSetLayout layout, VkDescriptorSet &set) -> bool {
        VkDescriptorSetAllocateInfo ai{};
        ai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool     = pool_;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts        = &layout;
        if (ctx_->vk.vkAllocateDescriptorSets(ctx_->device, &ai, &set) != VK_SUCCESS) {
            err = "vkAllocateDescriptorSets failed";
            return false;
        }
        return true;
    };

    auto chanRanges = [&](Buffer *bufs, VkDeviceSize offset, VkDeviceSize range) {
        std::vector<BufRange> v(3);
        for (int c = 0; c < 3; ++c) {
            const Buffer &b = bufs[c < channels_ ? c : 0];
            v[c] = { b.buffer, offset, range };
        }
        return v;
    };
    auto u1Ranges = [&](Buffer *bufs, VkDeviceSize offset, VkDeviceSize range) {
        std::vector<BufRange> v(3);
        for (int c = 0; c < 3; ++c) {
            const Buffer &b = bufs[c < u1Slots_ ? c : 0];
            v[c] = { b.buffer, offset, range };
        }
        return v;
    };
    auto one = [](const Buffer &b, VkDeviceSize offset, VkDeviceSize range) {
        return std::vector<BufRange>{ { b.buffer, offset, range } };
    };

    Buffer *u1ref = p_.hasRef ? u1r_ : u1s_;

    dsPack_.resize(slices_);
    if (p_.hasRef) dsPackRef_.resize(slices_);
    for (int t = 0; t < slices_; ++t) {
        if (!alloc(progPack_.setLayout, dsPack_[t])) return false;
        writeDescriptor(*ctx_, dsPack_[t], 0,
                        chanRanges(raw_, rawSlicePitch_ * t, rawPlaneBytes_));
        writeDescriptor(*ctx_, dsPack_[t], 1,
                        u1Ranges(u1s_, slicePitch_ * t, planeBytes_));
        if (p_.hasRef) {
            if (!alloc(progPack_.setLayout, dsPackRef_[t])) return false;
            writeDescriptor(*ctx_, dsPackRef_[t], 0,
                            chanRanges(rawRef_, rawSlicePitch_ * t, rawPlaneBytes_));
            writeDescriptor(*ctx_, dsPackRef_[t], 1,
                            u1Ranges(u1r_, slicePitch_ * t, planeBytes_));
        }
    }

    dsDistA_.assign(d + 1, VK_NULL_HANDLE);
    dsDistB_.assign(d + 1, VK_NULL_HANDLE);
    for (int k = -d; k <= 0; ++k) {
        const int kk = k + d;
        if (!alloc(progDist_.setLayout, dsDistA_[kk])) return false;
        writeDescriptor(*ctx_, dsDistA_[kk], 0, u1Ranges(u1ref, slicePitch_ * d, planeBytes_));
        writeDescriptor(*ctx_, dsDistA_[kk], 1, u1Ranges(u1ref, slicePitch_ * (d + k), planeBytes_));
        writeDescriptor(*ctx_, dsDistA_[kk], 2, one(u4a_, slicePitch_ * d, planeBytes_));

        if (k != 0) {
            if (!alloc(progDist_.setLayout, dsDistB_[kk])) return false;
            writeDescriptor(*ctx_, dsDistB_[kk], 0, u1Ranges(u1ref, slicePitch_ * (d - k), planeBytes_));
            writeDescriptor(*ctx_, dsDistB_[kk], 1, u1Ranges(u1ref, slicePitch_ * d, planeBytes_));
            writeDescriptor(*ctx_, dsDistB_[kk], 2, one(u4a_, slicePitch_ * (d - k), planeBytes_));
        }
    }

    dsHblur_.resize(d + 1);
    dsVblur_.resize(d + 1);
    for (int t = d; t <= 2 * d; ++t) {
        const int idx = t - d;
        if (!alloc(progHblur_.setLayout, dsHblur_[idx])) return false;
        writeDescriptor(*ctx_, dsHblur_[idx], 0, one(u4a_, slicePitch_ * t, planeBytes_));
        writeDescriptor(*ctx_, dsHblur_[idx], 1, one(u4b_, slicePitch_ * t, planeBytes_));

        if (!alloc(progVblur_.setLayout, dsVblur_[idx])) return false;
        writeDescriptor(*ctx_, dsVblur_[idx], 0, one(u4b_, slicePitch_ * t, planeBytes_));
        writeDescriptor(*ctx_, dsVblur_[idx], 1, one(u4a_, slicePitch_ * t, planeBytes_));
    }

    dsAccum_.assign(d + 1, VK_NULL_HANDLE);
    for (int k = -d; k <= 0; ++k) {
        const int kk = k + d;
        if (!alloc(progAccum_.setLayout, dsAccum_[kk])) return false;
        writeDescriptor(*ctx_, dsAccum_[kk], 0, u1Ranges(u1s_, slicePitch_ * (d + k), planeBytes_));
        writeDescriptor(*ctx_, dsAccum_[kk], 1, u1Ranges(u1s_, slicePitch_ * (d - k), planeBytes_));
        writeDescriptor(*ctx_, dsAccum_[kk], 2, one(u4a_, slicePitch_ * d, planeBytes_));
        writeDescriptor(*ctx_, dsAccum_[kk], 3, one(u4a_, slicePitch_ * (d - k), planeBytes_));
        writeDescriptor(*ctx_, dsAccum_[kk], 4, chanRanges(u2_, 0, planeBytes_));
        writeDescriptor(*ctx_, dsAccum_[kk], 5, one(u2w_, 0, planeBytes_));
        writeDescriptor(*ctx_, dsAccum_[kk], 6, one(u5_,  0, planeBytes_));
    }

    if (!alloc(progFinish_.setLayout, dsFinish_)) return false;
    writeDescriptor(*ctx_, dsFinish_, 0, u1Ranges(u1s_, slicePitch_ * d, planeBytes_));
    writeDescriptor(*ctx_, dsFinish_, 1, chanRanges(u2_, 0, planeBytes_));
    writeDescriptor(*ctx_, dsFinish_, 2, one(u2w_, 0, planeBytes_));
    writeDescriptor(*ctx_, dsFinish_, 3, one(u5_,  0, planeBytes_));
    writeDescriptor(*ctx_, dsFinish_, 4, chanRanges(uz_, 0, planeBytes_));

    if (!alloc(progUnpack_.setLayout, dsUnpack_)) return false;
    writeDescriptor(*ctx_, dsUnpack_, 0, chanRanges(uz_, 0, planeBytes_));
    writeDescriptor(*ctx_, dsUnpack_, 1, chanRanges(out_, 0, rawPlaneBytes_));
    return true;
}

bool NlmEngine::recordCommands(std::string &err)
{
    VkCommandBufferAllocateInfo cbAI{};
    cbAI.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbAI.commandPool        = ctx_->commandPool;
    cbAI.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbAI.commandBufferCount = 1;
    if (ctx_->vk.vkAllocateCommandBuffers(ctx_->device, &cbAI, &cmd_) != VK_SUCCESS) {
        err = "vkAllocateCommandBuffers failed";
        return false;
    }

    VkFenceCreateInfo fCI{};
    fCI.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (ctx_->vk.vkCreateFence(ctx_->device, &fCI, nullptr, &fence_) != VK_SUCCESS) {
        err = "vkCreateFence failed";
        return false;
    }

    int dispatches = 0;
    if (!recordWorkload(cmd_, false, dispatches, err))
        return false;
    info_.dispatches = dispatches;

    const bool gpuTimestamps = profileEnabled_ && ctx_->caps.timestampValidBits != 0 &&
                               ctx_->caps.timestampPeriod > 0.0f;
    if (!gpuTimestamps)
        return true;

    VkQueryPoolCreateInfo qpCI{};
    qpCI.sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpCI.queryType  = VK_QUERY_TYPE_TIMESTAMP;
    qpCI.queryCount = 5;
    if (ctx_->vk.vkCreateQueryPool(ctx_->device, &qpCI, nullptr, &profileQueries_) != VK_SUCCESS) {
        err = "vkCreateQueryPool failed for LUFTVK_PROFILE";
        return false;
    }
    if (ctx_->vk.vkAllocateCommandBuffers(ctx_->device, &cbAI, &profileCmd_) != VK_SUCCESS) {
        err = "vkAllocateCommandBuffers failed for LUFTVK_PROFILE";
        return false;
    }

    int profiledDispatches = 0;
    if (!recordWorkload(profileCmd_, true, profiledDispatches, err))
        return false;
    if (profiledDispatches != dispatches) {
        err = "internal profiling command buffer does not match normal workload";
        return false;
    }
    return true;
}

bool NlmEngine::recordWorkload(VkCommandBuffer cmd, bool withTimestamps,
                               int &dispatches, std::string &err)
{
    auto &vk = ctx_->vk;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if (vk.vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) {
        err = "vkBeginCommandBuffer failed";
        return false;
    }

    if (withTimestamps) {
        vk.vkCmdResetQueryPool(cmd, profileQueries_, 0, 5);
        vk.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, profileQueries_, 0);
    }

    dispatches = 0;
    auto dispatch = [&](const ComputeProgram &prog, VkDescriptorSet set,
                        uint32_t gx, uint32_t gy, const PushQ *push,
                        bool barrierAfter = true) {
        vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, prog.pipeline);
        vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                   prog.pipelineLayout, 0, 1, &set, 0, nullptr);
        if (push)
            vk.vkCmdPushConstants(cmd, prog.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                  0, sizeof(PushQ), push);
        vk.vkCmdDispatch(cmd, gx, gy, 1);
        if (barrierAfter)
            computeBarrier(*ctx_, cmd);
        ++dispatches;
    };

    const uint32_t W = (uint32_t)p_.width;
    const uint32_t H = (uint32_t)p_.height;
    const uint32_t gDstX = ceilDiv(W, dstX_);
    const uint32_t gDstY = ceilDiv(H, dstY_);
    const uint32_t gHrzX = ceilDiv(W, blurR_ * blurX_);
    const uint32_t gHrzY = ceilDiv(H, blurY_);
    const uint32_t gVrtX = ceilDiv(W, blurX_);
    const uint32_t gVrtY = ceilDiv(H, blurR_ * blurY_);
    const uint32_t gUnpX = ceilDiv((uint32_t)rowWords_, dstX_);

    const float epsF = FLT_EPSILON;
    uint32_t epsBits;
    std::memcpy(&epsBits, &epsF, sizeof(epsBits));
    for (int c = 0; c < channels_; ++c)
        vk.vkCmdFillBuffer(cmd, u2_[c].buffer, 0, planeBytes_, 0u);
    vk.vkCmdFillBuffer(cmd, u2w_.buffer, 0, planeBytes_, 0u);
    vk.vkCmdFillBuffer(cmd, u5_.buffer,  0, planeBytes_, epsBits);

    VkMemoryBarrier fillBarrier{};
    fillBarrier.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    fillBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    fillBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            0, 1, &fillBarrier, 0, nullptr, 0, nullptr);
    if (withTimestamps)
        vk.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, profileQueries_, 1);

    VkMemoryBarrier hostBarrier{};
    hostBarrier.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    hostBarrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
    hostBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            0, 1, &hostBarrier, 0, nullptr, 0, nullptr);

    for (int t = 0; t < slices_; ++t) {
        dispatch(progPack_, dsPack_[t], gDstX, gDstY, nullptr, false);
        if (p_.hasRef)
            dispatch(progPack_, dsPackRef_[t], gDstX, gDstY, nullptr, false);
    }
    computeBarrier(*ctx_, cmd);
    if (withTimestamps)
        vk.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, profileQueries_, 2);

    const int d        = p_.d;
    const int a        = p_.a;
    const int spt_side = 2 * a + 1;
    const int spt_area = spt_side * spt_side;

    for (int k = -d; k <= 0; ++k) {
        const int kk = k + d;
        for (int j = -a; j <= a; ++j) {
            for (int i = -a; i <= a; ++i) {
                if (k * spt_area + j * spt_side + i >= 0)
                    continue;
                const PushQ q{ i, j };

                dispatch(progDist_, dsDistA_[kk], gDstX, gDstY, &q, false);
                const int idx = (k != 0) ? -k : 0;
                if (k != 0)
                    dispatch(progDist_, dsDistB_[kk], gDstX, gDstY, &q, false);
                computeBarrier(*ctx_, cmd);

                dispatch(progHblur_, dsHblur_[0], gHrzX, gHrzY, nullptr, false);
                if (k != 0)
                    dispatch(progHblur_, dsHblur_[idx], gHrzX, gHrzY, nullptr, false);
                computeBarrier(*ctx_, cmd);

                dispatch(progVblur_, dsVblur_[0], gVrtX, gVrtY, nullptr, false);
                if (k != 0)
                    dispatch(progVblur_, dsVblur_[idx], gVrtX, gVrtY, nullptr, false);
                computeBarrier(*ctx_, cmd);

                dispatch(progAccum_, dsAccum_[kk], gDstX, gDstY, &q);
            }
        }
    }

    dispatch(progFinish_, dsFinish_, gDstX, gDstY, nullptr);
    if (withTimestamps)
        vk.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, profileQueries_, 3);
    dispatch(progUnpack_, dsUnpack_, gUnpX, gDstY, nullptr, false);
    if (withTimestamps)
        vk.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, profileQueries_, 4);

    VkMemoryBarrier readback{};
    readback.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    readback.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    readback.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            VK_PIPELINE_STAGE_HOST_BIT,
                            0, 1, &readback, 0, nullptr, 0, nullptr);

    if (vk.vkEndCommandBuffer(cmd) != VK_SUCCESS) {
        err = "vkEndCommandBuffer failed";
        return false;
    }
    return true;
}

bool NlmEngine::process(const FrameView *window, const FrameView *refWindow,
                        const FrameOut &dst, std::string &err, ProfileReport *profile)
{
    std::lock_guard<std::mutex> lock(mutex_);
    auto &vk = ctx_->vk;
    const bool profiling = profileEnabled_ && profile;
    using Clock = std::chrono::steady_clock;
    Clock::time_point totalBegin, segmentBegin;
    if (profiling) {
        *profile = ProfileReport{};
        profile->sequence = ++profileSequence_;
        profile->gpuTimestampsSupported = profileQueries_ != VK_NULL_HANDLE;
        profile->timestampPeriodNs = ctx_->caps.timestampPeriod;
        profile->timestampValidBits = ctx_->caps.timestampValidBits;
        totalBegin = Clock::now();
        segmentBegin = totalBegin;
    }

    auto upload = [&](const FrameView *win, Buffer *bufs) {
        for (int t = 0; t < slices_; ++t) {
            for (int c = 0; c < channels_; ++c) {
                const uint8_t *src = (const uint8_t *)win[t].plane[c].data;
                uint8_t *dstp = (uint8_t *)bufs[c].mapped + rawSlicePitch_ * (VkDeviceSize)t;
                const ptrdiff_t stride = win[t].plane[c].stride;
                for (int y = 0; y < p_.height; ++y)
                    std::memcpy(dstp + rawRowBytes_ * (VkDeviceSize)y,
                                src + stride * (ptrdiff_t)y, rowCopyBytes_);
            }
        }
    };
    upload(window, raw_);
    if (p_.hasRef && refWindow)
        upload(refWindow, rawRef_);
    if (profiling) {
        auto now = Clock::now();
        profile->cpuUploadMemcpyUs = elapsedUs(segmentBegin, now);
        segmentBegin = now;
    }

    for (int c = 0; c < channels_; ++c) {
        vmaFlushAllocation(ctx_->allocator, raw_[c].alloc, 0, VK_WHOLE_SIZE);
        if (p_.hasRef)
            vmaFlushAllocation(ctx_->allocator, rawRef_[c].alloc, 0, VK_WHOLE_SIZE);
    }
    if (profiling) {
        auto now = Clock::now();
        profile->cpuFlushUs = elapsedUs(segmentBegin, now);
        segmentBegin = now;
    }

    VkCommandBuffer submitCmd = (profiling && profileCmd_) ? profileCmd_ : cmd_;
    vk.vkResetFences(ctx_->device, 1, &fence_);
    VkSubmitInfo si{};
    si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers    = &submitCmd;
    VkResult r = vk.vkQueueSubmit(ctx_->queue, 1, &si, fence_);
    if (profiling) {
        auto now = Clock::now();
        profile->cpuSubmitUs = elapsedUs(segmentBegin, now);
        segmentBegin = now;
    }
    if (r != VK_SUCCESS) {
        err = "vkQueueSubmit failed (VkResult " + std::to_string((int)r) + ")";
        return false;
    }
    r = vk.vkWaitForFences(ctx_->device, 1, &fence_, VK_TRUE, 10ull * 1000 * 1000 * 1000);
    if (profiling) {
        auto now = Clock::now();
        profile->cpuWaitUs = elapsedUs(segmentBegin, now);
        segmentBegin = now;
    }
    if (r != VK_SUCCESS) {
        err = (r == VK_TIMEOUT)
                  ? "GPU did not finish within 10 s (device lost or driver hang?)"
                  : "vkWaitForFences failed (VkResult " + std::to_string((int)r) + ")";
        return false;
    }

    if (profiling && profileQueries_) {
        uint64_t ticks[5]{};
        r = vk.vkGetQueryPoolResults(ctx_->device, profileQueries_, 0, 5,
                                     sizeof(ticks), ticks, sizeof(uint64_t),
                                     VK_QUERY_RESULT_64_BIT);
        if (r != VK_SUCCESS) {
            err = "vkGetQueryPoolResults failed (VkResult " + std::to_string((int)r) + ")";
            return false;
        }
        const uint32_t bits = ctx_->caps.timestampValidBits;
        const double nsPerTick = ctx_->caps.timestampPeriod;
        auto toUs = [&](int begin, int end) -> uint64_t {
            return (uint64_t)(timestampDelta(ticks[begin], ticks[end], bits) * nsPerTick / 1000.0);
        };
        profile->gpuClearUs     = toUs(0, 1);
        profile->gpuPackUs      = toUs(1, 2);
        profile->gpuNlmFinishUs = toUs(2, 3);
        profile->gpuUnpackUs    = toUs(3, 4);
        profile->gpuTotalUs     = toUs(0, 4);
    }

    for (int c = 0; c < channels_; ++c)
        vmaInvalidateAllocation(ctx_->allocator, out_[c].alloc, 0, VK_WHOLE_SIZE);
    if (profiling) {
        auto now = Clock::now();
        profile->cpuInvalidateUs = elapsedUs(segmentBegin, now);
        segmentBegin = now;
    }

    for (int c = 0; c < channels_; ++c) {
        uint8_t *dstp = (uint8_t *)dst.plane[c].data;
        const ptrdiff_t stride = dst.plane[c].stride;
        const uint8_t  *srcp = (const uint8_t *)out_[c].mapped;
        for (int y = 0; y < p_.height; ++y)
            std::memcpy(dstp + stride * (ptrdiff_t)y,
                        srcp + rawRowBytes_ * (VkDeviceSize)y, rowCopyBytes_);
    }
    if (profiling) {
        auto now = Clock::now();
        profile->cpuReadbackMemcpyUs = elapsedUs(segmentBegin, now);
        profile->cpuTotalUs = elapsedUs(totalBegin, now);
    }
    return true;
}

}
