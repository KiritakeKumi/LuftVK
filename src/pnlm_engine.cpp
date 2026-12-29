#include "pnlm_engine.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "motion_down_spv.h"
#include "motion_refine_spv.h"
#include "motion_search_spv.h"
#include "pnlm_group_spv.h"
#include "pnlm_load_spv.h"
#include "pnlm_merge_spv.h"

namespace luftvk {
namespace {

constexpr int kMatches   = 15;      // similar patches averaged with each patch
constexpr int kBlockSide = 7;       // patches along the side of a block
constexpr int kStep      = 3;

// 128 invocations is the minimum every Vulkan device guarantees, and what
// GPUs with 128 lanes run as a single thread group.
constexpr uint32_t kPlaneX = 16;
constexpr uint32_t kPlaneY = 8;
constexpr uint32_t kSearchLocal = 64;

constexpr int kHalfRange = 2;       // refinement of the motion at half and full size
constexpr int kFullRange = 2;

// What one submission may hold: samples to load, blocks to find the motion of,
// and channels times candidates of all its patches.
constexpr int64_t kLoadWork   = 32ll << 20;
constexpr int     kMotionWork = 100000;
constexpr int64_t kGroupWork  = 16ll << 20;

uint32_t ceilDiv(int64_t a, int64_t b) { return (uint32_t)((a + b - 1) / b); }

}

struct PnlmEngine::Spec {
    uint32_t localX = kPlaneX, localY = kPlaneY;
    int32_t  dimX = 1, dimY = 1;
    int32_t  channels = 1;
    int32_t  rowWords = 1;
    int32_t  bits = 8, isFloat = 0;
    float    maxVal = 255.0f;
    int32_t  pad = 0, srcStride = 1, srcSlot = 1;
    int32_t  slots = 1, searchA = 2, matches = kMatches, idBits = 9;
    float    wSub = 0.0f, wInv = 1.0f, vInv = 1.0f;
    int32_t  patchesX = 1, patchesY = 1, blocksX = 1, blocksY = 1, estRows = 1;
    int32_t  motion = 0, pyrW1 = 1, pyrW2 = 1, pyrOff2 = 0, pyrSlot = 1;
    int32_t  level = 0, cell = 3, range = 2;
    float    margin = 0.0f, dFloor = 0.0f, pyrBias = 0.0f;
};

struct PnlmEngine::Push {
    int32_t slotBase = 0;
    int32_t tFirst = 0, tLast = 0, tCenter = 0;
    int32_t row0 = 0, row1 = 0;
    int32_t slot = 0, level = 0;
};

bool PnlmParams::validate(std::string &err) const
{
    if (d < 0 || d > 7)      { err = "'d' must be in range [0, 7]!";     return false; }
    if (a < 1 || a > 8)      { err = "'a' must be in range [1, 8]!";     return false; }
    if (!(sigma > 0.0f) || !std::isfinite(sigma)) {
        err = "'sigma' must be greater than 0!";
        return false;
    }
    if (deviceId < 0)        { err = "'device_id' must be greater than or equal to 0!"; return false; }
    if (width <= 0 || height <= 0) { err = "clip has no dimensions!"; return false; }
    if (width > 8192 || height > 8192) {
        err = "8192x8192 is the highest resolution supported!";
        return false;
    }
    if (sampleType == SampleType::Integer ? (bitsPerSample < 8 || bitsPerSample > 16)
                                          : (bitsPerSample != 16 && bitsPerSample != 32)) {
        err = "P8 to P16, Half and Single are supported!";
        return false;
    }
    return true;
}

std::unique_ptr<PnlmEngine> PnlmEngine::create(const PnlmParams &p, std::string &err)
{
    if (!p.validate(err))
        return nullptr;
    std::unique_ptr<PnlmEngine> e(new PnlmEngine());
    e->p_ = p;
    if (!e->init(err))
        return nullptr;
    return e;
}

PnlmEngine::~PnlmEngine()
{
    if (!ctx_)
        return;
    ctx_->vk.vkDeviceWaitIdle(ctx_->device);
    if (fence_) ctx_->vk.vkDestroyFence(ctx_->device, fence_, nullptr);
    if (!cmds_.empty())
        ctx_->vk.vkFreeCommandBuffers(ctx_->device, ctx_->commandPool,
                                      (uint32_t)cmds_.size(), cmds_.data());
    if (pool_) ctx_->vk.vkDestroyDescriptorPool(ctx_->device, pool_, nullptr);
    for (ComputeProgram *g : { &progLoad_, &progDown_, &progSearch_, &progHalf_, &progFull_,
                               &progGroup_, &progMerge_ })
        g->destroy(*ctx_);
    for (int c = 0; c < 3; ++c) {
        destroyBuffer(*ctx_, raw_[c]);
        destroyBuffer(*ctx_, src_[c]);
        destroyBuffer(*ctx_, result_[c]);
        destroyBuffer(*ctx_, out_[c]);
    }
    for (Buffer *b : { &pyr_, &vec_, &est_ })
        destroyBuffer(*ctx_, *b);
}

bool PnlmEngine::init(std::string &err)
{
    ctx_ = VkContext::create(p_.deviceId, "AUTO", err);
    if (!ctx_)
        return false;
    const DeviceCaps &caps = ctx_->caps;

    channels_ = channelModeCount(p_.channels);
    slots_    = 2 * p_.d + 1;
    slotFrame_.assign((size_t)slots_, -1);
    if (p_.d == 0)
        p_.mc = false;

    Params fmt;
    fmt.sampleType    = p_.sampleType;
    fmt.bitsPerSample = p_.bitsPerSample;
    const int perWord = 4 / fmt.bytesPerSample();
    rowCopyBytes_  = (size_t)p_.width * (size_t)fmt.bytesPerSample();
    rowWords_      = (int)((rowCopyBytes_ + 3) / 4);
    rawPlaneBytes_ = (VkDeviceSize)rowWords_ * 4 * (VkDeviceSize)p_.height;

    // As far as a block may stick out, plus how far its search window can go.
    pad_         = ((p_.mc ? 70 : 28) + p_.a + 7) / 8 * 8;
    padHeight_   = (p_.height + 2 * pad_ + 3) / 4 * 4;
    strideWords_ = (p_.width + 2 * pad_ + 15) / 16 * 16 / perWord;
    slotWords_   = strideWords_ * padHeight_;
    pyrW1_ = strideWords_ * perWord / 8;
    pyrH1_ = padHeight_ / 2;
    pyrW2_ = pyrW1_ / 2;
    pyrH2_ = pyrH1_ / 2;

    patchesX_ = (p_.width - 1) / kStep + 2;
    patchesY_ = (p_.height - 1) / kStep + 2;
    blocksX_  = (int)ceilDiv(patchesX_, kBlockSide);
    blocksY_  = (int)ceilDiv(patchesY_, kBlockSide);

    // Bounded bands of blocks keep the estimates in little memory and every
    // submission short.
    const int64_t side     = 2 * p_.a + 1;
    const int64_t rowWork  = (int64_t)blocksX_ * kBlockSide * kBlockSide * slots_ * side * side * channels_;
    bandBlocks_ = (int)std::min<int64_t>(blocksY_, std::max<int64_t>(1, kGroupWork / rowWork));
    estRows_    = std::min(patchesY_, (bandBlocks_ + 1) * kBlockSide);

    const uint32_t kMaxSetDescriptors = 7;
    if (caps.maxPerStageStorageBuffers < kMaxSetDescriptors) {
        err = std::string("device '") + caps.deviceName + "' offers too few storage buffers per stage";
        return false;
    }

    // Two blocks per workgroup where the shared memory holds 8 candidates each.
    groupLocal_ = caps.maxComputeWorkGroupInvocations >= 128 && caps.maxComputeWorkGroupSize[0] >= 128
                      ? 128 : 64;

    if (!createBuffers(err) || !createPrograms(err) || !createDescriptors(err))
        return false;

    VkFenceCreateInfo fCI{};
    fCI.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (ctx_->vk.vkCreateFence(ctx_->device, &fCI, nullptr, &fence_) != VK_SUCCESS) {
        err = "vkCreateFence failed";
        return false;
    }

    info_.deviceName    = caps.deviceName;
    info_.driverVersion = caps.driverVersionStr;
    info_.vendorId      = caps.vendorId;
    info_.memoryPath    = caps.unifiedMemory ? "unified (device-local host-visible)"
                                             : "host-visible (PCIe)";
    info_.blockX        = (int)groupLocal_;
    info_.blockY        = 1;
    info_.blockResult   = bandBlocks_;
    return true;
}

bool PnlmEngine::createBuffers(std::string &err)
{
    const VkDeviceSize limit    = ctx_->caps.maxStorageBufferRange;
    const VkDeviceSize rawSize  = rawPlaneBytes_ * (VkDeviceSize)slots_;
    const VkDeviceSize srcSize  = (VkDeviceSize)slotWords_ * 4 * (VkDeviceSize)slots_;
    const VkDeviceSize pyrSize  = p_.mc ? ((VkDeviceSize)pyrW1_ * pyrH1_ + (VkDeviceSize)pyrW2_ * pyrH2_) *
                                              4 * (VkDeviceSize)slots_ : 4;
    const VkDeviceSize vecSize  = p_.mc ? (VkDeviceSize)blocksX_ * blocksY_ * 4 * slots_ : 4;
    const VkDeviceSize estSize  = (VkDeviceSize)estRows_ * patchesX_ * 18 * 4 * channels_;

    const VkDeviceSize largest = std::max({ rawSize, srcSize, pyrSize, estSize });
    if (largest > limit) {
        err = "resolution " + std::to_string(p_.width) + "x" + std::to_string(p_.height) +
              " with d=" + std::to_string(p_.d) + " needs a " + std::to_string(largest >> 20) +
              " MB storage buffer binding, but this device's maxStorageBufferRange is " +
              std::to_string(limit >> 20) + " MB";
        return false;
    }

    for (int c = 0; c < channels_; ++c) {
        if (!createBuffer(*ctx_, rawSize, BufferKind::HostWrite, false, raw_[c], err)) return false;
        if (!createBuffer(*ctx_, srcSize, BufferKind::DeviceOnly, false, src_[c], err)) return false;
        if (!createBuffer(*ctx_, rawPlaneBytes_, BufferKind::DeviceOnly, false, result_[c], err)) return false;
        if (!createBuffer(*ctx_, rawPlaneBytes_, BufferKind::HostRead, true, out_[c], err)) return false;
    }
    return createBuffer(*ctx_, pyrSize, BufferKind::DeviceOnly, false, pyr_, err) &&
           createBuffer(*ctx_, vecSize, BufferKind::DeviceOnly, false, vec_, err) &&
           createBuffer(*ctx_, estSize, BufferKind::DeviceOnly, false, est_, err);
}

bool PnlmEngine::createPrograms(std::string &err)
{
    static const VkSpecializationMapEntry entries[] = {
#define LUFTVK_SPEC(ID, FIELD) { ID, (uint32_t)offsetof(Spec, FIELD), sizeof(Spec::FIELD) }
        LUFTVK_SPEC(0, localX),      LUFTVK_SPEC(1, localY),
        LUFTVK_SPEC(2, dimX),        LUFTVK_SPEC(3, dimY),
        LUFTVK_SPEC(5, channels),    LUFTVK_SPEC(11, rowWords),
        LUFTVK_SPEC(12, bits),       LUFTVK_SPEC(13, isFloat),   LUFTVK_SPEC(14, maxVal),
        LUFTVK_SPEC(20, pad),        LUFTVK_SPEC(21, srcStride), LUFTVK_SPEC(22, srcSlot),
        LUFTVK_SPEC(28, slots),      LUFTVK_SPEC(29, searchA),   LUFTVK_SPEC(31, matches),
        LUFTVK_SPEC(32, idBits),     LUFTVK_SPEC(33, wSub),      LUFTVK_SPEC(34, wInv),
        LUFTVK_SPEC(35, vInv),       LUFTVK_SPEC(36, patchesX),  LUFTVK_SPEC(37, patchesY),
        LUFTVK_SPEC(38, blocksX),    LUFTVK_SPEC(39, blocksY),   LUFTVK_SPEC(40, estRows),
        LUFTVK_SPEC(41, motion),     LUFTVK_SPEC(42, pyrW1),     LUFTVK_SPEC(43, pyrW2),
        LUFTVK_SPEC(44, pyrOff2),    LUFTVK_SPEC(45, pyrSlot),   LUFTVK_SPEC(46, level),
        LUFTVK_SPEC(47, cell),       LUFTVK_SPEC(48, range),
        LUFTVK_SPEC(49, margin),     LUFTVK_SPEC(50, dFloor),    LUFTVK_SPEC(51, pyrBias),
#undef LUFTVK_SPEC
    };

    Params fmt;
    fmt.sampleType    = p_.sampleType;
    fmt.bitsPerSample = p_.bitsPerSample;

    Spec base;
    base.dimX      = p_.width;
    base.dimY      = p_.height;
    base.channels  = channels_;
    base.rowWords  = rowWords_;
    base.bits      = p_.bitsPerSample;
    base.isFloat   = fmt.sampleFormatCode();
    base.maxVal    = fmt.maxSampleValue();
    base.pad       = pad_;
    base.srcStride = strideWords_;
    base.srcSlot   = slotWords_;
    base.slots     = slots_;
    base.searchA   = p_.a;
    const int area = (2 * p_.a + 1) * (2 * p_.a + 1);
    base.idBits    = 4;
    while ((1 << base.idBits) < area * slots_)
        ++base.idBits;
    base.patchesX  = patchesX_;
    base.patchesY  = patchesY_;
    base.blocksX   = blocksX_;
    base.blocksY   = blocksY_;
    base.estRows   = estRows_;
    base.motion    = p_.mc ? 1 : 0;
    base.pyrW1     = pyrW1_;
    base.pyrW2     = pyrW2_;
    base.pyrOff2   = pyrW1_ * pyrH1_;
    base.pyrSlot   = base.pyrOff2 + pyrW2_ * pyrH2_;

    if (p_.sampleType == SampleType::Float && p_.channels == ChannelMode::UV)
        base.pyrBias = 0.5f;
    if (p_.sampleType == SampleType::Float && p_.channels == ChannelMode::YUV)
        base.pyrBias = 1.0f / 3.0f;

    // Two noisy copies of a patch differ by 2 sigma^2 per pixel.
    const float var = (p_.sigma / 255.0f) * (p_.sigma / 255.0f);
    base.wSub = 2.0f * var;
    base.wInv = 1.0f / var;
    base.vInv = 1.0f / var;
    base.dFloor = 2.0f * var * 36.0f * (float)channels_;
    base.margin = 0.15f * p_.sigma / 255.0f;

    auto make = [&](const uint32_t *spv, size_t size, const std::vector<uint32_t> &bindings,
                    const Spec &s, const char *name, ComputeProgram &prog) {
        VkSpecializationInfo info{};
        info.mapEntryCount = (uint32_t)(sizeof(entries) / sizeof(entries[0]));
        info.pMapEntries   = entries;
        info.dataSize      = sizeof(Spec);
        info.pData         = &s;
        return createComputeProgram(*ctx_, spv, size, bindings, sizeof(Push), &info, name, prog, err);
    };

    Spec group = base;
    group.localX = groupLocal_;
    if (!make(pnlm_load_spv, pnlm_load_spv_size, {3, 3}, base, "pnlm_load.comp", progLoad_) ||
        !make(pnlm_group_spv, pnlm_group_spv_size, {3, 1, 1}, group, "pnlm_group.comp", progGroup_) ||
        !make(pnlm_merge_spv, pnlm_merge_spv_size, {3, 1, 3}, base, "pnlm_merge.comp", progMerge_))
        return false;
    if (!p_.mc)
        return true;

    Spec search = base;
    search.localX = kSearchLocal;
    Spec half = base;
    half.localX = groupLocal_;
    half.level  = 1;
    half.cell   = 2;
    half.range  = kHalfRange;
    Spec full = half;
    full.level = 0;
    full.cell  = 3;
    full.range = kFullRange;
    return make(motion_down_spv, motion_down_spv_size, {3, 1}, base, "motion_down.comp", progDown_) &&
           make(motion_search_spv, motion_search_spv_size, {1, 1}, search, "motion_search.comp", progSearch_) &&
           make(motion_refine_spv, motion_refine_spv_size, {3, 1, 1}, half, "motion_refine.comp", progHalf_) &&
           make(motion_refine_spv, motion_refine_spv_size, {3, 1, 1}, full, "motion_refine.comp", progFull_);
}

bool PnlmEngine::createDescriptors(std::string &err)
{
    struct Binding { const Buffer *buf; bool perChannel; };
    struct Set { ComputeProgram *prog; VkDescriptorSet *set; std::vector<Binding> bindings; };
    const Binding raw{ raw_, true }, src{ src_, true }, out{ result_, true };
    const Binding pyr{ &pyr_, false }, vec{ &vec_, false }, est{ &est_, false };
    std::vector<Set> sets = {
        { &progLoad_,  &dsLoad_,  { raw, src } },
        { &progGroup_, &dsGroup_, { src, vec, est } },
        { &progMerge_, &dsMerge_, { src, est, out } },
    };
    if (p_.mc) {
        sets.push_back({ &progDown_,   &dsDown_,   { src, pyr } });
        sets.push_back({ &progSearch_, &dsSearch_, { pyr, vec } });
        sets.push_back({ &progHalf_,   &dsHalf_,   { src, pyr, vec } });
        sets.push_back({ &progFull_,   &dsFull_,   { src, pyr, vec } });
    }

    uint32_t total = 0;
    for (const Set &s : sets)
        total += s.prog->descriptorCount;
    VkDescriptorPoolSize poolSize{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, total };
    VkDescriptorPoolCreateInfo dpCI{};
    dpCI.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpCI.maxSets       = (uint32_t)sets.size();
    dpCI.poolSizeCount = 1;
    dpCI.pPoolSizes    = &poolSize;
    if (ctx_->vk.vkCreateDescriptorPool(ctx_->device, &dpCI, nullptr, &pool_) != VK_SUCCESS) {
        err = "vkCreateDescriptorPool failed";
        return false;
    }
    for (const Set &s : sets) {
        VkDescriptorSetAllocateInfo ai{};
        ai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool     = pool_;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts        = &s.prog->setLayout;
        if (ctx_->vk.vkAllocateDescriptorSets(ctx_->device, &ai, s.set) != VK_SUCCESS) {
            err = "vkAllocateDescriptorSets failed";
            return false;
        }
        for (size_t b = 0; b < s.bindings.size(); ++b) {
            std::vector<BufRange> ranges;
            for (int c = 0; c < (s.bindings[b].perChannel ? 3 : 1); ++c) {
                const Buffer &buf = s.bindings[b].buf[c < channels_ ? c : 0];
                ranges.push_back({ buf.buffer, 0, buf.size });
            }
            writeDescriptor(*ctx_, *s.set, (uint32_t)b, ranges);
        }
    }
    return true;
}

VkCommandBuffer PnlmEngine::nextCommandBuffer(std::string &err)
{
    if (cmdsUsed_ == cmds_.size()) {
        VkCommandBufferAllocateInfo ai{};
        ai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool        = ctx_->commandPool;
        ai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        if (ctx_->vk.vkAllocateCommandBuffers(ctx_->device, &ai, &cmd) != VK_SUCCESS) {
            err = "vkAllocateCommandBuffers failed";
            return VK_NULL_HANDLE;
        }
        cmds_.push_back(cmd);
    }
    VkCommandBuffer cmd = cmds_[cmdsUsed_];
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (ctx_->vk.vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) {
        err = "vkBeginCommandBuffer failed";
        return VK_NULL_HANDLE;
    }
    ++cmdsUsed_;
    return cmd;
}

void PnlmEngine::dispatch(VkCommandBuffer cmd, const ComputeProgram &prog, VkDescriptorSet set,
                          const Push &push, uint32_t gx, uint32_t gy, uint32_t gz)
{
    auto &vk = ctx_->vk;
    vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, prog.pipeline);
    vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, prog.pipelineLayout,
                               0, 1, &set, 0, nullptr);
    vk.vkCmdPushConstants(cmd, prog.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                          0, sizeof(Push), &push);
    vk.vkCmdDispatch(cmd, gx, gy, gz);
    ++info_.dispatches;
}

bool PnlmEngine::record(const PnlmJob &job, const std::vector<int> &fresh, std::string &err)
{
    auto &vk = ctx_->vk;
    vk.vkResetCommandPool(ctx_->device, ctx_->commandPool, 0);
    cmdsUsed_        = 0;
    info_.dispatches = 0;

    Push push;
    const int first0 = job.frame - p_.d;        // may lie before the clip
    push.slotBase = ((first0 % slots_) + slots_) % slots_;
    push.tFirst   = job.first - first0;
    push.tLast    = job.last - first0;
    push.tCenter  = p_.d;

    VkCommandBuffer cmd = nextCommandBuffer(err);
    if (!cmd)
        return false;
    // Work goes out in several submissions, for a slow GPU to finish each in a
    // fraction of a second.
    auto split = [&]() {
        if (vk.vkEndCommandBuffer(cmd) != VK_SUCCESS) {
            err = "vkEndCommandBuffer failed";
            return false;
        }
        cmd = nextCommandBuffer(err);
        return cmd != VK_NULL_HANDLE;
    };

    const size_t loads = (size_t)std::max<int64_t>(1, kLoadWork / ((int64_t)p_.width * p_.height * channels_));
    for (size_t i = 0; i < fresh.size(); i += loads) {
        if (i > 0 && !split())
            return false;
        const size_t end = std::min(fresh.size(), i + loads);
        for (size_t k = i; k < end; ++k) {
            push.slot = fresh[k] % slots_;
            dispatch(cmd, progLoad_, dsLoad_, push, ceilDiv(strideWords_, kPlaneX), ceilDiv(padHeight_, kPlaneY));
        }
        computeBarrier(*ctx_, cmd);
        for (int level = 1; p_.mc && level <= 2; ++level) {
            for (size_t k = i; k < end; ++k) {
                push.slot  = fresh[k] % slots_;
                push.level = level;
                dispatch(cmd, progDown_, dsDown_, push, ceilDiv(level == 1 ? pyrW1_ : pyrW2_, kPlaneX),
                         ceilDiv(level == 1 ? pyrH1_ : pyrH2_, kPlaneY));
            }
            computeBarrier(*ctx_, cmd);
        }
    }

    const uint32_t groupsX = ceilDiv(blocksX_, groupLocal_ / 64);
    if (p_.mc && push.tLast > push.tFirst) {
        const int atOnce = std::max(1, kMotionWork / (blocksX_ * blocksY_));
        Push part = push;
        for (; part.tFirst <= push.tLast; part.tFirst += atOnce) {
            if (part.tFirst > push.tFirst && !split())
                return false;
            const uint32_t frames = (uint32_t)std::min(atOnce, push.tLast - part.tFirst + 1);
            dispatch(cmd, progSearch_, dsSearch_, part, (uint32_t)blocksX_, (uint32_t)blocksY_, frames);
            computeBarrier(*ctx_, cmd);
            dispatch(cmd, progHalf_, dsHalf_, part, groupsX, (uint32_t)blocksY_, frames);
            computeBarrier(*ctx_, cmd);
            dispatch(cmd, progFull_, dsFull_, part, groupsX, (uint32_t)blocksY_, frames);
            computeBarrier(*ctx_, cmd);
        }
    }

    int doneY = 0;
    for (int b = 0; b < blocksY_; b += bandBlocks_) {
        if (b > 0 && !split())
            return false;
        const int rows = std::min(bandBlocks_, blocksY_ - b);
        push.row0 = b;
        dispatch(cmd, progGroup_, dsGroup_, push, groupsX, (uint32_t)rows);
        computeBarrier(*ctx_, cmd);

        // A pixel row is final once both patch rows that cover it are.
        const int readyY = (b + rows == blocksY_) ? p_.height
                                                  : ((b + rows) * kBlockSide - 1) * kStep;
        push.row0 = doneY;
        push.row1 = std::min(readyY, p_.height);
        dispatch(cmd, progMerge_, dsMerge_, push, ceilDiv(rowWords_, kPlaneX),
                 ceilDiv(push.row1 - push.row0, kPlaneY));
        computeBarrier(*ctx_, cmd);
        doneY = push.row1;
    }

    // Copied rather than written by the shader: on a card, scattered writes
    // across the bus take several times longer.
    VkMemoryBarrier toCopy{};
    toCopy.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    toCopy.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    toCopy.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            0, 1, &toCopy, 0, nullptr, 0, nullptr);
    const VkBufferCopy whole{ 0, 0, rawPlaneBytes_ };
    for (int c = 0; c < channels_; ++c)
        vk.vkCmdCopyBuffer(cmd, result_[c].buffer, out_[c].buffer, 1, &whole);

    VkMemoryBarrier readback{};
    readback.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    readback.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    readback.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                            0, 1, &readback, 0, nullptr, 0, nullptr);
    if (vk.vkEndCommandBuffer(cmd) != VK_SUCCESS) {
        err = "vkEndCommandBuffer failed";
        return false;
    }
    return true;
}

bool PnlmEngine::process(const PnlmJob &job, const FrameOut &dst, std::string &err)
{
    std::lock_guard<std::mutex> lock(mutex_);
    auto &vk = ctx_->vk;

    // Frames within the window have different numbers modulo its length, so
    // that every one of them has its own slot.
    std::vector<int> fresh;
    for (int f = job.first; f <= job.last; ++f) {
        const int s = f % slots_;
        if (slotFrame_[(size_t)s] == f)
            continue;
        slotFrame_[(size_t)s] = -1;
        const FrameView &view = job.views[f - job.first];
        for (int c = 0; c < channels_; ++c) {
            const VkDeviceSize offset = rawPlaneBytes_ * (VkDeviceSize)s;
            const uint8_t *srcp = (const uint8_t *)view.plane[c].data;
            uint8_t       *dstp = (uint8_t *)raw_[c].mapped + offset;
            for (int y = 0; y < p_.height; ++y)
                std::memcpy(dstp + (size_t)rowWords_ * 4 * (size_t)y,
                            srcp + view.plane[c].stride * (ptrdiff_t)y, rowCopyBytes_);
            vmaFlushAllocation(ctx_->allocator, raw_[c].alloc, offset, rawPlaneBytes_);
        }
        fresh.push_back(f);
    }

    if (!record(job, fresh, err))
        return false;

    vk.vkResetFences(ctx_->device, 1, &fence_);
    std::vector<VkSubmitInfo> submits(cmdsUsed_);
    for (size_t i = 0; i < cmdsUsed_; ++i) {
        submits[i].sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submits[i].commandBufferCount = 1;
        submits[i].pCommandBuffers    = &cmds_[i];
    }
    VkResult r = vk.vkQueueSubmit(ctx_->queue, (uint32_t)submits.size(), submits.data(), fence_);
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
    for (int f : fresh)
        slotFrame_[(size_t)(f % slots_)] = f;

    for (int c = 0; c < channels_; ++c) {
        vmaInvalidateAllocation(ctx_->allocator, out_[c].alloc, 0, VK_WHOLE_SIZE);
        uint8_t       *dstp = (uint8_t *)dst.plane[c].data;
        const uint8_t *srcp = (const uint8_t *)out_[c].mapped;
        for (int y = 0; y < p_.height; ++y)
            std::memcpy(dstp + dst.plane[c].stride * (ptrdiff_t)y,
                        srcp + (size_t)rowWords_ * 4 * (size_t)y, rowCopyBytes_);
    }
    return true;
}

}
