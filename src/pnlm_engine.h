#pragma once

#include "luftvk_core.h"
#include "vk_context.h"
#include "vk_pipeline.h"

#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace luftvk {

struct PnlmParams {
    int         d     = 2;              // frames on either side
    int         a     = 2;              // spatial search radius
    float       sigma = 3.0f;           // noise level on a scale of 0 to 255
    bool        mc    = true;           // centre the search on the motion
    ChannelMode channels = ChannelMode::Y;

    int         width  = 0;
    int         height = 0;
    SampleType  sampleType    = SampleType::Integer;
    int         bitsPerSample = 8;
    int         deviceId      = 0;

    bool validate(std::string &err) const;
};

struct PnlmJob {
    int              frame = 0;             // number of the frame to denoise
    int              first = 0, last = 0;   // the frames of the clip around it, at most d away
    const FrameView *views = nullptr;       // first..last
};

// Patch-based NLMeans whose temporal search follows the motion.
class PnlmEngine {
public:
    static std::unique_ptr<PnlmEngine> create(const PnlmParams &p, std::string &err);
    ~PnlmEngine();

    bool process(const PnlmJob &job, const FrameOut &dst, std::string &err);
    const InfoReport &info() const { return info_; }

private:
    PnlmEngine() = default;

    struct Spec;
    struct Push;

    bool init(std::string &err);
    bool createBuffers(std::string &err);
    bool createPrograms(std::string &err);
    bool createDescriptors(std::string &err);
    bool record(const PnlmJob &job, const std::vector<int> &fresh, std::string &err);
    VkCommandBuffer nextCommandBuffer(std::string &err);
    void dispatch(VkCommandBuffer cmd, const ComputeProgram &prog, VkDescriptorSet set,
                  const Push &push, uint32_t gx, uint32_t gy, uint32_t gz = 1);

    PnlmParams                 p_{};
    std::unique_ptr<VkContext> ctx_;
    InfoReport                 info_{};
    std::mutex                 mutex_;

    int          channels_      = 1;
    int          slots_         = 1;
    int          rowWords_      = 0;
    size_t       rowCopyBytes_  = 0;
    VkDeviceSize rawPlaneBytes_ = 0;
    int          pad_           = 0;
    int          padHeight_     = 0;
    int          strideWords_   = 0;
    int          slotWords_     = 0;
    int          pyrW1_ = 0, pyrH1_ = 0, pyrW2_ = 0, pyrH2_ = 0;
    int          patchesX_ = 0, patchesY_ = 0;
    int          blocksX_ = 0, blocksY_ = 0;
    int          bandBlocks_    = 1;        // block rows per submission
    int          estRows_       = 1;        // patch rows the estimates are kept for
    uint32_t     groupLocal_    = 64;

    std::vector<int> slotFrame_;

    Buffer raw_[3]{}, src_[3]{}, result_[3]{}, out_[3]{};
    Buffer pyr_{}, vec_{}, est_{};

    ComputeProgram progLoad_{}, progDown_{}, progSearch_{}, progHalf_{}, progFull_{};
    ComputeProgram progGroup_{}, progMerge_{};

    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkDescriptorSet  dsLoad_ = VK_NULL_HANDLE, dsDown_ = VK_NULL_HANDLE;
    VkDescriptorSet  dsSearch_ = VK_NULL_HANDLE, dsHalf_ = VK_NULL_HANDLE, dsFull_ = VK_NULL_HANDLE;
    VkDescriptorSet  dsGroup_ = VK_NULL_HANDLE, dsMerge_ = VK_NULL_HANDLE;

    std::vector<VkCommandBuffer> cmds_;
    size_t                       cmdsUsed_ = 0;
    VkFence                      fence_ = VK_NULL_HANDLE;
    FenceWaiter                  fenceWaiter_;
};

}
