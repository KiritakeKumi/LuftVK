#pragma once

#include "luftvk_core.h"
#include "vk_context.h"
#include "vk_pipeline.h"

#include <map>
#include <memory>
#include <mutex>
#include <vector>

namespace luftvk {

class NlmEngine final : public Core {
public:
    static std::unique_ptr<NlmEngine> create(const Params &p, std::string &err);
    ~NlmEngine() override;

    bool process(const FrameView *window, const FrameView *refWindow,
                 const FrameOut &dst, std::string &err,
                 ProfileReport *profile = nullptr) override;

    const InfoReport &infoReport() const { return info_; }
    const InfoReport &info() const override { return info_; }
    bool profilingEnabled() const override { return profileEnabled_; }

private:
    NlmEngine() = default;

    bool init(std::string &err);
    void chooseGroups();
    bool chooseBlocks(std::string &err);
    bool chooseTile(std::string &err);
    bool createBuffers(std::string &err);
    bool createPrograms(std::string &err);
    bool createDescriptors(std::string &err);
    uint64_t workPerOffset() const;
    bool recordCommands(std::string &err);
    bool recordWorkload(std::vector<VkCommandBuffer> &cmds, bool withTimestamps,
                        int &dispatches, std::string &err);

    Params                     p_{};
    std::unique_ptr<VkContext> ctx_;
    InfoReport                 info_{};
    std::mutex                 mutex_;

    int          channels_     = 1;
    int          slices_       = 1;
    int          u1Slots_      = 1;
    VkDeviceSize planeBytes_   = 0;
    VkDeviceSize slicePitch_   = 0;
    int          rowWords_     = 0;
    VkDeviceSize rawRowBytes_  = 0;
    VkDeviceSize rawPlaneBytes_= 0;
    VkDeviceSize rawSlicePitch_= 0;
    size_t       rowCopyBytes_ = 0;

    uint32_t dstX_ = 16, dstY_ = 16;
    uint32_t blurX_ = 32, blurY_ = 8, blurR_ = 1;

    // The fused pass: one workgroup works on an x * y tile, holding the patch
    // sums of one or both directions of an offset in shared memory.
    struct Tile {
        int x = 0, y = 0;       // 0 selects the separate passes
        int invocations = 0;
        int dirs    = 1;
        int hold    = 1;        // terms used twice stay in registers
        int run     = 0;        // row sums an invocation does at once, 0: choose
        int offsets = 1;        // per dispatch
        int sharedBytes(int s) const
        {
            return 4 * dirs * (y + 2 * s) * (x + 2 * s + x);
        }
    };
    Tile tile_{};

    Buffer u1s_[3]{}, u1r_[3]{};
    Buffer u4a_{}, u4b_{};
    Buffer u2_[3]{}, u2w_{}, u5_{}, uz_[3]{};
    Buffer raw_[3]{}, rawRef_[3]{}, out_[3]{};

    ComputeProgram progPack_{}, progDist_{}, progHblur_{}, progVblur_{};
    ComputeProgram progAccum_{}, progFinish_{}, progUnpack_{}, progTile_{};

    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> dsPack_, dsPackRef_;
    std::vector<VkDescriptorSet> dsDistA_, dsDistB_;
    std::vector<VkDescriptorSet> dsHblur_, dsVblur_;
    std::vector<VkDescriptorSet> dsAccum_;
    VkDescriptorSet dsTile_ = VK_NULL_HANDLE;
    VkDescriptorSet dsFinish_ = VK_NULL_HANDLE;
    VkDescriptorSet dsUnpack_ = VK_NULL_HANDLE;

    bool            profileEnabled_ = false;
    uint64_t        profileSequence_ = 0;
    std::vector<VkCommandBuffer> cmds_;
    std::vector<VkCommandBuffer> profileCmds_;
    VkQueryPool     profileQueries_  = VK_NULL_HANDLE;
    VkFence         fence_           = VK_NULL_HANDLE;
    FenceWaiter     fenceWaiter_;
};

}
