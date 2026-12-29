#pragma once

#include "luftvk_core.h"
#include "vk_context.h"
#include "vk_pipeline.h"

#include <map>
#include <memory>
#include <mutex>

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
    bool chooseBlocks(std::string &err);
    bool createBuffers(std::string &err);
    bool createPrograms(std::string &err);
    bool createDescriptors(std::string &err);
    bool recordCommands(std::string &err);
    bool recordWorkload(VkCommandBuffer cmd, bool withTimestamps,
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

    Buffer u1s_[3]{}, u1r_[3]{};
    Buffer u4a_{}, u4b_{};
    Buffer u2_[3]{}, u2w_{}, u5_{}, uz_[3]{};
    Buffer raw_[3]{}, rawRef_[3]{}, out_[3]{};

    ComputeProgram progPack_{}, progDist_{}, progHblur_{}, progVblur_{};
    ComputeProgram progAccum_{}, progFinish_{}, progUnpack_{};

    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> dsPack_, dsPackRef_;
    std::vector<VkDescriptorSet> dsDistA_, dsDistB_;
    std::vector<VkDescriptorSet> dsHblur_, dsVblur_;
    std::vector<VkDescriptorSet> dsAccum_;
    VkDescriptorSet dsFinish_ = VK_NULL_HANDLE;
    VkDescriptorSet dsUnpack_ = VK_NULL_HANDLE;

    bool            profileEnabled_ = false;
    uint64_t        profileSequence_ = 0;
    VkCommandBuffer cmd_             = VK_NULL_HANDLE;
    VkCommandBuffer profileCmd_      = VK_NULL_HANDLE;
    VkQueryPool     profileQueries_  = VK_NULL_HANDLE;
    VkFence         fence_           = VK_NULL_HANDLE;
    FenceWaiter     fenceWaiter_;
};

}
