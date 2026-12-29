#pragma once

#include "luftvk_core.h"
#include "vk_context.h"
#include "vk_pipeline.h"

#include <memory>
#include <mutex>
#include <string>

namespace luftvk {

struct DeintParams {
    int        numPlanes = 1;
    int        width[3]  = {0, 0, 0};
    int        height[3] = {0, 0, 0};
    SampleType sampleType    = SampleType::Integer;
    int        bitsPerSample = 8;
    int        deviceId      = 0;
};

struct DeintJob {
    // Frame numbers identify the contents: a frame that is still in video
    // memory from an earlier call is not uploaded again.
    int       frame[3] = {0, 0, 0};     // previous, current, next
    FrameView view[3];
    bool      keepTop    = true;        // field taken over from the current frame
    bool      firstField = true;        // that field is the earlier one of its frame
    bool      intra      = false;       // no temporal neighbour: spatial only
};

// BWDIF (motion adaptive, w3fdif and cubic interpolation) as a compute shader.
class DeintEngine {
public:
    static std::unique_ptr<DeintEngine> create(const DeintParams &p, std::string &err);
    ~DeintEngine();

    bool process(const DeintJob &job, const FrameOut &dst, std::string &err);

private:
    DeintEngine() = default;
    bool init(std::string &err);
    int  residentSlot(const DeintJob &job, int which, const bool (&pinned)[3]) const;
    void upload(const FrameView &src, Buffer &slot);

    struct PlaneLayout {
        VkDeviceSize offset   = 0;
        VkDeviceSize bytes    = 0;
        size_t       rowCopy  = 0;
        size_t       rowBytes = 0;
    };

    DeintParams                p_{};
    std::unique_ptr<VkContext> ctx_;
    std::mutex                 mutex_;

    PlaneLayout     plane_[3]{};
    Buffer          slot_[3]{};
    int             slotFrame_[3] = {-1, -1, -1};
    Buffer          out_{};
    ComputeProgram  prog_{};
    VkDescriptorPool pool_   = VK_NULL_HANDLE;
    VkDescriptorSet  sets_[3]{};
    VkCommandBuffer  cmd_    = VK_NULL_HANDLE;
    VkFence          fence_  = VK_NULL_HANDLE;
    FenceWaiter     fenceWaiter_;
};

}
