#pragma once

#include "luftvk_params.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace luftvk {

struct PlaneView {
    const void *data   = nullptr;
    ptrdiff_t   stride = 0;
};

struct FrameView {
    PlaneView plane[3];
};

struct PlaneOut {
    void     *data   = nullptr;
    ptrdiff_t stride = 0;
};

struct FrameOut {
    PlaneOut plane[3];
};

struct InfoReport {
    std::string deviceName;
    std::string driverVersion;
    std::string memoryPath;
    uint32_t    vendorId    = 0;
    int         blockX      = 0;
    int         blockY      = 0;
    int         blockResult = 0;
    int         dispatches  = 0;
    int         invocations = 0;
    int         sharedBytes = 0;
    int         offsets     = 0;    // per dispatch, 0 for the separate passes
    int         submissions = 0;
};

struct ProfileReport {
    uint32_t schema                   = 1;
    uint64_t sequence                 = 0;
    bool     gpuTimestampsSupported   = false;
    double   timestampPeriodNs        = 0.0;
    uint32_t timestampValidBits       = 0;

    uint64_t cpuUploadMemcpyUs        = 0;
    uint64_t cpuFlushUs               = 0;
    uint64_t cpuSubmitUs              = 0;
    uint64_t cpuWaitUs                = 0;
    uint64_t cpuInvalidateUs          = 0;
    uint64_t cpuReadbackMemcpyUs      = 0;
    uint64_t cpuTotalUs               = 0;

    uint64_t gpuClearUs               = 0;
    uint64_t gpuPackUs                = 0;
    uint64_t gpuNlmFinishUs           = 0;
    uint64_t gpuUnpackUs              = 0;
    uint64_t gpuTotalUs               = 0;
};

class Core {
public:

    static std::unique_ptr<Core> create(const Params &params, std::string &err);
    virtual ~Core() = default;

    virtual bool process(const FrameView *window, const FrameView *refWindow,
                         const FrameOut &dst, std::string &err,
                         ProfileReport *profile = nullptr) = 0;

    virtual const InfoReport &info() const = 0;
    virtual bool profilingEnabled() const = 0;
};

}
