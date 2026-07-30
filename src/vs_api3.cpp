#include "luftvk_core.h"

#include <VapourSynth.h>
#include <VSHelper.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace luftvk;

namespace {

struct FilterData {
    VSNodeRef  *node = nullptr;
    VSNodeRef  *knot = nullptr;
    VSVideoInfo vi{};
    Params      params;
    std::unique_ptr<Core> core;
    int  planeIdx[3] = {0, 1, 2};
    int  numChannels = 1;
    bool infoPrinted = false;
};

const char *kPrefix = "luftvk.LuftVK: ";

void setErr(VSMap *out, const VSAPI *vsapi, const std::string &msg)
{
    vsapi->setError(out, (std::string(kPrefix) + msg).c_str());
}

void VS_CC filterInit(VSMap *, VSMap *, void **instanceData, VSNode *node,
                      VSCore *, const VSAPI *vsapi)
{
    FilterData *d = static_cast<FilterData *>(*instanceData);
    vsapi->setVideoInfo(&d->vi, 1, node);
}

void writeInfoProps(FilterData *d, VSFrameRef *dst, const VSAPI *vsapi)
{
    const InfoReport &r = d->core->info();
    VSMap *props = vsapi->getFramePropsRW(dst);
    vsapi->propSetData(props, "LuftVK_Device", r.deviceName.c_str(),
                       (int)r.deviceName.size(), paReplace);
    vsapi->propSetData(props, "LuftVK_DriverVersion", r.driverVersion.c_str(),
                       (int)r.driverVersion.size(), paReplace);
    vsapi->propSetData(props, "LuftVK_MemoryPath", r.memoryPath.c_str(),
                       (int)r.memoryPath.size(), paReplace);
    vsapi->propSetInt(props, "LuftVK_VendorID",   r.vendorId,    paReplace);
    vsapi->propSetInt(props, "LuftVK_BlockX",     r.blockX,      paReplace);
    vsapi->propSetInt(props, "LuftVK_BlockY",     r.blockY,      paReplace);
    vsapi->propSetInt(props, "LuftVK_BlockResult",r.blockResult, paReplace);
    vsapi->propSetInt(props, "LuftVK_Dispatches", r.dispatches,  paReplace);

    if (!d->infoPrinted) {
        d->infoPrinted = true;
        std::fprintf(stderr,
                     "[LuftVK] device: %s  (vendor 0x%04x, driver %s)\n"
                     "[LuftVK] memory path: %s\n"
                     "[LuftVK] workgroup: %dx%d result=%d, %d dispatches/frame\n",
                     r.deviceName.c_str(), r.vendorId, r.driverVersion.c_str(),
                     r.memoryPath.c_str(), r.blockX, r.blockY, r.blockResult, r.dispatches);
        std::fflush(stderr);
    }
}

void writeProfileProps(const ProfileReport &r, VSFrameRef *dst, const VSAPI *vsapi)
{
    VSMap *props = vsapi->getFramePropsRW(dst);
    vsapi->propSetInt(props, "LuftVK_ProfileSchema",                 r.schema,                 paReplace);
    vsapi->propSetInt(props, "LuftVK_ProfileSequence",               (int64_t)r.sequence,       paReplace);
    vsapi->propSetInt(props, "LuftVK_ProfileGpuTimestampsSupported", r.gpuTimestampsSupported, paReplace);
    vsapi->propSetFloat(props, "LuftVK_ProfileTimestampPeriodNs",    r.timestampPeriodNs,      paReplace);
    vsapi->propSetInt(props, "LuftVK_ProfileTimestampValidBits",     r.timestampValidBits,     paReplace);
    vsapi->propSetInt(props, "LuftVK_ProfileCpuUploadMemcpyUs",      (int64_t)r.cpuUploadMemcpyUs,   paReplace);
    vsapi->propSetInt(props, "LuftVK_ProfileCpuFlushUs",             (int64_t)r.cpuFlushUs,          paReplace);
    vsapi->propSetInt(props, "LuftVK_ProfileCpuSubmitUs",            (int64_t)r.cpuSubmitUs,         paReplace);
    vsapi->propSetInt(props, "LuftVK_ProfileCpuWaitUs",              (int64_t)r.cpuWaitUs,           paReplace);
    vsapi->propSetInt(props, "LuftVK_ProfileCpuInvalidateUs",        (int64_t)r.cpuInvalidateUs,     paReplace);
    vsapi->propSetInt(props, "LuftVK_ProfileCpuReadbackMemcpyUs",    (int64_t)r.cpuReadbackMemcpyUs, paReplace);
    vsapi->propSetInt(props, "LuftVK_ProfileCpuTotalUs",             (int64_t)r.cpuTotalUs,          paReplace);
    vsapi->propSetInt(props, "LuftVK_ProfileGpuClearUs",             (int64_t)r.gpuClearUs,          paReplace);
    vsapi->propSetInt(props, "LuftVK_ProfileGpuPackUs",              (int64_t)r.gpuPackUs,           paReplace);
    vsapi->propSetInt(props, "LuftVK_ProfileGpuNlmFinishUs",         (int64_t)r.gpuNlmFinishUs,      paReplace);
    vsapi->propSetInt(props, "LuftVK_ProfileGpuUnpackUs",            (int64_t)r.gpuUnpackUs,         paReplace);
    vsapi->propSetInt(props, "LuftVK_ProfileGpuTotalUs",             (int64_t)r.gpuTotalUs,          paReplace);
}

const VSFrameRef *VS_CC filterGetFrame(int n, int activationReason, void **instanceData,
                                       void **, VSFrameContext *frameCtx, VSCore *core,
                                       const VSAPI *vsapi)
{
    FilterData *d = static_cast<FilterData *>(*instanceData);
    const int  dRad   = d->params.d;
    const int  last   = d->vi.numFrames - 1;

    auto clampFrame = [&](int idx) { return idx < 0 ? 0 : (idx > last ? last : idx); };

    if (activationReason == arInitial) {
        std::vector<int> want;
        for (int k = -dRad; k <= dRad; ++k) {
            int f = clampFrame(n + k);
            if (std::find(want.begin(), want.end(), f) == want.end())
                want.push_back(f);
        }
        for (int f : want) {
            vsapi->requestFrameFilter(f, d->node, frameCtx);
            if (d->knot)
                vsapi->requestFrameFilter(f, d->knot, frameCtx);
        }
        return nullptr;
    }
    if (activationReason != arAllFramesReady)
        return nullptr;

    const int slices = 2 * dRad + 1;
    std::vector<const VSFrameRef *> srcFrames(slices, nullptr);
    std::vector<const VSFrameRef *> refFrames(slices, nullptr);
    std::vector<FrameView> srcViews(slices);
    std::vector<FrameView> refViews(slices);

    for (int t = 0; t < slices; ++t) {
        const int f = clampFrame(n + t - dRad);
        srcFrames[t] = vsapi->getFrameFilter(f, d->node, frameCtx);
        for (int c = 0; c < d->numChannels; ++c) {
            srcViews[t].plane[c].data   = vsapi->getReadPtr(srcFrames[t], d->planeIdx[c]);
            srcViews[t].plane[c].stride = vsapi->getStride(srcFrames[t], d->planeIdx[c]);
        }
        if (d->knot) {
            refFrames[t] = vsapi->getFrameFilter(f, d->knot, frameCtx);
            for (int c = 0; c < d->numChannels; ++c) {
                refViews[t].plane[c].data   = vsapi->getReadPtr(refFrames[t], d->planeIdx[c]);
                refViews[t].plane[c].stride = vsapi->getStride(refFrames[t], d->planeIdx[c]);
            }
        }
    }

    const VSFrameRef *center = srcFrames[dRad];

    VSFrameRef *dst;
    if (d->params.channels == ChannelMode::Y && d->vi.format->numPlanes > 1) {
        const VSFrameRef *planeSrc[3] = { nullptr, center, center };
        const int planes[3] = { 0, 1, 2 };
        dst = vsapi->newVideoFrame2(d->vi.format, d->vi.width, d->vi.height,
                                    planeSrc, planes, center, core);
    } else if (d->params.channels == ChannelMode::UV) {
        const VSFrameRef *planeSrc[3] = { center, nullptr, nullptr };
        const int planes[3] = { 0, 1, 2 };
        dst = vsapi->newVideoFrame2(d->vi.format, d->vi.width, d->vi.height,
                                    planeSrc, planes, center, core);
    } else {
        dst = vsapi->newVideoFrame(d->vi.format, d->vi.width, d->vi.height, center, core);
    }

    FrameOut out{};
    for (int c = 0; c < d->numChannels; ++c) {
        out.plane[c].data   = vsapi->getWritePtr(dst, d->planeIdx[c]);
        out.plane[c].stride = vsapi->getStride(dst, d->planeIdx[c]);
    }

    std::string err;
    ProfileReport profile{};
    ProfileReport *profileOut = d->core->profilingEnabled() ? &profile : nullptr;
    const bool ok = d->core->process(srcViews.data(), d->knot ? refViews.data() : nullptr,
                                     out, err, profileOut);

    for (int t = 0; t < slices; ++t) {
        vsapi->freeFrame(srcFrames[t]);
        if (refFrames[t]) vsapi->freeFrame(refFrames[t]);
    }

    if (!ok) {
        vsapi->setFilterError((std::string(kPrefix) + err).c_str(), frameCtx);
        vsapi->freeFrame(dst);
        return nullptr;
    }

    if (d->params.info)
        writeInfoProps(d, dst, vsapi);
    if (profileOut)
        writeProfileProps(profile, dst, vsapi);
    return dst;
}

void VS_CC filterFree(void *instanceData, VSCore *, const VSAPI *vsapi)
{
    FilterData *d = static_cast<FilterData *>(instanceData);
    vsapi->freeNode(d->node);
    vsapi->freeNode(d->knot);
    delete d;
}

bool sameFormat(const VSVideoInfo *a, const VSVideoInfo *b)
{
    return a->width == b->width && a->height == b->height && a->format == b->format &&
           a->numFrames == b->numFrames;
}

void VS_CC filterCreate(const VSMap *in, VSMap *out, void *, VSCore *core, const VSAPI *vsapi)
{
    std::unique_ptr<FilterData> d(new FilterData());
    int err = 0;

    d->node = vsapi->propGetNode(in, "clip", 0, nullptr);
    d->vi   = *vsapi->getVideoInfo(d->node);

    auto fail = [&](const std::string &msg) {
        setErr(out, vsapi, msg);
        vsapi->freeNode(d->node);
        vsapi->freeNode(d->knot);
    };

    if (!isConstantFormat(&d->vi)) { fail("only constant format!"); return; }

    d->knot = vsapi->propGetNode(in, "rclip", 0, &err);
    if (err) d->knot = nullptr;
    if (d->knot && !sameFormat(&d->vi, vsapi->getVideoInfo(d->knot))) {
        fail("'rclip' does not match the source clip!");
        return;
    }

    Params &p = d->params;
    auto getInt = [&](const char *name, int dflt) {
        int e = 0;
        int64_t v = vsapi->propGetInt(in, name, 0, &e);
        return e ? dflt : (int)v;
    };
    auto getFloat = [&](const char *name, float dflt) {
        int e = 0;
        double v = vsapi->propGetFloat(in, name, 0, &e);
        return e ? dflt : (float)v;
    };
    auto getData = [&](const char *name, const char *dflt) {
        int e = 0;
        const char *v = vsapi->propGetData(in, name, 0, &e);
        return e ? dflt : v;
    };

    p.d        = getInt("d", 1);
    p.a        = getInt("a", 2);
    p.s        = getInt("s", 4);
    p.h        = getFloat("h", 1.2f);
    p.wmode    = getInt("wmode", 0);
    p.wref     = getFloat("wref", 1.0f);
    p.deviceId = getInt("device_id", 0);
    p.oclX     = getInt("ocl_x", 0);
    p.oclY     = getInt("ocl_y", 0);
    p.oclR     = getInt("ocl_r", 0);
    p.info     = getInt("info", 0) != 0;
    p.hasRef   = d->knot != nullptr;

    {
        const char *dt = getData("device_type", "AUTO");
        std::string up;
        for (const char *q = dt; *q; ++q)
            up.push_back((*q >= 'a' && *q <= 'z') ? (char)(*q - 32) : *q);
        if (up != "CPU" && up != "GPU" && up != "ACCELERATOR" && up != "AUTO") {
            fail("'device_type' must be 'cpu', 'gpu', 'accelerator' or 'auto'!");
            return;
        }
        p.deviceType = up;
        (void)getInt("mode_9_to_15bits", 1);
    }

    const char *chStr = getData("channels", "AUTO");
    bool isAuto = false;
    if (!parseChannels(chStr, p.channels, isAuto)) {
        fail("'channels' must be 'Y', 'UV', 'YUV', 'RGB' or 'auto'!");
        return;
    }

    const VSFormat *fi = d->vi.format;
    switch (fi->colorFamily) {
        case cmGray:
            if (!isAuto && p.channels != ChannelMode::Y) {
                fail("'channels' must be 'Y' with Gray color space!"); return;
            }
            p.channels = ChannelMode::Y;
            break;
        case cmYUV:
        case cmYCoCg:
            if (isAuto) p.channels = ChannelMode::Y;
            if (p.channels == ChannelMode::RGB) {
                fail("'channels' must be 'YUV', 'Y', or 'UV' with YUV color space!"); return;
            }
            if (p.channels == ChannelMode::YUV &&
                (fi->subSamplingW != 0 || fi->subSamplingH != 0)) {
                fail("'channels' = 'YUV' requires 4:4:4 YUV format!"); return;
            }
            break;
        case cmRGB:
            if (!isAuto && p.channels != ChannelMode::RGB) {
                fail("'channels' must be 'RGB' with RGB color space!"); return;
            }
            p.channels = ChannelMode::RGB;
            break;
        default:

            fail("video format not supported!");
            return;
    }

    switch (p.channels) {
        case ChannelMode::Y:
            d->planeIdx[0] = 0; d->numChannels = 1;
            p.width = d->vi.width; p.height = d->vi.height;
            break;
        case ChannelMode::UV:
            d->planeIdx[0] = 1; d->planeIdx[1] = 2; d->numChannels = 2;
            p.width  = d->vi.width  >> fi->subSamplingW;
            p.height = d->vi.height >> fi->subSamplingH;
            break;
        case ChannelMode::YUV:
        case ChannelMode::RGB:
            d->planeIdx[0] = 0; d->planeIdx[1] = 1; d->planeIdx[2] = 2; d->numChannels = 3;
            p.width = d->vi.width; p.height = d->vi.height;
            break;
    }
    if (p.channels == ChannelMode::UV && fi->numPlanes < 3) {
        fail("'channels' = 'UV' requires a clip with chroma planes!");
        return;
    }

    p.sampleType    = (fi->sampleType == stFloat) ? SampleType::Float : SampleType::Integer;
    p.bitsPerSample = fi->bitsPerSample;

    std::string cerr;
    d->core = Core::create(p, cerr);
    if (!d->core) { fail(cerr); return; }

    FilterData *raw = d.release();
    vsapi->createFilter(in, out, "LuftVK", filterInit, filterGetFrame, filterFree,
                        fmParallelRequests, 0, raw, core);
}

}

VS_EXTERNAL_API(void) VapourSynthPluginInit(VSConfigPlugin configFunc,
                                            VSRegisterFunction registerFunc,
                                            VSPlugin *plugin)
{
    configFunc("com.luftvk.nlm", "luftvk", "LuftVK - Vulkan compute NLMeans denoiser",
               VAPOURSYNTH_API_VERSION, 1, plugin);
    registerFunc("LuftVK",
                 "clip:clip;d:int:opt;a:int:opt;s:int:opt;h:float:opt;channels:data:opt;"
                 "wmode:int:opt;wref:float:opt;rclip:clip:opt;device_type:data:opt;"
                 "device_id:int:opt;ocl_x:int:opt;ocl_y:int:opt;ocl_r:int:opt;info:int:opt;"
                 "mode_9_to_15bits:int:opt",
                 filterCreate, nullptr, plugin);
}
