#include "vs_pnlm4.h"

#include "pnlm_engine.h"

#include <VSHelper4.h>

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

using namespace luftvk;

namespace {

const char *kPrefix = "luftvk.PNLM: ";

struct PnlmData {
    VSNode     *node = nullptr;
    VSVideoInfo vi{};
    PnlmParams  params;
    std::unique_ptr<PnlmEngine> engine;
    int  planeIdx[3] = {0, 1, 2};
    int  numChannels = 1;
    bool info        = false;
};

const VSFrame *VS_CC pnlmGetFrame(int n, int activationReason, void *instanceData, void **,
                                  VSFrameContext *frameCtx, VSCore *core, const VSAPI *vsapi)
{
    PnlmData *d = static_cast<PnlmData *>(instanceData);
    const int first = std::max(n - d->params.d, 0);
    const int last  = std::min(n + d->params.d, d->vi.numFrames - 1);

    if (activationReason == arInitial) {
        for (int f = first; f <= last; ++f)
            vsapi->requestFrameFilter(f, d->node, frameCtx);
        return nullptr;
    }
    if (activationReason != arAllFramesReady)
        return nullptr;

    std::vector<const VSFrame *> src;
    std::vector<FrameView> views((size_t)(last - first + 1));
    for (int f = first; f <= last; ++f) {
        src.push_back(vsapi->getFrameFilter(f, d->node, frameCtx));
        for (int c = 0; c < d->numChannels; ++c) {
            views[(size_t)(f - first)].plane[c].data   = vsapi->getReadPtr(src.back(), d->planeIdx[c]);
            views[(size_t)(f - first)].plane[c].stride = vsapi->getStride(src.back(), d->planeIdx[c]);
        }
    }

    // Planes that are not processed are taken over from the source.
    const VSFrame *center = src[(size_t)(n - first)];
    const VSFrame *planeSrc[3] = { center, center, center };
    const int planes[3] = { 0, 1, 2 };
    for (int c = 0; c < d->numChannels; ++c)
        planeSrc[d->planeIdx[c]] = nullptr;
    VSFrame *dst = vsapi->newVideoFrame2(&d->vi.format, d->vi.width, d->vi.height,
                                         planeSrc, planes, center, core);
    FrameOut out{};
    for (int c = 0; c < d->numChannels; ++c) {
        out.plane[c].data   = vsapi->getWritePtr(dst, d->planeIdx[c]);
        out.plane[c].stride = vsapi->getStride(dst, d->planeIdx[c]);
    }

    PnlmJob job;
    job.frame = n;
    job.first = first;
    job.last  = last;
    job.views = views.data();
    std::string err;
    const bool ok = d->engine->process(job, out, err);
    for (const VSFrame *f : src)
        vsapi->freeFrame(f);
    if (!ok) {
        vsapi->setFilterError((std::string(kPrefix) + err).c_str(), frameCtx);
        vsapi->freeFrame(dst);
        return nullptr;
    }

    if (d->info) {
        const InfoReport &r = d->engine->info();
        VSMap *props = vsapi->getFramePropertiesRW(dst);
        vsapi->mapSetData(props, "LuftVK_Device", r.deviceName.c_str(),
                          (int)r.deviceName.size(), dtUtf8, maReplace);
        vsapi->mapSetData(props, "LuftVK_DriverVersion", r.driverVersion.c_str(),
                          (int)r.driverVersion.size(), dtUtf8, maReplace);
        vsapi->mapSetData(props, "LuftVK_MemoryPath", r.memoryPath.c_str(),
                          (int)r.memoryPath.size(), dtUtf8, maReplace);
        vsapi->mapSetInt(props, "LuftVK_VendorID", r.vendorId, maReplace);
        vsapi->mapSetInt(props, "LuftVK_BlockX",   r.blockX,   maReplace);
        vsapi->mapSetInt(props, "LuftVK_BlockY",   r.blockY,   maReplace);
    }
    return dst;
}

void VS_CC pnlmFree(void *instanceData, VSCore *, const VSAPI *vsapi)
{
    PnlmData *d = static_cast<PnlmData *>(instanceData);
    vsapi->freeNode(d->node);
    delete d;
}

void VS_CC pnlmCreate(const VSMap *in, VSMap *out, void *, VSCore *core, const VSAPI *vsapi)
{
    std::unique_ptr<PnlmData> d(new PnlmData());
    d->node = vsapi->mapGetNode(in, "clip", 0, nullptr);
    d->vi   = *vsapi->getVideoInfo(d->node);

    auto fail = [&](const std::string &msg) {
        vsapi->mapSetError(out, (std::string(kPrefix) + msg).c_str());
        vsapi->freeNode(d->node);
    };
    auto getInt = [&](const char *name, int dflt) {
        int e = 0;
        const int v = vsapi->mapGetIntSaturated(in, name, 0, &e);
        return e ? dflt : v;
    };

    if (!vsh::isConstantVideoFormat(&d->vi)) { fail("only constant format!"); return; }
    const VSVideoFormat &fi = d->vi.format;

    PnlmParams &p = d->params;
    p.d        = getInt("d", p.d);
    p.a        = getInt("a", p.a);
    p.mc       = getInt("mc", 1) != 0;
    p.deviceId = getInt("device_id", 0);
    d->info    = getInt("info", 0) != 0;
    int e = 0;
    const double sigma = vsapi->mapGetFloat(in, "sigma", 0, &e);
    if (!e)
        p.sigma = (float)sigma;

    e = 0;
    const char *chStr = vsapi->mapGetData(in, "channels", 0, &e);
    bool isAuto = false;
    if (!parseChannels(e ? nullptr : chStr, p.channels, isAuto)) {
        fail("'channels' must be 'Y', 'UV', 'YUV', 'RGB' or 'auto'!");
        return;
    }
    if (isAuto)
        p.channels = fi.colorFamily == cfRGB ? ChannelMode::RGB : ChannelMode::Y;
    if (fi.colorFamily == cfGray && p.channels != ChannelMode::Y) {
        fail("'channels' must be 'Y' with Gray color space!");
        return;
    }
    if ((fi.colorFamily == cfRGB) != (p.channels == ChannelMode::RGB)) {
        fail(fi.colorFamily == cfRGB ? "'channels' must be 'RGB' with RGB color space!"
                                     : "'channels' must be 'YUV', 'Y', or 'UV' with YUV color space!");
        return;
    }
    if (p.channels == ChannelMode::YUV && (fi.subSamplingW != 0 || fi.subSamplingH != 0)) {
        fail("'channels' = 'YUV' requires 4:4:4 YUV format!");
        return;
    }

    d->numChannels = channelModeCount(p.channels);
    const bool chroma = p.channels == ChannelMode::UV;
    for (int c = 0; c < d->numChannels; ++c)
        d->planeIdx[c] = c + (chroma ? 1 : 0);
    p.width         = d->vi.width  >> (chroma ? fi.subSamplingW : 0);
    p.height        = d->vi.height >> (chroma ? fi.subSamplingH : 0);
    p.sampleType    = fi.sampleType == stFloat ? SampleType::Float : SampleType::Integer;
    p.bitsPerSample = fi.bitsPerSample;

    std::string err;
    d->engine = PnlmEngine::create(p, err);
    if (!d->engine) { fail(err); return; }

    VSFilterDependency dep{ d->node, p.d == 0 ? rpStrictSpatial : rpGeneral };
    PnlmData *raw = d.release();
    vsapi->createVideoFilter(out, "PNLM", &raw->vi, pnlmGetFrame, pnlmFree,
                             fmParallelRequests, &dep, 1, raw, core);
}

}

void registerPnlm(VSPlugin *plugin, const VSPLUGINAPI *vspapi)
{
    vspapi->registerFunction("PNLM",
                             "clip:vnode;d:int:opt;a:int:opt;sigma:float:opt;mc:int:opt;"
                             "channels:data:opt;device_id:int:opt;info:int:opt;",
                             "clip:vnode;",
                             pnlmCreate, nullptr, plugin);
}
