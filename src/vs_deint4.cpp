#include "vs_deint4.h"

#include "comb_detect.h"
#include "deint_engine.h"

#include <VSHelper4.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <memory>
#include <string>

using namespace luftvk;

namespace {

const char *kPrefix   = "luftvk.Deinterlace: ";
// Internal property that carries a frame's FieldStats from the measuring node
// to the deinterlacing one, so that VapourSynth caches them with the frame.
const char *kStatsKey = "_LuftVK_FieldStats";
constexpr int kStatsLen = 4;
// The field order is judged over this many frames on either side.
constexpr int kWindow = 3;
// Standard deviations by which the evidence for a field order must exceed what
// chance would give; less is asked for when the clip is flagged as interlaced.
constexpr double kSure    = 4.0;
constexpr double kFlagged = 2.0;

int clampFrame(int n, int numFrames)
{
    return std::min(std::max(n, 0), numFrames - 1);
}

// ---------------------------------------------------------------- measuring

struct MeasureData {
    VSNode     *node = nullptr;
    VSVideoInfo vi{};
    PlaneFormat fmt;
    int         plane = 0;
};

const VSFrame *VS_CC measureGetFrame(int n, int activationReason, void *instanceData, void **,
                                     VSFrameContext *frameCtx, VSCore *core, const VSAPI *vsapi)
{
    MeasureData *d = static_cast<MeasureData *>(instanceData);
    const bool hasPrev = n > 0;
    const bool hasNext = n < d->vi.numFrames - 1;

    if (activationReason == arInitial) {
        if (hasPrev) vsapi->requestFrameFilter(n - 1, d->node, frameCtx);
        vsapi->requestFrameFilter(n, d->node, frameCtx);
        if (hasNext) vsapi->requestFrameFilter(n + 1, d->node, frameCtx);
        return nullptr;
    }
    if (activationReason != arAllFramesReady)
        return nullptr;

    const VSFrame *f[3] = {
        hasPrev ? vsapi->getFrameFilter(n - 1, d->node, frameCtx) : nullptr,
        vsapi->getFrameFilter(n, d->node, frameCtx),
        hasNext ? vsapi->getFrameFilter(n + 1, d->node, frameCtx) : nullptr,
    };
    const void *ptr[3]    = {};
    ptrdiff_t   stride[3] = {};
    for (int i = 0; i < 3; ++i) {
        if (f[i]) {
            ptr[i]    = vsapi->getReadPtr(f[i], d->plane);
            stride[i] = vsapi->getStride(f[i], d->plane);
        }
    }
    const FieldStats s = measureFields(ptr[0], ptr[1], ptr[2], stride[0], stride[1], stride[2],
                                       d->fmt);

    VSFrame *dst = vsapi->copyFrame(f[1], core);
    const double v[kStatsLen] = { s.order, s.orderVariance, s.misfitTff, s.misfitBff };
    vsapi->mapSetFloatArray(vsapi->getFramePropertiesRW(dst), kStatsKey, v, kStatsLen);
    for (const VSFrame *fr : f)
        vsapi->freeFrame(fr);
    return dst;
}

void VS_CC measureFree(void *instanceData, VSCore *, const VSAPI *vsapi)
{
    MeasureData *d = static_cast<MeasureData *>(instanceData);
    vsapi->freeNode(d->node);
    delete d;
}

bool readStats(const VSFrame *f, FieldStats &s, const VSAPI *vsapi)
{
    const VSMap *props = vsapi->getFramePropertiesRO(f);
    if (vsapi->mapNumElements(props, kStatsKey) != kStatsLen)
        return false;
    const double *v = vsapi->mapGetFloatArray(props, kStatsKey, nullptr);
    s.order         = v[0];
    s.orderVariance = v[1];
    s.misfitTff     = v[2];
    s.misfitBff     = v[3];
    return true;
}

// ------------------------------------------------------------ deinterlacing

struct DeintData {
    VSNode     *node = nullptr;
    VSVideoInfo vi{};               // of the output
    int         numFrames = 0;      // of the input
    int         order     = -1;     // -1 auto, 0 bottom, 1 top field first
    bool        detect    = true;
    bool        doubleRate = false;
    int         window    = 0;      // 0 when nothing has to be detected
    std::unique_ptr<DeintEngine> engine;
};

struct Decision {
    bool deinterlace = true;
    bool topFirst    = true;
};

Decision decide(const DeintData *d, int n, VSFrameContext *frameCtx, const VSAPI *vsapi)
{
    Decision out;
    int64_t fieldBased = 0;
    {
        const VSFrame *f = vsapi->getFrameFilter(n, d->node, frameCtx);
        int e = 0;
        fieldBased = vsapi->mapGetInt(vsapi->getFramePropertiesRO(f), "_FieldBased", 0, &e);
        if (e) fieldBased = 0;
        vsapi->freeFrame(f);
    }
    const bool flagged = fieldBased == 1 || fieldBased == 2;

    FieldStats own;
    double order = 0.0, variance = 0.0;
    if (d->window > 0) {
        const int lo = clampFrame(n - d->window, d->numFrames);
        const int hi = clampFrame(n + d->window, d->numFrames);
        for (int i = lo; i <= hi; ++i) {
            const VSFrame *f = vsapi->getFrameFilter(i, d->node, frameCtx);
            FieldStats s;
            if (readStats(f, s, vsapi)) {
                if (i == n) own = s;
                order    += s.order;
                variance += s.orderVariance;
            }
            vsapi->freeFrame(f);
        }
    }
    const double score    = variance > 0.0 ? order / std::sqrt(variance) : 0.0;
    const bool   seenTop  = score > 0.0;
    const double sureness = std::fabs(score);

    // What the pictures show beats the flag, which is often wrong.
    if (d->order >= 0)          out.topFirst = d->order == 1;
    else if (sureness >= kSure) out.topFirst = seenTop;
    else if (flagged)           out.topFirst = fieldBased == 2;
    else                        out.topFirst = score >= 0.0;

    if (d->detect)
        out.deinterlace = sureness >= (flagged ? kFlagged : kSure) && isInterlaced(own, seenTop);
    return out;
}

const VSFrame *VS_CC deintGetFrame(int n, int activationReason, void *instanceData, void **,
                                   VSFrameContext *frameCtx, VSCore *core, const VSAPI *vsapi)
{
    DeintData *d = static_cast<DeintData *>(instanceData);
    const int  src    = d->doubleRate ? n / 2 : n;
    const bool second = d->doubleRate && (n & 1);

    if (activationReason == arInitial) {
        const int radius = std::max(d->window, 1);
        const int lo = clampFrame(src - radius, d->numFrames);
        const int hi = clampFrame(src + radius, d->numFrames);
        for (int i = lo; i <= hi; ++i)
            vsapi->requestFrameFilter(i, d->node, frameCtx);
        return nullptr;
    }
    if (activationReason != arAllFramesReady)
        return nullptr;

    const Decision dec = decide(d, src, frameCtx, vsapi);
    const VSFrame *cur = vsapi->getFrameFilter(src, d->node, frameCtx);
    VSFrame *dst = nullptr;

    if (!dec.deinterlace) {
        dst = vsapi->copyFrame(cur, core);
    } else {
        dst = vsapi->newVideoFrame(&d->vi.format, d->vi.width, d->vi.height, cur, core);

        DeintJob job;
        job.keepTop    = dec.topFirst != second;
        job.firstField = !second;
        // The field before the clip's first one and after its last do not exist.
        job.intra      = second ? src == d->numFrames - 1 : src == 0;

        const VSFrame *f[3];
        for (int i = 0; i < 3; ++i) {
            job.frame[i] = clampFrame(src + i - 1, d->numFrames);
            f[i] = vsapi->getFrameFilter(job.frame[i], d->node, frameCtx);
            for (int c = 0; c < d->vi.format.numPlanes; ++c) {
                job.view[i].plane[c].data   = vsapi->getReadPtr(f[i], c);
                job.view[i].plane[c].stride = vsapi->getStride(f[i], c);
            }
        }
        FrameOut out{};
        for (int c = 0; c < d->vi.format.numPlanes; ++c) {
            out.plane[c].data   = vsapi->getWritePtr(dst, c);
            out.plane[c].stride = vsapi->getStride(dst, c);
        }
        std::string err;
        const bool ok = d->engine->process(job, out, err);
        for (const VSFrame *fr : f)
            vsapi->freeFrame(fr);
        if (!ok) {
            vsapi->setFilterError((std::string(kPrefix) + err).c_str(), frameCtx);
            vsapi->freeFrame(cur);
            vsapi->freeFrame(dst);
            return nullptr;
        }
    }
    vsapi->freeFrame(cur);

    VSMap *props = vsapi->getFramePropertiesRW(dst);
    vsapi->mapDeleteKey(props, kStatsKey);
    vsapi->mapDeleteKey(props, "_Field");
    vsapi->mapSetInt(props, "_FieldBased", 0, maReplace);
    vsapi->mapSetInt(props, "LuftVK_Deinterlaced", dec.deinterlace, maReplace);
    if (dec.deinterlace)
        vsapi->mapSetInt(props, "LuftVK_TopFieldFirst", dec.topFirst, maReplace);
    if (d->doubleRate) {
        int e1 = 0, e2 = 0;
        int64_t num = vsapi->mapGetInt(props, "_DurationNum", 0, &e1);
        int64_t den = vsapi->mapGetInt(props, "_DurationDen", 0, &e2);
        if (!e1 && !e2 && num > 0 && den > 0) {
            vsh::muldivRational(&num, &den, 1, 2);
            vsapi->mapSetInt(props, "_DurationNum", num, maReplace);
            vsapi->mapSetInt(props, "_DurationDen", den, maReplace);
        }
    }
    return dst;
}

void VS_CC deintFree(void *instanceData, VSCore *, const VSAPI *vsapi)
{
    DeintData *d = static_cast<DeintData *>(instanceData);
    vsapi->freeNode(d->node);
    delete d;
}

void VS_CC deintCreate(const VSMap *in, VSMap *out, void *, VSCore *core, const VSAPI *vsapi)
{
    std::unique_ptr<DeintData> d(new DeintData());
    d->node      = vsapi->mapGetNode(in, "clip", 0, nullptr);
    d->vi        = *vsapi->getVideoInfo(d->node);
    d->numFrames = d->vi.numFrames;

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
    if (fi.sampleType == stInteger ? (fi.bitsPerSample < 8 || fi.bitsPerSample > 16)
                                   : (fi.bitsPerSample != 16 && fi.bitsPerSample != 32)) {
        fail("P8 to P16, Half and Single are supported!");
        return;
    }
    if (d->vi.width > 8192 || d->vi.height > 8192) {
        fail("8192x8192 is the highest resolution supported!");
        return;
    }
    if ((d->vi.height >> fi.subSamplingH) < 4) {
        fail("every plane must have at least 4 lines!");
        return;
    }

    d->order     = getInt("order", -1);
    d->detect    = getInt("detect", 1) != 0;
    const int rate     = getInt("rate", 1);
    const int deviceId = getInt("device_id", 0);
    if (d->order < -1 || d->order > 1) { fail("'order' must be -1 (auto), 0 (BFF) or 1 (TFF)!"); return; }
    if (rate != 1 && rate != 2)        { fail("'rate' must be 1 or 2!"); return; }
    if (deviceId < 0)                  { fail("'device_id' must be greater than or equal to 0!"); return; }

    d->doubleRate = rate == 2;
    if (d->doubleRate) {
        if (d->vi.numFrames > INT_MAX / 2) { fail("the clip is too long for rate=2!"); return; }
        d->vi.numFrames *= 2;
        if (d->vi.fpsNum > 0 && d->vi.fpsDen > 0)
            vsh::muldivRational(&d->vi.fpsNum, &d->vi.fpsDen, 2, 1);
    }

    DeintParams p;
    p.numPlanes     = fi.numPlanes;
    p.sampleType    = fi.sampleType == stFloat ? SampleType::Float : SampleType::Integer;
    p.bitsPerSample = fi.bitsPerSample;
    p.deviceId      = deviceId;
    for (int c = 0; c < fi.numPlanes; ++c) {
        p.width[c]  = d->vi.width  >> (c ? fi.subSamplingW : 0);
        p.height[c] = d->vi.height >> (c ? fi.subSamplingH : 0);
    }
    std::string err;
    d->engine = DeintEngine::create(p, err);
    if (!d->engine) { fail(err); return; }

    if (d->detect || d->order < 0) {
        d->window = kWindow;
        std::unique_ptr<MeasureData> m(new MeasureData());
        m->node  = d->node;
        m->vi    = *vsapi->getVideoInfo(d->node);
        m->plane = fi.colorFamily == cfRGB ? 1 : 0;
        m->fmt   = { m->vi.width, m->vi.height, p.sampleType, p.bitsPerSample };
        VSFilterDependency dep{ m->node, rpGeneral };
        MeasureData *raw = m.release();
        d->node = vsapi->createVideoFilter2("DeinterlaceMeasure", &raw->vi, measureGetFrame,
                                            measureFree, fmParallel, &dep, 1, raw, core);
        if (!d->node) { fail("could not create the measuring filter"); return; }
    }

    VSFilterDependency dep{ d->node, rpGeneral };
    DeintData *raw = d.release();
    vsapi->createVideoFilter(out, "Deinterlace", &raw->vi, deintGetFrame, deintFree,
                             fmParallelRequests, &dep, 1, raw, core);
}

}

void registerDeinterlace(VSPlugin *plugin, const VSPLUGINAPI *vspapi)
{
    vspapi->registerFunction("Deinterlace",
                             "clip:vnode;order:int:opt;rate:int:opt;detect:int:opt;"
                             "device_id:int:opt;",
                             "clip:vnode;",
                             deintCreate, nullptr, plugin);
}
