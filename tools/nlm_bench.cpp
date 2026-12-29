// Runs the NLMeans engine without VapourSynth, on noise that is the same
// everywhere. Prints frames per second and a hash of the last output, or with
// ref=1 how far the fused pass is from the separate ones.
//
// LUFTVK_PROFILE=1 adds where the time went.
//
//   nlm_bench w=1920 h=1080 fmt=8 ch=Y d=1 a=2 s=4 strength=5 n=20
//
// fmt: 8..16 integer, 1016 half, 32 single. LUFTVK_TILE picks the tile:
//   0                        separate passes
//   x,y,inv,dirs,run,hold,offsets
//                            tile size, invocations, directions in shared memory
//                            at once (1 or 2), row sums an invocation adds up
//                            together (0: choose), terms used twice held in
//                            registers (1) or read again (0), offsets a dispatch
#include "luftvk_core.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace luftvk;

namespace {

void setTile(const char *v)
{
#ifdef _WIN32
    _putenv_s("LUFTVK_TILE", v);
#else
    setenv("LUFTVK_TILE", v, 1);
#endif
}

uint16_t toHalf(float v)    // for 0 <= v <= 1, rounding down
{
    if (v < 6.2e-5f)
        return 0;
    int e;
    const float m = std::frexp(v, &e);
    return (uint16_t)(((e + 14) << 10) | ((int)(m * 2048.0f) & 1023));
}

float fromHalf(uint16_t h)
{
    const int e = (h >> 10) & 31, m = h & 1023;
    const float f = e ? std::ldexp(1.0f + m / 1024.0f, e - 15) : std::ldexp(m / 1024.0f, -14);
    return (h & 0x8000) ? -f : f;
}

struct Clip {
    size_t stride = 0;
    std::vector<std::vector<uint8_t>> plane;
    std::vector<FrameView> views;

    Clip(const Params &p, uint32_t seed)
    {
        const int bps = p.bytesPerSample();
        stride = ((size_t)p.width * bps + 63) / 64 * 64;
        const int ch = p.numChannels();
        plane.assign((size_t)p.numSlices() * ch, std::vector<uint8_t>(stride * p.height));
        views.resize(p.numSlices());
        for (int t = 0; t < p.numSlices(); ++t)
            for (int c = 0; c < ch; ++c) {
                std::vector<uint8_t> &b = plane[(size_t)t * ch + c];
                for (int y = 0; y < p.height; ++y)
                    for (int x = 0; x < p.width; ++x) {
                        seed = seed * 1664525u + 1013904223u;
                        const int   xt = x + 2 * t;
                        const float v = ((xt / 24 + y / 24 + c) % 3) * 0.3f + 0.1f
                                      + (float)(xt % 96) / 480.0f
                                      + ((float)(seed >> 16) / 65536.0f - 0.5f) * 0.08f;
                        uint8_t *d = b.data() + y * stride + (size_t)x * bps;
                        const float w = std::min(std::max(v, 0.0f), 1.0f);
                        if (p.sampleFormatCode() == 1) {
                            std::memcpy(d, &w, 4);
                        } else {
                            const uint16_t q = p.isHalfFloat() ? toHalf(w)
                                             : (uint16_t)(w * p.maxSampleValue() + 0.5f);
                            if (bps == 1) *d = (uint8_t)q; else std::memcpy(d, &q, 2);
                        }
                    }
                views[t].plane[c] = { b.data(), (ptrdiff_t)stride };
            }
    }
};

struct Result {
    std::vector<uint8_t> data;
    double               fps = 0.0;
    InfoReport           info;
};

bool run(const Params &p, const Clip &src, const Clip *ref, int frames, Result &r)
{
    std::string err;
    std::unique_ptr<Core> core = Core::create(p, err);
    if (!core) {
        std::printf("create: %s\n", err.c_str());
        return false;
    }
    r.info = core->info();
    const size_t row = (size_t)p.width * p.bytesPerSample();
    r.data.assign(row * p.height * p.numChannels(), 0);
    FrameOut out{};
    for (int c = 0; c < p.numChannels(); ++c)
        out.plane[c] = { r.data.data() + row * p.height * c, (ptrdiff_t)row };

    using Clock = std::chrono::steady_clock;
    std::vector<double> ms;
    ProfileReport prof;
    ProfileReport *profOut = core->profilingEnabled() ? &prof : nullptr;
    for (int i = 0; i <= frames; ++i) {
        const auto t = Clock::now();
        if (!core->process(src.views.data(), ref ? ref->views.data() : nullptr, out, err, profOut)) {
            std::printf("process: %s\n", err.c_str());
            return false;
        }
        if (i || !frames)   // the first frame pays for warming up
            ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t).count());
    }
    if (profOut)
        std::printf("last frame, us: upload %llu flush %llu submit %llu wait %llu invalidate %llu readback %llu;"
                    " gpu clear %llu pack %llu nlm %llu unpack %llu\n",
                    (unsigned long long)prof.cpuUploadMemcpyUs, (unsigned long long)prof.cpuFlushUs,
                    (unsigned long long)prof.cpuSubmitUs, (unsigned long long)prof.cpuWaitUs,
                    (unsigned long long)prof.cpuInvalidateUs, (unsigned long long)prof.cpuReadbackMemcpyUs,
                    (unsigned long long)prof.gpuClearUs, (unsigned long long)prof.gpuPackUs,
                    (unsigned long long)prof.gpuNlmFinishUs, (unsigned long long)prof.gpuUnpackUs);
    std::sort(ms.begin(), ms.end());
    r.fps = 1000.0 / ms[ms.size() / 2];
    return true;
}

uint64_t hash(const std::vector<uint8_t> &v)
{
    uint64_t h = 1469598103934665603ull;
    for (uint8_t b : v)
        h = (h ^ b) * 1099511628211ull;
    return h;
}

}

int main(int argc, char **argv)
{
    Params p;
    p.width = 1920; p.height = 1080; p.h = 5.0f;
    int  n = 10, fmt = 8;
    bool compare = false;
    for (int i = 1; i < argc; ++i) {
        const char *eq = std::strchr(argv[i], '=');
        const std::string k = eq ? std::string(argv[i], (size_t)(eq - argv[i])) : std::string(argv[i]);
        const char *v = eq ? eq + 1 : "";
        bool isAuto = false;
        if      (k == "w")        p.width    = std::atoi(v);
        else if (k == "h")        p.height   = std::atoi(v);
        else if (k == "fmt")      fmt        = std::atoi(v);
        else if (k == "ch" && parseChannels(v, p.channels, isAuto)) {}
        else if (k == "d")        p.d        = std::atoi(v);
        else if (k == "a")        p.a        = std::atoi(v);
        else if (k == "s")        p.s        = std::atoi(v);
        else if (k == "wmode")    p.wmode    = std::atoi(v);
        else if (k == "wref")     p.wref     = (float)std::atof(v);
        else if (k == "strength") p.h        = (float)std::atof(v);
        else if (k == "rclip")    p.hasRef   = std::atoi(v) != 0;
        else if (k == "dev")      p.deviceId = std::atoi(v);
        else if (k == "n")        n          = std::atoi(v);
        else if (k == "ref")      compare    = std::atoi(v) != 0;
        else { std::printf("unknown argument %s\n", argv[i]); return 2; }
    }
    p.sampleType    = (fmt == 32 || fmt == 1016) ? SampleType::Float : SampleType::Integer;
    p.bitsPerSample = fmt == 1016 ? 16 : fmt;

    const Clip src(p, 1);
    const Clip ref(p, p.hasRef ? 2 : 1);
    const Clip *rclip = p.hasRef ? &ref : nullptr;

    Result a;
    if (!run(p, src, rclip, n, a))
        return 1;
    const InfoReport &i = a.info;
    std::printf("%s  tile %dx%d (x%d) inv %d shared %d offsets %d dispatches %d submits %d\n",
                i.deviceName.c_str(), i.blockX, i.blockY, i.blockResult, i.invocations,
                i.sharedBytes, i.offsets, i.dispatches, i.submissions);
    if (!compare) {
        std::printf("%.2f fps  %016llx\n", a.fps, (unsigned long long)hash(a.data));
        return 0;
    }

    Result b;
    setTile("0");
    if (!run(p, src, rclip, n, b))
        return 1;
    // Integers in code values, floats in units of 1e-6.
    double worst = 0.0;
    size_t differ = 0;
    const int    bps   = p.bytesPerSample();
    const size_t count = a.data.size() / bps;
    for (size_t s = 0; s < count; ++s) {
        double x, y;
        const uint8_t *pa = a.data.data() + s * bps, *pb = b.data.data() + s * bps;
        if (bps == 4) {
            float u, v; std::memcpy(&u, pa, 4); std::memcpy(&v, pb, 4);
            x = u * 1e6; y = v * 1e6;
        } else if (bps == 2) {
            uint16_t u, v; std::memcpy(&u, pa, 2); std::memcpy(&v, pb, 2);
            x = p.isHalfFloat() ? fromHalf(u) * 1e6 : u;
            y = p.isHalfFloat() ? fromHalf(v) * 1e6 : v;
        } else {
            x = *pa; y = *pb;
        }
        if (std::memcmp(pa, pb, bps)) ++differ;
        if (!(std::fabs(x - y) <= worst)) worst = std::fabs(x - y);
    }
    std::printf("%s  %.2f fps against %.2f  differing %zu of %zu, at most %g\n",
                differ ? "DIFFERENT" : "identical", a.fps, b.fps, differ, count, worst);
    return 0;
}
