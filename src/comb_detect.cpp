#include "comb_detect.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace luftvk {
namespace {

// Combing spans at least the few pixels something moved, noise does not:
// summing the comb response over a run of pixels favours the former.
constexpr int kRun         = 4;
constexpr int kBlockRuns   = 2;
constexpr int kBlockHeight = 8;

float halfToFloat(uint16_t h)
{
    const int   exp = (h >> 10) & 0x1F;
    const int   man = h & 0x3FF;
    const float mag = exp ? std::ldexp((float)(man | 0x400), exp - 25)
                          : std::ldexp((float)man, -24);
    return (h & 0x8000) ? -mag : mag;
}

uint8_t unitToByte(float v)
{
    return (uint8_t)(std::min(std::max(v, 0.0f), 1.0f) * 255.0f + 0.5f);
}

// Detection works on 8-bit samples; deeper formats are reduced row by row.
void loadRow(const void *plane, ptrdiff_t stride, int y, uint8_t *dst, const PlaneFormat &f)
{
    const uint8_t *src = (const uint8_t *)plane + stride * y;
    if (f.sampleType == SampleType::Float) {
        if (f.bitsPerSample == 32) {
            const float *s = (const float *)src;
            for (int x = 0; x < f.width; ++x) dst[x] = unitToByte(s[x]);
        } else {
            const uint16_t *s = (const uint16_t *)src;
            for (int x = 0; x < f.width; ++x) dst[x] = unitToByte(halfToFloat(s[x]));
        }
    } else if (f.bitsPerSample > 8) {
        const uint16_t *s = (const uint16_t *)src;
        const int shift = f.bitsPerSample - 8;
        for (int x = 0; x < f.width; ++x) dst[x] = (uint8_t)std::min(s[x] >> shift, 255);
    } else {
        std::memcpy(dst, src, (size_t)f.width);
    }
}

}

FieldStats measureFields(const void *prev, const void *cur, const void *next,
                         ptrdiff_t prevStride, ptrdiff_t curStride, ptrdiff_t nextStride,
                         const PlaneFormat &fmt)
{
    FieldStats out;
    const int blocks = fmt.width / (kRun * kBlockRuns);
    if ((!prev && !next) || blocks == 0 || fmt.height < 3)
        return out;

    const size_t w = (size_t)fmt.width;
    std::vector<uint8_t> rows(w * 5);
    uint8_t *up   = rows.data();
    uint8_t *mid  = up + w;
    uint8_t *down = mid + w;
    uint8_t *prow = down + w;
    uint8_t *nrow = prow + w;
    loadRow(cur, curStride, 0, up, fmt);
    loadRow(cur, curStride, 1, mid, fmt);

    // Energies by line parity, with each line taken from the frame itself, the
    // previous and the next one.
    double eOwn[2] = {}, ePrev[2] = {}, eNext[2] = {};
    std::vector<int32_t> blockOrder((size_t)blocks, 0);

    auto flush = [&]() {
        for (int32_t &b : blockOrder) {
            out.order         += b;
            out.orderVariance += (double)b * b;
            b = 0;
        }
    };

    for (int y = 1; y < fmt.height - 1; ++y) {
        loadRow(cur, curStride, y + 1, down, fmt);
        if (prev) loadRow(prev, prevStride, y, prow, fmt);
        if (next) loadRow(next, nextStride, y, nrow, fmt);
        const uint8_t *p = prev ? prow : nrow;
        const uint8_t *n = next ? nrow : prow;

        // The closest foreign fields of a top-field-first frame are the
        // previous bottom one (odd lines) and the next top one (even lines).
        const int sign = (y & 1) ? 1 : -1;
        int64_t rowOwn = 0, rowPrev = 0, rowNext = 0;
        for (int b = 0; b < blocks; ++b) {
            int32_t own = 0, pr = 0, nx = 0;
            for (int r = 0; r < kBlockRuns; ++r) {
                const int x0 = (b * kBlockRuns + r) * kRun;
                int32_t around = 0, sc = 0, sp = 0, sn = 0;
                for (int x = x0; x < x0 + kRun; ++x) {
                    around += up[x] + down[x];
                    sc     += mid[x];
                    sp     += p[x];
                    sn     += n[x];
                }
                own += (around - 2 * sc) * (around - 2 * sc);
                pr  += (around - 2 * sp) * (around - 2 * sp);
                nx  += (around - 2 * sn) * (around - 2 * sn);
            }
            rowOwn  += own;
            rowPrev += pr;
            rowNext += nx;
            blockOrder[(size_t)b] += sign * (nx - pr);
        }
        eOwn[y & 1]  += (double)rowOwn;
        ePrev[y & 1] += (double)rowPrev;
        eNext[y & 1] += (double)rowNext;
        if (y % kBlockHeight == 0)
            flush();

        std::swap(up, mid);
        std::swap(mid, down);
    }
    flush();

    // A neighbour across a scene cut fits nowhere and would drown the other.
    const double totalPrev = ePrev[0] + ePrev[1];
    const double totalNext = eNext[0] + eNext[1];
    const bool   usePrev   = prev && (!next || totalPrev <= 3.0 * totalNext);
    const bool   useNext   = next && (!prev || totalNext <= 3.0 * totalPrev);

    const double tPrev = ePrev[1] - eOwn[1], bPrev = ePrev[0] - eOwn[0];
    const double tNext = eNext[0] - eOwn[0], bNext = eNext[1] - eOwn[1];
    if (usePrev && useNext) {
        out.misfitTff = tPrev + tNext;
        out.misfitBff = bPrev + bNext;
    } else {
        // With one neighbour the two orders are seen on different lines, which
        // is good enough to judge this frame but no evidence of the order.
        out.order = out.orderVariance = 0.0;
        out.misfitTff = 2.0 * (usePrev ? tPrev : tNext);
        out.misfitBff = 2.0 * (usePrev ? bPrev : bNext);
    }
    return out;
}

bool isInterlaced(const FieldStats &s, bool topFirst)
{
    const double same  = topFirst ? s.misfitTff : s.misfitBff;
    const double other = topFirst ? s.misfitBff : s.misfitTff;
    // Interlaced: the nearest foreign fields fit about as well as the frame's
    // own, those of the other order do not. Progressive: both are a full frame
    // away. The factor keeps the clean frames of telecined film, whose one
    // repeated field fits perfectly, on the progressive side.
    return other - same > 2.0 * std::max(same, 0.0);
}

}
