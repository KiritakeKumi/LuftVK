#pragma once

#include <string>

namespace luftvk {

enum class ChannelMode { Y, UV, YUV, RGB };

enum class SampleType { Integer, Float };

inline int channelModeToRef(ChannelMode m)
{
    switch (m) {
        case ChannelMode::Y:   return 0;
        case ChannelMode::UV:  return 1;
        case ChannelMode::YUV: return 2;
        case ChannelMode::RGB: return 3;
    }
    return 0;
}

inline int channelModeCount(ChannelMode m)
{
    switch (m) {
        case ChannelMode::Y:   return 1;
        case ChannelMode::UV:  return 2;
        case ChannelMode::YUV: return 3;
        case ChannelMode::RGB: return 3;
    }
    return 1;
}

inline bool parseChannels(const char *str, ChannelMode &out, bool &isAuto)
{
    auto ieq = [](const char *a, const char *b) {
        for (; *a && *b; ++a, ++b) {
            char ca = (*a >= 'a' && *a <= 'z') ? (char)(*a - 32) : *a;
            char cb = (*b >= 'a' && *b <= 'z') ? (char)(*b - 32) : *b;
            if (ca != cb) return false;
        }
        return *a == *b;
    };
    isAuto = false;
    if (!str)                { isAuto = true; return true; }
    if (ieq(str, "AUTO"))    { isAuto = true; return true; }
    if (ieq(str, "Y"))       { out = ChannelMode::Y;   return true; }
    if (ieq(str, "UV"))      { out = ChannelMode::UV;  return true; }
    if (ieq(str, "YUV"))     { out = ChannelMode::YUV; return true; }
    if (ieq(str, "RGB"))     { out = ChannelMode::RGB; return true; }
    return false;
}

struct Params {

    int   d     = 1;
    int   a     = 2;
    int   s     = 4;
    int   wmode = 0;
    float h     = 1.2f;
    float wref  = 1.0f;

    ChannelMode channels = ChannelMode::Y;
    bool        hasRef   = false;

    int        width  = 0;
    int        height = 0;
    SampleType sampleType    = SampleType::Integer;
    int        bitsPerSample = 8;

    int         deviceId   = 0;
    std::string deviceType = "AUTO";
    int         oclX = 0, oclY = 0, oclR = 0;
    bool        info = false;

    bool validate(std::string &err) const;

    float h2InvNorm() const
    {
        const float kNorm   = 255.0f * 255.0f;
        const float kLegacy = 3.0f;
        const float sSize   = static_cast<float>((2 * s + 1) * (2 * s + 1));
        return kNorm / (kLegacy * h * h * sSize);
    }

    float maxSampleValue() const
    {
        if (sampleType == SampleType::Float)
            return 1.0f;
        return static_cast<float>((1u << bitsPerSample) - 1u);
    }

    bool isHalfFloat() const
    {
        return sampleType == SampleType::Float && bitsPerSample == 16;
    }

    int sampleFormatCode() const
    {
        if (sampleType != SampleType::Float)
            return 0;
        return bitsPerSample == 16 ? 2 : 1;
    }

    int bytesPerSample() const
    {
        if (sampleType == SampleType::Float)
            return bitsPerSample == 16 ? 2 : 4;
        return bitsPerSample <= 8 ? 1 : 2;
    }

    int numChannels() const { return channelModeCount(channels); }
    int numSlices()   const { return 2 * d + 1; }
};

}
