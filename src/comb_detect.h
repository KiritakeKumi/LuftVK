#pragma once

#include "luftvk_params.h"

#include <cstddef>

namespace luftvk {

struct PlaneFormat {
    int        width  = 0;
    int        height = 0;
    SampleType sampleType    = SampleType::Integer;
    int        bitsPerSample = 8;
};

// How well the fields of the neighbouring frames fit a frame, measured as the
// comb energy left when they replace one of its own fields. Every figure is a
// difference of two energies taken over the same lines, so noise, which is as
// rough in one field as in any other, cancels out.
struct FieldStats {
    // Summed over blocks: how much better the fields that are closest in time
    // under top field first fit than those under bottom field first, and the
    // sum of the squares, which gives the spread to expect from chance alone.
    double order         = 0.0;
    double orderVariance = 0.0;
    // How much worse those fields fit than the frame's own ones.
    double misfitTff = 0.0;
    double misfitBff = 0.0;
};

// prev/next may be null at the ends of a clip.
FieldStats measureFields(const void *prev, const void *cur, const void *next,
                         ptrdiff_t prevStride, ptrdiff_t curStride, ptrdiff_t nextStride,
                         const PlaneFormat &fmt);

// Whether the fields of a frame are from different instants, given the field
// order of the footage around it.
bool isInterlaced(const FieldStats &s, bool topFirst);

}
