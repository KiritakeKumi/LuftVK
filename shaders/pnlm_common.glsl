#ifndef LUFTVK_PNLM_COMMON_GLSL
#define LUFTVK_PNLM_COMMON_GLSL

#include "common.glsl"

// Frames live in ring slots of padded planes, so that no window that motion
// can reach needs bounds checks. "src" planes keep the format of the clip,
// "guide" planes are what patches are compared on.
layout(constant_id = 20) const int   PAD        = 0;
layout(constant_id = 21) const int   SRC_STRIDE = 1;    // words
layout(constant_id = 22) const int   SRC_SLOT   = 1;    // words
layout(constant_id = 23) const int   GUI_STRIDE = 1;
layout(constant_id = 24) const int   GUI_SLOT   = 1;
layout(constant_id = 25) const int   GUI_BITS   = 8;
layout(constant_id = 26) const int   GUI_FLOAT  = 0;
layout(constant_id = 27) const float GUI_MAX    = 255.0;
layout(constant_id = 28) const int   SLOTS      = 1;
layout(constant_id = 29) const int   SEARCH_A   = 2;
layout(constant_id = 31) const int   MATCHES    = 15;
layout(constant_id = 32) const int   ID_BITS    = 9;
layout(constant_id = 33) const float W_SUB      = 0.0;
layout(constant_id = 34) const float W_INV      = 1.0;
layout(constant_id = 35) const float V_INV      = 1.0;
layout(constant_id = 36) const int   PATCHES_X  = 1;
layout(constant_id = 37) const int   PATCHES_Y  = 1;
layout(constant_id = 38) const int   BLOCKS_X   = 1;
layout(constant_id = 39) const int   BLOCKS_Y   = 1;
layout(constant_id = 40) const int   EST_ROWS   = 1;
layout(constant_id = 41) const int   MOTION     = 0;
layout(constant_id = 42) const int   PYR_W1     = 1;    // words, 4 samples each
layout(constant_id = 43) const int   PYR_W2     = 1;
layout(constant_id = 44) const int   PYR_OFF2   = 0;
layout(constant_id = 45) const int   PYR_SLOT   = 1;
layout(constant_id = 46) const int   LEVEL      = 0;
layout(constant_id = 47) const int   CELL       = 3;
layout(constant_id = 48) const int   RANGE      = 2;
layout(constant_id = 49) const float MARGIN     = 0.0;  // mean difference that motion must gain
layout(constant_id = 50) const float D_FLOOR    = 0.0;  // patch distance that noise alone causes

layout(constant_id = 51) const float PYR_BIAS   = 0.0;  // makes signed samples positive

layout(push_constant) uniform Push {
    int slotBase;       // ring slot of time index 0
    int tFirst;         // time indices that hold a frame of the clip
    int tLast;
    int tCenter;
    int row0;           // first block row, or first pixel row
    int row1;           // end of the pixel rows
    int slot;
    int level;
} pc;

// 6x6 patches every 3 pixels, the first one 3 pixels outside: every pixel lies
// in exactly 2x2 of them. A block is 8x8 cells of 3x3 pixels, which make 7x7
// patches that share one motion vector.
const int PATCH      = 6;
const int STEP       = 3;
const int BLOCK_SIDE = 7;

// Words of the estimates: one line per pixel row of the patches, so that the
// merge reads them in order.
int estWord(int patchRow, int px, int c, int j)
{
    return (((patchRow % EST_ROWS) * NLM_CHANNELS + c) * PATCH + j) * (PATCHES_X * 3) + px * 3;
}

int slotOf(int t) { return (pc.slotBase + t) % SLOTS; }

#define SRC_SHIFT ((SMP_FLOAT == 1) ? 0 : ((SMP_FLOAT == 2 || SMP_BITS > 8) ? 1 : 2))
#define GUI_SHIFT ((GUI_FLOAT == 1) ? 0 : ((GUI_FLOAT == 2 || GUI_BITS > 8) ? 1 : 2))

float decodeAt(uint w, int x, int flt, int bits, float maxval)
{
    if (flt == 1)
        return uintBitsToFloat(w);
    if (flt == 2) {
        vec2 hv = unpackHalf2x16(w);
        return ((x & 1) == 0) ? hv.x : hv.y;
    }
    if (bits > 8)
        return float((w >> (16u * uint(x & 1))) & 0xFFFFu) * (1.0 / maxval);
    return float((w >> (8u * uint(x & 3))) & 0xFFu) * (1.0 / maxval);
}

// x and y count from the corner of the padding.
int srcWord(int slot, int x, int y) { return slot * SRC_SLOT + y * SRC_STRIDE + (x >> SRC_SHIFT); }
int guiWord(int slot, int x, int y) { return slot * GUI_SLOT + y * GUI_STRIDE + (x >> GUI_SHIFT); }
#define SRC_GET(BUF, C, SLOT, X, Y) \
    decodeAt(BUF[C].v[srcWord((SLOT), (X), (Y))], (X), SMP_FLOAT, SMP_BITS, SMP_MAXVAL)
#define GUI_GET(BUF, C, SLOT, X, Y) \
    decodeAt(BUF[C].v[guiWord((SLOT), (X), (Y))], (X), GUI_FLOAT, GUI_BITS, GUI_MAX)

uint shiftRight(uint a, uint b, uint o) { return (o == 0u) ? a : ((a >> o) | (b << (32u - o))); }

// Reading runs of neighbouring samples word by word is much cheaper than
// decoding them one by one. NAME returns the next four samples: i is the word
// that holds the first one, o its bit offset there, and "carry" word i, which
// becomes the first word of the four samples after them.
#define QUAD_WORDS(SHIFT) (4 >> SHIFT)
#define BIT_OFFSET(X, SHIFT) (uint((X) & ((1 << SHIFT) - 1)) * uint(32 >> SHIFT))
#define DEFINE_NEXT(NAME, BUF, SHIFT, FLT, MAXVAL)                                      \
vec4 NAME(int c, int i, uint o, inout uint carry)                                       \
{                                                                                       \
    uint a = carry;                                                                     \
    uint b = BUF[c].v[i + 1];                                                           \
    if (SHIFT == 2) {                                                                   \
        carry = b;                                                                      \
        return unpackUnorm4x8(shiftRight(a, b, o));                                     \
    }                                                                                   \
    uint d = BUF[c].v[i + 2];                                                           \
    if (SHIFT == 1) {                                                                   \
        carry = d;                                                                      \
        a = shiftRight(a, b, o);                                                        \
        b = shiftRight(b, d, o);                                                        \
        return (FLT == 2) ? vec4(unpackHalf2x16(a), unpackHalf2x16(b))                  \
                          : vec4(unpackUnorm2x16(a), unpackUnorm2x16(b)) * (65535.0 / MAXVAL); \
    }                                                                                   \
    carry = BUF[c].v[i + 4];                                                            \
    return uintBitsToFloat(uvec4(a, b, d, BUF[c].v[i + 3]));                            \
}

// The same for a single run: four samples from pixel x of the row that starts
// at word "row".
#define DEFINE_QUAD(NAME, NEXT, BUF, SHIFT)                                             \
vec4 NAME(int c, int row, int x)                                                        \
{                                                                                       \
    int  i = row + (x >> SHIFT);                                                        \
    uint carry = BUF[c].v[i];                                                           \
    return NEXT(c, i, BIT_OFFSET(x, SHIFT), carry);                                     \
}

int  packVector(ivec2 v) { return (v.x & 0xFFFF) | (v.y << 16); }
ivec2 unpackVector(int p) { return ivec2(bitfieldExtract(p, 0, 16), p >> 16); }

#endif
