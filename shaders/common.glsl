#ifndef LUFTVK_COMMON_GLSL
#define LUFTVK_COMMON_GLSL

layout(constant_id =  0) const uint  LOCAL_X       = 8;
layout(constant_id =  1) const uint  LOCAL_Y       = 8;
layout(constant_id =  2) const int   VI_DIM_X      = 1;
layout(constant_id =  3) const int   VI_DIM_Y      = 1;
layout(constant_id =  4) const int   NLM_S         = 4;
layout(constant_id =  5) const int   NLM_CHANNELS  = 1;
layout(constant_id =  6) const int   NLM_REF       = 0;
layout(constant_id =  7) const int   NLM_WMODE     = 0;
layout(constant_id =  8) const float NLM_H2_INV_NORM = 1.0;
layout(constant_id =  9) const float NLM_WREF      = 1.0;
layout(constant_id = 10) const uint  BLOCK_RESULT  = 1;
layout(constant_id = 11) const int   ROW_WORDS     = 1;
layout(constant_id = 12) const int   SMP_BITS      = 8;
layout(constant_id = 13) const int   SMP_FLOAT     = 0;
layout(constant_id = 14) const float SMP_MAXVAL    = 255.0;

#define SMP_PER_WORD ((SMP_FLOAT == 1) ? 1 : ((SMP_FLOAT == 2) ? 2 : ((SMP_BITS <= 8) ? 4 : 2)))

#define U1_WIDE ((SMP_FLOAT == 2 || SMP_BITS > 8) ? 1 : 0)

#define U1_SLOT(C) ((SMP_FLOAT == 1) ? (C) : ((U1_WIDE != 0) ? ((C) >> 1) : 0))

float u1Decode(uint w, int c)
{
    precise float val;
    if (SMP_FLOAT == 1) {
        val = uintBitsToFloat(w);
    } else if (SMP_FLOAT == 2) {
        vec2 hv = unpackHalf2x16(w);
        val = ((c & 1) == 0) ? hv.x : hv.y;
    } else if (U1_WIDE != 0) {
        val = float((w >> (16u * uint(c & 1))) & 0xFFFFu) * (1.0 / SMP_MAXVAL);
    } else {
        val = float((w >> (8u * uint(c))) & 0xFFu) * (1.0 / SMP_MAXVAL);
    }
    return val;
}

#define U1_GET(BUF, IDX, C) u1Decode(BUF[U1_SLOT(C)].v[IDX], (C))

uint packHalfRTE(float v)
{
    uint x    = floatBitsToUint(v);
    uint sign = (x >> 16) & 0x8000u;
    uint E    = (x >> 23) & 0xFFu;
    uint man  = x & 0x7FFFFFu;

    if (E == 0xFFu)
        return sign | 0x7C00u | (man != 0u ? 0x200u : 0u);

    int exp = int(E) - 112;
    if (exp >= 0x1F)
        return sign | 0x7C00u;

    if (exp <= 0) {
        if (exp < -10)
            return sign;
        man |= 0x800000u;
        uint shift = uint(14 - exp);
        uint h     = man >> shift;
        uint rem   = man & ((1u << shift) - 1u);
        uint mid   = 1u << (shift - 1u);
        if (rem > mid || (rem == mid && (h & 1u) != 0u)) ++h;
        return sign | h;
    }

    uint h   = (uint(exp) << 10) | (man >> 13);
    uint rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u) != 0u)) ++h;
    return sign | h;
}

#endif
