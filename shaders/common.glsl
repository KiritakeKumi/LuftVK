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

#endif
