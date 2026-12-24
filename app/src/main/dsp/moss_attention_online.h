#pragma once
#include <stdint.h>

/* 2^x, for the non-positive score deltas used by this base-2 softmax. The
 * degree-7 polynomial keeps this DSP overlay independent of a libm import. */
static inline float moss_attention_exp2_nonpos(float x) {
    if (!(x < 0.0f)) return 1.0f;
    if (x < -126.0f) return 0.0f;
    int k = (int)x;
    if ((float)k > x) --k;
    const float z = (x - (float)k) * 0.6931471805599453f;
    const float p = 1.0f + z * (1.0f + z * (0.5f + z * (0.1666666667f +
                    z * (0.0416666667f + z * (0.0083333333f +
                    z * (0.0013888889f + z * 0.0001984127f))))));
    union { uint32_t u; float f; } scale;
    scale.u = (uint32_t)(k + 127) << 23;
    return scale.f * p;
}

static inline float moss_attention_online_weight(float old_max, float tile_max,
                                                 int first, float *old_scale) {
    const float next = first || tile_max > old_max ? tile_max : old_max;
    *old_scale = first ? 0.0f : moss_attention_exp2_nonpos(old_max - next);
    return moss_attention_exp2_nonpos(tile_max - next);
}
