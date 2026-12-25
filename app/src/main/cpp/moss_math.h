// No fast-math or FMA contraction. Match Kotlin's float products and ordered double sum.
#pragma once
#define MOSS_D 3072

static inline int moss_bias(float *restrict data, int rows, const float *restrict bias) {
    unsigned bad = 0;
    for (int r = 0; r < rows; ++r) {
        float *row = data + r * MOSS_D;
        for (int c = 0; c < MOSS_D; ++c) {
            float x = row[c];
            if (bias) row[c] = x = x + bias[c];
            bad |= !__builtin_isfinite(x);
        }
    }
    return !bad;
}

static inline void moss_head(float *restrict data, int rows, const float *restrict norm,
                             const float *restrict mod) {
#if defined(__clang__)
    #pragma clang fp contract(off)
#endif
    for (int r = 0; r < rows; ++r) {
        float *row = data + r * MOSS_D;
        double sum = 0;
        for (int c = 0; c < MOSS_D; ++c) sum += row[c] * row[c];
        const float k = (float)(1.0 / __builtin_sqrt(sum / MOSS_D + 1e-6));
        for (int c = 0; c < MOSS_D; ++c)
            row[c] = row[c] * k * norm[c] * (1.f + mod[MOSS_D + c]) + mod[c];
    }
}
