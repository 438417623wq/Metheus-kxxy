// Standalone numerical check. No Android session, files or real model required.
#include "../../main/cpp/moss_math.h"

static float x[4 * MOSS_D], ref[4 * MOSS_D], w[MOSS_D], m[2 * MOSS_D];
static unsigned seed = 0x14342;
static float random_value(void) {
    seed = seed * 1664525u + 1013904223u;
    return (int)(seed >> 8) / 1234567.f - 6.5f;
}

int test(void) {
    for (int pass = 0; pass < 256; ++pass) {
        const float *bias = pass % 2 ? w : 0;
        for (int c = 0; c < MOSS_D; ++c) {
            w[c] = random_value();
            m[c] = random_value();
            m[c + MOSS_D] = random_value();
        }
        for (int i = 0; i < 4 * MOSS_D; ++i) {
            x[i] = i < MOSS_D ? 0 : random_value();
            ref[i] = bias ? x[i] + w[i % MOSS_D] : x[i];
        }
        if (!moss_bias(x, 4, bias)) return 1;
        for (int i = 0; i < 4 * MOSS_D; ++i) if (x[i] != ref[i]) return 2;
        // Explicitly round all intermediate values as in the original two passes.
        for (int r = 0; r < 4; ++r) {
            float *row = ref + r * MOSS_D;
            volatile double s = 0;
            for (int c = 0; c < MOSS_D; ++c) s += row[c] * row[c];
            float k = (float)(1.0 / __builtin_sqrt(s / MOSS_D + 1e-6));
            for (int c = 0; c < MOSS_D; ++c) row[c] = row[c] * k * w[c];
            for (int c = 0; c < MOSS_D; ++c) row[c] = row[c] * (1.f + m[MOSS_D+c]) + m[c];
        }
        moss_head(x, 4, w, m);
        for (int i = 0; i < 4 * MOSS_D; ++i) {
            union { float f; unsigned u; } a = {x[i]}, b = {ref[i]};
            if (a.u != b.u) return 3;
        }
    }
    x[1] = __builtin_nanf("");
    if (moss_bias(x, 4, 0)) return 4;
    x[1] = w[1] = __FLT_MAX__;
    if (moss_bias(x, 4, w)) return 5;
    return 0;
}

#ifndef __wasm__
int main(void) { return test(); }
#endif
