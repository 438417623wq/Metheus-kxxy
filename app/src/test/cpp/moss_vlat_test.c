#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../../main/cpp/moss_vlat.h"

#ifdef NDEBUG
#error Test with -UNDEBUG so assertions always run
#endif

static void reference_pack(const float *x0, const float *mean, const float *std,
                           __fp16 *dst, int gh, int gw, int wd) {
    const int h = 2 * gh, w = 2 * gw;
    memset(dst, 0, (size_t)h * (size_t)wd * 32 * sizeof(*dst));
    const size_t n = (size_t)gh * (size_t)gw;
    for (int row = 0; row < h; ++row) {
        for (int col = 0; col < w; ++col) {
            const int py = row & 1, px = col & 1;
            const size_t i = (size_t)(row / 2) * (size_t)gw + (size_t)(col / 2);
            const size_t token = (size_t)row * (size_t)wd + (size_t)col;
            __fp16 *out = dst + (token >> 5) * 1024 + 32 * (token & 30u);
            for (int c = 0; c < 32; ++c) {
                const int packed_c = 4 * c + 2 * py + px;
                out[2 * c + (col & 1)] = (__fp16)(x0[(size_t)packed_c * n + i] * std[packed_c] + mean[packed_c]);
            }
        }
    }
}

int main(void) {
    const int gh = 5, gw = 7, wd = 32, h = 2 * gh;
    const size_t n = (size_t)gh * (size_t)gw;
    const size_t dst_n = (size_t)h * (size_t)wd * 32;
    float *x0 = (float *)malloc(128 * n * sizeof(*x0));
    float mean[128], std[128];
    __fp16 *got = (__fp16 *)malloc(dst_n * sizeof(*got));
    __fp16 *want = (__fp16 *)malloc(dst_n * sizeof(*want));
    assert(x0 && got && want);

    for (int c = 0; c < 128; ++c) {
        mean[c] = ((c % 13) - 6) * 0.03125f;
        std[c] = 0.625f + (float)(c % 9) * 0.0625f;
        for (size_t i = 0; i < n; ++i) {
            x0[(size_t)c * n + i] = (float)((c * 17 + (int)i * 11) % 101 - 50) * 0.0078125f;
        }
    }
    memset(got, 0, dst_n * sizeof(*got));
    reference_pack(x0, mean, std, want, gh, gw, wd);

    /* Exercise the same disjoint row partitions used by the four-thread native path. */
    for (int k = 0; k < 4; ++k) {
        moss_vlat_job job = { x0, mean, std, got, gh, gw, wd, gh * k / 4, gh * (k + 1) / 4 };
        moss_vlat_pack_part(&job);
    }
    assert(memcmp(got, want, dst_n * sizeof(*got)) == 0);

    /* The padded columns must remain zero, including tile lanes after unpatchify. */
    for (int row = 0; row < h; ++row) for (int col = 2 * gw; col < wd; ++col) {
        const size_t token = (size_t)row * (size_t)wd + (size_t)col;
        const __fp16 *p = got + (token >> 5) * 1024 + 32 * (token & 30u);
        for (int c = 0; c < 32; ++c) assert((float)p[2 * c + (col & 1)] == 0.0f);
    }

    free(x0); free(got); free(want);
    puts("moss_vlat_test OK");
    return 0;
}
