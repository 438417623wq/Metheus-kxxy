#pragma once
#include <stddef.h>
#include <stdint.h>

/* One-pass MOSS VAE input conversion: undo BN, unpatchify 2x2 latents and
 * write the DSP's pair-interleaved, 32-channel tile layout. */
typedef struct {
    const float *x0, *mean, *std;
    __fp16 *dst;
    int gh, gw, wd, y0, y1;
} moss_vlat_job;

static inline void moss_vlat_pack_part(const moss_vlat_job *a) {
    const int gh = a->gh, gw = a->gw, wd = a->wd;
    const size_t n = (size_t)gh * (size_t)gw;
    for (int y = a->y0; y < a->y1; y++) {
        for (int py = 0; py < 2; py++) {
            const size_t row_base = (size_t)(2 * y + py) * (size_t)wd;
            for (int x = 0; x < gw; x++) {
                const size_t i = (size_t)y * (size_t)gw + (size_t)x;
                const size_t t0 = row_base + (size_t)(2 * x);
                __fp16 *out = a->dst + (t0 >> 5) * 1024 + 32 * (t0 & 30);
                for (int c32 = 0; c32 < 32; c32++) {
                    const int c0 = c32 * 4 + py * 2;
                    out[2 * c32 + 0] = (__fp16)(a->x0[(size_t)c0 * n + i] * a->std[c0] + a->mean[c0]);
                    out[2 * c32 + 1] = (__fp16)(a->x0[(size_t)(c0 + 1) * n + i] * a->std[c0 + 1] + a->mean[c0 + 1]);
                }
            }
        }
    }
}
