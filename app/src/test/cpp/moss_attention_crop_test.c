#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../../main/dsp/moss_schedule.h"

int main(void) {
    uint32_t kcb = 0;
    assert(moss_av_blocks(48, 41, 16, &kcb) == 42 && kcb == 14);
    assert(moss_av_blocks(36, 29, 16, &kcb) == 30 && kcb == 10);
    /* Never degrade 512x512 (nk=36, nk_act=34) into fragmented kcb=2 chunks. */
    assert(moss_av_blocks(36, 34, 16, &kcb) == 36 && kcb == 12);
    assert(moss_av_blocks(48, 48, 16, &kcb) == 48 && kcb == 16);
    for (uint32_t nk = 1; nk <= 256; ++nk) for (uint32_t act = 1; act <= nk; ++act) {
        const uint32_t av = moss_av_blocks(nk, act, 16, &kcb);
        assert(av >= act && av <= nk && kcb > 0 && av % kcb == 0);
        if (act < nk && av < nk) assert((kcb & 1u) == 0 && kcb >= 8);
        if (act == nk) assert(av == nk);
    }

    const uint32_t nk = 48, nk_av = 42;
    const size_t src_bytes = (size_t)4 * nk * 2048u;
    const size_t dst_bytes = (size_t)4 * nk_av * 2048u;
    uint8_t *src = (uint8_t *)malloc(src_bytes), *dst = (uint8_t *)malloc(dst_bytes);
    assert(src && dst);
    for (uint32_t seg = 0; seg < 4; ++seg)
        for (uint32_t row = 0; row < nk; ++row)
            memset(src + moss_vseg_src_offset(nk, seg) + (size_t)row * 2048u, (int)(seg * 48 + row), 2048u);
    memset(dst, 0, dst_bytes);
    for (uint32_t seg = 0; seg < 4; ++seg)
        memcpy(dst + moss_vseg_dst_offset(nk_av, seg), src + moss_vseg_src_offset(nk, seg), (size_t)nk_av * 2048u);
    for (uint32_t seg = 0; seg < 4; ++seg) for (uint32_t row = 0; row < nk_av; ++row)
        assert(dst[moss_vseg_dst_offset(nk_av, seg) + (size_t)row * 2048u] == (uint8_t)(seg * 48 + row));
    for (uint32_t seg = 0; seg < 4; ++seg) for (uint32_t col = 0; col < 64; ++col) {
        float full = 0.f, cropped = 0.f;
        for (uint32_t row = 0; row < nk; ++row) {
            const float p = row < 41 ? (float)((row * 13u + col * 7u) % 31u) / 31.f : 0.f;
            const float value = (float)((seg * 19u + row * 5u + col) % 127u) / 127.f;
            full += p * value;
            if (row < nk_av) cropped += p * value;
        }
        assert(full == cropped);
    }
    free(src); free(dst);
    puts("moss_attention_crop_test OK");
    return 0;
}
