#pragma once
#include <stddef.h>
#include <stdint.h>

static inline int moss_vdec_keep_io(int ph, int pw) {
    return ph > 0 && pw > 0 && ph <= 512 && pw <= 512;
}

static inline int moss_vdec_can_reuse_io(int keep, size_t have_x, size_t have_s, size_t have_y,
                                         size_t need_x, size_t need_s, size_t need_y) {
    return keep && have_x >= need_x && have_s >= need_s && have_y >= need_y;
}
