// Wire format matches engine/tools/kipc_gen.py. Check the same bounds on both sides.
#pragma once
#include "kremote.h"

#define MOSS_URI "file:///libmoss_skel_v81.so?moss_skel_handle_invoke&_modver=1.0&_idlver=1.0.0"
enum {
    MOSS_GROUP = 6, MOSS_LAYERS = 42, MOSS_MIN_ROWS = 256, MOSS_ROWS = 1152, MOSS_LONG_ROWS = 1280, MOSS_REUSE_ROWS = 1280,
    MOSS_MAX_ROWS = 4608, MOSS_WIDTH = 3072,
    MOSS_P = 8 * MOSS_WIDTH + 256, MOSS_Q4_WORDS = 63700992 / 2, MOSS_I8_WORDS = 120324096 / 2,
    MOSS_W5A8_WORDS = 74317824 / 2, MOSS_W4A8_WORDS = MOSS_W5A8_WORDS, MOSS_W4A8_BIT = 0x2000,
    MOSS_FLAGS = 1 | 4 | (2 << 8), MOSS_I8_FLAGS = 1 | 4 | (3 << 8),
    MOSS_W4A8_FLAGS = 1 | 4 | (3 << 8) | MOSS_W4A8_BIT, MOSS_ADAPTER = 0x1000 | (1000 << 16),
    MOSS_OPS = 13, MOSS_DONE = 13, MOSS_VTCM = 14, MOSS_MAGIC = 15, MOSS_TIMES = 16,
    MOSS_ABI = 0x4d81000b,
};
_Static_assert(MOSS_LAYERS % MOSS_GROUP == 0, "full batches");

typedef struct {
    const uint16_t *weights[MOSS_GROUP], *rope;
    const float *params;
    uint16_t *x;
    int count, words, valid, flags, tune, rows;
    uint32_t *times;
} moss_call;

static inline int moss_rows(int rows) { return rows >= MOSS_MIN_ROWS && rows <= MOSS_MAX_ROWS && (rows % 64) == 0; }
static inline int moss_reuse_rows(int rows) { return moss_rows(rows) && rows <= MOSS_REUSE_ROWS ? MOSS_REUSE_ROWS : rows; }
static inline int moss_x_words(int rows) { return rows * MOSS_WIDTH; }
static inline int moss_rope_words(int rows) { return rows * 128; }
/* QTE method 4 encodes its packed W5A8 format as INT8 plus the private format bit. */
static inline int moss_qte_linear_flags(int fmt) {
    if (fmt < 1 || fmt > 4) return 0;
    return ((fmt == 4 ? 3 : fmt) << 8) | (fmt == 4 ? MOSS_W4A8_BIT : 0);
}
static inline int moss_shape(int count, int words, int valid, int flags, int tune, int rows) {
    if (!moss_rows(rows) || (count != 1 && count != MOSS_GROUP) || valid < 64 || valid > rows ||
        (tune != 0 && (tune < 1 || tune > 5 || count != MOSS_GROUP))) return 0;
    if (flags == MOSS_FLAGS) return words == MOSS_Q4_WORDS;
    if (flags == MOSS_I8_FLAGS) return words == MOSS_I8_WORDS;
    if (flags == MOSS_W4A8_FLAGS) return words == MOSS_W4A8_WORDS;
    // 4 attention + 3 FFN adapters, ranks rounded to 64, maximum rank 128.
    const int max_extra = 7 * 128 + (4 * 6144 + 3 * 11264) * 128;
    return flags == (MOSS_FLAGS | MOSS_ADAPTER) && !(words & 63) &&
           words >= MOSS_Q4_WORDS + 7 * 64 && words <= MOSS_Q4_WORDS + max_extra;
}

static inline uint32_t moss_scalars(int n) { return KIPC_SC(n == 1 ? 2 : 3, n + 3, 2); }

#ifndef __hexagon__
static inline int moss_invoke(remote_handle64 handle, const moss_call *c) {
    const int n = c->count;
    if (!moss_shape(n, c->words, c->valid, c->flags, c->tune, c->rows)) return KIPC_EBAD;
    uint32_t hdr[MOSS_GROUP + 7];
    remote_arg args[MOSS_GROUP + 5];
    args[0].buf = (kremote_buf){hdr, (size_t)(n + 7) * 4};
    for (int i = 0; i < n; ++i) {
        hdr[i] = c->words;
        args[1 + i].buf = (kremote_buf){(void *)c->weights[i], (size_t)c->words * 2};
    }
    hdr[n] = moss_rope_words(c->rows); hdr[n+1] = n * MOSS_P;
    hdr[n+2] = c->valid; hdr[n+3] = c->flags; hdr[n+4] = c->tune;
    hdr[n+5] = moss_x_words(c->rows); hdr[n+6] = MOSS_TIMES;
    args[n+1].buf = (kremote_buf){(void *)c->rope, hdr[n] * 2};
    args[n+2].buf = (kremote_buf){(void *)c->params, (size_t)n * MOSS_P * 4};
    args[n+3].buf = (kremote_buf){c->x, hdr[n+5] * 2};
    args[n+4].buf = (kremote_buf){c->times, MOSS_TIMES * 4};
    return remote_handle64_invoke(handle, moss_scalars(n), args);
}
#endif

static inline int moss_buffer(kremote_buf b, size_t bytes, size_t alignment) {
    return b.pv && !((uintptr_t)b.pv & (alignment - 1)) && b.nLen >= bytes;
}

static inline int moss_decode(uint32_t sc, const remote_arg *a, moss_call *out) {
    const int n = sc == moss_scalars(1) ? 1 : MOSS_GROUP;
    if (!a || sc != moss_scalars(n) || !moss_buffer(a[0].buf, (size_t)(n + 7) * 4, 4)) return KIPC_EBAD;
    const uint32_t *p = a[0].buf.pv;
    // The two sequence lengths in the IDL independently encode the same row count.
    // Validate the whitelist before doing any size arithmetic on the wire values.
    const int rows = (int)(p[n] / 128u);
    if (!moss_shape(n, (int)p[0], (int)p[n+2], (int)p[n+3], (int)p[n+4], rows) ||
        p[n] != (uint32_t)moss_rope_words(rows) || p[n+1] != (uint32_t)n * MOSS_P ||
        p[n+5] != (uint32_t)moss_x_words(rows) || p[n+6] != MOSS_TIMES ||
        !moss_buffer(a[n+1].buf, p[n] * 2, 128) || !moss_buffer(a[n+2].buf, (size_t)n * MOSS_P * 4, 4) ||
        !moss_buffer(a[n+3].buf, p[n+5] * 2, 128) || !moss_buffer(a[n+4].buf, MOSS_TIMES * 4, 4)) return KIPC_EBAD;
    out->rows = rows; out->count = n; out->words = (int)p[0]; out->valid = (int)p[n+2];
    out->flags = (int)p[n+3]; out->tune = (int)p[n+4];
    for (int i = 0; i < n; ++i) {
        if (p[i] != p[0] || !moss_buffer(a[1+i].buf, (size_t)p[0] * 2, 128)) return KIPC_EBAD;
        out->weights[i] = a[1+i].buf.pv;
    }
    out->rope = a[n+1].buf.pv; out->params = a[n+2].buf.pv;
    out->x = a[n+3].buf.pv; out->times = a[n+4].buf.pv;
    return 0;
}

/* Method 4: private QTE Q4 linear entry on libmoss_skel_v81.so.
 * Wire: 3 inputs (hdr[8], w, x), 2 outputs (scr, y). */
typedef struct {
    const uint16_t *w, *x;
    uint16_t *scr, *y;
    int wlen, xlen, scrlen, ylen, m, k, n, flags;
} moss_lin_call;

static inline uint32_t moss_lin_scalars(void) { return KIPC_SC(4, 3, 2); }

#ifndef __hexagon__
static inline int moss_lin_invoke(remote_handle64 handle, const uint16_t *w, int wlen,
                                  const uint16_t *x, int xlen, uint16_t *scr, int scrlen,
                                  uint16_t *y, int ylen, int m, int k, int n, int flags) {
    if (!w || !x || !scr || !y || wlen <= 0 || xlen <= 0 || scrlen <= 0 || ylen <= 0 ||
        m <= 0 || (m & 31) || k <= 0 || (k & 31) || n <= 0 || (n & 63)) return KIPC_EBAD;
    uint32_t hdr[8] = { (uint32_t)wlen, (uint32_t)xlen, (uint32_t)scrlen, (uint32_t)ylen,
                        (uint32_t)m, (uint32_t)k, (uint32_t)n, (uint32_t)flags };
    remote_arg args[5];
    args[0].buf = (kremote_buf){ hdr, sizeof(hdr) };
    args[1].buf = (kremote_buf){ (void *)w, (size_t)wlen * 2 };
    args[2].buf = (kremote_buf){ (void *)x, (size_t)xlen * 2 };
    args[3].buf = (kremote_buf){ scr, (size_t)scrlen * 2 };
    args[4].buf = (kremote_buf){ y, (size_t)ylen * 2 };
    return remote_handle64_invoke(handle, moss_lin_scalars(), args);
}
#endif

static inline int moss_lin_decode(uint32_t sc, const remote_arg *a, moss_lin_call *out) {
    if (!a || sc != moss_lin_scalars() || !moss_buffer(a[0].buf, 8 * 4, 4)) return KIPC_EBAD;
    const uint32_t *p = a[0].buf.pv;
    const int wlen = (int)p[0], xlen = (int)p[1], scrlen = (int)p[2], ylen = (int)p[3];
    const int m = (int)p[4], k = (int)p[5], n = (int)p[6], flags = (int)p[7];
    if (wlen <= 0 || xlen <= 0 || scrlen <= 0 || ylen <= 0 ||
        m <= 0 || (m & 31) || k <= 0 || (k & 31) || n <= 0 || (n & 63) ||
        !moss_buffer(a[1].buf, (size_t)wlen * 2, 128) ||
        !moss_buffer(a[2].buf, (size_t)xlen * 2, 128) ||
        !moss_buffer(a[3].buf, (size_t)scrlen * 2, 128) ||
        !moss_buffer(a[4].buf, (size_t)ylen * 2, 128)) return KIPC_EBAD;
    out->w = a[1].buf.pv; out->x = a[2].buf.pv;
    out->scr = a[3].buf.pv; out->y = a[4].buf.pv;
    out->wlen = wlen; out->xlen = xlen; out->scrlen = scrlen; out->ylen = ylen;
    out->m = m; out->k = k; out->n = n; out->flags = flags;
    return 0;
}

/* Method 5: private v81 VAE decoder entry on libmoss_skel_v81.so.
 * Wire: 4 inputs (hdr[11], w, prm, x), 3 outputs (scr, y, times). */
typedef struct {
    const uint16_t *w, *x;
    const float *prm;
    uint16_t *scr, *y;
    uint32_t *times;
    int wlen, prmlen, xlen, scrlen, ylen, timeslen, h, wd, vw, start, stop;
} moss_vdec_call;

static inline uint32_t moss_vdec_scalars(void) { return KIPC_SC(5, 4, 3); }

#ifndef __hexagon__
static inline int moss_vdec_invoke(remote_handle64 handle, const uint16_t *w, int wlen,
                                   const float *prm, int prmlen, const uint16_t *x, int xlen,
                                   uint16_t *scr, int scrlen, uint16_t *y, int ylen,
                                   int h, int wd, int vw, int start, int stop,
                                   uint32_t *times, int timeslen) {
    if (!w || !prm || !x || !scr || !y || !times ||
        wlen <= 0 || prmlen <= 0 || xlen <= 0 || scrlen <= 0 || ylen <= 0 || timeslen < 32 ||
        h <= 0 || wd <= 0 || (wd & 31) || vw <= 0 || vw > wd) return KIPC_EBAD;
    uint32_t hdr[11] = {
        (uint32_t)wlen, (uint32_t)prmlen, (uint32_t)xlen, (uint32_t)scrlen,
        (uint32_t)ylen, (uint32_t)timeslen, (uint32_t)h, (uint32_t)wd,
        (uint32_t)vw, (uint32_t)start, (uint32_t)stop
    };
    remote_arg args[7];
    args[0].buf = (kremote_buf){ hdr, sizeof(hdr) };
    args[1].buf = (kremote_buf){ (void *)w, (size_t)wlen * 2 };
    args[2].buf = (kremote_buf){ (void *)prm, (size_t)prmlen * 4 };
    args[3].buf = (kremote_buf){ (void *)x, (size_t)xlen * 2 };
    args[4].buf = (kremote_buf){ scr, (size_t)scrlen * 2 };
    args[5].buf = (kremote_buf){ y, (size_t)ylen * 2 };
    args[6].buf = (kremote_buf){ times, (size_t)timeslen * 4 };
    return remote_handle64_invoke(handle, moss_vdec_scalars(), args);
}
#endif

static inline int moss_vdec_decode(uint32_t sc, const remote_arg *a, moss_vdec_call *out) {
    if (!a || sc != moss_vdec_scalars() || !moss_buffer(a[0].buf, 11 * 4, 4)) return KIPC_EBAD;
    const uint32_t *p = a[0].buf.pv;
    const int wlen = (int)p[0], prmlen = (int)p[1], xlen = (int)p[2], scrlen = (int)p[3];
    const int ylen = (int)p[4], timeslen = (int)p[5], h = (int)p[6], wd = (int)p[7];
    const int vw = (int)p[8], start = (int)p[9], stop = (int)p[10];
    if (wlen <= 0 || prmlen <= 0 || xlen <= 0 || scrlen <= 0 || ylen <= 0 || timeslen < 32 ||
        h <= 0 || wd <= 0 || (wd & 31) || vw <= 0 || vw > wd ||
        !moss_buffer(a[1].buf, (size_t)wlen * 2, 128) ||
        !moss_buffer(a[2].buf, (size_t)prmlen * 4, 4) ||
        !moss_buffer(a[3].buf, (size_t)xlen * 2, 128) ||
        !moss_buffer(a[4].buf, (size_t)scrlen * 2, 128) ||
        !moss_buffer(a[5].buf, (size_t)ylen * 2, 128) ||
        !moss_buffer(a[6].buf, (size_t)timeslen * 4, 4)) return KIPC_EBAD;
    out->w = a[1].buf.pv; out->prm = a[2].buf.pv; out->x = a[3].buf.pv;
    out->scr = a[4].buf.pv; out->y = a[5].buf.pv; out->times = a[6].buf.pv;
    out->wlen = wlen; out->prmlen = prmlen; out->xlen = xlen; out->scrlen = scrlen;
    out->ylen = ylen; out->timeslen = timeslen; out->h = h; out->wd = wd;
    out->vw = vw; out->start = start; out->stop = stop;
    return 0;
}

/* Method 6: release resident power votes, or select the next-call corner.
 * Wire: one 8-byte input [command, corner], no output. */
enum { MOSS_POWER_IDLE = 0, MOSS_POWER_SET_CORNER = 1,
       MOSS_CORNER_BURST = 0, MOSS_CORNER_SUSTAINED = 1 };
typedef struct { uint32_t command, corner; } moss_power_call;
static inline uint32_t moss_power_scalars(void) { return KIPC_SC(6, 1, 0); }

#ifndef __hexagon__
static inline int moss_power_invoke(remote_handle64 handle, uint32_t command, uint32_t corner) {
    if (command > MOSS_POWER_SET_CORNER || corner > MOSS_CORNER_SUSTAINED ||
        (command == MOSS_POWER_IDLE && corner != 0)) return KIPC_EBAD;
    uint32_t hdr[2] = { command, corner };
    remote_arg args[1];
    args[0].buf = (kremote_buf){ hdr, sizeof(hdr) };
    return remote_handle64_invoke(handle, moss_power_scalars(), args);
}
#endif

static inline int moss_power_decode(uint32_t sc, const remote_arg *a, moss_power_call *out) {
    if (!a || sc != moss_power_scalars() || !out || !moss_buffer(a[0].buf, 2 * sizeof(uint32_t), 4)) return KIPC_EBAD;
    const uint32_t *p = (const uint32_t *)a[0].buf.pv;
    if (p[0] > MOSS_POWER_SET_CORNER || p[1] > MOSS_CORNER_SUSTAINED ||
        (p[0] == MOSS_POWER_IDLE && p[1] != 0)) return KIPC_EBAD;
    out->command = p[0]; out->corner = p[1];
    return 0;
}
