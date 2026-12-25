// MOSS v81 admission and per-group verification. All scratch belongs to one
// exclusive drawing session. The released engine never sees a private handle.
#pragma once
#include <math.h>
#include <string.h>
#include "../dsp/moss_rpc.h"
#include "../dsp/moss_schedule.h"

enum {
    V81_STOCK = 0, V81_CHECK = 1, V81_BATCH = 2, V81_TUNED = 3, V81_PIPE = 4,
    V81_CREW = 5, V81_DMA = 6, V81_FAST = 7,
    V81_NO_GROUP = -701, V81_BAD_REPLY = -702, V81_NONFINITE = -703,
    V81_DIFFERENT = -704, V81_ALLOC = -705, V81_SHAPE = -706, V81_SLOW = -707,
};

typedef struct {
    int mode, error, checked, limit, stage, replay, vtcm_kb;
    int64_t ref_us, single_us, plain_us, tuned_us, pipe_us, crew_us, dma_us, fast_us;
    int extended, has_fast, rows, preferred;
    int audit_left, paired, paired_layers;
    int64_t paired_ref_us, paired_trial_us;
    remote_handle64 handle;
    uint16_t *input, *shadow;
    float *params;
    moss_call group;
} moss_batch;

// A cache hit applies only to this length. Keep the release trial policy
// available for the next length, even when the first one starts warm.
static inline int moss_cached_mode(const moss_batch *b, int mode, int audit) {
    if (audit || !b->handle || b->limit != MOSS_LAYERS) return 0;
    if (mode >= V81_BATCH && mode <= V81_PIPE) return mode;
    if ((mode == V81_CREW || mode == V81_DMA) && b->extended) return mode;
    if (mode == V81_FAST && b->has_fast) return mode;
    return 0;
}

static inline int moss_preferred_mode(const moss_batch *b, int audit) {
    if (audit || b->limit != MOSS_LAYERS) return 0;
    if (b->has_fast) return V81_FAST;
    return b->extended ? V81_CREW : 0;
}

static inline int moss_prefix(int mapped) {
    return mapped < 0 || mapped > MOSS_LAYERS ? 0 : mapped - mapped % MOSS_GROUP;
}
// Keep at most 'cap' full weight buffers live on the DSP, counting transient
// mappings inside a batch. Spread holes across disjoint groups. With cap=39
// this pins 38 layers and leaves at most one dynamic mapping in each call.
static inline uint64_t moss_map_mask(int cap, int fused) {
    if (cap <= 0 || cap > MOSS_LAYERS) return 0;
    if (!fused || cap < MOSS_GROUP) return (UINT64_C(1) << cap) - 1;
    const int groups = MOSS_LAYERS / MOSS_GROUP;
    int transient = (MOSS_LAYERS - cap + groups - 2) / (groups - 1);
    int holes = MOSS_LAYERS - cap + transient;
    uint64_t mask = (UINT64_C(1) << MOSS_LAYERS) - 1;
    for (int i = 0; i < holes; ++i) {
        int layer = MOSS_LAYERS - 1 - (i % groups) * MOSS_GROUP - i / groups;
        mask &= ~(UINT64_C(1) << layer);
    }
    return mask;
}
static inline int moss_batch_coverage(int cap, uint64_t mapped, int map_error) {
    // A driver that refused a static mapping only gets fully mapped groups.
    if (!map_error && cap >= MOSS_GROUP && cap <= MOSS_LAYERS && mapped == moss_map_mask(cap, 1))
        return MOSS_LAYERS;
    int i = 0;
    while (i < cap && i < MOSS_LAYERS && (mapped & (UINT64_C(1) << i))) ++i;
    return moss_prefix(i);
}
// A cancelled calibration must never contribute checks or timings to another
// picture. A hot step can only use whole groups verified in this session.
static inline int moss_step_limit(moss_batch *b, int covered) {
    const int prefix = moss_prefix(covered);
    b->paired = b->mode >= V81_BATCH && b->audit_left > 0 && prefix >= b->limit;
    b->paired_layers = 0;
    b->paired_ref_us = b->paired_trial_us = 0;
    if (b->mode == V81_CHECK) {
        b->checked = b->stage = b->vtcm_kb = 0;
        b->ref_us = b->single_us = b->plain_us = b->tuned_us = b->pipe_us = 0;
        b->crew_us = b->dma_us = b->fast_us = 0;
        b->limit = prefix;
    }
    return prefix < b->limit ? prefix : b->limit;
}
static inline int moss_step_valid(int layers, int calls, int batches, int limit, int64_t dsp_us) {
    return layers == MOSS_LAYERS && calls > 0 && batches >= 0 && batches <= limit / MOSS_GROUP &&
           calls + (MOSS_GROUP - 1) * batches == MOSS_LAYERS && dsp_us > 0;
}
static inline int moss_retry(int err, int mode, int stopped, int exception) {
    return err && err != -99 && mode != V81_STOCK && !stopped && !exception;
}
static inline int moss_finite(const uint16_t *x, size_t n) {
    // Check FP16 exponents directly. No rounding, and no reliance on fast-math.
    unsigned bad = 0;
    for (size_t i = 0; i < n; ++i) bad |= (x[i] & 0x7c00u) == 0x7c00u;
    return !bad;
}
static inline float moss_fp16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1fu;
    const uint32_t m = h & 0x3ffu;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            uint32_t mm = m, ee = 127 - 14;
            while (!(mm & 0x400u)) { mm <<= 1; --ee; }
            u = s | (ee << 23) | ((mm & 0x3ffu) << 13);
        }
    } else if (e == 31) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}
static inline int moss_close_fp16(const uint16_t *a, const uint16_t *b, size_t n) {
    double se = 0.0, sr = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (a[i] == b[i]) {
            const double vb = (double)moss_fp16_to_f32(b[i]);
            sr += vb * vb;
            continue;
        }
        const double va = (double)moss_fp16_to_f32(a[i]);
        const double vb = (double)moss_fp16_to_f32(b[i]);
        const double d = va - vb;
        se += d * d;
        sr += vb * vb;
    }
    // Factorized mlp.down LoRA-B changes FP16 summation order of 4 quarters;
    // require relative L2 error < 1.5% across 6 stacked layers.
    return se <= 0.000225 * (sr + 1e-6);
}
static inline int moss_reply(const uint32_t *t, int n) {
    return t[MOSS_MAGIC] == MOSS_ABI && t[MOSS_DONE] == (uint32_t)n &&
           t[MOSS_VTCM] >= 4096 && t[MOSS_VTCM] <= 32768 && t[0] > 0;
}
static inline int moss_choose(const moss_batch *b) {
    if (b->error || b->checked != b->limit || b->checked < MOSS_GROUP || b->limit != moss_prefix(b->limit) ||
        b->ref_us <= 0) return V81_STOCK;
    if (b->preferred) {
        if (b->preferred == V81_FAST) {
            if (b->has_fast && b->limit == MOSS_LAYERS && b->fast_us > 0 &&
                b->fast_us * 100 < b->ref_us * 99) return V81_FAST;
            if (b->extended && b->limit == MOSS_LAYERS && b->crew_us > 0 &&
                b->crew_us * 100 < b->ref_us * 99) return V81_CREW;
            return V81_STOCK;
        }
        if (b->preferred != V81_CREW || !b->extended || b->limit != MOSS_LAYERS || b->crew_us <= 0)
            return V81_STOCK;
        return b->crew_us * 100 < b->ref_us * 99 ? V81_CREW : V81_STOCK;
    }
    if (b->single_us <= 0 || b->plain_us <= 0 || b->tuned_us <= 0 || b->pipe_us <= 0) return V81_STOCK;
    // Avoid selecting a slower module or changing scheduling for timing noise.
    int mode = V81_BATCH;
    int64_t fastest = b->plain_us;
    if (b->tuned_us * 100 < fastest * 99) { mode = V81_TUNED; fastest = b->tuned_us; }
    if (b->pipe_us * 100 < fastest * 99) { mode = V81_PIPE; fastest = b->pipe_us; }
    if (b->extended) {
        if (b->crew_us <= 0 || b->dma_us <= 0) return V81_STOCK;
        if (b->crew_us * 100 < fastest * 99) { mode = V81_CREW; fastest = b->crew_us; }
        if (b->dma_us * 100 < fastest * 99) { mode = V81_DMA; fastest = b->dma_us; }
        if (b->has_fast && b->fast_us > 0 && b->fast_us * 100 < fastest * 99) {
            mode = V81_FAST; fastest = b->fast_us;
        }
    }
    return fastest * 100 < b->ref_us * 99 ? mode : V81_STOCK;
}

static inline int moss_tuning(int mode) { return mode >= V81_TUNED ? mode - V81_BATCH : 0; }
static inline int moss_reference(const moss_batch *b) { return b->mode == V81_CHECK || b->paired; }

// Each group's parameters belong to a different block. K2 reuses its source
// buffer on the next iteration, so copy each one before returning to the loop.
static inline int moss_collect(moss_batch *b, int layer, const uint16_t *w, int words,
                               const uint16_t *rope, const float *p, uint16_t *x, int valid, int flags) {
    if (layer < 0 || layer >= b->limit || !w || !rope || !p || !x || !b->params) return V81_SHAPE;
    int slot = layer % MOSS_GROUP;
    if (!moss_shape(MOSS_GROUP, words, valid, flags, 0, b->rows)) return V81_SHAPE;
    moss_call *c = &b->group;
    if (!slot) {
        *c = (moss_call){ .count=MOSS_GROUP, .words=words, .rope=rope, .params=b->params,
                         .x=x, .valid=valid, .flags=flags, .tune=moss_tuning(b->mode), .rows=b->rows };
        if (moss_reference(b)) {
            if (!b->input || !b->shadow) return V81_ALLOC;
            memcpy(b->input, x, moss_x_words(b->rows) * sizeof(*x));
        }
    } else if (c->rows != b->rows || c->words != words || c->rope != rope || c->x != x || c->valid != valid || c->flags != flags) {
        return V81_SHAPE;
    }
    c->weights[slot] = w;
    memcpy(b->params + slot * MOSS_P, p, MOSS_P * sizeof(float));
    return 0;
}

#ifdef MOSS_TRACE_MISMATCH
#include <stdio.h>
#ifndef MOSS_DIFF_LOG
#define MOSS_DIFF_LOG(...) fprintf(stderr, __VA_ARGS__)
#endif
// Only inspect the range that failed the real comparison. Distinguish padding
// inside the last active tile from the image and prompt rows.
typedef struct {
    size_t first_row, first_col, changed, valid_changed;
    double max_abs, relative_l2;
} moss_diff;

static moss_diff moss_measure_diff(const uint16_t *trial, const uint16_t *ref, size_t n, int valid) {
    moss_diff d = {0};
    double se = 0, sr = 0;
    for (size_t i = 0; i < n; ++i) {
        const double r = moss_fp16_to_f32(ref[i]);
        sr += r * r;
        if (trial[i] == ref[i]) continue;
        // Invert to_act_s: 32x32 tiles with each pair of rows interleaved.
        const size_t row = i / (32 * MOSS_WIDTH) * 32 + (i % 1024) / 64 * 2 + (i & 1);
        if (d.changed == 0) {
            d.first_row = row;
            d.first_col = (i / 1024 % (MOSS_WIDTH / 32)) * 32 + (i % 64) / 2;
        }
        ++d.changed;
        if (row < (size_t)valid) ++d.valid_changed;
        const double delta = fabs(moss_fp16_to_f32(trial[i]) - r);
        if (delta > d.max_abs) d.max_abs = delta;
        se += delta * delta;
    }
    d.relative_l2 = sqrt(se / (sr + 1e-6));
    return d;
}
#endif

// A failure here leaves the stock result in group.x untouched. The original
// sequence stays available for replay after a failure in a later hot step.
static int moss_compare(moss_batch *b, int variant, const volatile int *stop, int64_t (*now)(void)) {
    moss_call c = b->group;
    uint32_t t[MOSS_TIMES];
    b->stage = variant;
    c.x = b->shadow;
    if (!moss_rows(c.rows) || c.rows != b->rows) return V81_SHAPE;
    const size_t words = moss_x_words(c.rows);
    memcpy(c.x, b->input, words * sizeof(*c.x));
    c.count = variant == V81_CHECK ? 1 : MOSS_GROUP;
    c.tune = moss_tuning(variant);
    c.times = t;
    int64_t elapsed = 0;
    for (int j = 0; j < MOSS_GROUP; j += c.count) {
        if (*stop) return -99;
        c.weights[0] = b->group.weights[j];
        c.params = b->params + j * MOSS_P;
        memset(t, 0, sizeof(t));
        int64_t begin = now();
        int err = moss_invoke(b->handle, &c);
        elapsed += now() - begin;
        if (*stop) return -99;
        if (err) return err;
        if (!moss_reply(t, c.count)) return V81_BAD_REPLY;
        b->vtcm_kb = t[MOSS_VTCM];
    }
    // The hot path checks each group too. Charge that scan to the actual
    // candidate, excluding the one-time shadow copy and comparison.
    int64_t scan = now();
    if (!moss_finite(c.x, words)) return V81_NONFINITE;
    if (variant != V81_CHECK) elapsed += now() - scan;
    const size_t cmp_words = c.tune >= 3 ? (size_t)moss_active_rows(c.valid, c.rows) * MOSS_WIDTH : words;
    const int different = variant == V81_FAST ? !moss_close_fp16(c.x, b->group.x, cmp_words)
        : memcmp(c.x, b->group.x, cmp_words * sizeof(*c.x)) != 0;
    if (different) {
#ifdef MOSS_TRACE_MISMATCH
        const moss_diff d = moss_measure_diff(c.x, b->group.x, cmp_words, c.valid);
        MOSS_DIFF_LOG("MOSS_DIFF group=%d mode=%d rows=%d valid=%d first_row=%zu first_col=%zu "
                      "changed=%zu valid_changed=%zu max_abs=%.9g relative_l2=%.9g\n",
                      (b->paired ? b->paired_layers : b->checked) / MOSS_GROUP, variant, c.rows, c.valid,
                      d.first_row, d.first_col, d.changed, d.valid_changed, d.max_abs, d.relative_l2);
#endif
        return V81_DIFFERENT;
    }
    if (b->paired) b->paired_trial_us += elapsed;
    else if (variant == V81_CHECK) b->single_us += elapsed;
    else if (variant == V81_BATCH) b->plain_us += elapsed;
    else if (variant == V81_TUNED) b->tuned_us += elapsed;
    else if (variant == V81_PIPE) b->pipe_us += elapsed;
    else if (variant == V81_CREW) b->crew_us += elapsed;
    else if (variant == V81_DMA) b->dma_us += elapsed;
    else if (variant == V81_FAST) b->fast_us += elapsed;
    else return V81_SHAPE;
    return 0;
}

static int moss_check_group(moss_batch *b, const volatile int *stop, int64_t (*now)(void)) {
    if (*stop) return -99;
    if (b->paired) {
        if (b->paired_layers + MOSS_GROUP > b->limit) return V81_SHAPE;
        int err = moss_compare(b, b->mode, stop, now);
        if (!err) { b->paired_layers += MOSS_GROUP; b->stage = 0; }
        return err;
    }
    if (b->checked + MOSS_GROUP > b->limit) return V81_SHAPE;
    // Release verifies the preferred candidate on the first step once per session.
    // If V81_FAST ever fails numerical parity, demote cleanly to bitwise-exact V81_CREW.
    if (b->preferred) {
        if (b->preferred == V81_FAST) {
            if (!b->has_fast || b->limit != MOSS_LAYERS) return V81_SHAPE;
            int err = moss_compare(b, V81_FAST, stop, now);
            if (err == V81_DIFFERENT || err == V81_NONFINITE) {
                b->has_fast = 0;
                b->fast_us = 0;
                b->preferred = V81_CREW;
                err = moss_compare(b, V81_CREW, stop, now);
            }
            if (!err) { b->checked += MOSS_GROUP; b->stage = 0; }
            return err;
        }
        if (b->preferred != V81_CREW || !b->extended || b->limit != MOSS_LAYERS) return V81_SHAPE;
        int err = moss_compare(b, b->preferred, stop, now);
        if (!err) { b->checked += MOSS_GROUP; b->stage = 0; }
        return err;
    }
    // Rotate the batch trials to reduce cache and clock bias.
    int err = moss_compare(b, V81_CHECK, stop, now);
    const int trials = b->extended ? (b->has_fast ? 6 : 5) : 3;
    for (int i = 0; i < trials && !err; ++i) {
        int cand = V81_BATCH + (i + b->checked / MOSS_GROUP) % trials;
        int cerr = moss_compare(b, cand, stop, now);
        if (cand == V81_FAST && (cerr == V81_DIFFERENT || cerr == V81_NONFINITE)) {
            b->has_fast = 0;
            b->fast_us = 0;
            continue;
        }
        err = cerr;
    }
    if (!err) { b->checked += MOSS_GROUP; b->stage = 0; }
    return err;
}
