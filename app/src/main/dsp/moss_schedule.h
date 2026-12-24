// Pure shape selection. Independent of the DSP runtime for exhaustive tests.
#pragma once
#include <stddef.h>
#include <stdint.h>

static inline int moss_active_rows(int valid, int rows) {
    if (rows <= 0) return 0;
    int m = (valid + 31) & ~31;
    if (m < 64) m = 64;
    if (m > rows) m = rows;
    return m;
}

static inline int moss_active_rows_i8(int valid, int rows) {
    if (rows <= 0) return 0;
    int m = (valid + 63) & ~63;
    if (m < 64) m = 64;
    if (m > rows) m = rows;
    return m;
}

static inline uint32_t moss_row_tiles(uint32_t rows, uint32_t k, uint32_t fit) {
    // Balance 2-pass splits when two passes are required; when fit >= tiles
    // (e.g. baked no-LoRA single-pass), keep single-pass execution.
    const uint32_t tiles = rows / 32;
    const uint32_t half = (tiles + 1) / 2;
    if (rows >= 1056 && rows <= 4608 && (rows % 32) == 0 && k == 3072 &&
        fit >= half && fit < tiles) return half;
    return fit;
}

static inline uint32_t moss_even_tiles_for_pass(uint32_t all, uint32_t max_fit, uint32_t pass) {
    if (all == 0 || max_fit < 2) return 0;
    const uint32_t passes = (all + max_fit - 1) / max_fit;
    if (pass >= passes) return 0;
    const uint32_t base = (all / passes) & ~1u;
    const uint32_t extra_pairs = (all - base * passes) / 2;
    return base + (pass < extra_pairs ? 2u : 0u);
}

/* Three-slot output ring for SwiGLU/head-pair HMX overlap. The two halves of
 * one pair must be distinct; consecutive pairs share one slot, which the DSP
 * scheduler guards with the corresponding post-worker token. */
static inline uint32_t moss_i8_ring_slot(uint32_t pair, uint32_t side) {
    return (2u * pair + (side & 1u)) % 3u;
}

static inline uint32_t moss_av_blocks(uint32_t nk, uint32_t nk_act, uint32_t max_kcb, uint32_t *kcb_out) {
    if (!nk || !nk_act || nk_act > nk || !max_kcb) {
        if (kcb_out) *kcb_out = 0;
        return 0;
    }
    uint32_t limit = nk < max_kcb ? nk : max_kcb;
    uint32_t best_kcb = 0, best_nk = nk;
    if (nk_act == nk) {
        if (limit & 1u) limit--;
        for (uint32_t c = 2; c <= limit; c += 2) if (nk % c == 0) best_kcb = c;
        if (!best_kcb) {
            best_kcb = limit ? limit : 1;
            while (best_kcb > 1 && nk % best_kcb) best_kcb--;
        }
    } else {
        limit &= ~1u;
        /* Keep AV chunk size >= 8 blocks (matching MossGen.rows) so cropping never
         * degrades 1152/2560-row attention into fragmented kcb=2/4/6 HMX calls. */
        for (uint32_t c = 8; c <= limit; c += 2) {
            const uint32_t blocks = ((nk_act + c - 1) / c) * c;
            if (blocks < nk && (blocks < best_nk || (blocks == best_nk && c > best_kcb))) {
                best_nk = blocks;
                best_kcb = c;
            }
        }
        if (!best_kcb) {
            best_nk = nk;
            for (uint32_t c = 2; c <= limit; c += 2) if (nk % c == 0) best_kcb = c;
            if (!best_kcb) {
                best_kcb = limit ? limit : 1;
                while (best_kcb > 1 && nk % best_kcb) best_kcb--;
            }
        }
    }
    if (kcb_out) *kcb_out = best_kcb;
    return best_nk;
}

static inline size_t moss_vseg_src_offset(uint32_t nk, uint32_t segment) {
    return (size_t)segment * nk * 2048u;
}

static inline size_t moss_vseg_dst_offset(uint32_t nk_act, uint32_t segment) {
    return (size_t)segment * nk_act * 2048u;
}

static inline int moss_deq_tune(int variant, uint32_t k) {
    // Variant 1 enables 6-way dequant on K=2048/3072; variant 2 focuses on K=3072;
    // variants 3+ run with the persistent worker crew where 6-way dequant + prefetch
    // also pays off on K=2048 (ffn_down). Variant 6 is the private QTE Q4 path.
    return variant && (k == 3072 || (k == 2048 && (variant == 1 || variant >= 3)) ||
                       (variant == 6 && k == 4096));
}

static inline int moss_lora_pair_count(uint32_t rows, uint32_t k, int nw, int adapters,
                                       uint32_t rank, int unit_strength) {
    return rows >= 256 && rows <= 4608 && (rows % 32) == 0 && (k == 2048 || k == 3072) &&
           nw >= 1 && nw <= 3 && adapters == nw && rank == 128 && unit_strength ? 2 * nw : 0;
}
