// Execute the exact DSP loop with deferred copies and a layout-checking HMX.
#include <assert.h>
#include <string.h>
#include <stdio.h>
#include "../../main/dsp/moss_schedule.h"
#ifdef NDEBUG
#error Assertions required
#endif
enum { BLK = 2048, MAXW = 3072 * 128, T = 40, LT = 4 * BLK };
static uint8_t slots[2][MAXW], src_a[3][2 * MAXW], act[T * MAXW / 2], dest[3 * T * LT];
static uint8_t *v_w[] = {slots[0], slots[1]}, *v_lt = dest, *v_act = act;
static struct { const uint8_t *la; } ws[3];
typedef struct { int tok; uint8_t *dst; const uint8_t *src; unsigned len; } copy_job_t;
static copy_job_t moss_a[2];
static int moss_pairs, products, deq, lb, cj;
static uint32_t wt_bytes, half, mt, tiles, tile_bytes, lt_bytes = LT;
static const int act_ctrl = 0, wgt_ctrl = 0, g_bias = 0, chunk = 0, nchunks = 0;

static void copy_start(copy_job_t *j, uint8_t *dst, const uint8_t *src, unsigned n) {
    assert(!j->tok && n == wt_bytes && n <= MAXW);
    *j = (copy_job_t){1, dst, src, n};
}
static void st_wait(int *tok) {
    copy_job_t *j = (copy_job_t *)tok;
    assert(j->tok == 1);
    memcpy(j->dst, j->src, j->len);
    j->tok = 0;
}
static void wcopy_group(int *job, uint8_t *dst, const void *w, unsigned g, unsigned k) {
    assert(job == &cj && dst == v_w[0] && !moss_a[0].tok && w == &ws[0] && g == 0 && k * 128 == wt_bytes);
    assert(products == (moss_pairs - 1) * tiles * 2);
    memset(dst, 0xff, wt_bytes);
    deq++;
}
#define LB_START(b, w, g) do { assert((b) == 0 && (w) == 0 && (g) == 0); ++lb; } while (0)
static void hmx_mpy_chunks(uint8_t *ap, int ac, uint8_t *w, int wc, uint8_t *o,
                           int unused, int bias, int size, int chunks) {
    (void)ac; (void)wc; (void)unused; (void)bias; (void)size; (void)chunks;
    int group = products / (2 * tiles), tile = (products / 2) % tiles, side = products % 2;
    assert(ap == v_act + tile * tile_bytes);
    assert(w == v_w[group % 2] + side * half && !moss_a[group % 2].tok);
    assert(*w == group + 1 && w[half-1] == group + 1);
    assert(o == v_lt + ((group / 2) * mt + tile) * LT + (2 * (group % 2) + side) * BLK);
    assert(!o[0]); o[0] = 1;
    ++products;
}
static void simulate(uint32_t K, int nw, int fit, int rows) {
    mt = fit; tiles = rows; deq = lb = products = 0;
    wt_bytes = K * 128; tile_bytes = half = wt_bytes / 2;
    moss_pairs = moss_lora_pair_count(fit == 20 || fit == 40 ? 1280 : 1152, K, nw, nw, 128, 1);
    assert(moss_pairs == nw * 2);
    memset(dest, 0, sizeof(dest));
    for (int i = 0; i < nw; ++i) {
        ws[i].la = src_a[i];
        for (int j = 0; j < 2; ++j) memset(src_a[i] + j * wt_bytes, 2*i+j+1, wt_bytes);
    }
    copy_start(&moss_a[0], v_w[0], ws[0].la, wt_bytes);
    #include "../../main/dsp/moss_lora.inc"
    assert(!moss_a[0].tok && !moss_a[1].tok && products == nw * 4 * rows && deq == 1 && lb == 1);
}
int main(void) {
    static const uint32_t down_tiles[] = { 58, 60, 64, 76, 132 };
    for (size_t i = 0; i < sizeof(down_tiles) / sizeof(down_tiles[0]); ++i)
        for (uint32_t max_fit = 18; max_fit <= 30; max_fit += 12) {
            const uint32_t all = down_tiles[i];
            const uint32_t passes = (all + max_fit - 1) / max_fit;
            uint32_t sum = 0, lo = UINT32_MAX, hi = 0;
            for (uint32_t p = 0; p < passes; ++p) {
                const uint32_t n = moss_even_tiles_for_pass(all, max_fit, p);
                assert(n >= 2 && n <= max_fit && !(n & 1));
                sum += n; if (n < lo) lo = n; if (n > hi) hi = n;
            }
            assert(sum == all && hi - lo <= 2);
            assert(moss_even_tiles_for_pass(all, max_fit, passes) == 0);
        }
    assert(moss_even_tiles_for_pass(58, 30, 0) == 30);
    assert(moss_even_tiles_for_pass(58, 30, 1) == 28);
    assert(moss_even_tiles_for_pass(60, 30, 0) == 30);
    assert(moss_even_tiles_for_pass(60, 30, 1) == 30);
    for (uint32_t pair = 0; pair < 96; ++pair) {
        const uint32_t a = moss_i8_ring_slot(pair, 0), b = moss_i8_ring_slot(pair, 1);
        assert(a < 3 && b < 3 && a != b);
        assert(moss_i8_ring_slot(pair + 3, 0) == a);
        assert(moss_i8_ring_slot(pair + 3, 1) == b);
        assert(moss_i8_ring_slot(pair + 1, 1) == a);
    }
    /* Three output slots fit the 72-tile paired-output batch at K=3072. */
    {
        const uint32_t K = 3072, a8 = 32 * K, w8 = K * 64, vtcm = 8u * 1024u * 1024u;
        const uint32_t fit3 = (vtcm - 2 * (w8 + 1024) - 16384) / (a8 + 3 * 4096);
        const uint32_t fit4 = (vtcm - 2 * (w8 + 1024) - 65536) / (a8 + 4 * 4096);
        assert((fit3 & ~1u) == 72 && (fit4 & ~1u) == 68);
    }
    for (uint32_t fit = 1; fit <= 128; ++fit) {
        uint32_t balanced = moss_row_tiles(1152, 3072, fit);
        assert(balanced <= fit && balanced > 0 && (35 / fit) == (35 / balanced));
        assert(moss_row_tiles(1152, 2048, fit) == fit && moss_row_tiles(1024, 3072, fit) == fit);
        uint32_t longer = moss_row_tiles(1280, 3072, fit);
        assert(longer <= fit && longer > 0 && (39 / fit) == (39 / longer));
        assert(moss_row_tiles(1280, 2048, fit) == fit && moss_row_tiles(4672, 3072, fit) == fit);
    }
    assert(!moss_lora_pair_count(1152, 3072, 3, 2, 128, 1));
    assert(!moss_lora_pair_count(1152, 3072, 1, 1, 64, 1));
    assert(!moss_lora_pair_count(1152, 2048, 1, 1, 128, 0));
    assert(moss_deq_tune(1, 2048) && !moss_deq_tune(2, 2048) && moss_deq_tune(2, 3072));
    assert(moss_deq_tune(3, 2048) && moss_deq_tune(3, 3072) && moss_deq_tune(4, 2048) && moss_deq_tune(6, 4096));
    assert(moss_active_rows(1024, 1152) == 1024 && moss_active_rows(1050, 1152) == 1056);
    assert(moss_active_rows(1080, 1152) == 1088 && moss_active_rows(1152, 1152) == 1152);
    assert(moss_active_rows(1160, 1280) == 1184 && moss_active_rows(1280, 1280) == 1280);
    assert(moss_active_rows_i8(1024, 1152) == 1024 && moss_active_rows_i8(1050, 1152) == 1088);
    assert(moss_active_rows_i8(1089, 1152) == 1152 && moss_active_rows_i8(1160, 1280) == 1216);
    assert(moss_row_tiles(1088, 3072, 31) == 17 && moss_row_tiles(1088, 3072, 35) == 35);
    for (int n = 1; n <= 3; ++n) {
        simulate(3072, n, 18, 18);
        simulate(3072, n, 20, 20);
        simulate(3072, n, 16, 4);
        simulate(3072, n, 36, 36);
    }
    simulate(2048, 1, 36, 36);
    simulate(2048, 1, 40, 40);
    puts("moss_schedule_test OK");
}
