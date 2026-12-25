// Exercise the actual wire encoder, DSP bounds checks and comparison policy
// on a desktop without a phone. Mock weights stand for distinct mapped files.
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
static char mismatch_log[512];
#define MOSS_TRACE_MISMATCH
#define MOSS_DIFF_LOG(...) snprintf(mismatch_log, sizeof(mismatch_log), __VA_ARGS__)
#include "../../main/cpp/moss_batch.h"
#ifdef NDEBUG
#error Test with -UNDEBUG so assertions always run
#endif

enum { TEST_MAX_X = MOSS_REUSE_ROWS * MOSS_WIDTH };
static _Alignas(128) uint16_t weight[MOSS_GROUP][64], rope[MOSS_REUSE_ROWS * 128];
static _Alignas(128) uint16_t ref[TEST_MAX_X], snapshot[TEST_MAX_X], shadow[TEST_MAX_X];
static int test_rows = MOSS_ROWS;
#define MOSS_X (moss_x_words(test_rows))
static _Alignas(128) float params[MOSS_GROUP * MOSS_P];
static int count, fault;
static int64_t tick;
static volatile int cancel;
static int64_t now(void) { return tick; }
static int mock_op(uint16_t *x, int i) { return (x[0] * 7u + i) % 8192; }

int remote_handle64_invoke(remote_handle64 handle, uint32_t sc, remote_arg *a) {
    assert(handle == 987);
    moss_call c;
    assert(!moss_decode(sc, a, &c));
    assert(c.valid == test_rows-61 && c.rows == test_rows && c.rope == rope && c.x == shadow);
    ++count;
    tick += c.count == 1 ? 32 : c.tune == 5 ? 109 : c.tune == 4 ? 117 : c.tune == 3 ? 124 : c.tune == 2 ? 140 : c.tune ? 153 : 179;
    int n = c.count;
    // Invalid packet shapes must be rejected before entering the kernel.
    assert(moss_decode(sc ^ 256, a, &c) == KIPC_EBAD);
    assert(moss_decode(sc, NULL, &c) == KIPC_EBAD);
    for (int i = 0; i < n+5; ++i) {
        remote_arg saved = a[i];
        a[i].buf.nLen--;
        assert(moss_decode(sc, a, &c) == KIPC_EBAD);
        a[i] = saved; a[i].buf.pv = NULL;
        assert(moss_decode(sc, a, &c) == KIPC_EBAD);
        a[i] = saved;
    }
    uint32_t *p = a[0].buf.pv;
    assert(p[n] == (unsigned)moss_rope_words(test_rows) && p[n+5] == (unsigned)MOSS_X);
    uint32_t rope_size = p[n];
    p[n] = moss_rope_words(test_rows == MOSS_ROWS ? MOSS_LONG_ROWS : MOSS_ROWS);
    assert(moss_decode(sc, a, &c) == KIPC_EBAD);
    p[n] = rope_size + 1;
    assert(moss_decode(sc, a, &c) == KIPC_EBAD);
    p[n] = rope_size;
    for (int i = 0; i < n + 7; ++i) {
        uint32_t old = p[i]; p[i] = ~0u;
        assert(moss_decode(sc, a, &c) == KIPC_EBAD); p[i] = old;
    }
    assert(!moss_decode(sc, a, &c));
    for (int i = 0; i < n; ++i) {
        int idx = c.weights[i][0];
        assert(idx >= 1 && idx <= MOSS_GROUP);
        assert(c.params[i*MOSS_P] == idx && c.params[(i+1)*MOSS_P-1] == -idx);
        c.x[0] = mock_op(c.x, idx);
    }
    c.times[0] = 30000 * n;
    c.times[MOSS_MAGIC] = MOSS_ABI;
    c.times[MOSS_DONE] = n;
    c.times[MOSS_VTCM] = 8192;
    const size_t active_words = (size_t)moss_active_rows(c.valid, c.rows) * MOSS_WIDTH;
    if (fault == 1 && c.tune) c.x[active_words - 1] = 1;
    if (fault == 2 && n > 1) c.x[13] = 0x7e01;
    if (fault == 3 && n == 1) return 0xe;
    if (fault == 4 && n > 1) return (int)0x80000406;
    if (fault == 5 && n > 1) c.times[MOSS_DONE]--;
    if (fault == 6) cancel = 1;
    if (fault == 7) c.times[MOSS_MAGIC] = 0;
    if (fault == 8) c.times[MOSS_VTCM] = 4095;
    if (fault == 9) c.times[0] = 0;
    if (fault == 10 && c.tune) cancel = 1;
    if (fault == 11 && c.tune == 2) c.x[active_words - 1] = 1;
    if (fault == 12 && c.tune == 3) c.x[active_words - 1] = 1;
    if (fault == 13 && c.tune == 4) c.x[active_words - 1] = 1;
    if (fault == 14 && c.tune == 4) cancel = 1;
    if (fault == 15 && c.tune == 5) c.x[active_words - 1] = 0x5c00; /* huge error >1.5% */
    if (fault == 16 && n == 1) c.x[13] = (uint16_t)count;
    if (fault == 17 && n == 1) c.x[13] = 0x7e01;
    return 0;
}

static moss_batch trial(void) {
    moss_batch b = {.mode=V81_CHECK, .limit=42, .rows=test_rows, .handle=987, .params=params, .shadow=shadow, .input=snapshot};
    return b;
}
static void test_cached_modes(void) {
    moss_batch b = trial();
    for (int mode = V81_BATCH; mode <= V81_PIPE; ++mode) assert(moss_cached_mode(&b, mode, 0) == mode);
    assert(!moss_cached_mode(&b, V81_CREW, 0));
    assert(!moss_cached_mode(&b, V81_DMA, 0));
    b.extended = 1;
    assert(moss_cached_mode(&b, V81_DMA, 0) == V81_DMA);
    assert(!moss_cached_mode(&b, V81_FAST, 0));
    assert(moss_preferred_mode(&b, 0) == V81_CREW);
    b.has_fast = 1;
    assert(moss_preferred_mode(&b, 0) == V81_FAST);
    assert(!moss_preferred_mode(&b, 1));
    for (int mode = V81_CHECK; mode <= V81_FAST + 1; ++mode) {
        b.limit = 42;
        assert(moss_cached_mode(&b, mode, 0) == (mode >= V81_BATCH && mode <= V81_FAST ? mode : 0));
        assert(!moss_cached_mode(&b, mode, 1));
        b.limit = 36;
        assert(!moss_cached_mode(&b, mode, 0));
    }
    b.limit = 42;
    b.handle = 0;
    assert(!moss_cached_mode(&b, V81_CREW, 0));
}
static void test_power_protocol(void) {
    _Alignas(4) uint32_t hdr[2] = { MOSS_POWER_IDLE, 0 };
    remote_arg args[1] = {0};
    moss_power_call c;
    args[0].buf = (kremote_buf){ hdr, sizeof(hdr) };
    assert(moss_power_scalars() == KIPC_SC(6, 1, 0));
    assert(!moss_power_decode(moss_power_scalars(), args, &c));
    assert(c.command == MOSS_POWER_IDLE && c.corner == 0);
    hdr[0] = MOSS_POWER_SET_CORNER; hdr[1] = MOSS_CORNER_BURST;
    assert(!moss_power_decode(moss_power_scalars(), args, &c));
    assert(c.command == MOSS_POWER_SET_CORNER && c.corner == MOSS_CORNER_BURST);
    hdr[1] = MOSS_CORNER_SUSTAINED;
    assert(!moss_power_decode(moss_power_scalars(), args, &c));
    assert(c.corner == MOSS_CORNER_SUSTAINED);
    assert(moss_power_decode(moss_power_scalars() ^ 256, args, &c) == KIPC_EBAD);
    assert(moss_power_decode(moss_power_scalars(), NULL, &c) == KIPC_EBAD);
    args[0].buf.nLen = sizeof(uint32_t);
    assert(moss_power_decode(moss_power_scalars(), args, &c) == KIPC_EBAD);
    args[0].buf.nLen = sizeof(hdr);
    hdr[0] = 2; hdr[1] = 0;
    assert(moss_power_decode(moss_power_scalars(), args, &c) == KIPC_EBAD);
    hdr[0] = MOSS_POWER_SET_CORNER; hdr[1] = 2;
    assert(moss_power_decode(moss_power_scalars(), args, &c) == KIPC_EBAD);
    hdr[0] = MOSS_POWER_IDLE; hdr[1] = 1;
    assert(moss_power_decode(moss_power_scalars(), args, &c) == KIPC_EBAD);
}
static void collect(moss_batch *b, int layer) {
    static float src[MOSS_P];
    for (int i = 0; i < MOSS_GROUP; ++i) {
        int id = i+1;
        weight[i][0] = id; src[0] = id; src[MOSS_P-1] = -id;
        assert(!moss_collect(b, layer+i, weight[i], MOSS_Q4_WORDS, rope, src, ref, test_rows-61, MOSS_FLAGS));
        ref[0] = mock_op(ref,id);
        if (b->paired) b->paired_ref_us += 32;
        else b->ref_us += 32;
    }
}
static void test_mismatch_trace(void) {
    // The same column in rows 34 (valid) and 35 (padding) occupies adjacent words.
    const size_t pos = 32 * MOSS_WIDTH + 1024 + 2 * 32 + 2;
    ref[pos] = 0x3c00; shadow[pos] = 0x4000; shadow[pos + 1] = 0x8000;
    moss_diff d = moss_measure_diff(shadow, ref, 64 * MOSS_WIDTH, 35);
    assert(d.first_row == 34 && d.first_col == 33);
    assert(d.changed == 2 && d.valid_changed == 1 && d.max_abs == 1);
    assert(fabs(d.relative_l2 - sqrt(1.0 / 1.000001)) < 1e-12);
    ref[pos] = shadow[pos] = shadow[pos + 1] = 0;

    moss_batch b = trial();
    b.extended = 1;
    b.preferred = V81_CREW;
    collect(&b, 0);
    assert(!moss_check_group(&b, &cancel, now) && !mismatch_log[0]);
    collect(&b, MOSS_GROUP);
    fault = 12; // Corrupt just the last word of the last active tile.
    assert(moss_check_group(&b, &cancel, now) == V81_DIFFERENT);
    assert(strstr(mismatch_log, "group=1 mode=5 rows=1152 valid=1091 first_row=1119 first_col=3071 "));
    assert(strstr(mismatch_log, "changed=1 valid_changed=0 "));
    assert(b.checked == MOSS_GROUP && b.stage == V81_CREW);
    b.mode = V81_CREW;
    b.checked = MOSS_LAYERS;
    b.audit_left = 3;
    moss_step_limit(&b, MOSS_LAYERS);
    collect(&b, 0);
    assert(moss_check_group(&b, &cancel, now) == V81_DIFFERENT);
    assert(strstr(mismatch_log, "group=0 mode=5 ") && !b.paired_layers);
    assert(ref[1120 * MOSS_WIDTH - 1] == 0);
    ref[0] = 0;
    fault = count = 0;
    tick = 0;
}
static void test_mapping(void) {
    assert(!moss_map_mask(-1, 1) && !moss_map_mask(43, 1));
    for (int cap = 0; cap <= MOSS_LAYERS; ++cap) {
        uint64_t stock = moss_map_mask(cap, 0), mask = moss_map_mask(cap, 1);
        assert(stock == (UINT64_C(1) << cap) - 1);
        if (cap < MOSS_GROUP) { assert(!moss_batch_coverage(cap, mask, 0)); continue; }
        int pinned = __builtin_popcountll(mask);
        assert(pinned <= cap && !(mask >> MOSS_LAYERS));
        assert(moss_batch_coverage(cap, mask, 0) == MOSS_LAYERS);
        if (cap == 39) assert(pinned == 38);
        int peak = 0;
        for (int i = 0; i < MOSS_LAYERS; i += MOSS_GROUP) {
            int temporary = MOSS_GROUP - __builtin_popcountll((mask >> i) & 63);
            assert(pinned + temporary <= cap);
            if (temporary > peak) peak = temporary;
        }
        assert(pinned + peak == cap);
        for (int failure = 0; failure < MOSS_LAYERS; ++failure) {
            if (!(mask & (UINT64_C(1) << failure))) continue;
            uint64_t actual = mask & ((UINT64_C(1) << failure) - 1);
            int prefix = moss_batch_coverage(cap, actual, 14);
            assert(prefix % MOSS_GROUP == 0 && prefix <= failure);
            for (int i = 0; i < prefix; ++i) assert(actual & (UINT64_C(1) << i));
        }
    }
}
static void verify_layout(void) {
    count = fault = cancel = 0;
    for (int m = -1; m <= 43; ++m) {
        int prefix = moss_prefix(m);
        if (m < 0 || m > 42) { assert(prefix == 0); continue; }
        assert(prefix <= m && m - prefix < 6 && !(prefix%6));
        assert(prefix/6 + (42-prefix) == 42 - prefix/6*5);
        assert(moss_step_valid(42, prefix/6 + (42-prefix), prefix/6, prefix, 1));
        assert(!moss_step_valid(42, 42 - (prefix/6+1)*5, prefix/6+1, prefix, 1));
    }
    assert(!moss_step_valid(41, 7, 7, 42, 1));
    assert(!moss_step_valid(42, 7, 7, 42, 0));
    assert(!moss_step_valid(42, 6, 7, 42, 1));
    assert(moss_retry(0xe, V81_BATCH, 0, 0));
    assert(moss_retry((int)0x80000406, V81_TUNED, 0, 0));
    assert(moss_retry(V81_NONFINITE, V81_TUNED, 0, 0));
    assert(!moss_retry(-99, V81_BATCH, 0, 0));
    assert(!moss_retry(0xe, V81_BATCH, 1, 0));
    assert(!moss_retry(0xe, V81_BATCH, 0, 1));
    assert(!moss_retry(0xe, V81_STOCK, 0, 0));
    assert(!moss_retry(0, V81_TUNED, 0, 0));
    assert(moss_shape(6, MOSS_Q4_WORDS, 1024, MOSS_FLAGS, 1, MOSS_ROWS));
    assert(moss_shape(6, MOSS_I8_WORDS, 1024, MOSS_I8_FLAGS, 3, MOSS_ROWS));
    assert(moss_shape(6, MOSS_I8_WORDS, 1280, MOSS_I8_FLAGS, 3, MOSS_LONG_ROWS));
    assert(!moss_shape(6, MOSS_I8_WORDS - 64, 1024, MOSS_I8_FLAGS, 3, MOSS_ROWS));
    assert(moss_shape(6, MOSS_W4A8_WORDS, 1024, MOSS_W4A8_FLAGS, 3, MOSS_ROWS));
    assert(moss_shape(6, MOSS_W4A8_WORDS, 4096, MOSS_W4A8_FLAGS, 3, 4224));
    assert(!moss_shape(6, MOSS_W4A8_WORDS - 64, 1024, MOSS_W4A8_FLAGS, 3, MOSS_ROWS));
    assert(moss_qte_linear_flags(1) == (1 << 8));
    assert(moss_qte_linear_flags(2) == (2 << 8));
    assert(moss_qte_linear_flags(3) == (3 << 8));
    assert(moss_qte_linear_flags(4) == ((3 << 8) | MOSS_W4A8_BIT));
    assert(moss_qte_linear_flags(0) == 0 && moss_qte_linear_flags(5) == 0);
    assert(moss_reuse_rows(MOSS_ROWS) == MOSS_REUSE_ROWS);
    assert(moss_reuse_rows(MOSS_LONG_ROWS) == MOSS_REUSE_ROWS);
    assert(moss_reuse_rows(MOSS_REUSE_ROWS) == MOSS_REUSE_ROWS);
    assert(moss_reuse_rows(MOSS_REUSE_ROWS + 64) == MOSS_REUSE_ROWS + 64);
    assert(moss_shape(6, MOSS_Q4_WORDS, 1024, MOSS_FLAGS, 2, MOSS_ROWS));
    assert(moss_shape(6, MOSS_Q4_WORDS, 1024, MOSS_FLAGS, 3, MOSS_ROWS));
    assert(moss_shape(6, MOSS_Q4_WORDS, 1024, MOSS_FLAGS, 4, MOSS_ROWS));
    assert(moss_shape(6, MOSS_Q4_WORDS, 1024, MOSS_FLAGS, 5, MOSS_ROWS));
    assert(!moss_shape(6, MOSS_Q4_WORDS, 1024, MOSS_FLAGS, 6, MOSS_ROWS));
    assert(!moss_shape(6, MOSS_Q4_WORDS, 1024, MOSS_FLAGS, -1, MOSS_ROWS));
    assert(!moss_shape(1, MOSS_Q4_WORDS, 1024, MOSS_FLAGS, 2, MOSS_ROWS));
    assert(moss_shape(6, MOSS_Q4_WORDS + 7*128 + 58368*128, 1152, MOSS_FLAGS|MOSS_ADAPTER, 0, MOSS_ROWS));
    assert(!moss_shape(6, MOSS_Q4_WORDS + 7*128 + 58368*128 + 64, 1152, MOSS_FLAGS|MOSS_ADAPTER, 0, MOSS_ROWS));
    assert(!moss_shape(6, MOSS_Q4_WORDS, 1153, MOSS_FLAGS, 0, MOSS_ROWS));
    assert(!moss_shape(5, MOSS_Q4_WORDS, 1024, MOSS_FLAGS, 0, MOSS_ROWS));
    assert(!moss_shape(1, MOSS_Q4_WORDS, 1024, MOSS_FLAGS, 1, MOSS_ROWS));
    assert(!moss_shape(6, MOSS_Q4_WORDS, 1024, MOSS_FLAGS | 0x800, 0, MOSS_ROWS));
    for (unsigned i = 0; i <= 0xffff; ++i) {
        uint16_t h = i; assert(moss_finite(&h, 1) == ((i & 0x7fff) < 0x7c00));
    }
    moss_batch b = trial();
    for (int layer = 0; layer < 42; layer += MOSS_GROUP) {
        collect(&b, layer);
        assert(!moss_check_group(&b, &cancel, now));
        assert(b.checked == layer + MOSS_GROUP);
    }
    assert(count == 42 + 7 * 3 && b.single_us == 42 * 32 && b.plain_us == 7 * 179 && b.tuned_us == 7 * 153);
    assert(b.pipe_us == 7 * 140 && moss_choose(&b) == V81_PIPE);
    moss_batch audit = b;
    audit.mode = V81_PIPE; audit.audit_left = 3;
    for (int step = 1; step <= 3; ++step) {
        assert(moss_step_limit(&audit, 42) == 42 && audit.paired && !audit.paired_layers);
        for (int layer = 0; layer < 42; layer += MOSS_GROUP) {
            collect(&audit, layer);
            assert(!moss_check_group(&audit, &cancel, now));
        }
        assert(audit.paired_layers == 42 && audit.checked == 42 && !audit.stage);
        assert(audit.paired_ref_us == 42 * 32 && audit.paired_trial_us == 7 * 140);
        assert(audit.pipe_us == b.pipe_us && audit.ref_us == b.ref_us);
        --audit.audit_left;
    }
    assert(moss_step_limit(&audit, 42) == 42 && !moss_reference(&audit));
    b.pipe_us = b.tuned_us - 1;
    assert(moss_choose(&b) == V81_TUNED);
    b.pipe_us = b.plain_us;
    b.tuned_us = b.plain_us - 1; assert(moss_choose(&b) == V81_BATCH);
    b.ref_us = b.plain_us + 1; assert(moss_choose(&b) == V81_STOCK);
    b.ref_us = b.plain_us; assert(moss_choose(&b) == V81_STOCK);
    assert(moss_step_limit(&b, 40) == 36);
    assert(b.limit == 36 && !b.checked && !b.single_us && !b.ref_us && !b.tuned_us && !b.plain_us);
    b.mode = V81_TUNED; b.checked = 36;
    assert(moss_step_limit(&b, 42) == 36 && b.checked == 36);
    assert(moss_step_limit(&b, 19) == 18 && moss_step_limit(&b, 5) == 0);
    assert(moss_collect(&b, 36, weight[0], MOSS_Q4_WORDS, rope, params, ref, 1152, MOSS_FLAGS) == V81_SHAPE);
    count = 0;
    b = trial(); b.extended = 1;
    for (int layer = 0; layer < 42; layer += MOSS_GROUP) {
        collect(&b, layer);
        assert(!moss_check_group(&b, &cancel, now));
    }
    assert(count == 42 + 7 * 5 && b.dma_us == 7 * 117 && b.crew_us == 7 * 124);
    assert(moss_choose(&b) == V81_DMA);
    b.dma_us = b.crew_us - 1; assert(moss_choose(&b) == V81_CREW);
    b.crew_us = b.dma_us = b.pipe_us - 1; assert(moss_choose(&b) == V81_PIPE);
    b.dma_us = 0; assert(moss_choose(&b) == V81_STOCK);
    assert(moss_step_limit(&b, 42) == 42 && !b.crew_us && !b.dma_us);
    for (int v = V81_CREW; v <= V81_DMA; ++v) {
        b.mode = v; b.audit_left = 1;
        assert(moss_step_limit(&b, 42) == 42 && b.paired);
        for (int layer = 0; layer < 42; layer += MOSS_GROUP) {
            collect(&b, layer);
            assert(!moss_check_group(&b, &cancel, now));
        }
        assert(b.paired_layers == 42 && b.paired_trial_us == 7 * (v == V81_CREW ? 124 : 117));
    }
    // Release selects the measured winner only after a fresh full first step.
    count = 0; b = trial(); b.extended = 1; b.preferred = V81_CREW;
    for (int layer = 0; layer < 42; layer += MOSS_GROUP) {
        assert(moss_choose(&b) == V81_STOCK);
        collect(&b, layer);
        assert(!moss_check_group(&b, &cancel, now));
        assert(count == layer/MOSS_GROUP + 1 && b.checked == layer + MOSS_GROUP);
    }
    assert(moss_choose(&b) == V81_CREW && b.crew_us == 7 * 124);
    assert(!b.single_us && !b.plain_us && !b.tuned_us && !b.pipe_us && !b.dma_us);
    b.crew_us = b.ref_us - 1; assert(moss_choose(&b) == V81_STOCK);
    assert(moss_step_limit(&b, 36) == 36);
    collect(&b, 0);
    assert(moss_check_group(&b, &cancel, now) == V81_SHAPE && count == 7);
    assert(moss_choose(&b) == V81_STOCK);
    b = trial(); b.extended = 1; b.preferred = V81_CREW;
    collect(&b, 0); fault = 12;
    assert(moss_check_group(&b, &cancel, now) == V81_DIFFERENT && b.stage == V81_CREW);
    assert(!b.checked && moss_choose(&b) == V81_STOCK);
    // V81_FAST preferred selects V81_FAST when close and faster, and demotes to V81_CREW on mismatch.
    count = 0; fault = 0; b = trial(); b.extended = 1; b.has_fast = 1; b.preferred = V81_FAST;
    for (int layer = 0; layer < 42; layer += MOSS_GROUP) {
        collect(&b, layer);
        assert(!moss_check_group(&b, &cancel, now));
    }
    assert(moss_choose(&b) == V81_FAST && b.fast_us == 7 * 109);
    count = 0; fault = 15; b = trial(); b.extended = 1; b.has_fast = 1; b.preferred = V81_FAST;
    for (int layer = 0; layer < 42; layer += MOSS_GROUP) {
        collect(&b, layer);
        assert(!moss_check_group(&b, &cancel, now));
    }
    assert(b.preferred == V81_CREW && !b.has_fast && moss_choose(&b) == V81_CREW);
    fault = 0;
    int errors[] = {0, V81_DIFFERENT, V81_NONFINITE, 0xe, (int)0x80000406, V81_BAD_REPLY, -99,
                    V81_BAD_REPLY, V81_BAD_REPLY, V81_BAD_REPLY, -99, V81_DIFFERENT,
                    V81_DIFFERENT, V81_DIFFERENT, -99};
    for (fault = 1; fault <= 14; ++fault) {
        cancel = count = 0;
        b = trial(); b.extended = 1; collect(&b, 0); uint16_t good = ref[0];
        assert(moss_check_group(&b, &cancel, now) == errors[fault]);
        assert(!b.checked && moss_choose(&b) == V81_STOCK && ref[0] == good);
        assert(ref[13]==0 && ref[MOSS_X-1]==0);
        if (fault == 6) assert(count == 1);
        if (fault == 10) assert(count == 8);
    }
}
int main(void) {
    test_mismatch_trace();
    test_cached_modes();
    test_power_protocol();
    test_mapping();
    for (int rows = -1; rows < 4700; ++rows) {
        const int ok = rows >= MOSS_MIN_ROWS && rows <= MOSS_MAX_ROWS && (rows % 64) == 0;
        assert(moss_shape(6, MOSS_Q4_WORDS, rows >= 64 ? rows : 64, MOSS_FLAGS, 4, rows) == ok);
        assert(!moss_shape(6, MOSS_Q4_WORDS, rows+1, MOSS_FLAGS, 4, rows));
    }
    test_rows = MOSS_ROWS;
    shadow[MOSS_X] = 0x7e02;
    verify_layout();
    assert(shadow[MOSS_X] == 0x7e02);
    test_rows = MOSS_LONG_ROWS;
    verify_layout();
    test_rows = MOSS_REUSE_ROWS;
    verify_layout();
    puts("moss_batch_test OK");
    return 0;
}
