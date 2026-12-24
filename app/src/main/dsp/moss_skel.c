/* MOSS-only entry point. No stock FastRPC symbols are published. The build
 * stages engine/src/kblock_imp.c with narrowly scoped scheduling hooks.
 * Single calls run the original math. Every batch uses one in-place RPC buffer. */
#include "moss_rpc.h"
#include "moss_schedule.h"
#if __HEXAGON_ARCH__ != 81 || __HVX_ARCH__ != 81 || __HVX_LENGTH__ != 128
#error Moss requires native v81 and HVX 128-byte vectors
#endif
static int moss_tuned;
#include "moss_imp.inc"

#define PUBLIC __attribute__((visibility("default")))
PUBLIC uint32_t moss_skel_handle_invoke_qaic_version = 10051;
PUBLIC char moss_skel_handle_invoke_uri[] = MOSS_URI;

static int run_group(remote_handle64 h, const moss_call *c) {
    uint32_t sum[MOSS_TIMES] = {0};
    const uint64_t start = HAP_perf_get_time_us();
    int err = 0;
    moss_tuned = c->tune;
    int saved_opt = g_opt;
    if (moss_tuned >= 3) g_opt |= OPT_AVCREW | OPT_HMXG;
    for (int i = 0; i < c->count; ++i) {
        uint32_t t[MOSS_OPS] = {0};
        // scrLen == 16 requests the original private, 128-byte aligned DSP scratch.
        err = kblock_k2run(h, c->weights[i], c->words, c->rope, moss_rope_words(c->rows),
            c->params + i * MOSS_P, MOSS_P, NULL, 16, c->x, moss_x_words(c->rows), c->rows,
            c->valid, c->rows, 0, 0, c->flags, t, MOSS_OPS);
        if (err) break;
        for (int j = 1; j < MOSS_OPS; ++j) sum[j] += t[j];
        ++sum[MOSS_DONE];
    }
    if (!err && moss_tuned >= 3) {
        const int active = moss_active_rows(c->valid, c->rows);
        if (active < c->rows) {
            memset(c->x + (size_t)active * MOSS_WIDTH, 0,
                   (size_t)(c->rows - active) * MOSS_WIDTH * sizeof(uint16_t));
        }
    }
    moss_unlock_batch();
    g_opt = saved_opt;
    moss_tuned = 0;
    g_moss_w4a8 = 0;
    if (err) return err;
    sum[0] = (uint32_t)(HAP_perf_get_time_us() - start);
    sum[MOSS_VTCM] = VTCM_BYTES >> 10;
    sum[MOSS_MAGIC] = MOSS_ABI;
    memcpy(c->times, sum, sizeof(sum));
    return 0;
}

PUBLIC int moss_skel_handle_invoke(remote_handle64 h, uint32_t sc, remote_arg *args) {
    if (!args) return KIPC_EBAD;
    switch ((sc >> 24) & 31) {
    case 0: {
        if (!moss_buffer(args[0].buf, 4, 4)) return KIPC_EBAD;
        const uint32_t n = *(const uint32_t *)args[0].buf.pv;
        const char *uri = args[1].buf.pv;
        if (!n || !uri || args[1].buf.nLen < n || uri[n-1]) return KIPC_EBAD;
        return kblock_open(uri, &args[2].h64);
    }
    case 1: return kblock_close(args[0].h64);
    case 2: case 3: {
        moss_call c;
        int err = moss_decode(sc, args, &c);
        return err ? err : run_group(h, &c);
    }
    case 4: {
        moss_lin_call lc;
        int err = moss_lin_decode(sc, args, &lc);
        if (err) return err;
        int saved_opt = g_opt;
        g_opt |= OPT_HMXG;
        moss_tuned = 6;
        err = kblock_lin(h, lc.w, lc.wlen, lc.x, lc.xlen, lc.scr, lc.scrlen,
                         lc.y, lc.ylen, lc.m, lc.k, lc.n, lc.flags);
        g_opt = saved_opt;
        moss_tuned = 0;
        return err;
    }
    case 5: {
        moss_vdec_call vc;
        int err = moss_vdec_decode(sc, args, &vc);
        if (err) return err;
        int saved_opt = g_opt;
        g_opt |= OPT_HMXG;
        moss_tuned = 6;
        err = kblock_vdec(h, vc.w, vc.wlen, vc.prm, vc.prmlen, vc.x, vc.xlen,
                          vc.scr, vc.scrlen, vc.y, vc.ylen, vc.h, vc.wd, vc.vw,
                          vc.start, vc.stop, vc.times, vc.timeslen);
        g_opt = saved_opt;
        moss_tuned = 0;
        return err;
    }
    case 6: {
        moss_power_call pc;
        int err = moss_power_decode(sc, args, &pc);
        if (err) return err;
        return pc.command == MOSS_POWER_IDLE ? moss_power_idle() : moss_power_set_corner(pc.corner);
    }
    default: return KIPC_EUNSUPPORTED;
    }
}
