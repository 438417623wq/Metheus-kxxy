// Private copy of the pinned Kengine host implementation. The linker localizes
// all upstream exports. No K2 or aux handle crosses between the two libraries.
#include <jni.h>
#include <time.h>
#include <dlfcn.h>
#include <stdlib.h>
#include "kblock.h"
#include "moss_batch.h"
#include "moss_math.h"
#include "moss_w5a8.h"
#include "moss_vdec_policy.h"
#include "moss_vlat.h"

static size_t aligned_bytes(size_t n) { return (n + 16383) & ~(size_t)16383; }
static void *core_alloc(int heap, uint32_t flags, int bytes) {
    if (bytes <= 0 || bytes > INT32_MAX - 16383) return NULL;
    return rpcmem_alloc(heap, flags, (int)aligned_bytes(bytes));
}

enum { MAP_FD_CAPACITY = 42, PARTIAL_KEEP_BYTES = 1750U * 1024U * 1024U, PARTIAL_KEEP_MAX = 28 };
typedef struct {
    int initialized, mode, checked, limit, audit_left, vtcm_kb;
    int64_t ref_us, single_us, plain_us, tuned_us, pipe_us, crew_us, dma_us, fast_us;
} row_state_t;

typedef struct {
    jlong engine, aux;
    int mapped, fds[MAP_FD_CAPACITY], map_error;
    uint64_t mapped_mask;
    int coverage, max_rows, is_w4a8, map_cap, vae_unmap_required;
    size_t bytes;
    int (*unmap)(int, int, void *, size_t);
    int calls, layers, completed, batches, limit;
    int64_t rpc_us, dsp_us, mapped_gap_us;
    int64_t ops[MOSS_OPS];
    moss_batch v81;
    row_state_t row_states[2];
} core_t;
static __thread core_t *running;
static int64_t micros(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return (int64_t)t.tv_sec * 1000000 + t.tv_nsec / 1000;
}
static int measured_run(remote_handle64, const uint16_t *, int, const uint16_t *, int,
        const float *, int, uint16_t *, int, uint16_t *, int, int,
        int, int, int, int, int, uint32_t *, int);

#define rpcmem_alloc core_alloc
#define kblock_k2run measured_run
#include "kengine.c"
#undef kblock_k2run
#undef rpcmem_alloc
#include "moss_resident.h"

static void free_trial(moss_batch *b) {
    if (b->shadow) rpcmem_free(b->shadow);
    free(b->input);
    b->shadow = b->input = NULL;
}
static void stock_only(moss_batch *b, int reason) {
    if (b->handle) kblock_close(b->handle);
    b->handle = 0;
    free_trial(b);
    if (b->params) rpcmem_free(b->params);
    b->params = NULL;
    b->mode = V81_STOCK;
    b->paired = b->audit_left = 0;
    b->error = reason;
}
static inline int row_slot(int rows) { return rows == MOSS_LONG_ROWS ? 1 : 0; }

static void save_row_state(core_t *s) {
    const moss_batch *b = &s->v81;
    if (b->rows != MOSS_ROWS && b->rows != MOSS_LONG_ROWS) return;
    row_state_t *rs = &s->row_states[row_slot(b->rows)];
    rs->initialized = 1;
    rs->mode = b->mode;
    rs->checked = b->checked;
    rs->limit = b->limit;
    rs->audit_left = b->audit_left;
    rs->vtcm_kb = b->vtcm_kb;
    rs->ref_us = b->ref_us;
    rs->single_us = b->single_us;
    rs->plain_us = b->plain_us;
    rs->tuned_us = b->tuned_us;
    rs->pipe_us = b->pipe_us;
    rs->crew_us = b->crew_us;
    rs->dma_us = b->dma_us;
    rs->fast_us = b->fast_us;
}

static int ensure_trial_buffers(moss_batch *b, int max_rows) {
    const size_t bytes = (size_t)moss_x_words(max_rows > MOSS_LONG_ROWS ? max_rows : MOSS_LONG_ROWS) * sizeof(*b->shadow);
    if (!b->shadow) b->shadow = ralloc(bytes);
    if (!b->input) b->input = malloc(bytes);
    return b->shadow && b->input;
}

static void start_row_trial(core_t *s, int audit, int cached_mode) {
    moss_batch *b = &s->v81;
    b->checked = b->stage = b->vtcm_kb = 0;
    b->ref_us = b->single_us = b->plain_us = b->tuned_us = b->pipe_us = b->crew_us = b->dma_us = b->fast_us = 0;
    b->limit = s->coverage;
    b->audit_left = audit ? 3 : 0;
    b->preferred = moss_preferred_mode(b, audit);
    const int warm = moss_cached_mode(b, cached_mode, audit);
    if (!b->limit) {
        b->mode = V81_STOCK;
    } else if (warm) {
        b->mode = warm;
        b->checked = MOSS_LAYERS;
        b->vtcm_kb = 8192;
        free_trial(b);
    } else if (!ensure_trial_buffers(b, s->max_rows)) {
        stock_only(b, V81_ALLOC);
    } else {
        b->mode = V81_CHECK;
    }
}

static void switch_rows(core_t *s, k2_t *e, int rows, int audit, int cached_mode) {
    moss_batch *b = &s->v81;
    if (b->rows == rows && e->L == rows) return;
    if (b->rows == MOSS_ROWS || b->rows == MOSS_LONG_ROWS) save_row_state(s);
    e->L = rows;
    e->rope_hash = 0;
    b->rows = rows;
    if (!b->handle) {
        b->mode = V81_STOCK;
        return;
    }
    if (s->is_w4a8) {
        b->mode = V81_CREW;
        b->checked = MOSS_LAYERS;
        b->limit = s->coverage;
        b->vtcm_kb = 8192;
        free_trial(b);
        return;
    }
    const int can_slot = (rows == MOSS_ROWS || rows == MOSS_LONG_ROWS);
    const row_state_t *rs = can_slot ? &s->row_states[row_slot(rows)] : NULL;
    if (rs && rs->initialized) {
        b->mode = rs->mode;
        b->checked = rs->checked;
        b->limit = rs->limit;
        b->audit_left = rs->audit_left;
        b->vtcm_kb = rs->vtcm_kb;
        b->ref_us = rs->ref_us;
        b->single_us = rs->single_us;
        b->plain_us = rs->plain_us;
        b->tuned_us = rs->tuned_us;
        b->pipe_us = rs->pipe_us;
        b->crew_us = rs->crew_us;
        b->dma_us = rs->dma_us;
        b->fast_us = rs->fast_us;
        if ((b->mode == V81_CHECK || b->audit_left > 0) && !ensure_trial_buffers(b, s->max_rows)) {
            stock_only(b, V81_ALLOC);
        }
    } else {
        start_row_trial(s, audit, cached_mode);
    }
}

static void open_v81(core_t *s) {
    moss_batch *b = &s->v81;
    b->limit = s->coverage;
    if (!b->limit) { b->error = V81_NO_GROUP; return; }
    // nK2Open has already enabled DSPRPC_CONTROL_UNSIGNED_MODULE for this CDSP
    // domain, and set the extracted library directory. Keep e->h for projections
    // and fallback. Never use a method number from one module on the other.
    remote_handle64 h = 0;
    int err = kblock_open(MOSS_URI CDSP_DOMAIN, &h);
    if (err || !h) { b->error = err ? err : V81_BAD_REPLY; return; }
    b->handle = h;
    b->params = ralloc(MOSS_GROUP * MOSS_P * sizeof(float));
    if (!b->params) { stock_only(b, V81_ALLOC); return; }
    b->mode = s->is_w4a8 ? V81_CREW : V81_CHECK;
}

static void reset_step(core_t *s) {
    s->calls = s->batches = s->layers = 0;
    __atomic_store_n(&s->completed, 0, __ATOMIC_RELEASE);
    s->rpc_us = s->dsp_us = s->mapped_gap_us = 0;
    memset(s->ops, 0, sizeof(s->ops));
    s->limit = moss_step_limit(&s->v81, s->coverage);
}

/* K2 already reads layer+1 and inspects res_ok[layer+2] for fadvise.
 * During a six-layer RPC we can fill the other four independent resident
 * buffers. Join before returning to K2, including on abort or DSP failure. */
typedef struct {
    k2_t *engine;
    int first, end, done;
} group_read_t;

static void *read_next_group(void *arg) {
    group_read_t *job = arg;
    k2_t *e = job->engine;
    for (int i = job->first; i < job->end; ++i) {
        if (g_abort || __atomic_load_n(&job->done, __ATOMIC_ACQUIRE)) break;
        if (e->res_ok[i]) continue;
        char path[640];
        snprintf(path, sizeof(path), "%s/weights_b%d.f16", e->wdir, i);
        int fd = open(path, O_RDONLY);
        if (fd < 0) break;
        k2part_t part = { fd, (uint8_t *)e->res[i], 0, K2BYTES(e, i), 0 };
        k2_part(&part);
        close(fd);
        if (part.err) break;  /* K2 retries an incomplete buffer normally. */
        e->res_ok[i] = 1;
    }
    return NULL;
}

#ifdef MOSS_TRACE_GROUPS
#include <zlib.h>
// Diagnostic only. Read the same active FP16 tiles as moss_compare, including
// padding within the last tile. Do not replay or replace a hot fused result.
static unsigned trace_crc(const void *data, size_t bytes) {
    return (unsigned)crc32(0, (const Bytef *)data, (uInt)bytes);
}
#endif

static int measured_run(remote_handle64 h, const uint16_t *w, int nw, const uint16_t *in, int ni,
        const float *p, int np, uint16_t *scr, int ns, uint16_t *x, int nx, int rows,
        int ka, int kb, int ka2, int kb2, int flags, uint32_t *times, int nt) {
    core_t *s = running;
    if (!s || nt != MOSS_OPS || s->layers >= MOSS_LAYERS) return -1;
    if (g_abort) return -99;
    moss_batch *b = &s->v81;
    int layer = s->layers++, end = (layer + 1) % MOSS_GROUP == 0;
    int use = b->mode && layer < s->limit;
    if (s->is_w4a8) {
        if (!use) return V81_SHAPE;
        flags = MOSS_W4A8_FLAGS;
    }
    if (use) {
        if (rows != b->rows || kb != rows || ka2 || kb2 || ni != moss_rope_words(rows) ||
            np != MOSS_P || ns != 16 || nx != moss_x_words(rows) || moss_collect(b, layer, w, nw, in, p, x, ka, flags))
            return V81_SHAPE;
        // The unmodified host prepares one layer at a time. No code reads x in
        // between calls (diagnostic mode is excluded). Commit only at group end.
        if (!moss_reference(b) && !end) { memset(times, 0, nt * sizeof(*times)); return 0; }
    }
    const int batched = use && !moss_reference(b);
#ifdef MOSS_TRACE_GROUPS
    const size_t active_bytes = (size_t)moss_active_rows(ka, rows) * MOSS_WIDTH * sizeof(*x);
    if (layer == (batched ? MOSS_GROUP - 1 : 0))
        fprintf(stderr, "MOSS_INPUT rows=%d valid=%d x=%08x rope=%08x\n",
                rows, ka, trace_crc(x, active_bytes), trace_crc(in, ni * sizeof(*in)));
    const unsigned params_crc = use && end ?
        trace_crc(b->params, MOSS_GROUP * MOSS_P * sizeof(*b->params)) : 0;
#endif
    uint32_t result[MOSS_TIMES] = {0};
    b->group.times = result;
    k2_t *e = (k2_t *)(intptr_t)s->engine;
    group_read_t job = { e, layer + 3, layer + 1 + MOSS_GROUP, 0 };
    pthread_t reader;
    const int reading = batched && (s->is_w4a8 || e->fmt == 2) && job.end <= e->nres &&
        !e->res_ok[job.first] && pthread_create(&reader, NULL, read_next_group, &job) == 0;
    int64_t start = micros();
    int err = batched ? moss_invoke(b->handle, &b->group) :
        kblock_k2run(h,w,nw,in,ni,p,np,scr,ns,x,nx,rows,ka,kb,ka2,kb2,flags,times,nt);
    int64_t elapsed = micros() - start;
    if (reading) {
        __atomic_store_n(&job.done, 1, __ATOMIC_RELEASE);
        pthread_join(reader, NULL);
    }
    if (g_abort) return -99;
    if (err) return err;
    if (batched) {
        if (!moss_reply(result, MOSS_GROUP)) return V81_BAD_REPLY;
        if (!moss_finite(x, (size_t)nx)) return V81_NONFINITE;
        memcpy(times, result, sizeof(*times) * MOSS_OPS);
        b->vtcm_kb = result[MOSS_VTCM];
        ++s->batches;
    }
    s->rpc_us += elapsed;
    s->dsp_us += times[0];
    if (s->mapped_mask & (UINT64_C(1) << layer)) s->mapped_gap_us += elapsed - times[0];
    for (int j = 1; j < MOSS_OPS; ++j) s->ops[j] += times[j];
    ++s->calls;
    if (use && moss_reference(b)) {
        if (b->paired) b->paired_ref_us += elapsed;
        else b->ref_us += elapsed;
        if (end) {
            err = moss_check_group(b, &g_abort, micros);
            if (g_abort || err == -99) return -99;
            if (err) stock_only(b, err); // stock x was never overwritten
        }
    }
#ifdef MOSS_TRACE_GROUPS
    if (end) fprintf(stderr, "MOSS_GROUP group=%d fused=%d params=%08x x=%08x\n",
                     layer / MOSS_GROUP, batched, params_crc, trace_crc(x, active_bytes));
#endif
    __atomic_store_n(&s->completed, layer + 1, __ATOMIC_RELEASE);
    return 0;
}

// Qualcomm FastRPC remote.h: FASTRPC_MAP_STATIC=0 keeps driver cache maintenance.
// Bound DSP address space; the rest serve as an in-step timing comparison.
// Incremental: preserves already-mapped layers across partial unmap cycles.
static void v81_vw_unmap(void);
static void map_weights_mask(core_t *s, k2_t *e, uint64_t wanted,
                             int (*to_fd)(void *), int (*map)(int, int, void *, int, size_t, int)) {
    for (int i = MOSS_LAYERS - 1; i >= 0; --i) {
        const uint64_t bit = UINT64_C(1) << i;
        if ((s->mapped_mask & bit) && !(wanted & bit)) {
            int err = s->unmap(CDSP_DOMAIN_ID, s->fds[i], e->res[i], s->bytes);
            if (err) LOG("MOSS unmap %d: %d", i, err);
            s->mapped_mask &= ~bit;
            --s->mapped;
        }
    }
    s->map_error = 0;
    for (int i = 0; i < MOSS_LAYERS && !g_abort; ++i) {
        const uint64_t bit = UINT64_C(1) << i;
        if (!(wanted & bit) || (s->mapped_mask & bit)) continue;
        int fd = to_fd(e->res[i]);
        if (fd < 0) { s->map_error = -2; break; }
        s->map_error = map(CDSP_DOMAIN_ID, fd, e->res[i], 0, s->bytes, 0);
        if (s->map_error) break;
        s->fds[i] = fd;
        s->mapped_mask |= bit;
        ++s->mapped;
    }
}

static void map_weights(core_t *s, k2_t *e, int fused) {
    v81_vw_unmap();
    s->map_error = 0;
    int (*to_fd)(void *) = dlsym(RTLD_DEFAULT, "rpcmem_to_fd");
    int (*map)(int,int,void *,int,size_t,int) = dlsym(RTLD_DEFAULT, "fastrpc_mmap");
    s->unmap = dlsym(RTLD_DEFAULT, "fastrpc_munmap");
    if (!to_fd || !map || !s->unmap) { s->coverage = 0; s->map_error = -1; return; }
    s->bytes = aligned_bytes(wbytes(e->nW, e->fmt) + e->lbytes);
    _Static_assert(MAP_LIMIT <= MAP_FD_CAPACITY, "MOSS fd storage");
    const int max_cap = moss_map_count(s->bytes);
    int limit = (s->map_cap > 0 && s->map_cap < max_cap) ? s->map_cap : max_cap;
    map_weights_mask(s, e, moss_map_mask(limit, fused), to_fd, map);
    if (s->map_error && fused && !g_abort) {
        /* If full static mapping hits the 32-bit CDSP VA ceiling, step down to a
         * sliding mask (preserving 42/42 batch coverage) instead of falling back to Q4. */
        int start_cap = s->mapped < limit ? s->mapped : limit - 1;
        if (start_cap >= MOSS_LAYERS) start_cap = MOSS_LAYERS - 1;
        for (int cap = start_cap; cap >= 24 && !g_abort; --cap) {
            const uint64_t mask = moss_map_mask(cap, 1);
            map_weights_mask(s, e, mask, to_fd, map);
            if (!s->map_error && s->mapped_mask == mask) {
                limit = cap;
                s->map_cap = cap;
                LOG("MOSS adaptive sliding map cap=%d (pinned=%d)", cap, s->mapped);
                break;
            }
        }
    }
    if (!s->map_error) s->map_cap = limit;
    s->coverage = moss_batch_coverage(limit, s->mapped_mask, s->map_error);
}

static void unmap_weights(core_t *s, int keep_mapped) {
    if (!s || !s->unmap) return;
    k2_t *e = (k2_t *)(intptr_t)s->engine;
    if (keep_mapped < 0) keep_mapped = 0;
    for (int i = MOSS_LAYERS - 1; i >= 0 && s->mapped > keep_mapped; --i) {
        const uint64_t bit = UINT64_C(1) << i;
        if (!(s->mapped_mask & bit)) continue;
        int err = s->unmap(CDSP_DOMAIN_ID, s->fds[i], e->res[i], s->bytes);
        if (err) LOG("MOSS unmap %d: %d", i, err);
        s->mapped_mask &= ~bit;
        --s->mapped;
    }
    if (s->mapped == 0) s->coverage = 0;
}

#define CORE(name) Java_dev_kroma_open_MossCore_##name
static void destroy(JNIEnv *env, core_t *s) {
    k2_t *e = (k2_t *)(intptr_t)s->engine;
    stock_only(&s->v81, 0);
    unmap_weights(s, 0);
    if (e) Java_dev_kroma_open_Engine_nK2Close(env, NULL, s->engine);
    if (s->aux) Java_dev_kroma_open_Engine_nMossAuxClose(env, NULL, s->aux);
    free(s);
}

static int moss_promote_any(k2_t *e) {
    if (!e || e->nb != 42 || !e->moss || e->nd || !e->wb[0] || !e->wb[1] || e->wb[0] == e->wb[1]) return 0;
    if (e->fmt == 2) return moss_promote(e);
    if (e->fmt != 3 || e->lora || e->nres < 0 || e->nres > 42) return 0;
    for (int i = 0; i < e->nres; ++i) if (!e->res[i]) return 0;
    for (int i = e->nres; i < e->nb; ++i) if (e->res[i]) return 0;
    for (int i = 0; i < 2 && e->nres < e->nb; ++i) {
        e->res[e->nres++] = e->wb[i];
        e->wb[i] = 0;
    }
    const size_t bb = wbytes(e->nW, e->fmt);
    while (e->nres < e->nb && !g_abort) {
        uint16_t *p = (uint16_t *)core_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)bb);
        if (!p) return 0;
        e->res[e->nres++] = p;
    }
    return e->nres == e->nb;
}

static int copy_or_link_file(const char *src_dir, const char *dst_dir, const char *name) {
    char s[700], d[700];
    snprintf(s, sizeof(s), "%s/%s", src_dir, name);
    snprintf(d, sizeof(d), "%s/%s", dst_dir, name);
    if (access(s, R_OK) != 0) return 0;
    unlink(d);
    if (link(s, d) == 0 || symlink(s, d) == 0) return 0;
    FILE *fi = fopen(s, "rb");
    if (!fi) return -1;
    FILE *fo = fopen(d, "wb");
    if (!fo) { fclose(fi); return -1; }
    uint8_t buf[65536];
    size_t n;
    int err = 0;
    while ((n = fread(buf, 1, sizeof(buf), fi)) > 0) {
        if (fwrite(buf, 1, n, fo) != n) { err = -1; break; }
    }
    fclose(fi);
    fclose(fo);
    return err;
}

/* W5A8 + sub-block rescaling quantizer (Plan A: block-64 uint8 scale, shift = 3, m_b in [1..68]).
 * Uses 6-thread dispatch (P0-4) and ARM64 NEON FWHT-32 + MSE search from moss_w5a8.h. */
static void *quant_w4a8_part(void *arg) {
    const i8c_t *part = arg;
    return moss_w5_quant_range(part->s16, part->d8, part->n, part->K, part->g0, part->g1, NULL) ? arg : NULL;
}

static int run_w5a8_mat(i8c_t base) {
    const size_t ng = base.n / (size_t)base.K / 64;
    enum { NT = 6 };
    pthread_t th[NT];
    i8c_t jb[NT];
    int st[NT];
    for (int t = 0; t < NT; t++) {
        jb[t] = base;
        jb[t].g0 = ng * (size_t)t / NT;
        jb[t].g1 = ng * (size_t)(t + 1) / NT;
        st[t] = t && ng >= NT && !pthread_create(&th[t], NULL, quant_w4a8_part, &jb[t]);
    }
    int failed = 0;
    for (int t = 0; t < NT; ++t) {
        void *result = NULL;
        if (st[t]) pthread_join(th[t], &result);
        else result = quant_w4a8_part(&jb[t]);
        if (result) failed = 1;
    }
    return failed;
}

static int write_block_w4a8(const char *dir, const char *name, const __fp16 *w, const size_t *mats, const int *mk, int nm) {
    size_t n = 0; for (int m = 0; m < nm; m++) n += mats[m];
    const size_t total = moss_w5_bytes(n);
    char p[640], q[640];
    snprintf(p, sizeof(p), "%s/%s.part", dir, name);
    snprintf(q, sizeof(q), "%s/%s", dir, name);
    uint8_t *raw = (uint8_t *)malloc(total);
    if (!raw) return -3;
    size_t vo = 0, bo = 0;
    for (int m = 0; m < nm; m++) {
        if (run_w5a8_mat((i8c_t){ .s16 = w + vo, .d8 = raw + bo, .n = mats[m], .K = mk[m] })) {
            free(raw);
            return -3;
        }
        vo += mats[m];
        bo += moss_w5_bytes(mats[m]);
    }
    FILE *f = fopen(p, "wb");
    if (!f) { free(raw); return -2; }
    int err = fwrite(raw, 1, bo, f) != bo;
    if (fclose(f) != 0) err = 1;
    free(raw);
    if (err || rename(p, q) != 0) return -2;
    return 0;
}

static int is_w4a8_dir(const char *dir) {
    char p[700], b[8] = {0};
    snprintf(p, sizeof(p), "%s/w4a8.txt", dir);
    FILE *f = fopen(p, "r");
    if (!f) return 0;
    size_t n = fread(b, 1, 4, f);
    fclose(f);
    return n == 4 && strncmp(b, "w5a8", 4) == 0;
}

static int bake_moss_impl(const char *base, const char *set, const char *out, int target_fmt) {
    static const char *kmats[7] = {
        "proj.q", "proj.k", "proj.v", "proj.o", "proj.ffn_gate", "proj.ffn_up", "proj.ffn_down"
    };
    static const int Km[7] = { 3072, 3072, 3072, 3072, 3072, 3072, 8192 };
    static const int Nm[7] = { 3072, 3072, 3072, 3072, 8192, 8192, 3072 };
    setlib_t libs[16];
    int nl = 0;
    if (set && set[0]) {
        nl = read_set(set, libs, 16);
        if (nl < 0) return -4;
    }
    const int src_fmt = fmt_of(base);
    const int want_w4a8 = (target_fmt == 4);
    const int out_fmt = want_w4a8 ? 2 : ((target_fmt == 2 || target_fmt == 3) ? target_fmt : src_fmt);
    size_t msz[10], nW = 0;
    int mk[10];
    for (int m = 0; m < 6; m++) { msz[m] = (size_t)Km[m] * Nm[m]; mk[m] = Km[m]; }
    for (int q = 0; q < 4; q++) { msz[6 + q] = (size_t)2048 * 3072; mk[6 + q] = 2048; }
    for (int m = 0; m < 10; m++) nW += msz[m];

    __fp16 *w = (__fp16 *)malloc(nW * 2);
    if (!w) return -3;

    int err = 0, used = 0;
    if (copy_or_link_file(base, out, "moss.txt") ||
        copy_or_link_file(base, out, "moss_aux.f16") ||
        copy_or_link_file(base, out, "moss_aux.json")) err = -2;
    for (int i = 0; i < 42 && !err; i++) {
        char pn[64];
        snprintf(pn, sizeof(pn), "params_b%d.f32", i);
        if (copy_or_link_file(base, out, pn)) err = -2;
    }
    if (!err && out_fmt) {
        char fp[700];
        snprintf(fp, sizeof(fp), "%s/format.txt", out);
        FILE *f = fopen(fp, "w");
        if (!f) err = -2;
        else { fputs(out_fmt == 1 ? "q8\n" : out_fmt == 2 ? "q4\n" : "i8\n", f); fclose(f); }
    }
    if (!err && want_w4a8) {
        char wp[700];
        snprintf(wp, sizeof(wp), "%s/w4a8.txt", out);
        FILE *f = fopen(wp, "w");
        if (!f) err = -2;
        else { fputs("w5a8\n", f); fclose(f); }
    }

    g_bake_done = 0;
    for (int i = 0; i < 42 && !err; i++) {
        if (g_abort) { err = -99; break; }
        char n[64], pre[160];
        snprintf(n, sizeof(n), "weights_b%d.f16", i);
        int any = 0;
        for (int m = 0; m < 7 && !any && nl > 0; m++) {
            snprintf(pre, sizeof(pre), "layers.%d.%s", i, kmats[m]);
            any = set_has(libs, nl, pre);
        }
        if (!any && !want_w4a8 && out_fmt == src_fmt) {
            if (copy_or_link_file(base, out, n) == 0) { g_bake_done = i + 1; continue; }
        }
        if (read_block16(base, n, w, msz, mk, 10, src_fmt)) { err = -1; break; }
        size_t off = 0;
        for (int m = 0; m < 7; m++) {
            mat_t mt = { w + off, Km[m], Nm[m], 0, 0, m == 6 ? 4 : 1 };
            if (nl > 0) {
                snprintf(pre, sizeof(pre), "layers.%d.%s", i, kmats[m]);
                if (bake_mat(libs, nl, pre, &mt) > 0) used++;
            }
            off += (size_t)Km[m] * Nm[m];
        }
        if (want_w4a8) {
            if (write_block_w4a8(out, n, w, msz, mk, 10)) err = -2;
        } else {
            if (write_block16(out, n, w, msz, mk, 10, out_fmt)) err = -2;
        }
        g_bake_done = i + 1;
    }
    free(w);
    return err ? err : used;
}

JNIEXPORT jint JNICALL CORE(bakeMoss)(JNIEnv *env, jobject obj, jstring jbase, jstring jset, jstring jout, jint targetFmt) {
    (void)obj;
    if (!jbase || !jout) return -4;
    const char *base = (*env)->GetStringUTFChars(env, jbase, NULL);
    const char *set = jset ? (*env)->GetStringUTFChars(env, jset, NULL) : "";
    const char *out = (*env)->GetStringUTFChars(env, jout, NULL);
    int r = bake_moss_impl(base, set, out, (int)targetFmt);
    (*env)->ReleaseStringUTFChars(env, jbase, base);
    if (jset) (*env)->ReleaseStringUTFChars(env, jset, set);
    (*env)->ReleaseStringUTFChars(env, jout, out);
    return r;
}

JNIEXPORT jint JNICALL CORE(bakeProgress)(JNIEnv *env, jobject obj) {
    (void)env; (void)obj;
    return g_bake_done;
}

JNIEXPORT jlong JNICALL CORE(createV81R3)(JNIEnv *env, jobject obj, jstring arch, jstring dir, jstring empty,
        jstring set, jstring aux, jint rows, jboolean fusion, jboolean audit, jboolean allowFast, jint cachedMode, jintArray info) {
    if (g_abort || !moss_rows(rows) || (*env)->GetArrayLength(env, info) < 6) return 0;
    core_t *s = calloc(1, sizeof(*s));
    if (!s) return 0;
    // Reuse one V81 session for supported MOSS shapes through MOSS_REUSE_ROWS.
    // Higher-resolution requests keep their exact allocation to cap host and DSP VA use.
    const int alloc_rows = fusion ? moss_reuse_rows(rows) : rows;
    s->max_rows = alloc_rows;
    {
        const char *dstr = (*env)->GetStringUTFChars(env, dir, NULL);
        if (dstr) { s->is_w4a8 = is_w4a8_dir(dstr); (*env)->ReleaseStringUTFChars(env, dir, dstr); }
    }
    if (s->is_w4a8 && (!fusion || (*env)->GetStringLength(env, set) > 0)) goto fail;
    s->engine = Java_dev_kroma_open_Engine_nK2Open(env, NULL, arch, dir, empty, 42, alloc_rows, s->is_w4a8 ? 0 : 40, set);
    k2_t *e = (k2_t *)(intptr_t)s->engine;
    int has_set = (*env)->GetStringLength(env, set) > 0;
    if (!e || g_abort || e->D != 3072 || e->lr < 0 || e->lr > 128 ||
        (has_set && (!e->lora || !e->lr))) goto fail;
    if (s->is_w4a8) {
        /* W5A8 weights are 74,317,824 B/block (= wbytes(nW * 7 / 6, fmt=2)), keeping engine/src untouched. */
        if (e->fmt != 2 || e->lora || e->nd || e->nb != 42 || !e->moss) goto fail;
        if (e->wb[0]) { rpcmem_free(e->wb[0]); e->wb[0] = NULL; }
        if (e->wb[1]) { rpcmem_free(e->wb[1]); e->wb[1] = NULL; }
        e->nW = (e->nW / 6) * 7;
        const size_t bb = wbytes(e->nW, e->fmt);
        if (bb != MOSS_W5A8_BYTES) goto fail;
        while (e->nres < e->nb && !g_abort) {
            uint16_t *p = (uint16_t *)core_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)bb);
            if (!p) goto fail;
            e->res[e->nres++] = p;
        }
        if (e->nres != e->nb) goto fail;
    } else if (!moss_promote_any(e)) {
        goto fail;
    }
    e->L = rows;
    s->aux = Java_dev_kroma_open_Engine_nMossAux(env, NULL, aux);
    if (!s->aux) goto fail;
    map_weights(s, e, fusion);
    if (g_abort) goto fail;
    s->v81.rows = rows;
    if (fusion) open_v81(s);
    if (s->is_w4a8) {
        if (!s->v81.handle || s->coverage != MOSS_LAYERS) goto fail;
        s->v81.mode = V81_CREW;
        s->v81.checked = MOSS_LAYERS;
        s->v81.vtcm_kb = 8192;
    }
    // Both rank-128 LoRA and baked no-LoRA Q4 models get the persistent 7+1 crew.
    s->v81.has_fast = allowFast && e->lr == 128 && e->lora && s->coverage == MOSS_LAYERS;
    s->v81.extended = s->coverage == MOSS_LAYERS && ((e->lr == 128 && e->lora) || (!e->lora && e->lr == 0));
    if (s->v81.mode == V81_CHECK) start_row_trial(s, audit, (int)cachedMode);
    save_row_state(s);
    if (g_abort) goto fail;
    jint values[] = {e->nres, e->lr, s->mapped, s->map_error, s->v81.mode, s->v81.error};
    (*env)->SetIntArrayRegion(env, info, 0, 6, values);
    return (jlong)(intptr_t)s;
fail:
    destroy(env,s); return 0;
}

JNIEXPORT void JNICALL CORE(release)(JNIEnv *env, jobject obj, jlong h) {
    if (h) destroy(env, (core_t *)(intptr_t)h);
}
JNIEXPORT jint JNICALL CORE(powerCornerNative)(JNIEnv *env, jobject obj, jlong h, jint corner) {
    (void)env; (void)obj;
    core_t *s = (core_t *)(intptr_t)h;
    if (!s || !s->v81.handle) return 0;
    return moss_power_invoke(s->v81.handle, MOSS_POWER_SET_CORNER, (uint32_t)corner);
}
JNIEXPORT jint JNICALL CORE(powerIdleNative)(JNIEnv *env, jobject obj, jlong h) {
    (void)env; (void)obj;
    core_t *s = (core_t *)(intptr_t)h;
    if (!s || !s->v81.handle) return 0;
    return moss_power_invoke(s->v81.handle, MOSS_POWER_IDLE, 0);
}
JNIEXPORT void JNICALL CORE(cancel)(JNIEnv *env, jobject obj, jboolean on) { g_abort = on; }
JNIEXPORT jint JNICALL CORE(progress)(JNIEnv *env, jobject obj, jlong h) {
    core_t *s = (core_t *)(intptr_t)h;
    return s ? __atomic_load_n(&s->completed, __ATOMIC_ACQUIRE) : 0;
}
JNIEXPORT jint JNICALL CORE(linear)(JNIEnv *env, jobject obj, jlong h, jlong off, jint n, jint k,
        jfloatArray x, jint m, jfloatArray out) {
    core_t *s = (core_t *)(intptr_t)h;
    if (!s || off < 0 || (off & 1) || m <= 0 || (m & 31) || m > MOSS_MAX_ROWS ||
        !((n == 3072 && k == 128) || (n == 128 && k == 3072)) ||
        (*env)->GetArrayLength(env,x) != m*k || (*env)->GetArrayLength(env,out) != m*n) return -1;
    return Java_dev_kroma_open_Engine_nK2Linear(env, NULL, s->engine,s->aux,off,n,k,x,m,out);
}

// The first projection uses nK2Linear to pack the weights and size its RPC
// buffers. Subsequent 512x512 projections can use the same buffers directly.
enum { VIDEO_ROWS = 32 * 32, VIDEO_CHANNELS = 128, VIDEO_TOKENS = VIDEO_ROWS * VIDEO_CHANNELS };
static const uint16_t *video_weights(core_t *s, jlong off, int n, int k) {
    if (!s || !s->engine || !s->aux || s->is_w4a8 || g_abort) return NULL;
    const k2_t *e = (const k2_t *)(intptr_t)s->engine;
    const maux_t *aux = (const maux_t *)(intptr_t)s->aux;
    if (e->fmt != 2 || !g_klx || !g_kly || g_klxn < (size_t)VIDEO_ROWS * k ||
        g_klyn < (size_t)VIDEO_ROWS * n) return NULL;
    for (int i = 0; i < g_klwn; ++i) {
        const klw_t *w = &g_klw[i];
        if (w->map == aux->map && w->woff == off && w->N == n && w->K == k) return w->w;
    }
    return NULL;
}

static int video_project(core_t *s, const uint16_t *w, int n, int k) {
    const k2_t *e = (const k2_t *)(intptr_t)s->engine;
    return kblock_lin(e->h, w, n * k, g_klx, VIDEO_ROWS * k, e->scr, 0,
                      g_kly, VIDEO_ROWS * n, VIDEO_ROWS, k, n, 0);
}

JNIEXPORT jboolean JNICALL CORE(videoInput)(JNIEnv *env, jobject obj, jlong h, jlong off, jobject seq,
        jfloatArray tokens, jfloatArray bias, jfloatArray text, jint count) {
    core_t *s = (core_t *)(intptr_t)h;
    const uint16_t *w = video_weights(s, off, MOSS_D, VIDEO_CHANNELS);
    if (!w || !seq || !tokens || !text || count < 0 || count > MOSS_MAX_ROWS - VIDEO_ROWS ||
        (*env)->GetArrayLength(env, tokens) != VIDEO_TOKENS || (*env)->GetArrayLength(env, text) < count * MOSS_D ||
        (bias && (*env)->GetArrayLength(env, bias) != MOSS_D)) return JNI_FALSE;
    const jlong capacity = (*env)->GetDirectBufferCapacity(env, seq);
    float *data = (*env)->GetDirectBufferAddress(env, seq);
    const int used = (VIDEO_ROWS + count) * MOSS_D;
    if (!data || capacity < used || capacity > MOSS_MAX_ROWS * MOSS_D) return JNI_FALSE;
    (*env)->GetFloatArrayRegion(env, tokens, 0, VIDEO_TOKENS, data);
    to_act(data, VIDEO_ROWS, VIDEO_CHANNELS, VIDEO_CHANNELS, VIDEO_CHANNELS, (__fp16 *)g_klx);
    if (video_project(s, w, MOSS_D, VIDEO_CHANNELS)) return JNI_FALSE;
    from_act((const __fp16 *)g_kly, VIDEO_ROWS, MOSS_D, data);
    float b[MOSS_D];
    if (bias) (*env)->GetFloatArrayRegion(env, bias, 0, MOSS_D, b);
    if (!moss_bias(data, VIDEO_ROWS, bias ? b : NULL)) return JNI_FALSE;
    if (count) (*env)->GetFloatArrayRegion(env, text, 0, count * MOSS_D, data + VIDEO_ROWS * MOSS_D);
    memset(data + used, 0, (size_t)(capacity - used) * sizeof(float));
    return JNI_TRUE;
}

typedef struct {
    const float *seq, *norm, *mod;
    int first, end;
} video_head_job;

static void *video_head_part(void *arg) {
    const video_head_job *job = arg;
    // Work on two rows at a time. The sequence stays intact for fallback,
    // and each pair goes directly to its final position in a 32-row HMX tile.
    float pair[2 * MOSS_D];
    act_job_t pack = { .fs = pair, .K = MOSS_D, .ld = MOSS_D, .kvalid = MOSS_D, .scale = 1.f, .t1 = 2 };
    for (int r = job->first; r < job->end; r += 2) {
        memcpy(pair, job->seq + r * MOSS_D, sizeof(pair));
        moss_head(pair, 2, job->norm, job->mod);
        pack.hd = (__fp16 *)g_klx + (r / 32) * 32 * MOSS_D + (r % 32) * 32;
        to_act_job(&pack);
    }
    return NULL;
}

JNIEXPORT jboolean JNICALL CORE(videoHead)(JNIEnv *env, jobject obj, jlong h, jlong off, jobject seq,
        jfloatArray norm, jfloatArray mod, jfloatArray tokens) {
    core_t *s = (core_t *)(intptr_t)h;
    const uint16_t *w = video_weights(s, off, VIDEO_CHANNELS, MOSS_D);
    if (!w || !seq || !tokens || !norm || !mod || (*env)->GetArrayLength(env, tokens) != VIDEO_TOKENS ||
        (*env)->GetArrayLength(env, norm) != MOSS_D || (*env)->GetArrayLength(env, mod) != 2 * MOSS_D ||
        (*env)->GetDirectBufferCapacity(env, seq) < VIDEO_ROWS * MOSS_D) return JNI_FALSE;
    float *data = (*env)->GetDirectBufferAddress(env, seq);
    if (!data) return JNI_FALSE;
    float weight[MOSS_D], modulation[2 * MOSS_D];
    (*env)->GetFloatArrayRegion(env, norm, 0, MOSS_D, weight);
    (*env)->GetFloatArrayRegion(env, mod, 0, 2 * MOSS_D, modulation);
    pthread_t threads[ACT_T];
    video_head_job jobs[ACT_T];
    int started[ACT_T];
    for (int i = 0; i < ACT_T; ++i) {
        jobs[i] = (video_head_job){data, weight, modulation, i * VIDEO_ROWS / ACT_T, (i + 1) * VIDEO_ROWS / ACT_T};
        started[i] = i && !pthread_create(&threads[i], NULL, video_head_part, &jobs[i]);
        if (i && !started[i]) video_head_part(&jobs[i]);
    }
    video_head_part(&jobs[0]);
    for (int i = 1; i < ACT_T; ++i) if (started[i]) pthread_join(threads[i], NULL);
    if (video_project(s, w, VIDEO_CHANNELS, MOSS_D) || !moss_finite(g_kly, VIDEO_TOKENS)) return JNI_FALSE;
    from_act((const __fp16 *)g_kly, VIDEO_ROWS, VIDEO_CHANNELS, data);
    (*env)->SetFloatArrayRegion(env, tokens, 0, VIDEO_TOKENS, data);
    return JNI_TRUE;
}

JNIEXPORT void JNICALL CORE(unmap)(JNIEnv *env, jobject obj, jlong h, jboolean partial, jint pixels) {
    (void)env; (void)obj;
    core_t *s = (core_t *)(intptr_t)h;
    if (!s) return;
    // The fused 512 decoder needs ~273 MiB of IO and ~54 MiB of weights.
    // A fully mapped standalone Q4 fits alongside it in the 3000 MiB window.
    // Resident.auxiliary forces a full unmap before retrying a failed decode.
    if (!partial) s->vae_unmap_required = 1;
    if (partial && !s->vae_unmap_required && s->v81.handle && s->mapped == MOSS_LAYERS &&
        s->bytes == 2u * MOSS_Q4_WORDS && s->max_rows == MOSS_REUSE_ROWS && pixels == 512 * 512)
        return;
    int keep = 0;
    if (partial && s->bytes > 0) {
        /* Adaptive DSP VA budget for VAE decode: ~360 MiB fixed + 1152 B/pixel (IO + DSP scratch).
         * Keeps up to 1750 MiB (24-28 layers) at 512x512, and ~15 layers at 1024x1024 to avoid retry. */
        const uint64_t px = pixels > 0 ? (uint64_t)pixels : (512ULL * 512ULL);
        const uint64_t vae_need = (360ULL << 20) + px * 1152ULL;
        const uint64_t budget = 2600ULL << 20;
        uint64_t keep_bytes = budget > vae_need ? budget - vae_need : 0;
        if (keep_bytes > PARTIAL_KEEP_BYTES) keep_bytes = PARTIAL_KEEP_BYTES;
        keep = (int)(keep_bytes / s->bytes);
        if (keep > PARTIAL_KEEP_MAX) keep = PARTIAL_KEEP_MAX;
    }
    unmap_weights(s, keep);
}
JNIEXPORT jint JNICALL CORE(step)(JNIEnv *env, jobject obj, jlong h, jobject seq, jobject tv,
        jobject cs, jobject sn, jint valid, jint rows, jboolean audit, jint cachedMode, jlongArray stats) {
    core_t *s = (core_t *)(intptr_t)h;
    if (!s || !moss_rows(rows) || rows > s->max_rows || valid < 64 || valid > rows ||
        (*env)->GetArrayLength(env,stats) < 36 ||
        (*env)->GetDirectBufferCapacity(env,seq) < moss_x_words(rows) || (*env)->GetDirectBufferCapacity(env,tv) < 6*3072 ||
        (*env)->GetDirectBufferCapacity(env,cs) < rows*64 || (*env)->GetDirectBufferCapacity(env,sn) < rows*64) return -1;
    k2_t *e = (k2_t *)(intptr_t)s->engine;
    if (!e) return V81_SHAPE;
    const int fused = s->v81.handle != 0;
    const int max_cap = moss_map_count(aligned_bytes(wbytes(e->nW, e->fmt) + e->lbytes));
    const int want_cap = (s->map_cap > 0 && s->map_cap < max_cap) ? s->map_cap : max_cap;
    const uint64_t want_mask = moss_map_mask(want_cap, fused);
    if ((s->mapped_mask & want_mask) != want_mask && !g_abort) map_weights(s, e, fused);
    switch_rows(s, e, rows, audit ? 1 : 0, (int)cachedMode);
    int reads = 0;
    for (int i = 0; i < 42; ++i) reads += !e->res_ok[i];
    moss_batch *b = &s->v81;
    b->replay = 0;
    reset_step(s);
    int started = b->mode;
    running = s;
    int err = Java_dev_kroma_open_Engine_nK2Step(env,NULL,s->engine,seq,tv,cs,sn,valid,rows,0,0);
    if (!s->is_w4a8 && moss_retry(err, b->mode, g_abort, (*env)->ExceptionCheck(env))) {
        // K2 copies the result to the caller's seq only on success. Discard
        // the entire in-place workspace and replay from that original input.
        b->stage = b->mode;
        stock_only(b, err);
        b->replay = 1;
        reset_step(s);
        err = Java_dev_kroma_open_Engine_nK2Step(env,NULL,s->engine,seq,tv,cs,sn,valid,rows,0,0);
    }
    running = NULL;
    if (g_abort) return -99;
    if (err) return err;
    if (!moss_step_valid(s->layers, s->calls, s->batches, s->limit, s->dsp_us)) return -1;
    for (int i = 0; i < 42; ++i) if (!e->res_ok[i] || (e->lora && !e->res_lora_ok[i])) return -1;
    if (b->mode == V81_CHECK) {
        int choice = moss_choose(b);
        if (choice) {
            b->mode = choice;
            if (!b->audit_left) free_trial(b);
        }
        else stock_only(b, b->limit ? V81_SLOW : V81_NO_GROUP);
    } else if (b->paired) {
        if (b->paired_layers != b->limit) stock_only(b, V81_BAD_REPLY);
        else if (--b->audit_left == 0) free_trial(b);
    }
    save_row_state(s);
    jlong values[36] = {s->dsp_us, s->rpc_us, reads, s->calls, s->mapped, s->mapped_gap_us,
        s->batches, started, b->mode, b->error, b->checked, b->stage, b->replay, b->vtcm_kb,
        b->ref_us, b->single_us, b->plain_us, b->tuned_us};
    for (int j = 1; j < MOSS_OPS; ++j) values[17+j] = s->ops[j];
    values[30] = b->pipe_us;
    values[31] = b->paired_layers;
    values[32] = b->paired_ref_us;
    values[33] = b->paired_trial_us;
    values[34] = b->crew_us;
    values[35] = b->fast_us ? b->fast_us : b->dma_us;
    (*env)->SetLongArrayRegion(env,stats,0,36,values);
    return 0;
}

/* Private v81 VAE decoder (libmoss_skel_v81.so Method 5: persistent 7+1 crew + OPT_HMXG).
 * Reuses session, statically mapped weights, and 512x512 scratch buffers across images, with 4-thread pixel unpack. */
static remote_handle64 g_vh;
static int g_vdec_power_corner;
static char g_vdir[600];
static uint16_t *g_vw, *g_vx, *g_vs, *g_vy;
static float *g_vpr;
static long g_vsw, g_vsp;
static size_t g_vnx, g_vns, g_vny;
static int g_vw_fd = -1, g_vw_mapped = 0;
static size_t g_vw_map_bytes = 0;
static int (*g_vunmap)(int, int, void *, size_t);

JNIEXPORT jint JNICALL CORE(vdecPowerNative)(JNIEnv *env, jobject obj, jint corner) {
    (void)env; (void)obj;
    if (corner < MOSS_CORNER_BURST || corner > MOSS_CORNER_SUSTAINED) return KIPC_EBAD;
    g_vdec_power_corner = corner;
    return g_vh ? moss_power_invoke(g_vh, MOSS_POWER_SET_CORNER, (uint32_t)corner) : 0;
}
JNIEXPORT jint JNICALL CORE(vdecIdleNative)(JNIEnv *env, jobject obj) {
    (void)env; (void)obj;
    return g_vh ? moss_power_invoke(g_vh, MOSS_POWER_IDLE, 0) : 0;
}

static void v81_vw_unmap(void) {
    if (g_vw_mapped && g_vunmap && g_vw) {
        g_vunmap(CDSP_DOMAIN_ID, g_vw_fd, g_vw, g_vw_map_bytes);
    }
    g_vw_mapped = 0;
    g_vw_fd = -1;
    g_vw_map_bytes = 0;
}

static void v81_vdec_free_io(void) {
    if (g_vx) { rpcmem_free(g_vx); g_vx = NULL; }
    if (g_vs) { rpcmem_free(g_vs); g_vs = NULL; }
    if (g_vy) { rpcmem_free(g_vy); g_vy = NULL; }
    g_vnx = g_vns = g_vny = 0;
}

static void v81_vdec_drop(void) {
    v81_vdec_free_io();
    v81_vw_unmap();
    if (g_vw) { rpcmem_free(g_vw); g_vw = NULL; }
    if (g_vpr) { rpcmem_free(g_vpr); g_vpr = NULL; }
    g_vsw = g_vsp = 0;
    g_vdir[0] = '\0';
    if (g_vh) { kblock_close(g_vh); g_vh = 0; }
}

typedef struct { const __fp16 *o; jint *px; int r0, r1, PW, PWD; } vpx_t;
static void *vpx_part(void *a_) {
    const vpx_t *a = (const vpx_t *)a_;
    const __fp16 *o = a->o;
    jint *px = a->px;
    const int PW = a->PW, PWD = a->PWD;
#if defined(__aarch64__)
    const float32x4_t v_m1 = vdupq_n_f32(-1.f), v_p1 = vdupq_n_f32(1.f);
    const float32x4_t v_1275 = vdupq_n_f32(127.5f), v_half = vdupq_n_f32(0.5f);
#endif
    for (int r = a->r0; r < a->r1; r++) {
        const size_t row_i = (size_t)r * PWD;
        const size_t row_px = (size_t)r * PW;
        int q = 0;
#if defined(__aarch64__)
        for (; q + 1 < PW; q += 2) {
            const size_t i = row_i + (size_t)q;
            const size_t b = (i >> 5) * 2048 + 32 * (i & 30);
            float32x4_t f0 = vcvt_f32_f16(vld1_f16(o + b));
            float32x4_t f1 = vcvt_f32_f16(vld1_f16(o + b + 4));
            f0 = vminq_f32(vmaxq_f32(f0, v_m1), v_p1);
            f1 = vminq_f32(vmaxq_f32(f1, v_m1), v_p1);
            uint32x4_t u0 = vcvtq_u32_f32(vfmaq_f32(v_half, vaddq_f32(f0, v_p1), v_1275));
            uint32x4_t u1 = vcvtq_u32_f32(vfmaq_f32(v_half, vaddq_f32(f1, v_p1), v_1275));
            px[row_px + q]     = (jint)(0xFF000000u | (vgetq_lane_u32(u0, 0) << 16) | (vgetq_lane_u32(u0, 2) << 8) | vgetq_lane_u32(u1, 0));
            px[row_px + q + 1] = (jint)(0xFF000000u | (vgetq_lane_u32(u0, 1) << 16) | (vgetq_lane_u32(u0, 3) << 8) | vgetq_lane_u32(u1, 1));
        }
#endif
        for (; q < PW; q++) {
            const size_t i = row_i + (size_t)q;
            const size_t b = (i >> 5) * 2 * 1024 + 32 * (i & 30) + (i & 1);
            uint32_t v = 0xFF;
            for (int c = 0; c < 3; c++) {
                float f = (float)o[b + 2 * c];
                f = f < -1.f ? -1.f : f > 1.f ? 1.f : f;
                v = (v << 8) | (uint32_t)((f + 1.f) * 127.5f + 0.5f);
            }
            px[row_px + q] = (jint)v;
        }
    }
    return NULL;
}

JNIEXPORT void JNICALL CORE(vdecDropNative)(JNIEnv *env, jobject obj) {
    (void)env; (void)obj;
    v81_vdec_drop();
}

/* Fused single-pass BN denormalize + 2x2 unpatchify + HMX activation layout conversion for MOSS latent [128 x gh x gw]. */
static void *vlat_part(void *a_) {
    moss_vlat_pack_part((const moss_vlat_job *)a_);
    return NULL;
}

static int v81_vdec_prepare(const char *dir, int H, int W, uint16_t **ox, uint16_t **os, uint16_t **oy,
                            size_t *onx, size_t *ons, size_t *ony, int *okeep) {
    char self[512] = "";
    Dl_info di;
    if (dladdr((void *)v81_vdec_prepare, &di) && di.dli_fname) {
        snprintf(self, sizeof(self), "%s", di.dli_fname);
        snprintf(self, sizeof(self), "%s", dirname(self));
    }
    char path[1024];
    snprintf(path, sizeof(path), "%s;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/vendor/dsp", self);
    setenv("ADSP_LIBRARY_PATH", path, 1);

    int err = 0;
    if (!g_vh) {
        struct remote_rpc_control_unsigned_module um = { CDSP_DOMAIN_ID, 1 };
        err = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, (void *)&um, sizeof(um));
        if (!err) err = kblock_open(MOSS_URI CDSP_DOMAIN, &g_vh);
    }
    if (!err && g_vh) err = moss_power_invoke(g_vh, MOSS_POWER_SET_CORNER, (uint32_t)g_vdec_power_corner);
    const int wd = (W + 31) & ~31, PH = 8 * H, PW = 8 * W, PWD = (PW + 31) & ~31;
    const size_t part = (size_t)PH * PWD * 192;
    const size_t nS = 2 * part + part / 2, nY = (size_t)PH * PWD * 64, nX = (size_t)H * wd * 32;
    char fn[1024];
    long sw = 0, sp = 0;
    FILE *f;
    snprintf(fn, sizeof(fn), "%s/vdec.w", dir);
    if ((f = fopen(fn, "rb"))) { fseek(f, 0, SEEK_END); sw = ftell(f); fclose(f); }
    snprintf(fn, sizeof(fn), "%s/vdec.prm", dir);
    if ((f = fopen(fn, "rb"))) { fseek(f, 0, SEEK_END); sp = ftell(f); fclose(f); }
    if (!err && (sw <= 0 || sp <= 0)) err = -2;
    if (!err && !(g_vw && strcmp(g_vdir, dir) == 0 && g_vsw == sw && g_vsp == sp)) {
        v81_vw_unmap();
        if (g_vw) { rpcmem_free(g_vw); g_vw = NULL; }
        if (g_vpr) { rpcmem_free(g_vpr); g_vpr = NULL; }
        g_vsw = g_vsp = 0;
        g_vw = core_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)sw);
        g_vpr = (float *)core_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)sp);
        if (!g_vw || !g_vpr) err = -3;
        else if (readf(dir, "vdec.w", g_vw, (size_t)sw) || readf(dir, "vdec.prm", g_vpr, (size_t)sp)) err = -2;
        else {
            g_vsw = sw; g_vsp = sp; snprintf(g_vdir, sizeof(g_vdir), "%s", dir);
        }
    }
    if (!err && g_vw && !g_vw_mapped && g_vsw > 0) {
        int (*to_fd)(void *) = dlsym(RTLD_DEFAULT, "rpcmem_to_fd");
        int (*fmap)(int, int, void *, int, size_t, int) = dlsym(RTLD_DEFAULT, "fastrpc_mmap");
        g_vunmap = dlsym(RTLD_DEFAULT, "fastrpc_munmap");
        if (to_fd && fmap && g_vunmap) {
            int fd = to_fd(g_vw);
            size_t mbytes = aligned_bytes((size_t)g_vsw);
            if (fd >= 0 && fmap(CDSP_DOMAIN_ID, fd, g_vw, 0, mbytes, 0) == 0) {
                g_vw_fd = fd; g_vw_map_bytes = mbytes; g_vw_mapped = 1;
            }
        }
    }
    const int keep_io = moss_vdec_keep_io(PH, PW);
    uint16_t *x = NULL, *s = NULL, *y = NULL;
    if (!err) {
        if (g_vx && g_vs && g_vy && moss_vdec_can_reuse_io(keep_io, g_vnx, g_vns, g_vny, nX, nS, nY)) {
            x = g_vx; s = g_vs; y = g_vy;
        } else {
            // Drop a smaller retained buffer before either growing it or allocating a large one.
            // This avoids holding both the 512/768 cache and a full-resolution decode set at once.
            v81_vdec_free_io();
            x = core_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)(nX * 2));
            s = core_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)(nS * 2));
            y = core_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)(nY * 2));
            if (!x || !s || !y) err = -3;
            else if (keep_io) { g_vx = x; g_vs = s; g_vy = y; g_vnx = nX; g_vns = nS; g_vny = nY; }
        }
    }
    *ox = x; *os = s; *oy = y; *onx = nX; *ons = nS; *ony = nY; *okeep = keep_io;
    return err;
}

static void v81_vdec_unpack_pixels(JNIEnv *env, const uint16_t *y, int PH, int PW, int PWD, jintArray jpx) {
    jint *px = (*env)->GetIntArrayElements(env, jpx, NULL);
    const __fp16 *o = (const __fp16 *)y;
    enum { VPX_NT = 4 };
    pthread_t th[VPX_NT];
    vpx_t jb[VPX_NT];
    int started[VPX_NT] = {0};
    for (int k = 0; k < VPX_NT; k++) {
        jb[k] = (vpx_t){ o, px, PH * k / VPX_NT, PH * (k + 1) / VPX_NT, PW, PWD };
        if (k > 0) started[k] = (pthread_create(&th[k], NULL, vpx_part, &jb[k]) == 0);
    }
    vpx_part(&jb[0]);
    for (int k = 1; k < VPX_NT; k++) {
        if (started[k]) pthread_join(th[k], NULL);
        else vpx_part(&jb[k]);
    }
    (*env)->ReleaseIntArrayElements(env, jpx, px, 0);
}

JNIEXPORT jint JNICALL CORE(vdecNative)(JNIEnv *env, jobject obj, jstring jdir, jfloatArray jz,
        jint H, jint W, jint qw, jintArray jpx, jintArray jtimes) {
    (void)obj;
    if (g_abort || !jdir || !jz || !jpx || !jtimes || H <= 0 || W <= 0 ||
        (*env)->GetArrayLength(env, jtimes) < 32) return -1;
    const char *dir = (*env)->GetStringUTFChars(env, jdir, NULL);
    if (!dir) return -1;
    uint16_t *x = NULL, *s = NULL, *y = NULL;
    size_t nX = 0, nS = 0, nY = 0;
    int keep_io = 0;
    int err = v81_vdec_prepare(dir, H, W, &x, &s, &y, &nX, &nS, &nY, &keep_io);
    const int wd = (W + 31) & ~31, PH = 8 * H, PW = 8 * W, PWD = (PW + 31) & ~31;
    if (!err) {
        float *zc = (float *)calloc(nX, sizeof(float));
        if (!zc) { err = -3; }
        else {
            jfloat *z = (*env)->GetFloatArrayElements(env, jz, NULL);
            const int chs = qw ? 16 : 32;
            for (int c = 0; c < chs; c++)
                for (int r = 0; r < H; r++)
                    for (int q = 0; q < W; q++)
                        zc[((size_t)r * wd + q) * 32 + c] = z[((size_t)c * H + r) * W + q];
            (*env)->ReleaseFloatArrayElements(env, jz, z, JNI_ABORT);
            to_act(zc, H * wd, 32, 32, 32, (__fp16 *)x);
            free(zc);
            uint32_t t[32] = { 0 };
            err = moss_vdec_invoke(g_vh, g_vw, (int)(g_vsw / 2), g_vpr, (int)(g_vsp / 4),
                                   x, (int)nX, s, (int)nS, y, (int)nY,
                                   H, wd, W, 0, (qw ? (1 << 24) : 0) | 21, t, 32);
            (*env)->SetIntArrayRegion(env, jtimes, 0, 32, (const jint *)t);
        }
    }
    if (!err) v81_vdec_unpack_pixels(env, y, PH, PW, PWD, jpx);
    if (!keep_io) {
        if (x) rpcmem_free(x);
        if (s) rpcmem_free(s);
        if (y) rpcmem_free(y);
    }
    if (err) v81_vdec_drop();
    (*env)->ReleaseStringUTFChars(env, jdir, dir);
    return err;
}

JNIEXPORT jint JNICALL CORE(vdecLatentNative)(JNIEnv *env, jobject obj, jstring jdir,
        jfloatArray jx0, jfloatArray jmean, jfloatArray jstd, jint gh, jint gw,
        jintArray jpx, jintArray jtimes) {
    (void)obj;
    if (g_abort || !jdir || !jx0 || !jmean || !jstd || !jpx || !jtimes || gh <= 0 || gw <= 0 ||
        (*env)->GetArrayLength(env, jmean) < 128 || (*env)->GetArrayLength(env, jstd) < 128 ||
        (*env)->GetArrayLength(env, jx0) < 128 * gh * gw ||
        (*env)->GetArrayLength(env, jtimes) < 32) return -1;
    const char *dir = (*env)->GetStringUTFChars(env, jdir, NULL);
    if (!dir) return -1;
    const int H = 2 * gh, W = 2 * gw;
    const int wd = (W + 31) & ~31, PH = 8 * H, PW = 8 * W, PWD = (PW + 31) & ~31;
    uint16_t *x = NULL, *s = NULL, *y = NULL;
    size_t nX = 0, nS = 0, nY = 0;
    int keep_io = 0;
    int err = v81_vdec_prepare(dir, H, W, &x, &s, &y, &nX, &nS, &nY, &keep_io);
    if (!err) {
        if (wd > W) memset(x, 0, nX * 2);
        jfloat *x0 = (*env)->GetFloatArrayElements(env, jx0, NULL);
        jfloat *mean = (*env)->GetFloatArrayElements(env, jmean, NULL);
        jfloat *std = (*env)->GetFloatArrayElements(env, jstd, NULL);
        if (!x0 || !mean || !std) {
            err = -3;
        } else {
            enum { VLAT_NT = 4 };
            pthread_t th[VLAT_NT];
            moss_vlat_job jb[VLAT_NT];
            int started[VLAT_NT] = {0};
            for (int k = 0; k < VLAT_NT; k++) {
                jb[k] = (moss_vlat_job){ x0, mean, std, (__fp16 *)x, gh, gw, wd, gh * k / VLAT_NT, gh * (k + 1) / VLAT_NT };
                if (k > 0 && gh >= VLAT_NT) started[k] = (pthread_create(&th[k], NULL, vlat_part, &jb[k]) == 0);
            }
            vlat_part(&jb[0]);
            for (int k = 1; k < VLAT_NT; k++) {
                if (started[k]) pthread_join(th[k], NULL);
                else vlat_part(&jb[k]);
            }
        }
        if (x0) (*env)->ReleaseFloatArrayElements(env, jx0, x0, JNI_ABORT);
        if (mean) (*env)->ReleaseFloatArrayElements(env, jmean, mean, JNI_ABORT);
        if (std) (*env)->ReleaseFloatArrayElements(env, jstd, std, JNI_ABORT);
        if (!err) {
            uint32_t t[32] = { 0 };
            err = moss_vdec_invoke(g_vh, g_vw, (int)(g_vsw / 2), g_vpr, (int)(g_vsp / 4),
                                   x, (int)nX, s, (int)nS, y, (int)nY,
                                   H, wd, W, 0, 21, t, 32);
            (*env)->SetIntArrayRegion(env, jtimes, 0, 32, (const jint *)t);
        }
    }
    if (!err) v81_vdec_unpack_pixels(env, y, PH, PW, PWD, jpx);
    if (!keep_io) {
        if (x) rpcmem_free(x);
        if (s) rpcmem_free(s);
        if (y) rpcmem_free(y);
    }
    if (err) v81_vdec_drop();
    (*env)->ReleaseStringUTFChars(env, jdir, dir);
    return err;
}
