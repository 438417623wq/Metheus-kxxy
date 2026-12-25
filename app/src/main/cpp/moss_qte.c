// Standalone MOSS QTE (Qwen3.5-9B) accelerator (libmossqte.so).
// Independent from release libkengine.so: keeps a reusable DSP session,
// persistent worker/IO threads, preloaded .f32 parameters, NEON host ops,
// bounded host-RAM layer caching, causal prefix caching, multi-prompt batching,
// and persistent-session text refiner without touching DSP 32-bit budgets.
#include <android/log.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <jni.h>
#include <libgen.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include "kblock.h"
#include "../dsp/moss_rpc.h"
#include "moss_qte_math.h"
#include "moss_w5a8.h"

#define QLOG(...) __android_log_print(ANDROID_LOG_INFO, "mossqte", __VA_ARGS__)

enum {
    QTE_LIN_LAYERS = 24,
    QTE_ATTN_LAYERS = 8,
    QTE_PFX_MAX_T = 256,
    QTE_MAX_BATCH = 8
};

static volatile int g_abort = 0;
static volatile int g_prewarm_abort = 0;

static inline int aborted(void) { return g_abort || g_prewarm_abort; }

static int64_t micros(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (int64_t)t.tv_sec * 1000000LL + t.tv_nsec / 1000LL;
}

static size_t aligned16k(size_t n) { return (n + 16383) & ~(size_t)16383; }

static void *qte_ralloc(size_t bytes) {
    if (!bytes || bytes > (size_t)INT32_MAX - 16383) return NULL;
    return rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)aligned16k(bytes));
}

static int fmt_of_dir(const char *dir) {
    char p[640], b[12] = {0};
    snprintf(p, sizeof(p), "%s/format.txt", dir);
    FILE *f = fopen(p, "r");
    if (!f) return 0;
    size_t n = fread(b, 1, sizeof(b) - 1, f);
    fclose(f);
    (void)n;
    return !strncmp(b, "q8", 2) ? 1 : !strncmp(b, "q4", 2) ? 2 :
           !strncmp(b, "i8w5", 4) || !strncmp(b, "w5a8", 4) ? 4 : !strncmp(b, "i8", 2) ? 3 : 0;
}

static size_t qte_wbytes_mat(size_t n, int fmt) {
    return fmt == 4 ? moss_w5_bytes(n) : fmt == 1 || fmt == 3 ? n + n / 16 : fmt == 2 ? n / 2 + n / 16 : n * 2;
}

static inline const uint16_t *wph(const uint16_t *base, size_t n, int fmt) {
    return (const uint16_t *)((const uint8_t *)base + qte_wbytes_mat(n, fmt));
}

static size_t qte_layer_wbytes(int i, int fmt) {
    const size_t in = (size_t)QTE_D * (QTE_KIND_LIN(i) ? QTE_IN_L : QTE_IN_A);
    return qte_wbytes_mat(in, fmt) + qte_wbytes_mat((size_t)QTE_D * QTE_D, fmt) +
           3 * qte_wbytes_mat((size_t)QTE_D * QTE_F, fmt);
}

static size_t qte_layer_fbytes(int i) {
    return (size_t)(2 * QTE_D + (QTE_KIND_LIN(i) ? (2 * QTE_LK * QTE_LD + QTE_LV * QTE_LD) * 4 + 2 * QTE_LV + QTE_LD : 2 * QTE_HD)) * 4;
}

static int read_all_fd_range(int fd, void *buf, size_t bytes, off_t base_off) {
    uint8_t *p = (uint8_t *)buf;
    size_t off = 0;
    while (off < bytes) {
        ssize_t r = pread(fd, p + off, bytes - off, base_off + (off_t)off);
        if (r <= 0) return -1;
        off += (size_t)r;
    }
    return 0;
}

static int read_all_fd(int fd, void *buf, size_t bytes) {
    return read_all_fd_range(fd, buf, bytes, 0);
}

/* 4-thread parallel pread / memcpy for 120-230 MiB QTE weight layers (saturates UFS 4.x & LPDDR5X). */
enum { QTE_IO_PARTS = 4 };
typedef struct {
    int fd;
    const uint8_t *src;
    uint8_t *dst;
    off_t off;
    size_t bytes;
    int err;
} io_part_t;

static void *io_part_fn(void *a_) {
    io_part_t *p = (io_part_t *)a_;
    if (p->bytes == 0) { p->err = 0; return NULL; }
    if (p->src) {
        memcpy(p->dst, p->src, p->bytes);
        p->err = 0;
    } else {
        p->err = read_all_fd_range(p->fd, p->dst, p->bytes, p->off);
    }
    return NULL;
}

static int parallel_read_or_copy(int fd, const uint8_t *src, uint8_t *dst, size_t bytes) {
    if (bytes < (4u << 20)) {
        if (src) { memcpy(dst, src, bytes); return 0; }
        return read_all_fd(fd, dst, bytes);
    }
    io_part_t pt[QTE_IO_PARTS];
    pthread_t th[QTE_IO_PARTS];
    int started[QTE_IO_PARTS] = {0};
    const size_t chunk = ((bytes / QTE_IO_PARTS) + 4095u) & ~(size_t)4095u;
    for (int k = 0; k < QTE_IO_PARTS; k++) {
        const size_t o = (size_t)k * chunk;
        const size_t n = o >= bytes ? 0 : (bytes - o < chunk ? bytes - o : chunk);
        pt[k] = (io_part_t){ fd, src ? src + o : NULL, dst + o, (off_t)o, n, 0 };
        if (k > 0 && n > 0) started[k] = (pthread_create(&th[k], NULL, io_part_fn, &pt[k]) == 0);
    }
    io_part_fn(&pt[0]);
    for (int k = 1; k < QTE_IO_PARTS; k++) {
        if (started[k]) pthread_join(th[k], NULL);
        else if (pt[k].bytes > 0) io_part_fn(&pt[k]);
    }
    for (int k = 0; k < QTE_IO_PARTS; k++) if (pt[k].err) return -2;
    return 0;
}

static int read_file_exact(const char *dir, const char *name, void *buf, size_t bytes) {
    char p[640];
    snprintf(p, sizeof(p), "%s/%s", dir, name);
    int fd = open(p, O_RDONLY);
    if (fd < 0) return -1;
    int err = read_all_fd(fd, buf, bytes);
    close(fd);
    return err;
}

static int qte_write_all(int fd, const void *buf, size_t bytes) {
    const uint8_t *p = (const uint8_t *)buf;
    while (bytes) {
        ssize_t n = write(fd, p, bytes);
        if (n <= 0) return -1;
        p += (size_t)n; bytes -= (size_t)n;
    }
    return 0;
}

static int qte_copy_or_link(const char *src, const char *dst) {
    unlink(dst);
    if (link(src, dst) == 0) return 0;
    int in = open(src, O_RDONLY), out = open(dst, O_CREAT | O_TRUNC | O_WRONLY, 0600);
    if (in < 0 || out < 0) { if (in >= 0) close(in); if (out >= 0) close(out); unlink(dst); return -1; }
    uint8_t buf[1 << 20]; int err = 0;
    for (;;) {
        ssize_t n = read(in, buf, sizeof(buf));
        if (n == 0) break;
        if (n < 0 || qte_write_all(out, buf, (size_t)n)) { err = -1; break; }
    }
    if (close(in) || close(out)) err = -1;
    if (err) unlink(dst);
    return err;
}

static void qte_deq_quant_mat(const uint8_t *src, size_t n, int fmt, __fp16 *dst) {
    const size_t blocks = n / 1024;
    if (fmt == 2) {
        const __fp16 *sc = (const __fp16 *)(src + n / 2);
        for (size_t b = 0; b < blocks; b++) for (int e = 0; e < 1024; e++) {
            const int k = e / 256, i = e % 256;
            const uint8_t v = src[b * 512 + (size_t)k * 128 + (size_t)(i & 127)];
            const int q = (i < 128 ? (v & 15) : (v >> 4)) - 8;
            dst[b * 1024 + (size_t)e] = (__fp16)((float)sc[b * 32 + (size_t)(e & 63) / 2] * (float)q);
        }
    } else {
        const __fp16 *sc = (const __fp16 *)(src + n);
        const int8_t *q = (const int8_t *)src;
        for (size_t b = 0; b < blocks; b++) for (int e = 0; e < 1024; e++)
            dst[b * 1024 + (size_t)e] = (__fp16)((float)sc[b * 32 + (size_t)(e & 63) / 2] * (float)q[b * 1024 + (size_t)e]);
    }
}

typedef struct { const __fp16 *src; uint8_t *dst; size_t n; int K; size_t g0, g1; int err; } qte_w5_job_t;
static void *qte_w5_job(void *arg) {
    qte_w5_job_t *j = (qte_w5_job_t *)arg;
    j->err = moss_w5_quant_range(j->src, j->dst, j->n, j->K, j->g0, j->g1, NULL);
    return NULL;
}

static int qte_quant_w5_mat(const uint8_t *src, size_t n, int fmt, int K, int N, uint8_t *dst) {
    if (K <= 0 || (K & 31) || N <= 0 || (N & 63) || (size_t)K * (size_t)N != n) return -1;
    __fp16 *f16 = (__fp16 *)malloc(n * sizeof(__fp16));
    if (!f16) return -1;
    qte_deq_quant_mat(src, n, fmt, f16);
    enum { NT = 6 };
    qte_w5_job_t jobs[NT]; pthread_t threads[NT]; int started[NT] = {0};
    const size_t groups = (size_t)N / 64;
    for (int i = 0; i < NT; i++) {
        jobs[i] = (qte_w5_job_t){ f16, dst, n, K, groups * (size_t)i / NT, groups * (size_t)(i + 1) / NT, 0 };
        if (i && jobs[i].g1 > jobs[i].g0) started[i] = pthread_create(&threads[i], NULL, qte_w5_job, &jobs[i]) == 0;
    }
    qte_w5_job(&jobs[0]);
    for (int i = 1; i < NT; i++) {
        if (started[i]) pthread_join(threads[i], NULL);
        else if (jobs[i].g1 > jobs[i].g0) qte_w5_job(&jobs[i]);
    }
    free(f16);
    for (int i = 0; i < NT; ++i) if (jobs[i].err) return -1;
    return 0;
}

/* Exact HMX 32x32 activation layout conversion (parity with kengine.c), sliceable by even row range. */
static void to_act_range(const float *src, int t0, int t1, int K, __fp16 *dst) {
    const int nb = K / 32;
#if defined(__aarch64__)
    for (int t = t0; t < t1; t += 2) {
        const int tile = t >> 5, r = t & 31;
        __fp16 *tbase = dst + (size_t)tile * nb * 1024 + 32 * r;
        const float *s0 = src + (size_t)t * K, *s1 = s0 + K;
        for (int cb = 0; cb < nb; cb++) {
            const int c0 = cb * 32;
            __fp16 *d = tbase + (size_t)cb * 1024;
            for (int cc = 0; cc < 32; cc += 4) {
                float32x4_t e4 = vld1q_f32(s0 + c0 + cc);
                float32x4_t o4 = vld1q_f32(s1 + c0 + cc);
                uint16x4x2_t z = vzip_u16(vreinterpret_u16_f16(vcvt_f16_f32(e4)),
                                          vreinterpret_u16_f16(vcvt_f16_f32(o4)));
                vst1q_u16((uint16_t *)(d + 2 * cc), vcombine_u16(z.val[0], z.val[1]));
            }
        }
    }
#else
    for (int t = t0; t < t1; t++) {
        const int tile = t >> 5, r = t & 31;
        __fp16 *row = dst + (size_t)tile * nb * 1024 + 32 * (r & ~1) + (r & 1);
        for (int c = 0; c < K; c++)
            row[(c >> 5) * 1024 + 2 * (c & 31)] = (__fp16)src[(size_t)t * K + c];
    }
#endif
}

static void from_act_range(const __fp16 *src, int t0, int t1, int N, float *dst) {
    const int nb = N / 32;
#if defined(__aarch64__)
    for (int t = t0; t < t1; t += 2) {
        const int tile = t >> 5, r = t & 31;
        const __fp16 *tbase = src + (size_t)tile * nb * 1024 + 32 * r;
        float *d0 = dst + (size_t)t * N, *d1 = d0 + N;
        for (int cb = 0; cb < nb; cb++) {
            const int c0 = cb * 32;
            const __fp16 *s = tbase + (size_t)cb * 1024;
            for (int cc = 0; cc < 32; cc += 4) {
                uint16x8_t v = vld1q_u16((const uint16_t *)(s + 2 * cc));
                uint16x4x2_t u = vuzp_u16(vget_low_u16(v), vget_high_u16(v));
                vst1q_f32(d0 + c0 + cc, vcvt_f32_f16(vreinterpret_f16_u16(u.val[0])));
                vst1q_f32(d1 + c0 + cc, vcvt_f32_f16(vreinterpret_f16_u16(u.val[1])));
            }
        }
    }
#else
    for (int t = t0; t < t1; t++) {
        const int tile = t >> 5, r = t & 31;
        const __fp16 *row = src + (size_t)tile * nb * 1024 + 32 * (r & ~1) + (r & 1);
        for (int c = 0; c < N; c++)
            dst[(size_t)t * N + c] = (float)row[(c >> 5) * 1024 + 2 * (c & 31)];
    }
#endif
}

static void to_act_range_pad(const float *src, int t0, int t1, int valid, int K, __fp16 *dst) {
    const int nb = K / 32;
#if defined(__aarch64__)
    const float32x4_t vzero = vdupq_n_f32(0.f);
    for (int t = t0; t < t1; t += 2) {
        const int tile = t >> 5, r = t & 31;
        __fp16 *tbase = dst + (size_t)tile * nb * 1024 + 32 * r;
        if (t >= valid) {
            for (int cb = 0; cb < nb; cb++) memset(tbase + (size_t)cb * 1024, 0, 128);
            continue;
        }
        const float *s0 = src + (size_t)t * K;
        const float *s1 = (t + 1 < valid) ? (s0 + K) : NULL;
        for (int cb = 0; cb < nb; cb++) {
            const int c0 = cb * 32;
            __fp16 *d = tbase + (size_t)cb * 1024;
            for (int cc = 0; cc < 32; cc += 4) {
                float32x4_t e4 = vld1q_f32(s0 + c0 + cc);
                float32x4_t o4 = s1 ? vld1q_f32(s1 + c0 + cc) : vzero;
                uint16x4x2_t z = vzip_u16(vreinterpret_u16_f16(vcvt_f16_f32(e4)),
                                          vreinterpret_u16_f16(vcvt_f16_f32(o4)));
                vst1q_u16((uint16_t *)(d + 2 * cc), vcombine_u16(z.val[0], z.val[1]));
            }
        }
    }
#else
    for (int t = t0; t < t1; t++) {
        const int tile = t >> 5, r = t & 31;
        __fp16 *row = dst + (size_t)tile * nb * 1024 + 32 * (r & ~1) + (r & 1);
        if (t < valid) {
            for (int c = 0; c < K; c++)
                row[(c >> 5) * 1024 + 2 * (c & 31)] = (__fp16)src[(size_t)t * K + c];
        } else {
            for (int c = 0; c < K; c++)
                row[(c >> 5) * 1024 + 2 * (c & 31)] = (__fp16)0.f;
        }
    }
#endif
}

static void from_act_bias_range(const __fp16 *src, int t0, int t1, int valid, int N,
                                const float *bias, float *dst, int accum) {
    const int nb = N / 32;
#if defined(__aarch64__)
    for (int t = t0; t < t1; t += 2) {
        if (t >= valid) break;
        const int tile = t >> 5, r = t & 31;
        const __fp16 *tbase = src + (size_t)tile * nb * 1024 + 32 * r;
        float *d0 = dst + (size_t)t * N;
        float *d1 = (t + 1 < valid) ? (d0 + N) : NULL;
        for (int cb = 0; cb < nb; cb++) {
            const int c0 = cb * 32;
            const __fp16 *s = tbase + (size_t)cb * 1024;
            for (int cc = 0; cc < 32; cc += 4) {
                uint16x8_t v = vld1q_u16((const uint16_t *)(s + 2 * cc));
                uint16x4x2_t u = vuzp_u16(vget_low_u16(v), vget_high_u16(v));
                float32x4_t e4 = vcvt_f32_f16(vreinterpret_f16_u16(u.val[0]));
                float32x4_t o4 = vcvt_f32_f16(vreinterpret_f16_u16(u.val[1]));
                if (bias) {
                    float32x4_t vb = vld1q_f32(bias + c0 + cc);
                    e4 = vaddq_f32(e4, vb);
                    o4 = vaddq_f32(o4, vb);
                }
                if (accum) {
                    e4 = vaddq_f32(e4, vld1q_f32(d0 + c0 + cc));
                    if (d1) o4 = vaddq_f32(o4, vld1q_f32(d1 + c0 + cc));
                }
                vst1q_f32(d0 + c0 + cc, e4);
                if (d1) vst1q_f32(d1 + c0 + cc, o4);
            }
        }
    }
#else
    for (int t = t0; t < t1 && t < valid; t++) {
        const int tile = t >> 5, r = t & 31;
        const __fp16 *row = src + (size_t)tile * nb * 1024 + 32 * (r & ~1) + (r & 1);
        float *dt = dst + (size_t)t * N;
        for (int c = 0; c < N; c++) {
            float v = (float)row[(c >> 5) * 1024 + 2 * (c & 31)];
            if (bias) v += bias[c];
            if (accum) dt[c] += v; else dt[c] = v;
        }
    }
#endif
}

static void to_act_fast(const float *src, int M, int K, __fp16 *dst) {
    to_act_range(src, 0, M, K, dst);
}

static void from_act_fast(const __fp16 *src, int M, int N, float *dst) {
    from_act_range(src, 0, M, N, dst);
}

/* Persistent 8-thread worker pool with dynamic work stealing for heterogeneous CPU cores. */
enum {
    POOL_NT = 8,
    TASK_GDN_PRE = 1,
    TASK_GDN_FUSED = 2,
    TASK_ATTN = 3,
    TASK_REFINE_ATTN = 4,
    TASK_REPACK_W = 5,
    TASK_TO_ACT = 6,
    TASK_FROM_ACT = 7,
    TASK_RMS_TO_ACT = 8,
    TASK_REFINE_SITU = 9,
    TASK_TO_ACT_PAD = 10,
    TASK_FROM_ACT_BIAS = 11,
    TASK_REFINE_QKV_ROPE = 12
};

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv_go, cv_done;
    pthread_t th[POOL_NT];
    int stop, gen, done_cnt, task, started;
    int next_item;
    float *scratch;
    size_t scratch_stride;
    const float *q, *k, *v, *g, *be, *gt, *y, *cw, *dtb, *alog, *nw;
    const float *conv_prev, *init_S, *k_pfx, *v_pfx;
    float *save_S;
    float *mq, *mk, *mv, *mg, *mbe, *o;
    int T, P, save_t;
    /* Weight repack & parallel layout/RMS/situ/bias/rope task fields */
    const uint16_t *w_src;
    uint16_t *w_dst;
    int w_N, w_K, act_M, act_valid, act_accum;
    const float *act_fsrc;
    const float *bias_f;
    float *act_fdst;
    size_t situ_n;
} gdn_pool_t;

typedef struct { gdn_pool_t *p; int idx; } pool_arg_t;

static void *gdn_worker(void *a_) {
    pool_arg_t *a = (pool_arg_t *)a_;
    gdn_pool_t *p = a->p;
    const int idx = a->idx;
    free(a);
    int my_gen = 0;
    for (;;) {
        pthread_mutex_lock(&p->mu);
        while (!p->stop && p->gen == my_gen) pthread_cond_wait(&p->cv_go, &p->mu);
        if (p->stop) { pthread_mutex_unlock(&p->mu); break; }
        my_gen = p->gen;
        const int task = p->task;
        const float *q = p->q, *k = p->k, *v = p->v, *g = p->g, *be = p->be, *gt = p->gt;
        const float *y = p->y, *cw = p->cw, *dtb = p->dtb, *alog = p->alog, *nw = p->nw;
        const float *conv_prev = p->conv_prev, *init_S = p->init_S, *k_pfx = p->k_pfx, *v_pfx = p->v_pfx;
        float *save_S = p->save_S;
        float *mq = p->mq, *mk = p->mk, *mv = p->mv, *mg = p->mg, *mbe = p->mbe, *o = p->o;
        const int T = p->T, P = p->P, save_t = p->save_t;
        const uint16_t *w_src = p->w_src;
        uint16_t *w_dst = p->w_dst;
        const int w_N = p->w_N, w_K = p->w_K, act_M = p->act_M, act_valid = p->act_valid, act_accum = p->act_accum;
        const float *act_fsrc = p->act_fsrc, *bias_f = p->bias_f;
        float *act_fdst = p->act_fdst;
        const size_t situ_n = p->situ_n;
        float *scratch = p->scratch + (size_t)idx * p->scratch_stride;
        pthread_mutex_unlock(&p->mu);

        if (task == TASK_GDN_PRE) {
            qte_gdn_pre_slice_ctx(y, conv_prev, cw, dtb, alog, mq, mk, mv, mg, mbe, T, idx, POOL_NT);
        } else if (task == TASK_GDN_FUSED) {
            const size_t s_floats = (size_t)QTE_LD * QTE_LD;
            for (;;) {
                int h = __atomic_fetch_add(&p->next_item, 1, __ATOMIC_RELAXED);
                if (h >= QTE_LV) break;
                const float *inS = init_S ? init_S + (size_t)h * s_floats : NULL;
                float *svS = save_S ? save_S + (size_t)h * s_floats : NULL;
                qte_gdn_head_fused_ctx(q, k, v, g, be, y, nw, o, T, h, scratch, inS, svS, save_t);
            }
        } else if (task == TASK_ATTN) {
            for (;;) {
                int hh = __atomic_fetch_add(&p->next_item, 1, __ATOMIC_RELAXED);
                if (hh >= QTE_H) break;
                qte_attn_head_ctx(q, k, v, gt, k_pfx, v_pfx, P, o, T, hh, scratch);
            }
        } else if (task == TASK_REFINE_ATTN) {
            for (;;) {
                int hh = __atomic_fetch_add(&p->next_item, 1, __ATOMIC_RELAXED);
                if (hh >= REFINE_H) break;
                qte_refine_attn_head(q, k, v, o, T, hh, scratch);
            }
        } else if (task == TASK_REPACK_W) {
            const int n_blocks = w_N / 32;
            const int k_blocks = w_K / 32;
            for (;;) {
                int nb = __atomic_fetch_add(&p->next_item, 1, __ATOMIC_RELAXED);
                if (nb >= n_blocks) break;
                const int n0 = nb * 32;
                for (int kb = 0; kb < k_blocks; kb++) {
                    const int k0 = kb * 32;
                    uint16_t *dst_blk = w_dst + ((size_t)nb * k_blocks + kb) * 1024;
                    for (int n = 0; n < 32; n++) {
                        const uint16_t *sr = w_src + (size_t)(n0 + n) * w_K + k0;
                        uint16_t *dr = dst_blk + n * 2;
                        for (int kk = 0; kk < 32; kk += 2) {
                            dr[(size_t)(kk >> 1) * 64 + 0] = sr[kk];
                            dr[(size_t)(kk >> 1) * 64 + 1] = sr[kk + 1];
                        }
                    }
                }
            }
        } else if (task == TASK_TO_ACT) {
            const int pairs = act_M / 2;
            const int t0 = (pairs * idx / POOL_NT) * 2;
            const int t1 = (pairs * (idx + 1) / POOL_NT) * 2;
            if (t1 > t0) to_act_range(act_fsrc, t0, t1, w_K, (__fp16 *)w_dst);
        } else if (task == TASK_FROM_ACT) {
            const int pairs = act_M / 2;
            const int t0 = (pairs * idx / POOL_NT) * 2;
            const int t1 = (pairs * (idx + 1) / POOL_NT) * 2;
            if (t1 > t0) from_act_range((const __fp16 *)w_src, t0, t1, w_N, act_fdst);
        } else if (task == TASK_RMS_TO_ACT) {
            const int pairs = act_M / 2;
            const int t0 = (pairs * idx / POOL_NT) * 2;
            const int t1 = (pairs * (idx + 1) / POOL_NT) * 2;
            for (int t = t0; t < t1; t++) {
                float *dst_row = act_fdst + (size_t)t * w_K;
                if (t < act_valid) qte_rms(act_fsrc + (size_t)t * w_K, dst_row, w_K, nw);
                else memset(dst_row, 0, (size_t)w_K * sizeof(float));
            }
            if (t1 > t0) to_act_range(act_fdst, t0, t1, w_K, (__fp16 *)w_dst);
        } else if (task == TASK_REFINE_SITU) {
            const size_t i0 = (situ_n * (size_t)idx / POOL_NT) & ~(size_t)3u;
            const size_t i1 = (idx + 1 == POOL_NT) ? situ_n : ((situ_n * (size_t)(idx + 1) / POOL_NT) & ~(size_t)3u);
            size_t i = i0;
#if defined(__aarch64__)
            for (; i + 4 <= i1; i += 4) {
                vst1q_f32(act_fdst + i, qte_vsitu(vld1q_f32(act_fdst + i), vld1q_f32(act_fsrc + i)));
            }
#endif
            for (; i < i1; i++) act_fdst[i] = qte_situ(act_fdst[i], act_fsrc[i]);
        } else if (task == TASK_TO_ACT_PAD) {
            const int pairs = act_M / 2;
            const int t0 = (pairs * idx / POOL_NT) * 2;
            const int t1 = (pairs * (idx + 1) / POOL_NT) * 2;
            if (t1 > t0) to_act_range_pad(act_fsrc, t0, t1, act_valid, w_K, (__fp16 *)w_dst);
        } else if (task == TASK_FROM_ACT_BIAS) {
            const int pairs = ((act_valid + 1) / 2);
            const int t0 = (pairs * idx / POOL_NT) * 2;
            const int t1 = (pairs * (idx + 1) / POOL_NT) * 2;
            if (t1 > t0) from_act_bias_range((const __fp16 *)w_src, t0, t1, act_valid, w_N, bias_f, act_fdst, act_accum);
        } else if (task == TASK_REFINE_QKV_ROPE) {
            for (;;) {
                int t = __atomic_fetch_add(&p->next_item, 1, __ATOMIC_RELAXED);
                if (t >= T) break;
                const float *qkv_t = y + (size_t)t * 3 * REFINE_D;
                float *qt = mq + (size_t)t * REFINE_D;
                float *kt = mk + (size_t)t * REFINE_D;
                float *vt = mv + (size_t)t * REFINE_D;
                memcpy(qt, qkv_t, REFINE_D * sizeof(float));
                memcpy(kt, qkv_t + REFINE_D, REFINE_D * sizeof(float));
                memcpy(vt, qkv_t + 2 * REFINE_D, REFINE_D * sizeof(float));
                const float *pht = cw + (size_t)t * 64;
                float cos_t[64], sin_t[64];
                for (int d = 0; d < 64; d++) {
                    cos_t[d] = cosf(pht[d]);
                    sin_t[d] = sinf(pht[d]);
                }
                for (int hh = 0; hh < REFINE_H; hh++) {
                    float *qh = qt + hh * REFINE_HD;
                    float *kh = kt + hh * REFINE_HD;
                    qte_rms(qh, qh, REFINE_HD, q);
                    qte_rms(kh, kh, REFINE_HD, k);
#if defined(__aarch64__)
                    for (int d = 0; d < 64; d += 4) {
                        float32x4_t vc = vld1q_f32(cos_t + d);
                        float32x4_t vs = vld1q_f32(sin_t + d);
                        float32x4_t qa = vld1q_f32(qh + d), qb = vld1q_f32(qh + d + 64);
                        vst1q_f32(qh + d, vfmsq_f32(vmulq_f32(qa, vc), qb, vs));
                        vst1q_f32(qh + d + 64, vfmaq_f32(vmulq_f32(qb, vc), qa, vs));
                        float32x4_t ka = vld1q_f32(kh + d), kb = vld1q_f32(kh + d + 64);
                        vst1q_f32(kh + d, vfmsq_f32(vmulq_f32(ka, vc), kb, vs));
                        vst1q_f32(kh + d + 64, vfmaq_f32(vmulq_f32(kb, vc), ka, vs));
                    }
#else
                    for (int d = 0; d < 64; d++) {
                        const float c = cos_t[d], sn = sin_t[d];
                        const float qa = qh[d], qb = qh[d + 64];
                        qh[d] = qa * c - qb * sn;
                        qh[d + 64] = qb * c + qa * sn;
                        const float ka = kh[d], kb = kh[d + 64];
                        kh[d] = ka * c - kb * sn;
                        kh[d + 64] = kb * c + ka * sn;
                    }
#endif
                }
            }
        }
        pthread_mutex_lock(&p->mu);
        if (++p->done_cnt == POOL_NT) pthread_cond_signal(&p->cv_done);
        pthread_mutex_unlock(&p->mu);
    }
    return NULL;
}

static void pool_destroy(gdn_pool_t *p);
static int pool_init(gdn_pool_t *p) {
    memset(p, 0, sizeof(*p));
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_go, NULL);
    pthread_cond_init(&p->cv_done, NULL);
    for (int i = 0; i < POOL_NT; i++) {
        pool_arg_t *a = (pool_arg_t *)malloc(sizeof(*a));
        if (!a) { pool_destroy(p); return -1; }
        a->p = p; a->idx = i;
        if (pthread_create(&p->th[i], NULL, gdn_worker, a) != 0) {
            free(a);
            pool_destroy(p);
            return -1;
        }
        p->started++;
    }
    return 0;
}

static void pool_dispatch(gdn_pool_t *p, int task) {
    p->task = task;
    p->next_item = 0;
    p->done_cnt = 0;
    p->gen++;
    pthread_cond_broadcast(&p->cv_go);
    while (p->done_cnt < POOL_NT) pthread_cond_wait(&p->cv_done, &p->mu);
}

static void pool_run_gdn_pre(gdn_pool_t *p, const float *y, const float *conv_prev, const float *cw,
                             const float *dtb, const float *alog,
                             float *q, float *k, float *v, float *g, float *be, int T) {
    pthread_mutex_lock(&p->mu);
    p->y = y; p->conv_prev = conv_prev; p->cw = cw; p->dtb = dtb; p->alog = alog;
    p->mq = q; p->mk = k; p->mv = v; p->mg = g; p->mbe = be; p->T = T;
    pool_dispatch(p, TASK_GDN_PRE);
    pthread_mutex_unlock(&p->mu);
}

static void pool_run_gdn_fused(gdn_pool_t *p, const float *q, const float *k, const float *v,
                               const float *g, const float *be, const float *y, const float *nw,
                               float *mix, int T, const float *init_S, float *save_S, int save_t) {
    pthread_mutex_lock(&p->mu);
    p->q = q; p->k = k; p->v = v; p->g = g; p->be = be; p->y = y; p->nw = nw; p->o = mix;
    p->T = T; p->init_S = init_S; p->save_S = save_S; p->save_t = save_t;
    pool_dispatch(p, TASK_GDN_FUSED);
    pthread_mutex_unlock(&p->mu);
}

static void pool_run_attn(gdn_pool_t *p, const float *q, const float *k, const float *v,
                          const float *gt, const float *k_pfx, const float *v_pfx, int P,
                          float *mix, int T) {
    pthread_mutex_lock(&p->mu);
    p->q = q; p->k = k; p->v = v; p->g = NULL; p->be = NULL; p->gt = gt;
    p->k_pfx = k_pfx; p->v_pfx = v_pfx; p->P = P; p->o = mix; p->T = T;
    pool_dispatch(p, TASK_ATTN);
    pthread_mutex_unlock(&p->mu);
}

static void pool_run_refine_attn(gdn_pool_t *p, const float *q, const float *k, const float *v,
                                 float *att, int T) {
    pthread_mutex_lock(&p->mu);
    p->q = q; p->k = k; p->v = v; p->o = att; p->T = T;
    pool_dispatch(p, TASK_REFINE_ATTN);
    pthread_mutex_unlock(&p->mu);
}

static void pool_run_repack_w(gdn_pool_t *p, const uint16_t *src, uint16_t *dst, int N, int K) {
    pthread_mutex_lock(&p->mu);
    p->w_src = src; p->w_dst = dst; p->w_N = N; p->w_K = K;
    pool_dispatch(p, TASK_REPACK_W);
    pthread_mutex_unlock(&p->mu);
}

static void pool_run_to_act(gdn_pool_t *p, const float *src, int M, int K, uint16_t *dst) {
    if (M < 32) { to_act_fast(src, M, K, (__fp16 *)dst); return; }
    pthread_mutex_lock(&p->mu);
    p->act_fsrc = src; p->w_dst = dst; p->act_M = M; p->w_K = K;
    pool_dispatch(p, TASK_TO_ACT);
    pthread_mutex_unlock(&p->mu);
}

static void pool_run_from_act(gdn_pool_t *p, const uint16_t *src, int M, int N, float *dst) {
    if (M < 32) { from_act_fast((const __fp16 *)src, M, N, dst); return; }
    pthread_mutex_lock(&p->mu);
    p->w_src = src; p->act_fdst = dst; p->act_M = M; p->w_N = N;
    pool_dispatch(p, TASK_FROM_ACT);
    pthread_mutex_unlock(&p->mu);
}

static void pool_run_rms_to_act(gdn_pool_t *p, const float *x, float *tmp, const float *wn,
                                int valid, int M, int K, uint16_t *dst) {
    pthread_mutex_lock(&p->mu);
    p->act_fsrc = x; p->act_fdst = tmp; p->nw = wn;
    p->act_valid = valid; p->act_M = M; p->w_K = K; p->w_dst = dst;
    pool_dispatch(p, TASK_RMS_TO_ACT);
    pthread_mutex_unlock(&p->mu);
}

static void pool_run_refine_situ(gdn_pool_t *p, float *up, const float *gate, size_t n) {
    pthread_mutex_lock(&p->mu);
    p->act_fdst = up; p->act_fsrc = gate; p->situ_n = n;
    pool_dispatch(p, TASK_REFINE_SITU);
    pthread_mutex_unlock(&p->mu);
}

static void pool_run_to_act_pad(gdn_pool_t *p, const float *src, int valid, int M, int K, uint16_t *dst) {
    pthread_mutex_lock(&p->mu);
    p->act_fsrc = src; p->w_dst = dst; p->act_valid = valid; p->act_M = M; p->w_K = K;
    pool_dispatch(p, TASK_TO_ACT_PAD);
    pthread_mutex_unlock(&p->mu);
}

static void pool_run_from_act_bias(gdn_pool_t *p, const uint16_t *src, int valid, int M, int N,
                                   const float *bias, float *dst, int accum) {
    (void)M;
    pthread_mutex_lock(&p->mu);
    p->w_src = src; p->act_fdst = dst; p->act_valid = valid; p->w_N = N;
    p->bias_f = bias; p->act_accum = accum;
    pool_dispatch(p, TASK_FROM_ACT_BIAS);
    pthread_mutex_unlock(&p->mu);
}

static void pool_run_refine_qkv_rope(gdn_pool_t *p, const float *qkv, const float *ph,
                                     const float *qn, const float *kn,
                                     float *bq, float *bk, float *bv, int T) {
    pthread_mutex_lock(&p->mu);
    p->y = qkv; p->cw = ph; p->q = qn; p->k = kn;
    p->mq = bq; p->mk = bk; p->mv = bv; p->T = T;
    pool_dispatch(p, TASK_REFINE_QKV_ROPE);
    pthread_mutex_unlock(&p->mu);
}

static void pool_destroy(gdn_pool_t *p) {
    pthread_mutex_lock(&p->mu);
    p->stop = 1;
    pthread_cond_broadcast(&p->cv_go);
    pthread_mutex_unlock(&p->mu);
    for (int i = 0; i < p->started; i++) pthread_join(p->th[i], NULL);
    pthread_mutex_destroy(&p->mu);
    pthread_cond_destroy(&p->cv_go);
    pthread_cond_destroy(&p->cv_done);
}

/* Causal prefix state cache (host RAM only, ~55-65 MiB max, zero DSP VA). */
typedef struct {
    int valid;
    int len;
    int ids[QTE_PFX_MAX_T];
    float *out;                           /* [len x QTE_D] final hidden states */
    float *gdn_S[QTE_LIN_LAYERS];         /* [QTE_LV x QTE_LD x QTE_LD] per GDN layer */
    float *conv_prev[QTE_LIN_LAYERS];     /* [3 x 8192] last 3 rows before len */
    float *attn_k[QTE_ATTN_LAYERS];       /* [len x QTE_KV x QTE_HD] per Attn layer */
    float *attn_v[QTE_ATTN_LAYERS];       /* [len x QTE_KV x QTE_HD] per Attn layer */
} qte_pfx_t;

static void pfx_clear(qte_pfx_t *c) {
    if (!c) return;
    c->valid = 0;
    c->len = 0;
    free(c->out); c->out = NULL;
    for (int i = 0; i < QTE_LIN_LAYERS; i++) {
        free(c->gdn_S[i]); c->gdn_S[i] = NULL;
        free(c->conv_prev[i]); c->conv_prev[i] = NULL;
    }
    for (int i = 0; i < QTE_ATTN_LAYERS; i++) {
        free(c->attn_k[i]); c->attn_k[i] = NULL;
        free(c->attn_v[i]); c->attn_v[i] = NULL;
    }
}

static int pfx_alloc(qte_pfx_t *c, const int *ids, int len) {
    pfx_clear(c);
    if (len < 8 || len > QTE_PFX_MAX_T) return -1;
    c->out = (float *)malloc((size_t)len * QTE_D * sizeof(float));
    if (!c->out) goto oom;
    for (int i = 0; i < QTE_LIN_LAYERS; i++) {
        c->gdn_S[i] = (float *)malloc((size_t)QTE_LV * QTE_LD * QTE_LD * sizeof(float));
        c->conv_prev[i] = (float *)calloc((size_t)3 * 8192, sizeof(float));
        if (!c->gdn_S[i] || !c->conv_prev[i]) goto oom;
    }
    for (int i = 0; i < QTE_ATTN_LAYERS; i++) {
        c->attn_k[i] = (float *)malloc((size_t)len * QTE_KV * QTE_HD * sizeof(float));
        c->attn_v[i] = (float *)malloc((size_t)len * QTE_KV * QTE_HD * sizeof(float));
        if (!c->attn_k[i] || !c->attn_v[i]) goto oom;
    }
    memcpy(c->ids, ids, (size_t)len * sizeof(int));
    c->len = len;
    return 0;
oom:
    pfx_clear(c);
    return -1;
}

/* Persistent IO prefetcher thread for streaming/host-RAM weight staging and Refiner double-buffering. */
typedef struct qte_sess_s qte_sess_t;
typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv_go, cv_done;
    pthread_t th;
    int stop, busy, req_mode, req_layer, req_slot, err;
    /* Refiner weight staging request fields (req_mode == 1) */
    int req_allow_cache, req_N, req_K;
    const uint8_t *req_aux;
    size_t req_aux_len;
    int64_t req_woff;
    uint64_t bytes_read;
    int cache_hit;
    qte_sess_t *sess;
} io_worker_t;

struct qte_sess_s {
    remote_handle64 h;
    int use_v81;
    char dir[512];
    int fmt;
    int emb_fd;
    int w_fds[QTE_L];
    size_t wl[QTE_L];
    size_t wb_bytes;
    uint16_t *wb[2];
    int wb_fds[2];
    int wb_mapped;
    int (*rpcmem_to_fd_fn)(void *);
    int (*fastrpc_map)(int, int, void *, int, size_t, int);
    int (*fastrpc_unmap)(int, int, void *, size_t);

    /* Preloaded .f32 parameters (~4 MiB total) + final norm (16 KB) + RoPE freqs. */
    float *prm[QTE_L];
    float norm_final[QTE_D];
    float inv_rot[QTE_ROT / 2];

    /* Optional host-RAM resident layers (regular malloc, zero DSP VA cost). */
    int res_max;
    int res_cap;
    int res_count;
    size_t max_layer_bytes;
    uint8_t *res[QTE_L];

    /* Reusable activation & host scratch buffers (grow-only by M/T). */
    int cap_M;
    uint16_t *act, *yo, *scr;
    float *x, *t0, *y;
    int cap_T;
    float *q, *k, *v, *g, *be, *o, *gt;

    /* Causal prefix cache + cached mmap of moss_aux.f16 + cached repacked Refiner weights. */
    qte_pfx_t pfx;
    char aux_path[640];
    void *aux_map;
    size_t aux_len;
    uint16_t *ref_w[11];
    int64_t ref_woff[11];
    size_t ref_bytes[11];

    gdn_pool_t pool;
    int pool_ok;
    io_worker_t io;
    int io_ok;
};

static int load_layer_into_slot(qte_sess_t *s, int layer, int slot, uint64_t *bytes_read, int *hit) {
    *bytes_read = 0;
    *hit = 0;
    /* Start each file once per pass, including the transition from resident
     * to streamed layers. Previously all four hints ran on every cache miss. */
    const int ahead = layer + 4;
    if (ahead < QTE_L && !s->res[ahead] && s->w_fds[ahead] >= 0) {
        posix_fadvise(s->w_fds[ahead], 0, (off_t)s->wl[ahead], POSIX_FADV_WILLNEED);
    }
    const size_t n = s->wl[layer];
    if (s->res[layer]) {
        parallel_read_or_copy(-1, s->res[layer], (uint8_t *)s->wb[slot], n);
        *hit = 1;
        return 0;
    }
    int fd = s->w_fds[layer];
    if (fd < 0) return -2;
    if (parallel_read_or_copy(fd, NULL, (uint8_t *)s->wb[slot], n) != 0) return -2;
    *bytes_read = n;
    /* Opportunistically cache into host RAM if within safe budget. */
    if (layer < s->res_cap && !s->res[layer]) {
        uint8_t *copy = (uint8_t *)malloc(n);
        if (copy) {
            parallel_read_or_copy(-1, (const uint8_t *)s->wb[slot], copy, n);
            s->res[layer] = copy;
            s->res_count++;
        } else {
            s->res_cap = layer;
        }
    }
    return 0;
}

/* Independent 4-thread FP16 HMX weight repacker for Refiner background double-buffering (zero pool contention). */
typedef struct {
    const uint16_t *src;
    uint16_t *dst;
    int nb0, nb1, k_blocks, w_K;
} repack_part_t;

static void *repack_part_fn(void *a_) {
    const repack_part_t *p = (const repack_part_t *)a_;
    const int k_blocks = p->k_blocks, w_K = p->w_K;
    for (int nb = p->nb0; nb < p->nb1; nb++) {
        const int n0 = nb * 32;
        for (int kb = 0; kb < k_blocks; kb++) {
            const int k0 = kb * 32;
            uint16_t *dst_blk = p->dst + ((size_t)nb * k_blocks + kb) * 1024;
            for (int n = 0; n < 32; n++) {
                const uint16_t *sr = p->src + (size_t)(n0 + n) * w_K + k0;
                uint16_t *dr = dst_blk + n * 2;
                for (int kk = 0; kk < 32; kk += 2) {
                    dr[(size_t)(kk >> 1) * 64 + 0] = sr[kk];
                    dr[(size_t)(kk >> 1) * 64 + 1] = sr[kk + 1];
                }
            }
        }
    }
    return NULL;
}

static void parallel_repack_w(const uint16_t *src, uint16_t *dst, int N, int K) {
    const int n_blocks = N / 32, k_blocks = K / 32;
    enum { RP_NT = 4 };
    repack_part_t pt[RP_NT];
    pthread_t th[RP_NT];
    int started[RP_NT] = {0};
    for (int k = 0; k < RP_NT; k++) {
        pt[k] = (repack_part_t){ src, dst, n_blocks * k / RP_NT, n_blocks * (k + 1) / RP_NT, k_blocks, K };
        if (k > 0 && pt[k].nb1 > pt[k].nb0) started[k] = (pthread_create(&th[k], NULL, repack_part_fn, &pt[k]) == 0);
    }
    repack_part_fn(&pt[0]);
    for (int k = 1; k < RP_NT; k++) {
        if (started[k]) pthread_join(th[k], NULL);
        else if (pt[k].nb1 > pt[k].nb0) repack_part_fn(&pt[k]);
    }
}

static int load_refine_w_into_slot(qte_sess_t *s, int ref_slot, int wb_slot, int allow_cache,
                                   const uint8_t *aux_base, size_t aux_len, int64_t woff, int N, int K) {
    const size_t wbytes = (size_t)N * K * 2;
    if (woff < 0 || (size_t)woff + wbytes > aux_len || wbytes > s->wb_bytes) return -2;
    if (allow_cache && ref_slot >= 0 && ref_slot < 11 &&
        s->ref_w[ref_slot] && s->ref_woff[ref_slot] == woff && s->ref_bytes[ref_slot] == wbytes) {
        parallel_read_or_copy(-1, (const uint8_t *)s->ref_w[ref_slot], (uint8_t *)s->wb[wb_slot], wbytes);
        return 0;
    }
    parallel_repack_w((const uint16_t *)(aux_base + woff), s->wb[wb_slot], N, K);
    if (allow_cache && ref_slot >= 0 && ref_slot < 11 && s->res_cap >= 8) {
        free(s->ref_w[ref_slot]);
        s->ref_w[ref_slot] = (uint16_t *)malloc(wbytes);
        if (s->ref_w[ref_slot]) {
            parallel_read_or_copy(-1, (const uint8_t *)s->wb[wb_slot], (uint8_t *)s->ref_w[ref_slot], wbytes);
            s->ref_woff[ref_slot] = woff;
            s->ref_bytes[ref_slot] = wbytes;
        }
    }
    return 0;
}

static void *io_thread_fn(void *a_) {
    io_worker_t *io = (io_worker_t *)a_;
    for (;;) {
        pthread_mutex_lock(&io->mu);
        while (!io->stop && !io->busy) pthread_cond_wait(&io->cv_go, &io->mu);
        if (io->stop) { pthread_mutex_unlock(&io->mu); break; }
        const int mode = io->req_mode;
        const int layer = io->req_layer;
        const int slot = io->req_slot;
        const int allow_cache = io->req_allow_cache;
        const int N = io->req_N, K = io->req_K;
        const uint8_t *aux_base = io->req_aux;
        const size_t aux_len = io->req_aux_len;
        const int64_t woff = io->req_woff;
        pthread_mutex_unlock(&io->mu);

        uint64_t br = 0;
        int hit = 0;
        int err = (mode == 1)
            ? load_refine_w_into_slot(io->sess, layer, slot, allow_cache, aux_base, aux_len, woff, N, K)
            : load_layer_into_slot(io->sess, layer, slot, &br, &hit);

        pthread_mutex_lock(&io->mu);
        io->err = err;
        io->bytes_read = br;
        io->cache_hit = hit;
        io->busy = 0;
        pthread_cond_signal(&io->cv_done);
        pthread_mutex_unlock(&io->mu);
    }
    return NULL;
}

static int io_init(io_worker_t *io, qte_sess_t *s) {
    memset(io, 0, sizeof(*io));
    io->sess = s;
    pthread_mutex_init(&io->mu, NULL);
    pthread_cond_init(&io->cv_go, NULL);
    pthread_cond_init(&io->cv_done, NULL);
    if (pthread_create(&io->th, NULL, io_thread_fn, io) == 0) return 0;
    pthread_mutex_destroy(&io->mu);
    pthread_cond_destroy(&io->cv_go);
    pthread_cond_destroy(&io->cv_done);
    return -1;
}

static void io_start(io_worker_t *io, int layer, int slot) {
    pthread_mutex_lock(&io->mu);
    io->req_mode = 0;
    io->req_layer = layer;
    io->req_slot = slot;
    io->busy = 1;
    pthread_cond_signal(&io->cv_go);
    pthread_mutex_unlock(&io->mu);
}

static void io_start_refine(io_worker_t *io, int ref_slot, int wb_slot, int allow_cache,
                            const uint8_t *aux_base, size_t aux_len, int64_t woff, int N, int K) {
    pthread_mutex_lock(&io->mu);
    io->req_mode = 1;
    io->req_layer = ref_slot;
    io->req_slot = wb_slot;
    io->req_allow_cache = allow_cache;
    io->req_aux = aux_base;
    io->req_aux_len = aux_len;
    io->req_woff = woff;
    io->req_N = N;
    io->req_K = K;
    io->busy = 1;
    pthread_cond_signal(&io->cv_go);
    pthread_mutex_unlock(&io->mu);
}

static int io_wait(io_worker_t *io, uint64_t *bytes_read, int *hit) {
    pthread_mutex_lock(&io->mu);
    while (io->busy) pthread_cond_wait(&io->cv_done, &io->mu);
    int err = io->err;
    if (bytes_read) *bytes_read += io->bytes_read;
    if (hit) *hit += io->cache_hit;
    pthread_mutex_unlock(&io->mu);
    return err;
}

static void io_destroy(io_worker_t *io) {
    pthread_mutex_lock(&io->mu);
    io->stop = 1;
    pthread_cond_signal(&io->cv_go);
    pthread_mutex_unlock(&io->mu);
    pthread_join(io->th, NULL);
    pthread_mutex_destroy(&io->mu);
    pthread_cond_destroy(&io->cv_go);
    pthread_cond_destroy(&io->cv_done);
}

static int ensure_buffers(qte_sess_t *s, int M, int T_max) {
    if (M > s->cap_M) {
        if (s->act) rpcmem_free(s->act);
        if (s->yo) rpcmem_free(s->yo);
        if (s->scr) rpcmem_free(s->scr);
        free(s->x); free(s->t0); free(s->y);
        s->act = (uint16_t *)qte_ralloc((size_t)M * QTE_IN_L * 2);
        s->yo = (uint16_t *)qte_ralloc((size_t)M * QTE_IN_L * 2);
        s->scr = (uint16_t *)qte_ralloc((size_t)M * QTE_F * 2);
        s->x = (float *)malloc((size_t)M * QTE_D * 4);
        s->t0 = (float *)malloc((size_t)M * QTE_D * 4);
        s->y = (float *)malloc((size_t)M * QTE_IN_L * 4);
        if (!s->act || !s->yo || !s->scr || !s->x || !s->t0 || !s->y) {
            s->cap_M = 0;
            return -3;
        }
        s->cap_M = M;
    }
    if (T_max > s->cap_T) {
        free(s->q); free(s->k); free(s->v); free(s->g); free(s->be);
        free(s->o); free(s->gt); free(s->pool.scratch);
        s->q = (float *)malloc((size_t)T_max * QTE_H * QTE_HD * 4);
        s->k = (float *)malloc((size_t)T_max * QTE_LK * QTE_LD * 4);
        s->v = (float *)malloc((size_t)T_max * QTE_LV * QTE_LD * 4);
        s->g = (float *)malloc((size_t)T_max * QTE_LV * 4);
        s->be = (float *)malloc((size_t)T_max * QTE_LV * 4);
        s->o = (float *)malloc((size_t)T_max * QTE_LV * QTE_LD * 4);
        s->gt = (float *)malloc((size_t)T_max * QTE_H * QTE_HD * 4);
        s->pool.scratch_stride = qte_worker_floats(T_max + QTE_PFX_MAX_T);
        s->pool.scratch = (float *)malloc(POOL_NT * s->pool.scratch_stride * sizeof(float));
        if (!s->q || !s->k || !s->v || !s->g || !s->be || !s->o || !s->gt || !s->pool.scratch) {
            s->cap_T = 0;
            return -3;
        }
        s->cap_T = T_max;
    }
    return 0;
}

static void clear_ref_cache(qte_sess_t *s) {
    if (!s) return;
    for (int i = 0; i < 11; i++) {
        free(s->ref_w[i]);
        s->ref_w[i] = NULL;
        s->ref_woff[i] = -1;
        s->ref_bytes[i] = 0;
    }
}

static void trim_resident_to(qte_sess_t *s, int keep) {
    if (!s) return;
    if (keep < 0) keep = 0;
    for (int i = keep; i < QTE_L; i++) {
        if (s->res[i]) {
            free(s->res[i]);
            s->res[i] = NULL;
            if (s->res_count > 0) s->res_count--;
        }
    }
    if (s->res_cap > keep) s->res_cap = keep;
    if (keep == 0) {
        pfx_clear(&s->pfx);
        clear_ref_cache(s);
    }
}

static void trim_resident_layers(qte_sess_t *s) {
    trim_resident_to(s, 0);
}

static void close_aux_map(qte_sess_t *s) {
    clear_ref_cache(s);
    if (s->aux_map && s->aux_map != MAP_FAILED) {
        munmap(s->aux_map, s->aux_len);
    }
    s->aux_map = NULL;
    s->aux_len = 0;
    s->aux_path[0] = '\0';
}

static void qte_unmap_wb(qte_sess_t *s) {
    if (!s || !s->wb_mapped || !s->fastrpc_unmap) return;
    for (int i = 0; i < s->wb_mapped; i++) {
        s->fastrpc_unmap(CDSP_DOMAIN_ID, s->wb_fds[i], s->wb[i], s->wb_bytes);
    }
    s->wb_mapped = 0;
}

static void qte_map_wb(qte_sess_t *s) {
    if (!s || s->wb_mapped || !s->rpcmem_to_fd_fn || !s->fastrpc_map || !s->fastrpc_unmap) return;
    for (int i = 0; i < 2; i++) {
        int fd = s->rpcmem_to_fd_fn(s->wb[i]);
        if (fd >= 0 && s->fastrpc_map(CDSP_DOMAIN_ID, fd, s->wb[i], 0, s->wb_bytes, 0) == 0) {
            s->wb_fds[s->wb_mapped++] = fd;
        } else break;
    }
}

// The encoder and refiner share two streaming buffers. Between prompts they
// contain no state, so drawing can borrow their RAM without losing the session.
static void release_weight_buffers(qte_sess_t *s) {
    qte_unmap_wb(s);
    for (int i = 0; i < 2; ++i) {
        if (s->wb[i]) rpcmem_free(s->wb[i]);
        s->wb[i] = NULL;
    }
}

static int prepare_weight_buffers(qte_sess_t *s) {
    if (!s->wb[0]) {
        for (int i = 0; i < 2; ++i) {
            s->wb[i] = qte_ralloc(s->wb_bytes);
            if (!s->wb[i]) {
                release_weight_buffers(s);
                return -3;
            }
        }
    }
    qte_map_wb(s);
    return 0;
}

static void sess_destroy(qte_sess_t *s) {
    if (!s) return;
    if (s->io_ok) io_destroy(&s->io);
    if (s->pool_ok) pool_destroy(&s->pool);
    trim_resident_layers(s);
    pfx_clear(&s->pfx);
    close_aux_map(s);
    release_weight_buffers(s);
    if (s->act) rpcmem_free(s->act);
    if (s->yo) rpcmem_free(s->yo);
    if (s->scr) rpcmem_free(s->scr);
    free(s->x); free(s->t0); free(s->y);
    free(s->q); free(s->k); free(s->v); free(s->g); free(s->be);
    free(s->o); free(s->gt); free(s->pool.scratch);
    for (int i = 0; i < QTE_L; i++) {
        free(s->prm[i]);
        if (s->w_fds[i] >= 0) close(s->w_fds[i]);
    }
    if (s->emb_fd >= 0) close(s->emb_fd);
    if (s->h) kblock_close(s->h);
    free(s);
}

#define MQTE(name) Java_dev_kroma_open_MossQte_##name

/* One-time optional Q8/Q4 -> W5A8 conversion. Common tensors are hard-linked
 * when possible; only the per-layer matrices need additional storage. */
JNIEXPORT jint JNICALL MQTE(bakeW5A8Native)(JNIEnv *env, jobject obj, jstring jsrc, jstring jdst) {
    (void)obj;
    if (!jsrc || !jdst) return -1;
    const char *src = (*env)->GetStringUTFChars(env, jsrc, NULL);
    const char *dst = (*env)->GetStringUTFChars(env, jdst, NULL);
    if (!src || !dst) {
        if (src) (*env)->ReleaseStringUTFChars(env, jsrc, src);
        if (dst) (*env)->ReleaseStringUTFChars(env, jdst, dst);
        return -1;
    }
    int err = 0;
    const int fmt = fmt_of_dir(src);
    if (fmt != 1 && fmt != 2) { err = -2; goto done; }
    if (mkdir(dst, 0700) && errno != EEXIST) { err = -3; goto done; }
    char path[768], out_path[768], tmp_path[768], name[64];
    snprintf(path, sizeof(path), "%s/format.txt", dst); unlink(path);
    for (int i = 0; i < QTE_L && !err; i++) {
        snprintf(name, sizeof(name), "qte_l%d.f32", i);
        snprintf(path, sizeof(path), "%s/%s", src, name);
        snprintf(out_path, sizeof(out_path), "%s/%s", dst, name);
        if (qte_copy_or_link(path, out_path)) { err = -4; break; }

        snprintf(name, sizeof(name), "qte_l%d.w", i);
        snprintf(path, sizeof(path), "%s/%s", src, name);
        snprintf(out_path, sizeof(out_path), "%s/%s", dst, name);
        snprintf(tmp_path, sizeof(tmp_path), "%s/%s.tmp", dst, name);
        int in_fd = open(path, O_RDONLY), out_fd = open(tmp_path, O_CREAT | O_TRUNC | O_WRONLY, 0600);
        if (in_fd < 0 || out_fd < 0) { if (in_fd >= 0) close(in_fd); if (out_fd >= 0) close(out_fd); err = -5; break; }
        struct stat st;
        if (fstat(in_fd, &st) || st.st_size != (off_t)qte_layer_wbytes(i, fmt)) err = -6;
        uint8_t *mapped = !err ? (uint8_t *)mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, in_fd, 0) : MAP_FAILED;
        if (!err && mapped == MAP_FAILED) err = -7;
        const int nin = QTE_KIND_LIN(i) ? QTE_IN_L : QTE_IN_A;
        /* Matrices 0..3 have K=QTE_D (4096); matrices 4..7 (mlp.down quarters) have K=QTE_F/4 (3072), N=QTE_D (4096). */
        const int mat_k[8] = { QTE_D, QTE_D, QTE_D, QTE_D, QTE_F / 4, QTE_F / 4, QTE_F / 4, QTE_F / 4 };
        const int mat_n[8] = { nin, QTE_D, QTE_F, QTE_F, QTE_D, QTE_D, QTE_D, QTE_D };
        size_t in_off = 0, out_off = 0;
        for (int m = 0; m < 8 && !err; m++) {
            const size_t n = (size_t)mat_k[m] * (size_t)mat_n[m];
            const size_t src_bytes = qte_wbytes_mat(n, fmt), dst_bytes = qte_wbytes_mat(n, 4);
            uint8_t *packed = (uint8_t *)malloc(dst_bytes);
            if (!packed || in_off > (size_t)st.st_size || src_bytes > (size_t)st.st_size - in_off ||
                qte_quant_w5_mat(mapped + in_off, n, fmt, mat_k[m], mat_n[m], packed) || qte_write_all(out_fd, packed, dst_bytes)) err = -8;
            free(packed);
            in_off += src_bytes; out_off += dst_bytes;
        }
        if (!err && (in_off != (size_t)st.st_size || out_off != qte_layer_wbytes(i, 4) || fsync(out_fd))) err = -9;
        if (mapped != MAP_FAILED) munmap(mapped, (size_t)st.st_size);
        if (close(in_fd) || close(out_fd)) err = -10;
        if (!err && rename(tmp_path, out_path)) err = -11;
        if (err) unlink(tmp_path);
    }
    if (!err) {
        const char *common[] = { "qte_emb.bf16", "qte_norm.f32", "qte.json" };
        for (size_t i = 0; i < sizeof(common) / sizeof(common[0]); i++) {
            snprintf(path, sizeof(path), "%s/%s", src, common[i]);
            snprintf(out_path, sizeof(out_path), "%s/%s", dst, common[i]);
            if (qte_copy_or_link(path, out_path) && i < 2) { err = -12; break; }
        }
    }
    if (!err) {
        snprintf(tmp_path, sizeof(tmp_path), "%s/format.txt.tmp", dst);
        snprintf(out_path, sizeof(out_path), "%s/format.txt", dst);
        int fd = open(tmp_path, O_CREAT | O_TRUNC | O_WRONLY, 0600);
        if (fd < 0) err = -13;
        else {
            if (qte_write_all(fd, "w5a8v2\n", 7) || fsync(fd)) err = -13;
            if (close(fd)) err = -13;
            if (!err && rename(tmp_path, out_path)) err = -13;
        }
        if (err) unlink(tmp_path);
    }
done:
    (*env)->ReleaseStringUTFChars(env, jsrc, src);
    (*env)->ReleaseStringUTFChars(env, jdst, dst);
    return err;
}

JNIEXPORT jlong JNICALL MQTE(create)(
        JNIEnv *env, jobject obj, jstring jarch, jstring jdir,
        jint maxResident, jlong availMb, jintArray jinfo) {
    (void)obj;
    if (aborted() || !jarch || !jdir || (*env)->GetArrayLength(env, jinfo) < 4) return 0;
    const char *arch = (*env)->GetStringUTFChars(env, jarch, NULL);
    const char *dir = (*env)->GetStringUTFChars(env, jdir, NULL);
    qte_sess_t *s = (qte_sess_t *)calloc(1, sizeof(*s));
    if (!s) goto fail_str;
    s->emb_fd = -1;
    for (int i = 0; i < QTE_L; i++) s->w_fds[i] = -1;
    snprintf(s->dir, sizeof(s->dir), "%s", dir);
    s->fmt = fmt_of_dir(dir);

    /* Configure DSP search path identically to Engine.nQteOpen. */
    char self[512] = "";
    Dl_info di;
    if (dladdr((void *)MQTE(create), &di) && di.dli_fname) {
        snprintf(self, sizeof(self), "%s", di.dli_fname);
        snprintf(self, sizeof(self), "%s", dirname(self));
    }
    char path[1024];
    snprintf(path, sizeof(path), "%s;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/vendor/dsp", self);
    setenv("ADSP_LIBRARY_PATH", path, 1);

    struct remote_rpc_control_unsigned_module um = {CDSP_DOMAIN_ID, 1};
    int err = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, (void *)&um, sizeof(um));
    /* Prefer private libmoss_skel_v81.so (DEQJ=6 + persistent 7+1 crew + INT8 HMX) for v81 Q4/i8 QTE. */
    if (!err && (s->fmt == 2 || s->fmt == 3 || s->fmt == 4) && !strcmp(arch, "v81")) {
        if (kblock_open(MOSS_URI CDSP_DOMAIN, &s->h) == 0 && s->h) {
            s->use_v81 = 1;
        } else {
            s->h = 0;
            s->use_v81 = 0;
        }
    }
    if (!err && !s->h) {
        char uri[256];
        snprintf(uri, sizeof(uri), "file:///libkengine_skel_%s.so?kblock_skel_handle_invoke&_modver=1.0&_idlver=1.0.0%s",
                 arch, CDSP_DOMAIN);
        err = kblock_open(uri, &s->h);
    }
    if (err || !s->h) { QLOG("kblock_open failed 0x%x", err); goto fail; }
    for (int j = 0; j < QTE_ROT / 2; j++) s->inv_rot[j] = 1.f / powf(10000000.f, (float)(2 * j) / QTE_ROT);

    size_t mx = 0;
    for (int i = 0; i < QTE_L; i++) {
        s->wl[i] = qte_layer_wbytes(i, s->fmt);
        if (s->wl[i] > mx) mx = s->wl[i];
    }
    s->wb_bytes = aligned16k(mx);

    /* Optional static FastRPC map of the 2 streaming buffers (best-effort, unmapped before DiT). */
    s->rpcmem_to_fd_fn = (int (*)(void *))dlsym(RTLD_DEFAULT, "rpcmem_to_fd");
    s->fastrpc_map = (int (*)(int, int, void *, int, size_t, int))dlsym(RTLD_DEFAULT, "fastrpc_mmap");
    s->fastrpc_unmap = (int (*)(int, int, void *, size_t))dlsym(RTLD_DEFAULT, "fastrpc_munmap");
    if (prepare_weight_buffers(s)) goto fail;

    /* Preload all 32 .f32 norm/conv files (~4 MiB) + final norm + open weight fds. */
    char embp[640];
    snprintf(embp, sizeof(embp), "%s/qte_emb.bf16", dir);
    s->emb_fd = open(embp, O_RDONLY);
    if (s->emb_fd < 0) goto fail;
    if (read_file_exact(dir, "qte_norm.f32", s->norm_final, QTE_D * 4) != 0) goto fail;

    for (int i = 0; i < QTE_L; i++) {
        char name[64];
        snprintf(name, sizeof(name), "qte_l%d.f32", i);
        const size_t fb = qte_layer_fbytes(i);
        s->prm[i] = (float *)malloc(fb);
        if (!s->prm[i] || read_file_exact(dir, name, s->prm[i], fb) != 0) goto fail;
        char wp[640];
        snprintf(wp, sizeof(wp), "%s/qte_l%d.w", dir, i);
        s->w_fds[i] = open(wp, O_RDONLY);
        if (s->w_fds[i] < 0) goto fail;
    }

    if (pool_init(&s->pool) != 0) goto fail;
    s->pool_ok = 1;
    if (io_init(&s->io, s) != 0) goto fail;
    s->io_ok = 1;

    /* Reserve headroom for Android + VAE (1800 MiB for compact Q4, 2400 MiB for Q8/i8). */
    const long reserve_mb = (s->fmt == 2) ? 1800L : 2400L;
    s->res_max = (int)maxResident;
    s->max_layer_bytes = mx;
    s->res_cap = moss_qte_resident_layers((long)availMb, reserve_mb, mx, s->res_max);

    jint info[4] = {s->fmt, s->res_cap, s->wb_mapped, s->use_v81};
    (*env)->SetIntArrayRegion(env, jinfo, 0, 4, info);
    (*env)->ReleaseStringUTFChars(env, jarch, arch);
    (*env)->ReleaseStringUTFChars(env, jdir, dir);
    return (jlong)(intptr_t)s;

fail:
    sess_destroy(s);
fail_str:
    (*env)->ReleaseStringUTFChars(env, jarch, arch);
    (*env)->ReleaseStringUTFChars(env, jdir, dir);
    return 0;
}

static inline int qte_dsp_lin(qte_sess_t *s, const uint16_t *w, int wlen,
                              const uint16_t *x, int xlen, uint16_t *scr, int scrlen,
                              uint16_t *y, int ylen, int m, int k, int n, int flags) {
    if (s->use_v81) {
        return moss_lin_invoke(s->h, w, wlen, x, xlen, scr, scrlen, y, ylen, m, k, n, flags);
    }
    return kblock_lin(s->h, w, wlen, x, xlen, scr, scrlen, y, ylen, m, k, n, flags);
}

/* Unified single-prompt (with optional prefix cache) & multi-prompt batch QTE encoder. */
static int qte_run_batch(qte_sess_t *s, const int *ids, const int *lens, int B, int prefixHint,
                         float *out_buf, jlong *stats_out, long availMb) {
    if (B <= 0 || B > QTE_MAX_BATCH) return -4;

    /* Dynamically adapt host-RAM layer cache cap based on live MemAvailable. */
    if (availMb > 0) {
        const long reserve_mb = (s->fmt == 2) ? 1800L : 2400L;
        if (availMb < 2000) {
            trim_resident_layers(s);
        } else if (availMb < reserve_mb) {
            trim_resident_to(s, s->res_count / 2);
            pfx_clear(&s->pfx);
        } else {
            int want = moss_qte_resident_layers(availMb, reserve_mb, s->max_layer_bytes, s->res_max);
            if (want > s->res_cap) s->res_cap = want;
        }
    }

    int use_pfx = 0;
    int save_pfx = 0;
    int pfx_P = 0;
    int run_lens[QTE_MAX_BATCH];
    int run_offs[QTE_MAX_BATCH];
    int id_offs[QTE_MAX_BATCH];
    int out_offs[QTE_MAX_BATCH];
    int total_run = 0;
    int max_run = 0;

    if (B == 1) {
        const int T = lens[0];
        if (T <= 0) return -4;
        if (prefixHint >= 0 && s->pfx.valid && s->pfx.len >= 8 && s->pfx.len < T &&
            memcmp(ids, s->pfx.ids, (size_t)s->pfx.len * sizeof(int)) == 0) {
            use_pfx = 1;
            pfx_P = s->pfx.len;
        } else if (prefixHint >= 8 && prefixHint < T && prefixHint <= QTE_PFX_MAX_T &&
                   (availMb <= 0 || availMb >= 3000)) {
            if (pfx_alloc(&s->pfx, ids, prefixHint) == 0) {
                save_pfx = 1;
                pfx_P = prefixHint;
            }
        }
        run_offs[0] = 0;
        run_lens[0] = use_pfx ? (T - pfx_P) : T;
        id_offs[0] = use_pfx ? pfx_P : 0;
        out_offs[0] = use_pfx ? pfx_P : 0;
        total_run = run_lens[0];
        max_run = run_lens[0];
    } else {
        int acc = 0;
        for (int b = 0; b < B; b++) {
            if (lens[b] <= 0) return -4;
            run_offs[b] = acc;
            run_lens[b] = lens[b];
            id_offs[b] = acc;
            out_offs[b] = acc;
            acc += lens[b];
            if (lens[b] > max_run) max_run = lens[b];
        }
        total_run = acc;
    }

    if (total_run <= 0 || total_run > INT32_MAX / (2 * QTE_IN_L) - 64) return -4;
    const int M = (s->fmt == 3 || s->fmt == 4)
        ? ((total_run + 63) / 64 * 64)
        : ((total_run + 31) / 32 * 32);
    int err = prepare_weight_buffers(s);
    if (!err) err = ensure_buffers(s, M, max_run);
    if (err) {
        if (save_pfx) pfx_clear(&s->pfx);
        return err;
    }

    const int64_t t_start = micros();
    int64_t t_emb = 0, t_wait = 0, t_rpc = 0, t_gdn = 0, t_attn = 0, t_cpu = 0;
    uint64_t bytes_read = 0;
    int cache_hits = 0;

    /* Only the I/O worker touches wb[0] until io_wait. Embeddings use x. */
    for (int i = 0; i < 4; ++i) {
        if (!s->res[i] && s->w_fds[i] >= 0)
            posix_fadvise(s->w_fds[i], 0, (off_t)s->wl[i], POSIX_FADV_WILLNEED);
    }
    io_start(&s->io, 0, 0);
    /* Embedding lookup via persistent fd + pread. */
    {
        const int64_t ts = micros();
        memset(s->x, 0, (size_t)M * QTE_D * sizeof(float));
        uint16_t row[QTE_D];
        for (int b = 0; b < B && !err; b++) {
            for (int t = 0; t < run_lens[b]; t++) {
                const int tok = ids[id_offs[b] + t];
                if (tok < 0 || tok >= QTE_V ||
                    pread(s->emb_fd, row, QTE_D * 2, (off_t)tok * QTE_D * 2) != QTE_D * 2) {
                    err = -1;
                    break;
                }
                float *dst = s->x + (size_t)(run_offs[b] + t) * QTE_D;
                for (int c = 0; c < QTE_D; c++) {
                    uint32_t u = (uint32_t)row[c] << 16;
                    memcpy(&dst[c], &u, 4);
                }
            }
        }
        t_emb = micros() - ts;
    }
    /* Drain on every exit, including a bad token or a short embedding read. */
    const int64_t prime_start = micros();
    const int prime_err = io_wait(&s->io, &bytes_read, &cache_hits);
    t_wait += micros() - prime_start;
    if (!err) err = prime_err;
    if (err) {
        if (save_pfx) pfx_clear(&s->pfx);
        return err;
    }

    const int fl = moss_qte_linear_flags(s->fmt);
    int lin_idx = 0, attn_idx = 0;

    for (int i = 0; i < QTE_L && !err; i++) {
        if (aborted()) { err = -99; break; }
        uint16_t *w = s->wb[i & 1];
        const int has_next = (i + 1 < QTE_L);
        if (has_next) io_start(&s->io, i + 1, (i + 1) & 1);

        const float *prm = s->prm[i];
        const float *wn1 = prm, *wn2 = prm + QTE_D, *ex = prm + 2 * QTE_D;
        const int lin = QTE_KIND_LIN(i), NIN = lin ? QTE_IN_L : QTE_IN_A;
        const uint16_t *w_in = w;
        const uint16_t *w_out = wph(w_in, (size_t)QTE_D * NIN, s->fmt);
        const uint16_t *w_mlp = wph(w_out, (size_t)QTE_D * QTE_D, s->fmt);

        int64_t tc = micros();
        pool_run_rms_to_act(&s->pool, s->x, s->t0, wn1, total_run, M, QTE_D, s->act);
        t_cpu += micros() - tc;

        int64_t tr = micros();
        err = qte_dsp_lin(s, w_in, (int)(qte_wbytes_mat((size_t)QTE_D * NIN, s->fmt) / 2),
                          s->act, M * QTE_D, s->scr, M * QTE_F, s->yo, M * NIN, M, QTE_D, NIN, fl);
        t_rpc += micros() - tr;
        if (err) goto layer_join;

        tc = micros();
        pool_run_from_act(&s->pool, s->yo, M, NIN, s->y);
        t_cpu += micros() - tc;

        float *mix = s->t0;
        if (lin) {
            const int64_t tg = micros();
            const float *cw = ex, *dtb = ex + 8192 * 4, *alog = dtb + QTE_LV, *nw = alog + QTE_LV;
            for (int b = 0; b < B; b++) {
                const float *yb = s->y + (size_t)run_offs[b] * NIN;
                float *mb = mix + (size_t)run_offs[b] * QTE_D;
                const int Tb = run_lens[b];
                const float *cprev = (use_pfx && b == 0) ? s->pfx.conv_prev[lin_idx] : NULL;
                const float *inS = (use_pfx && b == 0) ? s->pfx.gdn_S[lin_idx] : NULL;
                float *svS = (save_pfx && b == 0) ? s->pfx.gdn_S[lin_idx] : NULL;
                if (save_pfx && b == 0) {
                    /* Save the last 3 rows of y[0..pfx_P-1] (first 8192 channels) for causal conv1d. */
                    float *cp = s->pfx.conv_prev[lin_idx];
                    for (int r = 0; r < 3; r++) {
                        const int src_t = pfx_P - 3 + r;
                        if (src_t >= 0) memcpy(cp + (size_t)r * 8192, yb + (size_t)src_t * NIN, 8192 * sizeof(float));
                    }
                }
                pool_run_gdn_pre(&s->pool, yb, cprev, cw, dtb, alog, s->q, s->k, s->v, s->g, s->be, Tb);
                pool_run_gdn_fused(&s->pool, s->q, s->k, s->v, s->g, s->be, yb, nw, mb, Tb,
                                   inS, svS, save_pfx ? pfx_P : 0);
            }
            lin_idx++;
            t_gdn += micros() - tg;
        } else {
            const int64_t ta = micros();
            const float *qn = ex, *kn = ex + QTE_HD;
            for (int b = 0; b < B; b++) {
                const float *yb = s->y + (size_t)run_offs[b] * NIN;
                float *mb = mix + (size_t)run_offs[b] * QTE_D;
                const int Tb = run_lens[b];
                const int pos_base = (use_pfx && b == 0) ? pfx_P : 0;
                for (int t = 0; t < Tb; t++) {
                    const float *yr = yb + (size_t)t * NIN;
                    for (int hh = 0; hh < QTE_H; hh++) {
                        memcpy(s->q + ((size_t)t * QTE_H + hh) * QTE_HD, yr + hh * 2 * QTE_HD, QTE_HD * 4);
                        memcpy(s->gt + ((size_t)t * QTE_H + hh) * QTE_HD, yr + hh * 2 * QTE_HD + QTE_HD, QTE_HD * 4);
                    }
                    memcpy(s->k + (size_t)t * QTE_KV * QTE_HD, yr + 2 * QTE_H * QTE_HD, QTE_KV * QTE_HD * 4);
                    memcpy(s->v + (size_t)t * QTE_KV * QTE_HD, yr + 2 * QTE_H * QTE_HD + QTE_KV * QTE_HD, QTE_KV * QTE_HD * 4);
                    const int abs_pos = pos_base + t;
                    float cos_tab[QTE_ROT / 2], sin_tab[QTE_ROT / 2];
                    for (int j = 0; j < QTE_ROT / 2; j++) {
                        const float ang = (float)abs_pos * s->inv_rot[j];
                        cos_tab[j] = cosf(ang);
                        sin_tab[j] = sinf(ang);
                    }
                    for (int hh = 0; hh < QTE_H + QTE_KV; hh++) {
                        float *a = hh < QTE_H ? s->q + ((size_t)t * QTE_H + hh) * QTE_HD
                                              : s->k + ((size_t)t * QTE_KV + hh - QTE_H) * QTE_HD;
                        qte_rms(a, a, QTE_HD, hh < QTE_H ? qn : kn);
                        for (int j = 0; j < QTE_ROT / 2; j++) {
                            const float c = cos_tab[j], sn = sin_tab[j];
                            const float x1 = a[j], x2 = a[j + QTE_ROT / 2];
                            a[j] = x1 * c - x2 * sn;
                            a[j + QTE_ROT / 2] = x2 * c + x1 * sn;
                        }
                    }
                }
                if (save_pfx && b == 0) {
                    memcpy(s->pfx.attn_k[attn_idx], s->k, (size_t)pfx_P * QTE_KV * QTE_HD * sizeof(float));
                    memcpy(s->pfx.attn_v[attn_idx], s->v, (size_t)pfx_P * QTE_KV * QTE_HD * sizeof(float));
                }
                const float *kp = (use_pfx && b == 0) ? s->pfx.attn_k[attn_idx] : NULL;
                const float *vp = (use_pfx && b == 0) ? s->pfx.attn_v[attn_idx] : NULL;
                pool_run_attn(&s->pool, s->q, s->k, s->v, s->gt, kp, vp, pos_base, mb, Tb);
            }
            attn_idx++;
            t_attn += micros() - ta;
        }

        tc = micros();
        if (M > total_run) memset(mix + (size_t)total_run * QTE_D, 0, (size_t)(M - total_run) * QTE_D * 4);
        pool_run_to_act(&s->pool, mix, M, QTE_D, s->act);
        t_cpu += micros() - tc;

        tr = micros();
        err = qte_dsp_lin(s, w_out, (int)(qte_wbytes_mat((size_t)QTE_D * QTE_D, s->fmt) / 2),
                          s->act, M * QTE_D, s->scr, M * QTE_F, s->yo, M * QTE_D, M, QTE_D, QTE_D, fl);
        t_rpc += micros() - tr;
        if (err) goto layer_join;

        tc = micros();
        pool_run_from_act(&s->pool, s->yo, M, QTE_D, s->y);
        qte_add_inplace(s->x, s->y, (size_t)total_run * QTE_D);
        pool_run_rms_to_act(&s->pool, s->x, s->t0, wn2, total_run, M, QTE_D, s->act);
        t_cpu += micros() - tc;

        tr = micros();
        err = qte_dsp_lin(s, w_mlp, (int)(3 * qte_wbytes_mat((size_t)QTE_D * QTE_F, s->fmt) / 2),
                          s->act, M * QTE_D, s->scr, M * QTE_F, s->yo, M * QTE_D, M, QTE_D, QTE_F, fl | 1);
        t_rpc += micros() - tr;
        if (err) goto layer_join;

        tc = micros();
        pool_run_from_act(&s->pool, s->yo, M, QTE_D, s->y);
        qte_add_inplace(s->x, s->y, (size_t)total_run * QTE_D);
        t_cpu += micros() - tc;

layer_join:
        if (has_next) {
            const int64_t tw = micros();
            int io_err = io_wait(&s->io, &bytes_read, &cache_hits);
            t_wait += micros() - tw;
            if (!err && io_err) err = io_err;
        }
    }

    if (!err) {
        int64_t tc = micros();
        for (int t = 0; t < total_run; t++) {
            qte_rms(s->x + (size_t)t * QTE_D, s->t0 + (size_t)t * QTE_D, QTE_D, s->norm_final);
        }
        t_cpu += micros() - tc;
        if (use_pfx) {
            memcpy(out_buf, s->pfx.out, (size_t)pfx_P * QTE_D * sizeof(float));
            memcpy(out_buf + (size_t)pfx_P * QTE_D, s->t0, (size_t)total_run * QTE_D * sizeof(float));
        } else {
            if (save_pfx) {
                memcpy(s->pfx.out, s->t0, (size_t)pfx_P * QTE_D * sizeof(float));
                s->pfx.valid = 1;
            }
            memcpy(out_buf, s->t0, (size_t)total_run * QTE_D * sizeof(float));
        }
    } else if (save_pfx) {
        pfx_clear(&s->pfx);
    }

    stats_out[0] = t_emb;
    stats_out[1] = t_wait;
    stats_out[2] = t_rpc;
    stats_out[3] = t_gdn;
    stats_out[4] = t_attn;
    stats_out[5] = t_cpu;
    stats_out[6] = micros() - t_start;
    stats_out[7] = s->res_count;
    stats_out[8] = (jlong)bytes_read;
    stats_out[9] = cache_hits;
    stats_out[10] = use_pfx ? 1 : 0;
    stats_out[11] = use_pfx ? pfx_P : 0;
    stats_out[12] = save_pfx ? pfx_P : 0;
    return err;
}

JNIEXPORT jint JNICALL MQTE(encodeNative)(
        JNIEnv *env, jobject obj, jlong jh, jintArray jids, jint prefixHint,
        jfloatArray jout, jlongArray jstats, jlong availMb) {
    (void)obj;
    qte_sess_t *s = (qte_sess_t *)(intptr_t)jh;
    if (!s || !jids || !jout || !jstats || (*env)->GetArrayLength(env, jstats) < 13) return -1;
    const int T = (*env)->GetArrayLength(env, jids);
    if (T <= 0 || (*env)->GetArrayLength(env, jout) < T * QTE_D) return -4;

    int *ids = (int *)malloc((size_t)T * sizeof(int));
    float *out = (float *)malloc((size_t)T * QTE_D * sizeof(float));
    if (!ids || !out) { free(ids); free(out); return -3; }
    (*env)->GetIntArrayRegion(env, jids, 0, T, ids);

    jlong stats[13] = {0};
    int lens[1] = {T};
    int err = qte_run_batch(s, ids, lens, 1, (int)prefixHint, out, stats, (long)availMb);
    if (!err) (*env)->SetFloatArrayRegion(env, jout, 0, T * QTE_D, out);
    (*env)->SetLongArrayRegion(env, jstats, 0, 13, stats);
    free(ids);
    free(out);
    return err;
}

JNIEXPORT jint JNICALL MQTE(encodeBatchNative)(
        JNIEnv *env, jobject obj, jlong jh, jintArray jids, jintArray jlens,
        jfloatArray jout, jlongArray jstats, jlong availMb) {
    (void)obj;
    qte_sess_t *s = (qte_sess_t *)(intptr_t)jh;
    if (!s || !jids || !jlens || !jout || !jstats || (*env)->GetArrayLength(env, jstats) < 13) return -1;
    const int B = (*env)->GetArrayLength(env, jlens);
    const int total = (*env)->GetArrayLength(env, jids);
    if (B <= 0 || B > QTE_MAX_BATCH || total <= 0 || (*env)->GetArrayLength(env, jout) < total * QTE_D) return -4;

    int lens[QTE_MAX_BATCH];
    (*env)->GetIntArrayRegion(env, jlens, 0, B, lens);
    int sum = 0;
    for (int b = 0; b < B; b++) {
        if (lens[b] <= 0) return -4;
        sum += lens[b];
    }
    if (sum != total) return -4;

    int *ids = (int *)malloc((size_t)total * sizeof(int));
    float *out = (float *)malloc((size_t)total * QTE_D * sizeof(float));
    if (!ids || !out) { free(ids); free(out); return -3; }
    (*env)->GetIntArrayRegion(env, jids, 0, total, ids);

    jlong stats[13] = {0};
    int err = qte_run_batch(s, ids, lens, B, 0, out, stats, (long)availMb);
    if (!err) (*env)->SetFloatArrayRegion(env, jout, 0, total * QTE_D, out);
    (*env)->SetLongArrayRegion(env, jstats, 0, 13, stats);
    free(ids);
    free(out);
    return err;
}

/* Warm OS page cache for non-resident QTE weight files while DSP is busy with DiT. */
JNIEXPORT void JNICALL MQTE(adviseNative)(JNIEnv *env, jobject obj, jlong jh, jint maxLayers) {
    (void)env; (void)obj;
    qte_sess_t *s = (qte_sess_t *)(intptr_t)jh;
    if (!s || aborted()) return;
    int lim = maxLayers > 0 && maxLayers <= QTE_L ? (int)maxLayers : QTE_L;
    for (int i = 0; i < lim && !aborted(); i++) {
        if (!s->res[i] && s->w_fds[i] >= 0) {
            posix_fadvise(s->w_fds[i], 0, (off_t)s->wl[i], POSIX_FADV_WILLNEED);
        }
    }
}

static void read_fp16_vec(const uint8_t *aux_base, int64_t off, int n, float *dst) {
    const __fp16 *src = (const __fp16 *)(aux_base + off);
    int i = 0;
#if defined(__aarch64__)
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, vcvt_f32_f16(vld1_f16(src + i)));
    }
#endif
    for (; i < n; i++) dst[i] = (float)src[i];
}

static const int REFINE_N[11] = {
    REFINE_D,
    3 * REFINE_D, REFINE_D, 8192, 8192, REFINE_D,
    3 * REFINE_D, REFINE_D, 8192, 8192, REFINE_D
};
static const int REFINE_K[11] = {
    QTE_D,
    REFINE_D, REFINE_D, REFINE_D, REFINE_D, 8192,
    REFINE_D, REFINE_D, REFINE_D, REFINE_D, 8192
};

/* Helper: run one FP16 Linear [M x K] x [N x K]^T + bias on persistent QTE DSP session
 * with wb[0]/wb[1] double-buffering, optional s->act reuse (ffn_up/ffn_gate), and fused
 * parallel NEON from_act + bias + optional residual accumulation. */
static int refine_dsp_lin(qte_sess_t *s, int slot, int allow_cache, const uint8_t *aux_base, size_t aux_len,
                          const jlong *woffs, const jlong *boffs,
                          const float *x, int T, int M, float *out,
                          int reuse_act, int accum, int *io_in_flight) {
    const int N = REFINE_N[slot], K = REFINE_K[slot];
    const size_t wbytes = (size_t)N * K * 2;
    const int64_t boff = boffs[slot];
    if (boff >= 0 && (size_t)boff + (size_t)N * 2 > aux_len) return -2;

    if (!reuse_act) {
        pool_run_to_act_pad(&s->pool, x, T, M, K, s->act);
    }

    if (*io_in_flight) {
        int werr = io_wait(&s->io, NULL, NULL);
        *io_in_flight = 0;
        if (werr) return werr;
    }

    const int wb_cur = slot & 1;
    if (slot + 1 < 11) {
        io_start_refine(&s->io, slot + 1, (slot + 1) & 1, allow_cache,
                        aux_base, aux_len, woffs[slot + 1], REFINE_N[slot + 1], REFINE_K[slot + 1]);
        *io_in_flight = 1;
    }

    int err = qte_dsp_lin(s, s->wb[wb_cur], (int)(wbytes / 2),
                          s->act, M * K, s->scr, M * QTE_F, s->yo, M * N, M, K, N, 0);
    if (err) return err;

    float bias_f[3 * REFINE_D];
    const float *bp = NULL;
    if (boff >= 0) {
        read_fp16_vec(aux_base, boff, N, bias_f);
        bp = bias_f;
    }
    pool_run_from_act_bias(&s->pool, s->yo, T, M, N, bp, out, accum);
    return 0;
}

/* Fast persistent-session MOSS Text Refiner (proj + 2 transformer blocks).
 * Reuses s->h, double-buffered wb[0]/wb[1], s->act/yo/scr and 8-thread s->pool. */
JNIEXPORT jint JNICALL MQTE(refineNative)(
        JNIEnv *env, jobject obj, jlong jh, jstring jauxPath,
        jfloatArray jhidden, jint T, jlongArray jwoffs, jlongArray jboffs,
        jlongArray jnoffs, jfloatArray jph, jboolean allowCache, jfloatArray jout) {
    (void)obj;
    qte_sess_t *s = (qte_sess_t *)(intptr_t)jh;
    if (!s || !jauxPath || !jhidden || !jwoffs || !jboffs || !jnoffs || !jph || !jout) return -1;
    if (!allowCache) clear_ref_cache(s);
    const int cache_on = allowCache ? 1 : 0;
    if (T <= 0 || (*env)->GetArrayLength(env, jwoffs) < 11 || (*env)->GetArrayLength(env, jboffs) < 11 ||
        (*env)->GetArrayLength(env, jnoffs) < 8 || (*env)->GetArrayLength(env, jhidden) < T * QTE_D ||
        (*env)->GetArrayLength(env, jph) < T * 64 || (*env)->GetArrayLength(env, jout) < T * REFINE_D) return -4;

    const char *apath = (*env)->GetStringUTFChars(env, jauxPath, NULL);
    if (!s->aux_map || strcmp(s->aux_path, apath) != 0) {
        close_aux_map(s);
        int fd = open(apath, O_RDONLY);
        if (fd >= 0) {
            off_t len = lseek(fd, 0, SEEK_END);
            if (len > 0) {
                void *m = mmap(NULL, (size_t)len, PROT_READ, MAP_SHARED, fd, 0);
                if (m != MAP_FAILED) {
                    s->aux_map = m;
                    s->aux_len = (size_t)len;
                    snprintf(s->aux_path, sizeof(s->aux_path), "%s", apath);
                }
            }
            close(fd);
        }
    }
    (*env)->ReleaseStringUTFChars(env, jauxPath, apath);
    if (!s->aux_map) return -2;

    const int M = (T + 31) / 32 * 32;
    if (prepare_weight_buffers(s) || ensure_buffers(s, M, T)) return -3;

    jlong woffs[11], boffs[11], noffs[8];
    (*env)->GetLongArrayRegion(env, jwoffs, 0, 11, woffs);
    (*env)->GetLongArrayRegion(env, jboffs, 0, 11, boffs);
    (*env)->GetLongArrayRegion(env, jnoffs, 0, 8, noffs);

    float *hidden = (float *)malloc((size_t)T * QTE_D * sizeof(float));
    float *ph = (float *)malloc((size_t)T * 64 * sizeof(float));
    float *x = (float *)malloc((size_t)T * REFINE_D * sizeof(float));
    float *qkv = (float *)malloc((size_t)T * 3 * REFINE_D * sizeof(float));
    float *bq = (float *)malloc((size_t)T * REFINE_D * sizeof(float));
    float *bk = (float *)malloc((size_t)T * REFINE_D * sizeof(float));
    float *bv = (float *)malloc((size_t)T * REFINE_D * sizeof(float));
    float *att = (float *)malloc((size_t)T * REFINE_D * sizeof(float));
    float *up = (float *)malloc((size_t)T * 8192 * sizeof(float));
    float *gate = (float *)malloc((size_t)T * 8192 * sizeof(float));
    float nw[REFINE_D], qn[REFINE_HD], kn[REFINE_HD];
    int err = 0, io_in_flight = 0;

    if (!hidden || !ph || !x || !qkv || !bq || !bk || !bv || !att || !up || !gate) {
        err = -3;
        goto done;
    }

    (*env)->GetFloatArrayRegion(env, jhidden, 0, T * QTE_D, hidden);
    (*env)->GetFloatArrayRegion(env, jph, 0, T * 64, ph);

    const uint8_t *base = (const uint8_t *)s->aux_map;
    /* Kick off slot 0 weight staging into wb[0] while we pack hidden -> s->act. */
    io_start_refine(&s->io, 0, 0, cache_on, base, s->aux_len, woffs[0], REFINE_N[0], REFINE_K[0]);
    io_in_flight = 1;

    /* text_embedder.proj: [T x 4096] -> [T x 3072] */
    err = refine_dsp_lin(s, 0, cache_on, base, s->aux_len, woffs, boffs, hidden, T, M, x, 0, 0, &io_in_flight);
    if (err) goto done;

    for (int b = 0; b < 2 && !err; b++) {
        if (aborted()) { err = -99; break; }
        const int wi = 1 + b * 5;
        const int ni = b * 4;

        /* Fused 8-thread norm1 + pad + to_act into s->act, then qkv Linear. */
        read_fp16_vec(base, noffs[ni + 0], REFINE_D, nw);
        pool_run_rms_to_act(&s->pool, x, s->y, nw, T, M, REFINE_D, s->act);

        err = refine_dsp_lin(s, wi + 0, cache_on, base, s->aux_len, woffs, boffs, NULL, T, M, qkv, 1, 0, &io_in_flight);
        if (err) break;

        read_fp16_vec(base, noffs[ni + 1], REFINE_HD, qn);
        read_fp16_vec(base, noffs[ni + 2], REFINE_HD, kn);
        pool_run_refine_qkv_rope(&s->pool, qkv, ph, qn, kn, bq, bk, bv, T);

        pool_run_refine_attn(&s->pool, bq, bk, bv, att, T);

        /* Attention output proj + fused residual add directly into x. */
        err = refine_dsp_lin(s, wi + 1, cache_on, base, s->aux_len, woffs, boffs, att, T, M, x, 0, 1, &io_in_flight);
        if (err) break;

        /* Fused 8-thread norm2 + pad + to_act into s->act; shared by both ffn_up and ffn_gate! */
        read_fp16_vec(base, noffs[ni + 3], REFINE_D, nw);
        pool_run_rms_to_act(&s->pool, x, s->y, nw, T, M, REFINE_D, s->act);

        err = refine_dsp_lin(s, wi + 2, cache_on, base, s->aux_len, woffs, boffs, NULL, T, M, up, 1, 0, &io_in_flight);
        if (err) break;
        err = refine_dsp_lin(s, wi + 3, cache_on, base, s->aux_len, woffs, boffs, NULL, T, M, gate, 1, 0, &io_in_flight);
        if (err) break;

        pool_run_refine_situ(&s->pool, up, gate, (size_t)T * 8192);

        /* ffn_down + fused residual add directly into x. */
        err = refine_dsp_lin(s, wi + 4, cache_on, base, s->aux_len, woffs, boffs, up, T, M, x, 0, 1, &io_in_flight);
        if (err) break;
    }

    if (!err) (*env)->SetFloatArrayRegion(env, jout, 0, T * REFINE_D, x);

done:
    if (io_in_flight) io_wait(&s->io, NULL, NULL);
    free(hidden); free(ph); free(x); free(qkv);
    free(bq); free(bk); free(bv); free(att); free(up); free(gate);
    return err;
}

JNIEXPORT void JNICALL MQTE(trim)(JNIEnv *env, jobject obj, jlong jh) {
    (void)env; (void)obj;
    trim_resident_layers((qte_sess_t *)(intptr_t)jh);
}

JNIEXPORT void JNICALL MQTE(reclaimNative)(JNIEnv *env, jobject obj, jlong jh, jlong bytes) {
    (void)env; (void)obj;
    qte_sess_t *s = (qte_sess_t *)(intptr_t)jh;
    if (!s || bytes <= 0) return;
    size_t resident_bytes[QTE_L];
    for (int i = 0; i < QTE_L; ++i) resident_bytes[i] = s->res[i] ? s->wl[i] : 0;
    trim_resident_to(s, moss_qte_keep_for_reclaim(resident_bytes, (size_t)bytes));
}

JNIEXPORT jboolean JNICALL MQTE(releaseBuffersNative)(JNIEnv *env, jobject obj, jlong jh, jlong shortfall) {
    (void)env; (void)obj;
    qte_sess_t *s = (qte_sess_t *)(intptr_t)jh;
    if (!s || !s->wb[0] || shortfall <= 0 || (uint64_t)shortfall > 2 * s->wb_bytes) return JNI_FALSE;
    release_weight_buffers(s);
    return JNI_TRUE;
}

JNIEXPORT void JNICALL MQTE(unmapDspNative)(JNIEnv *env, jobject obj, jlong jh) {
    (void)env; (void)obj;
    qte_unmap_wb((qte_sess_t *)(intptr_t)jh);
}

JNIEXPORT jint JNICALL MQTE(powerCornerNative)(JNIEnv *env, jobject obj, jlong jh, jint corner) {
    (void)env; (void)obj;
    qte_sess_t *s = (qte_sess_t *)(intptr_t)jh;
    if (corner < MOSS_CORNER_BURST || corner > MOSS_CORNER_SUSTAINED) return KIPC_EBAD;
    if (!s || !s->h || !s->use_v81) return 0;
    return moss_power_invoke(s->h, MOSS_POWER_SET_CORNER, (uint32_t)corner);
}

JNIEXPORT jint JNICALL MQTE(powerIdleNative)(JNIEnv *env, jobject obj, jlong jh) {
    (void)env; (void)obj;
    qte_sess_t *s = (qte_sess_t *)(intptr_t)jh;
    if (!s || !s->h || !s->use_v81) return 0;
    return moss_power_invoke(s->h, MOSS_POWER_IDLE, 0);
}

JNIEXPORT void JNICALL MQTE(release)(JNIEnv *env, jobject obj, jlong jh) {
    (void)env; (void)obj;
    sess_destroy((qte_sess_t *)(intptr_t)jh);
}

JNIEXPORT void JNICALL MQTE(cancel)(JNIEnv *env, jobject obj, jboolean on, jboolean prewarmOnly) {
    (void)env; (void)obj;
    if (prewarmOnly) g_prewarm_abort = on ? 1 : 0;
    else g_abort = on ? 1 : 0;
}
