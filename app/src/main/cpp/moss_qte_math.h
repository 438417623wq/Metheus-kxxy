#pragma once
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

enum {
    QTE_D = 4096,
    QTE_F = 12288,
    QTE_L = 32,
    QTE_V = 248320,
    QTE_H = 16,
    QTE_KV = 4,
    QTE_HD = 256,
    QTE_ROT = 64,
    QTE_LK = 16,
    QTE_LV = 32,
    QTE_LD = 128,
    QTE_IN_L = 2 * QTE_LK * QTE_LD + QTE_LV * QTE_LD + 2 * QTE_LV + QTE_LV * QTE_LD,
    QTE_IN_A = 2 * QTE_H * QTE_HD + 2 * QTE_KV * QTE_HD,
    REFINE_D = 3072,
    REFINE_H = 24,
    REFINE_HD = 128
};

#define QTE_EPS 1e-6f
#define QTE_KIND_LIN(i) (((i) + 1) % 4 != 0)

static inline size_t qte_worker_floats(int tokens) {
    const size_t state = (size_t)QTE_LD * QTE_LD;
    return tokens > (int)state ? (size_t)tokens : state;
}

/* Host-RAM budget for optional QTE weight layer caching.
 * Never consumes DSP 32-bit address space; strictly preserves headroom for
 * the 42-block resident DiT, VAE, and Android OS. */
static inline int moss_qte_resident_layers(
        long avail_mb, long reserve_mb, size_t layer_bytes, int max_layers) {
    if (avail_mb <= reserve_mb || layer_bytes == 0 || max_layers <= 0) return 0;
    const uint64_t budget_bytes = (uint64_t)(avail_mb - reserve_mb) << 20;
    const uint64_t fit = budget_bytes / layer_bytes;
    if (fit > (uint64_t)max_layers) return max_layers;
    return (int)fit;
}

/* Keep the first layers hot so the ensuing encode can start while later files
 * are read ahead. An interrupted encode may have populated only some slots. */
static inline int moss_qte_keep_for_reclaim(const size_t *resident_bytes, size_t need) {
    for (int i = QTE_L - 1; i >= 0 && need; --i) {
        if (resident_bytes[i] >= need) return i;
        need -= resident_bytes[i];
    }
    return need ? 0 : QTE_L;
}

static inline float qte_silu(float v) { return v / (1.f + expf(-v)); }
static inline float qte_sigm(float v) { return 1.f / (1.f + expf(-v)); }
static inline float qte_situ(float h, float g) {
    return (4.f * tanhf(g * 0.25f) * qte_sigm(g)) * (25.f * tanhf(h * 0.04f));
}

#if defined(__aarch64__)
/* Vectorized expf(x) on 4 float32 lanes (range-reduced 2^k * P(r), rel err < 2e-7). */
static inline float32x4_t qte_vexpf(float32x4_t x) {
    const float32x4_t hi = vdupq_n_f32(88.3762626647949f);
    const float32x4_t lo = vdupq_n_f32(-87.3365447504f);
    x = vmaxq_f32(vminq_f32(x, hi), lo);
    const float32x4_t log2e = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);
    float32x4_t fx = vrndnq_f32(vmulq_f32(x, log2e));
    float32x4_t r = vfmsq_f32(x, fx, ln2_hi);
    r = vfmsq_f32(r, fx, ln2_lo);
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    p = vfmaq_f32(vaddq_f32(vdupq_n_f32(1.f), r), p, vmulq_f32(r, r));
    int32x4_t emm = vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127));
    float32x4_t pow2n = vreinterpretq_f32_s32(vshlq_n_s32(emm, 23));
    return vmulq_f32(p, pow2n);
}

static inline float32x4_t qte_vsigm(float32x4_t x) {
    const float32x4_t one = vdupq_n_f32(1.f);
    return vdivq_f32(one, vaddq_f32(one, qte_vexpf(vnegq_f32(x))));
}

static inline float32x4_t qte_vsilu(float32x4_t x) {
    return vmulq_f32(x, qte_vsigm(x));
}

static inline float32x4_t qte_vtanh(float32x4_t x) {
    const float32x4_t one = vdupq_n_f32(1.f);
    const float32x4_t two = vdupq_n_f32(2.f);
    return vsubq_f32(vmulq_f32(two, qte_vsigm(vmulq_f32(two, x))), one);
}

static inline float32x4_t qte_vsitu(float32x4_t h, float32x4_t g) {
    float32x4_t tg = vmulq_f32(vdupq_n_f32(4.f), qte_vtanh(vmulq_f32(g, vdupq_n_f32(0.25f))));
    float32x4_t th = vmulq_f32(vdupq_n_f32(25.f), qte_vtanh(vmulq_f32(h, vdupq_n_f32(0.04f))));
    return vmulq_f32(vmulq_f32(tg, qte_vsigm(g)), th);
}
#endif

static inline void qte_rms(const float *x, float *o, int n, const float *w) {
    double s = 0.0;
#if defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.f), acc1 = vdupq_n_f32(0.f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        float32x4_t v0 = vld1q_f32(x + i);
        float32x4_t v1 = vld1q_f32(x + i + 4);
        acc0 = vfmaq_f32(acc0, v0, v0);
        acc1 = vfmaq_f32(acc1, v1, v1);
    }
    s = (double)vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; i++) s += (double)x[i] * (double)x[i];
    const float k = 1.f / sqrtf((float)(s / n) + QTE_EPS);
    const float32x4_t vk = vdupq_n_f32(k);
    i = 0;
    if (w) {
        for (; i + 8 <= n; i += 8) {
            float32x4_t v0 = vmulq_f32(vmulq_f32(vld1q_f32(x + i), vk), vld1q_f32(w + i));
            float32x4_t v1 = vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4), vk), vld1q_f32(w + i + 4));
            vst1q_f32(o + i, v0);
            vst1q_f32(o + i + 4, v1);
        }
        for (; i < n; i++) o[i] = x[i] * k * w[i];
    } else {
        for (; i + 8 <= n; i += 8) {
            vst1q_f32(o + i, vmulq_f32(vld1q_f32(x + i), vk));
            vst1q_f32(o + i + 4, vmulq_f32(vld1q_f32(x + i + 4), vk));
        }
        for (; i < n; i++) o[i] = x[i] * k;
    }
#else
    for (int i = 0; i < n; i++) s += (double)x[i] * (double)x[i];
    const float k = 1.f / sqrtf((float)(s / n) + QTE_EPS);
    for (int i = 0; i < n; i++) o[i] = x[i] * k * (w ? w[i] : 1.f);
#endif
}

static inline void qte_add_inplace(float *dst, const float *src, size_t n) {
    size_t i = 0;
#if defined(__aarch64__)
    for (; i + 8 <= n; i += 8) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
        vst1q_f32(dst + i + 4, vaddq_f32(vld1q_f32(dst + i + 4), vld1q_f32(src + i + 4)));
    }
#endif
    for (; i < n; i++) dst[i] += src[i];
}

/* L1D-tiled Gated DeltaNet recurrence for a single value head h over T tokens.
 * State S is stored in 4 column-chunks of 32 floats x 128 rows (16 KiB/chunk),
 * keeping each chunk resident in L1D across both decay/read and rank-1 update/query
 * passes while keeping mem/d/oh purely in NEON registers. */
static inline void qte_gdn_head_ctx(
        const float *q_all, const float *k_all, const float *v_all,
        const float *g_all, const float *beta_all, float *o_all,
        int T, int h, float *S,
        const float *init_S, float *save_S, int save_t) {
    const int hk = h / (QTE_LV / QTE_LK);
    const size_t s_bytes = (size_t)QTE_LD * QTE_LD * sizeof(float);
    if (init_S) memcpy(S, init_S, s_bytes);
    else memset(S, 0, s_bytes);

    for (int t = 0; t < T; t++) {
        const float *q = q_all + ((size_t)t * QTE_LK + hk) * QTE_LD;
        const float *k = k_all + ((size_t)t * QTE_LK + hk) * QTE_LD;
        const float *v = v_all + ((size_t)t * QTE_LV + h) * QTE_LD;
        const float dec = expf(g_all[t * QTE_LV + h]);
        const float be = beta_all[t * QTE_LV + h];
        float *o = o_all + ((size_t)t * QTE_LV + h) * QTE_LD;
#if defined(__aarch64__)
        const float32x4_t vdec = vdupq_n_f32(dec);
        const float32x4_t vbe = vdupq_n_f32(be);
        for (int c = 0; c < QTE_LD; c += 32) {
            float *Sc = S + (size_t)c * QTE_LD;
            float32x4_t m0 = vdupq_n_f32(0.f), m1 = vdupq_n_f32(0.f);
            float32x4_t m2 = vdupq_n_f32(0.f), m3 = vdupq_n_f32(0.f);
            float32x4_t m4 = vdupq_n_f32(0.f), m5 = vdupq_n_f32(0.f);
            float32x4_t m6 = vdupq_n_f32(0.f), m7 = vdupq_n_f32(0.f);
            /* Pass 1 (2-row unrolled read-only S): hides FMA latency across dual accumulators. */
            float32x4_t n0 = vdupq_n_f32(0.f), n1 = vdupq_n_f32(0.f);
            float32x4_t n2 = vdupq_n_f32(0.f), n3 = vdupq_n_f32(0.f);
            float32x4_t n4 = vdupq_n_f32(0.f), n5 = vdupq_n_f32(0.f);
            float32x4_t n6 = vdupq_n_f32(0.f), n7 = vdupq_n_f32(0.f);
            for (int i = 0; i < QTE_LD; i += 2) {
                const float *r0 = Sc + (size_t)i * 32;
                const float *r1 = r0 + 32;
                const float32x4_t vk0 = vdupq_n_f32(k[i]);
                const float32x4_t vk1 = vdupq_n_f32(k[i + 1]);
                m0 = vfmaq_f32(m0, vld1q_f32(r0 + 0), vk0);   n0 = vfmaq_f32(n0, vld1q_f32(r1 + 0), vk1);
                m1 = vfmaq_f32(m1, vld1q_f32(r0 + 4), vk0);   n1 = vfmaq_f32(n1, vld1q_f32(r1 + 4), vk1);
                m2 = vfmaq_f32(m2, vld1q_f32(r0 + 8), vk0);   n2 = vfmaq_f32(n2, vld1q_f32(r1 + 8), vk1);
                m3 = vfmaq_f32(m3, vld1q_f32(r0 + 12), vk0);  n3 = vfmaq_f32(n3, vld1q_f32(r1 + 12), vk1);
                m4 = vfmaq_f32(m4, vld1q_f32(r0 + 16), vk0);  n4 = vfmaq_f32(n4, vld1q_f32(r1 + 16), vk1);
                m5 = vfmaq_f32(m5, vld1q_f32(r0 + 20), vk0);  n5 = vfmaq_f32(n5, vld1q_f32(r1 + 20), vk1);
                m6 = vfmaq_f32(m6, vld1q_f32(r0 + 24), vk0);  n6 = vfmaq_f32(n6, vld1q_f32(r1 + 24), vk1);
                m7 = vfmaq_f32(m7, vld1q_f32(r0 + 28), vk0);  n7 = vfmaq_f32(n7, vld1q_f32(r1 + 28), vk1);
            }
            m0 = vaddq_f32(m0, n0); m1 = vaddq_f32(m1, n1); m2 = vaddq_f32(m2, n2); m3 = vaddq_f32(m3, n3);
            m4 = vaddq_f32(m4, n4); m5 = vaddq_f32(m5, n5); m6 = vaddq_f32(m6, n6); m7 = vaddq_f32(m7, n7);
            const float32x4_t d0 = vmulq_f32(vfmsq_f32(vld1q_f32(v + c + 0), m0, vdec), vbe);
            const float32x4_t d1 = vmulq_f32(vfmsq_f32(vld1q_f32(v + c + 4), m1, vdec), vbe);
            const float32x4_t d2 = vmulq_f32(vfmsq_f32(vld1q_f32(v + c + 8), m2, vdec), vbe);
            const float32x4_t d3 = vmulq_f32(vfmsq_f32(vld1q_f32(v + c + 12), m3, vdec), vbe);
            const float32x4_t d4 = vmulq_f32(vfmsq_f32(vld1q_f32(v + c + 16), m4, vdec), vbe);
            const float32x4_t d5 = vmulq_f32(vfmsq_f32(vld1q_f32(v + c + 20), m5, vdec), vbe);
            const float32x4_t d6 = vmulq_f32(vfmsq_f32(vld1q_f32(v + c + 24), m6, vdec), vbe);
            const float32x4_t d7 = vmulq_f32(vfmsq_f32(vld1q_f32(v + c + 28), m7, vdec), vbe);
            float32x4_t o0 = vdupq_n_f32(0.f), o1 = vdupq_n_f32(0.f);
            float32x4_t o2 = vdupq_n_f32(0.f), o3 = vdupq_n_f32(0.f);
            float32x4_t o4 = vdupq_n_f32(0.f), o5 = vdupq_n_f32(0.f);
            float32x4_t o6 = vdupq_n_f32(0.f), o7 = vdupq_n_f32(0.f);
            /* Pass 2 (single RMW on S): S = S * dec + k * d; o = S^T * q. */
            for (int i = 0; i < QTE_LD; i++) {
                float *row = Sc + (size_t)i * 32;
                const float32x4_t vki = vdupq_n_f32(k[i]);
                const float32x4_t vqi = vdupq_n_f32(q[i]);
                float32x4_t r0 = vfmaq_f32(vmulq_f32(vld1q_f32(row + 0), vdec), vki, d0);
                float32x4_t r1 = vfmaq_f32(vmulq_f32(vld1q_f32(row + 4), vdec), vki, d1);
                float32x4_t r2 = vfmaq_f32(vmulq_f32(vld1q_f32(row + 8), vdec), vki, d2);
                float32x4_t r3 = vfmaq_f32(vmulq_f32(vld1q_f32(row + 12), vdec), vki, d3);
                float32x4_t r4 = vfmaq_f32(vmulq_f32(vld1q_f32(row + 16), vdec), vki, d4);
                float32x4_t r5 = vfmaq_f32(vmulq_f32(vld1q_f32(row + 20), vdec), vki, d5);
                float32x4_t r6 = vfmaq_f32(vmulq_f32(vld1q_f32(row + 24), vdec), vki, d6);
                float32x4_t r7 = vfmaq_f32(vmulq_f32(vld1q_f32(row + 28), vdec), vki, d7);
                vst1q_f32(row + 0, r0);  vst1q_f32(row + 4, r1);
                vst1q_f32(row + 8, r2);  vst1q_f32(row + 12, r3);
                vst1q_f32(row + 16, r4); vst1q_f32(row + 20, r5);
                vst1q_f32(row + 24, r6); vst1q_f32(row + 28, r7);
                o0 = vfmaq_f32(o0, r0, vqi); o1 = vfmaq_f32(o1, r1, vqi);
                o2 = vfmaq_f32(o2, r2, vqi); o3 = vfmaq_f32(o3, r3, vqi);
                o4 = vfmaq_f32(o4, r4, vqi); o5 = vfmaq_f32(o5, r5, vqi);
                o6 = vfmaq_f32(o6, r6, vqi); o7 = vfmaq_f32(o7, r7, vqi);
            }
            vst1q_f32(o + c + 0, o0);  vst1q_f32(o + c + 4, o1);
            vst1q_f32(o + c + 8, o2);  vst1q_f32(o + c + 12, o3);
            vst1q_f32(o + c + 16, o4); vst1q_f32(o + c + 20, o5);
            vst1q_f32(o + c + 24, o6); vst1q_f32(o + c + 28, o7);
        }
#else
        float mem[QTE_LD], d[QTE_LD];
        for (int j = 0; j < QTE_LD; j++) mem[j] = 0.f;
        for (int i = 0; i < QTE_LD; i++) {
            float *row = S + (size_t)i * QTE_LD;
            const float ki = k[i];
            for (int j = 0; j < QTE_LD; j++) { row[j] *= dec; mem[j] += row[j] * ki; }
        }
        for (int j = 0; j < QTE_LD; j++) { d[j] = (v[j] - mem[j]) * be; o[j] = 0.f; }
        for (int i = 0; i < QTE_LD; i++) {
            float *row = S + (size_t)i * QTE_LD;
            const float ki = k[i], qi = q[i];
            for (int j = 0; j < QTE_LD; j++) { row[j] += ki * d[j]; o[j] += row[j] * qi; }
        }
#endif
        if (save_S && t + 1 == save_t) memcpy(save_S, S, s_bytes);
    }
}

static inline void qte_gdn_head(
        const float *q_all, const float *k_all, const float *v_all,
        const float *g_all, const float *beta_all, float *o_all,
        int T, int h, float *S) {
    qte_gdn_head_ctx(q_all, k_all, v_all, g_all, beta_all, o_all, T, h, S, NULL, NULL, 0);
}

/* Vectorized conv1d(kernel=4) + SiLU + per-head L2Norm for GDN pre-mix.
 * Optional conv_prev [3 x 8192] supplies the 3 preceding prefix rows when resuming from a prefix cache. */
static inline void qte_gdn_pre_slice_ctx(
        const float *y, const float *conv_prev, const float *cw,
        const float *dtb, const float *alog,
        float *q, float *k, float *v, float *g, float *be,
        int T, int idx, int nt) {
    const int qh0 = idx * QTE_LK / nt, qh1 = (idx + 1) * QTE_LK / nt;
    const int vh0 = idx * QTE_LV / nt, vh1 = (idx + 1) * QTE_LV / nt;
    const float inv_sqrt_d = 1.f / sqrtf((float)QTE_LD);

    for (int t = 0; t < T; t++) {
        const float *yt0 = (t >= 3) ? y + (size_t)(t - 3) * QTE_IN_L : (conv_prev ? conv_prev + (size_t)t * 8192 : NULL);
        const float *yt1 = (t >= 2) ? y + (size_t)(t - 2) * QTE_IN_L : (conv_prev ? conv_prev + (size_t)(t + 1) * 8192 : NULL);
        const float *yt2 = (t >= 1) ? y + (size_t)(t - 1) * QTE_IN_L : (conv_prev ? conv_prev + (size_t)(t + 2) * 8192 : NULL);
        const float *yt3 = y + (size_t)t * QTE_IN_L;

        /* Q heads [0..2048) and K heads [2048..4096): conv1d + SiLU + immediate L2Norm */
        for (int hh = qh0; hh < qh1; hh++) {
            float *qh = q + ((size_t)t * QTE_LK + hh) * QTE_LD;
            float *kh = k + ((size_t)t * QTE_LK + hh) * QTE_LD;
            const int cq0 = hh * QTE_LD;
            const int ck0 = 2048 + hh * QTE_LD;
            double sq = 0.0, sk = 0.0;
#if defined(__aarch64__)
            float32x4_t vsq = vdupq_n_f32(0.f), vsk = vdupq_n_f32(0.f);
            for (int j = 0; j < QTE_LD; j += 4) {
                const int cq = cq0 + j;
                float32x4x4_t wq = vld4q_f32(cw + cq * 4);
                float32x4_t aq = vmulq_f32(wq.val[3], vld1q_f32(yt3 + cq));
                if (yt2) aq = vfmaq_f32(aq, wq.val[2], vld1q_f32(yt2 + cq));
                if (yt1) aq = vfmaq_f32(aq, wq.val[1], vld1q_f32(yt1 + cq));
                if (yt0) aq = vfmaq_f32(aq, wq.val[0], vld1q_f32(yt0 + cq));
                float32x4_t svq = qte_vsilu(aq);
                vst1q_f32(qh + j, svq);
                vsq = vfmaq_f32(vsq, svq, svq);

                const int ck = ck0 + j;
                float32x4x4_t wk = vld4q_f32(cw + ck * 4);
                float32x4_t ak = vmulq_f32(wk.val[3], vld1q_f32(yt3 + ck));
                if (yt2) ak = vfmaq_f32(ak, wk.val[2], vld1q_f32(yt2 + ck));
                if (yt1) ak = vfmaq_f32(ak, wk.val[1], vld1q_f32(yt1 + ck));
                if (yt0) ak = vfmaq_f32(ak, wk.val[0], vld1q_f32(yt0 + ck));
                float32x4_t svk = qte_vsilu(ak);
                vst1q_f32(kh + j, svk);
                vsk = vfmaq_f32(vsk, svk, svk);
            }
            sq = (double)vaddvq_f32(vsq);
            sk = (double)vaddvq_f32(vsk);
            const float iq = (1.f / sqrtf((float)sq + QTE_EPS)) * inv_sqrt_d;
            const float ik = 1.f / sqrtf((float)sk + QTE_EPS);
            const float32x4_t viq = vdupq_n_f32(iq), vik = vdupq_n_f32(ik);
            for (int j = 0; j < QTE_LD; j += 8) {
                vst1q_f32(qh + j, vmulq_f32(vld1q_f32(qh + j), viq));
                vst1q_f32(qh + j + 4, vmulq_f32(vld1q_f32(qh + j + 4), viq));
                vst1q_f32(kh + j, vmulq_f32(vld1q_f32(kh + j), vik));
                vst1q_f32(kh + j + 4, vmulq_f32(vld1q_f32(kh + j + 4), vik));
            }
#else
            for (int j = 0; j < QTE_LD; j++) {
                const int cq = cq0 + j;
                const float *wcq = cw + cq * 4;
                float sqv = wcq[3] * yt3[cq];
                if (yt2) sqv += wcq[2] * yt2[cq];
                if (yt1) sqv += wcq[1] * yt1[cq];
                if (yt0) sqv += wcq[0] * yt0[cq];
                sqv = qte_silu(sqv);
                qh[j] = sqv;
                sq += (double)sqv * (double)sqv;

                const int ck = ck0 + j;
                const float *wck = cw + ck * 4;
                float skv = wck[3] * yt3[ck];
                if (yt2) skv += wck[2] * yt2[ck];
                if (yt1) skv += wck[1] * yt1[ck];
                if (yt0) skv += wck[0] * yt0[ck];
                skv = qte_silu(skv);
                kh[j] = skv;
                sk += (double)skv * (double)skv;
            }
            const float iq = (1.f / sqrtf((float)sq + QTE_EPS)) * inv_sqrt_d;
            const float ik = 1.f / sqrtf((float)sk + QTE_EPS);
            for (int j = 0; j < QTE_LD; j++) { qh[j] *= iq; kh[j] *= ik; }
#endif
        }

        /* V heads [4096..8192): conv1d + SiLU */
        for (int hv = vh0; hv < vh1; hv++) {
            float *vh = v + ((size_t)t * QTE_LV + hv) * QTE_LD;
            const int cv0 = 4096 + hv * QTE_LD;
#if defined(__aarch64__)
            for (int j = 0; j < QTE_LD; j += 4) {
                const int cv = cv0 + j;
                float32x4x4_t wv = vld4q_f32(cw + cv * 4);
                float32x4_t av = vmulq_f32(wv.val[3], vld1q_f32(yt3 + cv));
                if (yt2) av = vfmaq_f32(av, wv.val[2], vld1q_f32(yt2 + cv));
                if (yt1) av = vfmaq_f32(av, wv.val[1], vld1q_f32(yt1 + cv));
                if (yt0) av = vfmaq_f32(av, wv.val[0], vld1q_f32(yt0 + cv));
                vst1q_f32(vh + j, qte_vsilu(av));
            }
#else
            for (int j = 0; j < QTE_LD; j++) {
                const int cv = cv0 + j;
                const float *wcv = cw + cv * 4;
                float sv = wcv[3] * yt3[cv];
                if (yt2) sv += wcv[2] * yt2[cv];
                if (yt1) sv += wcv[1] * yt1[cv];
                if (yt0) sv += wcv[0] * yt0[cv];
                vh[j] = qte_silu(sv);
            }
#endif
        }

        if (idx == 0) {
#if defined(__aarch64__)
            const float32x4_t v20 = vdupq_n_f32(20.f);
            const float32x4_t vone = vdupq_n_f32(1.f);
            for (int hh = 0; hh < QTE_LV; hh += 4) {
                float32x4_t bv = vld1q_f32(yt3 + 12288 + hh);
                vst1q_f32(be + t * QTE_LV + hh, qte_vsigm(bv));
                float32x4_t sp = vaddq_f32(vld1q_f32(yt3 + 12320 + hh), vld1q_f32(dtb + hh));
                float32x4_t neg_ea = vnegq_f32(qte_vexpf(vld1q_f32(alog + hh)));
                float sp_s[4], ea_s[4], g_s[4];
                vst1q_f32(sp_s, sp);
                vst1q_f32(ea_s, neg_ea);
                for (int lane = 0; lane < 4; lane++) {
                    const float s = sp_s[lane];
                    g_s[lane] = ea_s[lane] * (s > 20.f ? s : log1pf(expf(s)));
                }
                vst1q_f32(g + t * QTE_LV + hh, vld1q_f32(g_s));
                (void)v20; (void)vone;
            }
#else
            for (int hh = 0; hh < QTE_LV; hh++) {
                const float bv = yt3[12288 + hh], av = yt3[12320 + hh];
                be[t * QTE_LV + hh] = qte_sigm(bv);
                const float sp = av + dtb[hh];
                g[t * QTE_LV + hh] = -expf(alog[hh]) * (sp > 20.f ? sp : log1pf(expf(sp)));
            }
#endif
        }
    }
}

static inline void qte_gdn_pre_slice(
        const float *y, const float *cw, const float *dtb, const float *alog,
        float *q, float *k, float *v, float *g, float *be,
        int T, int idx, int nt) {
    qte_gdn_pre_slice_ctx(y, NULL, cw, dtb, alog, q, k, v, g, be, T, idx, nt);
}

/* Fused L1D-tiled Gated DeltaNet recurrence + per-head RMSNorm * silu(z) -> mix.
 * Supports optional prefix state restore (init_S) and prefix state snapshot (save_S at save_t). */
static inline void qte_gdn_head_fused_ctx(
        const float *q_all, const float *k_all, const float *v_all,
        const float *g_all, const float *beta_all,
        const float *y_all, const float *nw, float *mix_all,
        int T, int h, float *S,
        const float *init_S, float *save_S, int save_t) {
    const int hk = h / (QTE_LV / QTE_LK);
    const size_t s_bytes = (size_t)QTE_LD * QTE_LD * sizeof(float);
    if (init_S) memcpy(S, init_S, s_bytes);
    else memset(S, 0, s_bytes);
    float oh[QTE_LD];
    for (int t = 0; t < T; t++) {
        const float *q = q_all + ((size_t)t * QTE_LK + hk) * QTE_LD;
        const float *k = k_all + ((size_t)t * QTE_LK + hk) * QTE_LD;
        const float *v = v_all + ((size_t)t * QTE_LV + h) * QTE_LD;
        const float dec = expf(g_all[t * QTE_LV + h]);
        const float be = beta_all[t * QTE_LV + h];
#if defined(__aarch64__)
        const float32x4_t vdec = vdupq_n_f32(dec);
        const float32x4_t vbe = vdupq_n_f32(be);
        float32x4_t sq0 = vdupq_n_f32(0.f), sq1 = vdupq_n_f32(0.f);
        for (int c = 0; c < QTE_LD; c += 32) {
            float *Sc = S + (size_t)c * QTE_LD;
            float32x4_t m0 = vdupq_n_f32(0.f), m1 = vdupq_n_f32(0.f);
            float32x4_t m2 = vdupq_n_f32(0.f), m3 = vdupq_n_f32(0.f);
            float32x4_t m4 = vdupq_n_f32(0.f), m5 = vdupq_n_f32(0.f);
            float32x4_t m6 = vdupq_n_f32(0.f), m7 = vdupq_n_f32(0.f);
            /* Pass 1 (2-row unrolled read-only S): hides FMA latency across dual accumulators. */
            float32x4_t n0 = vdupq_n_f32(0.f), n1 = vdupq_n_f32(0.f);
            float32x4_t n2 = vdupq_n_f32(0.f), n3 = vdupq_n_f32(0.f);
            float32x4_t n4 = vdupq_n_f32(0.f), n5 = vdupq_n_f32(0.f);
            float32x4_t n6 = vdupq_n_f32(0.f), n7 = vdupq_n_f32(0.f);
            for (int i = 0; i < QTE_LD; i += 2) {
                const float *r0 = Sc + (size_t)i * 32;
                const float *r1 = r0 + 32;
                const float32x4_t vk0 = vdupq_n_f32(k[i]);
                const float32x4_t vk1 = vdupq_n_f32(k[i + 1]);
                m0 = vfmaq_f32(m0, vld1q_f32(r0 + 0), vk0);   n0 = vfmaq_f32(n0, vld1q_f32(r1 + 0), vk1);
                m1 = vfmaq_f32(m1, vld1q_f32(r0 + 4), vk0);   n1 = vfmaq_f32(n1, vld1q_f32(r1 + 4), vk1);
                m2 = vfmaq_f32(m2, vld1q_f32(r0 + 8), vk0);   n2 = vfmaq_f32(n2, vld1q_f32(r1 + 8), vk1);
                m3 = vfmaq_f32(m3, vld1q_f32(r0 + 12), vk0);  n3 = vfmaq_f32(n3, vld1q_f32(r1 + 12), vk1);
                m4 = vfmaq_f32(m4, vld1q_f32(r0 + 16), vk0);  n4 = vfmaq_f32(n4, vld1q_f32(r1 + 16), vk1);
                m5 = vfmaq_f32(m5, vld1q_f32(r0 + 20), vk0);  n5 = vfmaq_f32(n5, vld1q_f32(r1 + 20), vk1);
                m6 = vfmaq_f32(m6, vld1q_f32(r0 + 24), vk0);  n6 = vfmaq_f32(n6, vld1q_f32(r1 + 24), vk1);
                m7 = vfmaq_f32(m7, vld1q_f32(r0 + 28), vk0);  n7 = vfmaq_f32(n7, vld1q_f32(r1 + 28), vk1);
            }
            m0 = vaddq_f32(m0, n0); m1 = vaddq_f32(m1, n1); m2 = vaddq_f32(m2, n2); m3 = vaddq_f32(m3, n3);
            m4 = vaddq_f32(m4, n4); m5 = vaddq_f32(m5, n5); m6 = vaddq_f32(m6, n6); m7 = vaddq_f32(m7, n7);
            const float32x4_t d0 = vmulq_f32(vfmsq_f32(vld1q_f32(v + c + 0), m0, vdec), vbe);
            const float32x4_t d1 = vmulq_f32(vfmsq_f32(vld1q_f32(v + c + 4), m1, vdec), vbe);
            const float32x4_t d2 = vmulq_f32(vfmsq_f32(vld1q_f32(v + c + 8), m2, vdec), vbe);
            const float32x4_t d3 = vmulq_f32(vfmsq_f32(vld1q_f32(v + c + 12), m3, vdec), vbe);
            const float32x4_t d4 = vmulq_f32(vfmsq_f32(vld1q_f32(v + c + 16), m4, vdec), vbe);
            const float32x4_t d5 = vmulq_f32(vfmsq_f32(vld1q_f32(v + c + 20), m5, vdec), vbe);
            const float32x4_t d6 = vmulq_f32(vfmsq_f32(vld1q_f32(v + c + 24), m6, vdec), vbe);
            const float32x4_t d7 = vmulq_f32(vfmsq_f32(vld1q_f32(v + c + 28), m7, vdec), vbe);
            float32x4_t o0 = vdupq_n_f32(0.f), o1 = vdupq_n_f32(0.f);
            float32x4_t o2 = vdupq_n_f32(0.f), o3 = vdupq_n_f32(0.f);
            float32x4_t o4 = vdupq_n_f32(0.f), o5 = vdupq_n_f32(0.f);
            float32x4_t o6 = vdupq_n_f32(0.f), o7 = vdupq_n_f32(0.f);
            /* Pass 2 (single RMW on S): S = S * dec + k * d; o = S^T * q. */
            for (int i = 0; i < QTE_LD; i++) {
                float *row = Sc + (size_t)i * 32;
                const float32x4_t vki = vdupq_n_f32(k[i]);
                const float32x4_t vqi = vdupq_n_f32(q[i]);
                float32x4_t r0 = vfmaq_f32(vmulq_f32(vld1q_f32(row + 0), vdec), vki, d0);
                float32x4_t r1 = vfmaq_f32(vmulq_f32(vld1q_f32(row + 4), vdec), vki, d1);
                float32x4_t r2 = vfmaq_f32(vmulq_f32(vld1q_f32(row + 8), vdec), vki, d2);
                float32x4_t r3 = vfmaq_f32(vmulq_f32(vld1q_f32(row + 12), vdec), vki, d3);
                float32x4_t r4 = vfmaq_f32(vmulq_f32(vld1q_f32(row + 16), vdec), vki, d4);
                float32x4_t r5 = vfmaq_f32(vmulq_f32(vld1q_f32(row + 20), vdec), vki, d5);
                float32x4_t r6 = vfmaq_f32(vmulq_f32(vld1q_f32(row + 24), vdec), vki, d6);
                float32x4_t r7 = vfmaq_f32(vmulq_f32(vld1q_f32(row + 28), vdec), vki, d7);
                vst1q_f32(row + 0, r0);  vst1q_f32(row + 4, r1);
                vst1q_f32(row + 8, r2);  vst1q_f32(row + 12, r3);
                vst1q_f32(row + 16, r4); vst1q_f32(row + 20, r5);
                vst1q_f32(row + 24, r6); vst1q_f32(row + 28, r7);
                o0 = vfmaq_f32(o0, r0, vqi); o1 = vfmaq_f32(o1, r1, vqi);
                o2 = vfmaq_f32(o2, r2, vqi); o3 = vfmaq_f32(o3, r3, vqi);
                o4 = vfmaq_f32(o4, r4, vqi); o5 = vfmaq_f32(o5, r5, vqi);
                o6 = vfmaq_f32(o6, r6, vqi); o7 = vfmaq_f32(o7, r7, vqi);
            }
            vst1q_f32(oh + c + 0, o0);  vst1q_f32(oh + c + 4, o1);
            vst1q_f32(oh + c + 8, o2);  vst1q_f32(oh + c + 12, o3);
            vst1q_f32(oh + c + 16, o4); vst1q_f32(oh + c + 20, o5);
            vst1q_f32(oh + c + 24, o6); vst1q_f32(oh + c + 28, o7);
            sq0 = vfmaq_f32(sq0, o0, o0); sq1 = vfmaq_f32(sq1, o1, o1);
            sq0 = vfmaq_f32(sq0, o2, o2); sq1 = vfmaq_f32(sq1, o3, o3);
            sq0 = vfmaq_f32(sq0, o4, o4); sq1 = vfmaq_f32(sq1, o5, o5);
            sq0 = vfmaq_f32(sq0, o6, o6); sq1 = vfmaq_f32(sq1, o7, o7);
        }
        const float kk = 1.f / sqrtf(vaddvq_f32(vaddq_f32(sq0, sq1)) / (float)QTE_LD + QTE_EPS);
#else
        float mem[QTE_LD], d[QTE_LD];
        for (int j = 0; j < QTE_LD; j++) mem[j] = 0.f;
        for (int i = 0; i < QTE_LD; i++) {
            float *row = S + (size_t)i * QTE_LD;
            const float ki = k[i];
            for (int j = 0; j < QTE_LD; j++) { row[j] *= dec; mem[j] += row[j] * ki; }
        }
        for (int j = 0; j < QTE_LD; j++) { d[j] = (v[j] - mem[j]) * be; oh[j] = 0.f; }
        for (int i = 0; i < QTE_LD; i++) {
            float *row = S + (size_t)i * QTE_LD;
            const float ki = k[i], qi = q[i];
            for (int j = 0; j < QTE_LD; j++) { row[j] += ki * d[j]; oh[j] += row[j] * qi; }
        }
        double sq = 0.0;
        for (int j = 0; j < QTE_LD; j++) sq += (double)oh[j] * oh[j];
        const float kk = 1.f / sqrtf((float)(sq / QTE_LD) + QTE_EPS);
#endif
        if (save_S && t + 1 == save_t) memcpy(save_S, S, s_bytes);
        const float *z = y_all + (size_t)t * QTE_IN_L + 8192 + h * QTE_LD;
        float *m = mix_all + (size_t)t * QTE_D + h * QTE_LD;
#if defined(__aarch64__)
        const float32x4_t vkk = vdupq_n_f32(kk);
        for (int j = 0; j < QTE_LD; j += 4) {
            float32x4_t vo = vmulq_f32(vmulq_f32(vld1q_f32(oh + j), vkk), vld1q_f32(nw + j));
            vst1q_f32(m + j, vmulq_f32(vo, qte_vsilu(vld1q_f32(z + j))));
        }
#else
        for (int j = 0; j < QTE_LD; j++) m[j] = oh[j] * kk * nw[j] * qte_silu(z[j]);
#endif
    }
}

static inline void qte_gdn_head_fused(
        const float *q_all, const float *k_all, const float *v_all,
        const float *g_all, const float *beta_all,
        const float *y_all, const float *nw, float *mix_all,
        int T, int h, float *S) {
    qte_gdn_head_fused_ctx(q_all, k_all, v_all, g_all, beta_all, y_all, nw, mix_all, T, h, S, NULL, NULL, 0);
}

/* Causal attention for a single query head hh over T tokens, optionally attending
 * over a cached prefix KV (k_pfx, v_pfx of length P) before the T suffix tokens. */
static inline void qte_attn_head_ctx(
        const float *q_all, const float *k_all, const float *v_all, const float *gt_all,
        const float *k_pfx, const float *v_pfx, int P,
        float *mix_all, int T, int hh, float *att_p) {
    const int hk = hh / (QTE_H / QTE_KV);
    const float sc = 1.f / sqrtf((float)QTE_HD);
    float acc[QTE_HD];
    for (int t = 0; t < T; t++) {
        const float *qh = q_all + ((size_t)t * QTE_H + hh) * QTE_HD;
        const int total_u = P + t + 1;
        float mxv = -1e30f;
        for (int u = 0; u < total_u; u++) {
            const float *kh = (u < P)
                ? k_pfx + ((size_t)u * QTE_KV + hk) * QTE_HD
                : k_all + ((size_t)(u - P) * QTE_KV + hk) * QTE_HD;
            float d = 0.f;
#if defined(__aarch64__)
            float32x4_t s0 = vdupq_n_f32(0.f), s1 = vdupq_n_f32(0.f);
            float32x4_t s2 = vdupq_n_f32(0.f), s3 = vdupq_n_f32(0.f);
            for (int j = 0; j < QTE_HD; j += 16) {
                s0 = vfmaq_f32(s0, vld1q_f32(qh + j), vld1q_f32(kh + j));
                s1 = vfmaq_f32(s1, vld1q_f32(qh + j + 4), vld1q_f32(kh + j + 4));
                s2 = vfmaq_f32(s2, vld1q_f32(qh + j + 8), vld1q_f32(kh + j + 8));
                s3 = vfmaq_f32(s3, vld1q_f32(qh + j + 12), vld1q_f32(kh + j + 12));
            }
            d = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
#else
            for (int j = 0; j < QTE_HD; j++) d += qh[j] * kh[j];
#endif
            const float score = d * sc;
            att_p[u] = score;
            if (score > mxv) mxv = score;
        }
        float z = 0.f;
        for (int u = 0; u < total_u; u++) {
            const float e = expf(att_p[u] - mxv);
            att_p[u] = e;
            z += e;
        }
        const float invz = 1.f / z;
        memset(acc, 0, sizeof(acc));
        for (int u = 0; u < total_u; u++) {
            const float w = att_p[u] * invz;
            const float *vh = (u < P)
                ? v_pfx + ((size_t)u * QTE_KV + hk) * QTE_HD
                : v_all + ((size_t)(u - P) * QTE_KV + hk) * QTE_HD;
#if defined(__aarch64__)
            const float32x4_t vw = vdupq_n_f32(w);
            for (int j = 0; j < QTE_HD; j += 16) {
                vst1q_f32(acc + j, vfmaq_f32(vld1q_f32(acc + j), vw, vld1q_f32(vh + j)));
                vst1q_f32(acc + j + 4, vfmaq_f32(vld1q_f32(acc + j + 4), vw, vld1q_f32(vh + j + 4)));
                vst1q_f32(acc + j + 8, vfmaq_f32(vld1q_f32(acc + j + 8), vw, vld1q_f32(vh + j + 8)));
                vst1q_f32(acc + j + 12, vfmaq_f32(vld1q_f32(acc + j + 12), vw, vld1q_f32(vh + j + 12)));
            }
#else
            for (int j = 0; j < QTE_HD; j++) acc[j] += w * vh[j];
#endif
        }
        float *m = mix_all + (size_t)t * QTE_D + hh * QTE_HD;
        const float *gh = gt_all + ((size_t)t * QTE_H + hh) * QTE_HD;
#if defined(__aarch64__)
        for (int j = 0; j < QTE_HD; j += 4) {
            vst1q_f32(m + j, vmulq_f32(vld1q_f32(acc + j), qte_vsigm(vld1q_f32(gh + j))));
        }
#else
        for (int j = 0; j < QTE_HD; j++) m[j] = acc[j] * qte_sigm(gh[j]);
#endif
    }
}

static inline void qte_attn_head(
        const float *q_all, const float *k_all, const float *v_all, const float *gt_all,
        float *mix_all, int T, int hh, float *att_p) {
    qte_attn_head_ctx(q_all, k_all, v_all, gt_all, NULL, NULL, 0, mix_all, T, hh, att_p);
}

/* Bidirectional multi-head attention for MOSS text refiner (24 heads x 128 dim = 3072). */
static inline void qte_refine_attn_head(
        const float *q_all, const float *k_all, const float *v_all,
        float *att_all, int T, int hh, float *sc_buf) {
    const float sc = 1.f / sqrtf((float)REFINE_HD);
    float acc[REFINE_HD];
    for (int i = 0; i < T; i++) {
        const float *qh = q_all + (size_t)i * REFINE_D + hh * REFINE_HD;
        float mxv = -1e30f;
        for (int j = 0; j < T; j++) {
            const float *kh = k_all + (size_t)j * REFINE_D + hh * REFINE_HD;
            float d = 0.f;
#if defined(__aarch64__)
            float32x4_t s0 = vdupq_n_f32(0.f), s1 = vdupq_n_f32(0.f);
            float32x4_t s2 = vdupq_n_f32(0.f), s3 = vdupq_n_f32(0.f);
            for (int c = 0; c < REFINE_HD; c += 16) {
                s0 = vfmaq_f32(s0, vld1q_f32(qh + c), vld1q_f32(kh + c));
                s1 = vfmaq_f32(s1, vld1q_f32(qh + c + 4), vld1q_f32(kh + c + 4));
                s2 = vfmaq_f32(s2, vld1q_f32(qh + c + 8), vld1q_f32(kh + c + 8));
                s3 = vfmaq_f32(s3, vld1q_f32(qh + c + 12), vld1q_f32(kh + c + 12));
            }
            d = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
#else
            for (int c = 0; c < REFINE_HD; c++) d += qh[c] * kh[c];
#endif
            const float score = d * sc;
            sc_buf[j] = score;
            if (score > mxv) mxv = score;
        }
        float z = 0.f;
        for (int j = 0; j < T; j++) {
            const float e = expf(sc_buf[j] - mxv);
            sc_buf[j] = e;
            z += e;
        }
        const float invz = 1.f / z;
        memset(acc, 0, sizeof(acc));
        for (int j = 0; j < T; j++) {
            const float w = sc_buf[j] * invz;
            const float *vh = v_all + (size_t)j * REFINE_D + hh * REFINE_HD;
#if defined(__aarch64__)
            const float32x4_t vw = vdupq_n_f32(w);
            for (int c = 0; c < REFINE_HD; c += 16) {
                vst1q_f32(acc + c, vfmaq_f32(vld1q_f32(acc + c), vw, vld1q_f32(vh + c)));
                vst1q_f32(acc + c + 4, vfmaq_f32(vld1q_f32(acc + c + 4), vw, vld1q_f32(vh + c + 4)));
                vst1q_f32(acc + c + 8, vfmaq_f32(vld1q_f32(acc + c + 8), vw, vld1q_f32(vh + c + 8)));
                vst1q_f32(acc + c + 12, vfmaq_f32(vld1q_f32(acc + c + 12), vw, vld1q_f32(vh + c + 12)));
            }
#else
            for (int c = 0; c < REFINE_HD; c++) acc[c] += w * vh[c];
#endif
        }
        memcpy(att_all + (size_t)i * REFINE_D + hh * REFINE_HD, acc, sizeof(acc));
    }
}
