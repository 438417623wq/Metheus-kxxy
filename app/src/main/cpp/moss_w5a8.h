#pragma once
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

/* W5A8 + sub-block rescaling format (Plan A: block-64 uint8 scale, shift = 3, m_b in [1..68]).
 * Single matrix size: n / 2 + n / 8 + n / 32 (= 21 * n / 32 = 0.65625 B/weight).
 *   1) Weight data [0 .. n*5/8): (g, kt) slices of 1280 B (10 x 128 B HVX vectors):
 *      - [0..1023]:  8 vectors nibble-packed low 4 bits of (q5 + 16), 2 s5 vectors/byte.
 *      - [1024..1279]: 2 vectors bit-4 plane (vec 8 = h0 bits 0..7, vec 9 = h1 bits 0..7).
 *   2) Metadata [n*5/8 .. n*21/32): per group g, nb * 64 B (K=3072: 6144 B, K=2048: 4096 B):
 *      - [0..255]:    cs_raw[64] (fp32, D8 = amax / 127.0f)
 *      - [256..511]:  cs_adj[64] (fp32, D8 * (1 << p))
 *      - [512..1535]: bias1024 (HMX int8 bias banks computed from exact rescaled w_s8)
 *      - [1536..1536 + (nb/2)*64): uint8_t sub-block scales m_b[sb][64] (h=0 cols 0..31, h=1 cols 32..63).
 */

enum {
    MOSS_W5A8_SHIFT = 3,
    MOSS_W5A8_RND = 4,
    MOSS_W5A8_MMAX = 68,
    MOSS_W5A8_BYTES = 74317824
};

static const float MOSS_W5_RS32[32] = {
     1.f,  1.f,  1.f, -1.f,  1.f,  1.f, -1.f,  1.f,
     1.f,  1.f,  1.f, -1.f, -1.f, -1.f,  1.f, -1.f,
     1.f,  1.f,  1.f, -1.f,  1.f,  1.f, -1.f,  1.f,
    -1.f, -1.f, -1.f,  1.f,  1.f,  1.f, -1.f,  1.f,
};

static inline size_t moss_w5_bytes(size_t n) { return n / 2 + n / 8 + n / 32; }

static inline int moss_w5_clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : v > hi ? hi : v;
}

/* Exact fixed-point rescaling matching DSP HVX deq_i5_to_i8_worker:
 * w_s8 = clamp((q5 * m_b + 4) >> 3, -127, 127) with two's-complement arithmetic right shift. */
static inline int8_t moss_w5_rescale_elem(int q5, uint8_t mb) {
    const int32_t prod = (int32_t)q5 * (int32_t)mb + MOSS_W5A8_RND;
    const int32_t v = prod < 0 ? -(((-prod) + 7) >> MOSS_W5A8_SHIFT) : (prod >> MOSS_W5A8_SHIFT);
    return (int8_t)moss_w5_clamp_i(v, -127, 127);
}

/* Forward Rudin-Shapiro FWHT-32 on 32 floats with 1/8 normalization (matching quant_i8_part). */
static inline float moss_w5_fwht32_col(const __fp16 *blk, float *dst32) {
#if defined(__aarch64__)
    float raw[32];
    for (int kk = 0; kk < 32; kk++) raw[kk] = (float)blk[32 * (kk & ~1) + (kk & 1)];
    const float32x4_t v0125 = vdupq_n_f32(0.125f);
    float32x4_t x[8];
    for (int i = 0; i < 8; i++) {
        x[i] = vmulq_f32(vmulq_f32(vld1q_f32(raw + i * 4), vld1q_f32(MOSS_W5_RS32 + i * 4)), v0125);
    }
    /* Stage len = 1: butterflies within adjacent pairs (0,1) and (2,3). */
    for (int i = 0; i < 8; i++) {
        float32x4_t e = vtrn1q_f32(x[i], x[i]);
        float32x4_t o = vtrn2q_f32(x[i], x[i]);
        float32x4_t s = vaddq_f32(e, o);
        float32x4_t d = vsubq_f32(e, o);
        x[i] = vtrn1q_f32(s, d);
    }
    /* Stage len = 2: butterflies between (0,1) and (2,3). */
    for (int i = 0; i < 8; i++) {
        float32x2_t lo = vget_low_f32(x[i]), hi = vget_high_f32(x[i]);
        x[i] = vcombine_f32(vadd_f32(lo, hi), vsub_f32(lo, hi));
    }
    /* Stage len = 4 */
    for (int i = 0; i < 8; i += 2) {
        float32x4_t a = x[i], b = x[i + 1];
        x[i] = vaddq_f32(a, b);
        x[i + 1] = vsubq_f32(a, b);
    }
    /* Stage len = 8 */
    for (int i = 0; i < 8; i += 4) {
        for (int j = 0; j < 2; j++) {
            float32x4_t a = x[i + j], b = x[i + j + 2];
            x[i + j] = vaddq_f32(a, b);
            x[i + j + 2] = vsubq_f32(a, b);
        }
    }
    /* Stage len = 16 */
    float32x4_t vm = vdupq_n_f32(0.f);
    for (int j = 0; j < 4; j++) {
        float32x4_t a = x[j], b = x[j + 4];
        float32x4_t s = vaddq_f32(a, b);
        float32x4_t d = vsubq_f32(a, b);
        vst1q_f32(dst32 + j * 4, s);
        vst1q_f32(dst32 + (j + 4) * 4, d);
        vm = vmaxq_f32(vm, vabsq_f32(s));
        vm = vmaxq_f32(vm, vabsq_f32(d));
    }
    return vmaxvq_f32(vm);
#else
    float v[32];
    for (int kk = 0; kk < 32; kk++) v[kk] = (float)blk[32 * (kk & ~1) + (kk & 1)] * MOSS_W5_RS32[kk] * 0.125f;
    for (int len = 1; len < 32; len <<= 1) {
        for (int i = 0; i < 32; i += len * 2) {
            for (int j = 0; j < len; j++) {
                float a = v[i + j], b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    float amax = 0.f;
    for (int kk = 0; kk < 32; kk++) {
        dst32[kk] = v[kk];
        float av = fabsf(v[kk]);
        if (av > amax) amax = av;
    }
    return amax;
#endif
}

/* Find MSE-optimal uint8_t m_b in [1..68] for one 64-element sub-block normalized by iD8. */
static inline uint8_t moss_w5_opt_mb64(const float *rot64, float iD8) {
    float srot[64];
    float bmax = 0.f;
#if defined(__aarch64__)
    const float32x4_t viD8 = vdupq_n_f32(iD8);
    float32x4_t vbm = vdupq_n_f32(0.f);
    for (int k = 0; k < 64; k += 4) {
        float32x4_t sr = vmulq_f32(vld1q_f32(rot64 + k), viD8);
        vst1q_f32(srot + k, sr);
        vbm = vmaxq_f32(vbm, vabsq_f32(sr));
    }
    bmax = vmaxvq_f32(vbm);
#else
    for (int k = 0; k < 64; k++) {
        float sr = rot64[k] * iD8;
        srot[k] = sr;
        float av = fabsf(sr);
        if (av > bmax) bmax = av;
    }
#endif
    if (bmax <= 0.f) return 1;
    const int m_init = moss_w5_clamp_i((int)lrintf(bmax * (8.f / 15.f)), 1, MOSS_W5A8_MMAX);
    const int lo_m = moss_w5_clamp_i(m_init - 8, 1, MOSS_W5A8_MMAX);
    const int hi_m = moss_w5_clamp_i(m_init + 4, 1, MOSS_W5A8_MMAX);
    int best_m = m_init;
    float best_se = 1e30f;
#if defined(__aarch64__)
    const int32x4_t vqmin = vdupq_n_s32(-16), vqmax = vdupq_n_s32(15);
    const int32x4_t vwmin = vdupq_n_s32(-127), vwmax = vdupq_n_s32(127);
    const int32x4_t vrnd = vdupq_n_s32(MOSS_W5A8_RND);
    for (int mb = lo_m; mb <= hi_m; mb++) {
        const float32x4_t vinv = vdupq_n_f32(8.f / (float)mb);
        const int32x4_t vmb = vdupq_n_s32(mb);
        float32x4_t acc0 = vdupq_n_f32(0.f), acc1 = vdupq_n_f32(0.f);
        for (int k = 0; k < 64; k += 8) {
            float32x4_t sr0 = vld1q_f32(srot + k);
            float32x4_t sr1 = vld1q_f32(srot + k + 4);
            int32x4_t q0 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(sr0, vinv)), vqmin), vqmax);
            int32x4_t q1 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(sr1, vinv)), vqmin), vqmax);
            int32x4_t w0 = vminq_s32(vmaxq_s32(vshrq_n_s32(vaddq_s32(vmulq_s32(q0, vmb), vrnd), MOSS_W5A8_SHIFT), vwmin), vwmax);
            int32x4_t w1 = vminq_s32(vmaxq_s32(vshrq_n_s32(vaddq_s32(vmulq_s32(q1, vmb), vrnd), MOSS_W5A8_SHIFT), vwmin), vwmax);
            float32x4_t d0 = vsubq_f32(vcvtq_f32_s32(w0), sr0);
            float32x4_t d1 = vsubq_f32(vcvtq_f32_s32(w1), sr1);
            acc0 = vfmaq_f32(acc0, d0, d0);
            acc1 = vfmaq_f32(acc1, d1, d1);
        }
        const float se = vaddvq_f32(vaddq_f32(acc0, acc1));
        if (se < best_se) { best_se = se; best_m = mb; }
    }
#else
    for (int mb = lo_m; mb <= hi_m; mb++) {
        const float inv_step = 8.f / (float)mb;
        float se = 0.f;
        for (int k = 0; k < 64; k++) {
            const int q5 = moss_w5_clamp_i((int)lrintf(srot[k] * inv_step), -16, 15);
            const float diff = (float)moss_w5_rescale_elem(q5, (uint8_t)mb) - srot[k];
            se += diff * diff;
        }
        if (se < best_se) { best_se = se; best_m = mb; }
    }
#endif
    return (uint8_t)best_m;
}

/* Quantize and pack groups [g0, g1) of one FP16 weight matrix [K x N] into W5A8 layout.
 * Optionally writes the exact rescaled s8 weights into opt_w_s8 (if non-NULL, size = n) for parity tests. */
static inline int moss_w5_quant_range(const __fp16 *s16, uint8_t *d8, size_t n, int K_i,
                                       size_t g0, size_t g1, int8_t *opt_w_s8) {
    const size_t K = (size_t)K_i, nb = K / 32, nsb = nb / 2;
    uint8_t *meta_base = d8 + n / 2 + n / 8;
    float *rot = (float *)malloc(K * sizeof(float));
    int8_t *grp_q5 = (int8_t *)malloc(nb * 2048);
    if (!rot || !grp_q5) { free(rot); free(grp_q5); return -1; }

    for (size_t g = g0; g < g1; g++) {
        uint8_t *mg_b = meta_base + g * nb * 64;
        uint32_t *mg = (uint32_t *)mg_b;
        uint8_t *sc_tbl = mg_b + 1536;
        memset(mg_b, 0, nb * 64);
        memset(grp_q5, 0, nb * 2048);

        for (size_t h = 0; h < 2; h++) {
            const __fp16 *strip = s16 + (g * 2 + h) * nb * 1024;
            for (int c = 0; c < 32; c++) {
                float amax = 0.f;
                for (size_t kt = 0; kt < nb; kt++) {
                    const float bmax = moss_w5_fwht32_col(strip + kt * 1024 + 2 * c, rot + kt * 32);
                    if (bmax > amax) amax = bmax;
                }
                float d = amax / 127.f;
                if (d <= 0.f) d = 1.f;
                const float iD8 = 1.f / d;
                int32_t sum_w = 0, l1_w = 0;

                for (size_t sb = 0; sb < nsb; sb++) {
                    const uint8_t mb = moss_w5_opt_mb64(rot + sb * 64, iD8);
                    sc_tbl[sb * 64 + h * 32 + (size_t)c] = mb;
                    const float inv_step = (8.f / (float)mb) * iD8;
                    for (size_t sub = 0; sub < 2; sub++) {
                        const size_t kt = sb * 2 + sub;
                        int8_t *dst_q5 = grp_q5 + (kt * 2 + h) * 1024;
                        int8_t *dst_s8 = opt_w_s8 ? opt_w_s8 + ((g * nb + kt) * 2 + h) * 1024 : NULL;
                        for (int kk = 0; kk < 32; kk++) {
                            const float fv = rot[kt * 32 + (size_t)kk] * inv_step;
                            const int q5 = moss_w5_clamp_i((int)lrintf(fv), -16, 15);
                            const int8_t w8 = moss_w5_rescale_elem(q5, mb);
                            const size_t idx = (size_t)(128 * (kk >> 2) + 4 * c + (kk & 3));
                            dst_q5[idx] = (int8_t)q5;
                            if (dst_s8) dst_s8[idx] = w8;
                            sum_w += (int32_t)w8;
                            l1_w += w8 < 0 ? -(int32_t)w8 : (int32_t)w8;
                        }
                    }
                }

                const uint32_t max_mag = (uint32_t)l1_w << 7;
                int p = 17 - (max_mag ? __builtin_clz(max_mag) : 32);
                if (p < 0) p = 0;
                const int32_t rnd = (1 << p) >> 1;
                const int32_t ib = (32768 << p) + rnd - sum_w * 128;
                const float cs_adj = d * (float)(1u << p);
                const int32_t s_hi = (16 - p) << 10, s_lo = (24 - p) << 10;
                uint32_t du, cu;
                memcpy(&du, &d, 4);
                memcpy(&cu, &cs_adj, 4);
                mg[h * 32 + (size_t)c] = du;
                mg[64 + h * 32 + (size_t)c] = cu;
                const size_t base = 128 + h * 128;
                mg[base + 0 + (size_t)c] = (uint32_t)s_hi;
                mg[base + 32 + (size_t)c] = (uint32_t)ib;
                mg[base + 64 + (size_t)c] = (uint32_t)s_lo;
                mg[base + 96 + (size_t)c] = (uint32_t)ib;
            }
        }

        /* Pack 16 s5 vectors (2048 B) -> 8 lo4 vectors (1024 B) + 2 hi1 bit-plane vectors (256 B) per kt. */
        for (size_t kt = 0; kt < nb; kt++) {
            const int8_t *src_slice = grp_q5 + kt * 2048;
            uint8_t *dst_slice = d8 + (g * nb + kt) * 1280;
            for (int v = 0; v < 8; v++) {
                const int8_t *lo_v = src_slice + (2 * v) * 128;
                const int8_t *hi_v = src_slice + (2 * v + 1) * 128;
                uint8_t *out_v = dst_slice + v * 128;
                for (int i = 0; i < 128; i++) {
                    const uint8_t u0 = (uint8_t)(lo_v[i] + 16);
                    const uint8_t u1 = (uint8_t)(hi_v[i] + 16);
                    out_v[i] = (uint8_t)((u0 & 15u) | ((u1 & 15u) << 4));
                }
            }
            for (int h = 0; h < 2; h++) {
                uint8_t *hi_out = dst_slice + (8 + h) * 128;
                memset(hi_out, 0, 128);
                for (int k = 0; k < 8; k++) {
                    const int8_t *qv = src_slice + (h * 8 + k) * 128;
                    for (int i = 0; i < 128; i++) {
                        hi_out[i] |= (uint8_t)((((uint8_t)(qv[i] + 16) >> 4) & 1u) << k);
                    }
                }
            }
        }
    }

    free(rot);
    free(grp_q5);
    return 0;
}

/* Exact scalar simulation of DSP HVX deq_i5_to_i8_worker (bit-exact unpack + rescale). */
static inline void moss_w5_dsp_unpack_group(const uint8_t *mat_w5, size_t n, int K_i,
                                            size_t g, int8_t *dst_s8) {
    const size_t nb = (size_t)K_i / 32;
    const uint8_t *src = mat_w5 + g * nb * 1280;
    const uint8_t *mg = mat_w5 + n / 2 + n / 8 + g * nb * 64;
    const uint8_t *sc = mg + 1536;
    for (size_t b = 0; b < nb; b++) {
        const size_t sb = b >> 1;
        const uint8_t *sp = sc + sb * 64;
        const uint8_t *s = src + b * 1280;
        int8_t *d = dst_s8 + b * 2048;
        for (int h = 0; h < 2; h++) {
            const uint8_t *sl = s + h * 512;
            const uint8_t *hv = s + (8 + h) * 128;
            int8_t *dh = d + h * 1024;
            for (int v = 0; v < 4; v++) {
                const uint8_t *p = sl + v * 128;
                for (int i = 0; i < 128; i++) {
                    const uint8_t mb = sp[h * 32 + (i >> 2)];
                    const int b4_0 = ((hv[i] >> (2 * v)) & 1) << 4;
                    const int b4_1 = ((hv[i] >> (2 * v + 1)) & 1) << 4;
                    const int q0 = ((int)(p[i] & 15u) | b4_0) - 16;
                    const int q1 = ((int)(p[i] >> 4) | b4_1) - 16;
                    dh[(2 * v) * 128 + i] = moss_w5_rescale_elem(q0, mb);
                    dh[(2 * v + 1) * 128 + i] = moss_w5_rescale_elem(q1, mb);
                }
            }
        }
    }
}
