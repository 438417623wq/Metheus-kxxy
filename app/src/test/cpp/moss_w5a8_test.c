#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../../main/dsp/moss_rpc.h"
#include "../../main/cpp/moss_w5a8.h"

#ifdef NDEBUG
#error Test with -UNDEBUG so assertions always run
#endif

static float fp16_bits_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x3ffu;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            uint32_t mm = m, ee = 127 - 14;
            while (!(mm & 0x400u)) { mm <<= 1; --ee; }
            u = s | (ee << 23) | ((mm & 0x3ffu) << 13);
        }
    } else if (e == 31) u = s | 0x7f800000u | (m << 13);
    else u = s | ((e + (127 - 15)) << 23) | (m << 13);
    float f; memcpy(&f, &u, 4); return f;
}

static void deq_q4_to_fp16(const uint8_t *src, __fp16 *dst, size_t n) {
    const uint16_t *sc = (const uint16_t *)(src + n / 2);
    for (size_t b = 0; b < n / 1024; b++) {
        for (int e = 0; e < 1024; e++) {
            const int k = e / 256, i = e % 256;
            const uint8_t v = src[b * 512 + k * 128 + (i & 127)];
            const int q = (i < 128 ? (v & 15) : (v >> 4)) - 8;
            dst[b * 1024 + e] = (__fp16)(fp16_bits_to_f32(sc[b * 32 + (e & 63) / 2]) * (float)q);
        }
    }
}

/* Host reference for the HVX cross-lane vshuffle used by the W5A8 scale expansion. */
static void ref_vshuffle(const uint8_t *vu, const uint8_t *vv, uint32_t rt,
                         uint8_t lo[128], uint8_t hi[128]) {
    memcpy(lo, vv, 128);
    memcpy(hi, vu, 128);
    for (uint32_t offset = 1; offset < 128; offset <<= 1) {
        if (!(rt & offset)) continue;
        for (uint32_t k = 0; k < 128; ++k) {
            if (!(k & offset)) {
                uint8_t tmp = hi[k];
                hi[k] = lo[k + offset];
                lo[k + offset] = tmp;
            }
        }
    }
}

static void verify_scale_shuffle(void) {
    uint8_t raw[128] = {0}, split_lo[128], split_hi[128], out0[128], out1[128];
    for (int i = 0; i < 64; ++i) raw[i] = (uint8_t)(i + 1);
    ref_vshuffle(raw, raw, 0x55, split_lo, split_hi);
    ref_vshuffle(split_lo, split_lo, 0x2a, out0, out1);
    for (int c = 0; c < 32; ++c) for (int r = 0; r < 4; ++r) {
        assert(out0[c * 4 + r] == raw[c]);
        assert(out1[c * 4 + r] == raw[32 + c]);
    }
    for (int trial = 0; trial < 128; ++trial) {
        for (int i = 0; i < 64; ++i) raw[i] = (uint8_t)(1 + ((trial * 37 + i * 19) % 68));
        ref_vshuffle(raw, raw, 0x55, split_lo, split_hi);
        ref_vshuffle(split_lo, split_lo, 0x2a, out0, out1);
        for (int c = 0; c < 32; ++c) for (int r = 0; r < 4; ++r) {
            assert(out0[c * 4 + r] == raw[c]);
            assert(out1[c * 4 + r] == raw[32 + c]);
        }
        for (int c = 0; c < 32; ++c) for (int q = -16; q <= 15; ++q) {
            assert(moss_w5_rescale_elem(q, out0[c * 4]) == moss_w5_rescale_elem(q, raw[c]));
            assert(moss_w5_rescale_elem(q, out1[c * 4]) == moss_w5_rescale_elem(q, raw[32 + c]));
        }
    }
    puts("moss_w5_scale_shuffle OK");
}

static double verify_matrix(const __fp16 *w16, size_t n, int K, const char *label) {
    const size_t nb = (size_t)K / 32;
    const size_t ng = n / (size_t)K / 64;
    const size_t w5_sz = moss_w5_bytes(n);
    uint8_t *w5 = (uint8_t *)malloc(w5_sz);
    int8_t *rec_s8 = (int8_t *)malloc(n);
    int8_t *dsp_grp = (int8_t *)malloc(nb * 2048);
    assert(w5 && rec_s8 && dsp_grp);

    assert(moss_w5_quant_range(w16, w5, n, K, 0, ng, rec_s8) == 0);

    const uint8_t *meta_base = w5 + n / 2 + n / 8;
    double err_sq = 0.0, ref_sq = 0.0;

    for (size_t g = 0; g < ng; g++) {
        moss_w5_dsp_unpack_group(w5, n, K, g, dsp_grp);

        /* 1. Exact 100% byte-for-byte parity between recorded w_s8 and simulated DSP unpack. */
        const int8_t *exp_grp = rec_s8 + g * nb * 2048;
        assert(memcmp(dsp_grp, exp_grp, nb * 2048) == 0);

        /* 2. Verify metadata (cs_raw, cs_adj, bias1024, p, ib, s_hi, s_lo) and L2 error from unpacked weights. */
        const uint32_t *mg = (const uint32_t *)(meta_base + g * nb * 64);
        const float *cs_raw = (const float *)mg;
        const float *cs_adj = (const float *)(mg + 64);

        for (size_t h = 0; h < 2; h++) {
            const __fp16 *strip = w16 + (g * 2 + h) * nb * 1024;
            for (int c = 0; c < 32; c++) {
                const float d = cs_raw[h * 32 + (size_t)c];
                const float cadj = cs_adj[h * 32 + (size_t)c];
                assert(isfinite(d) && d > 0.f);
                assert(isfinite(cadj) && cadj > 0.f);

                int64_t sum_w = 0, l1_w = 0;
                for (size_t kt = 0; kt < nb; kt++) {
                    const int8_t *blk_s8 = dsp_grp + (kt * 2 + h) * 1024;
                    const __fp16 *blk_f16 = strip + kt * 1024 + 2 * c;
                    float v[32];
                    for (int kk = 0; kk < 32; kk++) {
                        const int8_t w8 = blk_s8[128 * (kk >> 2) + 4 * c + (kk & 3)];
                        assert(w8 >= -127 && w8 <= 127);
                        sum_w += w8;
                        l1_w += w8 < 0 ? -w8 : w8;
                        v[kk] = (float)w8 * d;
                    }
                    /* Inverse FWHT-32 + RS32 to measure reconstruction error in original weight space. */
                    for (int len = 1; len < 32; len <<= 1) {
                        for (int i = 0; i < 32; i += len * 2) {
                            for (int j = 0; j < len; j++) {
                                float a = v[i + j], b = v[i + j + len];
                                v[i + j] = a + b;
                                v[i + j + len] = a - b;
                            }
                        }
                    }
                    for (int kk = 0; kk < 32; kk++) {
                        const float recon = v[kk] * 0.25f * MOSS_W5_RS32[kk];
                        const float orig = (float)blk_f16[32 * (kk & ~1) + (kk & 1)];
                        const double diff = (double)recon - (double)orig;
                        err_sq += diff * diff;
                        ref_sq += (double)orig * (double)orig;
                    }
                }

                /* Verify HMX int8 accumulator/bias bounds & exact metadata match. */
                assert(l1_w >= 0 && l1_w <= (int64_t)K * 127);
                const uint64_t max_mag64 = (uint64_t)l1_w << 7;
                assert(max_mag64 < (1ULL << 31));
                const uint32_t max_mag = (uint32_t)max_mag64;
                int p = 17 - (max_mag ? __builtin_clz(max_mag) : 32);
                if (p < 0) p = 0;
                assert(p >= 0 && p <= 15);
                const int64_t rnd = (1LL << p) >> 1;
                const int64_t ib64 = (32768LL << p) + rnd - (sum_w << 7);
                assert(ib64 >= INT32_MIN && ib64 <= INT32_MAX);
                const int32_t ib = (int32_t)ib64;
                const int32_t s_hi = (16 - p) << 10;
                const int32_t s_lo = (24 - p) << 10;
                assert(s_hi >= (1 << 10) && s_hi <= (16 << 10));
                assert(s_lo >= (9 << 10) && s_lo <= (24 << 10));
                const float exp_cs_adj = d * (float)(1u << p);
                uint32_t cu_got, cu_exp;
                memcpy(&cu_got, &cadj, 4);
                memcpy(&cu_exp, &exp_cs_adj, 4);
                assert(cu_got == cu_exp);

                const size_t base = 128 + h * 128;
                assert(mg[base + 0 + (size_t)c] == (uint32_t)s_hi);
                assert(mg[base + 32 + (size_t)c] == (uint32_t)ib);
                assert(mg[base + 64 + (size_t)c] == (uint32_t)s_lo);
                assert(mg[base + 96 + (size_t)c] == (uint32_t)ib);
            }
        }
    }

    const double rel_l2 = 100.0 * sqrt(err_sq / (ref_sq + 1e-12));
    printf("  W5A8 %-10s (K=%4d, N=%4zu): rel L2 = %.2f%% (byte-exact unpack & bias OK)\n",
           label, K, n / (size_t)K, rel_l2);
    assert(rel_l2 < 5.0);

    free(w5);
    free(rec_s8);
    free(dsp_grp);
    return rel_l2;
}

int main(int argc, char **argv) {
    verify_scale_shuffle();
    /* Verify exact MOSS block byte arithmetic & alignment. */
    static const int Km[10] = { 3072, 3072, 3072, 3072, 3072, 3072, 2048, 2048, 2048, 2048 };
    static const int Nm[10] = { 3072, 3072, 3072, 3072, 8192, 8192, 3072, 3072, 3072, 3072 };
    size_t total_elems = 0, total_bytes = 0;
    for (int m = 0; m < 10; m++) {
        size_t n = (size_t)Km[m] * (size_t)Nm[m];
        total_elems += n;
        size_t mb = moss_w5_bytes(n);
        assert((mb & 127u) == 0);
        total_bytes += mb;
    }
    assert(total_elems == 113246208u);
    assert(total_bytes == MOSS_W5A8_BYTES);
    assert(total_bytes == (size_t)MOSS_W5A8_WORDS * 2);
    assert((total_elems / 6) * 7 / 2 + (total_elems / 6) * 7 / 16 == MOSS_W5A8_BYTES);

    /* Exhaust every W5 q/m pair used by the HVX wide multiply + rounded narrow-shift path. */
    for (int q5 = -16; q5 <= 15; ++q5) for (int mb = 1; mb <= 68; ++mb) {
        const int p = q5 * mb + 4;
        int expected = p >= 0 ? p / 8 : -((-p + 7) / 8);
        if (expected < -127) expected = -127;
        if (expected > 127) expected = 127;
        assert(moss_w5_rescale_elem(q5, (uint8_t)mb) == (int8_t)expected);
    }

    /* Always run a fast synthetic matrix test (K=2048, N=128) covering edge values & negative rounding. */
    {
        const int K = 2048, N = 128;
        const size_t n = (size_t)K * (size_t)N;
        __fp16 *syn = (__fp16 *)malloc(n * sizeof(__fp16));
        assert(syn);
        for (size_t i = 0; i < n; i++) {
            float x = sinf((float)i * 0.0173f) * 0.15f + cosf((float)i * 0.0719f) * 0.05f;
            if ((i % 257) == 0) x *= 4.0f;
            syn[i] = (__fp16)x;
        }
        verify_matrix(syn, n, K, "synthetic");
        free(syn);
    }

    /* Verify QTE mlp.down quarter geometry (K=3072, N=4096 -> 64 groups x 96 K-blocks). */
    {
        const int K = 3072, N = 128;
        const size_t n = (size_t)K * (size_t)N;
        __fp16 *syn = (__fp16 *)malloc(n * sizeof(__fp16));
        assert(syn);
        for (size_t i = 0; i < n; i++) {
            float x = sinf((float)i * 0.0131f) * 0.12f - cosf((float)i * 0.0593f) * 0.06f;
            syn[i] = (__fp16)x;
        }
        verify_matrix(syn, n, K, "qte_down");
        free(syn);
    }

    /* Real-weight end-to-end verification on OneObsession_MOSS_4step_Q4 weights_b0.f16 when supplied. */
    if (argc > 1 && argv[1][0]) {
        FILE *f = fopen(argv[1], "rb");
        assert(f != NULL);
        static const char *names[10] = {
            "q", "k", "v", "o", "ffn_gate", "ffn_up", "down_q0", "down_q1", "down_q2", "down_q3"
        };
        for (int m = 0; m < 10; m++) {
            const size_t n = (size_t)Km[m] * (size_t)Nm[m];
            const size_t q4_sz = n / 2 + n / 16;
            uint8_t *raw_q4 = (uint8_t *)malloc(q4_sz);
            __fp16 *w16 = (__fp16 *)malloc(n * sizeof(__fp16));
            assert(raw_q4 && w16);
            assert(fread(raw_q4, 1, q4_sz, f) == q4_sz);
            deq_q4_to_fp16(raw_q4, w16, n);
            verify_matrix(w16, n, Km[m], names[m]);
            free(raw_q4);
            free(w16);
        }
        fclose(f);
    }

    puts("moss_w5a8_test OK");
    return 0;
}
