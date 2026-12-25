#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "../../main/cpp/moss_qte_math.h"

static void ref_gdn_head(
        const float *q_all, const float *k_all, const float *v_all,
        const float *g_all, const float *beta_all, float *o_all,
        int T, int h) {
    const int hk = h / (QTE_LV / QTE_LK);
    float *S = (float *)calloc((size_t)QTE_LD * QTE_LD, sizeof(float));
    float mem[QTE_LD], d[QTE_LD];
    for (int t = 0; t < T; t++) {
        const float *q = q_all + ((size_t)t * QTE_LK + hk) * QTE_LD;
        const float *k = k_all + ((size_t)t * QTE_LK + hk) * QTE_LD;
        const float *v = v_all + ((size_t)t * QTE_LV + h) * QTE_LD;
        const float dec = expf(g_all[t * QTE_LV + h]);
        const float be = beta_all[t * QTE_LV + h];
        for (int j = 0; j < QTE_LD; j++) mem[j] = 0.f;
        for (int i = 0; i < QTE_LD; i++) {
            float *row = S + (size_t)i * QTE_LD;
            const float ki = k[i];
            for (int j = 0; j < QTE_LD; j++) { row[j] *= dec; mem[j] += row[j] * ki; }
        }
        for (int j = 0; j < QTE_LD; j++) d[j] = (v[j] - mem[j]) * be;
        float *o = o_all + ((size_t)t * QTE_LV + h) * QTE_LD;
        for (int j = 0; j < QTE_LD; j++) o[j] = 0.f;
        for (int i = 0; i < QTE_LD; i++) {
            float *row = S + (size_t)i * QTE_LD;
            const float ki = k[i], qi = q[i];
            for (int j = 0; j < QTE_LD; j++) { row[j] += ki * d[j]; o[j] += row[j] * qi; }
        }
    }
    free(S);
}

int main(void) {
    assert(qte_worker_floats(1) == 128u * 128u);
    assert(qte_worker_floats(16384) == 16384u);
    assert(qte_worker_floats(16400) == 16400u);
    /* 1. Host-RAM resident layer budget safety checks. */
    const size_t resident_bytes[QTE_L] = { 120, 100, 0, 120, 100 };
    assert(moss_qte_keep_for_reclaim(resident_bytes, 0) == QTE_L);
    assert(moss_qte_keep_for_reclaim(resident_bytes, 100) == 4);
    assert(moss_qte_keep_for_reclaim(resident_bytes, 101) == 3);
    assert(moss_qte_keep_for_reclaim(resident_bytes, 221) == 1);
    assert(moss_qte_keep_for_reclaim(resident_bytes, 500) == 0);
    const size_t q8_layer = 232013824UL; /* ~221.3 MiB */
    assert(moss_qte_resident_layers(4000, 4800, q8_layer, 10) == 0);
    assert(moss_qte_resident_layers(4800, 4800, q8_layer, 10) == 0);
    assert(moss_qte_resident_layers(6000, 4800, q8_layer, 10) == 5);
    assert(moss_qte_resident_layers(9000, 4800, q8_layer, 10) == 10);
    assert(moss_qte_resident_layers(8896, 4800, q8_layer, 10) == 10);
    assert(moss_qte_resident_layers(13000, 4800, 122830848, 10) == 10);
    assert(moss_qte_resident_layers(6000, 4800, 0, 10) == 0);

    /* 2. RMSNorm numerical parity. */
    float x[QTE_LD], w[QTE_LD], o[QTE_LD];
    for (int i = 0; i < QTE_LD; i++) {
        x[i] = sinf((float)i * 0.13f) * 2.f;
        w[i] = 0.5f + 0.01f * (float)(i % 17);
    }
    qte_rms(x, o, QTE_LD, w);
    double s = 0.0;
    for (int i = 0; i < QTE_LD; i++) s += (double)x[i] * x[i];
    float k = 1.f / sqrtf((float)(s / QTE_LD) + QTE_EPS);
    for (int i = 0; i < QTE_LD; i++) {
        float ref = x[i] * k * w[i];
        assert(fabsf(o[i] - ref) < 1e-5f);
    }

    /* 3. Gated DeltaNet recurrence numerical parity. */
    const int T = 4;
    float *q = (float *)calloc((size_t)T * QTE_LK * QTE_LD, 4);
    float *kk = (float *)calloc((size_t)T * QTE_LK * QTE_LD, 4);
    float *v = (float *)calloc((size_t)T * QTE_LV * QTE_LD, 4);
    float *g = (float *)calloc((size_t)T * QTE_LV, 4);
    float *be = (float *)calloc((size_t)T * QTE_LV, 4);
    float *o_fast = (float *)calloc((size_t)T * QTE_LV * QTE_LD, 4);
    float *o_ref = (float *)calloc((size_t)T * QTE_LV * QTE_LD, 4);
    float *S = (float *)malloc((size_t)QTE_LD * QTE_LD * 4);
    for (int i = 0; i < T * QTE_LK * QTE_LD; i++) {
        q[i] = sinf((float)i * 0.017f) * 0.1f;
        kk[i] = cosf((float)i * 0.019f) * 0.1f;
    }
    for (int i = 0; i < T * QTE_LV * QTE_LD; i++) v[i] = sinf((float)i * 0.011f);
    for (int i = 0; i < T * QTE_LV; i++) { g[i] = -0.2f; be[i] = 0.4f; }
    qte_gdn_head(q, kk, v, g, be, o_fast, T, 3, S);
    ref_gdn_head(q, kk, v, g, be, o_ref, T, 3);
    for (int t = 0; t < T; t++) {
        for (int j = 0; j < QTE_LD; j++) {
            const size_t idx = ((size_t)t * QTE_LV + 3) * QTE_LD + j;
            assert(fabsf(o_fast[idx] - o_ref[idx]) < 1e-5f);
        }
    }
    free(q); free(kk); free(v); free(g); free(be); free(o_fast); free(o_ref); free(S);

    /* 4. Causal Attention numerical parity. */
    float *aq = (float *)calloc((size_t)T * QTE_H * QTE_HD, 4);
    float *ak = (float *)calloc((size_t)T * QTE_KV * QTE_HD, 4);
    float *av = (float *)calloc((size_t)T * QTE_KV * QTE_HD, 4);
    float *agt = (float *)calloc((size_t)T * QTE_H * QTE_HD, 4);
    float *amix = (float *)calloc((size_t)T * QTE_D, 4);
    float *ap = (float *)calloc((size_t)T, 4);
    for (int i = 0; i < T * QTE_H * QTE_HD; i++) {
        aq[i] = sinf((float)i * 0.013f) * 0.1f;
        agt[i] = cosf((float)i * 0.017f);
    }
    for (int i = 0; i < T * QTE_KV * QTE_HD; i++) {
        ak[i] = cosf((float)i * 0.011f) * 0.1f;
        av[i] = sinf((float)i * 0.019f);
    }
    qte_attn_head(aq, ak, av, agt, amix, T, 5, ap);
    const int hh = 5, hk = hh / (QTE_H / QTE_KV);
    const float sc = 1.f / sqrtf((float)QTE_HD);
    for (int t = 0; t < T; t++) {
        float p_ref[4], mx = -1e30f, z = 0.f;
        for (int u = 0; u <= t; u++) {
            float d = 0.f;
            for (int j = 0; j < QTE_HD; j++)
                d += aq[((size_t)t * QTE_H + hh) * QTE_HD + j] * ak[((size_t)u * QTE_KV + hk) * QTE_HD + j];
            p_ref[u] = d * sc;
            if (p_ref[u] > mx) mx = p_ref[u];
        }
        for (int u = 0; u <= t; u++) { p_ref[u] = expf(p_ref[u] - mx); z += p_ref[u]; }
        for (int j = 0; j < QTE_HD; j++) {
            float a = 0.f;
            for (int u = 0; u <= t; u++) a += p_ref[u] * av[((size_t)u * QTE_KV + hk) * QTE_HD + j];
            float ref = (a / z) * qte_sigm(agt[((size_t)t * QTE_H + hh) * QTE_HD + j]);
            assert(fabsf(amix[(size_t)t * QTE_D + hh * QTE_HD + j] - ref) < 1e-5f);
        }
    }
    free(aq); free(ak); free(av); free(agt); free(amix); free(ap);

    /* 5. Multi-slice GDN pre-mix + fused GDN post-mix numerical parity. */
    {
        float *y = (float *)calloc((size_t)T * QTE_IN_L, 4);
        float *cw = (float *)calloc(8192 * 4, 4);
        float dtb[QTE_LV], alog[QTE_LV], nw[QTE_LD];
        for (int i = 0; i < T * QTE_IN_L; i++) y[i] = sinf((float)i * 0.007f) * 0.5f;
        for (int i = 0; i < 8192 * 4; i++) cw[i] = cosf((float)i * 0.013f) * 0.25f;
        for (int i = 0; i < QTE_LV; i++) { dtb[i] = 0.1f * i; alog[i] = -1.0f; }
        for (int i = 0; i < QTE_LD; i++) nw[i] = 0.8f + 0.002f * i;

        float *pq = (float *)calloc((size_t)T * QTE_LK * QTE_LD, 4);
        float *pk = (float *)calloc((size_t)T * QTE_LK * QTE_LD, 4);
        float *pv = (float *)calloc((size_t)T * QTE_LV * QTE_LD, 4);
        float *pg = (float *)calloc((size_t)T * QTE_LV, 4);
        float *pbe = (float *)calloc((size_t)T * QTE_LV, 4);
        float *pmix = (float *)calloc((size_t)T * QTE_D, 4);
        float *pS = (float *)malloc((size_t)QTE_LD * QTE_LD * 4);

        for (int tid = 0; tid < 8; tid++) {
            qte_gdn_pre_slice(y, cw, dtb, alog, pq, pk, pv, pg, pbe, T, tid, 8);
        }
        qte_gdn_head_fused(pq, pk, pv, pg, pbe, y, nw, pmix, T, 7, pS);

        float *o_ref2 = (float *)calloc((size_t)T * QTE_LV * QTE_LD, 4);
        ref_gdn_head(pq, pk, pv, pg, pbe, o_ref2, T, 7);
        for (int t = 0; t < T; t++) {
            const float *oh = o_ref2 + ((size_t)t * QTE_LV + 7) * QTE_LD;
            const float *z = y + (size_t)t * QTE_IN_L + 8192 + 7 * QTE_LD;
            double sq = 0.0;
            for (int j = 0; j < QTE_LD; j++) sq += (double)oh[j] * oh[j];
            float kk = 1.f / sqrtf((float)(sq / QTE_LD) + QTE_EPS);
            for (int j = 0; j < QTE_LD; j++) {
                float ref = oh[j] * kk * nw[j] * qte_silu(z[j]);
                assert(fabsf(pmix[(size_t)t * QTE_D + 7 * QTE_LD + j] - ref) < 1e-5f);
            }
        }
        free(y); free(cw); free(pq); free(pk); free(pv); free(pg); free(pbe); free(pmix); free(pS); free(o_ref2);
    }

    /* 6. Causal prefix cache parity (conv_prev + GDN state snapshot/restore + Attn KV prefix). */
    {
        const int TP = 5, TS = 3, TF = TP + TS;
        float *y = (float *)calloc((size_t)TF * QTE_IN_L, 4);
        float *cw = (float *)calloc(8192 * 4, 4);
        float dtb[QTE_LV], alog[QTE_LV], nw[QTE_LD];
        for (int i = 0; i < TF * QTE_IN_L; i++) y[i] = sinf((float)i * 0.009f) * 0.4f;
        for (int i = 0; i < 8192 * 4; i++) cw[i] = cosf((float)i * 0.011f) * 0.2f;
        for (int i = 0; i < QTE_LV; i++) { dtb[i] = 0.05f * i; alog[i] = -0.8f; }
        for (int i = 0; i < QTE_LD; i++) nw[i] = 0.9f + 0.001f * i;

        float *fq = (float *)calloc((size_t)TF * QTE_LK * QTE_LD, 4);
        float *fk = (float *)calloc((size_t)TF * QTE_LK * QTE_LD, 4);
        float *fv = (float *)calloc((size_t)TF * QTE_LV * QTE_LD, 4);
        float *fg = (float *)calloc((size_t)TF * QTE_LV, 4);
        float *fbe = (float *)calloc((size_t)TF * QTE_LV, 4);
        float *fmix = (float *)calloc((size_t)TF * QTE_D, 4);
        float *pS = (float *)malloc((size_t)QTE_LD * QTE_LD * 4);
        float *savedS = (float *)malloc((size_t)QTE_LD * QTE_LD * 4);

        for (int tid = 0; tid < 8; tid++)
            qte_gdn_pre_slice_ctx(y, NULL, cw, dtb, alog, fq, fk, fv, fg, fbe, TF, tid, 8);
        qte_gdn_head_fused_ctx(fq, fk, fv, fg, fbe, y, nw, fmix, TF, 11, pS, NULL, savedS, TP);

        float *cprev = (float *)calloc(3 * 8192, 4);
        for (int r = 0; r < 3; r++)
            memcpy(cprev + (size_t)r * 8192, y + (size_t)(TP - 3 + r) * QTE_IN_L, 8192 * 4);
        float *sq = (float *)calloc((size_t)TS * QTE_LK * QTE_LD, 4);
        float *sk = (float *)calloc((size_t)TS * QTE_LK * QTE_LD, 4);
        float *sv = (float *)calloc((size_t)TS * QTE_LV * QTE_LD, 4);
        float *sg = (float *)calloc((size_t)TS * QTE_LV, 4);
        float *sbe = (float *)calloc((size_t)TS * QTE_LV, 4);
        float *smix = (float *)calloc((size_t)TS * QTE_D, 4);
        const float *ys = y + (size_t)TP * QTE_IN_L;
        for (int tid = 0; tid < 8; tid++)
            qte_gdn_pre_slice_ctx(ys, cprev, cw, dtb, alog, sq, sk, sv, sg, sbe, TS, tid, 8);
        qte_gdn_head_fused_ctx(sq, sk, sv, sg, sbe, ys, nw, smix, TS, 11, pS, savedS, NULL, 0);

        for (int t = 0; t < TS; t++) {
            for (int j = 0; j < QTE_LD; j++) {
                float a = fmix[(size_t)(TP + t) * QTE_D + 11 * QTE_LD + j];
                float b = smix[(size_t)t * QTE_D + 11 * QTE_LD + j];
                assert(fabsf(a - b) < 1e-5f);
            }
        }

        /* Prefix KV attention parity */
        float *aq = (float *)calloc((size_t)TF * QTE_H * QTE_HD, 4);
        float *ak = (float *)calloc((size_t)TF * QTE_KV * QTE_HD, 4);
        float *av = (float *)calloc((size_t)TF * QTE_KV * QTE_HD, 4);
        float *agt = (float *)calloc((size_t)TF * QTE_H * QTE_HD, 4);
        float *amix_full = (float *)calloc((size_t)TF * QTE_D, 4);
        float *amix_suf = (float *)calloc((size_t)TS * QTE_D, 4);
        float *ap = (float *)calloc((size_t)TF, 4);
        for (int i = 0; i < TF * QTE_H * QTE_HD; i++) { aq[i] = sinf(i * 0.01f) * 0.2f; agt[i] = cosf(i * 0.02f); }
        for (int i = 0; i < TF * QTE_KV * QTE_HD; i++) { ak[i] = cosf(i * 0.013f) * 0.2f; av[i] = sinf(i * 0.017f); }
        qte_attn_head_ctx(aq, ak, av, agt, NULL, NULL, 0, amix_full, TF, 6, ap);
        qte_attn_head_ctx(
            aq + (size_t)TP * QTE_H * QTE_HD,
            ak + (size_t)TP * QTE_KV * QTE_HD,
            av + (size_t)TP * QTE_KV * QTE_HD,
            agt + (size_t)TP * QTE_H * QTE_HD,
            ak, av, TP, amix_suf, TS, 6, ap);
        for (int t = 0; t < TS; t++) {
            for (int j = 0; j < QTE_HD; j++) {
                float a = amix_full[(size_t)(TP + t) * QTE_D + 6 * QTE_HD + j];
                float b = amix_suf[(size_t)t * QTE_D + 6 * QTE_HD + j];
                assert(fabsf(a - b) < 1e-5f);
            }
        }

        /* Refiner bidirectional attention parity */
        float *rq = (float *)calloc((size_t)TF * REFINE_D, 4);
        float *rk = (float *)calloc((size_t)TF * REFINE_D, 4);
        float *rv = (float *)calloc((size_t)TF * REFINE_D, 4);
        float *ratt = (float *)calloc((size_t)TF * REFINE_D, 4);
        for (int i = 0; i < TF * REFINE_D; i++) {
            rq[i] = sinf(i * 0.01f) * 0.1f;
            rk[i] = cosf(i * 0.012f) * 0.1f;
            rv[i] = sinf(i * 0.015f);
        }
        qte_refine_attn_head(rq, rk, rv, ratt, TF, 3, ap);
        const float rsc = 1.f / sqrtf((float)REFINE_HD);
        for (int i = 0; i < TF; i++) {
            float scs[8], mx = -1e30f, z = 0.f;
            for (int j = 0; j < TF; j++) {
                float d = 0.f;
                for (int c = 0; c < REFINE_HD; c++)
                    d += rq[(size_t)i * REFINE_D + 3 * REFINE_HD + c] * rk[(size_t)j * REFINE_D + 3 * REFINE_HD + c];
                scs[j] = d * rsc;
                if (scs[j] > mx) mx = scs[j];
            }
            for (int j = 0; j < TF; j++) { scs[j] = expf(scs[j] - mx); z += scs[j]; }
            for (int c = 0; c < REFINE_HD; c++) {
                float a = 0.f;
                for (int j = 0; j < TF; j++) a += (scs[j] / z) * rv[(size_t)j * REFINE_D + 3 * REFINE_HD + c];
                assert(fabsf(ratt[(size_t)i * REFINE_D + 3 * REFINE_HD + c] - a) < 1e-5f);
            }
        }
        free(y); free(cw); free(fq); free(fk); free(fv); free(fg); free(fbe); free(fmix);
        free(pS); free(savedS); free(cprev); free(sq); free(sk); free(sv); free(sg); free(sbe); free(smix);
        free(aq); free(ak); free(av); free(agt); free(amix_full); free(amix_suf); free(ap);
        free(rq); free(rk); free(rv); free(ratt);
    }
    printf("moss_qte_test OK\n");
    return 0;
}
