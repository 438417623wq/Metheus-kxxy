"""Stage a private v81 translation unit. Never write engine/src or regenerate its IPC."""
from hashlib import sha256
from pathlib import Path

root = Path(__file__).resolve().parents[1]
source = root / 'engine/src/kblock_imp.c'
out = root / 'build/moss-v81/moss_imp.inc'
text = source.read_text(encoding='utf-8')
# Validate the upstream context before applying the small overlay (allow CRLF checkouts).
if sha256(text.encode()).hexdigest() != '7300cf8471618f87ab1d7faea5946ac79b3fe309e0581b2580b07dea04f8b19a':
    raise SystemExit('Review the v81 overlay for this new kblock_imp.c revision first')
pool = source.with_name('kpool.inc').read_text(encoding='utf-8')
if sha256(pool.encode()).hexdigest() != '3f0a31b9ab173a9853f3a9600746f92186b626282d31becf43a5e713c520f6a3':
    raise SystemExit('Review the v81 worker queue before using this kpool.inc')
vae_src = source.with_name('kvae.inc').read_text(encoding='utf-8')
if sha256(vae_src.encode()).hexdigest() != '9bc2008044b3f3580cc86e8d78135b862c748645ad5e8c818a158c83ea9effeb':
    raise SystemExit('Review the v81 VAE overlay for this new kvae.inc revision first')


def replace_once(src, old, new):
    if src.count(old) != 1:
        raise SystemExit('Expected one occurrence of ' + old)
    return src.replace(old, new, 1)


# Only the HMX thread dispatches the leaf work below. Neither attention nor
# jobs that submit child jobs may run inside the persistent crew.
moss_top_helpers = '''#include "moss_dispatch.inc"
#include "moss_attention_online.h"
static uint32_t moss_q_stride;
static uint16_t *g_moss_lt;
static size_t g_moss_lt_words;
static uint16_t *g_moss_kt_buf;
static int g_moss_k_pretransposed;
static int g_moss_w4a8;
static uint32_t g_moss_valid_keys;
/* Method 6 owns these per-library power choices. Rejected sustained corners
 * fall back to the driver's MAX vote during eng_begin. */
static uint8_t g_moss_corner = 255;
static uint32_t g_moss_hmx_corner = 0xFFFFu;
static inline void moss_transpose_inplace(uint16_t *blk_ptr)
{
    HVX_Vector *s = (HVX_Vector *)blk_ptr;
    HVX_Vector tmp[16];
    for (int g = 0; g < 4; g++)
    {
        HVX_Vector r0 = s[4 * g + 0], r1 = s[4 * g + 1], r2 = s[4 * g + 2], r3 = s[4 * g + 3];
        HVX_VectorPair p01 = Q6_W_vshuff_VVR(r1, r0, -8), p23 = Q6_W_vshuff_VVR(r3, r2, -8);
        HVX_VectorPair q0 = Q6_W_vshuff_VVR(Q6_V_lo_W(p23), Q6_V_lo_W(p01), -16);
        HVX_VectorPair q1 = Q6_W_vshuff_VVR(Q6_V_hi_W(p23), Q6_V_hi_W(p01), -16);
        tmp[0 + g] = Q6_V_lo_W(q0); tmp[4 + g] = Q6_V_hi_W(q0); tmp[8 + g] = Q6_V_lo_W(q1); tmp[12 + g] = Q6_V_hi_W(q1);
    }
    for (int p0 = 0; p0 < 16; p0 += 4)
    {
        HVX_Vector a = tmp[p0 + 0], b = tmp[p0 + 1], c = tmp[p0 + 2], e = tmp[p0 + 3];
        HVX_VectorPair pab = Q6_W_vshuff_VVR(b, a, -32), pce = Q6_W_vshuff_VVR(e, c, -32);
        HVX_VectorPair o0 = Q6_W_vshuff_VVR(Q6_V_lo_W(pce), Q6_V_lo_W(pab), -64);
        HVX_VectorPair o1 = Q6_W_vshuff_VVR(Q6_V_hi_W(pce), Q6_V_hi_W(pab), -64);
        HVX_VectorPair t0 = Q6_W_vdeal_VVR(Q6_V_hi_W(o0), Q6_V_lo_W(o0), -4);
        HVX_VectorPair u0 = Q6_W_vshuff_VVR(Q6_V_hi_W(t0), Q6_V_lo_W(t0), -2);
        HVX_VectorPair t1 = Q6_W_vdeal_VVR(Q6_V_hi_W(o1), Q6_V_lo_W(o1), -4);
        HVX_VectorPair u1 = Q6_W_vshuff_VVR(Q6_V_hi_W(t1), Q6_V_lo_W(t1), -2);
        s[p0 + 0] = Q6_V_lo_W(u0); s[p0 + 1] = Q6_V_hi_W(u0); s[p0 + 2] = Q6_V_lo_W(u1); s[p0 + 3] = Q6_V_hi_W(u1);
    }
}
static void hvx_copy('''
text = replace_once(text, 'static void hvx_copy(', moss_top_helpers)
for job in ('copy_worker, j', 'deq_worker, j', 'tile_worker, &jobs[t]', 'i8_quant_worker, &jobs[t]', 'ln_i8_worker, &jobs[t]'):
    prefix = 'worker_pool_job_t job = { ' + job + ' }; '
    text = replace_once(text, prefix + 'worker_pool_submit(g_pool, job);', prefix + 'moss_submit(g_pool, job);')

# Fuse K^T 32x32 transpose directly into Stage 1 post_worker while the 8 KiB head is hot in L1/L2.
text = replace_once(
    text,
    '''            HVX_Vector rs[16]; row_stats(h0, 4, DH, 1e-6f, 0, rs);
            rr_apply(h0, p->rrw, rs, p->rrope ? (const HVX_Vector *)blk((uint16_t *)p->rrope, 128, t, 0) : 0);
        }''',
    '''            HVX_Vector rs[16]; row_stats(h0, 4, DH, 1e-6f, 0, rs);
            rr_apply(h0, p->rrw, rs, p->rrope ? (const HVX_Vector *)blk((uint16_t *)p->rrope, 128, t, 0) : 0);
            if (g_moss_kt_buf && p->out == g_moss_kt_buf) {
                for (int kb_ = 0; kb_ < 4; kb_++) moss_transpose_inplace(h0 + (size_t)kb_ * BH);
            }
        }'''
)
text = replace_once(
    text,
    '''                HVX_Vector rs[16]; row_stats(h0, 4, DH, 1e-6f, 0, rs);
                rr_apply(h0, p->rrw, rs, p->rrope ? (const HVX_Vector *)blk((uint16_t *)p->rrope, 128, t, 0) : 0);
            }''',
    '''                HVX_Vector rs[16]; row_stats(h0, 4, DH, 1e-6f, 0, rs);
                rr_apply(h0, p->rrw, rs, p->rrope ? (const HVX_Vector *)blk((uint16_t *)p->rrope, 128, t, 0) : 0);
                if (g_moss_kt_buf && p->out == g_moss_kt_buf) {
                    for (int kb_ = 0; kb_ < 4; kb_++) moss_transpose_inplace(h0 + (size_t)kb_ * BH);
                }
            }'''
)

# Adjust POSTW for W5A8 (HVX unpack workers, not DMA) to reduce lane contention with post_worker.
text = replace_once(
    text,
    '#define POSTW (g_nw - (((g_opt & OPT_POSTALL) || ((g_opt & OPT_WDMA) && (!g_wfmt || g_wfmt == 3))) ? 0 : WCOPY))',
    '#define POSTW (g_nw - (((g_opt & OPT_POSTALL) || ((g_opt & OPT_WDMA) && (!g_wfmt || (g_wfmt == 3 && !g_moss_w4a8)))) ? 0 : WCOPY))'
)
# Strip redundant clamp_hf in Q8/Q4 deq_worker: quantized int * fp16 scale never overflows fp16 (bitwise identical).
text = replace_once(
    text,
    'static inline size_t wbytes(size_t n) { return g_wfmt == 1 || g_wfmt == 3 ? n + n / 16 : g_wfmt == 2 ? n / 2 + n / 16 : n * 2; }',
    'static inline size_t wbytes(size_t n) { return g_moss_w4a8 ? (n / 2 + n / 8 + n / 32) : (g_wfmt == 1 || g_wfmt == 3 ? n + n / 16 : g_wfmt == 2 ? n / 2 + n / 16 : n * 2); }'
)
text = replace_once(
    text,
    'static void deq_start(',
    '''static inline HVX_Vector w5_scale_vec(HVX_Vector q5, HVX_Vector m_lo, HVX_Vector m_hi,
                                      HVX_Vector v_rnd, HVX_Vector v_min, HVX_Vector v_max)
{
    const HVX_VectorPair q16 = Q6_Wh_vunpack_Vb(q5);
    HVX_Vector lo = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh(Q6_Vh_vmpyi_VhVh(Q6_V_lo_W(q16), m_lo), v_rnd), 3);
    HVX_Vector hi = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh(Q6_Vh_vmpyi_VhVh(Q6_V_hi_W(q16), m_hi), v_rnd), 3);
    lo = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(lo, v_min), v_max);
    hi = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(hi, v_min), v_max);
    return Q6_Vb_vpacke_VhVh(hi, lo);
}
static void deq_i5_to_i8_worker(void *a)
{
    deq_job_t *j = (deq_job_t *)a;
    if (!j->nblk) { st_done(&j->tok); return; }
    const HVX_Vector lo4 = Q6_Vb_vsplat_R(15), bit4 = Q6_Vb_vsplat_R(16), off16 = Q6_Vb_vsplat_R(16);
    const HVX_Vector v_rnd = Q6_Vh_vsplat_R(4), v_min = Q6_Vh_vsplat_R(-127), v_max = Q6_Vh_vsplat_R(127);
    const uint32_t b_base = j->nh;
    const uint8_t *sc_base = j->sc[0];
    uint32_t cur_sb = ~0u;
    HVX_Vector m0_lo = Q6_V_vzero(), m0_hi = Q6_V_vzero();
    HVX_Vector m1_lo = Q6_V_vzero(), m1_hi = Q6_V_vzero();
    for (uint32_t b = 0; b < j->nblk; b++) {
        if (b + 3 < j->nblk) Q6_l2fetch_AP((void *)(j->q[0] + (size_t)(b + 3) * 1280), (1280ULL << 32) | (1280ULL << 16) | 1);
        const uint32_t sb = (b_base + b) >> 1;
        if (sb != cur_sb) {
            cur_sb = sb;
            const uint8_t *sp = sc_base + (size_t)sb * 64;
            HVX_Vector raw = *(const HVX_Vector *)((uintptr_t)sp & ~(uintptr_t)127);
            if ((uintptr_t)sp & 64) raw = Q6_V_vror_VR(raw, 64);
            const HVX_Vector u = Q6_V_lo_W(Q6_Wuh_vunpack_Vub(raw));
            const HVX_VectorPair d2 = Q6_W_vshuff_VVR(u, u, -2);
            const HVX_VectorPair m0 = Q6_W_vshuff_VVR(Q6_V_lo_W(d2), Q6_V_lo_W(d2), -4);
            const HVX_VectorPair m1 = Q6_W_vshuff_VVR(Q6_V_hi_W(d2), Q6_V_hi_W(d2), -4);
            m0_lo = Q6_V_lo_W(m0); m0_hi = Q6_V_hi_W(m0);
            m1_lo = Q6_V_lo_W(m1); m1_hi = Q6_V_hi_W(m1);
        }
        const HVX_Vector *s = (const HVX_Vector *)(j->q[0] + (size_t)b * 1280);
        HVX_Vector *d = (HVX_Vector *)(j->dst + (size_t)b * 2048);
        for (int h = 0; h < 2; h++) {
            const HVX_Vector m_lo = h ? m1_lo : m0_lo;
            const HVX_Vector m_hi = h ? m1_hi : m0_hi;
            const HVX_Vector *sl = s + h * 4;
            const HVX_Vector hv = s[8 + h];
            const HVX_Vector hlo = Q6_Vh_vasl_VhR(Q6_V_vand_VV(hv, lo4), 4);
            HVX_Vector *dh = d + h * 8;
            {
                const HVX_Vector p = sl[0];
                const HVX_Vector q0 = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_V_vand_VV(p, lo4), Q6_V_vand_VV(hlo, bit4)), off16);
                const HVX_Vector q1 = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_Vub_vlsr_VubR(p, 4), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(hlo, 1), bit4)), off16);
                dh[0] = w5_scale_vec(q0, m_lo, m_hi, v_rnd, v_min, v_max);
                dh[1] = w5_scale_vec(q1, m_lo, m_hi, v_rnd, v_min, v_max);
            }
            {
                const HVX_Vector p = sl[1];
                const HVX_Vector q0 = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_V_vand_VV(p, lo4), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(hlo, 2), bit4)), off16);
                const HVX_Vector q1 = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_Vub_vlsr_VubR(p, 4), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(hlo, 3), bit4)), off16);
                dh[2] = w5_scale_vec(q0, m_lo, m_hi, v_rnd, v_min, v_max);
                dh[3] = w5_scale_vec(q1, m_lo, m_hi, v_rnd, v_min, v_max);
            }
            {
                const HVX_Vector p = sl[2];
                const HVX_Vector q0 = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_V_vand_VV(p, lo4), Q6_V_vand_VV(hv, bit4)), off16);
                const HVX_Vector q1 = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_Vub_vlsr_VubR(p, 4), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(hv, 1), bit4)), off16);
                dh[4] = w5_scale_vec(q0, m_lo, m_hi, v_rnd, v_min, v_max);
                dh[5] = w5_scale_vec(q1, m_lo, m_hi, v_rnd, v_min, v_max);
            }
            {
                const HVX_Vector p = sl[3];
                const HVX_Vector q0 = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_V_vand_VV(p, lo4), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(hv, 2), bit4)), off16);
                const HVX_Vector q1 = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_Vub_vlsr_VubR(p, 4), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(hv, 3), bit4)), off16);
                dh[6] = w5_scale_vec(q0, m_lo, m_hi, v_rnd, v_min, v_max);
                dh[7] = w5_scale_vec(q1, m_lo, m_hi, v_rnd, v_min, v_max);
            }
        }
    }
    st_done(&j->tok);
}
static void deq_i5_to_i8_start(deq_job_t *j, uint8_t *dst, const uint8_t *q0, const uint8_t *sc0, uint32_t b0, uint32_t nblk)
{ j->dst = dst; j->q[0] = q0; j->sc[0] = sc0; j->q[1] = 0; j->sc[1] = 0; j->nblk = nblk; j->nh = b0; st_init(&j->tok, 1); worker_pool_job_t job = { deq_i5_to_i8_worker, j }; moss_submit(g_pool, job); }
static void deq_start('''
)
text = replace_once(
    text,
    '''                d[2 * k] = hf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(w)), sv));
                d[2 * k + 1] = hf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(w)), sv));''',
    '''                d[2 * k] = hfr(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(w)), sv));
                d[2 * k + 1] = hfr(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(w)), sv));'''
)
text = replace_once(
    text,
    '''                d[4 * k] = hf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(wl)), sv));
                d[4 * k + 1] = hf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(wl)), sv));
                d[4 * k + 2] = hf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(wh)), sv));
                d[4 * k + 3] = hf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(wh)), sv));''',
    '''                d[4 * k] = hfr(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(wl)), sv));
                d[4 * k + 1] = hfr(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(wl)), sv));
                d[4 * k + 2] = hfr(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(wh)), sv));
                d[4 * k + 3] = hfr(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(wh)), sv));'''
)

# When the 7-lane persistent crew is active, the caller holds the 8th HVX context.
# Let the caller execute the final slice of copy_parallel and tiles_parallel_range.
text = replace_once(
    text,
    '''static void copy_parallel(uint8_t *dst, const uint8_t *src, uint32_t bytes)
{
    const int nw = g_nw; copy_job_t j[MAXW]; uint32_t part = (bytes / nw) & ~127u;
    for (int t = 0; t < nw; t++) copy_start(&j[t], dst + t * part, src + t * part, t == nw - 1 ? bytes - (nw - 1) * part : part);
    for (int t = 0; t < nw; t++) st_wait(&j[t].tok);
}''',
    '''static void copy_parallel(uint8_t *dst, const uint8_t *src, uint32_t bytes)
{
    if (moss_active && bytes >= 1024) {
        const int nw = g_nw; copy_job_t j[MAXW]; uint32_t part = (bytes / (nw + 1)) & ~127u;
        for (int t = 0; t < nw; t++) copy_start(&j[t], dst + t * part, src + t * part, part);
        hvx_copy(dst + (size_t)nw * part, src + (size_t)nw * part, bytes - (uint32_t)nw * part);
        for (int t = 0; t < nw; t++) st_wait(&j[t].tok);
        return;
    }
    const int nw = g_nw; copy_job_t j[MAXW]; uint32_t part = (bytes / nw) & ~127u;
    for (int t = 0; t < nw; t++) copy_start(&j[t], dst + t * part, src + t * part, t == nw - 1 ? bytes - (nw - 1) * part : part);
    for (int t = 0; t < nw; t++) st_wait(&j[t].tok);
}'''
)
text = replace_once(
    text,
    '''static void tiles_parallel_range(tile_fn fn, void *arg, uint32_t a, uint32_t b)
{
    const int nw = g_nw; tile_job_t jobs[MAXW]; spintok_t tok; st_init(&tok, nw); uint32_t n = b - a;
    for (int t = 0; t < nw; t++) { jobs[t] = (tile_job_t){ fn, arg, a + n * t / nw, a + n * (t + 1) / nw, &tok }; worker_pool_job_t job = { tile_worker, &jobs[t] }; moss_submit(g_pool, job); }
    st_wait(&tok);
}''',
    '''static void tiles_parallel_range(tile_fn fn, void *arg, uint32_t a, uint32_t b)
{
    uint32_t n = b - a;
    if (moss_active && n >= (uint32_t)(g_nw + 1)) {
        const int nw = g_nw, total = nw + 1; tile_job_t jobs[MAXW]; spintok_t tok; st_init(&tok, nw);
        for (int t = 0; t < nw; t++) { jobs[t] = (tile_job_t){ fn, arg, a + n * t / total, a + n * (t + 1) / total, &tok }; worker_pool_job_t job = { tile_worker, &jobs[t] }; moss_submit(g_pool, job); }
        fn(arg, a + n * nw / total, b);
        st_wait(&tok);
        return;
    }
    const int nw = g_nw; tile_job_t jobs[MAXW]; spintok_t tok; st_init(&tok, nw);
    for (int t = 0; t < nw; t++) { jobs[t] = (tile_job_t){ fn, arg, a + n * t / nw, a + n * (t + 1) / nw, &tok }; worker_pool_job_t job = { tile_worker, &jobs[t] }; moss_submit(g_pool, job); }
    st_wait(&tok);
}'''
)

# Increase only the job array's capacity (7 for 7-lane W5A8 unpack). The clone and plain batch keep 4 jobs.
text = replace_once(text, 'deq_job_t d[DEQJ]', 'deq_job_t d[7]')
text = replace_once(
    text,
    'static void wcopy_wait(wcopy_t *c) { for (int i = 0; i < c->n; i++) { if (c->deq == 2) kdma_wait(c->dd[i]); else st_wait(c->deq ? &c->d[i].tok : &c->h[i].tok); } }',
    '''static void wcopy_wait(wcopy_t *c) { for (int i = 0; i < c->n; i++) { if (c->deq == 2) kdma_wait(c->dd[i]); else st_wait(c->deq ? &c->d[i].tok : &c->h[i].tok); } }
static inline void wcopy_wait_half(wcopy_t *c, int h) { const int per = c->n / 2; for (int i = h * per; i < (h + 1) * per; i++) st_wait(&c->d[i].tok); }'''
)
text = replace_once(text, 'static void wcopy_group(', '#include "moss_prefetch.inc"\nstatic void wcopy_group(')
text = replace_once(text, 'c->n = DEQJ; c->deq = 1;', '''const int tune = moss_deq_tune(moss_tuned, K) && g_wfmt == 2 && wk == K && !kb0;
        if (tune) moss_prefetch_next(q, sc, g, nbs, w->N / 64);
        const int deq6 = (tune || (moss_tuned == 6 && g_wfmt == 2)) && g_nw >= 6;
        c->n = deq6 ? 6 : DEQJ; c->deq = 1;''')
text = replace_once(text, 'const uint32_t per = DEQJ / 2,', 'const uint32_t per = c->n / 2,')

# Hardware User DMA helper for zero-HVX-contention activation copies into VTCM.
text = replace_once(
    text,
    'static void wcopy_start(',
    '''static void moss_dma_copy_sync(uint8_t *dst, const uint8_t *src, size_t bytes)
{
    const size_t chunk = 4u * 1024u * 1024u;
    volatile uint32_t *ds[4];
    int nd = 0;
    for (size_t off = 0; off < bytes; off += chunk) {
        uint32_t n = (uint32_t)(bytes - off < chunk ? bytes - off : chunk);
        ds[nd++] = kdma_copy(dst + off, src + off, n);
        if (nd == 4) { for (int k = 0; k < nd; k++) kdma_wait(ds[k]); nd = 0; }
    }
    for (int k = 0; k < nd; k++) kdma_wait(ds[k]);
}
static void wcopy_start('''
)

# Let the 8th HVX context participate in i8_quant_parallel and ln_i8_fill when the 7-lane crew is active,
# and run product_multi_i8 with the persistent 7+1 crew.
text = replace_once(
    text,
    '''static void i8_quant_parallel(const uint16_t *src, uint32_t K, uint8_t *dst, float *rs, uint8_t *tmp_base, uint32_t tiles)
{
    const int nw = g_nw; i8q_job_t jobs[MAXW]; spintok_t tok; st_init(&tok, nw);
    const size_t tb = (size_t)(K / 32) * 512;
    for (int t = 0; t < nw; t++)
    {
        jobs[t] = (i8q_job_t){ src, K, dst, rs, (uint16_t *)(tmp_base + (size_t)t * tb), tiles * t / nw, tiles * (t + 1) / nw, &tok };
        worker_pool_job_t job = { i8_quant_worker, &jobs[t] }; moss_submit(g_pool, job);
    }
    st_wait(&tok);
}''',
    '''static void i8_quant_parallel(const uint16_t *src, uint32_t K, uint8_t *dst, float *rs, uint8_t *tmp_base, uint32_t tiles)
{
    const int nw = g_nw; i8q_job_t jobs[MAXW]; spintok_t tok;
    const size_t tb = (size_t)(K / 32) * 512;
    if (moss_active && tiles >= (uint32_t)(nw + 1)) {
        const int total = nw + 1;
        st_init(&tok, nw);
        for (int t = 0; t < nw; t++) {
            jobs[t] = (i8q_job_t){ src, K, dst, rs, (uint16_t *)(tmp_base + (size_t)t * tb), tiles * t / total, tiles * (t + 1) / total, &tok };
            worker_pool_job_t job = { i8_quant_worker, &jobs[t] }; moss_submit(g_pool, job);
        }
        spintok_t self_tok; st_init(&self_tok, 1);
        i8q_job_t self_job = { src, K, dst, rs, (uint16_t *)(tmp_base + (size_t)nw * tb), tiles * nw / total, tiles, &self_tok };
        i8_quant_worker(&self_job);
        st_wait(&tok);
        return;
    }
    st_init(&tok, nw);
    for (int t = 0; t < nw; t++)
    {
        jobs[t] = (i8q_job_t){ src, K, dst, rs, (uint16_t *)(tmp_base + (size_t)t * tb), tiles * t / nw, tiles * (t + 1) / nw, &tok };
        worker_pool_job_t job = { i8_quant_worker, &jobs[t] }; moss_submit(g_pool, job);
    }
    st_wait(&tok);
}'''
)
text = replace_once(
    text,
    '''static void ln_i8_fill(void *arg, uint8_t *v_a8, float *rs_all, uint8_t *stg, uint32_t m0, uint32_t tiles)
{
    const int nw = g_nw; ln_i8_job_t jobs[MAXW]; spintok_t tok; st_init(&tok, nw);
    const size_t tb = (size_t)(D / 32) * 512;
    for (int t = 0; t < nw; t++)
    {
        jobs[t] = (ln_i8_job_t){ (const ln_arg_t *)arg, v_a8, rs_all, (uint16_t *)(stg + (size_t)t * tb), m0, m0 + tiles * t / nw, m0 + tiles * (t + 1) / nw, &tok };
        worker_pool_job_t job = { ln_i8_worker, &jobs[t] }; moss_submit(g_pool, job);
    }
    st_wait(&tok);
}''',
    '''static void ln_i8_fill(void *arg, uint8_t *v_a8, float *rs_all, uint8_t *stg, uint32_t m0, uint32_t tiles)
{
    const int nw = g_nw; ln_i8_job_t jobs[MAXW]; spintok_t tok;
    const size_t tb = (size_t)(D / 32) * 512;
    if (moss_active && tiles >= (uint32_t)(nw + 1)) {
        const int total = nw + 1;
        st_init(&tok, nw);
        for (int t = 0; t < nw; t++) {
            jobs[t] = (ln_i8_job_t){ (const ln_arg_t *)arg, v_a8, rs_all, (uint16_t *)(stg + (size_t)t * tb), m0, m0 + tiles * t / total, m0 + tiles * (t + 1) / total, &tok };
            worker_pool_job_t job = { ln_i8_worker, &jobs[t] }; moss_submit(g_pool, job);
        }
        spintok_t self_tok; st_init(&self_tok, 1);
        ln_i8_job_t self_job = { (const ln_arg_t *)arg, v_a8, rs_all, (uint16_t *)(stg + (size_t)nw * tb), m0, m0 + tiles * nw / total, m0 + tiles, &self_tok };
        ln_i8_worker(&self_job);
        st_wait(&tok);
        return;
    }
    st_init(&tok, nw);
    for (int t = 0; t < nw; t++)
    {
        jobs[t] = (ln_i8_job_t){ (const ln_arg_t *)arg, v_a8, rs_all, (uint16_t *)(stg + (size_t)t * tb), m0, m0 + tiles * t / nw, m0 + tiles * (t + 1) / nw, &tok };
        worker_pool_job_t job = { ln_i8_worker, &jobs[t] }; moss_submit(g_pool, job);
    }
    st_wait(&tok);
}'''
)
# Support W5A8 + sub-block rescale unpack in wcopy_i8 (5-bit FWHT-32 -> s8 directly into VTCM via 7 HVX workers) + meta offset.
text = replace_once(
    text,
    '''static void wcopy_i8(wcopy_t *c, uint8_t *dst, const wset_t *w, uint32_t g, uint32_t K)
{
    const uint32_t wk = w->wk ? w->wk : K, kb0 = w->k0 / 32;
    const uint8_t *src = (const uint8_t *)w->w + (size_t)g * wk * 64 + (size_t)kb0 * 2048;
    wcopy_start(c, dst, src, K * 64);
}''',
    '''static void wcopy_i8(wcopy_t *c, uint8_t *dst, const wset_t *w, uint32_t g, uint32_t K)
{
    const uint32_t wk = w->wk ? w->wk : K, kb0 = w->k0 / 32;
    if (g_moss_w4a8) {
        const uint32_t nb = K / 32;
        const uint8_t *src = (const uint8_t *)w->w + (size_t)g * (wk / 32) * 1280 + (size_t)kb0 * 1280;
        const uint8_t *mg = (const uint8_t *)w->w + (size_t)wk * w->N / 2 + (size_t)wk * w->N / 8 + (size_t)g * (wk / 32) * 64;
        const uint8_t *sc = mg + 1536;
        if (g + 1 < w->N / 64) prefetch((const uint8_t *)w->w + (size_t)(g + 1) * (wk / 32) * 1280, nb * 1280);
        const int nj = g_nw >= 7 ? 7 : (g_nw >= 6 ? 6 : 4);
        const uint32_t nsb = nb / 2;
        c->n = nj; c->deq = 1;
        for (int i = 0; i < nj; i++) {
            const uint32_t b0 = (nsb * (uint32_t)i / (uint32_t)nj) * 2u;
            const uint32_t b1 = (i + 1 == nj) ? nb : (nsb * (uint32_t)(i + 1) / (uint32_t)nj) * 2u;
            const uint32_t n_ = b1 > b0 ? b1 - b0 : 0u;
            deq_i5_to_i8_start(&c->d[i], dst + (size_t)b0 * 2048, src + (size_t)b0 * 1280, sc, kb0 + b0, n_);
        }
        return;
    }
    const uint8_t *src = (const uint8_t *)w->w + (size_t)g * wk * 64 + (size_t)kb0 * 2048;
    wcopy_start(c, dst, src, K * 64);
}'''
)
i8_start = text.index('static void product_multi_i8(')
i8_end = text.index('\n}', i8_start) + 2
prod_i8 = text[i8_start:i8_end]
prod_i8 = replace_once(
    prod_i8,
    '            const uint8_t *mg = (const uint8_t *)ws[wi].w + (size_t)wkk * N + (size_t)g * (wkk / 32) * 128;',
    '            const uint8_t *mg = (const uint8_t *)ws[wi].w + (g_moss_w4a8 ? ((size_t)wkk * N / 2 + (size_t)wkk * N / 8) : (size_t)wkk * N) + (size_t)g * (wkk / 32) * (g_moss_w4a8 ? 64 : 128);'
)
prod_i8 = replace_once(
    prod_i8,
    '    const size_t need_stg = (fill && !fused_ln) ? (size_t)mt * tile_bytes + (size_t)g_nw * tb4 : (size_t)g_nw * tb4;',
    '    const size_t need_stg = (fill && !fused_ln) ? (size_t)mt * tile_bytes + (size_t)(g_nw + 1) * tb4 : (size_t)(g_nw + 1) * tb4;'
)
prod_i8 = replace_once(
    prod_i8,
    '    const float *cs_prev = 0;',
    '    const float *cs_prev = 0;\n    moss_dispatch_begin((moss_tuned >= 3) && !(g_opt & OPT_PREFILL));'
)
for name in ('pj2[slot][p]', 'pj2[ps_][p]', 'pj[p]'):
    prefix = 'worker_pool_job_t job = { post_worker, &' + name + ' }; '
    prod_i8 = replace_once(prod_i8, prefix + 'worker_pool_submit(g_pool, job);', prefix + 'moss_submit(g_pool, job);')
prod_i8 = prod_i8[:-1] + '    moss_dispatch_end();\n}'
# Fused 4-quarter FFN Down in VTCM for i8/W4A8: eliminates 6x DDR read/write of yb (~1.76 GB/step).
down_i8_helper = '''
typedef struct {
    const uint8_t *pl; uint8_t *acc; uint16_t *x;
    const float *cs, *rs; uint32_t M, N, m0, g, j0, j1;
    int q, rp; spintok_t *tok;
} down_i8_post_t;
static void down_i8_post_worker(void *a_)
{
    const down_i8_post_t *p = (const down_i8_post_t *)a_;
    uint8_t tmp[2 * BLK] __attribute__((aligned(128)));
    const HVX_Vector g0 = g_resg ? g_resg[2 * p->g] : Q6_V_vzero();
    const HVX_Vector g1 = g_resg ? g_resg[2 * p->g + 1] : Q6_V_vzero();
    for (uint32_t j = p->j0; j < p->j1; j++) {
        const size_t po = (size_t)(j / 2) * 8192 + (j & 1) * 1024;
        HVX_Vector *ac = (HVX_Vector *)(p->acc + (size_t)j * 2 * BLK);
        if (p->q == 0) {
            i8_out_2p((uint8_t *)ac, p->pl + po, p->cs, p->rs + j * 32);
        } else {
            i8_out_2p(tmp, p->pl + po, p->cs, p->rs + j * 32);
            const HVX_Vector *tv = (const HVX_Vector *)tmp;
            if (p->q < 3) {
                for (int k = 0; k < 32; k++) ac[k] = hf(Q6_Vqf16_vadd_VhfVhf(ac[k], tv[k]));
            } else {
                HVX_Vector *xo = (HVX_Vector *)blk(p->x, p->N, p->m0 + j, 2 * p->g);
                if (j + 1 < p->j1) Q6_l2fetch_AP((void *)blk(p->x, p->N, p->m0 + j + 1, 2 * p->g), (4096ULL << 32) | (4096ULL << 16) | 1);
                for (int k = 0; k < 32; k++) {
                    const HVX_Vector y = hfr(Q6_Vqf16_vadd_VhfVhf(ac[k], tv[k]));
                    xo[k] = FIN(hf(Q6_Vqf16_vadd_VhfVhf(xo[k], g_resg ? hfr(Q6_Vqf16_vmpy_VhfVhf(y, k < 16 ? g0 : g1)) : y)));
                }
            }
        }
    }
    st_done(p->tok);
}
static void product_down_i8_fused(const uint16_t *ha, uint32_t M, uint32_t Kq, const uint16_t *wmd, uint32_t D_out, uint16_t *x, uint64_t *t_hmx)
{
    uint8_t *vtcm = g_vtcm;
    const uint32_t nb = Kq / 32, a8 = 32 * Kq, w8 = Kq * 64, ng = D_out / 64;
    const uint32_t all_t = M / 32;
    uint32_t mt = all_t < 28 ? all_t : 28;
    mt &= ~1u; if (mt < 2) mt = 2;
    while (mt > 2 && mt * (4 * a8 + 2 * 4096 + 2 * BLK) + 2 * (w8 + 1024) + 65536 > VTCM_BYTES) mt -= 2;
    if (all_t > mt && all_t <= 2 * mt) {
        uint32_t half_t = ((all_t + 1) / 2 + 1) & ~1u;
        if (half_t >= 2 && half_t <= mt) mt = half_t;
    }
    uint8_t *v_a8[4];
    for (int q = 0; q < 4; q++) v_a8[q] = vtcm + (size_t)q * mt * a8;
    uint8_t *v_w[2] = { v_a8[3] + (size_t)mt * a8, v_a8[3] + (size_t)mt * a8 + w8 + 1024 };
    uint8_t *v_pl[2] = { v_w[1] + w8 + 1024, v_w[1] + w8 + 1024 + (size_t)mt * 4096 };
    uint8_t *v_acc = v_pl[1] + (size_t)mt * 4096;
    static float rs4[4][32 * 32] __attribute__((aligned(128)));
    const size_t tb4 = (size_t)nb * 512;
    const size_t need_stg = (size_t)(g_nw + 1) * tb4;
    if (g_stg_bytes < need_stg) {
        free(g_stg); g_stg_bytes = need_stg; g_stg = (uint8_t *)memalign(128, g_stg_bytes);
        if (!g_stg) { g_stg_bytes = 0; return; }
    }
    const wset_t wq[4] = {
        { WP(wmd, 0), D_out, x, OUT_RESG },
        { WP(wmd, (size_t)1 * Kq * D_out), D_out, x, OUT_RESG },
        { WP(wmd, (size_t)2 * Kq * D_out), D_out, x, OUT_RESG },
        { WP(wmd, (size_t)3 * Kq * D_out), D_out, x, OUT_RESG },
    };
    moss_dispatch_begin((moss_tuned >= 3) && !(g_opt & OPT_PREFILL));
    down_i8_post_t pj[MAXW]; spintok_t ptok; int posting = 0;
    for (uint32_t m0 = 0; m0 < all_t; m0 += mt) {
        const uint32_t tiles = (all_t - m0) < mt ? (all_t - m0) : mt;
        if (posting) { uint64_t p0_ = HAP_perf_get_time_us(); st_wait(&ptok); posting = 0; g_tpost += HAP_perf_get_time_us() - p0_; }
        wcopy_t cj;
        wcopy_i8(&cj, v_w[0], &wq[0], 0, Kq);
        uint64_t c0_ = HAP_perf_get_time_us();
        for (int q = 0; q < 4; q++) {
            const uint16_t *src_q = ha + (size_t)q * M * Kq + (size_t)m0 * 32 * Kq;
            i8_quant_parallel(src_q, Kq, v_a8[q], rs4[q], g_stg, tiles);
        }
        g_tqk += HAP_perf_get_time_us() - c0_;
        for (uint32_t step = 0; step < ng * 4; step++) {
            const uint32_t g = step >> 2;
            const int q = (int)(step & 3);
            uint8_t *w = v_w[step & 1], *pl = v_pl[step & 1];
            uint64_t w0_ = HAP_perf_get_time_us(); wcopy_wait(&cj); g_tav += HAP_perf_get_time_us() - w0_;
            if (step + 1 < ng * 4) {
                const uint32_t nstep = step + 1;
                wcopy_i8(&cj, v_w[nstep & 1], &wq[nstep & 3], nstep >> 2, Kq);
            }
            const uint8_t *mg = (const uint8_t *)wq[q].w + (g_moss_w4a8 ? ((size_t)Kq * D_out / 2 + (size_t)Kq * D_out / 8) : (size_t)Kq * D_out) + (size_t)g * nb * (g_moss_w4a8 ? 64 : 128);
            const float *cs_cur = (const float *)(mg + 256);
            hvx_copy(w + w8, mg + 512, 1024);
            uint64_t t0 = HAP_perf_get_time_us();
            hmx_i8_load_bias4(w + w8);
            for (uint32_t pp = 0; pp < (tiles + 1) / 2; pp++)
                hmx_i8_2p_64c_b4(v_a8[q] + (size_t)pp * Kq * 64, w, nb, pl + pp * 8192);
            *t_hmx += HAP_perf_get_time_us() - t0;
            if (posting) { uint64_t p0_ = HAP_perf_get_time_us(); st_wait(&ptok); posting = 0; g_tpost += HAP_perf_get_time_us() - p0_; }
            st_init(&ptok, POSTW); posting = 1;
            for (int p = 0; p < POSTW; p++) {
                pj[p] = (down_i8_post_t){ pl, v_acc, x, cs_cur, rs4[q], M, D_out, m0, g,
                                          tiles * p / POSTW, tiles * (p + 1) / POSTW, q, 1, &ptok };
                worker_pool_job_t job = { down_i8_post_worker, &pj[p] }; moss_submit(g_pool, job);
            }
        }
    }
    if (posting) { uint64_t p0_ = HAP_perf_get_time_us(); st_wait(&ptok); g_tpost += HAP_perf_get_time_us() - p0_; }
    moss_dispatch_end();
}
'''
text = text[:i8_start] + prod_i8 + down_i8_helper + text[i8_end:]

# Product_multi: 3-buffer VTCM ring (fits 36 tiles = 1152 rows single-pass in 8 MiB VTCM when no-LoRA),
# DMA activation copy (zero HVX contention with Q4 dequant), persistent 7+1 crew, and split-half Q4 overlap.
start = text.index('static void product_multi(const uint16_t *act, act_fill_t fill, void *farg, uint32_t M, uint32_t K, const wset_t *ws, int nw, uint32_t mt, int gelu, uint64_t *t_hmx)\n{')
end = text.index('\n}', start) + 2
product = text[start:end]
product = replace_once(
    product,
    '''    const int nout = gelu >= 2 || anyrr ? 4 : 2;       /* a head's pairs: four buffers, two pairs, as the SwiGLU's */
    /* with a LoRA each weight buffer has lb's group after it, copied ahead with the weights (the main thread copied it before each
       group's HMX, which cost MOSS's up stage 23 ms more with the DMD LoRA) */
    const uint32_t lbx = nlora ? lrm * 128 : 0, wstride = wt_bytes + lbx;
    /* OPT_PREFILL: two activation buffers in VTCM (the next batch made into the other while the HMX reads this one) */
    const int pv = (g_opt & OPT_PREFILL) && fill && !nlora && M / 32 > 1;
    while (mt > 1 && mt * (tile_bytes * (1 + pv) + lora_bytes) + 2 * wstride + 8192 + nout * mt * 2 * BLK > VTCM_BYTES - 65536) mt--;''',
    '''    const uint32_t lbx = nlora ? lrm * 128 : 0, wstride = wt_bytes + lbx;
    const int pv = (g_opt & OPT_PREFILL) && fill && !nlora && M / 32 > 1;
    const uint32_t all_t = M / 32;
    const int nout3 = (moss_tuned >= 3) && !nlora && !pv && (gelu >= 2 || anyrr) && all_t <= mt &&
                      ((size_t)all_t * (tile_bytes + 4 * 2 * BLK) + 2 * wstride + 8192 > VTCM_BYTES - 65536) &&
                      ((size_t)all_t * (tile_bytes + 3 * 2 * BLK) + 2 * wstride + 8192 <= VTCM_BYTES - 8192);
    const int nout = nout3 ? 3 : (gelu >= 2 || anyrr ? 4 : 2);
    const uint32_t vresv = nout3 ? 8192 : 65536;
    while (mt > 1 && mt * (tile_bytes * (1 + pv) + lora_bytes) + 2 * wstride + 8192 + nout * mt * 2 * BLK > VTCM_BYTES - vresv) mt--;'''
)
product = replace_once(product, '    uint8_t *v_act0 = vtcm,', '''    int moss_pairs = 0;
    if (moss_tuned >= 2 && g_wfmt == 2 && !pv) {
        mt = moss_row_tiles(M, K, mt);
        moss_pairs = moss_lora_pair_count(M, K, nw, nlora, lrm, g_lora == 1.f);
        for (int i = 0; moss_pairs && i < nw; ++i)
            if (!ws[i].la || !ws[i].lb || WLR(ws[i]) != 128 || ws[i].wk || ws[i].k0) moss_pairs = 0;
    }
    moss_dispatch_begin((moss_tuned >= 3) && !(g_opt & OPT_PREFILL));
    uint8_t *v_act0 = vtcm,''')
if product.count('worker_pool_submit(g_pool, job);') != 4 or 'return' in product[product.index('moss_dispatch_begin'):]:
    raise SystemExit('Review leaf jobs and exits in product_multi')
for name in ('pj2[slot][p]', 'pj2[ps_][p]', 'pj[p]'):
    prefix = 'worker_pool_job_t job = { post_worker, &' + name + ' }; '
    product = replace_once(product, prefix + 'worker_pool_submit(g_pool, job);', prefix + 'moss_submit(g_pool, job);')
product = product[:-1] + '    moss_dispatch_end();\n}'
product = replace_once(
    product,
    'else if (fill) fill(farg, v_act, m0, tiles); else copy_parallel(v_act, (const uint8_t *)act + (size_t)m0 * tile_bytes, tiles * tile_bytes);',
    'else if (fill) fill(farg, v_act, m0, tiles); else if (moss_tuned >= 3 && (g_opt & OPT_WDMA)) moss_dma_copy_sync(v_act, (const uint8_t *)act + (size_t)m0 * tile_bytes, (size_t)tiles * tile_bytes); else copy_parallel(v_act, (const uint8_t *)act + (size_t)m0 * tile_bytes, tiles * tile_bytes);'
)
# Wire 3-buffer ring indexing & sync when nout3 is active (zero-wait for Gate/first-half, single tok2[0] wait before Up/second-half).
product = replace_once(
    product,
    '''        const int sw = gelu >= 2;                                         /* swiglu pairs: wi alternates, g advances every two */
        for (uint32_t gi = 0, wi = 0, g = 0; wi < (uint32_t)nw; gi++)
        {
            const uint32_t N = ws[wi].N; uint16_t *out = ws[sw ? 0 : wi].out; const int mode = ws[wi].mode;
            const int slot = (gi >> 1) & 1;                                   /* SwiGLU: this pair's buffers */
            const int pr = !sw && ws[wi].rrw != 0, ps_ = (int)((g >> 1) & 1);  /* groups 2h, 2h + 1 (head h) a pair, slot h & 1 */
            uint8_t *w = v_w[gi & 1], *v_out = sw ? v_outs[2 * slot + wi] : pr ? v_outs[2 * ps_ + (g & 1)] : v_outs[gi & 1];
            uint64_t w0_ = HAP_perf_get_time_us(); wcopy_wait(&cj); g_tav += HAP_perf_get_time_us() - w0_;
            uint32_t nwi = wi, ng = g + 1; if (ng == N / 64) { nwi++; ng = 0; }
            if (sw) { nwi = wi ^ 1; ng = wi ? g + 1 : g; if (ng == N / 64) nwi = (uint32_t)nw; }
            /* swiglu: this gate group's HMX overwrites the buffers of the pair two back, whose post may still be reading them */
            if (sw && wi == 0 && posting2[slot]) { uint64_t p0_ = HAP_perf_get_time_us(); st_wait(&tok2[slot]); posting2[slot] = 0; g_tpost += HAP_perf_get_time_us() - p0_; }
            if (pr && !(g & 1))
            {   /* a head's first group into its slot: the pair two heads back and any plain group's post must have left those buffers */
                uint64_t p0_ = HAP_perf_get_time_us();
                if (posting) { st_wait(&ptok); posting = 0; post_slot = -1; }
                if (posting2[ps_]) { st_wait(&tok2[ps_]); posting2[ps_] = 0; }
                g_tpost += HAP_perf_get_time_us() - p0_;
            }''',
    '''        const int sw = gelu >= 2;                                         /* swiglu pairs: wi alternates, g advances every two */
        uint32_t pr_pair = 0;
        for (uint32_t gi = 0, wi = 0, g = 0; wi < (uint32_t)nw; gi++)
        {
            const uint32_t N = ws[wi].N; uint16_t *out = ws[sw ? 0 : wi].out; const int mode = ws[wi].mode;
            const int slot = nout3 ? 0 : (int)((gi >> 1) & 1);
            const int pr = !sw && ws[wi].rrw != 0, ps_ = nout3 ? 0 : (int)((g >> 1) & 1);
            const uint32_t pid_ = sw ? (gi >> 1) : pr_pair;
            const int bA_ = nout3 ? (int)((2u * pid_) % 3u) : (sw ? 2 * slot : 2 * ps_);
            const int bB_ = nout3 ? (int)((2u * pid_ + 1u) % 3u) : (sw ? 2 * slot + 1 : 2 * ps_ + 1);
            uint8_t *w = v_w[gi & 1], *v_out = sw ? v_outs[wi ? bB_ : bA_] : pr ? v_outs[(g & 1) ? bB_ : bA_] : v_outs[gi & 1];
            uint64_t w0_ = HAP_perf_get_time_us(); wcopy_wait(&cj); g_tav += HAP_perf_get_time_us() - w0_;
            uint32_t nwi = wi, ng = g + 1; if (ng == N / 64) { nwi++; ng = 0; }
            if (sw) { nwi = wi ^ 1; ng = wi ? g + 1 : g; if (ng == N / 64) nwi = (uint32_t)nw; }
            if (sw && (nout3 ? wi == 1 : wi == 0) && posting2[slot]) { uint64_t p0_ = HAP_perf_get_time_us(); st_wait(&tok2[slot]); posting2[slot] = 0; g_tpost += HAP_perf_get_time_us() - p0_; }
            if (pr && !(g & 1))
            {
                uint64_t p0_ = HAP_perf_get_time_us();
                if (posting) { st_wait(&ptok); posting = 0; post_slot = -1; }
                if (!nout3 && posting2[ps_]) { st_wait(&tok2[ps_]); posting2[ps_] = 0; }
                g_tpost += HAP_perf_get_time_us() - p0_;
            }
            if (pr && nout3 && (g & 1) && posting2[0]) { uint64_t p0_ = HAP_perf_get_time_us(); st_wait(&tok2[0]); posting2[0] = 0; g_tpost += HAP_perf_get_time_us() - p0_; }'''
)
product = replace_once(
    product,
    'pj2[slot][p] = (post_job_t){ v_out, out, mode, gelu, M, N, m0, g, tiles * p / POSTW, tiles * (p + 1) / POSTW, &tok2[slot], v_outs[2 * slot], 0 };',
    'pj2[slot][p] = (post_job_t){ v_out, out, mode, gelu, M, N, m0, g, tiles * p / POSTW, tiles * (p + 1) / POSTW, &tok2[slot], v_outs[bA_], 0 };'
)
product = replace_once(
    product,
    'pj2[ps_][p].gain = WS_GAIN(ws[wi]); pj2[ps_][p].srcA = v_outs[2 * ps_]; pj2[ps_][p].rrw = ws[wi].rrw; pj2[ps_][p].rrope = ws[wi].rrope;',
    'pj2[ps_][p].gain = WS_GAIN(ws[wi]); pj2[ps_][p].srcA = v_outs[bA_]; pj2[ps_][p].rrw = ws[wi].rrw; pj2[ps_][p].rrope = ws[wi].rrope;'
)
product = replace_once(
    product,
    '''                    worker_pool_job_t job = { post_worker, &pj2[ps_][p] }; moss_submit(g_pool, job);
                }
                wi = nwi; g = ng; continue;''',
    '''                    worker_pool_job_t job = { post_worker, &pj2[ps_][p] }; moss_submit(g_pool, job);
                }
                ++pr_pair;
                wi = nwi; g = ng; continue;'''
)
# A second candidate uses the existing cache-coherent DMA chain for the
# LoRA B matrix. Wait on the descriptor before use, independently per slot.
product = replace_once(product, 'copy_job_t lbj[2];', 'volatile uint32_t *moss_lb[2] = {0}; copy_job_t lbj[2];')
product = replace_once(product, 'copy_start(&lbj[b_], v_w[b_] + wt_bytes,', '''if (moss_tuned == 4 && moss_pairs) moss_lb[b_] = kdma_copy(v_w[b_] + wt_bytes, (const uint8_t *)ws[set_].lb + (size_t)(grp_) * WLR(ws[set_]) * 128, WLR(ws[set_]) * 128); else copy_start(&lbj[b_], v_w[b_] + wt_bytes,''')
product = replace_once(product, 'st_wait(&lbj[gi & 1].tok);', '''if (moss_lb[gi & 1]) kdma_wait(moss_lb[gi & 1]); else st_wait(&lbj[gi & 1].tok);''')
product = replace_once(product, '        wcopy_t cj;', '''        wcopy_t cj, cj1;
        copy_job_t moss_a[2];
        if (moss_pairs) copy_start(&moss_a[0], v_w[0], (const uint8_t *)ws[0].la, wt_bytes);''')
product = replace_once(product, '        if (nlora)\n        {   /* act la', '''        if (moss_pairs) {
            #include "moss_lora.inc"
        } else if (nlora)
        {   /* act la''')
# Split-half Q4 dequant overlap: wait only on half-0 before computing half-0 HMX,
# while half-1 finishes dequantizing on HVX workers and next group prefetches into cj_nxt.
product = replace_once(
    product,
    '            uint64_t w0_ = HAP_perf_get_time_us(); wcopy_wait(&cj); g_tav += HAP_perf_get_time_us() - w0_;',
    '''            wcopy_t *cj_cur = (gi & 1) ? &cj1 : &cj, *cj_nxt = (gi & 1) ? &cj : &cj1;
            const int split_deq = moss_tuned >= 3 && g_wfmt == 2 && ws[wi].la && cj_cur->deq == 1 && (cj_cur->n & 1) == 0;
            uint64_t w0_ = HAP_perf_get_time_us(); if (split_deq) wcopy_wait_half(cj_cur, 0); else wcopy_wait(cj_cur); g_tav += HAP_perf_get_time_us() - w0_;'''
)
product = replace_once(
    product,
    '            if (nwi < (uint32_t)nw) { wcopy_group(&cj, v_w[(gi + 1) & 1], &ws[nwi], ng, K); LB_START((gi + 1) & 1, nwi, ng); }',
    '            if (nwi < (uint32_t)nw) { wcopy_group(cj_nxt, v_w[(gi + 1) & 1], &ws[nwi], ng, K); LB_START((gi + 1) & 1, nwi, ng); }'
)
product = replace_once(
    product,
    '''                    hmx_mpy_chunks_lora(ap, act_ctrl, w, wgt_ctrl, o, 0, g_bias, chunk, nchunks, lp, v_lb, lr_ / 32);
                    hmx_mpy_chunks_lora(ap, act_ctrl, w + half, wgt_ctrl, o + BLK, 0, g_bias, chunk, nchunks, lp, v_lb + lhalf, lr_ / 32);
                }''',
    '''                    hmx_mpy_chunks_lora(ap, act_ctrl, w, wgt_ctrl, o, 0, g_bias, chunk, nchunks, lp, v_lb, lr_ / 32);
                    if (!split_deq) hmx_mpy_chunks_lora(ap, act_ctrl, w + half, wgt_ctrl, o + BLK, 0, g_bias, chunk, nchunks, lp, v_lb + lhalf, lr_ / 32);
                }
                if (split_deq) {
                    uint64_t w1_ = HAP_perf_get_time_us(); wcopy_wait_half(cj_cur, 1); g_tav += HAP_perf_get_time_us() - w1_;
                    for (uint32_t j = 0; j < tiles; j++) {
                        uint8_t *ap = v_act + j * tile_bytes, *o = v_out + j * 2 * BLK, *lp = t_ + j * lt_bytes;
                        hmx_mpy_chunks_lora(ap, act_ctrl, w + half, wgt_ctrl, o + BLK, 0, g_bias, chunk, nchunks, lp, v_lb + lhalf, lr_ / 32);
                    }
                }'''
)
text = text[:start] + product + text[end:]

# Make the multi-slab attention path online: one QK pass, incremental maxima,
# and a rescaled P*V accumulator. The ordinary one-slab path is unaffected.
text = replace_once(text, 'static const HVX_Vector *g_smax;', 'static const HVX_Vector *g_smax;\nstatic HVX_Vector *g_smax_out;')
sm_start = text.index('static void softmax_rows(')
sm_end = text.index('\n}', sm_start) + 2
sm_rows = text[sm_start:sm_end]
sm_rows = replace_once(
    sm_rows,
    '        const HVX_Vector mrow = g_smax ? g_smax[k] : Q6_V_vsplat_R(Q6_R_vextract_VR(m, 0));',
    '        if (g_smax_out) g_smax_out[k] = Q6_V_vsplat_R(Q6_R_vextract_VR(m, 0));\n'
    '        const HVX_Vector mrow = g_smax ? g_smax[k] : Q6_V_vsplat_R(Q6_R_vextract_VR(m, 0));'
)
text = text[:sm_start] + sm_rows + text[sm_end:]

online_helpers = '''
typedef union { uint16_t u; __fp16 h; } moss_half_bits_t;
static void moss_attention_online_rows(HVX_Vector *running, const HVX_Vector *local, int first,
                                       HVX_Vector *beta, float alpha[32])
{
    for (int k = 0; k < 16; k++) {
        const uint32_t oldp = (uint32_t)Q6_R_vextract_VR(running[k], 0);
        const uint32_t curp = (uint32_t)Q6_R_vextract_VR(local[k], 0);
        moss_half_bits_t o0 = { (uint16_t)oldp }, o1 = { (uint16_t)(oldp >> 16) };
        moss_half_bits_t c0 = { (uint16_t)curp }, c1 = { (uint16_t)(curp >> 16) };
        const float old0 = (float)o0.h, old1 = (float)o1.h;
        const float cur0 = (float)c0.h, cur1 = (float)c1.h;
        float alpha0, alpha1;
        const float beta0 = moss_attention_online_weight(old0, cur0, first, &alpha0);
        const float beta1 = moss_attention_online_weight(old1, cur1, first, &alpha1);
        const float max0 = first || cur0 > old0 ? cur0 : old0;
        const float max1 = first || cur1 > old1 ? cur1 : old1;
        moss_half_bits_t n0 = { 0 }, n1 = { 0 };
        n0.h = (__fp16)max0; n1.h = (__fp16)max1;
        running[k] = Q6_V_vsplat_R((uint32_t)n0.u | ((uint32_t)n1.u << 16));
        alpha[2 * k] = alpha0;
        alpha[2 * k + 1] = alpha1;
        beta[k] = rows_hf(splat_sf(beta0), splat_sf(beta1));
    }
}
static void moss_attention_online_scale(uint8_t *scores, uint32_t blocks, const HVX_Vector *beta)
{
    HVX_Vector *s = (HVX_Vector *)scores;
    for (uint32_t b = 0; b < blocks; b++) for (int k = 0; k < 16; k++)
        s[b * 16 + k] = hf(Q6_Vqf16_vmpy_VhfVhf(s[b * 16 + k], beta[k]));
}
'''
text = replace_once(text, 'static void attention_big(', online_helpers + 'static void attention_big(')
ab_start = text.index('static void attention_big(')
ab_end = text.index('\n}', ab_start) + 2
abig = text[ab_start:ab_end]
abig = replace_once(
    abig,
    '    const uint32_t nq = M / 32, nk = L / 32; uint32_t ns = ((VTCM_BYTES - 65536) / BLK - 16) / 11;\n    ns &= ~15u; if (ns >= nk) ns = nk;',
    '''    const uint32_t nq = M / 32, nk_full = L / 32;
    const uint32_t nk = (g_moss_valid_keys && g_moss_valid_keys < L) ? (g_moss_valid_keys + 31u) / 32u : nk_full;
    const uint32_t q_stride = moss_q_stride ? moss_q_stride : M;
    uint32_t ns = ((VTCM_BYTES - 65536) / BLK - 16) / 11;
    ns &= ~15u; if (!ns) ns = nk < 16 ? nk : 16; if (ns >= nk) ns = nk;'''
)
abig = replace_once(
    abig,
    '    HVX_Vector *mx = (HVX_Vector *)memalign(128, (size_t)nq * 16 * 128); float *sum = (float *)malloc((size_t)nq * 32 * 4); if (!mx || !sum) { free(mx); free(sum); return; }',
    '''    HVX_Vector *mx = (HVX_Vector *)memalign(128, (size_t)nq * 32 * 128);
    HVX_Vector *local = mx ? mx + (size_t)nq * 16 : 0;
    float *sum = (float *)malloc((size_t)nq * 32 * 4);
    if (!mx || !sum) { free(mx); free(sum); return; }
    memset(v_one, 0, (size_t)ns * BLK);
    { __fp16 *o1 = (__fp16 *)v_one; for (uint32_t kk = 0; kk < 32 * ns; kk++) o1[(kk >> 5) * 1024 + 32 * ((kk & 31) & ~1) + (kk & 1)] = (__fp16)1.f; }
    moss_dispatch_begin(moss_tuned >= 3);'''
)
abig = replace_once(
    abig,
    '        const uint16_t *qh = q + (size_t)hd * M * DH; const int hk = hd / kvrep; const uint16_t *kh = k + (size_t)hk * L * DH, *vh = v + (size_t)hk * L * DH;\n        #define SLAB_K(b0_, n_) do { for (uint32_t t_ = 0; t_ < (n_); t_++) for (int j_ = 0; j_ < 4; j_++) transpose_block(v_kt + (t_ / 2) * kt_group + (t_ % 2) * kt_half + j_ * BLK, kh + ((size_t)((b0_) + t_) * 4 + j_) * BH); scatter_fence(v_kt); } while (0)\n        #define SLAB_MK(b0_, n_) { mk[0] > 32 * (b0_) ? mk[0] - 32 * (b0_) : 0, mk[1] > 32 * (b0_) ? (mk[1] - 32 * (b0_) < 32 * (n_) ? mk[1] - 32 * (b0_) : 32 * (n_)) : 0, mk[2] > 32 * (b0_) ? mk[2] - 32 * (b0_) : 0, mk[3] > 32 * (b0_) ? (mk[3] - 32 * (b0_) < 32 * (n_) ? mk[3] - 32 * (b0_) : 32 * (n_)) : 0 }\n        memset(sum, 0, (size_t)nq * 32 * 4);',
    '''        const uint16_t *qh = q + (size_t)hd * q_stride * DH; const int hk = hd / kvrep;
        const uint16_t *kh = k + (size_t)hk * L * DH, *vh = v + (size_t)hk * L * DH;
        uint32_t mkm[4] = { mk[0], mk[1], mk[2], mk[3] };
        if (g_moss_valid_keys && mkm[2] == mkm[3]) { mkm[2] = g_moss_valid_keys; mkm[3] = nk * 32u; }
        #define SLAB_K(b0_, n_) do { \\
            if (g_moss_k_pretransposed) moss_dma_copy_sync(v_kt, (const uint8_t *)(kh + (size_t)(b0_) * 4 * BLK / 2), (size_t)(n_) * 4 * BLK); \\
            else { for (uint32_t t_ = 0; t_ < (n_); t_++) for (int j_ = 0; j_ < 4; j_++) transpose_block(v_kt + (t_ / 2) * kt_group + (t_ % 2) * kt_half + j_ * BLK, kh + ((size_t)((b0_) + t_) * 4 + j_) * BH); scatter_fence(v_kt); } \\
        } while (0)
        #define SLAB_MK(b0_, n_) { mkm[0] > 32 * (b0_) ? mkm[0] - 32 * (b0_) : 0, mkm[1] > 32 * (b0_) ? (mkm[1] - 32 * (b0_) < 32 * (n_) ? mkm[1] - 32 * (b0_) : 32 * (n_)) : 0, mkm[2] > 32 * (b0_) ? mkm[2] - 32 * (b0_) : 0, mkm[3] > 32 * (b0_) ? (mkm[3] - 32 * (b0_) < 32 * (n_) ? mkm[3] - 32 * (b0_) : 32 * (n_)) : 0 }
        memset(sum, 0, (size_t)nq * 32 * 4);
        const HVX_Vector lowest = Q6_Vh_vsplat_R(0xfbff);
        for (size_t i = 0; i < (size_t)nq * 16; i++) mx[i] = lowest;'''
)
pre_start = abig.index('        if (nk > ns)')
first_slab = abig.index('        for (uint32_t b0 = 0; b0 < nk; b0 += ns)', pre_start)
pre_end = abig.index('        for (uint32_t b0 = 0; b0 < nk; b0 += ns)', first_slab + 1)
abig = abig[:pre_start] + abig[pre_end:]
abig = replace_once(
    abig,
    '            for (uint32_t g = 0; g < 2; g++) for (uint32_t ha = 0; ha < 2; ha++)\n                hvx_copy(v_v + (size_t)g * n * 4 * BLK / 2 + (size_t)ha * n * BLK, (const uint8_t *)(vh + (size_t)g * L * 64 + (size_t)ha * nk * BH + (size_t)b0 * BH), n * BLK);\n            memset(v_one, 0, (size_t)n * BLK); { __fp16 *o1 = (__fp16 *)v_one; for (uint32_t kk = 0; kk < 32 * n; kk++) o1[(kk >> 5) * 1024 + 32 * ((kk & 31) & ~1) + (kk & 1)] = (__fp16)1.f; }',
    '''            for (uint32_t g = 0; g < 2; g++) for (uint32_t ha = 0; ha < 2; ha++)
                moss_dma_copy_sync(v_v + (size_t)g * n * 4 * BLK / 2 + (size_t)ha * n * BLK,
                                   (const uint8_t *)(vh + (size_t)g * L * 64 + (size_t)ha * nk_full * BH + (size_t)b0 * BH), n * BLK);'''
)
abig = replace_once(abig, 'const uint16_t *qh = q + (size_t)hd * q_stride * DH;', 'const uint16_t *qh = q + (size_t)hd * q_stride * DH;')
abig = replace_once(
    abig,
    '                hvx_copy(v_q, (const uint8_t *)(qh + (size_t)qt * 4 * BH), 4 * BLK);\n                hmx_mpy_row(v_q, qk_act, v_kt, qk_wgt, v_s, kt_half, g_bias, n);\n                HVX_Vector rs[16]; sm_async_t sa; g_smax = nk > ns ? mx + (size_t)qt * 16 : 0;\n                softmax_start(&sa, (__fp16 *)v_s, n, mks, rs, -1);\n                uint64_t c = HAP_perf_get_time_us(); MAIN_TAKE; while (__atomic_load_n(&sa.done, __ATOMIC_ACQUIRE) < SMJ) { } *t_sm += HAP_perf_get_time_us() - c;\n                g_smax = 0;',
    '''                moss_dma_copy_sync(v_q, (const uint8_t *)(qh + (size_t)qt * 4 * BH), 4 * BLK);
                hmx_mpy_row(v_q, qk_act, v_kt, qk_wgt, v_s, kt_half, g_bias, n);
                HVX_Vector rs[16], beta[16]; float alpha[32]; sm_async_t sa;
                g_smax = 0; g_smax_out = local + (size_t)qt * 16;
                softmax_start(&sa, (__fp16 *)v_s, n, mks, rs, -1);
                uint64_t c = HAP_perf_get_time_us(); MAIN_TAKE; while (__atomic_load_n(&sa.done, __ATOMIC_ACQUIRE) < SMJ) kpause(); *t_sm += HAP_perf_get_time_us() - c;
                g_smax_out = 0;
                moss_attention_online_rows(mx + (size_t)qt * 16, local + (size_t)qt * 16, b0 == 0, beta, alpha);
                moss_attention_online_scale(v_s, n, beta);'''
)
abig = replace_once(
    abig,
    '                for (int kk = 0; kk < 16; kk++) { const __fp16 *sf_ = (const __fp16 *)&((HVX_Vector *)v_sum)[kk]; sum[qt * 32 + 2 * kk] += (float)sf_[0]; sum[qt * 32 + 2 * kk + 1] += (float)sf_[1]; }\n                uint16_t *od = blk(o, D, qt, 4 * hd);\n                if (b0 == 0) hvx_copy((uint8_t *)od, v_o, 4 * BLK);\n                else { HVX_Vector *d_ = (HVX_Vector *)od; const HVX_Vector *a_ = (const HVX_Vector *)v_o; for (int kk = 0; kk < 64; kk++) d_[kk] = add_hf(d_[kk], a_[kk]); }',
    '''                for (int kk = 0; kk < 16; kk++) {
                    const __fp16 *sf_ = (const __fp16 *)&((HVX_Vector *)v_sum)[kk];
                    sum[qt * 32 + 2 * kk] = alpha[2 * kk] * sum[qt * 32 + 2 * kk] + (float)sf_[0];
                    sum[qt * 32 + 2 * kk + 1] = alpha[2 * kk + 1] * sum[qt * 32 + 2 * kk + 1] + (float)sf_[1];
                }
                uint16_t *od = blk(o, D, qt, 4 * hd);
                if (b0 == 0) hvx_copy((uint8_t *)od, v_o, 4 * BLK);
                else {
                    HVX_Vector *d_ = (HVX_Vector *)od; const HVX_Vector *a_ = (const HVX_Vector *)v_o;
                    for (int kk = 0; kk < 16; kk++) {
                        const HVX_Vector old_scale = rows_hf(splat_sf(alpha[2 * kk]), splat_sf(alpha[2 * kk + 1]));
                        for (int bb = 0; bb < 4; bb++) {
                            const int ix = bb * 16 + kk;
                            d_[ix] = hf(Q6_Vqf16_vadd_VhfVhf(hf(Q6_Vqf16_vmpy_VhfVhf(d_[ix], old_scale)), a_[ix]));
                        }
                    }
                }'''
)
abig = replace_once(abig, '    free(mx); free(sum);', '    g_smax = 0; g_smax_out = 0; moss_dispatch_end();\n    free(mx); free(sum);')
text = text[:ab_start] + abig + text[ab_end:]

# Keep the softmax jobs on the resident crew when attention_big owns it.
sm_start = text.index('static void softmax_start(')
sm_end = text.index('\n}', sm_start) + 2
sm_start_fn = text[sm_start:sm_end]
sm_start_fn = sm_start_fn.replace('worker_pool_submit(g_pool, job);', 'moss_submit(g_pool, job);')
text = text[:sm_start] + sm_start_fn + text[sm_end:]

# Attention: support trimmed query rows (moss_q_stride) + 3-way DMA double-buffering of v_q/v_kt/v_v
# when K was pre-transposed in Stage 1 post_worker (zero HVX transpose in Stage 3).
astart = text.index('static void attention(const uint16_t *q, uint32_t M, const uint16_t *k, const uint16_t *v, uint32_t L, const uint32_t *mk, int kvrep, uint16_t *o, uint64_t *t_tr, uint64_t *t_sm)\n{')
aend = text.index('\n}', astart) + 2
attn = text[astart:aend]
attn = replace_once(
    attn,
    '''    const uint32_t nq = M / 32, nk = L / 32, qhead = nq * 4 * BLK, khead = nk * 4 * BLK, vhead = nk * 4 * BLK;
    uint8_t *v_q = g_vtcm, *v_kt = v_q + qhead, *v_v = v_kt + khead, *v_o = v_v + vhead, *v_s[3], *v_c;''',
    '''    const uint32_t nq = M / 32, nk = L / 32, qhead = nq * 4 * BLK, khead = nk * 4 * BLK, vhead = nk * 4 * BLK;
    const uint32_t nk_act = (g_moss_valid_keys && g_moss_valid_keys < L && g_causal < 0) ? ((g_moss_valid_keys + 31u) / 32u) : nk;
    const uint32_t khead_act = nk_act * 4 * BLK;
    const uint32_t q_row_stride = moss_q_stride ? moss_q_stride : M;
    const int adb = (moss_tuned >= 3) && (g_opt & OPT_HEADPAR) && kvrep == 1 && g_causal < 0 &&
                    ((size_t)8 * nq + (size_t)18 * nk + 36) * BLK <= VTCM_BYTES - 65536;
    const int kpre = g_moss_k_pretransposed && adb &&
                     ((size_t)8 * nq + (size_t)22 * nk + 36) * BLK <= VTCM_BYTES - 65536;
    uint8_t *v_qb[2] = { g_vtcm, adb ? g_vtcm + qhead : g_vtcm };
    uint8_t *v_ktb[2] = { v_qb[1] + qhead, kpre ? v_qb[1] + qhead + khead : v_qb[1] + qhead };
    uint8_t *v_vb[2] = { v_ktb[1] + khead, adb ? v_ktb[1] + khead + vhead : v_ktb[1] + khead };
    uint8_t *v_q = v_qb[0], *v_kt = v_ktb[0], *v_v = v_vb[0], *v_o = v_vb[1] + vhead, *v_s[3], *v_c;
    volatile uint32_t *dq_dma[2] = { 0, 0 }, *dk_dma[2] = { 0, 0 }, *dv_dma[2] = { 0, 0 };'''
)
attn = replace_once(
    attn,
    '    if (crew) dsm_start(&dg, nwk);\n    for (int hd = 0; hd < NH; hd++)\n    {\n        uint64_t a = HAP_perf_get_time_us();',
    '''    if (nk_act < nk) {
        for (int si_ = 0; si_ < 3; si_++) memset(v_s[si_] + (size_t)nk_act * BLK, 0, (size_t)(nk - nk_act) * BLK);
    }
    if (crew) dsm_start(&dg, nwk);
    if (adb) {
        dq_dma[0] = kdma_copy(v_qb[0], (const uint8_t *)q, qhead);
        if (kpre) dk_dma[0] = kdma_copy(v_ktb[0], (const uint8_t *)k, khead_act);
        dv_dma[0] = kdma_copy(v_vb[0], (const uint8_t *)v, vhead);
    }
    for (int hd = 0; hd < NH; hd++)
    {
        uint64_t a = HAP_perf_get_time_us();
        v_q = v_qb[hd & 1]; v_kt = v_ktb[hd & 1]; v_v = v_vb[hd & 1];
        if (adb) { kdma_wait(dq_dma[hd & 1]); if (kpre) kdma_wait(dk_dma[hd & 1]); kdma_wait(dv_dma[hd & 1]); }'''
)
attn = replace_once(
    attn,
    '#define QK(qt_, dst_) hmx_mpy_row(v_q + (qt_) * 4 * BLK, qk_act, v_kt, qk_wgt, (dst_), kt_half, g_bias, nk)',
    '#define QK(qt_, dst_) hmx_mpy_row(v_q + (qt_) * 4 * BLK, qk_act, v_kt, qk_wgt, (dst_), kt_half, g_bias, nk_act)'
)
attn = replace_once(
    attn,
    '            const uint32_t mt[4] = { mk[0], mk[1], g_causal >= 0 ? (uint32_t)g_causal + 32 * (qt + 1) : mk[2], g_causal >= 0 ? L : mk[3] };',
    '            const uint32_t eff_k_ = nk_act * 32u;\n            const uint32_t mt[4] = { mk[0] < eff_k_ ? mk[0] : eff_k_, mk[1] < eff_k_ ? mk[1] : eff_k_, g_causal >= 0 ? (uint32_t)g_causal + 32 * (qt + 1) : mk[2], g_causal >= 0 ? L : mk[3] };'
)
attn = replace_once(
    attn,
    '            if (crew) dsm_go(&dg, (__fp16 *)v_s[qt % 3], nk, mt, rs[qt % 3], dg_); else softmax_start(&sa, (__fp16 *)v_s[qt % 3], nk, mt, rs[qt % 3], dg_);',
    '            if (crew) dsm_go(&dg, (__fp16 *)v_s[qt % 3], nk_act, mt, rs[qt % 3], dg_); else softmax_start(&sa, (__fp16 *)v_s[qt % 3], nk_act, mt, rs[qt % 3], dg_);'
)
attn = replace_once(
    attn,
    '        if (g_opt & OPT_HEADPAR)',
    '        if (kpre) { /* Q, K^T, V already landed in VTCM via DMA */ }\n        else if (g_opt & OPT_HEADPAR)'
)
attn = replace_once(
    attn,
    '''            hp_arg_t ha = { v_q, v_v, v_kt, (const uint8_t *)(q + (size_t)hd * M * DH), (const uint8_t *)(v + (size_t)hk * L * DH), k + (size_t)hk * L * DH,
                            qhead, khead, nk, kt_group, kt_half, hd % kvrep == 0 };''',
    '''            hp_arg_t ha = { v_q, v_v, v_kt, (const uint8_t *)(q + (size_t)hd * q_row_stride * DH), (const uint8_t *)(v + (size_t)hk * L * DH), k + (size_t)hk * L * DH,
                            adb ? 0 : qhead, adb ? 0 : khead, nk, kt_group, kt_half, hd % kvrep == 0 };'''
)
attn = replace_once(
    attn,
    '        hvx_copy(v_q, (const uint8_t *)(q + (size_t)hd * M * DH), qhead);  /* q is head-major */',
    '        hvx_copy(v_q, (const uint8_t *)(q + (size_t)hd * q_row_stride * DH), qhead);  /* q is head-major */'
)
attn = replace_once(
    attn,
    '        uint64_t b = HAP_perf_get_time_us(); *t_tr += b - a;',
    '''        uint64_t b = HAP_perf_get_time_us(); *t_tr += b - a;
        if (adb && hd + 1 < NH) {
            const int nx = hd + 1, ns = nx & 1;
            dq_dma[ns] = kdma_copy(v_qb[ns], (const uint8_t *)(q + (size_t)nx * q_row_stride * DH), qhead);
            if (kpre) dk_dma[ns] = kdma_copy(v_ktb[ns], (const uint8_t *)(k + (size_t)nx * L * DH), khead_act);
            else prefetch(k + (size_t)nx * L * DH, khead_act);
            dv_dma[ns] = kdma_copy(v_vb[ns], (const uint8_t *)(v + (size_t)nx * L * DH), vhead);
        }'''
)
text = text[:astart] + attn + text[aend:]

# Helper to zero unused tail tiles of kbuf (OUT_HEADQ) and vb (OUT_HEADV) when valid rows < L.
kv_zero_helper = '''typedef struct { uint16_t *kb, *vb; uint32_t L, t0, nt; } kv_zero_t;
static void kv_zero_heads(void *a_, uint32_t h0, uint32_t h1) {
    const kv_zero_t *a = (const kv_zero_t *)a_;
    const uint32_t rem = a->nt - a->t0;
    for (uint32_t hd = h0; hd < h1; hd++) {
        memset(a->kb + (size_t)(hd * a->nt + a->t0) * 4 * BH, 0, (size_t)rem * 4 * BLK);
        for (uint32_t g = 0; g < 2; g++) {
            for (uint32_t h = 0; h < 2; h++) {
                memset(a->vb + (size_t)hd * a->L * DH + (size_t)g * a->L * 64 + (size_t)h * a->nt * BH + (size_t)a->t0 * BH,
                       0, (size_t)rem * BLK);
            }
        }
    }
}
'''

# Method 6 power controls. Keep the upstream power contract private to this overlay.
power_helpers = '''enum { MOSS_HAP_CORNER_DISABLE = 0, MOSS_HAP_POWER_SAVER_MODE = 4,
       MOSS_HAP_TURBO_PLUS = 0x70, MOSS_HMX_TURBO_PLUS = 0xB0 };
static void moss_power_params(HAP_power_request_t *pr, uint8_t corner, int sleep_disable)
{
    memset(pr, 0, sizeof(*pr)); pr->type = HAP_power_set_DCVS_v3;
    pr->dcvs_v3.set_dcvs_enable = TRUE; pr->dcvs_v3.dcvs_enable = TRUE;
    pr->dcvs_v3.dcvs_option = corner == HAP_DCVS_VCORNER_MAX ? HAP_DCVS_V2_PERFORMANCE_MODE : MOSS_HAP_POWER_SAVER_MODE;
    pr->dcvs_v3.set_bus_params = TRUE; pr->dcvs_v3.bus_params.target_corner = pr->dcvs_v3.bus_params.min_corner = corner;
    pr->dcvs_v3.bus_params.max_corner = HAP_DCVS_VCORNER_MAX;
    pr->dcvs_v3.set_core_params = TRUE; pr->dcvs_v3.core_params.target_corner = pr->dcvs_v3.core_params.min_corner = corner;
    pr->dcvs_v3.core_params.max_corner = HAP_DCVS_VCORNER_MAX;
    pr->dcvs_v3.set_sleep_disable = TRUE; pr->dcvs_v3.sleep_disable = sleep_disable;
}
static int moss_power_set_corner(uint32_t corner)
{
    if (corner > MOSS_CORNER_SUSTAINED) return KIPC_EBAD;
    const uint8_t next = corner == MOSS_CORNER_SUSTAINED ? MOSS_HAP_TURBO_PLUS : HAP_DCVS_VCORNER_MAX;
    const uint32_t hmx = corner == MOSS_CORNER_SUSTAINED ? MOSS_HMX_TURBO_PLUS : HAP_DCVS_EXP_VCORNER_MAX;
    if (g_moss_corner != next || g_moss_hmx_corner != hmx) g_voted = 0;
    g_moss_corner = next; g_moss_hmx_corner = hmx;
    return 0;
}
static int moss_power_idle(void)
{
    HAP_power_request_t pr; int err = 0;
    moss_power_params(&pr, MOSS_HAP_CORNER_DISABLE, FALSE);
    int rc = HAP_power_set((void *)&g_pctx, &pr); if (rc && !err) err = rc;
#if __HEXAGON_ARCH__ >= 75
    memset(&pr, 0, sizeof(pr)); pr.type = HAP_power_set_HMX_v2;
    pr.hmx_v2.set_power = TRUE; pr.hmx_v2.power_up = FALSE; pr.hmx_v2.set_clock = TRUE;
    rc = HAP_power_set((void *)&g_pctx, &pr); if (rc && !err) err = rc;
#endif
    memset(&pr, 0, sizeof(pr)); pr.type = HAP_power_set_HMX; pr.hmx.power_up = FALSE;
    rc = HAP_power_set((void *)&g_pctx, &pr); if (rc && !err) err = rc;
    memset(&pr, 0, sizeof(pr)); pr.type = HAP_power_set_HVX; pr.hvx.power_up = FALSE;
    rc = HAP_power_set((void *)&g_pctx, &pr); if (rc && !err) err = rc;
    g_voted = 0;
    return err;
}
'''
text = replace_once(text, 'static int eng_begin(eng_t *e)', power_helpers + 'static int eng_begin(eng_t *e)')
text = replace_once(text,
    '''    memset(&pr, 0, sizeof(pr)); pr.type = HAP_power_set_DCVS_v3;
    pr.dcvs_v3.set_dcvs_enable = TRUE; pr.dcvs_v3.dcvs_enable = TRUE; pr.dcvs_v3.dcvs_option = HAP_DCVS_V2_PERFORMANCE_MODE;
    pr.dcvs_v3.set_bus_params = TRUE; pr.dcvs_v3.bus_params.min_corner = pr.dcvs_v3.bus_params.max_corner = pr.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_MAX;
    pr.dcvs_v3.set_core_params = TRUE; pr.dcvs_v3.core_params.min_corner = pr.dcvs_v3.core_params.max_corner = pr.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_MAX;
    pr.dcvs_v3.set_sleep_disable = TRUE; pr.dcvs_v3.sleep_disable = TRUE;
    if (vote) HAP_power_set((void *)&g_pctx, &pr);''',
    '''    moss_power_params(&pr, g_moss_corner, TRUE);
    if (vote) {
        int pe = HAP_power_set((void *)&g_pctx, &pr);
        if (pe && g_moss_corner != HAP_DCVS_VCORNER_MAX) {
            g_moss_corner = HAP_DCVS_VCORNER_MAX; g_moss_hmx_corner = HAP_DCVS_EXP_VCORNER_MAX;
            moss_power_params(&pr, g_moss_corner, TRUE); HAP_power_set((void *)&g_pctx, &pr);
        }
    }''')
text = replace_once(text,
    '''        pr.hmx_v2.target_corner = pr.hmx_v2.min_corner = pr.hmx_v2.max_corner = HAP_DCVS_EXP_VCORNER_MAX; pr.hmx_v2.perf_mode = 0;
        g_hmxclk = HAP_power_set((void *)&g_pctx, &pr);''',
    '''        pr.hmx_v2.target_corner = pr.hmx_v2.min_corner = pr.hmx_v2.max_corner = g_moss_hmx_corner; pr.hmx_v2.perf_mode = 0;
        g_hmxclk = HAP_power_set((void *)&g_pctx, &pr);
        if (g_hmxclk && g_moss_hmx_corner != HAP_DCVS_EXP_VCORNER_MAX) {
            g_moss_corner = HAP_DCVS_VCORNER_MAX; g_moss_hmx_corner = HAP_DCVS_EXP_VCORNER_MAX;
            moss_power_params(&pr, g_moss_corner, TRUE); HAP_power_set((void *)&g_pctx, &pr);
            pr.type = HAP_power_set_HMX_v2; pr.hmx_v2.set_power = TRUE; pr.hmx_v2.power_up = TRUE; pr.hmx_v2.set_clock = TRUE;
            pr.hmx_v2.target_corner = pr.hmx_v2.min_corner = pr.hmx_v2.max_corner = HAP_DCVS_EXP_VCORNER_MAX; pr.hmx_v2.perf_mode = 0;
            g_hmxclk = HAP_power_set((void *)&g_pctx, &pr);
        }''')

# Specialize just the MOSS entry. Keep VTCM acquired within one RPC only.
start = text.index('int kblock_k2run(')
end = text.index('\n}', start) + 2
k2 = text[start:end]
k2 = replace_once(k2, 'eng_begin(&eg)', 'moss_begin(&eg)')
k2 = replace_once(
    k2,
    '    g_wfmt = (inplace >> 8) & 3;                                     /* flags 0x100 / 0x200 / 0x300: q8 / q4 / i8 weights */',
    '    g_wfmt = (inplace >> 8) & 3;                                     /* flags 0x100 / 0x200 / 0x300: q8 / q4 / i8 weights */\n    g_moss_w4a8 = (moss && !klein && g_wfmt == 3 && (inplace & 0x2000) != 0);'
)
k2 = replace_once(k2, 'g_smj = 6;', 'g_smj = moss_tuned >= 3 ? 7 : 6;')
k2 = replace_once(
    k2,
    '    const int fr = (g_opt & OPT_RRPOST) != 0;   /* q\'s and k\'s norm and RoPE in the post */',
    '''    const int fr = (g_opt & OPT_RRPOST) != 0;   /* q's and k's norm and RoPE in the post */
    const uint32_t M_act = (moss && !klein && moss_tuned >= 3 && ka >= 64 && (uint32_t)ka < L)
        ? (uint32_t)(g_wfmt == 3 ? moss_active_rows_i8(ka, (int)L) : moss_active_rows(ka, (int)L)) : L;
    const int k_pre_tr = moss && !klein && moss_tuned >= 3 && fr && !(inplace & 0x70000) &&
                         (g_opt & OPT_HEADPAR) && (g_opt & OPT_VSHUFF) && (g_opt & OPT_WDMA) &&
                         ((size_t)8 * (M_act / 32) + (size_t)22 * (L / 32) + 36) * BLK <= VTCM_BYTES - 65536;'''
)
k2 = replace_once(
    k2,
    '''    STAGE(1, { wset_t w4[4] = { { wq, D, qb, OUT_HEADQ, 0, 0, 0, la[0], lb[0] }, { wk, KV, kbuf, OUT_HEADQ, 0, 0, 0, la[1], lb[1] },
                                { wv, KV, vb, OUT_HEADV, 0, 0, 0, la[2], lb[2] }, { wg, D, gb, OUT_ACT, 0, 0, 0, la[3], lb[3] } };
               if (fr) { w4[0].rrw = rrk[0]; w4[0].rrope = rope; w4[1].rrw = rrk[1]; w4[1].rrope = rope; }
               product_multi(0, ln_fill, &lf[0], L, D, w4, moss ? 3 : 4, 128, 0, &th); });''',
    '''    STAGE(1, { wset_t w4[4] = { { wq, D, qb, OUT_HEADQ, 0, 0, 0, la[0], lb[0] }, { wk, KV, kbuf, OUT_HEADQ, 0, 0, 0, la[1], lb[1] },
                                { wv, KV, vb, OUT_HEADV, 0, 0, 0, la[2], lb[2] }, { wg, D, gb, OUT_ACT, 0, 0, 0, la[3], lb[3] } };
               if (fr) { w4[0].rrw = rrk[0]; w4[0].rrope = rope; w4[1].rrw = rrk[1]; w4[1].rrope = rope; }
               g_hM = (M_act < L) ? L : 0; g_ht0 = 0;
               g_moss_kt_buf = k_pre_tr ? kbuf : 0;
               product_multi(0, ln_fill, &lf[0], M_act, D, w4, moss ? 3 : 4, 128, 0, &th);
               g_moss_kt_buf = 0;
               g_hM = 0;
               if (M_act < L) {
                   kv_zero_t kz = { kbuf, vb, L, M_act / 32, L / 32 };
                   tiles_parallel_range(kv_zero_heads, &kz, 0, KV / DH);
               } });'''
)
k2 = replace_once(
    k2,
    '    STAGE(3, attention(qb, L, kbuf, vb, L, mk, KREP, ob, &ttr, &tsm));',
    '    STAGE(3, { moss_q_stride = (M_act < L) ? L : 0; g_moss_k_pretransposed = k_pre_tr; g_moss_valid_keys = (moss && !klein && moss_tuned >= 3 && ka >= 64 && (uint32_t)ka < L && ka2 == 0 && kb2 == 0) ? (uint32_t)ka : 0; attention(qb, M_act, kbuf, vb, L, mk, KREP, ob, &ttr, &tsm); g_moss_valid_keys = 0; g_moss_k_pretransposed = 0; moss_q_stride = 0; });'
)
k2 = replace_once(
    k2,
    '    const int rp = (g_opt & OPT_RESPOST) && dstage != 3; g_resg = mv[0][2]; g_resx = x;   /* the residuals in the post */',
    '    const int rp = (g_opt & OPT_RESPOST) && dstage != 3; g_resg = mv[0][2]; g_resx = x;   /* the residuals in the post */\n    const int moss_stage_crew = moss && !klein && moss_tuned >= 3 && dstage != 3 && !(g_opt & OPT_PREFILL);\n    if (moss_stage_crew) moss_dispatch_begin(1);'
)
k2 = replace_once(
    k2,
    '''    STAGE(4, { if (!moss) elementwise((__fp16 *)ob, (const __fp16 *)gb, (size_t)L * D, 0);
               product_lo(ob, L, D, wo, D, rp ? x : yb, rp ? OUT_RESG : OUT_ACT, 128, la[4], lb[4], &th);
               if (dstage == 3) { hvx_copy((uint8_t *)x, (const uint8_t *)yb, L * D * 2); goto k2done; }
               if (!rp) residual(x, yb, L, mv[0][2]); });
    /* gate and up groups interleaved, silu(gate) * up made in VTCM: only the hidden row goes to DDR */
    STAGE(5, { wset_t w2[2] = { { wmg, F2, ha, OUT_SPLIT4, 0, 0, 0, la[5], lb[5] }, { wmu, F2, ha, OUT_SPLIT4, 0, 0, 0, la[6], lb[6] } }; product_multi(0, ln_fill, &lf[1], L, D, w2, 2, 128,
                                     moss ? 3 : 2, &th); });
    /* down in four K = 4096 quarters (the hidden's and the weight's): with K = 16384 only three row tiles fit VTCM and the 200MB of
     * weights were read 44 times a block; summed in fp16 into yb;
     * the hidden in four quarters (OUT_SPLIT4), the weight as four K quarters to match (Krea 4096 each, MOSS 2048) */
    g_resg = mv[1][2];
    STAGE(6, { for (int q = 0; q < 4; q++) product_lo(ha + (size_t)q * L * (F2 / 4), L, F2 / 4, WP(wmd, (size_t)q * (F2 / 4) * D), D, yb, q ? (rp && q == 3 ? OUT_ADDRESG : OUT_ADD) : OUT_ACT, 128,
                                                     la[7] ? la[7] + (size_t)q * (F2 / 4) * lb[7][-64] : 0, lb[7], &th);
               if (!rp) residual(x, yb, L, mv[1][2]); });''',
    '''    STAGE(4, { if (!moss) elementwise((__fp16 *)ob, (const __fp16 *)gb, (size_t)M_act * D, 0);
               product_lo(ob, M_act, D, wo, D, rp ? x : yb, rp ? OUT_RESG : OUT_ACT, 128, la[4], lb[4], &th);
               if (dstage == 3) { hvx_copy((uint8_t *)x, (const uint8_t *)yb, M_act * D * 2); goto k2done; }
               if (!rp) residual(x, yb, M_act, mv[0][2]); });
    /* gate and up groups interleaved, silu(gate) * up made in VTCM: only the hidden row goes to DDR */
    STAGE(5, {
        wset_t w2[2] = { { wmg, F2, ha, OUT_SPLIT4, 0, 0, 0, la[5], lb[5] }, { wmu, F2, ha, OUT_SPLIT4, 0, 0, 0, la[6], lb[6] } };
        product_multi(0, ln_fill, &lf[1], M_act, D, w2, 2, 128, moss ? 3 : 2, &th);
    });
    /* down in four K = 2048 quarters. Mode 5 (V81_FAST) factors sum_q (h_q A_q) B so LoRA-B runs once instead of 4x
     * and all four Q4 quarters run LoRA-free via hmx_mpy_group in a single VTCM pass. */
    g_resg = mv[1][2];
    STAGE(6, {
        const int factor_down = moss && !klein && moss_tuned == 5 && la[7] && lb[7] && g_lhdr &&
                                lb[7][-64] == 128 && !lb[7][-63] && g_lora == 1.f;
        if (factor_down) {
            if (g_moss_lt_words < (size_t)M_act * 128) {
                free(g_moss_lt);
                g_moss_lt = (uint16_t *)memalign(128, (size_t)M_act * 128 * 2);
                g_moss_lt_words = g_moss_lt ? (size_t)M_act * 128 : 0;
            }
        }
        if (factor_down && g_moss_lt) {
            const int saved_fmt = g_wfmt;
            g_wfmt = 0;
            for (int q = 0; q < 4; q++) {
                product_lo(ha + (size_t)q * M_act * (F2 / 4), M_act, F2 / 4,
                           la[7] + (size_t)q * (F2 / 4) * 128, 128, g_moss_lt,
                           q ? OUT_ADD : OUT_ACT, 128, 0, 0, &th);
            }
            g_wfmt = saved_fmt;
            for (int q = 0; q < 4; q++) {
                product_lo(ha + (size_t)q * M_act * (F2 / 4), M_act, F2 / 4,
                           WP(wmd, (size_t)q * (F2 / 4) * D), D, yb,
                           q ? OUT_ADD : OUT_ACT, 128, 0, 0, &th);
            }
            g_wfmt = 0; g_kc = 128;
            product_lo(g_moss_lt, M_act, 128, lb[7], D, yb,
                       rp ? OUT_ADDRESG : OUT_ADD, 128, 0, 0, &th);
            g_kc = 0; g_wfmt = saved_fmt;
            if (!rp) residual(x, yb, M_act, mv[1][2]);
        } else if (moss && !klein && g_wfmt == 3 && !la[7] && rp && moss_tuned >= 3) {
            product_down_i8_fused(ha, M_act, F2 / 4, wmd, D, x, &th);
        } else {
            for (int q = 0; q < 4; q++) product_lo(ha + (size_t)q * M_act * (F2 / 4), M_act, F2 / 4, WP(wmd, (size_t)q * (F2 / 4) * D), D, yb, q ? (rp && q == 3 ? OUT_ADDRESG : OUT_ADD) : OUT_ACT, 128,
                                                   la[7] ? la[7] + (size_t)q * (F2 / 4) * lb[7][-64] : 0, lb[7], &th);
            if (!rp) residual(x, yb, M_act, mv[1][2]);
        }
    });'''
)
k2 = replace_once(
    k2,
    'k2done:\n    #undef STAGE',
    '    if (moss_stage_crew) moss_dispatch_end();\nk2done:\n    g_moss_w4a8 = 0;\n    #undef STAGE'
)
if k2.count('eng_end(&eg)') != 3:
    raise SystemExit('Review K2 cleanup paths before enabling VTCM reuse')
k2 = k2.replace('eng_end(&eg)', 'moss_end(&eg)')
text = text[:start] + kv_zero_helper + '#include "moss_vtcm.inc"\n' + k2 + text[end:]

# Keep persistent worker crew across the full kblock_lin call (especially SwiGLU MLP: Gate+Up + 4x Down).
lstart = text.index('int kblock_lin(')
lend = text.index('\n}', lstart) + 2
klin = text[lstart:lend]
klin = replace_once(
    klin,
    '    g_wfmt = (flags >> 8) & 3; g_D = K <= MAXD ? K : MAXD; g_NH = 16;',
    '    g_wfmt = (flags >> 8) & 3; g_moss_w4a8 = (g_wfmt == 3 && (flags & 0x2000) != 0); g_D = K <= MAXD ? K : MAXD; g_NH = 16;'
)
klin = replace_once(klin, 'if (g_wfmt > 3) return AEE_EBADPARM;', 'if (g_wfmt > 3) { g_moss_w4a8 = 0; return AEE_EBADPARM; }')
klin = replace_once(klin, 'mode > 1) return AEE_EBADPARM;', 'mode > 1) { g_moss_w4a8 = 0; return AEE_EBADPARM; }')
klin = replace_once(klin, 'yLen < (size_t)M * N)) return AEE_EBADPARM;', 'yLen < (size_t)M * N)) { g_moss_w4a8 = 0; return AEE_EBADPARM; }')
klin = replace_once(klin, 'N % 128)) return AEE_EBADPARM;', 'N % 128)) { g_moss_w4a8 = 0; return AEE_EBADPARM; }')
klin = replace_once(klin, 'eng_t eg; int err = eng_begin(&eg); if (err) return err;', 'eng_t eg; int err = eng_begin(&eg); if (err) { g_moss_w4a8 = 0; return err; }')
klin = replace_once(
    klin,
    '    uint64_t th = 0;',
    '    uint64_t th = 0;\n    const int moss_lin_crew = moss_tuned == 6 && !(g_opt & OPT_PREFILL);\n    if (moss_lin_crew) moss_dispatch_begin(1);'
)
klin = replace_once(
    klin,
    '    eng_end(&eg); return 0;',
    '    if (moss_lin_crew) moss_dispatch_end();\n    g_moss_w4a8 = 0;\n    eng_end(&eg); return 0;'
)
text = text[:lstart] + klin + text[lend:]

# Stage kvae.inc privately with persistent 7+1 crew around kblock_vdec + batched HVX GroupNorm stats.
vae_staged = replace_once(
    vae_src,
    '''static void vgn_stats(void *a_, uint32_t t0, uint32_t t1)
{
    vgn_t *a = (vgn_t *)a_; const uint32_t cb = a->c / 32; double s[32] = { 0 }, q[32] = { 0 }; const HVX_Vector one = splat_hf(1.f);
    for (uint32_t t = t0; t < t1; t++) for (uint32_t b = 0; b < cb; b++)
    {
        const HVX_Vector *v = (const HVX_Vector *)blk((uint16_t *)a->x, a->c, t, b); HVX_Vector e = Q6_V_vzero(), f = Q6_V_vzero();
        if (!(b & 3) && (t + 1 < t1 || b + 4 < cb)) vk_pf(blk((uint16_t *)a->x, a->c, t, b + 4), t + 1 < t1 || b + 8 <= cb ? 8192 : (size_t)(cb - b - 4) * BLK);
        for (int k = 0; k < 16; k++)
        {
            HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(v[k], one); HVX_Vector lo = sfv(Q6_V_lo_W(p)), hi = sfv(Q6_V_hi_W(p));
            e = sfv(Q6_Vqf32_vadd_VsfVsf(e, lo)); e = sfv(Q6_Vqf32_vadd_VsfVsf(e, hi));
            f = sfv(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(lo, lo), f)); f = sfv(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(hi, hi), f));
        }
        float fe[32] __attribute__((aligned(128))), ff[32] __attribute__((aligned(128))); *(HVX_Vector *)fe = e; *(HVX_Vector *)ff = f;
        for (uint32_t j = 0; j < 32; j++) { const uint32_t g = (b * 32 + j) / a->gs; s[g] += fe[j]; q[g] += ff[j]; }
    }
    qurt_mutex_lock(&a->mu); for (int g = 0; g < 32; g++) { a->sum[g] += s[g]; a->sq[g] += q[g]; } qurt_mutex_unlock(&a->mu);   /* no spin lock: QuRT doesn't time-slice, spinners could keep a preempted holder off every thread */
}''',
    '''static void vgn_stats(void *a_, uint32_t t0, uint32_t t1)
{
    vgn_t *a = (vgn_t *)a_; const uint32_t cb = a->c / 32; double s[32] = { 0 }, q[32] = { 0 }; const HVX_Vector one = splat_hf(1.f);
    HVX_Vector ae[32], af[32];
    const int can_batch = cb <= 32;
    for (uint32_t tb = t0; tb < t1; )
    {
        const uint32_t te = can_batch && (t1 - tb) > 16 ? tb + 16 : (can_batch ? t1 : tb + 1);
        if (can_batch) { for (uint32_t b = 0; b < cb; b++) { ae[b] = Q6_V_vzero(); af[b] = Q6_V_vzero(); } }
        for (uint32_t t = tb; t < te; t++) for (uint32_t b = 0; b < cb; b++)
        {
            const HVX_Vector *v = (const HVX_Vector *)blk((uint16_t *)a->x, a->c, t, b);
            HVX_Vector e = can_batch ? ae[b] : Q6_V_vzero(), f = can_batch ? af[b] : Q6_V_vzero();
            if (!(b & 3) && (t + 1 < te || b + 4 < cb)) vk_pf(blk((uint16_t *)a->x, a->c, t, b + 4), t + 1 < te || b + 8 <= cb ? 8192 : (size_t)(cb - b - 4) * BLK);
            for (int k = 0; k < 16; k++)
            {
                HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(v[k], one); HVX_Vector lo = sfv(Q6_V_lo_W(p)), hi = sfv(Q6_V_hi_W(p));
                e = sfv(Q6_Vqf32_vadd_VsfVsf(e, lo)); e = sfv(Q6_Vqf32_vadd_VsfVsf(e, hi));
                f = sfv(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(lo, lo), f)); f = sfv(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(hi, hi), f));
            }
            if (can_batch) { ae[b] = e; af[b] = f; }
            else {
                float fe[32] __attribute__((aligned(128))), ff[32] __attribute__((aligned(128))); *(HVX_Vector *)fe = e; *(HVX_Vector *)ff = f;
                for (uint32_t j = 0; j < 32; j++) { const uint32_t g = (b * 32 + j) / a->gs; s[g] += fe[j]; q[g] += ff[j]; }
            }
        }
        if (can_batch) {
            for (uint32_t b = 0; b < cb; b++) {
                float fe[32] __attribute__((aligned(128))), ff[32] __attribute__((aligned(128))); *(HVX_Vector *)fe = ae[b]; *(HVX_Vector *)ff = af[b];
                for (uint32_t j = 0; j < 32; j++) { const uint32_t g = (b * 32 + j) / a->gs; s[g] += fe[j]; q[g] += ff[j]; }
            }
        }
        tb = te;
    }
    qurt_mutex_lock(&a->mu); for (int g = 0; g < 32; g++) { a->sum[g] += s[g]; a->sq[g] += q[g]; } qurt_mutex_unlock(&a->mu);
}'''
)
vae_staged = replace_once(
    vae_staged,
    '''        for (int k = 0; k < 16; k++)
        {
            HVX_Vector n = hf(Q6_Vqf16_vmpy_VhfVhf(hf(Q6_Vqf16_vsub_VhfVhf(xi[k], a->mean[b])), a->rstd[b]));
            n = hf(Q6_Vqf16_vadd_VhfVhf(hf(Q6_Vqf16_vmpy_VhfVhf(n, a->gv[b])), a->bv[b]));
            yo[k] = a->silu ? hf(Q6_Vqf16_vmpy_VhfVhf(n, sigmoid_hf(n))) : n;
        }''',
    '''        const HVX_Vector mb = a->mean[b], rb = a->rstd[b], gb = a->gv[b], bb = a->bv[b];
        for (int k = 0; k < 16; k += 2)
        {
            HVX_Vector n0 = hf(Q6_Vqf16_vmpy_VhfVhf(hf(Q6_Vqf16_vsub_VhfVhf(xi[k], mb)), rb));
            HVX_Vector n1 = hf(Q6_Vqf16_vmpy_VhfVhf(hf(Q6_Vqf16_vsub_VhfVhf(xi[k + 1], mb)), rb));
            n0 = hf(Q6_Vqf16_vadd_VhfVhf(hf(Q6_Vqf16_vmpy_VhfVhf(n0, gb)), bb));
            n1 = hf(Q6_Vqf16_vadd_VhfVhf(hf(Q6_Vqf16_vmpy_VhfVhf(n1, gb)), bb));
            yo[k] = a->silu ? hf(Q6_Vqf16_vmpy_VhfVhf(n0, sigmoid_hf(n0))) : n0;
            yo[k + 1] = a->silu ? hf(Q6_Vqf16_vmpy_VhfVhf(n1, sigmoid_hf(n1))) : n1;
        }'''
)
vae_staged = replace_once(
    vae_staged,
    '    eng_t eg; int err = eng_begin(&eg); if (err) return err;\n    g_wfmt = 0; g_tqk = g_tpost = 0;',
    '    eng_t eg; int err = eng_begin(&eg); if (err) return err;\n    const int moss_vdec_crew = moss_tuned == 6 && !(g_opt & OPT_PREFILL);\n    if (moss_vdec_crew) moss_dispatch_begin(1);\n    g_wfmt = 0; g_tqk = g_tpost = 0;'
)
vae_staged = replace_once(
    vae_staged,
    '    times[22] = (uint32_t)d.th; times[23] = M; times[24] = (uint32_t)d.tp; times[25] = 0;   /* (unused slot: stays 0) */ times[26] = (uint32_t)d.tb; times[27] = (uint32_t)d.tg; times[28] = (uint32_t)d.ta; times[29] = (uint32_t)g_tqk; times[30] = (uint32_t)g_tpost;\n    eng_end(&eg); return 0;',
    '    times[22] = (uint32_t)d.th; times[23] = M; times[24] = (uint32_t)d.tp; times[25] = 0;   /* (unused slot: stays 0) */ times[26] = (uint32_t)d.tb; times[27] = (uint32_t)d.tg; times[28] = (uint32_t)d.ta; times[29] = (uint32_t)g_tqk; times[30] = (uint32_t)g_tpost;\n    if (moss_vdec_crew) moss_dispatch_end();\n    eng_end(&eg); return 0;'
)
text = replace_once(text, '#include "kvae.inc"', '#include "moss_kvae.inc"')

out.parent.mkdir(parents=True, exist_ok=True)
(out.parent / 'moss_kvae.inc').write_text(vae_staged, encoding='utf-8', newline='\n')
out.write_text(text, encoding='utf-8', newline='\n')
