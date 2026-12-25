// Multithreaded BF16 + FP32 LoRA merger & Q4 / W5A8 quantizer for MOSS-Image.
// Matches engine/src/kengine.c (quant_mat) and MossGen.kt (moss_aux.f16 / params_b*.f32) bit-for-bit.
// Built with Zig 0.17.0 (-O3) on Windows x86_64.
#define _CRT_SECURE_NO_WARNINGS
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>
#include "../app/src/main/cpp/moss_w5a8.h"

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/* Exact IEEE-754 float32 -> float16 (round-to-nearest-even, finite clamped to +-65504). */
static inline uint16_t f32_to_fp16(float f) {
    if (f > 65504.f) f = 65504.f;
    else if (f < -65504.f) f = -65504.f;
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = u & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        int shift = 14 - exp;
        uint32_t half = 1u << (shift - 1);
        uint32_t round_bit = (mant >> shift) & 1u;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t res = mant >> shift;
        if (rem > half || (rem == half && round_bit)) res++;
        return (uint16_t)(sign | res);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7bffu);
    uint32_t res = mant >> 13;
    uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) {
        res++;
        if (res == 0x400u) { res = 0; exp++; if (exp >= 31) return (uint16_t)(sign | 0x7bffu); }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | res);
}

static inline float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x3ffu;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            uint32_t mm = m, ee = 127 - 14;
            while (!(mm & 0x400u)) { mm <<= 1; ee--; }
            u = s | (ee << 23) | ((mm & 0x3ffu) << 13);
        }
    } else if (e == 31) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static int pread_exact(HANDLE h, uint64_t off, void *buf, size_t bytes) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < bytes) {
        DWORD chunk = (bytes - done) > (1u << 28) ? (1u << 28) : (DWORD)(bytes - done);
        OVERLAPPED ov;
        memset(&ov, 0, sizeof(ov));
        uint64_t cur = off + done;
        ov.Offset = (DWORD)(cur & 0xffffffffu);
        ov.OffsetHigh = (DWORD)(cur >> 32);
        DWORD got = 0;
        if (!ReadFile(h, p + done, chunk, &got, &ov) || got == 0) return -1;
        done += got;
    }
    return 0;
}

static int write_exact(const wchar_t *path, const void *buf, size_t bytes) {
    HANDLE h = CreateFileW(path, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE) return -1;
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < bytes) {
        DWORD chunk = (bytes - done) > (1u << 28) ? (1u << 28) : (DWORD)(bytes - done);
        DWORD put = 0;
        if (!WriteFile(h, p + done, chunk, &put, NULL) || put == 0) { CloseHandle(h); return -1; }
        done += put;
    }
    CloseHandle(h);
    return 0;
}

static wchar_t *utf8_to_wide(const char *s) {
    int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, NULL, 0);
    wchar_t *w = (wchar_t *)malloc((size_t)n * sizeof(wchar_t));
    if (w) MultiByteToWideChar(CP_UTF8, 0, s, -1, w, n);
    return w;
}

/* Quantize one matrix W_base[N x K] (bf16) + scale * B[N x R] @ A[R x K] (fp32).
 * Base row stride is base_K; we take columns [k_off .. k_off + K - 1].
 * Parallelized over 32-row output strips. */
typedef struct {
    const uint16_t *w_bf16;
    const float *lora_a; /* [R x lora_a_K] */
    const float *lora_b; /* [N x R] */
    int N, K, R, base_K, k_off, lora_a_K;
    float scale;
    uint8_t *dst_packed; /* [N*K/2] */
    uint16_t *dst_scales; /* [N*K/32] */
    int s0, s1; /* strip range in [0 .. N/32) */
    float max_abs;
    int nonfinite;
    __fp16 *w5_input;
} merge_job_t;

static DWORD WINAPI merge_worker(LPVOID arg) {
    merge_job_t *j = (merge_job_t *)arg;
    const int K = j->K, R = j->R, nb_k = K / 32;
    const float sc = j->scale;
    float *rows = (float *)malloc((size_t)32 * K * sizeof(float));
    if (!rows) { j->nonfinite = 1; return 1; }
    uint8_t u_blk[1024];
    float local_max = 0.f;
    int bad = 0;

    for (int strip = j->s0; strip < j->s1; strip++) {
        const int n0 = strip * 32;
        for (int c = 0; c < 32; c++) {
            const uint16_t *wb = j->w_bf16 + (size_t)(n0 + c) * j->base_K + j->k_off;
            float *dst = rows + (size_t)c * K;
            for (int k = 0; k < K; k++) dst[k] = bf16_to_f32(wb[k]);
            if (R > 0 && j->lora_a && j->lora_b) {
                const float *br = j->lora_b + (size_t)(n0 + c) * R;
                for (int r = 0; r < R; r++) {
                    const float bv = br[r] * sc;
                    if (bv == 0.f) continue;
                    const float *ar = j->lora_a + (size_t)r * j->lora_a_K + j->k_off;
                    for (int k = 0; k < K; k++) dst[k] += bv * ar[k];
                }
            }
        }
        for (int kb = 0; kb < nb_k; kb++) {
            const size_t blk_idx = (size_t)strip * nb_k + kb;
            if (j->w5_input) {
                // The phone's quantizer takes 32x32 HMX tiles, adjacent K pairs interleaved by channel.
                __fp16 *tile = j->w5_input + blk_idx * 1024;
                for (int c = 0; c < 32; ++c) {
                    const float *src = rows + (size_t)c * K + kb * 32;
                    for (int k = 0; k < 32; ++k) {
                        const float v = src[k];
                        if (!isfinite(v) || fabsf(v) > 65504.f) bad = 1;
                        if (fabsf(v) > local_max) local_max = fabsf(v);
                        tile[32 * (k & ~1) + 2 * c + (k & 1)] = (__fp16)v;
                    }
                }
                continue;
            }
            uint16_t *sc_out = j->dst_scales + blk_idx * 32;
            uint8_t *pk_out = j->dst_packed + blk_idx * 512;
            const int k0 = kb * 32;
            for (int c = 0; c < 32; c++) {
                const float *src = rows + (size_t)c * K + k0;
                float amax = 0.f, mx = 0.f;
                for (int r = 0; r < 32; r++) {
                    float v = src[r];
                    if (!isfinite(v)) { bad = 1; v = 0.f; }
                    float av = fabsf(v);
                    if (av > amax) { amax = av; mx = v; }
                }
                if (amax > local_max) local_max = amax;
                uint16_t dh_u16 = f32_to_fp16(mx / -8.f);
                sc_out[c] = dh_u16;
                float dh = fp16_to_f32(dh_u16);
                float id = (dh != 0.f) ? (1.f / dh) : 0.f;
                for (int r = 0; r < 32; r++) {
                    const int e = 32 * (r & ~1) + 2 * c + (r & 1);
                    float v = src[r] * id;
                    int u = (int)(v + 8.5f);
                    if (u > 15) u = 15;
                    else if (u < 0) u = 0;
                    u_blk[e] = (uint8_t)u;
                }
            }
            for (int k4 = 0; k4 < 4; k4++) {
                for (int i = 0; i < 128; i++) {
                    pk_out[k4 * 128 + i] = (uint8_t)(u_blk[k4 * 256 + i] | (u_blk[k4 * 256 + 128 + i] << 4));
                }
            }
        }
    }
    free(rows);
    if (j->w5_input && !bad) {
        bad = moss_w5_quant_range(j->w5_input, j->dst_packed, (size_t)j->N * K, K, j->s0 / 2, j->s1 / 2, NULL);
    }
    j->max_abs = local_max;
    j->nonfinite = bad;
    return 0;
}

static int use_w5a8;

static int merge_matrix(
    const uint16_t *w_bf16, int base_K, int k_off,
    const float *lora_a, int lora_a_K, const float *lora_b, int R, float scale,
    int N, int K, uint8_t *out_buf, int nthreads, float *max_abs_out) {
    const size_t n_elems = (size_t)N * K;
    uint8_t *dst_packed = out_buf;
    uint16_t *dst_scales = (uint16_t *)(out_buf + n_elems / 2);
    // Whole pairs of strips belong to one worker, including the final W5 packing.
    if (N % 64) return -1;
    const int groups = N / 64;
    __fp16 *w5_input = use_w5a8 ? malloc(n_elems * sizeof(__fp16)) : NULL;
    if (use_w5a8 && !w5_input) return -1;
    if (nthreads > 32) nthreads = 32;
    if (nthreads < 1) nthreads = 1;
    if (nthreads > groups) nthreads = groups;

    merge_job_t jobs[32];
    HANDLE th[32];
    for (int t = 0; t < nthreads; t++) {
        jobs[t] = (merge_job_t){
            w_bf16, lora_a, lora_b, N, K, R, base_K, k_off, lora_a_K, scale,
            dst_packed, dst_scales, 2 * (groups * t / nthreads), 2 * (groups * (t + 1) / nthreads), 0.f, 0, w5_input
        };
        if (t > 0) {
            th[t] = CreateThread(NULL, 0, merge_worker, &jobs[t], 0, NULL);
            if (!th[t]) merge_worker(&jobs[t]);
        }
    }
    merge_worker(&jobs[0]);
    for (int t = 1; t < nthreads; t++) {
        if (!th[t]) continue;
        WaitForSingleObject(th[t], INFINITE);
        CloseHandle(th[t]);
    }
    free(w5_input);
    int bad = 0;
    float mx = *max_abs_out;
    for (int t = 0; t < nthreads; t++) {
        if (jobs[t].max_abs > mx) mx = jobs[t].max_abs;
        bad |= jobs[t].nonfinite;
    }
    *max_abs_out = mx;
    return bad ? -1 : 0;
}

static size_t matrix_bytes(size_t n) { return use_w5a8 ? moss_w5_bytes(n) : n / 2 + n / 16; }

int main(int argc, char **argv) {
    if (argc < 2 || argc > 3 || (argc == 3 && strcmp(argv[2], "w5a8") != 0)) {
        fprintf(stderr, "Usage: %s <manifest.txt> [w5a8]\n", argv[0]);
        return 1;
    }
    use_w5a8 = argc == 3;
    wchar_t *mpath = utf8_to_wide(argv[1]);
    FILE *mf = _wfopen(mpath, L"rb");
    free(mpath);
    if (!mf) { fprintf(stderr, "Cannot open manifest\n"); return 2; }

    char line[2048];
    char base_path[1024] = "", lora_path[1024] = "", out_dir[1024] = "";
    float strength = 1.f;
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    int nthreads = (int)si.dwNumberOfProcessors;
    if (nthreads < 1) nthreads = 4;
    if (nthreads > 16) nthreads = 16;

    HANDLE h_base = INVALID_HANDLE_VALUE, h_lora = INVALID_HANDLE_VALUE;
    HANDLE h_aux = INVALID_HANDLE_VALUE;

    /* Reusable scratch buffers for one MOSS block. */
    const size_t block_bytes = use_w5a8 ? MOSS_W5A8_BYTES : 63700992u;
    uint8_t *blk_out = (uint8_t *)malloc(block_bytes);
    uint16_t *w_qkv = (uint16_t *)malloc((size_t)9216 * 3072 * 2);
    uint16_t *w_o = (uint16_t *)malloc((size_t)3072 * 3072 * 2);
    uint16_t *w_ug = (uint16_t *)malloc((size_t)16384 * 3072 * 2);
    uint16_t *w_dn = (uint16_t *)malloc((size_t)3072 * 8192 * 2);
    float *la = (float *)malloc((size_t)128 * 8192 * 4);
    float *lb = (float *)malloc((size_t)16384 * 128 * 4);
    if (!blk_out || !w_qkv || !w_o || !w_ug || !w_dn || !la || !lb) {
        fprintf(stderr, "OOM allocating scratch buffers\n");
        return 3;
    }

    int err = 0;
    while (!err && fgets(line, sizeof(line), mf)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        if (len == 0 || line[0] == '#') continue;

        if (strncmp(line, "BASE ", 5) == 0) {
            snprintf(base_path, sizeof(base_path), "%s", line + 5);
            wchar_t *wp = utf8_to_wide(base_path);
            h_base = CreateFileW(wp, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, NULL);
            free(wp);
            if (h_base == INVALID_HANDLE_VALUE) { fprintf(stderr, "Failed to open BASE\n"); err = 4; }
        } else if (strncmp(line, "LORA ", 5) == 0) {
            snprintf(lora_path, sizeof(lora_path), "%s", line + 5);
            wchar_t *wp = utf8_to_wide(lora_path);
            h_lora = CreateFileW(wp, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, NULL);
            free(wp);
            if (h_lora == INVALID_HANDLE_VALUE) { fprintf(stderr, "Failed to open LORA\n"); err = 5; }
        } else if (strncmp(line, "OUTDIR ", 7) == 0) {
            snprintf(out_dir, sizeof(out_dir), "%s", line + 7);
            char aux_p[1200];
            snprintf(aux_p, sizeof(aux_p), "%s/moss_aux.f16", out_dir);
            wchar_t *wp = utf8_to_wide(aux_p);
            h_aux = CreateFileW(wp, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
            free(wp);
            if (h_aux == INVALID_HANDLE_VALUE) { fprintf(stderr, "Failed to create moss_aux.f16\n"); err = 6; }
        } else if (strncmp(line, "STRENGTH ", 9) == 0) {
            strength = (float)atof(line + 9);
        } else if (strncmp(line, "AUX ", 4) == 0) {
            unsigned long long off = 0, elems = 0;
            if (sscanf(line + 4, "%llu %llu", &off, &elems) != 2) { err = 7; break; }
            uint16_t *src = (uint16_t *)malloc((size_t)elems * 2);
            uint16_t *dst = (uint16_t *)malloc((size_t)elems * 2);
            if (!src || !dst || pread_exact(h_base, (uint64_t)off, src, (size_t)elems * 2) != 0) {
                free(src); free(dst); err = 8; break;
            }
            for (size_t i = 0; i < (size_t)elems; i++) dst[i] = f32_to_fp16(bf16_to_f32(src[i]));
            DWORD put = 0;
            if (!WriteFile(h_aux, dst, (DWORD)(elems * 2), &put, NULL) || put != (DWORD)(elems * 2)) err = 9;
            free(src); free(dst);
        } else if (strncmp(line, "PARAMS ", 7) == 0) {
            int b = 0;
            unsigned long long o_n1, o_n2, o_qn, o_kn;
            if (sscanf(line + 7, "%d %llu %llu %llu %llu", &b, &o_n1, &o_n2, &o_qn, &o_kn) != 5) { err = 10; break; }
            float prm[8 * 3072 + 256];
            memset(prm, 0, sizeof(prm));
            uint16_t tmp3072[3072], tmp128[128];
            if (pread_exact(h_base, o_n1, tmp3072, sizeof(tmp3072)) != 0) { err = 11; break; }
            for (int i = 0; i < 3072; i++) prm[6 * 3072 + i] = bf16_to_f32(tmp3072[i]);
            if (pread_exact(h_base, o_n2, tmp3072, sizeof(tmp3072)) != 0) { err = 11; break; }
            for (int i = 0; i < 3072; i++) prm[7 * 3072 + i] = bf16_to_f32(tmp3072[i]);
            if (pread_exact(h_base, o_qn, tmp128, sizeof(tmp128)) != 0) { err = 11; break; }
            for (int i = 0; i < 128; i++) prm[8 * 3072 + i] = bf16_to_f32(tmp128[i]);
            if (pread_exact(h_base, o_kn, tmp128, sizeof(tmp128)) != 0) { err = 11; break; }
            for (int i = 0; i < 128; i++) prm[8 * 3072 + 128 + i] = bf16_to_f32(tmp128[i]);
            char pp[1200];
            snprintf(pp, sizeof(pp), "%s/params_b%d.f32", out_dir, b);
            wchar_t *wp = utf8_to_wide(pp);
            if (write_exact(wp, prm, sizeof(prm)) != 0) err = 12;
            free(wp);
        } else if (strncmp(line, "BLOCK ", 6) == 0) {
            int b = 0, r_q, r_k, r_v, r_o, r_ug, r_dn;
            unsigned long long o_qkv, o_o, o_ug, o_dn;
            unsigned long long lqa, lqb, lka, lkb, lva, lvb, loa, lob, luga, lugb, ldna, ldnb;
            float sq, sk, sv, so, sug, sdn;
            int got = sscanf(line + 6,
                "%d %llu %llu %llu %llu "
                "%d %f %llu %llu %d %f %llu %llu %d %f %llu %llu "
                "%d %f %llu %llu %d %f %llu %llu %d %f %llu %llu",
                &b, &o_qkv, &o_o, &o_ug, &o_dn,
                &r_q, &sq, &lqa, &lqb, &r_k, &sk, &lka, &lkb, &r_v, &sv, &lva, &lvb,
                &r_o, &so, &loa, &lob, &r_ug, &sug, &luga, &lugb, &r_dn, &sdn, &ldna, &ldnb);
            if (got != 29) { fprintf(stderr, "Bad BLOCK line (got %d)\n", got); err = 13; break; }

            if (pread_exact(h_base, o_qkv, w_qkv, (size_t)9216 * 3072 * 2) != 0 ||
                pread_exact(h_base, o_o, w_o, (size_t)3072 * 3072 * 2) != 0 ||
                pread_exact(h_base, o_ug, w_ug, (size_t)16384 * 3072 * 2) != 0 ||
                pread_exact(h_base, o_dn, w_dn, (size_t)3072 * 8192 * 2) != 0) {
                fprintf(stderr, "Read base block %d failed\n", b); err = 14; break;
            }

            size_t off = 0;
            float mx = 0.f;
            /* 1. q */
            if (r_q > 0 && (pread_exact(h_lora, lqa, la, (size_t)r_q * 3072 * 4) != 0 ||
                            pread_exact(h_lora, lqb, lb, (size_t)3072 * r_q * 4) != 0)) { err = 15; break; }
            if (merge_matrix(w_qkv, 3072, 0, la, 3072, lb, r_q, sq * strength, 3072, 3072, blk_out + off, nthreads, &mx)) { err = 16; break; }
            off += matrix_bytes((size_t)3072 * 3072);

            /* 2. k */
            if (r_k > 0 && (pread_exact(h_lora, lka, la, (size_t)r_k * 3072 * 4) != 0 ||
                            pread_exact(h_lora, lkb, lb, (size_t)3072 * r_k * 4) != 0)) { err = 15; break; }
            if (merge_matrix(w_qkv + (size_t)3072 * 3072, 3072, 0, la, 3072, lb, r_k, sk * strength, 3072, 3072, blk_out + off, nthreads, &mx)) { err = 16; break; }
            off += matrix_bytes((size_t)3072 * 3072);

            /* 3. v */
            if (r_v > 0 && (pread_exact(h_lora, lva, la, (size_t)r_v * 3072 * 4) != 0 ||
                            pread_exact(h_lora, lvb, lb, (size_t)3072 * r_v * 4) != 0)) { err = 15; break; }
            if (merge_matrix(w_qkv + (size_t)6144 * 3072, 3072, 0, la, 3072, lb, r_v, sv * strength, 3072, 3072, blk_out + off, nthreads, &mx)) { err = 16; break; }
            off += matrix_bytes((size_t)3072 * 3072);

            /* 4. o */
            if (r_o > 0 && (pread_exact(h_lora, loa, la, (size_t)r_o * 3072 * 4) != 0 ||
                            pread_exact(h_lora, lob, lb, (size_t)3072 * r_o * 4) != 0)) { err = 15; break; }
            if (merge_matrix(w_o, 3072, 0, la, 3072, lb, r_o, so * strength, 3072, 3072, blk_out + off, nthreads, &mx)) { err = 16; break; }
            off += matrix_bytes((size_t)3072 * 3072);

            /* 5 & 6. ffn_gate (rows 8192..16383 of ffn_up_gate) THEN ffn_up (rows 0..8191) */
            if (r_ug > 0 && (pread_exact(h_lora, luga, la, (size_t)r_ug * 3072 * 4) != 0 ||
                             pread_exact(h_lora, lugb, lb, (size_t)16384 * r_ug * 4) != 0)) { err = 15; break; }
            if (merge_matrix(w_ug + (size_t)8192 * 3072, 3072, 0, la, 3072, lb + (size_t)8192 * r_ug, r_ug, sug * strength, 8192, 3072, blk_out + off, nthreads, &mx)) { err = 16; break; }
            off += matrix_bytes((size_t)8192 * 3072);
            if (merge_matrix(w_ug, 3072, 0, la, 3072, lb, r_ug, sug * strength, 8192, 3072, blk_out + off, nthreads, &mx)) { err = 16; break; }
            off += matrix_bytes((size_t)8192 * 3072);

            /* 7. ffn_down in 4 quarters of K=2048 */
            if (r_dn > 0 && (pread_exact(h_lora, ldna, la, (size_t)r_dn * 8192 * 4) != 0 ||
                             pread_exact(h_lora, ldnb, lb, (size_t)3072 * r_dn * 4) != 0)) { err = 15; break; }
            for (int q = 0; q < 4; q++) {
                if (merge_matrix(w_dn, 8192, q * 2048, la, 8192, lb, r_dn, sdn * strength, 3072, 2048, blk_out + off, nthreads, &mx)) { err = 16; break; }
                off += matrix_bytes((size_t)3072 * 2048);
            }
            if (err) break;
            if (off != block_bytes) { fprintf(stderr, "Size mismatch %zu != %zu\n", off, block_bytes); err = 17; break; }

            char wp_utf8[1200];
            snprintf(wp_utf8, sizeof(wp_utf8), "%s/weights_b%d.f16", out_dir, b);
            wchar_t *wp = utf8_to_wide(wp_utf8);
            if (write_exact(wp, blk_out, block_bytes) != 0) { free(wp); err = 18; break; }
            free(wp);
            printf("block %2d/42 OK (%zu bytes, max|w|=%.4f)\n", b + 1, off, mx);
            fflush(stdout);
        }
    }

    if (h_aux != INVALID_HANDLE_VALUE) CloseHandle(h_aux);
    if (h_base != INVALID_HANDLE_VALUE) CloseHandle(h_base);
    if (h_lora != INVALID_HANDLE_VALUE) CloseHandle(h_lora);
    fclose(mf);
    free(blk_out); free(w_qkv); free(w_o); free(w_ug); free(w_dn); free(la); free(lb);
    return err;
}
