// Ownership test without DSP or large allocations. Every slot must be freed exactly once.
typedef struct { int nb, nres, moss, nd, fmt; int *res[64], *wb[2]; } k2_t;
#include "../../main/cpp/moss_resident.h"

int test(void) {
    if (moss_map_count(0) || moss_map_count(MAP_BUDGET + 1UL)) return 5;
    if (moss_map_count(63700992UL) != 42 || moss_map_count((74317824UL + 16383UL) & ~16383UL) != 42 || moss_map_count(76UL << 20) != 39) return 6;
    const unsigned long target = 63700992UL + 7 * 256 + (4 * 6144UL + 3 * 11264UL) * 128 * 2;
    if (target != 78644992UL || moss_map_count((target + 16383UL) & ~16383UL) != 39) return 8;
    for (unsigned long sz = 60UL << 20; sz <= (90UL << 20); sz += 16384) {
        int n = moss_map_count(sz);
        if (n > MAP_LIMIT || n * sz > MAP_BUDGET || (n < MAP_LIMIT && (n+1)*sz <= MAP_BUDGET)) return 7;
    }
    int slots[44];
    for (int keep = 0; keep <= 42; ++keep) {
        k2_t e = {.nb=42, .moss=1, .fmt=2, .nres=keep};
        for (int i = 0; i < keep; ++i) e.res[i] = &slots[i];
        e.wb[0] = &slots[keep]; e.wb[1] = &slots[keep+1];
        if (moss_promote(&e) != (keep >= 40)) return 1;
        if (e.nres != (keep < 40 ? keep : 42)) return 2;
        for (int i = 0; i < e.nres; ++i) if (e.res[i] != &slots[i]) return 3;
        for (int j = 0; j < 2; ++j) {
            if (keep+j < e.nres ? e.wb[j] != 0 : e.wb[j] != &slots[keep+j]) return 4;
        }
    }
    return 0;
}
#ifndef __wasm__
int main(void) { return test(); }
#endif
