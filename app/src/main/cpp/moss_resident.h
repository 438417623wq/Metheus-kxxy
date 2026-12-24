// Only for MOSS Q4. K2 always allocates two full-size streaming slots. If
// those cover every remaining block, transfer ownership, never alias them.
#pragma once
// Host residency and static DSP mappings are separate. With seven rank-128
// adapters, each 16 KiB-aligned block is 75 MiB + 16 KiB, so only 39 fit.
enum { MAP_LIMIT = 42, MAP_BUDGET = 3000U * 1024U * 1024U };
static int moss_map_count(unsigned long bytes) {
    if (!bytes) return 0;
    unsigned long fit = MAP_BUDGET / bytes;
    return fit < MAP_LIMIT ? (int)fit : MAP_LIMIT;
}

static int moss_promote(k2_t *e) {
    if (!e || e->nb != 42 || e->nres < 40 || e->nres > 42 || !e->moss || e->nd || e->fmt != 2 ||
        !e->wb[0] || !e->wb[1] || e->wb[0] == e->wb[1]) return 0;
    for (int i = 0; i < e->nres; ++i) if (!e->res[i]) return 0;
    for (int i = e->nres; i < e->nb; ++i) if (e->res[i]) return 0;
    for (int i = 0; e->nres < e->nb; ++i) {
        e->res[e->nres++] = e->wb[i];
        e->wb[i] = 0;
    }
    return 1;
}
