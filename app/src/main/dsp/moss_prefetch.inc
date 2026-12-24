// The next two Q4 halves occupy consecutive groups of 32x32 blocks.
// Request the following group's packed bytes while the HVX jobs expand this
// one. Stay strictly within a single matrix, including at the FFN boundaries.
static inline void moss_prefetch_next(const uint8_t *q, const uint8_t *sc,
                                      uint32_t g, uint32_t nbs, uint32_t groups) {
    if (g + 1 >= groups) return;
    const uint32_t next = (g + 1) * 2 * nbs;
    const uint32_t bytes = nbs * 2 * 64;
    Q6_l2fetch_AP((void *)(sc + next * 64), ((uint64_t)bytes << 32) | ((uint64_t)bytes << 16) | 1);
    prefetch(q + next * 512, nbs * 2 * 512);
}
