// Included in product_multi's per-tile loop. All participating projections
// have two full 64-column LoRA A groups. The next copy and the current HMX
// product use opposite halves of the existing weight buffers. Arithmetic and
// accumulation order match the original loop. Each job is joined before reuse.
for (int a = 0; a < moss_pairs; ++a) {
    const int slot = a & 1;
    st_wait(&moss_a[slot].tok);
    if (a + 1 < moss_pairs) {
        const int next = a + 1;
        const uint8_t *src = (const uint8_t *)ws[next / 2].la + (next & 1) * wt_bytes;
        copy_start(&moss_a[slot ^ 1], v_w[slot ^ 1], src, wt_bytes);
    } else {
        // The final A group is always in slot 1. Start the main Q4 matrix
        // and the matching B group in slot 0 while computing that last A.
        wcopy_group(&cj, v_w[0], &ws[0], 0, K);
        LB_START(0, 0, 0);
    }
    uint8_t *lt = v_lt + (size_t)(a / 2) * mt * lt_bytes + slot * 2 * BLK;
    for (uint32_t j = 0; j < tiles; ++j) {
        uint8_t *ap = v_act + j * tile_bytes;
        uint8_t *o = lt + j * lt_bytes;
        hmx_mpy_chunks(ap, act_ctrl, v_w[slot], wgt_ctrl, o, 0, g_bias, chunk, nchunks);
        hmx_mpy_chunks(ap, act_ctrl, v_w[slot] + half, wgt_ctrl, o + BLK, 0, g_bias, chunk, nchunks);
    }
}
