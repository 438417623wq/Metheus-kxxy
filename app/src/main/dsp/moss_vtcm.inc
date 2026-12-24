// Called only by this skeleton's private K2 path. A lock never crosses RPCs.
// Keep the bias tables, worker crew and VTCM lease until the last tuned block.
static eng_t moss_lease;
static int moss_locked;
static int moss_begin(eng_t *e) {
    if (!moss_tuned) return eng_begin(e);
    if (!moss_locked) {
        int err = eng_begin(&moss_lease);
        if (err) return err;
        moss_locked = 1;
    } else {
        // Same reset as eng_begin. K2 restores the attention bias at stage 3.
        g_splitn = 4; g_hM = g_ht0 = 0; g_lhdr = 0; g_hmxsum = 1;
        g_resb = NULL; g_resg = NULL; g_dtail = NULL;
    }
    *e = moss_lease;
    return 0;
}
static void moss_end(eng_t *e) { if (!moss_locked) eng_end(e); }
static void moss_unlock_batch(void) {
    if (moss_locked) { eng_end(&moss_lease); moss_locked = 0; }
}
