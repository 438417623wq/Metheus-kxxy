// One producer (the HMX thread), one consumer per lane. The same seven
// workers stay on a product instead of re-entering the QuRT queue for every
// 16-64 KiB job. All callbacks are leaf jobs. A null callback ends the lane.
// Producer and consumer own different counters. A job and its arguments are
// published before tail. Its slot cannot be reused until head advances.
enum { MOSS_LANES = 7, MOSS_RING = 8 };
_Static_assert(!(MOSS_RING & (MOSS_RING - 1)), "ring must be power of two");
typedef struct {
    _Alignas(128) unsigned head;
    _Alignas(128) unsigned tail;
    _Alignas(128) worker_pool_job_t jobs[MOSS_RING];
} moss_lane;

static moss_lane moss_lanes[MOSS_LANES];
static spintok_t moss_join;
static int moss_active, moss_depth, moss_next;

static void moss_worker(void *data) {
    moss_lane *lane = (moss_lane *)data;
    unsigned head = __atomic_load_n(&lane->head, __ATOMIC_RELAXED);
    for (;;) {
        uint32_t idle_polls = 0;
        while (__atomic_load_n(&lane->tail, __ATOMIC_ACQUIRE) == head) {
            kpause();
            if (idle_polls < 64) ++idle_polls;
            else { kpause(); kpause(); kpause(); }
        }
        worker_pool_job_t job = lane->jobs[head & (MOSS_RING - 1)];
        __atomic_store_n(&lane->head, ++head, __ATOMIC_RELEASE);
        if (!job.fptr) break;
        job.fptr(job.dptr);
    }
    st_done(&moss_join);
}

static inline void moss_send(moss_lane *lane, worker_pool_job_t job) {
    unsigned tail = __atomic_load_n(&lane->tail, __ATOMIC_RELAXED);
    while (tail - __atomic_load_n(&lane->head, __ATOMIC_ACQUIRE) >= MOSS_RING) kpause();
    lane->jobs[tail & (MOSS_RING - 1)] = job;
    __atomic_store_n(&lane->tail, tail + 1, __ATOMIC_RELEASE);
}

static inline void moss_submit(worker_pool_context_t pool, worker_pool_job_t job) {
    if (!moss_active) { worker_pool_submit(pool, job); return; }
    moss_send(&moss_lanes[moss_next], job);
    if (++moss_next == MOSS_LANES) moss_next = 0;
}

static void moss_dispatch_begin(int eligible) {
    if (moss_active) {
        ++moss_depth;
        return;
    }
    // Never occupy the full pool. The caller also needs an HVX context.
    if (!eligible || num_workers <= MOSS_LANES || num_hvx128_contexts <= MOSS_LANES ||
        g_nw != MOSS_LANES || !g_pool) return;
    st_init(&moss_join, MOSS_LANES);
    moss_next = 0;
    for (int i = 0; i < MOSS_LANES; ++i) {
        worker_pool_job_t job = { moss_worker, &moss_lanes[i] };
        worker_pool_submit(g_pool, job);
    }
    moss_active = 1;
    moss_depth = 1;
}

static void moss_dispatch_end(void) {
    if (!moss_active) return;
    if (--moss_depth > 0) return;
    for (int i = 0; i < MOSS_LANES; ++i) moss_send(&moss_lanes[i], (worker_pool_job_t){0});
    st_wait(&moss_join);
    moss_active = 0;
}
