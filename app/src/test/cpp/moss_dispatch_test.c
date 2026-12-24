// Exercise the DSP producer and consumers with real asynchronous threads.
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <limits.h>
#include <windows.h>
#ifdef NDEBUG
#error Assertions required
#endif
typedef struct { void (*fptr)(void *); void *dptr; } worker_pool_job_t;
typedef int worker_pool_context_t;
typedef struct { unsigned n, done; } spintok_t;
static int g_pool = 1, g_nw = 7;
static unsigned num_workers = 8, num_hvx128_contexts = 8;
static void kpause(void) { SwitchToThread(); }
static void st_init(spintok_t *t, unsigned n) { t->n = n; __atomic_store_n(&t->done,0,__ATOMIC_RELEASE); }
static void st_done(spintok_t *t) { __atomic_fetch_add(&t->done,1,__ATOMIC_RELEASE); }
static void st_wait(spintok_t *t) { while (__atomic_load_n(&t->done,__ATOMIC_ACQUIRE) < t->n) kpause(); }
static void worker_pool_submit(worker_pool_context_t pool, worker_pool_job_t job);
#include "../../main/dsp/moss_dispatch.inc"

static HANDLE threads[MOSS_LANES];
static int started, ordinary;
static DWORD WINAPI run_worker(LPVOID arg) { moss_worker(arg); return 0; }
static void worker_pool_submit(worker_pool_context_t pool, worker_pool_job_t job) {
    assert(pool == g_pool);
    if (job.fptr != moss_worker) { ++ordinary; job.fptr(job.dptr); return; }
    assert(started < MOSS_LANES);
    HANDLE h = CreateThread(NULL, 0, run_worker, job.dptr, 0, NULL);
    assert(h); threads[started++] = h;
}
enum { JOBS = 35003 };
static struct task { unsigned id, inverse, seen; } jobs[JOBS];
static unsigned count[MOSS_LANES];
static void consume(void *data) {
    struct task *t = data;
    assert(!t->seen && t->inverse == ~t->id);
    assert(count[t->id % MOSS_LANES]++ == t->id / MOSS_LANES);
    if (!(t->id % 79)) kpause();
    t->seen = 1;
}
static void normal(void *p) { ++*(int *)p; }
int main(void) {
    int done = 0;
    for (int i = 0; i < 5; ++i) {
        num_workers = i == 1 ? 7 : 8; num_hvx128_contexts = i == 2 ? 7 : 8;
        g_nw = i == 3 ? 6 : 7; g_pool = i != 4;
        moss_dispatch_begin(i != 0);
        assert(!moss_active && !started);
        if (g_pool) moss_submit(g_pool, (worker_pool_job_t){normal, &done});
        moss_dispatch_end();
    }
    assert(done == 4 && ordinary == 4);
    g_pool = 1;
    for (int i = 0; i < MOSS_LANES; ++i) moss_lanes[i].head = moss_lanes[i].tail = UINT_MAX - i;
    for (int run = 0; run < 12; ++run) {
        memset(count,0,sizeof(count)); started = 0;
        moss_dispatch_begin(1);
        assert(moss_active && started == MOSS_LANES);
        int n = run == 0 ? 0 : run == 1 ? 1 : JOBS - run;
        for (int i = 0; i < n; ++i) {
            jobs[i] = (struct task){(unsigned)i, ~(unsigned)i, 0};
            moss_submit(g_pool, (worker_pool_job_t){consume, &jobs[i]});
        }
        moss_dispatch_end();
        assert(!moss_active && ordinary == 4);
        assert(WaitForMultipleObjects(MOSS_LANES, threads, TRUE, 15000) == WAIT_OBJECT_0);
        for (int i = 0; i < MOSS_LANES; ++i) {
            CloseHandle(threads[i]);
            assert(moss_lanes[i].head == moss_lanes[i].tail);
        }
        for (int i = 0; i < n; ++i) assert(jobs[i].seen == 1);
    }
    // Nested begin/end scopes reuse the same 7 workers without extra pool submissions.
    started = 0;
    moss_dispatch_begin(1);
    assert(moss_active && moss_depth == 1 && started == MOSS_LANES);
    moss_dispatch_begin(1);
    moss_dispatch_begin(0);
    assert(moss_active && moss_depth == 3 && started == MOSS_LANES);
    moss_dispatch_end();
    assert(moss_active && moss_depth == 2);
    moss_dispatch_end();
    assert(moss_active && moss_depth == 1);
    moss_dispatch_end();
    assert(!moss_active && moss_depth == 0);
    assert(WaitForMultipleObjects(MOSS_LANES, threads, TRUE, 15000) == WAIT_OBJECT_0);
    for (int i = 0; i < MOSS_LANES; ++i) CloseHandle(threads[i]);
    puts("moss_dispatch_test OK");
    return 0;
}
