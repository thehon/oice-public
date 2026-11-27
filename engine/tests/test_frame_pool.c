/* 14P.2b. The pool, without CUDA. Home slice first, then the oldest steal.
 * One step per env per frame. A failed or cancelled horizon unblocks. */
#define _POSIX_C_SOURCE 200809L
#include "frame_pool.h"

#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static int failures = 0;

static void expect(int cond, const char* msg) {
    if (!cond) {
        fprintf(stderr, "fail: %s\n", msg);
        failures++;
    }
}

typedef struct Stub {
    int seat;
    unsigned rng;
    int terminal_at;
    int steps;
    unsigned trace[8];
} Stub;

static void stub_init(Stub* e, int env_id) {
    memset(e, 0, sizeof(*e));
    e->seat = env_id % 2;
    e->rng = 1000u + (unsigned)env_id;
    e->terminal_at = -1;
}

static void stub_step(Stub* e, int frame) {
    e->trace[e->steps++] = e->rng;
    e->rng = e->rng * 1664525u + 1013904223u + (unsigned)frame;
    if (frame == e->terminal_at) e->rng = 1u + (unsigned)e->seat;
}

static void stub_ref(Stub* dst, int n, int frames) {
    int env, frame;
    for (env = 0; env < n; env++) stub_init(&dst[env], env);
    for (frame = 0; frame < frames; frame++) {
        for (env = 0; env < n; env++) stub_step(&dst[env], frame);
    }
}

static int same_traces(const Stub* a, const Stub* b, int n) {
    int env, i;
    for (env = 0; env < n; env++) {
        if (a[env].seat != b[env].seat || a[env].steps != b[env].steps) return 0;
        if (a[env].rng != b[env].rng) return 0;
        for (i = 0; i < a[env].steps; i++) {
            if (a[env].trace[i] != b[env].trace[i]) return 0;
        }
    }
    return 1;
}

/* Integer-time schedule. At one instant every free worker claims once,
 * lowest id first, which is home-first then the oldest steal. */
static int simulate(FramePool* pool, Stub* stubs, const int* cost, int frames,
        int* ran_by, int* steals_out, int* makespan_out, int* peak_out) {
    enum { MAX_W = 64, MAX_JOBS = 4096 };
    typedef struct Job {
        int worker;
        int env;
        int frame;
        int end;
        int live;
    } Job;
    Job jobs[MAX_JOBS];
    int n_jobs = 0;
    int now = 0;
    int makespan = 0;
    int buf, guard, worker;
    int issued[64];
    int n_workers = pool->n_workers;
    int n_buffers = pool->n_buffers;
    if (n_workers > MAX_W) return -1;
    for (buf = 0; buf < n_buffers; buf++) {
        if (frame_pool_publish(pool, buf, 0) != 0) return -1;
        issued[buf] = 1;
    }
    for (guard = 0; guard < 1000000; guard++) {
        int j, claimed, live, next;
        for (j = 0; j < n_jobs; j++) {
            if (!jobs[j].live || jobs[j].end > now) continue;
            frame_pool_complete(pool, jobs[j].worker, jobs[j].env, cost[jobs[j].env]);
            if (stubs != NULL) stub_step(&stubs[jobs[j].env], jobs[j].frame);
            if (ran_by != NULL) {
                ran_by[jobs[j].env * frames + jobs[j].frame] = jobs[j].worker;
            }
            if (jobs[j].end > makespan) makespan = jobs[j].end;
            jobs[j].live = 0;
        }
        for (buf = 0; buf < n_buffers; buf++) {
            if (issued[buf] < frames && frame_pool_buffer_ready(pool, buf)) {
                frame_pool_buffer_reset(pool, buf);
                if (frame_pool_publish(pool, buf, issued[buf]) != 0) return -1;
                issued[buf]++;
            }
        }
        claimed = 0;
        for (worker = 0; worker < n_workers; worker++) {
            int busy = 0;
            FrameTask task;
            if (worker < n_buffers && issued[worker] >= frames
                    && frame_pool_buffer_ready(pool, worker)) {
                continue;
            }
            for (j = 0; j < n_jobs; j++) {
                if (jobs[j].live && jobs[j].worker == worker) busy = 1;
            }
            if (busy) continue;
            if (!frame_pool_try_claim(pool, worker, &task)) continue;
            if (n_jobs >= MAX_JOBS) return -1;
            jobs[n_jobs].worker = worker;
            jobs[n_jobs].env = task.env_id;
            jobs[n_jobs].frame = task.frame;
            jobs[n_jobs].end = now + cost[task.env_id];
            jobs[n_jobs].live = 1;
            n_jobs++;
            claimed = 1;
        }
        live = 0;
        next = 0;
        for (j = 0; j < n_jobs; j++) {
            if (!jobs[j].live) continue;
            live = 1;
            if (next == 0 || jobs[j].end < next) next = jobs[j].end;
        }
        if (!live && !claimed) break;
        if (!claimed) now = next;
    }
    if (guard >= 1000000) return -1;
    if (steals_out != NULL || makespan_out != NULL) {
        FramePoolDelta d;
        frame_pool_take_counts(pool, &d);
        if (steals_out != NULL) *steals_out = (int)d.steals;
        if (makespan_out != NULL) *makespan_out = makespan;
        if (peak_out != NULL) *peak_out = d.peak_queued;
    }
    return 0;
}

static int private_makespan(FramePool* pool, const int* cost, int frames) {
    int load[64] = {0};
    int env, worst = 0;
    for (env = 0; env < pool->n_envs; env++) {
        load[pool->home[env]] += cost[env];
    }
    for (env = 0; env < pool->n_workers; env++) {
        if (load[env] > worst) worst = load[env];
    }
    return worst * frames;
}

static void fill_range(int* starts, int* counts, int n_buffers, int per) {
    int buf;
    for (buf = 0; buf < n_buffers; buf++) {
        starts[buf] = buf * per;
        counts[buf] = per;
    }
}

static void test_flag(void) {
    expect(frame_pool_flag(0), "off is a legal flag");
    expect(frame_pool_flag(1), "on is a legal flag");
    expect(!frame_pool_flag(2), "any other flag is refused");
    expect(!frame_pool_flag(-1), "a negative flag is refused");
}

static void test_home_is_the_static_chunks(void) {
    int starts[4], counts[4], env;
    FramePool* pool = NULL;
    fill_range(starts, counts, 4, 4);
    expect(frame_pool_create(&pool, 16, 4, starts, counts, 2) == 0, "create");
    /* 4 envs, team 2: slot 0 gets the first 2, slot 1 the next 2. */
    for (env = 0; env < 16; env++) {
        int buf = env / 4;
        int local = env % 4;
        int slot = local < 2 ? 0 : 1;
        int want = frame_pool_worker(buf, slot, 4, 2);
        expect(frame_pool_home(pool, env) == want, "home matches the static chunk");
    }
    expect(frame_pool_worker(0, 0, 4, 2) == 0, "buffer thread is slot 0");
    frame_pool_destroy(pool);
}

static void test_balanced_has_no_steals(void) {
    int starts[4], counts[4], cost[16], ran[16], env, steals, span;
    FramePool* pool = NULL;
    Stub stubs[16], ref[16];
    fill_range(starts, counts, 4, 4);
    for (env = 0; env < 16; env++) cost[env] = 3;
    expect(frame_pool_create(&pool, 16, 4, starts, counts, 2) == 0, "create plain");
    for (env = 0; env < 16; env++) stub_init(&stubs[env], env);
    memset(ran, 0xff, sizeof(ran));
    expect(simulate(pool, stubs, cost, 1, ran, &steals, &span, NULL) == 0, "sim plain");
    expect(steals == 0, "all-plain steals nothing");
    for (env = 0; env < 16; env++) {
        expect(ran[env] == frame_pool_home(pool, env), "plain env stays on its home worker");
    }
    stub_ref(ref, 16, 1);
    expect(same_traces(stubs, ref, 16), "plain traces match the sequential run");
    frame_pool_destroy(pool);

    expect(frame_pool_create(&pool, 16, 4, starts, counts, 2) == 0, "create search");
    for (env = 0; env < 16; env++) {
        cost[env] = 5;
        stub_init(&stubs[env], env);
    }
    expect(simulate(pool, stubs, cost, 1, ran, &steals, &span, NULL) == 0, "sim search");
    expect(steals == 0, "all-search steals nothing");
    frame_pool_destroy(pool);
}

static void test_half_search_beats_private_teams(void) {
    /* 8 envs per buffer, team 2: each home chunk is 4. The first two
     * buffers are the slow ones. Plain helpers keep pulling after their
     * buffer uploads, so the slow chunks shrink. */
    int starts[4], counts[4], cost[32], env, steals, span, priv, peak;
    FramePool* pool = NULL;
    fill_range(starts, counts, 4, 8);
    for (env = 0; env < 32; env++) cost[env] = env < 16 ? 8 : 1;
    expect(frame_pool_create(&pool, 32, 4, starts, counts, 2) == 0, "create mixed");
    expect(simulate(pool, NULL, cost, 1, NULL, &steals, &span, &peak) == 0, "sim mixed");
    priv = private_makespan(pool, cost, 1);
    expect(steals > 0, "half-search steals");
    expect(span < priv, "half-search finishes before four private teams");
    expect(peak <= 32, "queue stays within one task per env");
    frame_pool_destroy(pool);
}

static void test_tail_and_small(void) {
    int starts[4], counts[4], cost[13], env, steals, span;
    FramePool* pool = NULL;
    starts[0] = 0; counts[0] = 4;
    starts[1] = 4; counts[1] = 4;
    starts[2] = 8; counts[2] = 4;
    starts[3] = 12; counts[3] = 1;
    for (env = 0; env < 13; env++) cost[env] = 1;
    expect(frame_pool_create(&pool, 13, 4, starts, counts, 2) == 0, "create tail");
    expect(simulate(pool, NULL, cost, 2, NULL, &steals, &span, NULL) == 0, "sim tail");
    expect(span > 0, "tail ran");
    frame_pool_destroy(pool);

    starts[0] = 0; counts[0] = 1;
    starts[1] = 1; counts[1] = 1;
    cost[0] = cost[1] = 2;
    expect(frame_pool_create(&pool, 2, 2, starts, counts, 1) == 0, "create small");
    expect(simulate(pool, NULL, cost, 1, NULL, &steals, &span, NULL) == 0, "sim small");
    expect(steals == 0, "one worker per buffer has nothing to steal from itself");
    frame_pool_destroy(pool);
}

static void test_traces_survive_a_different_order(void) {
    int starts[2], counts[2], cost_a[8], cost_b[8], env;
    FramePool* pool = NULL;
    Stub balanced[8], skewed[8], ref[8];
    fill_range(starts, counts, 2, 4);
    for (env = 0; env < 8; env++) {
        cost_a[env] = 2;
        cost_b[env] = env < 4 ? 6 : 1;
        stub_init(&balanced[env], env);
        stub_init(&skewed[env], env);
        balanced[env].terminal_at = (env == 3) ? 0 : -1;
        skewed[env].terminal_at = (env == 3) ? 0 : -1;
    }
    ref[0] = balanced[0];
    for (env = 0; env < 8; env++) stub_init(&ref[env], env);
    ref[3].terminal_at = 0;
    {
        int frame, e;
        for (frame = 0; frame < 2; frame++) {
            for (e = 0; e < 8; e++) stub_step(&ref[e], frame);
        }
    }
    expect(frame_pool_create(&pool, 8, 2, starts, counts, 2) == 0, "create order a");
    expect(simulate(pool, balanced, cost_a, 2, NULL, NULL, NULL, NULL) == 0, "sim balanced order");
    frame_pool_destroy(pool);
    expect(frame_pool_create(&pool, 8, 2, starts, counts, 2) == 0, "create order b");
    expect(simulate(pool, skewed, cost_b, 2, NULL, NULL, NULL, NULL) == 0, "sim skewed order");
    frame_pool_destroy(pool);
    expect(same_traces(balanced, ref, 8), "balanced order matches the reference");
    expect(same_traces(skewed, ref, 8), "steal order matches the reference");
    expect(balanced[3].seat == 1 && skewed[3].seat == 1, "seats stay put");
    expect(balanced[2].trace[0] != balanced[3].trace[1], "a neighbor does not take the reset rng");
}

static void test_backpressure(void) {
    int starts[1] = {0}, counts[1] = {4};
    FrameTask task;
    FramePool* pool = NULL;
    expect(frame_pool_create(&pool, 4, 1, starts, counts, 1) == 0, "create pressure");
    expect(frame_pool_publish(pool, 0, 0) == 0, "first publish");
    expect(frame_pool_queued(pool) == 4, "four tasks queued");
    expect(frame_pool_try_claim(pool, 0, &task) == 1, "one claim");
    expect(frame_pool_publish(pool, 0, 1) != 0, "a second frame waits for the first");
    expect(frame_pool_queued(pool) == 3, "the refused publish added nothing");
    frame_pool_complete(pool, 0, task.env_id, 1);
    frame_pool_destroy(pool);
}

static void test_cancel_drops_the_rest(void) {
    int starts[1] = {0}, counts[1] = {4};
    FrameTask task;
    FramePool* pool = NULL;
    expect(frame_pool_create(&pool, 4, 1, starts, counts, 2) == 0, "create cancel");
    expect(frame_pool_publish(pool, 0, 0) == 0, "publish");
    expect(frame_pool_try_claim(pool, 0, &task) == 1, "claim");
    frame_pool_shutdown(pool);
    expect(frame_pool_queued(pool) == 0, "unclaimed tasks are dropped");
    expect(frame_pool_try_claim(pool, 1, &task) == 0, "no claim after cancel");
    frame_pool_complete(pool, 0, task.env_id, 1);
    frame_pool_destroy(pool);
}

typedef struct Thr {
    FramePool* pool;
    Stub* stubs;
    int worker;
    int buffer;
    int frames;
} Thr;

static void* helper_main(void* arg) {
    Thr* t = (Thr*)arg;
    for (;;) {
        FrameTask task;
        if (frame_pool_claim_wait(t->pool, t->worker, -1, &task) != 1) return NULL;
        stub_step(&t->stubs[task.env_id], task.frame);
        frame_pool_complete(t->pool, t->worker, task.env_id, 0);
    }
}

static void* owner_main(void* arg) {
    Thr* t = (Thr*)arg;
    int frame;
    for (frame = 0; frame < t->frames; frame++) {
        FrameTask task;
        if (frame_pool_publish(t->pool, t->buffer, frame) != 0) return (void*)1;
        for (;;) {
            if (frame_pool_claim_wait(t->pool, t->worker, t->buffer, &task) != 1) break;
            stub_step(&t->stubs[task.env_id], task.frame);
            frame_pool_complete(t->pool, t->worker, task.env_id, 0);
        }
        if (frame_pool_is_stopped(t->pool)) return (void*)1;
        if (!frame_pool_buffer_ready(t->pool, t->buffer)) return (void*)1;
        frame_pool_buffer_reset(t->pool, t->buffer);
    }
    frame_pool_buffer_finished(t->pool, t->buffer);
    return NULL;
}

static void test_threads_match_the_reference(void) {
    enum { N = 16, B = 4, FR = 2 };
    int starts[B], counts[B], env;
    FramePool* pool = NULL;
    Stub stubs[N], ref[N];
    Thr owners[B], helpers[B];
    pthread_t ot[B], ht[B];
    fill_range(starts, counts, B, N / B);
    expect(frame_pool_create(&pool, N, B, starts, counts, 2) == 0, "create threads");
    for (env = 0; env < N; env++) {
        stub_init(&stubs[env], env);
        stub_init(&ref[env], env);
    }
    stubs[1].terminal_at = 0;
    ref[1].terminal_at = 0;
    {
        int frame, e;
        for (frame = 0; frame < FR; frame++) {
            for (e = 0; e < N; e++) stub_step(&ref[e], frame);
        }
    }
    expect(frame_pool_horizon_begin(pool) == 0, "horizon");
    for (env = 0; env < B; env++) {
        owners[env].pool = pool;
        owners[env].stubs = stubs;
        owners[env].worker = env;
        owners[env].buffer = env;
        owners[env].frames = FR;
        helpers[env].pool = pool;
        helpers[env].stubs = stubs;
        helpers[env].worker = frame_pool_worker(env, 1, B, 2);
        helpers[env].buffer = -1;
        helpers[env].frames = FR;
        pthread_create(&ht[env], NULL, helper_main, &helpers[env]);
        pthread_create(&ot[env], NULL, owner_main, &owners[env]);
    }
    for (env = 0; env < B; env++) {
        void* ret = NULL;
        pthread_join(ot[env], &ret);
        expect(ret == NULL, "owner finished the horizon");
    }
    frame_pool_shutdown(pool);
    for (env = 0; env < B; env++) pthread_join(ht[env], NULL);
    expect(same_traces(stubs, ref, N), "threaded order matches the reference");
    expect(stubs[0].seat == 0 && stubs[1].seat == 1, "both seats stay assigned");
    frame_pool_destroy(pool);
}

static void* blocked_helper(void* arg) {
    Thr* t = (Thr*)arg;
    FrameTask task;
    if (frame_pool_claim_wait(t->pool, t->worker, -1, &task) == 1) return (void*)1;
    return NULL;
}

static void* wake_once(void* arg) {
    Thr* t = (Thr*)arg;
    FrameTask task;
    if (frame_pool_claim_wait(t->pool, t->worker, -1, &task) == 1)
        frame_pool_complete(t->pool, t->worker, task.env_id, 0);
    return NULL;
}

static void test_publish_wakes_at_most_the_tasks(void) {
    enum { N = 6 };
    int starts[1] = {0}, counts[1] = {2};
    FramePool* pool = NULL;
    Thr th[N];
    pthread_t thread[N];
    int i;
    long long before, wakes;
    expect(frame_pool_create(&pool, 2, 1, starts, counts, N) == 0, "create wakes");
    expect(frame_pool_horizon_begin(pool) == 0, "horizon for the sleepers");
    alarm(5);
    for (i = 0; i < N; i++) {
        th[i].pool = pool;
        th[i].worker = i;
        pthread_create(&thread[i], NULL, wake_once, &th[i]);
    }
    while (frame_pool_waiters(pool) < N) {
        struct timespec pause = {0, 1000 * 1000};
        nanosleep(&pause, NULL);
    }
    before = frame_pool_publish_wakes(pool);
    expect(frame_pool_publish(pool, 0, 0) == 0, "publish two tasks");
    {
        struct timespec pause = {0, 30 * 1000 * 1000};
        nanosleep(&pause, NULL);
    }
    wakes = frame_pool_publish_wakes(pool) - before;
    expect(wakes <= 2, "a publish wakes at most as many waiters as it queued");
    frame_pool_shutdown(pool);
    for (i = 0; i < N; i++) pthread_join(thread[i], NULL);
    alarm(0);
    frame_pool_destroy(pool);
}

static void publish_other_buffer(FramePool* pool) {
    if (frame_pool_publish(pool, 1, 0) != 0)
        fprintf(stderr, "hook publish failed\n");
}

static void test_helper_steals_work_published_before_sleep(void) {
    int starts[2] = {0, 2}, counts[2] = {2, 2};
    FramePool* pool = NULL;
    FrameTask task;
    int helper = frame_pool_worker(0, 1, 2, 2);
    expect(frame_pool_create(&pool, 4, 2, starts, counts, 2) == 0, "create helper");
    expect(frame_pool_horizon_begin(pool) == 0, "horizon for the helper");
    frame_pool_set_before_sleep(publish_other_buffer);
    alarm(5);
    expect(frame_pool_claim_wait(pool, helper, -1, &task) == 1, "helper took the new work");
    alarm(0);
    expect(task.stolen == 1, "the task was stolen");
    expect(task.buffer == 1, "the task is the other buffer's");
    frame_pool_complete(pool, helper, task.env_id, 0);
    frame_pool_shutdown(pool);
    frame_pool_destroy(pool);
}

static void test_failure_unblocks(void) {
    int starts[2] = {0, 2}, counts[2] = {2, 2};
    FramePool* pool = NULL;
    Thr helper;
    pthread_t thread;
    void* ret = NULL;
    expect(frame_pool_create(&pool, 4, 2, starts, counts, 2) == 0, "create fail");
    expect(frame_pool_horizon_begin(pool) == 0, "horizon for the waiter");
    helper.pool = pool;
    helper.worker = frame_pool_worker(0, 1, 2, 2);
    alarm(5);
    pthread_create(&thread, NULL, blocked_helper, &helper);
    {
        struct timespec pause = {0, 50 * 1000 * 1000};
        nanosleep(&pause, NULL);
    }
    frame_pool_fail(pool);
    pthread_join(thread, &ret);
    alarm(0);
    expect(ret == NULL, "the waiter returned");
    expect(frame_pool_failed(pool), "the failure sticks");
    expect(frame_pool_horizon_begin(pool) != 0, "a failed pool does not start another horizon");
    frame_pool_destroy(pool);
}

int main(void) {
    signal(SIGALRM, SIG_DFL);
    test_flag();
    test_home_is_the_static_chunks();
    test_balanced_has_no_steals();
    test_half_search_beats_private_teams();
    test_tail_and_small();
    test_traces_survive_a_different_order();
    test_backpressure();
    test_cancel_drops_the_rest();
    test_threads_match_the_reference();
    test_publish_wakes_at_most_the_tasks();
    test_helper_steals_work_published_before_sleep();
    test_failure_unblocks();
    if (failures) {
        fprintf(stderr, "%d failures\n", failures);
        return 1;
    }
    printf("frame pool ok\n");
    return 0;
}
