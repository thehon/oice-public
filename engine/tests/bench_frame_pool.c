/* 14P.2b rework. Pool versus today's static OpenMP loop.
 * This host's thread count, four buffers, three repeats, the median.
 * No GPU and no rental. */
#define _POSIX_C_SOURCE 200809L
#include "frame_pool.h"

#include <omp.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

enum { BUFFERS = 4, PER = 1024, ENVS = BUFFERS * PER };

static int host_threads(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < BUFFERS) n = BUFFERS;
    return (int)n;
}

static void spin_us(int us) {
    struct timespec start, now;
    long need = (long)us * 1000L;
    clock_gettime(CLOCK_MONOTONIC, &start);
    for (;;) {
        long delta;
        clock_gettime(CLOCK_MONOTONIC, &now);
        delta = (now.tv_sec - start.tv_sec) * 1000000000L + (now.tv_nsec - start.tv_nsec);
        if (delta >= need) break;
    }
}

static double seconds_between(const struct timespec* a, const struct timespec* b) {
    return (double)(b->tv_sec - a->tv_sec) + (double)(b->tv_nsec - a->tv_nsec) / 1e9;
}

static int cmp_double(const void* a, const void* b) {
    double x = *(const double*)a, y = *(const double*)b;
    return (x > y) - (x < y);
}

static double median(double* v) {
    qsort(v, 3, sizeof(double), cmp_double);
    return v[1];
}

static double run_static(const int* cost, int frames, int workers) {
    struct timespec t0, t1;
    int frame;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (frame = 0; frame < frames; frame++) {
        #pragma omp parallel for schedule(static) num_threads(workers)
        for (int i = 0; i < ENVS; i++) spin_us(cost[i]);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    return (double)(frames * ENVS) / seconds_between(&t0, &t1);
}

typedef struct PoolArg {
    FramePool* pool;
    int worker;
    const int* cost;
} PoolArg;

static void* pool_worker(void* arg) {
    PoolArg* a = (PoolArg*)arg;
    for (;;) {
        FrameTask task;
        if (frame_pool_claim_wait(a->pool, a->worker, -1, &task) != 1) return NULL;
        spin_us(a->cost[task.env_id]);
        frame_pool_complete(a->pool, a->worker, task.env_id, 0);
    }
}

static double run_pool(FramePool* pool, int frames) {
    struct timespec t0, t1;
    int frame, buf;
    for (buf = 0; buf < BUFFERS; buf++) frame_pool_buffer_reset(pool, buf);
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (frame = 0; frame < frames; frame++) {
        for (buf = 0; buf < BUFFERS; buf++) {
            if (frame > 0) frame_pool_buffer_reset(pool, buf);
            if (frame_pool_publish(pool, buf, frame) != 0) return -1;
        }
        for (buf = 0; buf < BUFFERS; buf++) frame_pool_wait_buffer(pool, buf);
    }
    {
        FramePoolDelta delta;
        frame_pool_take_counts(pool, &delta);
        if (delta.steps != (long long)frames * ENVS) return -1;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    return (double)(frames * ENVS) / seconds_between(&t0, &t1);
}

static int bench_case(const char* name, const int* cost, int frames, int team,
        double floor_ratio, int strict) {
    int starts[BUFFERS], counts[BUFFERS], buf, i;
    double pool_rate[3], static_rate[3];
    FramePool* pool = NULL;
    PoolArg* parg;
    pthread_t* threads;
    int workers = BUFFERS * team;
    (void)run_static(cost, 1, workers);
    for (i = 0; i < 3; i++) static_rate[i] = run_static(cost, frames, workers);

    for (buf = 0; buf < BUFFERS; buf++) {
        starts[buf] = buf * PER;
        counts[buf] = PER;
    }
    if (frame_pool_create(&pool, ENVS, BUFFERS, starts, counts, team) != 0) {
        fprintf(stderr, "pool create failed\n");
        return 1;
    }
    if (frame_pool_horizon_begin(pool) != 0) {
        fprintf(stderr, "horizon begin failed\n");
        return 1;
    }
    parg = (PoolArg*)calloc((size_t)workers, sizeof(PoolArg));
    threads = (pthread_t*)calloc((size_t)workers, sizeof(pthread_t));
    for (i = 0; i < workers; i++) {
        parg[i].pool = pool;
        parg[i].worker = i;
        parg[i].cost = cost;
        pthread_create(&threads[i], NULL, pool_worker, &parg[i]);
    }
    if (run_pool(pool, 1) < 0) return 1;
    for (i = 0; i < 3; i++) {
        pool_rate[i] = run_pool(pool, frames);
        if (pool_rate[i] < 0) return 1;
    }
    frame_pool_shutdown(pool);
    for (i = 0; i < workers; i++) pthread_join(threads[i], NULL);
    {
        double ps = median(pool_rate), ss = median(static_rate), ratio = ps / ss;
        int ok = strict ? (ps > ss) : (ratio >= floor_ratio);
        printf("%s  static %.0f  pool %.0f  ratio %.3f  %s\n",
            name, ss, ps, ratio, ok ? "ok" : "FAIL");
        frame_pool_destroy(pool);
        free(parg);
        free(threads);
        fflush(stdout);
        return ok ? 0 : 1;
    }
}

int main(void) {
    int threads = host_threads();
    int team = threads / BUFFERS;
    int cost[ENVS], env, failed = 0;
    if (team < 1) team = 1;
    printf("host threads %d  pool workers %d  buffers %d  envs %d\n",
        threads, BUFFERS * team, BUFFERS, ENVS);
    fflush(stdout);
    for (env = 0; env < ENVS; env++) cost[env] = 1;
    failed += bench_case("cheap-1us", cost, 80, team, 0.90, 0);
    for (env = 0; env < ENVS; env++) cost[env] = 50;
    failed += bench_case("equal-50us", cost, 4, team, 0.95, 0);
    for (env = 0; env < ENVS; env++) cost[env] = env < ENVS / 2 ? 50 : 1;
    failed += bench_case("half-50us", cost, 4, team, 0, 1);
    return failed ? 1 : 0;
}
