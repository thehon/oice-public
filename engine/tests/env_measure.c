/* Deterministic measurement driver for the FICE PufferLib environment.
 * It is intentionally separate from the trainer: both delay_sweep.py and
 * bench.py use this exact public puf_reset/puf_step path. */
#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "fice.h"

static uint32_t next_random(uint32_t *state)
{
    *state = *state * UINT32_C(1664525) + UINT32_C(1013904223);
    return *state;
}

static void set_up(Env *env, float observations[FICE_OBS_SIZE], float *action,
                   float *reward, float *terminal, unsigned char mask[FICE_NUM_MACROS],
                   int delay, int obs_spec)
{
    FiceConfig config;
    char error[256];
    memset(env, 0, sizeof(*env));
    env->agents[0].observations = observations;
    env->agents[0].actions = action;
    env->agents[0].rewards = reward;
    env->agents[0].terminals = terminal;
    env->agents[0].action_mask = mask;
    env->num_agents = 1;
    env->num_bots = 1;
    env->bot_policy = FICE_BOT_IDLE;
    env->rounds = 1;
    env->round_frames = 3600;
    env->delay = delay;
    env->action_repeat = 4;
    assert(fice_load_char("third_party/FightingICE7.1/data/characters", "ZEN", &env->chars[0], error,
                          (int)sizeof(error)) == 0);
    assert(fice_load_char("third_party/FightingICE7.1/data/characters", "ZEN", &env->chars[1], error,
                          (int)sizeof(error)) == 0);
    fice_config_default(&config);
    config.rounds = env->rounds;
    config.round_frames = env->round_frames;
    fice_init(&env->game, &config, &env->chars[0], &env->chars[1]);
    /* Task 9.1b. 0 keeps the historical bench: obs_width 0, no projection,
     * java_round_start 0. 4 and 5 are the training clock. */
    if (obs_spec == 4 || obs_spec == 5) {
        env->java_round_start = 1;
        env->obs_spec = obs_spec;
        env->obs_width = obs_spec == 5 ? FICE_OBS_SIZE : FICE_OBS_V4_SIZE;
        if (obs_spec == 5) fice_env_init_scratch(env);
    }
    puf_reset(env);
}

static int random_legal(const unsigned char mask[FICE_NUM_MACROS], uint32_t *state)
{
    int choices[FICE_NUM_MACROS];
    int count = 0;
    for (int i = 0; i < FICE_NUM_ISSUABLE; ++i) if (mask[i]) choices[count++] = i;
    assert(count > 0);
    return choices[next_random(state) % (uint32_t)count];
}

static double seconds(void)
{
    struct timespec now;
    (void)clock_gettime(CLOCK_MONOTONIC, &now);
    return (double)now.tv_sec + (double)now.tv_nsec / 1000000000.0;
}

static long rss_kb(void)
{
    FILE *stream = fopen("/proc/self/status", "r");
    char line[128];
    long value = -1;
    if (stream == NULL) return value;
    while (fgets(line, (int)sizeof(line), stream) != NULL) {
        if (sscanf(line, "VmRSS: %ld kB", &value) == 1) break;
    }
    (void)fclose(stream);
    return value;
}

static int measure(int delay, int matches, uint32_t seed, int bench_steps, int allocation, int obs_spec)
{
    Env env;
    float observations[FICE_OBS_SIZE] = {0};
    float action = 0.0f, reward = 0.0f, terminal = 0.0f;
    unsigned char mask[FICE_NUM_MACROS] = {0};
    int total_steps = 0;
    if (allocation > 0) {
        Env *envs = calloc((size_t)allocation, sizeof(*envs));
        volatile unsigned char *pages;
        if (envs == NULL) return 1;
        pages = (volatile unsigned char *)envs;
        for (size_t offset = 0; offset < (size_t)allocation * sizeof(*envs); offset += 4096U) pages[offset] = 1U;
        printf("ALLOC %d %zu %zu %ld\n", allocation, sizeof(Env), (size_t)allocation * sizeof(Env), rss_kb());
        free(envs);
        return 0;
    }
    set_up(&env, observations, &action, &reward, &terminal, mask, delay, obs_spec);
    if (bench_steps > 0) {
        double start = seconds();
        for (int step = 0; step < bench_steps; ++step) {
            action = (float)random_legal(env.masks[0], &seed);
            puf_step(&env);
            if (env.boundary_reached) puf_reset(&env);
        }
        printf("BENCH %.9f %d %zu\n", seconds() - start, bench_steps, sizeof(Env));
        return 0;
    }
    for (int match = 0; match < matches; ++match) {
        while (!env.boundary_reached) {
            action = (float)random_legal(env.masks[0], &seed);
            puf_step(&env);
            total_steps++;
        }
        printf("MATCH %d %d %d %d %d\n", match, 400 - env.game.s.f[1].hp,
               400 - env.game.s.f[0].hp, env.game.s.f[0].hp <= 0 || env.game.s.f[1].hp <= 0,
               env.tick);
        puf_reset(&env);
    }
    fprintf(stderr, "steps=%d sizeof_env=%zu\n", total_steps, sizeof(Env));
    return 0;
}

/* F5 Task 7: one Env per slot, contiguous, stepped round-robin -- the CPU
 * reproduction of the vectorized trainer's memory-access pattern, to settle
 * whether per-env throughput falls off as the working set (count * sizeof(Env))
 * grows, without needing a GPU. */
typedef struct {
    Env env;
    float observations[FICE_OBS_SIZE];
    float action, reward, terminal;
    unsigned char mask[FICE_NUM_MACROS];
    uint32_t rng;
} Slot;

static int sweep(int count, int delay, int bench_steps, uint32_t seed)
{
    Slot *slots = calloc((size_t)count, sizeof(*slots));
    double start;
    long total_steps = 0;
    int i, step;
    if (slots == NULL) return 1;
    for (i = 0; i < count; ++i) {
        set_up(&slots[i].env, slots[i].observations, &slots[i].action, &slots[i].reward,
               &slots[i].terminal, slots[i].mask, delay, 0);
        slots[i].rng = seed + (uint32_t)i * UINT32_C(2654435761);
    }
    start = seconds();
    for (step = 0; step < bench_steps; ++step) {
        for (i = 0; i < count; ++i) {
            Slot *slot = &slots[i];
            slot->action = (float)random_legal(slot->env.masks[0], &slot->rng);
            puf_step(&slot->env);
            if (slot->env.boundary_reached) puf_reset(&slot->env);
            total_steps++;
        }
    }
    printf("SWEEP %d %.9f %ld %zu\n", count, seconds() - start, total_steps, sizeof(Slot));
    free(slots);
    return 0;
}

typedef struct {
    Env *env;
    float *action;
    uint32_t seed;
    int steps;
    int done;
} ThreadBench;

static void *thread_bench(void *arg) {
    ThreadBench *job = arg;
    int step;
    for (step = 0; step < job->steps; ++step) {
        *job->action = (float)random_legal(job->env->masks[0], &job->seed);
        puf_step(job->env);
        if (job->env->boundary_reached) puf_reset(job->env);
    }
    job->done = job->steps;
    return NULL;
}

static int measure_threads(int delay, int bench_steps, int obs_spec, int threads, uint32_t seed) {
    pthread_t *ids = calloc((size_t)threads, sizeof(*ids));
    ThreadBench *jobs = calloc((size_t)threads, sizeof(*jobs));
    double start;
    int i;
    long total = 0;
    if (ids == NULL || jobs == NULL) return 1;
    /* Character load is not safe from several threads. The trainer builds
     * the envs first and steps them together, which is what is timed. */
    for (i = 0; i < threads; ++i) {
        jobs[i].env = calloc(1, sizeof(Env));
        jobs[i].action = calloc(1, sizeof(float));
        jobs[i].steps = bench_steps;
        jobs[i].seed = seed + (uint32_t)i * 17u;
        if (jobs[i].env == NULL || jobs[i].action == NULL) return 1;
        jobs[i].env->agents[0].observations = calloc(FICE_OBS_SIZE, sizeof(float));
        jobs[i].env->agents[0].actions = jobs[i].action;
        jobs[i].env->agents[0].rewards = calloc(1, sizeof(float));
        jobs[i].env->agents[0].terminals = calloc(1, sizeof(float));
        jobs[i].env->agents[0].action_mask = calloc(FICE_NUM_MACROS, 1);
        if (jobs[i].env->agents[0].observations == NULL) return 1;
        set_up(jobs[i].env, jobs[i].env->agents[0].observations, jobs[i].action,
               jobs[i].env->agents[0].rewards, jobs[i].env->agents[0].terminals,
               jobs[i].env->agents[0].action_mask, delay, obs_spec);
    }
    start = seconds();
    for (i = 0; i < threads; ++i) {
        if (pthread_create(&ids[i], NULL, thread_bench, &jobs[i]) != 0) return 1;
    }
    for (i = 0; i < threads; ++i) pthread_join(ids[i], NULL);
    for (i = 0; i < threads; ++i) {
        total += jobs[i].done;
        puf_close(jobs[i].env);
        free(jobs[i].env->agents[0].observations);
        free(jobs[i].env->agents[0].rewards);
        free(jobs[i].env->agents[0].terminals);
        free(jobs[i].env->agents[0].action_mask);
        free(jobs[i].action);
        free(jobs[i].env);
    }
    printf("THREADS %d %d %.9f %ld\n", obs_spec, threads, seconds() - start, total);
    free(ids);
    free(jobs);
    return 0;
}

int main(int argc, char **argv)
{
    int delay = 14, matches = 200, bench_steps = 0, allocation = 0, sweep_count = 0;
    int obs_spec = 0, threads = 1;
    uint32_t seed = 1;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 >= argc) return 2;
        if (strcmp(argv[i], "--delay") == 0) delay = atoi(argv[i + 1]);
        else if (strcmp(argv[i], "--matches") == 0) matches = atoi(argv[i + 1]);
        else if (strcmp(argv[i], "--seed") == 0) seed = (uint32_t)strtoul(argv[i + 1], NULL, 10);
        else if (strcmp(argv[i], "--bench-steps") == 0) bench_steps = atoi(argv[i + 1]);
        else if (strcmp(argv[i], "--allocation") == 0) allocation = atoi(argv[i + 1]);
        else if (strcmp(argv[i], "--sweep") == 0) sweep_count = atoi(argv[i + 1]);
        else if (strcmp(argv[i], "--obs-spec") == 0) obs_spec = atoi(argv[i + 1]);
        else if (strcmp(argv[i], "--threads") == 0) threads = atoi(argv[i + 1]);
        else return 2;
    }
    if (matches < 1 || bench_steps < 0 || allocation < 0 || sweep_count < 0) return 2;
    /* F7 Task 5: a hard rejection naming FICE_DELAY_MAX, not a silent clamp
     * down to FICE_DELAY -- the clamp is how this stayed invisible: --delay
     * 20 used to silently run at 14 instead of failing or actually using
     * the requested delay. The ring now has FICE_DELAY_MAX capacity, so
     * anything up to it is genuinely supported, not just accepted and
     * downgraded. */
    if (delay < 0 || delay > FICE_DELAY_MAX) {
        fprintf(stderr, "--delay %d exceeds FICE_DELAY_MAX (%d)\n", delay, FICE_DELAY_MAX);
        return 2;
    }
    if (obs_spec != 0 && obs_spec != 4 && obs_spec != 5) return 2;
    if (threads < 1) return 2;
    if (sweep_count > 0) {
        if (bench_steps <= 0) return 2;
        return sweep(sweep_count, delay, bench_steps, seed);
    }
    if (threads > 1) {
        if (bench_steps <= 0) return 2;
        return measure_threads(delay, bench_steps, obs_spec, threads, seed);
    }
    return measure(delay, matches, seed, bench_steps, allocation, obs_spec);
}
