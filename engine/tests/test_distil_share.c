/* Task 9.3m. Shares of one teacher must be safe to build at once, and a
 * thread's rollout nets stay with that teacher's weights. Built with the
 * search flags and FICE_POLICY_FAST, the object the trainer links. */
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "fice.h"
#include "fice_distil_impl.h"

enum {
    SHARE_THREADS = 32,
    SHARE_ITERS = 200,
    SHARE_ROWS = 12,
    BONUS_THREADS = 8
};

static const char *chars_dir(void) {
    if (access("third_party/FightingICE7.1/data/characters", R_OK) == 0)
        return "third_party/FightingICE7.1/data/characters";
    return "../third_party/FightingICE7.1/data/characters";
}

static FicePolicy *make_src(void) {
    FicePolicy *pol = fice_policy_blank(FICE_OBS_V3_SIZE, 256, 4, 3, 0);
    int n = fice_policy_weight_count(FICE_OBS_V3_SIZE, 256, 4, 0);
    float *w = (float *)malloc((size_t)n * sizeof(float));
    int i;
    assert(pol != NULL && w != NULL);
    for (i = 0; i < n; ++i) w[i] = sinf((float)(i % 997) * 0.17f) * 0.05f;
    fice_policy_copy_weights(pol, w, n);
    free(w);
    return pol;
}

static int barrier_ok(int rc) {
    return rc == 0 || rc == PTHREAD_BARRIER_SERIAL_THREAD;
}

typedef struct {
    FicePolicy *src;
    pthread_barrier_t *bar;
} Stress;

static void *stress_fn(void *arg) {
    Stress *job = arg;
    int i;
    assert(barrier_ok(pthread_barrier_wait(job->bar)));
    for (i = 0; i < SHARE_ITERS; ++i) {
        FicePolicy *s = fice_policy_batch_share(job->src, SHARE_ROWS);
        assert(s != NULL);
        fice_policy_free(s);
    }
    return NULL;
}

typedef struct {
    FicePolicy *src;
    const float *obs;
    float *logits;
    pthread_barrier_t *bar;
} Fwd;

static void *fwd_fn(void *arg) {
    Fwd *job = arg;
    FicePolicy *s;
    const float *rows[SHARE_ROWS];
    int r;
    assert(barrier_ok(pthread_barrier_wait(job->bar)));
    s = fice_policy_batch_share(job->src, SHARE_ROWS);
    assert(s != NULL);
    for (r = 0; r < SHARE_ROWS; ++r) rows[r] = job->obs;
    fice_policy_forward_rows(s, rows, SHARE_ROWS);
    for (r = 0; r < SHARE_ROWS; ++r)
        fice_policy_row_logits(s, r, job->logits + (size_t)r * FICE_NUM_MACROS);
    fice_policy_free(s);
    return NULL;
}

static void forward_ref(FicePolicy *src, const float *obs, float *out) {
    FicePolicy *s = fice_policy_batch_share(src, SHARE_ROWS);
    const float *rows[SHARE_ROWS];
    int r;
    assert(s != NULL);
    for (r = 0; r < SHARE_ROWS; ++r) rows[r] = obs;
    fice_policy_forward_rows(s, rows, SHARE_ROWS);
    for (r = 0; r < SHARE_ROWS; ++r)
        fice_policy_row_logits(s, r, out + (size_t)r * FICE_NUM_MACROS);
    fice_policy_free(s);
}

typedef struct {
    Env env;
    float obs[2][FICE_OBS_SIZE];
    float action[2];
    float reward[2];
    float terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS];
    FicePolicy *pol;
    float expect[FICE_NUM_MACROS];
    unsigned int rng_before;
    int hp0;
    int hp1;
} Slot;

typedef struct {
    Slot *a;
    Slot *b;
    pthread_barrier_t *bar;
    unsigned int diag_seed;
    FiceDistilDiag diag_a;
    FiceDistilDiag diag_b;
    FiceDistilDiag diag_extra;
} BonusJob;

static void build_slot(Slot *s) {
    FiceConfig config;
    char error[256];
    int player;
    const char *chars = chars_dir();
    memset(s, 0, sizeof(*s));
    for (player = 0; player < 2; ++player) {
        memset(s->mask[player], 1, FICE_NUM_MACROS);
        s->env.agents[player].observations = s->obs[player];
        s->env.agents[player].actions = &s->action[player];
        s->env.agents[player].rewards = &s->reward[player];
        s->env.agents[player].terminals = &s->terminal[player];
        s->env.agents[player].action_mask = s->mask[player];
    }
    s->env.num_agents = 2;
    s->env.bot_seat = -1;
    s->env.rounds = 1;
    s->env.round_frames = 180;
    s->env.delay = 8;
    s->env.action_repeat = 4;
    s->env.distil_horizon = 16;
    s->env.distil_q_scale = 40.0f;
    assert(fice_load_char(chars, "ZEN", &s->env.chars[0], error, (int)sizeof(error)) == 0);
    assert(fice_load_char(chars, "ZEN", &s->env.chars[1], error, (int)sizeof(error)) == 0);
    fice_config_default(&config);
    config.rounds = s->env.rounds;
    config.round_frames = s->env.round_frames;
    fice_init(&s->env.game, &config, &s->env.chars[0], &s->env.chars[1]);
    s->env.rng = 11;
    puf_reset(&s->env);
    s->env.game.s.f[1].x = s->env.game.s.f[0].x + 40;
}

static void serial_bonus(Slot *s, FicePolicy *src) {
    s->pol = fice_policy_batch_share(src, 1);
    assert(s->pol != NULL);
    assert(fice_policy_weight_buf(s->pol) == fice_policy_weight_buf(src));
    s->rng_before = s->env.rng;
    s->hp0 = s->env.game.s.f[0].hp;
    s->hp1 = s->env.game.s.f[1].hp;
    fice_distil_bonus(&s->env, s->pol, 0, fice_distil_row_seed(73, 0, 8), s->expect);
    assert(s->env.rng == s->rng_before);
    assert(s->env.game.s.f[0].hp == s->hp0);
    assert(s->env.game.s.f[1].hp == s->hp1);
}

static void *bonus_fn(void *arg) {
    BonusJob *job = arg;
    float got[FICE_NUM_MACROS];
    unsigned int seed = fice_distil_row_seed(73, 0, 8);
    assert(barrier_ok(pthread_barrier_wait(job->bar)));
    assert(fice_distil_diag_bind(&job->diag_a, sizeof(job->diag_a)) == 0);
    fice_distil_bonus(&job->a->env, job->a->pol, 0, seed, got);
    assert(memcmp(got, job->a->expect, sizeof(got)) == 0);
    assert(job->a->env.rng == job->a->rng_before);
    assert(job->diag_a.core.version == FICE_TEACHER_DIAG_VERSION);
    assert(job->diag_a.core.size == (int)sizeof(job->diag_a));
    assert(job->diag_a.core.seed == seed);
    assert(job->diag_a.core.k == FICE_DISTIL_K);
    assert(job->diag_a.core.n == FICE_DISTIL_N);
    assert(job->diag_a.core.horizon == job->a->env.distil_horizon);
    assert(job->diag_a.core.initial_memory == FICE_TEACHER_MEMORY_RESET);
    assert(memcmp(job->diag_a.bonus, got, sizeof(got)) == 0);
    assert(fice_distil_diag_bind(&job->diag_b, sizeof(job->diag_b)) == 0);
    fice_distil_bonus(&job->b->env, job->b->pol, 0, seed, got);
    assert(memcmp(got, job->b->expect, sizeof(got)) == 0);
    assert(job->b->env.rng == job->b->rng_before);
    assert(memcmp(job->diag_b.bonus, got, sizeof(got)) == 0);
    /* A distinct seed per worker proves the records did not cross threads. */
    assert(fice_distil_diag_bind(&job->diag_extra, sizeof(job->diag_extra)) == 0);
    fice_distil_bonus(&job->a->env, job->a->pol, 0, job->diag_seed, got);
    assert(job->diag_extra.core.seed == job->diag_seed);
    assert(job->diag_extra.core.size == (int)sizeof(job->diag_extra));
    fice_distil_diag_bind(NULL, 0);
    return NULL;
}

static void run_threads(pthread_t *ids, int n, void *(*fn)(void *), void *jobs, size_t stride) {
    int i;
    for (i = 0; i < n; ++i)
        assert(pthread_create(&ids[i], NULL, fn, (char *)jobs + (size_t)i * stride) == 0);
    for (i = 0; i < n; ++i) assert(pthread_join(ids[i], NULL) == 0);
}

int main(int argc, char **argv) {
    int bonus_only = argc > 1 && strcmp(argv[1], "--bonus") == 0;
    FicePolicy *src = make_src();
    const void *buf = fice_policy_weight_buf(src);
    pthread_barrier_t bar;
    pthread_t ids[SHARE_THREADS];
    Stress stress[SHARE_THREADS];
    Fwd fwd[SHARE_THREADS];
    float obs[FICE_OBS_V3_SIZE];
    float ref[SHARE_ROWS * FICE_NUM_MACROS];
    float *logits;
    Slot *slots;
    BonusJob jobs[BONUS_THREADS];
    int i, r;
    assert(buf != NULL);
    if (bonus_only) goto bonus;
    assert(pthread_barrier_init(&bar, NULL, SHARE_THREADS) == 0);
    for (i = 0; i < SHARE_THREADS; ++i) {
        stress[i].src = src;
        stress[i].bar = &bar;
    }
    run_threads(ids, SHARE_THREADS, stress_fn, stress, sizeof(stress[0]));
    assert(fice_policy_weight_buf(src) == buf);
    assert(pthread_barrier_destroy(&bar) == 0);

    for (i = 0; i < FICE_OBS_V3_SIZE; ++i) obs[i] = sinf((float)i * 0.01f);
    forward_ref(src, obs, ref);
    logits = (float *)calloc((size_t)SHARE_THREADS * SHARE_ROWS * FICE_NUM_MACROS, sizeof(float));
    assert(logits != NULL);
    assert(pthread_barrier_init(&bar, NULL, SHARE_THREADS) == 0);
    for (i = 0; i < SHARE_THREADS; ++i) {
        fwd[i].src = src;
        fwd[i].obs = obs;
        fwd[i].logits = logits + (size_t)i * SHARE_ROWS * FICE_NUM_MACROS;
        fwd[i].bar = &bar;
    }
    run_threads(ids, SHARE_THREADS, fwd_fn, fwd, sizeof(fwd[0]));
    for (i = 0; i < SHARE_THREADS; ++i) {
        float *got = logits + (size_t)i * SHARE_ROWS * FICE_NUM_MACROS;
        assert(memcmp(got, ref, sizeof(ref)) == 0);
    }
    assert(pthread_barrier_destroy(&bar) == 0);
    free(logits);

bonus:
    slots = (Slot *)calloc((size_t)BONUS_THREADS * 2, sizeof(Slot));
    assert(slots != NULL);
    for (i = 0; i < BONUS_THREADS * 2; ++i) build_slot(&slots[i]);
    for (i = 0; i < BONUS_THREADS * 2; ++i) serial_bonus(&slots[i], src);
    assert(__atomic_load_n(&fice_distil_ws_builds, __ATOMIC_RELAXED) == 1);
    for (r = 1; r < BONUS_THREADS * 2; ++r)
        assert(memcmp(slots[0].expect, slots[r].expect, sizeof(slots[0].expect)) == 0);
    assert(pthread_barrier_init(&bar, NULL, BONUS_THREADS) == 0);
    for (i = 0; i < BONUS_THREADS; ++i) {
        jobs[i].a = &slots[i * 2];
        jobs[i].b = &slots[i * 2 + 1];
        jobs[i].bar = &bar;
        jobs[i].diag_seed = 1000u + (unsigned int)i;
    }
    run_threads(ids, BONUS_THREADS, bonus_fn, jobs, sizeof(jobs[0]));
    assert(__atomic_load_n(&fice_distil_ws_builds, __ATOMIC_RELAXED) == 1 + BONUS_THREADS);
    assert(pthread_barrier_destroy(&bar) == 0);
    for (i = 0; i < BONUS_THREADS * 2; ++i) fice_policy_free(slots[i].pol);
    free(slots);
    fice_policy_free(src);
    printf("distil share test ok\n");
    return 0;
}
