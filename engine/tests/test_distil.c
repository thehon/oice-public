/* Task 9.3 / 9.3h. The env writes an improvement b: the masked sentinel
 * on masked actions, finite elsewhere, nonzero on at most K. The composed
 * target sums to one, is zero on masked actions, and is pi when b is 0.
 * The same seed writes the same row. The live env's rng and HP stay put.
 * At training delay 8 a 2-frame rollout cannot tell candidates apart and
 * a 16-frame one can. A NULL teacher does not touch the observation. */
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "fice.h"
#include "fice_distil_impl.h"

static const char *chars_dir(void) {
    if (access("third_party/FightingICE7.1/data/characters", R_OK) == 0)
        return "third_party/FightingICE7.1/data/characters";
    return "../third_party/FightingICE7.1/data/characters";
}

static void build_env(Env *env, float obs[2][FICE_OBS_SIZE], float action[2],
                      float reward[2], float terminal[2],
                      unsigned char mask[2][FICE_NUM_MACROS]) {
    FiceConfig config;
    char error[256];
    int player;
    const char *chars = chars_dir();
    memset(env, 0, sizeof(*env));
    for (player = 0; player < 2; ++player) {
        memset(mask[player], 1, FICE_NUM_ISSUABLE);
        env->agents[player].observations = obs[player];
        env->agents[player].actions = &action[player];
        env->agents[player].rewards = &reward[player];
        env->agents[player].terminals = &terminal[player];
        env->agents[player].action_mask = mask[player];
    }
    env->num_agents = 2;
    env->bot_seat = -1;
    env->rounds = 1;
    env->round_frames = 180;
    env->delay = FICE_DELAY;
    env->action_repeat = 4;
    assert(fice_load_char(chars, "ZEN", &env->chars[0], error, (int)sizeof(error)) == 0);
    assert(fice_load_char(chars, "ZEN", &env->chars[1], error, (int)sizeof(error)) == 0);
    fice_config_default(&config);
    config.rounds = env->rounds;
    config.round_frames = env->round_frames;
    fice_init(&env->game, &config, &env->chars[0], &env->chars[1]);
}

static int bonus_ok(const float *b, const unsigned char *mask) {
    int i, nonzero = 0;
    for (i = 0; i < FICE_NUM_ISSUABLE; ++i) {
        if (!mask[i]) {
            if (b[i] != FICE_DISTIL_MASKED) return 0;
            continue;
        }
        if (!isfinite(b[i]) || b[i] < 0.5f * FICE_DISTIL_MASKED) return 0;
        if (b[i] != 0.0f) nonzero++;
    }
    return nonzero <= FICE_DISTIL_K;
}

/* The loss kernel's composition, on the host. */
static void compose(const float *logp, const float *b, float *t) {
    float m, inv;
    int j;
    fice_distil_norm(logp, b, FICE_NUM_ISSUABLE, &m, &inv);
    for (j = 0; j < FICE_NUM_ISSUABLE; ++j) t[j] = fice_distil_t(logp[j], b[j], m, inv);
}

static int target_ok(const float *target, const unsigned char *mask) {
    float sum = 0.0f;
    int i;
    for (i = 0; i < FICE_NUM_ISSUABLE; ++i) {
        if (!mask[i] && target[i] != 0.0f) return 0;
        if (target[i] < 0.0f) return 0;
        sum += target[i];
    }
    return fabsf(sum - 1.0f) < 1e-4f;
}

static void compose_checks(const float *b, const unsigned char *mask) {
    float logp[FICE_NUM_MACROS], zero[FICE_NUM_MACROS], t[FICE_NUM_MACROS];
    float lse = 0.0f;
    int j;
    for (j = 0; j < FICE_NUM_ISSUABLE; ++j) lse += expf(sinf((float)j));
    lse = logf(lse);
    for (j = 0; j < FICE_NUM_ISSUABLE; ++j) logp[j] = sinf((float)j) - lse;
    compose(logp, b, t);
    assert(target_ok(t, mask));
    /* b = 0 everywhere and nothing masked: t is pi, so the gradient
     * pi - t is zero. */
    memset(zero, 0, sizeof(zero));
    compose(logp, zero, t);
    for (j = 0; j < FICE_NUM_ISSUABLE; ++j) assert(fabsf(t[j] - expf(logp[j])) < 1e-6f);
}

/* Every legal candidate's rollout score at one seed. */
static void candidate_scores(Env *env, FicePolicy *pol, int horizon, float *score) {
    size_t nstate = fice_policy_state_size(pol);
    int a;
    assert(fice_distil_ensure(nstate));
    fice_policy_reset(pol);
    fice_policy_state_save(pol, fice_distil_fresh);
    for (a = 0; a < FICE_NUM_ISSUABLE; ++a) {
        score[a] = 0.0f;
        if (!env->masks[0][a]) continue;
        score[a] = fice_distil_rollout(fice_distil_scratch, env, pol, fice_distil_fresh,
                                       fice_distil_self_state, fice_distil_opp_state, nstate,
                                       0, a, 12345u, horizon);
    }
}

static void fill_weights(FicePolicy *pol) {
    int n = fice_policy_weight_count(FICE_OBS_V3_SIZE, 8, 1, 0);
    (void)pol;
    float *w = (float *)malloc((size_t)n * sizeof(float));
    int i;
    assert(w);
    for (i = 0; i < n; ++i) w[i] = sinf((float)i * 0.17f) * 0.05f;
    fice_policy_copy_weights(pol, w, n);
    free(w);
}

/* Task 9.3o. A live env keeps boundary_reached after its first episode.
 * The scratch must start clear, and a mid-round rollout then runs the
 * whole horizon. */
static void boundary_copy_runs_horizon(void) {
    Env env;
    float obs[2][FICE_OBS_SIZE], action[2], reward[2], terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS];
    float target[FICE_NUM_MACROS];
    FiceDistilScratch *scratch;
    FicePolicy *pol;
    int step, tick0, frames, saved_batch;
    enum { HORIZON = 6, MID = 16 };
    build_env(&env, obs, action, reward, terminal, mask);
    pol = fice_policy_blank(FICE_OBS_V3_SIZE, 8, 1, 3, 0);
    assert(pol);
    fill_weights(pol);
    puf_reset(&env);
    for (step = 0; step < MID; ++step) {
        action[0] = 0.0f;
        action[1] = 0.0f;
        puf_step(&env);
    }
    env.boundary_reached = 1;
    env.round_boundary_reached = 1;
    scratch = (FiceDistilScratch *)calloc(1, sizeof(*scratch));
    assert(scratch);
    fice_distil_bind(scratch, &env);
    assert(scratch->env.boundary_reached == 0);
    assert(scratch->env.round_boundary_reached == 0);
    assert(env.boundary_reached == 1);
    assert(env.round_boundary_reached == 1);
    tick0 = env.decision_tick;
    env.distil_horizon = HORIZON;
    env.distil_q_scale = 40.0f;
    saved_batch = fice_distil_batch_on;
    fice_distil_batch_on = 0;
    fice_distil_bonus(&env, pol, 0, 1u, target);
    fice_distil_batch_on = saved_batch;
    assert(env.boundary_reached == 1);
    assert(env.round_boundary_reached == 1);
    assert(fice_distil_scratch != NULL);
    frames = fice_distil_scratch->env.decision_tick - tick0;
    printf("distil bind horizon frames %d\n", frames);
    assert(frames == HORIZON);
    free(scratch);
    fice_policy_free(pol);
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

#ifndef DISTIL_BENCH_N
#define DISTIL_BENCH_N 1000
#endif

/* s30 learner: spec 3, hidden 256, 4 layers. Weights are sin(i) * 0.05,
 * the same fill as the 9.3j timing, not a trained checkpoint. */
static FicePolicy *bench_policy(void) {
    FicePolicy *pol = fice_policy_blank(FICE_OBS_V3_SIZE, 256, 4, 3, 0);
    int n = fice_policy_weight_count(FICE_OBS_V3_SIZE, 256, 4, 0);
    float *w = (float *)malloc((size_t)n * sizeof(float));
    int i;
    assert(pol && w);
    for (i = 0; i < n; ++i) w[i] = sinf((float)(i % 997) * 0.17f) * 0.05f;
    fice_policy_copy_weights(pol, w, n);
    free(w);
    return pol;
}

/* Task 10.2a. The same computation, once, with the record bound and not.
 * Nothing but the caller buffer changes. */
static void diag_checks(Env *env, FicePolicy *pol) {
    FiceDistilDiag diag;
    float on[FICE_NUM_MACROS], off[FICE_NUM_MACROS];
    unsigned char state_before[4096], state_after[4096];
    unsigned char saved_mask[FICE_NUM_MACROS];
    unsigned int rng_before = env->rng;
    unsigned int seed = fice_distil_row_seed(73, 0, 8);
    size_t nstate = fice_policy_state_size(pol);
    int k, n, i, chosen = -1, any = 0;
    float best_target = -3.0e38f;

    assert(nstate <= sizeof(state_before));
    fice_policy_state_save(pol, state_before);
    assert(fice_distil_diag_bind(&diag, sizeof(diag)) == 0);
    fice_distil_bonus(env, pol, 0, seed, on);
    fice_policy_state_save(pol, state_after);
    assert(memcmp(state_before, state_after, nstate) == 0);
    assert(env->rng == rng_before);

    assert(diag.core.version == FICE_TEACHER_DIAG_VERSION);
    assert(diag.core.size == (int)sizeof(diag));
    assert(diag.core.k >= 1 && diag.core.k <= FICE_DISTIL_K);
    assert(diag.core.n == FICE_DISTIL_N);
    assert(diag.core.starts == 1);
    assert(diag.core.horizon == fice_distil_horizon_of(env));
    assert(diag.core.seed == seed);
    assert(diag.core.initial_memory == FICE_TEACHER_MEMORY_RESET);
    assert(diag.core.has_bonus == 1);
    assert(diag.core.q_scale == fice_distil_q_scale_of(env));
    assert(diag.core.chosen_index >= 0 && diag.core.chosen_index < diag.core.k);
    for (k = 0; k < diag.core.k; ++k) {
        int a = diag.candidate[k];
        float total = 0.0f;
        assert(a >= 0 && a < FICE_NUM_ISSUABLE);
        assert(env->masks[0][a]);
        for (i = 0; i < k; ++i) assert(diag.candidate[i] != a);
        for (n = 0; n < diag.core.n; ++n) total += diag.returns[k][n];
        assert(fabsf(diag.q[k] - total / (float)diag.core.n) <= 1e-5f);
        if (diag.bonus[a] != 0.0f) any = 1;
        {
            float target = logf(diag.prior[k]) + diag.bonus[a];
            if (chosen < 0 || target > best_target) {
                chosen = k;
                best_target = target;
            }
        }
    }
    assert(diag.core.informative == any);
    assert(diag.core.chosen_index == chosen);
    assert(diag.core.chosen_action == diag.candidate[chosen]);
    assert(memcmp(diag.bonus, on, sizeof(on)) == 0);
    for (i = 0; i < FICE_NUM_ISSUABLE; ++i)
        if (!env->masks[0][i]) assert(diag.bonus[i] == FICE_DISTIL_MASKED);

    /* Off and an undersized buffer are both no-ops. */
    assert(fice_distil_diag_bind(NULL, 0) == 0);
    fice_distil_bonus(env, pol, 0, seed, off);
    assert(memcmp(on, off, sizeof(on)) == 0);
    assert(fice_distil_diag_bind(&diag, sizeof(diag) - 1) == -1);
    fice_distil_bonus(env, pol, 0, seed, off);
    assert(memcmp(on, off, sizeof(on)) == 0);

    /* One legal action: k is 1, the target is neutral, and the chosen
     * action is the only candidate. */
    memcpy(saved_mask, env->masks[0], sizeof(saved_mask));
    memset(env->masks[0], 0, sizeof(env->masks[0]));
    env->masks[0][0] = 1;
    assert(fice_distil_diag_bind(&diag, sizeof(diag)) == 0);
    fice_distil_bonus(env, pol, 0, seed, on);
    assert(diag.core.k == 1);
    assert(diag.candidate[0] == 0);
    assert(diag.core.chosen_action == 0 && diag.core.chosen_index == 0);
    assert(diag.core.informative == 0);
    assert(diag.bonus[0] == 0.0f);
    memcpy(env->masks[0], saved_mask, sizeof(saved_mask));

    /* A reset leaves the live env usable and the next record complete. */
    puf_reset(env);
    fice_distil_bonus(env, pol, 0, seed, on);
    assert(diag.core.size == (int)sizeof(diag));
    assert(diag.core.k >= 1 && diag.core.k <= FICE_DISTIL_K);
    fice_distil_diag_bind(NULL, 0);
}

/* Task 10.2c1. The wide adapter's default K3/N4/H32 must reproduce the
 * production teacher's record; the union and bounds are checked beside it. */
static void probe_checks(Env *env, FicePolicy *pol) {
    FiceDistilDiag production;
    FiceProbeDiag wide, again;
    FiceProbeWs ws;
    memset(&ws, 0, sizeof(ws));
    float target[FICE_NUM_MACROS];
    float baseline_bonus[FICE_NUM_MACROS];
    float probs[FICE_NUM_MACROS];
    unsigned int seed = fice_distil_row_seed(73, 0, 8);
    size_t nstate = fice_policy_state_size(pol);
    void *saved = malloc(nstate), *after = malloc(nstate);
    void *prefix = malloc(nstate);
    Env before, twin;
    int extras[FICE_PROBE_EXTRA_MAX];
    int union_list[FICE_PROBE_K_MAX];
    int i, j, count, extra_n = 0;
    float flat_ret[4];
    int flat_start[4];
    const Env *starts[2];

    assert(saved != NULL && after != NULL && prefix != NULL);
    env->distil_horizon = 32;
    env->distil_q_scale = 40.0f;
    before = *env;
    twin = *env;
    fice_distil_batch_on = 1;
    assert(fice_distil_diag_bind(NULL, 0) == 0);
    fice_distil_bonus(env, pol, 0, seed, baseline_bonus);
    fice_distil_bonus(env, pol, 0, seed, target);
    assert(memcmp(baseline_bonus, target, sizeof(target)) == 0);
    assert(fice_distil_diag_bind(&production, sizeof(production)) == 0);
    fice_distil_bonus(env, pol, 0, seed, target);
    fice_distil_diag_bind(NULL, 0);
    assert(production.core.k >= 1 && production.core.k <= FICE_DISTIL_K);
    fice_policy_state_save(pol, saved);

    /* Explicit top-K, same budgets as the production record. */
    assert(fice_pdiag_run_list(&ws, env, pol, pol, 0, seed, 3, 4, 32,
                               FICE_TEACHER_MEMORY_RESET, NULL, NULL, 0, 0,
                               production.candidate, production.core.k, &wide) == 0);
    assert(wide.core.k == production.core.k);
    assert(wide.core.n == 4 && wide.core.horizon == 32);
    assert(wide.core.seed == seed);
    assert(wide.core.starts == 1);
    assert(wide.core.initial_memory == FICE_TEACHER_MEMORY_RESET);
    assert(wide.core.has_bonus == 1);
    assert(wide.core.q_scale == production.core.q_scale);
    assert(wide.core.informative == production.core.informative);
    assert(wide.core.chosen_action == production.core.chosen_action);
    assert(wide.core.chosen_index == production.core.chosen_index);
    assert(wide.core.qbar == production.core.qbar);
    for (i = 0; i < production.core.k; ++i) {
        assert(wide.candidate[i] == production.candidate[i]);
        assert(wide.prior[i] == production.prior[i]);
        assert(wide.q[i] == production.q[i]);
        for (j = 0; j < 4; ++j) {
            assert(wide.returns[i][j] == production.returns[i][j]);
            assert(wide.start[i][j] == 0);
        }
    }
    assert(memcmp(wide.bonus, production.bonus, sizeof(wide.bonus)) == 0);
    fice_distil_bonus(env, pol, 0, seed, target);
    assert(memcmp(baseline_bonus, target, sizeof(target)) == 0);
    fice_policy_state_save(pol, after);
    assert(memcmp(saved, after, nstate) == 0);
    assert(memcmp(env, &before, sizeof(before)) == 0);

    /* Union order, dedup, greedy and defensive coverage. */
    fice_policy_state_save(pol, saved);
    fice_policy_reset(pol);
    fice_policy_observe(pol, env->agents[0].observations, env->masks[0], NULL);
    fice_policy_store_probs(pol, env->masks[0]);
    fice_policy_last_probs(pol, probs);
    fice_policy_state_load(pol, saved);
    for (i = 0; i < FICE_NUM_ISSUABLE && extra_n < 1; ++i) {
        int already = 0, d;
        if (!env->masks[0][i]) continue;
        for (d = 0; d < production.core.k; ++d) if (production.candidate[d] == i) already = 1;
        for (d = 0; d < FICE_PROBE_DEFENSIVE_N; ++d) if (fice_probe_defensive[d] == i) already = 1;
        if (!already) extras[extra_n++] = i;
    }
    assert(extra_n == 1);
    count = fice_pdiag_union(probs, env->masks[0], 3, extras, extra_n, union_list);
    assert(count >= production.core.k && count <= 3 + 4);
    for (i = 0; i < count; ++i) {
        assert(env->masks[0][union_list[i]]);
        for (j = 0; j < i; ++j) assert(union_list[j] != union_list[i]);
    }
    for (i = 0; i < production.core.k; ++i) {
        int found = 0;
        for (j = 0; j < count; ++j) if (union_list[j] == production.candidate[i]) found = 1;
        assert(found);
    }
    assert(union_list[0] == production.candidate[0]); /* greedy is first */
    for (i = 0; i < FICE_PROBE_DEFENSIVE_N; ++i) {
        int action = fice_probe_defensive[i], found = 0;
        if (!env->masks[0][action]) continue;
        for (j = 0; j < count; ++j) if (union_list[j] == action) found = 1;
        assert(found);
    }
    {
        int found = 0;
        for (i = 0; i < count; ++i) if (union_list[i] == extras[0]) found = 1;
        assert(found);
    }
    assert(fice_pdiag_union(probs, env->masks[0], 3, (int[]){99}, 1, union_list) == -1);
    assert(fice_pdiag_union(probs, env->masks[0], 4, NULL, 0, union_list) == -1);

    /* The union wrapper evaluates every listed action. */
    assert(fice_pdiag_run(&ws, env, pol, pol, 0, seed, 3, 4, 16,
                          FICE_TEACHER_MEMORY_RESET, NULL, NULL, 0, 0,
                          extras, 1, &wide) == 0);
    assert(wide.core.k == count);
    for (i = 0; i < count; ++i) assert(wide.candidate[i] == union_list[i]);

    /* Bounds and list validation. */
    assert(!fice_pdiag_sizes_ok(4, 8, 20));
    assert(!fice_pdiag_sizes_ok(3, 8, 16));
    assert(fice_pdiag_run(&ws, env, pol, pol, 0, seed, 4, 8, 20,
                          FICE_TEACHER_MEMORY_RESET, NULL, NULL, 0, 0,
                          NULL, 0, &wide) == -1);
    {
        int bad[FICE_DISTIL_K];
        memcpy(bad, production.candidate, sizeof(bad));
        bad[1] = bad[0];
        assert(fice_pdiag_run_list(&ws, env, pol, pol, 0, seed, 3, 4, 16,
                                   FICE_TEACHER_MEMORY_RESET, NULL, NULL, 0, 0,
                                   bad, production.core.k, &wide) == -1);
    }
    for (i = 0; i < FICE_NUM_ISSUABLE; ++i) if (!env->masks[0][i]) break;
    if (i < FICE_NUM_ISSUABLE) {
        int bad[1] = {i};
        assert(fice_pdiag_run_list(&ws, env, pol, pol, 0, seed, 3, 4, 16,
                                   FICE_TEACHER_MEMORY_RESET, NULL, NULL, 0, 0,
                                   bad, 1, &wide) == -1);
    }

    /* Prefix memory: same supplied bytes give the same record, and the live
     * policy survives the run. */
    fice_policy_state_save(pol, saved);
    fice_policy_reset(pol);
    fice_policy_observe(pol, env->agents[0].observations, env->masks[0], NULL);
    fice_policy_store_probs(pol, env->masks[0]);
    fice_policy_state_save(pol, prefix);
    fice_policy_state_load(pol, saved);
    fice_policy_state_load(pol, prefix);
    fice_policy_last_probs(pol, probs);
    fice_policy_state_load(pol, saved);
    assert(fice_pdiag_run_list(&ws, env, pol, pol, 0, seed, 3, 4, 16,
                               FICE_TEACHER_MEMORY_PREFIX, prefix, prefix, 0, 0,
                               production.candidate, production.core.k, &wide) == 0);
    assert(wide.core.initial_memory == FICE_TEACHER_MEMORY_PREFIX);
    for (i = 0; i < production.core.k; ++i)
        assert(wide.prior[i] == probs[production.candidate[i]]);
    assert(fice_pdiag_run_list(&ws, env, pol, pol, 0, seed, 3, 4, 16,
                               FICE_TEACHER_MEMORY_PREFIX, prefix, prefix, 0, 0,
                               production.candidate, production.core.k, &again) == 0);
    assert(memcmp(&wide, &again, sizeof(wide)) == 0);
    /* Task 10.2f. CRN 1 gives rollout n the same streams for every
     * candidate, so a repeated run is identical and per-rollout paired
     * differences are legitimate. */
    assert(fice_distil_mix(7u, 0, 0) == fice_distil_mix(7u, 0, 0));
    assert(fice_distil_mix(7u, 0, 0) != fice_distil_mix(8u, 0, 0));
    assert(fice_pdiag_run(&ws, env, pol, pol, 0, seed, 3, 4, 16,
                          FICE_TEACHER_MEMORY_RESET, NULL, NULL, 0, 1,
                          NULL, 0, &wide) == 0);
    assert(fice_pdiag_run(&ws, env, pol, pol, 0, seed, 3, 4, 16,
                          FICE_TEACHER_MEMORY_RESET, NULL, NULL, 0, 1,
                          NULL, 0, &again) == 0);
    assert(wide.crn == 1 && again.crn == 1);
    assert(memcmp(&wide, &again, sizeof(wide)) == 0);
    for (i = 1; i < wide.core.k; ++i)
        for (j = 0; j < wide.core.n; ++j)
            assert(wide.start[i][j] == wide.start[0][j]);
    fice_policy_state_save(pol, after);
    assert(memcmp(saved, after, nstate) == 0);

    /* Two starting states map rollout n to start n % 2. */
    starts[0] = env;
    starts[1] = &twin;
    assert(fice_pdiag_q_batched(&ws, env, starts, 2, pol, pol,
                                FICE_TEACHER_MEMORY_RESET, NULL, NULL,
                                0, seed, 1, 4, 4, 0, 0, (int[]){production.candidate[0]},
                                flat_ret, flat_start) == 0);
    for (j = 0; j < 4; ++j) assert(flat_start[j] == j % 2);
    fice_pdiag_ws_free(&ws);
    free(saved);
    free(after);
    free(prefix);
}

/* Task 15.3a.3. Branch damage timing. */
static void branch_reset(FiceProbeBranchDiag *bd) {
    memset(bd, 0, sizeof(*bd));
    bd->first_loss_frame[0][0] = FICE_BRANCH_NO_LOSS;
}

static void branch_fixtures(void) {
    FiceProbeBranchDiag *bd = (FiceProbeBranchDiag *)calloc(1, sizeof(*bd));
    int open, f;
    assert(bd != NULL);
    /* No damage to the horizon: the distinct no-loss value, nothing else set. */
    branch_reset(bd);
    for (f = 0; f < 3; ++f) assert(fice_branch_note(bd, 0, 0, f, 0, 0, 0, 0) == 1);
    assert(bd->first_loss_frame[0][0] == FICE_BRANCH_NO_LOSS && bd->loser[0][0] == 0);
    assert(bd->frames[0][0] == 3 && bd->net[0][0] == 0.0f && bd->end_kind[0][0] == FICE_BRANCH_END_HORIZON);
    /* The probed seat loses HP. */
    branch_reset(bd);
    fice_branch_note(bd, 0, 0, 0, 0, 0, 0, 0);
    fice_branch_note(bd, 0, 0, 1, -10, 0, 0, 0);
    assert(bd->first_loss_frame[0][0] == 1 && bd->loser[0][0] == FICE_BRANCH_LOSER_OWN);
    assert(bd->own_loss[0][0] == 10 && bd->opp_loss[0][0] == 0 && bd->net[0][0] == -10.0f);
    /* The other seat loses HP. */
    branch_reset(bd);
    fice_branch_note(bd, 0, 0, 0, 0, -7, 0, 0);
    assert(bd->first_loss_frame[0][0] == 0 && bd->loser[0][0] == FICE_BRANCH_LOSER_OPP);
    assert(bd->opp_loss[0][0] == 7 && bd->net[0][0] == 7.0f);
    /* Both on the same frame; a later loss keeps the first frame and label. */
    branch_reset(bd);
    fice_branch_note(bd, 0, 0, 2, -5, -8, 0, 0);
    assert(bd->first_loss_frame[0][0] == 2);
    assert(bd->loser[0][0] == (FICE_BRANCH_LOSER_OWN | FICE_BRANCH_LOSER_OPP));
    assert(bd->net[0][0] == 3.0f);
    fice_branch_note(bd, 0, 0, 4, 0, -3, 0, 0);
    assert(bd->first_loss_frame[0][0] == 2 && bd->loser[0][0] == 3);
    assert(bd->own_loss[0][0] == 5 && bd->opp_loss[0][0] == 11 && bd->net[0][0] == 6.0f);
    /* A round end before the horizon: the terminal frame's HP change is in,
     * and the interval is closed. */
    branch_reset(bd);
    fice_branch_note(bd, 0, 0, 0, 0, 0, 0, 0);
    open = fice_branch_note(bd, 0, 0, 1, 0, -20, 0, 1);
    assert(open == 0 && bd->end_kind[0][0] == FICE_BRANCH_END_ROUND && bd->frames[0][0] == 2);
    assert(bd->first_loss_frame[0][0] == 1 && bd->loser[0][0] == FICE_BRANCH_LOSER_OPP && bd->net[0][0] == 20.0f);
    /* A game end closes it the same way. */
    branch_reset(bd);
    open = fice_branch_note(bd, 0, 0, 5, -4, 0, 1, 0);
    assert(open == 0 && bd->end_kind[0][0] == FICE_BRANCH_END_GAME && bd->loser[0][0] == FICE_BRANCH_LOSER_OWN);
    free(bd);
}

static void branch_rows_checks(FicePolicy *pol, int seat, int rounds, int round_frames, int horizon,
                               int *damaged_out, int *round_end_out) {
    Env env;
    float obs[2][FICE_OBS_SIZE], action[2], reward[2], terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS];
    FiceProbeWs ws;
    FiceProbeBranchDiag *bd = (FiceProbeBranchDiag *)calloc(1, sizeof(*bd));
    FiceProbeDiag *plain = (FiceProbeDiag *)calloc(1, sizeof(*plain));
    const Env *starts[1];
    int cands[FICE_PROBE_K_MAX], ncand = 0, a, k, n;
    unsigned int seed = fice_distil_row_seed(73, 0, 8);
    assert(bd != NULL && plain != NULL);
    memset(&ws, 0, sizeof(ws));
    build_env(&env, obs, action, reward, terminal, mask);
    env.rounds = rounds;
    env.round_frames = round_frames;
    env.game.cfg.rounds = rounds;
    env.game.cfg.round_frames = round_frames;
    env.rng = 11;
    puf_reset(&env);
    env.game.s.f[1].x = env.game.s.f[0].x + 40;
    for (a = 0; a < FICE_NUM_ISSUABLE && ncand < 8; ++a)
        if (env.masks[seat][a]) cands[ncand++] = a;
    starts[0] = &env;
    assert(fice_pdiag_run_list_starts_ex(&ws, &env, starts, 1, pol, pol, seat, seed, 8, 4, horizon,
                                         FICE_TEACHER_MEMORY_RESET, NULL, NULL, 0, 1, cands, ncand,
                                         &bd->base, bd) == 0);
    assert(bd->version == FICE_PROBE_BRANCH_VERSION && bd->size == (int)sizeof(*bd));
    /* The existing record is unchanged by recording: same prefix, same seeds. */
    assert(fice_pdiag_run_list_starts(&ws, &env, starts, 1, pol, pol, seat, seed, 8, 4, horizon,
                                      FICE_TEACHER_MEMORY_RESET, NULL, NULL, 0, 1, cands, ncand,
                                      plain) == 0);
    assert(memcmp(plain, &bd->base, sizeof(*plain)) == 0);
    for (k = 0; k < ncand; ++k) {
        for (n = 0; n < 4; ++n) {
            int first = bd->first_loss_frame[k][n], loser = bd->loser[k][n], end = bd->end_kind[k][n];
            int own = bd->own_loss[k][n], opp = bd->opp_loss[k][n], frames = bd->frames[k][n];
            assert(frames >= 1 && frames <= horizon);
            if (first == FICE_BRANCH_NO_LOSS) assert(loser == 0 && own == 0 && opp == 0);
            else {
                assert(first >= 0 && first < frames && loser >= 1 && loser <= 3);
                assert((own > 0 || opp > 0));
                *damaged_out += 1;
            }
            assert(bd->net[k][n] == (float)(opp - own));
            if (end == FICE_BRANCH_END_HORIZON) {
                assert(frames == horizon);
                assert(bd->net[k][n] == bd->base.returns[k][n]);
            } else {
                assert(end == FICE_BRANCH_END_ROUND || end == FICE_BRANCH_END_GAME);
                assert(frames <= horizon);
                *round_end_out += end == FICE_BRANCH_END_ROUND;
            }
        }
    }
    fice_pdiag_ws_free(&ws);
    free(bd);
    free(plain);
}

static void branch_checks(FicePolicy *pol) {
    int damaged = 0, round_ends = 0, seat;
    branch_fixtures();
    /* One long round, both seats probed. */
    for (seat = 0; seat < 2; ++seat) branch_rows_checks(pol, seat, 1, 180, 32, &damaged, &round_ends);
    assert(round_ends == 0);
    printf("branch rows damaged %d\n", damaged);
    assert(damaged > 0);
    /* A short round: it ends before the 32-frame horizon, and the interval ends with it. */
    round_ends = 0;
    for (seat = 0; seat < 2; ++seat) branch_rows_checks(pol, seat, 2, 8, 32, &damaged, &round_ends);
    assert(round_ends > 0);
}

/* Measured once per invocation; not part of make env-test. */
static void probe_bench(void) {
    Env env;
    float obs[2][FICE_OBS_SIZE], action[2], reward[2], terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS];
    FicePolicy *pol = bench_policy();
    FiceProbeDiag *diag = (FiceProbeDiag *)calloc(1, sizeof(*diag));
    FiceProbeWs ws;
    memset(&ws, 0, sizeof(ws));
    struct timespec t0, t1;
    int extras[1] = {5};
    int rc;
    double ms;
    assert(pol != NULL && diag != NULL);
    build_env(&env, obs, action, reward, terminal, mask);
    env.delay = 8;
    env.rng = 11;
    env.distil_horizon = 64;
    env.distil_q_scale = 40.0f;
    puf_reset(&env);
    env.game.s.f[1].x = env.game.s.f[0].x + 40;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    rc = fice_pdiag_run(&ws, &env, pol, pol, 0, fice_distil_row_seed(73, 0, 8),
                        8, 32, 64, FICE_TEACHER_MEMORY_RESET, NULL, NULL,
                        0, 0, extras, 1, diag);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    ms = (double)(t1.tv_sec - t0.tv_sec) * 1e3
        + (double)(t1.tv_nsec - t0.tv_nsec) / 1e6;
    printf("probe K8 N32 H64 ms %.3f candidates %d rc %d\n", ms, diag->core.k, rc);
    fice_pdiag_ws_free(&ws);
    free(diag);
    fice_policy_free(pol);
}

static int bench_split(void) {
    return fice_distil_info_mean() == 1.0f;
}

/* H 32 timing on the 9.3j state, then the informative fraction at H 16
 * and H 32 over 1000 decision states of one seeded episode. Not part of
 * make env-test. */
static void bench_bonus(void) {
    Env env;
    float obs[2][FICE_OBS_SIZE], action[2], reward[2], terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS];
    float target[FICE_NUM_MACROS];
    double samples[DISTIL_BENCH_N];
    FicePolicy *pol, *opp;
    FiceConfig config;
    struct timespec t0, t1;
    unsigned int rng = 73;
    int i, got = 0, info16 = 0, info32 = 0, guard = 0;
    pol = bench_policy();
    opp = bench_policy();
    fice_distil_write = fice_distil_bonus;
    build_env(&env, obs, action, reward, terminal, mask);
    env.delay = 8;
    env.distil_q_scale = 40.0f;
    env.distil_horizon = 32;
    env.rng = 11;
    puf_reset(&env);
    env.game.s.f[1].x = env.game.s.f[0].x + 40;
    for (i = 0; i < DISTIL_BENCH_N; ++i) {
        clock_gettime(CLOCK_MONOTONIC, &t0);
        fice_distil_bonus(&env, pol, 0, fice_distil_row_seed(73, 0, 8), target);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        samples[i] = (double)(t1.tv_sec - t0.tv_sec) * 1e3
            + (double)(t1.tv_nsec - t0.tv_nsec) / 1e6;
    }
    qsort(samples, DISTIL_BENCH_N, sizeof(samples[0]), cmp_double);
    {
        double median = DISTIL_BENCH_N == 1 ? samples[0]
            : 0.5 * (samples[DISTIL_BENCH_N / 2 - 1] + samples[DISTIL_BENCH_N / 2]);
        printf("distil bonus median %.3f ms (n %d, K %d N %d H 32, spec 3 hidden 256 layers 4, %s)\n",
            median, DISTIL_BENCH_N, FICE_DISTIL_K, FICE_DISTIL_N,
            fice_distil_batch_on ? "batch" : "serial");
        fflush(stdout);
    }

    /* One match, seed 73, delay 8, java round start, both seats the same
     * random init. Seat 0 is searched at each of the first 1000 decisions. */
    env.rounds = 40;
    env.round_frames = 3600;
    env.action_repeat = 4;
    env.delay = 8;
    env.java_round_start = 1;
    env.rng = 73;
    env.distil_q_scale = 40.0f;
    fice_config_default(&config);
    config.rounds = env.rounds;
    config.round_frames = env.round_frames;
    fice_init(&env.game, &config, &env.chars[0], &env.chars[1]);
    puf_reset(&env);
    while (got < DISTIL_BENCH_N && !env.boundary_reached && guard < 400000) {
        int decision = env.action_repeat > 0 && env.decision_tick % env.action_repeat == 0;
        guard++;
        if (decision) {
            unsigned int seed = fice_distil_row_seed(73, 0, (unsigned int)got + 1);
            env.distil_horizon = 16;
            fice_distil_info_reset();
            fice_distil_bonus(&env, pol, 0, seed, target);
            if (bench_split()) info16++;
            env.distil_horizon = 32;
            fice_distil_info_reset();
            fice_distil_bonus(&env, pol, 0, seed, target);
            if (bench_split()) info32++;
            got++;
            if (got % 50 == 0) {
                printf("distil states %d info16 %d info32 %d\n", got, info16, info32);
                fflush(stdout);
            }
            action[0] = (float)fice_policy_act(pol, obs[0], env.masks[0], &rng);
            action[1] = (float)fice_policy_act(opp, obs[1], env.masks[1], &rng);
        }
        puf_step(&env);
    }
    printf("distil informative H16 %.4f H32 %.4f (n %d, seed 73, delay 8, "
           "rounds 40, K %d N %d, %s)\n",
        got > 0 ? (double)info16 / (double)got : 0.0,
        got > 0 ? (double)info32 / (double)got : 0.0,
        got, FICE_DISTIL_K, FICE_DISTIL_N,
        fice_distil_batch_on ? "batch" : "serial");
    fice_policy_free(pol);
    fice_policy_free(opp);
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "--probe-bench") == 0) {
        probe_bench();
        return 0;
    }
    if (argc > 1 && strcmp(argv[1], "--bench") == 0) {
        int a;
        fice_distil_batch_on = 1;
        for (a = 2; a < argc; ++a)
            if (strcmp(argv[a], "--serial") == 0) fice_distil_batch_on = 0;
        bench_bonus();
        return 0;
    }
    {
    Env env, twin;
    float obs[2][FICE_OBS_SIZE], action[2], reward[2], terminal[2];
    float twin_obs[2][FICE_OBS_SIZE], twin_action[2], twin_reward[2], twin_terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS], twin_mask[2][FICE_NUM_MACROS];
    float target[2][FICE_NUM_MACROS], again[FICE_NUM_MACROS], flag[2];
    unsigned char state_before[4096], state_after[4096];
    FicePolicy *pol;
    unsigned int rng_before;
    int hp0, hp1, step, seat, decisions;
    size_t nstate;

    boundary_copy_runs_horizon();

    /* Task 9.3j. The scale is a divisor. 40 and 80 differ by 2, and a
     * coef of 0 does not log mean |b|. */
    assert(fice_distil_log_b(0.0f) == 0);
    assert(fice_distil_log_b(-1.0f) == 0);
    assert(fice_distil_log_b(0.5f) == 1);
    {
        float at_40 = fice_distil_q_term(40.0f, 0.0f, 40.0f);
        float at_80 = fice_distil_q_term(40.0f, 0.0f, 80.0f);
        assert(at_40 == at_80 * 2.0f);
        assert(fice_distil_q_scale_of(NULL) == 40.0f);
    }

    /* Task 9.3k. 0 and 65 are refused at trainer start. The env's 0 is
     * the old 16-frame horizon, so a zeroed Env searches as before.
     * Coef 0 uses the same log gate, so distil_informative is absent too. */
    assert(fice_distil_horizon_valid(0) == 0);
    assert(fice_distil_horizon_valid(65) == 0);
    assert(fice_distil_horizon_valid(-1) == 0);
    assert(fice_distil_horizon_valid(1) == 1);
    assert(fice_distil_horizon_valid(16) == 1);
    assert(fice_distil_horizon_valid(64) == 1);
    assert(fice_distil_horizon_of(NULL) == FICE_DISTIL_H);
    assert(FICE_DISTIL_H == 16);
    assert(fice_distil_log_b(0.0f) == 0);

    assert(fice_distil_row_seed(1, 0, 1) == fice_distil_row_seed(1, 0, 1));
    assert(fice_distil_row_seed(1, 0, 1) != fice_distil_row_seed(1, 0, 2));
    assert(fice_distil_row_seed(1, 0, 1) != fice_distil_row_seed(1, 1, 1));
    assert(fice_distil_row_seed(1, 0, 8) != fice_distil_row_seed(2, 0, 8));

    pol = fice_policy_blank(FICE_OBS_V3_SIZE, 8, 1, 3, 0);
    assert(pol);
    fill_weights(pol);
    fice_distil_write = fice_distil_bonus;

    build_env(&env, obs, action, reward, terminal, mask);
    env.distil_every = 1;
    env.distil_policy = pol;
    env.distil_seed0 = 73;
    env.distil_target[0] = target[0];
    env.distil_target[1] = target[1];
    env.distil_flag[0] = &flag[0];
    env.distil_flag[1] = &flag[1];
    rng_before = env.rng = 99;
    puf_reset(&env);
    hp0 = env.game.s.f[0].hp;
    hp1 = env.game.s.f[1].hp;
    assert(flag[0] == 1.0f && flag[1] == 1.0f);
    assert(bonus_ok(target[0], env.masks[0]));
    assert(bonus_ok(target[1], env.masks[1]));
    compose_checks(target[0], env.masks[0]);
    assert(env.rng == rng_before);
    assert(env.game.s.f[0].hp == hp0 && env.game.s.f[1].hp == hp1);

    nstate = fice_policy_state_size(pol);
    assert(nstate < sizeof(state_before));
    fice_policy_state_save(pol, state_before);
    fice_distil_bonus(&env, pol, 0, fice_distil_row_seed(73, 0, 1), again);
    fice_policy_state_save(pol, state_after);
    assert(memcmp(state_before, state_after, nstate) == 0);
    assert(memcmp(target[0], again, sizeof(again)) == 0);
    assert(env.rng == rng_before);
    assert(env.game.s.f[0].hp == hp0 && env.game.s.f[1].hp == hp1);
    /* Task 9.3n. The interval counters move with a search and reset on read.
     * The cumulative informative mean is a different counter and stays. */
    {
        long iv_searches = 0, iv_short = 0, iv_hp = 0, iv_rows = 0;
        float info_kept = fice_distil_info_mean();
        fice_distil_interval_take(&iv_searches, &iv_short, &iv_hp, &iv_rows);
        assert(iv_searches >= 1);
        assert(iv_short >= 0 && iv_short <= iv_searches);
        assert(iv_rows >= 0 && iv_hp >= 0 && iv_hp <= iv_rows);
        assert(fice_distil_info_mean() == info_kept);
        fice_distil_interval_take(&iv_searches, &iv_short, &iv_hp, &iv_rows);
        assert(iv_searches == 0 && iv_short == 0 && iv_hp == 0 && iv_rows == 0);
    }

    diag_checks(&env, pol);
    probe_checks(&env, pol);
    branch_checks(pol);

    /* every 8: decisions 1..7 are unflagged, 8 is flagged. */
    env.distil_every = 8;
    env.distil_decisions[0] = 0;
    env.distil_decisions[1] = 0;
    puf_reset(&env);
    decisions = 1;
    assert(flag[0] == 0.0f);
    for (step = 0; decisions < 8; ++step) {
        assert(step < 64);
        action[0] = 0;
        action[1] = 0;
        puf_step(&env);
        if (env.decision_tick % env.action_repeat == 0) {
            decisions++;
            if (decisions < 8) assert(flag[0] == 0.0f && flag[1] == 0.0f);
        } else {
            assert(flag[0] == 0.0f && flag[1] == 0.0f);
        }
    }
    assert(decisions == 8);
    assert(flag[0] == 1.0f && flag[1] == 1.0f);
    assert(bonus_ok(target[0], env.masks[0]));
    assert(bonus_ok(target[1], env.masks[1]));

    /* Task 9.3h. Training delay 8, fighters in reach. At H 2 no key has
     * reached the game, so every candidate scores the same; at H 16 they
     * do not. */
    {
        float s2[FICE_NUM_MACROS], s16[FICE_NUM_MACROS];
        int a, first = -1, differ = 0;
        build_env(&env, obs, action, reward, terminal, mask);
        env.delay = 8;
        env.rng = 11;
        puf_reset(&env);
        env.game.s.f[1].x = env.game.s.f[0].x + 40;
        candidate_scores(&env, pol, 2, s2);
        candidate_scores(&env, pol, 16, s16);
        for (a = 0; a < FICE_NUM_ISSUABLE; ++a) {
            if (!env.masks[0][a]) continue;
            if (first < 0) { first = a; continue; }
            assert(s2[a] == s2[first]);
            if (s16[a] != s16[first]) differ = 1;
        }
        assert(first >= 0 && differ);
    }

    /* Task 9.3k. Horizon 16 is the old constant, bit for bit. At the same
     * delay-8 reach state, H 32 separates candidates at least as often. */
    {
        float b0[FICE_NUM_MACROS], b16[FICE_NUM_MACROS];
        float s16[FICE_NUM_MACROS], s32[FICE_NUM_MACROS], sconst[FICE_NUM_MACROS];
        int a, nleg = 0, d16 = 0, d32 = 0, first = -1;
        build_env(&env, obs, action, reward, terminal, mask);
        env.delay = 8;
        env.rng = 11;
        puf_reset(&env);
        env.game.s.f[1].x = env.game.s.f[0].x + 40;
        env.distil_horizon = 0;
        fice_distil_bonus(&env, pol, 0, fice_distil_row_seed(73, 0, 8), b0);
        env.distil_horizon = 16;
        fice_distil_bonus(&env, pol, 0, fice_distil_row_seed(73, 0, 8), b16);
        assert(memcmp(b0, b16, sizeof(b0)) == 0);
        assert(fice_distil_horizon_of(&env) == FICE_DISTIL_H);
        candidate_scores(&env, pol, FICE_DISTIL_H, sconst);
        candidate_scores(&env, pol, 16, s16);
        candidate_scores(&env, pol, 32, s32);
        assert(memcmp(sconst, s16, sizeof(sconst)) == 0);
        for (a = 0; a < FICE_NUM_ISSUABLE; ++a) {
            if (!env.masks[0][a]) continue;
            if (first < 0) { first = a; nleg++; continue; }
            nleg++;
            if (s16[a] != s16[first]) d16++;
            if (s32[a] != s32[first]) d32++;
        }
        assert(nleg > 1);
        assert(d32 >= d16);
        env.distil_horizon = 16;
        fice_distil_info_reset();
        fice_distil_bonus(&env, pol, 0, fice_distil_row_seed(73, 0, 8), b16);
        {
            float info16 = fice_distil_info_mean();
            env.distil_horizon = 32;
            fice_distil_info_reset();
            fice_distil_bonus(&env, pol, 0, fice_distil_row_seed(73, 0, 8), b0);
            assert(fice_distil_info_mean() >= info16);
        }
    }

    /* Task 9.3l. The lockstep rollouts use each row's own mix seed, so b
     * matches the one-at-a-time search. Bitwise when the dots match, and
     * within 1e-5 otherwise. The informative flag matches too. */
    {
        float serial_b[FICE_NUM_MACROS], batch_b[FICE_NUM_MACROS];
        FiceDistilDiag diag_serial, diag_batch;
        int i, n, k, bitwise, split_serial, split_batch;
        build_env(&env, obs, action, reward, terminal, mask);
        env.delay = 8;
        env.rng = 11;
        puf_reset(&env);
        env.game.s.f[1].x = env.game.s.f[0].x + 40;
        env.distil_horizon = 16;
        fice_distil_batch_on = 0;
        fice_distil_info_reset();
        assert(fice_distil_diag_bind(&diag_serial, sizeof(diag_serial)) == 0);
        fice_distil_bonus(&env, pol, 0, fice_distil_row_seed(73, 0, 8), serial_b);
        split_serial = fice_distil_info_mean() == 1.0f;
        fice_distil_batch_on = 1;
        fice_distil_info_reset();
        assert(fice_distil_diag_bind(&diag_batch, sizeof(diag_batch)) == 0);
        fice_distil_bonus(&env, pol, 0, fice_distil_row_seed(73, 0, 8), batch_b);
        split_batch = fice_distil_info_mean() == 1.0f;
        assert(split_serial == split_batch);
        /* Task 10.2a. The record of the scalar rollout agrees with the
         * lockstep one field by field, up to the same kernel tolerance. */
        assert(diag_serial.core.k == diag_batch.core.k);
        assert(diag_serial.core.n == diag_batch.core.n);
        assert(diag_serial.core.horizon == diag_batch.core.horizon);
        assert(diag_serial.core.seed == diag_batch.core.seed);
        assert(diag_serial.core.initial_memory == diag_batch.core.initial_memory);
        assert(diag_serial.core.informative == diag_batch.core.informative);
        assert(diag_serial.core.chosen_action == diag_batch.core.chosen_action);
        assert(diag_serial.core.chosen_index == diag_batch.core.chosen_index);
        for (k = 0; k < diag_serial.core.k; ++k) {
            assert(diag_serial.candidate[k] == diag_batch.candidate[k]);
            assert(fabsf(diag_serial.prior[k] - diag_batch.prior[k]) <= 1e-5f);
            assert(fabsf(diag_serial.q[k] - diag_batch.q[k]) <= 1e-5f);
            for (n = 0; n < diag_serial.core.n; ++n)
                assert(fabsf(diag_serial.returns[k][n] - diag_batch.returns[k][n]) <= 1e-5f);
        }
        assert(fabsf(diag_serial.core.qbar - diag_batch.core.qbar) <= 1e-5f);
        fice_distil_diag_bind(NULL, 0);
        bitwise = memcmp(serial_b, batch_b, sizeof(serial_b)) == 0;
        if (!bitwise) {
            for (i = 0; i < FICE_NUM_ISSUABLE; ++i) {
                if (!env.masks[0][i]) {
                    assert(serial_b[i] == FICE_DISTIL_MASKED && batch_b[i] == FICE_DISTIL_MASKED);
                    continue;
                }
                assert(fabsf(serial_b[i] - batch_b[i]) <= 1e-5f);
            }
        }
    }

    /* The same search at two scales. b moves by the ratio of the scales.
     * Masked entries stay the sentinel and unsearched legal entries stay 0. */
    {
        float b40[FICE_NUM_MACROS], b80[FICE_NUM_MACROS];
        int i, moved = 0;
        build_env(&env, obs, action, reward, terminal, mask);
        env.delay = 8;
        env.rng = 11;
        puf_reset(&env);
        env.game.s.f[1].x = env.game.s.f[0].x + 40;
        env.distil_q_scale = 40.0f;
        fice_distil_b_reset();
        fice_distil_bonus(&env, pol, 0, fice_distil_row_seed(73, 0, 8), b40);
        env.distil_q_scale = 80.0f;
        fice_distil_bonus(&env, pol, 0, fice_distil_row_seed(73, 0, 8), b80);
        for (i = 0; i < FICE_NUM_ISSUABLE; ++i) {
            if (!env.masks[0][i]) {
                assert(b40[i] == FICE_DISTIL_MASKED && b80[i] == FICE_DISTIL_MASKED);
                continue;
            }
            assert(b40[i] == b80[i] * 2.0f);
            if (b40[i] != 0.0f) moved = 1;
        }
        assert(moved);
        assert(fice_distil_b_mean() > 0.0f);
    }

    /* No teacher: the observation matches an env that never had one. */
    build_env(&env, obs, action, reward, terminal, mask);
    build_env(&twin, twin_obs, twin_action, twin_reward, twin_terminal, twin_mask);
    env.rng = twin.rng = 7;
    puf_reset(&env);
    puf_reset(&twin);
    for (step = 0; step < 12; ++step) {
        action[0] = twin_action[0] = 0;
        action[1] = twin_action[1] = 0;
        puf_step(&env);
        puf_step(&twin);
        assert(memcmp(obs, twin_obs, sizeof(obs)) == 0);
        assert(memcmp(mask, twin_mask, sizeof(mask)) == 0);
        assert(env.rng == twin.rng);
    }
    for (seat = 0; seat < 2; ++seat) assert(env.distil_decisions[seat] == 0);

    fice_policy_free(pol);
    printf("distil self-test ok\n");
    return 0;
    }
}
