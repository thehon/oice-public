/* Task 9.3n / 9.3o. The trainer's path is fice_distil_maybe, called from
 * puf_step after the new observation is written. The bench is
 * fice_distil_bonus on that same env, seat, and seed. Synthetic
 * weights both times. Self-play informative fractions stay within 0.05.
 * The walk continues past episode ends and leaves boundary_reached set,
 * which is how the trainer leaves a finished episode. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "fice.h"
#include "fice_distil_impl.h"

enum { PATH_N = 8, PATH_AFTER = 12, PATH_ENDS = 2, PATH_ROUND = 240 };

static FicePolicy *sin_policy(void) {
    int n = fice_policy_weight_count(FICE_OBS_V3_SIZE, 256, 4, 0);
    FicePolicy *pol = fice_policy_blank(FICE_OBS_V3_SIZE, 256, 4, 3, 0);
    float *w = (float *)malloc((size_t)n * sizeof(float));
    int i;
    if (pol == NULL || w == NULL) {
        free(w);
        fice_policy_free(pol);
        return NULL;
    }
    for (i = 0; i < n; ++i)
        w[i] = sinf((float)(i % 997) * 0.17f) * 0.05f;
    fice_policy_copy_weights(pol, w, n);
    free(w);
    return pol;
}

static void kwargs_s30(Dict *kwargs) {
    dict_set(kwargs, "num_agents", 2);
    dict_set(kwargs, "num_bots", 0);
    dict_set(kwargs, "bot_policy", 0);
    dict_set(kwargs, "rounds", 1);
    dict_set(kwargs, "round_frames", 3600);
    dict_set(kwargs, "max_hp", 400);
    dict_set(kwargs, "delay", 8);
    dict_set(kwargs, "action_repeat", 4);
    dict_set(kwargs, "hp_shaping", 1.0);
    dict_set(kwargs, "seed", 73);
    dict_set(kwargs, "gas_frames", 0);
    dict_set(kwargs, "decision_mask", 0);
    dict_set(kwargs, "obs_spec", 3);
    dict_set(kwargs, "java_round_start", 1);
    dict_set(kwargs, "distil_every", 8);
    dict_set_str(kwargs, "char_p1", "ZEN");
    dict_set_str(kwargs, "char_p2", "ZEN");
}

static void attach(Env *env, float obs[2][FICE_OBS_SIZE], float action[2],
                   float reward[2], float terminal[2],
                   unsigned char mask[2][FICE_NUM_MACROS],
                   float target[2][FICE_NUM_MACROS], float flag[2],
                   int learner) {
    int s;
    for (s = 0; s < 2; ++s) {
        env->agents[s].observations = obs[s];
        env->agents[s].actions = &action[s];
        env->agents[s].rewards = &reward[s];
        env->agents[s].terminals = &terminal[s];
        env->agents[s].action_mask = mask[s];
        env->distil_target[s] = NULL;
        env->distil_flag[s] = NULL;
    }
    env->distil_target[learner] = target[learner];
    env->distil_flag[learner] = &flag[learner];
    env->distil_horizon = 32;
    env->distil_q_scale = 40.0f;
}

static void act_both(Env *env, FicePolicy *actor, FicePolicy *opp,
                     float action[2], unsigned int *rng) {
    int s;
    if (env->action_repeat < 1) return;
    if (env->decision_tick % env->action_repeat != 0) return;
    for (s = 0; s < env->num_agents && s < 2; ++s) {
        FicePolicy *who = s == 0 ? actor : opp;
        action[s] = (float)fice_policy_act(who, env->agents[s].observations,
                                           env->masks[s], rng);
    }
}

/* maybe already wrote b. bonus scores the same state. 0, or -1. */
static int pair_search(Env *env, FicePolicy *teacher, int learner,
                       float target[2][FICE_NUM_MACROS], float *bench_b,
                       int *path_split) {
    unsigned int seed = fice_distil_row_seed(env->distil_seed0, learner,
                                             env->distil_decisions[learner]);
    int bench_split;
    if (fice_distil_info_n != 1) {
        fprintf(stderr, "distil path self%d search did not record\n", learner);
        return -1;
    }
    *path_split = fice_distil_info_mean() == 1.0f;
    fice_distil_info_reset();
    fice_distil_bonus(env, teacher, learner, seed, bench_b);
    if (fice_distil_info_n != 1) {
        fprintf(stderr, "distil path self%d bench did not record\n", learner);
        return -1;
    }
    bench_split = fice_distil_info_mean() == 1.0f;
    if (memcmp(target[learner], bench_b, (size_t)FICE_NUM_ISSUABLE * sizeof(float)) != 0
        || *path_split != bench_split) {
        fprintf(stderr, "distil path self%d diverged\n", learner);
        return -1;
    }
    return 0;
}

/* One self-play seat, stopped before the episode ends. Returns the number
 * of paired searches, or -1. */
static int walk_seat(FicePolicy *actor, FicePolicy *opp, FicePolicy *teacher,
                     int learner) {
    Dict kwargs = {0};
    Env env = {0};
    float obs[2][FICE_OBS_SIZE];
    float action[2] = {0, 0}, reward[2] = {0, 0}, terminal[2] = {0, 0};
    unsigned char mask[2][FICE_NUM_MACROS];
    float target[2][FICE_NUM_MACROS];
    float bench_b[FICE_NUM_MACROS];
    float flag[2] = {0, 0};
    unsigned int rng = 73;
    int got = 0, guard = 0, path_info = 0, bench_info = 0;
    kwargs_s30(&kwargs);
    env.rng = 1;
    puf_init(&env, &kwargs);
    attach(&env, obs, action, reward, terminal, mask, target, flag, learner);
    env.distil_policy = teacher;
    fice_distil_write = fice_distil_bonus;
    puf_reset(&env);
    while (got < PATH_N && !env.boundary_reached && guard < 200000) {
        int path_split = 0;
        guard++;
        fice_distil_info_reset();
        act_both(&env, actor, opp, action, &rng);
        puf_step(&env);
        if (flag[learner] != 1.0f) continue;
        if (pair_search(&env, teacher, learner, target, bench_b, &path_split) != 0) {
            puf_close(&env);
            dict_clear(&kwargs);
            return -1;
        }
        if (path_split) path_info++;
        bench_info += path_split;
        got++;
    }
    puf_close(&env);
    dict_clear(&kwargs);
    if (got < PATH_N) {
        fprintf(stderr, "distil path self%d got %d searches\n", learner, got);
        return -1;
    }
    {
        double path_f = (double)path_info / (double)got;
        double bench_f = (double)bench_info / (double)got;
        double gap = path_f - bench_f;
        if (gap < 0.0) gap = -gap;
        printf("distil path self%d informative %.4f bench %.4f n %d\n",
            learner, path_f, bench_f, got);
        if (gap >= 0.05) return -1;
    }
    return got;
}

/* Past the first episode the trainer leaves boundary_reached set and does
 * not call puf_reset. Returns paired searches, or -1. */
static int walk_episodes(FicePolicy *actor, FicePolicy *opp, FicePolicy *teacher,
                         int learner) {
    Dict kwargs = {0};
    Env env = {0};
    float obs[2][FICE_OBS_SIZE];
    float action[2] = {0, 0}, reward[2] = {0, 0}, terminal[2] = {0, 0};
    unsigned char mask[2][FICE_NUM_MACROS];
    float target[2][FICE_NUM_MACROS];
    float bench_b[FICE_NUM_MACROS];
    float flag[2] = {0, 0};
    unsigned int rng = 73;
    long searches = 0, nk_short = 0, hp_moved = 0, rollouts = 0;
    int got = 0, guard = 0, ends = 0, after = 0, after_info = 0;
    kwargs_s30(&kwargs);
    dict_set(&kwargs, "round_frames", PATH_ROUND);
    env.rng = 1;
    puf_init(&env, &kwargs);
    attach(&env, obs, action, reward, terminal, mask, target, flag, learner);
    env.distil_policy = teacher;
    fice_distil_write = fice_distil_bonus;
    puf_reset(&env);
    while ((ends < PATH_ENDS || after < PATH_AFTER) && guard < 200000) {
        int path_split = 0;
        int ended = 0;
        guard++;
        fice_distil_info_reset();
        act_both(&env, actor, opp, action, &rng);
        puf_step(&env);
        if (flag[learner] == 1.0f) {
            if (pair_search(&env, teacher, learner, target, bench_b, &path_split) != 0) {
                puf_close(&env);
                dict_clear(&kwargs);
                return -1;
            }
            got++;
        }
        if (env.agents[learner].terminals[0] == 1.0f) {
            ends++;
            ended = 1;
            if (ends == 1)
                fice_distil_interval_take(&searches, &nk_short, &hp_moved, &rollouts);
        }
        if (ends >= 1 && env.boundary_reached != 1) {
            fprintf(stderr, "distil path cleared boundary_reached\n");
            puf_close(&env);
            dict_clear(&kwargs);
            return -1;
        }
        if (flag[learner] == 1.0f && ends >= 1 && !(ends == 1 && ended)) {
            after++;
            if (path_split) after_info++;
        }
    }
    puf_close(&env);
    dict_clear(&kwargs);
    fice_distil_interval_take(&searches, &nk_short, &hp_moved, &rollouts);
    printf("distil path episodes ends %d after %d informative %d hp_moved %ld\n",
        ends, after, after_info, hp_moved);
    if (ends < PATH_ENDS || after < PATH_AFTER || after_info < 1 || hp_moved <= 0
        || searches != (long)after * 2 || hp_moved > rollouts) {
        fprintf(stderr, "distil path episodes searches %ld rollouts %ld\n",
            searches, rollouts);
        return -1;
    }
    return got;
}

/* Three full rounds, the reviewer's per-episode split. --episodes only. */
static int episode_diag(void) {
    Dict kwargs = {0};
    Env env = {0};
    float obs[2][FICE_OBS_SIZE];
    float action[2] = {0, 0}, reward[2] = {0, 0}, terminal[2] = {0, 0};
    unsigned char mask[2][FICE_NUM_MACROS];
    float target[2][FICE_NUM_MACROS];
    float flag[2] = {0, 0};
    FicePolicy *actor, *opp, *teacher;
    unsigned int rng = 73;
    int ep_n[3] = {0, 0, 0};
    int ep_info[3] = {0, 0, 0};
    int guard = 0, ep;
    if (chdir("third_party/PufferLib") != 0) return 1;
    actor = sin_policy();
    opp = sin_policy();
    teacher = sin_policy();
    if (actor == NULL || opp == NULL || teacher == NULL) return 1;
    kwargs_s30(&kwargs);
    env.rng = 1;
    puf_init(&env, &kwargs);
    attach(&env, obs, action, reward, terminal, mask, target, flag, 0);
    env.distil_policy = teacher;
    fice_distil_write = fice_distil_bonus;
    puf_reset(&env);
    while (env.log.n < 3.0f && guard < 500000) {
        guard++;
        fice_distil_info_reset();
        act_both(&env, actor, opp, action, &rng);
        puf_step(&env);
        ep = (int)env.log.n;
        if (flag[0] != 1.0f || ep < 0 || ep >= 3) continue;
        ep_n[ep]++;
        if (fice_distil_info_n == 1 && fice_distil_info_mean() == 1.0f) ep_info[ep]++;
    }
    for (ep = 0; ep < 3; ++ep) {
        printf("episode %d n %d informative %.4f\n", ep, ep_n[ep],
            ep_n[ep] > 0 ? (double)ep_info[ep] / (double)ep_n[ep] : 0.0);
    }
    puf_close(&env);
    dict_clear(&kwargs);
    fice_policy_free(actor);
    fice_policy_free(opp);
    fice_policy_free(teacher);
    return env.log.n >= 3.0f ? 0 : 1;
}

int main(int argc, char **argv) {
    FicePolicy *actor, *opp, *teacher;
    long searches = 0, nk_short = 0, hp_moved = 0, rollouts = 0;
    int n0, n1;
    if (argc > 1 && strcmp(argv[1], "--episodes") == 0) return episode_diag();
    if (chdir("third_party/PufferLib") != 0) {
        fprintf(stderr, "chdir third_party/PufferLib failed\n");
        return 1;
    }
    actor = sin_policy();
    opp = sin_policy();
    teacher = sin_policy();
    if (actor == NULL || opp == NULL || teacher == NULL) return 1;
    n0 = walk_episodes(actor, opp, teacher, 0);
    fice_distil_interval_take(&searches, &nk_short, &hp_moved, &rollouts);
    n1 = walk_seat(opp, actor, teacher, 1);
    fice_distil_interval_take(&searches, &nk_short, &hp_moved, &rollouts);
    fice_policy_free(actor);
    fice_policy_free(opp);
    fice_policy_free(teacher);
    if (n0 < 0 || n1 < 0) return 1;
    if (searches != (long)n1 * 2 || nk_short < 0 || nk_short > searches
        || hp_moved < 0 || hp_moved > rollouts
        || (nk_short == 0 && rollouts != searches * (long)FICE_DISTIL_ROWS)) {
        fprintf(stderr, "distil path interval searches %ld nk %ld rollouts %ld hp %ld\n",
            searches, nk_short, rollouts, hp_moved);
        return 1;
    }
    printf("distil path interval searches %ld nk_short %.4f hp_moved %.4f\n",
        searches,
        (double)nk_short / (double)searches,
        (double)hp_moved / (double)rollouts);
    printf("distil path ok\n");
    return 0;
}
