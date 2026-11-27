/* F7 Task 13. Two checks.
 *
 * 1. env_eval's external fice_bot_act and the wrapper's internal bot, given
 *    the same seed and the same policy action stream, produce the same
 *    episode. Every current id, both seats. They agree -- including rung 8. The box
 *    ladder's 0.000 against rung 8 was not a second bot.
 *
 * 2. The ladder's old estimator (stop at the first M games out of K parallel
 *    envs) does not agree with the mean of every env's first episode, on
 *    rung 8. Short games against FICE_BOT_STRIKE are losses. one_episode
 *    keeps each env at exactly one completed game, which is the mean in (1).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fice.h"

/* Each call replaces the character tables without freeing the previous
 * ones. The binary is short-lived. make wrapper-diff sets
 * ASAN_OPTIONS=detect_leaks=0 for that reason (prfeedback N). */
static void load_chars(Env *env) {
    char error[256];
    const char *dir = "third_party/FightingICE7.1/data/characters";
    if (fice_load_char(dir, "ZEN", &env->chars[0], error, (int)sizeof(error)) != 0 ||
        fice_load_char(dir, "ZEN", &env->chars[1], error, (int)sizeof(error)) != 0) {
        fprintf(stderr, "%s\n", error);
        exit(1);
    }
}

static void init_game(Env *env, int rounds, int round_frames) {
    FiceConfig config;
    fice_config_default(&config);
    config.rounds = rounds;
    config.round_frames = round_frames;
    env->rounds = rounds;
    env->round_frames = round_frames;
    env->delay = FICE_DELAY;
    env->action_repeat = 4;
    fice_init(&env->game, &config, &env->chars[0], &env->chars[1]);
}

static int legal(unsigned int *rng, const unsigned char *mask) {
    return fice_bot_act(FICE_BOT_RANDOM, NULL, 0, mask, rng);
}

/* External driver: both seats are agents; this file calls fice_bot_act.
 * Internal driver: num_agents==1, the wrapper calls fice_bot_act. */
static int agree(int bot, int seat, int episodes) {
    int mismatches = 0;
    for (int ep = 0; ep < episodes; ++ep) {
        Env ext, inn;
        float eobs[2][FICE_OBS_SIZE] = {{0}}, eact[2] = {0}, erew[2] = {0}, eterm[2] = {0};
        unsigned char emask[2][FICE_NUM_MACROS] = {{0}};
        float iobs[FICE_OBS_SIZE] = {0}, iact = 0, irew = 0, iterm = 0;
        unsigned char imask[FICE_NUM_MACROS] = {0};
        unsigned int prng_e = 0xA000u + (unsigned)bot * 1000u + (unsigned)seat * 50u + (unsigned)ep;
        unsigned int prng_i = prng_e;
        unsigned int seed = 1u + (unsigned)bot * 17u + (unsigned)seat * 3u + (unsigned)ep;
        int opponent = 1 - seat;
        memset(&ext, 0, sizeof(ext));
        memset(&inn, 0, sizeof(inn));
        for (int p = 0; p < 2; ++p) {
            ext.agents[p].observations = eobs[p];
            ext.agents[p].actions = &eact[p];
            ext.agents[p].rewards = &erew[p];
            ext.agents[p].terminals = &eterm[p];
            ext.agents[p].action_mask = emask[p];
        }
        inn.agents[0].observations = iobs;
        inn.agents[0].actions = &iact;
        inn.agents[0].rewards = &irew;
        inn.agents[0].terminals = &iterm;
        inn.agents[0].action_mask = imask;
        ext.num_agents = 2;
        ext.num_bots = 0;
        ext.bot_seat = -1;
        puf_set_policy_seat(&ext, seat);
        ext.rng = seed;
        inn.num_agents = 1;
        inn.num_bots = 1;
        inn.bot_policy = bot;
        puf_set_policy_seat(&inn, seat);
        inn.rng = seed;
        load_chars(&ext);
        load_chars(&inn);
        init_game(&ext, 1, 3600);
        init_game(&inn, 1, 3600);
        puf_reset(&ext);
        puf_reset(&inn);
        int steps = 0;
        int action_mismatch = 0;
        while (!ext.boundary_reached && !inn.boundary_reached && steps < 20000) {
            if (ext.tick % 4 == 0) {
                int pe = legal(&prng_e, ext.masks[seat]);
                int pi = legal(&prng_i, inn.masks[seat]);
                eact[seat] = (float)pe;
                iact = (float)pi;
                eact[opponent] = (float)fice_bot_act_state(
                    bot, fice_env_view(&ext), opponent, ext.masks[opponent], &ext.rng,
                    &ext.bot_state[opponent]);
            }
            int tick = ext.tick;
            puf_step(&ext);
            puf_step(&inn);
            if (tick % 4 == 0 && ext.latched_action[opponent] != inn.latched_action[opponent]) action_mismatch++;
            steps++;
        }
        /* Task 20: both drivers index the five counters by policy_seat, so
         * they agree at seat 1 too. W/M (perf, hp) are unchanged by that. */
        int metrics = ext.log.entropy_in_range != inn.log.entropy_in_range ||
            ext.log.attacks_into_block != inn.log.attacks_into_block ||
            ext.log.fireballs_per_round != inn.log.fireballs_per_round ||
            ext.log.time_cornered != inn.log.time_cornered ||
            ext.log.attacks_landed_per_round != inn.log.attacks_landed_per_round;
        /* prfeedback M1. perf is score0. The reward is the policy's seat. */
        float want = seat == 0 ? ext.log.perf : 1.0f - ext.log.perf;
        int reward_bad = erew[seat] != want || irew != want;
        if (action_mismatch || metrics || reward_bad || ext.log.perf != inn.log.perf ||
            ext.last_hp_diff_sum != inn.last_hp_diff_sum ||
            ext.boundary_reached != inn.boundary_reached) {
            if (mismatches < 3) {
                fprintf(stderr,
                    "mismatch bot=%d seat=%d ep=%d actions=%d perf %.3f/%.3f "
                    "rew %.3f/%.3f want %.3f hp %.1f/%.1f landed %.3f/%.3f\n",
                    bot, seat, ep, action_mismatch, ext.log.perf, inn.log.perf,
                    erew[seat], irew, want, ext.last_hp_diff_sum, inn.last_hp_diff_sum,
                    ext.log.attacks_landed_per_round, inn.log.attacks_landed_per_round);
            }
            mismatches++;
        }
    }
    printf("agree bot=%d seat=%d episodes=%d mismatches=%d\n", bot, seat, episodes, mismatches);
    return mismatches;
}

static int bias(int bot, int k, int m) {
    if (k < 1 || m < 1 || m > k || k > 64) {
        fprintf(stderr, "bias k=%d m=%d out of range (need 1 <= m <= k <= 64)\n", k, m);
        return 1;
    }
    Env *envs = calloc((size_t)k, sizeof(Env));
    float *obs = calloc((size_t)k * FICE_OBS_SIZE, sizeof(float));
    float *act = calloc((size_t)k, sizeof(float));
    float *rew = calloc((size_t)k, sizeof(float));
    float *term = calloc((size_t)k, sizeof(float));
    unsigned char *mask = calloc((size_t)k * FICE_NUM_MACROS, 1);
    unsigned int *rng = calloc((size_t)k, sizeof(unsigned int));
    int *len = calloc((size_t)k, sizeof(int));
    int *win = calloc((size_t)k, sizeof(int));
    int *done = calloc((size_t)k, sizeof(int));
    int finished = 0;
    for (int i = 0; i < k; ++i) {
        envs[i].agents[0].observations = obs + (size_t)i * FICE_OBS_SIZE;
        envs[i].agents[0].actions = &act[i];
        envs[i].agents[0].rewards = &rew[i];
        envs[i].agents[0].terminals = &term[i];
        envs[i].agents[0].action_mask = mask + (size_t)i * FICE_NUM_MACROS;
        envs[i].num_agents = 1;
        envs[i].num_bots = 1;
        envs[i].bot_policy = bot;
        envs[i].rng = 1u + (unsigned)i * 13u + (unsigned)bot * 100u;
        rng[i] = 0xB000u + (unsigned)i * 9u;
        load_chars(&envs[i]);
        init_game(&envs[i], 1, 3600);
        puf_reset(&envs[i]);
    }
    for (int step = 0; finished < k && step < 20000; ++step) {
        for (int i = 0; i < k; ++i) {
            if (done[i]) continue;
            if (envs[i].tick % 4 == 0) act[i] = (float)legal(&rng[i], envs[i].masks[0]);
            float n0 = envs[i].log.n;
            puf_step(&envs[i]);
            if (n0 < 1.0f && envs[i].log.n >= 1.0f) {
                done[i] = 1;
                finished++;
                len[i] = (int)envs[i].log.episode_length;
                win[i] = envs[i].log.perf > 0.5f;
            }
        }
    }
    /* The box ladder: the M shortest of K. */
    int idx[64];
    int n = 0;
    for (int i = 0; i < k; ++i) {
        if (n < m) idx[n++] = i;
        else {
            int worst = 0;
            for (int j = 1; j < m; ++j) if (len[idx[j]] > len[idx[worst]]) worst = j;
            if (len[i] < len[idx[worst]]) idx[worst] = i;
        }
    }
    int early_wins = 0, all_wins = 0;
    for (int j = 0; j < m; ++j) early_wins += win[idx[j]];
    for (int i = 0; i < k; ++i) all_wins += win[i];
    printf("bias bot=%d k=%d m=%d early=%.3f complete=%.3f finished=%d\n",
           bot, k, m, (double)early_wins / m, (double)all_wins / k, finished);
    free(envs); free(obs); free(act); free(rew); free(term); free(mask); free(rng); free(len); free(win); free(done);
    if (finished != k) return 1;
    if (bot == FICE_BOT_STRIKE && (early_wins != 0 || all_wins < 1)) {
        fprintf(stderr,
            "bias STRIKE: early_wins=%d expected 0, all_wins=%d expected >= 1 (k=%d m=%d)\n",
            early_wins, all_wins, k, m);
        return 1;
    }
    if (bot == FICE_BOT_PUNISH && (early_wins != m || all_wins != k)) {
        fprintf(stderr,
            "bias PUNISH: early_wins=%d expected %d, all_wins=%d expected %d\n",
            early_wins, m, all_wins, k);
        return 1;
    }
    return 0;
}

static int once(void) {
    enum { K = 4 };
    Env envs[K];
    float obs[K][FICE_OBS_SIZE] = {{0}};
    float act[K] = {0}, rew[K] = {0}, term[K] = {0};
    unsigned char mask[K][FICE_NUM_MACROS];
    unsigned int rng[K];
    memset(envs, 0, sizeof(envs));
    for (int i = 0; i < K; ++i) {
        memset(mask[i], 0, sizeof(mask[i]));
        envs[i].agents[0].observations = obs[i];
        envs[i].agents[0].actions = &act[i];
        envs[i].agents[0].rewards = &rew[i];
        envs[i].agents[0].terminals = &term[i];
        envs[i].agents[0].action_mask = mask[i];
        envs[i].num_agents = 1;
        envs[i].num_bots = 1;
        envs[i].bot_policy = FICE_BOT_STRIKE;
        envs[i].one_episode = 1;
        envs[i].rng = 3u + (unsigned)i;
        rng[i] = 11u + (unsigned)i;
        load_chars(&envs[i]);
        init_game(&envs[i], 1, 3600);
        puf_reset(&envs[i]);
    }
    for (int step = 0; step < 4000; ++step) {
        for (int i = 0; i < K; ++i) {
            if (envs[i].tick % 4 == 0) act[i] = (float)legal(&rng[i], envs[i].masks[0]);
            puf_step(&envs[i]);
        }
    }
    for (int i = 0; i < K; ++i) {
        float n = envs[i].log.n;
        if (n != 1.0f) {
            fprintf(stderr, "one_episode env %d n=%.0f\n", i, n);
            return 1;
        }
    }
    printf("one_episode k=%d n=1\n", K);
    return 0;
}

int main(void) {
    int failed = 0;
    for (int bot = 0; bot < FICE_NUM_BOTS; ++bot) {
        for (int seat = 0; seat < 2; ++seat) {
            int bad = agree(bot, seat, 4);
            if (bad) failed = 1;
        }
    }
    if (bias(FICE_BOT_STRIKE, 48, 3)) failed = 1;
    if (bias(FICE_BOT_PUNISH, 16, 3)) failed = 1;
    if (once()) failed = 1;
    if (failed) {
        fprintf(stderr, "wrapper-diff FAILED\n");
        return 1;
    }
    printf("wrapper-diff OK\n");
    return 0;
}
