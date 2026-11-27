/* 14.3b rework 1. A frozen-search seat's state digest is the same after a
 * full prefix, a W32 burn-in and a W64 burn-in. The engine steps the same
 * recorded actions either way; only the policy's hidden state is approximated,
 * and this test does not touch that. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fice.h"
#include "fice_policy.h"
#include "fice_search_impl.h"

enum { N_DEC = 70, AR = 4, ROUND_FRAMES = 1200 };

static const char *CHARS = "third_party/FightingICE7.1/data/characters";
static const char *BIN = "engine/build/reset_search_tiny.bin";
static const char *JSON = "engine/build/reset_search_tiny.json";
static const char *TABLE = "engine/build/test_reset_search_table.txt";

static int write_tiny(void) {
    int hidden = 8, layers = 1, i;
    int count = fice_policy_weight_count(fice_obs_width(fice_obs_spec_version()), hidden, layers, 0);
    FILE *bin = fopen(BIN, "wb");
    FILE *json;
    if (bin == NULL) return -1;
    for (i = 0; i < count; ++i) {
        float v = (i % 5 == 0) ? 0.02f : 0.0f;
        if (fwrite(&v, sizeof(v), 1, bin) != 1) {
            fclose(bin);
            return -1;
        }
    }
    fclose(bin);
    json = fopen(JSON, "w");
    if (json == NULL) return -1;
    fprintf(json,
            "{\n  \"obs_size\": %d,\n  \"hidden_size\": %d,\n  \"num_layers\": %d,\n"
            "  \"act_sizes\": [\n    %d\n  ],\n  \"obs_spec\": %d,\n  \"abi\": %d,\n"
            "  \"sampling\": \"sample\",\n  \"run_id\": \"reset-search\",\n"
            "  \"global_step\": 0,\n  \"commit\": \"test\"\n}\n",
            fice_obs_width(fice_obs_spec_version()), hidden, layers, FICE_NUM_ISSUABLE,
            fice_obs_spec_version(), fice_abi_version());
    fclose(json);
    return 0;
}

static void install_ops(void) {
    fice_frozen_ops.create = fice_search_create_shared;
    fice_frozen_ops.set_clock = fice_search_set_clock;
    fice_frozen_ops.set_match = fice_search_set_match;
    fice_frozen_ops.set_lead = fice_search_set_lead;
    fice_frozen_ops.set_lead_inline = fice_search_set_lead_inline;
    fice_frozen_ops.prepare = fice_search_prepare;
    fice_frozen_ops.set_episode = fice_search_set_episode;
    fice_frozen_ops.round_reset = fice_search_round_reset;
    fice_frozen_ops.observe = fice_search_observe;
    fice_frozen_ops.begin = fice_search_begin;
    fice_frozen_ops.decide = fice_search_decide;
    fice_frozen_ops.last_kind = fice_search_last_kind;
    fice_frozen_ops.last_ms = fice_search_last_ms;
    fice_frozen_ops.free_search = fice_search_free;
    fice_frozen_ops.honest_misses = fice_search_honest_misses;
}

static int open_env(Env *env, float obs[2][FICE_OBS_SIZE], float action[2], float reward[2],
                    float terminal[2], unsigned char mask[2][FICE_NUM_MACROS]) {
    FiceConfig config;
    char error[256];
    int player;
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
    env->round_frames = ROUND_FRAMES;
    env->delay = 14;
    env->action_repeat = AR;
    env->java_round_start = 1;
    env->rng = 3;
    snprintf(env->char_name[0], sizeof(env->char_name[0]), "ZEN");
    snprintf(env->char_name[1], sizeof(env->char_name[1]), "ZEN");
    if (fice_load_char(CHARS, "ZEN", &env->chars[0], error, (int)sizeof(error)) != 0) return -1;
    if (fice_load_char(CHARS, "ZEN", &env->chars[1], error, (int)sizeof(error)) != 0) return -1;
    fice_config_default(&config);
    config.rounds = 1;
    config.round_frames = ROUND_FRAMES;
    fice_init(&env->game, &config, &env->chars[0], &env->chars[1]);
    puf_reset(env);
    return 0;
}

static int record_prefix(unsigned long long *hash) {
    Env env;
    float obs[2][FICE_OBS_SIZE], action[2], reward[2], terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS];
    FILE *out;
    int d, phase;
    if (open_env(&env, obs, action, reward, terminal, mask) != 0) return -1;
    out = fopen(TABLE, "w");
    if (out == NULL) return -1;
    fprintf(out, "#reset-table v1 delay=14 action_repeat=%d rounds=1 round_frames=%d java=1 mirror=0 c1=ZEN c2=ZEN\n",
            AR, ROUND_FRAMES);
    for (d = 0; d < N_DEC; ++d) {
        env.agents[0].actions[0] = 0.0f;
        env.agents[1].actions[0] = 0.0f;
        for (phase = 0; phase < AR; ++phase) {
            puf_step(&env);
            if (env.boundary_reached) {
                fprintf(stderr, "prefix ended early at decision %d\n", d);
                fclose(out);
                return -1;
            }
        }
    }
    *hash = fice_env_state_hash(&env.game);
    fprintf(out, "E 0 %d %016llx ", N_DEC, *hash);
    for (d = 0; d < N_DEC; ++d) fputs("0000", out);
    fputc('\n', out);
    fclose(out);
    return 0;
}

static int restore_at(FicePolicy *pol, int burnin, unsigned long long *digest, unsigned long long *hash) {
    Env env;
    float obs[2][FICE_OBS_SIZE], action[2], reward[2], terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS];
    char err[512];
    if (open_env(&env, obs, action, reward, terminal, mask) != 0) return -1;
    if (puf_set_frozen_search(&env, 1, pol, CHARS, "ZEN", "ZEN", 2, 2, 4, 2, 1, 1u, 0) != 0) {
        fprintf(stderr, "frozen search did not attach\n");
        return -1;
    }
    puf_reset(&env);
    env.reset_share = 1.0f;
    env.reset_burnin = burnin;
    env.reset_mode = 0;
    env.reset_rng = 99u;
    env.reset_tab = fice_reset_get(TABLE, &env, err, (int)sizeof(err));
    if (env.reset_tab == NULL) {
        fprintf(stderr, "%s\n", err);
        puf_close(&env);
        return -1;
    }
    if (!fice_env_restore(&env)) {
        fprintf(stderr, "burn-in %d did not restore\n", burnin);
        puf_close(&env);
        return -1;
    }
    while (env.forced_left > 0) {
        env.agents[0].actions[0] = 0.0f;
        env.agents[1].actions[0] = 0.0f;
        puf_step(&env);
        if (env.boundary_reached) {
            fprintf(stderr, "burn-in %d ended the match\n", burnin);
            puf_close(&env);
            return -1;
        }
    }
    if (env.log.reset_hash_bad != 0.0f) {
        fprintf(stderr, "burn-in %d hash mismatch\n", burnin);
        puf_close(&env);
        return -1;
    }
    *digest = fice_search_state_digest(env.frozen_search);
    *hash = fice_env_state_hash(&env.game);
    /* One more step has to move the digest, or the match could be a zero. */
    env.agents[0].actions[0] = 0.0f;
    env.agents[1].actions[0] = 0.0f;
    puf_step(&env);
    if (fice_search_state_digest(env.frozen_search) == *digest) {
        fprintf(stderr, "burn-in %d digest did not change after a step\n", burnin);
        puf_close(&env);
        return -1;
    }
    puf_close(&env);
    return 0;
}

int main(void) {
    FicePolicy *pol;
    char err[256];
    unsigned long long recorded = 0, d0 = 0, d32 = 0, d64 = 0, h0 = 0, h32 = 0, h64 = 0;
    if (system("mkdir -p engine/build") != 0) return 1;
    if (write_tiny() != 0) return 1;
    install_ops();
    if (record_prefix(&recorded) != 0) return 1;
    pol = fice_policy_load(BIN, err, (int)sizeof(err));
    if (pol == NULL) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    if (restore_at(pol, 0, &d0, &h0) != 0) return 1;
    if (restore_at(pol, 32, &d32, &h32) != 0) return 1;
    if (restore_at(pol, 64, &d64, &h64) != 0) return 1;
    fice_policy_free(pol);
    if (h0 != recorded || h32 != recorded || h64 != recorded) {
        fprintf(stderr, "engine hash full %016llx w32 %016llx w64 %016llx recorded %016llx\n",
                h0, h32, h64, recorded);
        return 1;
    }
    if (d0 == 0 || d0 != d32 || d0 != d64) {
        fprintf(stderr, "search digest full %016llx w32 %016llx w64 %016llx\n", d0, d32, d64);
        return 1;
    }
    printf("reset search digest %016llx\n", d0);
    return 0;
}
