/* Task 12.1. Off is the pre-change 2000-frame trace. frozen_search stays
 * NULL. The hash was recorded before the hook existed. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "fice.h"

static unsigned long long mix(unsigned long long h, unsigned long long v) {
    h ^= v;
    h *= 0x100000001b3ull;
    return h;
}

static unsigned long long mix_bytes(unsigned long long h, const void *p, size_t n) {
    const unsigned char *b = p;
    size_t i;
    for (i = 0; i < n; ++i) h = mix(h, b[i]);
    return h;
}

int main(void) {
    Env env;
    float obs[2][FICE_OBS_SIZE];
    float action[2], reward[2], terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS];
    FiceConfig config;
    char error[256];
    unsigned long long h = 0xcbf29ce484222325ull;
    int frame, player;
    const unsigned long long want = 0xda2f1290d70e6b65ull;
    memset(&env, 0, sizeof(env));
    memset(obs, 0, sizeof(obs));
    memset(action, 0, sizeof(action));
    memset(reward, 0, sizeof(reward));
    memset(terminal, 0, sizeof(terminal));
    memset(mask, 0, sizeof(mask));
    for (player = 0; player < 2; ++player) {
        env.agents[player].observations = obs[player];
        env.agents[player].actions = &action[player];
        env.agents[player].rewards = &reward[player];
        env.agents[player].terminals = &terminal[player];
        env.agents[player].action_mask = mask[player];
    }
    env.num_agents = 2;
    env.bot_seat = -1;
    env.rounds = 3;
    env.round_frames = 3600;
    env.delay = 14;
    env.action_repeat = 4;
    env.java_round_start = 1;
    env.hp_shaping = 0.0f;
    env.rng = 1;
    if (fice_load_char("third_party/FightingICE7.1/data/characters", "ZEN",
                       &env.chars[0], error, (int)sizeof(error)) != 0)
        return 1;
    if (fice_load_char("third_party/FightingICE7.1/data/characters", "ZEN",
                       &env.chars[1], error, (int)sizeof(error)) != 0)
        return 1;
    fice_config_default(&config);
    config.rounds = env.rounds;
    config.round_frames = env.round_frames;
    fice_init(&env.game, &config, &env.chars[0], &env.chars[1]);
    puf_reset(&env);
    for (frame = 0; frame < 2000; ++frame) {
        action[0] = 0.0f;
        action[1] = 0.0f;
        puf_step(&env);
        /* The hash was recorded at the v5 row and the 42-wide mask. Task 16.1b widened both;
         * the first 728 floats and 42 bytes of each are what it always covered. */
        h = mix_bytes(h, obs[0], FICE_OBS_V5_SIZE * sizeof(float));
        h = mix_bytes(h, obs[1], FICE_OBS_V5_SIZE * sizeof(float));
        h = mix_bytes(h, reward, sizeof(reward));
        h = mix_bytes(h, terminal, sizeof(terminal));
        h = mix_bytes(h, mask[0], FICE_NUM_ISSUABLE);
        h = mix_bytes(h, mask[1], FICE_NUM_ISSUABLE);
        h = mix(h, (unsigned long long)env.decision_tick);
        h = mix(h, (unsigned long long)env.tick);
        h = mix(h, (unsigned long long)env.ctrl_key[0]);
        h = mix(h, (unsigned long long)env.ctrl_key[1]);
        h = mix(h, (unsigned long long)env.latched_action[0]);
        h = mix(h, (unsigned long long)env.latched_action[1]);
        h = mix(h, env.boundary_reached ? 1ull : 0ull);
        h = mix(h, env.round_boundary_reached ? 1ull : 0ull);
        if (env.boundary_reached) env.boundary_reached = 0;
    }
    puf_close(&env);
    if (h != want) {
        fprintf(stderr, "off trace %016llx, want %016llx\n", h, want);
        return 1;
    }
    printf("frozen_search off %016llx\n", h);
    return 0;
}
