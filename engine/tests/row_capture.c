/* Task 16.1d. A CPU stand-in for the trainer: it builds an Env from the trainer's kwargs (puf_init, as pufferl.cu
 * does from the ini), plays both seats with seeded random legal actions, and leaves the FICE_ROWS capture that
 * `env_eval --replay-rows` replays. The GPU box takes the same capture from a real trainer run; this one proves
 * the capture and the replay agree where no GPU is available.
 *   row_capture OUT SPEC HOLD0 HOLD1 DECISIONS [ROUNDS] [DELAY] [SEED] [ROUND_FRAMES] [TOGGLE]
 * TOGGLE 1 flips seat 1's hold flag every 100 decisions, as a pool swap does. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "fice.h"

int main(int argc, char **argv) {
    Dict kwargs = {0};
    Env env = {0};
    float obs[2][FICE_OBS_SIZE] = {{0}}, action[2] = {0, 0}, reward[2] = {0, 0}, terminal[2] = {0, 0};
    unsigned char mask[2][FICE_NUM_MACROS];
    unsigned int lcg;
    int spec, hold0, hold1, decisions, rounds = 1, delay = 14, round_frames = 3600;
    int toggle = 0, flag1 = 0, done = 0, player;
    if (argc < 6) {
        fprintf(stderr, "usage: %s OUT SPEC HOLD0 HOLD1 DECISIONS [ROUNDS] [DELAY] [SEED] [ROUND_FRAMES] [TOGGLE]\n",
                argv[0]);
        return 2;
    }
    spec = atoi(argv[2]);
    hold0 = atoi(argv[3]);
    hold1 = atoi(argv[4]);
    decisions = atoi(argv[5]);
    if (argc > 6) rounds = atoi(argv[6]);
    if (argc > 7) delay = atoi(argv[7]);
    lcg = argc > 8 ? (unsigned int)strtoul(argv[8], NULL, 10) : 1u;
    if (argc > 9) round_frames = atoi(argv[9]);
    if (argc > 10) toggle = atoi(argv[10]);
    setenv("FICE_ROWS", argv[1], 1);
    {
        char max[32];
        snprintf(max, sizeof(max), "%d", decisions * 4 + 8);
        setenv("FICE_ROWS_MAX", max, 1);
    }
    if (chdir("third_party/PufferLib") != 0) {
        perror("chdir third_party/PufferLib");
        return 2;
    }
    /* The s47 attacker's ini, field for field (rounds 1, hp_shaping 1, delay 14, 400 HP, ZEN mirror). */
    dict_set(&kwargs, "num_agents", 2); dict_set(&kwargs, "num_bots", 0);
    dict_set(&kwargs, "bot_policy", 0); dict_set(&kwargs, "rounds", rounds);
    dict_set(&kwargs, "round_frames", round_frames); dict_set(&kwargs, "max_hp", 400);
    dict_set(&kwargs, "delay", delay); dict_set(&kwargs, "action_repeat", 4);
    dict_set(&kwargs, "hp_shaping", 1.0); dict_set(&kwargs, "seed", 1);
    dict_set(&kwargs, "gas_frames", 0); dict_set(&kwargs, "decision_mask", 0);
    dict_set(&kwargs, "obs_spec", spec); dict_set(&kwargs, "java_round_start", 1);
    dict_set(&kwargs, "hold_actions", hold0);
    dict_set_str(&kwargs, "char_p1", "ZEN"); dict_set_str(&kwargs, "char_p2", "ZEN");
    for (player = 0; player < 2; ++player) {
        memset(mask[player], 1, FICE_NUM_ISSUABLE);
        env.agents[player].observations = obs[player];
        env.agents[player].actions = &action[player];
        env.agents[player].rewards = &reward[player];
        env.agents[player].terminals = &terminal[player];
        env.agents[player].action_mask = mask[player];
    }
    env.rng = 1;
    puf_init(&env, &kwargs);
    /* The frozen seat's flag comes from its sidecar in the trainer (fice_sync_hold_seats). */
    flag1 = hold1;
    puf_set_hold_enabled(&env, 1, flag1);
    puf_reset(&env);
    while (done < decisions) {
        if (env.decision_tick % env.action_repeat == 0) {
            if (toggle && done > 0 && done % 100 == 0) {
                flag1 ^= 1;
                puf_set_hold_enabled(&env, 1, flag1);
            }
            for (player = 0; player < 2; ++player) {
                int pick, tries = 0;
                do {
                    lcg = lcg * 1664525u + 1013904223u;
                    pick = (int)((lcg >> 8) % FICE_NUM_MACROS);
                    /* Half the draws favour the first few actions so the lever history has repeats. */
                    if ((lcg >> 4) & 1u) pick %= 12;
                } while (!mask[player][pick] && ++tries < 64);
                /* A quarter of the draws try a hold when the mask allows one, so the block is exercised. */
                if (((lcg >> 12) & 3u) == 0) {
                    int hold = FICE_NUM_ISSUABLE + (int)((lcg >> 16) % (FICE_NUM_MACROS - FICE_NUM_ISSUABLE));
                    if (mask[player][hold]) pick = hold;
                }
                /* Task 16.10a. Spec 8 tracks STAND_D_DB_BB, STAND_F_D_DFB and the two pokes: a third of the
                 * draws start one of them, so every outcome shows up in a short capture. */
                if (spec == 8 && ((lcg >> 20) % 3u) == 0) {
                    static const FiceAction tracked[4] = {FICE_A_STAND_D_DB_BB, FICE_A_STAND_F_D_DFB,
                                                          FICE_A_CROUCH_A, FICE_A_STAND_B};
                    pick = fice_action_index(tracked[(lcg >> 24) & 3u]);
                    if (pick < 0 || !mask[player][pick]) pick = 0;
                }
                /* Seat 1 guards a quarter of the time, so some starts of seat 0 are blocked. */
                if (spec == 8 && player == 1 && ((lcg >> 22) & 3u) == 0) {
                    int guard = fice_action_index(((lcg >> 26) & 1u) ? FICE_A_CROUCH_GUARD : FICE_A_STAND_GUARD);
                    if (guard >= 0 && mask[player][guard]) pick = guard;
                }
                action[player] = mask[player][pick] ? (float)pick : 0.0f;
            }
            done++;
        }
        puf_step(&env);
    }
    puf_close(&env);
    dict_clear(&kwargs);
    printf("row_capture: %d decisions (frames x4), spec %d, rounds %d, delay %d -> %s\n", done, spec, rounds, delay,
           argv[1]);
    return 0;
}
