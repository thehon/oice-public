/* Fast contract tests for the header-only PufferLib FICE environment.
 * This deliberately drives puf_reset/puf_step directly: trainer buffers are
 * supplied here, so the checks exercise the same public env API as PufferLib.
 */
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "fice.h"

static void check_vector(const float *obs) {
    int i;
    for (i = 0; i < FICE_OBS_SIZE; ++i) {
        assert(isfinite(obs[i]));
        assert(obs[i] >= -10.0f && obs[i] <= 10.0f);
    }
}

static void set_up(Env *env, float obs[2][FICE_OBS_SIZE], float action[2],
                   float reward[2], float terminal[2], unsigned char mask[2][FICE_NUM_MACROS]) {
    FiceConfig config;
    char error[256];
    int player;
    memset(env, 0, sizeof(*env));
    for (player = 0; player < 2; ++player) {
        /* Sentinel-init: if a regression rebinds agents[player].action_mask
           away from this trainer-owned buffer, it stops being written to and
           stays at all-legal instead of coincidentally matching the truth. */
        memset(mask[player], 1, FICE_NUM_ISSUABLE);
        env->agents[player].observations = obs[player];
        env->agents[player].actions = &action[player];
        env->agents[player].rewards = &reward[player];
        env->agents[player].terminals = &terminal[player];
        env->agents[player].action_mask = mask[player];
    }
    env->num_agents = 2;
    env->bot_seat = -1;
    env->rounds = 3;
    env->round_frames = 180;
    env->delay = FICE_DELAY;
    env->action_repeat = 4;
    assert(fice_load_char("third_party/FightingICE7.1/data/characters", "ZEN", &env->chars[0], error,
                          (int)sizeof(error)) == 0);
    assert(fice_load_char("third_party/FightingICE7.1/data/characters", "ZEN", &env->chars[1], error,
                          (int)sizeof(error)) == 0);
    fice_config_default(&config);
    config.rounds = env->rounds;
    config.round_frames = env->round_frames;
    fice_init(&env->game, &config, &env->chars[0], &env->chars[1]);
    puf_reset(env);
    /* The warm-up observation has no delayed fighter.  Its frozen mask must
       not accidentally inherit the live fighter state. */
    env->game.s.f[0].state = FICE_S_AIR;
    fice_env_observations(env);
    assert(env->masks[0][0] == 1U);
    assert(env->masks[0][1] == 1U);
    assert(env->masks[0][10] == 0U);
    assert(env->masks[0][17] == 0U);
    assert(env->masks[0][41] == 0U);
    /* The trainer-owned buffer must have received these same values through
       the pointer PufferLib was handed, not merely match by coincidence. */
    assert(memcmp(mask[0], env->masks[0], FICE_NUM_ISSUABLE) == 0);
    assert(memcmp(mask[1], env->masks[1], FICE_NUM_ISSUABLE) == 0);
    env->game.s.f[0].state = FICE_S_STAND;
}

static int legal_action(const unsigned char *mask, unsigned int *state) {
    int choices[FICE_NUM_MACROS], n = 0, i;
    for (i = 0; i < FICE_NUM_ISSUABLE; ++i) if (mask[i]) choices[n++] = i;
    assert(n > 0);
    *state = *state * 1103515245U + 12345U;
    return choices[(*state >> 16) % (unsigned int)n];
}

static void random_matches(int matches) {
    Env env;
    float obs[2][FICE_OBS_SIZE] = {{0}}, action[2] = {0}, reward[2] = {0}, terminal[2] = {0};
    unsigned char mask[2][FICE_NUM_MACROS] = {{0}};
    unsigned int state = 1;
    int match, player;
    set_up(&env, obs, action, reward, terminal, mask);
    for (match = 0; match < matches; ++match) {
        for (;;) {
            for (player = 0; player < 2; ++player) {
                check_vector(obs[player]);
                assert(memcmp(mask[player], env.masks[player], FICE_NUM_ISSUABLE) == 0);
                action[player] = (float)legal_action(mask[player], &state);
                assert(mask[player][(int)action[player]]);
                assert(reward[player] == 0.0f && terminal[player] == 0.0f);
            }
            puf_step(&env);
            for (player = 0; player < 2; ++player) {
                check_vector(obs[player]);
                assert(terminal[player] == 0.0f || env.boundary_reached);
                assert(reward[player] == 0.0f || env.boundary_reached);
            }
            if (env.boundary_reached) break;
        }
        /* The trainer only clears boundary_reached; the environment resets itself. */
        env.boundary_reached = 0;
        for (player = 0; player < 2; ++player) {
            reward[player] = 0.0f;
            terminal[player] = 0.0f;
        }
    }
}

static void determinism(void) {
    Env a, b;
    float oa[2][FICE_OBS_SIZE] = {{0}}, ob[2][FICE_OBS_SIZE] = {{0}};
    float aa[2] = {0}, ab[2] = {0}, ra[2] = {0}, rb[2] = {0}, ta[2] = {0}, tb[2] = {0};
    unsigned char ma[2][FICE_NUM_MACROS] = {{0}}, mb[2][FICE_NUM_MACROS] = {{0}};
    int frame, player;
    set_up(&a, oa, aa, ra, ta, ma);
    set_up(&b, ob, ab, rb, tb, mb);
    for (frame = 0; frame < 1000; ++frame) {
        for (player = 0; player < 2; ++player) {
            aa[player] = (float)(frame % FICE_NUM_ISSUABLE);
            ab[player] = aa[player];
        }
        puf_step(&a); puf_step(&b);
        {
            FiceGame game_a = a.game, game_b = b.game;
            int slot, player;
            game_a.s.f[0].data = NULL; game_a.s.f[1].data = NULL;
            game_b.s.f[0].data = NULL; game_b.s.f[1].data = NULL;
            game_a.empty_view.f[0].data = NULL; game_a.empty_view.f[1].data = NULL;
            game_b.empty_view.f[0].data = NULL; game_b.empty_view.f[1].data = NULL;
            /* F7 Task 5: the ring's full FICE_DELAY_MAX+1 capacity is written
             * every tick regardless of the configured delay -- zero every
             * slot's `data` pointer, not just the first FICE_DELAY+1, or
             * the newly-reachable slots' legitimately-independent character
             * pointers spuriously fail this determinism memcmp. */
            for (slot = 0; slot <= FICE_DELAY_MAX; ++slot) {
                for (player = 0; player < 2; ++player) {
                    game_a.delay_ring[slot].f[player].data = NULL;
                    game_b.delay_ring[slot].f[player].data = NULL;
                }
            }
            assert(memcmp(&game_a, &game_b, sizeof(game_a)) == 0);
        }
        assert(memcmp(oa, ob, sizeof(oa)) == 0);
        assert(memcmp(ma, mb, sizeof(ma)) == 0);
        if (a.boundary_reached) { puf_reset(&a); puf_reset(&b); }
    }
}

static void mask_invariant(void) {
    Env env;
    float obs[2][FICE_OBS_SIZE] = {{0}}, action[2] = {0}, reward[2] = {0}, terminal[2] = {0};
    unsigned char mask[2][FICE_NUM_MACROS] = {{0}};
    int tick, eligible = 0, saw_effect = 0, rejected = 0;
    set_up(&env, obs, action, reward, terminal, mask);
    /* STAND_A is an unambiguous one-key ground macro with a visible action. */
    for (tick = 0; tick < 100; ++tick) {
        if (tick % env.action_repeat == 0) {
            assert(memcmp(mask[0], env.masks[0], FICE_NUM_ISSUABLE) == 0);
            eligible = mask[0][13];
            saw_effect = 0;
            rejected = !env.game.s.f[0].control;
        }
        action[0] = mask[0][13] ? 13.0f : 0.0f;
        action[1] = 0.0f;
        puf_step(&env);
        if (env.game.s.f[0].action == FICE_A_STAND_A) saw_effect = 1;
        if (tick % env.action_repeat == env.action_repeat - 1 && eligible) {
            assert(saw_effect || rejected);
        }
        if (env.boundary_reached) puf_reset(&env);
    }
}

static void seat_symmetry(void) {
    Env a, b;
    float oa[2][FICE_OBS_SIZE] = {{0}}, ob[2][FICE_OBS_SIZE] = {{0}};
    float aa[2] = {0}, ab[2] = {0}, ra[2] = {0}, rb[2] = {0}, ta[2] = {0}, tb[2] = {0};
    unsigned char ma[2][FICE_NUM_MACROS] = {{0}}, mb[2][FICE_NUM_MACROS] = {{0}};
    int frame;
    set_up(&a, oa, aa, ra, ta, ma);
    set_up(&b, ob, ab, rb, tb, mb);
    for (frame = 0; frame < 100; ++frame) {
        aa[0] = (float)(frame % 2); aa[1] = 0.0f;
        ab[0] = 0.0f; ab[1] = (float)(frame % 2);
        puf_step(&a); puf_step(&b);
        if (memcmp(oa[0], ob[1], sizeof(oa[0])) != 0) {
            int i;
            for (i = 0; i < FICE_OBS_SIZE; ++i) {
                if (oa[0][i] != ob[1][i]) {
                    fprintf(stderr, "symmetry frame %d element %d: %g %g\n", frame, i, oa[0][i], ob[1][i]);
                    break;
                }
            }
            assert(0);
        }
        assert(memcmp(oa[1], ob[0], sizeof(oa[1])) == 0);
    }
}

static void config_kwargs(void) {
    Dict kwargs = {0};
    Env env = {0};
    assert(chdir("third_party/PufferLib") == 0);
    dict_set(&kwargs, "num_agents", 2); dict_set(&kwargs, "num_bots", 0);
    dict_set(&kwargs, "bot_policy", 0); dict_set(&kwargs, "rounds", 3);
    dict_set(&kwargs, "round_frames", 3600); dict_set(&kwargs, "max_hp", 250);
    dict_set(&kwargs, "delay", FICE_DELAY); dict_set(&kwargs, "action_repeat", 4);
    dict_set(&kwargs, "hp_shaping", 0.25);
    dict_set(&kwargs, "seed", 7);
    dict_set_str(&kwargs, "char_p1", "GARNET");
    dict_set_str(&kwargs, "char_p2", "LUD");
    puf_init(&env, &kwargs);
    assert(env.obs_spec == 3);
    assert(env.obs_width == FICE_OBS_V3_SIZE);
    assert(env.proj_scratch == NULL);
    {
        Dict spec_kwargs = {0};
        Env spec_env = {0};
        dict_set(&spec_kwargs, "num_agents", 2); dict_set(&spec_kwargs, "num_bots", 0);
        dict_set(&spec_kwargs, "bot_policy", 0); dict_set(&spec_kwargs, "rounds", 1);
        dict_set(&spec_kwargs, "round_frames", 600); dict_set(&spec_kwargs, "max_hp", 400);
        dict_set(&spec_kwargs, "delay", 8); dict_set(&spec_kwargs, "action_repeat", 4);
        dict_set(&spec_kwargs, "hp_shaping", 0.0); dict_set(&spec_kwargs, "seed", 1);
        dict_set(&spec_kwargs, "obs_spec", 5);
        dict_set_str(&spec_kwargs, "char_p1", "ZEN");
        dict_set_str(&spec_kwargs, "char_p2", "ZEN");
        puf_init(&spec_env, &spec_kwargs);
        assert(spec_env.obs_spec == 5);
        assert(spec_env.obs_width == FICE_OBS_V5_SIZE);
        assert(spec_env.proj_scratch != NULL);
        puf_close(&spec_env);
        dict_clear(&spec_kwargs);
    }
    assert(strcmp(env.chars[0].name, "GARNET") == 0);
    assert(strcmp(env.chars[1].name, "LUD") == 0);
    assert(env.game.cfg.max_hp[0] == 250 && env.game.cfg.max_hp[1] == 250);
    assert(env.hp_shaping == 0.25f);
    dict_clear(&kwargs);

    /* F5 review M6: puf_init must mix the incoming env->rng (pufferl.cu sets
     * env->rng = num_envs before calling puf_init, so every vectorized env
     * gets a distinct stream) with the seed kwarg, not replace it. The
     * property that matters: same seed + different incoming rng ->
     * different bot action sequences; same seed + same incoming rng,
     * twice -> identical sequences. */
    {
        Dict rng_kwargs = {0};
        Env env_a = {0}, env_b = {0}, env_c = {0};
        float obs_a[FICE_OBS_SIZE] = {0}, action_a = 0.0f, reward_a = 0.0f, terminal_a = 0.0f;
        float obs_b[FICE_OBS_SIZE] = {0}, action_b = 0.0f, reward_b = 0.0f, terminal_b = 0.0f;
        float obs_c[FICE_OBS_SIZE] = {0}, action_c = 0.0f, reward_c = 0.0f, terminal_c = 0.0f;
        unsigned char mask_a[FICE_NUM_MACROS] = {0}, mask_b[FICE_NUM_MACROS] = {0};
        unsigned char mask_c[FICE_NUM_MACROS] = {0};
        int actions_a[100], actions_b[100], actions_c[100];
        dict_set(&rng_kwargs, "num_agents", 1); dict_set(&rng_kwargs, "num_bots", 1);
        dict_set(&rng_kwargs, "bot_policy", FICE_BOT_RANDOM);
        dict_set(&rng_kwargs, "rounds", 1); dict_set(&rng_kwargs, "round_frames", 600);
        dict_set(&rng_kwargs, "max_hp", 400); dict_set(&rng_kwargs, "delay", FICE_DELAY);
        dict_set(&rng_kwargs, "action_repeat", 4); dict_set(&rng_kwargs, "hp_shaping", 0.0);
        dict_set(&rng_kwargs, "seed", 11);
        dict_set_str(&rng_kwargs, "char_p1", "ZEN"); dict_set_str(&rng_kwargs, "char_p2", "ZEN");

        env_a.agents[0].observations = obs_a; env_a.agents[0].actions = &action_a;
        env_a.agents[0].rewards = &reward_a; env_a.agents[0].terminals = &terminal_a;
        env_a.agents[0].action_mask = mask_a;
        env_b.agents[0].observations = obs_b; env_b.agents[0].actions = &action_b;
        env_b.agents[0].rewards = &reward_b; env_b.agents[0].terminals = &terminal_b;
        env_b.agents[0].action_mask = mask_b;
        env_c.agents[0].observations = obs_c; env_c.agents[0].actions = &action_c;
        env_c.agents[0].rewards = &reward_c; env_c.agents[0].terminals = &terminal_c;
        env_c.agents[0].action_mask = mask_c;

        env_a.rng = 100U; /* simulates pufferl.cu's envs[num_envs].rng = num_envs */
        env_b.rng = 200U; /* a different vectorized env index, same seed kwarg */
        env_c.rng = 100U; /* same incoming rng as env_a: must reproduce it exactly */
        puf_init(&env_a, &rng_kwargs);
        puf_init(&env_b, &rng_kwargs);
        puf_init(&env_c, &rng_kwargs);
        assert(env_a.rng != env_b.rng);
        assert(env_a.rng == env_c.rng);
        puf_reset(&env_a); puf_reset(&env_b); puf_reset(&env_c);

        for (int step = 0; step < 100; ++step) {
            action_a = 0.0f; puf_step(&env_a); actions_a[step] = env_a.latched_action[1];
            if (env_a.boundary_reached) puf_reset(&env_a);
            action_b = 0.0f; puf_step(&env_b); actions_b[step] = env_b.latched_action[1];
            if (env_b.boundary_reached) puf_reset(&env_b);
            action_c = 0.0f; puf_step(&env_c); actions_c[step] = env_c.latched_action[1];
            if (env_c.boundary_reached) puf_reset(&env_c);
        }
        assert(memcmp(actions_a, actions_c, sizeof(actions_a)) == 0);
        assert(memcmp(actions_a, actions_b, sizeof(actions_a)) != 0);
        dict_clear(&rng_kwargs);
    }

    /* Every bot must also work wired into the trainer's num_bots=1 seat
     * (F5 Task 1), not just called directly. cwd is already
     * third_party/PufferLib from above. */
    {
        Dict bot_kwargs = {0};
        dict_set(&bot_kwargs, "num_agents", 1); dict_set(&bot_kwargs, "num_bots", 1);
        dict_set(&bot_kwargs, "rounds", 1); dict_set(&bot_kwargs, "round_frames", 600);
        dict_set(&bot_kwargs, "max_hp", 400); dict_set(&bot_kwargs, "delay", FICE_DELAY);
        dict_set(&bot_kwargs, "action_repeat", 4); dict_set(&bot_kwargs, "hp_shaping", 0.0);
        dict_set(&bot_kwargs, "seed", 3);
        dict_set_str(&bot_kwargs, "char_p1", "ZEN"); dict_set_str(&bot_kwargs, "char_p2", "NEZ");
        for (int bot_id = 0; bot_id < FICE_NUM_BOTS; ++bot_id) {
            Env bot_env = {0};
            float obs[FICE_OBS_SIZE] = {0}, action = 0.0f, reward = 0.0f, terminal = 0.0f;
            unsigned char mask[FICE_NUM_MACROS] = {0};
            bot_env.agents[0].observations = obs; bot_env.agents[0].actions = &action;
            bot_env.agents[0].rewards = &reward; bot_env.agents[0].terminals = &terminal;
            bot_env.agents[0].action_mask = mask;
            dict_set(&bot_kwargs, "bot_policy", bot_id);
            puf_init(&bot_env, &bot_kwargs);
            puf_reset(&bot_env);
            for (int step = 0; step < 400; ++step) {
                /* The mask is recomputed every tick from possibly-changing
                 * state; latched_action only updates on a decision tick, so
                 * legality is only guaranteed to hold right then -- check it
                 * against the pre-step mask, not whatever the mask has
                 * drifted to by the time puf_step returns. */
                bool decided = bot_env.decision_tick % bot_env.action_repeat == 0;
                unsigned char mask_before[FICE_NUM_MACROS];
                memcpy(mask_before, bot_env.masks[1], sizeof(mask_before));
                action = 0.0f;
                puf_step(&bot_env);
                if (decided) {
                    assert(bot_env.latched_action[1] >= 0 && bot_env.latched_action[1] < FICE_NUM_ISSUABLE);
                    assert(mask_before[bot_env.latched_action[1]]);
                }
                if (bot_env.boundary_reached) puf_reset(&bot_env);
            }
        }
        dict_clear(&bot_kwargs);
    }

    /* F5 Task 3 check: a policy that always issues NEUTRAL reports
     * entropy_in_range = 0; one sampling uniformly over its legal mask
     * reports something well above 0 and below the unmasked ceiling
     * ln(FICE_NUM_ISSUABLE). cwd is still third_party/PufferLib. */
    {
        Dict metric_kwargs = {0};
        dict_set(&metric_kwargs, "num_agents", 1); dict_set(&metric_kwargs, "num_bots", 1);
        dict_set(&metric_kwargs, "bot_policy", FICE_BOT_ATTACK);
        dict_set(&metric_kwargs, "rounds", 1); dict_set(&metric_kwargs, "round_frames", 1200);
        dict_set(&metric_kwargs, "max_hp", 400); dict_set(&metric_kwargs, "delay", FICE_DELAY);
        dict_set(&metric_kwargs, "action_repeat", 4); dict_set(&metric_kwargs, "hp_shaping", 0.0);
        dict_set(&metric_kwargs, "seed", 5);
        dict_set_str(&metric_kwargs, "char_p1", "ZEN"); dict_set_str(&metric_kwargs, "char_p2", "ZEN");
        {
            Env neutral_env = {0};
            float obs[FICE_OBS_SIZE] = {0}, action = 0.0f, reward = 0.0f, terminal = 0.0f;
            unsigned char mask[FICE_NUM_MACROS] = {0};
            neutral_env.agents[0].observations = obs; neutral_env.agents[0].actions = &action;
            neutral_env.agents[0].rewards = &reward; neutral_env.agents[0].terminals = &terminal;
            neutral_env.agents[0].action_mask = mask;
            puf_init(&neutral_env, &metric_kwargs);
            puf_reset(&neutral_env);
            while (!neutral_env.boundary_reached) { action = 0.0f; puf_step(&neutral_env); }
            assert(neutral_env.log.n == 1.0f);
            assert(neutral_env.log.entropy_in_range == 0.0f);
        }
        {
            Env random_env = {0};
            float obs[FICE_OBS_SIZE] = {0}, action = 0.0f, reward = 0.0f, terminal = 0.0f;
            unsigned char mask[FICE_NUM_MACROS] = {0};
            unsigned int state = 9U;
            random_env.agents[0].observations = obs; random_env.agents[0].actions = &action;
            random_env.agents[0].rewards = &reward; random_env.agents[0].terminals = &terminal;
            random_env.agents[0].action_mask = mask;
            puf_init(&random_env, &metric_kwargs);
            puf_reset(&random_env);
            while (!random_env.boundary_reached) {
                action = (float)legal_action(random_env.agents[0].action_mask, &state);
                puf_step(&random_env);
            }
            assert(random_env.log.n == 1.0f);
            /* F5 review S3: ln(27) = 3.30 for the grounded legal count (a
             * regression collapsing the policy to a handful of actions
             * would still pass a > 1.0f bound); measured 3.585 here. */
            assert(random_env.log.entropy_in_range > 3.0f);
            assert(random_env.log.entropy_in_range < logf((float)FICE_NUM_ISSUABLE));
        }
        /* F7 Task 20: BLOCK never lands a hit, so a policy at seat 1 that
         * wins every round must report its own attacks_landed, not the
         * bot's zero. log.perf is still score0: the policy is player 1,
         * so a win for it is perf 0. */
        {
            Env seat1 = {0};
            float obs[FICE_OBS_SIZE] = {0}, action = 0.0f, reward = 0.0f, terminal = 0.0f;
            unsigned char mask[FICE_NUM_MACROS] = {0};
            unsigned int state = 11U;
            seat1.agents[0].observations = obs;
            seat1.agents[0].actions = &action;
            seat1.agents[0].rewards = &reward;
            seat1.agents[0].terminals = &terminal;
            seat1.agents[0].action_mask = mask;
            dict_set(&metric_kwargs, "bot_policy", FICE_BOT_BLOCK);
            dict_set(&metric_kwargs, "round_frames", 3600);
            dict_set(&metric_kwargs, "seed", 11);
            puf_init(&seat1, &metric_kwargs);
            puf_set_policy_seat(&seat1, 1);
            puf_reset(&seat1);
            while (!seat1.boundary_reached) {
                action = (float)legal_action(seat1.agents[0].action_mask, &state);
                puf_step(&seat1);
            }
            assert(seat1.log.n == 1.0f);
            assert(seat1.log.perf == 0.0f);
            if (!(seat1.log.attacks_landed_per_round > 1.0f)) {
                fprintf(stderr,
                    "seat-1 attacks_landed_per_round=%.3f, expected > 1 "
                    "(the policy's hits, not BLOCK's 0)\n",
                    seat1.log.attacks_landed_per_round);
                assert(seat1.log.attacks_landed_per_round > 1.0f);
            }
        }
        dict_clear(&metric_kwargs);
    }
}

/* F7 Task 21. ZEN's hit box clamps sprite origin to at most 800 (front) or
 * 680 (back). FICE_STAGE_W - FICE_CORNER_MARGIN is 860, so a corner test on
 * sprite origin never takes its right-hand branch. Place the fighter past
 * each wall and let one step clamp the hit box flush; cornered_frames must
 * increment at both, and the right-wall sprite origin must still be outside
 * the old predicate. */
static void corner_both_walls(void) {
    Env env;
    float obs[2][FICE_OBS_SIZE] = {{0}}, action[2] = {0}, reward[2] = {0}, terminal[2] = {0};
    unsigned char mask[2][FICE_NUM_MACROS] = {{0}};
    int seat, wall;
    set_up(&env, obs, action, reward, terminal, mask);
    for (seat = 0; seat < 2; ++seat) {
        for (wall = 0; wall < 2; ++wall) {
            FiceFighter *me;
            float centre;
            puf_reset(&env);
            puf_set_policy_seat(&env, seat);
            env.cornered_frames = 0;
            me = &env.game.s.f[seat];
            me->speed_x = 0;
            me->speed_y = 0;
            me->x = wall == 0 ? -100000 : 100000;
            action[0] = 0.0f;
            action[1] = 0.0f;
            puf_step(&env);
            centre = fice_body_centre_x(me);
            if (wall == 0) {
                assert(hit_left(me) == 0);
                assert(centre < (float)FICE_CORNER_MARGIN);
            } else {
                assert(hit_right(me) == FICE_STAGE_W);
                assert(centre > (float)(FICE_STAGE_W - FICE_CORNER_MARGIN));
                assert(me->x <= FICE_STAGE_W - FICE_CORNER_MARGIN);
            }
            assert(env.cornered_frames == 1);
        }
    }
}

/* prfeedback M1. ATTACK against IDLE, one round, num_agents==1. The policy
 * wins from either seat. log.perf stays score0, so seat 1 records 0. The
 * reward paid to agents[0] is 1 from both seats. */
static void seat_reward_is_the_policys(void) {
    int seat;
    for (seat = 0; seat < 2; ++seat) {
        Env env;
        float obs[FICE_OBS_SIZE] = {0}, action = 0.0f, reward = 0.0f, terminal = 0.0f;
        unsigned char mask[FICE_NUM_MACROS] = {0};
        char error[256];
        FiceConfig config;
        int steps = 0;
        memset(&env, 0, sizeof(env));
        env.agents[0].observations = obs;
        env.agents[0].actions = &action;
        env.agents[0].rewards = &reward;
        env.agents[0].terminals = &terminal;
        env.agents[0].action_mask = mask;
        env.num_agents = 1;
        env.num_bots = 1;
        env.rounds = 1;
        env.round_frames = 3600;
        env.delay = FICE_DELAY;
        env.action_repeat = 4;
        puf_set_bot_policy(&env, FICE_BOT_IDLE);
        puf_set_policy_seat(&env, seat);
        assert(fice_load_char("third_party/FightingICE7.1/data/characters", "ZEN",
                              &env.chars[0], error, (int)sizeof(error)) == 0);
        assert(fice_load_char("third_party/FightingICE7.1/data/characters", "ZEN",
                              &env.chars[1], error, (int)sizeof(error)) == 0);
        fice_config_default(&config);
        config.rounds = 1;
        config.round_frames = 3600;
        fice_init(&env.game, &config, &env.chars[0], &env.chars[1]);
        puf_reset(&env);
        while (!env.boundary_reached && steps < 20000) {
            if (env.tick % 4 == 0) {
                action = (float)fice_bot_act(FICE_BOT_ATTACK, fice_env_view(&env),
                                             seat, env.masks[seat], &env.rng);
            }
            puf_step(&env);
            steps++;
        }
        if (!env.boundary_reached || reward != 1.0f ||
            env.log.perf != (seat == 0 ? 1.0f : 0.0f)) {
            fprintf(stderr,
                "seat %d reward=%.3f expected 1, perf=%.3f expected %s, "
                "hp %d/%d steps=%d\n",
                seat, reward, env.log.perf, seat == 0 ? "1" : "0",
                env.last_hp[0], env.last_hp[1], steps);
            assert(env.boundary_reached);
            assert(reward == 1.0f);
        }
    }
}

/* F7 Task 23. The committed spawn puts index 0 on the left. The test-only
 * knob exchanges x and front after fice_start_round, and clearing it
 * restores the committed spawn. */
static void mirror_spawn_swaps(void) {
    Env env;
    float obs[2][FICE_OBS_SIZE] = {{0}}, action[2] = {0}, reward[2] = {0}, terminal[2] = {0};
    unsigned char mask[2][FICE_NUM_MACROS] = {{0}};
    set_up(&env, obs, action, reward, terminal, mask);
    assert(env.game.s.f[0].x == 100);
    assert(env.game.s.f[1].x == 460);
    assert(env.game.s.f[0].front);
    assert(!env.game.s.f[1].front);
    env.mirror_spawn = 1;
    puf_reset(&env);
    assert(env.game.s.f[0].x == 460);
    assert(env.game.s.f[1].x == 100);
    assert(!env.game.s.f[0].front);
    assert(env.game.s.f[1].front);
    assert(fice_body_centre_x(&env.game.s.f[0]) > fice_body_centre_x(&env.game.s.f[1]));
    env.mirror_spawn = 0;
    puf_reset(&env);
    assert(env.game.s.f[0].x == 100);
    assert(env.game.s.f[1].x == 460);
    assert(env.game.s.f[0].front);
}

/* sha256, so the gas_frames=0 mask stream can be frozen the way
 * check_seat_telemetry freezes its digest. */
static uint32_t sha_rotr(uint32_t x, uint32_t n)
{
    return (x >> n) | (x << (32U - n));
}

typedef struct {
    uint32_t h[8];
    unsigned char block[64];
    size_t filled;
    uint64_t bits;
} Sha256;

static void sha_block(Sha256 *s, const unsigned char blk[64])
{
    static const uint32_t k[64] = {
        0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
        0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
        0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
        0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
        0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
        0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
        0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
        0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U,
    };
    uint32_t w[64];
    uint32_t a, b, c, d, e, f, g, hh;
    int i;
    for (i = 0; i < 16; i++) {
        w[i] = ((uint32_t)blk[i * 4] << 24) | ((uint32_t)blk[i * 4 + 1] << 16) |
            ((uint32_t)blk[i * 4 + 2] << 8) | (uint32_t)blk[i * 4 + 3];
    }
    for (i = 16; i < 64; i++) {
        uint32_t s0 = sha_rotr(w[i - 15], 7) ^ sha_rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = sha_rotr(w[i - 2], 17) ^ sha_rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    a = s->h[0]; b = s->h[1]; c = s->h[2]; d = s->h[3];
    e = s->h[4]; f = s->h[5]; g = s->h[6]; hh = s->h[7];
    for (i = 0; i < 64; i++) {
        uint32_t s1 = sha_rotr(e, 6) ^ sha_rotr(e, 11) ^ sha_rotr(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t s0 = sha_rotr(a, 2) ^ sha_rotr(a, 13) ^ sha_rotr(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t1 = hh + s1 + ch + k[i] + w[i];
        uint32_t t2 = s0 + maj;
        hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    s->h[0] += a; s->h[1] += b; s->h[2] += c; s->h[3] += d;
    s->h[4] += e; s->h[5] += f; s->h[6] += g; s->h[7] += hh;
}

static void sha_init(Sha256 *s)
{
    s->h[0] = 0x6a09e667U; s->h[1] = 0xbb67ae85U; s->h[2] = 0x3c6ef372U; s->h[3] = 0xa54ff53aU;
    s->h[4] = 0x510e527fU; s->h[5] = 0x9b05688cU; s->h[6] = 0x1f83d9abU; s->h[7] = 0x5be0cd19U;
    s->filled = 0;
    s->bits = 0;
}

static void sha_update(Sha256 *s, const unsigned char *p, size_t n)
{
    size_t i;
    for (i = 0; i < n; i++) {
        s->block[s->filled++] = p[i];
        if (s->filled == 64) {
            sha_block(s, s->block);
            s->bits += 512;
            s->filled = 0;
        }
    }
}

static void sha_final(Sha256 *s, unsigned char out[32])
{
    size_t i;
    s->bits += (uint64_t)s->filled * 8U;
    s->block[s->filled++] = 0x80U;
    if (s->filled > 56) {
        while (s->filled < 64) s->block[s->filled++] = 0;
        sha_block(s, s->block);
        s->filled = 0;
    }
    while (s->filled < 56) s->block[s->filled++] = 0;
    for (i = 0; i < 8; i++) s->block[56 + i] = (unsigned char)(s->bits >> (56 - 8 * i));
    sha_block(s, s->block);
    for (i = 0; i < 8; i++) {
        out[i * 4] = (unsigned char)(s->h[i] >> 24);
        out[i * 4 + 1] = (unsigned char)(s->h[i] >> 16);
        out[i * 4 + 2] = (unsigned char)(s->h[i] >> 8);
        out[i * 4 + 3] = (unsigned char)s->h[i];
    }
}

static int sha_is(const unsigned char dig[32], const char *hex)
{
    int i;
    for (i = 0; i < 32; i++) {
        unsigned int byte;
        if (sscanf(hex + (size_t)i * 2, "%2x", &byte) != 1) return 0;
        if (dig[i] != (unsigned char)byte) return 0;
    }
    return 1;
}

static void sha_require(const unsigned char dig[32], const char *hex, const char *what)
{
    int i;
    if (sha_is(dig, hex)) return;
    fprintf(stderr, "%s sha256 ", what);
    for (i = 0; i < 32; i++) fprintf(stderr, "%02x", dig[i]);
    fprintf(stderr, "\n");
    assert(0);
}

static int mask_ones(const unsigned char *mask)
{
    int count = 0;
    int index;
    for (index = 0; index < FICE_NUM_ISSUABLE; index++) if (mask[index]) count++;
    return count;
}

static void gas_wire(Env *env, int players, float obs[][FICE_OBS_SIZE], float *action,
                     float *reward, float *terminal, unsigned char mask[][FICE_NUM_MACROS])
{
    int player;
    memset(env, 0, sizeof(*env));
    for (player = 0; player < players; player++) {
        memset(mask[player], 1, FICE_NUM_ISSUABLE);
        env->agents[player].observations = obs[player];
        env->agents[player].actions = &action[player];
        env->agents[player].rewards = &reward[player];
        env->agents[player].terminals = &terminal[player];
        env->agents[player].action_mask = mask[player];
    }
}

static void gas_kwargs(Dict *kwargs, int num_agents, int num_bots, int gas_frames, int round_frames)
{
    memset(kwargs, 0, sizeof(*kwargs));
    dict_set(kwargs, "num_agents", num_agents);
    dict_set(kwargs, "num_bots", num_bots);
    dict_set(kwargs, "bot_policy", 0);
    dict_set(kwargs, "rounds", 1);
    dict_set(kwargs, "round_frames", round_frames);
    dict_set(kwargs, "max_hp", 400);
    dict_set(kwargs, "delay", FICE_DELAY);
    dict_set(kwargs, "action_repeat", 4);
    dict_set(kwargs, "hp_shaping", 0.0);
    dict_set(kwargs, "seed", 1);
    dict_set(kwargs, "gas_frames", gas_frames);
    /* The frozen mask hash is the pre-8.10d clock. Training and env_eval
     * default java_round_start to 1; this stream stays on 0. */
    dict_set(kwargs, "java_round_start", 0);
    dict_set_str(kwargs, "char_p1", "ZEN");
    dict_set_str(kwargs, "char_p2", "ZEN");
}

static void gas_step_neutral(Env *env, float *action, int steps)
{
    int i;
    for (i = 0; i < steps; i++) {
        action[0] = 0.0f;
        if (env->num_agents > 1) action[1] = 0.0f;
        puf_step(env);
    }
}

static void gas_expect_exact(const unsigned char *mask, const int *indices, int n)
{
    unsigned char expect[FICE_NUM_MACROS] = {0};
    int i;
    for (i = 0; i < n; i++) expect[indices[i]] = 1U;
    assert(memcmp(mask, expect, FICE_NUM_ISSUABLE) == 0);
}

/* PHASE8.md Task B1. Both seats, frames 0..1999, the mask before each of
 * 2000 neutral steps. delay 14, seed 1, ZEN vs ZEN, gas_frames 0.
 * Frozen against the build before the curriculum AND. */
#define GAS_MASK_SHA "6dd9c772e052bd6b777a18be0303f16e9fa296f3034ef0e15decdb9bf78d5444"

static void gas_curriculum(void)
{
    char previous[4096];
    unsigned char abc[32];
    Sha256 sha;
    static const int frame0[] = {0, 1, 3, 6, 8, 14};
    Env env;
    Dict kwargs;
    float obs[2][FICE_OBS_SIZE] = {{0}};
    float action[2] = {0}, reward[2] = {0}, terminal[2] = {0};
    unsigned char mask[2][FICE_NUM_MACROS] = {{0}};
    int frame;
    sha_init(&sha);
    sha_update(&sha, (const unsigned char *)"abc", 3);
    sha_final(&sha, abc);
    sha_require(abc, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "abc");
    assert(getcwd(previous, sizeof(previous)) != NULL);
    assert(chdir("third_party/PufferLib") == 0);

    gas_wire(&env, 2, obs, action, reward, terminal, mask);
    gas_kwargs(&kwargs, 2, 0, 400, 3600);
    puf_init(&env, &kwargs);
    dict_clear(&kwargs);
    puf_reset(&env);
    assert(env.frames_total == 0);
    assert(env.gas_level == 2);
    gas_expect_exact(env.masks[0], frame0, 6);
    gas_expect_exact(env.masks[1], frame0, 6);
    gas_step_neutral(&env, action, 200);
    assert(env.frames_total == 200);
    assert(env.gas_level == 1);
    assert(mask_ones(env.masks[0]) == 19);
    assert(mask_ones(env.masks[1]) == 19);
    gas_step_neutral(&env, action, 50);
    assert(env.frames_total == 250);
    assert(mask_ones(env.masks[0]) == 19);
    puf_reset(&env);
    assert(env.frames_total == 250);
    assert(env.gas_level == 1);
    assert(mask_ones(env.masks[0]) == 19);
    assert(mask_ones(env.masks[1]) == 19);
    gas_step_neutral(&env, action, 150);
    assert(env.frames_total == 400);
    assert(env.gas_level == 0);
    assert(mask_ones(env.masks[0]) == 26);
    assert(mask_ones(env.masks[1]) == 26);
    puf_reset(&env);
    assert(env.frames_total == 400);
    assert(mask_ones(env.masks[0]) == 26);

    gas_wire(&env, 1, obs, action, reward, terminal, mask);
    gas_kwargs(&kwargs, 1, 1, 400, 3600);
    puf_init(&env, &kwargs);
    dict_clear(&kwargs);
    puf_reset(&env);
    assert(env.gas_level == 0);
    assert(mask_ones(env.masks[0]) == 26);

    gas_wire(&env, 2, obs, action, reward, terminal, mask);
    gas_kwargs(&kwargs, 2, 0, 0, 3600);
    puf_init(&env, &kwargs);
    dict_clear(&kwargs);
    puf_reset(&env);
    sha_init(&sha);
    for (frame = 0; frame < 2000; frame++) {
        sha_update(&sha, env.masks[0], FICE_NUM_ISSUABLE);
        sha_update(&sha, env.masks[1], FICE_NUM_ISSUABLE);
        action[0] = 0.0f;
        action[1] = 0.0f;
        puf_step(&env);
    }
    sha_final(&sha, abc);
    sha_require(abc, GAS_MASK_SHA, "gas_frames 0 mask stream");

    gas_wire(&env, 2, obs, action, reward, terminal, mask);
    gas_kwargs(&kwargs, 2, 0, 400, 60);
    puf_init(&env, &kwargs);
    dict_clear(&kwargs);
    puf_reset(&env);
    gas_step_neutral(&env, action, 80);
    assert(env.log.n == 1.0f);
    assert(env.log.gas_level == 2.0f);
    {
        Dict out = {0};
        puf_log(&env.log, &out);
        assert(dict_get(&out, "gas_level") == 2.0);
        dict_clear(&out);
    }

    assert(chdir(previous) == 0);
}

static void wire_pair(Env *env, float obs[2][FICE_OBS_SIZE], float action[2],
                      float reward[2], float terminal[2],
                      unsigned char mask[2][FICE_NUM_MACROS],
                      int rounds, int round_frames) {
    FiceConfig config;
    char error[256];
    int player;
    memset(env, 0, sizeof(*env));
    for (player = 0; player < 2; ++player) {
        env->agents[player].observations = obs[player];
        env->agents[player].actions = &action[player];
        env->agents[player].rewards = &reward[player];
        env->agents[player].terminals = &terminal[player];
        env->agents[player].action_mask = mask[player];
    }
    env->num_agents = 2;
    env->bot_seat = -1;
    env->rounds = rounds;
    env->round_frames = round_frames;
    env->delay = 0;
    env->action_repeat = 4;
    assert(fice_load_char("third_party/FightingICE7.1/data/characters", "ZEN",
                          &env->chars[0], error, (int)sizeof(error)) == 0);
    assert(fice_load_char("third_party/FightingICE7.1/data/characters", "ZEN",
                          &env->chars[1], error, (int)sizeof(error)) == 0);
    fice_config_default(&config);
    config.rounds = rounds;
    config.round_frames = round_frames;
    fice_init(&env->game, &config, &env->chars[0], &env->chars[1]);
    puf_reset(env);
}

/* Task 1.2. One round keeps decision_tick identical to tick. Two rounds
 * keep counting tick through the boundary, restart decision_tick, and do
 * not emit the tail of a three-key macro into the next round. */
static void round_control(void) {
    Env env;
    float obs[2][FICE_OBS_SIZE] = {{0}};
    float action[2] = {0}, reward[2] = {0}, terminal[2] = {0};
    unsigned char mask[2][FICE_NUM_MACROS] = {{0}};
    int special = fice_action_index(FICE_A_STAND_D_DF_FA);
    int walk = fice_action_index(FICE_A_FORWARD_WALK);
    FiceKey spec0[3], spec1[3];
    int slot;
    assert(special > 0 && walk > 0);

    wire_pair(&env, obs, action, reward, terminal, mask, 1, 7);
    for (;;) {
        puf_step(&env);
        assert(env.decision_tick == env.tick);
        if (env.boundary_reached) break;
    }
    assert(env.log.episode_length == 7.0f);
    assert(env.round_boundary_reached == 0);

    wire_pair(&env, obs, action, reward, terminal, mask, 2, 2);
    assert(mask[0][special] == 1U && mask[1][special] == 1U);
    assert(fice_action_keys(special, true, spec0) == 3);
    assert(fice_action_keys(special, false, spec1) == 3);
    action[0] = action[1] = (float)special;
    puf_step(&env);
    assert(env.tick == 1 && env.decision_tick == 1);
    assert(env.latched_action[0] == special && env.latched_action[1] == special);
    for (slot = 0; slot < 3; ++slot) {
        assert(env.latched_keys[0][slot] == spec0[slot]);
        assert(env.latched_keys[1][slot] == spec1[slot]);
    }
    puf_step(&env);
    assert(env.boundary_reached == 0 && env.round_boundary_reached == 1);
    assert(env.tick == 2 && env.decision_tick == 0);
    assert(env.log.episode_length == 0.0f);
    assert(reward[0] == 0.0f && reward[1] == 0.0f);
    assert(terminal[0] == 0.0f && terminal[1] == 0.0f);
    for (slot = 0; slot < 2; ++slot) {
        assert(env.latched_action[slot] == 0);
        assert(env.latched_keys[slot][0] == 0);
        assert(env.latched_keys[slot][1] == 0);
        assert(env.latched_keys[slot][2] == 0);
    }
    action[0] = action[1] = (float)walk;
    puf_step(&env);
    assert(env.round_boundary_reached == 0);
    assert(env.tick == 3 && env.decision_tick == 1);
    assert(env.game.n_hist == 1);
    assert(env.game.hist[0][0] == FICE_KEY_R);
    assert(env.game.hist[0][1] == FICE_KEY_L);
    assert(env.game.hist[0][0] != spec0[2]);
    assert(env.game.hist[0][1] != spec1[2]);
    while (!env.boundary_reached) {
        action[0] = action[1] = 0.0f;
        puf_step(&env);
    }
    assert(env.log.episode_length == 4.0f);
    assert(env.tick == 0 && env.decision_tick == 0);
}

static void assert_key_bits_at(const float *obs, int base, FiceKey key) {
    static const unsigned char bits[7] = {
        FICE_KEY_A, FICE_KEY_B, FICE_KEY_C, FICE_KEY_U, FICE_KEY_D, FICE_KEY_L, FICE_KEY_R
    };
    int bit;
    for (bit = 0; bit < 7; ++bit) {
        float want = (key & bits[bit]) != 0 ? 1.0f : 0.0f;
        assert(obs[base + bit] == want);
    }
}

static void assert_key_bits(const float *obs, FiceKey key) {
    assert_key_bits_at(obs, FICE_OBS_CTRL_KEY, key);
}

static int neutral_only(const unsigned char *mask);

/* Dash is issuable index 2, a three-key macro. The first four frames are
 * still an empty delayed view, so walls stay zero while the controller
 * block follows the emission. The observation read before a step does not
 * yet contain the macro that step chooses. */
static void controller_context(void) {
    Env env;
    float obs[2][FICE_OBS_SIZE] = {{0}}, action[2] = {0}, reward[2] = {0}, terminal[2] = {0};
    unsigned char mask[2][FICE_NUM_MACROS] = {{0}};
    FiceKey keys[3] = {0};
    int phase;
    int guard = 0;
    set_up(&env, obs, action, reward, terminal, mask);
    assert(obs[0][FICE_OBS_CTRL_VALID] == 0.0f);
    assert(obs[0][FICE_OBS_EMPTY] == 1.0f);
    assert(fice_action_keys(2, true, keys) == 3);
    action[0] = 2.0f;
    action[1] = 0.0f;
    assert(obs[0][FICE_OBS_CTRL_MACRO + 2] == 0.0f);
    for (phase = 0; phase < 4; ++phase) {
        FiceKey key = phase < 3 ? keys[phase] : 0;
        puf_step(&env);
        assert(obs[0][FICE_OBS_EMPTY] == 1.0f);
        assert(obs[0][FICE_OBS_FORWARD_WALL] == 0.0f);
        assert(obs[0][FICE_OBS_BACK_WALL] == 0.0f);
        assert(obs[0][FICE_OBS_FLOOR] == 0.0f);
        assert(obs[0][FICE_OBS_CTRL_VALID] == 1.0f);
        assert(obs[0][FICE_OBS_CTRL_PHASE] == (float)phase / 3.0f);
        assert(obs[0][FICE_OBS_CTRL_MACRO + 2] == 1.0f);
        assert_key_bits(obs[0], key);
    }
    while (!env.round_boundary_reached && !env.boundary_reached) {
        puf_step(&env);
        assert(++guard < 1000);
    }
    assert(env.round_boundary_reached);
    assert(obs[0][FICE_OBS_CTRL_VALID] == 0.0f);
    assert(obs[0][FICE_OBS_CTRL_MACRO + 2] == 0.0f);
    assert(obs[0][FICE_OBS_HIST_MACRO + 2 * FICE_NUM_ISSUABLE + 2] == 0.0f);
}

/* The newest of the twelve key slots and the newest of the three macro
 * slots follow the emission. Older slots stay zero until the ring fills.
 * The legality block is the delayed state's mask, including on a frame
 * where decision_mask has already forced the action mask to neutral. */
static void pending_inputs(void) {
    Env env;
    float obs[2][FICE_OBS_SIZE] = {{0}}, action[2] = {0}, reward[2] = {0}, terminal[2] = {0};
    unsigned char mask[2][FICE_NUM_MACROS] = {{0}};
    unsigned char state_mask[FICE_NUM_MACROS];
    FiceKey keys[3] = {0};
    int slot;
    int step;
    int index;
    set_up(&env, obs, action, reward, terminal, mask);
    fice_action_mask_empty(state_mask);
    for (index = 0; index < FICE_NUM_ISSUABLE; ++index) {
        assert(obs[0][FICE_OBS_LEGAL + index] == (state_mask[index] ? 1.0f : 0.0f));
    }
    assert(fice_action_keys(2, true, keys) == 3);
    action[0] = 2.0f;
    action[1] = 0.0f;
    puf_step(&env);
    for (slot = 0; slot < 11; ++slot) assert_key_bits_at(obs[0], FICE_OBS_HIST_KEY + slot * 7, 0);
    assert_key_bits_at(obs[0], FICE_OBS_HIST_KEY + 11 * 7, keys[0]);
    for (index = 0; index < FICE_NUM_ISSUABLE; ++index) {
        assert(obs[0][FICE_OBS_HIST_MACRO + index] == 0.0f);
        assert(obs[0][FICE_OBS_HIST_MACRO + FICE_NUM_ISSUABLE + index] == 0.0f);
        assert(obs[0][FICE_OBS_HIST_MACRO + 2 * FICE_NUM_ISSUABLE + index] == (index == 2 ? 1.0f : 0.0f));
    }
    for (step = 1; step < 13; ++step) {
        if (env.decision_tick % env.action_repeat == 0) action[0] = 0.0f;
        puf_step(&env);
    }
    assert_key_bits_at(obs[0], FICE_OBS_HIST_KEY, keys[1]);
    assert(obs[0][FICE_OBS_HIST_MACRO + 2 * FICE_NUM_ISSUABLE + 2] == 0.0f);
    assert(obs[0][FICE_OBS_HIST_MACRO + 2 * FICE_NUM_ISSUABLE] == 1.0f);
    env.decision_mask = 1;
    while (env.decision_tick % env.action_repeat == 0) puf_step(&env);
    fice_env_observations(&env);
    assert(neutral_only(env.masks[0]));
    fice_action_mask_empty(state_mask);
    for (index = 0; index < FICE_NUM_ISSUABLE; ++index) {
        assert(obs[0][FICE_OBS_LEGAL + index] == (state_mask[index] ? 1.0f : 0.0f));
    }
    puf_reset(&env);
    for (index = FICE_OBS_HIST_KEY; index < FICE_OBS_LEGAL; ++index) assert(obs[0][index] == 0.0f);
}

static int neutral_only(const unsigned char *mask) {
    int i;
    if (mask[0] != 1) return 0;
    for (i = 1; i < FICE_NUM_ISSUABLE; ++i) if (mask[i]) return 0;
    return 1;
}

/* Task 4.1. decision_mask 0 matches a dict that omits the key, for 2,000
 * steps, both seats. decision_mask 1 is neutral-only on phases 1, 2 and 3,
 * and matches the mask-off env on phase 0, including after a nonterminal
 * round reset. */
static void decision_mask_rule(void) {
    char previous[4096];
    Env on, off, plain;
    Dict kw_on, kw_off, kw_plain;
    float obs_on[2][FICE_OBS_SIZE] = {{0}}, obs_off[2][FICE_OBS_SIZE] = {{0}};
    float obs_plain[2][FICE_OBS_SIZE] = {{0}};
    float act_on[2] = {0}, act_off[2] = {0}, act_plain[2] = {0};
    float rew_on[2] = {0}, rew_off[2] = {0}, rew_plain[2] = {0};
    float term_on[2] = {0}, term_off[2] = {0}, term_plain[2] = {0};
    unsigned char mask_on[2][FICE_NUM_MACROS] = {{0}};
    unsigned char mask_off[2][FICE_NUM_MACROS] = {{0}};
    unsigned char mask_plain[2][FICE_NUM_MACROS] = {{0}};
    int step, player, phase, saw_boundary = 0;
    int saw_phase[4] = {0};

    assert(getcwd(previous, sizeof(previous)) != NULL);
    assert(chdir("third_party/PufferLib") == 0);

    gas_wire(&plain, 2, obs_plain, act_plain, rew_plain, term_plain, mask_plain);
    gas_kwargs(&kw_plain, 2, 0, 0, 3600);
    puf_init(&plain, &kw_plain);
    dict_clear(&kw_plain);
    assert(plain.decision_mask == 0);
    puf_reset(&plain);

    gas_wire(&off, 2, obs_off, act_off, rew_off, term_off, mask_off);
    gas_kwargs(&kw_off, 2, 0, 0, 3600);
    dict_set(&kw_off, "decision_mask", 0);
    puf_init(&off, &kw_off);
    dict_clear(&kw_off);
    assert(off.decision_mask == 0);
    puf_reset(&off);

    for (step = 0; step < 2000; ++step) {
        for (player = 0; player < 2; ++player) {
            assert(memcmp(plain.masks[player], off.masks[player], FICE_NUM_ISSUABLE) == 0);
            assert(memcmp(mask_plain[player], mask_off[player], FICE_NUM_ISSUABLE) == 0);
        }
        act_plain[0] = act_plain[1] = 0.0f;
        act_off[0] = act_off[1] = 0.0f;
        puf_step(&plain);
        puf_step(&off);
    }

    gas_wire(&on, 2, obs_on, act_on, rew_on, term_on, mask_on);
    gas_kwargs(&kw_on, 2, 0, 0, 12);
    dict_set(&kw_on, "rounds", 2);
    dict_set(&kw_on, "decision_mask", 1);
    puf_init(&on, &kw_on);
    dict_clear(&kw_on);
    assert(on.decision_mask == 1);
    assert(on.action_repeat == 4);

    gas_wire(&off, 2, obs_off, act_off, rew_off, term_off, mask_off);
    gas_kwargs(&kw_off, 2, 0, 0, 12);
    dict_set(&kw_off, "rounds", 2);
    puf_init(&off, &kw_off);
    dict_clear(&kw_off);
    assert(off.decision_mask == 0);

    puf_reset(&on);
    puf_reset(&off);
    for (step = 0; step < 40 && !on.boundary_reached; ++step) {
        phase = on.decision_tick % on.action_repeat;
        assert(off.decision_tick == on.decision_tick);
        saw_phase[phase] = 1;
        for (player = 0; player < 2; ++player) {
            if (phase == 0) {
                assert(memcmp(on.masks[player], off.masks[player], FICE_NUM_ISSUABLE) == 0);
                assert(memcmp(mask_on[player], mask_off[player], FICE_NUM_ISSUABLE) == 0);
            } else {
                assert(neutral_only(on.masks[player]));
                assert(neutral_only(mask_on[player]));
                assert(memcmp(on.masks[player], off.masks[player], FICE_NUM_ISSUABLE) != 0);
            }
        }
        act_on[0] = act_on[1] = 0.0f;
        act_off[0] = act_off[1] = 0.0f;
        puf_step(&on);
        puf_step(&off);
        if (on.round_boundary_reached) {
            saw_boundary = 1;
            assert(!on.boundary_reached);
            assert(on.decision_tick == 0);
            assert(memcmp(on.masks[0], off.masks[0], FICE_NUM_ISSUABLE) == 0);
            assert(memcmp(on.masks[1], off.masks[1], FICE_NUM_ISSUABLE) == 0);
            memset(saw_phase, 0, sizeof(saw_phase));
        }
    }
    assert(saw_boundary);
    assert(saw_phase[0] && saw_phase[1] && saw_phase[2] && saw_phase[3]);
    assert(chdir(previous) == 0);
}

/* Task 6.6a. A two-agent env whose bot_seat is the scripted bot matches
 * the ladder env (one agent, that bot on the other seat) for a full
 * episode: both HPs, both x, the round, and the round result. The bot
 * seat's action buffer is garbage, so a match means it was ignored. */
static void load_zen_match(Env *env) {
    char error[256];
    FiceConfig config;
    assert(fice_load_char("third_party/FightingICE7.1/data/characters", "ZEN",
                          &env->chars[0], error, (int)sizeof(error)) == 0);
    assert(fice_load_char("third_party/FightingICE7.1/data/characters", "ZEN",
                          &env->chars[1], error, (int)sizeof(error)) == 0);
    fice_config_default(&config);
    config.rounds = 1;
    config.round_frames = 3600;
    fice_init(&env->game, &config, &env->chars[0], &env->chars[1]);
}

static void bot_seat_one(int bot, int bot_seat_i) {
    int policy_seat = 1 - bot_seat_i;
    Env pair, ladder;
    float pobs[2][FICE_OBS_SIZE] = {{0}}, paction[2] = {0}, preward[2] = {0}, pterm[2] = {0};
    unsigned char pmask[2][FICE_NUM_MACROS] = {{0}};
    float lobs[FICE_OBS_SIZE] = {0}, laction = 0, lreward = 0, lterm = 0;
    unsigned char lmask[FICE_NUM_MACROS] = {0};
    int player, steps;
    memset(&pair, 0, sizeof(pair));
    memset(&ladder, 0, sizeof(ladder));
    pair.bot_seat = -1;
    ladder.bot_seat = -1;
    for (player = 0; player < 2; ++player) {
        pair.agents[player].observations = pobs[player];
        pair.agents[player].actions = &paction[player];
        pair.agents[player].rewards = &preward[player];
        pair.agents[player].terminals = &pterm[player];
        pair.agents[player].action_mask = pmask[player];
    }
    ladder.agents[0].observations = lobs;
    ladder.agents[0].actions = &laction;
    ladder.agents[0].rewards = &lreward;
    ladder.agents[0].terminals = &lterm;
    ladder.agents[0].action_mask = lmask;
    pair.num_agents = 2;
    pair.rounds = 1;
    pair.round_frames = 3600;
    pair.delay = FICE_DELAY;
    pair.action_repeat = 4;
    ladder.num_agents = 1;
    ladder.num_bots = 1;
    ladder.rounds = 1;
    ladder.round_frames = 3600;
    ladder.delay = FICE_DELAY;
    ladder.action_repeat = 4;
    load_zen_match(&pair);
    load_zen_match(&ladder);
    puf_set_bot_seat(&pair, bot_seat_i, bot);
    puf_set_bot_policy(&ladder, bot);
    puf_set_policy_seat(&ladder, policy_seat);
    pair.rng = 42u;
    ladder.rng = 42u;
    puf_reset(&pair);
    puf_reset(&ladder);
    pair.rng = 42u;
    ladder.rng = 42u;
    for (steps = 0; steps < 20000; ++steps) {
        int script = (steps * 5 + 3) % FICE_NUM_ISSUABLE;
        paction[policy_seat] = (float)script;
        paction[bot_seat_i] = 99.0f;
        laction = (float)script;
        puf_step(&pair);
        puf_step(&ladder);
        if (pair.game.s.f[0].hp != ladder.game.s.f[0].hp
                || pair.game.s.f[1].hp != ladder.game.s.f[1].hp
                || pair.game.s.f[0].x != ladder.game.s.f[0].x
                || pair.game.s.f[1].x != ladder.game.s.f[1].x
                || pair.game.s.round != ladder.game.s.round
                || pair.boundary_reached != ladder.boundary_reached) {
            fprintf(stderr,
                "bot %d seat %d step %d pair hp %d/%d x %d/%d round %d end %d; "
                "ladder hp %d/%d x %d/%d round %d end %d\n",
                bot, bot_seat_i, steps,
                pair.game.s.f[0].hp, pair.game.s.f[1].hp,
                pair.game.s.f[0].x, pair.game.s.f[1].x,
                pair.game.s.round, pair.boundary_reached,
                ladder.game.s.f[0].hp, ladder.game.s.f[1].hp,
                ladder.game.s.f[0].x, ladder.game.s.f[1].x,
                ladder.game.s.round, ladder.boundary_reached);
            assert(0);
        }
        if (pair.boundary_reached) break;
    }
    if (!pair.boundary_reached || pair.last_hp[0] != ladder.last_hp[0]
            || pair.last_hp[1] != ladder.last_hp[1]
            || pair.round_wins[0] != ladder.round_wins[0]
            || pair.round_wins[1] != ladder.round_wins[1]) {
        fprintf(stderr,
            "bot %d seat %d ended %d last_hp %d/%d vs %d/%d wins %.1f/%.1f vs %.1f/%.1f\n",
            bot, bot_seat_i, pair.boundary_reached,
            pair.last_hp[0], pair.last_hp[1], ladder.last_hp[0], ladder.last_hp[1],
            pair.round_wins[0], pair.round_wins[1],
            ladder.round_wins[0], ladder.round_wins[1]);
        assert(pair.boundary_reached);
        assert(pair.last_hp[0] == ladder.last_hp[0] && pair.last_hp[1] == ladder.last_hp[1]);
        assert(pair.round_wins[0] == ladder.round_wins[0]
               && pair.round_wins[1] == ladder.round_wins[1]);
    }
}

static void bot_seat_matches_ladder(void) {
    int bot, seat;
    for (bot = 8; bot <= 9; ++bot)
        for (seat = 0; seat < 2; ++seat) bot_seat_one(bot, seat);
}

/* Task 8.10d. ZEN mirror, scripted forward-walk. Frame 0 has no agent
 * input. The key chosen at iteration i is the key applied at frame i+1.
 * The call on the ending frame is not applied in that round: it is frame
 * 0 of the next round, or it is dropped when the match is over. KO arms
 * the same hold on the frame HP reaches 0. */
static void java_round_wire(Env *env, float obs[2][FICE_OBS_SIZE], float action[2],
                            float reward[2], float terminal[2],
                            unsigned char mask[2][FICE_NUM_MACROS],
                            int rounds, int round_frames, int java_round_start) {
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
    env->rounds = rounds;
    env->round_frames = round_frames;
    env->delay = FICE_DELAY;
    env->action_repeat = 4;
    env->mirror_spawn = 1;
    env->java_round_start = java_round_start;
    assert(fice_load_char("third_party/FightingICE7.1/data/characters", "ZEN",
                          &env->chars[0], error, (int)sizeof(error)) == 0);
    assert(fice_load_char("third_party/FightingICE7.1/data/characters", "ZEN",
                          &env->chars[1], error, (int)sizeof(error)) == 0);
    fice_config_default(&config);
    config.rounds = rounds;
    config.round_frames = round_frames;
    fice_init(&env->game, &config, &env->chars[0], &env->chars[1]);
    puf_reset(env);
}

static void java_round_start_schedule(void) {
    Env env;
    float obs[2][FICE_OBS_SIZE] = {{0}};
    float action[2] = {1.0f, 1.0f};
    float reward[2] = {0}, terminal[2] = {0};
    unsigned char mask[2][FICE_NUM_MACROS] = {{0}};
    FiceKey expect[2][3];
    int player, step;

    for (player = 0; player < 2; ++player) {
        assert(fice_action_keys(1, fice_empty_front(player), expect[player]) >= 0);
        assert(expect[player][0] != 0);
    }

    java_round_wire(&env, obs, action, reward, terminal, mask, 1, 40, 0);
    assert(env.game.next_frame == 0);
    assert(env.game.s.frame == 0);
    assert(env.decision_tick == 0);
    puf_step(&env);
    assert(env.game.s.frame == 0);
    assert(env.decision_tick == 1);
    assert(env.game.n_hist == 1);
    assert(env.game.hist[0][0] == expect[0][0]);
    assert(env.game.hist[0][1] == expect[1][0]);

    java_round_wire(&env, obs, action, reward, terminal, mask, 2, 5, 1);
    assert(env.game.s.frame == 0);
    assert(env.decision_tick == 0);
    assert(env.game.next_frame == 1);
    assert(env.game.n_hist == 1);
    assert(env.game.hist[0][0] == 0 && env.game.hist[0][1] == 0);
    for (step = 0; step < 4; ++step) {
        assert(env.decision_tick == env.game.s.frame);
        puf_step(&env);
        if (step < 3) {
            assert(env.java_hold == 0);
            assert(env.decision_tick == env.game.s.frame);
            assert(env.game.hist[env.game.s.frame][0] == expect[0][step]);
            assert(env.game.hist[env.game.s.frame][1] == expect[1][step]);
        }
    }
    assert(env.java_hold == 1);
    assert(env.java_hold_game == 0);
    assert(env.game.s.frame == 4);
    assert(env.decision_tick == 4);
    assert(env.round_boundary_reached == 0);
    puf_step(&env);
    assert(env.round_boundary_reached == 1);
    assert(env.boundary_reached == 0);
    assert(env.game.s.round == 2);
    assert(env.game.s.frame == 0);
    assert(env.decision_tick == 0);
    assert(env.game.hist[0][0] == expect[0][0]);
    assert(env.game.hist[0][1] == expect[1][0]);

    java_round_wire(&env, obs, action, reward, terminal, mask, 1, 5, 1);
    for (step = 0; step < 4; ++step) puf_step(&env);
    assert(env.java_hold_game == 1);
    assert(env.game.s.frame == 4);
    puf_step(&env);
    assert(env.boundary_reached == 1);
    assert(env.log.n == 1.0f);
    assert(env.game.s.frame == 0);
    assert(env.game.hist[0][0] == 0 && env.game.hist[0][1] == 0);

    java_round_wire(&env, obs, action, reward, terminal, mask, 2, 3600, 1);
    for (step = 0; step < 3; ++step) puf_step(&env);
    assert(env.game.s.frame == 3);
    env.game.s.f[1].hp = 0;
    puf_step(&env);
    assert(env.java_hold == 1);
    assert(env.java_hold_game == 0);
    assert(env.game.s.frame == 4);
    assert(env.round_end_hp[1] <= 0);
    assert(env.boundary_reached == 0);
    puf_step(&env);
    assert(env.round_boundary_reached == 1);
    assert(env.game.s.round == 2);
    assert(env.game.s.frame == 0);
    assert(env.game.hist[0][0] == expect[0][0]);
    assert(env.game.hist[0][1] == expect[1][0]);
}

/* Task 9.1b. Spec 5 fills the tail on a decision row and copies that
 * block onto the frames until the next decision. The own-key ring is
 * checked from fice_env_observations, so every step of this run is in
 * the invariant. */
static void spec5_projection(void) {
    Env env;
    float obs[2][FICE_OBS_SIZE];
    float action[2], reward[2], terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS];
    float saved[2][FICE_OBS_V2_SIZE + 2];
    int step;
    int decisions = 0;
    int repeats = 0;
    int filled = 0;
    set_up(&env, obs, action, reward, terminal, mask);
    env.delay = 8;
    env.java_round_start = 1;
    env.obs_spec = 5;
    env.obs_width = FICE_OBS_V5_SIZE;
    fice_env_init_scratch(&env);
    puf_reset(&env);
    /* Reset's observation is a decision row: decision_tick is 0. */
    assert(env.decision_tick % env.action_repeat == 0);
    memcpy(saved[0], obs[0] + FICE_OBS_PROJ, sizeof(saved[0]));
    memcpy(saved[1], obs[1] + FICE_OBS_PROJ, sizeof(saved[1]));
    assert(obs[0][FICE_OBS_PROJ_DELAY] == 8.0f / 16.0f);
    decisions = 1;
    for (step = 0; step < 48; ++step) {
        int decision;
        action[0] = 0.0f;
        action[1] = 0.0f;
        puf_step(&env);
        decision = env.decision_tick % env.action_repeat == 0;
        if (decision) {
            memcpy(saved[0], obs[0] + FICE_OBS_PROJ, sizeof(saved[0]));
            memcpy(saved[1], obs[1] + FICE_OBS_PROJ, sizeof(saved[1]));
            assert(obs[0][FICE_OBS_PROJ_DELAY] == 8.0f / 16.0f);
            assert(obs[1][FICE_OBS_PROJ_DELAY] == 8.0f / 16.0f);
            if (obs[0][FICE_OBS_PROJ_VALID] == 1.0f) filled = 1;
            decisions++;
        } else {
            assert(memcmp(obs[0] + FICE_OBS_PROJ, saved[0], sizeof(saved[0])) == 0);
            assert(memcmp(obs[1] + FICE_OBS_PROJ, saved[1], sizeof(saved[1])) == 0);
            repeats++;
        }
    }
    assert(decisions > 0 && repeats > 0 && filled);
    puf_close(&env);
}

int main(int argc, char **argv) {
    int matches = argc == 2 && strcmp(argv[1], "--soak") == 0 ? 100000 : 1000;
    random_matches(matches);
    if (matches == 1000) {
        controller_context();
        pending_inputs();
        round_control();
        determinism(); mask_invariant(); seat_symmetry(); corner_both_walls();
        mirror_spawn_swaps(); seat_reward_is_the_policys(); bot_seat_matches_ladder();
        gas_curriculum();
        decision_mask_rule();
        java_round_start_schedule();
        spec5_projection();
        config_kwargs();
    }
    puts("env smoke: ok");
    return 0;
}
