/* 17.6a-env. Closed-form checks of the style reward terms on a hand-built env, and off-is-identical stepping. */
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include "fice.h"

static void kw(Dict *k, int agents, int bots, const char *key, double v) {
    dict_set(k, "num_agents", agents); dict_set(k, "num_bots", bots);
    dict_set(k, "bot_policy", FICE_BOT_RANDOM);
    dict_set(k, "rounds", 1); dict_set(k, "round_frames", 600); dict_set(k, "max_hp", 400);
    dict_set(k, "delay", FICE_DELAY); dict_set(k, "action_repeat", 4); dict_set(k, "hp_shaping", 0.0);
    dict_set(k, "seed", 5);
    dict_set_str(k, "char_p1", "ZEN"); dict_set_str(k, "char_p2", "ZEN");
    if (key) dict_set(k, key, v);
}

static int close_to(float a, float b) { return fabsf(a - b) < 1e-6f; }

int main(void) {
    assert(chdir("third_party/PufferLib") == 0);
    /* Closed forms. dealt: opponent lost 40 HP; taken: this seat lost 100 HP; max_hp 400, R 600. */
    {
        Dict k = {0};
        Env env = {0};
        float obs[FICE_OBS_SIZE] = {0}, act = 0, rew = 0, term = 0;
        unsigned char mask[FICE_NUM_MACROS] = {0};
        int before[2] = {400, 400};
        kw(&k, 1, 1, NULL, 0);
        env.agents[0].observations = obs; env.agents[0].actions = &act; env.agents[0].rewards = &rew;
        env.agents[0].terminals = &term; env.agents[0].action_mask = mask;
        puf_init(&env, &k);
        puf_reset(&env);
        assert(!fice_env_style_on(&env) && env.style_dist_pref == 200.0f);
        env.game.s.f[0].hp = 400 - 100;  /* seat 0 took 100 */
        env.game.s.f[1].hp = 400 - 40;   /* seat 1 took 40 */
        float far = 1000.0f;
        env.style_dealt = 1.0f;
        assert(close_to(fice_env_style_term(&env, 0, before, far), 40.0f / 400.0f));
        assert(close_to(fice_env_style_term(&env, 1, before, far), 100.0f / 400.0f));
        env.style_dealt = 0.0f; env.style_taken = 1.0f;
        assert(close_to(fice_env_style_term(&env, 0, before, far), -100.0f / 400.0f));
        env.style_taken = -0.5f;
        assert(close_to(fice_env_style_term(&env, 0, before, far), 50.0f / 400.0f));
        env.style_taken = 0.0f; env.style_time = 0.5f;
        assert(close_to(fice_env_style_term(&env, 0, before, far), -0.5f / 600.0f));
        env.style_time = 0.0f; env.style_dist = 0.5f; env.style_dist_pref = 200.0f;
        assert(close_to(fice_env_style_term(&env, 0, before, 0.0f), -0.5f / 600.0f));            /* on top of them */
        assert(close_to(fice_env_style_term(&env, 0, before, 100.0f), -0.5f / 600.0f * 0.5f));   /* halfway */
        assert(close_to(fice_env_style_term(&env, 0, before, 200.0f), 0.0f));                     /* at pref */
        assert(close_to(fice_env_style_term(&env, 0, before, 500.0f), 0.0f));                     /* beyond: no bonus */
        /* HP that goes up (a restore) is never negative dealt or taken. */
        env.style_dist = 0.0f; env.style_dealt = 1.0f; env.style_taken = 1.0f;
        env.game.s.f[0].hp = 410; env.game.s.f[1].hp = 410;
        assert(close_to(fice_env_style_term(&env, 0, before, far), 0.0f));
        puf_close(&env); dict_clear(&k);
    }
    /* Stepping. 1 agent + 1 bot: the style cost lands on the agent seat only, one frame at a time. A key absent and a
     * key at
     * zero are the same env; style_time moves the return by exactly -style_time/R per engine frame. */
    {
        Dict ka = {0}, kb = {0}, kc = {0};
        Env ea = {0}, eb = {0}, ec = {0};
        float oa[FICE_OBS_SIZE] = {0}, ob[FICE_OBS_SIZE] = {0}, oc[FICE_OBS_SIZE] = {0};
        float aa = 0, ab = 0, ac = 0, ra = 0, rb = 0, rc = 0, ta = 0, tb = 0, tc = 0;
        unsigned char ma[FICE_NUM_MACROS] = {0}, mb[FICE_NUM_MACROS] = {0}, mc[FICE_NUM_MACROS] = {0};
        double sum_a = 0, sum_c = 0;
        kw(&ka, 1, 1, NULL, 0);
        kw(&kb, 1, 1, "style_time", 0.0);
        kw(&kc, 1, 1, "style_time", 0.5);
        ea.agents[0].observations = oa; ea.agents[0].actions = &aa; ea.agents[0].rewards = &ra;
        ea.agents[0].terminals = &ta; ea.agents[0].action_mask = ma;
        eb.agents[0].observations = ob; eb.agents[0].actions = &ab; eb.agents[0].rewards = &rb;
        eb.agents[0].terminals = &tb; eb.agents[0].action_mask = mb;
        ec.agents[0].observations = oc; ec.agents[0].actions = &ac; ec.agents[0].rewards = &rc;
        ec.agents[0].terminals = &tc; ec.agents[0].action_mask = mc;
        ea.rng = eb.rng = ec.rng = 9U;
        puf_init(&ea, &ka); puf_init(&eb, &kb); puf_init(&ec, &kc);
        puf_reset(&ea); puf_reset(&eb); puf_reset(&ec);
        int steps = 0;
        for (int i = 0; i < 60 && !ea.boundary_reached; ++i) {
            aa = ab = ac = 0.0f;
            long fa = ea.game.s.frame, fc = ec.game.s.frame;
            puf_step(&ea); puf_step(&eb); puf_step(&ec);
            assert(ra == rb && memcmp(oa, ob, sizeof(oa)) == 0);                 /* absent == 0: identical */
            assert(memcmp(oa, oc, sizeof(oa)) == 0);                             /* the style never changes the game */
            assert(ea.game.s.f[0].hp == ec.game.s.f[0].hp && ea.game.s.f[1].hp == ec.game.s.f[1].hp);
            long frames = ec.game.s.frame - fc;
            assert(frames == ea.game.s.frame - fa);
            assert(fabs((double)(rc - ra) + 0.5 / 600.0 * (double)frames) < 1e-5);
            sum_a += ra; sum_c += rc; ++steps;
        }
        assert(steps > 10 && sum_c < sum_a);
        /* The bot seat's own return is not touched by the style. */
        assert(ec.episode_return[1 - ec.policy_seat] == ea.episode_return[1 - ea.policy_seat]);
        puf_close(&ea); puf_close(&eb); puf_close(&ec);
        dict_clear(&ka); dict_clear(&kb); dict_clear(&kc);
    }
    /* 2 agents (the training shape): both seats are paid the style term, like the base reward. style_time 0.5 lowers
     * each
     * seat's return by exactly 0.5/R per engine frame against the same env with the key at 0. */
    {
        Dict k0 = {0}, k1 = {0};
        Env e0 = {0}, e1 = {0};
        float o0[2][FICE_OBS_SIZE] = {{0}}, o1[2][FICE_OBS_SIZE] = {{0}};
        float a0[2] = {0}, a1[2] = {0}, r0[2] = {0}, r1[2] = {0}, t0[2] = {0}, t1[2] = {0};
        unsigned char m0[2][FICE_NUM_MACROS] = {{0}}, m1[2][FICE_NUM_MACROS] = {{0}};
        kw(&k0, 2, 0, NULL, 0);
        kw(&k1, 2, 0, "style_time", 0.5);
        for (int s = 0; s < 2; ++s) {
            e0.agents[s].observations = o0[s]; e0.agents[s].actions = &a0[s]; e0.agents[s].rewards = &r0[s];
            e0.agents[s].terminals = &t0[s]; e0.agents[s].action_mask = m0[s];
            e1.agents[s].observations = o1[s]; e1.agents[s].actions = &a1[s]; e1.agents[s].rewards = &r1[s];
            e1.agents[s].terminals = &t1[s]; e1.agents[s].action_mask = m1[s];
        }
        e0.rng = e1.rng = 9U;
        puf_init(&e0, &k0); puf_init(&e1, &k1);
        puf_reset(&e0); puf_reset(&e1);
        double ret0[2] = {0, 0}, ret1[2] = {0, 0};
        for (int i = 0; i < 20 && !e0.boundary_reached; ++i) {
            long f0 = e0.game.s.frame;
            a0[0] = a0[1] = a1[0] = a1[1] = 0.0f;
            puf_step(&e0); puf_step(&e1);
            long frames = e0.game.s.frame - f0;
            for (int s = 0; s < 2; ++s) {
                assert(fabs((double)(r1[s] - r0[s]) + 0.5 / 600.0 * (double)frames) < 1e-5);
                ret0[s] += r0[s]; ret1[s] += r1[s];
            }
        }
        assert(ret1[0] < ret0[0] && ret1[1] < ret0[1]);
        assert(e1.episode_return[0] < e0.episode_return[0] && e1.episode_return[1] < e0.episode_return[1]);
        puf_close(&e0); puf_close(&e1); dict_clear(&k0); dict_clear(&k1);
    }
    printf("test_style_reward OK\n");
    return 0;
}
