/* 18.1b. Native CommandCenter cadence in the training env: off-is-identical, all four frame phases, is_decision,
 * round reset, a mixed cc / repeat match, and the refusals. */
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <signal.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>
#include "fice.h"

typedef struct {
    Dict k;
    Env env;
    float obs[2][FICE_OBS_SIZE];
    float act[2], rew[2], term[2];
    unsigned char mask[2][FICE_NUM_MACROS];
} Rig;

static void rig_open_spec(Rig *r, int rounds, int round_frames, const char *mode, int live, int spec)
{
    memset(r, 0, sizeof *r);
    dict_set(&r->k, "num_agents", 2); dict_set(&r->k, "num_bots", 0);
    dict_set(&r->k, "bot_policy", FICE_BOT_RANDOM);
    dict_set(&r->k, "rounds", rounds); dict_set(&r->k, "round_frames", round_frames); dict_set(&r->k, "max_hp", 400);
    dict_set(&r->k, "delay", FICE_DELAY); dict_set(&r->k, "action_repeat", 4); dict_set(&r->k, "hp_shaping", 0.0);
    dict_set(&r->k, "seed", 5);
    dict_set_str(&r->k, "char_p1", "ZEN"); dict_set_str(&r->k, "char_p2", "ZEN");
    if (mode) dict_set_str(&r->k, "cadence_mode", mode);
    if (live >= 0) dict_set(&r->k, "use_live_control", live);
    if (spec > 0) dict_set(&r->k, "obs_spec", spec);
    for (int s = 0; s < 2; ++s) {
        r->env.agents[s].observations = r->obs[s]; r->env.agents[s].actions = &r->act[s];
        r->env.agents[s].rewards = &r->rew[s]; r->env.agents[s].terminals = &r->term[s];
        r->env.agents[s].action_mask = r->mask[s];
    }
    r->env.rng = 9U;
    puf_init(&r->env, &r->k);
    puf_reset(&r->env);
}

static void rig_open(Rig *r, int rounds, int round_frames, const char *mode, int live)
{
    rig_open_spec(r, rounds, round_frames, mode, live, 0);
}

static void rig_close(Rig *r) { puf_close(&r->env); dict_clear(&r->k); }

static void step(Rig *r, int a0, int a1)
{
    r->act[0] = (float)a0;
    r->act[1] = (float)a1;
    puf_step(&r->env);
}

static unsigned lcg(unsigned *s) { *s = *s * 1664525u + 1013904223u; return *s >> 8; }

static int pick(const unsigned char *mask, unsigned *rng)
{
    int legal[FICE_NUM_MACROS], n = 0;
    for (int i = 0; i < FICE_NUM_MACROS; ++i) if (mask[i]) legal[n++] = i;
    assert(n > 0);
    return legal[lcg(rng) % (unsigned)n];
}

static void test_off_is_identical(void)
{
    /* Absent keys and an explicit repeat / 0 are the same env, observation for observation. The pre-change hash itself
     * is env_smoke's, which runs unchanged in make env-test. */
    Rig a, b;
    unsigned ra = 7, rb = 7;
    rig_open(&a, 1, 400, NULL, -1);
    rig_open(&b, 1, 400, "repeat", 0);
    assert(a.env.cadence_cc == 0 && a.env.seat_cc[0] == 0 && a.env.seat_cc[1] == 0);
    for (int i = 0; i < 200; ++i) {
        int a0 = pick(a.mask[0], &ra), a1 = pick(a.mask[1], &ra);
        int b0 = pick(b.mask[0], &rb), b1 = pick(b.mask[1], &rb);
        assert(a0 == b0 && a1 == b1);
        step(&a, a0, a1);
        step(&b, b0, b1);
        assert(memcmp(a.obs, b.obs, sizeof a.obs) == 0);
        assert(memcmp(a.mask, b.mask, sizeof a.mask) == 0);
        assert(a.env.game.s.frame == b.env.game.s.frame);
        assert(a.env.game.s.f[0].hp == b.env.game.s.f[0].hp && a.env.game.s.f[1].x == b.env.game.s.f[1].x);
        assert(a.env.is_decision[0] == (i % 4 == 0) && a.env.is_decision[1] == (i % 4 == 0));
        assert(a.env.live_control[0] == a.env.game.s.f[0].control && a.env.use_live_control == 0);
    }
    rig_close(&a);
    rig_close(&b);
}

static void test_all_four_phases(void)
{
    Rig r;
    int seen[4] = {0, 0, 0, 0}, legacy[4] = {0, 0, 0, 0};
    int attack = fice_action_index(FICE_A_STAND_A);
    int dash = fice_action_index(FICE_A_DASH);
    int pad[] = {0, 1, 2, 3, 1, 0, 3, 2, 2};
    for (int mode = 0; mode < 2; ++mode) {
        rig_open(&r, 1, 3000, mode ? "cc" : "repeat", -1);
        int step_no = 0;
        FiceAction prev = FICE_A_STAND;
        for (int rep = 0; rep < 60 && r.env.game.s.f[0].hp > 0; ++rep) {
            int n = pad[rep % 9];
            /* n one-key neutral decisions, then a three-key dash, then the attack. */
            for (int i = 0; i < n + 4 + 30; ++i) {
                int a = i < n ? 0 : (i == n ? dash : (i >= n + 3 ? attack : 0));
                step(&r, a, 0);
                step_no++;
                if (r.env.game.s.f[0].action == FICE_A_STAND_A && prev != FICE_A_STAND_A)
                    (mode ? seen : legacy)[(r.env.tick - 1) & 3]++;
                prev = r.env.game.s.f[0].action;
            }
        }
        rig_close(&r);
    }
    for (int p = 0; p < 4; ++p) assert(seen[p] > 0);
    /* The legacy clock can only start a one-key attack on the key slot of its 4-frame window. */
    assert(legacy[0] + legacy[1] + legacy[2] + legacy[3] > 0);
    int distinct = 0;
    for (int p = 0; p < 4; ++p) distinct += legacy[p] > 0;
    assert(distinct < 4);
}

static void test_is_decision_pattern(void)
{
    Rig r;
    int guard = fice_action_index(FICE_A_STAND_GUARD);
    int special = fice_action_index(FICE_A_STAND_D_DF_FA);
    int walk = fice_action_index(FICE_A_FORWARD_WALK);
    FiceKey keys[3];
    int n = fice_cc_keys(special, true, keys);
    assert(n == 3);
    rig_open(&r, 1, 3000, "cc", -1);
    for (int i = 0; i < 3; ++i) {
        step(&r, guard, guard);
        assert(r.env.is_decision[0] == 1 && r.env.cc_len[0] == 1 && r.env.ctrl_phase[0] == 0);
    }
    step(&r, special, guard);   /* 1: issues the special */
    assert(r.env.is_decision[0] == 1 && r.env.ctrl_phase[0] == 0 && r.env.ctrl_key[0] == keys[0]);
    step(&r, guard, guard);     /* 0: drains key 2 and ignores this action */
    assert(r.env.is_decision[0] == 0 && r.env.ctrl_phase[0] == 1 && r.env.ctrl_key[0] == keys[1]);
    step(&r, walk, guard);      /* 0: drains key 3 */
    assert(r.env.is_decision[0] == 0 && r.env.ctrl_phase[0] == 2 && r.env.ctrl_key[0] == keys[2]);
    step(&r, walk, guard);      /* 1: the next action */
    assert(r.env.is_decision[0] == 1 && r.env.ctrl_phase[0] == 0);
    assert(r.env.latched_action[0] == walk);
    rig_close(&r);
}

static void test_round_reset_does_not_leak(void)
{
    Rig r;
    int special = fice_action_index(FICE_A_STAND_D_DF_FA);
    int stand_b = fice_action_index(FICE_A_STAND_B);
    int steps = 0;
    rig_open(&r, 3, 100, "cc", -1);
    while (!r.env.round_boundary_reached && steps < 400) { step(&r, 0, 0); ++steps; }
    assert(r.env.round_boundary_reached && steps > 4);
    rig_close(&r);
    /* Same match, the special queued one step before the boundary step: two of its three keys are left over. */
    rig_open(&r, 3, 100, "cc", -1);
    for (int i = 0; i < steps - 2; ++i) step(&r, 0, 0);
    step(&r, special, 0);
    assert(r.env.is_decision[0] == 1 && !r.env.round_boundary_reached);
    step(&r, 0, 0);
    assert(r.env.round_boundary_reached);
    assert(r.env.cc_pos[0] == 0 && r.env.cc_len[0] == 0);   /* the queue was cleared with the round */
    step(&r, stand_b, 0);
    assert(r.env.is_decision[0] == 1 && r.env.latched_action[0] == stand_b);
    assert(r.env.ctrl_phase[0] == 0 && r.env.ctrl_key[0] == FICE_KEY_B);
    step(&r, 0, 0);
    assert(r.env.is_decision[0] == 1 && r.env.ctrl_key[0] == 0);
    rig_close(&r);
}

static void test_mixed_match(void)
{
    Rig r;
    unsigned rng = 11;
    int decisions[2] = {0, 0}, steps = 0, ended = 0;
    rig_open(&r, 3, 200, NULL, -1);
    puf_set_seat_cc(&r.env, 0, 1);
    assert(r.env.seat_cc[0] == 1 && r.env.seat_cc[1] == 0);
    puf_reset(&r.env);
    while (steps < 4000 && !ended) {
        int a0 = pick(r.mask[0], &rng), a1 = pick(r.mask[1], &rng);
        int repeat_decides = r.env.decision_tick % 4 == 0;
        int cc_decides = r.env.cc_pos[0] >= r.env.cc_len[0];
        step(&r, a0, a1);
        assert(r.env.is_decision[1] == repeat_decides && r.env.is_decision[0] == cc_decides);
        /* A legal action is never replaced by the neutral fallback. */
        /* A round reset clears latched_action, so only steps that did not end a round can be compared. */
        bool comparable = !r.env.round_boundary_reached && !r.term[0];
        if (cc_decides) {
            if (comparable) assert(r.env.latched_action[0] == a0);
            decisions[0]++;
        }
        if (repeat_decides) {
            if (comparable) assert(r.env.latched_action[1] == a1);
            decisions[1]++;
        }
        assert(r.env.cc_pos[0] <= r.env.cc_len[0] && r.env.cc_len[0] <= 3);
        ended = r.term[0] != 0.0f || r.env.log.n >= 1.0f;
        steps++;
    }
    assert(ended);
    assert(decisions[0] > decisions[1]);   /* one-key actions decide more often than every four frames */
    rig_close(&r);
}

static void test_live_control_flag(void)
{
    Rig r;
    rig_open(&r, 1, 600, "cc", 1);
    assert(r.env.use_live_control == 1);
    int saw_control = 0, saw_busy = 0;
    for (int i = 0; i < 80; ++i) {
        step(&r, i == 5 ? fice_action_index(FICE_A_STAND_B) : 0, 0);
        assert(r.env.live_control[0] == r.env.game.s.f[0].control);
        saw_control += r.env.live_control[0];
        saw_busy += !r.env.live_control[0];
    }
    assert(saw_control > 0 && saw_busy > 0);
    rig_close(&r);
}

static void noop_distil(Env *env, void *policy, int seat, unsigned int seed, float *target)
{
    (void)env; (void)policy; (void)seat; (void)seed; (void)target;
}

/* 18.1c. The paths that still run on the 4-frame clock refuse a cc seat: 1 distil, 2 FICE_ROWS at init, 3 FICE_ROWS at
 * puf_set_seat_cc, 4 frozen search on the cc seat. The controls (5 distil and 6 frozen search on a repeat seat beside a
 * cc seat) must not abort. Each runs in a child so the abort is observable. */
static int refusal(int which)
{
    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        Rig *r = calloc(1, sizeof *r);
        FILE *quiet = freopen("/dev/null", "w", stderr);
        (void)quiet;
        if (which == 2) setenv("FICE_ROWS", "/dev/null", 1);
        rig_open(r, 1, 100, which == 2 ? "cc" : NULL, -1);
        if (which == 3) { setenv("FICE_ROWS", "/dev/null", 1); puf_set_seat_cc(&r->env, 0, 1); }
        if (which == 4 || which == 6) {
            puf_set_seat_cc(&r->env, which == 4 ? 0 : 1, 1);
            (void)puf_set_frozen_search(&r->env, 0, NULL, "", "ZEN", "ZEN", 1, 1, 1, 1, 0, 1, 0);
        }
        if (which == 1 || which == 5) {
            puf_set_seat_cc(&r->env, which == 1 ? 0 : 1, 1);
            r->env.distil_policy = r;
            fice_distil_write = noop_distil;
            if (which == 5) r->env.num_agents = 1;   /* seat 1 is then not an agent seat */
            step(r, 0, 0);
        }
        _exit(0);
    }
    int status = 0;
    assert(waitpid(pid, &status, 0) == pid);
    return WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
}

static int aborts(const char *mode, double hold, double reset_share)
{
    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        Rig *r = calloc(1, sizeof *r);
        FILE *quiet = freopen("/dev/null", "w", stderr);
        (void)quiet;
        memset(r, 0, sizeof *r);
        dict_set(&r->k, "num_agents", 2); dict_set(&r->k, "num_bots", 0);
        dict_set(&r->k, "bot_policy", FICE_BOT_RANDOM);
        dict_set(&r->k, "rounds", 1); dict_set(&r->k, "round_frames", 100); dict_set(&r->k, "max_hp", 400);
        dict_set(&r->k, "delay", FICE_DELAY); dict_set(&r->k, "action_repeat", 4); dict_set(&r->k, "hp_shaping", 0.0);
        dict_set(&r->k, "seed", 5);
        dict_set_str(&r->k, "char_p1", "ZEN"); dict_set_str(&r->k, "char_p2", "ZEN");
        dict_set_str(&r->k, "cadence_mode", mode);
        if (hold != 0.0) dict_set(&r->k, "hold_actions", hold);
        if (reset_share != 0.0) {
            dict_set(&r->k, "reset_share", reset_share);
            dict_set_str(&r->k, "reset_archive", "x");
        }
        puf_init(&r->env, &r->k);
        _exit(0);
    }
    int status = 0;
    assert(waitpid(pid, &status, 0) == pid);
    return WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
}

/* 18.2a. Observation v9 never reads the live state, except entry 750 when use_live_control is on. Mutate everything the
 * delayed view must not see (the live frame and every ring frame newer than the delay) and rebuild the row. */
static void mutate_live(Env *env)
{
    FiceGame *g = &env->game;
    for (int seat = 0; seat < 2; ++seat) {
        FiceFighter *f = &g->s.f[seat];
        f->hp -= 11; f->energy += 7; f->x += 23; f->y -= 5; f->speed_x += 3; f->speed_y -= 2;
        f->control = !f->control; f->hit_confirm = !f->hit_confirm; f->remaining_frame += 4;
    }
    for (int k = 0; k < env->delay; ++k) {
        FiceFrame *frame = &g->delay_ring[(g->next_frame - 1 - k) % (FICE_DELAY_MAX + 1)];
        if (frame->empty) continue;
        for (int seat = 0; seat < 2; ++seat) {
            frame->f[seat].hp -= 9; frame->f[seat].x += 17; frame->f[seat].control = !frame->f[seat].control;
            frame->f[seat].state = FICE_S_AIR; frame->f[seat].speed_y += 6;
        }
    }
}

static void test_v9_no_leak(void)
{
    for (int live = 0; live < 2; ++live) {
        Rig r;
        unsigned rng = 5;
        int compared = 0;
        rig_open_spec(&r, 3, 200, "cc", live, 9);
        assert(r.env.obs_width == FICE_OBS_V9_SIZE && r.env.use_live_control == live);
        for (int i = 0; i < 160; ++i) {
            step(&r, pick(r.mask[0], &rng), pick(r.mask[1], &rng));
            if (i < 30 || i % 7 != 0) continue;
            float keep[2][FICE_OBS_SIZE];
            memcpy(keep, r.obs, sizeof keep);
            for (int seat = 0; seat < 2; ++seat) {
                float before[FICE_OBS_V9_SIZE];
                Env saved;
                memcpy(before, keep[seat], sizeof before);
                assert(before[FICE_OBS_V9_LIVE] == (live && r.env.game.s.f[seat].control ? 1.0f : 0.0f));
                /* Work on a copy of the env so the match goes on unmutated. */
                saved = r.env;
                mutate_live(&r.env);
                fice_env_observations(&r.env);
                for (int c = 0; c < FICE_OBS_V9_SIZE; ++c) {
                    if (c == FICE_OBS_V9_LIVE && live) continue;
                    assert(memcmp(&before[c], &r.obs[seat][c], sizeof(float)) == 0);
                }
                if (live) assert(r.obs[seat][FICE_OBS_V9_LIVE] == (r.env.game.s.f[seat].control ? 1.0f : 0.0f));
                else assert(r.obs[seat][FICE_OBS_V9_LIVE] == 0.0f);
                r.env = saved;
                for (int s2 = 0; s2 < 2; ++s2) {   /* the buffers belong to the rig, not to the copy */
                    r.env.agents[s2].observations = r.obs[s2];
                    r.env.agents[s2].action_mask = r.mask[s2];
                    r.env.agents[s2].actions = &r.act[s2];
                    r.env.agents[s2].rewards = &r.rew[s2];
                    r.env.agents[s2].terminals = &r.term[s2];
                }
                memcpy(r.obs, keep, sizeof keep);
                compared++;
            }
        }
        assert(compared > 20);
        rig_close(&r);
    }
}

static void test_v9_targets_follow_the_live_state(void)
{
    Rig r;
    float priv[2][FICE_PRIV_SIZE], aux[2][FICE_AUX_SIZE];
    unsigned rng = 3;
    int differs = 0;
    rig_open_spec(&r, 1, 400, "cc", 0, 9);
    for (int seat = 0; seat < 2; ++seat) { r.env.priv_obs[seat] = priv[seat]; r.env.aux_target[seat] = aux[seat]; }
    for (int i = 0; i < 120; ++i) {
        step(&r, pick(r.mask[0], &rng), pick(r.mask[1], &rng));
        for (int seat = 0; seat < 2; ++seat) {
            float want[FICE_PRIV_SIZE], want_aux[FICE_AUX_SIZE];
            fice_obs_priv(&r.env.game, seat, want);
            fice_obs_aux_target(&r.env.game, seat, want_aux);
            assert(memcmp(want, priv[seat], sizeof want) == 0 && memcmp(want_aux, aux[seat], sizeof want_aux) == 0);
            /* the actor row is delayed; the privileged block is the live frame, so it differs while things move */
            differs += memcmp(r.obs[seat], priv[seat], FICE_OBS_V2_SIZE * sizeof(float)) != 0;
        }
    }
    assert(differs > 20);
    rig_close(&r);
}

/* 18.2b. actor_forced_flag: 1 exactly when the next step drains the queue of a 3-key motion (a cc seat whose queue
 * holds keys), so the row it rides on is an observation whose action the env will not use. It is published after the
 * step, so the NEXT step's record agrees with it: the seat decided (step_act >= 0) iff the flag was 0. A
 * repeat seat never sets it. */
static void test_actor_forced_flag(void)
{
    for (int cc = 0; cc < 2; ++cc) {
        Rig r;
        float flag[2] = {7.0f, 7.0f};
        unsigned rng = 11;
        int ones = 0, checked = 0;
        rig_open(&r, 1, 600, cc ? "cc" : "repeat", 0);
        for (int seat = 0; seat < 2; ++seat) r.env.actor_forced_flag[seat] = &flag[seat];
        for (int i = 0; i < 300; ++i) {
            float before[2] = {flag[0], flag[1]};
            int agrees;
            step(&r, pick(r.mask[0], &rng), pick(r.mask[1], &rng));
            for (int seat = 0; seat < 2; ++seat) {
                int queued = r.env.cc_pos[seat] < r.env.cc_len[seat];
                assert(flag[seat] == 0.0f || flag[seat] == 1.0f);
                assert(flag[seat] == ((cc && queued) ? 1.0f : 0.0f));
                if (cc && i > 0 && before[seat] != 7.0f && r.env.log.n == 0.0f) {
                    agrees = (r.env.step_act[seat] >= 0) == (before[seat] == 0.0f);
                    assert(agrees);
                    checked++;
                }
                ones += flag[seat] == 1.0f;
            }
        }
        if (cc) assert(checked > 100);
        if (cc) assert(ones > 10); else assert(ones == 0);
        puf_reset(&r.env);
        assert(flag[0] == 0.0f && flag[1] == 0.0f);
        rig_close(&r);
    }
}

int main(void)
{
    assert(chdir("third_party/PufferLib") == 0);
    test_off_is_identical();
    test_all_four_phases();
    test_is_decision_pattern();
    test_round_reset_does_not_leak();
    test_mixed_match();
    test_live_control_flag();
    test_v9_no_leak();
    test_v9_targets_follow_the_live_state();
    test_actor_forced_flag();
    assert(aborts("bogus", 0.0, 0.0));
    assert(aborts("cc", 1.0, 0.0));
    assert(aborts("cc", 0.0, 0.5));
    assert(!aborts("cc", 0.0, 0.0));
    assert(!aborts("repeat", 1.0, 0.0));
    for (int which = 1; which <= 4; ++which) assert(refusal(which));
    assert(!refusal(5));
    assert(!refusal(6));
    printf("test_cc_env OK\n");
    return 0;
}
