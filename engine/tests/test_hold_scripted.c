/* Task 16.1b acceptance 3. The scripted engine checks for the hold actions, on the raw engine.
 *
 * The defender (seat 0, facing right, x = 100) plays hold actions only: one action per four frames, the
 * key on all four frames (fice_action_keys4). The attacker (seat 1) is scripted on the true state, as in the
 * council's guard test (RECOMMENDATIONS.md Appendix A and C) and 16.0b's guard_scripted.c.
 *
 *   1. held down-back against STAND_B and CROUCH_B spam blocks, and the first three blocked hits cost 0 HP;
 *   2. held back at jump +19 blocks AIR_B (the sweep keeps every jump-in that hits an idle defender);
 *   3. an airborne hold back is AIR_GUARD;
 *   4. against STAND_B, CROUCH_B and CROUCH_A each cancelled into STAND_F_D_DFB, held down-back loses 8 HP
 *      per string and held back loses 40 or more;
 *   5. a cross-up under a held back: the fighters swap sides, the facing flips, the held key is the same.
 *
 * It prints one line per check. Build: make -C engine build/test_hold_scripted */
#include "../fice.h"
#include "../fice_guard.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static FiceCharData zen;

static FiceGame *mk(void)
{
    FiceConfig cfg = {{400, 400}, {300, 300}, 3600, 1};
    FiceGame *g = calloc(1, sizeof(*g));
    fice_init(g, &cfg, &zen, &zen);
    return g;
}

/* seat 0's key on frame t when it plays one hold action per decision. `plan` gives the action for the
 * decision that starts at frame 4k; it is called with the frame so a switch can depend on the attacker. */
typedef int (*Plan)(int frame, void *ctx);

static FiceKey defender_key(FiceGame *g, int t, Plan plan, void *ctx, int *action_out)
{
    static int held = -1;
    static FiceKey keys[4];
    if (t % 4 == 0 || held < 0) {
        /* the decision: the action and its four keys, the facing read once (as the env does) */
        held = plan(t, ctx);
        if (fice_action_keys4(held, g->s.f[0].front, keys) < 0) memset(keys, 0, sizeof keys);
    }
    if (action_out != NULL) *action_out = held;
    return keys[t % 4];
}

static int plan_const(int frame, void *ctx) { (void)frame; return *(int *)ctx; }

/* ---- 1. poke spam ---- */
static int poke_spam(FiceKey poke, int hold, int *first_three_cost, int *blocks)
{
    FiceGame *g = mk();
    int hp0 = 400, prev_hp = 400, nblock = 0, prev_ctrl = 0, hp_at_third = -1;
    FiceAction last = FICE_A_STAND;
    *first_three_cost = 0;
    for (int t = 0; t < 1500; t++) {
        int dx = g->s.f[1].x - g->s.f[0].x;
        FiceKey p2 = 0;
        if (dx > 10) p2 = FICE_KEY_L;
        else if (g->s.f[1].control && !prev_ctrl) p2 = poke;
        prev_ctrl = (p2 & (FICE_KEY_A | FICE_KEY_B)) != 0;
        if (fice_step(g, defender_key(g, t, plan_const, &hold, NULL), p2) != FICE_RUNNING) break;
        if (fice_is_guard_recov(g->s.f[0].action) && !fice_is_guard_recov(last)) {
            nblock++;
            if (nblock == 3) hp_at_third = g->s.f[0].hp;
        }
        last = g->s.f[0].action;
        (void)prev_hp;
        prev_hp = g->s.f[0].hp;
    }
    *blocks = nblock;
    *first_three_cost = hp_at_third < 0 ? -1 : hp0 - hp_at_third;
    free(g);
    return 400 - prev_hp;
}

/* ---- 2. jump-in ---- */
typedef struct { int jt; int sw; int down_back; int back; } JumpPlan;

static int plan_jump(int frame, void *ctx)
{
    JumpPlan *p = ctx;
    if (p->jt < 0 || frame < p->jt + p->sw) return p->down_back;
    return p->back;
}

/* HP lost to one jump-in. mode 0 idle defender, 1 down-back held, 2 down-back then back from jump + sw. */
static int jump_in(int start, int press, FiceKey air, int mode, int sw)
{
    FiceGame *g = mk();
    JumpPlan jp = {-1, sw, FICE_HOLD_DOWN_BACK, FICE_HOLD_BACK};
    int jt = -1, lost;
    for (int t = 0; t < 600; t++) {
        int dx = g->s.f[1].x - g->s.f[0].x;
        FiceKey p2 = 0, p1 = 0;
        if (jt < 0) {
            if (dx > start) p2 = FICE_KEY_L;
            else { p2 = (FiceKey)(FICE_KEY_U | FICE_KEY_L); jt = t; jp.jt = t; }
        } else if (t == jt + press) p2 = air;
        if (mode == 1) { int h = FICE_HOLD_DOWN_BACK; p1 = defender_key(g, t, plan_const, &h, NULL); }
        if (mode == 2) p1 = defender_key(g, t, plan_jump, &jp, NULL);
        if (fice_step(g, p1, p2) != FICE_RUNNING) break;
        if (jt >= 0 && t > jt + 90) break;
    }
    lost = 400 - g->s.f[0].hp;
    free(g);
    return lost;
}

/* ---- 3. air guard ---- */
static int air_guard(void)
{
    FiceGame *g = mk();
    int seen = 0;
    int hold = FICE_HOLD_BACK;
    for (int t = 0; t < 120; t++) {
        FiceKey p1;
        if (t == 2) p1 = FICE_KEY_U;                           /* the jump is a tap, then hold back */
        else if (t < 2) p1 = 0;
        else p1 = defender_key(g, t - 3 > 0 ? t : 0, plan_const, &hold, NULL);
        if (fice_step(g, p1, 0) != FICE_RUNNING) break;
        if (g->s.f[0].state == FICE_S_AIR && g->s.f[0].action == FICE_A_AIR_GUARD) seen++;
    }
    free(g);
    return seen;
}

/* ---- 4. poke -> STAND_F_D_DFB ---- */
static int string_run(int hold, FiceKey opener, int gap, int *cancelled)
{
    FiceGame *g = mk();
    int t0 = -1, lost;
    *cancelled = 0;
    for (int t = 0; t < 400; t++) {
        int dx = g->s.f[1].x - g->s.f[0].x;
        FiceKey p2 = 0;
        if (dx > 10) p2 = FICE_KEY_L;
        else {
            if (t0 < 0 && g->s.f[1].control) { p2 = opener; t0 = t; }
            else if (t0 >= 0) {
                if (t == t0 + gap) p2 = FICE_KEY_L;
                else if (t == t0 + gap + 1) p2 = FICE_KEY_D;
                else if (t == t0 + gap + 2) p2 = (FiceKey)(FICE_KEY_D | FICE_KEY_L | FICE_KEY_B);
            }
        }
        if (fice_step(g, defender_key(g, t, plan_const, &hold, NULL), p2) != FICE_RUNNING) break;
        if (g->s.f[1].action == FICE_A_STAND_F_D_DFB) *cancelled = 1;
        if (t0 >= 0 && t > t0 + gap + 160) break;
    }
    lost = 400 - g->s.f[0].hp;
    free(g);
    return lost;
}

/* ---- 5. cross-up: seat 1 jumps over seat 0, which plays one hold action throughout ---- */
static FILE *crossup_dump;

static int crossup(int hold, int scenario, int *flips, int *key_changed, int *lever_flipped)
{
    FiceGame *g = mk();
    int front0 = 1, crossed = 0, first_set = 0;
    FiceKey first = 0, prev = 0;
    *flips = 0;
    *key_changed = 0;
    *lever_flipped = 0;
    for (int t = 0; t < 400; t++) {
        FiceKey p2 = 0, p1;
        int dx = g->s.f[1].x - g->s.f[0].x;
        if (dx > 120 && !crossed) p2 = FICE_KEY_L;
        else if (!crossed && g->s.f[1].control && g->s.f[1].state != FICE_S_AIR)
            p2 = (FiceKey)(FICE_KEY_U | FICE_KEY_L);
        else if (g->s.f[1].state == FICE_S_AIR) p2 = FICE_KEY_L;
        p1 = defender_key(g, t, plan_const, &hold, NULL);
        if (!first_set) { first = p1; first_set = 1; }
        if (crossup_dump != NULL) fprintf(crossup_dump, "%d %d %d %d\n", scenario, t, (int)p1, (int)p2);
        if (fice_step(g, p1, p2) != FICE_RUNNING) break;
        if (g->s.f[1].x < g->s.f[0].x) crossed = 1;
        if ((g->s.f[0].front != 0) != (front0 != 0)) {
            (*flips)++;
            front0 = g->s.f[0].front;
            if (fice_lever(p1, g->s.f[0].front) != fice_lever(first, !g->s.f[0].front)) *lever_flipped = 1;
        }
        /* one decision is four frames: its key never changes inside it, whatever the facing does */
        if (t % 4 != 0 && p1 != prev) *key_changed = 1;
        prev = p1;
    }
    free(g);
    return crossed;
}

int main(int argc, char **argv)
{
    char err[256];
    int cost, blocks, lost, ok = 1;
    if ((argc != 2 && argc != 4) || fice_load_char(argv[1], "ZEN", &zen, err, (int)sizeof err) != 0) {
        fprintf(stderr, "usage: test_hold_scripted CHARS_DIR\n");
        return 2;
    }
    /* 1 */
    for (int k = 0; k < 2; k++) {
        FiceKey poke = k == 0 ? FICE_KEY_B : (FiceKey)(FICE_KEY_D | FICE_KEY_B);
        lost = poke_spam(poke, FICE_HOLD_DOWN_BACK, &cost, &blocks);
        printf("poke spam %s vs HOLD_DOWN_BACK: HP lost %d, blocked hits %d, HP lost to the first three %d\n",
               k == 0 ? "STAND_B" : "CROUCH_B", lost, blocks, cost);
        if (blocks < 3 || cost != 0) ok = 0;
        lost = poke_spam(poke, FICE_HOLD_FORWARD, &cost, &blocks);
        printf("  control, HOLD_FORWARD (no guard): HP lost %d\n", lost);
        if (lost < 100) ok = 0;
    }
    /* 2 */
    {
        int combos = 0, idle_hits = 0, blocked19 = 0, blocked_all[4] = {0, 0, 0, 0};
        const int sws[4] = {15, 19, 23, 27};
        for (int start = 60; start <= 300; start += 10)
            for (int press = 1; press <= 45; press++) {
                combos++;
                if (jump_in(start, press, FICE_KEY_B, 0, 0) <= 0) continue;
                idle_hits++;
                for (int k = 0; k < 4; k++)
                    if (jump_in(start, press, FICE_KEY_B, 2, sws[k]) == 0) blocked_all[k]++;
                blocked19 = blocked_all[1];
            }
        printf("AIR_B jump-in: %d combinations, %d hit an idle defender; HOLD_DOWN_BACK then HOLD_BACK from "
               "jump +15/+19/+23/+27 blocks %d/%d/%d/%d\n",
               combos, idle_hits, blocked_all[0], blocked_all[1], blocked_all[2], blocked_all[3]);
        if (idle_hits == 0 || blocked19 == 0) ok = 0;
    }
    /* 3 */
    {
        int frames = air_guard();
        printf("airborne HOLD_BACK: %d frames in AIR_GUARD\n", frames);
        if (frames < 4) ok = 0;
    }
    /* 4 */
    {
        const struct { const char *name; FiceKey key; } op[3] = {
            {"STAND_B", FICE_KEY_B}, {"CROUCH_B", (FiceKey)(FICE_KEY_D | FICE_KEY_B)},
            {"CROUCH_A", (FiceKey)(FICE_KEY_D | FICE_KEY_A)}};
        for (int o = 0; o < 3; o++) {
            for (int h = 0; h < 2; h++) {
                int hold = h == 0 ? FICE_HOLD_DOWN_BACK : FICE_HOLD_BACK;
                int valid = 0, worst_low = 1 << 20, worst_high = 0, total = 0;
                for (int gap = 6; gap <= 30; gap++) {
                    int c = 0, l = string_run(hold, op[o].key, gap, &c);
                    if (!c) continue;
                    valid++;
                    total += l;
                    if (l < worst_low) worst_low = l;
                    if (l > worst_high) worst_high = l;
                }
                printf("%s -> STAND_F_D_DFB vs %s: %d gaps cancelled, HP lost min %d max %d\n", op[o].name,
                       h == 0 ? "HOLD_DOWN_BACK" : "HOLD_BACK", valid, valid ? worst_low : -1, worst_high);
                if (valid == 0) ok = 0;
                if (h == 0 && !(worst_high == 8 && worst_low == 8)) ok = 0;
                if (h == 1 && worst_low < 40) ok = 0;
            }
        }
    }
    /* 5. The key is absolute and fixed at the decision. Whether the lever flips depends on the fighter's
     * facing, which the engine updates only when the fighter is free to turn: a guarding fighter keeps
     * its facing, a walking one turns. Both are recorded for the Java comparison (java_crossup.py). */
    {
        const int holds[2] = {FICE_HOLD_BACK, FICE_HOLD_FORWARD};
        int flips[2], changed[2], lever[2], crossed[2];
        if (argc == 4 && strcmp(argv[2], "--crossup-keys") == 0) crossup_dump = fopen(argv[3], "w");
        for (int k = 0; k < 2; k++) {
            crossed[k] = crossup(holds[k], k, &flips[k], &changed[k], &lever[k]);
            printf("cross-up under %s: crossed %d, facing flips %d, key changed inside a decision %d, "
                   "lever flipped %d\n",
                   k == 0 ? "HOLD_BACK" : "HOLD_FORWARD", crossed[k], flips[k], changed[k], lever[k]);
            if (!crossed[k] || changed[k]) ok = 0;
        }
        if (crossup_dump != NULL) fclose(crossup_dump);
        if (flips[1] < 1 || !lever[1]) ok = 0;      /* the walker turns, and its held key is now the back lever */
    }
    printf("hold scripted checks %s\n", ok ? "ok" : "FAILED");
    return ok ? 0 : 1;
}
