/* Task 16.0a. Contact range of each ground normal, measured on the engine.
 *
 * Two idle ZEN fighters stand at centre distance d, where the centre is the
 * one tools/research14_probe.py `cx` uses: (left + right) / 2 of the logged
 * hit box. The attacker presses one move for one frame. The move "hits" when
 * the idle target's HP drops within 60 frames. Contact range is the largest d
 * at which it hits, with d swept in steps of 1. Both facings are measured
 * (attacker on the left, attacker on the right) and must agree.
 *
 * Also pins the first-active-frame convention: on a hit against an idle
 * target in range, elapsed = Motion frameNumber - remaining_frame of the
 * attacker's move, read before and after the step on which HP drops.
 *
 * Output: one JSON object on stdout. `--check` also asserts the invariants.
 * Build: make -C engine build/contact_range */
#include "../fice.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_D 700

static FiceCharData zen;

static int cx_of(const FiceFighter *p)
{
    const FiceMotion *m = &p->data->motions[p->action];
    int left = p->front ? p->x + m->hit_area.left : p->x + p->data->graphic_size_x - m->hit_area.right;
    int right = p->front ? p->x + m->hit_area.right : p->x + p->data->graphic_size_x - m->hit_area.left;
    return (left + right) / 2;
}

typedef struct { const char *name; FiceKey base; int forward; int motion; } Move;

static FiceKey keys_for(const Move *mv, bool front)
{
    FiceKey k = mv->base;
    if (mv->forward) k = (FiceKey)(k | (front ? FICE_KEY_R : FICE_KEY_L));
    return k;
}

/* Sets up a fresh game with the attacker (seat 0) on the left or the right at
 * centre distance d. Returns 0 on a placement that cannot reach exactly d. */
static int place(FiceGame *g, bool attacker_left, int d)
{
    FiceConfig cfg;
    fice_config_default(&cfg);
    fice_init(g, &cfg, &zen, &zen);
    for (int i = 0; i < 4; i++) (void)fice_step(g, 0, 0);
    FiceFighter *a = &g->s.f[0], *t = &g->s.f[1];
    a->front = attacker_left;
    t->front = !attacker_left;
    a->x = attacker_left ? 250 : 650;
    t->x = a->x + (attacker_left ? d : -d);
    for (int it = 0; it < 4; it++) {
        int diff = cx_of(t) - cx_of(a);
        int want = attacker_left ? d : -d;
        if (diff == want) break;
        t->x += want - diff;
    }
    int got = cx_of(t) - cx_of(a);
    if (got < 0) got = -got;
    return got == d;
}

typedef struct { int hit; int elapsed_before, elapsed_after, step; } Result;

static Result try_move(const Move *mv, bool attacker_left, int d)
{
    Result r = {0, -1, -1, -1};
    FiceGame *g = calloc(1, sizeof(*g));
    if (!place(g, attacker_left, d)) { free(g); r.hit = -1; return r; }
    int hp0 = g->s.f[1].hp;
    FiceKey k = keys_for(mv, g->s.f[0].front);
    for (int t = 0; t < 60; t++) {
        const FiceMotion *m0 = &g->s.f[0].data->motions[g->s.f[0].action];
        int before = m0->frame_number - g->s.f[0].remaining_frame;
        FiceStatus st = fice_step(g, t == 0 ? k : 0, 0);
        const FiceMotion *m1 = &g->s.f[0].data->motions[g->s.f[0].action];
        if (g->s.f[1].hp < hp0) {
            r.hit = 1; r.step = t; r.elapsed_before = before;
            r.elapsed_after = m1->frame_number - g->s.f[0].remaining_frame;
            break;
        }
        if (st != FICE_RUNNING) break;
    }
    free(g);
    return r;
}

/* Last visible hit frame. The target holds forward (walks toward the
 * attacker) from a start distance D; the attacker presses at step 0. Over D
 * the hit lands at different elapsed values. Returns the largest and smallest
 * elapsed_after seen on a hit frame (-1 when it never hits). */
static void walk_in(const Move *mv, bool attacker_left, int *last, int *first)
{
    *last = -1; *first = 1 << 20;
    for (int d = 100; d <= MAX_D; d++) {
        FiceGame *g = calloc(1, sizeof(*g));
        if (!place(g, attacker_left, d)) { free(g); continue; }
        int hp0 = g->s.f[1].hp;
        FiceKey ak = keys_for(mv, g->s.f[0].front);
        FiceKey tk = g->s.f[1].front ? FICE_KEY_R : FICE_KEY_L;
        for (int t = 0; t < 60; t++) {
            FiceStatus st = fice_step(g, t == 0 ? ak : 0, tk);
            if (g->s.f[1].hp < hp0) {
                const FiceMotion *m = &g->s.f[0].data->motions[g->s.f[0].action];
                int e = m->frame_number - g->s.f[0].remaining_frame;
                if (e > *last) *last = e;
                if (e < *first) *first = e;
                break;
            }
            if (st != FICE_RUNNING) break;
        }
        free(g);
    }
    if (*last < 0) *first = -1;
}

int main(int argc, char **argv)
{
    char err[256];
    int check = 0;
    const char *dir = NULL;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--check") == 0) check = 1; else dir = argv[i];
    }
    if (dir == NULL || fice_load_char(dir, "ZEN", &zen, err, (int)sizeof err) != 0) {
        fprintf(stderr, "usage: contact_range [--check] CHARS_DIR\n"); return 2;
    }
    Move moves[] = {
        {"STAND_A", FICE_KEY_A, 0, FICE_A_STAND_A},
        {"STAND_B", FICE_KEY_B, 0, FICE_A_STAND_B},
        {"CROUCH_A", (FiceKey)(FICE_KEY_D | FICE_KEY_A), 0, FICE_A_CROUCH_A},
        {"CROUCH_B", (FiceKey)(FICE_KEY_D | FICE_KEY_B), 0, FICE_A_CROUCH_B},
        {"STAND_FA", FICE_KEY_A, 1, FICE_A_STAND_FA},
        {"STAND_FB", FICE_KEY_B, 1, FICE_A_STAND_FB},
    };
    int n = (int)(sizeof moves / sizeof moves[0]);
    int poke = 0, poke_left = 0, failed = 0;
    printf("{\"task\":\"16.0a\",\"character\":\"ZEN\",\"step\":1,\"moves\":{");
    for (int mi = 0; mi < n; mi++) {
        const Move *mv = &moves[mi];
        const FiceMotion *mo = &zen.motions[mv->motion];
        int range[2] = {-1, -1}, lowest[2] = {-1, -1}, gaps[2] = {0, 0};
        for (int face = 0; face < 2; face++) {
            bool left = face == 0; int prev = 0;
            for (int d = 0; d <= MAX_D; d++) {
                Result r = try_move(mv, left, d);
                if (r.hit < 0) continue;
                if (r.hit) {
                    if (lowest[face] < 0) lowest[face] = d;
                    else if (!prev) gaps[face]++;
                    range[face] = d;
                }
                prev = r.hit;
            }
        }
        /* Convention probe: an idle target well inside range (half the contact range, no lower than the lowest hit). */
        int cd = range[0] / 2;
        if (lowest[0] > cd) cd = lowest[0];
        Result conv = try_move(mv, true, cd);
        int wlast_l, wfirst_l, wlast_r, wfirst_r;
        walk_in(mv, true, &wlast_l, &wfirst_l);
        walk_in(mv, false, &wlast_r, &wfirst_r);
        int wlast = wlast_l > wlast_r ? wlast_l : wlast_r;
        int wfirst = wfirst_l < wfirst_r ? wfirst_l : wfirst_r;
        if (wlast_l != wlast_r) failed = 1;
        int agree = range[0] == range[1];
        if (!agree) failed = 1;
        if (range[0] < 0) failed = 1;
        printf("%s\"%s\":{\"contact\":%d,\"contact_attacker_left\":%d,\"contact_attacker_right\":%d,"
               "\"lowest_hit\":%d,\"gaps\":%d,\"agree\":%s,\"attack_hit_area_right\":%d,"
               "\"start_up\":%d,\"active\":%d,\"frame_number\":%d,\"hit_step\":%d,"
               "\"hit_elapsed_before_step\":%d,\"hit_elapsed_after_step\":%d,"
               "\"walk_in_first_hit_elapsed\":%d,\"walk_in_last_hit_elapsed\":%d}",
               mi ? "," : "", mv->name, range[0] > range[1] ? range[0] : range[1], range[0], range[1],
               lowest[0], gaps[0] + gaps[1], agree ? "true" : "false", mo->attack_hit_area.right,
               mo->attack_start_up, mo->attack_active, mo->frame_number, conv.step,
               conv.elapsed_before, conv.elapsed_after, wfirst, wlast);
        if (mi < 4) {
            int c = range[0] > range[1] ? range[0] : range[1];
            if (c > poke) poke = c;
            if (range[0] > poke_left) poke_left = range[0];
        }
        if (check && (strcmp(mv->name, "STAND_B") == 0 || strcmp(mv->name, "CROUCH_B") == 0)) {
            int su = mo->attack_start_up;
            if (conv.hit != 1 || (conv.elapsed_after != su && conv.elapsed_after != su + 1)) {
                fprintf(stderr, "%s: hit at elapsed %d, start_up %d\n", mv->name, conv.elapsed_after, su);
                failed = 1;
            }
        }
    }
    printf("},\"poke_contact\":%d}\n", poke);
    if (failed) { fprintf(stderr, "contact_range: facings disagree or a move never hit\n"); return 1; }
    (void)poke_left;
    return 0;
}
