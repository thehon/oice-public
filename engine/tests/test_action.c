#include "../fice.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>


/* ---- Task 18.1a: fice_cc_keys, stepped through the engine. ---- */
static FiceCharData zen;

static FiceGame *new_game(void)
{
    FiceConfig cfg = {{400, 400}, {300, 300}, 3600, 1};
    FiceGame *g = calloc(1, sizeof *g);
    assert(g != NULL);
    fice_init(g, &cfg, &zen, &zen);
    return g;
}

/* One seat's queue: feed fice_cc_keys(index) every frame once it is empty, never a forced neutral. */
typedef struct { FiceKey keys[3]; int len, pos; } Queue;

static FiceKey queue_next(Queue *q, int index, bool front)
{
    if (q->pos >= q->len) {
        q->len = fice_cc_keys(index, front, q->keys);
        assert(q->len == 1 || q->len == 3);
        q->pos = 0;
    }
    return q->keys[q->pos++];
}

static void check_cc_lengths(void)
{
    FiceKey keys[3];
    int three = 0;
    for (int front = 0; front < 2; front++) {
        for (int index = 0; index < FICE_NUM_ISSUABLE; index++) {
            FiceAction a = fice_issuable[index];
            int length, slot;
            memset(keys, 0xFF, sizeof keys);
            length = fice_cc_keys(index, front != 0, keys);
            bool long_key = a == FICE_A_DASH || a == FICE_A_BACK_STEP ||
                            (a >= FICE_A_STAND_D_DF_FA && a <= FICE_A_AIR_D_DB_BB) || a == FICE_A_STAND_D_DF_FC;
            assert(length == (long_key ? 3 : 1));
            for (slot = length; slot < 3; slot++) assert(keys[slot] == 0);
            three += length == 3;
            if (index == 0) assert(length == 1 && keys[0] == 0);
            else if (a != FICE_A_AIR_GUARD && a != FICE_A_AIR_FA && a != FICE_A_AIR_FB) {
                FiceKey legacy[3];
                assert(fice_macro(a, front != 0, legacy) == length);
                for (slot = 0; slot < length; slot++) assert(keys[slot] == legacy[slot]);
            }
        }
        fice_cc_keys(fice_action_index(FICE_A_AIR_FA), front != 0, keys);
        assert(keys[0] == ((front ? FICE_KEY_R : FICE_KEY_L) | FICE_KEY_A) && keys[1] == 0 && keys[2] == 0);
        assert(fice_lever(keys[0], front != 0) == 6);
        fice_cc_keys(fice_action_index(FICE_A_AIR_FB), front != 0, keys);
        assert(keys[0] == ((front ? FICE_KEY_R : FICE_KEY_L) | FICE_KEY_B) && keys[1] == 0 && keys[2] == 0);
        assert(fice_lever(keys[0], front != 0) == 6);
        fice_cc_keys(10, front != 0, keys);
        assert(fice_issuable[10] == FICE_A_AIR_GUARD);
        assert(keys[0] == (front ? FICE_KEY_L : FICE_KEY_R) && keys[1] == 0 && keys[2] == 0);
        assert(fice_lever(keys[0], front != 0) == 4);
    }
    assert(three == 2 * (2 + 12 + 1));  /* DASH, BACK_STEP, 12 specials, FC, both facings */
    {
        FiceKey stale[3] = {0x11, 0x22, 0x33};
        assert(fice_cc_keys(-1, true, stale) == -1);
        assert(fice_cc_keys(FICE_NUM_ISSUABLE, true, stale) == -1);
        assert(stale[0] == 0x11 && stale[1] == 0x22 && stale[2] == 0x33);
    }
}

static void check_held_stand_guard_and_walk(void)
{
    FiceGame *g = new_game();
    Queue q = {{0}, 0, 0};
    int guard = 0;
    for (int t = 0; t < 60; t++) {
        assert(fice_step(g, queue_next(&q, 8, true), 0) == FICE_RUNNING);
        assert(g->s.f[0].action != FICE_A_BACK_STEP);
        guard += g->s.f[0].action == FICE_A_STAND_GUARD;
    }
    assert(g->s.f[0].action == FICE_A_STAND_GUARD);
    assert(guard >= 55);  /* held, not a 1-frame tap */
    free(g);

    g = new_game();
    memset(&q, 0, sizeof q);
    int x0 = g->s.f[0].x;
    for (int t = 0; t < 60; t++) {
        assert(fice_step(g, queue_next(&q, 1, true), 0) == FICE_RUNNING);
        assert(g->s.f[0].action != FICE_A_DASH);
    }
    assert(g->s.f[0].action == FICE_A_FORWARD_WALK);
    assert(g->s.f[0].x > x0 + 20);
    free(g);
}

static int poke_hp_lost(int guard_index, FiceKey poke, bool idle)
{
    FiceGame *g = new_game();
    Queue q = {{0}, 0, 0};
    int prev = 0;
    for (int t = 0; t < 1500; t++) {
        FiceKey p1 = idle ? 0 : queue_next(&q, guard_index, true), p2 = 0;
        if (g->s.f[1].x - g->s.f[0].x > 10) p2 = FICE_KEY_L;
        else if (g->s.f[1].control && !prev) p2 = poke;
        prev = (p2 & (FICE_KEY_A | FICE_KEY_B)) != 0;
        if (fice_step(g, p1, p2) != FICE_RUNNING) break;
    }
    int lost = 400 - g->s.f[0].hp;
    free(g);
    return lost;
}

static void check_crouch_guard_blocks_pokes(void)
{
    FiceKey pokes[2] = {FICE_KEY_B, (FiceKey)(FICE_KEY_D | FICE_KEY_B)};
    for (int p = 0; p < 2; p++) {
        int idle = poke_hp_lost(0, pokes[p], true);
        int held = poke_hp_lost(9, pokes[p], false);  /* index 9 = CROUCH_GUARD */
        assert(idle >= 300);
        assert(held <= 40);  /* RECOMMENDATIONS.md Appendix A: 30, the combo-counter bonus */
    }
}

/* Defender jumps `lag` frames after the attacker's take-off, then feeds `air` (an issuable index)
 * every frame; the attacker jumps in from
 * `start` and presses B `press` frames after take-off. Returns HP lost; *guarded counts AIR_GUARD frames. */
static int jump_in(int air, int start, int press, int lag, int *guarded, int *recov)
{
    FiceGame *g = new_game();
    Queue q = {{0}, 0, 0};
    int jt = -1;
    *guarded = *recov = 0;
    for (int t = 0; t < 200; t++) {
        FiceKey p1, p2 = 0;
        int dx = g->s.f[1].x - g->s.f[0].x;
        if (jt >= 0 && t >= jt + lag && t < jt + lag + 2) p1 = FICE_KEY_U;
        else if (g->s.f[0].state == FICE_S_AIR) p1 = queue_next(&q, air, true);
        else p1 = 0;
        if (jt < 0) {
            if (dx > start) p2 = FICE_KEY_L;
            else { p2 = (FiceKey)(FICE_KEY_U | FICE_KEY_L); jt = t; }
        } else if (t == jt + press) p2 = FICE_KEY_B;
        if (fice_step(g, p1, p2) != FICE_RUNNING) break;
        *guarded += g->s.f[0].action == FICE_A_AIR_GUARD;
        *recov += g->s.f[0].action == FICE_A_AIR_GUARD_RECOV;
    }
    int lost = 400 - g->s.f[0].hp;
    free(g);
    return lost;
}

static void check_air_guard_blocks_air_b(void)
{
    int found = 0;
    for (int start = 60; start <= 220 && !found; start += 10) {
        for (int press = 4; press <= 30 && !found; press += 2) {
            for (int lag = 0; lag <= 12 && !found; lag += 2) {
                int g1, r1, g2, r2;
                int open = jump_in(0, start, press, lag, &g1, &r1);   /* NEUTRAL in the air: no guard */
                int held = jump_in(10, start, press, lag, &g2, &r2);  /* AIR_GUARD held */
                (void)r1; (void)r2;
                if (open > 0 && g1 == 0 && g2 > 0 && held < open) found = 1;
            }
        }
    }
    assert(found);  /* AIR_GUARD is entered and blocks an AIR_B that lands on a neutral jumper */
}

static void check_air_forward_attacks(void)
{
    FiceAction wants[2] = {FICE_A_AIR_FA, FICE_A_AIR_FB};
    for (int w = 0; w < 2; w++) {
        {  /* seat 0 faces right; the back-facing keys are covered by check_cc_lengths */
            FiceGame *g = new_game();
            FiceKey key[3];
            int seen = 0, fed = 0;
            assert(fice_cc_keys(fice_action_index(wants[w]), true, key) == 1);
            for (int t = 0; t < 80 && !seen; t++) {
                FiceKey p1 = 0;
                if (t >= 5 && t < 7) p1 = FICE_KEY_U;
                else if (t >= 12 && !fed && g->s.f[0].state == FICE_S_AIR && g->s.f[0].control) {
                    p1 = key[0];
                    fed = 1;
                }
                assert(fice_step(g, p1, 0) == FICE_RUNNING);
                seen = g->s.f[0].action == wants[w];
            }
            if (!seen) fprintf(stderr, "%s did not start from a jump\n", fice_action_names[wants[w]]);
            assert(seen);
            free(g);
        }
    }
}

static void check_specials_resolve(void)
{
    for (int index = 1; index < FICE_NUM_ISSUABLE; index++) {
        FiceAction want = fice_issuable[index];
        FiceKey keys[3];
        if (fice_cc_keys(index, true, keys) != 3 || want == FICE_A_DASH || want == FICE_A_BACK_STEP) continue;
        bool air = want >= FICE_A_AIR_D_DF_FA && want <= FICE_A_AIR_D_DB_BB;
        FiceGame *g = new_game();
        int seen = 0, fed = -1;
        g->s.f[0].energy = 1000;  /* the super costs energy */
        for (int t = 0; t < 140 && !seen; t++) {
            FiceKey p1 = 0;
            if (air) {
                if (t >= 5 && t < 7) p1 = FICE_KEY_U;
                else if (fed < 0 && t >= 7 && g->s.f[0].state == FICE_S_AIR && g->s.f[0].speed_y >= -2) fed = 0;
            } else if (fed < 0 && t >= 2) fed = 0;
            if (fed >= 0 && fed < 3) p1 = keys[fed++];
            assert(fice_step(g, p1, 0) == FICE_RUNNING);
            seen = fed >= 3 && g->s.f[0].action == want;
        }
        if (!seen) fprintf(stderr, "special %s did not resolve\n", fice_action_names[want]);
        assert(seen);
        free(g);
    }
}

static void check_mask(const FiceCharData *data, FiceState state, int energy)
{
    FiceFighter fighter = {0};
    unsigned char mask[FICE_NUM_MACROS];
    fighter.data = data;
    fighter.state = state;
    fighter.energy = energy;
    fice_action_mask(&fighter, mask);
    assert(mask[0] == 1U);
    for (int index = 1; index < FICE_NUM_ISSUABLE; index++) {
        FiceAction action = fice_issuable[index];
        bool air_action = index == 10 || (index >= 17 && index <= 20) ||
                          (index >= 25 && index <= 28) || (index >= 35 && index <= 40);
        if (state == FICE_S_AIR) assert(mask[index] == (unsigned char)air_action);
        else if (action != FICE_A_STAND_D_DF_FC) assert(mask[index] == (unsigned char)!air_action);
    }
    int cost = -data->motions[FICE_A_STAND_D_DF_FC].attack_start_add_energy;
    if (state != FICE_S_AIR) assert(mask[41] == (unsigned char)(energy >= cost));
}

int main(int argc, char **argv)
{
    assert(argc == 2);
    {
        char err[256];
        assert(fice_load_char(argv[1], "ZEN", &zen, err, (int)sizeof err) == 0);
    }
    check_cc_lengths();
    check_held_stand_guard_and_walk();
    check_crouch_guard_blocks_pokes();
    check_air_guard_blocks_air_b();
    check_specials_resolve();
    check_air_forward_attacks();
    assert(fice_issuable[0] == FICE_A_NEUTRAL);
    for (int index = 0; index < FICE_NUM_ISSUABLE; index++) {
        FiceKey keys[3] = {0};
        assert(fice_action_index(fice_issuable[index]) == index);
        assert(fice_action_keys(index, true, keys) >= 0);
    }
    assert(fice_action_index(FICE_A_RISE) == -1);
    assert(fice_action_keys(-1, true, (FiceKey[3]){0}) == -1);
    {
        FiceKey stale[3] = {0x11, 0x22, 0x33};
        assert(fice_action_keys(-1, true, stale) == -1);
        assert(stale[0] == 0x11 && stale[1] == 0x22 && stale[2] == 0x33);
        assert(fice_action_keys(FICE_NUM_ISSUABLE, true, stale) == -1);
        assert(stale[0] == 0x11 && stale[1] == 0x22 && stale[2] == 0x33);
    }
    {
        FiceKey keys[3];
        int three_key = 0;
        memset(keys, 0xFF, sizeof keys);
        assert(fice_action_keys(0, true, keys) == 0);
        assert(keys[0] == 0 && keys[1] == 0 && keys[2] == 0);
        for (int front = 0; front < 2; front++) {
            for (int index = 0; index < FICE_NUM_ISSUABLE; index++) {
                int length, slot;
                memset(keys, 0xFF, sizeof keys);
                length = fice_action_keys(index, front != 0, keys);
                assert(length >= 0 && length <= 3);
                for (slot = length; slot < 3; slot++) assert(keys[slot] == 0);
                if (length != 3) continue;
                three_key++;
                assert(fice_action_keys(0, front != 0, keys) == 0);
                assert(keys[0] == 0 && keys[1] == 0 && keys[2] == 0);
            }
        }
        assert(three_key > 0);
    }
    {
        unsigned char mask[FICE_NUM_MACROS] = {0};
        fice_action_mask_empty(mask);
        assert(mask[0] == 1U);
        assert(mask[10] == 0U);  /* AIR_GUARD */
        assert(mask[17] == 0U);  /* AIR_A */
        assert(mask[35] == 0U);  /* AIR_D_DF_FA */
        assert(mask[1] == 1U);   /* FORWARD_WALK */
        assert(mask[13] == 1U);  /* STAND_A */
        assert(mask[41] == 0U);  /* STAND_D_DF_FC, energy cost */
    }
    const char *const names[] = {"ZEN", "NEZ", "GARNET", "LUD"};
    for (int character = 0; character < 4; character++) {
        FiceCharData data;
        char error[256];
        assert(fice_load_char(argv[1], names[character], &data, error, (int)sizeof(error)) == 0);
        check_mask(&data, FICE_S_STAND, 0);
        check_mask(&data, FICE_S_STAND, 300);
        check_mask(&data, FICE_S_AIR, 300);
    }
    return 0;
}
