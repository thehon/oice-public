#include <stdlib.h>
#include <string.h>
#include "fice.h"

/* Fixed-strategy opponents and the tal-pressure-v1 family, ids ascending.
 * engine/BOTS.md documents the ids and the rules below; this file is the
 * only place that implements them.
 * Every function takes the delayed FiceFrame and nothing else (F4/F5 D2): a
 * bot cannot reach live state even by accident. */

/* Murmur3's fmix32 finalizer. A bare LCG's low bits are exactly periodic for
 * a power-of-two modulus (F5 review S10: 16,000 draws mod 16 gave exactly
 * 1000 of each value, a 16-cycle) -- this mixes the state before any caller
 * takes it mod a legal-action count, without changing the LCG's own advance
 * (still bit-for-bit reproducible from *rng, just no longer read raw). */
static uint32_t mix32(uint32_t x)
{
    x ^= x >> 16; x *= UINT32_C(0x7feb352d);
    x ^= x >> 15; x *= UINT32_C(0x846ca68b);
    x ^= x >> 16;
    return x;
}

static uint32_t advance_rng(unsigned int *rng)
{
    uint32_t state = (uint32_t)*rng;
    state = state * UINT32_C(1664525) + UINT32_C(1013904223);
    *rng = state;
    return mix32(state);
}

static int pick_or_zero(int index, const unsigned char *mask)
{
    return (index >= 0 && mask[index]) ? index : 0;
}

/* THROW_A through STAND_D_DF_FC are contiguous at the end of fice_issuable
 * (OBS_SPEC.md's frozen order), so the first legal one from there is the
 * lowest-index legal attack. */
static int lowest_legal_attack(const unsigned char *mask)
{
    int start = fice_action_index(FICE_A_THROW_A);
    for (int index = start; index < FICE_NUM_ISSUABLE; ++index) {
        if (mask[index]) return index;
    }
    return 0;
}

/* F6 Task 2 Appendix C: like lowest_legal_attack but starting at STAND_A,
 * never a throw. fice_issuable's frozen order (fice_action.c) puts
 * THROW_A, THROW_B immediately before STAND_A, so this differs from
 * lowest_legal_attack by exactly skipping those two. THROW_A is legal from
 * frame 1 and whiffs at FICE_RANGE_CLOSE (engine/BOTS.md), which is most of
 * why rungs 2 and 4 lose to noise; rungs 6 and 7 use this instead. */
static int lowest_legal_strike(const unsigned char *mask)
{
    int start = fice_action_index(FICE_A_STAND_A);
    for (int index = start; index < FICE_NUM_ISSUABLE; ++index) {
        if (mask[index]) return index;
    }
    return 0;
}

/* F7 Task 1, Appendix B: highest-damage legal issuable attack, lowest index
 * breaking ties. Throws are included -- the reason rungs 6/7 excluded them
 * (lowest_legal_strike above) was that THROW_A whiffs at range, and
 * damage-ranking makes THROW_B a deliberate choice rather than an accident
 * of ordering. PHASE7.md's headline finding is that every existing rung
 * only ever throws the cheapest legal move (5 damage); this is the fix,
 * frozen under new ids per D2 -- rungs 6/7 keep lowest_legal_strike. */
static int best_legal_strike(const FiceFrame *view, int player, const unsigned char *mask)
{
    const FiceCharData *data = view->f[player].data;
    int best = 0, best_damage = -1;
    for (int index = 0; index < FICE_NUM_ISSUABLE; ++index) {
        if (!mask[index]) continue;
        int damage = data->motions[fice_issuable[index]].attack_hit_damage;
        if (damage > best_damage) { best_damage = damage; best = index; }
    }
    return best_damage > 0 ? best : 0;
}

static int guard_for_state(const FiceFighter *me, const unsigned char *mask)
{
    if (me->state == FICE_S_AIR) return pick_or_zero(fice_action_index(FICE_A_AIR_GUARD), mask);
    return pick_or_zero(fice_action_index(FICE_A_STAND_GUARD), mask);
}

static bool is_guard_action(FiceAction action)
{
    return action == FICE_A_STAND_GUARD || action == FICE_A_CROUCH_GUARD || action == FICE_A_AIR_GUARD;
}

int fice_bot_idle(const FiceFrame *view, int player, const unsigned char *mask, unsigned int *rng)
{
    (void)view; (void)player; (void)mask; (void)rng;
    return 0;
}

int fice_bot_random(const FiceFrame *view, int player, const unsigned char *mask, unsigned int *rng)
{
    int choices[FICE_NUM_ISSUABLE];
    int count = 0;
    (void)view; (void)player;
    for (int index = 0; index < FICE_NUM_ISSUABLE; ++index) {
        if (mask[index]) choices[count++] = index;
    }
    if (count == 0) return 0;
    return choices[advance_rng(rng) % (uint32_t)count];
}

/* An empty delayed view has no valid fighter data (fice.h's contract on
 * fice_delayed_view) -- only the first FICE_DELAY frames of a round, before
 * any real opponent position is known. Every bot below that reads view->f[]
 * falls back to NEUTRAL then, which fice_action_mask_empty always leaves
 * legal. */

int fice_bot_attack(const FiceFrame *view, int player, const unsigned char *mask, unsigned int *rng)
{
    const FiceFighter *me, *other;
    int dx;
    (void)rng;
    if (view->empty) return 0;
    me = &view->f[player]; other = &view->f[1 - player];
    dx = other->x - me->x;
    if ((dx < 0 ? -dx : dx) > FICE_RANGE_CLOSE) return pick_or_zero(fice_action_index(FICE_A_FORWARD_WALK), mask);
    return lowest_legal_attack(mask);
}

int fice_bot_block(const FiceFrame *view, int player, const unsigned char *mask, unsigned int *rng)
{
    const FiceFighter *me, *other;
    (void)rng;
    if (view->empty) return 0;
    me = &view->f[player]; other = &view->f[1 - player];
    if (me->state == FICE_S_AIR) return pick_or_zero(fice_action_index(FICE_A_AIR_GUARD), mask);
    if (other->has_attack && other->attack.attack_type == 3 /* LOW */) {
        return pick_or_zero(fice_action_index(FICE_A_CROUCH_GUARD), mask);
    }
    return pick_or_zero(fice_action_index(FICE_A_STAND_GUARD), mask);
}

int fice_bot_spacing(const FiceFrame *view, int player, const unsigned char *mask, unsigned int *rng)
{
    const FiceFighter *me, *other;
    int dx;
    (void)rng;
    if (view->empty) return 0;
    me = &view->f[player]; other = &view->f[1 - player];
    dx = other->x - me->x;
    if ((dx < 0 ? -dx : dx) > FICE_RANGE_CLOSE) return pick_or_zero(fice_action_index(FICE_A_FORWARD_WALK), mask);
    if (is_guard_action(other->action)) return pick_or_zero(fice_action_index(FICE_A_BACK_STEP), mask);
    return lowest_legal_attack(mask);
}

int fice_bot_fireball(const FiceFrame *view, int player, const unsigned char *mask, unsigned int *rng)
{
    const FiceFighter *me, *other;
    int dx;
    bool projectile_in_flight;
    (void)rng;
    if (view->empty) return 0;
    me = &view->f[player]; other = &view->f[1 - player];
    dx = other->x - me->x;
    projectile_in_flight = view->observer_proj_live[player][0] ||
        view->observer_proj_live[player][1] || view->observer_proj_live[player][2];
    if (!projectile_in_flight) {
        /* STAND_D_DF_FA is the fireball; STAND_D_DF_FC is the super. Same
         * motion-input shape, different button -- confusing the two here
         * cost real debugging time once already (F5 review S9). */
        int fireball = pick_or_zero(fice_action_index(FICE_A_STAND_D_DF_FA), mask);
        if (fireball != 0) return fireball;
    }
    if ((dx < 0 ? -dx : dx) <= FICE_RANGE_CLOSE) return guard_for_state(me, mask);
    return pick_or_zero(fice_action_index(FICE_A_BACK_STEP), mask);
}

/* F6 Task 2, engine/BOTS.md v2 Appendix C: the counter-attacker. Rung 3
 * (fice_bot_block) with the hole fixed -- it never takes the punish window,
 * which is most of why a policy that only learns to keep attacking into a
 * blocking opponent loses badly here. */
int fice_bot_punish(const FiceFrame *view, int player, const unsigned char *mask, unsigned int *rng)
{
    const FiceFighter *me, *other;
    int dx;
    (void)rng;
    if (view->empty) return 0;
    me = &view->f[player]; other = &view->f[1 - player];
    if (me->state == FICE_S_AIR) return pick_or_zero(fice_action_index(FICE_A_AIR_GUARD), mask);
    dx = other->x - me->x;
    if ((dx < 0 ? -dx : dx) <= FICE_RANGE_CLOSE && !other->control) {
        return lowest_legal_strike(mask);
    }
    if (other->has_attack && other->attack.attack_type == 3 /* LOW */) {
        return pick_or_zero(fice_action_index(FICE_A_CROUCH_GUARD), mask);
    }
    return pick_or_zero(fice_action_index(FICE_A_STAND_GUARD), mask);
}

/* F6 Task 2, engine/BOTS.md v2 Appendix C: the spacing bot PHASE5.md
 * Appendix A actually described, under its own id because rung 4
 * (fice_bot_spacing) is frozen (F5 review S4) and never backs off when the
 * opponent gets too close. This one holds [FICE_RANGE_CLOSE,
 * FICE_RANGE_FAR] instead of only walking forward. */
int fice_bot_zone(const FiceFrame *view, int player, const unsigned char *mask, unsigned int *rng)
{
    const FiceFighter *me, *other;
    int dx, distance;
    (void)rng;
    if (view->empty) return 0;
    me = &view->f[player]; other = &view->f[1 - player];
    dx = other->x - me->x;
    distance = dx < 0 ? -dx : dx;
    if (distance > FICE_RANGE_FAR) return pick_or_zero(fice_action_index(FICE_A_FORWARD_WALK), mask);
    if (distance < FICE_RANGE_CLOSE) return pick_or_zero(fice_action_index(FICE_A_BACK_STEP), mask);
    if (!other->control) return lowest_legal_strike(mask);
    if (is_guard_action(other->action)) return pick_or_zero(fice_action_index(FICE_A_BACK_STEP), mask);
    return lowest_legal_strike(mask);
}

/* F7 Task 1, Appendix B: rung 6's logic (fice_bot_punish), best_legal_strike
 * in place of lowest_legal_strike. */
int fice_bot_strike(const FiceFrame *view, int player, const unsigned char *mask, unsigned int *rng)
{
    const FiceFighter *me, *other;
    int dx;
    (void)rng;
    if (view->empty) return 0;
    me = &view->f[player]; other = &view->f[1 - player];
    if (me->state == FICE_S_AIR) return pick_or_zero(fice_action_index(FICE_A_AIR_GUARD), mask);
    dx = other->x - me->x;
    if ((dx < 0 ? -dx : dx) <= FICE_RANGE_CLOSE && !other->control) {
        return best_legal_strike(view, player, mask);
    }
    if (other->has_attack && other->attack.attack_type == 3 /* LOW */) {
        return pick_or_zero(fice_action_index(FICE_A_CROUCH_GUARD), mask);
    }
    return pick_or_zero(fice_action_index(FICE_A_STAND_GUARD), mask);
}

/* F7 Task 1, Appendix B: rung 7's logic (fice_bot_zone), same substitution. */
int fice_bot_zone_hard(const FiceFrame *view, int player, const unsigned char *mask, unsigned int *rng)
{
    const FiceFighter *me, *other;
    int dx, distance;
    (void)rng;
    if (view->empty) return 0;
    me = &view->f[player]; other = &view->f[1 - player];
    dx = other->x - me->x;
    distance = dx < 0 ? -dx : dx;
    if (distance > FICE_RANGE_FAR) return pick_or_zero(fice_action_index(FICE_A_FORWARD_WALK), mask);
    if (distance < FICE_RANGE_CLOSE) return pick_or_zero(fice_action_index(FICE_A_BACK_STEP), mask);
    if (!other->control) return best_legal_strike(view, player, mask);
    if (is_guard_action(other->action)) return pick_or_zero(fice_action_index(FICE_A_BACK_STEP), mask);
    return best_legal_strike(view, player, mask);
}


/* Task 10.6a-c. tal-pressure-v1. The 80 ids below append to the frozen
 * ladder. Each id is one manifest combination; only its own decisions and
 * the delayed view are inputs. */
enum { PRESSURE_POKE = 0, PRESSURE_JUMP, PRESSURE_WHIFF, PRESSURE_THROW };

/* Task 10.7a. One forecast scratch per thread, initialized lazily from the
 * delayed view's character data. No allocation per call. */
#if defined(__cplusplus)
static thread_local FiceGame fice_forecast_scratch;
static thread_local int fice_forecast_ready;
#else
static _Thread_local FiceGame fice_forecast_scratch;
static _Thread_local int fice_forecast_ready;
#endif

typedef struct {
    int style;
    int a, b, c, d, e;
} FicePressureParams;

/* Generated in tools/pressure.py combinations(2) order from calibration.json;
 * the v2 manifests map each id to these same parameters. Do not reorder
 * without a new version. */
static const FicePressureParams fice_pressure_params[FICE_BOT_PRESS_COUNT] = {
    {PRESSURE_POKE, FICE_A_STAND_B, FICE_A_STAND_F_D_DFB, 105, 0, 0}, /* 10: STAND_B->STAND_F_D_DFB R105 */
    {PRESSURE_POKE, FICE_A_STAND_B, FICE_A_STAND_F_D_DFB, 105, 0, 128}, /* 11: STAND_B->STAND_F_D_DFB R105 */
    {PRESSURE_POKE, FICE_A_STAND_B, FICE_A_STAND_F_D_DFB, 105, 64, 0}, /* 12: STAND_B->STAND_F_D_DFB R105 */
    {PRESSURE_POKE, FICE_A_STAND_B, FICE_A_STAND_F_D_DFB, 105, 64, 128}, /* 13: STAND_B->STAND_F_D_DFB R105 */
    {PRESSURE_POKE, FICE_A_STAND_B, FICE_A_STAND_F_D_DFB, 140, 0, 0}, /* 14: STAND_B->STAND_F_D_DFB R140 */
    {PRESSURE_POKE, FICE_A_STAND_B, FICE_A_STAND_F_D_DFB, 140, 0, 128}, /* 15: STAND_B->STAND_F_D_DFB R140 */
    {PRESSURE_POKE, FICE_A_STAND_B, FICE_A_STAND_F_D_DFB, 140, 64, 0}, /* 16: STAND_B->STAND_F_D_DFB R140 */
    {PRESSURE_POKE, FICE_A_STAND_B, FICE_A_STAND_F_D_DFB, 140, 64, 128}, /* 17: STAND_B->STAND_F_D_DFB R140 */
    {PRESSURE_POKE, FICE_A_STAND_B, FICE_A_STAND_D_DB_BB, 105, 0, 0}, /* 18: STAND_B->STAND_D_DB_BB R105 */
    {PRESSURE_POKE, FICE_A_STAND_B, FICE_A_STAND_D_DB_BB, 105, 0, 128}, /* 19: STAND_B->STAND_D_DB_BB R105 */
    {PRESSURE_POKE, FICE_A_STAND_B, FICE_A_STAND_D_DB_BB, 105, 64, 0}, /* 20: STAND_B->STAND_D_DB_BB R105 */
    {PRESSURE_POKE, FICE_A_STAND_B, FICE_A_STAND_D_DB_BB, 105, 64, 128}, /* 21: STAND_B->STAND_D_DB_BB R105 */
    {PRESSURE_POKE, FICE_A_STAND_B, FICE_A_STAND_D_DB_BB, 140, 0, 0}, /* 22: STAND_B->STAND_D_DB_BB R140 */
    {PRESSURE_POKE, FICE_A_STAND_B, FICE_A_STAND_D_DB_BB, 140, 0, 128}, /* 23: STAND_B->STAND_D_DB_BB R140 */
    {PRESSURE_POKE, FICE_A_STAND_B, FICE_A_STAND_D_DB_BB, 140, 64, 0}, /* 24: STAND_B->STAND_D_DB_BB R140 */
    {PRESSURE_POKE, FICE_A_STAND_B, FICE_A_STAND_D_DB_BB, 140, 64, 128}, /* 25: STAND_B->STAND_D_DB_BB R140 */
    {PRESSURE_POKE, FICE_A_CROUCH_A, FICE_A_STAND_F_D_DFB, 94, 0, 0}, /* 26: CROUCH_A->STAND_F_D_DFB R94 */
    {PRESSURE_POKE, FICE_A_CROUCH_A, FICE_A_STAND_F_D_DFB, 94, 0, 128}, /* 27: CROUCH_A->STAND_F_D_DFB R94 */
    {PRESSURE_POKE, FICE_A_CROUCH_A, FICE_A_STAND_F_D_DFB, 94, 64, 0}, /* 28: CROUCH_A->STAND_F_D_DFB R94 */
    {PRESSURE_POKE, FICE_A_CROUCH_A, FICE_A_STAND_F_D_DFB, 94, 64, 128}, /* 29: CROUCH_A->STAND_F_D_DFB R94 */
    {PRESSURE_POKE, FICE_A_CROUCH_A, FICE_A_STAND_F_D_DFB, 125, 0, 0}, /* 30: CROUCH_A->STAND_F_D_DFB R125 */
    {PRESSURE_POKE, FICE_A_CROUCH_A, FICE_A_STAND_F_D_DFB, 125, 0, 128}, /* 31: CROUCH_A->STAND_F_D_DFB R125 */
    {PRESSURE_POKE, FICE_A_CROUCH_A, FICE_A_STAND_F_D_DFB, 125, 64, 0}, /* 32: CROUCH_A->STAND_F_D_DFB R125 */
    {PRESSURE_POKE, FICE_A_CROUCH_A, FICE_A_STAND_F_D_DFB, 125, 64, 128}, /* 33: CROUCH_A->STAND_F_D_DFB R125 */
    {PRESSURE_POKE, FICE_A_CROUCH_A, FICE_A_STAND_D_DB_BB, 94, 0, 0}, /* 34: CROUCH_A->STAND_D_DB_BB R94 */
    {PRESSURE_POKE, FICE_A_CROUCH_A, FICE_A_STAND_D_DB_BB, 94, 0, 128}, /* 35: CROUCH_A->STAND_D_DB_BB R94 */
    {PRESSURE_POKE, FICE_A_CROUCH_A, FICE_A_STAND_D_DB_BB, 94, 64, 0}, /* 36: CROUCH_A->STAND_D_DB_BB R94 */
    {PRESSURE_POKE, FICE_A_CROUCH_A, FICE_A_STAND_D_DB_BB, 94, 64, 128}, /* 37: CROUCH_A->STAND_D_DB_BB R94 */
    {PRESSURE_POKE, FICE_A_CROUCH_A, FICE_A_STAND_D_DB_BB, 125, 0, 0}, /* 38: CROUCH_A->STAND_D_DB_BB R125 */
    {PRESSURE_POKE, FICE_A_CROUCH_A, FICE_A_STAND_D_DB_BB, 125, 0, 128}, /* 39: CROUCH_A->STAND_D_DB_BB R125 */
    {PRESSURE_POKE, FICE_A_CROUCH_A, FICE_A_STAND_D_DB_BB, 125, 64, 0}, /* 40: CROUCH_A->STAND_D_DB_BB R125 */
    {PRESSURE_POKE, FICE_A_CROUCH_A, FICE_A_STAND_D_DB_BB, 125, 64, 128}, /* 41: CROUCH_A->STAND_D_DB_BB R125 */
    {PRESSURE_POKE, FICE_A_CROUCH_B, FICE_A_STAND_F_D_DFB, 109, 0, 0}, /* 42: CROUCH_B->STAND_F_D_DFB R109 */
    {PRESSURE_POKE, FICE_A_CROUCH_B, FICE_A_STAND_F_D_DFB, 109, 0, 128}, /* 43: CROUCH_B->STAND_F_D_DFB R109 */
    {PRESSURE_POKE, FICE_A_CROUCH_B, FICE_A_STAND_F_D_DFB, 109, 64, 0}, /* 44: CROUCH_B->STAND_F_D_DFB R109 */
    {PRESSURE_POKE, FICE_A_CROUCH_B, FICE_A_STAND_F_D_DFB, 109, 64, 128}, /* 45: CROUCH_B->STAND_F_D_DFB R109 */
    {PRESSURE_POKE, FICE_A_CROUCH_B, FICE_A_STAND_F_D_DFB, 145, 0, 0}, /* 46: CROUCH_B->STAND_F_D_DFB R145 */
    {PRESSURE_POKE, FICE_A_CROUCH_B, FICE_A_STAND_F_D_DFB, 145, 0, 128}, /* 47: CROUCH_B->STAND_F_D_DFB R145 */
    {PRESSURE_POKE, FICE_A_CROUCH_B, FICE_A_STAND_F_D_DFB, 145, 64, 0}, /* 48: CROUCH_B->STAND_F_D_DFB R145 */
    {PRESSURE_POKE, FICE_A_CROUCH_B, FICE_A_STAND_F_D_DFB, 145, 64, 128}, /* 49: CROUCH_B->STAND_F_D_DFB R145 */
    {PRESSURE_POKE, FICE_A_CROUCH_B, FICE_A_STAND_D_DB_BB, 109, 0, 0}, /* 50: CROUCH_B->STAND_D_DB_BB R109 */
    {PRESSURE_POKE, FICE_A_CROUCH_B, FICE_A_STAND_D_DB_BB, 109, 0, 128}, /* 51: CROUCH_B->STAND_D_DB_BB R109 */
    {PRESSURE_POKE, FICE_A_CROUCH_B, FICE_A_STAND_D_DB_BB, 109, 64, 0}, /* 52: CROUCH_B->STAND_D_DB_BB R109 */
    {PRESSURE_POKE, FICE_A_CROUCH_B, FICE_A_STAND_D_DB_BB, 109, 64, 128}, /* 53: CROUCH_B->STAND_D_DB_BB R109 */
    {PRESSURE_POKE, FICE_A_CROUCH_B, FICE_A_STAND_D_DB_BB, 145, 0, 0}, /* 54: CROUCH_B->STAND_D_DB_BB R145 */
    {PRESSURE_POKE, FICE_A_CROUCH_B, FICE_A_STAND_D_DB_BB, 145, 0, 128}, /* 55: CROUCH_B->STAND_D_DB_BB R145 */
    {PRESSURE_POKE, FICE_A_CROUCH_B, FICE_A_STAND_D_DB_BB, 145, 64, 0}, /* 56: CROUCH_B->STAND_D_DB_BB R145 */
    {PRESSURE_POKE, FICE_A_CROUCH_B, FICE_A_STAND_D_DB_BB, 145, 64, 128}, /* 57: CROUCH_B->STAND_D_DB_BB R145 */
    {PRESSURE_JUMP, 0, 380, FICE_A_AIR_B, 1, 0}, /* 58: [0,380] AIR_B k1 */
    {PRESSURE_JUMP, 0, 380, FICE_A_AIR_B, 1, 77}, /* 59: [0,380] AIR_B k1 */
    {PRESSURE_JUMP, 0, 385, FICE_A_AIR_B, 2, 0}, /* 60: [0,385] AIR_B k2 */
    {PRESSURE_JUMP, 0, 385, FICE_A_AIR_B, 2, 77}, /* 61: [0,385] AIR_B k2 */
    {PRESSURE_JUMP, 0, 235, FICE_A_AIR_DB, 1, 0}, /* 62: [0,235] AIR_DB k1 */
    {PRESSURE_JUMP, 0, 235, FICE_A_AIR_DB, 1, 77}, /* 63: [0,235] AIR_DB k1 */
    {PRESSURE_JUMP, 0, 255, FICE_A_AIR_DB, 2, 0}, /* 64: [0,255] AIR_DB k2 */
    {PRESSURE_JUMP, 0, 255, FICE_A_AIR_DB, 2, 77}, /* 65: [0,255] AIR_DB k2 */
    {PRESSURE_JUMP, 95, 285, FICE_A_AIR_B, 1, 0}, /* 66: [95,285] AIR_B k1 */
    {PRESSURE_JUMP, 95, 285, FICE_A_AIR_B, 1, 77}, /* 67: [95,285] AIR_B k1 */
    {PRESSURE_JUMP, 96, 289, FICE_A_AIR_B, 2, 0}, /* 68: [96,289] AIR_B k2 */
    {PRESSURE_JUMP, 96, 289, FICE_A_AIR_B, 2, 77}, /* 69: [96,289] AIR_B k2 */
    {PRESSURE_JUMP, 58, 177, FICE_A_AIR_DB, 1, 0}, /* 70: [58,177] AIR_DB k1 */
    {PRESSURE_JUMP, 58, 177, FICE_A_AIR_DB, 1, 77}, /* 71: [58,177] AIR_DB k1 */
    {PRESSURE_JUMP, 63, 192, FICE_A_AIR_DB, 2, 0}, /* 72: [63,192] AIR_DB k2 */
    {PRESSURE_JUMP, 63, 192, FICE_A_AIR_DB, 2, 77}, /* 73: [63,192] AIR_DB k2 */
    {PRESSURE_WHIFF, 230, 8, FICE_A_STAND_FB, 230, 0}, /* 74: H230 m8 STAND_FB reach230 */
    {PRESSURE_WHIFF, 155, 8, FICE_A_STAND_F_D_DFB, 155, 0}, /* 75: H155 m8 STAND_F_D_DFB reach155 */
    {PRESSURE_WHIFF, 230, 14, FICE_A_STAND_FB, 230, 0}, /* 76: H230 m14 STAND_FB reach230 */
    {PRESSURE_WHIFF, 155, 14, FICE_A_STAND_F_D_DFB, 155, 0}, /* 77: H155 m14 STAND_F_D_DFB reach155 */
    {PRESSURE_WHIFF, 288, 8, FICE_A_STAND_FB, 230, 0}, /* 78: H288 m8 STAND_FB reach230 */
    {PRESSURE_WHIFF, 194, 8, FICE_A_STAND_F_D_DFB, 155, 0}, /* 79: H194 m8 STAND_F_D_DFB reach155 */
    {PRESSURE_WHIFF, 288, 14, FICE_A_STAND_FB, 230, 0}, /* 80: H288 m14 STAND_FB reach230 */
    {PRESSURE_WHIFF, 194, 14, FICE_A_STAND_F_D_DFB, 155, 0}, /* 81: H194 m14 STAND_F_D_DFB reach155 */
    {PRESSURE_THROW, 2, 79, 77, 105, 0}, /* 82: G2 T79 p0.3 reach105 */
    {PRESSURE_THROW, 2, 79, 154, 105, 0}, /* 83: G2 T79 p0.6 reach105 */
    {PRESSURE_THROW, 2, 105, 77, 105, 0}, /* 84: G2 T105 p0.3 reach105 */
    {PRESSURE_THROW, 2, 105, 154, 105, 0}, /* 85: G2 T105 p0.6 reach105 */
    {PRESSURE_THROW, 4, 79, 77, 105, 0}, /* 86: G4 T79 p0.3 reach105 */
    {PRESSURE_THROW, 4, 79, 154, 105, 0}, /* 87: G4 T79 p0.6 reach105 */
    {PRESSURE_THROW, 4, 105, 77, 105, 0}, /* 88: G4 T105 p0.3 reach105 */
    {PRESSURE_THROW, 4, 105, 154, 105, 0}, /* 89: G4 T105 p0.6 reach105 */
};


static const FicePressureParams fice_forecast_params[FICE_BOT_FORECAST_COUNT] = {
    {PRESSURE_POKE, FICE_A_STAND_B, FICE_A_STAND_F_D_DFB, 105, 0, 0},
    {PRESSURE_POKE, FICE_A_STAND_B, FICE_A_STAND_F_D_DFB, 105, 0, 128},
    {PRESSURE_POKE, FICE_A_STAND_B, FICE_A_STAND_F_D_DFB, 105, 64, 0},
    {PRESSURE_POKE, FICE_A_STAND_B, FICE_A_STAND_F_D_DFB, 105, 64, 128},
    {PRESSURE_POKE, FICE_A_STAND_B, FICE_A_STAND_F_D_DFB, 140, 0, 0},
    {PRESSURE_POKE, FICE_A_STAND_B, FICE_A_STAND_F_D_DFB, 140, 0, 128},
    {PRESSURE_POKE, FICE_A_STAND_B, FICE_A_STAND_F_D_DFB, 140, 64, 0},
    {PRESSURE_POKE, FICE_A_STAND_B, FICE_A_STAND_F_D_DFB, 140, 64, 128},
    {PRESSURE_POKE, FICE_A_STAND_B, FICE_A_STAND_D_DB_BB, 105, 0, 0},
    {PRESSURE_POKE, FICE_A_STAND_B, FICE_A_STAND_D_DB_BB, 105, 0, 128},
    {PRESSURE_POKE, FICE_A_STAND_B, FICE_A_STAND_D_DB_BB, 105, 64, 0},
    {PRESSURE_POKE, FICE_A_STAND_B, FICE_A_STAND_D_DB_BB, 105, 64, 128},
    {PRESSURE_POKE, FICE_A_STAND_B, FICE_A_STAND_D_DB_BB, 140, 0, 0},
    {PRESSURE_POKE, FICE_A_STAND_B, FICE_A_STAND_D_DB_BB, 140, 0, 128},
    {PRESSURE_POKE, FICE_A_STAND_B, FICE_A_STAND_D_DB_BB, 140, 64, 0},
    {PRESSURE_POKE, FICE_A_STAND_B, FICE_A_STAND_D_DB_BB, 140, 64, 128},
    {PRESSURE_POKE, FICE_A_CROUCH_A, FICE_A_STAND_F_D_DFB, 94, 0, 0},
    {PRESSURE_POKE, FICE_A_CROUCH_A, FICE_A_STAND_F_D_DFB, 94, 0, 128},
    {PRESSURE_POKE, FICE_A_CROUCH_A, FICE_A_STAND_F_D_DFB, 94, 64, 0},
    {PRESSURE_POKE, FICE_A_CROUCH_A, FICE_A_STAND_F_D_DFB, 94, 64, 128},
    {PRESSURE_POKE, FICE_A_CROUCH_A, FICE_A_STAND_F_D_DFB, 125, 0, 0},
    {PRESSURE_POKE, FICE_A_CROUCH_A, FICE_A_STAND_F_D_DFB, 125, 0, 128},
    {PRESSURE_POKE, FICE_A_CROUCH_A, FICE_A_STAND_F_D_DFB, 125, 64, 0},
    {PRESSURE_POKE, FICE_A_CROUCH_A, FICE_A_STAND_F_D_DFB, 125, 64, 128},
    {PRESSURE_POKE, FICE_A_CROUCH_A, FICE_A_STAND_D_DB_BB, 94, 0, 0},
    {PRESSURE_POKE, FICE_A_CROUCH_A, FICE_A_STAND_D_DB_BB, 94, 0, 128},
    {PRESSURE_POKE, FICE_A_CROUCH_A, FICE_A_STAND_D_DB_BB, 94, 64, 0},
    {PRESSURE_POKE, FICE_A_CROUCH_A, FICE_A_STAND_D_DB_BB, 94, 64, 128},
    {PRESSURE_POKE, FICE_A_CROUCH_A, FICE_A_STAND_D_DB_BB, 125, 0, 0},
    {PRESSURE_POKE, FICE_A_CROUCH_A, FICE_A_STAND_D_DB_BB, 125, 0, 128},
    {PRESSURE_POKE, FICE_A_CROUCH_A, FICE_A_STAND_D_DB_BB, 125, 64, 0},
    {PRESSURE_POKE, FICE_A_CROUCH_A, FICE_A_STAND_D_DB_BB, 125, 64, 128},
    {PRESSURE_POKE, FICE_A_CROUCH_B, FICE_A_STAND_F_D_DFB, 109, 0, 0},
    {PRESSURE_POKE, FICE_A_CROUCH_B, FICE_A_STAND_F_D_DFB, 109, 0, 128},
    {PRESSURE_POKE, FICE_A_CROUCH_B, FICE_A_STAND_F_D_DFB, 109, 64, 0},
    {PRESSURE_POKE, FICE_A_CROUCH_B, FICE_A_STAND_F_D_DFB, 109, 64, 128},
    {PRESSURE_POKE, FICE_A_CROUCH_B, FICE_A_STAND_F_D_DFB, 145, 0, 0},
    {PRESSURE_POKE, FICE_A_CROUCH_B, FICE_A_STAND_F_D_DFB, 145, 0, 128},
    {PRESSURE_POKE, FICE_A_CROUCH_B, FICE_A_STAND_F_D_DFB, 145, 64, 0},
    {PRESSURE_POKE, FICE_A_CROUCH_B, FICE_A_STAND_F_D_DFB, 145, 64, 128},
    {PRESSURE_POKE, FICE_A_CROUCH_B, FICE_A_STAND_D_DB_BB, 109, 0, 0},
    {PRESSURE_POKE, FICE_A_CROUCH_B, FICE_A_STAND_D_DB_BB, 109, 0, 128},
    {PRESSURE_POKE, FICE_A_CROUCH_B, FICE_A_STAND_D_DB_BB, 109, 64, 0},
    {PRESSURE_POKE, FICE_A_CROUCH_B, FICE_A_STAND_D_DB_BB, 109, 64, 128},
    {PRESSURE_POKE, FICE_A_CROUCH_B, FICE_A_STAND_D_DB_BB, 145, 0, 0},
    {PRESSURE_POKE, FICE_A_CROUCH_B, FICE_A_STAND_D_DB_BB, 145, 0, 128},
    {PRESSURE_POKE, FICE_A_CROUCH_B, FICE_A_STAND_D_DB_BB, 145, 64, 0},
    {PRESSURE_POKE, FICE_A_CROUCH_B, FICE_A_STAND_D_DB_BB, 145, 64, 128},
    {PRESSURE_JUMP, 0, 380, FICE_A_AIR_B, 1, 0},
    {PRESSURE_JUMP, 0, 380, FICE_A_AIR_B, 1, 77},
    {PRESSURE_JUMP, 0, 385, FICE_A_AIR_B, 2, 0},
    {PRESSURE_JUMP, 0, 385, FICE_A_AIR_B, 2, 77},
    {PRESSURE_JUMP, 0, 235, FICE_A_AIR_DB, 1, 0},
    {PRESSURE_JUMP, 0, 235, FICE_A_AIR_DB, 1, 77},
    {PRESSURE_JUMP, 0, 255, FICE_A_AIR_DB, 2, 0},
    {PRESSURE_JUMP, 0, 255, FICE_A_AIR_DB, 2, 77},
    {PRESSURE_JUMP, 95, 285, FICE_A_AIR_B, 1, 0},
    {PRESSURE_JUMP, 95, 285, FICE_A_AIR_B, 1, 77},
    {PRESSURE_JUMP, 96, 289, FICE_A_AIR_B, 2, 0},
    {PRESSURE_JUMP, 96, 289, FICE_A_AIR_B, 2, 77},
    {PRESSURE_JUMP, 58, 177, FICE_A_AIR_DB, 1, 0},
    {PRESSURE_JUMP, 58, 177, FICE_A_AIR_DB, 1, 77},
    {PRESSURE_JUMP, 63, 192, FICE_A_AIR_DB, 2, 0},
    {PRESSURE_JUMP, 63, 192, FICE_A_AIR_DB, 2, 77},
};

static int pressure_abs(int value)
{
    return value < 0 ? -value : value;
}

/* The same body-centre quantity F5 Task 3 uses: the centre of the current
 * motion's hit area, mirrored for a right-facing fighter. */
static int pressure_centre(const FiceFighter *f)
{
    const FiceHitArea *area = &f->data->motions[f->action].hit_area;
    int left = f->front ? area->left + f->x : f->data->graphic_size_x - area->right + f->x;
    int right = f->front ? area->right + f->x : f->data->graphic_size_x - area->left + f->x;
    return (left + right) / 2;
}

static int pressure_distance(const FiceFrame *view, int player)
{
    return pressure_abs(pressure_centre(&view->f[1 - player]) - pressure_centre(&view->f[player]));
}

static bool pressure_chance(unsigned int *rng, int threshold)
{
    return threshold > 0 && (int)(advance_rng(rng) & UINT32_C(0xff)) < threshold;
}

static int pressure_legal(int action, const unsigned char *mask)
{
    return (action >= 0 && action < FICE_NUM_ISSUABLE && mask[action]) ? action : 0;
}

static int pressure_index(FiceAction action)
{
    return fice_action_index(action);
}

static bool pressure_attack_seen(const FiceFrame *view, int player, int distance)
{
    const FiceFighter *other = &view->f[1 - player];
    return distance <= FICE_RANGE_CLOSE && other->has_attack;
}

static int pressure_guard(const FiceFighter *me, const unsigned char *mask)
{
    return guard_for_state(me, mask);
}

static int pressure_follow_delay(FiceAction opener)
{
    /* Reviewer 10.6, measured in the engine (opener keys at decision 0,
     * follow keys at decision d, four frames per decision): STAND_B cancels
     * into STAND_F_D_DFB at d = 4 or 5 and starts blind after recovery from
     * d = 6; CROUCH_A cancels at d = 3 and is blind from d = 4. CROUCH_B's
     * cancel window is one frame and never accepts a macro, so it has no
     * follow-up (0). test_bots.c checks each in the engine. */
    switch (opener) {
    case FICE_A_STAND_B: return 4;
    /* CROUCH_A's 3-decision (12-frame) cancel sits inside the 14-frame
     * delay, so the delayed view cannot distinguish a dropped opener from a
     * live one; measured blind starts against BLOCK were far above 5%.
     * Reviewer 10.6e: make it inert rather than forecast. */
    case FICE_A_CROUCH_A: return 0;
    default: return 0;
    }
}

/* Reviewer 10.6. The bot's own committed motion, in decisions, from the
 * motion table: it must not issue a new commitment while the last one is
 * still running, or the new macro is dropped and a later timed follow-up
 * fires blind. */
static void pressure_commit(FiceBotState *state, const FiceFighter *me, int action)
{
    FiceAction motion;
    int frames;
    if (action <= 0 || action >= FICE_NUM_ISSUABLE) return;
    motion = fice_issuable[action];
    /* Only attacks commit; walking, guarding and jumps stay interruptible. */
    if (me->data->motions[motion].attack_hit_damage <= 0) return;
    frames = me->data->motions[motion].frame_number;
    if (frames > 0) state->busy_until = state->decisions + (frames + 3) / 4;
}

static void pressure_start_poke(FiceBotState *state, FiceAction opener,
                                FiceAction follow, int decisions)
{
    state->opener = pressure_index(opener);
    state->opener_at = decisions;
    state->follow = pressure_index(follow);
    state->follow_at = decisions + pressure_follow_delay(opener);
    state->follow_done = 0;
    if (pressure_follow_delay(opener) == 0) state->opener = -1;
}

/* -1 means no pending opener; 0 means still pending but this decision is
 * neutral; >0 is the follow-up to issue. */
static int pressure_pending(FiceBotState *state, const FiceFrame *view, int player,
                            const unsigned char *mask)
{
    if (state->opener < 0) return -1;
    if (state->decisions < state->follow_at) return 0;
    /* Reviewer 10.6. When the follow-up decision is later than the delay,
     * the delayed view already shows our own fighter after the opener was
     * pressed. If it is not in the opener motion, the opener was dropped:
     * do not throw the follow-up blind. */
    if ((state->follow_at - state->opener_at) * 4 > FICE_DELAY
        && fice_action_index(view->f[player].action) != state->opener) {
        state->opener = -1;
        return 0;
    }
    /* Issue the follow-up blind at the frozen offset. The engine's
     * able_action accepts it only with hit_confirm inside the cancel
     * window; if the poke was guarded or whiffed it is rejected, and the
     * next decision must be NEUTRAL rather than a blind retry. */
    int action = (state->follow >= 0) ? pressure_legal(state->follow, mask) : 0;
    state->opener = -1;
    state->follow_done = 1;
    return action;
}

static int pressure_poke(const FicePressureParams *p, FiceBotState *state,
                         const FiceFrame *present, const FiceFrame *delayed,
                         int player, const unsigned char *mask,
                         unsigned int *rng, bool projected)
{
    int distance = pressure_distance(present, player);
    int pending = pressure_pending(state, delayed, player, mask);
    (void)projected;
    if (pending >= 0) return pending;
    if (distance > p->c) {
        return pressure_chance(rng, p->d)
            ? 0 : pressure_legal(pressure_index(FICE_A_FORWARD_WALK), mask);
    }
    if (pressure_attack_seen(present, player, distance)
        && pressure_chance(rng, p->e))
        return pressure_guard(&present->f[player], mask);
    if (state->decisions < state->busy_until) return 0;
    int opener = pressure_legal(pressure_index((FiceAction)p->a), mask);
    if (opener == 0) return 0;
    pressure_start_poke(state, (FiceAction)p->a, (FiceAction)p->b, state->decisions);
    return opener;
}

static int pressure_jump(const FicePressureParams *p, FiceBotState *state,
                         const FiceFrame *present, const FiceFrame *delayed,
                         int player, const unsigned char *mask,
                         unsigned int *rng, bool projected)
{
    const FiceFighter *me = &delayed->f[player];
    int distance = pressure_distance(present, player);
    int pending = pressure_pending(state, delayed, player, mask);
    if (pending >= 0) return pending;
    if (state->jump_at >= 0) {
        bool air = me->state == FICE_S_AIR;
        if (state->decisions > state->jump_at + 30) {
            state->jump_at = -1;
            state->jump_was_air = 0;
        } else if (state->jump_was_air && !air) {
            state->jump_at = -1;
            state->jump_was_air = 0;
            if (distance <= FICE_RANGE_CLOSE) {
                pressure_start_poke(state, FICE_A_CROUCH_A,
                                    FICE_A_STAND_F_D_DFB, state->decisions);
                return pressure_legal(pressure_index(FICE_A_CROUCH_A), mask);
            }
            return 0;
        } else if (air && !state->jump_air_done
                   && state->decisions >= state->jump_air_at) {
            int action = pressure_legal(pressure_index((FiceAction)p->c), mask);
            state->jump_air_done = 1;
            if (action != 0) return action;
        }
        state->jump_was_air = air;
        return 0;
    }
    int low = p->a < 50 ? 50 : p->a;
    /* Reviewer 10.7a: the tighter AIR_B take-off cap is forecast-only, so
     * ids 58-73 stay the v2 bots R6 measured. */
    int high = (p->a < 50 && p->b > 200)
        ? ((projected && (FiceAction)p->c == FICE_A_AIR_B) ? 120 : 200) : p->b;
    if (distance >= low && distance <= high) {
        int action = pressure_chance(rng, p->e)
            ? pressure_index(FICE_A_BACK_JUMP) : pressure_index(FICE_A_FOR_JUMP);
        action = pressure_legal(action, mask);
        if (action == 0) return 0;
        state->jump_at = state->decisions;
        /* AIR_B's fast startup clears a standing body only after the five
         * extra decisions recorded as effective_delay in calibration.json. */
        state->jump_air_at = state->decisions + p->d
            + ((FiceAction)p->c == FICE_A_AIR_B ? 5
               : ((FiceAction)p->c == FICE_A_AIR_DB && p->d == 1 ? 2 : 0));
        state->jump_air_done = 0;
        state->jump_was_air = me->state == FICE_S_AIR;
        return action;
    }
    return pressure_legal(distance > high ? pressure_index(FICE_A_FORWARD_WALK)
                                           : pressure_index(FICE_A_BACK_STEP), mask);
}

static int pressure_whiff(const FicePressureParams *p, FiceBotState *state,
                          const FiceFrame *view, int player,
                          const unsigned char *mask, unsigned int *rng)
{
    const FiceFighter *other = &view->f[1 - player];
    int distance = pressure_distance(view, player);
    (void)state; (void)rng;
    if (other->has_attack && !other->control
        && other->remaining_frame - FICE_DELAY
           >= p->b + ((FiceAction)p->c == FICE_A_STAND_FB ? 0
                       : FICE_DELAY + 4 + (p->b < 12 ? 4 : 0))) {
        int punish = pressure_index((FiceAction)p->c);
        if (distance <= p->d) return pressure_legal(punish, mask);
        return pressure_legal(pressure_index(FICE_A_FORWARD_WALK), mask);
    }
    if (distance > p->a) return pressure_legal(pressure_index(FICE_A_FORWARD_WALK), mask);
    if (distance < p->a - 60) return pressure_legal(pressure_index(FICE_A_BACK_STEP), mask);
    return 0;
}

static int pressure_throw(const FicePressureParams *p, FiceBotState *state,
                          const FiceFrame *view, int player,
                          const unsigned char *mask, unsigned int *rng)
{
    const FiceFighter *me = &view->f[player];
    int distance = pressure_distance(view, player);
    int pending = pressure_pending(state, view, player, mask);
    if (pending >= 0) return pending;
    if (distance > p->d)
        return pressure_legal(pressure_index(FICE_A_FORWARD_WALK), mask);
    if (pressure_attack_seen(view, player, distance)) {
        if (state->guard_streak < 8) {
            state->guard_streak++;
            state->guard_until = state->decisions + p->a;
            state->throw_until = state->decisions + (p->b + 3) / 4;
            state->follow_done = 0;
        }
        return pressure_guard(me, mask);
    }
    /* No attack to answer: still open one guard/throw window at close range,
     * otherwise the style is passive against an idle opponent and the R6
     * throw check is vacuous. */
    if (state->guard_streak == 0) {
        state->guard_streak = 1;
        state->guard_until = state->decisions + p->a;
        state->throw_until = state->decisions + (p->b + 3) / 4;
        state->follow_done = 0;
        return pressure_guard(me, mask);
    }
    if (state->guard_streak > 0) {
        if (state->guard_streak < 8 && state->decisions < state->guard_until)
            return pressure_guard(me, mask);
        if (!state->follow_done && state->decisions <= state->throw_until
            && distance <= p->d) {
            state->follow_done = 1;
            int action = pressure_chance(rng, p->c)
                ? pressure_index(FICE_A_THROW_A) : pressure_index(FICE_A_CROUCH_A);
            return pressure_legal(action, mask);
        }
        state->guard_streak = 0;
        state->throw_until = 0;
    }
    return 0;
}

static void pressure_note(FiceBotState *state, int action)
{
    if (state->n_recent == FICE_PRESS_RECENT) {
        memmove(&state->recent[0], &state->recent[1],
                (FICE_PRESS_RECENT - 1) * sizeof(state->recent[0]));
        state->n_recent--;
    }
    state->recent[state->n_recent++] = action;
}

void fice_bot_state_reset(FiceBotState *state)
{
    if (state == NULL) return;
    memset(state, 0, sizeof(*state));
    state->opener = -1;
    state->jump_at = -1;
}


/* Task 10.7a. Project the delayed view forward with this bot's own emitted
 * keys and a neutral opponent. No allocation: the scratch is thread-local
 * and fice_state_from_frame rebuilds it in place. */
static void pressure_forecast(FiceBotState *state, const FiceFrame *view,
                              int player, FiceFrame *out)
{
    int delay = FICE_DELAY;
    int n = state->n_own_keys;
    int start = n - delay;
    int n_hist;
    if (view == NULL) {
        memset(out, 0, sizeof(*out));
        out->empty = true;
        return;
    }
    *out = *view;
    if (view->empty || n < delay) return;
    /* Keep start as the actual catch-up offset; only the history length is
     * capped at 30. */
    n_hist = start > FICE_INPUT_LIMIT ? FICE_INPUT_LIMIT : start;
    if (!fice_forecast_ready
        || fice_forecast_scratch.s.f[0].data != view->f[0].data
        || fice_forecast_scratch.s.f[1].data != view->f[1].data
        || fice_forecast_scratch.cfg.round_frames != view->round_frames) {
        FiceConfig cfg;
        fice_config_default(&cfg);
        cfg.round_frames = view->round_frames;
        fice_init(&fice_forecast_scratch, &cfg, view->f[0].data, view->f[1].data);
        fice_forecast_ready = 1;
    }
    if (fice_project_present(&fice_forecast_scratch, view, player, delay,
                             n_hist > 0 ? &state->own_keys[start - n_hist] : NULL,
                             n_hist, &state->own_keys[start], out) != 0)
        *out = *view;
}

static void pressure_push_keys(FiceBotState *state, int action,
                               const FiceFrame *view, int player)
{
    FiceKey keys[3] = {0};
    bool front = view->empty ? fice_empty_front(player) : view->f[player].front;
    int cap = FICE_INPUT_LIMIT + FICE_DELAY_MAX;
    int i;
    (void)fice_action_keys(action, front, keys);
    for (i = 0; i < 4; ++i) {
        if (state->n_own_keys == cap) {
            memmove(&state->own_keys[0], &state->own_keys[1],
                    (size_t)(cap - 1) * sizeof(state->own_keys[0]));
            state->n_own_keys--;
        }
        state->own_keys[state->n_own_keys++] = i < 3 ? keys[i] : 0;
    }
}

/* Task 18.3a. Six tactical bots for the cc cadence (engine/BOTS.md, ids 154 to 159). They read the delayed view and
 * their own
 * FiceBotState and nothing else. Every timer is a frame number from the delayed view, never a decision count: a cc
 * seat decides
 * every 1 to 3 frames and a repeat seat every 4, and the same bot has to play the same at both. The mask is the
 * 42-wide issuable
 * mask; an action the mask refuses is replaced by NEUTRAL (cc_legal), so a bot cannot name an illegal index. */
/* Distances are |dx| of the delayed view's x, the unit every bot here uses. Motion.csv's ZEN rows: STAND_B and
 * CROUCH_A reach about
 * 245 to 265, THROW_A 210, STAND_F_D_DFB 260, STAND_D_DB_BB and CROUCH_FB 320, STAND_FB 350, the fireball is a
 * projectile. CC_POKE
 * is inside the normals' reach, CC_NEAR is where a bot starts closing in, CC_MID the far edge of the sweeps and the
 * specials. */
enum { CC_THROW = 195, CC_POKE = 230, CC_NEAR = 270, CC_SWEEP = 300, CC_MID = 380, CC_FAR = 520 };

static int cc_idx(FiceAction action, const unsigned char *mask)
{
    return pick_or_zero(fice_action_index(action), mask);
}

static int cc_dist(const FiceFrame *view, int player)
{
    int dx = view->f[1 - player].x - view->f[player].x;
    return dx < 0 ? -dx : dx;
}

static bool cc_airborne(const FiceFighter *f)
{
    return f->state == FICE_S_AIR;
}

/* The opponent is on the ground after a knockdown or getting up: the wake-up window. */
static bool cc_wakeup(const FiceFighter *f)
{
    return f->state == FICE_S_DOWN || f->action == FICE_A_RISE || f->action == FICE_A_CHANGE_DOWN
        || f->action == FICE_A_DOWN;
}

/* A timed follow-up: after an opener at frame F, the cancel is taken from F + delay to F + delay + 8 if the opener
 * connected
 * (hit_confirm). STAND_B cancels from 16 frames (the 4-decision measurement of reviewer 10.6); CROUCH_A's window is
 * inside the
 * 14-frame view delay, so it has no timed follow-up. */
static int cc_cancel_delay(FiceAction opener)
{
    return opener == FICE_A_STAND_B ? 16 : 0;
}

static void cc_note_opener(FiceBotState *state, const FiceFrame *view, FiceAction action)
{
    int delay = cc_cancel_delay(action);
    if (delay > 0) {
        state->opener = fice_action_index(action);
        state->opener_at = view->frame;
        state->follow = delay;
    } else {
        state->opener = -1;
    }
}

/* 1 when a cancel into follow_action is due and the opener hit: the caller then returns it. */
static bool cc_cancel_due(FiceBotState *state, const FiceFrame *view, int player)
{
    int age;
    if (state->opener < 0) return false;
    age = view->frame - state->opener_at;
    if (age > state->follow + 8) { state->opener = -1; return false; }
    return age >= state->follow && view->f[player].hit_confirm;
}

/* The highest-damage legal attack from the ground (or from the air, if air is set), lowest index on a tie: rung 8's
 * best_legal_strike
 * for the cc bots, which call it only inside the distances they chose. A reach filter on the motion's hit area was
 * tried and cost
 * 150 to 250 hp a game against random: the hit areas are offsets from the sprite, not gaps between x values, and the
 * strongest
 * moves (the dash-back special, the sweep, the projectiles) hit from further than their areas say. dist is kept in
 * the signature
 * so a later range rule has somewhere to go. */
static int cc_strike(const FiceFrame *view, int player, const unsigned char *mask, int dist, bool air)
{
    (void)dist;
    const FiceCharData *data = view->f[player].data;
    int best = 0, best_damage = 0;
    for (int index = 0; index < FICE_NUM_ISSUABLE; ++index) {
        const FiceMotion *m;
        FiceAction action = fice_issuable[index];
        if (!mask[index]) continue;
        m = &data->motions[action];
        if (m->attack_hit_damage <= 0) continue;
        if ((m->state == FICE_S_AIR) != air) continue;
        if (m->attack_hit_damage > best_damage) { best_damage = m->attack_hit_damage; best = index; }
    }
    return best;
}

/* An attack on its way: the opponent's current motion is an attack that has not finished its active frames (as of
 * our delayed view),
 * or it has a live attack object now. The answer is the guard. */
static bool cc_threat(const FiceFighter *other)
{
    const FiceMotion *m = &other->data->motions[other->action];
    if (other->has_attack) return true;
    if (m->attack_hit_damage > 0) {
        int elapsed = m->frame_number - other->remaining_frame;
        return elapsed < m->attack_start_up + m->attack_active;
    }
    return false;
}

/* An opening: the opponent has no control (hit-stun, knockdown, guard recovery, the tail of a whiffed move, the
 * start of its own
 * attack). Rung 8's trigger. cc_threat is checked before it, so an attack on its way is answered with the guard
 * first. */
static bool cc_opening(const FiceFighter *other)
{
    return !other->control;
}

static int cc_mix(unsigned int *rng, int n)
{
    return (int)(advance_rng(rng) % (uint32_t)n);
}

/* A fireball when the gap is long, none of ours is in flight and the cooldown (a frame number kept in
 * state->busy_until) has run out. */
static int cc_fireball(FiceBotState *state, const FiceFrame *view, int player, const unsigned char *mask, int dist)
{
    bool projectile = view->observer_proj_live[player][0] || view->observer_proj_live[player][1]
        || view->observer_proj_live[player][2];
    int fireball;
    if (projectile || view->frame < state->busy_until || dist <= CC_NEAR || dist > CC_FAR) return 0;
    fireball = cc_idx(FICE_A_STAND_D_DF_FB, mask);
    if (fireball == 0) fireball = cc_idx(FICE_A_STAND_D_DF_FA, mask);
    if (fireball != 0) state->busy_until = view->frame + 40;
    return fireball;
}

/* What every cc bot does first, before its own neutral game: guard an attack on its way, strike an opening (the
 * super included, when
 * the bar has it), answer a long gap with the fireball. 1 when it decided. */
static int cc_reactive(FiceBotState *state, const FiceFrame *view, int player, const unsigned char *mask, int dist,
                       int *out)
{
    const FiceFighter *other = &view->f[1 - player];
    if (dist <= CC_NEAR && cc_threat(other)) {
        *out = cc_idx(FICE_A_CROUCH_GUARD, mask);
        return 1;
    }
    if (dist <= CC_SWEEP && (cc_opening(other) || view->f[player].hit_confirm)) {
        int strike = cc_strike(view, player, mask, dist, false);
        if (strike != 0) { *out = strike; return 1; }
    }
    *out = cc_fireball(state, view, player, mask, dist);
    return *out != 0;
}

/* 154 FICE_BOT_CC_GUARD_PUNISH: a guard that punishes. */
static int cc_guard_punish(FiceBotState *state, const FiceFrame *view, int player, const unsigned char *mask,
                   unsigned int *rng)
{
    const FiceFighter *me = &view->f[player], *other = &view->f[1 - player];
    int dist = cc_dist(view, player);
    if (cc_airborne(me)) return cc_idx(FICE_A_AIR_GUARD, mask);
    if (cc_cancel_due(state, view, player)) {
        state->opener = -1;
        return cc_idx(FICE_A_STAND_F_D_DFB, mask);
    }
    if (dist > CC_FAR + 100) return cc_idx(FICE_A_FORWARD_WALK, mask);
    if (cc_airborne(other) && dist <= CC_MID) return cc_idx(FICE_A_STAND_GUARD, mask);
    /* Their attack on its way: the guard. Their recovery, or our own hit confirmed: the best strike that reaches. */
    if (dist <= CC_NEAR && cc_threat(other)) return cc_idx(FICE_A_CROUCH_GUARD, mask);
    if (dist <= CC_SWEEP && (cc_opening(other) || me->hit_confirm)) {
        int strike = cc_strike(view, player, mask, dist, false);
        if (strike != 0) return strike;
        (void)rng;
    }
    { int fireball = cc_fireball(state, view, player, mask, dist); if (fireball != 0) return fireball; }
    /* The probe: now and then the best strike into a neutral opponent, so a passive one does not just wait out the
     * clock. */
    if (dist <= CC_SWEEP && cc_mix(rng, 8) == 0) {
        int probe = cc_strike(view, player, mask, dist, false);
        if (probe != 0) return probe;
    }
    return cc_idx(dist <= CC_NEAR ? FICE_A_CROUCH_GUARD : FICE_A_STAND_GUARD, mask);
}

/* 155 FICE_BOT_CC_POKE_CONFIRM: close in, poke, cancel into the special when the poke connected. */
static int cc_poke_confirm(FiceBotState *state, const FiceFrame *view, int player, const unsigned char *mask,
                   unsigned int *rng)
{
    const FiceFighter *me = &view->f[player];
    int dist = cc_dist(view, player);
    if (cc_airborne(me)) return cc_idx(FICE_A_AIR_GUARD, mask);
    if (cc_cancel_due(state, view, player)) {
        state->opener = -1;
        return cc_idx(FICE_A_STAND_F_D_DFB, mask);
    }
    /* the opener is still running */
    if (state->opener >= 0 && view->frame - state->opener_at <= state->follow + 8) return 0;
    { int reaction; if (cc_reactive(state, view, player, mask, dist, &reaction)) return reaction; }
    if (dist > CC_FAR) {
        int dash = cc_idx(FICE_A_DASH, mask);
        return dash != 0 ? dash : cc_idx(FICE_A_FORWARD_WALK, mask);
    }
    if (dist > CC_POKE) return cc_idx(FICE_A_STAND_GUARD, mask);   /* wait: the opponent walks into the pokes' reach */
    if (cc_mix(rng, 6) != 0) return cc_idx(FICE_A_STAND_GUARD, mask);
    switch (cc_mix(rng, 4)) {
    case 0: return cc_idx(FICE_A_CROUCH_A, mask);
    case 1: cc_note_opener(state, view, FICE_A_STAND_B); return cc_idx(FICE_A_STAND_B, mask);
    case 2: return cc_idx(FICE_A_CROUCH_B, mask);
    default: return cc_idx(dist <= CC_THROW ? FICE_A_THROW_A : FICE_A_CROUCH_A, mask);
    }
}

/* 156 FICE_BOT_CC_JUMPER: jump in, air attack, special on landing if it connected; ground pokes when close. */
static int cc_jumper(FiceBotState *state, const FiceFrame *view, int player, const unsigned char *mask,
                   unsigned int *rng)
{
    const FiceFighter *me = &view->f[player];
    int dist = cc_dist(view, player);
    if (cc_airborne(me)) {
        state->jump_was_air = 1;
        if (!state->jump_air_done && dist <= CC_SWEEP) {
            state->jump_air_done = 1;
            return cc_idx(cc_mix(rng, 2) ? FICE_A_AIR_DB : FICE_A_AIR_B, mask);
        }
        return 0;
    }
    if (state->jump_was_air) {   /* just landed */
        state->jump_was_air = 0;
        state->jump_air_done = 0;
        if (me->hit_confirm) return cc_idx(FICE_A_STAND_F_D_DFB, mask);
    }
    { int reaction; if (cc_reactive(state, view, player, mask, dist, &reaction)) return reaction; }
    if (dist > CC_FAR) return cc_idx(FICE_A_FOR_JUMP, mask);
    if (dist > CC_POKE) return cc_idx(FICE_A_CROUCH_GUARD, mask);
    if (cc_mix(rng, 6) != 0) return cc_idx(FICE_A_CROUCH_GUARD, mask);
    return cc_idx(cc_mix(rng, 2) ? FICE_A_CROUCH_A : FICE_A_STAND_B, mask);
}

/* 157 FICE_BOT_CC_ZONER: fireballs from mid range, back off when pressed, anti-air the jump-in. */
static int cc_zoner(FiceBotState *state, const FiceFrame *view, int player, const unsigned char *mask,
                   unsigned int *rng)
{
    const FiceFighter *me = &view->f[player], *other = &view->f[1 - player];
    int dist = cc_dist(view, player);
    bool projectile = view->observer_proj_live[player][0] || view->observer_proj_live[player][1]
        || view->observer_proj_live[player][2];
    (void)rng;
    if (cc_airborne(me)) return cc_idx(FICE_A_AIR_GUARD, mask);
    if (cc_airborne(other) && dist <= CC_MID) return cc_idx(FICE_A_STAND_F_D_DFB, mask);
    { int reaction; if (cc_reactive(state, view, player, mask, dist, &reaction)) return reaction; }
    if (dist < 200) return cc_idx(FICE_A_BACK_STEP, mask);
    if (dist > CC_FAR) return cc_idx(FICE_A_FORWARD_WALK, mask);
    if (!projectile && view->frame >= state->busy_until) {
        int fireball = cc_idx(FICE_A_STAND_D_DF_FB, mask);
        if (fireball == 0) fireball = cc_idx(FICE_A_STAND_D_DF_FA, mask);
        if (fireball != 0) {
            state->busy_until = view->frame + 40;
            return fireball;
        }
    }
    if (dist < 260) return cc_idx(FICE_A_BACK_STEP, mask);
    return 0;
}

/* 158 FICE_BOT_CC_RUSHDOWN: the pressure style. Dash in, mix the fast normals and the dash-back special, throw, and
 * press the wake-up. */
static int cc_rushdown(FiceBotState *state, const FiceFrame *view, int player, const unsigned char *mask,
                   unsigned int *rng)
{
    const FiceFighter *me = &view->f[player], *other = &view->f[1 - player];
    int dist = cc_dist(view, player);
    int roll;
    (void)state;
    if (cc_airborne(me)) return cc_idx(FICE_A_AIR_GUARD, mask);
    { int reaction; if (!cc_wakeup(other) && cc_reactive(state, view, player, mask, dist, &reaction)) return reaction; }
    if (dist > CC_MID - 60) {
        int dash = cc_idx(FICE_A_DASH, mask);
        return dash != 0 ? dash : cc_idx(FICE_A_FORWARD_WALK, mask);
    }
    if (dist > CC_POKE) return cc_idx(FICE_A_CROUCH_GUARD, mask);
    if (cc_wakeup(other)) {
        /* Wake-up pressure: the strongest move there is (the super, once the bar has it), else the dash-back special
         * or a throw. */
        int strike = cc_strike(view, player, mask, dist, false);
        if (strike != 0 && cc_mix(rng, 3) != 0) return strike;
        return cc_idx(cc_mix(rng, 2) || dist > CC_THROW ? FICE_A_STAND_D_DB_BB : FICE_A_THROW_A, mask);
    }
    if (cc_mix(rng, 2) != 0) return cc_idx(FICE_A_CROUCH_GUARD, mask);
    roll = cc_mix(rng, 100);
    if (roll < 30) return cc_idx(FICE_A_STAND_D_DB_BB, mask);
    if (roll < 55) return cc_idx(FICE_A_CROUCH_A, mask);
    if (roll < 75) return cc_idx(dist <= CC_THROW ? FICE_A_THROW_A : FICE_A_CROUCH_A, mask);
    if (roll < 90) return cc_idx(FICE_A_STAND_B, mask);
    return cc_idx(FICE_A_CROUCH_B, mask);
}

/* 159 FICE_BOT_CC_SUPER_TRAP: sweeps and pokes, and the super on a wake-up or a recovery once the bar has 150. */
static int cc_super_trap(FiceBotState *state, const FiceFrame *view, int player, const unsigned char *mask,
                   unsigned int *rng)
{
    const FiceFighter *me = &view->f[player], *other = &view->f[1 - player];
    int dist = cc_dist(view, player);
    (void)state;
    if (cc_airborne(me)) return cc_idx(FICE_A_AIR_GUARD, mask);
    if (me->energy >= 150 && dist <= CC_MID && (cc_wakeup(other) || !other->control)) {
        int super = cc_idx(FICE_A_STAND_D_DF_FC, mask);
        if (super != 0) return super;
    }
    { int reaction; if (cc_reactive(state, view, player, mask, dist, &reaction)) return reaction; }
    if (dist > CC_NEAR) return cc_idx(FICE_A_FORWARD_WALK, mask);
    if (dist > CC_POKE) return cc_idx(FICE_A_CROUCH_FB, mask);   /* the sweep reaches past the pokes */
    switch (cc_mix(rng, 4)) {
    case 0: return cc_idx(FICE_A_CROUCH_FB, mask);
    case 1: return cc_idx(FICE_A_CROUCH_A, mask);
    case 2: return cc_idx(FICE_A_STAND_B, mask);
    default: return cc_idx(FICE_A_CROUCH_GUARD, mask);
    }
}

static int cc_bot_act(int bot_id, FiceBotState *state, const FiceFrame *view, int player, const unsigned char *mask,
                      unsigned int *rng)
{
    switch (bot_id) {
    case FICE_BOT_CC_GUARD_PUNISH: return cc_guard_punish(state, view, player, mask, rng);
    case FICE_BOT_CC_POKE_CONFIRM: return cc_poke_confirm(state, view, player, mask, rng);
    case FICE_BOT_CC_JUMPER: return cc_jumper(state, view, player, mask, rng);
    case FICE_BOT_CC_ZONER: return cc_zoner(state, view, player, mask, rng);
    case FICE_BOT_CC_RUSHDOWN: return cc_rushdown(state, view, player, mask, rng);
    default: return cc_super_trap(state, view, player, mask, rng);
    }
}

int fice_bot_act_state(int bot_id, const FiceFrame *view, int player,
                       const unsigned char *mask, unsigned int *rng,
                       FiceBotState *state)
{
    const FicePressureParams *p;
    int action;
    if (bot_id < 0 || bot_id >= FICE_NUM_BOTS) return -1;
    if (bot_id < FICE_BOT_PRESS_POKE_00) return fice_bot_act(bot_id, view, player, mask, rng);
    if (state == NULL) return 0;
    state->decisions++;
    if (bot_id >= FICE_BOT_CC_GUARD_PUNISH) {
        /* Task 18.3a. cc-native: frame timers, the delayed view and the bot's own state only. */
        action = view->empty ? 0 : cc_bot_act(bot_id, state, view, player, mask, rng);
        action = pressure_legal(action, mask);
        pressure_note(state, action);
        return action;
    }
    if (bot_id <= FICE_BOT_PRESS_THROW_LAST) {
        p = &fice_pressure_params[bot_id - FICE_BOT_PRESS_POKE_00];
        if (view->empty) action = 0;
        else if (p->style == PRESSURE_POKE)
            action = pressure_poke(p, state, view, view, player, mask, rng, false);
        else if (p->style == PRESSURE_JUMP)
            action = pressure_jump(p, state, view, view, player, mask, rng, false);
        else if (p->style == PRESSURE_WHIFF)
            action = pressure_whiff(p, state, view, player, mask, rng);
        else
            action = pressure_throw(p, state, view, player, mask, rng);
        action = pressure_legal(action, mask);
        if (!view->empty) pressure_commit(state, &view->f[player], action);
    } else {
        FiceFrame present;
        unsigned char projected_mask[FICE_NUM_ISSUABLE];
        const unsigned char *read_mask = mask;
        p = &fice_forecast_params[bot_id - FICE_BOT_PRESS_FPOKE_00];
        pressure_forecast(state, view, player, &present);
        if (!present.empty) {
            fice_action_mask(&present.f[player], projected_mask);
            read_mask = projected_mask;
        }
        if (present.empty) action = 0;
        else if (p->style == PRESSURE_POKE)
            action = pressure_poke(p, state, &present, view, player, mask, rng, true);
        else
            action = pressure_jump(p, state, &present, view, player, read_mask, rng, true);
        action = pressure_legal(action, mask);
        if (!present.empty) pressure_commit(state, &view->f[player], action);
    }
    pressure_note(state, action);
    pressure_push_keys(state, action, view, player);
    return action;
}

int fice_bot_act(int bot_id, const FiceFrame *view, int player, const unsigned char *mask, unsigned int *rng)
{
    switch (bot_id) {
    case FICE_BOT_IDLE: return fice_bot_idle(view, player, mask, rng);
    case FICE_BOT_RANDOM: return fice_bot_random(view, player, mask, rng);
    case FICE_BOT_ATTACK: return fice_bot_attack(view, player, mask, rng);
    case FICE_BOT_BLOCK: return fice_bot_block(view, player, mask, rng);
    case FICE_BOT_SPACING: return fice_bot_spacing(view, player, mask, rng);
    case FICE_BOT_FIREBALL: return fice_bot_fireball(view, player, mask, rng);
    case FICE_BOT_PUNISH: return fice_bot_punish(view, player, mask, rng);
    case FICE_BOT_ZONE: return fice_bot_zone(view, player, mask, rng);
    case FICE_BOT_STRIKE: return fice_bot_strike(view, player, mask, rng);
    case FICE_BOT_ZONE_HARD: return fice_bot_zone_hard(view, player, mask, rng);
    default:
        /* Pressure ids need their per-instance state; callers must use
         * fice_bot_act_state. A stateless request is neutral, never a
         * blind pressure action. */
        return (bot_id >= FICE_BOT_PRESS_POKE_00 && bot_id < FICE_NUM_BOTS) ? 0 : -1;
    }
}
