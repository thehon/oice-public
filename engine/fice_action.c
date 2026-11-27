#include "fice.h"

/* OBS_SPEC.md v1 freezes this CommandCenter-compatible index order. */
const FiceAction fice_issuable[FICE_NUM_ISSUABLE] = {
    FICE_A_NEUTRAL,
    FICE_A_FORWARD_WALK, FICE_A_DASH, FICE_A_BACK_STEP, FICE_A_CROUCH,
    FICE_A_JUMP, FICE_A_FOR_JUMP, FICE_A_BACK_JUMP,
    FICE_A_STAND_GUARD, FICE_A_CROUCH_GUARD, FICE_A_AIR_GUARD,
    FICE_A_THROW_A, FICE_A_THROW_B,
    FICE_A_STAND_A, FICE_A_STAND_B, FICE_A_CROUCH_A, FICE_A_CROUCH_B,
    FICE_A_AIR_A, FICE_A_AIR_B, FICE_A_AIR_DA, FICE_A_AIR_DB,
    FICE_A_STAND_FA, FICE_A_STAND_FB, FICE_A_CROUCH_FA, FICE_A_CROUCH_FB,
    FICE_A_AIR_FA, FICE_A_AIR_FB, FICE_A_AIR_UA, FICE_A_AIR_UB,
    FICE_A_STAND_D_DF_FA, FICE_A_STAND_D_DF_FB,
    FICE_A_STAND_F_D_DFA, FICE_A_STAND_F_D_DFB,
    FICE_A_STAND_D_DB_BA, FICE_A_STAND_D_DB_BB,
    FICE_A_AIR_D_DF_FA, FICE_A_AIR_D_DF_FB,
    FICE_A_AIR_F_D_DFA, FICE_A_AIR_F_D_DFB,
    FICE_A_AIR_D_DB_BA, FICE_A_AIR_D_DB_BB, FICE_A_STAND_D_DF_FC,
};

/* PHASE8.md Task B1. Beside fice_issuable, and the decision: a different
 * table is a different arm. Level 2 is NEUTRAL, FORWARD_WALK, BACK_STEP,
 * FOR_JUMP, STAND_GUARD, AIR_GUARD, STAND_B, AIR_B. Level 1 adds DASH,
 * CROUCH, JUMP, BACK_JUMP, CROUCH_GUARD, THROW_A, STAND_A, CROUCH_B,
 * AIR_DB, STAND_FB, CROUCH_FB, AIR_FB, STAND_D_DF_FB, STAND_F_D_DFB,
 * STAND_D_DB_BB, AIR_D_DF_FB and the super. Level 0 is every index. */
const unsigned char fice_gas_level[3][FICE_NUM_ISSUABLE] = {
    {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1},
    {1,1,1,1,1,1,1,1,1,1,1,1,0,1,1,0,1,0,1,0,1,0,1,0,1,0,1,0,0,0,1,0,1,0,1,0,1,0,0,0,0,1},
    {1,1,0,1,0,0,1,0,1,0,1,0,0,0,1,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
};

int fice_gas_level_at(long frames, long gas_frames)
{
    if (gas_frames <= 0) return 0;
    if (frames < gas_frames / 2) return 2;
    if (frames < gas_frames) return 1;
    return 0;
}

int fice_gas_check_table(const unsigned char table[3][FICE_NUM_ISSUABLE], char *err, int errlen)
{
    int level, index;
    if (err == NULL || errlen <= 0) return -1;
    err[0] = '\0';
    for (level = 0; level < 3; level++) {
        if (table[level][0] == 0) {
            snprintf(err, (size_t)errlen, "gas level %d lacks index 0", level);
            return -1;
        }
    }
    for (index = 0; index < FICE_NUM_ISSUABLE; index++) {
        if (table[2][index] != 0 && table[1][index] == 0) {
            snprintf(err, (size_t)errlen, "gas level 1 is not a superset of level 2");
            return -1;
        }
        if (table[1][index] != 0 && table[0][index] == 0) {
            snprintf(err, (size_t)errlen, "gas level 0 is not a superset of level 1");
            return -1;
        }
    }
    return 0;
}

static bool is_air_action(FiceAction action)
{
    switch (action) {
    case FICE_A_AIR_GUARD:
    case FICE_A_AIR_A: case FICE_A_AIR_B: case FICE_A_AIR_DA: case FICE_A_AIR_DB:
    case FICE_A_AIR_FA: case FICE_A_AIR_FB: case FICE_A_AIR_UA: case FICE_A_AIR_UB:
    case FICE_A_AIR_D_DF_FA: case FICE_A_AIR_D_DF_FB:
    case FICE_A_AIR_F_D_DFA: case FICE_A_AIR_F_D_DFB:
    case FICE_A_AIR_D_DB_BA: case FICE_A_AIR_D_DB_BB:
        return true;
    default:
        return false;
    }
}

int fice_action_index(FiceAction action)
{
    for (int index = 0; index < FICE_NUM_ISSUABLE; index++) {
        if (fice_issuable[index] == action) return index;
    }
    return -1;
}

void fice_action_mask_state(FiceState state, int energy, int super_cost, unsigned char *mask)
{
    bool air = state == FICE_S_AIR;
    for (int index = 0; index < FICE_NUM_ISSUABLE; index++) {
        FiceAction action = fice_issuable[index];
        bool legal = index == 0 || is_air_action(action) == air;
        if (action == FICE_A_STAND_D_DF_FC) {
            legal = legal && energy >= super_cost;
        }
        mask[index] = legal ? 1U : 0U;
    }
}

void fice_action_mask(const FiceFighter *fighter, unsigned char *mask)
{
    int cost = -fighter->data->motions[FICE_A_STAND_D_DF_FC].attack_start_add_energy;
    fice_action_mask_state(fighter->state, fighter->energy, cost, mask);
}

void fice_action_mask_empty(unsigned char *mask)
{
    int index;
    for (index = 0; index < FICE_NUM_ISSUABLE; ++index) {
        FiceAction action = fice_issuable[index];
        mask[index] = (unsigned char)(index == 0 ||
            (!is_air_action(action) && action != FICE_A_STAND_D_DF_FC));
    }
}

bool fice_empty_front(int player)
{
    return player == 0;
}

bool fice_is_guard_recov(FiceAction action)
{
    return action == FICE_A_STAND_GUARD_RECOV || action == FICE_A_CROUCH_GUARD_RECOV ||
        action == FICE_A_AIR_GUARD_RECOV;
}

FiceKey fice_hold_key(int index, bool front)
{
    FiceKey back = front ? FICE_KEY_L : FICE_KEY_R;
    FiceKey forward = front ? FICE_KEY_R : FICE_KEY_L;
    switch (index) {
    case FICE_HOLD_BACK: return back;
    case FICE_HOLD_DOWN_BACK: return (FiceKey)(back | FICE_KEY_D);
    case FICE_HOLD_FORWARD: return forward;
    case FICE_HOLD_DOWN: return FICE_KEY_D;
    default: return 0;
    }
}

int fice_action_keys4(int index, bool front, FiceKey out[4])
{
    if (index >= FICE_NUM_ISSUABLE && index < FICE_NUM_MACROS) {
        FiceKey k = fice_hold_key(index, front);
        out[0] = out[1] = out[2] = out[3] = k;
        return 4;
    }
    out[3] = 0;
    return fice_action_keys(index, front, out);
}

void fice_hold_mask(FiceState state, int enabled, unsigned char *mask4)
{
    bool air = state == FICE_S_AIR;
    mask4[0] = enabled ? 1U : 0U;                               /* hold back: ground and air */
    for (int i = 1; i < FICE_NUM_HOLDS; i++) mask4[i] = (enabled && !air) ? 1U : 0U;
}

void fice_action_mask_macros(FiceState state, int energy, int super_cost, int hold_enabled,
                             unsigned char *mask)
{
    fice_action_mask_state(state, energy, super_cost, mask);
    fice_hold_mask(state, hold_enabled, mask + FICE_NUM_ISSUABLE);
}

const char *fice_macro_name(int index)
{
    if (index >= 0 && index < FICE_NUM_ISSUABLE) return fice_action_names[fice_issuable[index]];
    switch (index) {
    case FICE_HOLD_BACK: return "HOLD_BACK";
    case FICE_HOLD_DOWN_BACK: return "HOLD_DOWN_BACK";
    case FICE_HOLD_FORWARD: return "HOLD_FORWARD";
    case FICE_HOLD_DOWN: return "HOLD_DOWN";
    default: return "";
    }
}

int fice_action_keys(int index, bool front, FiceKey out[3])
{
    int slot;
    if (index < 0 || index >= FICE_NUM_ISSUABLE) return -1;
    for (slot = 0; slot < 3; slot++) out[slot] = 0;
    if (index == 0) return 0;
    return fice_macro(fice_issuable[index], front, out);
}

int fice_cc_keys(int index, bool front, FiceKey out[3])
{
    int slot;
    if (index < 0 || index >= FICE_NUM_ISSUABLE) return -1;
    for (slot = 0; slot < 3; slot++) out[slot] = 0;
    if (index == 0) return 1;
    if (fice_issuable[index] == FICE_A_AIR_GUARD) {
        out[0] = front ? FICE_KEY_L : FICE_KEY_R;
        return 1;
    }
    if (fice_issuable[index] == FICE_A_AIR_FA || fice_issuable[index] == FICE_A_AIR_FB) {
        /* fice_macro presses lever 9 here, which air_action reads as AIR_A / AIR_B. One frame of the
         * forward key (lever 6) plus the button is what the air table calls AIR_FA / AIR_FB. */
        out[0] = (FiceKey)((front ? FICE_KEY_R : FICE_KEY_L) |
                           (fice_issuable[index] == FICE_A_AIR_FA ? FICE_KEY_A : FICE_KEY_B));
        return 1;
    }
    return fice_macro(fice_issuable[index], front, out);
}
