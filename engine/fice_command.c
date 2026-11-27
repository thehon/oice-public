#include "fice.h"

int fice_lever(FiceKey key, bool front) {
    int lever = 5;
    if ((key & FICE_KEY_U) != 0) lever += 3;
    if ((key & FICE_KEY_D) != 0) lever -= 3;
    if ((key & FICE_KEY_L) != 0) lever += front ? -1 : 1;
    if ((key & FICE_KEY_R) != 0) lever += front ? 1 : -1;
    return lever;
}

static FiceAction ground_action(bool pa, bool pb, bool pc, FiceKey now, const int c[4], bool front) {
    int lever = fice_lever(now, front);
    if (pc && c[0] == 6 && c[1] == 3 && c[2] == 2) return FICE_A_STAND_D_DF_FC;
    /* Java's pushC branch does not fall through to the A/B branches. */
    if (pc) return FICE_A_STAND;
    if (pb) {
        if (c[0] == 6 && c[1] == 3 && c[2] == 2) return FICE_A_STAND_D_DF_FB;
        if ((c[0] == 3 && c[1] == 2 && c[2] == 6) ||
            (c[0] == 3 && c[1] == 2 && c[2] == 3 && c[3] == 6)) {
            return FICE_A_STAND_F_D_DFB;
        }
        if (c[0] == 4 && c[1] == 1 && c[2] == 2) return FICE_A_STAND_D_DB_BB;
        if (lever == 3) return FICE_A_CROUCH_FB;
        if (lever == 2) return FICE_A_CROUCH_B;
        if (lever == 4) return FICE_A_THROW_B;
        if (lever == 6) return FICE_A_STAND_FB;
        return FICE_A_STAND_B;
    }
    if (pa) {
        if (c[0] == 6 && c[1] == 3 && c[2] == 2) return FICE_A_STAND_D_DF_FA;
        if ((c[0] == 3 && c[1] == 2 && c[2] == 6) ||
            (c[0] == 3 && c[1] == 2 && c[2] == 3 && c[3] == 6)) {
            return FICE_A_STAND_F_D_DFA;
        }
        if (c[0] == 4 && c[1] == 1 && c[2] == 2) return FICE_A_STAND_D_DB_BA;
        if (lever == 3) return FICE_A_CROUCH_FA;
        if (lever == 2) return FICE_A_CROUCH_A;
        if (lever == 4) return FICE_A_THROW_A;
        if (lever == 6) return FICE_A_STAND_FA;
        return FICE_A_STAND_A;
    }
    if (lever == 6) return c[1] == 6 ? FICE_A_DASH : FICE_A_FORWARD_WALK;
    if (lever == 4) return c[1] == 4 ? FICE_A_BACK_STEP : FICE_A_STAND_GUARD;
    if (lever == 1) return FICE_A_CROUCH_GUARD;
    if (lever == 2) return FICE_A_CROUCH;
    if (lever == 7) return FICE_A_BACK_JUMP;
    if (lever == 9) return FICE_A_FOR_JUMP;
    if (lever == 8) return FICE_A_JUMP;
    return FICE_A_STAND;
}

static FiceAction air_action(bool pa, bool pb, FiceKey now, const int c[4], bool front) {
    int lever = fice_lever(now, front);
    if (pb) {
        if (c[0] == 6 && c[1] == 3 && c[2] == 2) return FICE_A_AIR_D_DF_FB;
        if ((c[0] == 3 && c[1] == 2 && c[2] == 6) ||
            (c[0] == 3 && c[1] == 2 && c[2] == 3 && c[3] == 6)) {
            return FICE_A_AIR_F_D_DFB;
        }
        if (c[0] == 4 && c[1] == 1 && c[2] == 2) return FICE_A_AIR_D_DB_BB;
        if (lever == 2) return FICE_A_AIR_DB;
        if (lever == 8) return FICE_A_AIR_UB;
        if (lever == 6) return FICE_A_AIR_FB;
        return FICE_A_AIR_B;
    }
    if (pa) {
        if (c[0] == 6 && c[1] == 3 && c[2] == 2) return FICE_A_AIR_D_DF_FA;
        if ((c[0] == 3 && c[1] == 2 && c[2] == 6) ||
            (c[0] == 3 && c[1] == 2 && c[2] == 3 && c[3] == 6)) {
            return FICE_A_AIR_F_D_DFA;
        }
        if (c[0] == 4 && c[1] == 1 && c[2] == 2) return FICE_A_AIR_D_DB_BA;
        if (lever == 2) return FICE_A_AIR_DA;
        if (lever == 8) return FICE_A_AIR_UA;
        if (lever == 6) return FICE_A_AIR_FA;
        return FICE_A_AIR_A;
    }
    return lever == 4 ? FICE_A_AIR_GUARD : FICE_A_AIR;
}

FiceAction fice_command_table(const FiceGame *g, int player) {
    const FiceFighter *fighter = &g->s.f[player];
    int c[4] = {5, 5, 5, 5}, length = 0;
    FiceKey now = g->n_hist > 0 ? g->hist[g->n_hist - 1][player] : 0;
    FiceKey previous = g->n_hist > 1 ? g->hist[g->n_hist - 2][player] : 0;
    bool pa = (now & FICE_KEY_A) != 0 && (g->n_hist <= 1 || (previous & FICE_KEY_A) == 0);
    bool pb = (now & FICE_KEY_B) != 0 && (g->n_hist <= 1 || (previous & FICE_KEY_B) == 0);
    bool pc = (now & FICE_KEY_C) != 0 && (g->n_hist <= 1 || (previous & FICE_KEY_C) == 0);
    for (int i = g->n_hist - 1; i >= 0 && length < 3; i--) {
        int lever = fice_lever(g->hist[i][player], fighter->front);
        if (lever != c[length]) { if (c[length] != 5) length++; c[length] = lever; }
    }
    if (fighter->state == FICE_S_AIR) return air_action(pa, pb, now, c, fighter->front);
    return ground_action(pa, pb, pc, now, c, fighter->front);
}

static FiceKey num_key(int n, bool front) {
    if (!front) {
        if (n == 1) n = 3;
        else if (n == 3) n = 1;
        else if (n == 4) n = 6;
        else if (n == 6) n = 4;
        else if (n == 7) n = 9;
        else if (n == 9) n = 7;
    }
    switch (n) {
    case 1: return FICE_KEY_D | FICE_KEY_L;
    case 2: return FICE_KEY_D;
    case 3: return FICE_KEY_D | FICE_KEY_R;
    case 4: return FICE_KEY_L;
    case 6: return FICE_KEY_R;
    case 7: return FICE_KEY_U | FICE_KEY_L;
    case 8: return FICE_KEY_U;
    case 9: return FICE_KEY_U | FICE_KEY_R;
    default: return 0;
    }
}
static int macro_dir_button(int dirs[3], int *n_dirs, FiceKey button, bool front, FiceKey out[3]) {
    for (int i = 0; i < *n_dirs; i++) out[i] = num_key(dirs[i], front);
    if (*n_dirs > 0) out[*n_dirs - 1] = (FiceKey)(out[*n_dirs - 1] | button);
    return *n_dirs;
}

int fice_macro(FiceAction a, bool front, FiceKey out[3]) {
    int d[3], n = 0; FiceKey b = 0;
    for (int i = 0; i < 3; i++) out[i] = 0;
    switch (a) {
    case FICE_A_FORWARD_WALK: d[0]=6; n=1; break; case FICE_A_DASH: d[0]=6; d[1]=5; d[2]=6; n=3; break;
    case FICE_A_BACK_STEP: d[0]=4; d[1]=5; d[2]=4; n=3; break; case FICE_A_CROUCH: d[0]=2; n=1; break;
    case FICE_A_JUMP: d[0]=8; n=1; break;
    case FICE_A_FOR_JUMP: d[0]=9; n=1; break;
    case FICE_A_BACK_JUMP: d[0]=7; n=1; break;
    case FICE_A_STAND_GUARD: d[0]=4; n=1; break;
    case FICE_A_CROUCH_GUARD: d[0]=1; n=1; break;
    case FICE_A_AIR_GUARD: d[0]=7; n=1; break;
    case FICE_A_THROW_A: d[0]=4; n=1; b=FICE_KEY_A; break; case FICE_A_THROW_B: d[0]=4; n=1; b=FICE_KEY_B; break;
    case FICE_A_STAND_A: d[0]=5; b=FICE_KEY_A; n=1; break; case FICE_A_STAND_B: d[0]=5; b=FICE_KEY_B; n=1; break;
    case FICE_A_CROUCH_A: case FICE_A_AIR_DA: d[0]=2; n=1; b=FICE_KEY_A; break;
    case FICE_A_CROUCH_B: case FICE_A_AIR_DB: d[0]=2; n=1; b=FICE_KEY_B; break;
    case FICE_A_AIR_A: d[0]=5; b=FICE_KEY_A; n=1; break; case FICE_A_AIR_B: d[0]=5; b=FICE_KEY_B; n=1; break;
    case FICE_A_STAND_FA: d[0]=6; n=1; b=FICE_KEY_A; break; case FICE_A_STAND_FB: d[0]=6; n=1; b=FICE_KEY_B; break;
    case FICE_A_CROUCH_FA: d[0]=3; n=1; b=FICE_KEY_A; break; case FICE_A_CROUCH_FB: d[0]=3; n=1; b=FICE_KEY_B; break;
    case FICE_A_AIR_FA: d[0]=9; n=1; b=FICE_KEY_A; break; case FICE_A_AIR_FB: d[0]=9; n=1; b=FICE_KEY_B; break;
    case FICE_A_AIR_UA: d[0]=8; n=1; b=FICE_KEY_A; break; case FICE_A_AIR_UB: d[0]=8; n=1; b=FICE_KEY_B; break;
    case FICE_A_STAND_D_DF_FA: case FICE_A_AIR_D_DF_FA: d[0]=2; d[1]=3; d[2]=6; n=3; b=FICE_KEY_A; break;
    case FICE_A_STAND_D_DF_FB: case FICE_A_AIR_D_DF_FB: d[0]=2; d[1]=3; d[2]=6; n=3; b=FICE_KEY_B; break;
    case FICE_A_STAND_F_D_DFA: case FICE_A_AIR_F_D_DFA: d[0]=6; d[1]=2; d[2]=3; n=3; b=FICE_KEY_A; break;
    case FICE_A_STAND_F_D_DFB: case FICE_A_AIR_F_D_DFB: d[0]=6; d[1]=2; d[2]=3; n=3; b=FICE_KEY_B; break;
    case FICE_A_STAND_D_DB_BA: case FICE_A_AIR_D_DB_BA: d[0]=2; d[1]=1; d[2]=4; n=3; b=FICE_KEY_A; break;
    case FICE_A_STAND_D_DB_BB: case FICE_A_AIR_D_DB_BB: d[0]=2; d[1]=1; d[2]=4; n=3; b=FICE_KEY_B; break;
    case FICE_A_STAND_D_DF_FC: d[0]=2; d[1]=3; d[2]=6; n=3; b=FICE_KEY_C; break;
    default: return 0;
    }
    if (b == 0) for (int i = 0; i < n; i++) out[i] = num_key(d[i], front);
    else (void)macro_dir_button(d, &n, b, front, out);
    return n;
}
