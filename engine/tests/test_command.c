#include "../fice.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static void push(FiceGame *g, FiceKey key) {
    assert(g->n_hist < FICE_INPUT_LIMIT);
    g->hist[g->n_hist][0] = key; g->hist[g->n_hist][1] = key; g->n_hist++;
}
static void reset(FiceGame *g, FiceState state) {
    g->n_hist = 0; g->s.f[0].state = state; g->s.f[0].front = true;
}
static int java_lever(FiceKey key, bool front) {
    int lever = 5;
    if ((key & FICE_KEY_U) != 0) lever += 3;
    if ((key & FICE_KEY_D) != 0) lever -= 3;
    if ((key & FICE_KEY_L) != 0) lever += front ? -1 : 1;
    if ((key & FICE_KEY_R) != 0) lever += front ? 1 : -1;
    return lever;
}
int main(void) {
    FiceGame g = {0};
    g.s.f[0].front = true;
    reset(&g, FICE_S_STAND); push(&g, FICE_KEY_C);
    assert(fice_command_table(&g, 0) == FICE_A_STAND);
    reset(&g, FICE_S_STAND); push(&g, FICE_KEY_R); push(&g, 0); push(&g, FICE_KEY_R);
    assert(fice_command_table(&g, 0) == FICE_A_DASH);
    reset(&g, FICE_S_STAND); push(&g, FICE_KEY_D); push(&g, FICE_KEY_D | FICE_KEY_R);
    push(&g, FICE_KEY_R | FICE_KEY_B);
    assert(fice_command_table(&g, 0) == FICE_A_STAND_D_DF_FB);
    reset(&g, FICE_S_STAND); push(&g, FICE_KEY_L | FICE_KEY_A);
    assert(fice_command_table(&g, 0) == FICE_A_THROW_A);
    reset(&g, FICE_S_AIR); push(&g, FICE_KEY_D | FICE_KEY_A);
    assert(fice_command_table(&g, 0) == FICE_A_AIR_DA);
    assert(fice_lever(FICE_KEY_R, true) == 6 && fice_lever(FICE_KEY_R, false) == 4);
    for (unsigned key = 0; key < (1U << 7); key++) {
        assert(fice_lever((FiceKey)key, true) == java_lever((FiceKey)key, true));
        assert(fice_lever((FiceKey)key, false) == java_lever((FiceKey)key, false));
    }
    reset(&g, FICE_S_AIR);
    push(&g, FICE_KEY_R); push(&g, FICE_KEY_U); push(&g, FICE_KEY_D);
    push(&g, FICE_KEY_D | FICE_KEY_R | FICE_KEY_A);
    assert(fice_command_table(&g, 0) == FICE_A_AIR_A);
    reset(&g, FICE_S_AIR);
    push(&g, FICE_KEY_R); push(&g, FICE_KEY_D | FICE_KEY_R); push(&g, FICE_KEY_D);
    push(&g, FICE_KEY_D | FICE_KEY_R | FICE_KEY_A);
    assert(fice_command_table(&g, 0) == FICE_A_AIR_F_D_DFA);
    FiceKey macro[3];
    assert(fice_macro(FICE_A_DASH, true, macro) == 3);
    assert(macro[0] == FICE_KEY_R && macro[1] == 0 && macro[2] == FICE_KEY_R);
    assert(fice_macro(FICE_A_THROW_A, true, macro) == 1);
    assert((macro[0] & FICE_KEY_L) != 0 && (macro[0] & FICE_KEY_A) != 0);
    FILE *table = fopen("tests/macro_roundtrip.txt", "r");
    assert(table != NULL);
    char action[24], facing[8], produced[24], row[128];
    while (fgets(row, (int)sizeof row, table) != NULL) {
        if (sscanf(row, "%23s %7s %23s", action, facing, produced) != 3) continue;
        int action_id = -1, produced_id = -1;
        for (int i = 0; i < FICE_NUM_ACTIONS; i++) {
            if (strcmp(action, fice_action_names[i]) == 0) action_id = i;
            if (strcmp(produced, fice_action_names[i]) == 0) produced_id = i;
        }
        assert(action_id >= 0 && produced_id >= 0);
        FiceGame roundtrip = {0};
        roundtrip.s.f[0].front = strcmp(facing, "front") == 0;
        roundtrip.s.f[0].state = (strncmp(action, "AIR_", 4) == 0) ? FICE_S_AIR : FICE_S_STAND;
        FiceKey keys[3];
        int length = fice_macro((FiceAction)action_id, roundtrip.s.f[0].front, keys);
        assert(length > 0);
        for (int i = 0; i < length; i++) push(&roundtrip, keys[i]);
        FiceAction actual = fice_command_table(&roundtrip, 0);
        if (actual != (FiceAction)produced_id) {
            fprintf(stderr, "macro mismatch %s %s: expected %s got %s\n", action, facing,
                    produced, fice_action_names[actual]);
            return 1;
        }
    }
    fclose(table);
    /* The same rows through fice_cc_keys: column 4 where it differs from the legacy column 3. */
    table = fopen("tests/macro_roundtrip.txt", "r");
    assert(table != NULL);
    while (fgets(row, (int)sizeof row, table) != NULL) {
        char cc[24] = "";
        int fields = sscanf(row, "%23s %7s %23s %23s", action, facing, produced, cc);
        if (fields < 3) continue;
        int action_id = -1, expect_id = -1;
        for (int i = 0; i < FICE_NUM_ACTIONS; i++) {
            if (strcmp(action, fice_action_names[i]) == 0) action_id = i;
            if (strcmp(fields == 4 ? cc : produced, fice_action_names[i]) == 0) expect_id = i;
        }
        assert(action_id >= 0 && expect_id >= 0);
        int index = fice_action_index((FiceAction)action_id);
        assert(index > 0);
        FiceGame rt = {0};
        FiceKey keys[3];
        rt.s.f[0].front = strcmp(facing, "front") == 0;
        rt.s.f[0].state = (strncmp(action, "AIR_", 4) == 0) ? FICE_S_AIR : FICE_S_STAND;
        int length = fice_cc_keys(index, rt.s.f[0].front, keys);
        for (int i = 0; i < length; i++) push(&rt, keys[i]);
        if (fice_command_table(&rt, 0) != (FiceAction)expect_id) {
            fprintf(stderr, "cc roundtrip mismatch %s %s\n", action, facing);
            return 1;
        }
    }
    fclose(table);
    /* Task 18.1a: fice_cc_keys round-trips through the table for every issuable action, AIR_GUARD included
     * (fice_macro's lever 7 gives AIR there), and AIR_FA / AIR_FB (fice_macro's lever 9 gives AIR_A / AIR_B). NEUTRAL
      * is
     * the only one the table cannot name: it reads STAND. tests/macro_roundtrip.txt keeps the legacy row (column 3)
     * and, where the v2 expander differs, its row (column 4). */
    for (int front = 0; front < 2; front++) {
        for (int index = 0; index < FICE_NUM_ISSUABLE; index++) {
            FiceAction want = fice_issuable[index];
            FiceGame rt = {0};
            FiceKey keys[3];
            int length = fice_cc_keys(index, front != 0, keys);
            bool air = want == FICE_A_AIR_GUARD || strncmp(fice_action_names[want], "AIR_", 4) == 0;
            assert(length == 1 || length == 3);
            rt.s.f[0].front = front != 0;
            rt.s.f[0].state = air ? FICE_S_AIR : FICE_S_STAND;
            for (int i = 0; i < length; i++) push(&rt, keys[i]);
            FiceAction got = fice_command_table(&rt, 0);
            if (want == FICE_A_NEUTRAL) assert(got == FICE_A_STAND);
            else if (got != want) {
                fprintf(stderr, "cc_keys mismatch %s front %d: got %s\n", fice_action_names[want], front,
                        fice_action_names[got]);
                return 1;
            }
        }
    }
    (void)puts("command checks passed");
    return 0;
}
