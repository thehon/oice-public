/* Task 16.1a. Three-action resolution through the command table, over the 42
 * old actions plus four hold actions (back, down-back, forward, down).
 *
 * The table (fice_command_table) is a pure function of the fighter's key
 * history (last 30 frames), its facing and its ground/air state. For every
 * sequence of three actions with at least one hold action (and, as a baseline,
 * every sequence of old actions alone), two variants are run:
 *   back_to_back : a1 a2 a3, twelve frames in a row;
 *   gap30        : a1 a2, then 30 neutral frames, then a3 (a1 and a2 have left
 *                  the 30-frame window when a3's first key lands).
 * Each action is four frames: the macro's keys then neutral for the 42 old
 * actions, the key on all four frames for a hold. The last action must be legal
 * in the state it is evaluated in (the ground or air mask); earlier actions
 * only contribute key history. The last action "resolves to its name" when its
 * nominal motion is among the table's outputs on its four frames.
 *
 * Output: JSON on stdout: counts, and every exception with its sequence.
 * Build: make -C engine build/hold_resolve */
#include "../fice.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define N_OLD FICE_NUM_ISSUABLE
#define N_ALL (N_OLD + 4)
static const char *hold_name[4] = {"HOLD_BACK", "HOLD_DOWN_BACK", "HOLD_FORWARD", "HOLD_DOWN"};
/* front = true: back is L, forward is R */
static const FiceKey hold_key[4] = {FICE_KEY_L, (FiceKey)(FICE_KEY_D | FICE_KEY_L), FICE_KEY_R, FICE_KEY_D};

static const char *name_of(int a) { return a < N_OLD ? fice_action_names[fice_issuable[a]] : hold_name[a - N_OLD]; }

static void frames_of(int a, FiceKey out[4])
{
    if (a >= N_OLD) { out[0] = out[1] = out[2] = out[3] = hold_key[a - N_OLD]; return; }
    FiceKey k[3];
    fice_action_keys(a, true, k);
    out[0] = k[0]; out[1] = k[1]; out[2] = k[2]; out[3] = 0;
}

/* the motion the action names, in the state it is evaluated in; -1 for none */
static int nominal(int a, bool air)
{
    if (a == 0) return -1;
    if (a < N_OLD) return (int)fice_issuable[a];
    if (a == N_OLD) return air ? (int)FICE_A_AIR_GUARD : (int)FICE_A_STAND_GUARD;
    if (air) return -1;
    return a == N_OLD + 1 ? (int)FICE_A_CROUCH_GUARD : a == N_OLD + 2 ? (int)FICE_A_FORWARD_WALK : (int)FICE_A_CROUCH;
}

static bool legal(int a, bool air)
{
    if (a == 0) return false;               /* neutral as a last action names nothing */
    if (a < N_OLD) {
        unsigned char mask[FICE_NUM_MACROS];
        fice_action_mask_state(air ? FICE_S_AIR : FICE_S_STAND, 1000, 0, mask);
        return mask[a] != 0;
    }
    return a == N_OLD || !air;              /* hold back in both states, the rest on the ground */
}

static void push(FiceGame *g, FiceKey k)
{
    if (g->n_hist == FICE_INPUT_LIMIT) {
        memmove(&g->hist[0], &g->hist[1], (size_t)(FICE_INPUT_LIMIT - 1) * sizeof(g->hist[0]));
        g->n_hist--;
    }
    g->hist[g->n_hist][0] = k;
    g->hist[g->n_hist][1] = 0;
    g->n_hist++;
}

typedef struct { int n_out; int out[8]; } Outs;

static void run(FiceGame *g, bool air, const int seq[3], int gap, Outs *last)
{
    g->n_hist = 0;
    g->s.f[0].front = true;
    g->s.f[0].state = air ? FICE_S_AIR : FICE_S_STAND;
    last->n_out = 0;
    for (int i = 0; i < 3; i++) {
        FiceKey fr[4];
        if (i == 2) for (int n = 0; n < gap; n++) push(g, 0);
        frames_of(seq[i], fr);
        for (int f = 0; f < 4; f++) {
            push(g, fr[f]);
            if (i == 2) {
                int act = (int)fice_command_table(g, 0);
                int seen = 0;
                for (int k = 0; k < last->n_out; k++) if (last->out[k] == act) seen = 1;
                if (!seen && last->n_out < 8) last->out[last->n_out++] = act;
            }
        }
    }
}

typedef struct { int last; int got; int hold; long n; } Pair;
#define MAX_PAIR 16384
static Pair pairs[MAX_PAIR];
static int n_pairs;

static void count_pair(int last, int got, int hold)
{
    for (int i = 0; i < n_pairs; i++)
        if (pairs[i].last == last && pairs[i].got == got && pairs[i].hold == hold) { pairs[i].n++; return; }
    if (n_pairs < MAX_PAIR) {
        pairs[n_pairs].last = last; pairs[n_pairs].got = got; pairs[n_pairs].hold = hold;
        pairs[n_pairs].n = 1; n_pairs++;
    }
}

/* the first output that is not a plain default names what the last action resolved to */
static int resolved_to(const Outs *o)
{
    for (int k = 0; k < o->n_out; k++)
        if (o->out[k] != (int)FICE_A_STAND && o->out[k] != (int)FICE_A_AIR && o->out[k] != (int)FICE_A_NEUTRAL)
            return o->out[k];
    return o->out[0];
}

int main(int argc, char **argv)
{
    char err[256];
    FiceCharData zen;
    FiceConfig cfg;
    FiceGame *g = calloc(1, sizeof(*g));
    int first = 1, list = argc > 2 && strcmp(argv[2], "--list") == 0;
    long total[2][2][2] = {{{0}}}, bad[2][2][2] = {{{0}}};   /* [has_hold][air][variant] */
    if (argc < 2 || fice_load_char(argv[1], "ZEN", &zen, err, (int)sizeof err) != 0) {
        fprintf(stderr, "usage: hold_resolve CHARS_DIR [--list]\n");
        return 2;
    }
    fice_config_default(&cfg);
    fice_init(g, &cfg, &zen, &zen);
    if (list) printf("{\"exceptions\":[");
    for (int a1 = 0; a1 < N_ALL; a1++)
    for (int a2 = 0; a2 < N_ALL; a2++)
    for (int a3 = 0; a3 < N_ALL; a3++) {
        int seq[3] = {a1, a2, a3};
        int has_hold = a1 >= N_OLD || a2 >= N_OLD || a3 >= N_OLD;
        for (int air = 0; air < 2; air++) {
            if (!legal(a3, air)) continue;
            for (int variant = 0; variant < 2; variant++) {
                Outs o;
                int want = nominal(a3, air), ok = 0;
                run(g, air, seq, variant ? 30 : 0, &o);
                total[has_hold][air][variant]++;
                for (int k = 0; k < o.n_out; k++) if (o.out[k] == want) ok = 1;
                if (ok) continue;
                bad[has_hold][air][variant]++;
                count_pair(a3 * 1000 + (air ? 500 : 0) + (variant ? 100 : 0), resolved_to(&o), has_hold);
                if (has_hold) {
                    if (list) {
                        printf("%s{\"seq\":[\"%s\",\"%s\",\"%s\"],\"state\":\"%s\",\"variant\":\"%s\",\"outputs\":[",
                               first ? "" : ",", name_of(a1), name_of(a2), name_of(a3),
                               air ? "air" : "ground", variant ? "gap30" : "back_to_back");
                        for (int k = 0; k < o.n_out; k++) printf("%s\"%s\"", k ? "," : "", fice_action_names[o.out[k]]);
                        printf("]}");
                        first = 0;
                    }
                }
            }
        }
    }
    if (list) printf("],");
    else printf("{");
    printf("\"counts\":{");
    for (int h = 0; h < 2; h++) for (int air = 0; air < 2; air++) for (int v = 0; v < 2; v++)
        printf("%s\"%s_%s_%s\":{\"sequences\":%ld,\"resolve_elsewhere\":%ld}",
               (h || air || v) ? "," : "", h ? "with_hold" : "old_only", air ? "air" : "ground",
               v ? "gap30" : "back_to_back", total[h][air][v], bad[h][air][v]);
    printf("},\"by_last_action\":[");
    for (int i = 0; i < n_pairs; i++) {
        int a3 = pairs[i].last / 1000, air = (pairs[i].last % 1000) >= 500, gap = (pairs[i].last % 500) >= 100;
        printf("%s{\"last\":\"%s\",\"state\":\"%s\",\"variant\":\"%s\",\"has_hold\":%s,"
               "\"resolved_to\":\"%s\",\"n\":%ld}", i ? "," : "",
               name_of(a3), air ? "air" : "ground", gap ? "gap30" : "back_to_back",
               pairs[i].hold ? "true" : "false", fice_action_names[pairs[i].got], pairs[i].n);
    }
    printf("]}\n");
    free(g);
    return 0;
}
