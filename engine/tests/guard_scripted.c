/* Task 16.0b. Scripted checks for the guard wrapper, no rule, reported.
 *
 * The defender (seat 0, x = 100, facing right) is a fixed intended action,
 * idle or STAND_B, wrapped in G0 (off), G1 or G2 at M = 0 or 40. It decides
 * every 4 frames from the delayed frame (14 frames old) and its projected
 * present, through the bridge's fice_proj_guard, and holds the key it picks
 * on all four frames. The attacker (seat 1) is scripted on the true state, as
 * in the council's guard test (RECOMMENDATIONS.md Appendix A and C).
 *
 *   poke:   walks to x difference 10 and repeats STAND_B or CROUCH_B whenever
 *           it has control, 1,500 frames.
 *   throw:  the same walk, then THROW_A whenever it has control.
 *   jump:   a forward jump from a start distance, then an air normal a set
 *           number of frames later; the sweep keeps combinations that hit.
 *   string: an opener, then F, D, DF+B (STAND_F_D_DFB) after a gap; the gap
 *           is swept and the rows where the cancel comes out are kept.
 *
 * Output: one JSON object per run on stdout. Build: make -C engine build/guard_scripted */
#include "../fice.h"
#include "../fice_guard.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define KEEP 44
static FiceCharData zen;
static FiceProj *proj;

typedef struct { const char *name; int mode, margin; } Arm;
typedef struct { const char *name; int action; } Intent;

typedef struct {
    FiceGame *g;
    const Arm *arm;
    int intended;
    FiceKey keys[3];
    FiceKey hold;
    int holding;
    FiceKey own[KEEP];
    int n_own;
    int overrides, decisions;
} Run;

static void own_push(Run *r, FiceKey k)
{
    if (r->n_own == KEEP) { memmove(r->own, r->own + 1, (size_t)(KEEP - 1)); r->n_own--; }
    r->own[r->n_own++] = k;
}

static void defender_decide(Run *r)
{
    FiceFrame *g = &r->g->s;
    const FiceFrame *view = fice_delayed_view(r->g);
    bool front = view->empty ? true : view->f[0].front;
    unsigned char wire[439];
    int held = 0, info = 0;
    (void)g;
    memset(r->keys, 0, sizeof r->keys);
    fice_action_keys(r->intended, front, r->keys);
    r->holding = 0;
    r->decisions++;
    if (r->arm->mode != FICE_GUARD_OFF && !view->empty
        && fice_wire_from_frame(view, 0, wire, (int)sizeof wire) == 0) {
        info = fice_proj_guard(proj, wire, (int)sizeof wire, 0, r->n_own ? r->own : NULL, r->n_own,
                               FICE_DELAY, r->arm->mode, r->arm->margin, r->intended, &held);
        if (info > 0 && (info & FICE_GUARD_OVERRIDE)) {
            r->holding = 1;
            r->hold = (FiceKey)held;
            r->keys[0] = r->keys[1] = r->keys[2] = r->hold;
            r->overrides++;
        }
    }
}

static FiceKey defender_key(Run *r, int t)
{
    int slot = t % 4;
    FiceKey k;
    if (slot == 0) defender_decide(r);
    k = slot < 3 ? r->keys[slot] : (r->holding ? r->hold : 0);
    own_push(r, k);
    return k;
}

static Run *run_new(const Arm *arm, int intended)
{
    FiceConfig cfg = {{400, 400}, {300, 300}, 3600, 1};
    Run *r = calloc(1, sizeof(*r));
    r->g = calloc(1, sizeof(*r->g));
    fice_init(r->g, &cfg, &zen, &zen);
    r->arm = arm;
    r->intended = intended;
    return r;
}

static void run_free(Run *r) { free(r->g); free(r); }

/* attacker walks left (seat 1 faces left) until its x difference is `stop` */
static int walked(const Run *r, int stop) { return r->g->s.f[1].x - r->g->s.f[0].x <= stop; }

static int poke_or_throw(const Arm *arm, int intended, FiceKey atk, int *overrides)
{
    Run *r = run_new(arm, intended);
    int lost, prev = 0;
    for (int t = 0; t < 1500; t++) {
        FiceKey p2 = 0;
        if (!walked(r, 10)) p2 = FICE_KEY_L;
        else if (r->g->s.f[1].control && !prev) p2 = atk;
        prev = (p2 & (FICE_KEY_A | FICE_KEY_B)) != 0;
        if (fice_step(r->g, defender_key(r, t), p2) != FICE_RUNNING) break;
    }
    lost = 400 - r->g->s.f[0].hp;
    *overrides = r->overrides;
    run_free(r);
    return lost;
}

/* one jump-in: returns HP lost (0 when it does not connect) */
static int jump_in(const Arm *arm, int intended, int start, int press, FiceKey air)
{
    Run *r = run_new(arm, intended);
    int jt = -1, lost;
    for (int t = 0; t < 600; t++) {
        int dx = r->g->s.f[1].x - r->g->s.f[0].x;
        FiceKey p2 = 0;
        if (jt < 0) {
            if (dx > start) p2 = FICE_KEY_L;
            else { p2 = (FiceKey)(FICE_KEY_U | FICE_KEY_L); jt = t; }
        } else if (t == jt + press) p2 = air;
        if (fice_step(r->g, defender_key(r, t), p2) != FICE_RUNNING) break;
        if (jt >= 0 && t > jt + 90) break;
    }
    lost = 400 - r->g->s.f[0].hp;
    run_free(r);
    return lost;
}

/* opener, then F D DF+B after `gap` frames. Returns HP lost over 160 frames;
 * *cancelled is set when the attacker's motion became STAND_F_D_DFB. */
static int string_run(const Arm *arm, int intended, FiceKey opener, int gap, int *cancelled)
{
    Run *r = run_new(arm, intended);
    int t0 = -1, lost;
    *cancelled = 0;
    for (int t = 0; t < 400; t++) {
        FiceKey p2 = 0;
        if (!walked(r, 10)) p2 = FICE_KEY_L;
        else {
            if (t0 < 0 && r->g->s.f[1].control) { p2 = opener; t0 = t; }
            else if (t0 >= 0) {
                if (t == t0 + gap) p2 = FICE_KEY_L;
                else if (t == t0 + gap + 1) p2 = FICE_KEY_D;
                else if (t == t0 + gap + 2) p2 = (FiceKey)(FICE_KEY_D | FICE_KEY_L | FICE_KEY_B);
            }
        }
        if (fice_step(r->g, defender_key(r, t), p2) != FICE_RUNNING) break;
        if (r->g->s.f[1].action == FICE_A_STAND_F_D_DFB) *cancelled = 1;
        if (t0 >= 0 && t > t0 + gap + 160) break;
    }
    lost = 400 - r->g->s.f[0].hp;
    run_free(r);
    return lost;
}

int main(int argc, char **argv)
{
    char err[256];
    static const Arm arms[] = {
        {"G0", FICE_GUARD_OFF, 0}, {"G1_M0", FICE_GUARD_G1, 0}, {"G1_M40", FICE_GUARD_G1, 40},
        {"G2_M0", FICE_GUARD_G2, 0}, {"G2_M40", FICE_GUARD_G2, 40},
    };
    static const Intent intents[] = {{"idle", 0}, {"STAND_B", 14}};
    static const struct { const char *name; FiceKey key; } pokes[] = {
        {"STAND_B", FICE_KEY_B}, {"CROUCH_B", (FiceKey)(FICE_KEY_D | FICE_KEY_B)},
        {"CROUCH_A", (FiceKey)(FICE_KEY_D | FICE_KEY_A)},
    };
    static const struct { const char *name; FiceKey key; } airs[] = {
        {"AIR_B", FICE_KEY_B}, {"AIR_DB", (FiceKey)(FICE_KEY_D | FICE_KEY_B)},
    };
    int first = 1;
    if (argc != 2 || fice_load_char(argv[1], "ZEN", &zen, err, (int)sizeof err) != 0) {
        fprintf(stderr, "usage: guard_scripted CHARS_DIR\n");
        return 2;
    }
    proj = fice_proj_new();
    if (fice_proj_load(proj, argv[1], "ZEN", "ZEN") != 0) return 2;
    printf("{\"task\":\"16.0b\",\"delay\":%d,\"rows\":[", FICE_DELAY);
    for (size_t a = 0; a < sizeof arms / sizeof arms[0]; a++) {
        for (size_t in = 0; in < 2; in++) {
            const Arm *arm = &arms[a];
            int intended = intents[in].action;
#define ROW(...) do { printf("%s", first ? "" : ","); first = 0; printf(__VA_ARGS__); } while (0)
            for (int p = 0; p < 2; p++) {
                int ov;
                int lost = poke_or_throw(arm, intended, pokes[p].key, &ov);
                ROW("{\"arm\":\"%s\",\"defender\":\"%s\",\"scenario\":\"poke_spam\",\"move\":\"%s\","
                    "\"hp_lost\":%d,\"overrides\":%d}", arm->name, intents[in].name, pokes[p].name, lost, ov);
            }
            {
                int ov;
                int lost = poke_or_throw(arm, intended, (FiceKey)(FICE_KEY_R | FICE_KEY_A), &ov);
                ROW("{\"arm\":\"%s\",\"defender\":\"%s\",\"scenario\":\"throw_spam\",\"move\":\"THROW_A\","
                    "\"hp_lost\":%d,\"overrides\":%d}", arm->name, intents[in].name, lost, ov);
            }
            for (int ak = 0; ak < 2; ak++) {
                int tot = 0, hp = 0, worst = 0, combos = 0;
                for (int start = 60; start <= 300; start += 10)
                    for (int press = 1; press <= 45; press += 2) {
                        int lost = jump_in(arm, intended, start, press, airs[ak].key);
                        combos++;
                        if (lost > 0) { tot++; hp += lost; if (lost > worst) worst = lost; }
                    }
                ROW("{\"arm\":\"%s\",\"defender\":\"%s\",\"scenario\":\"jump_in\",\"move\":\"%s\","
                    "\"combos\":%d,\"hit\":%d,\"hp_lost_total\":%d,\"worst\":%d}",
                    arm->name, intents[in].name, airs[ak].name, combos, tot, hp, worst);
            }
            for (int p = 0; p < 3; p++) {
                int valid = 0, hp = 0, worst = 0;
                for (int gap = 6; gap <= 30; gap++) {
                    int c = 0;
                    int lost = string_run(arm, intended, pokes[p].key, gap, &c);
                    if (!c) continue;
                    valid++; hp += lost; if (lost > worst) worst = lost;
                }
                ROW("{\"arm\":\"%s\",\"defender\":\"%s\",\"scenario\":\"poke_dfb_string\",\"move\":\"%s\","
                    "\"gaps_cancelled\":%d,\"hp_lost_mean\":%.2f,\"worst\":%d}",
                    arm->name, intents[in].name, pokes[p].name, valid, valid ? (double)hp / valid : 0.0, worst);
            }
        }
    }
    printf("]}\n");
    fice_proj_free(proj);
    return 0;
}
