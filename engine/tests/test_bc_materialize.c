/* Task 18.3b. The behavioural-cloning materializer against the real cc env. The env plays a random legal match
 * with obs_spec 9, delay 14, cadence cc, use_live_control 0, and records for every frame both seats' observation
 * rows, the keys it applied, whether the frame was a decision and the action chosen. fice_bc_obs.h then rebuilds
 * both seats' rows from nothing but the keys, the decision flags and the actions, and every one of the 752 floats
 * of every frame must match bit for bit. Also: an unmapped label (-1) is recorded as NEUTRAL, which is what the
 * env records for a refused action; and a decision flag that disagrees with the cc queue is counted by the tool,
 * not hidden. */
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include "fice.h"
#include "../fice_bc_obs.h"

typedef struct {
    Dict k;
    Env env;
    float obs[2][FICE_OBS_SIZE];
    float act[2], rew[2], term[2];
    unsigned char mask[2][FICE_NUM_MACROS];
} Rig;

static void rig_open(Rig *r, int rounds, int round_frames, int seed, int live)
{
    memset(r, 0, sizeof *r);
    dict_set(&r->k, "num_agents", 2); dict_set(&r->k, "num_bots", 0);
    dict_set(&r->k, "bot_policy", FICE_BOT_RANDOM);
    dict_set(&r->k, "rounds", rounds); dict_set(&r->k, "round_frames", round_frames); dict_set(&r->k, "max_hp", 400);
    dict_set(&r->k, "delay", FICE_DELAY); dict_set(&r->k, "action_repeat", 4); dict_set(&r->k, "hp_shaping", 0.0);
    dict_set(&r->k, "seed", seed);
    dict_set_str(&r->k, "char_p1", "ZEN"); dict_set_str(&r->k, "char_p2", "ZEN");
    dict_set_str(&r->k, "cadence_mode", "cc");
    dict_set(&r->k, "use_live_control", live);
    dict_set(&r->k, "obs_spec", 9);
    for (int s = 0; s < 2; ++s) {
        r->env.agents[s].observations = r->obs[s]; r->env.agents[s].actions = &r->act[s];
        r->env.agents[s].rewards = &r->rew[s]; r->env.agents[s].terminals = &r->term[s];
        r->env.agents[s].action_mask = r->mask[s];
    }
    r->env.rng = 9U;
    puf_init(&r->env, &r->k);
    puf_reset(&r->env);
}

static unsigned lcg(unsigned *s) { *s = *s * 1664525u + 1013904223u; return *s >> 8; }

static int pick(const unsigned char *mask, unsigned *rng)
{
    int legal[FICE_NUM_MACROS], n = 0;
    /* the 42 motions: the 4 holds are not cc */
    for (int i = 0; i < FICE_NUM_ISSUABLE; ++i) if (mask[i]) legal[n++] = i;
    assert(n > 0);
    return legal[lcg(rng) % (unsigned)n];
}

enum { MAX_FRAMES = 4000 };
/* One engine frame, as the Java log records it. open is the first frame of a round (the env's java_round_start
 * frame 0): the engine steps it, the policy does not see it. The env's step after a round-ending frame is that
 * next opening frame: it emits the keys the opening frame applies. */
typedef struct {
    int n;
    int open[MAX_FRAMES];
    float row[MAX_FRAMES][2][FICE_OBS_V9_SIZE];
    FiceKey key[MAX_FRAMES][2];
    int decision[MAX_FRAMES][2];
    int action[MAX_FRAMES][2];
    unsigned char mask[MAX_FRAMES][2][FICE_NUM_MACROS];
    int opens;
} Record;

static Record *play(int rounds, int round_frames, int seed, unsigned rng, int live)
{
    Rig *r = (Rig *)malloc(sizeof *r);
    Record *rec = (Record *)calloc(1, sizeof *rec);
    assert(r != NULL && rec != NULL);
    rig_open(r, rounds, round_frames, seed, live);
    assert(r->env.cadence_cc && r->env.seat_cc[0] && r->env.seat_cc[1] && r->env.obs_width == FICE_OBS_V9_SIZE);
    assert(r->env.java_round_start == 1);
    rec->open[0] = 1;   /* puf_reset opened frame 0 with no keys */
    rec->n = 1;
    rec->opens = 1;
    while (rec->n < MAX_FRAMES) {
        int i = rec->n;
        int hold = r->env.java_hold, game_hold = r->env.java_hold_game;
        for (int s = 0; s < 2; ++s) {
            memcpy(rec->row[i][s], r->obs[s], sizeof(rec->row[i][s]));
            memcpy(rec->mask[i][s], r->mask[s], FICE_NUM_MACROS);
            rec->decision[i][s] = fice_env_decides(&r->env, s) ? 1 : 0;
            r->act[s] = (float)pick(r->mask[s], &rng);
            rec->action[i][s] = rec->decision[i][s] ? (int)r->act[s] : -2;
        }
        puf_step(&r->env);
        for (int s = 0; s < 2; ++s) rec->key[i][s] = r->env.step_key[s];
        if (hold && game_hold) break;   /* the keys of the step after the last frame are never applied */
        rec->open[i] = hold ? 1 : 0;
        rec->opens += hold ? 1 : 0;
        rec->n++;
    }
    puf_close(&r->env);
    dict_clear(&r->k);
    free(r);
    return rec;
}

static int compare(const Record *rec, int rounds, int round_frames, int unmapped_every, int live)
{
    FiceCharData zen;
    char err[256];
    FiceConfig cfg;
    FiceGame *game = (FiceGame *)calloc(1, sizeof *game);
    FiceBcSeat seat[2];
    int checked = 0, decisions = 0, frames_open = 0;
    float row[FICE_OBS_V9_SIZE];
    FiceStatus status = FICE_RUNNING;
    assert(game != NULL);
    assert(fice_load_char("../FightingICE7.1/data/characters", "ZEN", &zen, err, sizeof err) == 0);
    fice_config_default(&cfg);
    cfg.rounds = rounds; cfg.round_frames = round_frames; cfg.max_hp[0] = cfg.max_hp[1] = 400;
    fice_init(game, &cfg, &zen, &zen);
    fice_bc_init(&seat[0], 0, 4);
    fice_bc_init(&seat[1], 1, 4);
    fice_bc_set_live_control(&seat[0], live);
    fice_bc_set_live_control(&seat[1], live);
    for (int i = 0; i < rec->n; ++i) {
        if (rec->open[i]) {
            if (frames_open++ > 0) {   /* the previous frame ended a round */
                assert(status == FICE_ROUND_END);
                fice_start_round(game);
            }
            fice_bc_round_reset(&seat[0]);
            fice_bc_round_reset(&seat[1]);
            status = fice_step(game, i == 0 ? 0 : rec->key[i][0], i == 0 ? 0 : rec->key[i][1]);
            continue;
        }
        for (int s = 0; s < 2; ++s) {
            int label;
            fice_bc_observe(&seat[s], game, row);
            assert(fice_bc_decides(&seat[s]) == (rec->decision[i][s] != 0));
            if (memcmp(row, rec->row[i][s], sizeof row) != 0) {
                for (int j = 0; unmapped_every == 0 && j < FICE_OBS_V9_SIZE; ++j)
                    if (memcmp(&row[j], &rec->row[i][s][j], sizeof(float)) != 0) {
                        fprintf(stderr, "event %d seat %d entry %d: bc %.9g env %.9g\n", i, s, j,
                                (double)row[j], (double)rec->row[i][s][j]);
                        break;
                    }
                free(game);
                return 0;
            }
            {
                unsigned char mask[FICE_NUM_MACROS];
                fice_bc_mask(&seat[s], game, mask);
                if (rec->decision[i][s] && memcmp(mask, rec->mask[i][s], FICE_NUM_MACROS) != 0) {
                    if (unmapped_every == 0) fprintf(stderr, "event %d seat %d: legal mask differs\n", i, s);
                    free(game);
                    return 0;
                }
            }
            checked++;
            label = rec->action[i][s];
            if (rec->decision[i][s]) {
                decisions++;
                /* An unmapped label stands in as NEUTRAL: the env's action 0 gives the same history. */
                if (unmapped_every > 0 && decisions % unmapped_every == 0) label = -1;
            }
            fice_bc_issue(&seat[s], game, rec->decision[i][s], label, rec->key[i][s]);
        }
        status = fice_step(game, rec->key[i][0], rec->key[i][1]);
    }
    free(game);
    return checked;
}

int main(void)
{
    Record *rec;
    int total = 0;
    assert(chdir("third_party/PufferLib") == 0);
    rec = play(3, 240, 5, 7u, 0);
    assert(rec->n > 300 && rec->opens == 3);   /* three rounds: three opening frames */
    {
        int decisions = 0, draining = 0;
        for (int i = 0; i < rec->n; ++i) {
            if (rec->open[i]) continue;
            decisions += rec->decision[i][0];
            draining += !rec->decision[i][0];
        }
        assert(decisions > 50 && draining > 20);   /* both frame kinds are in the match */
    }
    total += compare(rec, 3, 240, 0, 0);
    assert(total > 0);
    free(rec);
    rec = play(2, 400, 11, 12345u, 0);
    total += compare(rec, 2, 400, 0, 0);
    free(rec);
    rec = play(3, 240, 5, 7u, 0);
    /* An unmapped decision is NEUTRAL in the history. The random match issues neutral rarely, so most replaced labels
     * differ from the env's and the rows must then differ from the env's somewhere: the replacement is visible, not a
     * no-op. */
    assert(compare(rec, 3, 240, 5, 0) == 0);
    free(rec);
    /* 18.3b.1. use_live_control 1: the env's rows carry the live control flag, and the bc rows match them bit for bit
     * only with the switch on. The flag is 1 on some rows and 0 on others, so the switch is visible. */
    rec = play(3, 240, 5, 7u, 1);
    {
        int live_total = compare(rec, 3, 240, 0, 1);
        assert(live_total > 0);
        total += live_total;
    }
    assert(compare(rec, 3, 240, 0, 0) == 0);
    free(rec);
    rec = play(2, 400, 11, 12345u, 1);
    total += compare(rec, 2, 400, 0, 1);
    free(rec);
    printf("test_bc_materialize OK (%d rows checked bit for bit)\n", total);
    return 0;
}
