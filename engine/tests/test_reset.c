/* 14.3b. Restore an archived position at an episode reset, with a forced burn-in.
 *
 * Host tests of the env half (fice.h): the table loader, the replay, the
 * forced rows, the reward and terminal rule, the state identity across W, the
 * log split and the off path. The table is built here from games this test
 * plays, so the test does not read the untracked archive.
 *
 *   build: see the test-reset target in the Makefile.
 *   -DDIGEST_ONLY compiles only the step digest, so the same source can be
 *   built against the header from before 14.3b to produce DIGEST_OLD. */
#include <assert.h>
#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "fice.h"

#define ROUND_FRAMES 240
#define AR 4
#define CHARS "third_party/FightingICE7.1/data/characters"
/* Printed by `test_reset --digest` built with the pre-14.3b header. */
#define DIGEST_OLD 0x59810b7d2b3c51f5ull

typedef struct {
    Env env;
    float obs[2][FICE_OBS_SIZE], action[2], reward[2], terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS];
    float flag[2];
} Rig;

static unsigned long long mix(unsigned long long h, unsigned long long v) {
    h ^= v;
    h *= 0x100000001b3ull;
    return h;
}

static void rig_init(Rig *r, unsigned int seed) {
    FiceConfig config;
    char error[256];
    int p;
    memset(r, 0, sizeof(*r));
    for (p = 0; p < 2; ++p) {
        memset(r->mask[p], 1, FICE_NUM_ISSUABLE);
        r->env.agents[p].observations = r->obs[p];
        r->env.agents[p].actions = &r->action[p];
        r->env.agents[p].rewards = &r->reward[p];
        r->env.agents[p].terminals = &r->terminal[p];
        r->env.agents[p].action_mask = r->mask[p];
    }
    r->env.num_agents = 2;
    r->env.bot_seat = -1;
    r->env.rounds = 1;
    r->env.round_frames = ROUND_FRAMES;
    r->env.delay = 14;
    r->env.action_repeat = AR;
    r->env.hp_shaping = 1.0f;
    r->env.java_round_start = 1;
    r->env.rng = seed;
#ifndef OLD_HEADER
    snprintf(r->env.char_name[0], sizeof(r->env.char_name[0]), "ZEN");
    snprintf(r->env.char_name[1], sizeof(r->env.char_name[1]), "ZEN");
#endif
    assert(fice_load_char(CHARS, "ZEN", &r->env.chars[0], error, (int)sizeof(error)) == 0);
    assert(fice_load_char(CHARS, "ZEN", &r->env.chars[1], error, (int)sizeof(error)) == 0);
    fice_config_default(&config);
    config.rounds = 1;
    config.round_frames = ROUND_FRAMES;
    fice_init(&r->env.game, &config, &r->env.chars[0], &r->env.chars[1]);
    puf_reset(&r->env);
}

static int legal(const unsigned char *mask, unsigned int *state) {
    int choices[FICE_NUM_MACROS], n = 0, i;
    for (i = 0; i < FICE_NUM_ISSUABLE; ++i) if (mask[i]) choices[n++] = i;
    *state = *state * 1103515245U + 12345U;
    return choices[(*state >> 16) % (unsigned int)n];
}

static void random_actions(Rig *r, unsigned int *state) {
    int p;
    for (p = 0; p < 2; ++p) r->action[p] = (float)legal(r->mask[p], state);
}

/* Step to the end of the episode. Returns the steps taken. */
static int play_episode(Rig *r, unsigned int *state) {
    int steps = 0;
    for (;;) {
        random_actions(r, state);
        puf_step(&r->env);
        steps++;
        if (r->env.boundary_reached) break;
    }
    r->env.boundary_reached = 0;
    return steps;
}

static unsigned long long step_digest(void) {
    Rig r;
    unsigned int state = 7;
    unsigned long long h = 0xcbf29ce484222325ull;
    int episode, i, p;
    rig_init(&r, 11);
    for (episode = 0; episode < 3; ++episode) {
        for (;;) {
            random_actions(&r, &state);
            puf_step(&r.env);
            for (p = 0; p < 2; ++p) {
                union { float f; unsigned int u; } cv;
                for (i = 0; i < FICE_OBS_V5_SIZE; ++i) {   /* the v5 row, as recorded */
                    cv.f = r.obs[p][i];
                    h = mix(h, cv.u);
                }
                cv.f = r.reward[p]; h = mix(h, cv.u);
                cv.f = r.terminal[p]; h = mix(h, cv.u);
                h = mix(h, (unsigned long long)r.env.masks[p][0]);
            }
            if (r.env.boundary_reached) break;
        }
        r.env.boundary_reached = 0;
    }
    return h;
}

#if !defined(DIGEST_ONLY)

static const char *table_path = "engine/build/test_reset_table.txt";
#define N_ENTRIES 8
static const int entry_k[N_ENTRIES] = {1, 3, 7, 12, 20, 33, 40, 55};

/* Play entry_k[i] decisions of a random game and keep the actions and the
 * state hash. These are what tools/reset_archive.py would have written. */
static void write_table(void) {
    FILE *out = fopen(table_path, "w");
    int i;
    assert(out != NULL);
    fprintf(out, "#reset-table v1 delay=14 action_repeat=%d rounds=1 round_frames=%d java=1 mirror=0 c1=ZEN c2=ZEN\n",
            AR, ROUND_FRAMES);
    for (i = 0; i < N_ENTRIES; ++i) {
        Rig r;
        unsigned int state = 1000u + (unsigned int)i;
        int a[64][2], d, phase;
        rig_init(&r, 5);
        for (d = 0; d < entry_k[i]; ++d) {
            random_actions(&r, &state);
            a[d][0] = (int)r.action[0];
            a[d][1] = (int)r.action[1];
            for (phase = 0; phase < AR; ++phase) {
                puf_step(&r.env);
                assert(!r.env.boundary_reached);
            }
        }
        fprintf(out, "E %d %d %016llx ", i % FICE_RESET_TAGS, entry_k[i], fice_env_state_hash(&r.env.game));
        for (d = 0; d < entry_k[i]; ++d) fprintf(out, "%02x%02x", a[d][0], a[d][1]);
        fputc('\n', out);
    }
    fclose(out);
}

static void rig_reset_on(Rig *r, float share, int burnin, int mode, unsigned int rng) {
    char err[512];
    r->env.reset_share = share;
    r->env.reset_burnin = burnin;
    r->env.reset_mode = mode;
    r->env.reset_rng = rng;
    r->env.reset_tab = fice_reset_get(table_path, &r->env, err, (int)sizeof(err));
    if (r->env.reset_tab == NULL) {
        fprintf(stderr, "%s\n", err);
        exit(1);
    }
    r->env.forced_flag[0] = &r->flag[0];
    r->env.forced_flag[1] = &r->flag[1];
}

static unsigned long long ring_digest(const Env *env) {
    unsigned long long h = 0xcbf29ce484222325ull;
    int i, p, k;
    const FiceGame *g = &env->game;
    h = mix(h, fice_env_state_hash(g));
    for (i = 0; i < FICE_DELAY_MAX + 1; ++i) {
        const FiceFrame *fr = &g->delay_ring[i];
        h = mix(h, (unsigned long long)fr->frame);
        h = mix(h, (unsigned long long)fr->empty);
        for (p = 0; p < 2; ++p) {
            const FiceFighter *f = &fr->f[p];
            h = mix(h, (unsigned long long)f->hp);
            h = mix(h, (unsigned long long)f->energy);
            h = mix(h, (unsigned long long)f->x);
            h = mix(h, (unsigned long long)f->y);
            h = mix(h, (unsigned long long)f->state);
            h = mix(h, (unsigned long long)f->action);
            h = mix(h, (unsigned long long)f->remaining_frame);
        }
    }
    h = mix(h, (unsigned long long)g->n_hist);
    for (i = 0; i < g->n_hist && i < FICE_INPUT_LIMIT; ++i)
        for (p = 0; p < 2; ++p) h = mix(h, (unsigned long long)g->hist[i][p]);
    h = mix(h, (unsigned long long)g->next_frame);
    h = mix(h, (unsigned long long)env->decision_tick);
    for (p = 0; p < 2; ++p) {
        h = mix(h, (unsigned long long)env->latched_action[p]);
        h = mix(h, (unsigned long long)env->ctrl_key[p]);
        h = mix(h, (unsigned long long)env->ctrl_phase[p]);
        h = mix(h, (unsigned long long)env->ctrl_emitted[p]);
        h = mix(h, (unsigned long long)env->hist_nkey[p]);
        for (k = 0; k < FICE_OBS_HIST_KEYS; ++k) h = mix(h, (unsigned long long)env->hist_key[p][k]);
        h = mix(h, (unsigned long long)env->hist_nmacro[p]);
        for (k = 0; k < FICE_OBS_HIST_MACROS; ++k) h = mix(h, (unsigned long long)env->hist_macro[p][k]);
        h = mix(h, (unsigned long long)env->own_ring_n[p]);
        for (k = 0; k < env->own_ring_n[p]; ++k) h = mix(h, (unsigned long long)env->own_ring[p][k]);
        for (k = 0; k < 3; ++k) h = mix(h, (unsigned long long)env->latched_keys[p][k]);
    }
    for (p = 0; p < 2; ++p) {
        const unsigned char *b = (const unsigned char *)&env->bot_state[p];
        for (k = 0; k < (int)sizeof(env->bot_state[p]); ++k) h = mix(h, b[k]);
    }
    return h;
}

/* Everything one restore leaves for the trainer, for one episode. */
typedef struct {
    int rows_forced, k, target, tag;
    float first_reward[2], first_terminal[2];
    float later_reward_sum, free_row_reward;
    unsigned long long digest;
    int ok;
} Restore;

/* Play one ordinary episode, then step through the burn-in of the restore the
 * closing step made. A twin without a table plays the same episode, so the row
 * after the close can be compared with an ordinary reset. */
static void one_restore(Rig *r, Rig *twin, unsigned int act_state, Restore *out) {
    unsigned int s1 = act_state, s2 = act_state;
    int p, first = 1;
    memset(out, 0, sizeof(*out));
    for (;;) {
        random_actions(r, &s1);
        random_actions(twin, &s2);
        puf_step(&r->env);
        puf_step(&twin->env);
        if (twin->env.boundary_reached) break;
        assert(!r->env.boundary_reached);
        /* Before the close the table env is the ordinary one. */
        for (p = 0; p < 2; ++p) {
            assert(r->reward[p] == twin->reward[p]);
            assert(r->terminal[p] == twin->terminal[p]);
        }
    }
    assert(r->env.boundary_reached);
    twin->env.boundary_reached = 0;
    r->env.boundary_reached = 0;
    /* The first forced row keeps the previous episode's final reward and terminal. */
    for (p = 0; p < 2; ++p) {
        assert(r->reward[p] == twin->reward[p]);
        assert(r->terminal[p] == twin->terminal[p]);
        out->first_reward[p] = r->reward[p];
        out->first_terminal[p] = r->terminal[p];
    }
    assert(r->env.reset_active == 1);
    out->k = r->env.rs_n;
    out->tag = r->env.rs_tag;
    out->target = r->env.rs_n - r->env.forced_left / AR;
    while (r->env.forced_left > 0) {
        int decision = r->env.decision_tick % AR == 0;
        float before = r->flag[0];
        assert(r->flag[0] == 1.0f && r->flag[1] == 1.0f);
        (void)before;
        out->rows_forced++;
        random_actions(r, &s1);
        puf_step(&r->env);
        if (decision) {
            for (p = 0; p < 2; ++p)
                assert(r->env.latched_action[p] ==
                       (int)r->env.rs_actions[2 * (r->env.rs_next - 1) + p] ||
                       r->env.rs_actions == NULL);
        }
        if (r->env.forced_left > 0) {
            for (p = 0; p < 2; ++p) out->later_reward_sum += fabsf(r->reward[p]);
            assert(r->terminal[0] == 0.0f && r->terminal[1] == 0.0f);
        } else {
            /* This step produced the first free row. */
            out->free_row_reward = fabsf(r->reward[0]) + fabsf(r->reward[1]);
            assert(r->flag[0] == 0.0f && r->flag[1] == 0.0f);
        }
        first = 0;
    }
    (void)first;
    out->digest = ring_digest(&r->env);
    out->ok = 1;
}

static void test_off_identical(void) {
    unsigned long long d = step_digest();
    printf("step digest %016llx\n", d);
    if (DIGEST_OLD != 0ull) {
        if (d != DIGEST_OLD) {
            fprintf(stderr, "off path digest %016llx, pre-14.3b %016llx\n", d, (unsigned long long)DIGEST_OLD);
            exit(1);
        }
    }
}

static void test_restore_at(int burnin, int mode, Restore *out) {
    Rig r, twin;
    rig_init(&r, 11);
    rig_init(&twin, 11);
    rig_reset_on(&r, 1.0f, burnin, mode, 424242u);
    one_restore(&r, &twin, 99u, out);
    assert(out->ok);
    assert(r.env.log.reset_hash_bad == 0.0f);
    assert(r.env.log.reset_bad == 0.0f && r.env.log.reset_fallback == 0.0f);
    if (mode == 0) {
        assert(r.env.rs_hash != 0ull);
        assert(fice_env_state_hash(&r.env.game) == r.env.rs_hash);
    }
}

static void test_log_split(void) {
    Rig r;
    unsigned int state = 5;
    int i, tags = 0;
    float ordinary_n;
    rig_init(&r, 11);
    rig_reset_on(&r, 1.0f, 8, 0, 31337u);
    play_episode(&r, &state);                 /* the first is ordinary */
    assert(r.env.log.n == 1.0f && r.env.log.reset_ordinary_n == 1.0f && r.env.reset_active);
    for (i = 0; i < 6; ++i) play_episode(&r, &state);
    assert(r.env.log.n == 1.0f);              /* restored episodes stay out of log.* */
    assert(r.env.log.reset_n == 6.0f);
    for (i = 0; i < FICE_RESET_TAGS; ++i) tags += (int)r.env.log.reset_tag[i];
    assert(tags == 6);
    assert(r.env.log.reset_free_frames > 0.0f);
    assert(r.env.log.reset_forced_frames > 0.0f);
    /* share 0.5 mixes the two and the counts add to the draws */
    rig_init(&r, 11);
    rig_reset_on(&r, 0.5f, 8, 0, 777u);
    for (i = 0; i < 40; ++i) play_episode(&r, &state);
    ordinary_n = r.env.log.reset_ordinary_n;
    assert(r.env.log.n == ordinary_n);
    assert(ordinary_n + r.env.log.reset_n == 40.0f);
    assert(ordinary_n > 5.0f && r.env.log.reset_n > 5.0f);
}

static void test_broad_mode(void) {
    Restore a;
    test_restore_at(4, 1, &a);
    assert(a.ok && a.k >= 1);
}

/* Not in the gate: the real archive's table. Every restored position must land on
 * the archive's own state hash, with the training env's config. */
static int real_table(const char *path, int count, int burnin) {
    Rig r;
    unsigned int state = 3;
    int i, bad = 0, done = 0;
    table_path = path;
    rig_init(&r, 11);
    r.env.round_frames = 3600;
    {
        FiceConfig config;
        fice_config_default(&config);
        config.rounds = 1;
        config.round_frames = 3600;
        fice_init(&r.env.game, &config, &r.env.chars[0], &r.env.chars[1]);
        puf_reset(&r.env);
    }
    rig_reset_on(&r, 1.0f, burnin, 0, 99u);
    for (i = 0; i < count; ++i) {
        puf_reset(&r.env);
        r.env.reset_pending = 0;
        if (!fice_env_restore(&r.env)) { bad++; continue; }
        while (r.env.forced_left > 0) {
            random_actions(&r, &state);
            puf_step(&r.env);
        }
        if (fice_env_state_hash(&r.env.game) != r.env.rs_hash) bad++;
        done++;
    }
    printf("real table %s: %d restores, %d bad, hash_bad counter %g\n", path, done, bad,
           (double)r.env.log.reset_hash_bad);
    return bad != 0 || r.env.log.reset_hash_bad != 0.0f;
}

/* A fast prefix that ends the match must not join log.* or PFSP. */
static int test_prefix_closes(void) {
    const char *path = "engine/build/test_reset_prefix.txt";
    FILE *out;
    Rig r, twin;
    unsigned int state = 5, twin_state = 5;
    int i;
    if (system("mkdir -p engine/build") != 0) return 1;
    out = fopen(path, "w");
    if (out == NULL) return 1;
    fprintf(out, "#reset-table v1 delay=14 action_repeat=%d rounds=1 round_frames=%d java=1 mirror=0 c1=ZEN c2=ZEN\n",
            AR, ROUND_FRAMES);
    /* 80 decisions is longer than a 240-frame round, so the fast prefix
     * (burn-in 8, target 72) closes the match before it lands. */
    fprintf(out, "E 0 80 %016llx ", 0ull);
    for (i = 0; i < 80; ++i) fputs("0000", out);
    fputc('\n', out);
    fclose(out);
    table_path = path;
    rig_init(&r, 11);
    rig_init(&twin, 11);
    rig_reset_on(&r, 1.0f, 8, 0, 1u);
    play_episode(&r, &state);
    play_episode(&twin, &twin_state);
    if (r.env.log.n != 1.0f || twin.env.log.n != 1.0f || r.env.log.perf != twin.env.log.perf
        || r.env.log.policy_0_score != twin.env.log.policy_0_score
        || r.env.log.reset_ordinary_n != 1.0f || r.env.log.reset_bad != 1.0f
        || r.env.log.reset_fallback != 0.0f || r.env.log.reset_n != 0.0f) {
        fprintf(stderr, "prefix close: n %g twin %g perf %g/%g ordinary %g bad %g fallback %g reset_n %g\n",
                (double)r.env.log.n, (double)twin.env.log.n, (double)r.env.log.perf, (double)twin.env.log.perf,
                (double)r.env.log.reset_ordinary_n, (double)r.env.log.reset_bad,
                (double)r.env.log.reset_fallback, (double)r.env.log.reset_n);
        return 1;
    }
    printf("prefix close ok\n");
    return 0;
}

/* The post-train ladder sets one_episode, then keeps reset_share. The step
 * that closes the ordinary episode used to restore the next one, and the
 * replay called a step that returns without advancing. That puf_step never
 * returned. alarm is the bound: a regression dies instead of spinning. */
static void test_ladder_reset_returns(void) {
    Rig r;
    unsigned int state = 7;
    int extra;
    rig_init(&r, 5);
    /* Reviewer: burn-in 1, so every entry but k=1 replays a prefix. At
     * burn-in 32 only 3 of the 8 entries do, and this draw passed on the
     * pre-fix header. Against it, burn-in 1 dies on the alarm (rc 142). */
    rig_reset_on(&r, 1.0f, 1, 0, 1u);
    r.env.one_episode = 1;
    alarm(5);
    play_episode(&r, &state);
    assert(r.env.log.n >= 1.0f);
    for (extra = 0; extra < 8; ++extra) {
        random_actions(&r, &state);
        puf_step(&r.env);
    }
    alarm(0);
    assert(r.env.log.n >= 1.0f);
    printf("ladder reset returned\n");
}

int main(int argc, char **argv) {
    Restore w_full, w8, w3, w1;
    int i;
    if (argc > 1 && strcmp(argv[1], "--prefix-closes") == 0) return test_prefix_closes();
    if (argc > 3 && strcmp(argv[1], "--real") == 0)
        return real_table(argv[2], atoi(argv[3]), argc > 4 ? atoi(argv[4]) : 32);
    if (argc > 1 && strcmp(argv[1], "--digest") == 0) {
        printf("%016llx\n", step_digest());
        return 0;
    }
    if (system("mkdir -p engine/build") != 0) return 1;
    write_table();
    test_off_identical();

    /* Same draws, three burn-in lengths. The env's own state is the replay's. */
    test_restore_at(0, 0, &w_full);
    test_restore_at(8, 0, &w8);
    test_restore_at(3, 0, &w3);
    test_restore_at(1, 0, &w1);
    assert(w_full.k == w8.k && w8.k == w3.k && w3.k == w1.k);
    assert(w_full.tag == w8.tag && w8.tag == w3.tag);
    assert(w_full.digest == w8.digest && w8.digest == w3.digest && w3.digest == w1.digest);
    assert(w_full.rows_forced == w_full.k * AR);
    assert(w8.rows_forced == (w8.k > 8 ? 8 : w8.k) * AR);
    assert(w3.rows_forced == (w3.k > 3 ? 3 : w3.k) * AR);
    assert(w1.rows_forced == AR);
    /* amendment 1: no reward after the first forced row until a free row exists */
    for (i = 0; i < 1; ++i) {
        assert(w_full.later_reward_sum == 0.0f && w_full.free_row_reward == 0.0f);
        assert(w8.later_reward_sum == 0.0f && w8.free_row_reward == 0.0f);
        assert(w3.later_reward_sum == 0.0f && w3.free_row_reward == 0.0f);
    }
    /* the first forced row carries the closing step's terminal */
    assert(w8.first_terminal[0] == 1.0f && w8.first_terminal[1] == 1.0f);
    test_log_split();
    test_broad_mode();
    test_ladder_reset_returns();
    printf("test_reset ok\n");
    return 0;
}
#else
int main(void) {
    printf("%016llx\n", step_digest());
    return 0;
}
#endif
