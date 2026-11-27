/* Task 12.1. The training hook against a standalone FiceSearch, a second
 * copy in libfice.so, shared weights, threads 1 versus 4, and a failure
 * that must not keep the trainer action. */
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fice.h"
#include "fice_policy.h"
#include "fice_search_impl.h"

enum { RUN_SEED = 0xC0FFEEU, ENV_ID = 7, PARITY_CAP = 700, LEAD = 1 };

static const char *CHARS = "third_party/FightingICE7.1/data/characters";
static const char *BIN = "engine/build/frozen_tiny.bin";
static const char *JSON = "engine/build/frozen_tiny.json";

static int write_tiny(void) {
    int hidden = 8, layers = 1, i;
    int count = fice_policy_weight_count(fice_obs_width(fice_obs_spec_version()), hidden, layers, 0);
    FILE *bin = fopen(BIN, "wb");
    FILE *json;
    if (bin == NULL) return -1;
    for (i = 0; i < count; ++i) {
        float v = (i % 5 == 0) ? 0.02f : 0.0f;
        if (fwrite(&v, sizeof(v), 1, bin) != 1) {
            fclose(bin);
            return -1;
        }
    }
    fclose(bin);
    json = fopen(JSON, "w");
    if (json == NULL) return -1;
    fprintf(json,
            "{\n  \"obs_size\": %d,\n  \"hidden_size\": %d,\n  \"num_layers\": %d,\n"
            "  \"act_sizes\": [\n    %d\n  ],\n  \"obs_spec\": %d,\n  \"abi\": %d,\n"
            "  \"sampling\": \"sample\",\n  \"run_id\": \"frozen-search\",\n"
            "  \"global_step\": 0,\n  \"commit\": \"test\"\n}\n",
            fice_obs_width(fice_obs_spec_version()), hidden, layers, FICE_NUM_ISSUABLE,
            fice_obs_spec_version(), fice_abi_version());
    fclose(json);
    return 0;
}

static void install_ops(void) {
    fice_frozen_ops.create = fice_search_create_shared;
    fice_frozen_ops.set_clock = fice_search_set_clock;
    fice_frozen_ops.set_match = fice_search_set_match;
    fice_frozen_ops.set_lead = fice_search_set_lead;
    fice_frozen_ops.set_lead_inline = fice_search_set_lead_inline;
    fice_frozen_ops.prepare = fice_search_prepare;
    fice_frozen_ops.set_episode = fice_search_set_episode;
    fice_frozen_ops.round_reset = fice_search_round_reset;
    fice_frozen_ops.observe = fice_search_observe;
    fice_frozen_ops.begin = fice_search_begin;
    fice_frozen_ops.decide = fice_search_decide;
    fice_frozen_ops.last_kind = fice_search_last_kind;
    fice_frozen_ops.last_ms = fice_search_last_ms;
    fice_frozen_ops.free_search = fice_search_free;
    fice_frozen_ops.honest_misses = fice_search_honest_misses;
}

static int setup_env(Env *env, float obs[2][FICE_OBS_SIZE], float action[2], float reward[2],
                     float terminal[2], unsigned char mask[2][FICE_NUM_MACROS], int rounds,
                     int round_frames, int delay) {
    FiceConfig config;
    char error[256];
    int player;
    memset(env, 0, sizeof(*env));
    memset(obs, 0, 2 * FICE_OBS_SIZE * sizeof(float));
    memset(action, 0, 2 * sizeof(float));
    memset(reward, 0, 2 * sizeof(float));
    memset(terminal, 0, 2 * sizeof(float));
    memset(mask, 0, 2 * FICE_NUM_ISSUABLE);
    for (player = 0; player < 2; ++player) {
        env->agents[player].observations = obs[player];
        env->agents[player].actions = &action[player];
        env->agents[player].rewards = &reward[player];
        env->agents[player].terminals = &terminal[player];
        env->agents[player].action_mask = mask[player];
    }
    env->num_agents = 2;
    env->bot_seat = -1;
    env->rounds = rounds;
    env->round_frames = round_frames;
    env->delay = delay;
    env->action_repeat = 4;
    env->java_round_start = 1;
    env->hp_shaping = 0.0f;
    env->rng = 1;
    if (fice_load_char(CHARS, "ZEN", &env->chars[0], error, (int)sizeof(error)) != 0) return -1;
    if (fice_load_char(CHARS, "ZEN", &env->chars[1], error, (int)sizeof(error)) != 0) return -1;
    fice_config_default(&config);
    config.rounds = rounds;
    config.round_frames = round_frames;
    fice_init(&env->game, &config, &env->chars[0], &env->chars[1]);
    puf_reset(env);
    return 0;
}

static FiceSearch *open_private(int seat, int delay, int rounds, int round_frames, int threads,
                                unsigned int seed, int episode, int lead_inline) {
    FiceSearch *s = fice_search_create(BIN, CHARS, "ZEN", "ZEN", seat, 3, 4, 16, 4, threads, seed);
    if (s == NULL) return NULL;
    if (fice_search_set_clock(s, delay, 4) != 0) return NULL;
    fice_search_set_match(s, rounds, round_frames);
    fice_search_set_lead(s, LEAD);
    fice_search_set_lead_inline(s, lead_inline);
    if (fice_search_prepare(s) != 0) return NULL;
    if (fice_search_set_episode(s, episode, seed) != 0) return NULL;
    return s;
}

/* match_end is the step that closed the match. The log is not the signal:
 * the trainer zeroes it, and boundary_reached stays set. */
static void sync_search(FiceSearch *s, const Env *env, int *episode, int match_end) {
    unsigned int seed;
    if (match_end) {
        *episode += 1;
        seed = fice_frozen_search_seed(RUN_SEED, ENV_ID, (unsigned)*episode);
        fice_search_set_episode(s, *episode, seed);
        return;
    }
    if (env->round_boundary_reached) fice_search_round_reset(s);
}

static int external_before(FiceSearch *s, Env *env, int seat) {
    unsigned char wire[512];
    int wire_len = fice_wire_size();
    int repeat = env->action_repeat;
    int at = repeat > 0 ? env->decision_tick % repeat : 0;
    const FiceFrame *view = fice_env_view(env);
    FiceCtrl ctrl = fice_env_ctrl(env, seat);
    int own = ctrl.valid ? (int)ctrl.key : 0;
    if (wire_len > (int)sizeof(wire)) return -1;
    if (fice_wire_from_frame(view, seat, wire, wire_len) != 0) return -1;
    if (fice_search_observe(s, wire, wire_len, own, &ctrl) != 0) return -1;
    if (LEAD > 0 && repeat > 0 && at != 0 && at == (repeat - LEAD) % repeat) {
        if (fice_search_begin(s) != 0) return -1;
    }
    if (at == 0 && repeat > 0) {
        int action = 0;
        if (fice_search_decide(s, env->masks[seat], &action) < 0) return -1;
        env->agents[seat].actions[0] = (float)action;
    }
    return 0;
}

static int same_bytes(const char *what, int frame, const void *a, const void *b, size_t n) {
    if (memcmp(a, b, n) == 0) return 0;
    fprintf(stderr, "frozen search: %s differs at frame %d\n", what, frame);
    return -1;
}

typedef struct {
    unsigned char wire[512];
    int wire_len;
    FiceCtrl ctrl;
    unsigned char mask[FICE_NUM_MACROS];
    int decision;
    int lead_at;
    int action;
    int boundary;
    int round_boundary;
    unsigned int rng;
    int episode_after;
} Rec;

static Rec recs[PARITY_CAP];
static int nrecs;

static int parity(FicePolicy *owner, int seat, int delay, int record) {
    Env hook, twin;
    float hobs[2][FICE_OBS_SIZE], tobs[2][FICE_OBS_SIZE];
    float haction[2], taction[2], hreward[2], treward[2], hterm[2], tterm[2];
    unsigned char hmask[2][FICE_NUM_MACROS], tmask[2][FICE_NUM_MACROS];
    FiceSearch *stand, *fresh = NULL;
    unsigned int seed = fice_frozen_search_seed(RUN_SEED, ENV_ID, 0);
    int frame, learner = 1 - seat, decisions = 0, episode = 0, fresh_ep = -1;
    int saw_round = 0, saw_episode = 0, rounds = 2, round_frames = 32;
    if (record) nrecs = 0;
    if (setup_env(&hook, hobs, haction, hreward, hterm, hmask, rounds, round_frames, delay) != 0)
        return -1;
    if (setup_env(&twin, tobs, taction, treward, tterm, tmask, rounds, round_frames, delay) != 0)
        return -1;
    if (puf_set_frozen_search(&hook, seat, owner, CHARS, "ZEN", "ZEN", 3, 4, 16, 4, LEAD,
                              RUN_SEED, ENV_ID) != 0)
        return -1;
    if (fice_search_diag_enable(hook.frozen_search, 1) != 0) return -1;
    stand = open_private(seat, delay, rounds, round_frames, 1, seed, 0, 1);
    if (stand == NULL) return -1;
    if (fice_search_diag_enable(stand, 1) != 0) return -1;
    for (frame = 0; frame < PARITY_CAP && episode < 5; ++frame) {
        int repeat = hook.action_repeat;
        int at = repeat > 0 ? hook.decision_tick % repeat : 0;
        int decision = repeat > 0 && at == 0;
        int episodes_before = (int)hook.log.n;
        int ended = 0;
        unsigned char wire[512];
        int wire_len = fice_wire_size();
        FiceCtrl ctrl;
        if (decision) {
            int want = decisions % 5;
            if (!hmask[learner][want]) want = 0;
            haction[learner] = (float)want;
            taction[learner] = (float)want;
            haction[seat] = 7.0f;
            taction[seat] = 7.0f;
            decisions++;
        }
        if (frame == 20 && episode == 0) {
            hook.game.s.f[0].hp = 0;
            hook.game.s.f[1].hp = 0;
            twin.game.s.f[0].hp = 0;
            twin.game.s.f[1].hp = 0;
        }
        if (same_bytes("obs", frame, hobs, tobs, sizeof(hobs)) != 0) return -1;
        if (same_bytes("mask", frame, hmask, tmask, sizeof(hmask)) != 0) return -1;
        if (hook.decision_tick != twin.decision_tick || hook.tick != twin.tick) {
            fprintf(stderr, "frozen search: clock differs at frame %d\n", frame);
            return -1;
        }
        ctrl = fice_env_ctrl(&hook, seat);
        if (record && nrecs < PARITY_CAP && wire_len <= (int)sizeof(wire)) {
            Rec *r = &recs[nrecs];
            memset(r, 0, sizeof(*r));
            fice_wire_from_frame(fice_env_view(&hook), seat, r->wire, wire_len);
            r->wire_len = wire_len;
            r->ctrl = ctrl;
            memcpy(r->mask, hmask[seat], FICE_NUM_ISSUABLE);
            r->decision = decision;
            r->lead_at = LEAD > 0 && repeat > 0 && at != 0 && at == (repeat - LEAD) % repeat;
        }
        if (external_before(stand, &twin, seat) != 0) {
            fprintf(stderr, "frozen search: standalone failed at frame %d\n", frame);
            return -1;
        }
        if (fresh != NULL && external_before(fresh, &twin, seat) != 0) return -1;
        puf_step(&hook);
        puf_step(&twin);
        if (same_bytes("obs after", frame, hobs, tobs, sizeof(hobs)) != 0) return -1;
        if (same_bytes("mask after", frame, hmask, tmask, sizeof(hmask)) != 0) return -1;
        if (same_bytes("reward", frame, hreward, treward, sizeof(hreward)) != 0) return -1;
        if (same_bytes("terminal", frame, hterm, tterm, sizeof(hterm)) != 0) return -1;
        if (hook.latched_action[0] != twin.latched_action[0]
            || hook.latched_action[1] != twin.latched_action[1]
            || hook.ctrl_key[0] != twin.ctrl_key[0] || hook.ctrl_key[1] != twin.ctrl_key[1]
            || hook.boundary_reached != twin.boundary_reached
            || hook.round_boundary_reached != twin.round_boundary_reached) {
            fprintf(stderr, "frozen search: step result differs at frame %d\n", frame);
            return -1;
        }
        if (decision && hook.latched_action[seat] == 7
            && !hmask[seat][7]) {
            fprintf(stderr, "frozen search: kept the sentinel at frame %d\n", frame);
            return -1;
        }
        ended = (int)hook.log.n > episodes_before;
        sync_search(stand, &twin, &episode, ended);
        if (fresh != NULL) sync_search(fresh, &twin, &fresh_ep, ended);
        if (hook.frozen_episode != episode) {
            fprintf(stderr, "frozen search: missed episode at frame %d\n", frame);
            return -1;
        }
        if (fice_search_policy_rng(hook.frozen_search) != fice_search_policy_rng(stand)
            || fice_search_honest_misses(hook.frozen_search) != fice_search_honest_misses(stand)) {
            fprintf(stderr, "frozen search: search state differs at frame %d\n", frame);
            return -1;
        }
        if (decision && !hook.boundary_reached && !hook.round_boundary_reached) {
            FiceSearchDiag a, b;
            if (fice_search_diag_get(hook.frozen_search, &a, sizeof(a)) != 0
                || fice_search_diag_get(stand, &b, sizeof(b)) != 0
                || memcmp(&a, &b, sizeof(a)) != 0) {
                fprintf(stderr, "frozen search: diag differs at frame %d\n", frame);
                return -1;
            }
        }
        if (fresh != NULL && decision
            && hook.latched_action[seat] != twin.latched_action[seat])
            return -1;
        if (hook.round_boundary_reached) saw_round = 1;
        if (ended) {
            saw_episode = 1;
            if (fresh != NULL) {
                fice_search_free(fresh);
                fresh = NULL;
            }
            if (episode == 1) {
                unsigned int next = fice_frozen_search_seed(RUN_SEED, ENV_ID, 1);
                fresh = open_private(seat, delay, rounds, round_frames, 1, next, 1, 1);
                if (fresh == NULL) return -1;
                fresh_ep = 1;
            }
            memset(&hook.log, 0, sizeof(hook.log));
            memset(&twin.log, 0, sizeof(twin.log));
        }
        if (record && nrecs < PARITY_CAP) {
            Rec *r = &recs[nrecs++];
            r->action = hook.latched_action[seat];
            r->boundary = hook.boundary_reached;
            r->round_boundary = hook.round_boundary_reached;
            r->rng = fice_search_policy_rng(hook.frozen_search);
            r->episode_after = episode;
        }
    }
    if (episode < 5 || !saw_round || !saw_episode) {
        fprintf(stderr, "frozen search: seat %d delay %d finished at episode %d\n",
                seat, delay, episode);
        return -1;
    }
    if (hook.frozen_stats->fail != 0
        || (hook.frozen_stats->eligible > 0
            && hook.frozen_stats->served != hook.frozen_stats->eligible)
        || hook.frozen_stats->warmup < 1) {
        fprintf(stderr, "frozen search: counters fail %lld served %lld eligible %lld warmup %lld\n",
                hook.frozen_stats->fail, hook.frozen_stats->served, hook.frozen_stats->eligible,
                hook.frozen_stats->warmup);
        return -1;
    }
    fice_search_free(stand);
    fice_search_free(fresh);
    puf_close(&hook);
    puf_close(&twin);
    printf("frozen_search parity seat %d delay %d\n", seat, delay);
    return 0;
}

static int replay_so(int seat, int delay) {
    void *lib;
    FiceSearch *(*create)(const char *, const char *, const char *, const char *,
                          int, int, int, int, int, int, unsigned int);
    int (*set_clock)(FiceSearch *, int, int);
    void (*set_match)(FiceSearch *, int, int);
    void (*set_lead)(FiceSearch *, int);
    void (*set_inline)(FiceSearch *, int);
    int (*set_episode)(FiceSearch *, int, unsigned int);
    int (*observe)(FiceSearch *, const void *, int, int, const void *);
    int (*begin)(FiceSearch *);
    int (*decide)(FiceSearch *, const unsigned char *, int *);
    void (*round_reset)(FiceSearch *);
    void (*free_search)(FiceSearch *);
    unsigned int (*policy_rng)(const FiceSearch *);
    FiceSearch *s;
    unsigned int seed = fice_frozen_search_seed(RUN_SEED, ENV_ID, 0);
    int i, episode = 0;
    lib = dlopen("engine/build/libfice.so", RTLD_NOW);
    if (lib == NULL) {
        fprintf(stderr, "frozen search: dlopen %s\n", dlerror());
        return -1;
    }
    create = dlsym(lib, "fice_search_create");
    set_clock = dlsym(lib, "fice_search_set_clock");
    set_match = dlsym(lib, "fice_search_set_match");
    set_lead = dlsym(lib, "fice_search_set_lead");
    set_inline = dlsym(lib, "fice_search_set_lead_inline");
    set_episode = dlsym(lib, "fice_search_set_episode");
    observe = dlsym(lib, "fice_search_observe");
    begin = dlsym(lib, "fice_search_begin");
    decide = dlsym(lib, "fice_search_decide");
    round_reset = dlsym(lib, "fice_search_round_reset");
    free_search = dlsym(lib, "fice_search_free");
    policy_rng = dlsym(lib, "fice_search_policy_rng");
    if (create == NULL || set_clock == NULL || set_episode == NULL || observe == NULL
        || decide == NULL || policy_rng == NULL || set_inline == NULL) {
        fprintf(stderr, "frozen search: libfice.so is missing a search symbol\n");
        dlclose(lib);
        return -1;
    }
    s = create(BIN, CHARS, "ZEN", "ZEN", seat, 3, 4, 16, 4, 1, seed);
    if (s == NULL || set_clock(s, delay, 4) != 0) return -1;
    set_match(s, 2, 32);
    set_lead(s, LEAD);
    set_inline(s, 1);
    if (set_episode(s, 0, seed) != 0) return -1;
    for (i = 0; i < nrecs; ++i) {
        Rec *r = &recs[i];
        int own = r->ctrl.valid ? (int)r->ctrl.key : 0;
        int action = 0;
        if (observe(s, r->wire, r->wire_len, own, &r->ctrl) != 0) return -1;
        if (r->lead_at && begin(s) != 0) return -1;
        if (r->decision) {
            if (decide(s, r->mask, &action) < 0) return -1;
            if (action != r->action) {
                fprintf(stderr, "frozen search: .so action %d hook %d at rec %d\n",
                        action, r->action, i);
                return -1;
            }
        }
        if (r->episode_after > episode) {
            episode = r->episode_after;
            if (set_episode(s, episode, fice_frozen_search_seed(RUN_SEED, ENV_ID, episode)) != 0)
                return -1;
        } else if (r->round_boundary) {
            round_reset(s);
        }
        if (policy_rng(s) != r->rng) {
            fprintf(stderr, "frozen search: .so rng differs at rec %d\n", i);
            return -1;
        }
    }
    free_search(s);
    dlclose(lib);
    printf("frozen_search so replay %d frames\n", nrecs);
    return 0;
}

static int drive(int threads, int *actions, int cap, int *n_out, int *saw_round) {
    Env env;
    float obs[2][FICE_OBS_SIZE], action[2], reward[2], terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS];
    FiceSearch *s;
    unsigned int seed = fice_frozen_search_seed(RUN_SEED, ENV_ID, 0);
    int frame, n = 0, episode = 0;
    *saw_round = 0;
    if (setup_env(&env, obs, action, reward, terminal, mask, 80, 64, 14) != 0) return -1;
    s = fice_search_create(BIN, CHARS, "ZEN", "ZEN", 1, 3, 4, 16, 4, threads, seed);
    if (s == NULL) return -1;
    if (fice_search_set_clock(s, 14, 4) != 0) return -1;
    fice_search_set_match(s, 80, 64);
    fice_search_set_lead(s, LEAD);
    fice_search_set_lead_inline(s, 0);
    if (fice_search_prepare(s) != 0) return -1;
    if (fice_search_set_episode(s, 0, seed) != 0) return -1;
    for (frame = 0; frame < 8000 && n < cap; ++frame) {
        int at = env.decision_tick % env.action_repeat;
        int ended;
        action[0] = 0.0f;
        action[1] = 0.0f;
        if (external_before(s, &env, 1) != 0) return -1;
        puf_step(&env);
        if (at == 0 && fice_search_last_kind(s) == FICE_SEARCH_KIND_ROLLOUT && n < cap)
            actions[n++] = env.latched_action[1];
        if (env.round_boundary_reached) *saw_round = 1;
        ended = env.boundary_reached && (int)env.log.n > episode;
        sync_search(s, &env, &episode, ended);
    }
    fice_search_free(s);
    puf_close(&env);
    *n_out = n;
    if (n < cap || !*saw_round) {
        fprintf(stderr, "frozen search: thread replay got %d rollout decisions, round %d\n",
                n, *saw_round);
        return -1;
    }
    return 0;
}

static int thread_report(void) {
    static int a[1000], b[1000];
    int na = 0, nb = 0, i, diff = 0, saw_a = 0, saw_b = 0;
    if (drive(1, a, 1000, &na, &saw_a) != 0 || drive(4, b, 1000, &nb, &saw_b) != 0) return -1;
    if (na != nb) diff = na > nb ? na : nb;
    else {
        for (i = 0; i < na; ++i)
            if (a[i] != b[i]) diff++;
    }
    printf("frozen_search threads 1 vs 4 disagreements %d of %d\n", diff, na);
    return 0;
}

static int shared_weights(FicePolicy *owner) {
    Env a, b;
    float aobs[2][FICE_OBS_SIZE], bobs[2][FICE_OBS_SIZE];
    float aaction[2], baction[2], areward[2], breward[2], aterm[2], bterm[2];
    unsigned char amask[2][FICE_NUM_MACROS], bmask[2][FICE_NUM_MACROS];
    FiceSearch *priv;
    unsigned int seed = fice_frozen_search_seed(RUN_SEED, 1, 0);
    const void *buf;
    int frame;
    if (setup_env(&a, aobs, aaction, areward, aterm, amask, 1, 40, 14) != 0) return -1;
    if (setup_env(&b, bobs, baction, breward, bterm, bmask, 1, 40, 14) != 0) return -1;
    if (puf_set_frozen_search(&a, 1, owner, CHARS, "ZEN", "ZEN", 3, 4, 16, 4, LEAD,
                              RUN_SEED, 1) != 0)
        return -1;
    if (puf_set_frozen_search(&b, 1, owner, CHARS, "ZEN", "ZEN", 3, 4, 16, 4, LEAD,
                              RUN_SEED, 1) != 0)
        return -1;
    buf = fice_policy_weight_buf(owner);
    if (buf == NULL || buf != fice_policy_weight_buf(a.frozen_search->live)
        || buf != fice_policy_weight_buf(a.frozen_search->roll_self)
        || buf != fice_policy_weight_buf(a.frozen_search->roll_opp)
        || buf != fice_policy_weight_buf(b.frozen_search->belief)
        || a.frozen_search->workers == NULL
        || buf != fice_policy_weight_buf(a.frozen_search->workers[0].policy)) {
        fprintf(stderr, "frozen search: shares do not alias the owner weights\n");
        return -1;
    }
    if (puf_set_frozen_search(&b, -1, NULL, NULL, NULL, NULL, 0, 0, 0, 0, 0, 0, 0) != 0)
        return -1;
    priv = open_private(1, 14, 1, 40, 1, seed, 0, 1);
    if (priv == NULL || fice_policy_weight_buf(priv->live) == buf) {
        fprintf(stderr, "frozen search: private load aliases the owner\n");
        return -1;
    }
    printf("frozen_search_private_bytes %zu\n", fice_search_private_bytes(a.frozen_search));
    for (frame = 0; frame < 16; ++frame) {
        aaction[0] = baction[0] = 0.0f;
        aaction[1] = baction[1] = 7.0f;
        if (external_before(priv, &b, 1) != 0) return -1;
        puf_step(&a);
        puf_step(&b);
        if (a.latched_action[1] != b.latched_action[1]) {
            fprintf(stderr, "frozen search: shared envs differ at frame %d\n", frame);
            return -1;
        }
    }
    fice_search_free(priv);
    puf_close(&a);
    puf_close(&b);
    printf("frozen_search shared weights\n");
    return 0;
}

typedef struct {
    Env *env;
    int frames;
    int actions[32];
    int n;
} StepJob;

static void *step_job(void *arg) {
    StepJob *job = arg;
    int i;
    for (i = 0; i < job->frames; ++i) {
        int at = job->env->decision_tick % job->env->action_repeat;
        job->env->agents[0].actions[0] = 0.0f;
        job->env->agents[1].actions[0] = 0.0f;
        puf_step(job->env);
        if (at == 0 && job->n < 32) job->actions[job->n++] = job->env->latched_action[1];
    }
    return NULL;
}

static void *close_job(void *);

static int concurrent(FicePolicy *owner) {
    Env live[2], serial;
    float lobs[2][2][FICE_OBS_SIZE], sobs[2][FICE_OBS_SIZE];
    float laction[2][2], saction[2], lreward[2][2], sreward[2], lterm[2][2], sterm[2];
    unsigned char lmask[2][2][FICE_NUM_MACROS], smask[2][FICE_NUM_MACROS];
    StepJob jobs[2];
    pthread_t threads[2];
    int e, frame;
    for (e = 0; e < 2; ++e) {
        if (setup_env(&live[e], lobs[e], laction[e], lreward[e], lterm[e], lmask[e],
                      1, 40, 14) != 0)
            return -1;
        if (puf_set_frozen_search(&live[e], 1, owner, CHARS, "ZEN", "ZEN", 3, 4, 16, 4, LEAD,
                                  RUN_SEED, 10 + e) != 0)
            return -1;
        jobs[e].env = &live[e];
        jobs[e].frames = 12;
        jobs[e].n = 0;
    }
    if (pthread_create(&threads[0], NULL, step_job, &jobs[0]) != 0) return -1;
    if (pthread_create(&threads[1], NULL, step_job, &jobs[1]) != 0) return -1;
    pthread_join(threads[0], NULL);
    pthread_join(threads[1], NULL);
    for (e = 0; e < 2; ++e) {
        FiceSearch *priv;
        unsigned int seed = fice_frozen_search_seed(RUN_SEED, 10 + e, 0);
        int n = 0;
        if (setup_env(&serial, sobs, saction, sreward, sterm, smask, 1, 40, 14) != 0) return -1;
        priv = open_private(1, 14, 1, 40, 1, seed, 0, 1);
        if (priv == NULL) return -1;
        for (frame = 0; frame < 12; ++frame) {
            int at = serial.decision_tick % serial.action_repeat;
            saction[0] = saction[1] = 0.0f;
            if (external_before(priv, &serial, 1) != 0) return -1;
            puf_step(&serial);
            if (at == 0) {
                if (n >= jobs[e].n || serial.latched_action[1] != jobs[e].actions[n]) {
                    fprintf(stderr, "frozen search: concurrent env %d differs\n", e);
                    return -1;
                }
                n++;
            }
        }
        fice_search_free(priv);
        puf_close(&serial);
    }
    if (pthread_create(&threads[0], NULL, close_job, &live[0]) != 0) return -1;
    if (pthread_create(&threads[1], NULL, close_job, &live[1]) != 0) return -1;
    pthread_join(threads[0], NULL);
    pthread_join(threads[1], NULL);
    printf("frozen_search concurrent\n");
    return 0;
}

static void *close_job(void *arg) {
    puf_close(arg);
    return NULL;
}

static int fail_decide(FiceSearch *s, const unsigned char *mask, int *action) {
    (void)s;
    (void)mask;
    (void)action;
    return -1;
}

static int fallbacks(FicePolicy *owner) {
    Env env;
    float obs[2][FICE_OBS_SIZE], action[2], reward[2], terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS];
    int (*saved)(FiceSearch *, const unsigned char *, int *);
    int frame, locked_before, fail_before;
    unsigned int tick_after;
    int episode_after;
    if (setup_env(&env, obs, action, reward, terminal, mask, 1, 80, 8) != 0) return -1;
    if (puf_set_frozen_search(&env, 1, owner, CHARS, "ZEN", "ZEN", 3, 4, 16, 4, LEAD,
                              RUN_SEED, ENV_ID) != 0)
        return -1;
    action[0] = 0.0f;
    action[1] = 7.0f;
    puf_step(&env);
    if (env.frozen_stats->warmup < 1 || env.frozen_stats->fail != 0) {
        fprintf(stderr, "frozen search: first decision was not a warm-up\n");
        return -1;
    }
    for (frame = 1; frame < 40; ++frame) {
        int at = env.decision_tick % env.action_repeat;
        if (at == 0 && env.decision_tick >= env.delay) break;
        action[0] = 0.0f;
        action[1] = 0.0f;
        puf_step(&env);
    }
    if (env.decision_tick % env.action_repeat != 0) return -1;
    memset(env.masks[1], 0, FICE_NUM_ISSUABLE);
    env.masks[1][1] = 1;
    if (env.agents[1].action_mask) {
        memset(env.agents[1].action_mask, 0, FICE_NUM_ISSUABLE);
        env.agents[1].action_mask[1] = 1;
    }
    action[1] = 7.0f;
    locked_before = (int)env.frozen_stats->locked;
    fail_before = (int)env.frozen_stats->fail;
    puf_step(&env);
    if (env.latched_action[1] != 1 || env.frozen_stats->locked != locked_before + 1
        || env.frozen_stats->fail != fail_before) {
        fprintf(stderr, "frozen search: locked tick latched %d\n", env.latched_action[1]);
        return -1;
    }
    saved = fice_frozen_ops.decide;
    fice_frozen_ops.decide = fail_decide;
    for (frame = 0; frame < 8; ++frame) {
        int at = env.decision_tick % env.action_repeat;
        action[0] = 0.0f;
        action[1] = 7.0f;
        if (at == 0) break;
        puf_step(&env);
    }
    fail_before = (int)env.frozen_stats->fail;
    action[1] = 7.0f;
    puf_step(&env);
    fice_frozen_ops.decide = saved;
    if (env.latched_action[1] != 0 || env.frozen_stats->fail != fail_before + 1) {
        fprintf(stderr, "frozen search: API failure latched %d\n", env.latched_action[1]);
        return -1;
    }
    env.one_episode = 1;
    for (frame = 0; frame < 200 && env.log.n < 1.0f; ++frame) {
        action[0] = action[1] = 0.0f;
        puf_step(&env);
    }
    if (env.log.n < 1.0f) return -1;
    tick_after = (unsigned)env.frozen_search->tick;
    episode_after = env.frozen_episode;
    for (frame = 0; frame < 5; ++frame) {
        action[0] = action[1] = 0.0f;
        puf_step(&env);
    }
    if (env.frozen_search->tick != (int)tick_after || env.frozen_episode != episode_after) {
        fprintf(stderr, "frozen search: a finished episode kept stepping the search\n");
        return -1;
    }
    puf_close(&env);
    printf("frozen_search fallbacks\n");
    return 0;
}

static int seat_swap(FicePolicy *owner) {
    Env hook, twin;
    float hobs[2][FICE_OBS_SIZE], tobs[2][FICE_OBS_SIZE];
    float haction[2], taction[2], hreward[2], treward[2], hterm[2], tterm[2];
    unsigned char hmask[2][FICE_NUM_MACROS], tmask[2][FICE_NUM_MACROS];
    FiceSearch *stand;
    unsigned int seed = fice_frozen_search_seed(RUN_SEED, ENV_ID, 0);
    int frame, episode = 0;
    if (setup_env(&hook, hobs, haction, hreward, hterm, hmask, 1, 80, 14) != 0) return -1;
    if (setup_env(&twin, tobs, taction, treward, tterm, tmask, 1, 80, 14) != 0) return -1;
    if (puf_set_frozen_search(&hook, 1, owner, CHARS, "ZEN", "ZEN", 3, 4, 16, 4, LEAD,
                              RUN_SEED, ENV_ID) != 0)
        return -1;
    stand = open_private(1, 14, 1, 80, 1, seed, 0, 1);
    if (stand == NULL) return -1;
    for (frame = 0; frame < 8; ++frame) {
        haction[0] = taction[0] = 0.0f;
        haction[1] = taction[1] = 7.0f;
        if (external_before(stand, &twin, 1) != 0) return -1;
        puf_step(&hook);
        puf_step(&twin);
        sync_search(stand, &twin, &episode,
                    twin.boundary_reached && (int)twin.log.n > episode);
        if (hook.latched_action[1] != twin.latched_action[1]) return -1;
    }
    fice_search_free(stand);
    if (puf_set_frozen_search(&hook, 0, owner, CHARS, "ZEN", "ZEN", 3, 4, 16, 4, LEAD,
                              RUN_SEED, ENV_ID) != 0)
        return -1;
    stand = open_private(0, 14, 1, 80, 1, seed, 0, 1);
    if (stand == NULL) return -1;
    for (frame = 0; frame < 8; ++frame) {
        haction[0] = taction[0] = 7.0f;
        haction[1] = taction[1] = 0.0f;
        if (external_before(stand, &twin, 0) != 0) return -1;
        puf_step(&hook);
        puf_step(&twin);
        if (hook.latched_action[0] != twin.latched_action[0]
            || hook.latched_action[1] != twin.latched_action[1]) {
            fprintf(stderr, "frozen search: seat swap differs at frame %d\n", frame);
            return -1;
        }
    }
    fice_search_free(stand);
    puf_close(&hook);
    puf_close(&twin);
    printf("frozen_search seat swap\n");
    return 0;
}

static void fnv_put(unsigned long long *h, const void *p, size_t n) {
    const unsigned char *b = p;
    size_t i;
    for (i = 0; i < n; ++i) {
        *h ^= b[i];
        *h *= 0x100000001b3ull;
    }
}

/* Default fice_search_create, three rounds, round_reset and no
 * set_episode. The hash is the pre-change rollout stream: round_reset
 * does not zero the decision index. */
static int round_trace(void) {
    Env env;
    float obs[2][FICE_OBS_SIZE], action[2], reward[2], terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS];
    FiceSearch *s;
    unsigned long long h = 0xcbf29ce484222325ull;
    int frame, rounds_seen = 0, decisions = 0;
    const unsigned long long expect = 0xd0ba3d5236f5b752ull;
    if (setup_env(&env, obs, action, reward, terminal, mask, 3, 16, 14) != 0) return -1;
    s = fice_search_create(BIN, CHARS, "ZEN", "ZEN", 1, 3, 4, 16, 4, 1, 1u);
    if (s == NULL) return -1;
    fice_search_set_match(s, 3, 16);
    if (fice_search_diag_enable(s, 1) != 0) return -1;
    for (frame = 0; frame < 80 && (int)env.log.n < 1; ++frame) {
        int at = env.decision_tick % env.action_repeat;
        action[0] = 0.0f;
        action[1] = 0.0f;
        if (external_before(s, &env, 1) != 0) return -1;
        if (at == 0) {
            FiceSearchDiag diag;
            int got = fice_search_diag_get(s, &diag, sizeof(diag));
            if (got == 0) {
                fnv_put(&h, diag.returns, sizeof(diag.returns));
                fnv_put(&h, diag.q, sizeof(diag.q));
            }
            decisions++;
        }
        puf_step(&env);
        if (at == 0) {
            int latched = env.latched_action[1];
            fnv_put(&h, &latched, sizeof(latched));
        }
        if (env.round_boundary_reached) {
            fice_search_round_reset(s);
            rounds_seen++;
        }
    }
    if (s->decision != 12 || rounds_seen < 2 || (int)env.log.n < 1) {
        fprintf(stderr, "frozen search: decision %d after 3 rounds\n", s->decision);
        fprintf(stderr, "frozen search: 3-round trace ended after %d resets\n", rounds_seen);
        fice_search_free(s);
        puf_close(&env);
        return -1;
    }
    fice_search_free(s);
    puf_close(&env);
    printf("frozen_search rounds %016llx decisions %d round_resets %d\n", h, decisions, rounds_seen);
    if (h != expect) {
        fprintf(stderr, "frozen search: 3-round trace %016llx, wanted %016llx\n", h, expect);
        return -1;
    }
    return 0;
}

/* The parity recording, once with the lead inline and once on its pthread. */
static int inline_match(void) {
    FiceSearch *inl, *thr;
    unsigned int seed = fice_frozen_search_seed(RUN_SEED, ENV_ID, 0);
    int i, episode = 0, decisions = 0;
    inl = open_private(1, 14, 2, 32, 1, seed, 0, 1);
    thr = open_private(1, 14, 2, 32, 1, seed, 0, 0);
    if (inl == NULL || thr == NULL || nrecs < 1) return -1;
    for (i = 0; i < nrecs; ++i) {
        Rec *r = &recs[i];
        int own = r->ctrl.valid ? (int)r->ctrl.key : 0;
        int a = 0, b = 0;
        if (fice_search_observe(inl, r->wire, r->wire_len, own, &r->ctrl) != 0) return -1;
        if (fice_search_observe(thr, r->wire, r->wire_len, own, &r->ctrl) != 0) return -1;
        if (r->lead_at) {
            if (fice_search_begin(inl) != 0 || fice_search_begin(thr) != 0) return -1;
        }
        if (r->decision) {
            if (fice_search_decide(inl, r->mask, &a) < 0) return -1;
            if (fice_search_decide(thr, r->mask, &b) < 0) return -1;
            if (a != b || a != r->action) {
                fprintf(stderr, "frozen search: inline %d thread %d record %d at rec %d\n",
                        a, b, r->action, i);
                return -1;
            }
            decisions++;
        }
        if (r->episode_after > episode) {
            unsigned int next;
            episode = r->episode_after;
            next = fice_frozen_search_seed(RUN_SEED, ENV_ID, (unsigned)episode);
            if (fice_search_set_episode(inl, episode, next) != 0) return -1;
            if (fice_search_set_episode(thr, episode, next) != 0) return -1;
        } else if (r->round_boundary) {
            fice_search_round_reset(inl);
            fice_search_round_reset(thr);
        }
    }
    fice_search_free(inl);
    fice_search_free(thr);
    if (decisions < 1) return -1;
    printf("frozen_search inline matches threaded, %d decisions\n", decisions);
    return 0;
}

int main(void) {
    FicePolicy *owner;
    char err[256];
    int delay, seat;
    if (write_tiny() != 0) return 1;
    install_ops();
    err[0] = '\0';
    owner = fice_policy_load(BIN, err, (int)sizeof(err));
    if (owner == NULL) {
        fprintf(stderr, "frozen search: %s\n", err);
        return 1;
    }
    for (seat = 0; seat < 2; ++seat) {
        for (delay = 8; delay <= 14; delay += 6) {
            if (parity(owner, seat, delay, seat == 1 && delay == 14) != 0) return 1;
        }
    }
    if (nrecs < 1 || replay_so(1, 14) != 0) return 1;
    if (inline_match() != 0) return 1;
    if (round_trace() != 0) return 1;
    if (thread_report() != 0) return 1;
    if (shared_weights(owner) != 0) return 1;
    if (concurrent(owner) != 0) return 1;
    if (fallbacks(owner) != 0) return 1;
    if (seat_swap(owner) != 0) return 1;
    fice_policy_free(owner);
    printf("frozen_search ok\n");
    return 0;
}
