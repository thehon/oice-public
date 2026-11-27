#ifndef FICE_PROBE_IMPL_H
#define FICE_PROBE_IMPL_H
#include "fice_probe.h"
/* Task 10.2c2-c4. Included by fice_search.c after the search and distillation
 * headers, so it can use FiceSearch's honest reconstruction and the wide
 * diagnostic evaluator without exporting either internal type. */

struct FiceProbe {
    FiceSearch *search;
    FicePolicy *frozen;
    FiceProbeWs ws;
    Env truth;
    float truth_obs[2][FICE_OBS_SIZE];
    float truth_action[2];
    float truth_reward[2];
    float truth_terminal[2];
    unsigned char truth_mask[2][FICE_NUM_MACROS];
    int seat, bot, honest_p;
    int seen, truth_started, truth_frames;
};

static void probe_truth_bind(FiceProbe *p) {
    int i;
    Env *t = &p->truth;
    for (i = 0; i < 2; ++i) {
        t->agents[i].observations = p->truth_obs[i];
        t->agents[i].actions = &p->truth_action[i];
        t->agents[i].rewards = &p->truth_reward[i];
        t->agents[i].terminals = &p->truth_terminal[i];
        t->agents[i].action_mask = p->truth_mask[i];
        t->agents[i].policy = i;
        memset(p->truth_obs[i], 0, sizeof(p->truth_obs[i]));
        memset(p->truth_mask[i], 0, sizeof(p->truth_mask[i]));
    }
    t->proj_scratch = NULL;
    t->obs_width = 0;
    t->obs_spec = 0;
    t->num_agents = 2;
    t->bot_seat = -1;
    t->distil_policy = NULL;
    t->distil_every = 0;
    t->distil_target[0] = NULL;
    t->distil_target[1] = NULL;
    t->distil_flag[0] = NULL;
    t->distil_flag[1] = NULL;
    t->trace = NULL;
}

FiceProbe *fice_probe_create(const char *self_weights, const char *opp_weights,
                             const char *chars_dir, const char *c1, const char *c2,
                             int seat, unsigned int seed, int honest_p, int threads,
                             int bot) {
    FiceProbe *p;
    char err[256];
    if (self_weights == NULL || chars_dir == NULL || c1 == NULL || c2 == NULL
        || (seat != 0 && seat != 1) || honest_p < 1 || threads < 1
        || bot < 0 || bot >= FICE_NUM_BOTS) return NULL;
    p = (FiceProbe *)calloc(1, sizeof(*p));
    if (p == NULL) return NULL;
    p->seat = seat;
    p->bot = bot;
    p->ws.separate_opp_rng = 1;
    p->honest_p = honest_p;
    p->search = fice_search_create(self_weights, chars_dir, c1, c2, seat,
                                   1, FICE_PROBE_N_MAX, 0, honest_p, threads, seed);
    if (p->search == NULL) {
        free(p);
        return NULL;
    }
    if (opp_weights != NULL) {
        p->frozen = fice_policy_load(opp_weights, err, (int)sizeof(err));
        if (p->frozen == NULL) {
            fprintf(stderr, "fice_probe: %s\n", err);
            fice_probe_free(p);
            return NULL;
        }
    }
    memcpy(&p->truth, &p->search->shadow->env, sizeof(p->truth));
    p->truth.delay = p->search->delay;
    p->truth.action_repeat = p->search->action_repeat;
    p->truth.rounds = p->search->rounds;
    p->truth.round_frames = p->search->round_frames;
    p->truth.java_round_start = 1;
    probe_truth_bind(p);
    if (fice_probe_round_start(p, 0) != 0) {
        fice_probe_free(p);
        return NULL;
    }
    /* Initialization only. A caller must begin a simulator replay before it
     * can ask for true-state rollouts. */
    p->truth_started = 0;
    p->truth_frames = 0;
    return p;
}

void fice_probe_free(FiceProbe *p) {
    if (p == NULL) return;
    fice_pdiag_ws_free(&p->ws);
    fice_policy_free(p->frozen);
    fice_search_free(p->search);
    free(p);
}

int fice_probe_round_start(FiceProbe *p, int round) {
    Env *t;
    if (p == NULL || p->search == NULL || round < 0) return -1;
    t = &p->truth;
    if (round == 0) {
        fice_reset_match(&t->game);
    } else {
        fice_start_round(&t->game);
    }
    fice_search_round_reset(p->search);
    t->game.n_hist = 0;
    memset(t->game.hist, 0, sizeof(t->game.hist));
    {
        int i;
        for (i = 0; i < FICE_DELAY_MAX + 1; ++i)
            t->game.delay_ring[i] = t->game.empty_view;
    }
    p->truth_started = 1;
    p->truth_frames = 0;
    fice_env_reset_round_control(t);
    t->tick = 0;
    t->decision_tick = 0;
    t->boundary_reached = 0;
    t->round_boundary_reached = 0;
    t->java_hold = 0;
    t->java_hold_game = 0;
    t->round_end_hp[0] = t->game.s.f[0].hp;
    t->round_end_hp[1] = t->game.s.f[1].hp;
    fice_env_observations(t);
    return 0;
}

int fice_probe_step_keys(FiceProbe *p, int key0, int key1) {
    Env *t;
    FiceStatus status;
    FiceKey k0, k1;
    if (p == NULL || key0 < 0 || key0 > 255 || key1 < 0 || key1 > 255) return -1;
    t = &p->truth;
    k0 = (FiceKey)key0;
    k1 = (FiceKey)key1;
    status = fice_step(&t->game, k0, k1);
    fice_env_note_applied(t, k0, k1, status);
    /* Reviewer R2-prep. The env's frame 0 is the round-opening step and does
     * not advance its counters, so after frame t is stepped decision_tick is
     * t, as at a puf_step_java entry. Counting frame 0 put every decision row
     * one tick past its decision, and rollouts never applied the candidate. */
    if (p->truth_frames > 0) {
        t->tick++;
        t->decision_tick++;
    }
    p->truth_frames++;
    if (status != FICE_RUNNING) {
        t->round_boundary_reached = status == FICE_ROUND_END ? 1 : 0;
        t->boundary_reached = status == FICE_GAME_END ? 1 : 0;
        return 1;
    }
    fice_env_observations(t);
    return 0;
}

/* Reviewer R2-prep. The controller context the recorded game had at this
 * frame for one player: last issued macro, last emitted key, its phase and
 * validity, and the key/macro history (oldest first). The replay computes
 * these exactly as the bridge-path observation does; fice_probe_step_keys
 * cannot, because env_eval's macros are decisions, not keys. */
int fice_probe_set_context(FiceProbe *p, int player, int action, int key, int phase,
                           int valid, const int *keys, int nkeys,
                           const int *macros, int nmacros) {
    Env *t;
    int i;
    if (p == NULL || (player != 0 && player != 1) || !p->truth_started
        || action < 0 || action >= FICE_NUM_MACROS || key < 0 || key > 255
        || phase < 0 || nkeys < 0 || nkeys > FICE_OBS_HIST_KEYS
        || nmacros < 0 || nmacros > FICE_OBS_HIST_MACROS
        || (nkeys > 0 && keys == NULL) || (nmacros > 0 && macros == NULL)) return -1;
    t = &p->truth;
    t->latched_action[player] = action;
    t->ctrl_key[player] = (FiceKey)key;
    t->ctrl_phase[player] = phase;
    t->ctrl_emitted[player] = valid ? true : false;
    for (i = 0; i < nkeys; ++i) {
        if (keys[i] < 0 || keys[i] > 255) return -1;
        t->hist_key[player][i] = (FiceKey)keys[i];
    }
    t->hist_nkey[player] = nkeys;
    for (i = 0; i < nmacros; ++i) {
        if (macros[i] < 0 || macros[i] >= FICE_NUM_MACROS) return -1;
        t->hist_macro[player][i] = macros[i];
    }
    t->hist_nmacro[player] = nmacros;
    fice_env_observations(t);
    return 0;
}

int fice_probe_set_action(FiceProbe *p, int action) {
    if (p == NULL || action < 0 || action >= FICE_NUM_MACROS) return -1;
    p->truth.latched_action[p->seat] = action;
    return 0;
}

int fice_probe_set_match(FiceProbe *p, int rounds, int round_frames) {
    if (p == NULL || rounds < 1 || round_frames < 1) return -1;
    fice_search_set_match(p->search, rounds, round_frames);
    p->truth.rounds = rounds;
    p->truth.round_frames = round_frames;
    p->truth.game.cfg.rounds = rounds;
    p->truth.game.cfg.round_frames = round_frames;
    return 0;
}

/* Reviewer R2-prep. The truth replay's current observation for one player,
 * so a caller can check it against the bridge-path observation the
 * recorded game produced. Returns the number of floats written. */
int fice_probe_truth_obs(const FiceProbe *p, int player, float *out, int n) {
    int width;
    if (p == NULL || out == NULL || (player != 0 && player != 1) || !p->truth_started) return -1;
    width = n < FICE_OBS_SIZE ? n : FICE_OBS_SIZE;
    memcpy(out, p->truth_obs[player], (size_t)width * sizeof(float));
    return width;
}

int fice_probe_observe(FiceProbe *p, const void *wire, int wire_len,
                       int own_key, const void *ctrl) {
    if (p == NULL) return -1;
    p->seen = 1;
    return fice_search_observe(p->search, wire, wire_len, own_key, ctrl);
}

static int probe_starts(FiceProbe *p, int state_mode, unsigned int seed,
                        const Env **starts, int *nstarts, const Env **prior_env) {
    int i;
    if (state_mode == FICE_PROBE_STATE_TRUE) {
        if (!p->truth_started) return -1;
        starts[0] = &p->truth;
        *nstarts = 1;
        *prior_env = &p->truth;
        return 0;
    }
    if (state_mode != FICE_PROBE_STATE_HONEST || !p->seen) return -1;
    if (!honest_ready(p->search, &p->search->shadow->env)) return -1;
    if (honest_particles_ensure(p->search, p->search->honest_p) != 0) return -1;
    *nstarts = p->search->honest_p;
    for (i = 0; i < *nstarts; ++i) {
        honest_rebuild(p->search, &p->search->particles[i], &p->search->shadow->env,
                       p->seat, mix_particle(seed, p->search->episode,
                                             p->search->decision, i), 0,
                       p->search->threat_q > 0 && i >= p->search->honest_p - p->search->threat_q);
        starts[i] = &p->search->particles[i].env;
    }
    *prior_env = &p->search->shadow->env;
    return 0;
}

static FicePolicy *probe_opponent(FiceProbe *p, int opponent_mode, int *bot) {
    *bot = 0;
    if (opponent_mode == FICE_PROBE_OPP_LIVE) return p->search->roll_opp;
    if (opponent_mode == FICE_PROBE_OPP_FROZEN) return p->frozen;
    if (opponent_mode == FICE_PROBE_OPP_SCRIPTED) {
        *bot = p->bot;
        return NULL;
    }
    return (FicePolicy *)-1;
}

static int probe_common(FiceProbe *p, int k, int n, int h, int memory,
                        int state_mode, int opponent_mode, int crn,
                        const void *self_state, size_t self_len,
                        const void *opp_state, size_t opp_len,
                        const int *candidates, int ncand, const int *extra, int n_extra,
                        unsigned int seed, void *out, size_t out_len, FiceProbeBranchDiag *bd) {
    const Env *starts[FICE_PROBE_N_MAX];
    const Env *prior_env = NULL;
    FicePolicy *self, *opp;
    size_t self_size, opp_size;
    int nstarts = 0, bot = 0, rc;
    FiceProbeDiag *diag = bd != NULL ? &bd->base : (FiceProbeDiag *)out;
    if (p == NULL || out == NULL || out_len < (bd != NULL ? sizeof(*bd) : sizeof(FiceProbeDiag))) return -1;
    if (opponent_mode != FICE_PROBE_OPP_LIVE && opponent_mode != FICE_PROBE_OPP_FROZEN
        && opponent_mode != FICE_PROBE_OPP_SCRIPTED) return -1;
    if (probe_starts(p, state_mode, seed, starts, &nstarts, &prior_env) != 0) return -1;
    self = p->search->roll_self;
    opp = probe_opponent(p, opponent_mode, &bot);
    if (opp == (FicePolicy *)-1) return -1;
    if (opponent_mode == FICE_PROBE_OPP_FROZEN && opp == NULL) return -1;
    self_size = fice_policy_state_size(self);
    if (self_size == 0) return -1;
    if (memory == FICE_TEACHER_MEMORY_PREFIX && self_len < self_size) return -1;
    if (memory == FICE_TEACHER_MEMORY_PREFIX && opp != NULL) {
        opp_size = fice_policy_state_size(opp);
        if (opp_size == 0 || opp_len < opp_size) return -1;
    }
    if (candidates != NULL)
        rc = fice_pdiag_run_list_starts_ex(&p->ws, prior_env, starts, nstarts, self, opp,
                                           p->seat, seed, k, n, h, memory,
                                           self_state, opp_state, bot, crn,
                                           candidates, ncand, diag, bd);
    else
        rc = fice_pdiag_run_union_starts(&p->ws, prior_env, starts, nstarts, self, opp,
                                         p->seat, seed, k, n, h, memory,
                                         self_state, opp_state, bot, crn,
                                         extra, n_extra, diag);
    if (rc != 0) return -1;
    diag->state_mode = state_mode;
    diag->opponent_mode = opponent_mode;
    diag->crn = crn;
    diag->core.particles = state_mode == FICE_PROBE_STATE_HONEST ? nstarts : 0;
    return 0;
}

int fice_probe_run(FiceProbe *p, int k, int n, int h, int memory,
                   int state_mode, int opponent_mode, int crn,
                   const void *self_state, size_t self_len,
                   const void *opp_state, size_t opp_len,
                   const int *extra, int n_extra,
                   unsigned int seed, void *out, size_t out_len) {
    return probe_common(p, k, n, h, memory, state_mode, opponent_mode, crn,
                        self_state, self_len, opp_state, opp_len,
                        NULL, 0, extra, n_extra, seed, out, out_len, NULL);
}

int fice_probe_run_list(FiceProbe *p, int k, int n, int h, int memory,
                        int state_mode, int opponent_mode, int crn,
                        const void *self_state, size_t self_len,
                        const void *opp_state, size_t opp_len,
                        const int *candidates, int ncand,
                        unsigned int seed, void *out, size_t out_len) {
    return probe_common(p, k, n, h, memory, state_mode, opponent_mode, crn,
                        self_state, self_len, opp_state, opp_len,
                        candidates, ncand, NULL, 0, seed, out, out_len, NULL);
}

/* Task 15.3a.3. fice_probe_run_list plus the per-branch damage timing, in the
 * versioned FiceProbeBranchDiag. The embedded base record is exactly what
 * fice_probe_run_list returns for the same arguments. A buffer shorter than
 * the record is refused. */
int fice_probe_run_branches(FiceProbe *p, int k, int n, int h, int memory,
                            int state_mode, int opponent_mode, int crn,
                            const void *self_state, size_t self_len,
                            const void *opp_state, size_t opp_len,
                            const int *candidates, int ncand,
                            unsigned int seed, void *out, size_t out_len) {
    FiceProbeBranchDiag *bd = (FiceProbeBranchDiag *)out;
    if (p == NULL || out == NULL || candidates == NULL || out_len < sizeof(FiceProbeBranchDiag)) return -1;
    memset(out, 0, sizeof(FiceProbeBranchDiag));
    return probe_common(p, k, n, h, memory, state_mode, opponent_mode, crn,
                        self_state, self_len, opp_state, opp_len,
                        candidates, ncand, NULL, 0, seed, out, out_len, bd);
}

#endif
