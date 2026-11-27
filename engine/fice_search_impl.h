#ifndef FICE_SEARCH_IMPL_H
#define FICE_SEARCH_IMPL_H
/* Task 8.10b. One search implementation. env_eval.c includes this after the
 * env header. engine/fice_search.c includes it into libfice.so. State is on
 * FiceSearch, never a mutable global of the .so. */
#include <limits.h>
#include <stddef.h>
#include <math.h>
#include <pthread.h>

#include "fice_teacher_diag.h"

enum { HONEST_RING = 32 };

/* Task 10.2b. The deployed search takes K/N at create time; the ship and
 * the current self-tests use up to K8/N32. A larger runtime configuration
 * cannot be represented, so enabling diagnostics on it fails instead of
 * truncating a record. */
enum {
    FICE_SEARCH_DIAG_MAX_K = 8,
    FICE_SEARCH_DIAG_MAX_N = 32
};

/* Task 12.10b. A population of opponent models, k in 1..4. */
enum { FICE_SEARCH_OPP_MAX = 4 };

/* Task 12.10d. Floor on each member's event likelihood. Not a knob. */
#define FICE_SEARCH_POST_EPS 0.05f

/* Task 12.1. What the last decide did. The env header's FICE_FROZEN_KIND_*
 * values are the same numbers. Warm-up is the honest window, before any
 * rollout. Fail is an API reject, not a kind search_choose stores. */
enum {
    FICE_SEARCH_KIND_FAIL = 0,
    FICE_SEARCH_KIND_WARMUP = 1,
    FICE_SEARCH_KIND_ROLLOUT = 2
};

typedef struct FiceSearch FiceSearch;

/* Task 16.8. One decision's wall-clock buckets, in ms, summed over threads where a bucket is worker work.
 * Collected only when the runtime switch (fice_search_set_timing) is on; off, no clock is read. */
typedef struct {
    double total, live, belief, rebuild, rollout_wall, fwd, self, opp, step, bind;
    int rounds, nk, cut, fallback;
} SearchTiming;

typedef struct {
    Env env;
    float obs[2][FICE_OBS_SIZE];
    float action[2];
    float reward[2];
    float terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS];
} RolloutScratch;

/* Caller-owned copy of one deployed decision. candidate/q/returns cover
 * only the evaluated candidates; an unsearched action has no Q here.
 * start[k][n] names the starting state (honest particle) that rollout used,
 * so per-particle returns are recoverable without averaging them. */
typedef struct {
    FiceTeacherDiagCore core;
    int candidate[FICE_SEARCH_DIAG_MAX_K];
    float prior[FICE_SEARCH_DIAG_MAX_K];
    float q[FICE_SEARCH_DIAG_MAX_K];
    float returns[FICE_SEARCH_DIAG_MAX_K][FICE_SEARCH_DIAG_MAX_N];
    int start[FICE_SEARCH_DIAG_MAX_K][FICE_SEARCH_DIAG_MAX_N];
    float bonus[FICE_NUM_MACROS];
    /* Task 12.10b. Member assigned to honest particle p this decision. */
    int member[FICE_SEARCH_DIAG_MAX_N];
    /* Task 12.10d. Posterior at this decision, member order. Zero in mode 0. */
    float posterior[FICE_SEARCH_OPP_MAX];
    /* Task 15.3a.2b. The actor's sampled plain action for this decision (the
     * one the live policy drew before the search ran), -1 when none was drawn.
     * Appended last so earlier offsets do not move. */
    int plain_action;
} FiceSearchDiag;

/* Task 14.1b. The deployed record stays at K8/N32. This one holds every
 * issuable action at the probe's rollout count (4), so an all-legal search
 * can be scored. Recording it does not change the action. */
enum {
    FICE_SEARCH_FACTOR_MAX_K = 42,
    FICE_SEARCH_FACTOR_MAX_N = 4
};

typedef struct {
    int version;
    int k;
    int n;
    int horizon;
    int chosen_action;
    int chosen_index;
    double ms;
    int candidate[FICE_SEARCH_FACTOR_MAX_K];
    float prior[FICE_SEARCH_FACTOR_MAX_K];
    float q[FICE_SEARCH_FACTOR_MAX_K];
    float returns[FICE_SEARCH_FACTOR_MAX_K][FICE_SEARCH_FACTOR_MAX_N];
} FiceSearchFactorDiag;

typedef struct {
    FicePolicy *policy;
    /* Reviewer 11.2: with an opponent model set, the opponent rows run on
     * their own net over roll_opp's weights; otherwise NULL and rows
     * cap..2*cap-1 of policy are the opponent, as before. */
    FicePolicy *opp_policy;
    /* Task 12.10b. One net per population member when k > 1. */
    FicePolicy *opp_policies[FICE_SEARCH_OPP_MAX];
    int *row_member;
    RolloutScratch *scratch;
    const float **obs;
    int *running;
    unsigned int *rngs;
    int *d_own;
    int *d_opp;
    int *candidate;
    int *saw_round;
    int *extend_stop;
    int *extend_target;
    int *extend_pad_fail;
    int *extend_rows;
    int *extend_hit;
    int *extend_act;
    int *extend_hk;
    long work_frames, work_forwards, work_extended;
    int cap;
#ifdef FICE_SEARCH_PROFILE
    /* This worker's thread only. The joiner folds them into the totals. */
    double sp_self, sp_opp, sp_step, sp_bind;
#endif
    /* 16.8. Runtime timing, this worker's thread only. */
    double tm_fwd, tm_self, tm_opp, tm_step, tm_bind;
} SearchWorker;

typedef struct {
    FiceSearch *owner;
    int begin, end, worker;
    int seat, opp, horizon, n_per;
    const Env **starts;
    int nstarts;
    const void *self_before;
    const void *opp_before;
    const void *opp_befores[FICE_SEARCH_OPP_MAX];
    const int *actions;
    unsigned int game_seed;
    int episode, decision;
    int *scores;
    int dl_round;  /* 16.8. 0: rows begin..end. n + 1: candidates begin..end, rollout n of each */
} SearchSlice;

static inline int slice_row(const SearchSlice *job, int i) {
    return job->dl_round ? (job->begin + i) * job->n_per + (job->dl_round - 1) : job->begin + i;
}

typedef struct {
    FiceSearch *owner;
    int index;
} SearchPoolArg;

typedef struct {
    int valid;
    int frame;
    int view_empty;
    FiceFrame view;
    int latched_action;
    FiceKey latched_keys[3];
    /* 16.0b. The wrapper's hold on the decision in progress (key of record). */
    int hold_on;
    FiceKey hold_key;
    int ctrl_emitted;
    FiceKey ctrl_key;
    int ctrl_phase;
    int decision_tick;
    int tick;
    int n_hist;
    FiceKey own_hist[FICE_INPUT_LIMIT];
    float round_wins[2];
    float hp_diff_sum;
    float hp_lost[2];
    int round_end_hp[2];
    /* The opponent key the next real step will emit. The rebuild does not
     * read it. The self-test uses it to tell a dropped in-progress macro
     * from any other miss. */
    int opp_next_key;
    int opp_hist_nonzero;
} HonestAt;

typedef struct {
    int frame;
    int has_actions;
    int has_belief;
    int own_action;
    int opp_action;
    /* 16.0b. The key the guard wrapper held on this decision, when it
     * overrode the search's choice. The catch-up replays it, not the action. */
    int own_hold_on;
    FiceKey own_hold_key;
    float belief[FICE_SEARCH_OPP_MAX][FICE_NUM_MACROS];
} HonestDec;

typedef struct {
    FicePolicy *roll_opp;
    FicePolicy *belief;
    int shared;
} SearchOppMember;


struct FiceSearch {
    int k, n, h, threads, batched;
    int honest_p, truth, proto, proto_fail;
    /* Catch-up decisions that found no record. Must stay 0 (see honest_rebuild). */
    int honest_miss;
    /* 16.0b self-test hooks. catch_trace_on records the own key each catch-up
     * step applied (the single-threaded truth rebuild only). catch_ignore_hold
     * makes the catch-up replay the recorded action instead of the hold, the
     * negative control that shows the check can fail. Both are 0 in play. */
    int catch_trace_on, catch_ignore_hold, catch_n;
    FiceKey catch_keys[FICE_DELAY_MAX + 1];
    /* Task 11.6. The last threat_q honest particles replace one opponent
     * action in the hidden frames with that fighter's biggest affordable
     * move. 0 is the shipped search. */
    int threat_q;
    int threat_fired;
    int threat_none;
    int threat_by_action[FICE_NUM_MACROS];
    SearchWorker *workers;
    int worker_n, worker_threads, worker_kn;
    const FicePolicy *worker_src;
    const FicePolicy *worker_opp;
    const FicePolicy *worker_opp_m[FICE_SEARCH_OPP_MAX];
    int worker_opp_n;
    HonestAt at[32];
    HonestDec dec[32];
    int latest;
    RolloutScratch *particles;
    int particle_cap;
    /* Library path. env_eval's CLI keeps using the fields above. */
    int seat, delay, action_repeat, rounds, round_frames;
    int tick, decision, episode;
    unsigned int seed, policy_rng;
    FicePolicy *live, *roll_self, *roll_opp, *belief;
    /* Task 12.10b. roll_opp/belief alias member 0. opp_n is 1 after
     * create and after a k = 1 set. k > 1 is the population path. */
    SearchOppMember opp_m[FICE_SEARCH_OPP_MAX];
    int opp_n;
    float opp_w[FICE_SEARCH_OPP_MAX];
    /* Task 12.10d. 0 off, 1 log, 2 use. L_m is match-long; events are per round. */
    int post_mode;
    float post_L[FICE_SEARCH_OPP_MAX];
    float post_w[FICE_SEARCH_OPP_MAX];
    float lead_w[FICE_SEARCH_OPP_MAX];
    float lead_post_w[FICE_SEARCH_OPP_MAX];
    int post_events;
    int post_skip;
    int *particle_member;
    int catchup_member;
    RolloutScratch *shadow, *rollout;
    FiceGame *decode;
    FiceKey keys_kept[FICE_OBS_HIST_KEYS];
    int n_keys_kept;
    int macros_kept[FICE_OBS_HIST_MACROS];
    int n_macros_kept;
    int super_cost[2];
    int alive;
    int match_started;
    int opp_model;
    /* Task 14.2a. 0 is the shipped search. 1 scores every loaded model on
     * the top-3 plus the plain action already drawn, and overrides only
     * when the worst model's paired gain is above tau. budget 0 matches
     * shipped rollout count when that divides; 1 is the extra-budget run. */
    int robust_override;
    int robust_budget;
    float robust_tau;
    int *robust_sums;
    int robust_last_a0, robust_last_action, robust_last_reason;
    int robust_last_rollouts, robust_last_sound;
    int robust_decisions, robust_overrides, robust_abstain;
    int robust_abstain_gain, robust_abstain_incomplete, robust_unsound;
    int robust_rollouts_total;
    /* 1 only while robust scoring is choosing seeds and worker rows.
     * The shipped search leaves this 0, so its seeds and worker size stay. */
    int robust_paired;
    int robust_model_i;
    /* 0 is one batched call over every model. 1 keeps the per-model calls
     * as the reference the self-test compares against. */
    int robust_sequential;
    /* Candidates per model while one batched call scores every model.
     * 0 leaves the shipped member mix alone. */
    int robust_group;
    int robust_test_a0_on, robust_test_a0;
    int robust_test_inside;
    int robust_capture;
    int robust_cap_nk, robust_cap_models;
    int robust_cap_sums[FICE_SEARCH_OPP_MAX][FICE_NUM_MACROS];
    unsigned int robust_seed_val[96];
    unsigned char robust_seed_k[96], robust_seed_part[96], robust_seed_model[96];
    int robust_seed_n;
    /* One built worker set per model. A model swap parks the set it
     * replaces instead of freeing it, and the next decision takes it back. */
    struct {
        SearchWorker *workers;
        int n, threads, kn, opp_n;
        const FicePolicy *src;
        const FicePolicy *opp;
        const FicePolicy *opp_m[FICE_SEARCH_OPP_MAX];
    } worker_park[FICE_SEARCH_OPP_MAX];
    int worker_park_n;
    int worker_recalls;
    /* Task 8.10b2. Threads stay up across decisions. Creating four threads
     * per decision was the tail of search_ms once the dot was vectorised. */
    pthread_mutex_t pool_mu;
    pthread_cond_t pool_wake;
    pthread_cond_t pool_done;
    SearchPoolArg *pool_args;
    pthread_t *pool_threads;
    SearchSlice *pool_jobs;
    int pool_inited, pool_epoch, pool_finished, pool_stop, pool_n;
    /* Task 8.10e. The decision for frame t is started at frame t-L.
     * `lead` is L. The coordinator runs the rollouts; the pool is unchanged.
     * Live and belief are snapshotted at begin and not touched again until
     * collect: the frames in between keep observing them. */
    int lead, lead_inline;
    int project_n;
    HonestAt *snap_at;
    HonestDec *snap_dec;
    int snap_latest;
    pthread_t lead_thread;
    pthread_mutex_t lead_mu;
    pthread_cond_t lead_wake;
    pthread_cond_t lead_done;
    int lead_inited, lead_stop, lead_posted, lead_ready, lead_have, lead_skip;
    int lead_action;
    int lead_seat, lead_episode, lead_decision;
    int lead_latest;
    unsigned int lead_rng;
    HonestAt lead_at[32];
    HonestDec lead_dec[32];
    RolloutScratch *lead_src, *lead_view;
    FicePolicy *lead_live, *lead_belief;
    void *lead_live_state, *lead_belief_state;
    FicePolicy *lead_belief_m[FICE_SEARCH_OPP_MAX];
    void *lead_belief_state_m[FICE_SEARCH_OPP_MAX];
    int lead_collects, lead_waits, lead_fallbacks;
    double lead_wait_ms_sum, lead_wait_ms_max;
    /* Task 10.2b. Off by default. diag_lead is filled by the coordinator's
     * snapshot; diag_last is committed on the thread that returns a key. */
    int diag_on, diag_valid;
    FiceSearchDiag diag_lead;
    FiceSearchDiag diag_last;
    /* Task 14.1b. factor_lead is filled on the lead thread. factor_last is
     * the record decide() commits, the same handoff as diag_lead. */
    int factor_on, factor_valid, factor_lead_ready;
    FiceSearchFactorDiag factor_lead;
    FiceSearchFactorDiag factor_last;
    /* Task 12.1. Set by search_choose_diag, including the lead thread.
     * The mutex unlock that publishes lead_ready happens after. */
    int last_kind;
    double last_ms;
    /* 14.4a. step 0 is off. cap is the frame the extension will not pass.
     * Off leaves the rollout loops' actions, scores and RNG alone. */
    int extend_step, extend_cap, extend_serial, extend_unbatched, extend_pass;
    long work_frames, work_forwards, work_extended, work_decisions;
    long work_endpoint_sum, work_fallbacks;
    double work_ms;
    /* 16.5. guard: add the guard hold as one more candidate beside the top K. crn: every
     * candidate's rollout n shares one seed. Both off leaves seeds, rows and choices alone.
     * guard_at is the guard's row in this decision's candidate list (-1: none). */
    int guard, crn, guard_at, guard_last_sum, guard_last_other;
    int guard_force;  /* test hook: the guard candidate, when present, is the choice */
    long guard_decisions, guard_cands, guard_chosen, guard_gap_sum, guard_gap_n;
    /* 16.8. timing: runtime switch for the buckets. dl_ms > 0: the anytime deadline, measured from
     * dl_origin_ns (the frame arrival the caller set, or the search's own start). dl_est is the recent
     * first-round durations. Off leaves every score, seed and choice alone. */
    int timing;
    double dl_ms;
    long long dl_frame_ns, dl_origin_ns;
    long long dl_est[8];
    int dl_est_n;
    long dl_decisions, dl_cut, dl_fallbacks, dl_rounds_sum;
    int dl_last_rounds, dl_last_nk, dl_last_counts[FICE_NUM_MACROS];
    SearchTiming tm, tm_last;
    /* 16.9. dfb: in rollouts and the honest particles' hidden frames, the opponent's sampled action becomes
     * STAND_F_D_DFB with probability dfb_p[bin] when it is on the ground and the move is legal for it. The bin
     * is the ship's context (state x phase x airborne-toward x distance), tools/dfb_context.py's index.
     * Off leaves every draw, score and choice alone. */
    int dfb, dfb_macro;
    float dfb_p[96];
    long dfb_checked, dfb_fired, dfb_bin_fired[96];
};

#if defined(FICE_SEARCH_STANDALONE)
#define FSR_LINK
#else
#define FSR_LINK static
#endif

#ifdef FICE_SEARCH_DECL_ONLY
/* env_eval's plain path is another translation unit. The bodies are in the
 * search object, built at the .so's search flags. */
void search_workers_release(FiceSearch *s);
void honest_clear(FiceSearch *s);
void honest_release(FiceSearch *s);
HonestAt *honest_at_get(FiceSearch *s, int frame);
void honest_note_frame(FiceSearch *s, const Env *env, int seat);
void honest_note_actions(FiceSearch *s, int frame, int own, int opp);
void honest_note_hold(FiceSearch *s, int frame, int on, int key);
int honest_ready(FiceSearch *s, const Env *env);
int search_choose(FiceSearch *s, RolloutScratch *scratch, FicePolicy *live, FicePolicy *roll_self,
                  FicePolicy *roll_opp, FicePolicy *belief, Env *env, int seat,
                  int opponent_seat, unsigned int *policy_rng, unsigned int game_seed,
                  int episode, int decision, double *ms);
int search_choose_diag(FiceSearch *s, RolloutScratch *scratch, FicePolicy *live, FicePolicy *roll_self,
                       FicePolicy *roll_opp, FicePolicy *belief, Env *env, int seat,
                       int opponent_seat, unsigned int *policy_rng, unsigned int game_seed,
                       int episode, int decision, double *ms, FiceSearchDiag *diag);
int fice_search_diag_enable(FiceSearch *s, int on);
int fice_search_diag_get(const FiceSearch *s, FiceSearchDiag *out, size_t capacity);
int fice_search_factor_diag_enable(FiceSearch *s, int on);
int fice_search_factor_diag_get(const FiceSearch *s, FiceSearchFactorDiag *out, size_t capacity);
int search_lead_begin(FiceSearch *s, Env *env, FicePolicy *live, FicePolicy *belief,
                      int seat, int episode, int decision, unsigned int policy_rng);
int search_lead_collect(FiceSearch *s, int *action, double *wait_ms, int *waited);
void search_lead_cancel(FiceSearch *s);
void search_live_bookkeeping(FiceSearch *s, FicePolicy *live, FicePolicy *belief,
                             Env *env, int seat, unsigned int *rng);
FiceSearch *fice_search_create(const char *weights, const char *chars_dir,
                               const char *c1, const char *c2, int seat,
                               int k, int n, int h, int p, int threads, unsigned int seed);
int fice_search_observe(FiceSearch *s, const void *wire, int wire_len,
                        int own_key, const void *own_ctrl);
int fice_search_decide(FiceSearch *s, const unsigned char *mask, int *out_action);
int fice_search_note_hold(FiceSearch *s, int on, int key);
void fice_search_round_reset(FiceSearch *s);
int fice_search_set_read_scope(FiceSearch *s, int round_scope);
void fice_search_free(FiceSearch *s);
unsigned int fice_search_policy_rng(const FiceSearch *s);
int fice_search_honest_misses(const FiceSearch *s);
void fice_search_set_match(FiceSearch *s, int rounds, int round_frames);
void fice_search_set_lead(FiceSearch *s, int lead);
/* 14.4a. step 0 disables. Otherwise cap > horizon and step divides cap - horizon. */
int fice_search_set_extend(FiceSearch *s, int step, int cap);
int fice_search_set_guard(FiceSearch *s, int guard, int crn);
int fice_search_guard_stats(FiceSearch *s, long *out5);
int fice_search_set_deadline(FiceSearch *s, double ms);
int fice_search_set_dfb(FiceSearch *s, int on, const float *p96);
int fice_search_dfb_stats(FiceSearch *s, long *out2);
void fice_search_set_frame_start(FiceSearch *s, long long ns);
void fice_search_set_timing(FiceSearch *s, int on);
int fice_search_timing(const FiceSearch *s, double *out14);
int fice_search_deadline_stats(FiceSearch *s, long *out4);
int fice_search_deadline_counts(const FiceSearch *s, int *out, int cap);
/* Common frame for one decision's candidates, or -1 when a round boundary
 * makes them incomparable and the caller must keep the base-horizon scores. */
int fice_extend_common(const int *resolved, const int *blocked, int n, int base);
void fice_search_work(const FiceSearch *s, long *frames, long *forwards, long *extended,
                      long *decisions, long *endpoint_sum, long *fallbacks, double *wall_ms);
void fice_search_set_lead_inline(FiceSearch *s, int on);
int fice_search_set_robust(FiceSearch *s, int on, int budget, float tau);
void fice_search_robust_stats(const FiceSearch *s, int *a0, int *action, int *reason,
                              int *rollouts, int *sound, int *decisions, int *overrides,
                              int *abstain_gain, int *abstain_incomplete, int *unsound,
                              int *rollouts_total);
int fice_search_set_opponent_model(FiceSearch *s, const char *weights);
int fice_search_set_opponent_models(FiceSearch *s, int k, const char *const *weights,
                                    const float *w);
int fice_search_set_opponent_posterior(FiceSearch *s, int mode);
int fice_search_get_opponent_posterior(const FiceSearch *s, int *events, int *skips,
                                       float *w, int n);
int fice_search_set_threat(FiceSearch *s, int q);
int fice_search_threat_fired(const FiceSearch *s);
int fice_search_threat_none(const FiceSearch *s);
int fice_search_threat_actions(const FiceSearch *s, char *buf, int len);
void search_threat_print(const FiceSearch *s);
#ifdef FICE_SEARCH_PROFILE
void search_profile_print(const FiceSearch *s);
void search_profile_reset(void);
#endif
int fice_search_begin(FiceSearch *s);
int fice_search_collect(FiceSearch *s, int *out_action);
FiceSearch *fice_search_create_shared(const FicePolicy *weights, const char *chars_dir,
                                      const char *c1, const char *c2, int seat, int k, int n,
                                      int h, int p, int threads, unsigned int seed);
int fice_search_set_clock(FiceSearch *s, int delay, int action_repeat);
void fice_search_set_policy_rng(FiceSearch *s, unsigned int rng);
int fice_search_set_episode(FiceSearch *s, int episode, unsigned int seed);
int fice_search_prepare(FiceSearch *s);
int fice_search_last_kind(const FiceSearch *s);
double fice_search_last_ms(const FiceSearch *s);
size_t fice_search_private_bytes(const FiceSearch *s);
void fice_search_lead_stats(const FiceSearch *s, int *collects, int *waits,
                            int *fallbacks, double *wait_ms_sum, double *wait_ms_max);
#else

static void search_lead_stop(FiceSearch *s);
static void lead_step_env(Env *env, int n);

static float honest_uniform(unsigned int *rng);

/* 16.9. tools/dfb_context.py's 96-bin index of the searching seat's context. */
static int dfb_bin(const Env *env, int seat, int opp) {
    const FiceFighter *me = &env->game.s.f[seat];
    const FiceFighter *o = &env->game.s.f[opp];
    const FiceMotion *m = &me->data->motions[me->action];
    int phase = 0, toward = 0, gap = o->x - me->x, dist = me->x > o->x ? me->x - o->x : o->x - me->x;
    if (m->attack_type >= 1 && m->attack_type <= 3 && m->attack_active > 0 && m->attack_start_up > 0) {
        int at = m->frame_number - me->remaining_frame;
        phase = at < m->attack_start_up ? 1 : at <= m->attack_start_up + m->attack_active ? 2 : 3;
    }
    if (me->state == FICE_S_AIR && me->speed_x != 0 && gap != 0 && ((me->speed_x > 0) == (gap > 0))) toward = 1;
    return (((int)me->state * 4 + phase) * 2 + toward) * 3 + (dist < 60 ? 0 : dist < 120 ? 1 : 2);
}

/* One draw per opponent decision whenever the flag is on, so candidates that reach different contexts keep
 * their streams aligned (common random numbers). `mask` is the opponent's legal-action row. */
static int dfb_apply(FiceSearch *s, const Env *env, const unsigned char *mask, int seat, int opp, int action,
                     unsigned int *rng) {
    float u = honest_uniform(rng);
    float p;
    if (env->game.s.f[opp].state != FICE_S_STAND || !mask[s->dfb_macro]) return action;
    p = s->dfb_p[dfb_bin(env, seat, opp)];
    if (p <= 0.0f) return action;
    __atomic_fetch_add(&s->dfb_checked, 1, __ATOMIC_RELAXED);
    if (u >= p) return action;
    __atomic_fetch_add(&s->dfb_fired, 1, __ATOMIC_RELAXED);
    __atomic_fetch_add(&s->dfb_bin_fired[dfb_bin(env, seat, opp)], 1, __ATOMIC_RELAXED);
    return s->dfb_macro;
}

static unsigned int mix_seed(unsigned int seed, int episode, int decision, int k, int n) {
    unsigned int x = seed;
    x = x * 1664525u + (unsigned int)episode;
    x = x * 1664525u + (unsigned int)decision;
    x = x * 1664525u + (unsigned int)k;
    x = x * 1664525u + (unsigned int)n;
    x ^= x >> 16;
    return x ? x : 1u;
}

#include <time.h>
static long long tm_now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (long long)t.tv_sec * 1000000000LL + (long long)t.tv_nsec;
}
static double tm_since_ms(const struct timespec *a) {
    struct timespec b;
    clock_gettime(CLOCK_MONOTONIC, &b);
    return (double)(b.tv_sec - a->tv_sec) * 1e3 + (double)(b.tv_nsec - a->tv_nsec) / 1e6;
}
/* 16.8. A bucket costs two clock reads when the runtime switch is on and a branch when it is off. */
#define TM_START(on, a) struct timespec a = {0, 0}; if (on) clock_gettime(CLOCK_MONOTONIC, &a)
#define TM_ADD(on, acc, a) do { if (on) (acc) += tm_since_ms(&(a)); } while (0)

#ifdef FICE_SEARCH_PROFILE
/* Task 8.10b2. clock_gettime buckets for one decision. Off unless the
 * bench binary is built with -DFICE_SEARCH_PROFILE. The hot path does
 * not compile these in. */
static double sp_live, sp_belief, sp_self, sp_opp, sp_step, sp_bind, sp_rebuild, sp_thread;
static int sp_n, sp_ready;

FSR_LINK void search_profile_reset(void) {
    sp_live = sp_belief = sp_self = sp_opp = sp_step = sp_bind = sp_rebuild = sp_thread = 0.0;
    sp_n = sp_ready = 0;
}

static double sp_span(const struct timespec *a, const struct timespec *b) {
    return (double)(b->tv_sec - a->tv_sec) * 1e3 + (double)(b->tv_nsec - a->tv_nsec) / 1e6;
}

static void sp_add(double *slot, const struct timespec *a) {
    struct timespec b;
    clock_gettime(CLOCK_MONOTONIC, &b);
    *slot += sp_span(a, &b);
}

/* Self rows, then opponent rows. Each row's state updates once, the same
 * as the fused forward. The two times are the rollout policy forwards. */
static void search_forward_split(SearchWorker *w, int slice) {
    struct timespec a;
    const float **saved;
    int j;
    if (slice < 1) return;
    saved = malloc((size_t)slice * sizeof(*saved));
    if (saved == NULL) {
        struct timespec b;
        double half;
        clock_gettime(CLOCK_MONOTONIC, &a);
        fice_policy_forward_rows(w->policy, w->obs, slice * 2);
        clock_gettime(CLOCK_MONOTONIC, &b);
        half = sp_span(&a, &b) * 0.5;
        w->sp_self += half;
        w->sp_opp += half;
        return;
    }
    for (j = 0; j < slice; ++j) saved[j] = w->obs[slice + j];
    for (j = 0; j < slice; ++j) w->obs[slice + j] = NULL;
    clock_gettime(CLOCK_MONOTONIC, &a);
    fice_policy_forward_rows(w->policy, w->obs, slice * 2);
    sp_add(&w->sp_self, &a);
    for (j = 0; j < slice; ++j) w->obs[slice + j] = saved[j];
    for (j = 0; j < slice; ++j) saved[j] = w->obs[j];
    for (j = 0; j < slice; ++j) w->obs[j] = NULL;
    clock_gettime(CLOCK_MONOTONIC, &a);
    fice_policy_forward_rows(w->policy, w->obs, slice * 2);
    sp_add(&w->sp_opp, &a);
    for (j = 0; j < slice; ++j) w->obs[j] = saved[j];
    free(saved);
}

FSR_LINK void search_profile_print(const FiceSearch *s) {
    double n = sp_n > 0 ? (double)sp_n : 1.0;
    int i;
    printf("search_profile n %d ready %d opp_n %d live %.6f belief %.6f "
           "belief_each %.6f roll_self %.6f "
           "roll_opp %.6f step %.6f bind %.6f rebuild %.6f thread %.6f",
           sp_n, sp_ready, s != NULL && s->opp_n > 0 ? s->opp_n : 1,
           sp_live / n, sp_belief / n,
           (sp_belief / n) / (double)(s != NULL && s->opp_n > 0 ? s->opp_n : 1),
           sp_self / n, sp_opp / n,
           sp_step / n, sp_bind / n, sp_rebuild / n, sp_thread / n);
    if (s != NULL && s->threat_q > 0) {
        printf(" threat_fired %d threat_none %d", s->threat_fired, s->threat_none);
        for (i = 0; i < FICE_NUM_ISSUABLE; ++i) {
            if (s->threat_by_action[i] <= 0) continue;
            printf(" %s %d", fice_action_names[fice_issuable[i]], s->threat_by_action[i]);
        }
    }
    printf("\n");
}
#endif

/* Task 11.6. One line, beside the search profile: how often a threat
 * particle fired, how often the hidden window had no legal threat, and
 * the fired actions by name. Quiet when threat particles are off. */
FSR_LINK void search_threat_print(const FiceSearch *s) {
    int i;
    if (s == NULL || s->threat_q <= 0) return;
    printf("search_threat q %d fired %d none %d", s->threat_q, s->threat_fired, s->threat_none);
    for (i = 0; i < FICE_NUM_ISSUABLE; ++i) {
        if (s->threat_by_action[i] <= 0) continue;
        printf(" %s %d", fice_action_names[fice_issuable[i]], s->threat_by_action[i]);
    }
    printf("\n");
}

/* Separate from mix_seed so a particle draw cannot repeat a rollout seed. */
static unsigned int mix_particle(unsigned int seed, int episode, int decision, int p) {
    unsigned int x = seed ^ 0xA5A5A5A5u;
    x = x * 1664525u + (unsigned int)episode;
    x = x * 1664525u + (unsigned int)decision;
    x = x * 1664525u + (unsigned int)p + 1u;
    x ^= x >> 16;
    return x ? x : 1u;
}

/* Task 12.10b. Separate from mix_seed and mix_particle. k = 1 does not
 * call this. */
static unsigned int mix_member(unsigned int seed, int episode, int decision, int p) {
    unsigned int x = seed ^ 0x3C6EF35Fu;
    x = x * 1664525u + (unsigned int)episode;
    x = x * 1664525u + (unsigned int)decision;
    x = x * 1664525u + (unsigned int)p + 1u;
    x ^= x >> 16;
    return x ? x : 1u;
}

/* Highest prior first. Equal priors keep the lower action index, the
 * same tie the argmax path keeps (strict >). */
static int select_top_k(const float *probs, const unsigned char *mask, int k,
                        int *actions, float *priors) {
    int order[FICE_NUM_MACROS];
    int n = 0, i, take;
    for (i = 0; i < FICE_NUM_MACROS; ++i) if (mask[i]) order[n++] = i;
    for (i = 1; i < n; ++i) {
        int action = order[i];
        int j = i;
        while (j > 0 && probs[order[j - 1]] < probs[action]) {
            order[j] = order[j - 1];
            --j;
        }
        order[j] = action;
    }
    take = k < n ? k : n;
    for (i = 0; i < take; ++i) {
        actions[i] = order[i];
        priors[i] = probs[order[i]];
    }
    return take;
}

static void bind_rollout(RolloutScratch *scratch, const Env *src) {
    Env *dst = &scratch->env;
    int i;
    memcpy(dst, src, sizeof(*dst));
    /* Task 12.1. The copy is a rollout. A live frozen-search pointer would
     * call back into search from puf_step. The live env keeps the pointer. */
    fice_env_clear_frozen(dst);
    /* 16.0b. Rollouts are the search's own model: the wrapper is off there.
     * hold_on stays, so a decision in progress keeps its key of record. */
    dst->guard_mode = FICE_GUARD_OFF;
    dst->hold_forced_on[0] = dst->hold_forced_on[1] = false;
    for (i = 0; i < 2; ++i) {
        memcpy(scratch->obs[i], src->agents[i].observations, sizeof(scratch->obs[i]));
        scratch->action[i] = src->agents[i].actions[0];
        scratch->reward[i] = 0.0f;
        scratch->terminal[i] = 0.0f;
        if (src->agents[i].action_mask != NULL)
            memcpy(scratch->mask[i], src->agents[i].action_mask, FICE_NUM_MACROS);
        dst->agents[i].observations = scratch->obs[i];
        dst->agents[i].actions = &scratch->action[i];
        dst->agents[i].rewards = &scratch->reward[i];
        dst->agents[i].terminals = &scratch->terminal[i];
        dst->agents[i].action_mask = scratch->mask[i];
    }
    /* The copy shares src->chars through game.s.f[i].data. That data is
     * read-only for the life of the live Env. The log and the trace file
     * stay with the live Env. A copied boundary_reached is the live
     * episode's flag, not this rollout's, and would end it on frame 1.
     * round_boundary_reached stays: the lead projection reads it before
     * its first step, at a round's first decision. */
    dst->trace = NULL;
    dst->boundary_reached = 0;
}

/* Own HP change minus opponent HP change over `horizon` frames. The
 * candidate is this seat's first decision; later decisions sample.
 * A round that ends mid-rollout is scored from round_end_hp, because
 * puf_step has already restored full HP by the time it returns. */
static float rollout_score(RolloutScratch *scratch, const Env *live,
                           FicePolicy *self_pol, FicePolicy *opp_pol,
                           const void *self_before, const void *opp_before,
                           int seat, int opponent_seat, int candidate, int horizon,
                           unsigned int rng_seed) {
    Env *env = &scratch->env;
    unsigned int rng = rng_seed;
    int frame, d_own = 0, d_opp = 0;
#ifdef FICE_SEARCH_PROFILE
    {
        struct timespec sp_a;
        clock_gettime(CLOCK_MONOTONIC, &sp_a);
        bind_rollout(scratch, live);
        sp_add(&sp_bind, &sp_a);
    }
#else
    bind_rollout(scratch, live);
#endif
    env->rng = rng_seed;
    fice_policy_state_load(self_pol, self_before);
    fice_policy_state_load(opp_pol, opp_before);
    for (frame = 0; frame < horizon; ++frame) {
        int own_before, opp_hp_before, own_after, opp_after;
        if (env->decision_tick % env->action_repeat == 0) {
            int own_action, opp_action;
            if (frame == 0) {
#ifdef FICE_SEARCH_PROFILE
                struct timespec sp_a;
                clock_gettime(CLOCK_MONOTONIC, &sp_a);
#endif
                fice_policy_observe(self_pol, env->agents[seat].observations, env->masks[seat], NULL);
#ifdef FICE_SEARCH_PROFILE
                sp_add(&sp_self, &sp_a);
                clock_gettime(CLOCK_MONOTONIC, &sp_a);
#endif
                own_action = candidate;
                opp_action = fice_policy_act(opp_pol, env->agents[opponent_seat].observations,
                                             env->masks[opponent_seat], &rng);
#ifdef FICE_SEARCH_PROFILE
                sp_add(&sp_opp, &sp_a);
#endif
            } else {
#ifdef FICE_SEARCH_PROFILE
                struct timespec sp_a;
                clock_gettime(CLOCK_MONOTONIC, &sp_a);
#endif
                own_action = fice_policy_act(self_pol, env->agents[seat].observations,
                                             env->masks[seat], &rng);
#ifdef FICE_SEARCH_PROFILE
                sp_add(&sp_self, &sp_a);
                clock_gettime(CLOCK_MONOTONIC, &sp_a);
#endif
                opp_action = fice_policy_act(opp_pol, env->agents[opponent_seat].observations,
                                             env->masks[opponent_seat], &rng);
#ifdef FICE_SEARCH_PROFILE
                sp_add(&sp_opp, &sp_a);
#endif
            }
            if (seat == 0) {
                scratch->action[0] = (float)own_action;
                scratch->action[1] = (float)opp_action;
            } else {
                scratch->action[1] = (float)own_action;
                scratch->action[0] = (float)opp_action;
            }
        } else {
#ifdef FICE_SEARCH_PROFILE
            struct timespec sp_a;
            clock_gettime(CLOCK_MONOTONIC, &sp_a);
#endif
            fice_policy_observe(self_pol, env->agents[seat].observations, env->masks[seat], NULL);
#ifdef FICE_SEARCH_PROFILE
            sp_add(&sp_self, &sp_a);
            clock_gettime(CLOCK_MONOTONIC, &sp_a);
#endif
            fice_policy_observe(opp_pol, env->agents[opponent_seat].observations,
                                env->masks[opponent_seat], NULL);
#ifdef FICE_SEARCH_PROFILE
            sp_add(&sp_opp, &sp_a);
#endif
        }
        own_before = env->game.s.f[seat].hp;
        opp_hp_before = env->game.s.f[opponent_seat].hp;
#ifdef FICE_SEARCH_PROFILE
        {
            struct timespec sp_a;
            clock_gettime(CLOCK_MONOTONIC, &sp_a);
            puf_step(env);
            sp_add(&sp_step, &sp_a);
        }
#else
        puf_step(env);
#endif
        if (env->boundary_reached || env->round_boundary_reached) {
            own_after = env->round_end_hp[seat];
            opp_after = env->round_end_hp[opponent_seat];
        } else {
            own_after = env->game.s.f[seat].hp;
            opp_after = env->game.s.f[opponent_seat].hp;
        }
        d_own += own_after - own_before;
        d_opp += opp_after - opp_hp_before;
        if (env->boundary_reached) break;
        if (env->round_boundary_reached) {
            fice_policy_reset(self_pol);
            fice_policy_reset(opp_pol);
        }
    }
    return (float)(d_own - d_opp);
}

/* Task 8.1b. One batched policy per thread, sized for a slice of the
 * K·N rollouts. Rebuilt when K, N, the thread count or the weight
 * source changes. The policies share src's weights and do not free them. */

static void search_pool_stop(FiceSearch *s);

static void search_workers_free_arrays(SearchWorker *workers, int n) {
    int t;
    if (workers == NULL) return;
    for (t = 0; t < n; ++t) {
        SearchWorker *w = &workers[t];
        fice_policy_free(w->policy);
        fice_policy_free(w->opp_policy);
        {
            int m;
            for (m = 0; m < FICE_SEARCH_OPP_MAX; ++m)
                fice_policy_free(w->opp_policies[m]);
        }
        free(w->row_member);
        free(w->scratch);
        free(w->obs);
        free(w->running);
        free(w->rngs);
        free(w->d_own);
        free(w->d_opp);
        free(w->candidate);
        free(w->saw_round);
        free(w->extend_stop);
        free(w->extend_target);
        free(w->extend_pad_fail);
        free(w->extend_rows);
        free(w->extend_hit);
        free(w->extend_act);
        free(w->extend_hk);
    }
    free(workers);
}

static void search_workers_clear_active(FiceSearch *s) {
    s->workers = NULL;
    s->worker_n = 0;
    s->worker_threads = 0;
    s->worker_kn = 0;
    s->worker_src = NULL;
    s->worker_opp = NULL;
    s->worker_opp_n = 0;
    memset(s->worker_opp_m, 0, sizeof(s->worker_opp_m));
}

FSR_LINK void search_workers_release(FiceSearch *s) {
    int i;
    /* The coordinator's first search_choose builds this pool. Joining the
     * lead thread from itself deadlocks (L = 1: that search is the first
     * one, before any decision on the main thread has created workers). */
    if (!(s->lead_inited && pthread_equal(pthread_self(), s->lead_thread)))
        search_lead_stop(s);
    search_pool_stop(s);
    for (i = 0; i < s->worker_park_n; ++i) {
        search_workers_free_arrays(s->worker_park[i].workers, s->worker_park[i].n);
        memset(&s->worker_park[i], 0, sizeof(s->worker_park[i]));
    }
    s->worker_park_n = 0;
    search_workers_free_arrays(s->workers, s->worker_n);
    search_workers_clear_active(s);
}

static void search_slice_bounds(int count, int threads, int t, int *begin, int *end) {
    int base = count / threads;
    int rem = count % threads;
    int size = base + (t < rem ? 1 : 0);
    *begin = t * base + (t < rem ? t : rem);
    *end = *begin + size;
}

static int search_workers_same(const FiceSearch *s, FicePolicy *src, int threads, int kn) {
    int m;
    if (s->workers == NULL || s->worker_threads != threads || s->worker_kn != kn
        || s->worker_src != src)
        return 0;
    if (s->opp_n > 1) {
        if (s->worker_opp_n != s->opp_n) return 0;
        for (m = 0; m < s->opp_n; ++m)
            if (s->worker_opp_m[m] != s->opp_m[m].roll_opp) return 0;
        return 1;
    }
    return s->worker_opp == (s->opp_model ? s->roll_opp : NULL) && s->worker_opp_n <= 1;
}

static int search_park_matches(const FiceSearch *s, int slot, const FicePolicy *src,
                               int threads, int kn) {
    const FicePolicy *want = s->opp_model ? s->roll_opp : NULL;
    int m;
    if (slot < 0 || slot >= s->worker_park_n || s->worker_park[slot].workers == NULL)
        return 0;
    if (s->worker_park[slot].threads != threads || s->worker_park[slot].kn != kn
        || s->worker_park[slot].src != src)
        return 0;
    if (s->opp_n > 1) {
        if (s->worker_park[slot].opp_n != s->opp_n) return 0;
        for (m = 0; m < s->opp_n; ++m)
            if (s->worker_park[slot].opp_m[m] != s->opp_m[m].roll_opp) return 0;
        return 1;
    }
    return s->worker_park[slot].opp == want && s->worker_park[slot].opp_n <= 1;
}

static void search_workers_stash(FiceSearch *s) {
    int slot, m;
    if (s->workers == NULL) return;
    if (s->worker_park_n >= FICE_SEARCH_OPP_MAX) {
        search_workers_free_arrays(s->workers, s->worker_n);
        search_workers_clear_active(s);
        return;
    }
    slot = s->worker_park_n++;
    memset(&s->worker_park[slot], 0, sizeof(s->worker_park[slot]));
    s->worker_park[slot].workers = s->workers;
    s->worker_park[slot].n = s->worker_n;
    s->worker_park[slot].threads = s->worker_threads;
    s->worker_park[slot].kn = s->worker_kn;
    s->worker_park[slot].opp_n = s->worker_opp_n;
    s->worker_park[slot].src = s->worker_src;
    s->worker_park[slot].opp = s->worker_opp;
    for (m = 0; m < FICE_SEARCH_OPP_MAX; ++m)
        s->worker_park[slot].opp_m[m] = s->worker_opp_m[m];
    search_workers_clear_active(s);
}

/* Swap a parked set of the requested shape into place. The set that was
 * active, if any, takes the freed slot. The pool stays up. */
static int search_workers_recall(FiceSearch *s, const FicePolicy *src, int threads, int kn) {
    int i, m;
    for (i = 0; i < s->worker_park_n; ++i) {
        SearchWorker *pw;
        int pn, pthreads, pkn, popp_n;
        const FicePolicy *psrc, *popp, *pm[FICE_SEARCH_OPP_MAX];
        if (!search_park_matches(s, i, src, threads, kn)) continue;
        pw = s->worker_park[i].workers;
        pn = s->worker_park[i].n;
        pthreads = s->worker_park[i].threads;
        pkn = s->worker_park[i].kn;
        popp_n = s->worker_park[i].opp_n;
        psrc = s->worker_park[i].src;
        popp = s->worker_park[i].opp;
        for (m = 0; m < FICE_SEARCH_OPP_MAX; ++m)
            pm[m] = s->worker_park[i].opp_m[m];
        if (s->workers == NULL) {
            memmove(&s->worker_park[i], &s->worker_park[i + 1],
                    (size_t)(s->worker_park_n - i - 1) * sizeof(s->worker_park[i]));
            s->worker_park_n--;
            memset(&s->worker_park[s->worker_park_n], 0, sizeof(s->worker_park[0]));
        } else {
            s->worker_park[i].workers = s->workers;
            s->worker_park[i].n = s->worker_n;
            s->worker_park[i].threads = s->worker_threads;
            s->worker_park[i].kn = s->worker_kn;
            s->worker_park[i].opp_n = s->worker_opp_n;
            s->worker_park[i].src = s->worker_src;
            s->worker_park[i].opp = s->worker_opp;
            for (m = 0; m < FICE_SEARCH_OPP_MAX; ++m)
                s->worker_park[i].opp_m[m] = s->worker_opp_m[m];
        }
        s->workers = pw;
        s->worker_n = pn;
        s->worker_threads = pthreads;
        s->worker_kn = pkn;
        s->worker_opp_n = popp_n;
        s->worker_src = psrc;
        s->worker_opp = popp;
        for (m = 0; m < FICE_SEARCH_OPP_MAX; ++m)
            s->worker_opp_m[m] = pm[m];
        s->worker_recalls++;
        return 1;
    }
    return 0;
}

static int search_workers_ensure(FiceSearch *s, FicePolicy *src, int rows) {
    int kn = rows > 0 ? rows : (s->k + s->guard) * s->n;
    int threads, t;
    if (src == NULL || kn < 1) return -1;
    threads = s->threads < kn ? s->threads : kn;
    if (threads < 1) threads = 1;
    if (search_workers_same(s, src, threads, kn))
        return 0;
    /* Robust scoring asks for one more candidate than K when a0 is outside
     * the top 3. Park the previous model's rows instead of freeing them.
     * The shipped path still releases, and its row count is unchanged. */
    if (s->robust_paired && search_workers_recall(s, src, threads, kn))
        return 0;
    if (s->robust_paired)
        search_workers_stash(s);
    else
        search_workers_release(s);
    s->workers = (SearchWorker *)calloc((size_t)threads, sizeof(*s->workers));
    if (s->workers == NULL) return -1;
    s->worker_n = threads;
    s->worker_threads = threads;
    s->worker_kn = kn;
    s->worker_src = src;
    s->worker_opp = s->opp_model ? s->roll_opp : NULL;
    s->worker_opp_n = s->opp_n > 1 ? s->opp_n : 0;
    if (s->opp_n > 1) {
        int m;
        for (m = 0; m < s->opp_n; ++m)
            s->worker_opp_m[m] = s->opp_m[m].roll_opp;
    }
    for (t = 0; t < threads; ++t) {
        int begin, end;
        SearchWorker *w = &s->workers[t];
        search_slice_bounds(kn, threads, t, &begin, &end);
        w->cap = end - begin;
        if (w->cap < 1) continue;
        if (s->opp_n > 1) {
            int m;
            w->policy = fice_policy_batch_share(src, w->cap);
            for (m = 0; m < s->opp_n; ++m) {
                w->opp_policies[m] = fice_policy_batch_share(s->opp_m[m].roll_opp, w->cap);
                if (w->opp_policies[m] == NULL) {
                    search_workers_release(s);
                    return -1;
                }
            }
            w->row_member = (int *)calloc((size_t)w->cap, sizeof(int));
            if (w->row_member == NULL) {
                search_workers_release(s);
                return -1;
            }
        } else if (s->opp_model) {
            w->policy = fice_policy_batch_share(src, w->cap);
            w->opp_policy = fice_policy_batch_share(s->roll_opp, w->cap);
            if (w->opp_policy == NULL) {
                search_workers_release(s);
                return -1;
            }
        } else {
            w->policy = fice_policy_batch_share(src, w->cap * 2);
        }
        w->scratch = (RolloutScratch *)calloc((size_t)w->cap, sizeof(RolloutScratch));
        w->obs = (const float **)calloc((size_t)w->cap * 2, sizeof(*w->obs));
        w->running = (int *)calloc((size_t)w->cap, sizeof(int));
        w->rngs = (unsigned int *)calloc((size_t)w->cap, sizeof(unsigned int));
        w->d_own = (int *)calloc((size_t)w->cap, sizeof(int));
        w->d_opp = (int *)calloc((size_t)w->cap, sizeof(int));
        w->candidate = (int *)calloc((size_t)w->cap, sizeof(int));
        w->saw_round = (int *)calloc((size_t)w->cap, sizeof(int));
        w->extend_stop = (int *)calloc((size_t)w->cap, sizeof(int));
        w->extend_target = (int *)calloc((size_t)w->cap, sizeof(int));
        w->extend_pad_fail = (int *)calloc((size_t)w->cap, sizeof(int));
        w->extend_rows = (int *)calloc((size_t)w->cap, sizeof(int));
        w->extend_hit = (int *)calloc((size_t)w->cap, sizeof(int));
        w->extend_act = (int *)calloc((size_t)w->cap, sizeof(int));
        w->extend_hk = (int *)calloc((size_t)w->cap, sizeof(int));
        if (w->policy == NULL || w->scratch == NULL || w->obs == NULL || w->running == NULL
            || w->rngs == NULL || w->d_own == NULL || w->d_opp == NULL || w->candidate == NULL
            || w->saw_round == NULL || w->extend_stop == NULL || w->extend_target == NULL
            || w->extend_pad_fail == NULL || w->extend_rows == NULL || w->extend_hit == NULL
            || w->extend_act == NULL || w->extend_hk == NULL) {
            search_workers_release(s);
            return -1;
        }
    }
    return 0;
}

/* Task 12.10b. Opponent rows grouped by member. Each member's net only
 * sees its own rows. Never falls back to roll_self. */
static void search_extend_phase1_job(FiceSearch *s, SearchSlice *job);
static void search_extend_pad_job(FiceSearch *s, SearchSlice *job);

static void search_run_slice_mix(FiceSearch *s, SearchSlice *job) {
    int tmon = s->timing;
    SearchWorker *w = &s->workers[job->worker];
    int slice = job->end - job->begin;
    int i, frame, m;
    (void)tmon;
    if (slice <= 0) return;
    w->work_frames = 0;
    w->work_forwards = 0;
    if (w->saw_round != NULL)
        memset(w->saw_round, 0, (size_t)slice * sizeof(int));
    for (i = 0; i < slice; ++i) {
        int r = slice_row(job, i);
        int action_i = r / job->n_per;
        int n = r - action_i * job->n_per;
        int ck = action_i;
        int particle = job->nstarts > 0 ? n % job->nstarts : 0;
        int member = 0;
        int seed_k;
        unsigned int seed;
        Env *env;
        if (s->robust_paired && s->robust_group > 0) {
            member = action_i / s->robust_group;
            ck = action_i - member * s->robust_group;
        } else if (s->particle_member != NULL && particle >= 0) {
            member = s->particle_member[particle];
        }
        if (member < 0 || member >= s->opp_n) member = 0;
        seed_k = (s->robust_paired || s->crn) ? 0 : ck;
        seed = mix_seed(job->game_seed, job->episode, job->decision, seed_k, n);
        if (s->robust_capture && (s->robust_paired || s->crn) && s->robust_seed_n < 96) {
            int at = s->robust_seed_n++;
            s->robust_seed_val[at] = seed;
            s->robust_seed_k[at] = (unsigned char)ck;
            s->robust_seed_part[at] = (unsigned char)n;
            s->robust_seed_model[at] = (unsigned char)member;
        }
        w->row_member[i] = member;
#ifdef FICE_SEARCH_PROFILE
        {
            struct timespec sp_a;
            clock_gettime(CLOCK_MONOTONIC, &sp_a);
            bind_rollout(&w->scratch[i], job->starts[n % job->nstarts]);
            sp_add(&w->sp_bind, &sp_a);
        }
#else
        {
            TM_START(tmon, tm_a);
            bind_rollout(&w->scratch[i], job->starts[n % job->nstarts]);
            TM_ADD(tmon, w->tm_bind, tm_a);
        }
#endif
        env = &w->scratch[i].env;
        env->rng = seed;
        w->rngs[i] = seed;
        w->running[i] = 1;
        w->d_own[i] = 0;
        w->d_opp[i] = 0;
        w->candidate[i] = job->actions[action_i];
        fice_policy_row_state_load(w->policy, i, job->self_before);
        fice_policy_row_state_load(w->opp_policies[member], i, job->opp_befores[member]);
    }
    for (frame = 0; frame < job->horizon; ++frame) {
        int any = 0;
        for (i = 0; i < slice; ++i) {
            if (!w->running[i]) {
                w->obs[i] = NULL;
                w->obs[slice + i] = NULL;
                continue;
            }
            any = 1;
            w->obs[i] = w->scratch[i].env.agents[job->seat].observations;
            w->obs[slice + i] = w->scratch[i].env.agents[job->opp].observations;
        }
        if (!any) break;
#ifdef FICE_SEARCH_PROFILE
        {
            struct timespec sp_a;
            clock_gettime(CLOCK_MONOTONIC, &sp_a);
            fice_policy_forward_rows(w->policy, w->obs, slice);
            sp_add(&w->sp_self, &sp_a);
            clock_gettime(CLOCK_MONOTONIC, &sp_a);
            for (m = 0; m < s->opp_n; ++m) {
                for (i = 0; i < slice; ++i) {
                    if (w->running[i] && w->row_member[i] == m)
                        w->obs[slice + i] = w->scratch[i].env.agents[job->opp].observations;
                    else
                        w->obs[slice + i] = NULL;
                }
                fice_policy_forward_rows(w->opp_policies[m], w->obs + slice, slice);
            }
            sp_add(&w->sp_opp, &sp_a);
        }
#else
        {
            TM_START(tmon, tm_a);
            fice_policy_forward_rows(w->policy, w->obs, slice);
            TM_ADD(tmon, w->tm_self, tm_a);
        }
        {
            TM_START(tmon, tm_a);
            for (m = 0; m < s->opp_n; ++m) {
                for (i = 0; i < slice; ++i) {
                    if (w->running[i] && w->row_member[i] == m)
                        w->obs[slice + i] = w->scratch[i].env.agents[job->opp].observations;
                    else
                        w->obs[slice + i] = NULL;
                }
                fice_policy_forward_rows(w->opp_policies[m], w->obs + slice, slice);
            }
            TM_ADD(tmon, w->tm_opp, tm_a);
        }
#endif
        for (i = 0; i < slice; ++i) {
            Env *env;
            int own_before, opp_before, own_after, opp_after;
            int own_action, opp_action;
            FicePolicy *op;
            if (!w->running[i]) continue;
            env = &w->scratch[i].env;
            op = w->opp_policies[w->row_member[i]];
            if (env->decision_tick % env->action_repeat == 0) {
                if (frame == 0) {
                    own_action = w->candidate[i];
                    opp_action = fice_policy_row_act(op, i, env->masks[job->opp], &w->rngs[i]);
                } else {
                    own_action = fice_policy_row_act(w->policy, i, env->masks[job->seat], &w->rngs[i]);
                    opp_action = fice_policy_row_act(op, i, env->masks[job->opp], &w->rngs[i]);
                }
                if (s->dfb)
                    opp_action = dfb_apply(s, env, env->masks[job->opp], job->seat, job->opp, opp_action,
                                           &w->rngs[i]);
                if (job->seat == 0) {
                    w->scratch[i].action[0] = (float)own_action;
                    w->scratch[i].action[1] = (float)opp_action;
                } else {
                    w->scratch[i].action[1] = (float)own_action;
                    w->scratch[i].action[0] = (float)opp_action;
                }
            }
            own_before = env->game.s.f[job->seat].hp;
            opp_before = env->game.s.f[job->opp].hp;
#ifdef FICE_SEARCH_PROFILE
            {
                struct timespec sp_a;
                clock_gettime(CLOCK_MONOTONIC, &sp_a);
                puf_step(env);
                sp_add(&w->sp_step, &sp_a);
            }
#else
            {
                TM_START(tmon, tm_a);
                puf_step(env);
                TM_ADD(tmon, w->tm_step, tm_a);
            }
#endif
            if (env->boundary_reached || env->round_boundary_reached) {
                own_after = env->round_end_hp[job->seat];
                opp_after = env->round_end_hp[job->opp];
            } else {
                own_after = env->game.s.f[job->seat].hp;
                opp_after = env->game.s.f[job->opp].hp;
            }
            w->d_own[i] += own_after - own_before;
            w->d_opp[i] += opp_after - opp_before;
            w->work_frames++;
            w->work_forwards += 2;
            if (s->extend_step > 0 && w->saw_round != NULL
                && (env->boundary_reached || env->round_boundary_reached))
                w->saw_round[i] = 1;
            if (env->boundary_reached) w->running[i] = 0;
            else if (env->round_boundary_reached) {
                fice_policy_row_reset(w->policy, i);
                fice_policy_row_reset(op, i);
            }
        }
    }
    for (i = 0; i < slice; ++i)
        job->scores[slice_row(job, i)] = (int)(float)(w->d_own[i] - w->d_opp[i]);
    search_extend_phase1_job(s, job);
}

/* Lockstep over this thread's rollouts. Rows 0..slice-1 are the searching
 * seat, rows slice..2*slice-1 the opponent model. A rollout that ends drops
 * both of its rows out of later forwards. */
static void search_run_slice(FiceSearch *s, SearchSlice *job) {
    int tmon = s->timing;
    SearchWorker *w = &s->workers[job->worker];
    int slice = job->end - job->begin;
    int i, frame;
    (void)tmon;
    FicePolicy *op;
    int ob;
    if (slice > 0) {
        w->work_frames = 0;
        w->work_forwards = 0;
        if (w->saw_round != NULL)
            memset(w->saw_round, 0, (size_t)slice * sizeof(int));
    }
    if (s->opp_n > 1) {
        search_run_slice_mix(s, job);
        return;
    }
    op = w->opp_policy != NULL ? w->opp_policy : w->policy;
    ob = w->opp_policy != NULL ? 0 : slice;
    if (slice <= 0) return;
    for (i = 0; i < slice; ++i) {
        int r = slice_row(job, i);
        int k = r / job->n_per;
        int n = r - k * job->n_per;
        int seed_k = (s->robust_paired || s->crn) ? 0 : k;
        unsigned int seed = mix_seed(job->game_seed, job->episode, job->decision, seed_k, n);
        if (s->robust_capture && (s->robust_paired || s->crn) && s->robust_seed_n < 96) {
            int at = s->robust_seed_n++;
            s->robust_seed_val[at] = seed;
            s->robust_seed_k[at] = (unsigned char)k;
            s->robust_seed_part[at] = (unsigned char)n;
            s->robust_seed_model[at] = (unsigned char)s->robust_model_i;
        }
        Env *env;
#ifdef FICE_SEARCH_PROFILE
        {
            struct timespec sp_a;
            clock_gettime(CLOCK_MONOTONIC, &sp_a);
            bind_rollout(&w->scratch[i], job->starts[n % job->nstarts]);
            sp_add(&w->sp_bind, &sp_a);
        }
#else
        {
            TM_START(tmon, tm_a);
            bind_rollout(&w->scratch[i], job->starts[n % job->nstarts]);
            TM_ADD(tmon, w->tm_bind, tm_a);
        }
#endif
        env = &w->scratch[i].env;
        env->rng = seed;
        w->rngs[i] = seed;
        w->running[i] = 1;
        w->d_own[i] = 0;
        w->d_opp[i] = 0;
        w->candidate[i] = job->actions[k];
        fice_policy_row_state_load(w->policy, i, job->self_before);
        fice_policy_row_state_load(op, ob + i, job->opp_before);
    }
    for (frame = 0; frame < job->horizon; ++frame) {
        int any = 0;
        for (i = 0; i < slice; ++i) {
            if (!w->running[i]) {
                w->obs[i] = NULL;
                w->obs[slice + i] = NULL;
                continue;
            }
            any = 1;
            w->obs[i] = w->scratch[i].env.agents[job->seat].observations;
            w->obs[slice + i] = w->scratch[i].env.agents[job->opp].observations;
        }
        if (!any) break;
        if (w->opp_policy != NULL) {
            TM_START(tmon, tm_a);
            fice_policy_forward_rows(w->policy, w->obs, slice);
            fice_policy_forward_rows(w->opp_policy, w->obs + slice, slice);
            TM_ADD(tmon, w->tm_fwd, tm_a);
        } else {
#ifdef FICE_SEARCH_PROFILE
            search_forward_split(w, slice);
#else
            {
                TM_START(tmon, tm_a);
                fice_policy_forward_rows(w->policy, w->obs, slice * 2);
                TM_ADD(tmon, w->tm_fwd, tm_a);
            }
#endif
        }
        for (i = 0; i < slice; ++i) {
            Env *env;
            int own_before, opp_before, own_after, opp_after;
            int own_action, opp_action;
            if (!w->running[i]) continue;
            env = &w->scratch[i].env;
            if (env->decision_tick % env->action_repeat == 0) {
                if (frame == 0) {
                    own_action = w->candidate[i];
                    opp_action = fice_policy_row_act(op, ob + i, env->masks[job->opp], &w->rngs[i]);
                } else {
                    own_action = fice_policy_row_act(w->policy, i, env->masks[job->seat], &w->rngs[i]);
                    opp_action = fice_policy_row_act(op, ob + i, env->masks[job->opp], &w->rngs[i]);
                }
                if (s->dfb)
                    opp_action = dfb_apply(s, env, env->masks[job->opp], job->seat, job->opp, opp_action,
                                           &w->rngs[i]);
                if (job->seat == 0) {
                    w->scratch[i].action[0] = (float)own_action;
                    w->scratch[i].action[1] = (float)opp_action;
                } else {
                    w->scratch[i].action[1] = (float)own_action;
                    w->scratch[i].action[0] = (float)opp_action;
                }
            }
            own_before = env->game.s.f[job->seat].hp;
            opp_before = env->game.s.f[job->opp].hp;
#ifdef FICE_SEARCH_PROFILE
            {
                struct timespec sp_a;
                clock_gettime(CLOCK_MONOTONIC, &sp_a);
                puf_step(env);
                sp_add(&w->sp_step, &sp_a);
            }
#else
            {
                TM_START(tmon, tm_a);
                puf_step(env);
                TM_ADD(tmon, w->tm_step, tm_a);
            }
#endif
            if (env->boundary_reached || env->round_boundary_reached) {
                own_after = env->round_end_hp[job->seat];
                opp_after = env->round_end_hp[job->opp];
            } else {
                own_after = env->game.s.f[job->seat].hp;
                opp_after = env->game.s.f[job->opp].hp;
            }
            w->d_own[i] += own_after - own_before;
            w->d_opp[i] += opp_after - opp_before;
            w->work_frames++;
            w->work_forwards += 2;
            if (s->extend_step > 0 && w->saw_round != NULL
                && (env->boundary_reached || env->round_boundary_reached))
                w->saw_round[i] = 1;
            if (env->boundary_reached) w->running[i] = 0;
            else if (env->round_boundary_reached) {
                fice_policy_row_reset(w->policy, i);
                fice_policy_row_reset(op, ob + i);
            }
        }
    }
    for (i = 0; i < slice; ++i)
        job->scores[slice_row(job, i)] = (int)(float)(w->d_own[i] - w->d_opp[i]);
    search_extend_phase1_job(s, job);
}

static void search_pool_stop(FiceSearch *s) {
    int i;
    if (!s->pool_inited) return;
    pthread_mutex_lock(&s->pool_mu);
    s->pool_stop = 1;
    pthread_cond_broadcast(&s->pool_wake);
    pthread_mutex_unlock(&s->pool_mu);
    for (i = 0; i < s->pool_n; ++i)
        pthread_join(s->pool_threads[i], NULL);
    free(s->pool_threads);
    free(s->pool_args);
    pthread_mutex_destroy(&s->pool_mu);
    pthread_cond_destroy(&s->pool_wake);
    pthread_cond_destroy(&s->pool_done);
    s->pool_threads = NULL;
    s->pool_args = NULL;
    s->pool_jobs = NULL;
    s->pool_n = 0;
    s->pool_stop = 0;
    s->pool_epoch = 0;
    s->pool_inited = 0;
}

static void *search_pool_main(void *arg) {
    SearchPoolArg *slot = (SearchPoolArg *)arg;
    FiceSearch *s = slot->owner;
    int index = slot->index;
    int seen = 0;
    int pass = 0;
    pthread_mutex_lock(&s->pool_mu);
    for (;;) {
        SearchSlice *job;
        while (!s->pool_stop && s->pool_epoch == seen)
            pthread_cond_wait(&s->pool_wake, &s->pool_mu);
        if (s->pool_stop) break;
        seen = s->pool_epoch;
        job = &s->pool_jobs[index];
        pass = s->extend_pass;
        pthread_mutex_unlock(&s->pool_mu);
        if (job->end != job->begin) {
            if (pass == 0) search_run_slice(s, job);
            else search_extend_pad_job(s, job);
        }
        pthread_mutex_lock(&s->pool_mu);
        s->pool_finished++;
        pthread_cond_signal(&s->pool_done);
    }
    pthread_mutex_unlock(&s->pool_mu);
    return NULL;
}

static int search_pool_ensure(FiceSearch *s, int nthreads) {
    int t;
    if (nthreads <= 1) return 0;
    if (s->pool_inited && s->pool_n == nthreads) return 0;
    search_pool_stop(s);
    if (pthread_mutex_init(&s->pool_mu, NULL) != 0) return -1;
    if (pthread_cond_init(&s->pool_wake, NULL) != 0) return -1;
    if (pthread_cond_init(&s->pool_done, NULL) != 0) return -1;
    s->pool_args = (SearchPoolArg *)calloc((size_t)nthreads, sizeof(*s->pool_args));
    s->pool_threads = (pthread_t *)calloc((size_t)nthreads, sizeof(*s->pool_threads));
    if (s->pool_args == NULL || s->pool_threads == NULL) return -1;
    s->pool_n = nthreads;
    s->pool_epoch = 0;
    s->pool_stop = 0;
    s->pool_inited = 1;
    for (t = 0; t < nthreads; ++t) {
        s->pool_args[t].owner = s;
        s->pool_args[t].index = t;
        if (pthread_create(&s->pool_threads[t], NULL, search_pool_main, &s->pool_args[t]) != 0)
            return -1;
    }
    return 0;
}

static FiceSearchFactorDiag *search_factor_dst(FiceSearch *s);
static void search_factor_return(FiceSearchFactorDiag *fd, int k, int n, float ret);

#ifdef FICE_SEARCH_STANDALONE
int fice_extend_common(const int *resolved, const int *blocked, int n, int base);
#else
static int fice_extend_common(const int *resolved, const int *blocked, int n, int base);
#endif

/* Everything after the forwards: sample, step, score. Shared by the
 * one-row and the batched paths, so they cannot drift apart. Returns 1 when
 * this frame crossed a round or match boundary. The caller does not step
 * again: the next round is a different episode. */
static int search_extend_advance_row(SearchWorker *w, SearchSlice *job, int i,
                                     FicePolicy *op, int op_row) {
    Env *env = &w->scratch[i].env;
    int own_before, opp_before, own_after, opp_after;
    int own_action, opp_action;
    if (env->decision_tick % env->action_repeat == 0) {
        own_action = fice_policy_row_act(w->policy, i, env->masks[job->seat], &w->rngs[i]);
        opp_action = fice_policy_row_act(op, op_row, env->masks[job->opp], &w->rngs[i]);
        if (job->seat == 0) {
            w->scratch[i].action[0] = (float)own_action;
            w->scratch[i].action[1] = (float)opp_action;
        } else {
            w->scratch[i].action[1] = (float)own_action;
            w->scratch[i].action[0] = (float)opp_action;
        }
    }
    own_before = env->game.s.f[job->seat].hp;
    opp_before = env->game.s.f[job->opp].hp;
    puf_step(env);
    if (env->boundary_reached || env->round_boundary_reached) {
        own_after = env->round_end_hp[job->seat];
        opp_after = env->round_end_hp[job->opp];
    } else {
        own_after = env->game.s.f[job->seat].hp;
        opp_after = env->game.s.f[job->opp].hp;
    }
    w->d_own[i] += own_after - own_before;
    w->d_opp[i] += opp_after - opp_before;
    return (env->boundary_reached || env->round_boundary_reached) ? 1 : 0;
}

/* One extension frame for one rollout that has already passed the base horizon. */
static int search_extend_step_row(SearchWorker *w, SearchSlice *job, int i,
                                  FicePolicy *op, int op_row) {
    Env *env = &w->scratch[i].env;
    int j;
    for (j = 0; j < w->cap * 2; ++j) w->obs[j] = NULL;
    w->obs[i] = env->agents[job->seat].observations;
    /* Reviewer fix (14.4a): with a separate opponent net op_row == i, so the
     * opponent's observation is set only after the searcher's forward below. */
    if (op == w->policy)
        w->obs[op_row] = env->agents[job->opp].observations;
    if (op == w->policy)
        fice_policy_forward_rows(w->policy, w->obs, op_row + 1);
    else {
        fice_policy_forward_rows(w->policy, w->obs, i + 1);
        for (j = 0; j < w->cap; ++j) w->obs[j] = NULL;
        w->obs[op_row] = env->agents[job->opp].observations;
        fice_policy_forward_rows(op, w->obs, op_row + 1);
    }
    return search_extend_advance_row(w, job, i, op, op_row);
}

static int search_extend_committed(const Env *env) {
    return fice_fighter_committed(&env->game.s.f[0])
        || fice_fighter_committed(&env->game.s.f[1]);
}

static void search_extend_opp(SearchWorker *w, int i, FicePolicy **op, int *op_row) {
    if (w->opp_policy != NULL) {
        *op = w->opp_policy;
        *op_row = i;
    } else if (w->opp_policies[0] != NULL && w->row_member != NULL) {
        int member = w->row_member[i];
        if (member < 0 || member >= FICE_SEARCH_OPP_MAX) member = 0;
        *op = w->opp_policies[member];
        *op_row = i;
    } else {
        *op = w->policy;
        *op_row = w->cap + i;
    }
}

/* One frame for every row in rows[0..n). Same per-row work as
 * search_extend_step_row; the forwards are batched. fice_policy_forward_rows
 * computes each active row from its own observation and state only, so a row's
 * logits do not depend on which other rows share the call. hit[k] is the
 * boundary flag for rows[k]. */
static void search_extend_step_batch(SearchWorker *w, SearchSlice *job, const int *rows, int n,
                                     int *hit) {
    FicePolicy *seen[FICE_SEARCH_OPP_MAX + 1];
    int nseen = 0, k, j, top = 0;
    for (j = 0; j < w->cap * 2; ++j) w->obs[j] = NULL;
    /* Searcher forward. A shared net also takes the opponent rows. */
    for (k = 0; k < n; ++k) {
        int i = rows[k], op_row;
        FicePolicy *op;
        Env *env = &w->scratch[i].env;
        search_extend_opp(w, i, &op, &op_row);
        w->obs[i] = env->agents[job->seat].observations;
        if (i + 1 > top) top = i + 1;
        if (op == w->policy) {
            w->obs[op_row] = env->agents[job->opp].observations;
            if (op_row + 1 > top) top = op_row + 1;
        }
    }
    fice_policy_forward_rows(w->policy, w->obs, top);
    /* Each separate opponent net, once, over the rows that use it. */
    for (k = 0; k < n; ++k) {
        int i = rows[k], op_row, m, dup = 0;
        FicePolicy *op;
        search_extend_opp(w, i, &op, &op_row);
        if (op == w->policy) continue;
        for (m = 0; m < nseen; ++m) if (seen[m] == op) dup = 1;
        if (dup || nseen >= FICE_SEARCH_OPP_MAX + 1) continue;
        seen[nseen++] = op;
    }
    for (j = 0; j < nseen; ++j) {
        int top2 = 0;
        int q;
        for (q = 0; q < w->cap * 2; ++q) w->obs[q] = NULL;
        for (k = 0; k < n; ++k) {
            int i = rows[k], op_row;
            FicePolicy *op;
            search_extend_opp(w, i, &op, &op_row);
            if (op != seen[j]) continue;
            w->obs[op_row] = w->scratch[i].env.agents[job->opp].observations;
            if (op_row + 1 > top2) top2 = op_row + 1;
        }
        fice_policy_forward_rows(seen[j], w->obs, top2);
    }
    for (k = 0; k < n; ++k) {
        int i = rows[k], op_row;
        FicePolicy *op;
        search_extend_opp(w, i, &op, &op_row);
        hit[k] = search_extend_advance_row(w, job, i, op, op_row);
    }
}

/* Phase 1, on the worker that owns the rows. The base scores are already
 * in job->scores. This only advances rollouts that are still in the round. */
static void search_extend_phase1_rows(FiceSearch *s, SearchSlice *job) {
    SearchWorker *w = &s->workers[job->worker];
    int slice = job->end - job->begin;
    int i;
    if (s->extend_step <= 0 || s->extend_serial || slice <= 0) return;
    if (w->extend_stop == NULL) return;
    for (i = 0; i < slice; ++i) {
        int blocked = (w->saw_round != NULL && w->saw_round[i]) || !w->running[i];
        int frame = s->h;
        FicePolicy *op;
        int op_row;
        w->extend_pad_fail[i] = 0;
        w->extend_target[i] = -1;
        if (!blocked) {
            search_extend_opp(w, i, &op, &op_row);
            while (frame < s->extend_cap && search_extend_committed(&w->scratch[i].env)) {
                int n = s->extend_step;
                int stepped = 0;
                int hit = 0;
                if (frame + n > s->extend_cap) break;
                for (; stepped < n; ++stepped) {
                    hit = search_extend_step_row(w, job, i, op, op_row);
                    w->work_frames++;
                    w->work_forwards += 2;
                    if (hit) break;
                }
                frame += stepped;
                if (hit) {
                    blocked = 1;
                    break;
                }
            }
        }
        w->extend_stop[i] = frame;
        if (frame > s->h) w->work_extended++;
        if (blocked && w->saw_round != NULL) w->saw_round[i] = 1;
    }
}

/* After every worker has finished the base horizon. Groups are the
 * candidates that share a particle (and an opponent model). Each group is
 * scored to one frame: the furthest capped resolution, or the base horizon
 * when a round boundary makes that impossible. */
typedef struct SearchExtendRow {
    SearchWorker *w;
    SearchSlice *job;
    int i, stop, blocked;
} SearchExtendRow;

static void search_extend_joined(FiceSearch *s, SearchSlice *jobs, int nthreads) {
    int kn = 0, t, r, n_per, endpoint;
    SearchExtendRow *rows;
    if (s->extend_step <= 0 || nthreads < 1) {
        s->work_decisions++;
        s->work_endpoint_sum += s->h;
        return;
    }
    for (t = 0; t < nthreads; ++t)
        if (jobs[t].end > kn) kn = jobs[t].end;
    n_per = jobs[0].n_per;
    if (kn < 1 || n_per < 1) {
        s->work_decisions++;
        s->work_endpoint_sum += s->h;
        return;
    }
    rows = (SearchExtendRow *)calloc((size_t)kn, sizeof(*rows));
    if (rows == NULL) {
        s->work_decisions++;
        s->work_endpoint_sum += s->h;
        s->work_fallbacks++;
        return;
    }
    for (t = 0; t < nthreads; ++t) {
        SearchWorker *w = &s->workers[jobs[t].worker];
        int i, slice = jobs[t].end - jobs[t].begin;
        for (i = 0; i < slice; ++i) {
            r = jobs[t].begin + i;
            rows[r].w = w;
            rows[r].job = &jobs[t];
            rows[r].i = i;
            rows[r].stop = s->h;
            rows[r].blocked = (w->saw_round != NULL && w->saw_round[i]) || !w->running[i];
        }
    }
    for (r = 0; r < kn; ++r) {
        SearchWorker *w;
        SearchSlice *job;
        FicePolicy *op;
        int op_row, frame;
        if (rows[r].w == NULL || rows[r].blocked) continue;
        w = rows[r].w;
        job = rows[r].job;
        if (w->opp_policy != NULL) {
            op = w->opp_policy;
            op_row = rows[r].i;
        } else if (w->opp_policies[0] != NULL && w->row_member != NULL) {
            int member = w->row_member[rows[r].i];
            if (member < 0 || member >= FICE_SEARCH_OPP_MAX) member = 0;
            op = w->opp_policies[member];
            op_row = rows[r].i;
        } else {
            op = w->policy;
            op_row = w->cap + rows[r].i;
        }
        frame = s->h;
        while (frame < s->extend_cap && search_extend_committed(&w->scratch[rows[r].i].env)) {
            int n = s->extend_step;
            int stepped = 0;
            int hit = 0;
            if (frame + n > s->extend_cap) break;
            for (; stepped < n; ++stepped) {
                hit = search_extend_step_row(w, job, rows[r].i, op, op_row);
                s->work_frames++;
                s->work_forwards += 2;
                if (hit) break;
            }
            frame += stepped;
            if (hit) {
                rows[r].blocked = 1;
                break;
            }
        }
        rows[r].stop = frame;
        if (frame > s->h) s->work_extended++;
    }
    endpoint = s->h;
    for (r = 0; r < kn; ++r) {
        int n, member, g, resolved[64], blocked[64], idx[64], ng, common, j, failed;
        if (rows[r].w == NULL) continue;
        n = r % n_per;
        member = 0;
        if (rows[r].w->row_member != NULL) member = rows[r].w->row_member[rows[r].i];
        /* Only the first row of a (particle, model) group walks the group. */
        for (g = 0; g < r; ++g) {
            int gn, gm = 0;
            if (rows[g].w == NULL) continue;
            gn = g % n_per;
            if (rows[g].w->row_member != NULL) gm = rows[g].w->row_member[rows[g].i];
            if (gn == n && gm == member) break;
        }
        if (g < r) continue;
        ng = 0;
        for (g = r; g < kn && ng < 64; ++g) {
            int gn, gm = 0;
            if (rows[g].w == NULL) continue;
            gn = g % n_per;
            if (rows[g].w->row_member != NULL) gm = rows[g].w->row_member[rows[g].i];
            if (gn != n || gm != member) continue;
            resolved[ng] = rows[g].stop;
            blocked[ng] = rows[g].blocked;
            idx[ng] = g;
            ng++;
        }
        common = fice_extend_common(resolved, blocked, ng, s->h);
        if (common < 0) {
            s->work_fallbacks++;
            continue;
        }
        failed = 0;
        for (j = 0; j < ng; ++j) {
            int gr = idx[j];
            SearchWorker *w = rows[gr].w;
            FicePolicy *op;
            int op_row, frame;
            if (rows[gr].blocked || rows[gr].stop >= common) continue;
            if (w->opp_policy != NULL) {
                op = w->opp_policy;
                op_row = rows[gr].i;
            } else if (w->opp_policies[0] != NULL && w->row_member != NULL) {
                int m = w->row_member[rows[gr].i];
                if (m < 0 || m >= FICE_SEARCH_OPP_MAX) m = 0;
                op = w->opp_policies[m];
                op_row = rows[gr].i;
            } else {
                op = w->policy;
                op_row = w->cap + rows[gr].i;
            }
            frame = rows[gr].stop;
            while (frame < common) {
                if (search_extend_step_row(w, rows[gr].job, rows[gr].i, op, op_row)) {
                    failed = 1;
                    break;
                }
                s->work_frames++;
                s->work_forwards += 2;
                frame++;
            }
            if (failed) break;
            rows[gr].stop = frame;
        }
        if (failed) {
            s->work_fallbacks++;
            continue;
        }
        if (common > endpoint) endpoint = common;
        for (j = 0; j < ng; ++j) {
            int gr = idx[j];
            SearchWorker *w = rows[gr].w;
            rows[gr].job->scores[gr] = w->d_own[rows[gr].i] - w->d_opp[rows[gr].i];
        }
    }
    s->work_decisions++;
    s->work_endpoint_sum += endpoint;
    free(rows);
}

static void search_extend_pad_rows(FiceSearch *s, SearchSlice *job) {
    SearchWorker *w = &s->workers[job->worker];
    int slice = job->end - job->begin;
    int i;
    (void)s;
    if (slice <= 0 || w->extend_target == NULL) return;
    for (i = 0; i < slice; ++i) {
        int frame, target = w->extend_target[i];
        FicePolicy *op;
        int op_row;
        if (target < 0 || w->extend_stop[i] >= target) continue;
        search_extend_opp(w, i, &op, &op_row);
        frame = w->extend_stop[i];
        while (frame < target) {
            if (search_extend_step_row(w, job, i, op, op_row)) {
                w->extend_pad_fail[i] = 1;
                w->work_frames++;
                w->work_forwards += 2;
                break;
            }
            w->work_frames++;
            w->work_forwards += 2;
            frame++;
        }
        w->extend_stop[i] = frame;
    }
}

/* Batched phase 1. Every row that is still extending is at the same frame
 * (all start at the base horizon and move in chunks of STEP), so the live
 * rows run in lockstep. A row that hits a boundary leaves at the frame the
 * one-row loop would have stopped it at. */
static void search_extend_phase1_batch(FiceSearch *s, SearchSlice *job) {
    SearchWorker *w = &s->workers[job->worker];
    int slice = job->end - job->begin;
    int i, nlive = 0, fr = s->h;
    if (s->extend_step <= 0 || s->extend_serial || slice <= 0) return;
    if (w->extend_stop == NULL) return;
    for (i = 0; i < slice; ++i) {
        int blocked = (w->saw_round != NULL && w->saw_round[i]) || !w->running[i];
        w->extend_pad_fail[i] = 0;
        w->extend_target[i] = -1;
        w->extend_stop[i] = s->h;
        w->extend_hit[i] = blocked;
        if (!blocked) w->extend_rows[nlive++] = i;
    }
    while (nlive > 0 && fr < s->extend_cap && fr + s->extend_step <= s->extend_cap) {
        int keep = 0, k, f, nact, out;
        for (k = 0; k < nlive; ++k) {
            int row = w->extend_rows[k];
            if (search_extend_committed(&w->scratch[row].env)) w->extend_rows[keep++] = row;
        }
        nlive = keep;
        if (nlive == 0) break;
        for (k = 0; k < nlive; ++k) w->extend_act[k] = w->extend_rows[k];
        nact = nlive;
        for (f = 0; f < s->extend_step && nact > 0; ++f) {
            search_extend_step_batch(w, job, w->extend_act, nact, w->extend_hk);
            out = 0;
            for (k = 0; k < nact; ++k) {
                int row = w->extend_act[k];
                w->work_frames++;
                w->work_forwards += 2;
                if (w->extend_hk[k]) {
                    w->extend_stop[row] = fr + f;
                    w->extend_hit[row] = 1;
                } else {
                    w->extend_act[out++] = row;
                }
            }
            nact = out;
        }
        for (k = 0; k < nact; ++k) {
            w->extend_rows[k] = w->extend_act[k];
            w->extend_stop[w->extend_act[k]] = fr + s->extend_step;
        }
        nlive = nact;
        fr += s->extend_step;
    }
    for (i = 0; i < slice; ++i) {
        if (w->extend_stop[i] > s->h) w->work_extended++;
        if (w->extend_hit[i] && w->saw_round != NULL) w->saw_round[i] = 1;
    }
}

static void search_extend_pad_batch(FiceSearch *s, SearchSlice *job) {
    SearchWorker *w = &s->workers[job->worker];
    int slice = job->end - job->begin;
    int i, n = 0;
    (void)s;
    if (slice <= 0 || w->extend_target == NULL) return;
    for (i = 0; i < slice; ++i)
        if (w->extend_target[i] >= 0 && w->extend_stop[i] < w->extend_target[i])
            w->extend_rows[n++] = i;
    while (n > 0) {
        int k, out = 0;
        search_extend_step_batch(w, job, w->extend_rows, n, w->extend_hk);
        for (k = 0; k < n; ++k) {
            int row = w->extend_rows[k];
            w->work_frames++;
            w->work_forwards += 2;
            if (w->extend_hk[k]) {
                w->extend_pad_fail[row] = 1;
                continue;
            }
            w->extend_stop[row]++;
            if (w->extend_stop[row] < w->extend_target[row]) w->extend_rows[out++] = row;
        }
        n = out;
    }
}

static void search_extend_phase1_job(FiceSearch *s, SearchSlice *job) {
    if (s->extend_unbatched) search_extend_phase1_rows(s, job);
    else search_extend_phase1_batch(s, job);
}

static void search_extend_pad_job(FiceSearch *s, SearchSlice *job) {
    if (s->extend_unbatched) search_extend_pad_rows(s, job);
    else search_extend_pad_batch(s, job);
}

/* Per-group maximum, after phase 1. target < 0 means keep the base score. */
static void search_extend_plan(FiceSearch *s, SearchSlice *jobs, int nthreads) {
    int kn = 0, t, r, n_per;
    for (t = 0; t < nthreads; ++t)
        if (jobs[t].end > kn) kn = jobs[t].end;
    n_per = nthreads > 0 ? jobs[0].n_per : 0;
    if (kn < 1 || n_per < 1) return;
    for (r = 0; r < kn; ++r) {
        int n, member, g, resolved[64], blocked[64], idx[64], ng, common, j;
        SearchWorker *wr;
        int ir;
        int found = 0;
        for (t = 0; t < nthreads && !found; ++t) {
            int i, slice = jobs[t].end - jobs[t].begin;
            if (r < jobs[t].begin || r >= jobs[t].end) continue;
            i = r - jobs[t].begin;
            if (i < 0 || i >= slice) continue;
            wr = &s->workers[jobs[t].worker];
            ir = i;
            found = 1;
        }
        if (!found || wr->extend_stop == NULL) continue;
        n = r % n_per;
        member = 0;
        if (wr->row_member != NULL) member = wr->row_member[ir];
        for (g = 0; g < r; ++g) {
            int gn, gm = 0, gi, gf = 0;
            SearchWorker *gw = NULL;
            for (t = 0; t < nthreads && !gf; ++t) {
                if (g < jobs[t].begin || g >= jobs[t].end) continue;
                gi = g - jobs[t].begin;
                gw = &s->workers[jobs[t].worker];
                gf = 1;
                (void)gi;
            }
            if (!gf || gw == NULL) continue;
            gn = g % n_per;
            if (gw->row_member != NULL) gm = gw->row_member[g - gw->cap < 0 ? 0 : 0];
            /* member of row g is row_member of its local index */
            {
                int li = -1, tt;
                for (tt = 0; tt < nthreads; ++tt) {
                    if (g < jobs[tt].begin || g >= jobs[tt].end) continue;
                    li = g - jobs[tt].begin;
                    gw = &s->workers[jobs[tt].worker];
                    break;
                }
                if (li >= 0 && gw->row_member != NULL) gm = gw->row_member[li];
            }
            if (gn == n && gm == member) break;
        }
        if (g < r) continue;
        ng = 0;
        for (g = r; g < kn && ng < 64; ++g) {
            int gn = g % n_per, gm = 0, li = -1, tt;
            SearchWorker *gw = NULL;
            for (tt = 0; tt < nthreads; ++tt) {
                if (g < jobs[tt].begin || g >= jobs[tt].end) continue;
                li = g - jobs[tt].begin;
                gw = &s->workers[jobs[tt].worker];
                break;
            }
            if (li < 0 || gw == NULL || gw->extend_stop == NULL) continue;
            if (gw->row_member != NULL) gm = gw->row_member[li];
            if (gn != n || gm != member) continue;
            resolved[ng] = gw->extend_stop[li];
            blocked[ng] = gw->saw_round != NULL && gw->saw_round[li];
            idx[ng] = g;
            ng++;
        }
        common = fice_extend_common(resolved, blocked, ng, s->h);
        for (j = 0; j < ng; ++j) {
            int gr = idx[j], li = -1, tt;
            SearchWorker *gw = NULL;
            for (tt = 0; tt < nthreads; ++tt) {
                if (gr < jobs[tt].begin || gr >= jobs[tt].end) continue;
                li = gr - jobs[tt].begin;
                gw = &s->workers[jobs[tt].worker];
                break;
            }
            if (li < 0 || gw == NULL) continue;
            gw->extend_target[li] = common;
            gw->extend_pad_fail[li] = 0;
        }
        if (common < 0) s->work_fallbacks++;
        (void)member;
    }
}

static void search_extend_commit(FiceSearch *s, SearchSlice *jobs, int nthreads) {
    int kn = 0, t, r, n_per, endpoint = s->h;
    for (t = 0; t < nthreads; ++t)
        if (jobs[t].end > kn) kn = jobs[t].end;
    n_per = nthreads > 0 ? jobs[0].n_per : 0;
    if (kn < 1 || n_per < 1) {
        s->work_decisions++;
        s->work_endpoint_sum += s->h;
        return;
    }
    for (r = 0; r < kn; ++r) {
        int n = r % n_per, member = 0, g, ng = 0, idx[64], common, failed, j;
        int li = -1;
        SearchWorker *wr = NULL;
        for (t = 0; t < nthreads; ++t) {
            if (r < jobs[t].begin || r >= jobs[t].end) continue;
            li = r - jobs[t].begin;
            wr = &s->workers[jobs[t].worker];
            break;
        }
        if (wr == NULL || li < 0) continue;
        if (wr->row_member != NULL) member = wr->row_member[li];
        for (g = 0; g < r; ++g) {
            int gn = g % n_per, gm = 0, gli = -1, tt;
            SearchWorker *gw = NULL;
            for (tt = 0; tt < nthreads; ++tt) {
                if (g < jobs[tt].begin || g >= jobs[tt].end) continue;
                gli = g - jobs[tt].begin;
                gw = &s->workers[jobs[tt].worker];
                break;
            }
            if (gw != NULL && gli >= 0 && gw->row_member != NULL) gm = gw->row_member[gli];
            if (gn == n && gm == member && gw != NULL) break;
        }
        if (g < r) continue;
        common = -1;
        for (g = r; g < kn && ng < 64; ++g) {
            int gn = g % n_per, gm = 0, gli = -1, tt;
            SearchWorker *gw = NULL;
            for (tt = 0; tt < nthreads; ++tt) {
                if (g < jobs[tt].begin || g >= jobs[tt].end) continue;
                gli = g - jobs[tt].begin;
                gw = &s->workers[jobs[tt].worker];
                break;
            }
            if (gw == NULL || gli < 0) continue;
            if (gw->row_member != NULL) gm = gw->row_member[gli];
            if (gn != n || gm != member) continue;
            idx[ng] = g;
            if (ng == 0) common = gw->extend_target[gli];
            ng++;
        }
        failed = common < 0;
        for (j = 0; j < ng && !failed; ++j) {
            int gr = idx[j], gli = -1, tt;
            SearchWorker *gw = NULL;
            for (tt = 0; tt < nthreads; ++tt) {
                if (gr < jobs[tt].begin || gr >= jobs[tt].end) continue;
                gli = gr - jobs[tt].begin;
                gw = &s->workers[jobs[tt].worker];
                break;
            }
            if (gw != NULL && gli >= 0 && gw->extend_pad_fail[gli]) failed = 1;
        }
        if (failed) {
            if (common >= 0) s->work_fallbacks++;
            continue;
        }
        if (common > endpoint) endpoint = common;
        for (j = 0; j < ng; ++j) {
            int gr = idx[j], gli = -1, tt;
            SearchWorker *gw = NULL;
            for (tt = 0; tt < nthreads; ++tt) {
                if (gr < jobs[tt].begin || gr >= jobs[tt].end) continue;
                gli = gr - jobs[tt].begin;
                gw = &s->workers[jobs[tt].worker];
                break;
            }
            if (gw == NULL || gli < 0) continue;
            jobs[0].scores[gr] = gw->d_own[gli] - gw->d_opp[gli];
        }
    }
    s->work_decisions++;
    s->work_endpoint_sum += endpoint;
}

static void search_fold_work(FiceSearch *s) {
    int t;
    if (s->workers == NULL) return;
    for (t = 0; t < s->worker_n; ++t) {
        s->work_frames += s->workers[t].work_frames;
        s->work_forwards += s->workers[t].work_forwards;
        s->work_extended += s->workers[t].work_extended;
        s->workers[t].work_frames = 0;
        s->workers[t].work_forwards = 0;
        s->workers[t].work_extended = 0;
    }
}

static void search_dispatch(FiceSearch *s, SearchSlice *jobs, int nthreads) {
    if (nthreads == 1) {
        search_run_slice(s, &jobs[0]);
        return;
    }
#ifdef FICE_SEARCH_PROFILE
    struct timespec sp_a;
    clock_gettime(CLOCK_MONOTONIC, &sp_a);
#endif
    if (search_pool_ensure(s, nthreads) != 0) {
        fprintf(stderr, "search: pthread_create failed\n");
        exit(1);
    }
    pthread_mutex_lock(&s->pool_mu);
    s->pool_jobs = jobs;
    s->pool_finished = 0;
    s->pool_epoch++;
    pthread_cond_broadcast(&s->pool_wake);
    while (s->pool_finished < nthreads)
        pthread_cond_wait(&s->pool_done, &s->pool_mu);
    pthread_mutex_unlock(&s->pool_mu);
#ifdef FICE_SEARCH_PROFILE
    sp_add(&sp_thread, &sp_a);
#endif
}

/* After every dispatch: the workers' bucket time goes into this decision's totals, then is cleared. */
static void search_fold_timing(FiceSearch *s, int nthreads) {
    int t;
    for (t = 0; t < nthreads; ++t) {
        SearchWorker *w = &s->workers[t];
        if (s->timing) {
            s->tm.fwd += w->tm_fwd;
            s->tm.self += w->tm_self;
            s->tm.opp += w->tm_opp;
            s->tm.step += w->tm_step;
            s->tm.bind += w->tm_bind;
        }
        w->tm_fwd = w->tm_self = w->tm_opp = w->tm_step = w->tm_bind = 0.0;
#ifdef FICE_SEARCH_PROFILE
        sp_self += w->sp_self;
        sp_opp += w->sp_opp;
        sp_step += w->sp_step;
        sp_bind += w->sp_bind;
        w->sp_self = w->sp_opp = w->sp_step = w->sp_bind = 0.0;
#endif
    }
}

static void search_batched_scores(FiceSearch *s, const Env **starts, int nstarts, FicePolicy *src,
                                  const void *self_before,
                                  const void *opp_before, const void **opp_befores,
                                  const int *actions, int nk, int seat, int opp,
                                  unsigned int game_seed, int episode, int decision, int *best,
                                  int *best_sum, float *best_prior, const float *priors,
                                  FiceSearchDiag *diag) {
    int kn = nk * s->n;
    int nthreads, t, k;
    int rows = kn;
    int rounds_done = s->n;
    int *scores;
    SearchSlice *jobs;
    if (kn < 1) return;
    /* Shipped scoring sizes workers for K·N even when fewer actions are
     * legal. Robust scoring sizes them for the rows it actually writes. */
    if (!s->robust_paired && rows < (s->k + s->guard) * s->n)
        rows = (s->k + s->guard) * s->n;
    if (search_workers_ensure(s, src, rows) != 0) {
        fprintf(stderr, "search: out of memory\n");
        exit(1);
    }
    nthreads = s->worker_n;
    scores = (int *)calloc((size_t)kn, sizeof(int));
    jobs = (SearchSlice *)calloc((size_t)nthreads, sizeof(*jobs));
    if (scores == NULL || jobs == NULL) {
        fprintf(stderr, "search: out of memory\n");
        exit(1);
    }
    for (t = 0; t < nthreads; ++t) {
        search_slice_bounds(kn, nthreads, t, &jobs[t].begin, &jobs[t].end);
        jobs[t].owner = s;
        jobs[t].worker = t;
        jobs[t].seat = seat;
        jobs[t].opp = opp;
        jobs[t].horizon = s->h;
        jobs[t].n_per = s->n;
        jobs[t].starts = starts;
        jobs[t].nstarts = nstarts;
        jobs[t].self_before = self_before;
        jobs[t].opp_before = opp_before;
        if (s->opp_n > 1 && opp_befores != NULL) {
            int m;
            for (m = 0; m < s->opp_n; ++m)
                jobs[t].opp_befores[m] = opp_befores[m];
        }
        jobs[t].actions = actions;
        jobs[t].game_seed = game_seed;
        jobs[t].episode = episode;
        jobs[t].decision = decision;
        jobs[t].scores = scores;
    }
    {
        int dl_on = s->dl_ms > 0.0 && s->extend_step == 0 && !s->robust_paired;
        int rn;
        double wall0 = 0.0;
        struct timespec tw;
        if (s->timing) clock_gettime(CLOCK_MONOTONIC, &tw);
        (void)wall0;
        if (!dl_on) {
            search_dispatch(s, jobs, nthreads);
            rounds_done = s->n;
            search_fold_timing(s, nthreads);
        } else {
            /* 16.8. Rollout n of every candidate is one round. A round runs only if the time used plus the
             * slowest round so far still fits; every candidate then has the same rounds. */
            long long budget_ns = (long long)(s->dl_ms * 1e6);
            long long slowest = 0;
            int i;
            for (i = 0; i < kn; ++i) scores[i] = INT_MIN;
            rounds_done = 0;
            for (rn = 0; rn < s->n; ++rn) {
                long long t_a = tm_now_ns(), est, dur;
                int tt;
                if (rn > 0) est = slowest;
                else {
                    est = 0;
                    for (tt = 0; tt < (s->dl_est_n < 8 ? s->dl_est_n : 8); ++tt)
                        if (s->dl_est[tt] > est) est = s->dl_est[tt];
                }
                if (t_a - s->dl_origin_ns + est > budget_ns) break;
                for (tt = 0; tt < nthreads; ++tt) {
                    search_slice_bounds(nk, nthreads, tt, &jobs[tt].begin, &jobs[tt].end);
                    jobs[tt].dl_round = rn + 1;
                }
                search_dispatch(s, jobs, nthreads);
                search_fold_timing(s, nthreads);
                search_fold_work(s);
                dur = tm_now_ns() - t_a;
                if (dur > slowest) slowest = dur;
                if (rn == 0) s->dl_est[s->dl_est_n++ % 8] = dur;
                rounds_done++;
            }
        }
        if (s->timing) s->tm.rollout_wall += tm_since_ms(&tw);
    }
    if (s->extend_step > 0 && s->extend_serial)
        search_extend_joined(s, jobs, nthreads);
    else if (s->extend_step > 0) {
        search_extend_plan(s, jobs, nthreads);
        if (nthreads == 1) {
            search_extend_pad_job(s, &jobs[0]);
        } else {
            pthread_mutex_lock(&s->pool_mu);
            s->extend_pass = 1;
            s->pool_finished = 0;
            s->pool_epoch++;
            pthread_cond_broadcast(&s->pool_wake);
            while (s->pool_finished < nthreads)
                pthread_cond_wait(&s->pool_done, &s->pool_mu);
            s->extend_pass = 0;
            pthread_mutex_unlock(&s->pool_mu);
        }
        search_extend_commit(s, jobs, nthreads);
    } else {
        s->work_decisions++;
        s->work_endpoint_sum += s->h;
    }
    search_fold_work(s);
    s->guard_last_sum = s->guard_last_other = 0;
    if (s->dl_ms > 0.0 && s->extend_step == 0 && !s->robust_paired) {
        s->dl_decisions++;
        s->dl_rounds_sum += rounds_done;
        if (rounds_done < s->n) s->dl_cut++;
        if (rounds_done == 0) s->dl_fallbacks++;
        s->dl_last_rounds = rounds_done;
        s->tm.rounds = rounds_done;
        s->tm.cut = rounds_done < s->n;
        s->tm.fallback = rounds_done == 0;
    } else {
        s->tm.rounds = s->n;
    }
    s->tm.nk = nk;
    s->dl_last_nk = nk;
    for (k = 0; k < nk; ++k) {
        int sum = 0, n, filled = 0;
        for (n = 0; n < rounds_done; ++n) {
            int ret = scores[k * s->n + n];
            if (ret != INT_MIN) filled++;
            sum += ret;
            if (diag != NULL) {
                diag->returns[k][n] = (float)ret;
                diag->start[k][n] = n % nstarts;
            }
            search_factor_return(search_factor_dst(s), k, n, (float)ret);
        }
        if (k < FICE_NUM_MACROS) s->dl_last_counts[k] = filled;
        if (s->robust_sums != NULL) s->robust_sums[k] = sum;
        if (k == s->guard_at) s->guard_last_sum = sum;
        else if (s->guard_at >= 0 && (k == 0 || (k == 1 && s->guard_at == 0) || sum > s->guard_last_other))
            s->guard_last_other = sum;
        if (k == 0 || sum > *best_sum || (sum == *best_sum && priors[k] > *best_prior)) {
            *best = actions[k];
            *best_sum = sum;
            *best_prior = priors[k];
        }
    }
    free(scores);
    free(jobs);
}

/* Task 8.9. One delay of received frames, own controller, and the belief
 * distribution at each decision. Indexed by frame number. The window a
 * rebuild reads is `delay` frames, shorter than the ring, so a later
 * frame cannot overwrite one the current decision still needs. */
FSR_LINK void honest_clear(FiceSearch *s) {
    memset(s->at, 0, sizeof(s->at));
    memset(s->dec, 0, sizeof(s->dec));
    s->latest = -1;
}

FSR_LINK void honest_release(FiceSearch *s) {
    free(s->particles);
    s->particles = NULL;
    s->particle_cap = 0;
    free(s->particle_member);
    s->particle_member = NULL;
}

static HonestAt *honest_at_table(FiceSearch *s) {
    return s->snap_at != NULL ? s->snap_at : s->at;
}

static HonestDec *honest_dec_table(FiceSearch *s) {
    return s->snap_dec != NULL ? s->snap_dec : s->dec;
}

static int honest_now(const FiceSearch *s) {
    return s->snap_at != NULL ? s->snap_latest : s->latest;
}

FSR_LINK HonestAt *honest_at_get(FiceSearch *s, int frame) {
    HonestAt *slot;
    if (frame < 0) return NULL;
    slot = &honest_at_table(s)[frame % HONEST_RING];
    if (!slot->valid || slot->frame != frame) return NULL;
    return slot;
}

static HonestDec *honest_dec_touch(FiceSearch *s, int frame) {
    HonestDec *d = &honest_dec_table(s)[frame % HONEST_RING];
    if (d->frame != frame) {
        memset(d, 0, sizeof(*d));
        d->frame = frame;
    }
    return d;
}

static HonestDec *honest_dec_get(FiceSearch *s, int frame) {
    HonestDec *d;
    if (frame < 0) return NULL;
    d = &honest_dec_table(s)[frame % HONEST_RING];
    if (d->frame != frame) return NULL;
    return d;
}

static void search_post_on_frame(FiceSearch *s, int frame, int seat);

/* Written after each real step. The view is the delayed frame just
 * received. The controller and own hist column are this seat's, which
 * the searcher knows. The opponent's keys are not stored. */
FSR_LINK void honest_note_frame(FiceSearch *s, const Env *env, int seat) {
    int frame, i;
    const FiceFrame *view;
    HonestAt *slot;
    if (s->honest_p <= 0) return;
    frame = env->game.s.frame;
    slot = &s->at[frame % HONEST_RING];
    memset(slot, 0, sizeof(*slot));
    slot->valid = 1;
    slot->frame = frame;
    view = fice_env_view(env);
    slot->view_empty = view->empty ? 1 : 0;
    slot->view = *view;
    slot->latched_action = env->latched_action[seat];
    memcpy(slot->latched_keys, env->latched_keys[seat], sizeof(slot->latched_keys));
    slot->hold_on = env->hold_on[seat] ? 1 : 0;
    slot->hold_key = env->hold_key[seat];
    slot->ctrl_emitted = env->ctrl_emitted[seat] ? 1 : 0;
    slot->ctrl_key = env->ctrl_key[seat];
    slot->ctrl_phase = env->ctrl_phase[seat];
    slot->decision_tick = env->decision_tick;
    slot->tick = env->tick;
    slot->n_hist = env->game.n_hist;
    if (slot->n_hist > FICE_INPUT_LIMIT) slot->n_hist = FICE_INPUT_LIMIT;
    for (i = 0; i < slot->n_hist; ++i) slot->own_hist[i] = env->game.hist[i][seat];
    slot->round_wins[0] = env->round_wins[0];
    slot->round_wins[1] = env->round_wins[1];
    slot->hp_diff_sum = env->hp_diff_sum;
    slot->hp_lost[0] = env->hp_lost_sum[0];
    slot->hp_lost[1] = env->hp_lost_sum[1];
    slot->round_end_hp[0] = env->round_end_hp[0];
    slot->round_end_hp[1] = env->round_end_hp[1];
    {
        int phase = env->decision_tick % env->action_repeat;
        int other = 1 - seat;
        int hi;
        slot->opp_next_key = (phase >= 0 && phase < 3) ? (int)env->latched_keys[other][phase] : 0;
        for (hi = 0; hi < slot->n_hist; ++hi)
            if (env->game.hist[hi][other] != 0) slot->opp_hist_nonzero = 1;
    }
    s->latest = frame;
    search_post_on_frame(s, frame, seat);
}

FSR_LINK void honest_note_actions(FiceSearch *s, int frame, int own, int opp) {
    HonestDec *d;
    if (s->honest_p <= 0) return;
    d = honest_dec_touch(s, frame);
    d->own_action = own;
    d->opp_action = opp;
    d->own_hold_on = 0;
    d->own_hold_key = 0;
    d->has_actions = 1;
}

/* 16.0b. Attach the wrapper's hold to the decision at `frame`. */
FSR_LINK void honest_note_hold(FiceSearch *s, int frame, int on, int key) {
    HonestDec *d;
    if (s->honest_p <= 0) return;
    d = honest_dec_get(s, frame);
    if (d == NULL) return;
    d->own_hold_on = on ? 1 : 0;
    d->own_hold_key = (FiceKey)(key & 0xFF);
}

static FicePolicy *search_belief(FiceSearch *s, int m) {
    if (s->snap_at != NULL && s->lead_belief_m[m] != NULL)
        return s->lead_belief_m[m];
    return s->opp_m[m].belief;
}

static void honest_note_belief(FiceSearch *s, int frame, FicePolicy *belief, const unsigned char *mask) {
    HonestDec *d;
    if (s->honest_p <= 0 || belief == NULL) return;
    fice_policy_store_probs(belief, mask);
    d = honest_dec_touch(s, frame);
    fice_policy_last_probs(belief, d->belief[0]);
    d->has_belief = 1;
}

static void honest_note_beliefs(FiceSearch *s, int frame, const unsigned char *mask) {
    HonestDec *d;
    int m;
    if (s->honest_p <= 0 || s->opp_n <= 1) return;
    d = honest_dec_touch(s, frame);
    for (m = 0; m < s->opp_n; ++m) {
        FicePolicy *b = search_belief(s, m);
        if (b == NULL) continue;
        fice_policy_store_probs(b, mask);
        fice_policy_last_probs(b, d->belief[m]);
    }
    d->has_belief = 1;
}

/* The delayed view is empty through the warm-up, and for the first
 * `delay` frames of a round t-delay is before the round start. Those
 * decisions act as the plain policy. Readiness uses the record, not the
 * live present. */
FSR_LINK int honest_ready(FiceSearch *s, const Env *env) {
    int t, past;
    HonestAt *now, *at;
    if (env->delay < 1 || honest_now(s) < env->delay) return 0;
    t = honest_now(s);
    past = t - env->delay;
    now = honest_at_get(s, t);
    at = honest_at_get(s, past);
    if (now == NULL || at == NULL || now->view_empty) return 0;
    return 1;
}

static uint32_t honest_mix32(uint32_t x) {
    x ^= x >> 16; x *= UINT32_C(0x7feb352d);
    x ^= x >> 15; x *= UINT32_C(0x846ca68b);
    x ^= x >> 16;
    return x;
}

static float honest_uniform(unsigned int *rng) {
    uint32_t state = (uint32_t)*rng;
    state = state * UINT32_C(1664525) + UINT32_C(1013904223);
    *rng = state;
    return (float)honest_mix32(state) / (float)UINT32_MAX;
}

static int honest_sample(const float *probs, unsigned int *rng) {
    float u = honest_uniform(rng);
    float acc = 0.0f;
    int i, last = 0;
    for (i = 0; i < FICE_NUM_MACROS; ++i) {
        if (probs[i] <= 0.0f) continue;
        last = i;
        acc += probs[i];
        if (u < acc) return i;
    }
    return last;
}

static void search_post_copy_prior(FiceSearch *s) {
    int m;
    for (m = 0; m < FICE_SEARCH_OPP_MAX; ++m) {
        s->post_L[m] = 0.0f;
        s->post_w[m] = s->opp_w[m];
        s->lead_w[m] = s->opp_w[m];
        s->lead_post_w[m] = s->opp_w[m];
    }
}

static void search_post_recompute(FiceSearch *s) {
    float mx, sum = 0.0f;
    int m, n = s->opp_n;
    if (n < 1) return;
    mx = s->post_L[0];
    for (m = 1; m < n; ++m)
        if (s->post_L[m] > mx) mx = s->post_L[m];
    for (m = 0; m < n; ++m) {
        float w = s->opp_w[m] * expf(s->post_L[m] - mx);
        s->post_w[m] = w;
        sum += w;
    }
    if (!(sum > 0.0f)) {
        for (m = 0; m < n; ++m) s->post_w[m] = s->opp_w[m];
        return;
    }
    for (m = 0; m < n; ++m) s->post_w[m] /= sum;
}

/* Task 12.10d. An event at delayed-view game frame g: the opponent's
 * action changed, the new action is issuable, and they had control at g-1.
 * Attributed to the latest decision d in [g - action_repeat, g - 1]
 * whose HonestDec.frame equals d. */
static void search_post_consider(FiceSearch *s, int g, int action, int prev_action,
                                 int prev_control) {
    int idx, d, found = -1, m;
    int lo, hi;
    if (s == NULL || s->post_mode <= 0 || s->opp_n < 2) return;
    if (action == prev_action) return;
    idx = fice_action_index((FiceAction)action);
    if (idx < 0) return;
    if (!prev_control) return;
    s->post_events++;
    lo = g - s->action_repeat;
    hi = g - 1;
    for (d = hi; d >= lo; --d) {
        HonestDec *dec = honest_dec_get(s, d);
        if (dec != NULL && dec->has_belief && dec->frame == d) {
            found = d;
            break;
        }
    }
    if (found < 0) {
        s->post_skip++;
        return;
    }
    {
        HonestDec *dec = honest_dec_get(s, found);
        for (m = 0; m < s->opp_n; ++m) {
            float p = dec->belief[m][idx];
            s->post_L[m] += logf((1.0f - FICE_SEARCH_POST_EPS) * p
                                 + FICE_SEARCH_POST_EPS / (float)FICE_NUM_ISSUABLE);
        }
    }
    search_post_recompute(s);
}

/* Main-thread arrival slot. Events never read the lead snapshot. */
static HonestAt *search_post_at(FiceSearch *s, int t) {
    HonestAt *slot;
    if (t < 0) return NULL;
    slot = &s->at[t % HONEST_RING];
    if (!slot->valid || slot->frame != t) return NULL;
    return slot;
}

/* View of game frame g, which arrives at g + delay when the clocks match. */
static HonestAt *search_post_view(FiceSearch *s, int g) {
    HonestAt *at;
    if (g < 0) return NULL;
    at = search_post_at(s, g + s->delay);
    if (at == NULL || at->view_empty || at->view.frame != g) return NULL;
    return at;
}

static void search_post_on_frame(FiceSearch *s, int t, int seat) {
    HonestAt *now, *prev;
    int opp, action, prev_action, prev_control, g;
    if (s->post_mode <= 0 || s->opp_n < 2) return;
    now = search_post_at(s, t);
    if (now == NULL || now->view_empty) return;
    g = now->view.frame;
    if (g < 1) return;
    prev = search_post_view(s, g - 1);
    if (prev == NULL) return;
    opp = 1 - seat;
    action = (int)now->view.f[opp].action;
    prev_action = (int)prev->view.f[opp].action;
    prev_control = prev->view.f[opp].control ? 1 : 0;
    /* A view whose game frame is not t - delay is not attributed. Count
     * the event as a skip; do not fall back to the arrival clock. */
    if (g + s->delay != t) {
        if (action != prev_action && fice_action_index((FiceAction)action) >= 0
            && prev_control) {
            s->post_events++;
            s->post_skip++;
        }
        return;
    }
    search_post_consider(s, g, action, prev_action, prev_control);
}

static const float *search_mix_weights(const FiceSearch *s) {
    if (s->post_mode == 2)
        return s->snap_at != NULL ? s->lead_w : s->post_w;
    return s->opp_w;
}

/* Task 12.10b. Stratified: particle p draws from stratum [p, p+1)/P.
 * k = 1 does not consume mix_member. Task 12.10d: mode 2 uses the posterior. */
static void search_assign_members(FiceSearch *s, unsigned int seed, int episode, int decision) {
    const float *w = search_mix_weights(s);
    int p, P = s->honest_p > 0 ? s->honest_p : 1;
    if (s->particle_member == NULL || P < 1) return;
    if (s->opp_n <= 1) {
        for (p = 0; p < P; ++p) s->particle_member[p] = 0;
        s->catchup_member = 0;
        return;
    }
    for (p = 0; p < P; ++p) {
        unsigned int rng = mix_member(seed, episode, decision, p);
        float u = honest_uniform(&rng);
        float pos, acc = 0.0f;
        int m, chosen = s->opp_n - 1;
        if (u >= 1.0f) u = 0x1.fffffep-1f;
        pos = ((float)p + u) / (float)P;
        for (m = 0; m < s->opp_n; ++m) {
            acc += w[m];
            if (pos < acc) {
                chosen = m;
                break;
            }
        }
        s->particle_member[p] = chosen;
    }
    s->catchup_member = s->particle_member[0];
}

static void honest_adopt(FiceFrame *dst, const FiceFrame *src, FiceCharData *c0, FiceCharData *c1) {
    *dst = *src;
    dst->f[0].data = c0;
    dst->f[1].data = c1;
}

/* Decode one simulator frame through the bridge record, then copy it back.
 * An empty view is not a wire present. seat does not change the bytes. */
static void honest_place(FiceSearch *s, FiceFrame *dst, const FiceFrame *src, FiceCharData *c0, FiceCharData *c1,
                         const FiceConfig *cfg) {
    unsigned char wire[439];
    FiceGame *scratch;
    int n;
    if (!s->proto || src->empty) {
        honest_adopt(dst, src, c0, c1);
        return;
    }
    n = fice_wire_size();
    if (n > (int)sizeof(wire) || fice_wire_from_frame(src, 0, wire, n) != 0) {
        s->proto_fail++;
        honest_adopt(dst, src, c0, c1);
        return;
    }
    scratch = (FiceGame *)calloc(1, sizeof(*scratch));
    if (scratch == NULL) {
        s->proto_fail++;
        honest_adopt(dst, src, c0, c1);
        return;
    }
    fice_init(scratch, cfg, c0, c1);
    if (fice_state_from_wire(scratch, 0, wire, n, 0, NULL, 0, NULL, NULL, 0, NULL, NULL) != 0) {
        s->proto_fail++;
        free(scratch);
        honest_adopt(dst, src, c0, c1);
        return;
    }
    *dst = scratch->s;
    dst->f[0].data = c0;
    dst->f[1].data = c1;
    free(scratch);
}

/* Constants only: config, character data, round length. The present in
 * `live` is not copied. bot_seat stays -1 so both seats take the action
 * buffers; a zeroed Env would treat seat 0 as the scripted bot. */
static void honest_blank(RolloutScratch *dst, const Env *live) {
    Env *env = &dst->env;
    int i;
    memset(dst, 0, sizeof(*dst));
    env->num_agents = 2;
    env->bot_seat = -1;
    env->frozen_seat = -1;
    env->rounds = live->rounds;
    env->round_frames = live->round_frames;
    env->delay = live->delay;
    env->action_repeat = live->action_repeat;
    env->policy_seat = live->policy_seat;
    env->decision_mask = live->decision_mask;
    env->java_round_start = live->java_round_start;
    env->mirror_spawn = live->mirror_spawn;
    env->gas_frames = live->gas_frames;
    env->hp_shaping = live->hp_shaping;
    /* 16.5. A particle's masks need the live seats' hold flags, or a recorded own hold (and the guard
     * candidate) is dropped to neutral in the catch-up. A 42-wide ship has both flags 0: unchanged. */
    env->hold_enabled[0] = live->hold_enabled[0];
    env->hold_enabled[1] = live->hold_enabled[1];
    env->chars[0] = live->chars[0];
    env->chars[1] = live->chars[1];
    env->game.cfg = live->game.cfg;
    env->game.empty_view.empty = true;
    env->game.empty_view.f[0].data = &env->chars[0];
    env->game.empty_view.f[1].data = &env->chars[1];
    env->game.s.f[0].data = &env->chars[0];
    env->game.s.f[1].data = &env->chars[1];
    for (i = 0; i < FICE_DELAY_MAX + 1; ++i)
        env->game.delay_ring[i] = env->game.empty_view;
    for (i = 0; i < 2; ++i) {
        env->agents[i].observations = dst->obs[i];
        env->agents[i].actions = &dst->action[i];
        env->agents[i].rewards = &dst->reward[i];
        env->agents[i].terminals = &dst->terminal[i];
        env->agents[i].action_mask = dst->mask[i];
    }
}

static int honest_particles_ensure(FiceSearch *s, int n) {
    if (n < 1) return -1;
    if (s->particles != NULL && s->particle_cap >= n && s->particle_member != NULL) return 0;
    free(s->particles);
    free(s->particle_member);
    s->particles = (RolloutScratch *)calloc((size_t)n, sizeof(*s->particles));
    s->particle_member = (int *)calloc((size_t)n, sizeof(int));
    if (s->particles == NULL || s->particle_member == NULL) {
        free(s->particles);
        free(s->particle_member);
        s->particles = NULL;
        s->particle_member = NULL;
        s->particle_cap = 0;
        return -1;
    }
    s->particle_cap = n;
    return 0;
}

/* The shadow observe, the search round reset, and the honest rebuild
 * write game.hist without fice_step. Copy that window into the own-key
 * ring so the observation assert still holds on the next puf_step. */
static void fice_env_ring_from_hist(Env *env) {
    int n = (int)env->game.n_hist;
    int player, i;
    if (n < 0) n = 0;
    if (n > FICE_INPUT_LIMIT) n = FICE_INPUT_LIMIT;
    for (player = 0; player < 2; ++player) {
        env->own_ring_n[player] = n;
        for (i = 0; i < n; ++i)
            env->own_ring[player][i] = env->game.hist[i][player];
    }
}

/* Same rule as the engine's able_action: energy, then control or a
 * cancel window. Duplicated because that function is private to the
 * engine translation. */
static int threat_can_start(const FiceFighter *f, FiceAction next) {
    const FiceMotion *motion = &f->data->motions[next];
    const FiceMotion *now = &f->data->motions[f->action];
    if (f->energy < -motion->attack_start_add_energy) return 0;
    if (f->control) return 1;
    if (f->hit_confirm &&
        now->cancel_able_frame <= now->frame_number - f->remaining_frame &&
        now->cancel_able_motion_level >= motion->motion_level)
        return 1;
    return 0;
}

/* Biggest attack_hit_damage the opponent can issue right now. The mask
 * is the true fighter's, not the delayed view. Affordability is
 * energy >= -attack_start_add_energy when that cost is positive. Ties
 * keep the lower issuable index. A projectile counts by its own
 * attack_hit_damage. Returns 0 when no such action deals damage. */
static int threat_pick(const FiceFighter *f, int *out_index) {
    unsigned char mask[FICE_NUM_MACROS];
    int i, best = -1, best_damage = -1;
    if (f == NULL || f->data == NULL || out_index == NULL) return 0;
    fice_action_mask(f, mask);
    for (i = 0; i < FICE_NUM_ISSUABLE; ++i) {
        FiceAction action = fice_issuable[i];
        const FiceMotion *motion = &f->data->motions[action];
        int cost, damage;
        if (!mask[i]) continue;
        cost = -motion->attack_start_add_energy;
        if (cost > 0 && f->energy < cost) continue;
        if (!threat_can_start(f, action)) continue;
        damage = (int)motion->attack_hit_damage;
        if (damage > best_damage) {
            best_damage = damage;
            best = i;
        }
    }
    /* A window where nothing the opponent can start deals damage is not
     * a threat (11.6 review: BACK_STEP was "fired" there). */
    if (best < 0 || best_damage <= 0) return 0;
    *out_index = best;
    return 1;
}

enum { THREAT_TICKS = 32 };

typedef struct {
    int apply;
    int n_eligible;
    int step[THREAT_TICKS];
    int action[THREAT_TICKS];
    int chosen;
} ThreatPlan;

/* One catch-up. plan NULL is today's belief sample. A scan (apply 0)
 * records eligible decision ticks and still samples the belief. An apply
 * pass uses the stored threat action at the chosen step and samples the
 * belief on every other tick. */
static void honest_catchup(FiceSearch *s, RolloutScratch *dst, Env *env, int seat, int opp,
                           unsigned int *prng, int truth, ThreatPlan *plan) {
    int delay = env->delay;
    int step, crossed = 0;
    if (s->catch_trace_on) s->catch_n = 0;
    for (step = 0; step < delay; ++step) {
        if (env->decision_tick % env->action_repeat == 0) {
            /* Records are keyed by decision_tick. Java's round start
             * (8.10d) makes that equal to the live frame label in both
             * env_eval and the bridge. The 8.10c review's next_frame lookup
             * missed every record on the old one-frame offset. */
            HonestDec *d = honest_dec_get(s, env->decision_tick);
            int own = (d != NULL && d->has_actions) ? d->own_action : 0;
            int opp_action = 0;
            int threat_issue = 0;
            if (!crossed && (d == NULL || !d->has_actions)) s->honest_miss++;
            int member = s->catchup_member;
            if (member < 0 || member >= FICE_SEARCH_OPP_MAX) member = 0;
            if (plan != NULL && plan->apply && step == plan->step[plan->chosen]) {
                /* Draw anyway, so later ticks keep the scan's samples. */
                if (!truth && d != NULL && d->has_belief)
                    (void)honest_sample(d->belief[member], prng);
                opp_action = plan->action[plan->chosen];
                threat_issue = 1;
            } else if (truth && d != NULL && d->has_actions) {
                opp_action = d->opp_action;
            } else if (d != NULL && d->has_belief) {
                opp_action = honest_sample(d->belief[member], prng);
            }
            if (s->dfb && !truth && !threat_issue)
                opp_action = dfb_apply(s, env, env->masks[opp], seat, opp, opp_action, prng);
            if (plan != NULL && !plan->apply) {
                int idx = 0;
                if (threat_pick(&env->game.s.f[opp], &idx) && plan->n_eligible < THREAT_TICKS) {
                    plan->step[plan->n_eligible] = step;
                    plan->action[plan->n_eligible] = idx;
                    plan->n_eligible++;
                }
            }
            /* The step drops an action the delayed mask rejects. The threat
             * is about the true fighter, so the one bit has to be open or
             * the substitution becomes neutral. */
            if (threat_issue && opp_action >= 0 && opp_action < FICE_NUM_MACROS) {
                env->masks[opp][opp_action] = 1;
                dst->mask[opp][opp_action] = 1;
                s->threat_by_action[opp_action]++;
                s->threat_fired++;
            }
            if (seat == 0) {
                dst->action[0] = (float)own;
                dst->action[1] = (float)opp_action;
            } else {
                dst->action[1] = (float)own;
                dst->action[0] = (float)opp_action;
            }
            /* 16.0b. Replay the key the wrapper really held, not the keys the
             * recorded action would have made. */
            env->hold_forced_on[seat] = (d != NULL && d->has_actions && d->own_hold_on
                                         && !s->catch_ignore_hold) ? true : false;
            env->hold_forced_key[seat] = (d != NULL) ? d->own_hold_key : 0;
        }
        puf_step(env);
        if (s->catch_trace_on && step <= FICE_DELAY_MAX) {
            int n = env->own_ring_n[seat];
            s->catch_keys[step] = n > 0 ? env->own_ring[seat][n - 1] : 0;
            s->catch_n = step + 1;
        }
        if (env->round_boundary_reached || env->boundary_reached) crossed = 1;
    }
}

/* Rebuild an estimate of the present. game.s is the delayed frame at
 * t-delay (the view received now). Own controller and own hist come from
 * the records at that frame. Opponent fill rule (Task 8.9): no latched
 * macro, phase 0, and game.hist is key 0 for every frame before t-delay.
 * A command already in progress on the opponent at t-delay is dropped;
 * that is the expected cause when a true-key rebuild misses the live
 * present. The delay ring is filled from received frames so the views
 * over the next `delay` steps are the frames the agent really saw. Then
 * step `delay` frames: own seat replays its recorded actions, opponent
 * seat takes particle actions (or the true actions when truth is set). */
static Env *honest_setup(FiceSearch *s, RolloutScratch *dst, const Env *live, int seat) {
    int delay = live->delay;
    int t = honest_now(s);
    int past = t - delay;
    int opp = 1 - seat;
    int cap = FICE_DELAY_MAX + 1;
    int i, S;
    HonestAt *at = honest_at_get(s, past);
    HonestAt *now = honest_at_get(s, t);
    Env *env;
    honest_blank(dst, live);
    env = &dst->env;
    /* Task 8.10d. With Java's round start the placed view's frame and
     * decision_tick are one clock: the live frame label is decision_tick,
     * and the delayed view is that minus delay. A miss here is the old
     * one-frame label offset, which made every catch-up lookup fail. */
    if (live->java_round_start && now != NULL) {
        if (now->decision_tick != t) s->honest_miss++;
        if (!now->view_empty && now->view.frame + delay != t) s->honest_miss++;
    }
    if (at == NULL || now == NULL || now->view_empty) return NULL;
    honest_place(s, &env->game.s, &now->view, &env->chars[0], &env->chars[1], &env->game.cfg);
    env->game.next_frame = env->game.s.frame + 1;
    env->latched_action[seat] = at->latched_action;
    memcpy(env->latched_keys[seat], at->latched_keys, sizeof(at->latched_keys));
    env->hold_on[seat] = at->hold_on ? true : false;
    env->hold_key[seat] = at->hold_key;
    env->ctrl_emitted[seat] = at->ctrl_emitted ? true : false;
    env->ctrl_key[seat] = at->ctrl_key;
    env->ctrl_phase[seat] = at->ctrl_phase;
    env->decision_tick = at->decision_tick;
    env->tick = at->tick;
    env->round_wins[0] = at->round_wins[0];
    env->round_wins[1] = at->round_wins[1];
    env->hp_diff_sum = at->hp_diff_sum;
    env->hp_lost_sum[0] = at->hp_lost[0];
    env->hp_lost_sum[1] = at->hp_lost[1];
    env->round_end_hp[0] = at->round_end_hp[0];
    env->round_end_hp[1] = at->round_end_hp[1];
    /* Opponent fill rule: no latched macro (phase 0), hist neutral. */
    env->latched_action[opp] = 0;
    memset(env->latched_keys[opp], 0, sizeof(env->latched_keys[opp]));
    env->ctrl_emitted[opp] = false;
    env->ctrl_key[opp] = 0;
    env->ctrl_phase[opp] = 0;
    env->game.n_hist = at->n_hist;
    for (i = 0; i < at->n_hist; ++i) {
        env->game.hist[i][seat] = at->own_hist[i];
        env->game.hist[i][opp] = 0;
    }
    fice_env_ring_from_hist(env);
    /* Inclusive of t: the observation after the last catch-up step sees
     * the delayed frame received now, and that slot is not one of the
     * frames this catch-up writes. */
    for (S = past; S <= t; ++S) {
        HonestAt *sv;
        if (S < delay) continue;
        sv = honest_at_get(s, S);
        if (sv == NULL || sv->view_empty) continue;
        honest_place(s, &env->game.delay_ring[(S - delay) % cap], &sv->view,
                     &env->chars[0], &env->chars[1], &env->game.cfg);
    }
    return env;
}

static void honest_rebuild(FiceSearch *s, RolloutScratch *dst, const Env *live, int seat,
                           unsigned int prng, int truth, int threat) {
    int opp = 1 - seat;
    Env *env = honest_setup(s, dst, live, seat);
    if (env == NULL) return;
    /* A particle can predict a round end inside the catch-up. The imagined
     * next round has no records, so its lookups are not misses. Truth mode
     * replays the real opponent and does not take a threat. With no threat,
     * this is one pass and the particle matches the previous build. */
    if (!threat || truth) {
        honest_catchup(s, dst, env, seat, opp, &prng, truth, NULL);
        return;
    }
    {
        /* Scan with the ordinary belief, then rebuild once more with the
         * chosen tick replaced. No eligible tick keeps the scan, so that
         * particle is the ordinary one bitwise. The uniform draw uses this
         * particle's prng after the scan. The replay restarts from the
         * same prng and still draws at the chosen tick, so every other
         * tick samples the belief exactly as the scan did. The setup is
         * deterministic, so the second pass reruns it rather than copying
         * a scratch whose pointers name itself. */
        ThreatPlan plan;
        unsigned int prng0 = prng;
        int miss0 = s->honest_miss;
        float u;
        int pick;
        memset(&plan, 0, sizeof(plan));
        honest_catchup(s, dst, env, seat, opp, &prng, truth, &plan);
        if (plan.n_eligible == 0) {
            s->threat_none++;
            return;
        }
        u = honest_uniform(&prng);
        pick = (int)(u * (float)plan.n_eligible);
        if (pick < 0 || pick >= plan.n_eligible) pick = plan.n_eligible - 1;
        plan.chosen = pick;
        plan.apply = 1;
        /* honest_blank clears the pointer; the scan's copy is this
         * particle's own. */
        free(dst->env.proj_scratch);
        dst->env.proj_scratch = NULL;
        env = honest_setup(s, dst, live, seat);
        s->honest_miss = miss0;
        prng = prng0;
        if (env != NULL) honest_catchup(s, dst, env, seat, opp, &prng, truth, &plan);
    }
}

/* Act for the probabilities, then pick among the K best legal actions.
 * The live policy stays at its post-act state. Rollouts use the other
 * two policy objects. `belief` is the opponent model: saved before this
 * frame's observe, then advanced by that observe. With --honest, rollouts
 * start from particle estimates of the present instead of the live Env.
 * A warm-up decision, or one whose t-delay is before the round, acts as
 * the plain policy and still counts in the episode line. */
static void belief_observe_blind(FicePolicy *belief, Env *env, int opponent_seat) {
    float blind[FICE_OBS_SIZE];
    if (belief == NULL || env == NULL) return;
    fice_obs_from_frame_pending(fice_env_view(env), opponent_seat, NULL, NULL, blind);
    /* Task 16.1c. A v7 belief reads the hold block too; it has no history to give, so the lever list is
     * empty and the macro history is none, like the pending inputs above. */
    if (fice_policy_obs_spec(belief) == 7)
        fice_env_fill_v7_view(fice_env_view(env), opponent_seat, NULL, 0, NULL, blind);
    /* Task 16.10a. A v8 belief reads the opponent's own block (its tracker, already updated for this view). */
    if (fice_policy_obs_spec(belief) == 8)
        fice_read_fill(&env->read[opponent_seat], blind + FICE_OBS_V8_BLOCK);
    fice_policy_observe(belief, blind, env->masks[opponent_seat], NULL);
}

static void search_belief_observe(FiceSearch *s, FicePolicy *belief, Env *env, int opponent_seat) {
    int m;
    if (s->opp_n > 1) {
        for (m = 0; m < s->opp_n; ++m)
            belief_observe_blind(search_belief(s, m), env, opponent_seat);
        return;
    }
    belief_observe_blind(belief, env, opponent_seat);
}

static void search_belief_note(FiceSearch *s, int frame, FicePolicy *belief, const unsigned char *mask) {
    if (s->snap_at != NULL) return;
    if (s->opp_n > 1) honest_note_beliefs(s, frame, mask);
    else honest_note_belief(s, frame, belief, mask);
}

static int search_diag_capacity_ok(const FiceSearch *s) {
    return s->k >= 1 && s->k <= FICE_SEARCH_DIAG_MAX_K
        && s->n >= 1 && s->n <= FICE_SEARCH_DIAG_MAX_N;
}

static int search_factor_capacity_ok(const FiceSearch *s) {
    return s->k >= 1 && s->k <= FICE_SEARCH_FACTOR_MAX_K
        && s->n >= 1 && s->n <= FICE_SEARCH_FACTOR_MAX_N;
}

/* The lead snapshot writes factor_lead. A live decide writes factor_last. */
static FiceSearchFactorDiag *search_factor_dst(FiceSearch *s) {
    if (s == NULL || !s->factor_on || !search_factor_capacity_ok(s)) return NULL;
    return s->snap_at != NULL ? &s->factor_lead : &s->factor_last;
}

static void search_factor_open(FiceSearchFactorDiag *fd, const FiceSearch *s) {
    if (fd == NULL) return;
    memset(fd, 0, sizeof(*fd));
    fd->version = 1;
    fd->n = s->n;
    fd->horizon = s->h;
    fd->chosen_index = -1;
    fd->chosen_action = -1;
}

static void search_factor_candidates(FiceSearchFactorDiag *fd, const int *actions,
                                     const float *priors, int nk) {
    int k;
    if (fd == NULL) return;
    fd->k = nk;
    for (k = 0; k < nk && k < FICE_SEARCH_FACTOR_MAX_K; ++k) {
        fd->candidate[k] = actions[k];
        fd->prior[k] = priors[k];
    }
}

static void search_factor_return(FiceSearchFactorDiag *fd, int k, int n, float ret) {
    if (fd == NULL) return;
    if (k < 0 || n < 0 || k >= FICE_SEARCH_FACTOR_MAX_K || n >= FICE_SEARCH_FACTOR_MAX_N) return;
    fd->returns[k][n] = ret;
}

static void search_factor_finish(FiceSearchFactorDiag *fd, const int *actions, int nk, int best) {
    int k, i;
    if (fd == NULL) return;
    fd->k = nk;
    fd->chosen_action = best;
    fd->chosen_index = -1;
    for (k = 0; k < nk && k < FICE_SEARCH_FACTOR_MAX_K; ++k) {
        float total = 0.0f;
        int n = fd->n < FICE_SEARCH_FACTOR_MAX_N ? fd->n : FICE_SEARCH_FACTOR_MAX_N;
        for (i = 0; i < n; ++i) total += fd->returns[k][i];
        fd->q[k] = n > 0 ? total / (float)n : 0.0f;
        if (actions != NULL && actions[k] == best) fd->chosen_index = k;
    }
}

static void search_factor_publish(FiceSearch *s, FiceSearchFactorDiag *fd, double ms) {
    if (fd == NULL) return;
    fd->ms = ms;
    if (s->snap_at != NULL) s->factor_lead_ready = 1;
    else s->factor_valid = 1;
}

static void search_diag_begin(FiceSearchDiag *diag, const FiceSearch *s, unsigned int seed) {
    if (diag == NULL) return;
    memset(diag, 0, sizeof(*diag));
    diag->core.version = FICE_TEACHER_DIAG_VERSION;
    diag->core.size = (int)sizeof(*diag);
    diag->core.n = s->n;
    diag->core.horizon = s->h;
    diag->core.seed = seed;
    /* search_choose loads the live/belief recurrent states into every
     * rollout. Honest particles change the simulator start, not memory. */
    diag->core.initial_memory = FICE_TEACHER_MEMORY_LIVE;
    diag->core.chosen_index = -1;
    diag->plain_action = -1;
    diag->core.particles = s->honest_p;
    diag->core.lead = s->lead;
    diag->core.has_bonus = 0;
}

/* The deployed search chooses on the sum of N integer returns, not on a
 * distilled bonus. informative here means the candidate means differ.
 * returns[][] and start[][] were filled by the rollout path that ran. */
static void search_diag_finish(FiceSearchDiag *diag, const int *actions, int nk, int best) {
    int k, i, any = 0;
    if (diag == NULL) return;
    for (k = 0; k < nk; ++k) {
        float total = 0.0f;
        for (i = 0; i < diag->core.n; ++i) total += diag->returns[k][i];
        diag->q[k] = total / (float)diag->core.n;
    }
    for (k = 1; k < nk; ++k)
        if (diag->q[k] != diag->q[0]) any = 1;
    diag->core.k = nk;
    diag->core.informative = any;
    diag->core.chosen_action = best;
    diag->core.chosen_index = -1;
    for (k = 0; k < nk; ++k)
        if (actions[k] == best) {
            diag->core.chosen_index = k;
            break;
        }
}

/* G(a) = min over models of Q(a,m)-Q(a0,m). Override only when that is
 * above tau. A tie between alternatives takes the smaller action id.
 * A missing model returns a0 and does not pick from the rest. */
static int search_robust_pick(const float *gain, const int *actions, int n_actions,
                              int n_models, int a0, float tau, int *reason) {
    int i, m, best_i = -1;
    float best_g = 0.0f;
    if (reason != NULL) *reason = 2;
    if (gain == NULL || actions == NULL || n_actions < 1 || n_models < 1) return a0;
    for (i = 0; i < n_actions; ++i) {
        for (m = 0; m < n_models; ++m) {
            float d = gain[i * n_models + m];
            if (d != d) return a0;
        }
    }
    for (i = 0; i < n_actions; ++i) {
        float g;
        if (actions[i] == a0) continue;
        g = gain[i * n_models];
        for (m = 1; m < n_models; ++m) {
            float d = gain[i * n_models + m];
            if (d < g) g = d;
        }
        if (!(g > tau)) continue;
        if (best_i < 0 || g > best_g || (g == best_g && actions[i] < actions[best_i])) {
            best_g = g;
            best_i = i;
        }
    }
    if (best_i < 0) {
        if (reason != NULL) *reason = 1;
        return a0;
    }
    if (reason != NULL) *reason = 0;
    return actions[best_i];
}

FSR_LINK int search_choose_diag(FiceSearch *s, RolloutScratch *scratch, FicePolicy *live,
                         FicePolicy *roll_self, FicePolicy *roll_opp, FicePolicy *belief, Env *env,
                         int seat, int opponent_seat, unsigned int *policy_rng,
                         unsigned int game_seed, int episode, int decision, double *ms,
                         FiceSearchDiag *diag) {
    struct timespec t0, t1;
    size_t nbytes = fice_policy_state_size(live);
    void *self_before = NULL;
    void *belief_bufs[FICE_SEARCH_OPP_MAX];
    int nbel = s->opp_n > 1 ? s->opp_n : 1;
    int m;
    float probs[FICE_NUM_MACROS];
    int actions[FICE_NUM_MACROS];
    float priors[FICE_NUM_MACROS];
    const Env **starts = NULL;
    int nstarts = 1;
    int nk, k, best, best_sum, p, plain_action = 0;
    float best_prior;
    int clock_frame = env->decision_tick;
    FiceSearchFactorDiag *factor;
    int tmon = s->timing;
    memset(belief_bufs, 0, sizeof(belief_bufs));
    if (tmon) memset(&s->tm, 0, sizeof(s->tm));
    if (s->dl_ms > 0.0) s->dl_origin_ns = s->dl_frame_ns > 0 ? s->dl_frame_ns : tm_now_ns();
    if (diag != NULL && !search_diag_capacity_ok(s)) diag = NULL;
    search_diag_begin(diag, s, game_seed);
    factor = search_factor_dst(s);
    search_factor_open(factor, s);
    clock_gettime(CLOCK_MONOTONIC, &t0);
#ifdef FICE_SEARCH_PROFILE
    sp_n++;
#endif
    if (s->honest_p > 0 && !honest_ready(s, env)) {
        int plain;
#ifdef FICE_SEARCH_PROFILE
        struct timespec sp_a;
        clock_gettime(CLOCK_MONOTONIC, &sp_a);
#endif
        plain = fice_policy_act(live, env->agents[seat].observations, env->masks[seat], policy_rng);
#ifdef FICE_SEARCH_PROFILE
        sp_add(&sp_live, &sp_a);
        clock_gettime(CLOCK_MONOTONIC, &sp_a);
#endif
        search_belief_observe(s, belief, env, opponent_seat);
#ifdef FICE_SEARCH_PROFILE
        sp_add(&sp_belief, &sp_a);
#endif
        /* A lead job notes the live belief at collect, on the real frame. */
        search_belief_note(s, clock_frame, belief, env->masks[opponent_seat]);
        if (diag != NULL) {
            const float *pw = s->snap_at != NULL ? s->lead_post_w : s->post_w;
            diag->core.chosen_action = plain;
            diag->plain_action = plain;
            if (s->post_mode > 0)
                memcpy(diag->posterior, pw, (size_t)s->opp_n * sizeof(float));
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        *ms = (double)(t1.tv_sec - t0.tv_sec) * 1e3 + (double)(t1.tv_nsec - t0.tv_nsec) / 1e6;
        s->last_kind = FICE_SEARCH_KIND_WARMUP;
        s->last_ms = *ms;
        if (tmon) {
            s->tm.total = *ms;
            s->tm_last = s->tm;
        }
        if (factor != NULL) {
            factor->chosen_action = plain;
            search_factor_publish(s, factor, *ms);
        }
        return plain;
    }
    self_before = malloc(nbytes);
    for (m = 0; m < nbel; ++m) belief_bufs[m] = malloc(nbytes);
    if (self_before == NULL) {
        fprintf(stderr, "search: out of memory\n");
        exit(1);
    }
    for (m = 0; m < nbel; ++m) {
        if (belief_bufs[m] == NULL) {
            fprintf(stderr, "search: out of memory\n");
            exit(1);
        }
    }
    fice_policy_state_save(live, self_before);
    if (s->opp_n > 1) {
        for (m = 0; m < nbel; ++m)
            fice_policy_state_save(search_belief(s, m), belief_bufs[m]);
    } else {
        fice_policy_state_save(belief, belief_bufs[0]);
    }
#ifdef FICE_SEARCH_PROFILE
    {
        struct timespec sp_a;
        clock_gettime(CLOCK_MONOTONIC, &sp_a);
        plain_action = fice_policy_act(live, env->agents[seat].observations, env->masks[seat], policy_rng);
        sp_add(&sp_live, &sp_a);
        clock_gettime(CLOCK_MONOTONIC, &sp_a);
        search_belief_observe(s, belief, env, opponent_seat);
        sp_add(&sp_belief, &sp_a);
    }
#else
    {
        TM_START(tmon, tm_l);
        plain_action = fice_policy_act(live, env->agents[seat].observations, env->masks[seat], policy_rng);
        TM_ADD(tmon, s->tm.live, tm_l);
    }
    {
        TM_START(tmon, tm_b);
        search_belief_observe(s, belief, env, opponent_seat);
        TM_ADD(tmon, s->tm.belief, tm_b);
    }
#endif
    search_belief_note(s, clock_frame, belief, env->masks[opponent_seat]);
    if (s->robust_override && s->robust_test_a0_on)
        plain_action = s->robust_test_a0;
    fice_policy_last_probs(live, probs);
    nk = select_top_k(probs, env->masks[seat], s->k, actions, priors);
    if (s->robust_override && s->robust_test_inside && nk > 0)
        plain_action = actions[0];
    if (diag != NULL) diag->plain_action = plain_action;
    best = nk > 0 ? actions[0] : 0;
    best_sum = 0;
    best_prior = nk > 0 ? priors[0] : 0.0f;
    if (diag != NULL) {
        diag->core.k = nk;
        for (k = 0; k < nk; ++k) {
            diag->candidate[k] = actions[k];
            diag->prior[k] = priors[k];
        }
    }
    search_factor_candidates(factor, actions, priors, nk);
    if (s->honest_p > 0) {
        if (honest_particles_ensure(s, s->honest_p) != 0) {
            fprintf(stderr, "search: out of memory\n");
            exit(1);
        }
        nstarts = s->honest_p;
        starts = (const Env **)calloc((size_t)nstarts, sizeof(*starts));
        if (starts == NULL) {
            fprintf(stderr, "search: out of memory\n");
            exit(1);
        }
#ifdef FICE_SEARCH_PROFILE
        {
            struct timespec sp_a;
            clock_gettime(CLOCK_MONOTONIC, &sp_a);
#endif
        TM_START(tmon, tm_rb);
        search_assign_members(s, game_seed, episode, decision);
        if (diag != NULL) {
            const float *pw = s->snap_at != NULL ? s->lead_post_w : s->post_w;
            for (p = 0; p < s->honest_p && p < FICE_SEARCH_DIAG_MAX_N; ++p)
                diag->member[p] = s->particle_member[p];
            if (s->post_mode > 0)
                memcpy(diag->posterior, pw, (size_t)s->opp_n * sizeof(float));
        }
        for (p = 0; p < s->honest_p; ++p) {
            s->catchup_member = s->particle_member[p];
            honest_rebuild(s, &s->particles[p], env, seat,
                           mix_particle(game_seed, episode, decision, p), s->truth,
                           s->threat_q > 0 && p >= s->honest_p - s->threat_q);
            /* Task 8.10e. The records reach frame t-L. These steps are the
             * frames the search has not seen: own keys stay latched, and the
             * opponent keeps the catch-up's belief sample. */
            if (s->project_n > 0)
                lead_step_env(&s->particles[p].env, s->project_n);
            starts[p] = &s->particles[p].env;
        }
            TM_ADD(tmon, s->tm.rebuild, tm_rb);
#ifdef FICE_SEARCH_PROFILE
            sp_add(&sp_rebuild, &sp_a);
            sp_ready++;
        }
#endif
    } else {
        starts = (const Env **)calloc(1, sizeof(*starts));
        if (starts == NULL) {
            fprintf(stderr, "search: out of memory\n");
            exit(1);
        }
        starts[0] = env;
        if (s->opp_n > 1) {
            if (honest_particles_ensure(s, 1) != 0) {
                fprintf(stderr, "search: out of memory\n");
                exit(1);
            }
            search_assign_members(s, game_seed, episode, decision);
            if (diag != NULL) {
                const float *pw = s->snap_at != NULL ? s->lead_post_w : s->post_w;
                diag->member[0] = s->particle_member[0];
                if (s->post_mode > 0)
                    memcpy(diag->posterior, pw, (size_t)s->opp_n * sizeof(float));
            }
        }
    }
    if (diag != NULL) diag->core.starts = nstarts;
    s->guard_at = -1;
    s->guard_last_sum = s->guard_last_other = 0;
    if (s->crn && s->robust_capture && !s->robust_override) s->robust_seed_n = 0;  /* one decision's seeds */
    if (s->guard && !s->robust_override && nk >= 1 && nk < FICE_NUM_MACROS) {
        /* 16.5. The guard is a hold macro, so it is the held key on all four frames of the decision and
         * the next guard decision continues it with no neutral frame. Down-back, or back alone while the
         * opponent is airborne in the start the search itself uses (the rebuilt present under --honest,
         * never the true one). The mask bit must be open, as the env checks it when it applies the action. */
        const Env *ps = starts[0];
        int air = ps->game.s.f[opponent_seat].state == FICE_S_AIR;
        int first = air ? FICE_HOLD_BACK : FICE_HOLD_DOWN_BACK;
        int second = air ? FICE_HOLD_DOWN_BACK : FICE_HOLD_BACK;
        int g = env->masks[seat][first] ? first : env->masks[seat][second] ? second : -1;
        float mean = 0.0f;
        int present = 0;
        for (k = 0; k < nk; ++k) {
            mean += priors[k];
            if (actions[k] == g) present = 1;
        }
        if (g >= 0 && !present) {
            actions[nk] = g;
            priors[nk] = mean / (float)nk;
            s->guard_at = nk;
            nk++;
            if (diag != NULL && diag->core.k < FICE_SEARCH_DIAG_MAX_K) {
                diag->candidate[diag->core.k] = g;
                diag->prior[diag->core.k] = priors[nk - 1];
                diag->core.k = nk;
            }
            search_factor_candidates(factor, actions, priors, nk);
        }
    }
    if (s->robust_override) {
        int have_a0 = 0, ci, mi, n_models, particles, sound, shipped, scored = 0, reason = 2;
        int saved_n, saved_opp_n, saved_model;
        FicePolicy *saved_opp;
        float gain[FICE_NUM_MACROS * FICE_SEARCH_OPP_MAX];
        int sums[FICE_NUM_MACROS];
        for (ci = 0; ci < nk; ++ci) if (actions[ci] == plain_action) have_a0 = 1;
        if (!have_a0 && nk < FICE_NUM_MACROS) {
            actions[nk] = plain_action;
            priors[nk] = 0.0f;
            nk++;
        }
        n_models = s->opp_n > 0 ? s->opp_n : 1;
        if (n_models > FICE_SEARCH_OPP_MAX) n_models = FICE_SEARCH_OPP_MAX;
        shipped = s->k * s->n;
        sound = 1;
        if (s->robust_budget == 0) {
            int pairs = nk * n_models;
            particles = pairs > 0 && shipped % pairs == 0 ? shipped / pairs : 0;
            if (particles < 1) {
                particles = 1;
                sound = 0;
            }
        } else {
            particles = s->n > 0 ? s->n : 1;
        }
        saved_n = s->n;
        saved_opp_n = s->opp_n;
        saved_model = s->opp_model;
        saved_opp = s->roll_opp;
        s->n = particles;
        s->robust_sums = sums;
        s->robust_paired = 1;
        s->robust_seed_n = 0;
        s->robust_cap_models = 0;
        s->robust_group = 0;
        if (s->batched && !s->robust_sequential) {
            int flat_actions[FICE_NUM_MACROS * FICE_SEARCH_OPP_MAX];
            float flat_priors[FICE_NUM_MACROS * FICE_SEARCH_OPP_MAX];
            int flat_sums[FICE_NUM_MACROS * FICE_SEARCH_OPP_MAX];
            const void *befores[FICE_SEARCH_OPP_MAX];
            int flat_n = nk * n_models;
            int bad = 0;
            int *held_sums = s->robust_sums;
            for (mi = 0; mi < n_models; ++mi) {
                FicePolicy *model = saved_opp_n > 0 ? s->opp_m[mi].roll_opp : roll_self;
                const void *opp_state = belief_bufs[mi < nbel ? mi : 0];
                if (model == NULL || opp_state == NULL) bad = 1;
                befores[mi] = opp_state;
                for (k = 0; k < nk; ++k) {
                    flat_actions[mi * nk + k] = actions[k];
                    flat_priors[mi * nk + k] = priors[k];
                }
            }
            if (bad || flat_n < 1) {
                reason = 2;
                best = plain_action;
            } else {
                s->opp_n = n_models;
                s->opp_model = 1;
                s->robust_group = nk;
                s->robust_sums = flat_sums;
                search_batched_scores(s, starts, nstarts, roll_self, self_before, befores[0],
                                      befores, flat_actions, flat_n, seat, opponent_seat,
                                      game_seed, episode, decision, &best, &best_sum,
                                      &best_prior, flat_priors, NULL);
                s->robust_sums = held_sums;
                s->robust_group = 0;
                for (mi = 0; mi < n_models; ++mi) {
                    int a0_at = 0, ai, ck;
                    float q0;
                    for (k = 0; k < nk; ++k) sums[k] = flat_sums[mi * nk + k];
                    for (ai = 0; ai < nk; ++ai)
                        if (actions[ai] == plain_action) a0_at = ai;
                    q0 = (float)sums[a0_at] / (float)particles;
                    for (k = 0; k < nk; ++k)
                        gain[k * n_models + mi] = (float)sums[k] / (float)particles - q0;
                    if (s->robust_capture && mi < FICE_SEARCH_OPP_MAX) {
                        for (ck = 0; ck < nk && ck < FICE_NUM_MACROS; ++ck)
                            s->robust_cap_sums[mi][ck] = sums[ck];
                        s->robust_cap_nk = nk;
                        s->robust_cap_models = mi + 1;
                    }
                    scored++;
                }
                reason = 0;
            }
        } else
        for (mi = 0; mi < n_models; ++mi) {
            FicePolicy *model = saved_opp_n > 0 ? s->opp_m[mi].roll_opp : roll_self;
            const void *opp_state = belief_bufs[mi < nbel ? mi : 0];
            int incomplete = model == NULL || opp_state == NULL;
            int ck;
            if (incomplete) {
                reason = 2;
                best = plain_action;
                break;
            }
            s->robust_model_i = mi;
            s->opp_n = 1;
            s->opp_model = 1;
            s->roll_opp = model;
            if (s->batched) {
                search_batched_scores(s, starts, nstarts, roll_self, self_before, opp_state,
                                      NULL, actions, nk, seat, opponent_seat, game_seed,
                                      episode, decision, &best, &best_sum, &best_prior, priors, NULL);
            } else {
                for (k = 0; k < nk; ++k) {
                    int sum = 0, n;
                    for (n = 0; n < particles; ++n) {
                        int seed_k = (s->robust_paired || s->crn) ? 0 : k;
                        unsigned int seed = mix_seed(game_seed, episode, decision, seed_k, n);
                        float ret;
                        if (s->robust_capture && s->robust_seed_n < 96) {
                            int at = s->robust_seed_n++;
                            s->robust_seed_val[at] = seed;
                            s->robust_seed_k[at] = (unsigned char)k;
                            s->robust_seed_part[at] = (unsigned char)n;
                            s->robust_seed_model[at] = (unsigned char)s->robust_model_i;
                        }
                        ret = rollout_score(scratch, starts[n % nstarts], roll_self, model,
                                                   self_before, opp_state, seat, opponent_seat,
                                                   actions[k], s->h, seed);
                        sum += (int)ret;
                    }
                    sums[k] = sum;
                }
            }
            {
                int a0_at = 0, ai;
                float q0;
                for (ai = 0; ai < nk; ++ai)
                    if (actions[ai] == plain_action) a0_at = ai;
                q0 = (float)sums[a0_at] / (float)particles;
                for (k = 0; k < nk; ++k)
                    gain[k * n_models + mi] = (float)sums[k] / (float)particles - q0;
            }
            if (s->robust_capture && mi < FICE_SEARCH_OPP_MAX) {
                for (ck = 0; ck < nk && ck < FICE_NUM_MACROS; ++ck)
                    s->robust_cap_sums[mi][ck] = sums[ck];
                s->robust_cap_nk = nk;
                s->robust_cap_models = mi + 1;
            }
            scored++;
            reason = 0;
        }
        s->robust_paired = 0;
        s->robust_sums = NULL;
        s->n = saved_n;
        s->opp_n = saved_opp_n;
        s->opp_model = saved_model;
        s->roll_opp = saved_opp;
        if (reason != 2)
            best = search_robust_pick(gain, actions, nk, n_models, plain_action, s->robust_tau, &reason);
        s->robust_decisions++;
        s->robust_last_a0 = plain_action;
        s->robust_last_action = best;
        s->robust_last_reason = reason;
        s->robust_last_rollouts = nk * scored * particles;
        s->robust_last_sound = sound;
        s->robust_rollouts_total += s->robust_last_rollouts;
        if (sound == 0) s->robust_unsound++;
        if (reason == 0) s->robust_overrides++;
        else {
            s->robust_abstain++;
            if (reason == 2) s->robust_abstain_incomplete++;
            else s->robust_abstain_gain++;
        }
    } else if (s->batched) {
        const void *opp_befores[FICE_SEARCH_OPP_MAX];
        for (m = 0; m < nbel; ++m) opp_befores[m] = belief_bufs[m];
        search_batched_scores(s, starts, nstarts, roll_self, self_before, belief_bufs[0],
                              s->opp_n > 1 ? opp_befores : NULL,
                              actions, nk, seat,
                              opponent_seat, game_seed, episode, decision, &best, &best_sum,
                              &best_prior, priors, diag);
    } else {
        for (k = 0; k < nk; ++k) {
            int sum = 0, n;
            for (n = 0; n < s->n; ++n) {
                int particle = n % nstarts;
                int member = 0;
                FicePolicy *opp_pol = roll_opp;
                const void *opp_state = belief_bufs[0];
                float ret;
                if (s->opp_n > 1 && s->particle_member != NULL) {
                    member = s->particle_member[particle];
                    if (member < 0 || member >= s->opp_n) member = 0;
                    opp_pol = s->opp_m[member].roll_opp;
                    opp_state = belief_bufs[member];
                }
                ret = rollout_score(scratch, starts[particle], roll_self, opp_pol,
                                          self_before, opp_state, seat, opponent_seat, actions[k],
                                          s->h, mix_seed(game_seed, episode, decision,
                                                         (s->robust_paired || s->crn) ? 0 : k, n));
                sum += (int)ret;
                if (diag != NULL) {
                    diag->returns[k][n] = ret;
                    diag->start[k][n] = particle;
                }
                search_factor_return(factor, k, n, ret);
            }
            if (k == s->guard_at) s->guard_last_sum = sum;
            else if (s->guard_at >= 0 && (k == 0 || (k == 1 && s->guard_at == 0) || sum > s->guard_last_other))
                s->guard_last_other = sum;
            if (k == 0 || sum > best_sum || (sum == best_sum && priors[k] > best_prior)) {
                best = actions[k];
                best_sum = sum;
                best_prior = priors[k];
            }
        }
    }
    if (s->guard_force && s->guard_at >= 0) best = actions[s->guard_at];
    s->guard_decisions++;
    if (s->guard_at >= 0) {
        s->guard_cands++;
        if (best == actions[s->guard_at]) s->guard_chosen++;
        s->guard_gap_sum += s->guard_last_sum - s->guard_last_other;
        s->guard_gap_n++;
    }
    search_diag_finish(diag, actions, nk, best);
    search_factor_finish(factor, actions, nk, best);
    free(starts);
    free(self_before);
    for (m = 0; m < nbel; ++m) free(belief_bufs[m]);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    *ms = (double)(t1.tv_sec - t0.tv_sec) * 1e3 + (double)(t1.tv_nsec - t0.tv_nsec) / 1e6;
    s->last_kind = FICE_SEARCH_KIND_ROLLOUT;
    s->last_ms = *ms;
    s->work_ms += *ms;
    if (tmon) {
        s->tm.total = *ms;
        s->tm_last = s->tm;
    }
    search_factor_publish(s, factor, *ms);
    return best;
}

FSR_LINK int search_choose(FiceSearch *s, RolloutScratch *scratch, FicePolicy *live,
                                FicePolicy *roll_self, FicePolicy *roll_opp, FicePolicy *belief,
                                Env *env, int seat, int opponent_seat, unsigned int *policy_rng,
                                unsigned int game_seed, int episode, int decision, double *ms) {
    return search_choose_diag(s, scratch, live, roll_self, roll_opp, belief, env, seat,
                              opponent_seat, policy_rng, game_seed, episode, decision, ms, NULL);
}

/* Step `n` frames on a private env. A round end stops the projection:
 * the frames past it are a different round, with no latched macro. */
static void lead_step_env(Env *env, int n) {
    int i;
    if (env == NULL || n < 1) return;
    if (env->round_boundary_reached || env->boundary_reached) return;
    for (i = 0; i < n; ++i) {
        puf_step(env);
        if (env->round_boundary_reached || env->boundary_reached) return;
    }
}

FSR_LINK void search_live_bookkeeping(FiceSearch *s, FicePolicy *live, FicePolicy *belief,
                                    Env *env, int seat, unsigned int *rng) {
    int opp = 1 - seat;
    (void)fice_policy_act(live, env->agents[seat].observations, env->masks[seat], rng);
    search_belief_observe(s, belief, env, opp);
    if (s->honest_p > 0)
        search_belief_note(s, env->decision_tick, belief, env->masks[opp]);
}

static int search_lead_ensure(FiceSearch *s, FicePolicy *live, FicePolicy *belief) {
    size_t nbytes;
    int m;
    if (s->roll_self == NULL || s->roll_opp == NULL || s->rollout == NULL) return -1;
    if (s->lead_src == NULL) s->lead_src = (RolloutScratch *)calloc(1, sizeof(*s->lead_src));
    if (s->lead_view == NULL) s->lead_view = (RolloutScratch *)calloc(1, sizeof(*s->lead_view));
    if (s->lead_live == NULL) s->lead_live = fice_policy_batch_share(live, 1);
    if (s->lead_belief == NULL) s->lead_belief = fice_policy_batch_share(belief, 1);
    nbytes = fice_policy_state_size(live);
    if (nbytes == 0) return -1;
    if (s->lead_live_state == NULL) s->lead_live_state = malloc(nbytes);
    if (s->lead_belief_state == NULL) s->lead_belief_state = malloc(nbytes);
    s->lead_belief_m[0] = s->lead_belief;
    s->lead_belief_state_m[0] = s->lead_belief_state;
    if (s->opp_n > 1) {
        for (m = 0; m < s->opp_n; ++m) {
            if (s->lead_belief_m[m] == NULL)
                s->lead_belief_m[m] = fice_policy_batch_share(s->opp_m[m].belief, 1);
            if (s->lead_belief_state_m[m] == NULL)
                s->lead_belief_state_m[m] = malloc(nbytes);
            if (s->lead_belief_m[m] == NULL || s->lead_belief_state_m[m] == NULL)
                return -1;
        }
        s->lead_belief = s->lead_belief_m[0];
        s->lead_belief_state = s->lead_belief_state_m[0];
    }
    if (s->lead_src == NULL || s->lead_view == NULL || s->lead_live == NULL
        || s->lead_belief == NULL || s->lead_live_state == NULL || s->lead_belief_state == NULL)
        return -1;
    return 0;
}

/* The snapshot was filled by begin. This does not read or write the live
 * policy, the belief policy, or the live honest tables. */
static int search_lead_execute(FiceSearch *s) {
    double ms = 0.0;
    int seat = s->lead_seat;
    int opp = 1 - seat;
    unsigned int rng = s->lead_rng;
    int action;
    Env *acted;
    s->snap_at = s->lead_at;
    s->snap_dec = s->lead_dec;
    s->snap_latest = s->lead_latest;
    s->project_n = s->lead;
    fice_policy_state_load(s->lead_live, s->lead_live_state);
    if (s->opp_n > 1) {
        int m;
        for (m = 0; m < s->opp_n; ++m)
            fice_policy_state_load(s->lead_belief_m[m], s->lead_belief_state_m[m]);
    } else {
        fice_policy_state_load(s->lead_belief, s->lead_belief_state);
    }
    acted = &s->lead_src->env;
    if (s->lead > 0 && s->honest_p > 0) {
        int saved = s->honest_miss;
        int i;
        if (s->opp_n > 1) {
            if (honest_particles_ensure(s, s->honest_p) == 0)
                search_assign_members(s, s->seed, s->lead_episode, s->lead_decision);
            s->catchup_member = s->particle_member != NULL ? s->particle_member[0] : 0;
        }
        honest_rebuild(s, s->lead_view, &s->lead_src->env, seat,
                       mix_particle(s->seed, s->lead_episode, s->lead_decision, 0), s->truth, 0);
        s->honest_miss = saved;
        /* Frames t-L+1 .. t-1 are observes on the copy. Frame t is the act
         * inside search_choose. The live policy is not this copy. */
        for (i = 0; i < s->lead; ++i) {
            if (s->lead_view->env.round_boundary_reached || s->lead_view->env.boundary_reached)
                break;
            puf_step(&s->lead_view->env);
            if (i + 1 < s->lead && !s->lead_view->env.round_boundary_reached
                && !s->lead_view->env.boundary_reached) {
                fice_policy_observe(s->lead_live, s->lead_view->env.agents[seat].observations,
                                    s->lead_view->env.masks[seat], NULL);
                if (s->opp_n > 1) {
                    int m;
                    for (m = 0; m < s->opp_n; ++m)
                        belief_observe_blind(s->lead_belief_m[m], &s->lead_view->env, opp);
                } else {
                    belief_observe_blind(s->lead_belief, &s->lead_view->env, opp);
                }
            }
        }
        acted = &s->lead_view->env;
    } else if (s->lead > 0) {
        lead_step_env(&s->lead_src->env, s->lead);
        s->project_n = 0;
    }
    action = search_choose_diag(s, s->rollout, s->lead_live, s->roll_self, s->roll_opp,
                                s->lead_belief, acted, seat, opp, &rng, s->seed,
                                s->lead_episode, s->lead_decision, &ms,
                                s->diag_on ? &s->diag_lead : NULL);
    s->project_n = 0;
    s->snap_at = NULL;
    s->snap_dec = NULL;
    return action;
}

static void *search_lead_main(void *arg) {
    FiceSearch *s = (FiceSearch *)arg;
    pthread_mutex_lock(&s->lead_mu);
    while (!s->lead_stop) {
        while (!s->lead_stop && !s->lead_posted)
            pthread_cond_wait(&s->lead_wake, &s->lead_mu);
        if (s->lead_stop) break;
        s->lead_posted = 0;
        pthread_mutex_unlock(&s->lead_mu);
        {
            int action = search_lead_execute(s);
            pthread_mutex_lock(&s->lead_mu);
            s->lead_action = action;
            s->lead_ready = 1;
            pthread_cond_signal(&s->lead_done);
        }
    }
    pthread_mutex_unlock(&s->lead_mu);
    return NULL;
}

static int search_lead_thread(FiceSearch *s) {
    if (s->lead_inited) return 0;
    if (pthread_mutex_init(&s->lead_mu, NULL) != 0) return -1;
    if (pthread_cond_init(&s->lead_wake, NULL) != 0) return -1;
    if (pthread_cond_init(&s->lead_done, NULL) != 0) return -1;
    s->lead_stop = 0;
    s->lead_posted = 0;
    s->lead_ready = 0;
    s->lead_inited = 1;
    if (pthread_create(&s->lead_thread, NULL, search_lead_main, s) != 0) {
        s->lead_inited = 0;
        return -1;
    }
    return 0;
}

static void search_lead_free_beliefs(FiceSearch *s) {
    int m;
    fice_policy_free(s->lead_live);
    s->lead_live = NULL;
    free(s->lead_live_state);
    s->lead_live_state = NULL;
    for (m = 0; m < FICE_SEARCH_OPP_MAX; ++m) {
        if (s->lead_belief_m[m] != NULL && s->lead_belief_m[m] != s->lead_belief)
            fice_policy_free(s->lead_belief_m[m]);
        if (s->lead_belief_state_m[m] != NULL && s->lead_belief_state_m[m] != s->lead_belief_state)
            free(s->lead_belief_state_m[m]);
        s->lead_belief_m[m] = NULL;
        s->lead_belief_state_m[m] = NULL;
    }
    fice_policy_free(s->lead_belief);
    free(s->lead_belief_state);
    s->lead_belief = NULL;
    s->lead_belief_state = NULL;
    free(s->lead_src);
    free(s->lead_view);
    s->lead_src = NULL;
    s->lead_view = NULL;
}

static void search_lead_stop(FiceSearch *s) {
    if (s == NULL || !s->lead_inited) {
        if (s != NULL) search_lead_free_beliefs(s);
        return;
    }
    pthread_mutex_lock(&s->lead_mu);
    s->lead_stop = 1;
    pthread_cond_signal(&s->lead_wake);
    pthread_mutex_unlock(&s->lead_mu);
    pthread_join(s->lead_thread, NULL);
    pthread_mutex_destroy(&s->lead_mu);
    pthread_cond_destroy(&s->lead_wake);
    pthread_cond_destroy(&s->lead_done);
    s->lead_inited = 0;
    s->lead_have = 0;
    s->lead_skip = 0;
    search_lead_free_beliefs(s);
}

/* Drop a job the next decision will not collect. The coordinator is
 * left running. */
FSR_LINK void search_lead_cancel(FiceSearch *s) {
    if (s == NULL) return;
    if (!s->lead_inited) {
        s->lead_have = 0;
        s->lead_skip = 0;
        return;
    }
    pthread_mutex_lock(&s->lead_mu);
    while (s->lead_have && !s->lead_ready)
        pthread_cond_wait(&s->lead_done, &s->lead_mu);
    s->lead_ready = 0;
    s->lead_have = 0;
    s->lead_skip = 0;
    pthread_mutex_unlock(&s->lead_mu);
}

/* 0 posted or skipped. -1 could not snapshot. A skip (not honest-ready,
 * or L == 0) leaves collect to run the synchronous search. */
FSR_LINK int search_lead_begin(FiceSearch *s, Env *env, FicePolicy *live, FicePolicy *belief,
                             int seat, int episode, int decision, unsigned int policy_rng) {
    size_t nbytes;
    if (s == NULL || env == NULL || live == NULL || belief == NULL) return -1;
    /* Prefix replay begins on every lead frame and collects once, at the
     * target. The job already running owns the snapshot, the particles and
     * the worker scratch. A second begin used to overwrite them in place,
     * so two searches stepped one rollout and tore its own-key ring.
     * Inline runs the search on this thread, so there is nothing to drain. */
    if (!s->lead_inline)
        search_lead_cancel(s);
    if (s->lead <= 0 || !honest_ready(s, env)) {
        s->lead_skip = s->lead > 0;
        return 0;
    }
    if (search_lead_ensure(s, live, belief) != 0) return -1;
    if (!s->lead_inline && search_lead_thread(s) != 0) return -1;
    nbytes = fice_policy_state_size(live);
    bind_rollout(s->lead_src, env);
    fice_policy_state_save(live, s->lead_live_state);
    if (s->opp_n > 1) {
        int m;
        for (m = 0; m < s->opp_n; ++m)
            fice_policy_state_save(s->opp_m[m].belief, s->lead_belief_state_m[m]);
    } else {
        fice_policy_state_save(belief, s->lead_belief_state);
    }
    memcpy(s->lead_at, s->at, sizeof(s->lead_at));
    memcpy(s->lead_dec, s->dec, sizeof(s->lead_dec));
    {
        int m;
        for (m = 0; m < FICE_SEARCH_OPP_MAX; ++m) {
            s->lead_w[m] = s->post_mode == 2 ? s->post_w[m] : s->opp_w[m];
            s->lead_post_w[m] = s->post_w[m];
        }
    }
    s->lead_latest = s->latest;
    s->lead_rng = policy_rng;
    s->lead_seat = seat;
    s->lead_episode = episode;
    s->lead_decision = decision;
    (void)nbytes;
    if (s->lead_inline) {
        s->lead_action = search_lead_execute(s);
        s->lead_ready = 1;
        s->lead_have = 1;
        s->lead_skip = 0;
        return 0;
    }
    pthread_mutex_lock(&s->lead_mu);
    s->lead_ready = 0;
    s->lead_have = 1;
    s->lead_skip = 0;
    s->lead_posted = 1;
    pthread_cond_signal(&s->lead_wake);
    pthread_mutex_unlock(&s->lead_mu);
    return 0;
}

/* 0 writes *action from the job. 1 means there was no job: the caller
 * runs search_choose on the live state. *waited is 1 when the job was
 * still running at the call. */
FSR_LINK int search_lead_collect(FiceSearch *s, int *action, double *wait_ms, int *waited) {
    struct timespec t0, t1;
    int did_wait = 0;
    double ms = 0.0;
    if (s == NULL || action == NULL) return 1;
    if (s->lead_skip || !s->lead_have) {
        s->lead_skip = 0;
        if (wait_ms != NULL) *wait_ms = 0.0;
        if (waited != NULL) *waited = 0;
        s->lead_fallbacks++;
        return 1;
    }
    clock_gettime(CLOCK_MONOTONIC, &t0);
    if (s->lead_inline) {
        *action = s->lead_action;
        s->lead_ready = 0;
        s->lead_have = 0;
    } else {
        pthread_mutex_lock(&s->lead_mu);
        did_wait = !s->lead_ready;
        while (!s->lead_ready)
            pthread_cond_wait(&s->lead_done, &s->lead_mu);
        *action = s->lead_action;
        s->lead_ready = 0;
        s->lead_have = 0;
        pthread_mutex_unlock(&s->lead_mu);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    ms = (double)(t1.tv_sec - t0.tv_sec) * 1e3 + (double)(t1.tv_nsec - t0.tv_nsec) / 1e6;
    if (wait_ms != NULL) *wait_ms = ms;
    if (waited != NULL) *waited = did_wait;
    s->lead_collects++;
    if (did_wait) s->lead_waits++;
    s->lead_wait_ms_sum += ms;
    if (ms > s->lead_wait_ms_max) s->lead_wait_ms_max = ms;
    return 0;
}

/* Task 8.10b. The bridge calls these. env_eval includes the same
 * definitions, so --honest-proto and libfice.so are one implementation.
 * Observe, then decide, on a decision frame. own_key and own_ctrl are the
 * emission the observation is conditioned on. */
#ifdef FICE_SEARCH_STANDALONE
#define FSR_API
#else
#define FSR_API static
#endif

static int search_shadow_init(FiceSearch *s, const char *chars, const char *c1, const char *c2) {
    RolloutScratch *sh = s->shadow;
    Env *env = &sh->env;
    FiceConfig cfg;
    char err[256];
    int i;
    memset(sh, 0, sizeof(*sh));
    env->num_agents = 2;
    env->bot_seat = -1;
    env->frozen_seat = -1;
    env->rounds = 1;
    env->round_frames = 3600;
    env->delay = s->delay;
    env->action_repeat = s->action_repeat;
    env->policy_seat = s->seat;
    /* Task 8.10d. Rollouts and the catch-up use Java's round start, the
     * same clock search_plant already stores (frame == decision_tick). */
    env->java_round_start = 1;
    if (fice_load_char(chars, c1, &env->chars[0], err, (int)sizeof(err)) != 0) return -1;
    if (fice_load_char(chars, c2, &env->chars[1], err, (int)sizeof(err)) != 0) return -1;
    fice_config_default(&cfg);
    cfg.rounds = env->rounds;
    cfg.round_frames = env->round_frames;
    fice_init(&env->game, &cfg, &env->chars[0], &env->chars[1]);
    env->game.empty_view.empty = true;
    for (i = 0; i < 2; ++i) {
        env->agents[i].observations = sh->obs[i];
        env->agents[i].actions = &sh->action[i];
        env->agents[i].rewards = &sh->reward[i];
        env->agents[i].terminals = &sh->terminal[i];
        env->agents[i].action_mask = sh->mask[i];
        fice_action_mask_empty(env->masks[i]);
        s->super_cost[i] = fice_super_cost(chars, i == 0 ? c1 : c2);
        if (s->super_cost[i] < 0) s->super_cost[i] = 150;
    }
    s->decode = (FiceGame *)calloc(1, sizeof(*s->decode));
    if (s->decode == NULL) return -1;
    fice_init(s->decode, &cfg, &env->chars[0], &env->chars[1]);
    return 0;
}

static void search_push_key(FiceSearch *s, int key) {
    if (s->n_keys_kept == FICE_OBS_HIST_KEYS) {
        memmove(s->keys_kept, s->keys_kept + 1, (size_t)(FICE_OBS_HIST_KEYS - 1));
        s->n_keys_kept = FICE_OBS_HIST_KEYS - 1;
    }
    s->keys_kept[s->n_keys_kept++] = (FiceKey)key;
}

static void search_push_macro(FiceSearch *s, int action) {
    if (s->n_macros_kept == FICE_OBS_HIST_MACROS) {
        memmove(s->macros_kept, s->macros_kept + 1, (size_t)(FICE_OBS_HIST_MACROS - 1) * sizeof(int));
        s->n_macros_kept = FICE_OBS_HIST_MACROS - 1;
    }
    s->macros_kept[s->n_macros_kept++] = action;
}

static void search_pending(const FiceSearch *s, FicePending *pending) {
    int i;
    memset(pending, 0, sizeof(*pending));
    pending->n_keys = s->n_keys_kept;
    if (s->n_keys_kept > 0)
        memcpy(pending->keys, s->keys_kept, (size_t)s->n_keys_kept);
    pending->n_macros = s->n_macros_kept;
    for (i = 0; i < FICE_OBS_HIST_MACROS; ++i) pending->macros[i] = -1;
    for (i = 0; i < s->n_macros_kept; ++i) pending->macros[i] = s->macros_kept[i];
}

/* Put this wire where fice_delayed_view will read it, at the live index. */
static void search_plant(FiceSearch *s, const void *wire, int wire_len) {
    Env *env = &s->shadow->env;
    int cap = FICE_DELAY_MAX + 1;
    int live = s->tick;
    unsigned char empty = wire_len > 0 ? ((const unsigned char *)wire)[0] : 1;
    env->game.s.frame = live;
    env->game.next_frame = live + 1;
    env->decision_tick = live;
    env->tick = live;
    if (live < s->delay) return;
    if (empty) {
        env->game.delay_ring[(live - s->delay) % cap] = env->game.empty_view;
        return;
    }
    fice_init(s->decode, &env->game.cfg, &env->chars[0], &env->chars[1]);
    if (fice_state_from_wire(s->decode, 0, wire, wire_len, 0, NULL, 0, NULL,
                             NULL, 0, NULL, NULL) != 0) {
        s->proto_fail++;
        env->game.delay_ring[(live - s->delay) % cap] = env->game.empty_view;
        return;
    }
    env->game.delay_ring[(live - s->delay) % cap] = s->decode->s;
    env->game.delay_ring[(live - s->delay) % cap].f[0].data = &env->chars[0];
    env->game.delay_ring[(live - s->delay) % cap].f[1].data = &env->chars[1];
}

FSR_API unsigned int fice_search_policy_rng(const FiceSearch *s) {
    return s == NULL ? 0u : s->policy_rng;
}

/* 14.3b rework 1. The state a burn-in must reproduce: honest ring, posterior,
 * kept keys, and the live and belief recurrent states. Scratch particles and
 * worker threads are not part of it. Fighter character pointers are nulled
 * so two searches of the same game hash the same. */
static unsigned long long fice_search_dig_mix(unsigned long long h, unsigned long long v) {
    h ^= v;
    h *= 0x100000001b3ull;
    return h;
}

static unsigned long long fice_search_dig_bytes(unsigned long long h, const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    size_t i;
    for (i = 0; i < n; ++i) h = fice_search_dig_mix(h, b[i]);
    return h;
}

static unsigned long long fice_search_dig_policy(unsigned long long h, const FicePolicy *pol) {
    size_t n;
    void *buf;
    if (pol == NULL) return h;
    n = fice_policy_state_size(pol);
    if (n == 0) return h;
    buf = malloc(n);
    if (buf == NULL) return h;
    fice_policy_state_save(pol, buf);
    h = fice_search_dig_bytes(h, buf, n);
    free(buf);
    return h;
}

FSR_API unsigned long long fice_search_state_digest(const FiceSearch *s) {
    unsigned long long h = 0xcbf29ce484222325ull;
    int i, m;
    const FicePolicy *seen[FICE_SEARCH_OPP_MAX + 2];
    int nseen = 0;
    if (s == NULL) return 0;
    h = fice_search_dig_mix(h, (unsigned long long)s->tick);
    h = fice_search_dig_mix(h, (unsigned long long)s->decision);
    h = fice_search_dig_mix(h, (unsigned long long)s->episode);
    h = fice_search_dig_mix(h, s->policy_rng);
    h = fice_search_dig_mix(h, s->seed);
    h = fice_search_dig_mix(h, (unsigned long long)s->latest);
    h = fice_search_dig_mix(h, (unsigned long long)s->honest_miss);
    h = fice_search_dig_mix(h, (unsigned long long)s->n_keys_kept);
    h = fice_search_dig_mix(h, (unsigned long long)s->n_macros_kept);
    h = fice_search_dig_mix(h, (unsigned long long)s->post_events);
    h = fice_search_dig_mix(h, (unsigned long long)s->post_skip);
    h = fice_search_dig_bytes(h, s->keys_kept, sizeof(s->keys_kept));
    h = fice_search_dig_bytes(h, s->macros_kept, sizeof(s->macros_kept));
    h = fice_search_dig_bytes(h, s->post_L, sizeof(s->post_L));
    h = fice_search_dig_bytes(h, s->post_w, sizeof(s->post_w));
    for (i = 0; i < 32; ++i) {
        HonestAt at = s->at[i];
        at.view.f[0].data = NULL;
        at.view.f[1].data = NULL;
        h = fice_search_dig_bytes(h, &at, sizeof(at));
        h = fice_search_dig_bytes(h, &s->dec[i], sizeof(s->dec[i]));
    }
    seen[nseen++] = s->live;
    h = fice_search_dig_policy(h, s->live);
    seen[nseen++] = s->belief;
    if (s->belief != s->live) h = fice_search_dig_policy(h, s->belief);
    for (m = 0; m < s->opp_n && m < FICE_SEARCH_OPP_MAX; ++m) {
        const FicePolicy *pol = s->opp_m[m].belief;
        int already = 0, k;
        for (k = 0; k < nseen; ++k) if (seen[k] == pol) already = 1;
        if (!already && nseen < FICE_SEARCH_OPP_MAX + 2) {
            seen[nseen++] = pol;
            h = fice_search_dig_policy(h, pol);
        }
    }
    return h;
}

FSR_API int fice_search_honest_misses(const FiceSearch *s) {
    return s == NULL ? -1 : s->honest_miss;
}

FSR_API int fice_search_set_threat(FiceSearch *s, int q) {
    if (s == NULL || s->match_started) return -1;
    if (s->honest_p < 1) {
        fprintf(stderr, "fice_search_set_threat: honest mode is off\n");
        return -1;
    }
    if (q < 0 || q > s->honest_p - 1) {
        fprintf(stderr, "fice_search_set_threat: q %d is outside 0..%d\n", q, s->honest_p - 1);
        return -1;
    }
    s->threat_q = q;
    return 0;
}

FSR_API int fice_search_threat_fired(const FiceSearch *s) {
    return s == NULL ? -1 : s->threat_fired;
}

FSR_API int fice_search_threat_none(const FiceSearch *s) {
    return s == NULL ? -1 : s->threat_none;
}

FSR_API int fice_search_threat_actions(const FiceSearch *s, char *buf, int len) {
    int i, used = 0;
    if (s == NULL || buf == NULL || len < 1) return -1;
    buf[0] = '\0';
    for (i = 0; i < FICE_NUM_MACROS; ++i) {
        int wrote;
        if (s->threat_by_action[i] <= 0) continue;
        wrote = snprintf(buf + used, (size_t)(len - used), "%s%s %d",
                         used > 0 ? " " : "",
                         fice_action_names[fice_issuable[i]], s->threat_by_action[i]);
        if (wrote < 0 || used + wrote >= len) {
            buf[len - 1] = '\0';
            return -1;
        }
        used += wrote;
    }
    return 0;
}

static void search_opp_free(FiceSearch *s) {
    int m;
    int n = s->opp_n > 0 ? s->opp_n : 0;
    if (n < 1) {
        fice_policy_free(s->roll_opp);
        fice_policy_free(s->belief);
        s->roll_opp = NULL;
        s->belief = NULL;
        return;
    }
    for (m = 0; m < n; ++m) {
        fice_policy_free(s->opp_m[m].roll_opp);
        fice_policy_free(s->opp_m[m].belief);
        s->opp_m[m].roll_opp = NULL;
        s->opp_m[m].belief = NULL;
        s->opp_m[m].shared = 0;
    }
    s->roll_opp = NULL;
    s->belief = NULL;
    s->opp_n = 0;
}

FSR_API void fice_search_free(FiceSearch *s) {
    if (s == NULL) return;
    search_workers_release(s);
    honest_release(s);
    fice_policy_free(s->live);
    fice_policy_free(s->roll_self);
    s->live = NULL;
    s->roll_self = NULL;
    search_opp_free(s);
    free(s->shadow);
    free(s->rollout);
    free(s->decode);
    free(s);
}

static FiceSearch *search_new(const char *chars_dir, const char *c1, const char *c2, int seat,
                              int k, int n, int h, int p, int threads, unsigned int seed) {
    FiceSearch *s;
    if (chars_dir == NULL || c1 == NULL || c2 == NULL) return NULL;
    if (seat != 0 && seat != 1) return NULL;
    if (k < 1 || n < 1 || h < 0 || p < 1 || p > n || threads < 1) return NULL;
    s = (FiceSearch *)calloc(1, sizeof(*s));
    if (s == NULL) return NULL;
    s->k = k;
    s->n = n;
    s->h = h;
    s->threads = threads;
    s->batched = 1;
    s->honest_p = p;
    s->proto = 1;
    s->latest = -1;
    s->seat = seat;
    s->delay = FICE_DELAY;
    s->action_repeat = 4;
    s->rounds = 1;
    s->round_frames = 3600;
    s->seed = seed;
    s->policy_rng = seed ^ 0x9E3779B9u;
    s->shadow = (RolloutScratch *)calloc(1, sizeof(*s->shadow));
    s->rollout = (RolloutScratch *)calloc(1, sizeof(*s->rollout));
    if (s->shadow == NULL || s->rollout == NULL || search_shadow_init(s, chars_dir, c1, c2) != 0) {
        fice_search_free(s);
        return NULL;
    }
    return s;
}

static int search_adopt(FiceSearch *s, FicePolicy *live, FicePolicy *self, FicePolicy *opp,
                        FicePolicy *belief) {
    s->live = live;
    /* Task 16.1c. The shadow's rows, and every particle copied from it, are v7 rows when the net is v7. */
    if (live != NULL && s->shadow != NULL && fice_policy_obs_spec(live) == 7) {
        s->shadow->env.obs_spec = 7;
        s->shadow->env.obs_width = FICE_OBS_V7_SIZE;
    }
    /* Task 16.10a. A v8 net reads v3 plus the opponent-reading block. The opponent model and the belief are
     * nets of the same spec (checked where they are set), so both seats' rows carry their own block. */
    if (live != NULL && s->shadow != NULL && fice_policy_obs_spec(live) == 8) {
        s->shadow->env.obs_spec = 8;
        s->shadow->env.obs_width = FICE_OBS_V8_SIZE;
    }
    s->roll_self = self;
    s->roll_opp = opp;
    s->belief = belief;
    s->opp_n = 1;
    s->opp_w[0] = 1.0f;
    s->post_w[0] = 1.0f;
    s->lead_w[0] = 1.0f;
    s->lead_post_w[0] = 1.0f;
    s->opp_m[0].roll_opp = opp;
    s->opp_m[0].belief = belief;
    s->opp_m[0].shared = 0;
    if (live == NULL || self == NULL || opp == NULL || belief == NULL) {
        fice_search_free(s);
        return -1;
    }
    s->alive = 1;
    return 0;
}

FSR_API FiceSearch *fice_search_create(const char *weights, const char *chars_dir,
                                       const char *c1, const char *c2, int seat,
                                       int k, int n, int h, int p, int threads,
                                       unsigned int seed) {
    FiceSearch *s;
    FicePolicy *live, *self, *opp, *belief;
    char err[256];
    if (weights == NULL) return NULL;
    s = search_new(chars_dir, c1, c2, seat, k, n, h, p, threads, seed);
    if (s == NULL) return NULL;
    err[0] = '\0';
    live = fice_policy_load(weights, err, (int)sizeof(err));
    self = fice_policy_load(weights, err, (int)sizeof(err));
    opp = fice_policy_load(weights, err, (int)sizeof(err));
    belief = fice_policy_load(weights, err, (int)sizeof(err));
    if (search_adopt(s, live, self, opp, belief) != 0) {
        fprintf(stderr, "%s\n", err);
        return NULL;
    }
    return s;
}

/* Task 12.1. Four row-1 shares of one owner. fice_search_free releases the
 * shares and leaves the owner. threads is 1 for a training env. */
FSR_API FiceSearch *fice_search_create_shared(const FicePolicy *weights, const char *chars_dir,
                                              const char *c1, const char *c2, int seat, int k,
                                              int n, int h, int p, int threads,
                                              unsigned int seed) {
    FiceSearch *s;
    FicePolicy *live, *self, *opp, *belief;
    if (weights == NULL) return NULL;
    s = search_new(chars_dir, c1, c2, seat, k, n, h, p, threads, seed);
    if (s == NULL) return NULL;
    live = fice_policy_batch_share(weights, 1);
    self = fice_policy_batch_share(weights, 1);
    opp = fice_policy_batch_share(weights, 1);
    belief = fice_policy_batch_share(weights, 1);
    if (search_adopt(s, live, self, opp, belief) != 0) {
        fprintf(stderr, "fice_search_create_shared: policy share failed\n");
        return NULL;
    }
    return s;
}

FSR_API int fice_search_set_robust(FiceSearch *s, int on, int budget, float tau) {
    if (s == NULL || s->match_started) return -1;
    if ((on != 0 && on != 1) || (budget != 0 && budget != 1)) return -1;
    s->robust_override = on;
    s->robust_budget = budget;
    s->robust_tau = tau;
    return 0;
}

FSR_API void fice_search_robust_stats(const FiceSearch *s, int *a0, int *action, int *reason,
                                      int *rollouts, int *sound, int *decisions, int *overrides,
                                      int *abstain_gain, int *abstain_incomplete, int *unsound,
                                      int *rollouts_total) {
    if (a0 != NULL) *a0 = s == NULL ? 0 : s->robust_last_a0;
    if (action != NULL) *action = s == NULL ? 0 : s->robust_last_action;
    if (reason != NULL) *reason = s == NULL ? 1 : s->robust_last_reason;
    if (rollouts != NULL) *rollouts = s == NULL ? 0 : s->robust_last_rollouts;
    if (sound != NULL) *sound = s == NULL ? 1 : s->robust_last_sound;
    if (decisions != NULL) *decisions = s == NULL ? 0 : s->robust_decisions;
    if (overrides != NULL) *overrides = s == NULL ? 0 : s->robust_overrides;
    if (abstain_gain != NULL) *abstain_gain = s == NULL ? 0 : s->robust_abstain_gain;
    if (abstain_incomplete != NULL) *abstain_incomplete = s == NULL ? 0 : s->robust_abstain_incomplete;
    if (unsound != NULL) *unsound = s == NULL ? 0 : s->robust_unsound;
    if (rollouts_total != NULL) *rollouts_total = s == NULL ? 0 : s->robust_rollouts_total;
}

FSR_API int fice_search_set_opponent_models(FiceSearch *s, int k, const char *const *weights,
                                            const float *w) {
    SearchOppMember next[FICE_SEARCH_OPP_MAX];
    float nw[FICE_SEARCH_OPP_MAX];
    float sum = 0.0f;
    int i;
    if (s == NULL || weights == NULL || w == NULL || s->match_started || s->live == NULL)
        return -1;
    if (k < 1 || k > FICE_SEARCH_OPP_MAX) return -1;
    for (i = 0; i < k; ++i) {
        if (weights[i] == NULL || !(w[i] > 0.0f)) return -1;
        sum += w[i];
    }
    if (!(sum > 0.0f)) return -1;
    memset(next, 0, sizeof(next));
    for (i = 0; i < k; ++i) {
        nw[i] = w[i] / sum;
        if (strcmp(weights[i], "self") == 0) {
            next[i].roll_opp = fice_policy_batch_share(s->live, 1);
            next[i].belief = fice_policy_batch_share(s->live, 1);
            next[i].shared = 1;
            if (next[i].roll_opp == NULL || next[i].belief == NULL) goto fail;
        } else {
            char err[256];
            next[i].roll_opp = fice_policy_load(weights[i], err, (int)sizeof(err));
            if (next[i].roll_opp == NULL) {
                fprintf(stderr, "fice_search_set_opponent_models: %s\n", err);
                goto fail;
            }
            next[i].belief = fice_policy_load(weights[i], err, (int)sizeof(err));
            if (next[i].belief == NULL) {
                fprintf(stderr, "fice_search_set_opponent_models: %s\n", err);
                goto fail;
            }
            /* Task 16.1b. The saved state is the recurrent bytes plus the probabilities,
             * which are 42 or 46 wide by whether the net has the holds. A member may differ
             * from the live net in that and nothing else, so compare the recurrent layout. */
            if (fice_policy_obs_spec(next[i].roll_opp) != fice_policy_obs_spec(s->live)
                || fice_policy_hidden_size(next[i].roll_opp) != fice_policy_hidden_size(s->live)
                || fice_policy_num_layers(next[i].roll_opp) != fice_policy_num_layers(s->live)) {
                fprintf(stderr,
                        "fice_search_set_opponent_models: layout mismatch: live obs_spec %d/%zu bytes, "
                        "%s obs_spec %d/%zu bytes\n",
                        fice_policy_obs_spec(s->live), fice_policy_state_size(s->live),
                        weights[i], fice_policy_obs_spec(next[i].roll_opp),
                        fice_policy_state_size(next[i].roll_opp));
                goto fail;
            }
        }
    }
    search_workers_release(s);
    search_opp_free(s);
    for (i = 0; i < k; ++i) {
        s->opp_m[i] = next[i];
        s->opp_w[i] = nw[i];
    }
    s->opp_n = k;
    search_post_copy_prior(s);
    s->roll_opp = next[0].roll_opp;
    s->belief = next[0].belief;
    s->opp_model = 1;
    return 0;
fail:
    for (i = 0; i < k; ++i) {
        fice_policy_free(next[i].roll_opp);
        fice_policy_free(next[i].belief);
    }
    return -1;
}

FSR_API int fice_search_set_opponent_model(FiceSearch *s, const char *weights) {
    float one = 1.0f;
    const char *paths[1];
    if (weights == NULL) return -1;
    paths[0] = weights;
    return fice_search_set_opponent_models(s, 1, paths, &one);
}

FSR_API int fice_search_set_opponent_posterior(FiceSearch *s, int mode) {
    if (s == NULL || s->match_started) return -1;
    if (mode < 0 || mode > 2) return -1;
    if (mode > 0 && (s->opp_n < 2 || s->honest_p <= 0)) return -1;
    s->post_mode = mode;
    search_post_copy_prior(s);
    s->post_events = 0;
    s->post_skip = 0;
    return 0;
}

FSR_API int fice_search_get_opponent_posterior(const FiceSearch *s, int *events, int *skips,
                                               float *w, int n) {
    int m, k;
    if (s == NULL) return -1;
    if (events != NULL) *events = s->post_events;
    if (skips != NULL) *skips = s->post_skip;
    k = s->opp_n;
    if (k > n) k = n;
    if (w != NULL) {
        for (m = 0; m < k; ++m) w[m] = s->post_w[m];
        for (; m < n; ++m) w[m] = 0.0f;
    }
    return s->post_mode;
}

FSR_API void fice_search_set_match(FiceSearch *s, int rounds, int round_frames) {
    Env *env;
    if (s == NULL || rounds < 1 || round_frames < 1) return;
    s->rounds = rounds;
    s->round_frames = round_frames;
    if (s->shadow == NULL) return;
    env = &s->shadow->env;
    env->rounds = rounds;
    env->round_frames = round_frames;
    env->game.cfg.rounds = rounds;
    env->game.cfg.round_frames = round_frames;
    if (s->decode != NULL) {
        s->decode->cfg.rounds = rounds;
        s->decode->cfg.round_frames = round_frames;
    }
}

FSR_API int fice_search_observe(FiceSearch *s, const void *wire, int wire_len,
                                int own_key, const void *own_ctrl) {
    Env *env;
    if (s != NULL) s->match_started = 1;
    FiceCtrl ctrl;
    FicePending pending;
    int seat, opp, decision;
    if (s == NULL || wire == NULL || wire_len != fice_wire_size()) return -1;
    env = &s->shadow->env;
    seat = s->seat;
    opp = 1 - seat;
    memset(&ctrl, 0, sizeof(ctrl));
    if (own_ctrl != NULL) memcpy(&ctrl, own_ctrl, sizeof(ctrl));
    /* own_key is the previous emission, which is what this observation
     * is conditioned on. The first call of a round has none (ctrl.valid
     * is false): pushing that 0 leaves a phantom key in front of the
     * history and keeps the real previous key out of this call. The env
     * pushes a key when it emits, and the next call reads that history. */
    if (ctrl.valid)
        search_push_key(s, own_key & 0xFF);
    search_pending(s, &pending);
    if (fice_obs_from_wire_pending(wire, wire_len, seat, &ctrl, &pending,
                                   s->super_cost[seat], s->shadow->obs[seat]) != 0)
        return -1;
    if (fice_obs_from_wire_pending(wire, wire_len, opp, NULL, NULL,
                                   s->super_cost[opp], s->shadow->obs[opp]) != 0)
        return -1;
    if (fice_mask_macros_from_wire_cost(wire, wire_len, seat, s->super_cost[seat],
                                       fice_policy_hold_actions(s->live), env->masks[seat]) != 0)
        return -1;
    if (fice_mask_macros_from_wire_cost(wire, wire_len, opp, s->super_cost[opp],
                                       fice_policy_hold_actions(s->live), env->masks[opp]) != 0)
        return -1;
    env->latched_action[seat] = ctrl.action;
    env->ctrl_emitted[seat] = ctrl.valid ? true : false;
    env->ctrl_key[seat] = (FiceKey)(own_key & 0xFF);
    env->ctrl_phase[seat] = ctrl.phase;
    if (ctrl.phase >= 0 && ctrl.phase < 3)
        env->latched_keys[seat][ctrl.phase] = (FiceKey)(own_key & 0xFF);
    /* Same window as fice_step. Stopping at FICE_INPUT_LIMIT kept the
     * opening keys forever, so catch-up after frame 30 replayed the
     * wrong command history. own_key on the first call is 0, which is
     * frame 0's applied key; later calls are the key applied on this frame. */
    if (env->game.n_hist == FICE_INPUT_LIMIT) {
        memmove(&env->game.hist[0], &env->game.hist[1],
                (size_t)(FICE_INPUT_LIMIT - 1) * sizeof(env->game.hist[0]));
    } else {
        env->game.n_hist++;
    }
    env->game.hist[env->game.n_hist - 1][seat] = (FiceKey)(own_key & 0xFF);
    env->game.hist[env->game.n_hist - 1][1 - seat] = 0;
    fice_env_ring_from_hist(env);
    /* Task 16.1c. A v7 live net reads the hold block: the lever list from the keys the agent applied
     * (the shadow's own ring, which has just taken this call's key, like the env's at the same
     * frame), the macro history from `pending`. The opponent row has no history. */
    if (fice_policy_obs_spec(s->live) == 7) {
        if (fice_obs_fill_v7_wire(wire, wire_len, seat, env->own_ring[seat], env->own_ring_n[seat],
                                  &pending, s->shadow->obs[seat]) != 0)
            return -1;
        if (fice_obs_fill_v7_wire(wire, wire_len, opp, NULL, 0, NULL, s->shadow->obs[opp]) != 0)
            return -1;
    }
    /* Task 16.10a. v8: the same tracker the env runs, fed this delayed frame (both seats), then the block. */
    if (fice_policy_obs_spec(s->live) == 8) {
        int who;
        if (fice_read_update_wire(&env->read[seat], wire, wire_len, seat) != 0
            || fice_read_update_wire(&env->read[opp], wire, wire_len, opp) != 0)
            return -1;
        for (who = 0; who < 2; ++who) fice_read_fill(&env->read[who], s->shadow->obs[who] + FICE_OBS_V8_BLOCK);
    }
    search_plant(s, wire, wire_len);
    honest_note_frame(s, env, seat);
    decision = s->tick % s->action_repeat == 0;
    if (!decision) {
        fice_policy_observe(s->live, env->agents[seat].observations, env->masks[seat], NULL);
        if (s->opp_n > 1) {
            int m;
            for (m = 0; m < s->opp_n; ++m)
                fice_policy_observe(s->opp_m[m].belief, env->agents[opp].observations,
                                    env->masks[opp], NULL);
        } else {
            fice_policy_observe(s->belief, env->agents[opp].observations, env->masks[opp], NULL);
        }
    }
    s->tick++;
    return 0;
}

FSR_API int fice_search_decide(FiceSearch *s, const unsigned char *mask, int *out_action) {
    Env *env;
    double ms = 0.0;
    int action, seat;
    if (s == NULL || mask == NULL) return -1;
    env = &s->shadow->env;
    seat = s->seat;
    memcpy(env->masks[seat], mask, FICE_NUM_MACROS);
    {
        int use_diag = s->diag_on && search_diag_capacity_ok(s);
        if (s->lead > 0) {
            int waited = 0;
            double wait_ms = 0.0;
            if (search_lead_collect(s, &action, &wait_ms, &waited) != 0) {
                action = search_choose_diag(s, s->rollout, s->live, s->roll_self, s->roll_opp,
                                            s->belief, env, seat, 1 - seat, &s->policy_rng,
                                            s->seed, s->episode, s->decision, &ms,
                                            use_diag ? &s->diag_last : NULL);
                s->diag_valid = use_diag;
            } else {
                /* The played action is the one started at t-L. The live act
                 * and its RNG draw still happen on this frame. */
                search_live_bookkeeping(s, s->live, s->belief, env, seat, &s->policy_rng);
                if (use_diag) {
                    s->diag_last = s->diag_lead;
                    s->diag_valid = 1;
                }
                if (s->factor_on && s->factor_lead_ready) {
                    s->factor_last = s->factor_lead;
                    s->factor_valid = 1;
                }
            }
        } else {
            action = search_choose_diag(s, s->rollout, s->live, s->roll_self, s->roll_opp,
                                        s->belief, env, seat, 1 - seat, &s->policy_rng,
                                        s->seed, s->episode, s->decision, &ms,
                                        use_diag ? &s->diag_last : NULL);
            s->diag_valid = use_diag;
        }
    }
    /* The env latches the whole macro when the action is chosen. Writing
     * one phase at a time left the not-yet-emitted phases at 0, so a
     * catch-up that started mid-macro replayed the wrong keys. */
    {
        const FiceFrame *view = fice_env_view(env);
        bool front = view->empty ? fice_empty_front(seat) : view->f[seat].front;
        (void)front;
        env->latched_action[seat] = action;
        fice_env_expand(env, seat, view);
    }
    honest_note_actions(s, env->decision_tick, action, 0);
    search_push_macro(s, action);
    s->decision++;
    if (out_action != NULL) *out_action = action;
    return action;
}

/* 16.0b. The bridge calls this after fice_search_decide when it replaced the
 * search's choice with a held key. on = 0 clears. The shadow env and the
 * honest record then carry the key of record. */
FSR_API int fice_search_note_hold(FiceSearch *s, int on, int key) {
    Env *env;
    if (s == NULL) return -1;
    env = &s->shadow->env;
    env->hold_on[s->seat] = on ? true : false;
    env->hold_key[s->seat] = (FiceKey)(key & 0xFF);
    if (on) {
        env->latched_keys[s->seat][0] = env->latched_keys[s->seat][1] =
            env->latched_keys[s->seat][2] = (FiceKey)(key & 0xFF);
    }
    honest_note_hold(s, env->decision_tick, on, key);
    return 0;
}

FSR_API void fice_search_set_lead(FiceSearch *s, int lead) {
    if (s == NULL) return;
    if (lead < 0 || lead >= s->action_repeat) return;
    s->lead = lead;
}

/* 16.5. guard 0 or 1, crn 0 or 1. Both default 0 (the ship's search, bit for bit). */
FSR_API int fice_search_set_guard(FiceSearch *s, int guard, int crn) {
    if (s == NULL || (guard != 0 && guard != 1) || (crn != 0 && crn != 1)) return -1;
    if (guard && s->k + 1 > FICE_SEARCH_DIAG_MAX_K) return -1;
    s->guard = guard;
    s->crn = crn;
    /* The searching seat's holds must be legal in the shadow env the bridge's search decides on. */
    if (guard && s->shadow != NULL && (s->seat == 0 || s->seat == 1)) s->shadow->env.hold_enabled[s->seat] = 1;
    return 0;
}

/* decisions searched, decisions with a guard candidate, decisions the guard won, the summed gap
 * (guard's rollout sum minus the best other candidate's, over decisions with a candidate) and its count. */
FSR_API int fice_search_guard_stats(FiceSearch *s, long *out5) {
    if (s == NULL || out5 == NULL) return -1;
    out5[0] = s->guard_decisions;
    out5[1] = s->guard_cands;
    out5[2] = s->guard_chosen;
    out5[3] = s->guard_gap_sum;
    out5[4] = s->guard_gap_n;
    /* A take: the counters restart, so a search kept across games is not counted twice. */
    s->guard_decisions = s->guard_cands = s->guard_chosen = s->guard_gap_sum = s->guard_gap_n = 0;
    return 0;
}

/* 16.8. ms = 0 is off. The deadline needs the batched scorer and has no meaning for the extension or the
 * robust override, so those refuse it. */
FSR_API int fice_search_set_deadline(FiceSearch *s, double ms) {
    if (s == NULL || !(ms >= 0.0) || ms > 1000.0) return -1;
    if (ms > 0.0 && (!s->batched || s->extend_step > 0 || s->robust_override)) return -1;
    s->dl_ms = ms;
    return 0;
}

/* The monotonic-clock ns of the frame whose arrival starts the next search (0: the search's own start). */
FSR_API void fice_search_set_frame_start(FiceSearch *s, long long ns) {
    if (s != NULL) s->dl_frame_ns = ns;
}

FSR_API void fice_search_set_timing(FiceSearch *s, int on) {
    if (s != NULL) s->timing = on ? 1 : 0;
}

/* The last finished search's buckets (ms): total, live, belief, rebuild, rollout wall, forward, self, opp,
 * step, bind, then rounds, candidates, cut, fallback. Zeros until a search ran with timing on. */
FSR_API int fice_search_timing(const FiceSearch *s, double *out14) {
    if (s == NULL || out14 == NULL) return -1;
    out14[0] = s->tm_last.total;
    out14[1] = s->tm_last.live;
    out14[2] = s->tm_last.belief;
    out14[3] = s->tm_last.rebuild;
    out14[4] = s->tm_last.rollout_wall;
    out14[5] = s->tm_last.fwd;
    out14[6] = s->tm_last.self;
    out14[7] = s->tm_last.opp;
    out14[8] = s->tm_last.step;
    out14[9] = s->tm_last.bind;
    out14[10] = s->tm_last.rounds;
    out14[11] = s->tm_last.nk;
    out14[12] = s->tm_last.cut;
    out14[13] = s->tm_last.fallback;
    return 0;
}

/* decisions, decisions cut short, decisions with no round finished, rounds completed. Take and reset. */
FSR_API int fice_search_deadline_stats(FiceSearch *s, long *out4) {
    if (s == NULL || out4 == NULL) return -1;
    out4[0] = s->dl_decisions;
    out4[1] = s->dl_cut;
    out4[2] = s->dl_fallbacks;
    out4[3] = s->dl_rounds_sum;
    s->dl_decisions = s->dl_cut = s->dl_fallbacks = s->dl_rounds_sum = 0;
    return 0;
}

/* Rollouts finished per candidate in the last decision (the test reads that they are all equal). */
FSR_API int fice_search_deadline_counts(const FiceSearch *s, int *out, int cap) {
    int k, n;
    if (s == NULL || out == NULL) return -1;
    n = s->dl_last_nk > 0 ? s->dl_last_nk : 0;
    if (n > cap) n = cap;
    for (k = 0; k < n; ++k) out[k] = s->dl_last_counts[k];
    return n;
}

/* 16.9. p96[bin] is the probability of the opponent's DFB in that context of the searching seat. on = 0
 * clears. Needs the batched scorer. */
FSR_API int fice_search_set_dfb(FiceSearch *s, int on, const float *p96) {
    int i;
    if (s == NULL || (on != 0 && on != 1)) return -1;
    if (!on) {
        s->dfb = 0;
        return 0;
    }
    if (p96 == NULL || !s->batched || s->robust_override) return -1;
    for (i = 0; i < 96; ++i)
        if (!(p96[i] >= 0.0f && p96[i] <= 1.0f)) return -1;
    memcpy(s->dfb_p, p96, sizeof(s->dfb_p));
    s->dfb_macro = fice_action_index(FICE_A_STAND_F_D_DFB);
    s->dfb = 1;
    return 0;
}

/* Opponent decisions where the move was legal in a bin with p > 0, and where it was forced. Take and reset. */
FSR_API int fice_search_dfb_stats(FiceSearch *s, long *out2) {
    if (s == NULL || out2 == NULL) return -1;
    out2[0] = s->dfb_checked;
    out2[1] = s->dfb_fired;
    s->dfb_checked = s->dfb_fired = 0;
    return 0;
}

FSR_API int fice_search_set_extend(FiceSearch *s, int step, int cap) {
    if (s == NULL) return -1;
    if (s->dl_ms > 0.0 && step > 0) return -1;
    if (step == 0) {
        s->extend_step = 0;
        s->extend_cap = 0;
        return 0;
    }
    if (step < 1 || cap <= s->h || (cap - s->h) % step != 0 || cap > 256) return -1;
    s->extend_step = step;
    s->extend_cap = cap;
    return 0;
}

FSR_API int fice_extend_common(const int *resolved, const int *blocked, int n, int base) {
    int i, mx = base, any = 0;
    if (n < 1) return base;
    for (i = 0; i < n; ++i) {
        if (resolved[i] > mx) mx = resolved[i];
        if (blocked[i]) any = 1;
    }
    if (!any) return mx;
    for (i = 0; i < n; ++i)
        if (resolved[i] != mx) return -1;
    return mx;
}

FSR_API void fice_search_work(const FiceSearch *s, long *frames, long *forwards, long *extended,
                              long *decisions, long *endpoint_sum, long *fallbacks, double *wall_ms) {
    if (frames) *frames = s == NULL ? 0 : s->work_frames;
    if (forwards) *forwards = s == NULL ? 0 : s->work_forwards;
    if (extended) *extended = s == NULL ? 0 : s->work_extended;
    if (decisions) *decisions = s == NULL ? 0 : s->work_decisions;
    if (endpoint_sum) *endpoint_sum = s == NULL ? 0 : s->work_endpoint_sum;
    if (fallbacks) *fallbacks = s == NULL ? 0 : s->work_fallbacks;
    if (wall_ms) *wall_ms = s == NULL ? 0.0 : s->work_ms;
}

/* Task 12.1. The trainer sets this before prepare. The lead snapshot then
 * runs on the calling thread, which is that env's OpenMP worker. The
 * bridge leaves it off and keeps the lead pthread. */
FSR_API void fice_search_set_lead_inline(FiceSearch *s, int on) {
    if (s == NULL) return;
    s->lead_inline = on ? 1 : 0;
}

FSR_API int fice_search_begin(FiceSearch *s) {
    if (s == NULL || s->shadow == NULL) return -1;
    s->match_started = 1;
    return search_lead_begin(s, &s->shadow->env, s->live, s->belief, s->seat,
                             s->episode, s->decision, s->policy_rng);
}

#ifdef FICE_SEARCH_STANDALONE
FSR_API int fice_search_collect(FiceSearch *s, int *out_action) {
    int waited = 0;
    double wait_ms = 0.0;
    int action = 0;
    if (s == NULL || out_action == NULL) return -1;
    if (search_lead_collect(s, &action, &wait_ms, &waited) != 0) return -1;
    *out_action = action;
    return action;
}

FSR_API void fice_search_lead_stats(const FiceSearch *s, int *collects, int *waits,
                                    int *fallbacks, double *wait_ms_sum, double *wait_ms_max) {
    if (collects != NULL) *collects = s == NULL ? 0 : s->lead_collects;
    if (waits != NULL) *waits = s == NULL ? 0 : s->lead_waits;
    if (fallbacks != NULL) *fallbacks = s == NULL ? 0 : s->lead_fallbacks;
    if (wait_ms_sum != NULL) *wait_ms_sum = s == NULL ? 0.0 : s->lead_wait_ms_sum;
    if (wait_ms_max != NULL) *wait_ms_max = s == NULL ? 0.0 : s->lead_wait_ms_max;
}
#endif

/* Task 10.2b. Enable once, before play, on a search whose K/N fit the
 * record. get returns 1 when no decision has been committed since the
 * last enable/reset, and -1 for a bad call or an undersized buffer. */
FSR_API int fice_search_diag_enable(FiceSearch *s, int on) {
    if (s == NULL) return -1;
    if (on && !search_diag_capacity_ok(s)) return -1;
    s->diag_on = on ? 1 : 0;
    s->diag_valid = 0;
    return 0;
}

FSR_API int fice_search_factor_diag_enable(FiceSearch *s, int on) {
    if (s == NULL) return -1;
    if (on && !search_factor_capacity_ok(s)) return -1;
    s->factor_on = on ? 1 : 0;
    s->factor_valid = 0;
    s->factor_lead_ready = 0;
    return 0;
}

FSR_API int fice_search_factor_diag_get(const FiceSearch *s, FiceSearchFactorDiag *out,
                                        size_t capacity) {
    if (s == NULL || out == NULL) return -1;
    if (capacity < sizeof(FiceSearchFactorDiag)) return -1;
    if (!s->factor_on || !s->factor_valid) return 1;
    *out = s->factor_last;
    return 0;
}

FSR_API int fice_search_diag_get(const FiceSearch *s, FiceSearchDiag *out, size_t capacity) {
    if (s == NULL || out == NULL) return -1;
    if (capacity < sizeof(FiceSearchDiag)) return -1;
    if (!s->diag_on || !s->diag_valid) return 1;
    *out = s->diag_last;
    return 0;
}

FSR_API void fice_search_round_reset(FiceSearch *s) {
    Env *env;
    if (s == NULL) return;
    s->diag_valid = 0;
    s->factor_valid = 0;
    s->factor_lead_ready = 0;
    search_lead_cancel(s);
    honest_clear(s);
    fice_policy_reset(s->live);
    fice_policy_reset(s->roll_self);
    if (s->opp_n > 1) {
        int m;
        for (m = 0; m < s->opp_n; ++m) {
            fice_policy_reset(s->opp_m[m].roll_opp);
            fice_policy_reset(s->opp_m[m].belief);
        }
    } else {
        fice_policy_reset(s->roll_opp);
        fice_policy_reset(s->belief);
    }
    s->tick = 0;
    s->post_events = 0;
    s->post_skip = 0;
    /* decision seeds the rollouts. The bridge calls this at every round
     * end and has always kept the index, so rounds 2 and 3 draw the same
     * rollouts the shipped search measured. A new episode zeros it in
     * fice_search_set_episode. L_m is match-long and is not cleared here. */
    s->n_keys_kept = 0;
    s->n_macros_kept = 0;
    memset(s->keys_kept, 0, sizeof(s->keys_kept));
    env = &s->shadow->env;
    /* 17.4b1. With read scope round the shadow's opponent-reading trackers start again with the round, as the env's
     * do. */
    if (env->read_scope_round) {
        fice_read_reset(&env->read[0]);
        fice_read_reset(&env->read[1]);
    }
    memset(env->latched_action, 0, sizeof(env->latched_action));
    memset(env->latched_keys, 0, sizeof(env->latched_keys));
    memset(env->ctrl_emitted, 0, sizeof(env->ctrl_emitted));
    memset(env->ctrl_key, 0, sizeof(env->ctrl_key));
    memset(env->ctrl_phase, 0, sizeof(env->ctrl_phase));
    env->game.n_hist = 0;
    memset(env->game.hist, 0, sizeof(env->game.hist));
    fice_env_ring_from_hist(env);
}

/* 17.4b1. 1: the shadow's v8 block is reset by fice_search_round_reset (read scope round). 0, the default, is the
 * game scope. */
FSR_API int fice_search_set_read_scope(FiceSearch *s, int round_scope) {
    if (s == NULL || s->shadow == NULL || (round_scope != 0 && round_scope != 1)) return -1;
    s->shadow->env.read_scope_round = round_scope;
    return 0;
}

/* Task 12.1. Delay and action_repeat are the training env's, not the
 * hardcoded FICE_DELAY / 4 that create stores. Refused after the first
 * observe, which sets match_started. */
FSR_API int fice_search_set_clock(FiceSearch *s, int delay, int action_repeat) {
    Env *env;
    if (s == NULL || s->shadow == NULL) return -1;
    if (delay < 0 || delay > FICE_DELAY_MAX || action_repeat < 1) return -1;
    if (s->match_started) return -1;
    s->delay = delay;
    s->action_repeat = action_repeat;
    env = &s->shadow->env;
    env->delay = delay;
    env->action_repeat = action_repeat;
    return 0;
}

/* The rollout seed stays s->seed. Repeat draws use this stream, not the live game. */
FSR_API void fice_search_set_policy_rng(FiceSearch *s, unsigned int rng) {
    if (s != NULL) s->policy_rng = rng;
}

/* Task 12.1. A new episode. round_reset clears the recurrent state and
 * the tick and leaves the decision index, which is what a round end does.
 * This then zeros that index so the next episode does not continue the
 * previous one's rollout seeds. seed 0 becomes 1. policy_rng stays the
 * search's own stream. */
FSR_API int fice_search_set_episode(FiceSearch *s, int episode, unsigned int seed) {
    if (s == NULL) return -1;
    fice_search_round_reset(s);
    search_post_copy_prior(s);
    s->decision = 0;
    s->episode = episode;
    if (seed == 0) seed = 1u;
    s->seed = seed;
    s->policy_rng = seed ^ 0x9E3779B9u;
    /* Task 16.10a. The opponent-reading block is game-scoped: a new episode clears it. */
    fice_read_reset(&s->shadow->env.read[0]);
    fice_read_reset(&s->shadow->env.read[1]);
    return 0;
}

/* Task 12.1. Workers, honest particles, and the lead shares, on the
 * calling thread. The first decide must not be the first batch_share. */
FSR_API int fice_search_prepare(FiceSearch *s) {
    if (s == NULL || s->roll_self == NULL) return -1;
    if (search_workers_ensure(s, s->roll_self, (s->k + s->guard) * s->n) != 0) return -1;
    if (s->honest_p > 0 && honest_particles_ensure(s, s->honest_p) != 0) return -1;
    if (s->lead > 0 && search_lead_ensure(s, s->live, s->belief) != 0) return -1;
    return 0;
}

FSR_API int fice_search_last_kind(const FiceSearch *s) {
    return s == NULL ? FICE_SEARCH_KIND_FAIL : s->last_kind;
}

FSR_API double fice_search_last_ms(const FiceSearch *s) {
    return s == NULL ? 0.0 : s->last_ms;
}

static size_t search_worker_private(const SearchWorker *w) {
    size_t n = 0;
    if (w->scratch != NULL) n += (size_t)w->cap * sizeof(RolloutScratch);
    if (w->obs != NULL) n += (size_t)w->cap * 2u * sizeof(*w->obs);
    if (w->running != NULL) n += (size_t)w->cap * sizeof(*w->running);
    if (w->rngs != NULL) n += (size_t)w->cap * sizeof(*w->rngs);
    if (w->d_own != NULL) n += (size_t)w->cap * sizeof(*w->d_own);
    if (w->d_opp != NULL) n += (size_t)w->cap * sizeof(*w->d_opp);
    if (w->candidate != NULL) n += (size_t)w->cap * sizeof(*w->candidate);
    n += fice_policy_private_bytes(w->policy);
    n += fice_policy_private_bytes(w->opp_policy);
    {
        int m;
        for (m = 0; m < FICE_SEARCH_OPP_MAX; ++m)
            n += fice_policy_private_bytes(w->opp_policies[m]);
        if (w->row_member != NULL) n += (size_t)w->cap * sizeof(*w->row_member);
    }
    return n;
}

/* Task 12.1. One env's search heap after prepare. Shared weight buffers
 * are not included. Histories sit inside the shadow and the particles. */
FSR_API size_t fice_search_private_bytes(const FiceSearch *s) {
    size_t n;
    int t;
    if (s == NULL) return 0;
    n = sizeof(*s);
    if (s->shadow != NULL) n += sizeof(*s->shadow);
    if (s->rollout != NULL) n += sizeof(*s->rollout);
    if (s->decode != NULL) n += sizeof(*s->decode);
    if (s->particles != NULL) n += (size_t)s->particle_cap * sizeof(*s->particles);
    if (s->workers != NULL) {
        n += (size_t)s->worker_n * sizeof(*s->workers);
        for (t = 0; t < s->worker_n; ++t)
            n += search_worker_private(&s->workers[t]);
    }
    if (s->pool_args != NULL && s->pool_n > 0)
        n += (size_t)s->pool_n * sizeof(*s->pool_args);
    if (s->pool_threads != NULL && s->pool_n > 0)
        n += (size_t)s->pool_n * sizeof(*s->pool_threads);
    if (s->lead_src != NULL) n += sizeof(*s->lead_src);
    if (s->lead_view != NULL) n += sizeof(*s->lead_view);
    if (s->lead_live_state != NULL) n += fice_policy_state_size(s->live);
    if (s->lead_belief_state != NULL) n += fice_policy_state_size(s->belief);
    {
        int m;
        int nbel = s->opp_n > 1 ? s->opp_n : 1;
        for (m = 1; m < nbel; ++m) {
            if (s->lead_belief_state_m[m] != NULL)
                n += fice_policy_state_size(s->live);
            n += fice_policy_private_bytes(s->opp_m[m].roll_opp);
            n += fice_policy_private_bytes(s->opp_m[m].belief);
            n += fice_policy_private_bytes(s->lead_belief_m[m]);
        }
        if (s->particle_member != NULL)
            n += (size_t)s->particle_cap * sizeof(*s->particle_member);
    }
    n += fice_policy_private_bytes(s->live);
    n += fice_policy_private_bytes(s->roll_self);
    n += fice_policy_private_bytes(s->roll_opp);
    n += fice_policy_private_bytes(s->belief);
    n += fice_policy_private_bytes(s->lead_live);
    n += fice_policy_private_bytes(s->lead_belief);
    return n;
}

#endif /* FICE_SEARCH_DECL_ONLY */
#endif
