#ifndef FICE_DISTIL_IMPL_H
#define FICE_DISTIL_IMPL_H
/* Task 9.3 / 9.3h. Oracle search improvement for one decision row.
 * Included by the trainer after the env header, and by the C self-test.
 * The env writes only the improvement b over issuable actions; the loss
 * composes the target from the learner's own log-probabilities
 * (fice_distil_norm), because the CPU teacher does not hold the GPU
 * rollout's recurrent state: each search resets it. The fresh-state net
 * still picks the K candidates and plays the rollouts, a known
 * approximation. The observation already carries the spec-3 history.
 * K*N rollouts inside one search are sequential. OpenMP across envs is
 * the parallelism. */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif
#include "fice_policy.h"
#ifdef __cplusplus
}
#endif
#include "fice_teacher_diag.h"

/* Task 9.3h. The shipped search's K 3, N 4, H 16 (8.10e). H is frames;
 * at training delay 8 a 2-frame rollout cannot see its own key land. */
enum {
    FICE_DISTIL_H = 16,
    FICE_DISTIL_K = 3,
    FICE_DISTIL_N = 4,
    FICE_DISTIL_C_VISIT = 50,
    /* One search's rollouts. Each seat has its own policy of this many rows. */
    FICE_DISTIL_ROWS = FICE_DISTIL_K * FICE_DISTIL_N
};

/* Task 10.2a. Caller-owned diagnostic. Arrays are fixed at the K and N the
 * training teacher actually uses, so a caller cannot read beyond them. */
typedef struct {
    FiceTeacherDiagCore core;
    int candidate[FICE_DISTIL_K];
    float prior[FICE_DISTIL_K];
    float q[FICE_DISTIL_K];
    float returns[FICE_DISTIL_K][FICE_DISTIL_N];
    float bonus[FICE_NUM_MACROS];
} FiceDistilDiag;

/* A masked action's b. Anything below FICE_DISTIL_MASKED / 2 is masked. */
#define FICE_DISTIL_MASKED (-1.0e30f)

#ifdef __CUDACC__
#define FICE_DISTIL_HD __host__ __device__
#else
#define FICE_DISTIL_HD
#endif

/* Task 9.3h. t_j = exp(logp_j + b_j - m) * inv_sum on legal j, 0 on masked.
 * Shared by the loss kernel and the C self-test. With b = 0 on every legal
 * action and no masked one, t = pi. */
static FICE_DISTIL_HD inline void fice_distil_norm(const float *logp, const float *b, int n,
                                                   float *m_out, float *inv_sum_out) {
    float m = -3.0e38f, sum = 0.0f;
    int j;
    for (j = 0; j < n; ++j) {
        if (b[j] < 0.5f * FICE_DISTIL_MASKED) continue;
        if (logp[j] + b[j] > m) m = logp[j] + b[j];
    }
    for (j = 0; j < n; ++j) {
        if (b[j] < 0.5f * FICE_DISTIL_MASKED) continue;
        sum += expf(logp[j] + b[j] - m);
    }
    *m_out = m;
    *inv_sum_out = sum > 0.0f ? 1.0f / sum : 0.0f;
}

static FICE_DISTIL_HD inline float fice_distil_t(float logp, float b, float m, float inv_sum) {
    if (b < 0.5f * FICE_DISTIL_MASKED) return 0.0f;
    return expf(logp + b - m) * inv_sum;
}

/* One frame of env, not H copies. The horizon is only the rollout loop bound. */
typedef struct {
    Env env;
    float obs[2][FICE_OBS_SIZE];
    float action[2];
    float reward[2];
    float terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS];
} FiceDistilScratch;

#if defined(__cplusplus)
static thread_local FiceDistilScratch *fice_distil_scratch = NULL;
static thread_local void *fice_distil_saved = NULL;
static thread_local void *fice_distil_fresh = NULL;
static thread_local void *fice_distil_self_state = NULL;
static thread_local void *fice_distil_opp_state = NULL;
static thread_local size_t fice_distil_state_cap = 0;
#else
static _Thread_local FiceDistilScratch *fice_distil_scratch = NULL;
static _Thread_local void *fice_distil_saved = NULL;
static _Thread_local void *fice_distil_fresh = NULL;
static _Thread_local void *fice_distil_self_state = NULL;
static _Thread_local void *fice_distil_opp_state = NULL;
static _Thread_local size_t fice_distil_state_cap = 0;
#endif

/* Task 10.2a. NULL is the default and means off. The sink is thread-local
 * because OpenMP workers call the teacher concurrently; a caller binds its
 * own record before the call. */
#if defined(__cplusplus)
static thread_local FiceDistilDiag *fice_distil_diag_out = NULL;
static thread_local size_t fice_distil_diag_cap = 0;
#else
static _Thread_local FiceDistilDiag *fice_distil_diag_out = NULL;
static _Thread_local size_t fice_distil_diag_cap = 0;
#endif

/* 0 binds a record of at least sizeof(FiceDistilDiag) bytes; a smaller
 * buffer is refused and leaves diagnostics off. NULL disables the sink. */
static int fice_distil_diag_bind(FiceDistilDiag *out, size_t capacity) {
    if (out == NULL) {
        fice_distil_diag_out = NULL;
        fice_distil_diag_cap = 0;
        return 0;
    }
    if (capacity < sizeof(FiceDistilDiag)) {
        fice_distil_diag_out = NULL;
        fice_distil_diag_cap = 0;
        return -1;
    }
    fice_distil_diag_out = out;
    fice_distil_diag_cap = capacity;
    return 0;
}

static FiceDistilDiag *fice_distil_diag_get(void) {
    return fice_distil_diag_cap >= sizeof(FiceDistilDiag) ? fice_distil_diag_out : NULL;
}

static unsigned int fice_distil_mix(unsigned int seed, int k, int n) {
    unsigned int x = seed * 1664525u + (unsigned int)k + 1u;
    x = x * 1664525u + (unsigned int)n + 1u;
    x ^= x >> 16;
    return x ? x : 1u;
}

static int fice_distil_top_k(const float *probs, const unsigned char *mask, int k,
                             int *actions) {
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
    for (i = 0; i < take; ++i) actions[i] = order[i];
    return take;
}

/* The copy must not see the teacher. puf_step on it would otherwise
 * search again and write the live target. */
static void fice_distil_bind(FiceDistilScratch *scratch, const Env *src) {
    Env *dst = &scratch->env;
    int i;
    int width = src->obs_width > 0 ? src->obs_width : FICE_OBS_SIZE;
    if (width > FICE_OBS_SIZE) width = FICE_OBS_SIZE;
    memcpy(dst, src, sizeof(*dst));
    dst->distil_policy = NULL;
    dst->distil_target[0] = NULL;
    dst->distil_target[1] = NULL;
    dst->distil_flag[0] = NULL;
    dst->distil_flag[1] = NULL;
    dst->distil_every = 0;
    dst->trace = NULL;
    /* Task 9.3o. The live env keeps boundary_reached after its first
     * episode. On the copy the flag means this rollout crossed one.
     * A copied 1 ends every rollout on its first frame. */
    dst->boundary_reached = 0;
    dst->round_boundary_reached = 0;
    for (i = 0; i < 2; ++i) {
        memset(scratch->obs[i], 0, sizeof(scratch->obs[i]));
        if (src->agents[i].observations != NULL)
            memcpy(scratch->obs[i], src->agents[i].observations, (size_t)width * sizeof(float));
        scratch->action[i] = src->agents[i].actions ? src->agents[i].actions[0] : 0.0f;
        scratch->reward[i] = 0.0f;
        scratch->terminal[i] = 0.0f;
        if (src->agents[i].action_mask != NULL)
            memcpy(scratch->mask[i], src->agents[i].action_mask, FICE_NUM_MACROS);
        else
            memcpy(scratch->mask[i], src->masks[i], FICE_NUM_MACROS);
        dst->agents[i].observations = scratch->obs[i];
        dst->agents[i].actions = &scratch->action[i];
        dst->agents[i].rewards = &scratch->reward[i];
        dst->agents[i].terminals = &scratch->terminal[i];
        dst->agents[i].action_mask = scratch->mask[i];
    }
}

static void fice_distil_use(FicePolicy *pol, const float *obs, const unsigned char *mask,
                            unsigned int *rng, void *state, int sample, int fixed, int *out_action) {
    fice_policy_state_load(pol, state);
    if (sample) {
        *out_action = fice_policy_act(pol, obs, mask, rng);
    } else {
        fice_policy_observe(pol, obs, mask, NULL);
        *out_action = fixed;
    }
    fice_policy_state_save(pol, state);
}

/* Task 9.3n. This log interval, reset when the trainer reads them.
 * distil_informative stays the cumulative mean and is not reset here.
 * hp_moved counts a rollout where either fighter's HP changed, including
 * a trade whose score is 0. nk_short is a search with fewer than K candidates. */
static long fice_distil_iv_searches = 0;
static long fice_distil_iv_nk_short = 0;
static long fice_distil_iv_hp_moved = 0;
static long fice_distil_iv_rollouts = 0;

static void fice_distil_search_note(int nk) {
    __atomic_fetch_add(&fice_distil_iv_searches, 1L, __ATOMIC_RELAXED);
    if (nk < FICE_DISTIL_K)
        __atomic_fetch_add(&fice_distil_iv_nk_short, 1L, __ATOMIC_RELAXED);
}

static void fice_distil_hp_note(int moved) {
    __atomic_fetch_add(&fice_distil_iv_rollouts, 1L, __ATOMIC_RELAXED);
    if (moved)
        __atomic_fetch_add(&fice_distil_iv_hp_moved, 1L, __ATOMIC_RELAXED);
}

static void fice_distil_interval_take(long *searches, long *nk_short,
                                      long *hp_moved, long *rollouts) {
    *searches = __atomic_exchange_n(&fice_distil_iv_searches, 0L, __ATOMIC_RELAXED);
    *nk_short = __atomic_exchange_n(&fice_distil_iv_nk_short, 0L, __ATOMIC_RELAXED);
    *hp_moved = __atomic_exchange_n(&fice_distil_iv_hp_moved, 0L, __ATOMIC_RELAXED);
    *rollouts = __atomic_exchange_n(&fice_distil_iv_rollouts, 0L, __ATOMIC_RELAXED);
}

/* Own HP change minus opponent HP change, the 8.1 rollout score.
 * A round that ends mid-rollout is scored from round_end_hp. */
static float fice_distil_rollout(FiceDistilScratch *scratch, const Env *live, FicePolicy *pol,
                                 const void *fresh, void *self_state, void *opp_state,
                                 size_t nstate, int seat, int candidate, unsigned int rng_seed,
                                 int horizon) {
    Env *env;
    unsigned int rng = rng_seed;
    int frame;
    int opp = 1 - seat;
    int d_own = 0, d_opp = 0;
    int moved = 0;
    fice_distil_bind(scratch, live);
    env = &scratch->env;
    env->rng = rng_seed;
    memcpy(self_state, fresh, nstate);
    memcpy(opp_state, fresh, nstate);
    for (frame = 0; frame < horizon; ++frame) {
        int own_before, opp_before, own_after, opp_after;
        if (env->action_repeat > 0 && env->decision_tick % env->action_repeat == 0) {
            int own_action = 0, opp_action = 0;
            fice_distil_use(pol, env->agents[seat].observations, env->masks[seat],
                            &rng, self_state, frame != 0, candidate, &own_action);
            fice_distil_use(pol, env->agents[opp].observations, env->masks[opp],
                            &rng, opp_state, 1, 0, &opp_action);
            if (seat == 0) {
                scratch->action[0] = (float)own_action;
                scratch->action[1] = (float)opp_action;
            } else {
                scratch->action[1] = (float)own_action;
                scratch->action[0] = (float)opp_action;
            }
        } else {
            int ignored = 0;
            fice_distil_use(pol, env->agents[seat].observations, env->masks[seat],
                            &rng, self_state, 0, 0, &ignored);
            fice_distil_use(pol, env->agents[opp].observations, env->masks[opp],
                            &rng, opp_state, 0, 0, &ignored);
        }
        own_before = env->game.s.f[seat].hp;
        opp_before = env->game.s.f[opp].hp;
        puf_step(env);
        if (env->boundary_reached || env->round_boundary_reached) {
            own_after = env->round_end_hp[seat];
            opp_after = env->round_end_hp[opp];
        } else {
            own_after = env->game.s.f[seat].hp;
            opp_after = env->game.s.f[opp].hp;
        }
        d_own += own_after - own_before;
        d_opp += opp_after - opp_before;
        if (own_after != own_before || opp_after != opp_before) moved = 1;
        if (env->boundary_reached) break;
        if (env->round_boundary_reached) {
            memcpy(self_state, fresh, nstate);
            memcpy(opp_state, fresh, nstate);
        }
    }
    fice_distil_hp_note(moved);
    return (float)(d_own - d_opp);
}

static int fice_distil_ensure(size_t nstate) {
    if (fice_distil_scratch == NULL)
        fice_distil_scratch = (FiceDistilScratch *)calloc(1, sizeof(FiceDistilScratch));
    if (nstate > fice_distil_state_cap) {
        free(fice_distil_saved);
        free(fice_distil_fresh);
        free(fice_distil_self_state);
        free(fice_distil_opp_state);
        fice_distil_saved = malloc(nstate);
        fice_distil_fresh = malloc(nstate);
        fice_distil_self_state = malloc(nstate);
        fice_distil_opp_state = malloc(nstate);
        fice_distil_state_cap = nstate;
    }
    return fice_distil_scratch != NULL && fice_distil_saved != NULL
        && fice_distil_fresh != NULL && fice_distil_self_state != NULL
        && fice_distil_opp_state != NULL;
}

/* Task 9.3j. Mean |b| on searched actions, for loss/distil_b. The log
 * reads it only when train.distil_coef is above 0. */
static double fice_distil_b_sum = 0.0;
static long fice_distil_b_n = 0;

static void fice_distil_b_reset(void) {
    fice_distil_b_sum = 0.0;
    fice_distil_b_n = 0;
}

static void fice_distil_b_add(double abs_sum, int n) {
    if (n <= 0) return;
    #pragma omp atomic
    fice_distil_b_sum += abs_sum;
    #pragma omp atomic
    fice_distil_b_n += n;
}

static int fice_distil_log_b(float coef) {
    return coef > 0.0f;
}

static float fice_distil_b_mean(void) {
    if (fice_distil_b_n <= 0) return 0.0f;
    return (float)(fice_distil_b_sum / (double)fice_distil_b_n);
}

/* Task 9.3k. Fraction of searches whose K q values are not all equal.
 * Same atomics and the same coef gate as distil_b. Coef 0 does not log it. */
static double fice_distil_info_sum = 0.0;
static long fice_distil_info_n = 0;

static void fice_distil_info_reset(void) {
    fice_distil_info_sum = 0.0;
    fice_distil_info_n = 0;
}

static int fice_distil_q_split(const float *q, int n) {
    int k;
    for (k = 1; k < n; ++k)
        if (q[k] != q[0]) return 1;
    return 0;
}

static void fice_distil_info_add(int split) {
    #pragma omp atomic
    fice_distil_info_sum += split ? 1.0 : 0.0;
    #pragma omp atomic
    fice_distil_info_n += 1;
}

static float fice_distil_info_mean(void) {
    if (fice_distil_info_n <= 0) return 0.0f;
    return (float)(fice_distil_info_sum / (double)fice_distil_info_n);
}

/* 1..64. 0 is not a horizon: the env treats it as FICE_DISTIL_H, and the
 * trainer refuses a present 0. */
static int fice_distil_horizon_valid(int horizon) {
    return horizon >= 1 && horizon <= 64;
}

static int fice_distil_horizon_of(const Env *env) {
    int horizon = env != NULL ? env->distil_horizon : 0;
    return fice_distil_horizon_valid(horizon) ? horizon : FICE_DISTIL_H;
}

/* b_k without the search. scale is HP. 40 and 80 differ by exactly 2
 * when (q - qbar) / scale is a power of two. */
static float fice_distil_q_term(float q, float qbar, float q_scale) {
    return (float)(FICE_DISTIL_C_VISIT + FICE_DISTIL_N) * 0.1f * ((q - qbar) / q_scale);
}

static float fice_distil_q_scale_of(const Env *env) {
    float scale = env != NULL ? env->distil_q_scale : 0.0f;
    return scale > 0.0f ? scale : 40.0f;
}

/* Task 10.2a. The record describes the computation that follows. A caller
 * that binds a record on a thread that does not search keeps the previous
 * contents; binding NULL, which is the default, leaves every path unchanged. */
static void fice_distil_diag_begin(FiceDistilDiag *diag, const Env *env, unsigned int seed) {
    int i;
    if (diag == NULL) return;
    memset(diag, 0, sizeof(*diag));
    diag->core.version = FICE_TEACHER_DIAG_VERSION;
    diag->core.size = (int)sizeof(*diag);
    diag->core.n = FICE_DISTIL_N;
    diag->core.starts = 1;
    diag->core.horizon = fice_distil_horizon_of(env);
    diag->core.seed = seed;
    diag->core.initial_memory = FICE_TEACHER_MEMORY_RESET;
    diag->core.chosen_index = -1;
    diag->core.has_bonus = 1;
    diag->core.q_scale = fice_distil_q_scale_of(env);
    for (i = 0; i < FICE_NUM_MACROS; ++i) diag->bonus[i] = FICE_DISTIL_MASKED;
}

/* Task 9.3l. 0 runs the rollouts one at a time. 1 runs them in lockstep.
 * The trainer leaves this at 1. The self-test sets 0 to compare b. */
static int fice_distil_batch_on = 1;

typedef struct {
    FiceDistilScratch *scratch;
    FicePolicy *self_pol;
    FicePolicy *opp_pol;
    const void *weights;
    unsigned int rng[FICE_DISTIL_ROWS];
    const float *obs_self[FICE_DISTIL_ROWS];
    const float *obs_opp[FICE_DISTIL_ROWS];
    int alive[FICE_DISTIL_ROWS];
    float score[FICE_DISTIL_ROWS];
} FiceDistilBatchWs;

#if defined(__cplusplus)
static thread_local FiceDistilBatchWs *fice_distil_ws = NULL;
#else
static _Thread_local FiceDistilBatchWs *fice_distil_ws = NULL;
#endif

/* Each thread builds two K*N policies once per weight buffer. A later env
 * whose teacher shares that buffer reuses them, so two workers never share
 * a recurrent state and a move between envs does not rebuild.
 * fice_distil_ws_builds counts those builds. The share test checks it. */
static int fice_distil_ws_builds = 0;

static FiceDistilBatchWs *fice_distil_ws_get(FicePolicy *src) {
    const void *weights = fice_policy_weight_buf(src);
    FiceDistilBatchWs *ws = fice_distil_ws;
    if (weights == NULL) return NULL;
    if (ws != NULL && ws->weights == weights && ws->self_pol != NULL && ws->opp_pol != NULL)
        return ws;
    if (ws == NULL) {
        ws = (FiceDistilBatchWs *)calloc(1, sizeof(*ws));
        if (ws == NULL) return NULL;
        ws->scratch = (FiceDistilScratch *)calloc(FICE_DISTIL_ROWS, sizeof(FiceDistilScratch));
        if (ws->scratch == NULL) {
            free(ws);
            return NULL;
        }
        fice_distil_ws = ws;
    }
    fice_policy_free(ws->self_pol);
    fice_policy_free(ws->opp_pol);
    ws->self_pol = NULL;
    ws->opp_pol = NULL;
    ws->weights = NULL;
    ws->self_pol = fice_policy_batch_share(src, FICE_DISTIL_ROWS);
    ws->opp_pol = fice_policy_batch_share(src, FICE_DISTIL_ROWS);
    if (ws->self_pol == NULL || ws->opp_pol == NULL) return NULL;
    ws->weights = weights;
    __atomic_add_fetch(&fice_distil_ws_builds, 1, __ATOMIC_RELAXED);
    return ws;
}

/* One frame's HP change. 1 if the rollout is over, 0 if it continues.
 * A round end that is not the episode end returns 0 and asks for a fresh
 * recurrent state through *round_reset. */
static int fice_distil_advance(FiceDistilScratch *scratch, int seat,
                               int *d_own, int *d_opp, int *round_reset) {
    Env *env = &scratch->env;
    int opp = 1 - seat;
    int own_before = env->game.s.f[seat].hp;
    int opp_before = env->game.s.f[opp].hp;
    int own_after, opp_after;
    *round_reset = 0;
    puf_step(env);
    if (env->boundary_reached || env->round_boundary_reached) {
        own_after = env->round_end_hp[seat];
        opp_after = env->round_end_hp[opp];
    } else {
        own_after = env->game.s.f[seat].hp;
        opp_after = env->game.s.f[opp].hp;
    }
    *d_own += own_after - own_before;
    *d_opp += opp_after - opp_before;
    if (env->boundary_reached) return 1;
    if (env->round_boundary_reached) *round_reset = 1;
    return 0;
}

/* K*N rollouts, one frame at a time. Row k*N+n uses fice_distil_mix(seed, k, n),
 * and on a decision frame the learner samples before the opponent, which is
 * the order fice_distil_rollout uses on its one rng. */
static int fice_distil_q_batched(Env *live, FicePolicy *pol, int seat, unsigned int seed,
                                 const int *actions, int nk, int horizon, float *q,
                                 FiceDistilDiag *diag) {
    FiceDistilBatchWs *ws = fice_distil_ws_get(pol);
    int hp_moved[FICE_DISTIL_ROWS];
    int rows, r, frame, opp;
    if (ws == NULL) return 0;
    rows = nk * FICE_DISTIL_N;
    opp = 1 - seat;
    for (r = 0; r < rows; ++r) {
        int k = r / FICE_DISTIL_N;
        int n = r - k * FICE_DISTIL_N;
        unsigned int row_seed = fice_distil_mix(seed, k, n);
        fice_distil_bind(&ws->scratch[r], live);
        ws->scratch[r].env.rng = row_seed;
        ws->rng[r] = row_seed;
        ws->alive[r] = 1;
        ws->score[r] = 0.0f;
        hp_moved[r] = 0;
        ws->obs_self[r] = ws->scratch[r].env.agents[seat].observations;
        ws->obs_opp[r] = ws->scratch[r].env.agents[opp].observations;
        fice_policy_row_reset(ws->self_pol, r);
        fice_policy_row_reset(ws->opp_pol, r);
    }
    for (frame = 0; frame < horizon; ++frame) {
        int any = 0;
        for (r = 0; r < rows; ++r) {
            if (!ws->alive[r]) {
                ws->obs_self[r] = NULL;
                ws->obs_opp[r] = NULL;
                continue;
            }
            any = 1;
            ws->obs_self[r] = ws->scratch[r].env.agents[seat].observations;
            ws->obs_opp[r] = ws->scratch[r].env.agents[opp].observations;
        }
        if (!any) break;
        fice_policy_forward_rows(ws->self_pol, ws->obs_self, rows);
        fice_policy_forward_rows(ws->opp_pol, ws->obs_opp, rows);
        for (r = 0; r < rows; ++r) {
            Env *env;
            int decision, own_action, opp_action, d_own, d_opp, round_reset, done;
            int k;
            if (!ws->alive[r]) continue;
            k = r / FICE_DISTIL_N;
            env = &ws->scratch[r].env;
            decision = env->action_repeat > 0 && env->decision_tick % env->action_repeat == 0;
            own_action = 0;
            opp_action = 0;
            if (decision) {
                if (frame != 0)
                    own_action = fice_policy_row_act(ws->self_pol, r, env->masks[seat], &ws->rng[r]);
                else
                    own_action = actions[k];
                opp_action = fice_policy_row_act(ws->opp_pol, r, env->masks[opp], &ws->rng[r]);
                if (seat == 0) {
                    ws->scratch[r].action[0] = (float)own_action;
                    ws->scratch[r].action[1] = (float)opp_action;
                } else {
                    ws->scratch[r].action[1] = (float)own_action;
                    ws->scratch[r].action[0] = (float)opp_action;
                }
            }
            d_own = 0;
            d_opp = 0;
            done = fice_distil_advance(&ws->scratch[r], seat, &d_own, &d_opp, &round_reset);
            ws->score[r] += (float)(d_own - d_opp);
            if (d_own != 0 || d_opp != 0) hp_moved[r] = 1;
            if (done) ws->alive[r] = 0;
            else if (round_reset) {
                fice_policy_row_reset(ws->self_pol, r);
                fice_policy_row_reset(ws->opp_pol, r);
            }
        }
    }
    for (r = 0; r < rows; ++r)
        fice_distil_hp_note(hp_moved[r]);
    for (r = 0; r < nk; ++r) {
        float total = 0.0f;
        int n;
        for (n = 0; n < FICE_DISTIL_N; ++n) {
            float ret = ws->score[r * FICE_DISTIL_N + n];
            total += ret;
            if (diag != NULL) diag->returns[r][n] = ret;
        }
        q[r] = total / (float)FICE_DISTIL_N;
        if (diag != NULL) diag->q[r] = q[r];
    }
    return 1;
}

/* Task 10.2c1. Diagnostic-only budgets. This workspace is separate from the
 * production K3/N4 one above; the production path never allocates it. */
enum {
    FICE_PROBE_K_MAX = 16,
    FICE_PROBE_N_MAX = 32,
    FICE_PROBE_H_MAX = 64,
    FICE_PROBE_ROWS_MAX = FICE_PROBE_K_MAX * FICE_PROBE_N_MAX,
    FICE_PROBE_DEFENSIVE_N = 3,
    FICE_PROBE_EXTRA_MAX = 4
};

enum {
    FICE_PROBE_STATE_TRUE = 1,
    FICE_PROBE_STATE_HONEST = 2
};

enum {
    FICE_PROBE_OPP_LIVE = 0,
    FICE_PROBE_OPP_FROZEN = 1,
    FICE_PROBE_OPP_SCRIPTED = 2
};

typedef struct {
    FiceTeacherDiagCore core;
    int state_mode;
    int opponent_mode;
    int crn;
    int candidate[FICE_PROBE_K_MAX];
    float prior[FICE_PROBE_K_MAX];
    float q[FICE_PROBE_K_MAX];
    float returns[FICE_PROBE_K_MAX][FICE_PROBE_N_MAX];
    int start[FICE_PROBE_K_MAX][FICE_PROBE_N_MAX];
    float bonus[FICE_NUM_MACROS];
} FiceProbeDiag;

/* Task 15.3a.3. Versioned branch record: the unchanged FiceProbeDiag plus, per
 * candidate and rollout, the damage timing of the interval that ends at the
 * first round boundary or the horizon, whichever comes first. A frame counts
 * from 0 at the first step after the candidate is latched. The terminal frame
 * is in the interval (a round-end frame uses the round's end HP, as the
 * returns do). first_loss_frame is FICE_BRANCH_NO_LOSS when neither seat lost
 * HP. loser is a bit set relative to the probed seat: 1 the probed seat lost
 * HP, 2 the other seat did, 3 both on that frame. net is HP dealt minus HP
 * taken over the interval (the sign of returns[][]); own_loss and opp_loss are
 * the HP each seat lost over it. */
enum {
    FICE_PROBE_BRANCH_VERSION = 1,
    FICE_BRANCH_NO_LOSS = -1,
    FICE_BRANCH_LOSER_OWN = 1,
    FICE_BRANCH_LOSER_OPP = 2,
    FICE_BRANCH_END_HORIZON = 0,
    FICE_BRANCH_END_ROUND = 1,
    FICE_BRANCH_END_GAME = 2
};

typedef struct {
    int version;
    int size;
    FiceProbeDiag base;
    int first_loss_frame[FICE_PROBE_K_MAX][FICE_PROBE_N_MAX];
    int loser[FICE_PROBE_K_MAX][FICE_PROBE_N_MAX];
    int end_kind[FICE_PROBE_K_MAX][FICE_PROBE_N_MAX];
    int frames[FICE_PROBE_K_MAX][FICE_PROBE_N_MAX];
    int own_loss[FICE_PROBE_K_MAX][FICE_PROBE_N_MAX];
    int opp_loss[FICE_PROBE_K_MAX][FICE_PROBE_N_MAX];
    float net[FICE_PROBE_K_MAX][FICE_PROBE_N_MAX];
} FiceProbeBranchDiag;

/* One frame of one branch row. d_own and d_opp are the frame's signed HP
 * changes of the probed seat and the other seat (a loss is negative). Returns
 * 1 while the interval is still open, 0 once this frame closed it: a game end
 * or a round end, the frame's own HP change included. */
static int fice_branch_note(FiceProbeBranchDiag *bd, int kk, int nn, int frame,
                            int d_own, int d_opp, int done, int round_reset) {
    if (d_own < 0 || d_opp < 0) {
        if (bd->first_loss_frame[kk][nn] == FICE_BRANCH_NO_LOSS) {
            bd->first_loss_frame[kk][nn] = frame;
            bd->loser[kk][nn] = (d_own < 0 ? FICE_BRANCH_LOSER_OWN : 0)
                                | (d_opp < 0 ? FICE_BRANCH_LOSER_OPP : 0);
        }
        if (d_own < 0) bd->own_loss[kk][nn] += -d_own;
        if (d_opp < 0) bd->opp_loss[kk][nn] += -d_opp;
    }
    bd->net[kk][nn] += (float)(d_own - d_opp);
    bd->frames[kk][nn] = frame + 1;
    if (done || round_reset) {
        bd->end_kind[kk][nn] = done ? FICE_BRANCH_END_GAME : FICE_BRANCH_END_ROUND;
        return 0;
    }
    return 1;
}

typedef struct {
    FiceDistilScratch *scratch;
    FicePolicy *self_pol;
    FicePolicy *opp_pol;
    const void *self_weights;
    const void *opp_weights;
    int cap;
    unsigned int rng[FICE_PROBE_ROWS_MAX];
    unsigned int opp_rng[FICE_PROBE_ROWS_MAX];
    int separate_opp_rng;
    const float *obs_self[FICE_PROBE_ROWS_MAX];
    const float *obs_opp[FICE_PROBE_ROWS_MAX];
    int alive[FICE_PROBE_ROWS_MAX];
    float score[FICE_PROBE_ROWS_MAX];
} FiceProbeWs;

/* The only defensive set the probe adds. engine/fice_action.c order. */
static const int fice_probe_defensive[FICE_PROBE_DEFENSIVE_N] = {3, 8, 9};

static int fice_pdiag_sizes_ok(int k, int n, int h) {
    return (k == 3 || k == 8) && (n == 4 || n == 32)
        && (h == 16 || h == 32 || h == 64);
}

static int fice_pdiag_add(int *out, int *count, int action,
                          const unsigned char *mask, int max) {
    int i;
    if (action < 0 || action >= FICE_NUM_MACROS || !mask[action]) return 0;
    for (i = 0; i < *count; ++i) if (out[i] == action) return 0;
    if (*count >= max) return -1;
    out[(*count)++] = action;
    return 1;
}

/* top-K in prior order, then greedy, then the fixed defensive set, then the
 * caller's extras. Legal and unique only. Returns -1 on a bad explicit
 * extra; a defensive action that is masked is simply skipped. */
static int fice_pdiag_union(const float *probs, const unsigned char *mask, int k,
                            const int *extra, int n_extra, int *out) {
    int actions[FICE_PROBE_K_MAX];
    int count = 0, nk, i, greedy = -1;
    if (k != 3 && k != 8) return -1;
    if (n_extra < 0 || n_extra > FICE_PROBE_EXTRA_MAX) return -1;
    if (n_extra > 0 && extra == NULL) return -1;
    nk = fice_distil_top_k(probs, mask, k, actions);
    for (i = 0; i < nk; ++i)
        if (fice_pdiag_add(out, &count, actions[i], mask, k + 4) < 0) return -1;
    for (i = 0; i < FICE_NUM_MACROS; ++i) {
        if (!mask[i]) continue;
        if (greedy < 0 || probs[i] > probs[greedy]) greedy = i;
    }
    if (greedy >= 0)
        if (fice_pdiag_add(out, &count, greedy, mask, k + 4) < 0) return -1;
    for (i = 0; i < FICE_PROBE_DEFENSIVE_N; ++i)
        if (fice_pdiag_add(out, &count, fice_probe_defensive[i], mask, k + 4) < 0) return -1;
    for (i = 0; i < n_extra; ++i) {
        if (extra[i] < 0 || extra[i] >= FICE_NUM_MACROS || !mask[extra[i]]) return -1;
        if (fice_pdiag_add(out, &count, extra[i], mask, k + 4) < 0) return -1;
    }
    return count;
}

static void fice_pdiag_ws_free(FiceProbeWs *ws) {
    if (ws == NULL) return;
    fice_policy_free(ws->self_pol);
    fice_policy_free(ws->opp_pol);
    free(ws->scratch);
    ws->self_pol = NULL;
    ws->opp_pol = NULL;
    ws->scratch = NULL;
    ws->self_weights = NULL;
    ws->opp_weights = NULL;
    ws->cap = 0;
}

static int fice_pdiag_ws_init(FiceProbeWs *ws, FicePolicy *self, FicePolicy *opp, int rows) {
    const void *self_weights;
    const void *opp_weights;
    int rebuild;
    if (ws == NULL || self == NULL || rows < 1 || rows > FICE_PROBE_ROWS_MAX) return -1;
    self_weights = fice_policy_weight_buf(self);
    opp_weights = opp != NULL ? fice_policy_weight_buf(opp) : NULL;
    if (self_weights == NULL) return -1;
    rebuild = ws->cap < rows || ws->self_pol == NULL
        || (opp != NULL && ws->opp_pol == NULL)
        || (opp == NULL && ws->opp_pol != NULL)
        || ws->self_weights != self_weights || ws->opp_weights != opp_weights;
    if (!rebuild) return 0;
    fice_pdiag_ws_free(ws);
    ws->scratch = (FiceDistilScratch *)calloc((size_t)rows, sizeof(*ws->scratch));
    ws->self_pol = fice_policy_batch_share(self, rows);
    ws->opp_pol = opp != NULL ? fice_policy_batch_share(opp, rows) : NULL;
    if (ws->scratch == NULL || ws->self_pol == NULL
        || (opp != NULL && ws->opp_pol == NULL)) {
        fice_pdiag_ws_free(ws);
        return -1;
    }
    ws->self_weights = self_weights;
    ws->opp_weights = opp_weights;
    ws->cap = rows;
    return 0;
}

/* Row returns for an explicit candidate list. `starts` are the initial
 * simulator states; row r starts from starts[r % nstarts], preserving
 * honest-particle identity. self_state/opp_state are prefix bytes, or NULL
 * for a fresh recurrent state in every row. opp == NULL runs a scripted bot.
 * Row seeds are the production teacher's mix(seed, k, n), so reset K3/N4
 * reproduces the production diagnostics. */
static int fice_pdiag_q_batched_ex(FiceProbeWs *ws, const Env *live, const Env *const *starts, int nstarts,
                                   FicePolicy *self, FicePolicy *opp,
                                   int memory, const void *self_state, const void *opp_state,
                                   int seat, unsigned int seed, int k, int n, int h,
                                   int bot, int crn, const int *candidates,
                                   float *returns, int *start_idx, FiceProbeBranchDiag *bd) {
    int rows, r, frame, opp_seat = 1 - seat;
    int br_open[FICE_PROBE_ROWS_MAX];
    if (crn < 0 || crn > 1) return -1;
    if (live == NULL || starts == NULL || nstarts < 1 || self == NULL || candidates == NULL
        || returns == NULL || start_idx == NULL || bot < 0 || bot >= FICE_NUM_BOTS
        || (seat != 0 && seat != 1)) return -1;
    if (k < 1 || k > FICE_PROBE_K_MAX || n < 1 || n > FICE_PROBE_N_MAX
        || h < 1 || h > FICE_PROBE_H_MAX) return -1;
    if (memory != FICE_TEACHER_MEMORY_RESET && memory != FICE_TEACHER_MEMORY_PREFIX) return -1;
    rows = k * n;
    if (fice_pdiag_ws_init(ws, self, opp, rows) != 0) return -1;
    for (r = 0; r < rows; ++r) {
        int kk = r / n, nn = r - kk * n;
        unsigned int row_seed = crn ? fice_distil_mix(seed, 0, nn)
                                    : fice_distil_mix(seed, kk, nn);
        fice_distil_bind(&ws->scratch[r], starts[nn % nstarts]);
        ws->scratch[r].env.rng = row_seed;
        ws->rng[r] = row_seed;
        /* Reviewer 10.2f. CRN shares rollout n's streams across candidates,
         * not between the two seats: with the live learner as opponent both
         * seats run the same weights, and one stream would correlate them. */
        ws->opp_rng[r] = crn ? fice_distil_mix(seed ^ 0x9E3779B9u, 0, nn)
            : (ws->separate_opp_rng ? fice_distil_mix(seed ^ 0x9E3779B9u, kk, nn)
                                    : row_seed);
        ws->alive[r] = 1;
        ws->score[r] = 0.0f;
        br_open[r] = 1;
        if (bd != NULL) {
            bd->first_loss_frame[kk][nn] = FICE_BRANCH_NO_LOSS;
            bd->loser[kk][nn] = 0;
            bd->end_kind[kk][nn] = FICE_BRANCH_END_HORIZON;
            bd->frames[kk][nn] = 0;
            bd->own_loss[kk][nn] = 0;
            bd->opp_loss[kk][nn] = 0;
            bd->net[kk][nn] = 0.0f;
        }
        ws->obs_self[r] = ws->scratch[r].env.agents[seat].observations;
        ws->obs_opp[r] = ws->scratch[r].env.agents[opp_seat].observations;
        fice_policy_row_reset(ws->self_pol, r);
        if (ws->opp_pol != NULL) fice_policy_row_reset(ws->opp_pol, r);
        if (memory == FICE_TEACHER_MEMORY_PREFIX && self_state != NULL)
            fice_policy_row_state_load(ws->self_pol, r, self_state);
        if (memory == FICE_TEACHER_MEMORY_PREFIX && opp_state != NULL && ws->opp_pol != NULL)
            fice_policy_row_state_load(ws->opp_pol, r, opp_state);
    }
    for (frame = 0; frame < h; ++frame) {
        int any = 0;
        int prefix_first = memory == FICE_TEACHER_MEMORY_PREFIX && frame == 0;
        for (r = 0; r < rows; ++r) {
            if (!ws->alive[r]) {
                ws->obs_self[r] = NULL;
                ws->obs_opp[r] = NULL;
                continue;
            }
            any = 1;
            ws->obs_self[r] = ws->scratch[r].env.agents[seat].observations;
            ws->obs_opp[r] = ws->scratch[r].env.agents[opp_seat].observations;
        }
        if (!any) break;
        if (!prefix_first) {
            fice_policy_forward_rows(ws->self_pol, ws->obs_self, rows);
            if (ws->opp_pol != NULL) fice_policy_forward_rows(ws->opp_pol, ws->obs_opp, rows);
        }
        for (r = 0; r < rows; ++r) {
            Env *env;
            int decision, own_action = 0, opp_action = 0, d_own = 0, d_opp = 0;
            int round_reset = 0, done, kk;
            if (!ws->alive[r]) continue;
            kk = r / n;
            env = &ws->scratch[r].env;
            decision = env->action_repeat > 0
                && env->decision_tick % env->action_repeat == 0;
            if (decision && frame == 0) {
                own_action = candidates[kk];
                if (ws->opp_pol != NULL) {
                    if (prefix_first)
                        opp_action = fice_policy_row_act_saved(ws->opp_pol, r,
                                                               env->masks[opp_seat], &ws->opp_rng[r]);
                    else
                        opp_action = fice_policy_row_act(ws->opp_pol, r,
                                                         env->masks[opp_seat], &ws->opp_rng[r]);
                } else {
                    opp_action = fice_bot_act_state(bot, fice_env_view(env), opp_seat,
                                                   env->masks[opp_seat], &ws->opp_rng[r],
                                                   &env->bot_state[opp_seat]);
                }
            } else if (decision) {
                own_action = fice_policy_row_act(ws->self_pol, r,
                                                 env->masks[seat], &ws->rng[r]);
                if (ws->opp_pol != NULL)
                    opp_action = fice_policy_row_act(ws->opp_pol, r,
                                                     env->masks[opp_seat], &ws->opp_rng[r]);
                else
                    opp_action = fice_bot_act_state(bot, fice_env_view(env), opp_seat,
                                                   env->masks[opp_seat], &ws->opp_rng[r],
                                                   &env->bot_state[opp_seat]);
            }
            if (decision) {
                if (seat == 0) {
                    ws->scratch[r].action[0] = (float)own_action;
                    ws->scratch[r].action[1] = (float)opp_action;
                } else {
                    ws->scratch[r].action[1] = (float)own_action;
                    ws->scratch[r].action[0] = (float)opp_action;
                }
            }
            done = fice_distil_advance(&ws->scratch[r], seat, &d_own, &d_opp, &round_reset);
            ws->score[r] += (float)(d_own - d_opp);
            if (bd != NULL && br_open[r])
                br_open[r] = fice_branch_note(bd, kk, r - kk * n, frame, d_own, d_opp, done, round_reset);
            if (done) ws->alive[r] = 0;
            else if (round_reset) {
                fice_policy_row_reset(ws->self_pol, r);
                if (ws->opp_pol != NULL) fice_policy_row_reset(ws->opp_pol, r);
            }
        }
    }
    for (r = 0; r < rows; ++r) {
        int nn = r % n;
        returns[r] = ws->score[r];
        start_idx[r] = nn % nstarts;
    }
    return 0;
}

static int fice_pdiag_q_batched(FiceProbeWs *ws, const Env *live, const Env *const *starts, int nstarts,
                                FicePolicy *self, FicePolicy *opp,
                                int memory, const void *self_state, const void *opp_state,
                                int seat, unsigned int seed, int k, int n, int h,
                                int bot, int crn, const int *candidates,
                                float *returns, int *start_idx) {
    return fice_pdiag_q_batched_ex(ws, live, starts, nstarts, self, opp, memory, self_state, opp_state,
                                   seat, seed, k, n, h, bot, crn, candidates, returns, start_idx, NULL);
}

/* Run one diagnostic from an explicit candidate list. `prior_env` supplies
 * the prior forward; `starts` supply the simulator start for each rollout.
 * With one start this is the c1 adapter. Multiple starts preserve honest
 * particle identity for c3. */
static int fice_pdiag_run_list_starts_ex(FiceProbeWs *ws, const Env *prior_env,
                                         const Env *const *starts, int nstarts,
                                         FicePolicy *self, FicePolicy *opp,
                                         int seat, unsigned int seed, int k, int n, int h,
                                         int memory, const void *self_state, const void *opp_state,
                                         int bot, int crn, const int *candidates, int ncand,
                                         FiceProbeDiag *diag, FiceProbeBranchDiag *bd) {
    float probs[FICE_NUM_MACROS];
    float *flat_returns = NULL;
    int *flat_start = NULL;
    int i, j, nk = ncand, chosen = -1;
    float q_scale, qbar = 0.0f, wsum = 0.0f, best_target = -3.0e38f;
    size_t nstate;
    void *saved;
    if (prior_env == NULL || starts == NULL || nstarts < 1 || self == NULL
        || diag == NULL || candidates == NULL || (seat != 0 && seat != 1)) return -1;
    if (!fice_pdiag_sizes_ok(k, n, h)) return -1;
    if (memory != FICE_TEACHER_MEMORY_RESET && memory != FICE_TEACHER_MEMORY_PREFIX) return -1;
    if (ncand < 1 || ncand > FICE_PROBE_K_MAX) return -1;
    if (bot < 0 || bot >= FICE_NUM_BOTS) return -1;
    if (prior_env->agents[seat].observations == NULL) return -1;
    for (i = 0; i < ncand; ++i) {
        if (candidates[i] < 0 || candidates[i] >= FICE_NUM_MACROS
            || !prior_env->masks[seat][candidates[i]]) return -1;
        for (j = 0; j < i; ++j) if (candidates[j] == candidates[i]) return -1;
    }
    nstate = fice_policy_state_size(self);
    if (nstate == 0) return -1;
    if (memory == FICE_TEACHER_MEMORY_PREFIX
        && (self_state == NULL || (opp != NULL && opp_state == NULL))) return -1;
    saved = malloc(nstate);
    if (saved == NULL) return -1;
    fice_policy_state_save(self, saved);
    if (memory == FICE_TEACHER_MEMORY_PREFIX) {
        float sum = 0.0f;
        int a;
        fice_policy_state_load(self, self_state);
        fice_policy_last_probs(self, probs);
        for (a = 0; a < FICE_NUM_MACROS; ++a)
            if (prior_env->masks[seat][a]) sum += probs[a];
        if (sum <= 0.0f) {
            fice_policy_state_load(self, saved);
            free(saved);
            return -1;
        }
        for (a = 0; a < FICE_NUM_MACROS; ++a)
            if (prior_env->masks[seat][a]) probs[a] /= sum;
    } else {
        fice_policy_reset(self);
        fice_policy_observe(self, prior_env->agents[seat].observations,
                            prior_env->masks[seat], NULL);
        fice_policy_store_probs(self, prior_env->masks[seat]);
        fice_policy_last_probs(self, probs);
    }
    fice_policy_state_load(self, saved);
    free(saved);
    memset(diag, 0, sizeof(*diag));
    diag->core.version = FICE_TEACHER_DIAG_VERSION;
    diag->core.size = (int)sizeof(*diag);
    diag->core.k = nk;
    diag->core.n = n;
    diag->core.starts = nstarts;
    diag->core.horizon = h;
    diag->core.seed = seed;
    diag->core.initial_memory = memory;
    diag->core.has_bonus = 1;
    diag->core.q_scale = fice_distil_q_scale_of(prior_env);
    diag->core.chosen_index = -1;
    diag->state_mode = FICE_PROBE_STATE_TRUE;
    diag->opponent_mode = FICE_PROBE_OPP_LIVE;
    diag->crn = crn;
    for (i = 0; i < FICE_NUM_MACROS; ++i) diag->bonus[i] = FICE_DISTIL_MASKED;
    for (i = 0; i < ncand; ++i) {
        diag->candidate[i] = candidates[i];
        diag->prior[i] = probs[candidates[i]];
    }
    flat_returns = (float *)calloc((size_t)nk * (size_t)n, sizeof(float));
    flat_start = (int *)calloc((size_t)nk * (size_t)n, sizeof(int));
    if (flat_returns == NULL || flat_start == NULL) {
        free(flat_returns);
        free(flat_start);
        return -1;
    }
    if (bd != NULL) {
        bd->version = FICE_PROBE_BRANCH_VERSION;
        bd->size = (int)sizeof(*bd);
    }
    if (fice_pdiag_q_batched_ex(ws, prior_env, starts, nstarts, self, opp, memory,
                                self_state, opp_state, seat, seed, nk, n, h, bot, crn,
                                candidates, flat_returns, flat_start, bd) != 0) {
        free(flat_returns);
        free(flat_start);
        return -1;
    }
    for (i = 0; i < nk; ++i) {
        float total = 0.0f;
        for (j = 0; j < n; ++j) {
            diag->returns[i][j] = flat_returns[i * n + j];
            diag->start[i][j] = flat_start[i * n + j];
            total += diag->returns[i][j];
        }
        diag->q[i] = total / (float)n;
    }
    free(flat_returns);
    free(flat_start);
    q_scale = diag->core.q_scale;
    for (i = 0; i < nk; ++i) {
        qbar += diag->prior[i] * diag->q[i];
        wsum += diag->prior[i];
    }
    qbar = wsum > 0.0f ? qbar / wsum : 0.0f;
    diag->core.qbar = qbar;
    {
        int any = 0;
        for (i = 0; i < nk; ++i) {
            int a = diag->candidate[i];
            float target;
            diag->bonus[a] = (float)(FICE_DISTIL_C_VISIT + n) * 0.1f
                * ((diag->q[i] - qbar) / q_scale);
            if (diag->bonus[a] != 0.0f) any = 1;
            target = logf(diag->prior[i]) + diag->bonus[a];
            if (chosen < 0 || target > best_target) {
                chosen = i;
                best_target = target;
            }
        }
        for (i = 0; i < FICE_NUM_MACROS; ++i)
            if (prior_env->masks[seat][i] && diag->bonus[i] < 0.5f * FICE_DISTIL_MASKED)
                diag->bonus[i] = 0.0f;
        diag->core.informative = any;
        diag->core.chosen_index = chosen;
        diag->core.chosen_action = chosen >= 0 ? diag->candidate[chosen] : 0;
    }
    return 0;
}

static int fice_pdiag_run_list_starts(FiceProbeWs *ws, const Env *prior_env,
                                      const Env *const *starts, int nstarts,
                                      FicePolicy *self, FicePolicy *opp,
                                      int seat, unsigned int seed, int k, int n, int h,
                                      int memory, const void *self_state, const void *opp_state,
                                      int bot, int crn, const int *candidates, int ncand,
                                      FiceProbeDiag *diag) {
    return fice_pdiag_run_list_starts_ex(ws, prior_env, starts, nstarts, self, opp, seat, seed, k, n, h,
                                         memory, self_state, opp_state, bot, crn, candidates, ncand,
                                         diag, NULL);
}

/* One-start c1 wrapper. */
static int fice_pdiag_run_list(FiceProbeWs *ws, Env *env, FicePolicy *self, FicePolicy *opp,
                               int seat, unsigned int seed, int k, int n, int h,
                               int memory, const void *self_state, const void *opp_state,
                               int bot, int crn, const int *candidates, int ncand,
                               FiceProbeDiag *diag) {
    const Env *starts[1];
    starts[0] = env;
    return fice_pdiag_run_list_starts(ws, env, starts, 1, self, opp, seat, seed, k, n, h,
                                      memory, self_state, opp_state, bot, crn,
                                      candidates, ncand, diag);
}

/* Build the union from the row's priors and run it. */
static int fice_pdiag_run_union_starts(FiceProbeWs *ws, const Env *prior_env,
                                       const Env *const *starts, int nstarts,
                                       FicePolicy *self, FicePolicy *opp,
                                       int seat, unsigned int seed, int k, int n, int h,
                                       int memory, const void *self_state, const void *opp_state,
                                       int bot, int crn, const int *extra, int n_extra,
                                       FiceProbeDiag *diag) {
    float probs[FICE_NUM_MACROS];
    int candidates[FICE_PROBE_K_MAX];
    int ncand;
    size_t nstate;
    void *saved;
    if (prior_env == NULL || starts == NULL || nstarts < 1 || self == NULL
        || diag == NULL || (seat != 0 && seat != 1)) return -1;
    if (!fice_pdiag_sizes_ok(k, n, h)) return -1;
    if (n_extra < 0 || n_extra > FICE_PROBE_EXTRA_MAX) return -1;
    if (n_extra > 0 && extra == NULL) return -1;
    nstate = fice_policy_state_size(self);
    if (nstate == 0) return -1;
    if (memory == FICE_TEACHER_MEMORY_PREFIX
        && (self_state == NULL || (opp != NULL && opp_state == NULL))) return -1;
    saved = malloc(nstate);
    if (saved == NULL) return -1;
    fice_policy_state_save(self, saved);
    if (memory == FICE_TEACHER_MEMORY_PREFIX) {
        float sum = 0.0f;
        int a;
        fice_policy_state_load(self, self_state);
        fice_policy_last_probs(self, probs);
        for (a = 0; a < FICE_NUM_MACROS; ++a)
            if (prior_env->masks[seat][a]) sum += probs[a];
        if (sum <= 0.0f) {
            fice_policy_state_load(self, saved);
            free(saved);
            return -1;
        }
        for (a = 0; a < FICE_NUM_MACROS; ++a)
            if (prior_env->masks[seat][a]) probs[a] /= sum;
    } else {
        fice_policy_reset(self);
        fice_policy_observe(self, prior_env->agents[seat].observations,
                            prior_env->masks[seat], NULL);
        fice_policy_store_probs(self, prior_env->masks[seat]);
        fice_policy_last_probs(self, probs);
    }
    fice_policy_state_load(self, saved);
    free(saved);
    ncand = fice_pdiag_union(probs, prior_env->masks[seat], k, extra, n_extra, candidates);
    if (ncand < 1) return -1;
    return fice_pdiag_run_list_starts(ws, prior_env, starts, nstarts, self, opp, seat, seed,
                                      k, n, h, memory, self_state, opp_state, bot, crn,
                                      candidates, ncand, diag);
}

static int fice_pdiag_run(FiceProbeWs *ws, Env *env, FicePolicy *self, FicePolicy *opp,
                          int seat, unsigned int seed, int k, int n, int h,
                          int memory, const void *self_state, const void *opp_state,
                          int bot, int crn, const int *extra, int n_extra,
                          FiceProbeDiag *diag) {
    const Env *starts[1];
    starts[0] = env;
    return fice_pdiag_run_union_starts(ws, env, starts, 1, self, opp, seat, seed, k, n, h,
                                       memory, self_state, opp_state, bot, crn,
                                       extra, n_extra, diag);
}

/* Gumbel completed-Q improvement (Danihelka et al. 2022), centred.
 * b_k = (c_visit + N) * 0.1 * (q_k - qbar) / q_scale on the K searched
 * actions, where qbar is their prior-weighted mean (the stand-in for the
 * value an unsearched action completes to). q_scale is train.distil_q_scale
 * in HP, default 40. Other legal actions get 0, masked ones
 * FICE_DISTIL_MASKED. */
static void fice_distil_bonus(Env *env, void *policy, int seat, unsigned int seed, float *bonus) {
    FicePolicy *pol = (FicePolicy *)policy;
    FiceDistilDiag *diag = fice_distil_diag_get();
    float probs[FICE_NUM_MACROS];
    int actions[FICE_DISTIL_K];
    float q[FICE_DISTIL_K];
    int nk, k, n, i, horizon;
    float q_scale, qbar, wsum;
    size_t nstate;
    if (bonus == NULL) return;
    fice_distil_diag_begin(diag, env, seed);
    for (i = 0; i < FICE_NUM_MACROS; ++i) bonus[i] = FICE_DISTIL_MASKED;
    if (diag != NULL) memcpy(diag->bonus, bonus, sizeof(diag->bonus));
    if (env == NULL || pol == NULL || seat < 0 || seat > 1) return;
    if (env->agents[seat].observations == NULL) return;
    for (i = 0; i < FICE_NUM_MACROS; ++i)
        if (env->masks[seat][i]) bonus[i] = 0.0f;
    if (diag != NULL) memcpy(diag->bonus, bonus, sizeof(diag->bonus));
    nstate = fice_policy_state_size(pol);
    if (nstate == 0 || !fice_distil_ensure(nstate)) return;
    fice_policy_state_save(pol, fice_distil_saved);
    fice_policy_reset(pol);
    fice_policy_state_save(pol, fice_distil_fresh);
    fice_policy_observe(pol, env->agents[seat].observations, env->masks[seat], NULL);
    fice_policy_store_probs(pol, env->masks[seat]);
    fice_policy_last_probs(pol, probs);
    nk = fice_distil_top_k(probs, env->masks[seat], FICE_DISTIL_K, actions);
    if (diag != NULL) {
        diag->core.k = nk;
        for (k = 0; k < nk; ++k) {
            diag->candidate[k] = actions[k];
            diag->prior[k] = probs[actions[k]];
        }
    }
    q_scale = fice_distil_q_scale_of(env);
    horizon = fice_distil_horizon_of(env);
    qbar = 0.0f;
    wsum = 0.0f;
    if (nk > 0 && fice_distil_batch_on) {
        if (!fice_distil_q_batched(env, pol, seat, seed, actions, nk, horizon, q, diag)) {
            fice_policy_state_load(pol, fice_distil_saved);
            return;
        }
    } else {
        for (k = 0; k < nk; ++k) {
            float total = 0.0f;
            for (n = 0; n < FICE_DISTIL_N; ++n) {
                float ret = fice_distil_rollout(
                    fice_distil_scratch, env, pol, fice_distil_fresh,
                    fice_distil_self_state, fice_distil_opp_state, nstate, seat, actions[k],
                    fice_distil_mix(seed, k, n), horizon);
                total += ret;
                if (diag != NULL) diag->returns[k][n] = ret;
            }
            q[k] = total / (float)FICE_DISTIL_N;
            if (diag != NULL) diag->q[k] = q[k];
        }
    }
    for (k = 0; k < nk; ++k) {
        qbar += probs[actions[k]] * q[k];
        wsum += probs[actions[k]];
    }
    fice_distil_info_add(fice_distil_q_split(q, nk));
    fice_distil_search_note(nk);
    if (nk > 0) {
        qbar = wsum > 0.0f ? qbar / wsum : 0.0f;
        double abs_sum = 0.0;
        for (k = 0; k < nk; ++k) {
            bonus[actions[k]] = fice_distil_q_term(q[k], qbar, q_scale);
            abs_sum += fabs((double)bonus[actions[k]]);
        }
        fice_distil_b_add(abs_sum, nk);
    }
    if (diag != NULL) {
        /* The training teacher's decision is the composed target's argmax
         * among the evaluated candidates: log prior + b, equivalently
         * prior * exp(b). Raw max-Q would answer a different question. */
        int any = 0, chosen = -1;
        float best_target = -3.0e38f;
        for (k = 0; k < nk; ++k) {
            float target = logf(probs[actions[k]]) + bonus[actions[k]];
            if (bonus[actions[k]] != 0.0f) any = 1;
            if (chosen < 0 || target > best_target) {
                chosen = k;
                best_target = target;
            }
        }
        diag->core.informative = any;
        diag->core.qbar = qbar;
        diag->core.chosen_index = chosen;
        diag->core.chosen_action = chosen >= 0 ? actions[chosen] : 0;
        memcpy(diag->bonus, bonus, sizeof(diag->bonus));
    }
    fice_policy_state_load(pol, fice_distil_saved);
}

#endif
