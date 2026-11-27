/* Task 18.2b. Math the v2 PPO patch (tools/puffer_v2_ppo.patch) runs on the GPU, written once so
 * engine/tests/test_v2_ppo.c executes the same expressions on the host. Plain C: the trainer includes it from algo.cu,
 * the test from C.
 *
 * Masked advantage normalization. Over the rows a minibatch's policy loss reads (not forced, and not a draining
 * frame when the draining mask is on) the mean and the unbiased variance are taken in two passes; every kept row
 * becomes (x - mean) / sqrtf(var + 1e-8); a forced or draining row is written as 0. Fewer than 2 kept rows
 * leave the minibatch as it was. The kernel reduces with FICE_V2_ADV_THREADS strided partial sums and a fixed
 * pairwise tree, and fice_v2_adv_norm_host replays exactly that order, so the test sees the kernel's float
 * arithmetic, not a looser sum.
 */
#ifndef FICE_V2_PPO_IMPL_H
#define FICE_V2_PPO_IMPL_H

#ifdef __CUDACC__
#define FICE_V2_HD __host__ __device__
#else
#define FICE_V2_HD
#endif

#include <math.h>

#define FICE_V2_ADV_THREADS 256
#define FICE_V2_ADV_EPS 1e-8f

/* 1 when a row reaches the policy loss: not forced (opponent seat, burn-in), not a draining frame. NULL is off. */
FICE_V2_HD static inline int fice_v2_row_kept(const float *forced, const float *drain, int i) {
    if (forced != NULL && forced[i] != 0.0f) return 0;
    if (drain != NULL && drain[i] != 0.0f) return 0;
    return 1;
}

/* One step of the pairwise tree both sides use: thread tid adds the partial `stride` above it. */
FICE_V2_HD static inline void fice_v2_tree_step(float *sh, int stride, int tid) {
    if (tid < stride) sh[tid] += sh[tid + stride];
}

FICE_V2_HD static inline float fice_v2_mean(float sum, float count) { return sum / count; }

/* Unbiased: the divisor is count - 1, so the caller has checked count >= 2. */
FICE_V2_HD static inline float fice_v2_var(float sum_sq_dev, float count) { return sum_sq_dev / (count - 1.0f); }

FICE_V2_HD static inline float fice_v2_denom(float var) { return sqrtf(var + FICE_V2_ADV_EPS); }

FICE_V2_HD static inline float fice_v2_norm(float x, float mean, float denom) { return (x - mean) / denom; }

/* Host replay of the kernel: FICE_V2_ADV_THREADS strided partials, then the tree. Returns the kept-row count. raw_std
 * (may be NULL) gets sqrtf(var), the number adv_std_raw logs. A count under 2 leaves adv unchanged and raw_std 0. */
static inline int fice_v2_adv_norm_host(float *adv, const float *forced, const float *drain, int n, float *raw_std) {
    float sh[FICE_V2_ADV_THREADS];
    float count = 0.0f, mean, var, denom;
    int tid, i, stride;
    for (tid = 0; tid < FICE_V2_ADV_THREADS; ++tid) {
        float s = 0.0f;
        for (i = tid; i < n; i += FICE_V2_ADV_THREADS) {
            if (fice_v2_row_kept(forced, drain, i)) {
                s += adv[i];
            }
        }
        sh[tid] = s;
    }
    for (stride = FICE_V2_ADV_THREADS / 2; stride > 0; stride >>= 1)
        for (tid = 0; tid < FICE_V2_ADV_THREADS; ++tid) fice_v2_tree_step(sh, stride, tid);
    mean = sh[0];
    for (i = 0; i < n; ++i) count += fice_v2_row_kept(forced, drain, i) ? 1.0f : 0.0f;
    if (raw_std != NULL) *raw_std = 0.0f;
    if (count < 2.0f) return (int)count;
    mean = fice_v2_mean(mean, count);
    for (tid = 0; tid < FICE_V2_ADV_THREADS; ++tid) {
        float s = 0.0f;
        for (i = tid; i < n; i += FICE_V2_ADV_THREADS) {
            if (fice_v2_row_kept(forced, drain, i)) {
                float d = adv[i] - mean;
                s += d * d;
            }
        }
        sh[tid] = s;
    }
    for (stride = FICE_V2_ADV_THREADS / 2; stride > 0; stride >>= 1)
        for (tid = 0; tid < FICE_V2_ADV_THREADS; ++tid) fice_v2_tree_step(sh, stride, tid);
    var = fice_v2_var(sh[0], count);
    denom = fice_v2_denom(var);
    if (raw_std != NULL) *raw_std = sqrtf(var);
    for (i = 0; i < n; ++i) adv[i] = fice_v2_row_kept(forced, drain, i) ? fice_v2_norm(adv[i], mean, denom) : 0.0f;
    return (int)count;
}

/* The minibatch count train_epoch_gpu runs, as it computes it (float replay_ratio times int batch over int minibatch,
 * truncated). exact is 1 when the product has no remainder, so every row is revisited the same number of times; a
 * run with learner_rows_only and a fractional product trains some rows once more than others. */
static inline int fice_v2_minibatch_total(float replay_ratio, int batch_size, int minibatch_size, int *exact) {
    int total = (int)(replay_ratio * batch_size / minibatch_size);
    if (exact != NULL)
        *exact = ((long long)total * minibatch_size == (long long)(replay_ratio * (float)batch_size)) ? 1 : 0;
    return total;
}

#endif
