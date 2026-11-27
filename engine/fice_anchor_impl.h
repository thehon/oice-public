/* 17.7a. The retention anchor's arithmetic, shared by the trainer's CUDA kernels and a C self-test.
 *
 * The loss is KL(anchor || learner) over the 46-wide action head on a learner row, legal actions only. The anchor's
 * probabilities q are computed during the rollout (fice_anchor_softmax on the anchor net's logits and the row's mask)
 * and stored per row. The loss kernel reads q and the learner's own log-probabilities logp (already masked and
 * normalised by the trainer: an illegal action has p of about 0):
 *     KL   = sum_j q_j (log q_j - logp_j)          over q_j > 0
 *     dKL/dz_j = p_j - q_j                          for a normalised softmax, p_j = exp(logp_j)
 * No allocation, no globals; each function works on one row. */
#ifndef FICE_ANCHOR_IMPL_H
#define FICE_ANCHOR_IMPL_H

#include <math.h>

#ifdef __CUDACC__
#define FICE_ANCHOR_HD __host__ __device__
#else
#define FICE_ANCHOR_HD
#endif

/* Masked softmax at temperature 1. legal[j] != 0 keeps action j. A row with no legal action gives all zeros and
 * returns 0; otherwise returns 1. n is at most 64. */
static FICE_ANCHOR_HD inline int fice_anchor_softmax(const float *logits, const float *legal, int n, float *q) {
    float m = -3.0e38f, sum = 0.0f;
    int j, any = 0;
    for (j = 0; j < n; ++j) {
        if (legal[j] == 0.0f) continue;
        if (!any || logits[j] > m) m = logits[j];
        any = 1;
    }
    if (!any) {
        for (j = 0; j < n; ++j) q[j] = 0.0f;
        return 0;
    }
    for (j = 0; j < n; ++j) {
        q[j] = legal[j] == 0.0f ? 0.0f : expf(logits[j] - m);
        sum += q[j];
    }
    for (j = 0; j < n; ++j) q[j] /= sum;
    return 1;
}

/* One action's term of the KL. 0 where q is 0. */
static FICE_ANCHOR_HD inline float fice_anchor_kl_term(float logp, float q) {
    return q > 0.0f ? q * (logf(q) - logp) : 0.0f;
}

/* One action's gradient of the KL with respect to the learner's logit. */
static FICE_ANCHOR_HD inline float fice_anchor_grad_term(float logp, float q) {
    return expf(logp) - q;
}

/* The coefficient at epoch e of total: a straight line from start to end over the run, end reached at e == total. */
static FICE_ANCHOR_HD inline float fice_anchor_coef_at(float start, float end, long epoch, long total) {
    float frac;
    if (total <= 0) return start;
    frac = (float)epoch / (float)total;
    if (frac < 0.0f) frac = 0.0f;
    if (frac > 1.0f) frac = 1.0f;
    return start + (end - start) * frac;
}

#endif
