/* 14P.0b. Shared reduction for the trainer and the C harness.
 * Each buffer owns its samples. This runs once, after the barrier.
 * Opt-out keeps the legacy mean. The extra maximum is computed only
 * when the caller asks for the full reduction. */
#ifndef BUFFER_PROFILE_H
#define BUFFER_PROFILE_H

#include <stddef.h>

enum {
    BUFFER_CALL_WARMUP = 1,
    BUFFER_CALL_LOCKED = 2,
    BUFFER_CALL_FAILED = 3,
    BUFFER_CALL_SERVED = 4,
    BUFFER_CALL_TERMINAL = 5
};

typedef struct BufferCallCounts {
    long long requests;
    long long warmup;
    long long locked;
    long long failed;
    long long served;
    long long terminal;
    long long sim_frames;
    long long infer_requests;
    long long active_rows;
    size_t peak_bytes;
} BufferCallCounts;

typedef struct BufferReduce {
    float sum;
    float mean;
    float maximum;
} BufferReduce;

static inline void buffer_profile_request(BufferCallCounts *counts) {
    if (counts != NULL) counts->requests++;
}

static inline void buffer_profile_note(BufferCallCounts *counts, int kind) {
    if (counts == NULL) return;
    if (kind == BUFFER_CALL_WARMUP) counts->warmup++;
    else if (kind == BUFFER_CALL_LOCKED) counts->locked++;
    else if (kind == BUFFER_CALL_FAILED) counts->failed++;
    else if (kind == BUFFER_CALL_SERVED) counts->served++;
    else if (kind == BUFFER_CALL_TERMINAL) counts->terminal++;
}

/* A rollout decision's configured work: k candidates, n particles, h
 * frames. Two inference batches per simulated step (self and opponent).
 * active_rows is the widest batch. peak_bytes is the high-water mark. */
static inline void buffer_profile_work(BufferCallCounts *counts, int k, int n, int h,
                                       size_t bytes) {
    long long rows;
    if (counts == NULL || k < 1 || n < 1 || h < 1) {
        if (counts != NULL && bytes > counts->peak_bytes) counts->peak_bytes = bytes;
        return;
    }
    rows = (long long)k * (long long)n;
    counts->sim_frames += rows * (long long)h;
    counts->infer_requests += (long long)h * 2;
    if (rows > counts->active_rows) counts->active_rows = rows;
    if (bytes > counts->peak_bytes) counts->peak_bytes = bytes;
}

static inline float buffer_profile_legacy_mean(const float *samples, int n) {
    float sum = 0.0f;
    int i;
    if (samples == NULL || n <= 0) return 0.0f;
    for (i = 0; i < n; i++) sum += samples[i];
    return sum / (float)n;
}

/* Stride is the buffer pitch. index selects one timer inside it. */
static inline BufferReduce buffer_profile_reduce(const float *base, int n, int stride, int index) {
    BufferReduce out;
    int i;
    out.sum = 0.0f;
    out.mean = 0.0f;
    out.maximum = 0.0f;
    if (base == NULL || n <= 0 || stride <= 0 || index < 0 || index >= stride) return out;
    out.maximum = base[index];
    for (i = 0; i < n; i++) {
        float sample = base[(i * stride) + index];
        out.sum += sample;
        if (sample > out.maximum) out.maximum = sample;
    }
    out.mean = out.sum / (float)n;
    return out;
}

static inline BufferReduce buffer_profile_reduce_list(const float *samples, int n) {
    return buffer_profile_reduce(samples, n, 1, 0);
}

#endif
