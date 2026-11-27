/* 14P.2b. Frame task pool.
 *
 * A worker claims and finishes its own home tasks under that worker's
 * lock. The shared lock is for steals and for the signal that a buffer's
 * last step sends to its owner. A completion does not wake the other
 * workers. A publish wakes at most as many waiters as it queued tasks.
 */
#ifndef FRAME_POOL_H
#define FRAME_POOL_H

#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct FrameTask {
    int env_id;
    int buffer;
    int home;
    int frame;
    int stolen;
} FrameTask;

typedef struct FramePoolDelta {
    long long steals;
    long long steps;
    long long off_home;
    long long waits;
    int peak_queued;
} FramePoolDelta;

typedef struct FrameSlot {
    int env;
    int frame;
    long long seq;
} FrameSlot;

typedef struct FrameWorker {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    FrameSlot* slots;
    int cap;
    int n;
    unsigned epoch;
    uint64_t cursor;
    int waiting;
    char pad[64];
} FrameWorker;

typedef struct FramePool {
    int n_envs;
    int n_buffers;
    int team;
    int n_workers;
    int* home;
    int* starts;
    int* counts;
    int* buffer_of;
    FrameWorker* workers;
    pthread_mutex_t steal_mu;
    pthread_mutex_t* owner_mu;
    pthread_cond_t* owner_cv;
    int* owner_waiting;
    pthread_mutex_t cancel_mu;
    pthread_cond_t cancel_cv;
    int* done;
    int* published;
    double* env_ms;
    unsigned char* state;
    int inflight;
    int queued;
    int peak_queued;
    int cancel;
    int failed;
    int shutdown;
    int horizon_open;
    int buffers_finished;
    unsigned char* buf_finished;
    long long clock;
    long long work_seq;
    long long steals;
    long long steps;
    long long off_home;
    long long waits;
    long long publish_wakes;
    int waiters;
    int mu_ready;
    int owners_ready;
    int workers_ready;
} FramePool;

static inline int frame_pool_flag(int value) {
    return value == 0 || value == 1;
}

static inline int frame_pool_worker(int buffer, int slot, int n_buffers, int team) {
    if (slot == 0) return buffer;
    return n_buffers + buffer * (team - 1) + (slot - 1);
}

static inline void frame_pool_destroy(FramePool* p) {
    int i;
    if (p == NULL) return;
    if (p->mu_ready) {
        pthread_mutex_destroy(&p->steal_mu);
        pthread_mutex_destroy(&p->cancel_mu);
        pthread_cond_destroy(&p->cancel_cv);
    }
    if (p->owner_mu != NULL) {
        for (i = 0; i < p->owners_ready; i++) {
            pthread_mutex_destroy(&p->owner_mu[i]);
            pthread_cond_destroy(&p->owner_cv[i]);
        }
    }
    if (p->workers != NULL) {
        for (i = 0; i < p->workers_ready; i++) {
            pthread_mutex_destroy(&p->workers[i].mu);
            pthread_cond_destroy(&p->workers[i].cv);
            free(p->workers[i].slots);
        }
    }
    free(p->home); free(p->starts); free(p->counts); free(p->buffer_of);
    free(p->workers); free(p->owner_mu); free(p->owner_cv); free(p->owner_waiting);
    free(p->done); free(p->published); free(p->env_ms); free(p->state);
    free(p->buf_finished); free(p);
}

static inline int frame_pool_create(FramePool** out, int n_envs, int n_buffers,
        const int* starts, const int* counts, int team) {
    int sum = 0, buf, slot, local, env, worker, take, q, r;
    int* caps;
    FramePool* p;
    if (out == NULL || starts == NULL || counts == NULL) return -1;
    if (n_envs < 1 || n_buffers < 1 || team < 1) return -1;
    for (buf = 0; buf < n_buffers; buf++) {
        if (counts[buf] < 0 || starts[buf] < 0) return -1;
        if (counts[buf] > 0 && starts[buf] + counts[buf] > n_envs) return -1;
        sum += counts[buf];
    }
    if (sum != n_envs) return -1;
    p = (FramePool*)calloc(1, sizeof(FramePool));
    caps = (int*)calloc((size_t)n_buffers * (size_t)team, sizeof(int));
    if (p == NULL || caps == NULL) {
        free(p); free(caps); return -1;
    }
    p->n_envs = n_envs;
    p->n_buffers = n_buffers;
    p->team = team;
    p->n_workers = n_buffers * team;
    p->starts = (int*)calloc((size_t)n_buffers, sizeof(int));
    p->counts = (int*)calloc((size_t)n_buffers, sizeof(int));
    p->home = (int*)malloc((size_t)n_envs * sizeof(int));
    p->buffer_of = (int*)malloc((size_t)n_envs * sizeof(int));
    p->workers = (FrameWorker*)calloc((size_t)p->n_workers, sizeof(FrameWorker));
    p->owner_mu = (pthread_mutex_t*)calloc((size_t)n_buffers, sizeof(pthread_mutex_t));
    p->owner_cv = (pthread_cond_t*)calloc((size_t)n_buffers, sizeof(pthread_cond_t));
    p->owner_waiting = (int*)calloc((size_t)n_buffers, sizeof(int));
    p->done = (int*)calloc((size_t)n_buffers, sizeof(int));
    p->published = (int*)malloc((size_t)n_buffers * sizeof(int));
    p->env_ms = (double*)calloc((size_t)n_envs, sizeof(double));
    p->state = (unsigned char*)calloc((size_t)n_envs, 1);
    p->buf_finished = (unsigned char*)calloc((size_t)n_buffers, 1);
    if (!p->starts || !p->counts || !p->home || !p->buffer_of || !p->workers
            || !p->owner_mu || !p->owner_cv || !p->owner_waiting || !p->done
            || !p->published || !p->env_ms || !p->state || !p->buf_finished) {
        free(caps); frame_pool_destroy(p); return -1;
    }
    memcpy(p->starts, starts, (size_t)n_buffers * sizeof(int));
    memcpy(p->counts, counts, (size_t)n_buffers * sizeof(int));
    for (buf = 0; buf < n_buffers; buf++) p->published[buf] = -1;
    for (buf = 0; buf < n_buffers; buf++) {
        q = counts[buf] / team;
        r = counts[buf] % team;
        local = 0;
        for (slot = 0; slot < team; slot++) {
            take = q + (slot < r ? 1 : 0);
            worker = frame_pool_worker(buf, slot, n_buffers, team);
            caps[worker] = take;
            for (env = 0; env < take; env++) {
                int id = starts[buf] + local;
                p->home[id] = worker;
                p->buffer_of[id] = buf;
                local++;
            }
        }
    }
    if (pthread_mutex_init(&p->steal_mu, NULL) != 0
            || pthread_mutex_init(&p->cancel_mu, NULL) != 0
            || pthread_cond_init(&p->cancel_cv, NULL) != 0) {
        free(caps); frame_pool_destroy(p); return -1;
    }
    p->mu_ready = 1;
    for (buf = 0; buf < n_buffers; buf++) {
        if (pthread_mutex_init(&p->owner_mu[buf], NULL) != 0
                || pthread_cond_init(&p->owner_cv[buf], NULL) != 0) {
            free(caps); frame_pool_destroy(p); return -1;
        }
        p->owners_ready = buf + 1;
    }
    for (worker = 0; worker < p->n_workers; worker++) {
        FrameWorker* w = &p->workers[worker];
        w->cap = caps[worker];
        if (w->cap > 0) {
            w->slots = (FrameSlot*)calloc((size_t)w->cap, sizeof(FrameSlot));
            if (w->slots == NULL) {
                free(caps); frame_pool_destroy(p); return -1;
            }
        }
        if (pthread_mutex_init(&w->mu, NULL) != 0 || pthread_cond_init(&w->cv, NULL) != 0) {
            free(w->slots);
            free(caps); frame_pool_destroy(p); return -1;
        }
        p->workers_ready = worker + 1;
    }
    free(caps);
    *out = p;
    return 0;
}

static inline int frame_pool_home(const FramePool* p, int env_id) {
    return p->home[env_id];
}

static inline int frame_pool_stopped(const FramePool* p) {
    return __atomic_load_n(&p->shutdown, __ATOMIC_ACQUIRE)
        || __atomic_load_n(&p->failed, __ATOMIC_ACQUIRE)
        || __atomic_load_n(&p->cancel, __ATOMIC_ACQUIRE);
}

static inline void frame_pool_note_task(FramePool* p, int env, int worker, FrameTask* out, int stolen) {
    __atomic_store_n(&p->state[env], 2, __ATOMIC_RELEASE);
    __atomic_fetch_add(&p->inflight, 1, __ATOMIC_ACQ_REL);
    __atomic_fetch_sub(&p->queued, 1, __ATOMIC_RELAXED);
    out->env_id = env;
    out->buffer = p->buffer_of[env];
    out->home = p->home[env];
    out->stolen = stolen;
    (void)worker;
}

static inline uint64_t frame_pool_pack(unsigned epoch, unsigned index) {
    return ((uint64_t)epoch << 32) | index;
}

/* Take the next home slot. No mutex: the cursor is an atomic epoch+index. */
static inline int frame_pool_take_index(FrameWorker* q, int* index_out) {
    for (;;) {
        uint64_t word = __atomic_load_n(&q->cursor, __ATOMIC_ACQUIRE);
        unsigned epoch = (unsigned)(word >> 32);
        unsigned index = (unsigned)word;
        int limit = __atomic_load_n(&q->n, __ATOMIC_ACQUIRE);
        if (epoch != __atomic_load_n(&q->epoch, __ATOMIC_ACQUIRE) || (int)index >= limit)
            return 0;
        uint64_t next = frame_pool_pack(epoch, index + 1);
        if (__atomic_compare_exchange_n(&q->cursor, &word, next, 0,
                __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            *index_out = (int)index;
            return 1;
        }
    }
}

/* Home slice only. The shared lock is not taken. */
static inline int frame_pool_claim_home(FramePool* p, int worker, FrameTask* out) {
    FrameWorker* q = &p->workers[worker];
    int index;
    if (q->cap == 0 || !frame_pool_take_index(q, &index)) return 0;
    out->frame = q->slots[index].frame;
    frame_pool_note_task(p, q->slots[index].env, worker, out, 0);
    return 1;
}

/* Oldest task still sitting on some other home queue. */
static inline int frame_pool_claim_steal(FramePool* p, int worker, FrameTask* out) {
    int w, best, env, frame;
    long long best_seq = 0;
    pthread_mutex_lock(&p->steal_mu);
    if (frame_pool_stopped(p)) {
        pthread_mutex_unlock(&p->steal_mu);
        return 0;
    }
    best = -1;
    for (w = 0; w < p->n_workers; w++) {
        FrameWorker* q;
        uint64_t word;
        unsigned index;
        int limit;
        if (w == worker) continue;
        q = &p->workers[w];
        word = __atomic_load_n(&q->cursor, __ATOMIC_ACQUIRE);
        index = (unsigned)word;
        limit = __atomic_load_n(&q->n, __ATOMIC_ACQUIRE);
        if ((int)index < limit) {
            long long seq = q->slots[index].seq;
            if (best < 0 || seq < best_seq) {
                best = w;
                best_seq = seq;
            }
        }
    }
    if (best < 0) {
        pthread_mutex_unlock(&p->steal_mu);
        return 0;
    }
    {
        FrameWorker* q = &p->workers[best];
        int index;
        if (!frame_pool_take_index(q, &index)) {
            pthread_mutex_unlock(&p->steal_mu);
            return 0;
        }
        env = q->slots[index].env;
        frame = q->slots[index].frame;
        frame_pool_note_task(p, env, worker, out, 1);
        out->frame = frame;
    }
    pthread_mutex_unlock(&p->steal_mu);
    __atomic_fetch_add(&p->steals, 1, __ATOMIC_RELAXED);
    return 1;
}

static inline int frame_pool_signal_waiter(FramePool* p, int worker) {
    FrameWorker* q = &p->workers[worker];
    int woke = 0;
    pthread_mutex_lock(&q->mu);
    if (q->waiting) {
        pthread_cond_signal(&q->cv);
        woke = 1;
        __atomic_fetch_add(&p->publish_wakes, 1, __ATOMIC_RELAXED);
    }
    pthread_mutex_unlock(&q->mu);
    return woke;
}

static inline int frame_pool_signal_owner(FramePool* p, int buffer) {
    int woke = 0;
    pthread_mutex_lock(&p->owner_mu[buffer]);
    if (p->owner_waiting[buffer]) {
        p->owner_waiting[buffer] = 0;
        pthread_cond_signal(&p->owner_cv[buffer]);
        woke = 1;
        __atomic_fetch_add(&p->publish_wakes, 1, __ATOMIC_RELAXED);
    }
    pthread_mutex_unlock(&p->owner_mu[buffer]);
    return woke;
}

static inline int frame_pool_is_home_worker(FramePool* p, int buffer, int worker) {
    int slot;
    for (slot = 0; slot < p->team; slot++) {
        if (frame_pool_worker(buffer, slot, p->n_buffers, p->team) == worker) return 1;
    }
    return 0;
}

static inline void frame_pool_wake_published(FramePool* p, int buffer, int budget) {
    int woke = 0, slot, w, buf;
    if (budget < 1) return;
    for (slot = 0; slot < p->team && woke < budget; slot++) {
        w = frame_pool_worker(buffer, slot, p->n_buffers, p->team);
        woke += frame_pool_signal_waiter(p, w);
    }
    for (w = 0; w < p->n_workers && woke < budget; w++) {
        if (frame_pool_is_home_worker(p, buffer, w)) continue;
        woke += frame_pool_signal_waiter(p, w);
    }
    for (buf = 0; buf < p->n_buffers && woke < budget; buf++) {
        woke += frame_pool_signal_owner(p, buf);
    }
}

static inline int frame_pool_publish(FramePool* p, int buffer, int frame) {
    int i, env, home, queued_now;
    if (p == NULL || buffer < 0 || buffer >= p->n_buffers) return -1;
    pthread_mutex_lock(&p->steal_mu);
    if (frame_pool_stopped(p)) {
        pthread_mutex_unlock(&p->steal_mu);
        return -1;
    }
    for (i = 0; i < p->counts[buffer]; i++) {
        env = p->starts[buffer] + i;
        if (__atomic_load_n(&p->state[env], __ATOMIC_ACQUIRE) != 0) {
            pthread_mutex_unlock(&p->steal_mu);
            return -1;
        }
    }
    for (i = 0; i < p->counts[buffer]; i++) {
        FrameWorker* q;
        env = p->starts[buffer] + i;
        int slot;
        home = p->home[env];
        q = &p->workers[home];
        slot = __atomic_load_n(&q->n, __ATOMIC_RELAXED);
        if (slot >= q->cap) {
            pthread_mutex_unlock(&p->steal_mu);
            return -1;
        }
        q->slots[slot].env = env;
        q->slots[slot].frame = frame;
        q->slots[slot].seq = p->clock++;
        __atomic_store_n(&p->state[env], 1, __ATOMIC_RELEASE);
        __atomic_store_n(&q->n, slot + 1, __ATOMIC_RELEASE);
        __atomic_fetch_add(&p->queued, 1, __ATOMIC_RELAXED);
    }
    __atomic_store_n(&p->published[buffer], frame, __ATOMIC_RELEASE);
    __atomic_fetch_add(&p->work_seq, 1, __ATOMIC_RELEASE);
    queued_now = __atomic_load_n(&p->queued, __ATOMIC_RELAXED);
    if (queued_now > p->peak_queued) p->peak_queued = queued_now;
    pthread_mutex_unlock(&p->steal_mu);
    frame_pool_wake_published(p, buffer, p->counts[buffer]);
    return 0;
}

static inline int frame_pool_try_claim(FramePool* p, int worker, FrameTask* out) {
    if (frame_pool_claim_home(p, worker, out)) return 1;
    return frame_pool_claim_steal(p, worker, out);
}

static inline void frame_pool_wait_inflight(FramePool* p) {
    pthread_mutex_lock(&p->cancel_mu);
    while (__atomic_load_n(&p->inflight, __ATOMIC_ACQUIRE) > 0)
        pthread_cond_wait(&p->cancel_cv, &p->cancel_mu);
    pthread_mutex_unlock(&p->cancel_mu);
}

static void (*frame_pool_before_sleep)(FramePool* p);

static inline void frame_pool_set_before_sleep(void (*hook)(FramePool* p)) {
    frame_pool_before_sleep = hook;
}

static inline void frame_pool_idle_wait(FramePool* p, int worker, long long seen) {
    FrameWorker* q = &p->workers[worker];
    pthread_mutex_lock(&q->mu);
    {
        uint64_t word = __atomic_load_n(&q->cursor, __ATOMIC_ACQUIRE);
        int index = (int)(unsigned)word;
        int limit = __atomic_load_n(&q->n, __ATOMIC_ACQUIRE);
        /* A publish after the failed steal bumps work_seq. Sleeping here
         * would miss that work when the wake budget was spent on the
         * publishing buffer's own workers. */
        if (index < limit || frame_pool_stopped(p)
                || __atomic_load_n(&p->work_seq, __ATOMIC_ACQUIRE) != seen) {
            pthread_mutex_unlock(&q->mu);
            return;
        }
    }
    q->waiting = 1;
    __atomic_fetch_add(&p->waiters, 1, __ATOMIC_RELAXED);
    __atomic_fetch_add(&p->waits, 1, __ATOMIC_RELAXED);
    pthread_cond_wait(&q->cv, &q->mu);
    q->waiting = 0;
    __atomic_fetch_sub(&p->waiters, 1, __ATOMIC_RELAXED);
    pthread_mutex_unlock(&q->mu);
}

/* 1: a task. 0: stop. An owner stops when its buffer's count is met. */
static inline int frame_pool_claim_wait(FramePool* p, int worker, int owner_buffer, FrameTask* out) {
    for (;;) {
        long long seen;
        if (frame_pool_stopped(p)) {
            frame_pool_wait_inflight(p);
            return 0;
        }
        if (owner_buffer >= 0) {
            int pub = __atomic_load_n(&p->published[owner_buffer], __ATOMIC_ACQUIRE);
            int done = __atomic_load_n(&p->done[owner_buffer], __ATOMIC_ACQUIRE);
            if (pub >= 0 && done == p->counts[owner_buffer]) return 0;
        }
        if (frame_pool_claim_home(p, worker, out)) return 1;
        seen = __atomic_load_n(&p->work_seq, __ATOMIC_ACQUIRE);
        if (frame_pool_claim_steal(p, worker, out)) return 1;
        if (frame_pool_stopped(p)) continue;
        if (owner_buffer >= 0) {
            pthread_mutex_lock(&p->owner_mu[owner_buffer]);
            if (frame_pool_stopped(p)
                    || __atomic_load_n(&p->work_seq, __ATOMIC_ACQUIRE) != seen
                    || (__atomic_load_n(&p->published[owner_buffer], __ATOMIC_ACQUIRE) >= 0
                        && __atomic_load_n(&p->done[owner_buffer], __ATOMIC_ACQUIRE)
                            == p->counts[owner_buffer])) {
                pthread_mutex_unlock(&p->owner_mu[owner_buffer]);
                continue;
            }
            p->owner_waiting[owner_buffer] = 1;
            while (p->owner_waiting[owner_buffer]
                    && !frame_pool_stopped(p)
                    && __atomic_load_n(&p->work_seq, __ATOMIC_ACQUIRE) == seen
                    && __atomic_load_n(&p->done[owner_buffer], __ATOMIC_ACQUIRE)
                        < p->counts[owner_buffer]) {
                __atomic_fetch_add(&p->waits, 1, __ATOMIC_RELAXED);
                pthread_cond_wait(&p->owner_cv[owner_buffer], &p->owner_mu[owner_buffer]);
            }
            p->owner_waiting[owner_buffer] = 0;
            pthread_mutex_unlock(&p->owner_mu[owner_buffer]);
            continue;
        }
        if (!__atomic_load_n(&p->horizon_open, __ATOMIC_ACQUIRE)
                && __atomic_load_n(&p->queued, __ATOMIC_ACQUIRE) == 0
                && __atomic_load_n(&p->inflight, __ATOMIC_ACQUIRE) == 0) {
            FrameWorker* q = &p->workers[worker];
            pthread_mutex_lock(&q->mu);
            q->waiting = 1;
            __atomic_fetch_add(&p->waiters, 1, __ATOMIC_RELAXED);
            while (!__atomic_load_n(&p->horizon_open, __ATOMIC_ACQUIRE)
                    && !__atomic_load_n(&p->shutdown, __ATOMIC_ACQUIRE)
                    && !__atomic_load_n(&p->failed, __ATOMIC_ACQUIRE)) {
                __atomic_fetch_add(&p->waits, 1, __ATOMIC_RELAXED);
                pthread_cond_wait(&q->cv, &q->mu);
            }
            q->waiting = 0;
            __atomic_fetch_sub(&p->waiters, 1, __ATOMIC_RELAXED);
            pthread_mutex_unlock(&q->mu);
            continue;
        }
        if (frame_pool_before_sleep != NULL) {
            void (*hook)(FramePool*) = frame_pool_before_sleep;
            frame_pool_before_sleep = NULL;
            hook(p);
        }
        if (__atomic_load_n(&p->work_seq, __ATOMIC_ACQUIRE) != seen) continue;
        frame_pool_idle_wait(p, worker, seen);
    }
}

static inline void frame_pool_complete(FramePool* p, int worker, int env, double step_ms) {
    int buffer, now, left;
    unsigned char was;
    if (env < 0 || env >= p->n_envs) return;
    was = __atomic_exchange_n(&p->state[env], 0, __ATOMIC_ACQ_REL);
    if (was != 2) return;
    p->env_ms[env] += step_ms;
    __atomic_fetch_add(&p->steps, 1, __ATOMIC_RELAXED);
    if (worker != p->home[env]) __atomic_fetch_add(&p->off_home, 1, __ATOMIC_RELAXED);
    left = __atomic_fetch_sub(&p->inflight, 1, __ATOMIC_ACQ_REL);
    buffer = p->buffer_of[env];
    now = __atomic_fetch_add(&p->done[buffer], 1, __ATOMIC_RELEASE) + 1;
    if (now == p->counts[buffer]) {
        pthread_mutex_lock(&p->owner_mu[buffer]);
        p->owner_waiting[buffer] = 0;
        pthread_cond_signal(&p->owner_cv[buffer]);
        pthread_mutex_unlock(&p->owner_mu[buffer]);
    }
    if (__atomic_load_n(&p->cancel, __ATOMIC_ACQUIRE) && left == 1) {
        pthread_mutex_lock(&p->cancel_mu);
        pthread_cond_broadcast(&p->cancel_cv);
        pthread_mutex_unlock(&p->cancel_mu);
    }
}

static inline int frame_pool_buffer_ready(FramePool* p, int buffer) {
    int pub = __atomic_load_n(&p->published[buffer], __ATOMIC_ACQUIRE);
    int done = __atomic_load_n(&p->done[buffer], __ATOMIC_ACQUIRE);
    return pub >= 0 && done == p->counts[buffer];
}

static inline void frame_pool_wait_buffer(FramePool* p, int buffer) {
    pthread_mutex_lock(&p->owner_mu[buffer]);
    while (!frame_pool_buffer_ready(p, buffer) && !frame_pool_stopped(p)) {
        p->owner_waiting[buffer] = 1;
        while (p->owner_waiting[buffer] && !frame_pool_buffer_ready(p, buffer)
                && !frame_pool_stopped(p))
            pthread_cond_wait(&p->owner_cv[buffer], &p->owner_mu[buffer]);
        p->owner_waiting[buffer] = 0;
    }
    pthread_mutex_unlock(&p->owner_mu[buffer]);
}

static inline void frame_pool_buffer_reset(FramePool* p, int buffer) {
    int slot;
    __atomic_store_n(&p->done[buffer], 0, __ATOMIC_RELAXED);
    __atomic_store_n(&p->published[buffer], -1, __ATOMIC_RELAXED);
    for (slot = 0; slot < p->team; slot++) {
        FrameWorker* q = &p->workers[frame_pool_worker(buffer, slot, p->n_buffers, p->team)];
        __atomic_store_n(&q->n, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&q->cursor, frame_pool_pack(
            __atomic_add_fetch(&q->epoch, 1, __ATOMIC_ACQ_REL), 0), __ATOMIC_RELEASE);
    }
}

static inline void frame_pool_wake_all(FramePool* p) {
    int w, buf;
    for (w = 0; w < p->n_workers; w++) {
        FrameWorker* q = &p->workers[w];
        pthread_mutex_lock(&q->mu);
        pthread_cond_signal(&q->cv);
        pthread_mutex_unlock(&q->mu);
    }
    for (buf = 0; buf < p->n_buffers; buf++) {
        pthread_mutex_lock(&p->owner_mu[buf]);
        p->owner_waiting[buf] = 0;
        pthread_cond_signal(&p->owner_cv[buf]);
        pthread_mutex_unlock(&p->owner_mu[buf]);
    }
    pthread_mutex_lock(&p->cancel_mu);
    pthread_cond_broadcast(&p->cancel_cv);
    pthread_mutex_unlock(&p->cancel_mu);
}

static inline void frame_pool_drop_queued(FramePool* p) {
    int w;
    for (w = 0; w < p->n_workers; w++) {
        FrameWorker* q = &p->workers[w];
        {
            uint64_t word = __atomic_load_n(&q->cursor, __ATOMIC_ACQUIRE);
            int index = (int)(unsigned)word;
            int limit = __atomic_load_n(&q->n, __ATOMIC_ACQUIRE);
            while (index < limit) {
                int env = q->slots[index].env;
                unsigned char queued = 1;
                if (__atomic_compare_exchange_n(&p->state[env], &queued, 0, 0,
                        __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
                    __atomic_fetch_sub(&p->queued, 1, __ATOMIC_RELAXED);
                index++;
            }
        }
        __atomic_store_n(&q->n, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&q->cursor, frame_pool_pack(
            __atomic_add_fetch(&q->epoch, 1, __ATOMIC_ACQ_REL), 0), __ATOMIC_RELEASE);
    }
}

static inline void frame_pool_buffer_finished(FramePool* p, int buffer) {
    int closed = 0;
    pthread_mutex_lock(&p->steal_mu);
    if (!p->buf_finished[buffer]) {
        p->buf_finished[buffer] = 1;
        p->buffers_finished++;
        if (p->buffers_finished == p->n_buffers) {
            __atomic_store_n(&p->horizon_open, 0, __ATOMIC_RELEASE);
            closed = 1;
        }
    }
    pthread_mutex_unlock(&p->steal_mu);
    if (closed) frame_pool_wake_all(p);
}

static inline int frame_pool_horizon_begin(FramePool* p) {
    int buf;
    pthread_mutex_lock(&p->steal_mu);
    if (__atomic_load_n(&p->shutdown, __ATOMIC_ACQUIRE)
            || __atomic_load_n(&p->failed, __ATOMIC_ACQUIRE)
            || __atomic_load_n(&p->horizon_open, __ATOMIC_ACQUIRE)) {
        pthread_mutex_unlock(&p->steal_mu);
        return -1;
    }
    __atomic_store_n(&p->horizon_open, 1, __ATOMIC_RELEASE);
    p->buffers_finished = 0;
    __atomic_store_n(&p->cancel, 0, __ATOMIC_RELEASE);
    for (buf = 0; buf < p->n_buffers; buf++) p->buf_finished[buf] = 0;
    pthread_mutex_unlock(&p->steal_mu);
    frame_pool_wake_all(p);
    return 0;
}

static inline void frame_pool_fail(FramePool* p) {
    pthread_mutex_lock(&p->steal_mu);
    __atomic_store_n(&p->failed, 1, __ATOMIC_RELEASE);
    __atomic_store_n(&p->cancel, 1, __ATOMIC_RELEASE);
    frame_pool_drop_queued(p);
    pthread_mutex_unlock(&p->steal_mu);
    frame_pool_wake_all(p);
}

static inline void frame_pool_shutdown(FramePool* p) {
    pthread_mutex_lock(&p->steal_mu);
    __atomic_store_n(&p->shutdown, 1, __ATOMIC_RELEASE);
    __atomic_store_n(&p->cancel, 1, __ATOMIC_RELEASE);
    frame_pool_drop_queued(p);
    pthread_mutex_unlock(&p->steal_mu);
    frame_pool_wake_all(p);
}

static inline int frame_pool_failed(FramePool* p) {
    return __atomic_load_n(&p->failed, __ATOMIC_ACQUIRE);
}

static inline int frame_pool_is_stopped(FramePool* p) {
    return frame_pool_stopped(p);
}

static inline double frame_pool_take_step_ms(FramePool* p, int buffer) {
    int i;
    double ms = 0;
    (void)__atomic_load_n(&p->done[buffer], __ATOMIC_ACQUIRE);
    for (i = 0; i < p->counts[buffer]; i++) {
        int env = p->starts[buffer] + i;
        ms += p->env_ms[env];
        p->env_ms[env] = 0;
    }
    return ms;
}

static inline void frame_pool_take_counts(FramePool* p, FramePoolDelta* d) {
    d->steals = __atomic_exchange_n(&p->steals, 0, __ATOMIC_RELAXED);
    d->steps = __atomic_exchange_n(&p->steps, 0, __ATOMIC_RELAXED);
    d->off_home = __atomic_exchange_n(&p->off_home, 0, __ATOMIC_RELAXED);
    d->waits = __atomic_exchange_n(&p->waits, 0, __ATOMIC_RELAXED);
    pthread_mutex_lock(&p->steal_mu);
    d->peak_queued = p->peak_queued;
    p->peak_queued = __atomic_load_n(&p->queued, __ATOMIC_RELAXED);
    pthread_mutex_unlock(&p->steal_mu);
}

static inline int frame_pool_queued(FramePool* p) {
    return __atomic_load_n(&p->queued, __ATOMIC_RELAXED);
}

static inline int frame_pool_waiters(FramePool* p) {
    return __atomic_load_n(&p->waiters, __ATOMIC_RELAXED);
}

static inline long long frame_pool_publish_wakes(FramePool* p) {
    return __atomic_load_n(&p->publish_wakes, __ATOMIC_RELAXED);
}

#endif
