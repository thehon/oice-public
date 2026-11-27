/* F5 Task 2 / F6 Task 3 / F7 Task 0: the CPU evaluation harness driver. Same
 * build pattern as env_measure.c -- compiled against the PufferLib env
 * header by tools/eval.py, not by engine/Makefile -- so it needs no GPU (D1).
 *
 * Two modes, both play --episodes matches and print one line per episode:
 *  - ladder (default): the policy under test against a fixed bot rung
 *    (--bot N). --seat {0,1} (default 0) picks which physical game index
 *    the policy occupies; the opponent bot always occupies the other one.
 *  - milestone-vs-milestone (--opponent-weights PATH): a checkpoint on each
 *    seat, tools/eval_match.py's driver. --seat 1 puts --weights on seat 1
 *    (Task 8.1r) so a search agent can play both seats; seat 0 is the
 *    default. eval_match.py still gets the other order by swapping the files.
 * No aggregation happens here; the caller reads these lines, computes
 * intervals and writes the report (Appendix B).
 *
 * PHASE7.md D7/Task 0: both agent slots are always wired to real buffers
 * now (num_agents is always 2 internally, even in ladder mode), and the
 * ladder's fixed bot is dispatched by this file directly (fice_bot_act),
 * not by env/ocean/fice/fice.h's own internal bot branch -- that branch
 * only ever fires when num_agents == 1, so with num_agents == 2 always it
 * is simply unreachable. This is what makes --seat possible without
 * touching the frozen env header: "the policy" and "the opponent" are just
 * two decision functions, each told which physical index it plays.
 *
 * Win/loss/margin (`outcome`, hp_diff, the printed perf column) are
 * corrected for --seat below, so they always describe the policy under
 * test. F7 Task 20: the five behavioural metrics follow env->policy_seat,
 * which this file sets from --seat, so at --seat 1 they describe the
 * policy too. mean_distance and episode_length are symmetric. Seat-1
 * reports written before Task 20 (engine/BOTS.md) still have those five
 * fields describing the opponent; they were not rewritten.
 */
#include <assert.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "fice.h"
#include "fice_policy.h"

typedef enum { POLICY_RANDOM, POLICY_BOT, POLICY_CHECKPOINT } PolicyKind;

/* Counted across one eval_main call. The self-test checks them. */
static int checkpoint_resets, opponent_resets;

/* Task 8.0 / 8.1. Set by the self-tests; a normal run leaves them off. */
static int check_damage_identity;
static int search_on;
/* Task 8.10b2. 0 is off. Times N decisions of the first episode and prints
 * mean, p50, p99 and max. No episode line. */
static int search_bench_n;
/* 14P.0c. A corpus path replays captured states. An integer keeps the timer. */
static const char *search_bench_path;
/* 14P.1a. Corpus replay stays 1 thread unless this flag says otherwise. */
static int search_bench_threads = 1;
/* Task 8.9. 0 is the oracle (8.1 copies the live present). P >= 1 rebuilds
 * the present from the delayed frame and P particles. honest_truth is the
 * debug switch that replays the opponent's real actions in that window. */
/* Task 8.10a2. Rebuild the delayed frame through the wire before 8.9's
 * catch-up. Own hist, the fill rule, particles, and the search stay 8.9's. */
/* Milestone agreement uses a second checkpoint. NULL means the ladder bot. */
static FicePolicy *honest_opp_policy;
static unsigned int honest_opp_rng;
/* Set by --batch-self-test. A normal run leaves it off. */
static int choice_log_on;
static int choice_log[8192];
static int choice_n;

static int eval_main(int argc, char **argv);

/* Task 8.1. One rollout Env plus the scratch the live Env's agent
 * pointers get rebound onto. The live Env is never this object. */
#include "../fice_search_impl.h"
#ifndef FICE_SEARCH_DECL_ONLY
#include "../fice_distil_impl.h"
#include "../fice_probe_impl.h"
#endif

static FiceSearch *fs;

static void fs_boot(void) {
    if (fs != NULL) return;
    fs = calloc(1, sizeof(*fs));
    if (fs == NULL) {
        fprintf(stderr, "search: out of memory\n");
        exit(1);
    }
    fs->threads = 1;
    fs->batched = 1;
    fs->latest = -1;
}

#define search_k (fs->k)
#define search_n (fs->n)
#define search_h (fs->h)
#define search_threads (fs->threads)
#define search_batched (fs->batched)
#define honest_p (fs->honest_p)
#define honest_truth (fs->truth)
#define honest_proto (fs->proto)
#define honest_proto_fail (fs->proto_fail)
#define honest_particles (fs->particles)

static void trace_episode_path(const char *path, int episode, char *out, size_t outlen) {
    const char *slash, *dot;
    if (episode <= 0) {
        snprintf(out, outlen, "%s", path);
        return;
    }
    slash = strrchr(path, '/');
    dot = strrchr(path, '.');
    if (dot != NULL && (slash == NULL || dot > slash))
        snprintf(out, outlen, "%.*s-%d%s", (int)(dot - path), path, episode, dot);
    else
        snprintf(out, outlen, "%s-%d", path, episode);
}

/* The decision frame is already in the trace: Java timing logs a frame
 * before the call that chooses its action. Stamp the chosen index on that
 * frame. A scripted bot is null. Negative means null. */
static int trace_write_search(FILE *trace, const FiceSearchDiag *d) {
    int i;
    if (fprintf(trace, ",\"_search\":{\"chosen_action\":%d,\"chosen_index\":%d,\"k\":%d,\"n\":%d,"
                "\"seed\":%u,\"lead\":%d,\"plain_action\":%d,\"candidate\":[",
                d->core.chosen_action, d->core.chosen_index, d->core.k, d->core.n, d->core.seed,
                d->core.lead, d->plain_action) < 0) return -1;
    for (i = 0; i < d->core.k; ++i)
        if (fprintf(trace, "%s%d", i ? "," : "", d->candidate[i]) < 0) return -1;
    if (fputs("],\"prior\":[", trace) == EOF) return -1;
    for (i = 0; i < d->core.k; ++i)
        if (fprintf(trace, "%s%.9g", i ? "," : "", (double)d->prior[i]) < 0) return -1;
    if (fputs("],\"q\":[", trace) == EOF) return -1;
    for (i = 0; i < d->core.k; ++i)
        if (fprintf(trace, "%s%.9g", i ? "," : "", (double)d->q[i]) < 0) return -1;
    if (fputs("]}", trace) == EOF) return -1;
    return 0;
}

static int trace_write_decision(FILE *trace, int p1, int p2, const FiceSearchDiag *sd) {
    int ch;
    if (fflush(trace) != 0) return -1;
    if (fseek(trace, -1, SEEK_END) != 0) return -1;
    ch = fgetc(trace);
    if (ch != '}') return -1;
    if (fseek(trace, -1, SEEK_CUR) != 0) return -1;
    if (fputc(',', trace) == EOF) return -1;
    if (fputs("\"_decision\":{\"P1\":", trace) == EOF) return -1;
    if (p1 < 0) {
        if (fputs("null", trace) == EOF) return -1;
    } else if (fprintf(trace, "%d", p1) < 0) return -1;
    if (fputs(",\"P2\":", trace) == EOF) return -1;
    if (p2 < 0) {
        if (fputs("null", trace) == EOF) return -1;
    } else if (fprintf(trace, "%d", p2) < 0) return -1;
    if (sd != NULL && trace_write_search(trace, sd) != 0) return -1;
    if (fputs("}}", trace) == EOF) return -1;
    return 0;
}

static int parse_search(const char *text) {
    int k, n, h;
    char extra;
    if (sscanf(text, "%d,%d,%d%c", &k, &n, &h, &extra) != 3) return -1;
    if (k < 1 || n < 1 || h < 0) return -1;
    search_k = k;
    search_n = n;
    search_h = h;
    search_on = 1;
    return 0;
}
static int round_reset_self_test(void);

static void set_up(Env *env, float *obs, float *action, float *reward, float *terminal,
                    unsigned char *mask, float *obs2, float *action2, float *reward2, float *terminal2,
                    unsigned char *mask2, const char *chars_dir, const char *c1, const char *c2,
                    unsigned int seed, int rounds, int round_frames, int delay, int action_repeat,
                    int mirror_spawn, int java_round_start) {
    FiceConfig config;
    char error[256];
    memset(env, 0, sizeof(*env));
    env->agents[0].observations = obs;
    env->agents[0].actions = action;
    env->agents[0].rewards = reward;
    env->agents[0].terminals = terminal;
    env->agents[0].action_mask = mask;
    env->agents[1].observations = obs2;
    env->agents[1].actions = action2;
    env->agents[1].rewards = reward2;
    env->agents[1].terminals = terminal2;
    env->agents[1].action_mask = mask2;
    env->num_agents = 2;
    env->num_bots = 0;
    env->bot_seat = -1;
    env->rounds = rounds;
    env->round_frames = round_frames;
    env->delay = delay;
    env->action_repeat = action_repeat;
    env->hp_shaping = 0.0f;
    env->rng = seed;
    env->mirror_spawn = mirror_spawn;
    env->java_round_start = java_round_start;
    if (fice_load_char(chars_dir, c1, &env->chars[0], error, (int)sizeof(error)) != 0) {
        fprintf(stderr, "char_p1=%s: %s\n", c1, error);
        exit(1);
    }
    if (fice_load_char(chars_dir, c2, &env->chars[1], error, (int)sizeof(error)) != 0) {
        fprintf(stderr, "char_p2=%s: %s\n", c2, error);
        exit(1);
    }
    fice_config_default(&config);
    config.rounds = env->rounds;
    config.round_frames = env->round_frames;
    fice_init(&env->game, &config, &env->chars[0], &env->chars[1]);
    /* Task 9.1b. The scratch is not inside Env, so a search rollout's
     * memcpy does not copy a second game. obs_width stays 0 here: the
     * projection is armed only when a loaded policy is spec 5. */
    fice_env_init_scratch(env);
    puf_reset(env);
}

/* The policy under test's own decision -- random/bot:N/checkpoint, as
 * before -- now told which physical index (seat) it plays. fice_env_view
 * and fice_bot_act are visible here because this whole file compiles as
 * one translation unit with the env header. checkpoint is NULL unless
 * kind == POLICY_CHECKPOINT. env->agents[seat]'s buffers and env->masks[seat]
 * already hold this decision's observation by the time main()'s loop calls
 * this on an action_repeat boundary (F5 review M1's fix -- same reason bots
 * read fice_env_view; fice_env_observations refreshes both indices every
 * tick regardless of seat). */
static int policy_action(PolicyKind kind, int policy_bot_id, FicePolicy *checkpoint, Env *env, int seat,
                          unsigned int *policy_rng) {
    const FiceFrame *view = fice_env_view(env);
    const float *obs = env->agents[seat].observations;
    const unsigned char *mask = env->masks[seat];
    if (kind == POLICY_CHECKPOINT) return fice_policy_act(checkpoint, obs, mask, policy_rng);
    if (kind == POLICY_RANDOM)
        return fice_bot_act_state(FICE_BOT_RANDOM, view, seat, mask, policy_rng,
                                  &env->bot_state[seat]);
    return fice_bot_act_state(policy_bot_id, view, seat, mask, policy_rng,
                               &env->bot_state[seat]);
}

/* The fixed opponent: a ladder bot_id (opponent_checkpoint == NULL), or
 * milestone mode's second checkpoint (opponent_checkpoint != NULL). rng is
 * &env->rng for a ladder bot -- matching exactly what env/ocean/fice/
 * fice.h's own internal bot dispatch used before this file took over
 * calling it directly, so --seat 0 (the default) reproduces every number
 * ever measured bit-for-bit -- or the caller's own independent
 * opponent_rng for a checkpoint (unchanged from F6 Task 1/M1). */
static int opponent_action(int opponent_bot_id, FicePolicy *opponent_checkpoint, Env *env, int seat,
                            unsigned int *rng) {
    const FiceFrame *view = fice_env_view(env);
    const float *obs = env->agents[seat].observations;
    const unsigned char *mask = env->masks[seat];
    if (opponent_checkpoint != NULL) return fice_policy_act(opponent_checkpoint, obs, mask, rng);
    return fice_bot_act_state(opponent_bot_id, view, seat, mask, rng,
                              &env->bot_state[seat]);
}

/* Task 4.1b. Entropy in nats of a masked categorical, and its top
 * probability. Checkpoint seats use the softmax from the act just taken.
 * Random is uniform over the legal mask. A bot is a point mass on the
 * action it issued. */
static void decision_stats(PolicyKind kind, FicePolicy *checkpoint, const unsigned char *mask,
                           int chosen, float *entropy, float *top) {
    float probs[FICE_NUM_MACROS];
    int i, legal = 0;
    float h = 0.0f, best = 0.0f;
    if (kind == POLICY_CHECKPOINT) {
        fice_policy_last_probs(checkpoint, probs);
    } else if (kind == POLICY_RANDOM) {
        for (i = 0; i < FICE_NUM_MACROS; ++i) if (mask[i]) legal++;
        for (i = 0; i < FICE_NUM_MACROS; ++i)
            probs[i] = (legal > 0 && mask[i]) ? 1.0f / (float)legal : 0.0f;
    } else {
        memset(probs, 0, sizeof(probs));
        if (chosen >= 0 && chosen < FICE_NUM_MACROS) probs[chosen] = 1.0f;
    }
    for (i = 0; i < FICE_NUM_MACROS; ++i) {
        if (probs[i] > 0.0f) h -= probs[i] * logf(probs[i]);
        if (probs[i] > best) best = probs[i];
    }
    *entropy = h;
    *top = best;
}

static int format_episode(char *buf, size_t cap, int episode, const Log *delta, int hp_diff, int hp_diff_sum,
                          float policy_perf, double decision_entropy, double decision_top,
                          int damage_taken, int damage_dealt, double search_ms) {
    /* F5 review M2: win_rate averaged over score0 in {0, 0.5, 1} cannot
     * distinguish "every episode was a draw" from "half won, half lost" --
     * both average 0.5. Print the outcome explicitly rather than making
     * the caller infer it from a float. hp_diff's sign is exactly what
     * decided policy_perf (both are computed from the policy's own seat,
     * F7 Task 0), so it agrees with policy_perf by construction. hp_diff is
     * the *final round's* margin only (PHASE6.md D3); hp_diff_sum is the
     * whole episode's, every round summed (PHASE7.md Task 2) -- the two
     * disagree whenever the match wasn't a rout in every round. */
    const char *outcome = hp_diff > 0 ? "W" : (hp_diff < 0 ? "L" : "D");
    /* Task 8.0 appends damage_taken and damage_dealt. Task 8.1 appends
     * search_ms. The columns before those two tasks stay in this order. */
    return snprintf(buf, cap, "%d %s %.6f %d %d %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f %d %d %.6f\n",
           episode, outcome, (double)policy_perf, hp_diff, hp_diff_sum, (double)delta->episode_length,
           (double)delta->entropy_in_range, (double)delta->attacks_into_block,
           (double)delta->mean_distance, (double)delta->fireballs_per_round,
           (double)delta->time_cornered, (double)delta->attacks_landed_per_round,
           decision_entropy, decision_top, damage_taken, damage_dealt, search_ms);
}

static void print_episode(int episode, const Log *delta, int hp_diff, int hp_diff_sum, float policy_perf,
                          double decision_entropy, double decision_top,
                          int damage_taken, int damage_dealt, double search_ms) {
    char line[512];
    format_episode(line, sizeof(line), episode, delta, hp_diff, hp_diff_sum, policy_perf, decision_entropy,
                   decision_top, damage_taken, damage_dealt, search_ms);
    fputs(line, stdout);
}

/* F5 review M3: env_eval.c's own actual rounds/round_frames/delay/
 * action_repeat/characters/seed/seat, printed once, so the caller's "setup"
 * describes this run instead of duplicating literals that could silently
 * drift out of sync with a CLI override here. */
static void print_header(int rounds, int round_frames, int delay, int action_repeat,
                          const char *c1, const char *c2, unsigned int seed, int seat,
                          const char *cadence) {
    char lead_txt[32] = "";
    char threat_txt[32] = "";
    /* L = 0 keeps the 8.10d header. A positive lead is part of the run id.
     * threat 0 keeps that header too. */
    if (fs->lead > 0) snprintf(lead_txt, sizeof(lead_txt), " lead %d", fs->lead);
    if (fs->threat_q > 0) snprintf(threat_txt, sizeof(threat_txt), " threat %d", fs->threat_q);
    if (search_on && honest_p > 0)
        printf("HEADER %d %d %d %d %s %s %u %d %s search %d %d %d threads %d honest %d%s%s%s\n",
               rounds, round_frames, delay, action_repeat, c1, c2, seed, seat, cadence,
               search_k, search_n, search_h, search_threads, honest_p,
               honest_proto ? " proto" : "", lead_txt, threat_txt);
    else if (search_on)
        printf("HEADER %d %d %d %d %s %s %u %d %s search %d %d %d threads %d%s%s\n",
               rounds, round_frames, delay, action_repeat, c1, c2, seed, seat, cadence,
               search_k, search_n, search_h, search_threads, lead_txt, threat_txt);
    else
        printf("HEADER %d %d %d %d %s %s %u %d %s search off\n",
               rounds, round_frames, delay, action_repeat, c1, c2, seed, seat, cadence);
}

static void usage(const char *program) {
    fprintf(stderr,
            "usage: %s --bot N --episodes N --seed N [--c1 X] [--c2 Y] [--chars DIR]\n"
            "       [--policy random|bot:N|checkpoint] [--weights PATH] [--seat {0,1}]\n"
            "       [--rounds N] [--round-frames N] [--delay N] [--action-repeat N]\n"
            "       [--mirror-spawn {0,1}] [--java-round-start {0,1}] [--read-scope round|match]\n"
            "       [--policy-cadence decision|frame]\n"
            "       [--cadence-mode repeat|cc] [--use-live-control 0|1] [--step-log PATH] [--step-log-rows 1]\n"
            "       (18.1c: a checkpoint seat takes cadence_mode and use_live_control from its sidecar; the flags set\n"
            "        a bot or random seat and the live-control flag. cc is refused with search, the guard, --trace.)\n"
            "       [--parallel-games N] [--trace PATH] [--trace-episodes N] [--trace-search 1] [--search K,N,H]\n"
            "       [--search-threads T] [--search-impl batched|scalar]\n"
            "       [--search-lead L] [--search-extend STEP,CAP] [--honest P] [--search-threat Q] [--print-rounds]\n"
            "       [--honest-truth] [--honest-proto]\n"
            "       [--guard-wrapper G1|G2 --guard-range-margin M --guard-log PATH]\n"
            "       [--search-bench N|CORPUS]\n"
            "       (default cadence is frame, the one training uses)\n"
            "F6 Task 3, milestone-vs-milestone (no --bot, no --seat; player 1 is a\n"
            "checkpoint too -- swap --weights/--opponent-weights for the other order):\n"
            "       %s --policy checkpoint --weights A.bin --opponent-weights B.bin\n"
            "       --episodes N --seed N [...]\n",
            program, program);
}

static int bench_cmp(const void *a, const void *b) {
    double x = *(const double *)a;
    double y = *(const double *)b;
    if (x < y) return -1;
    if (x > y) return 1;
    return 0;
}

/* Linear percentile, the same rank eval_bridge.percentile_ns uses. */
static double bench_pct(const double *v, int n, double p) {
    double rank, frac;
    int lo, hi;
    if (n <= 1) return n == 1 ? v[0] : 0.0;
    rank = (double)(n - 1) * p;
    lo = (int)floor(rank);
    hi = (int)ceil(rank);
    if (lo == hi) return v[lo];
    frac = rank - (double)lo;
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

static void print_search_bench(double *ms, int n) {
    double mean = 0.0;
    int i;
    if (n < 1) {
        printf("search_bench 0 mean 0 p50 0 p99 0 max 0\n");
        return;
    }
    for (i = 0; i < n; ++i) mean += ms[i];
    mean /= (double)n;
    qsort(ms, (size_t)n, sizeof(double), bench_cmp);
    printf("search_bench %d mean %.6f p50 %.6f p99 %.6f max %.6f\n",
           n, mean, bench_pct(ms, n, 0.50), bench_pct(ms, n, 0.99), ms[n - 1]);
#ifdef FICE_SEARCH_PROFILE
    search_profile_print(fs);
#endif
}

static int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int hex_decode(const char *text, unsigned char *out, int out_len) {
    int i;
    if (text == NULL) return -1;
    if ((int)strlen(text) != out_len * 2) return -1;
    for (i = 0; i < out_len; i++) {
        int hi = hex_nibble(text[i * 2]);
        int lo = hex_nibble(text[i * 2 + 1]);
        if (hi < 0 || lo < 0) return -1;
        out[i] = (unsigned char)((hi << 4) | lo);
    }
    return 0;
}

/* 14P.0c. One walk per captured game. Both budgets observe every
 * frame. begin and decide run only on the sampled decisions. Timings go
 * to stderr so the digested stdout is actions and sums only. */
typedef struct {
    int tick, own_key, action, key, phase, valid;
    int lead[2], target[2], ident[2];
    unsigned char mask[FICE_NUM_MACROS];
    unsigned char *wire;
} BenchFrame;

static double bench_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static int bench_read_frames(FILE *in, char *line, size_t cap, int nframes,
                             int wire_len, BenchFrame *frames) {
    int i;
    for (i = 0; i < nframes; i++) {
        char mask_text[96];
        char *wire_hex;
        int n;
        if (fgets(line, (int)cap, in) == NULL || strncmp(line, "F ", 2) != 0) return -1;
        n = sscanf(line, "F %d %d %d %d %d %d %d %d %d %d %d %d %95s",
                   &frames[i].tick, &frames[i].own_key, &frames[i].action, &frames[i].key,
                   &frames[i].phase, &frames[i].valid,
                   &frames[i].lead[0], &frames[i].lead[1],
                   &frames[i].target[0], &frames[i].target[1],
                   &frames[i].ident[0], &frames[i].ident[1], mask_text);
        if (n != 13) return -1;
        wire_hex = strrchr(line, ' ');
        if (wire_hex == NULL) return -1;
        wire_hex++;
        wire_hex[strcspn(wire_hex, "\r\n")] = '\0';
        frames[i].wire = malloc((size_t)wire_len);
        if (frames[i].wire == NULL) return -1;
        if (hex_decode(wire_hex, frames[i].wire, wire_len) != 0) return -1;
        memset(frames[i].mask, 0, sizeof(frames[i].mask));
        for (n = 0; n < FICE_NUM_MACROS && mask_text[n]; n++)
            frames[i].mask[n] = mask_text[n] == '1' ? 1 : 0;
    }
    return 0;
}

static int bench_walk(BenchFrame *frames, int nframes, int wire_len,
                      const char *weights, const char *chars, const char *c1, const char *c2,
                      int seat, int delay, int repeat, int rounds, int round_frames,
                      unsigned int seed, unsigned int policy_rng,
                      double *setup_ms, double *replay_ms, double *samples, int *nsamples,
                      int sample_cap) {
    static const int ks[2] = {3, 3};
    static const int ns[2] = {4, 4};
    static const int hs[2] = {16, 8};
    static const char *names[2] = {"full", "half"};
    FiceSearch *search[2] = {NULL, NULL};
    double began[2];
    int budget, i, active[2];
    double t0;
    began[0] = began[1] = 0.0;
    active[0] = active[1] = 0;
    t0 = bench_now_ms();
    for (budget = 0; budget < 2; budget++) {
        search[budget] = fice_search_create(weights, chars, c1, c2, seat,
                                             ks[budget], ns[budget], hs[budget], 4,
                                             search_bench_threads, seed);
        if (search[budget] == NULL
            || fice_search_set_clock(search[budget], delay, repeat) != 0
            || fice_search_factor_diag_enable(search[budget], 1) != 0) {
            fprintf(stderr, "search-bench: %s search did not build\n", names[budget]);
            fice_search_free(search[0]);
            fice_search_free(search[1]);
            return -1;
        }
        fice_search_set_match(search[budget], rounds, round_frames);
        fice_search_set_lead(search[budget], 1);
        fice_search_set_policy_rng(search[budget], policy_rng);
    }
    *setup_ms += bench_now_ms() - t0;
    for (i = 0; i < nframes; i++) {
        BenchFrame *frame = &frames[i];
        FiceCtrl ctrl;
        memset(&ctrl, 0, sizeof(ctrl));
        ctrl.action = frame->action;
        ctrl.key = (FiceKey)frame->key;
        ctrl.phase = frame->phase;
        ctrl.action_repeat = repeat;
        ctrl.valid = frame->valid != 0;
        for (budget = 0; budget < 2; budget++) {
            double mark = bench_now_ms();
            if (fice_search_observe(search[budget], frame->wire, wire_len,
                                    frame->own_key, &ctrl) != 0) {
                fprintf(stderr, "search-bench: observe failed at tick %d\n", frame->tick);
                fice_search_free(search[0]);
                fice_search_free(search[1]);
                return -1;
            }
            *replay_ms += bench_now_ms() - mark;
            if (frame->lead[budget]) {
                mark = bench_now_ms();
                if (fice_search_begin(search[budget]) != 0) {
                    fprintf(stderr, "search-bench: begin failed at tick %d\n", frame->tick);
                    fice_search_free(search[0]);
                    fice_search_free(search[1]);
                    return -1;
                }
                began[budget] += bench_now_ms() - mark;
                active[budget] = 1;
            }
            if (frame->target[budget]) {
                FiceSearchFactorDiag diag;
                int action = 0, ck, got;
                double decide;
                mark = bench_now_ms();
                action = fice_search_decide(search[budget], frame->mask, &action);
                decide = bench_now_ms() - mark;
                if (action < 0) {
                    fprintf(stderr, "search-bench: decide failed at tick %d\n", frame->tick);
                    fice_search_free(search[0]);
                    fice_search_free(search[1]);
                    return -1;
                }
                if (*nsamples < sample_cap)
                    samples[(*nsamples)++] = decide + (active[budget] ? began[budget] : 0.0);
                began[budget] = 0.0;
                active[budget] = 0;
                got = fice_search_factor_diag_get(search[budget], &diag, sizeof(diag));
                printf("{\"id\":%d,\"budget\":\"%s\",\"action\":%d,\"candidates\":[",
                       frame->ident[budget], names[budget], action);
                if (got == 0) {
                    for (ck = 0; ck < diag.k; ck++) {
                        if (ck) putchar(',');
                        printf("%d", diag.candidate[ck]);
                    }
                }
                printf("],\"sums\":[");
                if (got == 0) {
                    for (ck = 0; ck < diag.k; ck++) {
                        if (ck) putchar(',');
                        printf("%.6g", (double)diag.q[ck] * (double)diag.n);
                    }
                }
                printf("]}\n");
            }
        }
    }
    fice_search_free(search[0]);
    fice_search_free(search[1]);
    return 0;
}

static int search_bench_corpus(const char *path) {
    FILE *in = fopen(path, "r");
    char *line;
    const size_t cap = 1 << 20;
    int wire_len = fice_wire_size();
    double *samples = NULL;
    int nsamples = 0, sample_cap = 4096;
    double setup_ms = 0.0, replay_ms = 0.0;
    if (in == NULL) {
        fprintf(stderr, "search-bench: cannot read %s\n", path);
        return 1;
    }
    line = malloc(cap);
    samples = malloc((size_t)sample_cap * sizeof(*samples));
    if (line == NULL || samples == NULL) {
        free(line);
        free(samples);
        fclose(in);
        return 1;
    }
    while (fgets(line, (int)cap, in) != NULL) {
        int seat, delay, repeat, rounds, round_frames, nframes, i;
        unsigned int seed, policy_rng;
        char weights[512], chars[512], c1[32], c2[32];
        BenchFrame *frames = NULL;
        if (strncmp(line, "GAME ", 5) != 0) continue;
        if (sscanf(line, "GAME %d %d %d %d %d %u %u %d",
                   &seat, &delay, &repeat, &rounds, &round_frames, &seed, &policy_rng,
                   &nframes) != 8
            || nframes < 1
            || fgets(line, (int)cap, in) == NULL || sscanf(line, "WEIGHTS %511s", weights) != 1
            || fgets(line, (int)cap, in) == NULL || sscanf(line, "CHARS %511s", chars) != 1
            || fgets(line, (int)cap, in) == NULL || sscanf(line, "C1 %31s", c1) != 1
            || fgets(line, (int)cap, in) == NULL || sscanf(line, "C2 %31s", c2) != 1) {
            fprintf(stderr, "search-bench: bad GAME header\n");
            free(line);
            free(samples);
            fclose(in);
            return 1;
        }
        frames = calloc((size_t)nframes, sizeof(*frames));
        if (frames == NULL || bench_read_frames(in, line, cap, nframes, wire_len, frames) != 0
            || fgets(line, (int)cap, in) == NULL || strncmp(line, "END", 3) != 0) {
            fprintf(stderr, "search-bench: bad GAME frames\n");
            if (frames != NULL) {
                for (i = 0; i < nframes; i++) free(frames[i].wire);
                free(frames);
            }
            free(line);
            free(samples);
            fclose(in);
            return 1;
        }
        if (bench_walk(frames, nframes, wire_len, weights, chars, c1, c2, seat, delay, repeat,
                       rounds, round_frames, seed, policy_rng, &setup_ms, &replay_ms,
                       samples, &nsamples, sample_cap) != 0) {
            for (i = 0; i < nframes; i++) free(frames[i].wire);
            free(frames);
            free(line);
            free(samples);
            fclose(in);
            return 1;
        }
        for (i = 0; i < nframes; i++) free(frames[i].wire);
        free(frames);
    }
    if (nsamples > 1) qsort(samples, (size_t)nsamples, sizeof(*samples), bench_cmp);
    fprintf(stderr,
            "bench_timing decisions %d begin_decide_median_ms %.3f "
            "begin_decide_p99_ms %.3f replay_s %.3f setup_s %.3f\n",
            nsamples, bench_pct(samples, nsamples, 0.50), bench_pct(samples, nsamples, 0.99),
            replay_ms / 1000.0, setup_ms / 1000.0);
    free(line);
    free(samples);
    fclose(in);
    return 0;
}

/* Task 16.0b. One record per wrapped decision: what the policy (or search)
 * wanted, whether the guard overrode it, the key held, and the seat's engine
 * action on each of the next GUARD_FRAMES frames, so the scorer can tell what
 * a passed-through action resolved to. */
enum { GUARD_FRAMES = 6 };
typedef struct {
    int active, episode, tick, game_tick, intended, info, hold, control, n;
    int resolved[GUARD_FRAMES];
} GuardRec;

static void guard_flush(FILE *f, GuardRec *r) {
    int i;
    if (!r->active) return;
    fprintf(f, "{\"episode\":%d,\"tick\":%d,\"game_tick\":%d,\"intended\":%d,\"info\":%d,"
               "\"override\":%d,\"hold\":%d,\"control\":%d,\"resolved\":[",
            r->episode, r->tick, r->game_tick, r->intended, r->info,
            (r->info & FICE_GUARD_OVERRIDE) ? 1 : 0, r->hold, r->control);
    for (i = 0; i < r->n; i++) fprintf(f, "%s%d", i ? "," : "", r->resolved[i]);
    fprintf(f, "]}\n");
    r->active = 0;
}


/* ------------------------------------------------------------------ 18.4c
 * --parallel-games N. Plain checkpoint-versus-checkpoint or checkpoint-versus-C-bot cells only. --episodes games
 * are played as up to N concurrent matches stepped in lockstep: each step gathers every live game's decision rows
 * for a seat into one batched forward per network (fice_policy_forward_rows), then scatters the actions back. A
 * finished game's slot takes the next unplayed episode.
 *
 * A game is a pure function of (seed, episode index): its Env is a copy of the configured template, and its three
 * RNG streams (the env's, for a C bot; the policy's and the opponent's sampling streams) are seeded from
 * par_game_seed(seed, k). Episode 0 uses the run's seed exactly, so --episodes 1 prints the same line the
 * sequential path prints. The sequential path carries one RNG stream through all its episodes, so its episode k
 * depends on every draw before it; no lockstep schedule can reproduce that, and the sequential path is left as it
 * was. Output is printed in episode order, the same bytes whatever N is. */
typedef struct {
    Env env;
    float obs[2][FICE_OBS_SIZE];
    float act[2], rew[2], term[2];
    unsigned char mask[2][FICE_NUM_MACROS];
    int active, episode, decisions, round_n, tick_mark, pol_dec, opp_dec;
    unsigned int policy_rng, opp_rng;
    double ent_sum, top_sum;
    Log previous;
    int *hp0, *hp1, *len;
} ParSlot;

static unsigned int par_game_seed(unsigned int seed, int k) {
    unsigned int x;
    if (k == 0) return seed;
    x = seed ^ ((unsigned int)k * 0x9E3779B1u);
    x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16;
    return x;
}

static void par_stats(const float *probs, float *entropy, float *top) {
    float h = 0.0f, best = 0.0f;
    int i;
    for (i = 0; i < FICE_NUM_MACROS; ++i) {
        if (probs[i] > 0.0f) h -= probs[i] * logf(probs[i]);
        if (probs[i] > best) best = probs[i];
    }
    *entropy = h;
    *top = best;
}

static void par_start(ParSlot *g, int slot, const Env *tmpl, const float *t_obs, const float *t_obs2,
                      const unsigned char *t_mask, const unsigned char *t_mask2, float t_action, float t_action2,
                      unsigned int seed, int episode, FicePolicy *pol, FicePolicy *opp, int rounds,
                      int print_rounds) {
    FiceGame *scratch = g->env.proj_scratch;
    unsigned int gs = par_game_seed(seed, episode);
    int a;
    g->env = *tmpl;
    g->env.proj_scratch = scratch;
    memcpy(g->obs[0], t_obs, sizeof(g->obs[0]));
    memcpy(g->obs[1], t_obs2, sizeof(g->obs[1]));
    memcpy(g->mask[0], t_mask, sizeof(g->mask[0]));
    memcpy(g->mask[1], t_mask2, sizeof(g->mask[1]));
    g->act[0] = t_action; g->act[1] = t_action2;
    g->rew[0] = g->rew[1] = 0.0f; g->term[0] = g->term[1] = 0.0f;
    for (a = 0; a < 2; ++a) {
        g->env.agents[a].observations = g->obs[a];
        g->env.agents[a].actions = &g->act[a];
        g->env.agents[a].rewards = &g->rew[a];
        g->env.agents[a].terminals = &g->term[a];
        g->env.agents[a].action_mask = g->mask[a];
    }
    fice_env_init_scratch(&g->env);
    g->env.rng = gs;
    g->policy_rng = gs ^ UINT32_C(0x9E3779B9);
    g->opp_rng = gs ^ UINT32_C(0x85EBCA77);
    g->previous = g->env.log;
    g->tick_mark = g->env.tick;
    g->active = 1;
    g->episode = episode;
    g->decisions = 0;
    g->round_n = 0;
    g->ent_sum = g->top_sum = 0.0;
    if (print_rounds && g->hp0 == NULL) {
        g->hp0 = calloc((size_t)rounds, sizeof(int));
        g->hp1 = calloc((size_t)rounds, sizeof(int));
        g->len = calloc((size_t)rounds, sizeof(int));
    }
    fice_policy_row_reset(pol, slot);
    if (opp != NULL) fice_policy_row_reset(opp, slot);
}

/* The episode's output: the line, then the ROUNDS line under --print-rounds. NULL on an inconsistency. */
static char *par_finish(ParSlot *g, int seat, int rounds, int print_rounds) {
    Env *env = &g->env;
    const int opponent_seat = 1 - seat;
    Log delta;
    float raw_perf, policy_perf;
    int hp_diff, hp_diff_sum, damage_taken, damage_dealt;
    char *out = malloc(512 + (size_t)rounds * 40 + 64);
    size_t n;
    if (out == NULL) return NULL;
    delta.episode_length = env->log.episode_length - g->previous.episode_length;
    delta.entropy_in_range = env->log.entropy_in_range - g->previous.entropy_in_range;
    delta.attacks_into_block = env->log.attacks_into_block - g->previous.attacks_into_block;
    delta.mean_distance = env->log.mean_distance - g->previous.mean_distance;
    delta.fireballs_per_round = env->log.fireballs_per_round - g->previous.fireballs_per_round;
    delta.time_cornered = env->log.time_cornered - g->previous.time_cornered;
    delta.attacks_landed_per_round = env->log.attacks_landed_per_round - g->previous.attacks_landed_per_round;
    raw_perf = env->log.perf - g->previous.perf;
    policy_perf = seat == 0 ? raw_perf : 1.0f - raw_perf;
    hp_diff = env->last_hp[seat] - env->last_hp[opponent_seat];
    hp_diff_sum = (int)(seat == 0 ? env->last_hp_diff_sum : -env->last_hp_diff_sum);
    damage_taken = (int)env->last_hp_lost_sum[seat];
    damage_dealt = (int)env->last_hp_lost_sum[opponent_seat];
    if (check_damage_identity && damage_dealt - damage_taken != hp_diff_sum) {
        fprintf(stderr, "damage identity failed episode %d seat %d dealt %d taken %d hp_diff_sum %d\n",
                g->episode, seat, damage_dealt, damage_taken, hp_diff_sum);
        free(out);
        return NULL;
    }
    n = (size_t)format_episode(out, 512, g->episode, &delta, hp_diff, hp_diff_sum, policy_perf,
                               g->decisions > 0 ? g->ent_sum / g->decisions : 0.0,
                               g->decisions > 0 ? g->top_sum / g->decisions : 0.0, damage_taken, damage_dealt, 0.0);
    if (print_rounds) {
        int r, margin = 0;
        if (g->round_n != rounds) {
            fprintf(stderr, "print-rounds: episode %d has %d rounds, expected %d\n", g->episode, g->round_n, rounds);
            free(out);
            return NULL;
        }
        for (r = 0; r < g->round_n; r++) margin += g->hp0[r] - g->hp1[r];
        if ((seat == 0 ? margin : -margin) != hp_diff_sum) {
            fprintf(stderr, "print-rounds: episode %d margin %d hp_diff_sum %d seat %d\n",
                    g->episode, margin, hp_diff_sum, seat);
            free(out);
            return NULL;
        }
        n += (size_t)sprintf(out + n, "ROUNDS");
        for (r = 0; r < g->round_n; r++) n += (size_t)sprintf(out + n, " %d %d %d", g->hp0[r], g->hp1[r], g->len[r]);
        n += (size_t)sprintf(out + n, "\n");
    }
    return out;
}

static int par_run(Env *tmpl, float *obs, float *obs2, unsigned char *mask, unsigned char *mask2, float action,
                   float action2, const char *weights, const char *opponent_weights, int bot, int seat,
                   int episodes, int games, unsigned int seed, int rounds, int frame_cadence, int print_rounds) {
    const int opponent_seat = 1 - seat;
    const int milestone = opponent_weights != NULL;
    char err[256];
    FicePolicy *pol, *opp = NULL;
    ParSlot *slots;
    char **lines;
    const float **prow, **orow;
    int n = games < episodes ? games : episodes;
    int next = 0, printed = 0, s, status = 1;
    pol = fice_policy_load_batch(weights, n, err, (int)sizeof(err));
    if (pol == NULL) { fprintf(stderr, "%s\n", err); return 1; }
    if (milestone) {
        opp = fice_policy_load_batch(opponent_weights, n, err, (int)sizeof(err));
        if (opp == NULL) { fprintf(stderr, "%s\n", err); fice_policy_free(pol); return 1; }
    }
    slots = calloc((size_t)n, sizeof(*slots));
    lines = calloc((size_t)episodes, sizeof(*lines));
    prow = calloc((size_t)n, sizeof(*prow));
    orow = calloc((size_t)n, sizeof(*orow));
    if (slots == NULL || lines == NULL || prow == NULL || orow == NULL) {
        fprintf(stderr, "parallel-games: out of memory\n");
        goto done;
    }
    for (;;) {
        int live = 0;
        for (s = 0; s < n; ++s)
            if (!slots[s].active && next < episodes)
                par_start(&slots[s], s, tmpl, obs, obs2, mask, mask2, action, action2, seed, next++, pol, opp,
                          rounds, print_rounds);
        for (s = 0; s < n; ++s) {
            ParSlot *g = &slots[s];
            prow[s] = orow[s] = NULL;
            if (!g->active) continue;
            live++;
            g->pol_dec = fice_env_decides(&g->env, seat);
            g->opp_dec = fice_env_decides(&g->env, opponent_seat);
            /* A frame a recurrent net must still see (frame cadence) is a forward without an action. */
            if (g->pol_dec || (frame_cadence && fice_policy_recurrent(pol))) prow[s] = g->env.agents[seat].observations;
            if (milestone && (g->opp_dec || (frame_cadence && fice_policy_recurrent(opp))))
                orow[s] = g->env.agents[opponent_seat].observations;
        }
        if (live == 0) break;
        fice_policy_forward_rows(pol, prow, n);
        if (milestone) fice_policy_forward_rows(opp, orow, n);
        for (s = 0; s < n; ++s) {
            ParSlot *g = &slots[s];
            Env *env = &g->env;
            if (!g->active) continue;
            if (g->pol_dec || g->opp_dec) {
                int policy_choice = seat == 0 ? (int)g->act[0] : (int)g->act[1];
                int opponent_choice;
                if (g->pol_dec) {
                    float probs[FICE_NUM_MACROS], ent, top;
                    policy_choice = fice_policy_row_act(pol, s, env->masks[seat], &g->policy_rng);
                    fice_policy_row_probs(pol, s, probs);
                    par_stats(probs, &ent, &top);
                    g->ent_sum += (double)ent;
                    g->top_sum += (double)top;
                    g->decisions++;
                }
                opponent_choice = !g->opp_dec ? (seat == 0 ? (int)g->act[1] : (int)g->act[0])
                    : milestone ? fice_policy_row_act(opp, s, env->masks[opponent_seat], &g->opp_rng)
                    : opponent_action(bot, NULL, env, opponent_seat, &env->rng);
                if (seat == 0) { g->act[0] = (float)policy_choice; g->act[1] = (float)opponent_choice; }
                else { g->act[1] = (float)policy_choice; g->act[0] = (float)opponent_choice; }
            }
            puf_step(env);
            if (print_rounds && (env->boundary_reached || env->round_boundary_reached)) {
                int length;
                if (g->round_n >= rounds) {
                    fprintf(stderr, "print-rounds: episode %d exceeded %d rounds\n", g->episode, rounds);
                    goto done;
                }
                if (env->boundary_reached) {
                    int so_far = 0, r;
                    int episode_frames = (int)(env->log.episode_length - g->previous.episode_length);
                    for (r = 0; r < g->round_n; r++) so_far += g->len[r];
                    length = episode_frames - so_far;
                } else {
                    length = env->tick - g->tick_mark;
                    g->tick_mark = env->tick;
                }
                if (length < 0) {
                    fprintf(stderr, "print-rounds: episode %d round %d length %d\n", g->episode, g->round_n, length);
                    goto done;
                }
                g->hp0[g->round_n] = env->round_end_hp[0];
                g->hp1[g->round_n] = env->round_end_hp[1];
                g->len[g->round_n] = length;
                g->round_n++;
            }
            if (env->round_boundary_reached) {
                fice_policy_row_reset(pol, s);
                if (opp != NULL) fice_policy_row_reset(opp, s);
            }
            if (env->boundary_reached) {
                lines[g->episode] = par_finish(g, seat, rounds, print_rounds);
                if (lines[g->episode] == NULL) goto done;
                g->active = 0;
            }
        }
        while (printed < episodes && lines[printed] != NULL) {
            fputs(lines[printed], stdout);
            free(lines[printed]);
            lines[printed++] = NULL;
        }
    }
    status = printed == episodes ? 0 : 1;
done:
    if (slots != NULL) {
        for (s = 0; s < n; ++s) {
            free(slots[s].hp0);
            free(slots[s].hp1);
            free(slots[s].len);
            free(slots[s].env.proj_scratch);
        }
    }
    if (lines != NULL) for (s = 0; s < episodes; ++s) free(lines[s]);
    free(slots); free(lines); free(prow); free(orow);
    fice_policy_free(pol);
    fice_policy_free(opp);
    return status;
}

static int eval_main(int argc, char **argv) {
    int bot = -1, episodes = -1, seat = 0;
    int parallel_games = -1;  /* 18.4c: -1 absent (the sequential path), else the number of lockstep games */
    /* A previous eval_main may have turned search on. This call's argv
     * is the only source. */
    search_on = 0;
    search_bench_n = 0;
    search_bench_path = NULL;
    search_bench_threads = 1;
    search_threads = 1;
    fs->lead = 0;
    fs->lead_inline = 0;
    fs->project_n = 0;
    fs->snap_at = NULL;
    fs->snap_dec = NULL;
    fs->lead_have = 0;
    fs->lead_skip = 0;
    fs->lead_collects = 0;
    fs->lead_waits = 0;
    fs->lead_fallbacks = 0;
    fs->lead_wait_ms_sum = 0.0;
    fs->lead_wait_ms_max = 0.0;
    fs->roll_self = NULL;
    fs->roll_opp = NULL;
    fs->rollout = NULL;
    search_batched = 1;
    honest_p = 0;
    fs->threat_q = 0;
    fs->threat_fired = 0;
    fs->threat_none = 0;
    memset(fs->threat_by_action, 0, sizeof(fs->threat_by_action));
    honest_truth = 0;
    honest_proto = 0;
    honest_proto_fail = 0;
    honest_clear(fs);
    unsigned int seed = 1U;
    const char *c1 = "ZEN", *c2 = "ZEN", *chars_dir = "third_party/FightingICE7.1/data/characters";
    const char *policy_arg = "random", *weights = NULL, *opponent_weights = NULL;
    const char *trace_path = NULL;
    int trace_episodes = 1;
    int trace_search = 0;  /* 15.3a.2b: write each searched decision's diagnostic into the trace */
    int rounds = 3, round_frames = 3600, delay = FICE_DELAY, action_repeat = 4, mirror_spawn = 0;
    int java_round_start = 1;
    int read_scope_round = 0;  /* 17.4b1: --read-scope round resets the v8 block at each round boundary */
    int cadence_override = -1;  /* 18.1c: --cadence-mode for a bot or random seat, -1 absent */
    int live_override = -1;     /* 18.1c: --use-live-control */
    const char *step_log_path = NULL;
    FILE *step_log = NULL;
    int step_log_rows = 0;  /* 18.2a: --step-log-rows 1 adds each seat's wire record and observation row */
    long step_no = 0;
    int search_lead = 0;
    int print_rounds = 0;
    int extend_step = 0, extend_cap = 0, extend_serial = 0, extend_unbatched = 0;
    int search_guard = 0, search_crn = 0;  /* 16.5 */
    double search_deadline = 0.0;  /* 16.8, ms; 0 is off */
    int search_timing = 0;         /* 16.8: the per-decision buckets, for the cost report */
    int search_dfb = 0;            /* 16.9 */
    float dfb_p[96];
    memset(dfb_p, 0, sizeof(dfb_p));
    int search_threat = 0;
    int search_threat_set = 0;
    int guard_mode = FICE_GUARD_OFF, guard_margin = 0, guard_logging = 0;
    const char *guard_log_path = NULL;
    FILE *guard_log = NULL;
    GuardRec grec[2];
    int gd_intended = 0;
    const char *cadence = "frame";
    PolicyKind kind = POLICY_RANDOM;
    int policy_bot_id = FICE_BOT_RANDOM;
    Env env;
    float obs[FICE_OBS_SIZE] = {0}, action = 0.0f, reward = 0.0f, terminal = 0.0f;
    unsigned char mask[FICE_NUM_MACROS] = {0};
    float obs2[FICE_OBS_SIZE] = {0}, action2 = 0.0f, reward2 = 0.0f, terminal2 = 0.0f;
    unsigned char mask2[FICE_NUM_MACROS] = {0};
    Log previous;
    unsigned int policy_rng, opponent_rng;
    int milestone;
    int opponent_seat;

    for (int i = 1; i < argc; i += 2) {
        /* Task 8.6b. A bare flag in last position used to die here, before
         * the flag's own "no following value" check could accept it. */
        int bare = strcmp(argv[i], "--honest-truth") == 0 || strcmp(argv[i], "--honest-proto") == 0
            || strcmp(argv[i], "--search-lead-inline") == 0
            || strcmp(argv[i], "--print-rounds") == 0
            || strcmp(argv[i], "--search-extend-serial") == 0
            || strcmp(argv[i], "--search-extend-unbatched") == 0;
        if (!bare && i + 1 >= argc) { usage(argv[0]); return 2; }
        if (strcmp(argv[i], "--bot") == 0) bot = atoi(argv[i + 1]);
        else if (strcmp(argv[i], "--episodes") == 0) episodes = atoi(argv[i + 1]);
        else if (strcmp(argv[i], "--parallel-games") == 0) parallel_games = atoi(argv[i + 1]);
        else if (strcmp(argv[i], "--seed") == 0) seed = (unsigned int)strtoul(argv[i + 1], NULL, 10);
        else if (strcmp(argv[i], "--c1") == 0) c1 = argv[i + 1];
        else if (strcmp(argv[i], "--c2") == 0) c2 = argv[i + 1];
        else if (strcmp(argv[i], "--chars") == 0) chars_dir = argv[i + 1];
        else if (strcmp(argv[i], "--policy") == 0) policy_arg = argv[i + 1];
        else if (strcmp(argv[i], "--weights") == 0) weights = argv[i + 1];
        else if (strcmp(argv[i], "--opponent-weights") == 0) opponent_weights = argv[i + 1];
        else if (strcmp(argv[i], "--rounds") == 0) rounds = atoi(argv[i + 1]);
        else if (strcmp(argv[i], "--round-frames") == 0) round_frames = atoi(argv[i + 1]);
        else if (strcmp(argv[i], "--delay") == 0) delay = atoi(argv[i + 1]);
        else if (strcmp(argv[i], "--action-repeat") == 0) action_repeat = atoi(argv[i + 1]);
        else if (strcmp(argv[i], "--seat") == 0) seat = atoi(argv[i + 1]);
        else if (strcmp(argv[i], "--mirror-spawn") == 0) mirror_spawn = atoi(argv[i + 1]);
        else if (strcmp(argv[i], "--read-scope") == 0) {
            if (strcmp(argv[i + 1], "round") == 0) read_scope_round = 1;
            else if (strcmp(argv[i + 1], "match") == 0) read_scope_round = 0;
            else { fprintf(stderr, "--read-scope must be round or match\n"); return 2; }
        }
        else if (strcmp(argv[i], "--java-round-start") == 0) {
            java_round_start = atoi(argv[i + 1]);
            if (java_round_start != 0 && java_round_start != 1) {
                fprintf(stderr, "--java-round-start needs 0 or 1\n");
                return 2;
            }
        }
        else if (strcmp(argv[i], "--policy-cadence") == 0) cadence = argv[i + 1];
        else if (strcmp(argv[i], "--cadence-mode") == 0) {
            if (strcmp(argv[i + 1], "repeat") == 0) cadence_override = 0;
            else if (strcmp(argv[i + 1], "cc") == 0) cadence_override = 1;
            else { fprintf(stderr, "--cadence-mode must be repeat or cc\n"); return 2; }
        }
        else if (strcmp(argv[i], "--use-live-control") == 0) {
            if (strcmp(argv[i + 1], "0") != 0 && strcmp(argv[i + 1], "1") != 0) {
                fprintf(stderr, "--use-live-control must be 0 or 1\n");
                return 2;
            }
            live_override = atoi(argv[i + 1]);
        }
        else if (strcmp(argv[i], "--step-log") == 0) step_log_path = argv[i + 1];
        else if (strcmp(argv[i], "--step-log-rows") == 0) step_log_rows = atoi(argv[i + 1]);
        else if (strcmp(argv[i], "--trace") == 0) trace_path = argv[i + 1];
        else if (strcmp(argv[i], "--trace-episodes") == 0) trace_episodes = atoi(argv[i + 1]);
        else if (strcmp(argv[i], "--trace-search") == 0) trace_search = atoi(argv[i + 1]);
        else if (strcmp(argv[i], "--search") == 0) {
            if (parse_search(argv[i + 1]) != 0) {
                fprintf(stderr, "--search needs K,N,H with K >= 1, N >= 1, H >= 0\n");
                return 2;
            }
        }
        else if (strcmp(argv[i], "--search-lead") == 0) {
            search_lead = atoi(argv[i + 1]);
            if (search_lead < 0) {
                fprintf(stderr, "--search-lead needs an integer >= 0\n");
                return 2;
            }
        }
        else if (strcmp(argv[i], "--guard-wrapper") == 0) {
            /* G0 is the wrapper off, with the mismatch log on: the baseline
             * the other arms' mismatch rates are read against. */
            if (strcmp(argv[i + 1], "G0") == 0) { guard_mode = FICE_GUARD_OFF; guard_logging = 1; }
            else if (strcmp(argv[i + 1], "G1") == 0) { guard_mode = FICE_GUARD_G1; guard_logging = 1; }
            else if (strcmp(argv[i + 1], "G2") == 0) { guard_mode = FICE_GUARD_G2; guard_logging = 1; }
            else { fprintf(stderr, "--guard-wrapper must be G0, G1 or G2\n"); return 2; }
        }
        else if (strcmp(argv[i], "--guard-range-margin") == 0) guard_margin = atoi(argv[i + 1]);
        else if (strcmp(argv[i], "--guard-log") == 0) guard_log_path = argv[i + 1];
        else if (strcmp(argv[i], "--search-extend") == 0) {
            if (sscanf(argv[i + 1], "%d,%d", &extend_step, &extend_cap) != 2
                || extend_step < 1 || extend_cap < 1) {
                fprintf(stderr, "--search-extend needs STEP,CAP with STEP >= 1 and CAP >= 1\n");
                return 2;
            }
        }
        else if (strcmp(argv[i], "--search-guard") == 0) {
            search_guard = atoi(argv[i + 1]);
            if (search_guard != 0 && search_guard != 1) { fprintf(stderr, "--search-guard is 0 or 1\n"); return 2; }
        }
        else if (strcmp(argv[i], "--search-deadline-ms") == 0) {
            search_deadline = atof(argv[i + 1]);
            if (!(search_deadline >= 0.0) || search_deadline > 1000.0) {
                fprintf(stderr, "--search-deadline-ms is 0 to 1000\n");
                return 2;
            }
        }
        else if (strcmp(argv[i], "--search-dfb") == 0) {
            search_dfb = atoi(argv[i + 1]);
            if (search_dfb != 0 && search_dfb != 1) { fprintf(stderr, "--search-dfb is 0 or 1\n"); return 2; }
        }
        else if (strcmp(argv[i], "--dfb-table") == 0) {
            FILE *table = fopen(argv[i + 1], "r");
            int k;
            if (table == NULL) { fprintf(stderr, "--dfb-table: cannot open %s\n", argv[i + 1]); return 2; }
            for (k = 0; k < 96; ++k)
                if (fscanf(table, "%f", &dfb_p[k]) != 1) {
                    fprintf(stderr, "--dfb-table needs 96 numbers\n");
                    return 2;
                }
            fclose(table);
        }
        else if (strcmp(argv[i], "--search-timing") == 0) {
            search_timing = atoi(argv[i + 1]);
            if (search_timing != 0 && search_timing != 1) { fprintf(stderr, "--search-timing is 0 or 1\n"); return 2; }
        }
        else if (strcmp(argv[i], "--search-crn") == 0) {
            search_crn = atoi(argv[i + 1]);
            if (search_crn != 0 && search_crn != 1) { fprintf(stderr, "--search-crn is 0 or 1\n"); return 2; }
        }
        else if (strcmp(argv[i], "--search-lead-inline") == 0) {
            fs->lead_inline = 1;
            if (i + 1 >= argc || argv[i + 1][0] == '-') i -= 1;
        }
        else if (strcmp(argv[i], "--print-rounds") == 0) {
            print_rounds = 1;
            if (i + 1 >= argc || argv[i + 1][0] == '-') i -= 1;
        }
        else if (strcmp(argv[i], "--search-extend-unbatched") == 0) {
            extend_unbatched = 1;
            if (i + 1 >= argc || argv[i + 1][0] == '-') i -= 1;
        }
        else if (strcmp(argv[i], "--search-extend-serial") == 0) {
            extend_serial = 1;
            if (i + 1 >= argc || argv[i + 1][0] == '-') i -= 1;
        }
        else if (strcmp(argv[i], "--search-threads") == 0) {
            search_threads = atoi(argv[i + 1]);
            if (search_threads < 1) {
                fprintf(stderr, "--search-threads needs an integer >= 1\n");
                return 2;
            }
        }
        else if (strcmp(argv[i], "--search-bench") == 0) {
            const char *arg = argv[i + 1];
            int numeric = arg[0] != '\0';
            const char *cursor;
            for (cursor = arg; *cursor != '\0'; cursor++) {
                if (*cursor < '0' || *cursor > '9') numeric = 0;
            }
            if (numeric) {
                search_bench_n = atoi(arg);
                if (search_bench_n < 1) {
                    fprintf(stderr, "--search-bench needs an integer >= 1\n");
                    return 2;
                }
            } else {
                search_bench_path = arg;
            }
        }
        else if (strcmp(argv[i], "--search-bench-threads") == 0) {
            search_bench_threads = atoi(argv[i + 1]);
            if (search_bench_threads < 1) {
                fprintf(stderr, "--search-bench-threads needs an integer >= 1\n");
                return 2;
            }
        }
        else if (strcmp(argv[i], "--search-impl") == 0) {
            if (strcmp(argv[i + 1], "batched") == 0) search_batched = 1;
            else if (strcmp(argv[i + 1], "scalar") == 0) search_batched = 0;
            else {
                fprintf(stderr, "--search-impl must be batched or scalar\n");
                return 2;
            }
        }
        else if (strcmp(argv[i], "--honest") == 0) {
            honest_p = atoi(argv[i + 1]);
            if (honest_p < 1) {
                fprintf(stderr, "--honest needs an integer >= 1\n");
                return 2;
            }
        }
        else if (strcmp(argv[i], "--search-threat") == 0) {
            search_threat = atoi(argv[i + 1]);
            search_threat_set = 1;
        }
        else if (strcmp(argv[i], "--honest-truth") == 0) {
            honest_truth = 1;
            /* A bare flag. A following token that is not an option is
             * consumed too, so `--honest-truth 1` also works. */
            if (i + 1 >= argc || argv[i + 1][0] == '-') i -= 1;
        }
        else if (strcmp(argv[i], "--honest-proto") == 0) {
            honest_proto = 1;
            if (i + 1 >= argc || argv[i + 1][0] == '-') i -= 1;
        }
        else { usage(argv[0]); return 2; }
    }
    if (search_bench_path != NULL) return search_bench_corpus(search_bench_path);
    milestone = opponent_weights != NULL;
    if (!milestone && (bot < 0 || bot >= FICE_NUM_BOTS)) { usage(argv[0]); return 2; }
    if (milestone && bot >= 0) {
        fprintf(stderr, "--bot and --opponent-weights are mutually exclusive\n");
        return 2;
    }
    if (episodes < 1) { usage(argv[0]); return 2; }
    if (delay < 0 || delay > FICE_DELAY_MAX) {
        fprintf(stderr, "--delay %d exceeds FICE_DELAY_MAX (%d)\n", delay, FICE_DELAY_MAX);
        return 2;
    }
    if (rounds < 1 || round_frames < 1 || action_repeat < 1) {
        usage(argv[0]); return 2;
    }
    if (search_lead >= action_repeat) {
        fprintf(stderr, "--search-lead %d is past the decision interval %d\n",
                search_lead, action_repeat);
        return 2;
    }
    if (search_lead > 0 && !search_on) {
        fprintf(stderr, "--search-lead requires --search\n");
        return 2;
    }
    if (extend_step > 0 && !search_on) {
        fprintf(stderr, "--search-extend requires --search\n");
        return 2;
    }
    fs->lead = search_lead;
    fs->extend_serial = extend_serial;
    fs->extend_unbatched = extend_unbatched;
    fs->work_frames = fs->work_forwards = fs->work_extended = 0;
    fs->work_decisions = fs->work_endpoint_sum = fs->work_fallbacks = 0;
    fs->work_ms = 0.0;
    if ((search_guard || search_crn) && !search_on) {
        fprintf(stderr, "--search-guard and --search-crn require --search\n");
        return 2;
    }
    if (fice_search_set_guard(fs, search_guard, search_crn) != 0) {
        fprintf(stderr, "--search-guard does not fit K %d\n", fs->k);
        return 2;
    }
    if (search_dfb && !search_on) {
        fprintf(stderr, "--search-dfb requires --search\n");
        return 2;
    }
    if (search_dfb && fice_search_set_dfb(fs, 1, dfb_p) != 0) {
        fprintf(stderr, "--search-dfb: the table was refused (96 probabilities, batched search)\n");
        return 2;
    }
    if (search_timing && !search_on) {
        fprintf(stderr, "--search-timing requires --search\n");
        return 2;
    }
    if (search_timing) fice_search_set_timing(fs, 1);
    if (search_deadline > 0.0 && !search_on) {
        fprintf(stderr, "--search-deadline-ms requires --search\n");
        return 2;
    }
    if (search_deadline > 0.0 && (extend_step > 0 || fice_search_set_deadline(fs, search_deadline) != 0)) {
        fprintf(stderr, "--search-deadline-ms does not fit this search (extension or unbatched)\n");
        return 2;
    }
    if (extend_step > 0 && fice_search_set_extend(fs, extend_step, extend_cap) != 0) {
        fprintf(stderr, "--search-extend %d,%d does not fit horizon %d\n",
                extend_step, extend_cap, search_h);
        return 2;
    }
    if (seat != 0 && seat != 1) { fprintf(stderr, "--seat must be 0 or 1\n"); return 2; }
    if (mirror_spawn != 0 && mirror_spawn != 1) {
        fprintf(stderr, "--mirror-spawn must be 0 or 1\n"); return 2;
    }
    if (strcmp(cadence, "decision") != 0 && strcmp(cadence, "frame") != 0) {
        fprintf(stderr, "--policy-cadence must be decision or frame\n");
        return 2;
    }
    /* Task 8.1r. --seat 1 with --opponent-weights puts --weights on seat 1,
     * so a search agent (only --weights searches) can play both seats.
     * Everything below already reads seat and opponent_seat. A plain match
     * still gets the other order by swapping the two weights, as
     * tools/eval_match.py does. */
    if (strcmp(policy_arg, "random") == 0) {
        kind = POLICY_RANDOM;
    } else if (strncmp(policy_arg, "bot:", 4) == 0) {
        kind = POLICY_BOT;
        policy_bot_id = atoi(policy_arg + 4);
        if (policy_bot_id < 0 || policy_bot_id >= FICE_NUM_BOTS) {
            fprintf(stderr, "--policy bot:N needs 0 <= N < %d\n", FICE_NUM_BOTS);
            return 2;
        }
    } else if (strcmp(policy_arg, "checkpoint") == 0) {
        kind = POLICY_CHECKPOINT;
        if (weights == NULL) { fprintf(stderr, "--policy checkpoint requires --weights\n"); return 2; }
    } else {
        usage(argv[0]); return 2;
    }
    if (milestone && kind != POLICY_CHECKPOINT) {
        fprintf(stderr, "--opponent-weights requires --policy checkpoint --weights PATH\n");
        return 2;
    }
    if (trace_path != NULL && trace_episodes < 1) {
        fprintf(stderr, "--trace-episodes must be >= 1\n");
        return 2;
    }
    if (search_on && kind != POLICY_CHECKPOINT) {
        fprintf(stderr, "--search requires --policy checkpoint --weights PATH\n");
        return 2;
    }
    if (honest_p > 0 && !search_on) {
        fprintf(stderr, "--honest requires --search K,N,H\n");
        return 2;
    }
    if (trace_search != 0 && trace_search != 1) {
        fprintf(stderr, "--trace-search must be 0 or 1\n");
        return 2;
    }
    if (trace_search && (trace_path == NULL || !search_on || fs->k < 1 || fs->k > FICE_SEARCH_DIAG_MAX_K ||
                           fs->n < 1 || fs->n > FICE_SEARCH_DIAG_MAX_N)) {
        fprintf(stderr, "--trace-search 1 needs --trace, --search with K<=%d and N<=%d\n",
                FICE_SEARCH_DIAG_MAX_K, FICE_SEARCH_DIAG_MAX_N);
        return 2;
    }
    fs->diag_on = trace_search;
    if (guard_logging && guard_log_path == NULL) {
        fprintf(stderr, "--guard-wrapper requires --guard-log PATH (the mismatch log)\n");
        return 2;
    }
    if (!guard_logging && (guard_log_path != NULL || guard_margin != 0)) {
        fprintf(stderr, "--guard-log and --guard-range-margin need --guard-wrapper\n");
        return 2;
    }
    if (guard_mode == FICE_GUARD_OFF && guard_margin != 0) {
        fprintf(stderr, "--guard-range-margin needs G1 or G2\n");
        return 2;
    }
    if (guard_margin < 0 || guard_margin > 400) {
        fprintf(stderr, "--guard-range-margin must be 0..400\n");
        return 2;
    }
    memset(grec, 0, sizeof(grec));
    if (guard_logging) {
        guard_log = fopen(guard_log_path, "w");
        if (guard_log == NULL) {
            fprintf(stderr, "cannot open %s\n", guard_log_path);
            return 2;
        }
    }
    if (honest_truth && honest_p < 1) {
        fprintf(stderr, "--honest-truth requires --honest P\n");
        return 2;
    }
    if (honest_proto && honest_p < 1) {
        fprintf(stderr, "--honest-proto requires --honest P\n");
        return 2;
    }
    if (honest_p > search_n) {
        fprintf(stderr, "--honest P needs --search K,N,H with N >= P\n");
        return 2;
    }
    if (search_threat_set) {
        if (!search_on) {
            fprintf(stderr, "--search-threat requires --search\n");
            return 2;
        }
        if (honest_p < 1) {
            fprintf(stderr, "--search-threat requires --honest\n");
            return 2;
        }
        if (fice_search_set_threat(fs, search_threat) != 0) {
            fprintf(stderr, "--search-threat %d needs --honest P with Q <= P - 1 (P is %d)\n",
                    search_threat, honest_p);
            return 2;
        }
    }
    if (search_bench_n > 0 && !search_on) {
        fprintf(stderr, "--search-bench requires --search K,N,H\n");
        return 2;
    }
    if (parallel_games >= 0) {
        const char *why = NULL;
        if (parallel_games < 1) why = "needs N >= 1";
        else if (search_on) why = "is refused with --search";
        else if (guard_mode != FICE_GUARD_OFF || guard_logging) why = "is refused with --guard-wrapper";
        else if (trace_path != NULL) why = "is refused with --trace";
        else if (step_log_path != NULL) why = "is refused with --step-log";
        else if (search_bench_n > 0) why = "is refused with --search-bench";
        else if (kind != POLICY_CHECKPOINT) why = "plays checkpoint cells only (--policy checkpoint)";
        if (why != NULL) {
            fprintf(stderr, "--parallel-games %s: plain checkpoint-versus-checkpoint or checkpoint-versus-bot "
                            "cells only\n", why);
            return 2;
        }
    }
    /* Random and bot:N are memoryless and read the LCG. The flag does not
     * apply to them; the header records the cadence that actually ran. */
    if (kind != POLICY_CHECKPOINT) cadence = "decision";
    int frame_cadence = strcmp(cadence, "frame") == 0;

    FicePolicy *checkpoint = NULL, *opponent = NULL;
    FicePolicy *roll_self = NULL, *roll_opp = NULL, *belief = NULL;
    RolloutScratch *rollout = NULL;
    if (kind == POLICY_CHECKPOINT) {
        char policy_err[256];
        checkpoint = fice_policy_load(weights, policy_err, (int)sizeof(policy_err));
        if (checkpoint == NULL) {
            fprintf(stderr, "%s\n", policy_err);
            return 1;
        }
    }
    if (milestone) {
        char policy_err[256];
        opponent = fice_policy_load(opponent_weights, policy_err, (int)sizeof(policy_err));
        if (opponent == NULL) {
            fprintf(stderr, "%s\n", policy_err);
            fice_policy_free(checkpoint);
            return 1;
        }
    }
    /* Task 8.1. Only --weights searches. The opponent model is a second
     * copy of that checkpoint, not the real opponent's weights. */
    if (search_on) {
        char policy_err[256];
        roll_self = fice_policy_load(weights, policy_err, (int)sizeof(policy_err));
        roll_opp = fice_policy_load(weights, policy_err, (int)sizeof(policy_err));
        belief = fice_policy_load(weights, policy_err, (int)sizeof(policy_err));
        if (roll_self == NULL || roll_opp == NULL || belief == NULL) {
            fprintf(stderr, "%s\n", policy_err);
            fice_policy_free(checkpoint);
            fice_policy_free(opponent);
            fice_policy_free(roll_self);
            fice_policy_free(roll_opp);
            fice_policy_free(belief);
            return 1;
        }
        /* Task 9.1b. Search, honest search and the belief read the
         * spec-5 tail, which this binary does not search on. */
        if ((checkpoint != NULL && (fice_policy_obs_spec(checkpoint) == 5 || fice_policy_obs_spec(checkpoint) == 6)) ||
            (opponent != NULL && (fice_policy_obs_spec(opponent) == 5 || fice_policy_obs_spec(opponent) == 6))) {
            fprintf(stderr,
                    "search is refused for an observation spec 5 policy; "
                    "search on v5 is a later task\n");
            fice_policy_free(checkpoint);
            fice_policy_free(opponent);
            fice_policy_free(roll_self);
            fice_policy_free(roll_opp);
            fice_policy_free(belief);
            return 2;
        }
        rollout = calloc(1, sizeof(*rollout));
        fs->roll_self = roll_self;
        fs->roll_opp = roll_opp;
        fs->rollout = rollout;
        fs->seed = seed;
        if (rollout == NULL) {
            fprintf(stderr, "search: out of memory\n");
            fice_policy_free(checkpoint);
            fice_policy_free(opponent);
            fice_policy_free(roll_self);
            fice_policy_free(roll_opp);
            fice_policy_free(belief);
            return 1;
        }
    }

    /* The policy's own action selection uses a stream independent of
     * env->rng, which is reserved for the ladder's fixed bot opponent;
     * opponent_rng takes its place in milestone-vs-milestone mode (M1: a
     * "sample" checkpoint needs its own seeded draw, never env->rng, which
     * is unused there, and never policy_rng, which would correlate the two
     * seats' draws). */
    policy_rng = seed ^ UINT32_C(0x9E3779B9);
    opponent_rng = seed ^ UINT32_C(0x85EBCA77);
    double *bench_ms = NULL;
    int bench_count = 0;
    int bench_stop = 0;
    if (search_bench_n > 0) {
        bench_ms = malloc((size_t)search_bench_n * sizeof(*bench_ms));
        if (bench_ms == NULL) {
            fprintf(stderr, "search-bench: out of memory\n");
            search_workers_release(fs);
            honest_release(fs);
            fice_policy_free(checkpoint);
            fice_policy_free(opponent);
            fice_policy_free(roll_self);
            fice_policy_free(roll_opp);
            fice_policy_free(belief);
            free(rollout);
            return 1;
        }
    }
    print_header(rounds, round_frames, delay, action_repeat, c1, c2, seed, seat, cadence);
    set_up(&env, obs, &action, &reward, &terminal, mask,
           obs2, &action2, &reward2, &terminal2, mask2, chars_dir, c1, c2, seed,
           rounds, round_frames, delay, action_repeat, mirror_spawn, java_round_start);
    /* Task 20. set_up memsets the env, so this has to come after it.
     * policy_seat is what fice.h's counters index; --seat 0 is the
     * historical index and changes nothing about W or M. */
    puf_set_policy_seat(&env, seat);
    env.read_scope_round = read_scope_round;  /* 17.4b1; match is the default and changes nothing */
    env.guard_mode = guard_mode;
    env.guard_margin = guard_margin;
    env.guard_seat = seat;
    /* Task 16.1b. A seat plays the hold actions iff its own checkpoint says it may (the sidecar's
     * hold_actions). Bots and old checkpoints stay masked. */
    if (checkpoint != NULL) env.hold_enabled[seat] = fice_policy_hold_actions(checkpoint);
    if (opponent != NULL) env.hold_enabled[1 - seat] = fice_policy_hold_actions(opponent);
    /* Task 16.5. The guard is a hold macro the search issues, so the searching seat's holds are legal
     * even when its checkpoint is 42 wide (the policy never samples them: it has no such outputs). */
    if (search_guard && search_on) env.hold_enabled[seat] = 1;
    /* Task 18.1c. Each seat's cadence: a checkpoint seat from its sidecar, a bot or random seat from --cadence-mode
     * (default repeat). use_live_control is on when a loaded policy asks for it or the flag says so. */
    {
        int cc[2];
        int live = live_override > 0;
        cc[seat] = checkpoint != NULL ? fice_policy_cadence_cc(checkpoint) : (cadence_override > 0);
        cc[1 - seat] = opponent != NULL ? fice_policy_cadence_cc(opponent) : (cadence_override > 0);
        if (checkpoint != NULL && live_override < 0) live |= fice_policy_use_live_control(checkpoint);
        if (opponent != NULL && live_override < 0) live |= fice_policy_use_live_control(opponent);
        env.use_live_control = live;
        if ((cc[0] || cc[1]) && (search_on || guard_mode != FICE_GUARD_OFF || trace_path != NULL)) {
            fprintf(stderr, "env_eval: a cc seat is refused with --search, --guard-wrapper and --trace "
                    "(they follow the 4-frame clock)\n");
            return 2;
        }
        for (int s2 = 0; s2 < 2; ++s2) puf_set_seat_cc(&env, s2, cc[s2]);
        if (step_log_path != NULL) {
            step_log = fopen(step_log_path, "w");
            if (step_log == NULL) {
                fprintf(stderr, "env_eval: cannot open %s\n", step_log_path);
                return 2;
            }
        }
        if (cc[0] || cc[1])
            printf("cadence_mode seat0 %s seat1 %s use_live_control %d\n", cc[0] ? "cc" : "repeat",
                   cc[1] ? "cc" : "repeat", env.use_live_control);
    }
    /* obs_width 0 writes the full buffer and skips the projection; a v3 or v4 policy reads its prefix.
     * Task 16.1c: the row follows the policies' own specs, whatever they are. v7 is v4 plus the
     * hold block at 516, so a v3, v4 or v7 pair shares a v7 row; v5 and v6 share a v6 row (v5 is a
     * prefix of it); v7 against v5 or v6 has no common row. */
    {
        int sa = checkpoint != NULL ? fice_policy_obs_spec(checkpoint) : 0;
        int sb = opponent != NULL ? fice_policy_obs_spec(opponent) : 0;
        int has7 = sa == 7 || sb == 7;
        int has56 = sa == 5 || sa == 6 || sb == 5 || sb == 6;
        int has8 = sa == 8 || sb == 8;
        int has47 = (sa >= 4 && sa <= 7) || (sb >= 4 && sb <= 7);
        int has9 = sa == 9 || sb == 9;
        if (has9 && search_on) {
            fprintf(stderr, "env_eval: search is refused for an obs_spec 9 policy (18.5b)\n");
            return 2;
        }
        if (has9 && (has47 || has8)) {
            fprintf(stderr, "env_eval: obs_spec 9 is v3 plus a block; a v4 to v8 policy cannot read its row\n");
            return 2;
        }
        if (has8 && has47) {
            fprintf(stderr, "env_eval: obs_spec 8 is v3 plus a block; a v4 to v7 policy cannot read its row\n");
            return 2;
        }
        if (has7 && has56) {
            fprintf(stderr, "env_eval: obs_spec 7 and obs_spec 5 or 6 have no common observation row\n");
            return 2;
        }
        if (has9) {
            env.obs_spec = 9;
            env.obs_width = FICE_OBS_V9_SIZE;
            /* set_up reset the env at the default width. Frame 0's row has to be a v9 row, so reset again (v9 only,
             * so every older spec runs exactly as before). */
            puf_reset(&env);
        } else if (has8) {
            env.obs_spec = 8;
            env.obs_width = FICE_OBS_V8_SIZE;
        } else if (has7) {
            env.obs_spec = 7;
            env.obs_width = FICE_OBS_V7_SIZE;
        } else if (has56) {
            int six = sa == 6 || sb == 6;
            env.obs_spec = six ? 6 : 5;
            env.obs_width = six ? FICE_OBS_SIZE : FICE_OBS_V5_SIZE;
        }
    }
    if (parallel_games >= 0) {
        int rc;
        /* The sequential path's policies stay unused: par_run loads its own batch policies. */
        rc = par_run(&env, obs, obs2, mask, mask2, action, action2, weights, opponent_weights, bot, seat, episodes,
                     parallel_games, seed, rounds, frame_cadence, print_rounds);
        search_workers_release(fs);
        honest_release(fs);
        if (checkpoint != NULL) fice_policy_free(checkpoint);
        if (opponent != NULL) fice_policy_free(opponent);
        free(bench_ms);
        return rc;
    }
    memset(&previous, 0, sizeof(previous));
    opponent_seat = 1 - seat;
    checkpoint_resets = 0;
    opponent_resets = 0;
    for (int episode = 0; episode < episodes; ++episode) {
        /* Once at match start, and again after each nonterminal round
         * below. A three-round match is three independent round policies.
         * The sampling RNGs are not part of that reset. */
        if (checkpoint != NULL) {
            fice_policy_reset(checkpoint);
            checkpoint_resets++;
        }
        if (opponent != NULL) {
            fice_policy_reset(opponent);
            opponent_resets++;
        }
        if (belief != NULL) fice_policy_reset(belief);
        search_lead_cancel(fs);
        honest_clear(fs);
        double ent_sum = 0.0, top_sum = 0.0, search_ms_sum = 0.0;
        int decisions = 0;
        FILE *trace = NULL;
        if (trace_path != NULL && episode < trace_episodes) {
            char path[1024];
            trace_episode_path(trace_path, episode, path, sizeof(path));
            trace = fopen(path, "w+");
            if (trace == NULL) {
                perror(path);
                free(bench_ms);
                return 1;
            }
            fice_log_begin(trace, &env.game);
            env.trace = trace;
            env.trace_first_in_round = 1;
            /* Frame 0 was stepped in puf_reset, before this trace existed.
             * Java's log includes it. The keys are the ones that step
             * applied (empty at match start; a later episode's reset too). */
            if (env.java_round_start && env.game.s.frame == 0 && env.game.next_frame == 1) {
                FiceKey k0 = 0, k1 = 0;
                if (env.game.n_hist > 0) {
                    k0 = env.game.hist[0][0];
                    k1 = env.game.hist[0][1];
                }
                fice_log_frame(trace, &env.game, k0, k1, 1);
                env.trace_first_in_round = 0;
            }
        } else {
            env.trace = NULL;
        }
        /* 14P.4e. Per-round HP is not on the episode line. Print it only
         * when asked, so the bot ladder's stdout stays one line per episode.
         * A non-final round's length is the tick delta through the hold
         * step. The match-ending step zeroes tick after adding it to the
         * episode length, so the last round is the remainder of that length. */
        int *round_hp0 = NULL, *round_hp1 = NULL, *round_len = NULL;
        int round_n = 0;
        int tick_mark = env.tick;
        if (print_rounds) {
            round_hp0 = calloc((size_t)rounds, sizeof(int));
            round_hp1 = calloc((size_t)rounds, sizeof(int));
            round_len = calloc((size_t)rounds, sizeof(int));
            if (round_hp0 == NULL || round_hp1 == NULL || round_len == NULL) {
                fprintf(stderr, "print-rounds: out of memory\n");
                free(round_hp0); free(round_hp1); free(round_len);
                free(bench_ms);
                return 1;
            }
        }
        while (!env.boundary_reached && !bench_stop) {
            /* D2: a policy acts on action_repeat boundaries, same as a bot.
             * Resampling every frame draws 4 values per decision instead of
             * 1, decimating fice_bot.c's LCG and biasing the distribution
             * (F5 review M1). The boundary is decision_tick, which restarts
             * with the round; env.tick keeps counting the whole match. */
            /* 18.1c. A cc seat decides when its key queue is empty, a repeat seat on the 4-frame clock. With no cc
             * seat both are decision_tick % action_repeat == 0, so this is the old branch. */
            const int pol_dec = fice_env_decides(&env, seat);
            const int opp_dec = fice_env_decides(&env, opponent_seat);
            if (pol_dec || opp_dec) {
                int policy_choice = seat == 0 ? (int)action : (int)action2;
                double ms = 0.0;
                /* 15.3a.2b. Recording only: a pointer to the diagnostic when --trace-search is on. */
                const FiceSearchDiag *trace_sd = NULL;
                FiceSearchDiag trace_diag;
                if (!pol_dec) {
                    /* Only the opponent decides on this step; the policy seat is draining its queue. */
                } else if (search_on && search_lead > 0) {
                    int waited = 0;
                    if (search_lead_collect(fs, &policy_choice, &ms, &waited) != 0) {
                        policy_choice = search_choose_diag(fs, rollout, checkpoint, roll_self, roll_opp, belief,
                                                           &env, seat, opponent_seat, &policy_rng, seed,
                                                           episode, decisions, &ms,
                                                           trace_search ? &trace_diag : NULL);
                        if (trace_search) trace_sd = &trace_diag;
                    } else {
                        search_live_bookkeeping(fs, checkpoint, belief, &env, seat, &policy_rng);
                        if (trace_search) trace_sd = &fs->diag_lead;
                    }
                    search_ms_sum += ms;
                } else if (search_on) {
                    policy_choice = search_choose_diag(fs, rollout, checkpoint, roll_self, roll_opp, belief,
                                                       &env, seat, opponent_seat, &policy_rng, seed,
                                                       episode, decisions, &ms,
                                                       trace_search ? &trace_diag : NULL);
                    if (trace_search) trace_sd = &trace_diag;
                    search_ms_sum += ms;
                } else {
                    policy_choice = policy_action(kind, policy_bot_id, checkpoint, &env, seat, &policy_rng);
                }
                if (search_on) {
                    if (bench_ms != NULL && bench_count < search_bench_n) {
                        bench_ms[bench_count++] = ms;
                        if (bench_count >= search_bench_n) bench_stop = 1;
                    }
                    if (choice_log_on && choice_n < (int)(sizeof(choice_log) / sizeof(choice_log[0])))
                        choice_log[choice_n++] = policy_choice;
                }
                if (pol_dec) {
                    float ent = 0.0f, top = 0.0f;
                    decision_stats(kind, checkpoint, env.masks[seat], policy_choice, &ent, &top);
                    ent_sum += (double)ent;
                    top_sum += (double)top;
                    decisions++;
                }
                int opponent_choice = !opp_dec ? (seat == 0 ? (int)action2 : (int)action)
                    : milestone
                    ? opponent_action(-1, opponent, &env, opponent_seat, &opponent_rng)
                    : opponent_action(bot, NULL, &env, opponent_seat, &env.rng);
                if (seat == 0) { action = (float)policy_choice; action2 = (float)opponent_choice; }
                else { action2 = (float)policy_choice; action = (float)opponent_choice; }
                honest_note_actions(fs, env.decision_tick, policy_choice, opponent_choice);
                gd_intended = policy_choice;
                /* Java timing only. The open frame is the one this decision
                 * observes. Its keys land on the next logged frame. */
                if (trace != NULL && env.java_round_start) {
                    int p1_dec = -1, p2_dec = -1;
                    int policy_dec = policy_choice;
                    int opponent_dec = opponent_choice;
                    if (policy_dec < 0 || policy_dec >= FICE_NUM_MACROS ||
                        !env.masks[seat][policy_dec])
                        policy_dec = 0;
                    if (milestone && (opponent_dec < 0 || opponent_dec >= FICE_NUM_MACROS ||
                                      !env.masks[opponent_seat][opponent_dec]))
                        opponent_dec = 0;
                    if (kind == POLICY_CHECKPOINT) {
                        if (seat == 0) p1_dec = policy_dec;
                        else p2_dec = policy_dec;
                    }
                    if (milestone) {
                        if (seat == 0) p2_dec = opponent_dec;
                        else p1_dec = opponent_dec;
                    }
                    if (trace_write_decision(trace, p1_dec, p2_dec, trace_sd) != 0) {
                        fprintf(stderr, "trace decision: the open frame does not end with '}'\n");
                        fice_log_end(trace);
                        fclose(trace);
                        env.trace = NULL;
                        free(bench_ms);
                        search_workers_release(fs);
                        honest_release(fs);
                        fice_policy_free(checkpoint);
                        fice_policy_free(opponent);
                        fice_policy_free(roll_self);
                        fice_policy_free(roll_opp);
                        fice_policy_free(belief);
                        free(rollout);
                        return 1;
                    }
                }
            }
            if (frame_cadence && !pol_dec) {
                /* Training ran the forward pass on these frames and the env
                 * discarded the action. Advance the state, do not sample. */
                fice_policy_observe(checkpoint, env.agents[seat].observations,
                                    env.masks[seat], &policy_rng);
            }
            if (frame_cadence && !opp_dec && opponent != NULL) {
                fice_policy_observe(opponent, env.agents[opponent_seat].observations,
                                    env.masks[opponent_seat], &opponent_rng);
            }
            /* The opponent model sees every real frame, including the
             * three a decision cadence does not run the live policy on.
             * Decision frames already observed it inside search_choose. */
            if (search_on && env.decision_tick % env.action_repeat != 0) {
                /* Same opponent view the bridge's belief gets: delayed
                 * frame, no controller, no key history. */
                float blind[FICE_OBS_SIZE];
                fice_obs_from_frame_pending(fice_env_view(&env), opponent_seat, NULL, NULL, blind);
                fice_policy_observe(belief, blind, env.masks[opponent_seat], NULL);
            }
            /* Snapshot after this frame's observe. L = 3 is the first frame
             * after the previous decision; the job runs until frame t. */
            if (search_on && search_lead > 0
                && env.decision_tick % env.action_repeat != 0
                && env.decision_tick % env.action_repeat
                       == (env.action_repeat - search_lead) % env.action_repeat) {
                if (search_lead_begin(fs, &env, checkpoint, belief, seat, episode, decisions,
                                      policy_rng) != 0)
                    fs->lead_skip = 1;
            }
            int gd_decision = env.decision_tick % env.action_repeat == 0;
            int gd_tick = env.decision_tick, gd_game_tick = env.tick;
            int gd_control = env.game.s.f[seat].control ? 1 : 0;
            /* 18.1c. What a bridge agent is handed at this call: the live control flag before the step. */
            const int sl_ctl0 = env.game.s.f[0].control ? 1 : 0, sl_ctl1 = env.game.s.f[1].control ? 1 : 0;
            const int sl_live0 = env.live_control[0] ? 1 : 0, sl_live1 = env.live_control[1] ? 1 : 0;
            /* 18.2a. The rows the policies are about to read, and the delayed frame as the bridge would pack it. */
            float sl_obs[2][FICE_OBS_SIZE];
            unsigned char sl_wire[2][439];
            if (step_log != NULL && step_log_rows) {
                for (int sl = 0; sl < 2; ++sl) {
                    int agent = fice_env_agent_index(&env, sl);
                    memset(sl_obs[sl], 0, sizeof(sl_obs[sl]));
                    if (agent >= 0 && env.agents[agent].observations != NULL)
                        memcpy(sl_obs[sl], env.agents[agent].observations, (size_t)env.obs_width * sizeof(float));
                    if (fice_wire_from_frame(fice_env_view(&env), sl, sl_wire[sl], (int)sizeof(sl_wire[sl])) != 0)
                        memset(sl_wire[sl], 0, sizeof(sl_wire[sl]));
                }
            }
            puf_step(&env);
            if (step_log != NULL) {
                fprintf(step_log,
                        "{\"ep\":%d,\"step\":%ld,\"dec\":[%d,%d],\"isdec\":[%d,%d],\"act\":[%d,%d],"
                        "\"key\":[%d,%d],\"phase\":[%d,%d],"
                        "\"front\":[%d,%d],\"empty\":[%d,%d],\"ctl\":[%d,%d],\"live\":[%d,%d],"
                        "\"round_end\":%d}\n",
                        episode, step_no++, env.step_act[0] >= 0, env.step_act[1] >= 0,
                        env.is_decision[0], env.is_decision[1], env.step_act[0], env.step_act[1],
                        (int)env.step_key[0], (int)env.step_key[1], env.step_phase[0], env.step_phase[1],
                        env.step_front[0], env.step_front[1], env.step_empty[0], env.step_empty[1],
                        sl_ctl0, sl_ctl1, sl_live0, sl_live1,
                        (env.round_boundary_reached || env.boundary_reached) ? 1 : 0);
                if (step_log_rows) {
                    /* The rows go on their own line, keyed by the step they belong to. */
                    fprintf(step_log, "{\"rows\":%ld,\"width\":%d,\"wire\":[", step_no - 1, env.obs_width);
                    for (int sl = 0; sl < 2; ++sl) {
                        fputs(sl ? ",\"" : "\"", step_log);
                        for (size_t b = 0; b < sizeof(sl_wire[sl]); ++b) fprintf(step_log, "%02x", sl_wire[sl][b]);
                        fputc('"', step_log);
                    }
                    fputs("],\"obs\":[", step_log);
                    for (int sl = 0; sl < 2; ++sl) {
                        fputs(sl ? ",[" : "[", step_log);
                        for (int c = 0; c < env.obs_width; ++c)
                            fprintf(step_log, c ? ",%.9g" : "%.9g", (double)sl_obs[sl][c]);
                        fputc(']', step_log);
                    }
                    fputs("]}\n", step_log);
                }
                fflush(step_log);
            }
            if (guard_logging) {
                int gi;
                if (gd_decision) {
                    /* Two records can be open at once: GUARD_FRAMES is longer
                     * than the decision. The older one is flushed first. */
                    GuardRec *slot = !grec[0].active ? &grec[0] : (!grec[1].active ? &grec[1] : NULL);
                    if (slot == NULL) {
                        GuardRec *older = grec[0].tick < grec[1].tick ? &grec[0] : &grec[1];
                        if (grec[0].episode != grec[1].episode)
                            older = grec[0].episode < grec[1].episode ? &grec[0] : &grec[1];
                        guard_flush(guard_log, older);
                        slot = older;
                    }
                    slot->active = 1;
                    slot->episode = episode;
                    slot->tick = gd_tick;
                    slot->game_tick = gd_game_tick;
                    slot->intended = gd_intended;
                    slot->info = env.guard_info[seat];
                    slot->hold = env.guard_dec_on[seat] ? (int)env.guard_dec_key[seat] : -1;
                    slot->control = gd_control;
                    slot->n = 0;
                    if (guard_mode != FICE_GUARD_OFF && search_on && honest_p > 0)
                        honest_note_hold(fs, gd_tick, env.guard_dec_on[seat], env.guard_dec_key[seat]);
                }
                for (gi = 0; gi < 2; gi++) {
                    if (!grec[gi].active) continue;
                    grec[gi].resolved[grec[gi].n++] = (int)env.game.s.f[seat].action;
                    if (grec[gi].n == GUARD_FRAMES) guard_flush(guard_log, &grec[gi]);
                }
                if (env.boundary_reached || env.round_boundary_reached) {
                    guard_flush(guard_log, &grec[0]);
                    guard_flush(guard_log, &grec[1]);
                }
            }
            if (print_rounds && (env.boundary_reached || env.round_boundary_reached)) {
                int length;
                if (round_n >= rounds) {
                    fprintf(stderr, "print-rounds: episode %d exceeded %d rounds\n",
                            episode, rounds);
                    free(round_hp0); free(round_hp1); free(round_len);
                    free(bench_ms);
                    return 1;
                }
                if (env.boundary_reached) {
                    int so_far = 0;
                    int r;
                    int episode_frames = (int)(env.log.episode_length - previous.episode_length);
                    for (r = 0; r < round_n; r++) so_far += round_len[r];
                    length = episode_frames - so_far;
                } else {
                    length = env.tick - tick_mark;
                    tick_mark = env.tick;
                }
                if (length < 0) {
                    fprintf(stderr, "print-rounds: episode %d round %d length %d\n",
                            episode, round_n, length);
                    free(round_hp0); free(round_hp1); free(round_len);
                    free(bench_ms);
                    return 1;
                }
                round_hp0[round_n] = env.round_end_hp[0];
                round_hp1[round_n] = env.round_end_hp[1];
                round_len[round_n] = length;
                round_n++;
            }
            /* A round or match reset has already replaced the frame.
             * Drop the old round's records; the new round has not stepped.
             * An in-flight lead is for a decision in the round that just ended. */
            if (env.boundary_reached || env.round_boundary_reached)
                search_lead_cancel(fs);
            if (honest_p > 0) {
                if (env.boundary_reached || env.round_boundary_reached) honest_clear(fs);
                else honest_note_frame(fs, &env, seat);
            }
            if (env.round_boundary_reached) {
                unsigned int policy_before = policy_rng;
                unsigned int opponent_before = opponent_rng;
                if (checkpoint != NULL) {
                    fice_policy_reset(checkpoint);
                    checkpoint_resets++;
                }
                if (opponent != NULL) {
                    fice_policy_reset(opponent);
                    opponent_resets++;
                }
                if (belief != NULL) fice_policy_reset(belief);
                if (policy_rng != policy_before || opponent_rng != opponent_before) {
                    fprintf(stderr, "round-boundary reset changed a sampling RNG\n");
                    free(bench_ms);
                    search_workers_release(fs);
                    honest_release(fs);
                    fice_policy_free(checkpoint);
                    fice_policy_free(opponent);
                    fice_policy_free(roll_self);
                    fice_policy_free(roll_opp);
                    fice_policy_free(belief);
                    free(rollout);
                    return 1;
                }
            }
        }
        if (trace != NULL) {
            fice_log_end(trace);
            fclose(trace);
            env.trace = NULL;
        }
        {
            Log delta;
            float raw_perf, policy_perf;
            int hp_diff, hp_diff_sum;
            delta.episode_length = env.log.episode_length - previous.episode_length;
            delta.entropy_in_range = env.log.entropy_in_range - previous.entropy_in_range;
            delta.attacks_into_block = env.log.attacks_into_block - previous.attacks_into_block;
            delta.mean_distance = env.log.mean_distance - previous.mean_distance;
            delta.fireballs_per_round = env.log.fireballs_per_round - previous.fireballs_per_round;
            delta.time_cornered = env.log.time_cornered - previous.time_cornered;
            delta.attacks_landed_per_round = env.log.attacks_landed_per_round - previous.attacks_landed_per_round;
            /* PHASE7.md Task 0: perf/hp_diff are corrected for seat so they
             * always describe the policy under test. score0 (raw_perf) is
             * always "does game index 0 win" -- at seat 1 the policy is
             * index 1, so its own score is the complement. The five
             * behavioural fields above already follow policy_seat (Task 20). */
            raw_perf = env.log.perf - previous.perf;
            policy_perf = seat == 0 ? raw_perf : 1.0f - raw_perf;
            hp_diff = env.last_hp[seat] - env.last_hp[opponent_seat];
            /* env.last_hp_diff_sum is always "index 0's HP minus index 1's,
             * summed over every round" -- negate for seat 1, same as
             * hp_diff above (PHASE7.md Task 2). */
            hp_diff_sum = (int)(seat == 0 ? env.last_hp_diff_sum : -env.last_hp_diff_sum);
            /* Task 8.0. Seat-corrected the same way as hp_diff_sum:
             * taken is the policy's seat, dealt is the other one. With
             * equal max_hp, dealt - taken == hp_diff_sum. */
            int damage_taken = (int)env.last_hp_lost_sum[seat];
            int damage_dealt = (int)env.last_hp_lost_sum[opponent_seat];
            if (check_damage_identity && damage_dealt - damage_taken != hp_diff_sum) {
                fprintf(stderr,
                        "damage identity failed episode %d seat %d dealt %d taken %d hp_diff_sum %d\n",
                        episode, seat, damage_dealt, damage_taken, hp_diff_sum);
                free(bench_ms);
                return 1;
            }
            if (search_bench_n == 0)
                print_episode(episode, &delta, hp_diff, hp_diff_sum, policy_perf,
                              decisions > 0 ? ent_sum / decisions : 0.0,
                              decisions > 0 ? top_sum / decisions : 0.0,
                              damage_taken, damage_dealt,
                              decisions > 0 ? search_ms_sum / decisions : 0.0);
            if (print_rounds && search_bench_n == 0) {
                int r;
                int margin = 0;
                if (round_n != rounds) {
                    fprintf(stderr, "print-rounds: episode %d has %d rounds, expected %d\n",
                            episode, round_n, rounds);
                    free(round_hp0); free(round_hp1); free(round_len);
                    free(bench_ms);
                    return 1;
                }
                for (r = 0; r < round_n; r++) margin += round_hp0[r] - round_hp1[r];
                if ((seat == 0 ? margin : -margin) != hp_diff_sum) {
                    fprintf(stderr,
                            "print-rounds: episode %d margin %d hp_diff_sum %d seat %d\n",
                            episode, margin, hp_diff_sum, seat);
                    free(round_hp0); free(round_hp1); free(round_len);
                    free(bench_ms);
                    return 1;
                }
                printf("ROUNDS");
                for (r = 0; r < round_n; r++)
                    printf(" %d %d %d", round_hp0[r], round_hp1[r], round_len[r]);
                printf("\n");
            }
            free(round_hp0); free(round_hp1); free(round_len);
            round_hp0 = NULL; round_hp1 = NULL; round_len = NULL;
        }
        previous = env.log;
        if (search_bench_n > 0) break;
        env.boundary_reached = 0;
        puf_reset(&env);
    }
    if (guard_log != NULL) {
        guard_flush(guard_log, &grec[0]);
        guard_flush(guard_log, &grec[1]);
        fclose(guard_log);
    }
    if (search_bench_n > 0) print_search_bench(bench_ms, bench_count);
    if (search_on) {
        long frames, forwards, extended, decisions, endpoint_sum, fallbacks;
        fice_search_work(fs, &frames, &forwards, &extended, &decisions, &endpoint_sum, &fallbacks, NULL);
        printf("WORK frames %ld forwards %ld extended %ld decisions %ld endpoint_sum %ld fallbacks %ld\n",
               frames, forwards, extended, decisions, endpoint_sum, fallbacks);
    }
    if (search_on && (search_guard || search_crn)) {
        long g[5];
        fice_search_guard_stats(fs, g);
        printf("GUARD guard %d crn %d decisions %ld candidates %ld chosen %ld gap_sum %ld gap_n %ld\n",
               search_guard, search_crn, g[0], g[1], g[2], g[3], g[4]);
    }
    if (search_on && search_dfb) {
        long d[2];
        fice_search_dfb_stats(fs, d);
        printf("DFB checked %ld fired %ld\n", d[0], d[1]);
    }
    if (search_on && search_deadline > 0.0) {
        long d[4];
        fice_search_deadline_stats(fs, d);
        printf("DEADLINE ms %.3f decisions %ld cut %ld none %ld rounds %ld\n", search_deadline, d[0], d[1], d[2], d[3]);
    }
    if (search_lead > 0)
        printf("LEAD collects %d waits %d fallbacks %d wait_mean %.6f wait_max %.6f\n",
               fs->lead_collects, fs->lead_waits, fs->lead_fallbacks,
               fs->lead_collects > 0 ? fs->lead_wait_ms_sum / fs->lead_collects : 0.0,
               fs->lead_wait_ms_max);
    search_threat_print(fs);
    if (env.java_round_start && search_on && honest_p > 0 && fs->honest_miss != 0) {
        fprintf(stderr, "search catch-up clock or record misses %d\n", fs->honest_miss);
        free(bench_ms);
        search_workers_release(fs);
        honest_release(fs);
        if (checkpoint != NULL) fice_policy_free(checkpoint);
        if (opponent != NULL) fice_policy_free(opponent);
        fice_policy_free(roll_self);
        fice_policy_free(roll_opp);
        fice_policy_free(belief);
        free(rollout);
        return 1;
    }
    free(bench_ms);
    search_workers_release(fs);
    honest_release(fs);
    if (checkpoint != NULL) fice_policy_free(checkpoint);
    if (opponent != NULL) fice_policy_free(opponent);
    fice_policy_free(roll_self);
    fice_policy_free(roll_opp);
    fice_policy_free(belief);
    free(rollout);
    return 0;
}

static int align8_count(int n) { return (n + 7) & ~7; }

static int tiny_weight_count(int input_dim, int hidden, int layers, int act_n) {
    int n = 0;
    int layer;
    n = align8_count(n + hidden * input_dim);
    n = align8_count(n + (act_n + 1) * hidden);
    for (layer = 0; layer < layers; ++layer) n = align8_count(n + 3 * hidden * hidden);
    return n;
}

static int write_tiny_checkpoint(const char *bin_path, const char *json_path) {
    const int hidden = 8;
    const int layers = 1;
    int count = tiny_weight_count(FICE_OBS_V5_SIZE, hidden, layers, FICE_NUM_ISSUABLE);
    FILE *bin = fopen(bin_path, "wb");
    FILE *json;
    int i;
    if (bin == NULL) return -1;
    for (i = 0; i < count; ++i) {
        float v = 0.0f;
        if (fwrite(&v, sizeof(v), 1, bin) != 1) {
            fclose(bin);
            return -1;
        }
    }
    fclose(bin);
    json = fopen(json_path, "w");
    if (json == NULL) return -1;
    fprintf(json,
            "{\n"
            "  \"obs_size\": %d,\n"
            "  \"hidden_size\": %d,\n"
            "  \"num_layers\": %d,\n"
            "  \"act_sizes\": [\n    %d\n  ],\n"
            "  \"obs_spec\": %d,\n"
            "  \"abi\": %d,\n"
            "  \"sampling\": \"sample\",\n"
            "  \"run_id\": \"round-reset\",\n"
            "  \"global_step\": 0,\n"
            "  \"commit\": \"test\"\n"
            "}\n",
            FICE_OBS_V5_SIZE, hidden, layers, FICE_NUM_ISSUABLE,
            5, fice_abi_version());
    fclose(json);
    return 0;
}

/* Task 16.1c. A small checkpoint with seeded nonzero weights over every input column, so the rows a
 * policy reads decide its actions. spec 7 is 572 wide (v4 plus the hold block); the head is 46 wide
 * and the net may play the holds. */
static int write_random_checkpoint(const char *bin_path, const char *json_path, int spec, int obs_size,
                                   unsigned int seed) {
    const int hidden = 8;
    const int layers = 1;
    int count = tiny_weight_count(obs_size, hidden, layers, FICE_NUM_MACROS);
    FILE *bin = fopen(bin_path, "wb");
    FILE *json;
    unsigned int x = seed * 2654435761u + 1u;
    int i;
    if (bin == NULL) return -1;
    for (i = 0; i < count; ++i) {
        float v;
        x = x * 1664525u + 1013904223u;
        v = ((float)((x >> 8) & 0xFFFF) / 65535.0f - 0.5f) * 0.8f;
        /* The four hold rows are louder, so a short game plays holds and the block's macro history is used. */
        if (i >= align8_count(hidden * obs_size) + FICE_NUM_ISSUABLE * hidden &&
            i < align8_count(hidden * obs_size) + FICE_NUM_MACROS * hidden)
            v *= 6.0f;
        /* Task 16.10a. A v8 test net favours the four tracked attacks, so a short game starts them. */
        if (spec == 8) {
            static const FiceAction tracked[4] = {FICE_A_STAND_D_DB_BB, FICE_A_STAND_F_D_DFB, FICE_A_CROUCH_A,
                                                  FICE_A_STAND_B};
            int t;
            for (t = 0; t < 4; ++t) {
                int row = fice_action_index(tracked[t]);
                int at = align8_count(hidden * obs_size) + row * hidden;
                if (row >= 0 && i >= at && i < at + hidden) v = (v < 0.0f ? -v : v) * 4.0f;
            }
        }
        if (fwrite(&v, sizeof(v), 1, bin) != 1) {
            fclose(bin);
            return -1;
        }
    }
    fclose(bin);
    json = fopen(json_path, "w");
    if (json == NULL) return -1;
    fprintf(json,
            "{\n  \"obs_size\": %d,\n  \"hidden_size\": %d,\n  \"num_layers\": %d,\n"
            "  \"act_sizes\": [\n    %d\n  ],\n  \"obs_spec\": %d,\n  \"abi\": %d,\n"
            "  \"hold_actions\": true,\n  \"sampling\": \"sample\",\n  \"run_id\": \"v7-rows\",\n"
            "  \"global_step\": 0,\n  \"commit\": \"test\"\n}\n",
            obs_size, hidden, layers, FICE_NUM_MACROS, spec, FICE_ABI_HOLD);
    fclose(json);
    return 0;
}

/* want is 1 + (rounds - 1): the match-start reset plus one reset at each
 * nonterminal round boundary. Both checkpoint policies, same count. */
static int run_reset_case(char *bin_path, char *rounds, int want) {
    char *args[] = {
        "env_eval",
        "--policy", "checkpoint",
        "--weights", bin_path,
        "--opponent-weights", bin_path,
        "--episodes", "1",
        "--rounds", rounds,
        "--round-frames", "4",
        "--delay", "0",
        "--action-repeat", "4",
        "--seed", "1",
        "--policy-cadence", "frame",
        NULL
    };
    int argc = (int)(sizeof(args) / sizeof(args[0])) - 1;
    int status = eval_main(argc, args);
    if (status != 0) return status;
    if (checkpoint_resets != want || opponent_resets != want) {
        fprintf(stderr, "rounds %s resets checkpoint=%d opponent=%d, want %d\n",
                rounds, checkpoint_resets, opponent_resets, want);
        return 1;
    }
    return 0;
}

static int round_reset_self_test(void) {
    char dir[] = "engine/build/round-reset-XXXXXX";
    char bin_path[256];
    char json_path[256];
    char rounds_three[] = "3";
    char rounds_one[] = "1";
    int status = 1;
    int bin_n, json_n;
    if (mkdtemp(dir) == NULL) {
        fprintf(stderr, "round-reset self-test: cannot create checkpoint directory\n");
        return 1;
    }
    bin_n = snprintf(bin_path, sizeof(bin_path), "%s/weights.bin", dir);
    json_n = snprintf(json_path, sizeof(json_path), "%s/weights.json", dir);
    if (bin_n < 0 || json_n < 0 || bin_n >= (int)sizeof(bin_path) || json_n >= (int)sizeof(json_path)) {
        fprintf(stderr, "round-reset self-test: checkpoint path too long\n");
        rmdir(dir);
        return 1;
    }
    if (write_tiny_checkpoint(bin_path, json_path) != 0) {
        fprintf(stderr, "round-reset self-test: cannot write checkpoint\n");
        goto done;
    }
    status = run_reset_case(bin_path, rounds_three, 3);
    if (status != 0) goto done;
    status = run_reset_case(bin_path, rounds_one, 1);
    if (status != 0) goto done;
    printf("round-reset self-test ok\n");
    status = 0;
done:
    remove(bin_path);
    remove(json_path);
    if (rmdir(dir) != 0) {
        fprintf(stderr, "round-reset self-test: cannot remove %s\n", dir);
        return 1;
    }
    return status;
}

static int quiet_eval(int argc, char **argv) {
    int saved, fd, status;
    fflush(stdout);
    saved = dup(1);
    fd = open("/dev/null", O_WRONLY);
    if (saved < 0 || fd < 0) return 1;
    if (dup2(fd, 1) < 0) return 1;
    close(fd);
    status = eval_main(argc, argv);
    fflush(stdout);
    dup2(saved, 1);
    close(saved);
    return status;
}

static int capture_eval(int argc, char **argv, const char *out_path) {
    int saved, fd, status;
    fflush(stdout);
    saved = dup(1);
    fd = open(out_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (saved < 0 || fd < 0) return 1;
    if (dup2(fd, 1) < 0) return 1;
    close(fd);
    status = eval_main(argc, argv);
    fflush(stdout);
    dup2(saved, 1);
    close(saved);
    return status;
}

/* Header tokens before " search", and every episode token but search_ms. */
static int lines_match_except_search(const char *plain_path, const char *search_path) {
    FILE *plain = fopen(plain_path, "r");
    FILE *searched = fopen(search_path, "r");
    char left[4096], right[4096];
    int rows = 0;
    if (plain == NULL || searched == NULL) return -1;
    while (fgets(left, sizeof(left), plain) && fgets(right, sizeof(right), searched)) {
        /* 14.4a. The work line is a counter, not a game row. Lead 0 does
         * the same decisions with a different internal count. */
        if (strncmp(left, "WORK ", 5) == 0) {
            if (strncmp(right, "WORK ", 5) != 0) {
                fclose(plain); fclose(searched); return -1;
            }
            continue;
        }
        if (strncmp(left, "HEADER ", 7) == 0) {
            char *cut_l = strstr(left, " search");
            char *cut_r = strstr(right, " search");
            if (cut_l == NULL || cut_r == NULL || cut_l - left != cut_r - right
                || memcmp(left, right, (size_t)(cut_l - left)) != 0) {
                fclose(plain); fclose(searched); return -1;
            }
        } else {
            char *cut_l = strrchr(left, ' ');
            char *cut_r = strrchr(right, ' ');
            if (cut_l == NULL || cut_r == NULL || cut_l - left != cut_r - right
                || memcmp(left, right, (size_t)(cut_l - left)) != 0) {
                fclose(plain); fclose(searched); return -1;
            }
        }
        rows++;
    }
    if (fgets(left, sizeof(left), plain) != NULL || fgets(right, sizeof(right), searched) != NULL)
        rows = -1;
    fclose(plain);
    fclose(searched);
    return rows;
}

static int damage_self_test(void) {
    char dir[] = "/tmp/oice-damage-XXXXXX";
    char bin_path[256], json_path[256];
    char *seat0[] = {
        "env_eval", "--policy", "checkpoint", "--weights", bin_path,
        "--bot", "9", "--episodes", "20", "--seed", "1", "--seat", "0", NULL
    };
    char *seat1[] = {
        "env_eval", "--policy", "checkpoint", "--weights", bin_path,
        "--bot", "9", "--episodes", "20", "--seed", "1", "--seat", "1", NULL
    };
    int status;
    if (mkdtemp(dir) == NULL) return 1;
    snprintf(bin_path, sizeof(bin_path), "%s/weights.bin", dir);
    snprintf(json_path, sizeof(json_path), "%s/weights.json", dir);
    if (write_tiny_checkpoint(bin_path, json_path) != 0) return 1;
    check_damage_identity = 1;
    status = quiet_eval((int)(sizeof(seat0) / sizeof(seat0[0])) - 1, seat0);
    if (status == 0)
        status = quiet_eval((int)(sizeof(seat1) / sizeof(seat1[0])) - 1, seat1);
    check_damage_identity = 0;
    remove(bin_path);
    remove(json_path);
    rmdir(dir);
    if (status != 0) {
        fprintf(stderr, "damage self-test failed\n");
        return status;
    }
    printf("damage self-test ok\n");
    return 0;
}

static int trace_self_test(void) {
    char dir[] = "/tmp/oice-trace-XXXXXX";
    char bin_path[256], json_path[256], trace_path[256], cmd[512];
    char *args[] = {
        "env_eval", "--policy", "checkpoint", "--weights", bin_path,
        "--bot", "9", "--episodes", "1", "--seed", "1",
        "--rounds", "1", "--round-frames", "8", "--delay", "0",
        "--trace", trace_path, "--trace-episodes", "1", NULL
    };
    int status;
    FILE *f;
    long size;
    if (mkdtemp(dir) == NULL) return 1;
    snprintf(bin_path, sizeof(bin_path), "%s/weights.bin", dir);
    snprintf(json_path, sizeof(json_path), "%s/weights.json", dir);
    snprintf(trace_path, sizeof(trace_path), "%s/match.json", dir);
    if (write_tiny_checkpoint(bin_path, json_path) != 0) return 1;
    status = quiet_eval((int)(sizeof(args) / sizeof(args[0])) - 1, args);
    if (status != 0) {
        fprintf(stderr, "trace self-test: env_eval exited %d\n", status);
        return status;
    }
    f = fopen(trace_path, "rb");
    if (f == NULL) {
        fprintf(stderr, "trace self-test: no trace file\n");
        return 1;
    }
    if (fseek(f, 0, SEEK_END) != 0) return 1;
    size = ftell(f);
    if (size < 1) {
        fprintf(stderr, "trace self-test: empty trace\n");
        fclose(f);
        return 1;
    }
    rewind(f);
    {
        char *body = malloc((size_t)size + 1);
        if (body == NULL) return 1;
        if (fread(body, 1, (size_t)size, f) != (size_t)size) {
            free(body);
            fclose(f);
            return 1;
        }
        body[size] = '\0';
        fclose(f);
        if (body[0] != '{' || strstr(body, "\"_decision\"") == NULL) {
            fprintf(stderr, "trace self-test: trace has no object or _decision\n");
            free(body);
            return 1;
        }
        free(body);
    }
    snprintf(cmd, sizeof(cmd), "python3 tools/canon_json.py %s > /dev/null", trace_path);
    status = system(cmd);
    remove(bin_path);
    remove(json_path);
    remove(trace_path);
    rmdir(dir);
    if (status != 0) {
        fprintf(stderr, "trace self-test: canon_json.py rejected the trace\n");
        return 1;
    }
    printf("trace self-test ok\n");
    return 0;
}

static int argmax_of(const float *probs, const unsigned char *mask) {
    int i, best = -1;
    for (i = 0; i < FICE_NUM_MACROS; ++i) {
        if (!mask[i]) continue;
        if (best < 0 || probs[i] > probs[best]) best = i;
    }
    return best < 0 ? 0 : best;
}

static int search_self_test(void) {
    char dir[] = "/tmp/oice-search-XXXXXX";
    char bin_path[256], json_path[256], plain_path[256], search_path[256];
    char *plain[] = {
        "env_eval", "--policy", "checkpoint", "--weights", bin_path,
        "--bot", "9", "--episodes", "1", "--seed", "3",
        "--rounds", "1", "--round-frames", "16", "--delay", "0",
        "--policy-cadence", "decision", NULL
    };
    char *searched[] = {
        "env_eval", "--policy", "checkpoint", "--weights", bin_path,
        "--bot", "9", "--episodes", "1", "--seed", "3",
        "--rounds", "1", "--round-frames", "16", "--delay", "0",
        "--policy-cadence", "decision", "--search", "1,1,0", NULL
    };
    char *milestone[] = {
        "env_eval", "--policy", "checkpoint", "--weights", bin_path,
        "--opponent-weights", bin_path, "--episodes", "1", "--seed", "3",
        "--rounds", "1", "--round-frames", "8", "--delay", "0",
        "--search", "1,1,0", NULL
    };
    int status, rows, differed, trial;
    if (mkdtemp(dir) == NULL) return 1;
    snprintf(bin_path, sizeof(bin_path), "%s/weights.bin", dir);
    snprintf(json_path, sizeof(json_path), "%s/weights.json", dir);
    snprintf(plain_path, sizeof(plain_path), "%s/plain.txt", dir);
    snprintf(search_path, sizeof(search_path), "%s/search.txt", dir);
    /* Argmax, so 1,1,0's top action is the action a plain act returns. */
    if (write_tiny_checkpoint(bin_path, json_path) != 0) return 1;
    {
        FILE *json = fopen(json_path, "w");
        if (json == NULL) return 1;
        fprintf(json,
                "{\n  \"obs_size\": %d,\n  \"hidden_size\": 8,\n  \"num_layers\": 1,\n"
                "  \"act_sizes\": [\n    %d\n  ],\n  \"obs_spec\": %d,\n  \"abi\": %d,\n"
                "  \"sampling\": \"argmax\"\n}\n",
                FICE_OBS_V5_SIZE, FICE_NUM_ISSUABLE, 5, fice_abi_version());
        fclose(json);
    }
    status = capture_eval((int)(sizeof(plain) / sizeof(plain[0])) - 1, plain, plain_path);
    if (status != 0) {
        fprintf(stderr, "search self-test: plain run exited %d\n", status);
        return status;
    }
    status = capture_eval((int)(sizeof(searched) / sizeof(searched[0])) - 1, searched, search_path);
    if (status != 0) {
        fprintf(stderr, "search self-test: --search 1,1,0 exited %d\n", status);
        return status;
    }
    rows = lines_match_except_search(plain_path, search_path);
    if (rows < 2) {
        fprintf(stderr, "search self-test: --search 1,1,0 diverged from the plain run\n");
        return 1;
    }
    status = quiet_eval((int)(sizeof(milestone) / sizeof(milestone[0])) - 1, milestone);
    if (status != 0) {
        fprintf(stderr, "search self-test: milestone --search exited %d\n", status);
        return status;
    }

    /* K = 1 is the prior's top action, including when a sample would differ. */
    {
        char err[256];
        FicePolicy *live, *roll_self, *roll_opp, *belief;
        RolloutScratch *scratch;
        Env env;
        float obs[FICE_OBS_SIZE], action = 0, reward = 0, terminal = 0;
        float obs2[FICE_OBS_SIZE], action2 = 0, reward2 = 0, terminal2 = 0;
        unsigned char mask[FICE_NUM_MACROS], mask2[FICE_NUM_MACROS];
        unsigned int policy_rng;
        void *before, *after_search, *after_plain;
        Env *snap;
        size_t nbytes;
        unsigned int rng_before, env_rng_before;
        FILE *json = fopen(json_path, "w");
        if (json == NULL) return 1;
        fprintf(json,
                "{\n  \"obs_size\": %d,\n  \"hidden_size\": 8,\n  \"num_layers\": 1,\n"
                "  \"act_sizes\": [\n    %d\n  ],\n  \"obs_spec\": %d,\n  \"abi\": %d,\n"
                "  \"sampling\": \"sample\"\n}\n",
                FICE_OBS_V5_SIZE, FICE_NUM_ISSUABLE, 5, fice_abi_version());
        fclose(json);
        live = fice_policy_load(bin_path, err, (int)sizeof(err));
        roll_self = fice_policy_load(bin_path, err, (int)sizeof(err));
        roll_opp = fice_policy_load(bin_path, err, (int)sizeof(err));
        belief = fice_policy_load(bin_path, err, (int)sizeof(err));
        scratch = calloc(1, sizeof(*scratch));
        if (live == NULL || roll_self == NULL || roll_opp == NULL || belief == NULL || scratch == NULL) {
            fprintf(stderr, "search self-test: load failed %s\n", err);
            return 1;
        }
        set_up(&env, obs, &action, &reward, &terminal, mask,
               obs2, &action2, &reward2, &terminal2, mask2,
               "third_party/FightingICE7.1/data/characters", "ZEN", "ZEN", 1,
               1, 32, 0, 4, 0, 0);
        search_on = 1;
        search_k = 1;
        search_n = 1;
        search_h = 0;
        differed = 0;
        for (trial = 0; trial < 30; ++trial) {
            float probs[FICE_NUM_MACROS];
            int sampled, chosen, top;
            double ms = 0.0;
            unsigned int rng = (unsigned int)(1000 + trial);
            fice_policy_reset(live);
            fice_policy_reset(belief);
            sampled = fice_policy_act(live, env.agents[0].observations, env.masks[0], &rng);
            fice_policy_last_probs(live, probs);
            top = argmax_of(probs, env.masks[0]);
            fice_policy_reset(live);
            fice_policy_reset(belief);
            policy_rng = (unsigned int)(1000 + trial);
            chosen = search_choose(fs, scratch, live, roll_self, roll_opp, belief, &env, 0, 1,
                                   &policy_rng, 1, 0, trial, &ms);
            if (chosen != top) {
                fprintf(stderr, "search self-test: K=1 chose %d, prior top is %d\n", chosen, top);
                return 1;
            }
            if (sampled != top) differed = 1;
        }
        if (!differed) {
            fprintf(stderr, "search self-test: a sample never left the top action\n");
            return 1;
        }

        /* A rollout must not touch the live Env, its log, or the live RNGs. */
        search_h = 4;
        search_n = 2;
        search_k = 2;
        fice_policy_reset(live);
        fice_policy_reset(belief);
        fice_policy_force_argmax(live);
        snap = malloc(sizeof(*snap));
        nbytes = fice_policy_state_size(live);
        before = malloc(nbytes);
        after_search = malloc(nbytes);
        after_plain = malloc(nbytes);
        if (snap == NULL || before == NULL || after_search == NULL || after_plain == NULL) return 1;
        policy_rng = 99;
        env_rng_before = env.rng;
        rng_before = policy_rng;
        memcpy(snap, &env, sizeof(env));
        fice_policy_state_save(live, before);
        {
            double ms = 0.0;
            (void)search_choose(fs, scratch, live, roll_self, roll_opp, belief, &env, 0, 1,
                                &policy_rng, 1, 0, 0, &ms);
        }
        if (memcmp(snap, &env, sizeof(env)) != 0 || policy_rng != rng_before || env.rng != env_rng_before) {
            fprintf(stderr, "search self-test: a rollout changed the live env or an RNG\n");
            return 1;
        }
        fice_policy_state_save(live, after_search);
        fice_policy_state_load(live, before);
        (void)fice_policy_act(live, env.agents[0].observations, env.masks[0], &policy_rng);
        fice_policy_state_save(live, after_plain);
        if (memcmp(after_search, after_plain, nbytes) != 0) {
            fprintf(stderr, "search self-test: recurrent state differs from a plain act\n");
            return 1;
        }
        /* Same isolation at T = 4, so a threaded run is in this test. */
        search_threads = 4;
        policy_rng = 99;
        rng_before = policy_rng;
        env_rng_before = env.rng;
        memcpy(snap, &env, sizeof(env));
        {
            double ms = 0.0;
            (void)search_choose(fs, scratch, live, roll_self, roll_opp, belief, &env, 0, 1,
                                &policy_rng, 1, 0, 0, &ms);
        }
        search_threads = 1;
        if (memcmp(snap, &env, sizeof(env)) != 0 || policy_rng != rng_before || env.rng != env_rng_before) {
            fprintf(stderr, "search self-test: a T=4 rollout changed the live env or an RNG\n");
            return 1;
        }
        search_workers_release(fs);
        fice_policy_free(live);
        fice_policy_free(roll_self);
        fice_policy_free(roll_opp);
        fice_policy_free(belief);
        free(scratch);
        free(snap);
        free(before);
        free(after_search);
        free(after_plain);
    }
    search_on = 0;

    /* Task 11.2. The opponent model can be set before the first begin, and
     * setting it to the searcher's own weights leaves the old models equal. */
    {
        FiceSearch *model_search = fice_search_create(
            bin_path, "third_party/FightingICE7.1/data/characters", "ZEN", "ZEN",
            0, 1, 1, 0, 1, 1, 1u);
        if (model_search == NULL) return 1;
        if (fice_search_set_opponent_model(model_search, bin_path) != 0) {
            fprintf(stderr, "search self-test: self opponent model was refused\n");
            fice_search_free(model_search);
            return 1;
        }
        if (fice_search_set_opponent_model(model_search, bin_path) != 0) {
            fprintf(stderr, "search self-test: a second pre-begin model set was refused\n");
            fice_search_free(model_search);
            return 1;
        }
        (void)fice_search_begin(model_search);
        if (fice_search_set_opponent_model(model_search, bin_path) != -1) {
            fprintf(stderr, "search self-test: a post-begin opponent model was accepted\n");
            fice_search_free(model_search);
            return 1;
        }
        fice_search_free(model_search);
    }

    /* Timing. One short episode, the 4,8,32 setting from the task. */
    {
        char *timing[] = {
            "env_eval", "--policy", "checkpoint", "--weights", bin_path,
            "--bot", "9", "--episodes", "1", "--seed", "1",
            "--rounds", "1", "--round-frames", "16", "--delay", "0",
            "--policy-cadence", "decision", "--search", "4,8,32", NULL
        };
        FILE *out;
        char line[1024];
        status = capture_eval((int)(sizeof(timing) / sizeof(timing[0])) - 1, timing, search_path);
        if (status != 0) {
            fprintf(stderr, "search self-test: 4,8,32 exited %d\n", status);
            return status;
        }
        out = fopen(search_path, "r");
        if (out == NULL) return 1;
        if (fgets(line, sizeof(line), out) == NULL || strstr(line, "search 4 8 32") == NULL) {
            fprintf(stderr, "search self-test: header was %s\n", line);
            fclose(out);
            return 1;
        }
        if (fgets(line, sizeof(line), out) == NULL) {
            fclose(out);
            return 1;
        }
        fclose(out);
        printf("search self-test ok\nsearch_ms 4,8,32 %s", line);
    }
    remove(bin_path);
    remove(json_path);
    remove(plain_path);
    remove(search_path);
    rmdir(dir);
    return 0;
}

static int write_arch_checkpoint(const char *bin_path, const char *json_path,
                                 int hidden, int layers) {
    int count = tiny_weight_count(FICE_OBS_V5_SIZE, hidden, layers, FICE_NUM_ISSUABLE);
    FILE *bin = fopen(bin_path, "wb");
    FILE *json;
    int i;
    if (bin == NULL) return -1;
    for (i = 0; i < count; ++i) {
        float v = sinf((float)(i + 1) * 0.17f) * 0.05f;
        if (fwrite(&v, sizeof(v), 1, bin) != 1) {
            fclose(bin);
            return -1;
        }
    }
    fclose(bin);
    json = fopen(json_path, "w");
    if (json == NULL) return -1;
    fprintf(json,
            "{\n  \"obs_size\": %d,\n  \"hidden_size\": %d,\n  \"num_layers\": %d,\n"
            "  \"act_sizes\": [\n    %d\n  ],\n  \"obs_spec\": %d,\n  \"abi\": %d,\n"
            "  \"sampling\": \"argmax\"\n}\n",
            FICE_OBS_V5_SIZE, hidden, layers, FICE_NUM_ISSUABLE,
            5, fice_abi_version());
    fclose(json);
    return 0;
}

/* Row r of a rows-wide forward against a rows=1 forward of the same
 * batched kernel, for 50 steps, with a reset and a state reload in the
 * middle. Also the max |logit| gap against fice_policy_act. */
static int batch_independence(const char *bin_path, int rows, float *max_abs, int *bitwise) {
    enum { STEPS = 50 };
    char err[256];
    FicePolicy *batch = NULL;
    FicePolicy *single[64];
    FicePolicy *scalar[64];
    float *obs = NULL;
    const float **ptrs = NULL;
    void *state = NULL, *alt = NULL, *got = NULL, *want = NULL;
    size_t nbytes;
    int obs_n, r, step, i, status = 1;
    memset(single, 0, sizeof(single));
    memset(scalar, 0, sizeof(scalar));
    if (rows < 1 || rows > 64) return 1;
    batch = fice_policy_load_batch(bin_path, rows, err, (int)sizeof(err));
    if (batch == NULL) {
        fprintf(stderr, "batch self-test: %s\n", err);
        return 1;
    }
    nbytes = fice_policy_state_size(batch);
    obs_n = fice_obs_size();
    state = malloc(nbytes);
    alt = malloc(nbytes);
    got = malloc(nbytes);
    want = malloc(nbytes);
    obs = calloc((size_t)rows * (size_t)obs_n, sizeof(float));
    ptrs = calloc((size_t)rows, sizeof(*ptrs));
    if (state == NULL || alt == NULL || got == NULL || want == NULL || obs == NULL || ptrs == NULL) {
        fprintf(stderr, "batch self-test: out of memory\n");
        goto done;
    }
    for (r = 0; r < rows; ++r) {
        int nfloat = (int)(nbytes / sizeof(float));
        float *st = state;
        single[r] = fice_policy_batch_share(batch, 1);
        scalar[r] = fice_policy_batch_share(batch, 1);
        if (single[r] == NULL || scalar[r] == NULL) {
            fprintf(stderr, "batch self-test: could not share weights\n");
            goto done;
        }
        for (i = 0; i < nfloat; ++i) st[i] = (float)((r + 1) * (i % 7 - 3)) * 0.01f;
        fice_policy_row_state_load(batch, r, state);
        fice_policy_row_state_load(single[r], 0, state);
        fice_policy_row_state_load(scalar[r], 0, state);
    }
    for (step = 0; step < STEPS; ++step) {
        if (step == 20) {
            for (r = 0; r < rows; ++r) {
                fice_policy_row_reset(batch, r);
                fice_policy_row_reset(single[r], 0);
                fice_policy_row_reset(scalar[r], 0);
            }
        }
        if (step == 35) {
            for (r = 0; r < rows; ++r) {
                fice_policy_row_state_save(batch, r, state);
                fice_policy_row_state_save(single[r], 0, alt);
                if (memcmp(state, alt, nbytes) != 0) {
                    fprintf(stderr, "batch self-test: row %d diverged before the reload\n", r);
                    goto done;
                }
                fice_policy_row_reset(batch, r);
                fice_policy_row_reset(single[r], 0);
                fice_policy_row_state_load(batch, r, alt);
                fice_policy_row_state_load(single[r], 0, state);
            }
        }
        for (r = 0; r < rows; ++r) {
            float *row = obs + (size_t)r * (size_t)obs_n;
            for (i = 0; i < obs_n; ++i)
                row[i] = sinf((float)(step * 13 + r * 5 + i) * 0.017f);
            ptrs[r] = row;
        }
        fice_policy_forward_rows(batch, ptrs, rows);
        for (r = 0; r < rows; ++r) {
            const float *one = ptrs[r];
            float wide[FICE_NUM_MACROS], solo[FICE_NUM_MACROS], acted[FICE_NUM_MACROS];
            fice_policy_forward_rows(single[r], &one, 1);
            fice_policy_row_logits(batch, r, wide);
            fice_policy_row_logits(single[r], 0, solo);
            if (memcmp(wide, solo, sizeof(wide)) != 0) {
                fprintf(stderr, "batch self-test: row %d step %d batch %d is not bitwise\n",
                        r, step, rows);
                goto done;
            }
            fice_policy_row_state_save(batch, r, got);
            fice_policy_row_state_save(single[r], 0, want);
            if (memcmp(got, want, nbytes) != 0) {
                fprintf(stderr, "batch self-test: row %d step %d state is not bitwise\n", r, step);
                goto done;
            }
            (void)fice_policy_act(scalar[r], one, NULL, NULL);
            fice_policy_row_logits(scalar[r], 0, acted);
            for (i = 0; i < FICE_NUM_MACROS; ++i) {
                float d;
                if (!isfinite(wide[i]) || !isfinite(acted[i])) {
                    fprintf(stderr, "batch self-test: non-finite logit row %d step %d\n", r, step);
                    goto done;
                }
                d = fabsf(wide[i] - acted[i]);
                if (d != 0.0f) *bitwise = 0;
                if (d > *max_abs) *max_abs = d;
            }
        }
    }
    status = 0;
done:
    for (r = 0; r < rows; ++r) {
        fice_policy_free(single[r]);
        fice_policy_free(scalar[r]);
    }
    fice_policy_free(batch);
    free(state);
    free(alt);
    free(got);
    free(want);
    free(obs);
    free(ptrs);
    return status;
}

static int capture_choices(int argc, char **argv, const char *path, int *out, int *nout) {
    int status;
    choice_log_on = 1;
    choice_n = 0;
    status = capture_eval(argc, argv, path);
    choice_log_on = 0;
    if (status != 0) return status;
    *nout = choice_n;
    if (choice_n > 0) memcpy(out, choice_log, (size_t)choice_n * sizeof(int));
    return 0;
}

static int batch_self_test(int with_search) {
    char dir[] = "/tmp/oice-batch-XXXXXX";
    char bin_path[256], json_path[256], out_a[256], out_b[256];
    int arch, rows_i, bitwise = 1;
    float max_abs = 0.0f;
    const int hidden[] = {8, 256};
    const int layers[] = {1, 4};
    const int row_counts[] = {1, 2, 7, 64};
    if (mkdtemp(dir) == NULL) return 1;
    snprintf(bin_path, sizeof(bin_path), "%s/weights.bin", dir);
    snprintf(json_path, sizeof(json_path), "%s/weights.json", dir);
    snprintf(out_a, sizeof(out_a), "%s/a.txt", dir);
    snprintf(out_b, sizeof(out_b), "%s/b.txt", dir);
    for (arch = 0; arch < 2; ++arch) {
        int ri;
        if (write_arch_checkpoint(bin_path, json_path, hidden[arch], layers[arch]) != 0) {
            fprintf(stderr, "batch self-test: cannot write %dx%d\n", hidden[arch], layers[arch]);
            return 1;
        }
        for (ri = 0; ri < 4; ++ri) {
            rows_i = row_counts[ri];
            if (batch_independence(bin_path, rows_i, &max_abs, &bitwise) != 0) {
                fprintf(stderr, "batch self-test: failed hidden %d layers %d rows %d\n",
                        hidden[arch], layers[arch], rows_i);
                return 1;
            }
        }
    }
    if (max_abs > 1e-5f) {
        fprintf(stderr, "batch self-test: max |logit| difference %g exceeds 1e-5\n", (double)max_abs);
        return 1;
    }
    if (!with_search) {
        if (bitwise)
            printf("batch self-test ok\nlogits bitwise\n");
        else
            printf("batch self-test ok\nlogits max_abs %g\n", (double)max_abs);
        remove(bin_path);
        remove(json_path);
        rmdir(dir);
        return 0;
    }

    /* Search equivalence on the 256×4 net just written. */
    {
        char *common[] = {
            "env_eval", "--policy", "checkpoint", "--weights", bin_path,
            "--bot", "8", "--episodes", "1", "--seed", "1",
            "--rounds", "1", "--round-frames", "400", "--delay", "14",
            "--search", "4,8,32"
        };
        char threads_flag[] = "--search-threads";
        char impl_flag[] = "--search-impl";
        char t1[] = "1", t2[] = "2", t4[] = "4";
        char batched[] = "batched", scalar[] = "scalar";
        char *at1[24], *at2[24], *at4[24], *ascalar[24];
        int ncommon = (int)(sizeof(common) / sizeof(common[0]));
        int choices[4][8192];
        int nchoices[4];
        int i, differed = 0, decisions = 0;
        memcpy(at1, common, sizeof(common));
        memcpy(at2, common, sizeof(common));
        memcpy(at4, common, sizeof(common));
        memcpy(ascalar, common, sizeof(common));
        at1[ncommon] = threads_flag; at1[ncommon + 1] = t1;
        at1[ncommon + 2] = impl_flag; at1[ncommon + 3] = batched; at1[ncommon + 4] = NULL;
        at2[ncommon] = threads_flag; at2[ncommon + 1] = t2;
        at2[ncommon + 2] = impl_flag; at2[ncommon + 3] = batched; at2[ncommon + 4] = NULL;
        at4[ncommon] = threads_flag; at4[ncommon + 1] = t4;
        at4[ncommon + 2] = impl_flag; at4[ncommon + 3] = batched; at4[ncommon + 4] = NULL;
        ascalar[ncommon] = impl_flag; ascalar[ncommon + 1] = scalar; ascalar[ncommon + 2] = NULL;
        if (capture_choices(ncommon + 4, at1, out_a, choices[0], &nchoices[0]) != 0
            || capture_choices(ncommon + 4, at2, out_b, choices[1], &nchoices[1]) != 0) {
            fprintf(stderr, "batch self-test: batched search failed\n");
            return 1;
        }
        if (lines_match_except_search(out_a, out_b) < 2
            || nchoices[0] != nchoices[1]
            || memcmp(choices[0], choices[1], (size_t)nchoices[0] * sizeof(int)) != 0) {
            fprintf(stderr, "batch self-test: T=1 and T=2 disagree\n");
            return 1;
        }
        if (capture_choices(ncommon + 4, at4, out_b, choices[2], &nchoices[2]) != 0) {
            fprintf(stderr, "batch self-test: T=4 search failed\n");
            return 1;
        }
        if (lines_match_except_search(out_a, out_b) < 2
            || nchoices[0] != nchoices[2]
            || memcmp(choices[0], choices[2], (size_t)nchoices[0] * sizeof(int)) != 0) {
            fprintf(stderr, "batch self-test: T=4 disagrees with T=1\n");
            return 1;
        }
        if (capture_choices(ncommon + 2, ascalar, out_b, choices[3], &nchoices[3]) != 0) {
            fprintf(stderr, "batch self-test: scalar search failed\n");
            return 1;
        }
        decisions = nchoices[0] < nchoices[3] ? nchoices[0] : nchoices[3];
        if (nchoices[0] != nchoices[3]) {
            fprintf(stderr, "batch self-test: scalar decisions %d, batched %d\n",
                    nchoices[3], nchoices[0]);
            return 1;
        }
        for (i = 0; i < decisions; ++i) if (choices[0][i] != choices[3][i]) differed++;
        if (bitwise && (differed != 0 || lines_match_except_search(out_a, out_b) < 2)) {
            fprintf(stderr, "batch self-test: bitwise kernel but %d/%d choices differ from scalar\n",
                    differed, decisions);
            return 1;
        }
        if (decisions > 0 && (double)differed / (double)decisions > 0.01) {
            fprintf(stderr, "batch self-test: %d/%d choices differ from scalar\n", differed, decisions);
            return 1;
        }
        if (bitwise)
            printf("batch self-test ok\nlogits bitwise\n");
        else
            printf("batch self-test ok\nlogits max_abs %g\nsearch choices differ %d/%d\n",
                   (double)max_abs, differed, decisions);
    }
    remove(bin_path);
    remove(json_path);
    remove(out_a);
    remove(out_b);
    rmdir(dir);
    return 0;
}

static void frame_norm(FiceFrame *dst, const FiceFrame *src) {
    *dst = *src;
    dst->f[0].data = NULL;
    dst->f[1].data = NULL;
}

/* The fields Task 8.9 names. NULL means those fields match. */
static const char *present_diff(const FiceFrame *est, const FiceFrame *live) {
    int i;
    if (est->frame != live->frame) return "frame";
    if (est->n_proj != live->n_proj) return "n_proj";
    for (i = 0; i < 2; ++i) {
        if (est->f[i].x != live->f[i].x) return "x";
        if (est->f[i].y != live->f[i].y) return "y";
        if (est->f[i].hp != live->f[i].hp) return "hp";
        if (est->f[i].energy != live->f[i].energy) return "energy";
        if (est->f[i].action != live->f[i].action) return "action";
        if (est->f[i].remaining_frame != live->f[i].remaining_frame) return "remaining_frame";
    }
    return NULL;
}

typedef struct {
    FiceFrame frame;
    int decision_tick;
    int n_hist;
    FiceKey hist[FICE_INPUT_LIMIT][2];
    int latched[2];
} ParticleSig;

static void particle_sig(ParticleSig *s, const Env *env) {
    memset(s, 0, sizeof(*s));
    frame_norm(&s->frame, &env->game.s);
    s->decision_tick = env->decision_tick;
    s->n_hist = env->game.n_hist;
    memcpy(s->hist, env->game.hist, sizeof(s->hist));
    s->latched[0] = env->latched_action[0];
    s->latched[1] = env->latched_action[1];
}

typedef struct {
    FicePolicy *live, *roll_self, *roll_opp, *belief;
    RolloutScratch *scratch;
    Env env;
    float obs[FICE_OBS_SIZE], obs2[FICE_OBS_SIZE];
    float action, action2, reward, reward2, terminal, terminal2;
    unsigned char mask[FICE_NUM_MACROS], mask2[FICE_NUM_MACROS];
    unsigned int policy_rng;
    unsigned int game_seed;
    int seat, bot;
} HonestHarness;

static int honest_guard_mode;
static int guard_catch_n, guard_catch_bad, guard_holds;

static void honest_close(HonestHarness *h) {
    fice_policy_free(h->live);
    fice_policy_free(h->roll_self);
    fice_policy_free(h->roll_opp);
    fice_policy_free(h->belief);
    free(h->scratch);
    h->live = h->roll_self = h->roll_opp = h->belief = NULL;
    h->scratch = NULL;
}

static int honest_open(HonestHarness *h, const char *bin, int seat, int bot,
                       int rounds, int round_frames, int delay, unsigned int seed, int boost_hp) {
    char err[256];
    memset(h, 0, sizeof(*h));
    h->live = fice_policy_load(bin, err, (int)sizeof(err));
    h->roll_self = fice_policy_load(bin, err, (int)sizeof(err));
    h->roll_opp = fice_policy_load(bin, err, (int)sizeof(err));
    h->belief = fice_policy_load(bin, err, (int)sizeof(err));
    h->scratch = calloc(1, sizeof(*h->scratch));
    if (h->live == NULL || h->roll_self == NULL || h->roll_opp == NULL || h->belief == NULL
        || h->scratch == NULL) {
        fprintf(stderr, "honest self-test: load failed %s\n", err);
        honest_close(h);
        return -1;
    }
    set_up(&h->env, h->obs, &h->action, &h->reward, &h->terminal, h->mask,
           h->obs2, &h->action2, &h->reward2, &h->terminal2, h->mask2,
           "third_party/FightingICE7.1/data/characters", "ZEN", "ZEN", seed,
           rounds, round_frames, delay, 4, 0, 0);
    puf_set_policy_seat(&h->env, seat);
    if (boost_hp) {
        h->env.game.cfg.max_hp[0] = 1000000;
        h->env.game.cfg.max_hp[1] = 1000000;
        h->env.game.s.f[0].hp = 1000000;
        h->env.game.s.f[1].hp = 1000000;
    }
    if (honest_guard_mode) {
        h->env.guard_mode = honest_guard_mode;
        h->env.guard_margin = 400;
        h->env.guard_seat = seat;
    }
    h->policy_rng = seed ^ UINT32_C(0x9E3779B9);
    h->game_seed = seed;
    h->seat = seat;
    h->bot = bot;
    return 0;
}

/* 16.0b. Set by guard_wrapper_self_test. The harness wraps the policy seat in
 * G2 with a range wide enough to always fire, notes each hold on the search
 * record, and (with catch_trace_on) compares every catch-up step's own key to
 * the key the real env applied on that frame. */

/* mode 0: leakage. Fix the records, mutate the live present, and require
 * the particles and the action to match. mode 1: --honest-truth against
 * the live present, and the oracle's choice on decisions whose rebuild
 * matched. */
static int honest_run(HonestHarness *h, int mode, int *out_n, int *out_exact,
                      const char **first, int *out_oracle_bad, int *out_boundary,
                      int *out_unexplained, int *out_choice_diff) {
    size_t nbytes = fice_policy_state_size(h->live);
    void *pre_l = malloc(nbytes), *pre_b = malloc(nbytes);
    void *post_l = malloc(nbytes), *post_b = malloc(nbytes);
    Env *backup = malloc(sizeof(Env));
    int decisions = 0;
    int opp = 1 - h->seat;
    if (pre_l == NULL || pre_b == NULL || post_l == NULL || post_b == NULL || backup == NULL) return -1;
    *out_n = 0;
    *out_exact = 0;
    *out_oracle_bad = 0;
    *out_boundary = 0;
    *out_unexplained = 0;
    *out_choice_diff = 0;
    *first = NULL;
    honest_clear(fs);
    fice_policy_reset(h->live);
    fice_policy_reset(h->belief);
    while (!h->env.boundary_reached) {
        if (h->env.decision_tick % h->env.action_repeat == 0) {
            double ms = 0.0;
            int choice;
            unsigned int pre_rng;
            if ((mode == 0 && honest_ready(fs, &h->env)) || mode == 1 || mode == 2) {
                int ready = honest_ready(fs, &h->env);
                fice_policy_state_save(h->live, pre_l);
                fice_policy_state_save(h->belief, pre_b);
                pre_rng = h->policy_rng;
                memcpy(backup, &h->env, sizeof(Env));
                if (mode == 2) honest_proto = 0;
                choice = search_choose(fs, h->scratch, h->live, h->roll_self, h->roll_opp, h->belief,
                                       &h->env, h->seat, opp, &h->policy_rng, h->game_seed,
                                       0, decisions, &ms);
                if (ready && mode == 0) {
                    ParticleSig sig[8], sig2[8];
                    int p, choice2;
                    int np = honest_p < 8 ? honest_p : 8;
                    for (p = 0; p < np; ++p) particle_sig(&sig[p], &honest_particles[p].env);
                    fice_policy_state_save(h->live, post_l);
                    fice_policy_state_save(h->belief, post_b);
                    fice_policy_state_load(h->live, pre_l);
                    fice_policy_state_load(h->belief, pre_b);
                    h->policy_rng = pre_rng;
                    h->env.game.s.f[opp].x += 40;
                    h->env.game.s.f[opp].y += 5;
                    h->env.game.s.f[opp].hp -= 25;
                    if (h->env.game.n_hist > 0)
                        h->env.game.hist[h->env.game.n_hist - 1][opp] =
                            (FiceKey)(h->env.game.hist[h->env.game.n_hist - 1][opp] ^ 0x7);
                    h->env.latched_action[opp] ^= 3;
                    h->env.game.delay_ring[h->env.game.s.frame % (FICE_DELAY_MAX + 1)].f[opp].x += 9;
                    choice2 = search_choose(fs, h->scratch, h->live, h->roll_self, h->roll_opp, h->belief,
                                            &h->env, h->seat, opp, &h->policy_rng, h->game_seed,
                                            0, decisions, &ms);
                    for (p = 0; p < np; ++p) particle_sig(&sig2[p], &honest_particles[p].env);
                    memcpy(&h->env, backup, sizeof(Env));
                    fice_policy_state_load(h->live, post_l);
                    fice_policy_state_load(h->belief, post_b);
                    (*out_n)++;
                    if (h->env.game.s.round >= 2
                        && h->env.game.s.frame < h->env.delay + h->env.action_repeat)
                        *out_boundary = 1;
                    if (choice != choice2) {
                        fprintf(stderr, "honest leak: action %d vs %d at decision %d\n",
                                choice, choice2, decisions);
                        free(pre_l); free(pre_b); free(post_l); free(post_b); free(backup);
                        return -1;
                    }
                    for (p = 0; p < np; ++p) {
                        if (memcmp(&sig[p], &sig2[p], sizeof(sig[p])) != 0) {
                            fprintf(stderr, "honest leak: particle %d changed at decision %d\n",
                                    p, decisions);
                            free(pre_l); free(pre_b); free(post_l); free(post_b); free(backup);
                            return -1;
                        }
                    }
                } else if (ready && mode == 1) {
                    const char *diff;
                    if (honest_guard_mode && fs->catch_trace_on) {
                        int n_ring = h->env.own_ring_n[h->seat];
                        int c;
                        for (c = 0; c < fs->catch_n && c < h->env.delay; ++c) {
                            int idx = n_ring - h->env.delay + c;
                            if (idx < 0) continue;
                            guard_catch_n++;
                            if (fs->catch_keys[c] != h->env.own_ring[h->seat][idx]) guard_catch_bad++;
                        }
                    }
                    int choice_o;
                    int saved_p = honest_p, saved_truth = honest_truth;
                    FiceFrame est;
                    frame_norm(&est, &honest_particles[0].env.game.s);
                    diff = present_diff(&est, &h->env.game.s);
                    (*out_n)++;
                    if (diff == NULL) (*out_exact)++;
                    else {
                        HonestAt *past_at = honest_at_get(fs, fs->latest - h->env.delay);
                        if (*first == NULL) *first = diff;
                        if (past_at == NULL || (past_at->opp_next_key == 0 && !past_at->opp_hist_nonzero))
                            (*out_unexplained)++;
                    }
                    fice_policy_state_save(h->live, post_l);
                    fice_policy_state_save(h->belief, post_b);
                    fice_policy_state_load(h->live, pre_l);
                    fice_policy_state_load(h->belief, pre_b);
                    h->policy_rng = pre_rng;
                    honest_p = 0;
                    honest_truth = 0;
                    choice_o = search_choose(fs, h->scratch, h->live, h->roll_self, h->roll_opp, h->belief,
                                             &h->env, h->seat, opp, &h->policy_rng, h->game_seed,
                                             0, decisions, &ms);
                    honest_p = saved_p;
                    honest_truth = saved_truth;
                    fice_policy_state_load(h->live, post_l);
                    fice_policy_state_load(h->belief, post_b);
                    if (choice != choice_o) (*out_choice_diff)++;
                    if (diff == NULL && choice != choice_o) (*out_oracle_bad)++;
                } else if (ready && mode == 2) {
                    int choice_b;
                    unsigned int post_rng = h->policy_rng;
                    int fails = honest_proto_fail;
                    fice_policy_state_save(h->live, post_l);
                    fice_policy_state_save(h->belief, post_b);
                    fice_policy_state_load(h->live, pre_l);
                    fice_policy_state_load(h->belief, pre_b);
                    h->policy_rng = pre_rng;
                    memcpy(&h->env, backup, sizeof(Env));
                    honest_proto = 1;
                    choice_b = search_choose(fs, h->scratch, h->live, h->roll_self, h->roll_opp, h->belief,
                                             &h->env, h->seat, opp, &h->policy_rng, h->game_seed,
                                             0, decisions, &ms);
                    honest_proto = 0;
                    fice_policy_state_load(h->live, post_l);
                    fice_policy_state_load(h->belief, post_b);
                    h->policy_rng = post_rng;
                    memcpy(&h->env, backup, sizeof(Env));
                    (*out_n)++;
                    if (choice == choice_b) (*out_exact)++;
                    if (honest_proto_fail != fails) (*out_unexplained)++;
                }
            } else {
                choice = search_choose(fs, h->scratch, h->live, h->roll_self, h->roll_opp, h->belief,
                                       &h->env, h->seat, opp, &h->policy_rng, h->game_seed,
                                       0, decisions, &ms);
            }
            {
                int opp_action;
                if (honest_opp_policy != NULL)
                    opp_action = fice_policy_act(honest_opp_policy, h->env.agents[opp].observations,
                                                 h->env.masks[opp], &honest_opp_rng);
                else
                    opp_action = fice_bot_act_state(h->bot, fice_env_view(&h->env), opp,
                                                    h->env.masks[opp], &h->env.rng,
                                                    &h->env.bot_state[opp]);
                if (h->seat == 0) {
                    h->action = (float)choice;
                    h->action2 = (float)opp_action;
                } else {
                    h->action2 = (float)choice;
                    h->action = (float)opp_action;
                }
                honest_note_actions(fs, h->env.decision_tick, choice, opp_action);
            }
            decisions++;
        } else {
            fice_policy_observe(h->live, h->env.agents[h->seat].observations,
                                h->env.masks[h->seat], &h->policy_rng);
            fice_policy_observe(h->belief, h->env.agents[opp].observations,
                                h->env.masks[opp], NULL);
            if (honest_opp_policy != NULL)
                fice_policy_observe(honest_opp_policy, h->env.agents[opp].observations,
                                    h->env.masks[opp], &honest_opp_rng);
        }
        int hr_decision = h->env.decision_tick % h->env.action_repeat == 0;
        int hr_tick = h->env.decision_tick;
        puf_step(&h->env);
        if (honest_guard_mode && hr_decision) {
            honest_note_hold(fs, hr_tick, h->env.guard_dec_on[h->seat], h->env.guard_dec_key[h->seat]);
            if (h->env.guard_dec_on[h->seat]) guard_holds++;
        }
        if (h->env.boundary_reached || h->env.round_boundary_reached) {
            if (h->env.round_boundary_reached) {
                fice_policy_reset(h->live);
                fice_policy_reset(h->belief);
                if (honest_opp_policy != NULL) fice_policy_reset(honest_opp_policy);
            }
            honest_clear(fs);
        } else {
            honest_note_frame(fs, &h->env, h->seat);
        }
    }
    free(pre_l); free(pre_b); free(post_l); free(post_b); free(backup);
    return 0;
}

static int header_has(const char *path, const char *needle) {
    FILE *f = fopen(path, "r");
    char line[1024];
    if (f == NULL) return 0;
    if (fgets(line, sizeof(line), f) == NULL) {
        fclose(f);
        return 0;
    }
    fclose(f);
    return strstr(line, needle) != NULL;
}

/* 16.0b acceptance: with the wrapper on, the search's catch-up applies the
 * keys the wrapper sent, frame for frame, and the rebuilt present is exact.
 * The negative control replays the recorded action instead and must fail. */
static int guard_wrapper_self_test(void) {
    char dir[] = "/tmp/oice-guard-XXXXXX";
    char bin_path[256], json_path[256];
    HonestHarness h;
    int n = 0, exact = 0, oracle_bad = 0, boundary = 0, unexplained = 0, choice_diff = 0;
    const char *first = NULL;
    int pass, seat;
    if (mkdtemp(dir) == NULL) return 1;
    snprintf(bin_path, sizeof(bin_path), "%s/weights.bin", dir);
    snprintf(json_path, sizeof(json_path), "%s/weights.json", dir);
    if (write_tiny_checkpoint(bin_path, json_path) != 0) return 1;
    search_on = 1;
    search_batched = 1;
    search_threads = 1;
    search_k = 2;
    search_n = 1;
    search_h = 8;
    honest_p = 1;
    honest_truth = 1;
    for (seat = 0; seat < 2; ++seat) {
        for (pass = 0; pass < 2; ++pass) {
            honest_guard_mode = FICE_GUARD_G2;
            guard_catch_n = guard_catch_bad = guard_holds = 0;
            fs->catch_trace_on = 1;
            fs->catch_ignore_hold = pass;
            if (honest_open(&h, bin_path, seat, 0, 1, 120, 14, 1, 1) != 0) return 1;
            if (honest_run(&h, 1, &n, &exact, &first, &oracle_bad, &boundary, &unexplained,
                           &choice_diff) != 0) {
                honest_close(&h);
                return 1;
            }
            honest_close(&h);
            fs->catch_trace_on = 0;
            fs->catch_ignore_hold = 0;
            honest_guard_mode = FICE_GUARD_OFF;
            if (guard_holds < 4 || guard_catch_n < 4 * 14) {
                fprintf(stderr, "guard catch-up: seat %d holds %d catch-up keys %d\n",
                        seat, guard_holds, guard_catch_n);
                return 1;
            }
            if (pass == 0) {
                if (guard_catch_bad != 0 || exact != n || n < 1) {
                    fprintf(stderr, "guard catch-up: seat %d wrong keys %d of %d, rebuild exact %d/%d first %s\n",
                            seat, guard_catch_bad, guard_catch_n, exact, n, first != NULL ? first : "-");
                    return 1;
                }
                printf("guard catch-up seat %d: %d keys equal the keys sent, rebuild exact %d/%d, holds %d\n",
                       seat, guard_catch_n, exact, n, guard_holds);
            } else {
                if (guard_catch_bad == 0) {
                    fprintf(stderr, "guard catch-up: negative control did not fail (seat %d)\n", seat);
                    return 1;
                }
                printf("guard catch-up seat %d negative control: %d of %d keys differ, rebuild exact %d/%d\n",
                       seat, guard_catch_bad, guard_catch_n, exact, n);
            }
        }
    }
    search_workers_release(fs);
    honest_release(fs);
    honest_p = 0;
    honest_truth = 0;
    remove(bin_path);
    remove(json_path);
    rmdir(dir);
    return 0;
}

/* Task 16.1b. The four hold actions in the env: the key sent on all four frames of a
 * decision, the seat's mask, the wrapper's precedence, and the v6 observation block. */
static int hold_self_test(void) {
    const char *chars = "third_party/FightingICE7.1/data/characters";
    Env env;
    float obs[2][FICE_OBS_SIZE] = {{0}}, action[2], reward[2], terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS];
    FiceKey keys[4], expect;
    int hold, front, step, i;
    /* the key function and the hold mask, both facings and both states */
    for (hold = FICE_HOLD_BACK; hold <= FICE_HOLD_DOWN; ++hold) {
        for (front = 0; front < 2; ++front) {
            FiceKey back = front ? FICE_KEY_L : FICE_KEY_R, forward = front ? FICE_KEY_R : FICE_KEY_L;
            expect = hold == FICE_HOLD_BACK ? back : hold == FICE_HOLD_DOWN_BACK ? (FiceKey)(back | FICE_KEY_D)
                   : hold == FICE_HOLD_FORWARD ? forward : FICE_KEY_D;
            if (fice_action_keys4(hold, front != 0, keys) != 4) return 1;
            for (i = 0; i < 4; ++i) if (keys[i] != expect) return 1;
        }
    }
    {
        unsigned char m[FICE_NUM_HOLDS];
        fice_hold_mask(FICE_S_STAND, 1, m);
        if (m[0] != 1 || m[1] != 1 || m[2] != 1 || m[3] != 1) return 1;
        fice_hold_mask(FICE_S_AIR, 1, m);
        if (m[0] != 1 || m[1] != 0 || m[2] != 0 || m[3] != 0) return 1;
        fice_hold_mask(FICE_S_STAND, 0, m);
        if (m[0] | m[1] | m[2] | m[3]) return 1;
        if (fice_action_keys4(FICE_NUM_MACROS, true, keys) != -1) return 1;
        if (fice_action_keys4(14, true, keys) != 1 || keys[0] != FICE_KEY_B || keys[3] != 0) return 1;
    }
    for (front = 0; front < 3; ++front) {
        /* front 0: holds off for the seat. 1: on. 2: on, with the wrapper in range. */
        int hold_seen = 0;
        set_up(&env, obs[0], &action[0], &reward[0], &terminal[0], mask[0],
               obs[1], &action[1], &reward[1], &terminal[1], mask[1],
               chars, "ZEN", "ZEN", 3, 1, 200, 14, 4, 0, 1);
        env.obs_spec = 6;
        env.obs_width = FICE_OBS_SIZE;
        fice_env_init_scratch(&env);
        env.hold_enabled[0] = front >= 1;
        if (front == 2) { env.guard_mode = FICE_GUARD_G1; env.guard_margin = 400; env.guard_seat = 0; }
        puf_reset(&env);
        if (front == 1) {
            /* Task 16.1b. A pool slot that swaps to a masked member clears the built mask at once. */
            if (!mask[0][FICE_HOLD_BACK] || !mask[0][FICE_HOLD_DOWN_BACK]) return 1;
            puf_set_hold_enabled(&env, 0, 0);
            for (i = FICE_NUM_ISSUABLE; i < FICE_NUM_MACROS; ++i)
                if (mask[0][i] || env.masks[0][i]) { fprintf(stderr, "stale hold bit %d\n", i); return 1; }
            if (mask[0][0] != 1 && mask[0][0] != 0) return 1;
            puf_set_hold_enabled(&env, 0, 1);
            puf_reset(&env);
            if (!mask[0][FICE_HOLD_BACK]) { fprintf(stderr, "hold bit not rebuilt\n"); return 1; }
        }
        for (step = 0; step < 120; ++step) {
            int decision = env.decision_tick % env.action_repeat == 0;
            int want = front == 2 ? FICE_HOLD_FORWARD : FICE_HOLD_DOWN_BACK;
            if (decision) {
                action[0] = (float)want;
                action[1] = 0.0f;
                if ((front == 0) != (mask[0][want] == 0)) {
                    fprintf(stderr, "hold mask %d seat flag %d\n", mask[0][want], front);
                    return 1;
                }
            }
            puf_step(&env);
            if (decision && env.decision_tick > 0) {
                int n = env.own_ring_n[0];
                /* the four applied keys of the decision that just ran */
                if (front == 0) {
                    /* a masked hold is not played: the env falls back to neutral */
                    if (env.latched_action[0] != 0) { fprintf(stderr, "masked hold was latched\n"); return 1; }
                } else if (front == 1 && n >= 1) {
                    FiceKey want_key = fice_hold_key(want, env.game.s.f[0].front);
                    if (env.latched_action[0] != want || !env.hold_on[0] || env.hold_key[0] != want_key) {
                        fprintf(stderr, "hold not latched\n");
                        return 1;
                    }
                    hold_seen++;
                } else if (front == 2 && !fice_env_view(&env)->empty) {
                    /* the wrapper decides after the hold expanded and replaces it: G1 treats a hold
                     * as a non-attack, in range it sends down-back whatever the policy held */
                    FiceKey back = env.game.s.f[0].front ? FICE_KEY_L : FICE_KEY_R;
                    if (!(env.guard_info[0] & FICE_GUARD_OVERRIDE) || env.hold_key[0] != (FiceKey)(back | FICE_KEY_D)
                        || env.latched_action[0] != want) {
                        fprintf(stderr, "wrapper did not replace the hold: info %d key %d\n",
                                env.guard_info[0], (int)env.hold_key[0]);
                        return 1;
                    }
                    hold_seen++;
                }
            }
            if (env.boundary_reached) break;
        }
        if (front >= 1 && hold_seen < 4) { fprintf(stderr, "holds seen %d\n", hold_seen); return 1; }
    }
    /* four applied keys per hold decision, and the wrapper replacing a hold */
    {
        FiceKey applied[8];
        int got = 0, decisions = 0;
        set_up(&env, obs[0], &action[0], &reward[0], &terminal[0], mask[0],
               obs[1], &action[1], &reward[1], &terminal[1], mask[1],
               chars, "ZEN", "ZEN", 3, 1, 200, 14, 4, 0, 1);
        env.hold_enabled[0] = 1;
        puf_reset(&env);
        for (step = 0; step < 24 && decisions < 2; ++step) {
            if (env.decision_tick % env.action_repeat == 0) {
                action[0] = (float)FICE_HOLD_BACK;
                action[1] = 0.0f;
                decisions++;
            }
            puf_step(&env);
            if (env.own_ring_n[0] > 0 && decisions >= 1 && got < 8)
                applied[got++] = env.own_ring[0][env.own_ring_n[0] - 1];
        }
        for (i = 0; i < 4; ++i)
            if (applied[i] != fice_hold_key(FICE_HOLD_BACK, true)) {
                fprintf(stderr, "applied key %d is %d, want %d\n", i, (int)applied[i],
                        (int)fice_hold_key(FICE_HOLD_BACK, true));
                return 1;
            }
    }
    printf("hold self-test ok\n");
    return 0;
}

static int honest_self_test(void) {
    char dir[] = "/tmp/oice-honest-XXXXXX";
    char bin_path[256], json_path[256], path_a[256], path_b[256];
    HonestHarness h;
    int n = 0, exact = 0, oracle_bad = 0, boundary = 0, unexplained = 0, choice_diff = 0;
    const char *first = NULL;
    int status;
    if (mkdtemp(dir) == NULL) return 1;
    snprintf(bin_path, sizeof(bin_path), "%s/weights.bin", dir);
    snprintf(json_path, sizeof(json_path), "%s/weights.json", dir);
    snprintf(path_a, sizeof(path_a), "%s/a.txt", dir);
    snprintf(path_b, sizeof(path_b), "%s/b.txt", dir);
    if (write_tiny_checkpoint(bin_path, json_path) != 0) return 1;
    search_on = 1;
    search_batched = 1;
    search_threads = 1;
    search_k = 2;
    search_n = 2;
    search_h = 4;
    honest_p = 2;
    honest_truth = 0;
    if (honest_open(&h, bin_path, 0, 0, 2, 80, 14, 1, 1) != 0) return 1;
    if (honest_run(&h, 0, &n, &exact, &first, &oracle_bad, &boundary, &unexplained, &choice_diff) != 0) {
        honest_close(&h);
        return 1;
    }
    honest_close(&h);
    if (n < 20 || !boundary) {
        fprintf(stderr, "honest leak: %d decisions, post-boundary %d\n", n, boundary);
        return 1;
    }
    printf("honest leak %d decisions post-boundary %d\n", n, boundary);

    honest_truth = 1;
    honest_p = 1;
    search_k = 2;
    search_n = 1;
    search_h = 8;
    if (honest_open(&h, bin_path, 0, 0, 1, 80, 14, 1, 1) != 0) return 1;
    if (honest_run(&h, 1, &n, &exact, &first, &oracle_bad, &boundary, &unexplained, &choice_diff) != 0) {
        honest_close(&h);
        return 1;
    }
    honest_close(&h);
    if (n < 1 || exact != n || oracle_bad != 0) {
        fprintf(stderr, "honest rebuild bot0 seat0 %d/%d oracle-bad %d first %s\n",
                exact, n, oracle_bad, first != NULL ? first : "-");
        return 1;
    }
    printf("honest rebuild bot0 seat0 %d/%d\n", exact, n);

    if (honest_open(&h, bin_path, 1, 0, 1, 80, 14, 2, 1) != 0) return 1;
    if (honest_run(&h, 1, &n, &exact, &first, &oracle_bad, &boundary, &unexplained, &choice_diff) != 0) {
        honest_close(&h);
        return 1;
    }
    honest_close(&h);
    if (n < 1 || exact != n || oracle_bad != 0) {
        fprintf(stderr, "honest rebuild bot0 seat1 %d/%d oracle-bad %d first %s\n",
                exact, n, oracle_bad, first != NULL ? first : "-");
        return 1;
    }
    printf("honest rebuild bot0 seat1 %d/%d\n", exact, n);

    first = NULL;
    if (honest_open(&h, bin_path, 0, 8, 1, 400, 14, 3, 0) != 0) return 1;
    if (honest_run(&h, 1, &n, &exact, &first, &oracle_bad, &boundary, &unexplained, &choice_diff) != 0) {
        honest_close(&h);
        return 1;
    }
    honest_close(&h);
    if (n < 1 || oracle_bad != 0 || unexplained != 0
        || (first != NULL && strcmp(first, "frame") == 0)) {
        fprintf(stderr, "honest rebuild bot8 %d/%d oracle-bad %d unexplained %d first %s\n",
                exact, n, oracle_bad, unexplained, first != NULL ? first : "-");
        return 1;
    }
    if (n > 0 && exact * 20 >= n * 19)
        printf("honest rebuild bot8 %d/%d\n", exact, n);
    else
        printf("honest rebuild bot8 %d/%d below target first %s (opponent hist fill rule, unexplained %d)\n",
               exact, n, first != NULL ? first : "-", unexplained);
    printf("honest oracle actions differ %d/%d\n", choice_diff, n);

    search_workers_release(fs);
    honest_release(fs);
    honest_p = 0;
    honest_truth = 0;
    {
        char *t1[] = {
            "env_eval", "--policy", "checkpoint", "--weights", bin_path,
            "--bot", "0", "--episodes", "1", "--seed", "1",
            "--rounds", "1", "--round-frames", "40", "--delay", "14",
            "--search", "2,2,4", "--honest", "2", "--search-threads", "1", NULL
        };
        char *t4[] = {
            "env_eval", "--policy", "checkpoint", "--weights", bin_path,
            "--bot", "0", "--episodes", "1", "--seed", "1",
            "--rounds", "1", "--round-frames", "40", "--delay", "14",
            "--search", "2,2,4", "--honest", "2", "--search-threads", "4", NULL
        };
        char *oracle[] = {
            "env_eval", "--policy", "checkpoint", "--weights", bin_path,
            "--bot", "0", "--episodes", "1", "--seed", "1",
            "--rounds", "1", "--round-frames", "8", "--delay", "0",
            "--search", "1,1,0", NULL
        };
        char *seat1[] = {
            "env_eval", "--policy", "checkpoint", "--weights", bin_path,
            "--opponent-weights", bin_path, "--seat", "1",
            "--episodes", "1", "--seed", "1",
            "--rounds", "1", "--round-frames", "8", "--delay", "0",
            "--search", "1,1,0", NULL
        };
        char *bad_n[] = {
            "env_eval", "--policy", "checkpoint", "--weights", bin_path,
            "--bot", "0", "--episodes", "1", "--seed", "1",
            "--search", "1,1,0", "--honest", "2", NULL
        };
        char *bad_flag[] = {
            "env_eval", "--policy", "checkpoint", "--weights", bin_path,
            "--bot", "0", "--episodes", "1", "--seed", "1",
            "--honest", "1", NULL
        };
        status = capture_eval((int)(sizeof(t1) / sizeof(t1[0])) - 1, t1, path_a);
        if (status != 0 || !header_has(path_a, " honest 2")) {
            fprintf(stderr, "honest self-test: threads 1 header/run failed (%d)\n", status);
            return 1;
        }
        status = capture_eval((int)(sizeof(t4) / sizeof(t4[0])) - 1, t4, path_b);
        if (status != 0 || lines_match_except_search(path_a, path_b) < 2) {
            fprintf(stderr, "honest self-test: T=1 and T=4 diverged\n");
            return 1;
        }
        status = capture_eval((int)(sizeof(oracle) / sizeof(oracle[0])) - 1, oracle, path_a);
        if (status != 0 || header_has(path_a, " honest ") || !header_has(path_a, " threads ")) {
            fprintf(stderr, "honest self-test: oracle header changed\n");
            return 1;
        }
        status = quiet_eval((int)(sizeof(seat1) / sizeof(seat1[0])) - 1, seat1);
        if (status != 0) {
            fprintf(stderr, "honest self-test: --seat 1 milestone search exited %d\n", status);
            return 1;
        }
        if (quiet_eval((int)(sizeof(bad_n) / sizeof(bad_n[0])) - 1, bad_n) == 0
            || quiet_eval((int)(sizeof(bad_flag) / sizeof(bad_flag[0])) - 1, bad_flag) == 0) {
            fprintf(stderr, "honest self-test: an illegal --honest was accepted\n");
            return 1;
        }
    }

    if (write_arch_checkpoint(bin_path, json_path, 256, 4) != 0) return 1;
    {
        const char *settings[] = {"3,4,16", "4,8,32"};
        const char *ps[] = {"1", "4"};
        int s, p;
        printf("honest timing 256x4 bot8 delay 14 round 80 threads 4\n");
        for (s = 0; s < 2; ++s) {
            for (p = 0; p < 2; ++p) {
                char *timing[] = {
                    "env_eval", "--policy", "checkpoint", "--weights", bin_path,
                    "--bot", "8", "--episodes", "1", "--seed", "1",
                    "--rounds", "1", "--round-frames", "80", "--delay", "14",
                    "--search", (char *)settings[s], "--honest", (char *)ps[p],
                    "--search-threads", "4", NULL
                };
                FILE *out;
                char line[1024], last[1024];
                status = capture_eval((int)(sizeof(timing) / sizeof(timing[0])) - 1, timing, path_a);
                if (status != 0) {
                    fprintf(stderr, "honest timing: %s P=%s exited %d\n", settings[s], ps[p], status);
                    return 1;
                }
                out = fopen(path_a, "r");
                last[0] = '\0';
                if (out == NULL) return 1;
                while (fgets(line, sizeof(line), out) != NULL) {
                    if (strncmp(line, "HEADER ", 7) != 0) snprintf(last, sizeof(last), "%s", line);
                }
                fclose(out);
                {
                    char *cut = strrchr(last, ' ');
                    printf("search_ms %s P=%s %s", settings[s], ps[p], cut != NULL ? cut + 1 : last);
                }
            }
        }
    }
    search_workers_release(fs);
    honest_release(fs);
    remove(bin_path);
    remove(json_path);
    remove(path_a);
    remove(path_b);
    rmdir(dir);
    printf("honest self-test ok\n");
    return 0;
}

/* Fields fice_step reads off the frame. hist is the caller's, not the wire.
 * Character-data constants (motions, graphic size) are read and are not
 * recovered from the record. */
static const char *proto_attack_field(const FiceAttack *got, const FiceAttack *want, const char *name) {
    if (got->current_hit_area.left != want->current_hit_area.left) return name;
    if (got->current_hit_area.right != want->current_hit_area.right) return name;
    if (got->current_hit_area.top != want->current_hit_area.top) return name;
    if (got->current_hit_area.bottom != want->current_hit_area.bottom) return name;
    if (got->speed_x != want->speed_x || got->speed_y != want->speed_y) return name;
    if (got->active != want->active || got->current_frame != want->current_frame) return name;
    if (got->hit_damage != want->hit_damage || got->guard_damage != want->guard_damage) return name;
    if (got->attack_type != want->attack_type) return name;
    if (got->impact_x != want->impact_x || got->impact_y != want->impact_y) return name;
    if (got->give_energy != want->give_energy || got->give_guard_recov != want->give_guard_recov) return name;
    if (got->down_prop != want->down_prop || got->start_up != want->start_up) return name;
    if (got->setting_hit_area.left != want->setting_hit_area.left) return name;
    if (got->setting_speed_x != want->setting_speed_x || got->setting_speed_y != want->setting_speed_y) return name;
    if (got->start_add_energy != want->start_add_energy || got->hit_add_energy != want->hit_add_energy) return name;
    if (got->guard_add_energy != want->guard_add_energy) return name;
    return NULL;
}

static const char *proto_frame_field(const FiceFrame *got, const FiceFrame *want) {
    int player, slot, i;
    const char *field;
    if (got->frame != want->frame) return "frame";
    if (got->round != want->round) return "round";
    if (got->round_frames != want->round_frames) return "round_frames";
    for (player = 0; player < 2; ++player) {
        const FiceFighter *a = &got->f[player];
        const FiceFighter *b = &want->f[player];
        if (a->x != b->x) return "x";
        if (a->y != b->y) return "y";
        if (a->hp != b->hp) return "hp";
        if (a->energy != b->energy) return "energy";
        if (a->speed_x != b->speed_x || a->speed_y != b->speed_y) return "speed";
        if (a->remaining_frame != b->remaining_frame) return "remaining_frame";
        if (a->state != b->state) return "state";
        if (a->action != b->action) return "action";
        if (a->front != b->front) return "front";
        if (a->control != b->control) return "control";
        if (a->hit_confirm != b->hit_confirm) return "hit_confirm";
        if (a->hit_count != b->hit_count) return "hit_count";
        if (a->last_hit_frame != b->last_hit_frame) return "last_hit_frame";
        if (a->has_attack != b->has_attack) return "has_attack";
        if (a->has_attack && (field = proto_attack_field(&a->attack, &b->attack, "attack")) != NULL)
            return field;
    }
    if (got->n_proj != want->n_proj) return "n_proj";
    for (i = 0; i < got->n_proj; ++i) {
        if ((field = proto_attack_field(&got->proj[i], &want->proj[i], "proj")) != NULL) return field;
    }
    for (player = 0; player < 2; ++player) {
        for (slot = 0; slot < 3; ++slot) {
            if (got->observer_proj_present[player][slot] != want->observer_proj_present[player][slot])
                return "observer_proj_present";
            if (got->observer_proj_updates[player][slot] != want->observer_proj_updates[player][slot])
                return "observer_proj_updates";
            if (got->observer_proj_live[player][slot] != want->observer_proj_live[player][slot])
                return "observer_proj_live";
            if (got->observer_proj_hit[player][slot] != want->observer_proj_hit[player][slot])
                return "observer_proj_hit";
            if (!got->observer_proj_present[player][slot]) continue;
            field = proto_attack_field(&got->observer_proj[player][slot],
                                       &want->observer_proj[player][slot], "observer_proj");
            if (field != NULL) return field;
        }
    }
    return NULL;
}

typedef struct {
    FiceFrame present;
    int32_t n_hist;
    FiceKey hist[FICE_INPUT_LIMIT][2];
    FiceKey k0, k1;
    int decision_tick;
} ProtoRec;

static int proto_decode(FiceGame *dst, const FiceCharData *c0, const FiceCharData *c1,
                        const FiceFrame *src, FiceFrame *out) {
    unsigned char wire[439];
    FiceConfig cfg;
    int n = fice_wire_size();
    fice_config_default(&cfg);
    if (src->round_frames > 0) cfg.round_frames = src->round_frames;
    fice_init(dst, &cfg, c0, c1);
    if (n > (int)sizeof(wire) || fice_wire_from_frame(src, 0, wire, n) != 0) return -1;
    if (fice_state_from_wire(dst, 0, wire, n, 0, NULL, 0, NULL, NULL, 0, NULL, NULL) != 0) return -1;
    *out = dst->s;
    return 0;
}

static int proto_catchup(FiceGame *dst, const FiceCharData *c0, const FiceCharData *c1,
                         const ProtoRec *rec, int at, int steps, int seat) {
    unsigned char wire[439];
    FiceConfig cfg;
    FiceKey own_hist[FICE_INPUT_LIMIT], opp_hist[FICE_INPUT_LIMIT];
    FiceKey own_keys[256], opp_keys[256];
    int n = fice_wire_size();
    int n_hist = rec[at].n_hist;
    int opp = 1 - seat;
    int i;
    if (steps < 0 || steps > 256) return -1;
    fice_config_default(&cfg);
    if (rec[at].present.round_frames > 0) cfg.round_frames = rec[at].present.round_frames;
    fice_init(dst, &cfg, c0, c1);
    if (n > (int)sizeof(wire) || fice_wire_from_frame(&rec[at].present, seat, wire, n) != 0) return -1;
    for (i = 0; i < n_hist; ++i) {
        own_hist[i] = rec[at].hist[i][seat];
        opp_hist[i] = rec[at].hist[i][opp];
    }
    for (i = 0; i < steps; ++i) {
        own_keys[i] = seat == 0 ? rec[at + 1 + i].k0 : rec[at + 1 + i].k1;
        opp_keys[i] = seat == 0 ? rec[at + 1 + i].k1 : rec[at + 1 + i].k0;
    }
    return fice_state_from_wire(dst, seat, wire, n, steps, own_hist, n_hist, opp_hist,
                                NULL, 0, steps > 0 ? own_keys : NULL, steps > 0 ? opp_keys : NULL);
}

static int proto_play(Env *env, FicePolicy *pol, FicePolicy *opp, int bot,
                      unsigned int *prng, unsigned int *orng, ProtoRec *rec, int cap) {
    int n = 0;
    while (!env->boundary_reached && n < cap) {
        if (env->decision_tick % env->action_repeat == 0) {
            int a0 = fice_policy_act(pol, env->agents[0].observations, env->masks[0], prng);
            int a1 = opp != NULL
                ? fice_policy_act(opp, env->agents[1].observations, env->masks[1], orng)
                : fice_bot_act_state(bot, fice_env_view(env), 1, env->masks[1],
                                     &env->rng, &env->bot_state[1]);
            env->agents[0].actions[0] = (float)a0;
            env->agents[1].actions[0] = (float)a1;
        } else {
            fice_policy_observe(pol, env->agents[0].observations, env->masks[0], prng);
            if (opp != NULL)
                fice_policy_observe(opp, env->agents[1].observations, env->masks[1], orng);
        }
        puf_step(env);
        if (env->boundary_reached || env->round_boundary_reached) break;
        rec[n].present = env->game.s;
        rec[n].n_hist = env->game.n_hist;
        if (rec[n].n_hist > FICE_INPUT_LIMIT) rec[n].n_hist = FICE_INPUT_LIMIT;
        memcpy(rec[n].hist, env->game.hist, sizeof(rec[n].hist));
        rec[n].k0 = rec[n].n_hist > 0 ? env->game.hist[env->game.n_hist - 1][0] : 0;
        rec[n].k1 = rec[n].n_hist > 0 ? env->game.hist[env->game.n_hist - 1][1] : 0;
        rec[n].decision_tick = env->decision_tick;
        n++;
    }
    return n;
}

static int proto_measure(FicePolicy *pol, FicePolicy *opp, int bot, unsigned int seed, const char *label) {
    Env env;
    float obs[FICE_OBS_SIZE], obs2[FICE_OBS_SIZE];
    float action = 0, action2 = 0, reward = 0, reward2 = 0, terminal = 0, terminal2 = 0;
    unsigned char mask[FICE_NUM_MACROS], mask2[FICE_NUM_MACROS];
    unsigned int prng = seed ^ UINT32_C(0x9E3779B9), orng = seed ^ UINT32_C(0x85EBCA6B);
    ProtoRec *rec;
    FiceGame *scratch;
    int n, i, exact = 0, xy = 0, s14n = 0, s14e = 0, s15n = 0, s15e = 0;
    const char *trip = NULL, *first14 = NULL, *first15 = NULL;
    const char *chars = "third_party/FightingICE7.1/data/characters";
    rec = calloc(400, sizeof(*rec));
    scratch = calloc(1, sizeof(*scratch));
    if (rec == NULL || scratch == NULL) return 1;
    fice_policy_reset(pol);
    if (opp != NULL) fice_policy_reset(opp);
    set_up(&env, obs, &action, &reward, &terminal, mask,
           obs2, &action2, &reward2, &terminal2, mask2,
           chars, "ZEN", "ZEN", seed, 1, 400, 14, 4, 0, 0);
    puf_set_policy_seat(&env, 0);
    n = proto_play(&env, pol, opp, bot, &prng, &orng, rec, 400);
    for (i = 0; i < n; ++i) {
        FiceFrame out;
        const char *field;
        int both;
        if (proto_decode(scratch, &env.chars[0], &env.chars[1], &rec[i].present, &out) != 0) {
            if (trip == NULL) trip = "decode";
            continue;
        }
        both = out.f[0].x == rec[i].present.f[0].x && out.f[1].x == rec[i].present.f[1].x &&
               out.f[0].y == rec[i].present.f[0].y && out.f[1].y == rec[i].present.f[1].y;
        if (both) xy++;
        field = proto_frame_field(&out, &rec[i].present);
        if (field == NULL) exact++;
        else if (trip == NULL) trip = field;
        if (rec[i].decision_tick % 4 != 0 || rec[i].present.frame < 14) continue;
        if (rec[i].present.frame != i) continue;
        if (proto_catchup(scratch, &env.chars[0], &env.chars[1], rec, i - 14, 14, 0) == 0) {
            field = present_diff(&scratch->s, &rec[i].present);
            s14n++;
            if (field == NULL) s14e++;
            else if (first14 == NULL) first14 = field;
        }
        if (i + 1 < n && proto_catchup(scratch, &env.chars[0], &env.chars[1], rec, i - 14, 15, 0) == 0) {
            field = present_diff(&scratch->s, &rec[i + 1].present);
            s15n++;
            if (field == NULL) s15e++;
            else if (first15 == NULL) first15 = field;
        }
    }
    printf("proto round-trip %s frames %d exact %d first %s x y %d/%d\n",
           label, n, exact, trip != NULL ? trip : "-", xy, n);
    printf("proto stepping 14 %s %d/%d first %s\n", label, s14e, s14n, first14 != NULL ? first14 : "-");
    printf("proto stepping 15 %s %d/%d first %s (state one frame past the present)\n",
           label, s15e, s15n, first15 != NULL ? first15 : "-");
    free(rec);
    free(scratch);
    if (n < 1 || xy != n) return 1;
    return 0;
}

/* Task 8.10b. One env_eval episode's wires, keys and controller, played
 * through fice_search_*. The actions match search_choose on that episode,
 * and a second object replaying the same record matches again.
 * Task 8.10b2. FICE_SEARCH_SO dlopens libfice.so for those calls, so the
 * check is the rebuilt bridge rather than the in-process copy.
 * FICE_SEARCH_PARITY_THREADS sets T for both sides (default 1). */
/* 17.4b1. 1: the v8 parity test plays three short rounds with env.read_scope round, and the shadow and the bridge
 * tracker
 * are reset at each round boundary the way the bridge resets them. */
static int parity_round_scope = 0;

static int search_parity_self_test(const char *bin_path) {
    const char *chars = "third_party/FightingICE7.1/data/characters";
    enum { FRAMES = 160 };
    typedef FiceSearch *(*SoCreate)(const char *, const char *, const char *,
                                   const char *, int, int, int, int, int, int,
                                   unsigned int);
    typedef int (*SoObserve)(FiceSearch *, const void *, int, int, const void *);
    typedef int (*SoDecide)(FiceSearch *, const unsigned char *, int *);
    typedef void (*SoReset)(FiceSearch *);
    typedef void (*SoFree)(FiceSearch *);
    typedef int (*SoDiagEnable)(FiceSearch *, int);
    typedef int (*SoDiagGet)(const FiceSearch *, FiceSearchDiag *, size_t);
    SoCreate so_create = fice_search_create;
    SoObserve so_observe = fice_search_observe;
    SoDecide so_decide = fice_search_decide;
    SoReset so_reset = fice_search_round_reset;
    SoFree so_free = fice_search_free;
    SoDiagEnable so_diag_enable = fice_search_diag_enable;
    SoDiagGet so_diag_get = fice_search_diag_get;
    void *so_handle = NULL;
    const char *so_path = getenv("FICE_SEARCH_SO");
    const char *thr = getenv("FICE_SEARCH_PARITY_THREADS");
    int threads = 1;
    typedef struct {
        unsigned char wire[512];
        int wire_len;
        int key;
        int decision;
        int action;
        int round_start;   /* 17.4b1: a round boundary was crossed just before this frame */
        FiceCtrl ctrl;
        unsigned char mask[FICE_NUM_MACROS];
    } Rec;
    Rec rec[FRAMES];
    Env env;
    float obs[2][FICE_OBS_SIZE], action[2], reward[2], terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS];
    FiceSearch *search;
    FicePolicy *live, *roll_self, *roll_opp, *belief;
    RolloutScratch *scratch;
    unsigned int policy_rng;
    char err[256];
    int n = 0, decisions = 0, i;
    live = fice_policy_load(bin_path, err, (int)sizeof(err));
    roll_self = fice_policy_load(bin_path, err, (int)sizeof(err));
    roll_opp = fice_policy_load(bin_path, err, (int)sizeof(err));
    belief = fice_policy_load(bin_path, err, (int)sizeof(err));
    scratch = calloc(1, sizeof(*scratch));
    if (live == NULL || roll_self == NULL || roll_opp == NULL || belief == NULL || scratch == NULL) {
        fprintf(stderr, "search parity: load failed %s\n", err);
        return 1;
    }
    if (so_path != NULL && so_path[0] != '\0') {
        so_handle = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
        if (so_handle == NULL) {
            fprintf(stderr, "search parity: dlopen %s: %s\n", so_path, dlerror());
            return 1;
        }
        so_create = (SoCreate)dlsym(so_handle, "fice_search_create");
        so_observe = (SoObserve)dlsym(so_handle, "fice_search_observe");
        so_decide = (SoDecide)dlsym(so_handle, "fice_search_decide");
        so_reset = (SoReset)dlsym(so_handle, "fice_search_round_reset");
        so_free = (SoFree)dlsym(so_handle, "fice_search_free");
        so_diag_enable = (SoDiagEnable)dlsym(so_handle, "fice_search_diag_enable");
        so_diag_get = (SoDiagGet)dlsym(so_handle, "fice_search_diag_get");
        if (so_create == NULL || so_observe == NULL || so_decide == NULL ||
            so_reset == NULL || so_free == NULL || so_diag_enable == NULL
            || so_diag_get == NULL) {
            fprintf(stderr, "search parity: dlsym failed: %s\n", dlerror());
            dlclose(so_handle);
            return 1;
        }
    }
    if (thr != NULL && thr[0] != '\0') threads = atoi(thr);
    if (threads < 1) threads = 1;
    search_k = 2;
    search_n = 1;
    search_h = 4;
    search_threads = threads;
    search_batched = 1;
    honest_p = 1;
    honest_proto = 1;
    honest_truth = 0;
    fs->latest = -1;
    fs->seed = 1u;
    policy_rng = 1u ^ UINT32_C(0x9E3779B9);
    set_up(&env, obs[0], &action[0], &reward[0], &terminal[0], mask[0],
           obs[1], &action[1], &reward[1], &terminal[1], mask[1],
           chars, "ZEN", "ZEN", 1, parity_round_scope ? 3 : 1,
           parity_round_scope ? 56 : fice_policy_obs_spec(live) == 8 ? 160 : 80, 14, 4, 0, 0);
    env.read_scope_round = parity_round_scope;
    /* Task 16.1c. A v7 net reads a v7 row; the shadow's rows must equal the env's. */
    int v7 = fice_policy_obs_spec(live) == 7;
    int row_checks = 0, rows_with_lever = 0, rows_with_hold_hist = 0;
    if (v7) {
        env.obs_spec = 7;
        env.obs_width = FICE_OBS_V7_SIZE;
        env.hold_enabled[0] = fice_policy_hold_actions(live);
        puf_reset(&env);
    }
    /* Task 16.10a. A v8 net reads v3 plus the opponent-reading block: the shadow's rows (both seats) must
     * equal the env's, and so must the bridge's tracker fed the same wire frames. */
    int v8 = fice_policy_obs_spec(live) == 8;
    int v8_rows = 0, v8_starts = 0;
    FiceRead bridge_read;
    fice_read_reset(&bridge_read);
    if (v8) {
        env.obs_spec = 8;
        env.obs_width = FICE_OBS_V8_SIZE;
        puf_reset(&env);
    }
    search = so_create(bin_path, chars, "ZEN", "ZEN", 0, 2, 1, 4, 1, threads, 1u);
    if (search == NULL) {
        fprintf(stderr, "search parity: create failed\n");
        return 1;
    }
    if (parity_round_scope && so_handle == NULL && fice_search_set_read_scope(search, 1) != 0) {
        fprintf(stderr, "search parity: set_read_scope failed\n");
        return 1;
    }
    if (so_diag_enable(search, 1) != 0) {
        fprintf(stderr, "search parity: diag enable failed\n");
        so_free(search);
        return 1;
    }
    int round_starts = 0, round_start_pending = 0;
    while (!env.boundary_reached && n < FRAMES) {
        const FiceFrame *view = fice_env_view(&env);
        int decision = env.decision_tick % env.action_repeat == 0;
        int live_action = -1;
        double ms = 0.0;
        rec[n].round_start = round_start_pending;
        round_start_pending = 0;
        rec[n].wire_len = fice_wire_size();
        rec[n].decision = decision;
        rec[n].ctrl = fice_env_ctrl(&env, 0);
        /* The bridge passes the previous emission, not the key this
         * call is about to send. */
        rec[n].key = rec[n].ctrl.valid ? rec[n].ctrl.key : 0;
        memcpy(rec[n].mask, env.masks[0], sizeof(rec[n].mask));
        if (fice_wire_from_frame(view, 0, rec[n].wire, rec[n].wire_len) != 0) {
            fprintf(stderr, "search parity: wire failed at frame %d\n", n);
            so_free(search);
            return 1;
        }
        if (decision) {
            int opp = fice_bot_act_state(FICE_BOT_IDLE, view, 1, env.masks[1],
                                         &env.rng, &env.bot_state[1]);
            live_action = search_choose(fs, scratch, live, roll_self, roll_opp, belief, &env, 0, 1,
                                        &policy_rng, 1u, 0, decisions, &ms);
            honest_note_actions(fs, env.decision_tick, live_action, opp);
            action[0] = (float)live_action;
            action[1] = (float)opp;
        } else {
            fice_policy_observe(live, env.agents[0].observations, env.masks[0], &policy_rng);
            {
                float blind[FICE_OBS_SIZE];
                fice_obs_from_frame_pending(view, 1, NULL, NULL, blind);
                fice_policy_observe(belief, blind, env.masks[1], NULL);
            }
        }
        if (so_observe(search, rec[n].wire, rec[n].wire_len, rec[n].key, &rec[n].ctrl) != 0) {
            fprintf(stderr, "search parity: observe failed at frame %d\n", n);
            so_free(search);
            return 1;
        }
        if (v8 && so_handle == NULL) {
            const RolloutScratch *sh = search->shadow;
            float wire_row[FICE_OBS_SIZE];
            int seat;
            for (seat = 0; seat < 2; ++seat) {
                float want[FICE_OBS_SIZE];
                memcpy(want, seat == 0 ? env.agents[0].observations : env.agents[1].observations,
                       FICE_OBS_V8_SIZE * sizeof(float));
                if (seat == 1) {
                    /* The opponent's shadow row is the blind row (no pending inputs) plus its own block. */
                    memset(want, 0, sizeof(want));
                    fice_obs_from_frame_pending(view, 1, NULL, NULL, want);
                    fice_read_fill(&env.read[1], want + FICE_OBS_V8_BLOCK);
                }
                if (memcmp(sh->obs[seat], want, FICE_OBS_V8_SIZE * sizeof(float)) != 0) {
                    int j;
                    for (j = 0; j < FICE_OBS_V8_SIZE; ++j)
                        if (sh->obs[seat][j] != want[j]) break;
                    fprintf(stderr, "search parity: v8 row of seat %d differs at frame %d, column %d "
                            "(shadow %g env %g)\n", seat, n, j, (double)sh->obs[seat][j], (double)want[j]);
                    so_free(search);
                    return 1;
                }
            }
            if (fice_read_update_wire(&bridge_read, rec[n].wire, rec[n].wire_len, 0) != 0) return 1;
            memcpy(wire_row, env.agents[0].observations, FICE_OBS_V8_SIZE * sizeof(float));
            fice_read_fill(&bridge_read, wire_row + FICE_OBS_V8_BLOCK);
            if (memcmp(wire_row, env.agents[0].observations, FICE_OBS_V8_SIZE * sizeof(float)) != 0) {
                fprintf(stderr, "search parity: the bridge tracker's block differs from the env's at frame %d\n", n);
                so_free(search);
                return 1;
            }
            /* The state a rollout particle copies from the shadow is the env's state (the particle then steps with
             * the env's own code, which acceptance 1 compares row for row). */
            for (seat = 0; seat < 2; ++seat) {
                const FiceRead *a1 = &sh->env.read[seat], *b1 = &env.read[seat];
                if (memcmp(a1->n, b1->n, sizeof(a1->n)) != 0 || memcmp(a1->share, b1->share, sizeof(a1->share)) != 0
                    || a1->pend_class != b1->pend_class || a1->saw_guard != b1->saw_guard
                    || a1->saw_drop != b1->saw_drop || a1->gaps != 0) {
                    fprintf(stderr, "search parity: the shadow's tracker for seat %d differs at frame %d\n", seat, n);
                    so_free(search);
                    return 1;
                }
            }
            v8_rows++;
            if (env.agents[0].observations[FICE_OBS_V8_BLOCK + 15] != 0.0f) v8_starts++;
        }
        if (v7 && so_handle == NULL) {
            /* Acceptance 2: the rows the search's live and belief nets read equal the env's. The
             * live row is the env's own row; the opponent's is the blind row (no history). */
            const RolloutScratch *sh = search->shadow;
            float blind[FICE_OBS_SIZE];
            memset(blind, 0, sizeof(blind));
            fice_obs_from_frame_pending(view, 1, NULL, NULL, blind);
            fice_env_fill_v7_view(view, 1, NULL, 0, NULL, blind);
            if (memcmp(sh->obs[0], env.agents[0].observations, FICE_OBS_V7_SIZE * sizeof(float)) != 0 ||
                memcmp(sh->obs[1], blind, FICE_OBS_V7_SIZE * sizeof(float)) != 0) {
                int j;
                for (j = 0; j < FICE_OBS_V7_SIZE; ++j)
                    if (sh->obs[0][j] != env.agents[0].observations[j]) break;
                fprintf(stderr, "search parity: v7 row differs at frame %d (live first %d: shadow %g env %g; "
                        "blind %s)\n", n, j, j < FICE_OBS_V7_SIZE ? (double)sh->obs[0][j] : 0.0,
                        j < FICE_OBS_V7_SIZE ? (double)env.agents[0].observations[j] : 0.0,
                        memcmp(sh->obs[1], blind, FICE_OBS_V7_SIZE * sizeof(float)) ? "differs" : "equal");
                so_free(search);
                return 1;
            }
            row_checks++;
            {
                const float *blk = env.agents[0].observations + FICE_OBS_V7_BLOCK;
                int j;
                for (j = 0; j < 40; ++j) if (j % 9 != 4 && j < 36 && blk[j] != 0.0f) { rows_with_lever++; break; }
                for (j = 40; j < 52; ++j) if (blk[j] != 0.0f) { rows_with_hold_hist++; break; }
            }
            /* Acceptance 1: the calls the bridge agent makes (the wire builder, then the v7 block from
             * its own applied keys, which are the env's ring) give the env's row, bit for bit. */
            {
                float wire_row[FICE_OBS_SIZE];
                FicePending pend = fice_env_pending(&env, 0);
                memset(wire_row, 0, sizeof(wire_row));
                if (fice_obs_from_wire_pending(rec[n].wire, rec[n].wire_len, 0, &rec[n].ctrl, &pend,
                                               fice_super_cost(chars, "ZEN"), wire_row) != 0 ||
                    fice_obs_fill_v7_wire(rec[n].wire, rec[n].wire_len, 0, env.own_ring[0], env.own_ring_n[0],
                                          &pend, wire_row) != 0 ||
                    memcmp(wire_row, env.agents[0].observations, FICE_OBS_V7_SIZE * sizeof(float)) != 0) {
                    fprintf(stderr, "search parity: the wire-built v7 row differs from the env's at frame %d\n", n);
                    so_free(search);
                    return 1;
                }
            }
        }
        if (decision) {
            FiceSearchDiag diag;
            int got = so_decide(search, rec[n].mask, NULL);
            rec[n].action = got;
            if (got != live_action) {
                fprintf(stderr, "search parity: frame %d env_eval %d search %d\n",
                        n, live_action, got);
                so_free(search);
                return 1;
            }
            if (so_diag_get(search, &diag, sizeof(diag)) != 0
                || diag.core.chosen_action != got) {
                fprintf(stderr, "search parity: frame %d diagnostic key disagrees\n", n);
                so_free(search);
                return 1;
            }
            decisions++;
        }
        puf_step(&env);
        if (env.boundary_reached || env.round_boundary_reached) honest_clear(fs);
        else honest_note_frame(fs, &env, 0);
        if (parity_round_scope && env.round_boundary_reached) {
            /* What the bridge does at round_end: the policies and the search restart, and with read scope round so
             * do the shadow's trackers (inside so_reset) and the bridge's own tracker. */
            fice_policy_reset(live);
            fice_policy_reset(roll_self);
            fice_policy_reset(roll_opp);
            fice_policy_reset(belief);
            so_reset(search);
            fice_read_reset(&bridge_read);
            round_start_pending = 1;
            round_starts++;
        }
        n++;
    }
    if (parity_round_scope && round_starts < 2) {
        fprintf(stderr, "search parity: only %d round boundaries were crossed (3 rounds expected)\n", round_starts);
        return 1;
    }
    search_workers_release(fs);
    honest_release(fs);
    fice_policy_free(live);
    fice_policy_free(roll_self);
    fice_policy_free(roll_opp);
    fice_policy_free(belief);
    free(scratch);
    so_reset(search);
    so_free(search);
    search = so_create(bin_path, chars, "ZEN", "ZEN", 0, 2, 1, 4, 1, threads, 1u);
    if (search == NULL) return 1;
    if (parity_round_scope && so_handle == NULL && fice_search_set_read_scope(search, 1) != 0) return 1;
    for (i = 0; i < n; ++i) {
        int got;
        if (rec[i].round_start) so_reset(search);
        if (so_observe(search, rec[i].wire, rec[i].wire_len, rec[i].key, &rec[i].ctrl) != 0) {
            fprintf(stderr, "search parity: replay observe failed at %d\n", i);
            so_free(search);
            return 1;
        }
        if (!rec[i].decision) continue;
        got = so_decide(search, rec[i].mask, NULL);
        if (got != rec[i].action) {
            fprintf(stderr, "search parity: frame %d action %d replay %d\n", i, rec[i].action, got);
            so_free(search);
            return 1;
        }
    }
    so_free(search);
    if (so_handle != NULL) dlclose(so_handle);
    if (decisions < 1) {
        fprintf(stderr, "search parity: no decisions\n");
        return 1;
    }
    printf("search parity %d frames %d decisions%s\n", n, decisions, v7 ? " (v7 rows checked)" : "");
    if (parity_round_scope) {
        printf("read scope round: %d round boundaries, shadow, bridge tracker and env rows identical\n",
               round_starts);
    }
    if (v8) printf("v8 rows: %d checked, %d with a start in flight\n", v8_rows, v8_starts);
    if (v8 && so_handle == NULL && (v8_rows < n || v8_starts == 0)) {
        fprintf(stderr, "search parity: the v8 rows were not all checked or never held a start\n");
        return 1;
    }
    if (v7) printf("v7 rows: %d with a non-neutral lever, %d with a hold in the macro history\n",
                   rows_with_lever, rows_with_hold_hist);
    if (v7 && so_handle == NULL && (rows_with_lever == 0 || rows_with_hold_hist == 0)) {
        fprintf(stderr, "search parity: the v7 rows never used a lever or a hold, so they proved nothing\n");
        return 1;
    }
    if (v7 && so_handle == NULL && row_checks < n) {
        fprintf(stderr, "search parity: only %d of %d v7 rows were checked\n", row_checks, n);
        return 1;
    }
    return 0;
}

static int honest_proto_self_test(void) {
    char dir[] = "/tmp/oice-proto-XXXXXX";
    char bin_path[256], json_path[256], path_a[256];
    HonestHarness h;
    FicePolicy *pol, *opp;
    char err[256];
    int episode, n = 0, exact = 0, oracle_bad = 0, boundary = 0, unexplained = 0, choice_diff = 0;
    const char *first = NULL;
    int status;
    printf("proto fields: frame round round_frames x y hp energy speed remaining_frame "
           "state action front control hit_confirm hit_count last_hit_frame has_attack "
           "attack n_proj proj observer_proj\n");
    if (mkdtemp(dir) == NULL) return 1;
    snprintf(bin_path, sizeof(bin_path), "%s/weights.bin", dir);
    snprintf(json_path, sizeof(json_path), "%s/weights.json", dir);
    snprintf(path_a, sizeof(path_a), "%s/a.txt", dir);
    if (write_tiny_checkpoint(bin_path, json_path) != 0) return 1;
    if (search_parity_self_test(bin_path) != 0) return 1;
    pol = fice_policy_load(bin_path, err, (int)sizeof(err));
    opp = fice_policy_load(bin_path, err, (int)sizeof(err));
    if (pol == NULL || opp == NULL) {
        fprintf(stderr, "proto self-test: load failed %s\n", err);
        return 1;
    }
    for (episode = 0; episode < 5; ++episode) {
        char label[32];
        snprintf(label, sizeof(label), "bot8 ep %d", episode);
        if (proto_measure(pol, NULL, 8, (unsigned int)(1 + episode), label) != 0) return 1;
    }
    if (proto_measure(pol, opp, 0, 7, "milestone") != 0) return 1;
    fice_policy_free(pol);
    fice_policy_free(opp);

    search_on = 1;
    search_batched = 1;
    search_threads = 1;
    search_k = 2;
    search_n = 2;
    search_h = 4;
    honest_p = 2;
    honest_truth = 0;
    honest_proto = 1;
    honest_proto_fail = 0;
    honest_opp_policy = NULL;
    if (honest_open(&h, bin_path, 0, 0, 2, 80, 14, 1, 1) != 0) return 1;
    if (honest_run(&h, 0, &n, &exact, &first, &oracle_bad, &boundary, &unexplained, &choice_diff) != 0) {
        fprintf(stderr, "proto leak failed\n");
        honest_close(&h);
        return 1;
    }
    honest_close(&h);
    if (n < 1 || !boundary || honest_proto_fail != 0) {
        fprintf(stderr, "proto leak: decisions %d boundary %d decode fails %d\n",
                n, boundary, honest_proto_fail);
        return 1;
    }
    printf("proto leak %d decisions post-boundary %d\n", n, boundary);

    honest_proto = 0;
    honest_proto_fail = 0;
    search_k = 2;
    search_n = 2;
    search_h = 4;
    honest_p = 2;
    if (honest_open(&h, bin_path, 0, 8, 1, 400, 14, 1, 0) != 0) return 1;
    if (honest_run(&h, 2, &n, &exact, &first, &oracle_bad, &boundary, &unexplained, &choice_diff) != 0) {
        honest_close(&h);
        return 1;
    }
    honest_close(&h);
    printf("proto search agreement bot8 %d/%d decode fails %d\n", exact, n, unexplained);
    if (n < 1 || unexplained != 0) return 1;

    honest_opp_policy = fice_policy_load(bin_path, err, (int)sizeof(err));
    honest_opp_rng = 7;
    if (honest_opp_policy == NULL) return 1;
    if (honest_open(&h, bin_path, 0, 0, 1, 400, 14, 7, 0) != 0) return 1;
    if (honest_run(&h, 2, &n, &exact, &first, &oracle_bad, &boundary, &unexplained, &choice_diff) != 0) {
        honest_close(&h);
        fice_policy_free(honest_opp_policy);
        honest_opp_policy = NULL;
        return 1;
    }
    honest_close(&h);
    fice_policy_free(honest_opp_policy);
    honest_opp_policy = NULL;
    printf("proto search agreement milestone %d/%d decode fails %d\n", exact, n, unexplained);
    if (n < 1 || unexplained != 0) return 1;

    {
        char *ok[] = {
            "env_eval", "--policy", "checkpoint", "--weights", bin_path,
            "--bot", "0", "--episodes", "1", "--seed", "1",
            "--rounds", "1", "--round-frames", "20", "--delay", "14",
            "--search", "1,1,0", "--honest", "1", "--honest-proto", "1", NULL
        };
        char *bare[] = {
            "env_eval", "--policy", "checkpoint", "--weights", bin_path,
            "--bot", "0", "--episodes", "1", "--seed", "1",
            "--search", "1,1,0", "--honest-proto", "1", NULL
        };
        status = capture_eval((int)(sizeof(ok) / sizeof(ok[0])) - 1, ok, path_a);
        if (status != 0 || !header_has(path_a, " honest 1 proto")) {
            fprintf(stderr, "proto self-test: header missing proto (%d)\n", status);
            return 1;
        }
        if (quiet_eval((int)(sizeof(bare) / sizeof(bare[0])) - 1, bare) == 0) {
            fprintf(stderr, "proto self-test: --honest-proto without --honest was accepted\n");
            return 1;
        }
        {
            char *last[] = {
                "env_eval", "--policy", "checkpoint", "--weights", bin_path,
                "--bot", "0", "--episodes", "1", "--seed", "1",
                "--rounds", "1", "--round-frames", "20", "--delay", "14",
                "--search", "1,1,0", "--honest", "1", "--honest-proto", NULL
            };
            char *truth[] = {
                "env_eval", "--policy", "checkpoint", "--weights", bin_path,
                "--bot", "0", "--episodes", "1", "--seed", "1",
                "--rounds", "1", "--round-frames", "20", "--delay", "14",
                "--search", "1,1,0", "--honest", "1", "--honest-truth", NULL
            };
            status = capture_eval((int)(sizeof(last) / sizeof(last[0])) - 1, last, path_a);
            if (status != 0 || !header_has(path_a, " honest 1 proto")) {
                fprintf(stderr, "proto self-test: --honest-proto last did not parse (%d)\n", status);
                return 1;
            }
            status = capture_eval((int)(sizeof(truth) / sizeof(truth[0])) - 1, truth, path_a);
            if (status != 0 || !header_has(path_a, " honest 1") || header_has(path_a, " proto")) {
                fprintf(stderr, "proto self-test: --honest-truth last did not parse (%d)\n", status);
                return 1;
            }
        }
    }
    search_workers_release(fs);
    honest_release(fs);
    honest_p = 0;
    honest_proto = 0;
    remove(bin_path);
    remove(json_path);
    remove(path_a);
    rmdir(dir);
    printf("honest proto self-test ok\n");
    return 0;
}

/* Task 8.10c. Replay one recorded bridge game through the in-process search
 * and through libfice.so. Every decision must equal the action the bridge
 * took. The file is the plain text tools/diag_810c.py writes. */
static int replay_header_int(FILE *f, const char *key, int *out) {
    char line[512], got[32];
    if (fgets(line, (int)sizeof(line), f) == NULL) return -1;
    if (sscanf(line, "%31s %d", got, out) != 2 || strcmp(got, key) != 0) return -1;
    return 0;
}

static int replay_header_uint(FILE *f, const char *key, unsigned int *out) {
    char line[512], got[32];
    if (fgets(line, (int)sizeof(line), f) == NULL) return -1;
    if (sscanf(line, "%31s %u", got, out) != 2 || strcmp(got, key) != 0) return -1;
    return 0;
}

static int replay_header_str(FILE *f, const char *key, char *out, int outlen) {
    char line[1200], got[32], value[1024];
    if (fgets(line, (int)sizeof(line), f) == NULL) return -1;
    if (sscanf(line, "%31s %1023s", got, value) != 2 || strcmp(got, key) != 0) return -1;
    if ((int)strlen(value) >= outlen) return -1;
    memcpy(out, value, strlen(value) + 1);
    return 0;
}

static int replay_unhex(const char *text, unsigned char *out, int n) {
    int i;
    if ((int)strlen(text) != n * 2) return -1;
    for (i = 0; i < n; ++i) {
        char hi = text[i * 2], lo = text[i * 2 + 1];
        int h, l;
        if (hi >= '0' && hi <= '9') h = hi - '0';
        else if (hi >= 'a' && hi <= 'f') h = hi - 'a' + 10;
        else if (hi >= 'A' && hi <= 'F') h = hi - 'A' + 10;
        else return -1;
        if (lo >= '0' && lo <= '9') l = lo - '0';
        else if (lo >= 'a' && lo <= 'f') l = lo - 'a' + 10;
        else if (lo >= 'A' && lo <= 'F') l = lo - 'A' + 10;
        else return -1;
        out[i] = (unsigned char)((h << 4) | l);
    }
    return 0;
}

/* weights_override replaces the record's checkpoint. Without the record's
 * weights the decisions differ from the bridge's, so check_actions is 0 and
 * only the in-process and .so copies are compared with each other. Both
 * modes require that every catch-up decision found its record. */
static int search_java_replay(const char *path, const char *weights_override, int check_actions) {
    typedef FiceSearch *(*SoCreate)(const char *, const char *, const char *,
                                   const char *, int, int, int, int, int, int,
                                   unsigned int);
    typedef int (*SoObserve)(FiceSearch *, const void *, int, int, const void *);
    typedef int (*SoDecide)(FiceSearch *, const unsigned char *, int *);
    typedef void (*SoReset)(FiceSearch *);
    typedef void (*SoFree)(FiceSearch *);
    typedef unsigned int (*SoRng)(const FiceSearch *);
    typedef int (*SoMisses)(const FiceSearch *);
    FILE *f;
    char weights[512], chars[512], c1[32], c2[32], line[2048];
    unsigned int seed = 0;
    int seat = 0, k = 0, n = 0, h = 0, p = 0, threads = 0;
    int wire_n, calls = 0, decisions = 0, round = 0, last_tick = -1;
    const char *so_path;
    void *so_handle = NULL;
    SoCreate so_create;
    SoObserve so_observe;
    SoDecide so_decide;
    SoReset so_reset;
    SoFree so_free;
    SoRng so_rng;
    SoMisses so_misses;
    int miss_in, miss_so;
    FiceSearch *inproc, *so;
    f = fopen(path, "r");
    if (f == NULL) {
        fprintf(stderr, "java replay: open %s failed\n", path);
        return 1;
    }
    if (replay_header_uint(f, "seed", &seed) || replay_header_int(f, "seat", &seat) ||
        replay_header_int(f, "k", &k) || replay_header_int(f, "n", &n) ||
        replay_header_int(f, "h", &h) || replay_header_int(f, "p", &p) ||
        replay_header_int(f, "threads", &threads) ||
        replay_header_str(f, "weights", weights, (int)sizeof(weights)) ||
        replay_header_str(f, "chars", chars, (int)sizeof(chars)) ||
        replay_header_str(f, "c1", c1, (int)sizeof(c1)) ||
        replay_header_str(f, "c2", c2, (int)sizeof(c2))) {
        fprintf(stderr, "java replay: bad header\n");
        fclose(f);
        return 1;
    }
    if (weights_override != NULL) {
        if ((int)strlen(weights_override) >= (int)sizeof(weights)) {
            fclose(f);
            return 1;
        }
        memcpy(weights, weights_override, strlen(weights_override) + 1);
    }
    so_path = getenv("FICE_SEARCH_SO");
    if (so_path == NULL || so_path[0] == '\0') so_path = "engine/build/libfice.so";
    so_handle = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
    if (so_handle == NULL) {
        fprintf(stderr, "java replay: dlopen %s: %s\n", so_path, dlerror());
        fclose(f);
        return 1;
    }
    so_create = (SoCreate)dlsym(so_handle, "fice_search_create");
    so_observe = (SoObserve)dlsym(so_handle, "fice_search_observe");
    so_decide = (SoDecide)dlsym(so_handle, "fice_search_decide");
    so_reset = (SoReset)dlsym(so_handle, "fice_search_round_reset");
    so_free = (SoFree)dlsym(so_handle, "fice_search_free");
    so_rng = (SoRng)dlsym(so_handle, "fice_search_policy_rng");
    so_misses = (SoMisses)dlsym(so_handle, "fice_search_honest_misses");
    if (so_create == NULL || so_observe == NULL || so_decide == NULL ||
        so_reset == NULL || so_free == NULL || so_rng == NULL || so_misses == NULL) {
        fprintf(stderr, "java replay: dlsym failed: %s\n", dlerror());
        dlclose(so_handle);
        fclose(f);
        return 1;
    }
    wire_n = fice_wire_size();
    inproc = fice_search_create(weights, chars, c1, c2, seat, k, n, h, p, threads, seed);
    so = so_create(weights, chars, c1, c2, seat, k, n, h, p, threads, seed);
    if (inproc == NULL || so == NULL) {
        fprintf(stderr, "java replay: create failed\n");
        if (inproc != NULL) fice_search_free(inproc);
        if (so != NULL) so_free(so);
        dlclose(so_handle);
        fclose(f);
        return 1;
    }
    while (fgets(line, (int)sizeof(line), f) != NULL) {
        if (line[0] == 'R') {
            fice_search_round_reset(inproc);
            so_reset(so);
            round++;
            continue;
        }
        if (line[0] == 'O') {
            int tick, own_key, ctrl_action, ctrl_key, phase, repeat, valid;
            unsigned int rng = 0;
            char hex[1200];
            unsigned char wire[512];
            FiceCtrl ctrl;
            if (sscanf(line, "O %d %d %d %d %d %d %d %u %1199s",
                       &tick, &own_key, &ctrl_action, &ctrl_key, &phase, &repeat,
                       &valid, &rng, hex) != 9 ||
                replay_unhex(hex, wire, wire_n) != 0) {
                fprintf(stderr, "java replay: bad observe line at call %d\n", calls);
                fice_search_free(inproc);
                so_free(so);
                dlclose(so_handle);
                fclose(f);
                return 1;
            }
            memset(&ctrl, 0, sizeof(ctrl));
            ctrl.action = ctrl_action;
            ctrl.key = (FiceKey)(ctrl_key & 0xFF);
            ctrl.phase = phase;
            ctrl.action_repeat = repeat;
            ctrl.valid = valid ? true : false;
            if (fice_search_policy_rng(inproc) != so_rng(so) ||
                (check_actions && fice_search_policy_rng(inproc) != rng)) {
                fprintf(stderr,
                        "java replay mismatch round %d tick %d seat %d rng bridge %u inproc %u so %u\n",
                        round, tick, seat, rng, fice_search_policy_rng(inproc), so_rng(so));
                fice_search_free(inproc);
                so_free(so);
                dlclose(so_handle);
                fclose(f);
                return 1;
            }
            if (fice_search_observe(inproc, wire, wire_n, own_key, &ctrl) != 0 ||
                so_observe(so, wire, wire_n, own_key, &ctrl) != 0) {
                fprintf(stderr, "java replay: observe failed round %d tick %d\n", round, tick);
                fice_search_free(inproc);
                so_free(so);
                dlclose(so_handle);
                fclose(f);
                return 1;
            }
            calls++;
            last_tick = tick;
            continue;
        }
        if (line[0] == 'D') {
            int expect, i, got_in, got_so, out_in = -1, out_so = -1;
            char bits[80];
            unsigned char mask[FICE_NUM_MACROS];
            if (sscanf(line, "D %d %79s", &expect, bits) != 2 ||
                (int)strlen(bits) != FICE_NUM_ISSUABLE && (int)strlen(bits) != FICE_NUM_MACROS) {
                fprintf(stderr, "java replay: bad decide line after call %d\n", calls);
                fice_search_free(inproc);
                so_free(so);
                dlclose(so_handle);
                fclose(f);
                return 1;
            }
            memset(mask, 0, sizeof(mask));
            for (i = 0; bits[i] != '\0'; ++i) mask[i] = bits[i] == '1' ? 1 : 0;
            got_in = fice_search_decide(inproc, mask, &out_in);
            got_so = so_decide(so, mask, &out_so);
            if (got_in != got_so || (check_actions && got_in != expect)) {
                fprintf(stderr,
                        "java replay mismatch round %d frame %d seat %d bridge %d inproc %d so %d\n",
                        round, last_tick, seat, expect, got_in, got_so);
                fice_search_free(inproc);
                so_free(so);
                dlclose(so_handle);
                fclose(f);
                return 1;
            }
            decisions++;
            continue;
        }
        if (line[0] == '\n' || line[0] == '#') continue;
        fprintf(stderr, "java replay: unknown line %c\n", line[0]);
        fice_search_free(inproc);
        so_free(so);
        dlclose(so_handle);
        fclose(f);
        return 1;
    }
    miss_in = fice_search_honest_misses(inproc);
    miss_so = so_misses(so);
    fice_search_free(inproc);
    so_free(so);
    dlclose(so_handle);
    fclose(f);
    if (decisions < 1) {
        fprintf(stderr, "java replay: no decisions\n");
        return 1;
    }
    if (miss_in != 0 || miss_so != 0) {
        fprintf(stderr, "java replay: catch-up decisions without a record, inproc %d so %d\n",
                miss_in, miss_so);
        return 1;
    }
    printf("java replay %d calls %d decisions 0 catch-up misses\n", calls, decisions);
    return 0;
}

/* Task 10.2b. One short episode through the public search API, with the
 * diagnostic enabled or off. Returns the issued actions and the live-policy
 * RNG after the last decision. */
typedef struct {
    int action[64];
    int n;
    unsigned int rng_after;
} SearchDiagPass;

static int search_diag_pass(const char *bin_path, int lead, int diag_on, int factor_on,
                            SearchDiagPass *pass) {
    const char *chars = "third_party/FightingICE7.1/data/characters";
    Env env;
    float obs[2][FICE_OBS_SIZE], action[2], reward[2], terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS];
    unsigned char wire[512];
    FiceSearch *search;
    int frame, decisions = 0, wire_len, searched = 0;
    memset(pass, 0, sizeof(*pass));
    set_up(&env, obs[0], &action[0], &reward[0], &terminal[0], mask[0],
           obs[1], &action[1], &reward[1], &terminal[1], mask[1],
           chars, "ZEN", "ZEN", 1, 1, 40, 14, 4, 0, 1);
    search = fice_search_create(bin_path, chars, "ZEN", "ZEN", 0, 2, 2, 4, 2, 1, 1u);
    if (search == NULL) {
        fprintf(stderr, "search diag: create failed\n");
        return 1;
    }
    fice_search_set_match(search, 1, 40);
    if (fice_search_diag_enable(search, diag_on) != 0) {
        fprintf(stderr, "search diag: enable failed\n");
        fice_search_free(search);
        return 1;
    }
    if (factor_on && fice_search_factor_diag_enable(search, 1) != 0) {
        fprintf(stderr, "search factor: enable failed\n");
        fice_search_free(search);
        return 1;
    }
    if (lead > 0) fice_search_set_lead(search, lead);
    wire_len = fice_wire_size();
    if (wire_len > (int)sizeof(wire)) {
        fice_search_free(search);
        return 1;
    }
    for (frame = 0; frame < 80 && !env.boundary_reached; ++frame) {
        const FiceFrame *view = fice_env_view(&env);
        FiceCtrl ctrl = fice_env_ctrl(&env, 0);
        int own_key = ctrl.valid ? ctrl.key : 0;
        if (fice_wire_from_frame(view, 0, wire, wire_len) != 0 ||
            fice_search_observe(search, wire, wire_len, own_key, &ctrl) != 0) {
            fprintf(stderr, "search diag: observe failed at %d\n", frame);
            fice_search_free(search);
            return 1;
        }
        if (lead > 0 && env.decision_tick % env.action_repeat != 0
            && env.decision_tick % env.action_repeat
                   == (env.action_repeat - lead) % env.action_repeat) {
            if (fice_search_begin(search) != 0) {
                fprintf(stderr, "search diag: begin failed at %d\n", frame);
                fice_search_free(search);
                return 1;
            }
        }
        if (env.decision_tick % env.action_repeat == 0) {
            int chosen = fice_search_decide(search, env.masks[0], NULL);
            if (chosen < 0) {
                fprintf(stderr, "search diag: decide failed at %d\n", frame);
                fice_search_free(search);
                return 1;
            }
            if (diag_on) {
                FiceSearchDiag diag;
                int k, n, i, any = 0, chosen_index = -1;
                if (fice_search_diag_get(search, &diag, sizeof(diag)) != 0) {
                    fprintf(stderr, "search diag: no record at %d\n", frame);
                    fice_search_free(search);
                    return 1;
                }
                if (diag.core.version != FICE_TEACHER_DIAG_VERSION
                    || diag.core.size != (int)sizeof(diag)
                    || diag.core.n != 2 || diag.core.horizon != 4
                    || diag.core.seed != 1u || diag.core.lead != lead
                    || diag.core.particles != 2
                    || diag.core.initial_memory != FICE_TEACHER_MEMORY_LIVE
                    || diag.core.has_bonus != 0
                    || diag.core.qbar != 0.0f || diag.core.q_scale != 0.0f) {
                    fprintf(stderr, "search diag: wrong scalars at %d\n", frame);
                    fice_search_free(search);
                    return 1;
                }
                if (diag.core.chosen_action != chosen) {
                    fprintf(stderr, "search diag: frame %d issued %d record %d\n",
                            frame, chosen, diag.core.chosen_action);
                    fice_search_free(search);
                    return 1;
                }
                if (factor_on) {
                    FiceSearchFactorDiag factor;
                    int fk;
                    if (fice_search_factor_diag_get(search, &factor, sizeof(factor)) != 0
                        || factor.version != 1 || factor.chosen_action != chosen
                        || factor.k != diag.core.k || factor.n != diag.core.n
                        || factor.horizon != diag.core.horizon) {
                        fprintf(stderr, "search factor: frame %d record does not match\n", frame);
                        fice_search_free(search);
                        return 1;
                    }
                    for (fk = 0; fk < factor.k; ++fk)
                        if (factor.candidate[fk] != diag.candidate[fk]) {
                            fprintf(stderr, "search factor: candidate %d differs\n", fk);
                            fice_search_free(search);
                            return 1;
                        }
                }
                if (diag.core.k > 2 || diag.core.starts < 0 || diag.core.starts > 2) {
                    fprintf(stderr, "search diag: bad k/starts at %d\n", frame);
                    fice_search_free(search);
                    return 1;
                }
                if (diag.core.k > 0) searched = 1;
                for (k = 0; k < diag.core.k; ++k) {
                    int a = diag.candidate[k];
                    float total = 0.0f;
                    if (a < 0 || a >= FICE_NUM_MACROS || !env.masks[0][a]) {
                        fprintf(stderr, "search diag: illegal candidate at %d\n", frame);
                        fice_search_free(search);
                        return 1;
                    }
                    for (i = 0; i < k; ++i)
                        if (diag.candidate[i] == a) {
                            fprintf(stderr, "search diag: duplicate candidate at %d\n", frame);
                            fice_search_free(search);
                            return 1;
                        }
                    if (a == chosen) chosen_index = k;
                    for (n = 0; n < diag.core.n; ++n) {
                        if (!isfinite(diag.returns[k][n])
                            || diag.start[k][n] < 0 || diag.start[k][n] >= diag.core.starts) {
                            fprintf(stderr, "search diag: bad rollout at %d\n", frame);
                            fice_search_free(search);
                            return 1;
                        }
                        total += diag.returns[k][n];
                    }
                    if (fabsf(diag.q[k] - total / (float)diag.core.n) > 1e-4f) {
                        fprintf(stderr, "search diag: q is not the rollout mean at %d\n", frame);
                        fice_search_free(search);
                        return 1;
                    }
                    if (k > 0 && diag.q[k] != diag.q[0]) any = 1;
                    if (diag.bonus[a] != 0.0f) {
                        fprintf(stderr, "search diag: deployed search wrote a bonus at %d\n", frame);
                        fice_search_free(search);
                        return 1;
                    }
                }
                if (diag.core.informative != any
                    || diag.core.chosen_index != chosen_index) {
                    fprintf(stderr, "search diag: wrong choice metadata at %d\n", frame);
                    fice_search_free(search);
                    return 1;
                }
                if (diag.core.k == 0 && diag.core.starts != 0) {
                    fprintf(stderr, "search diag: plain fallback has starts at %d\n", frame);
                    fice_search_free(search);
                    return 1;
                }
            }
            if (decisions < (int)(sizeof(pass->action) / sizeof(pass->action[0])))
                pass->action[decisions] = chosen;
            decisions++;
            action[0] = (float)chosen;
            action[1] = 0.0f;
        }
        puf_step(&env);
    }
    if (diag_on && !searched) {
        fprintf(stderr, "search diag: no evaluated candidate record\n");
        fice_search_free(search);
        return 1;
    }
    pass->n = decisions;
    pass->rng_after = fice_search_policy_rng(search);
    if (diag_on) {
        FiceSearchDiag cleared;
        fice_search_round_reset(search);
        if (fice_search_diag_get(search, &cleared, sizeof(cleared)) != 1) {
            fprintf(stderr, "search diag: reset kept a record\n");
            fice_search_free(search);
            return 1;
        }
    }
    fice_search_free(search);
    if (decisions < 1) {
        fprintf(stderr, "search diag: no decisions\n");
        return 1;
    }
    return 0;
}

/* A lead job that is still in flight when the round resets is dropped, and
 * its uncollected record is not returned by the next get. */
static int search_diag_cancel_self_test(const char *bin_path) {
    const char *chars = "third_party/FightingICE7.1/data/characters";
    Env env;
    float obs[2][FICE_OBS_SIZE], action[2], reward[2], terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS];
    unsigned char wire[512];
    FiceSearch *search;
    FiceSearchDiag diag;
    int frame, wire_len, posted = 0;
    set_up(&env, obs[0], &action[0], &reward[0], &terminal[0], mask[0],
           obs[1], &action[1], &reward[1], &terminal[1], mask[1],
           chars, "ZEN", "ZEN", 1, 1, 40, 14, 4, 0, 1);
    search = fice_search_create(bin_path, chars, "ZEN", "ZEN", 0, 2, 2, 4, 2, 1, 1u);
    if (search == NULL) return 1;
    fice_search_set_match(search, 1, 40);
    fice_search_set_lead(search, 1);
    fice_search_diag_enable(search, 1);
    wire_len = fice_wire_size();
    for (frame = 0; frame < 24 && !env.boundary_reached; ++frame) {
        const FiceFrame *view = fice_env_view(&env);
        FiceCtrl ctrl = fice_env_ctrl(&env, 0);
        int own_key = ctrl.valid ? ctrl.key : 0;
        if (fice_wire_from_frame(view, 0, wire, wire_len) != 0
            || fice_search_observe(search, wire, wire_len, own_key, &ctrl) != 0) {
            fice_search_free(search);
            return 1;
        }
        if (env.decision_tick % env.action_repeat != 0
            && env.decision_tick % env.action_repeat
                   == (env.action_repeat - 1) % env.action_repeat) {
            if (fice_search_begin(search) != 0) {
                fice_search_free(search);
                return 1;
            }
            if (search->lead_have) {
                posted = 1;
                break;
            }
        }
        if (env.decision_tick % env.action_repeat == 0) {
            (void)fice_search_decide(search, env.masks[0], NULL);
            action[0] = 0.0f;
            action[1] = 0.0f;
        }
        puf_step(&env);
    }
    if (!posted) {
        fprintf(stderr, "search diag: no lead job was posted\n");
        fice_search_free(search);
        return 1;
    }
    fice_search_round_reset(search);
    if (fice_search_diag_get(search, &diag, sizeof(diag)) != 1) {
        fprintf(stderr, "search diag: cancelled job kept a record\n");
        fice_search_free(search);
        return 1;
    }
    fice_search_free(search);
    return 0;
}

/* Reviewer 11.2. One short episode through the public search API, with an
 * optional opponent model set before the first observe. Records the issued
 * actions and every rollout return. */
typedef struct {
    int action[400];
    float ret[400][2][2];
    int n;
} SearchModelPass;

static int write_phase_checkpoint(const char *bin_path, const char *json_path,
                                  int hidden, float phase) {
    int count = tiny_weight_count(FICE_OBS_V5_SIZE, hidden, 1, FICE_NUM_ISSUABLE);
    FILE *bin = fopen(bin_path, "wb");
    FILE *json;
    int i;
    if (bin == NULL) return -1;
    for (i = 0; i < count; ++i) {
        float v = sinf((float)(i + 1) * phase) * 0.3f;
        if (fwrite(&v, sizeof(v), 1, bin) != 1) {
            fclose(bin);
            return -1;
        }
    }
    fclose(bin);
    json = fopen(json_path, "w");
    if (json == NULL) return -1;
    fprintf(json,
            "{\n  \"obs_size\": %d,\n  \"hidden_size\": %d,\n  \"num_layers\": 1,\n"
            "  \"act_sizes\": [\n    %d\n  ],\n  \"obs_spec\": %d,\n  \"abi\": %d,\n"
            "  \"sampling\": \"sample\"\n}\n",
            FICE_OBS_V5_SIZE, hidden, FICE_NUM_ISSUABLE,
            5, fice_abi_version());
    fclose(json);
    return 0;
}

static int search_model_pass(const char *bin_path, const char *opp_path, int threads,
                             int batched, SearchModelPass *pass) {
    const char *chars = "third_party/FightingICE7.1/data/characters";
    Env env;
    float obs[2][FICE_OBS_SIZE], action[2], reward[2], terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS];
    unsigned char wire[512];
    FiceSearch *search;
    int frame, wire_len;
    memset(pass, 0, sizeof(*pass));
    set_up(&env, obs[0], &action[0], &reward[0], &terminal[0], mask[0],
           obs[1], &action[1], &reward[1], &terminal[1], mask[1],
           chars, "ZEN", "ZEN", 1, 1, 1600, 14, 4, 0, 1);
    search = fice_search_create(bin_path, chars, "ZEN", "ZEN", 0, 2, 2, 16, 2, threads, 1u);
    if (search == NULL) return 1;
    search->batched = batched;
    if (opp_path != NULL && fice_search_set_opponent_model(search, opp_path) != 0) {
        fprintf(stderr, "search model: set_opponent_model refused %s\n", opp_path);
        fice_search_free(search);
        return 1;
    }
    fice_search_set_match(search, 1, 1600);
    if (fice_search_diag_enable(search, 1) != 0) {
        fice_search_free(search);
        return 1;
    }
    wire_len = fice_wire_size();
    for (frame = 0; frame < 1600 && !env.boundary_reached; ++frame) {
        const FiceFrame *view = fice_env_view(&env);
        FiceCtrl ctrl = fice_env_ctrl(&env, 0);
        int own_key = ctrl.valid ? ctrl.key : 0;
        if (fice_wire_from_frame(view, 0, wire, wire_len) != 0 ||
            fice_search_observe(search, wire, wire_len, own_key, &ctrl) != 0) {
            fice_search_free(search);
            return 1;
        }
        if (env.decision_tick % env.action_repeat == 0) {
            FiceSearchDiag diag;
            int chosen = fice_search_decide(search, env.masks[0], NULL);
            if (chosen < 0) {
                fice_search_free(search);
                return 1;
            }
            if (pass->n < 400) {
                int k, n;
                pass->action[pass->n] = chosen;
                if (fice_search_diag_get(search, &diag, sizeof(diag)) == 0)
                    for (k = 0; k < diag.core.k && k < 2; ++k)
                        for (n = 0; n < diag.core.n && n < 2; ++n)
                            pass->ret[pass->n][k][n] = diag.returns[k][n];
                pass->n++;
            }
            action[0] = (float)chosen;
            action[1] = 0.0f;
        }
        puf_step(&env);
    }
    fice_search_free(search);
    return 0;
}

static int search_model_self_test(void) {
    char dir[] = "/tmp/oice-oppmodel-XXXXXX";
    char a_bin[256], a_json[256], b_bin[256], b_json[256], c_bin[256], c_json[256];
    static SearchModelPass base, self, other, scalar;
    FiceSearch *search;
    int threads, i, differed = 0;
    if (mkdtemp(dir) == NULL) return 1;
    snprintf(a_bin, sizeof(a_bin), "%s/a.bin", dir);
    snprintf(a_json, sizeof(a_json), "%s/a.json", dir);
    snprintf(b_bin, sizeof(b_bin), "%s/b.bin", dir);
    snprintf(b_json, sizeof(b_json), "%s/b.json", dir);
    snprintf(c_bin, sizeof(c_bin), "%s/c.bin", dir);
    snprintf(c_json, sizeof(c_json), "%s/c.json", dir);
    if (write_phase_checkpoint(a_bin, a_json, 8, 0.17f) != 0
        || write_phase_checkpoint(b_bin, b_json, 8, 0.41f) != 0
        || write_phase_checkpoint(c_bin, c_json, 16, 0.17f) != 0)
        return 1;
    for (threads = 1; threads <= 2; ++threads) {
        if (search_model_pass(a_bin, NULL, threads, 1, &base) != 0
            || search_model_pass(a_bin, a_bin, threads, 1, &self) != 0
            || search_model_pass(a_bin, b_bin, threads, 1, &other) != 0) {
            fprintf(stderr, "search model: a pass failed at T%d\n", threads);
            return 1;
        }
        if (base.n < 8 || base.n != self.n
            || memcmp(base.action, self.action, sizeof(base.action)) != 0
            || memcmp(base.ret, self.ret, sizeof(base.ret)) != 0) {
            fprintf(stderr, "search model: T%d the self model differs from the default\n", threads);
            return 1;
        }
        /* The scalar path has always rolled the opponent out on roll_opp, so
         * the batched path must match it, with and without a model. */
        if (search_model_pass(a_bin, NULL, 1, 0, &scalar) != 0
            || memcmp(base.ret, scalar.ret, sizeof(base.ret)) != 0
            || memcmp(base.action, scalar.action, sizeof(base.action)) != 0) {
            fprintf(stderr, "search model: T%d batched default differs from scalar\n", threads);
            return 1;
        }
        if (search_model_pass(a_bin, b_bin, 1, 0, &scalar) != 0
            || memcmp(other.ret, scalar.ret, sizeof(other.ret)) != 0
            || memcmp(other.action, scalar.action, sizeof(other.action)) != 0) {
            fprintf(stderr, "search model: T%d batched rollouts ignore the opponent model\n", threads);
            return 1;
        }
        for (i = 0; i < base.n; ++i)
            if (memcmp(base.ret[i], other.ret[i], sizeof(base.ret[i])) != 0) differed = 1;
        if (!differed) {
            fprintf(stderr, "search model: T%d another opponent model changed no rollout\n", threads);
            return 1;
        }
    }
    search = fice_search_create(a_bin, "third_party/FightingICE7.1/data/characters",
                                "ZEN", "ZEN", 0, 1, 1, 0, 1, 1, 1u);
    if (search == NULL) return 1;
    if (fice_search_set_opponent_model(search, c_bin) != -1) {
        fprintf(stderr, "search model: a hidden-16 opponent model was accepted\n");
        fice_search_free(search);
        return 1;
    }
    fice_search_free(search);
    remove(a_bin); remove(a_json); remove(b_bin); remove(b_json);
    remove(c_bin); remove(c_json);
    rmdir(dir);
    printf("search model: self model matches the default at T1 and T2; "
           "another model changes rollouts, batched as scalar; a layout mismatch is refused\n");
    return 0;
}

/* Task 12.10b. 2,000-frame replay, P = 4 particles. */
typedef struct {
    int action[500];
    float ret[500][2][4];
    int member[500][4];
    int start[500][2][4];
    int starts[500];
    int n;
} SearchMixPass;

static int search_mix_apply(FiceSearch *search, int k, const char **paths, const float *w) {
    if (k < 1) return 0;
    return fice_search_set_opponent_models(search, k, (const char *const *)paths, w);
}

static int search_mix_pass(const char *bin_path, int k, const char **paths, const float *w,
                           int threads, int batched, int use_single, const char *single_path,
                           SearchMixPass *pass) {
    const char *chars = "third_party/FightingICE7.1/data/characters";
    Env env;
    float obs[2][FICE_OBS_SIZE], action[2], reward[2], terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS];
    unsigned char wire[512];
    FiceSearch *search;
    int frame, wire_len;
    memset(pass, 0, sizeof(*pass));
    set_up(&env, obs[0], &action[0], &reward[0], &terminal[0], mask[0],
           obs[1], &action[1], &reward[1], &terminal[1], mask[1],
           chars, "ZEN", "ZEN", 1, 1, 2000, 14, 4, 0, 1);
    search = fice_search_create(bin_path, chars, "ZEN", "ZEN", 0, 2, 4, 16, 4, threads, 1u);
    if (search == NULL) return 1;
    search->batched = batched;
    if (use_single) {
        if (fice_search_set_opponent_model(search, single_path) != 0) {
            fprintf(stderr, "search mix: set_opponent_model refused %s\n", single_path);
            fice_search_free(search);
            return 1;
        }
    } else if (k > 0 && search_mix_apply(search, k, paths, w) != 0) {
        fprintf(stderr, "search mix: set_opponent_models refused\n");
        fice_search_free(search);
        return 1;
    }
    fice_search_set_match(search, 1, 2000);
    if (fice_search_diag_enable(search, 1) != 0) {
        fice_search_free(search);
        return 1;
    }
    wire_len = fice_wire_size();
    for (frame = 0; frame < 2000 && !env.boundary_reached; ++frame) {
        const FiceFrame *view = fice_env_view(&env);
        FiceCtrl ctrl = fice_env_ctrl(&env, 0);
        int own_key = ctrl.valid ? ctrl.key : 0;
        if (fice_wire_from_frame(view, 0, wire, wire_len) != 0 ||
            fice_search_observe(search, wire, wire_len, own_key, &ctrl) != 0) {
            fice_search_free(search);
            return 1;
        }
        if (env.decision_tick % env.action_repeat == 0) {
            FiceSearchDiag diag;
            int chosen = fice_search_decide(search, env.masks[0], NULL);
            if (chosen < 0) {
                fice_search_free(search);
                return 1;
            }
            if (pass->n < 500) {
                int ck, n, p;
                pass->action[pass->n] = chosen;
                if (fice_search_diag_get(search, &diag, sizeof(diag)) == 0) {
                    pass->starts[pass->n] = diag.core.starts;
                    for (ck = 0; ck < diag.core.k && ck < 2; ++ck)
                        for (n = 0; n < diag.core.n && n < 4; ++n) {
                            pass->ret[pass->n][ck][n] = diag.returns[ck][n];
                            pass->start[pass->n][ck][n] = diag.start[ck][n];
                        }
                    for (p = 0; p < 4; ++p) pass->member[pass->n][p] = diag.member[p];
                }
                pass->n++;
            }
            action[0] = (float)chosen;
            action[1] = 0.0f;
        }
        puf_step(&env);
    }
    fice_search_free(search);
    return 0;
}

static int search_mix_self_test(void) {
    char dir[] = "/tmp/oice-oppmix-XXXXXX";
    char a_bin[256], a_json[256], b_bin[256], b_json[256], c_bin[256], c_json[256];
    static SearchMixPass none, self1, x1, x1_old, mix, mix_scalar;
    const char *self_paths[1];
    const char *x_paths[1];
    const char *mix_paths[2];
    float one[1] = {1.0f};
    float mix_w[2] = {1.0f, 1.0f};
    int i, d, p, ck, n, differed_self = 0, differed_x = 0, member_bad = 0, pair_bad = 0, n_roll = 0;
    if (mkdtemp(dir) == NULL) return 1;
    snprintf(a_bin, sizeof(a_bin), "%s/a.bin", dir);
    snprintf(a_json, sizeof(a_json), "%s/a.json", dir);
    snprintf(b_bin, sizeof(b_bin), "%s/b.bin", dir);
    snprintf(b_json, sizeof(b_json), "%s/b.json", dir);
    snprintf(c_bin, sizeof(c_bin), "%s/c.bin", dir);
    snprintf(c_json, sizeof(c_json), "%s/c.json", dir);
    if (write_phase_checkpoint(a_bin, a_json, 8, 0.17f) != 0
        || write_phase_checkpoint(b_bin, b_json, 8, 0.41f) != 0
        || write_phase_checkpoint(c_bin, c_json, 16, 0.17f) != 0)
        return 1;
    self_paths[0] = "self";
    x_paths[0] = b_bin;
    mix_paths[0] = "self";
    mix_paths[1] = b_bin;
    if (search_mix_pass(a_bin, 0, NULL, NULL, 1, 1, 0, NULL, &none) != 0
        || search_mix_pass(a_bin, 1, self_paths, one, 1, 1, 0, NULL, &self1) != 0
        || search_mix_pass(a_bin, 1, x_paths, one, 1, 1, 0, NULL, &x1) != 0
        || search_mix_pass(a_bin, 0, NULL, NULL, 1, 1, 1, b_bin, &x1_old) != 0
        || search_mix_pass(a_bin, 2, mix_paths, mix_w, 1, 1, 0, NULL, &mix) != 0
        || search_mix_pass(a_bin, 2, mix_paths, mix_w, 1, 0, 0, NULL, &mix_scalar) != 0) {
        fprintf(stderr, "search mix: a 2,000-frame pass failed\n");
        return 1;
    }
    if (none.n < 8 || none.n != self1.n
        || memcmp(none.action, self1.action, sizeof(none.action)) != 0
        || memcmp(none.ret, self1.ret, sizeof(none.ret)) != 0) {
        fprintf(stderr, "search mix: self:1 differs from no flag\n");
        return 1;
    }
    if (x1.n != x1_old.n
        || memcmp(x1.action, x1_old.action, sizeof(x1.action)) != 0
        || memcmp(x1.ret, x1_old.ret, sizeof(x1.ret)) != 0) {
        fprintf(stderr, "search mix: X:1 differs from --search-opponent-model X\n");
        return 1;
    }
    for (i = 0; i < none.n; ++i)
        if (none.action[i] != mix.action[i]) differed_self = 1;
    for (i = 0; i < x1.n; ++i)
        if (x1.action[i] != mix.action[i]) differed_x = 1;
    if (!differed_self || !differed_x) {
        fprintf(stderr, "search mix: self:1,X:1 matched a pure case\n");
        return 1;
    }
    if (mix.n != mix_scalar.n
        || memcmp(mix.action, mix_scalar.action, sizeof(mix.action)) != 0
        || memcmp(mix.ret, mix_scalar.ret, sizeof(mix.ret)) != 0) {
        fprintf(stderr, "search mix: batched k=2 differs from scalar\n");
        return 1;
    }
    for (d = 0; d < mix.n; ++d) {
        int count[2] = {0, 0};
        float want;
        if (mix.starts[d] < 1) continue;
        n_roll++;
        for (p = 0; p < 4; ++p) {
            int m = mix.member[d][p];
            if (m < 0 || m > 1) {
                member_bad = 1;
                break;
            }
            count[m]++;
        }
        want = 4.0f * 0.5f;
        if (count[0] < want - 1.0f || count[0] > want + 1.0f
            || count[1] < want - 1.0f || count[1] > want + 1.0f)
            member_bad = 1;
        for (ck = 0; ck < 2; ++ck)
            for (n = 0; n < 4; ++n) {
                int particle = mix.start[d][ck][n];
                if (particle < 0 || particle >= 4) {
                    pair_bad = 1;
                    continue;
                }
                if (ck > 0 && mix.start[d][0][n] != mix.start[d][ck][n])
                    pair_bad = 1;
            }
        if (member_bad || pair_bad) break;
    }
    if (n_roll < 8) {
        fprintf(stderr, "search mix: only %d rollout decisions\n", n_roll);
        return 1;
    }
    if (member_bad) {
        fprintf(stderr, "search mix: member counts were not within ±1 of P·w\n");
        return 1;
    }
    if (pair_bad) {
        fprintf(stderr, "search mix: candidates saw different particle assignments\n");
        return 1;
    }
    {
        FiceSearch *search = fice_search_create(
            a_bin, "third_party/FightingICE7.1/data/characters", "ZEN", "ZEN",
            0, 2, 4, 16, 4, 1, 1u);
        const char *bad[1];
        float badw[1] = {1.0f};
        unsigned char wire[512];
        unsigned char mask[FICE_NUM_MACROS];
        int wire_len;
        if (search == NULL) return 1;
        bad[0] = c_bin;
        if (search_mix_apply(search, 1, bad, badw) != -1) {
            fprintf(stderr, "search mix: a hidden-16 member was accepted\n");
            fice_search_free(search);
            return 1;
        }
        if (search_mix_apply(search, 1, self_paths, one) != 0) {
            fprintf(stderr, "search mix: self:1 was refused before begin\n");
            fice_search_free(search);
            return 1;
        }
        memset(mask, 1, sizeof(mask));
        wire_len = fice_wire_size();
        memset(wire, 0, (size_t)wire_len);
        wire[0] = 1;
        if (fice_search_observe(search, wire, wire_len, 0, NULL) != 0) {
            fice_search_free(search);
            return 1;
        }
        if (search_mix_apply(search, 1, self_paths, one) != -1) {
            fprintf(stderr, "search mix: a post-observe set was accepted\n");
            fice_search_free(search);
            return 1;
        }
        fice_search_free(search);
    }
    remove(a_bin); remove(a_json); remove(b_bin); remove(b_json);
    remove(c_bin); remove(c_json);
    rmdir(dir);
    printf("search mix: no flag, self:1 and X:1 match; self:1,X:1 differs; "
           "batched equals scalar; members follow the weights; a mismatch and a "
           "post-begin set are refused\n");
    return 0;
}

/* Task 12.10d. Online opponent posterior. */
typedef struct {
    int action[500];
    int n;
    int events;
    int skips;
    float w[4];
} SearchPostPass;

static int search_post_apply_mode(FiceSearch *search, int mode) {
    if (mode < 0) return 0;
    return fice_search_set_opponent_posterior(search, mode);
}

static int search_post_read(FiceSearch *search, SearchPostPass *pass) {
    return fice_search_get_opponent_posterior(search, &pass->events, &pass->skips,
                                             pass->w, 4) < 0;
}

static int search_post_live_pass(const char *bin_path, int k, const char **paths,
                                 const float *w, int mode, int lead, SearchPostPass *pass) {
    const char *chars = "third_party/FightingICE7.1/data/characters";
    Env env;
    float obs[2][FICE_OBS_SIZE] = {{0}}, action[2], reward[2], terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS];
    unsigned char wire[512];
    FiceSearch *search;
    int frame, wire_len;
    memset(pass, 0, sizeof(*pass));
    set_up(&env, obs[0], &action[0], &reward[0], &terminal[0], mask[0],
           obs[1], &action[1], &reward[1], &terminal[1], mask[1],
           chars, "ZEN", "ZEN", 1, 1, 2000, 14, 4, 0, 1);
    search = fice_search_create(bin_path, chars, "ZEN", "ZEN", 0, 2, 4, 16, 4, 1, 1u);
    if (search == NULL) return 1;
    if (k > 0 && search_mix_apply(search, k, paths, w) != 0) {
        fice_search_free(search);
        return 1;
    }
    if (search_post_apply_mode(search, mode) != 0) {
        fprintf(stderr, "search post: set_opponent_posterior %d refused\n", mode);
        fice_search_free(search);
        return 1;
    }
    if (lead > 0) fice_search_set_lead(search, lead);
    fice_search_set_match(search, 1, 2000);
    if (fice_search_diag_enable(search, 1) != 0) {
        fice_search_free(search);
        return 1;
    }
    wire_len = fice_wire_size();
    for (frame = 0; frame < 2000 && !env.boundary_reached; ++frame) {
        const FiceFrame *view = fice_env_view(&env);
        FiceCtrl ctrl = fice_env_ctrl(&env, 0);
        int own_key = ctrl.valid ? ctrl.key : 0;
        if (fice_wire_from_frame(view, 0, wire, wire_len) != 0 ||
            fice_search_observe(search, wire, wire_len, own_key, &ctrl) != 0) {
            fice_search_free(search);
            return 1;
        }
        if (lead > 0 && env.decision_tick % env.action_repeat
                == (env.action_repeat - lead) % env.action_repeat
                && env.decision_tick % env.action_repeat != 0) {
            if (fice_search_begin(search) != 0) {
                fice_search_free(search);
                return 1;
            }
        }
        if (env.decision_tick % env.action_repeat == 0) {
            int chosen = fice_search_decide(search, env.masks[0], NULL);
            if (chosen < 0) {
                fice_search_free(search);
                return 1;
            }
            if (pass->n < 500) pass->action[pass->n++] = chosen;
            action[0] = (float)chosen;
            action[1] = 0.0f;
        }
        puf_step(&env);
    }
    if (search_post_read(search, pass) != 0) {
        fice_search_free(search);
        return 1;
    }
    fice_search_free(search);
    return 0;
}

static int search_post_write_replay(const char *self_bin, const char *opp_bin,
                                    unsigned char *wires, int max_frames, int *out_n,
                                    int wire_len, int *opp_macros) {
    const char *chars = "third_party/FightingICE7.1/data/characters";
    Env env;
    float obs[2][FICE_OBS_SIZE], action[2], reward[2], terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS];
    FicePolicy *self, *opp;
    unsigned int rng0 = 1u, rng1 = 2u;
    char err[256];
    int frame;
    set_up(&env, obs[0], &action[0], &reward[0], &terminal[0], mask[0],
           obs[1], &action[1], &reward[1], &terminal[1], mask[1],
           chars, "ZEN", "ZEN", 1, 1, 2000, 14, 4, 0, 1);
    err[0] = '\0';
    self = fice_policy_load(self_bin, err, (int)sizeof(err));
    opp = fice_policy_load(opp_bin, err, (int)sizeof(err));
    if (self == NULL || opp == NULL) {
        fice_policy_free(self);
        fice_policy_free(opp);
        return 1;
    }
    *out_n = 0;
    if (opp_macros != NULL) {
        for (frame = 0; frame < max_frames; ++frame) opp_macros[frame] = -1;
    }
    for (frame = 0; frame < 2000 && !env.boundary_reached && *out_n < max_frames; ++frame) {
        const FiceFrame *view = fice_env_view(&env);
        if (fice_wire_from_frame(view, 0, wires + (size_t)(*out_n) * (size_t)wire_len,
                                 wire_len) != 0) {
            fice_policy_free(self);
            fice_policy_free(opp);
            return 1;
        }
        (*out_n)++;
        if (env.decision_tick % env.action_repeat == 0) {
            int opp_act = fice_policy_act(opp, obs[1], mask[1], &rng1);
            action[0] = (float)fice_policy_act(self, obs[0], mask[0], &rng0);
            action[1] = (float)opp_act;
            if (opp_macros != NULL && env.decision_tick >= 0 && env.decision_tick < max_frames)
                opp_macros[env.decision_tick] = opp_act;
        } else {
            fice_policy_observe(self, obs[0], mask[0], NULL);
            fice_policy_observe(opp, obs[1], mask[1], NULL);
        }
        puf_step(&env);
    }
    fice_policy_free(self);
    fice_policy_free(opp);
    return 0;
}

static int search_post_replay_pass(const char *bin_path, int k, const char **paths,
                                   const float *w, int mode, int lead,
                                   const unsigned char *wires, int n_wires, int wire_len,
                                   SearchPostPass *pass, float *traj, int traj_cap) {
    const char *chars = "third_party/FightingICE7.1/data/characters";
    unsigned char mask[FICE_NUM_MACROS];
    FiceSearch *search;
    int frame;
    memset(pass, 0, sizeof(*pass));
    memset(mask, 1, sizeof(mask));
    search = fice_search_create(bin_path, chars, "ZEN", "ZEN", 0, 2, 4, 16, 4, 1, 1u);
    if (search == NULL) return 1;
    if (k > 0 && search_mix_apply(search, k, paths, w) != 0) {
        fice_search_free(search);
        return 1;
    }
    if (search_post_apply_mode(search, mode) != 0) {
        fice_search_free(search);
        return 1;
    }
    if (lead > 0) fice_search_set_lead(search, lead);
    fice_search_set_match(search, 1, n_wires);
    if (fice_search_diag_enable(search, 1) != 0) {
        fice_search_free(search);
        return 1;
    }
    for (frame = 0; frame < n_wires; ++frame) {
        const unsigned char *wire = wires + (size_t)frame * (size_t)wire_len;
        if (fice_search_observe(search, wire, wire_len, 0, NULL) != 0) {
            fice_search_free(search);
            return 1;
        }
        if (traj != NULL && frame < traj_cap) {
            if (fice_search_get_opponent_posterior(search, NULL, NULL,
                                                   traj + (size_t)frame * 4, 4) < 0) {
                fice_search_free(search);
                return 1;
            }
        }
        if (lead > 0 && frame % 4 == (4 - lead) % 4 && frame % 4 != 0) {
            if (fice_search_begin(search) != 0) {
                fice_search_free(search);
                return 1;
            }
        }
        if (frame % 4 == 0) {
            int chosen = fice_search_decide(search, mask, NULL);
            if (chosen < 0) {
                fice_search_free(search);
                return 1;
            }
            if (pass->n < 500) pass->action[pass->n++] = chosen;
        }
    }
    if (search_post_read(search, pass) != 0) {
        fice_search_free(search);
        return 1;
    }
    fice_search_free(search);
    return 0;
}

#ifndef FICE_SEARCH_DECL_ONLY
static void search_post_plant_view(FiceSearch *s, int t, int g, int action, int control) {
    HonestAt *slot = &s->at[t % HONEST_RING];
    memset(slot, 0, sizeof(*slot));
    slot->valid = 1;
    slot->frame = t;
    slot->view.frame = g;
    slot->view.f[1].action = (FiceAction)action;
    slot->view.f[1].control = control ? true : false;
    if (t > s->latest) s->latest = t;
}

static int search_post_attr_latest(FiceSearch *s, int lo, int hi) {
    int d;
    for (d = hi; d >= lo; --d) {
        HonestDec *dec = honest_dec_get(s, d);
        if (dec != NULL && dec->has_belief && dec->frame == d) return d;
    }
    return -1;
}

static void search_post_attr_score(FiceSearch *s, int t, int seat,
                                   int *fix_n, int *fix_hit, int *old_n, int *old_hit) {
    HonestAt *now, *prev;
    int g, opp, action, idx, d;
    now = search_post_at(s, t);
    if (now == NULL || now->view_empty) return;
    g = now->view.frame;
    if (g < 1) return;
    prev = search_post_view(s, g - 1);
    if (prev == NULL) return;
    opp = 1 - seat;
    action = (int)now->view.f[opp].action;
    if (action == (int)prev->view.f[opp].action) return;
    idx = fice_action_index((FiceAction)action);
    if (idx < 0 || !prev->view.f[opp].control) return;
    d = search_post_attr_latest(s, g - s->action_repeat, g - 1);
    if (d >= 0) {
        HonestDec *dec = honest_dec_get(s, d);
        (*fix_n)++;
        if (dec != NULL && dec->has_actions && dec->opp_action == idx) (*fix_hit)++;
    }
    d = search_post_attr_latest(s, t - s->action_repeat, t - 1);
    if (d >= 0) {
        HonestDec *dec = honest_dec_get(s, d);
        (*old_n)++;
        if (dec != NULL && dec->has_actions && dec->opp_action == idx) (*old_hit)++;
    }
}

static int search_post_rule_self_test(const char *a_bin, const char *b_bin) {
    const char *chars = "third_party/FightingICE7.1/data/characters";
    const char *paths[2];
    float mix_w[2] = {1.0f, 1.0f};
    FiceSearch *search;
    int stand_a = fice_action_index(FICE_A_STAND_A);
    int stand_b = fice_action_index(FICE_A_STAND_B);
    int walk = fice_action_index(FICE_A_FORWARD_WALK);
    int g = 20;
    float want;
    HonestDec *early, *late, *future, *decoy;
    paths[0] = a_bin;
    paths[1] = b_bin;
    search = fice_search_create(a_bin, chars, "ZEN", "ZEN", 0, 2, 4, 16, 4, 1, 1u);
    if (search == NULL) return 1;
    if (search_mix_apply(search, 2, paths, mix_w) != 0
        || fice_search_set_opponent_posterior(search, 1) != 0) {
        fice_search_free(search);
        return 1;
    }
    search_post_consider(search, g, (int)FICE_A_STAND_RECOV, (int)FICE_A_STAND_A, 1);
    if (search->post_events != 0) {
        fprintf(stderr, "search post: a hit-stun change was an event\n");
        fice_search_free(search);
        return 1;
    }
    search_post_consider(search, g, (int)FICE_A_STAND_A, (int)FICE_A_STAND, 0);
    if (search->post_events != 0) {
        fprintf(stderr, "search post: a change without control was an event\n");
        fice_search_free(search);
        return 1;
    }
    early = honest_dec_touch(search, g - 4);
    late = honest_dec_touch(search, g - 1);
    future = honest_dec_touch(search, g + 1);
    memset(early->belief, 0, sizeof(early->belief));
    memset(late->belief, 0, sizeof(late->belief));
    memset(future->belief, 0, sizeof(future->belief));
    early->has_belief = 1;
    late->has_belief = 1;
    future->has_belief = 1;
    early->belief[0][stand_b] = 1.0f;
    early->belief[1][stand_b] = 1.0f;
    late->belief[0][stand_a] = 1.0f;
    late->belief[1][stand_a] = 1.0f;
    future->belief[0][stand_b] = 1.0f;
    future->belief[1][stand_b] = 1.0f;
    search_post_copy_prior(search);
    search->post_events = 0;
    search->post_skip = 0;
    search_post_consider(search, g, (int)FICE_A_STAND_A, (int)FICE_A_NEUTRAL, 1);
    want = logf((1.0f - FICE_SEARCH_POST_EPS) + FICE_SEARCH_POST_EPS / (float)FICE_NUM_ISSUABLE);
    if (search->post_events != 1 || search->post_skip != 0
        || fabsf(search->post_L[0] - want) > 1e-5f) {
        fprintf(stderr, "search post: window did not pick g-1 (events %d skip %d L %g want %g)\n",
                search->post_events, search->post_skip, search->post_L[0], want);
        fice_search_free(search);
        return 1;
    }
    /* Arrival t = g + delay. A decoy in the old [t-4, t-1] window must
     * not be chosen; a decision at g+1 must not be used. */
    decoy = honest_dec_touch(search, g + search->delay - 1);
    memset(decoy->belief, 0, sizeof(decoy->belief));
    decoy->has_belief = 1;
    decoy->belief[0][stand_b] = 1.0f;
    decoy->belief[1][stand_b] = 1.0f;
    search_post_copy_prior(search);
    search->post_events = 0;
    search->post_skip = 0;
    search_post_plant_view(search, g + search->delay - 1, g - 1, (int)FICE_A_NEUTRAL, 1);
    search_post_plant_view(search, g + search->delay, g, (int)FICE_A_STAND_A, 1);
    search_post_on_frame(search, g + search->delay, 0);
    if (search->post_events != 1 || search->post_skip != 0
        || fabsf(search->post_L[0] - want) > 1e-5f) {
        fprintf(stderr, "search post: game-frame on_frame missed g-1 (events %d skip %d L %g want %g)\n",
                search->post_events, search->post_skip, search->post_L[0], want);
        fice_search_free(search);
        return 1;
    }
    search_post_copy_prior(search);
    search->post_events = 0;
    search->post_skip = 0;
    search_post_plant_view(search, g + 2 * search->delay, g, (int)FICE_A_STAND_A, 1);
    search_post_on_frame(search, g + 2 * search->delay, 0);
    if (search->post_events != 1 || search->post_skip != 1) {
        fprintf(stderr, "search post: g+delay != t was not a skip (events %d skip %d)\n",
                search->post_events, search->post_skip);
        fice_search_free(search);
        return 1;
    }
    fice_search_free(search);
    return 0;
}

static int search_post_attr_hit_pass(const char *bin_path, int k, const char **paths,
                                     const float *w, const unsigned char *wires, int n_wires,
                                     int wire_len, const int *opp_macros,
                                     int *fix_n, int *fix_hit, int *old_n, int *old_hit) {
    const char *chars = "third_party/FightingICE7.1/data/characters";
    unsigned char mask[FICE_NUM_MACROS];
    FiceSearch *search;
    int frame;
    *fix_n = *fix_hit = *old_n = *old_hit = 0;
    memset(mask, 1, sizeof(mask));
    search = fice_search_create(bin_path, chars, "ZEN", "ZEN", 0, 2, 4, 16, 4, 1, 1u);
    if (search == NULL) return 1;
    if (k > 0 && search_mix_apply(search, k, paths, w) != 0) {
        fice_search_free(search);
        return 1;
    }
    if (fice_search_set_opponent_posterior(search, 1) != 0) {
        fice_search_free(search);
        return 1;
    }
    fice_search_set_match(search, 1, n_wires);
    for (frame = 0; frame < n_wires; ++frame) {
        const unsigned char *wire = wires + (size_t)frame * (size_t)wire_len;
        if (fice_search_observe(search, wire, wire_len, 0, NULL) != 0) {
            fice_search_free(search);
            return 1;
        }
        search_post_attr_score(search, frame, 0, fix_n, fix_hit, old_n, old_hit);
        if (frame % 4 == 0) {
            int chosen = fice_search_decide(search, mask, NULL);
            int tick = search->shadow->env.decision_tick;
            if (chosen < 0) {
                fice_search_free(search);
                return 1;
            }
            if (tick >= 0 && tick < n_wires && opp_macros[tick] >= 0)
                honest_note_actions(search, tick, chosen, opp_macros[tick]);
        }
    }
    fice_search_free(search);
    return 0;
}
#endif

static int search_post_self_test(void) {
    char dir[] = "/tmp/oice-opppost-XXXXXX";
    char a_bin[256], a_json[256], b_bin[256], b_json[256];
    static SearchPostPass off, logm, use, use_lead;
    const char *mix_paths[2];
    float mix_w[2] = {1.0f, 1.0f};
    unsigned char *wires_b = NULL, *wires_a = NULL;
    float *traj0 = NULL, *traj1 = NULL;
    int *opp_macros_b = NULL;
    int wire_len, n_b = 0, n_a = 0, i, differed = 0;
    int fix_n = 0, fix_hit = 0, old_n = 0, old_hit = 0;
    float fix_rate = 0.0f, old_rate = 0.0f;
    SearchPostPass truth_b, truth_a, truth_b_lead;
    if (mkdtemp(dir) == NULL) return 1;
    snprintf(a_bin, sizeof(a_bin), "%s/a.bin", dir);
    snprintf(a_json, sizeof(a_json), "%s/a.json", dir);
    snprintf(b_bin, sizeof(b_bin), "%s/b.bin", dir);
    snprintf(b_json, sizeof(b_json), "%s/b.json", dir);
    if (write_phase_checkpoint(a_bin, a_json, 8, 0.17f) != 0
        || write_phase_checkpoint(b_bin, b_json, 8, 0.41f) != 0)
        return 1;
    mix_paths[0] = a_bin;
    mix_paths[1] = b_bin;
#ifndef FICE_SEARCH_DECL_ONLY
    if (search_post_rule_self_test(a_bin, b_bin) != 0) return 1;
#endif
    if (search_post_live_pass(a_bin, 2, mix_paths, mix_w, 0, 0, &off) != 0
        || search_post_live_pass(a_bin, 2, mix_paths, mix_w, 1, 0, &logm) != 0
        || search_post_live_pass(a_bin, 2, mix_paths, mix_w, 2, 0, &use) != 0
        || search_post_live_pass(a_bin, 2, mix_paths, mix_w, 1, 1, &use_lead) != 0) {
        fprintf(stderr, "search post: a 2,000-frame live pass failed\n");
        return 1;
    }
    if (off.n < 8 || off.n != logm.n
        || memcmp(off.action, logm.action, sizeof(off.action)) != 0) {
        fprintf(stderr, "search post: mode 1 decisions differ from mode 0\n");
        return 1;
    }
    if (off.n != use_lead.n
        || memcmp(off.action, use_lead.action, sizeof(off.action)) != 0) {
        fprintf(stderr, "search post: mode 1 lead 1 decisions differ from mode 0\n");
        return 1;
    }
    if (logm.events > 0 && logm.skips * 2 > logm.events) {
        fprintf(stderr, "search post: post_skip %d is more than half of %d events\n",
                logm.skips, logm.events);
        return 1;
    }
    wire_len = fice_wire_size();
    wires_b = (unsigned char *)calloc(2000, (size_t)wire_len);
    wires_a = (unsigned char *)calloc(2000, (size_t)wire_len);
    opp_macros_b = (int *)calloc(2000, sizeof(int));
    traj0 = (float *)calloc(2000 * 4, sizeof(float));
    traj1 = (float *)calloc(2000 * 4, sizeof(float));
    if (wires_b == NULL || wires_a == NULL || opp_macros_b == NULL
        || traj0 == NULL || traj1 == NULL) return 1;
    if (search_post_write_replay(a_bin, b_bin, wires_b, 2000, &n_b, wire_len, opp_macros_b) != 0
        || search_post_write_replay(a_bin, a_bin, wires_a, 2000, &n_a, wire_len, NULL) != 0) {
        fprintf(stderr, "search post: truth replay generation failed\n");
        return 1;
    }
    memset(&truth_b, 0, sizeof(truth_b));
    memset(&truth_a, 0, sizeof(truth_a));
    memset(&truth_b_lead, 0, sizeof(truth_b_lead));
    if (search_post_replay_pass(a_bin, 2, mix_paths, mix_w, 1, 0, wires_b, n_b, wire_len,
                                &truth_b, traj0, n_b) != 0
        || search_post_replay_pass(a_bin, 2, mix_paths, mix_w, 1, 1, wires_b, n_b, wire_len,
                                   &truth_b_lead, traj1, n_b) != 0
        || search_post_replay_pass(a_bin, 2, mix_paths, mix_w, 2, 0, wires_b, n_b, wire_len,
                                   &use, NULL, 0) != 0
        || search_post_replay_pass(a_bin, 2, mix_paths, mix_w, 0, 0, wires_b, n_b, wire_len,
                                   &off, NULL, 0) != 0
        || search_post_replay_pass(a_bin, 2, mix_paths, mix_w, 1, 0, wires_a, n_a, wire_len,
                                   &truth_a, NULL, 0) != 0) {
        fprintf(stderr, "search post: a truth replay pass failed\n");
        return 1;
    }
    if (off.n != use.n) {
        fprintf(stderr, "search post: mode 2 replay length differs\n");
        return 1;
    }
    for (i = 0; i < off.n; ++i)
        if (off.action[i] != use.action[i]) differed = 1;
    if (truth_b.events < 1) {
        fprintf(stderr, "search post: no events on the member-1 truth replay\n");
        return 1;
    }
    if (truth_b.skips * 2 > truth_b.events) {
        fprintf(stderr, "search post: post_skip %d is more than half of %d truth events\n",
                truth_b.skips, truth_b.events);
        return 1;
    }
    if (!differed) {
        fprintf(stderr, "search post: mode 2 matched mode 0 after the posterior moved "
                "(w %g %g events %d)\n", truth_b.w[0], truth_b.w[1], truth_b.events);
        return 1;
    }
    if (!(truth_b.w[1] > truth_b.w[0])) {
        fprintf(stderr, "search post: member-1 opponent ended w1=%g <= w0=%g "
                "(checkpoints a.bin hidden-8 phase 0.17, b.bin hidden-8 phase 0.41)\n",
                truth_b.w[1], truth_b.w[0]);
        return 1;
    }
    if (!(truth_a.w[0] > truth_a.w[1])) {
        fprintf(stderr, "search post: member-0 opponent ended w0=%g <= w1=%g "
                "(checkpoints a.bin hidden-8 phase 0.17, b.bin hidden-8 phase 0.41)\n",
                truth_a.w[0], truth_a.w[1]);
        return 1;
    }
    if (n_b != n_a && n_b < 8) {
        fprintf(stderr, "search post: short truth replay\n");
        return 1;
    }
    for (i = 0; i < n_b * 4; ++i) {
        if (fabsf(traj0[i] - traj1[i]) > 1e-5f) {
            fprintf(stderr, "search post: lead 1 posterior trajectory differs at %d\n", i);
            return 1;
        }
    }
#ifndef FICE_SEARCH_DECL_ONLY
    if (search_post_attr_hit_pass(a_bin, 2, mix_paths, mix_w, wires_b, n_b, wire_len,
                                  opp_macros_b, &fix_n, &fix_hit, &old_n, &old_hit) != 0) {
        fprintf(stderr, "search post: attribution hit-rate pass failed\n");
        return 1;
    }
    if (fix_n < 1 || old_n < 1) {
        fprintf(stderr, "search post: attribution hit-rate had no attributed events "
                "(fix %d old %d)\n", fix_n, old_n);
        return 1;
    }
    fix_rate = (float)fix_hit / (float)fix_n;
    old_rate = (float)old_hit / (float)old_n;
    if (!(fix_rate > old_rate + 0.2f)) {
        fprintf(stderr, "search post: game-frame hit rate %g (%d/%d) is not 0.2 above "
                "arrival-frame %g (%d/%d)\n",
                fix_rate, fix_hit, fix_n, old_rate, old_hit, old_n);
        return 1;
    }
#endif
    {
        FiceSearch *search = fice_search_create(
            a_bin, "third_party/FightingICE7.1/data/characters", "ZEN", "ZEN",
            0, 2, 4, 16, 4, 1, 1u);
        const char *one_path[1];
        float one[1] = {1.0f};
        unsigned char wire[512];
        if (search == NULL) return 1;
        if (fice_search_set_opponent_posterior(search, 1) != -1) {
            fprintf(stderr, "search post: mode 1 with k=1 was accepted\n");
            fice_search_free(search);
            return 1;
        }
        one_path[0] = "self";
        if (search_mix_apply(search, 1, one_path, one) != 0
            || fice_search_set_opponent_posterior(search, 1) != -1) {
            fprintf(stderr, "search post: mode 1 after a k=1 set was accepted\n");
            fice_search_free(search);
            return 1;
        }
        if (search_mix_apply(search, 2, mix_paths, mix_w) != 0
            || fice_search_set_opponent_posterior(search, 1) != 0) {
            fprintf(stderr, "search post: mode 1 with k=2 was refused\n");
            fice_search_free(search);
            return 1;
        }
        memset(wire, 0, sizeof(wire));
        wire[0] = 1;
        if (fice_search_observe(search, wire, fice_wire_size(), 0, NULL) != 0) {
            fice_search_free(search);
            return 1;
        }
        if (fice_search_set_opponent_posterior(search, 2) != -1) {
            fprintf(stderr, "search post: a post-observe set was accepted\n");
            fice_search_free(search);
            return 1;
        }
        fice_search_free(search);
    }
    free(wires_b);
    free(wires_a);
    free(opp_macros_b);
    free(traj0);
    free(traj1);
    remove(a_bin); remove(a_json); remove(b_bin); remove(b_json);
    rmdir(dir);
    printf("search post: mode 0 and 1 match; mode 2 differs; skip is low; "
           "truth prefers the generating member (a.bin 0.17 / b.bin 0.41); "
           "lead 0 and 1 share the posterior; refusals hold; "
           "attr hit game-frame %g (%d/%d) arrival-frame %g (%d/%d)\n",
           fix_rate, fix_hit, fix_n, old_rate, old_hit, old_n);
    return 0;
}

#ifdef FICE_SEARCH_PROFILE
static int search_opp_profile_run(const char *a_bin, int k, const char **paths, const float *w,
                                  const char *label) {
    const char *chars = "third_party/FightingICE7.1/data/characters";
    Env env;
    float obs[2][FICE_OBS_SIZE], action[2], reward[2], terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS];
    unsigned char wire[512];
    FiceSearch *search;
    int frame, wire_len, n_decide = 0;
    double ms_sum = 0.0;
    set_up(&env, obs[0], &action[0], &reward[0], &terminal[0], mask[0],
           obs[1], &action[1], &reward[1], &terminal[1], mask[1],
           chars, "ZEN", "ZEN", 1, 1, 500, 14, 4, 0, 1);
    search = fice_search_create(a_bin, chars, "ZEN", "ZEN", 0, 3, 4, 16, 4, 4, 1u);
    if (search == NULL) return 1;
    fice_search_set_lead(search, 1);
    if (k > 0 && fice_search_set_opponent_models(search, k, (const char *const *)paths, w) != 0) {
        fice_search_free(search);
        return 1;
    }
    fice_search_set_match(search, 1, 500);
    search_profile_reset();
    wire_len = fice_wire_size();
    for (frame = 0; frame < 500 && !env.boundary_reached; ++frame) {
        const FiceFrame *view = fice_env_view(&env);
        FiceCtrl ctrl = fice_env_ctrl(&env, 0);
        int own_key = ctrl.valid ? ctrl.key : 0;
        if (fice_wire_from_frame(view, 0, wire, wire_len) != 0 ||
            fice_search_observe(search, wire, wire_len, own_key, &ctrl) != 0) {
            fice_search_free(search);
            return 1;
        }
        if (env.decision_tick % env.action_repeat
                == (env.action_repeat - 1) % env.action_repeat) {
            if (fice_search_begin(search) != 0) {
                fice_search_free(search);
                return 1;
            }
        }
        if (env.decision_tick % env.action_repeat == 0) {
            int chosen = fice_search_decide(search, env.masks[0], NULL);
            if (chosen < 0) {
                fice_search_free(search);
                return 1;
            }
            ms_sum += search->last_ms;
            n_decide++;
            action[0] = (float)chosen;
            action[1] = 0.0f;
        }
        puf_step(&env);
    }
    printf("search_opp_profile %s frames 500 decisions %d mean_ms %.3f "
           "lead_collects %d lead_waits %d lead_fallbacks %d\n",
           label, n_decide, n_decide ? ms_sum / (double)n_decide : 0.0,
           search->lead_collects, search->lead_waits, search->lead_fallbacks);
    search_profile_print(search);
    fice_search_free(search);
    return 0;
}

static int search_opp_profile(void) {
    char dir[] = "/tmp/oice-oppprof-XXXXXX";
    char a_bin[256], a_json[256], b_bin[256], b_json[256], c_bin[256], c_json[256];
    const char *p1[1], *p2[2], *p3[3];
    float w1[1] = {1.0f}, w2[2] = {1.0f, 1.0f}, w3[3] = {1.0f, 1.0f, 1.0f};
    if (mkdtemp(dir) == NULL) return 1;
    snprintf(a_bin, sizeof(a_bin), "%s/a.bin", dir);
    snprintf(a_json, sizeof(a_json), "%s/a.json", dir);
    snprintf(b_bin, sizeof(b_bin), "%s/b.bin", dir);
    snprintf(b_json, sizeof(b_json), "%s/b.json", dir);
    snprintf(c_bin, sizeof(c_bin), "%s/c.bin", dir);
    snprintf(c_json, sizeof(c_json), "%s/c.json", dir);
    if (write_phase_checkpoint(a_bin, a_json, 8, 0.17f) != 0
        || write_phase_checkpoint(b_bin, b_json, 8, 0.41f) != 0
        || write_phase_checkpoint(c_bin, c_json, 8, 0.63f) != 0)
        return 1;
    p1[0] = "self";
    p2[0] = "self"; p2[1] = b_bin;
    p3[0] = "self"; p3[1] = b_bin; p3[2] = c_bin;
    if (search_opp_profile_run(a_bin, 1, p1, w1, "k1") != 0) return 1;
    if (search_opp_profile_run(a_bin, 2, p2, w2, "k2") != 0) return 1;
    if (search_opp_profile_run(a_bin, 3, p3, w3, "k3") != 0) return 1;
    remove(a_bin); remove(a_json); remove(b_bin); remove(b_json);
    remove(c_bin); remove(c_json);
    rmdir(dir);
    return 0;
}
#endif

/* Task 11.6. Biggest affordable issuable move, same rule as the search:
 * mask, energy cost, control. Lower index wins a damage tie. */
static int threat_best(const FiceCharData *data, int energy, FiceAction motion,
                       int control, int *damage_out) {
    FiceFighter fighter;
    unsigned char mask[FICE_NUM_MACROS];
    int i, best = -1, best_damage = -1;
    if (data == NULL) return -1;
    memset(&fighter, 0, sizeof(fighter));
    fighter.data = data;
    fighter.energy = energy;
    fighter.action = motion;
    fighter.state = data->motions[motion].state;
    fighter.control = control ? true : false;
    fighter.remaining_frame = 48;
    fice_action_mask(&fighter, mask);
    for (i = 0; i < FICE_NUM_ISSUABLE; ++i) {
        const FiceMotion *row = &data->motions[fice_issuable[i]];
        int cost, damage;
        if (!mask[i]) continue;
        cost = -(int)row->attack_start_add_energy;
        if (cost > 0 && energy < cost) continue;
        if (!fighter.control) continue;
        damage = (int)row->attack_hit_damage;
        if (damage > best_damage) {
            best_damage = damage;
            best = i;
        }
    }
    if (damage_out != NULL) *damage_out = best_damage;
    return best;
}

static void threat_patch(FiceSearch *search, int energy, FiceAction opp_action,
                         int control, int remaining) {
    HonestAt *slot = &search->at[search->latest % HONEST_RING];
    FiceFighter *own = &slot->view.f[0];
    FiceFighter *opp = &slot->view.f[1];
    const FiceMotion *motion;
    if (!slot->valid || slot->view_empty || own->data == NULL || opp->data == NULL) return;
    motion = &opp->data->motions[opp_action];
    own->hp = 400;
    own->energy = 0;
    own->action = FICE_A_STAND;
    own->state = own->data->motions[FICE_A_STAND].state;
    own->control = true;
    own->remaining_frame = 48;
    own->hit_confirm = false;
    own->has_attack = false;
    own->speed_x = 0;
    own->speed_y = 0;
    own->x = 180;
    own->y = 335;
    own->front = true;
    opp->hp = 400;
    opp->energy = energy;
    opp->action = opp_action;
    opp->state = motion->state;
    opp->control = control ? true : false;
    opp->remaining_frame = remaining;
    opp->hit_confirm = false;
    opp->has_attack = false;
    opp->speed_x = 0;
    opp->speed_y = 0;
    opp->x = 260;
    opp->y = 335;
    opp->front = false;
}

typedef struct {
    int action;
    float ret[2][2];
    int fired;
    int none;
    char actions[128];
    ParticleSig sig;
    float obs[2][FICE_OBS_SIZE];
    float pact[2];
    float reward[2];
    unsigned char pmask[2][FICE_NUM_MACROS];
} ThreatCraft;

/* One decision on a patched delayed view. action_repeat 14 makes the
 * catch-up's only decision the first step, which is that patched fighter. */
static int threat_craft(const char *bin_path, int q, int batched, int energy,
                        FiceAction opp_action, int control, int remaining,
                        ThreatCraft *out) {
    const char *chars = "third_party/FightingICE7.1/data/characters";
    Env env;
    float obs[2][FICE_OBS_SIZE], action[2], reward[2], terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS];
    unsigned char wire[512];
    FiceSearch *search;
    FiceSearchDiag diag;
    HonestAt *slot;
    int frame, wire_len, k, n;
    memset(out, 0, sizeof(*out));
    set_up(&env, obs[0], &action[0], &reward[0], &terminal[0], mask[0],
           obs[1], &action[1], &reward[1], &terminal[1], mask[1],
           chars, "ZEN", "ZEN", 1, 1, 200, 14, 4, 0, 1);
    search = fice_search_create(bin_path, chars, "ZEN", "ZEN", 0, 2, 2, 48, 2, 1, 1u);
    if (search == NULL) return 1;
    search->batched = batched;
    search->action_repeat = 14;
    search->shadow->env.action_repeat = 14;
    if (fice_search_set_threat(search, q) != 0) {
        fice_search_free(search);
        return 1;
    }
    fice_search_set_match(search, 1, 200);
    if (fice_search_diag_enable(search, 1) != 0) {
        fice_search_free(search);
        return 1;
    }
    wire_len = fice_wire_size();
    for (frame = 0; frame <= 28 && !env.boundary_reached; ++frame) {
        const FiceFrame *view = fice_env_view(&env);
        FiceCtrl ctrl = fice_env_ctrl(&env, 0);
        int own_key = ctrl.valid ? ctrl.key : 0;
        if (fice_wire_from_frame(view, 0, wire, wire_len) != 0 ||
            fice_search_observe(search, wire, wire_len, own_key, &ctrl) != 0) {
            fice_search_free(search);
            return 1;
        }
        if (frame == 28) break;
        action[0] = 0.0f;
        action[1] = 0.0f;
        puf_step(&env);
    }
    slot = &search->at[search->latest % HONEST_RING];
    if (search->latest != 28 || !slot->valid || slot->view_empty || slot->view.f[1].data == NULL) {
        fprintf(stderr, "search threat: frame 28 view was not ready (latest %d empty %d)\n",
                search->latest, slot->valid ? slot->view_empty : -1);
        fice_search_free(search);
        return 1;
    }
    threat_patch(search, energy, opp_action, control, remaining);
    out->action = fice_search_decide(search, env.masks[0], NULL);
    if (out->action < 0 || fice_search_diag_get(search, &diag, sizeof(diag)) != 0) {
        fice_search_free(search);
        return 1;
    }
    for (k = 0; k < diag.core.k && k < 2; ++k)
        for (n = 0; n < diag.core.n && n < 2; ++n)
            out->ret[k][n] = diag.returns[k][n];
    out->fired = fice_search_threat_fired(search);
    out->none = fice_search_threat_none(search);
    if (fice_search_threat_actions(search, out->actions, (int)sizeof(out->actions)) != 0) {
        fice_search_free(search);
        return 1;
    }
    if (search->particles == NULL) {
        fice_search_free(search);
        return 1;
    }
    particle_sig(&out->sig, &search->particles[1].env);
    memcpy(out->obs, search->particles[1].obs, sizeof(out->obs));
    memcpy(out->pact, search->particles[1].action, sizeof(out->pact));
    memcpy(out->reward, search->particles[1].reward, sizeof(out->reward));
    memcpy(out->pmask, search->particles[1].mask, sizeof(out->pmask));
    fice_search_free(search);
    return 0;
}

static int threat_particle_same(const ThreatCraft *a, const ThreatCraft *b) {
    return memcmp(&a->sig, &b->sig, sizeof(a->sig)) == 0
        && memcmp(a->obs, b->obs, sizeof(a->obs)) == 0
        && memcmp(a->pact, b->pact, sizeof(a->pact)) == 0
        && memcmp(a->reward, b->reward, sizeof(a->reward)) == 0
        && memcmp(a->pmask, b->pmask, sizeof(a->pmask)) == 0;
}

/* mode 0 leaves q unset. mode 1 calls set_threat(0). mode 2 sets 1, then 0. */
static int threat_replay(const char *bin_path, int threads, int batched, int mode,
                         SearchModelPass *pass) {
    const char *chars = "third_party/FightingICE7.1/data/characters";
    Env env;
    float obs[2][FICE_OBS_SIZE], action[2], reward[2], terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS];
    unsigned char wire[512];
    FiceSearch *search;
    int frame, wire_len;
    memset(pass, 0, sizeof(*pass));
    set_up(&env, obs[0], &action[0], &reward[0], &terminal[0], mask[0],
           obs[1], &action[1], &reward[1], &terminal[1], mask[1],
           chars, "ZEN", "ZEN", 1, 1, 200, 14, 4, 0, 1);
    search = fice_search_create(bin_path, chars, "ZEN", "ZEN", 0, 2, 2, 4, 2, threads, 1u);
    if (search == NULL) return 1;
    search->batched = batched;
    if (mode == 2 && fice_search_set_threat(search, 1) != 0) {
        fice_search_free(search);
        return 1;
    }
    if (mode != 0 && fice_search_set_threat(search, 0) != 0) {
        fice_search_free(search);
        return 1;
    }
    fice_search_set_match(search, 1, 200);
    if (fice_search_diag_enable(search, 1) != 0) {
        fice_search_free(search);
        return 1;
    }
    wire_len = fice_wire_size();
    for (frame = 0; frame < 96 && !env.boundary_reached; ++frame) {
        const FiceFrame *view = fice_env_view(&env);
        FiceCtrl ctrl = fice_env_ctrl(&env, 0);
        int own_key = ctrl.valid ? ctrl.key : 0;
        if (fice_wire_from_frame(view, 0, wire, wire_len) != 0 ||
            fice_search_observe(search, wire, wire_len, own_key, &ctrl) != 0) {
            fice_search_free(search);
            return 1;
        }
        if (env.decision_tick % env.action_repeat == 0) {
            FiceSearchDiag diag;
            int chosen = fice_search_decide(search, env.masks[0], NULL);
            if (chosen < 0) {
                fice_search_free(search);
                return 1;
            }
            if (pass->n < 400) {
                int k, n;
                pass->action[pass->n] = chosen;
                if (fice_search_diag_get(search, &diag, sizeof(diag)) == 0)
                    for (k = 0; k < diag.core.k && k < 2; ++k)
                        for (n = 0; n < diag.core.n && n < 2; ++n)
                            pass->ret[pass->n][k][n] = diag.returns[k][n];
                pass->n++;
            }
            action[0] = (float)chosen;
            action[1] = 0.0f;
        }
        puf_step(&env);
    }
    if (search->threat_fired != 0 || search->threat_none != 0) {
        fice_search_free(search);
        return 1;
    }
    fice_search_free(search);
    return 0;
}

static int threat_returns_differ(const ThreatCraft *a, const ThreatCraft *b) {
    int k, n;
    for (k = 0; k < 2; ++k)
        for (n = 0; n < 2; ++n)
            if (a->ret[k][n] != b->ret[k][n]) return 1;
    return 0;
}

static int search_threat_self_test(void) {
    char dir[] = "/tmp/oice-threat-XXXXXX";
    char bin_path[256], json_path[256];
    static SearchModelPass plain, zero, back, scalar;
    static ThreatCraft super_q, plain_q, cheap, stun_q, stun_plain, super_scalar;
    FiceSearch *search;
    int threads, best, damage;
    unsigned char mask[FICE_NUM_MACROS];
    FiceFighter fighter;
    if (mkdtemp(dir) == NULL) return 1;
    snprintf(bin_path, sizeof(bin_path), "%s/a.bin", dir);
    snprintf(json_path, sizeof(json_path), "%s/a.json", dir);
    if (write_phase_checkpoint(bin_path, json_path, 8, 0.17f) != 0) return 1;
    for (threads = 1; threads <= 2; ++threads) {
        if (threat_replay(bin_path, threads, 1, 0, &plain) != 0
            || threat_replay(bin_path, threads, 1, 1, &zero) != 0
            || threat_replay(bin_path, threads, 1, 2, &back) != 0) {
            fprintf(stderr, "search threat: q=0 replay failed at T%d\n", threads);
            return 1;
        }
        if (plain.n < 8 || plain.n != zero.n || plain.n != back.n
            || memcmp(plain.action, zero.action, sizeof(plain.action)) != 0
            || memcmp(plain.ret, zero.ret, sizeof(plain.ret)) != 0
            || memcmp(plain.action, back.action, sizeof(plain.action)) != 0
            || memcmp(plain.ret, back.ret, sizeof(plain.ret)) != 0) {
            fprintf(stderr, "search threat: T%d q=0 differs from the default\n", threads);
            return 1;
        }
        if (threat_replay(bin_path, 1, 0, 0, &scalar) != 0
            || memcmp(plain.action, scalar.action, sizeof(plain.action)) != 0
            || memcmp(plain.ret, scalar.ret, sizeof(plain.ret)) != 0) {
            fprintf(stderr, "search threat: T%d q=0 batched differs from scalar\n", threads);
            return 1;
        }
    }
    if (threat_craft(bin_path, 1, 1, 200, FICE_A_STAND, 1, 48, &super_q) != 0
        || threat_craft(bin_path, 0, 1, 200, FICE_A_STAND, 1, 48, &plain_q) != 0) {
        fprintf(stderr, "search threat: crafted standing pass failed\n");
        return 1;
    }
    if (super_q.fired < 1 || strncmp(super_q.actions, "STAND_D_DF_FC ", 14) != 0) {
        fprintf(stderr, "search threat: expected STAND_D_DF_FC, fired %d actions '%s'\n",
                super_q.fired, super_q.actions);
        return 1;
    }
    /* The counter names the issue; the particle must also be in the move
     * at the end of the catch-up, or the keys never started it. */
    if (super_q.sig.frame.f[1].action != FICE_A_STAND_D_DF_FC
        || plain_q.sig.frame.f[1].action == FICE_A_STAND_D_DF_FC) {
        fprintf(stderr, "search threat: threat particle ends in %s, plain in %s\n",
                fice_action_names[super_q.sig.frame.f[1].action],
                fice_action_names[plain_q.sig.frame.f[1].action]);
        return 1;
    }
    if (!threat_returns_differ(&super_q, &plain_q)) {
        fprintf(stderr, "search threat: q=1 rollouts matched q=0 "
                "(%g %g / %g %g vs %g %g / %g %g)\n",
                super_q.ret[0][0], super_q.ret[0][1], super_q.ret[1][0], super_q.ret[1][1],
                plain_q.ret[0][0], plain_q.ret[0][1], plain_q.ret[1][0], plain_q.ret[1][1]);
        return 1;
    }
    {
        Env env;
        float obs[2][FICE_OBS_SIZE], action[2], reward[2], terminal[2];
        unsigned char envmask[2][FICE_NUM_MACROS];
        set_up(&env, obs[0], &action[0], &reward[0], &terminal[0], envmask[0],
               obs[1], &action[1], &reward[1], &terminal[1], envmask[1],
               "third_party/FightingICE7.1/data/characters", "ZEN", "ZEN",
               1, 1, 40, 14, 4, 0, 1);
        best = threat_best(&env.chars[1], 100, FICE_A_STAND, 1, &damage);
        if (best < 0 || strcmp(fice_action_names[fice_issuable[best]], "STAND_D_DF_FC") == 0) {
            fprintf(stderr, "search threat: energy 100 still selects the super\n");
            return 1;
        }
        memset(&fighter, 0, sizeof(fighter));
        fighter.data = &env.chars[1];
        fighter.energy = 100;
        fighter.action = FICE_A_STAND;
        fighter.state = env.chars[1].motions[FICE_A_STAND].state;
        fighter.control = true;
        fice_action_mask(&fighter, mask);
        if (!mask[best]) {
            fprintf(stderr, "search threat: expected action %s is masked off\n",
                    fice_action_names[fice_issuable[best]]);
            return 1;
        }
        if (threat_craft(bin_path, 1, 1, 100, FICE_A_STAND, 1, 48, &cheap) != 0) return 1;
        {
            const char *name = fice_action_names[fice_issuable[best]];
            size_t nlen = strlen(name);
            if (cheap.fired < 1 || strncmp(cheap.actions, name, nlen) != 0
                || cheap.actions[nlen] != ' ' || strstr(cheap.actions, "STAND_D_DF_FC") != NULL) {
                fprintf(stderr, "search threat: energy 100 fired '%s', expected %s (%d)\n",
                        cheap.actions, name, damage);
                return 1;
            }
        }
    }
    if (threat_craft(bin_path, 1, 1, 200, FICE_A_STAND_RECOV, 0, 40, &stun_q) != 0
        || threat_craft(bin_path, 0, 1, 200, FICE_A_STAND_RECOV, 0, 40, &stun_plain) != 0) {
        fprintf(stderr, "search threat: hit-stun pass failed\n");
        return 1;
    }
    if (stun_q.none < 1 || stun_q.fired != 0 || !threat_particle_same(&stun_q, &stun_plain)) {
        fprintf(stderr, "search threat: hit-stun fired %d none %d particle mismatch %d\n",
                stun_q.fired, stun_q.none, threat_particle_same(&stun_q, &stun_plain));
        return 1;
    }
    if (threat_craft(bin_path, 1, 0, 200, FICE_A_STAND, 1, 48, &super_scalar) != 0) return 1;
    if (super_scalar.action != super_q.action
        || memcmp(super_scalar.ret, super_q.ret, sizeof(super_q.ret)) != 0
        || strcmp(super_scalar.actions, super_q.actions) != 0) {
        fprintf(stderr, "search threat: q=1 scalar action %d/'%s' batched %d/'%s'\n",
                super_scalar.action, super_scalar.actions, super_q.action, super_q.actions);
        return 1;
    }
    search = fice_search_create(bin_path, "third_party/FightingICE7.1/data/characters",
                                "ZEN", "ZEN", 0, 2, 2, 4, 2, 1, 1u);
    if (search == NULL) return 1;
    if (fice_search_set_threat(search, 2) != -1 || fice_search_set_threat(search, -1) != -1) {
        fprintf(stderr, "search threat: q outside 0..P-1 was accepted\n");
        fice_search_free(search);
        return 1;
    }
/* honest_p is a macro for the process-wide search. This object is local. */
#undef honest_p
    search->honest_p = 0;
    if (fice_search_set_threat(search, 0) != -1 || fice_search_set_threat(search, 1) != -1) {
        fprintf(stderr, "search threat: honest off was accepted\n");
        fice_search_free(search);
        return 1;
    }
    search->honest_p = 2;
#define honest_p (fs->honest_p)
    if (fice_search_set_threat(search, 1) != 0) {
        fprintf(stderr, "search threat: q=1 was refused before the match\n");
        fice_search_free(search);
        return 1;
    }
    fice_search_set_match(search, 1, 40);
    if (fice_search_begin(search) != 0 || fice_search_set_threat(search, 0) != -1) {
        fprintf(stderr, "search threat: a call after begin was accepted\n");
        fice_search_free(search);
        return 1;
    }
    fice_search_free(search);
    remove(bin_path);
    remove(json_path);
    rmdir(dir);
    printf("search threat: q=0 matches the default at T1 and T2, batched and scalar; "
           "a free opponent fires STAND_D_DF_FC; a cheaper bar and hit-stun follow the rule\n");
    return 0;
}

static int search_diag_self_test(const char *bin_path) {
    SearchDiagPass off, on;
    FiceSearchDiag diag;
    FiceSearch *search;
    int i;
    if (search_diag_pass(bin_path, 0, 0, 0, &off) != 0
        || search_diag_pass(bin_path, 0, 1, 0, &on) != 0) {
        return 1;
    }
    if (off.n != on.n || off.rng_after != on.rng_after) {
        fprintf(stderr, "search diag: diagnostics changed %d/%d decisions or the RNG\n",
                off.n, on.n);
        return 1;
    }
    for (i = 0; i < off.n; ++i)
        if (off.action[i] != on.action[i]) {
            fprintf(stderr, "search diag: decision %d off %d on %d\n",
                    i, off.action[i], on.action[i]);
            return 1;
        }
    if (search_diag_pass(bin_path, 1, 1, 0, &on) != 0) return 1;
    if (search_diag_pass(bin_path, 0, 1, 1, &on) != 0) return 1;
    if (on.n != off.n) {
        fprintf(stderr, "search factor: diagnostics changed the decision count\n");
        return 1;
    }
    for (i = 0; i < off.n; ++i)
        if (off.action[i] != on.action[i]) {
            fprintf(stderr, "search factor: decision %d off %d on %d\n",
                    i, off.action[i], on.action[i]);
            return 1;
        }
    if (on.n < 1) {
        fprintf(stderr, "search diag: lead 1 made no decisions\n");
        return 1;
    }
    /* A reset drops any uncommitted job and record. */
    search = fice_search_create(bin_path, "third_party/FightingICE7.1/data/characters",
                                "ZEN", "ZEN", 0, 2, 2, 4, 2, 1, 1u);
    if (search == NULL) return 1;
    if (fice_search_diag_enable(search, 1) != 0
        || fice_search_diag_get(search, &diag, sizeof(diag)) != 1) {
        fprintf(stderr, "search diag: empty record was available\n");
        fice_search_free(search);
        return 1;
    }
    fice_search_round_reset(search);
    if (fice_search_diag_get(search, &diag, sizeof(diag)) != 1) {
        fprintf(stderr, "search diag: reset kept a record\n");
        fice_search_free(search);
        return 1;
    }
    if (fice_search_diag_get(search, &diag, sizeof(diag) - 1) != -1) {
        fprintf(stderr, "search diag: undersized get was accepted\n");
        fice_search_free(search);
        return 1;
    }
    fice_search_free(search);
    /* The record's capacity is checked at enable, not silently truncated. */
    search = fice_search_create(bin_path, "third_party/FightingICE7.1/data/characters",
                                "ZEN", "ZEN", 0, FICE_SEARCH_DIAG_MAX_K + 1, 1, 0, 1, 1, 1u);
    if (search == NULL) return 1;
    if (fice_search_diag_enable(search, 1) != -1) {
        fprintf(stderr, "search diag: oversize K was accepted\n");
        fice_search_free(search);
        return 1;
    }
    fice_search_free(search);
    search = fice_search_create(bin_path, "third_party/FightingICE7.1/data/characters",
                                "ZEN", "ZEN", 0, FICE_SEARCH_FACTOR_MAX_K, 4, 16, 4, 1, 1u);
    if (search == NULL || fice_search_factor_diag_enable(search, 1) != 0) {
        fprintf(stderr, "search factor: all-legal K was refused\n");
        fice_search_free(search);
        return 1;
    }
    fice_search_free(search);
    search = fice_search_create(bin_path, "third_party/FightingICE7.1/data/characters",
                                "ZEN", "ZEN", 0, FICE_SEARCH_FACTOR_MAX_K + 1, 1, 0, 1, 1, 1u);
    if (search == NULL || fice_search_factor_diag_enable(search, 1) != -1) {
        fprintf(stderr, "search factor: oversize K was accepted\n");
        fice_search_free(search);
        return 1;
    }
    fice_search_free(search);
    search = fice_search_create(bin_path, "third_party/FightingICE7.1/data/characters",
                                "ZEN", "ZEN", 0, 3, FICE_SEARCH_FACTOR_MAX_N + 1, 0, 1, 1, 1u);
    if (search == NULL || fice_search_factor_diag_enable(search, 1) != -1) {
        fprintf(stderr, "search factor: oversize N was accepted\n");
        fice_search_free(search);
        return 1;
    }
    fice_search_free(search);
    if (search_diag_cancel_self_test(bin_path) != 0) return 1;
    printf("search diag: sync and lead 1 match the issued key, off is identical\n");
    return 0;
}

#ifndef FICE_SEARCH_DECL_ONLY
/* Task 10.2c1-c4. The opaque adapter refuses unavailable oracle state, a
 * missing frozen opponent, honest rollouts before reconstruction, and an
 * undersized output buffer; reset and a later round remain usable. */
static int probe_self_test(void) {
    const char *chars = "third_party/FightingICE7.1/data/characters";
    char dir[] = "/tmp/oice-probe-XXXXXX";
    char bin_path[256], json_path[256], wire[512];
    Env env;
    float obs[2][FICE_OBS_SIZE], action[2], reward[2], terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS];
    FiceProbe *probe;
    FiceProbeDiag diag;
    int frame, wire_len;
    if (mkdtemp(dir) == NULL) return 1;
    snprintf(bin_path, sizeof(bin_path), "%s/weights.bin", dir);
    snprintf(json_path, sizeof(json_path), "%s/weights.json", dir);
    if (write_tiny_checkpoint(bin_path, json_path) != 0) return 1;
    probe = fice_probe_create(bin_path, NULL, chars, "ZEN", "ZEN", 0, 1u, 2, 1, 0);
    if (probe == NULL) {
        fprintf(stderr, "probe self-test: create failed\n");
        return 1;
    }
    if (fice_probe_set_match(probe, 1, 40) != 0) return 1;
    if (fice_probe_run(probe, 3, 4, 16, FICE_TEACHER_MEMORY_RESET,
                       FICE_PROBE_STATE_TRUE, FICE_PROBE_OPP_LIVE, 0,
                       NULL, 0, NULL, 0, NULL, 0, 1u, &diag, sizeof(diag)) != -1) {
        fprintf(stderr, "probe self-test: TRUE ran before a replay\n");
        return 1;
    }
    if (fice_probe_run(probe, 3, 4, 16, FICE_TEACHER_MEMORY_RESET,
                       FICE_PROBE_STATE_TRUE, FICE_PROBE_OPP_FROZEN, 0,
                       NULL, 0, NULL, 0, NULL, 0, 1u, &diag, sizeof(diag)) != -1) {
        fprintf(stderr, "probe self-test: missing frozen opponent was accepted\n");
        return 1;
    }
    if (fice_probe_round_start(probe, 0) != 0) return 1;
    if (fice_probe_run(probe, 3, 4, 16, FICE_TEACHER_MEMORY_RESET,
                       FICE_PROBE_STATE_TRUE, FICE_PROBE_OPP_LIVE, 0,
                       NULL, 0, NULL, 0, NULL, 0, 1u, &diag, sizeof(diag)) != 0) {
        fprintf(stderr, "probe self-test: TRUE failed after round_start\n");
        return 1;
    }
    if (diag.state_mode != FICE_PROBE_STATE_TRUE || diag.core.particles != 0
        || diag.core.k < 1 || diag.core.horizon != 16) {
        fprintf(stderr, "probe self-test: bad TRUE record\n");
        return 1;
    }
    if (fice_probe_run(probe, 3, 4, 16, FICE_TEACHER_MEMORY_RESET,
                       FICE_PROBE_STATE_TRUE, FICE_PROBE_OPP_LIVE, 0,
                       NULL, 0, NULL, 0, NULL, 0, 1u, &diag, sizeof(diag) - 1) != -1) {
        fprintf(stderr, "probe self-test: undersized output was accepted\n");
        return 1;
    }
    if (fice_probe_run(probe, 3, 4, 16, FICE_TEACHER_MEMORY_RESET,
                       FICE_PROBE_STATE_HONEST, FICE_PROBE_OPP_LIVE, 0,
                       NULL, 0, NULL, 0, NULL, 0, 1u, &diag, sizeof(diag)) != -1) {
        fprintf(stderr, "probe self-test: HONEST ran before reconstruction\n");
        return 1;
    }
    /* Drive both the truth replay and the bridge-visible history. */
    set_up(&env, obs[0], &action[0], &reward[0], &terminal[0], mask[0],
           obs[1], &action[1], &reward[1], &terminal[1], mask[1],
           chars, "ZEN", "ZEN", 1, 1, 40, 14, 4, 0, 1);
    wire_len = fice_wire_size();
    for (frame = 0; frame < 20; ++frame) {
        const FiceFrame *view = fice_env_view(&env);
        FiceCtrl ctrl = fice_env_ctrl(&env, 0);
        int own_key = ctrl.valid ? ctrl.key : 0;
        if (fice_wire_from_frame(view, 0, wire, wire_len) != 0
            || fice_probe_observe(probe, wire, wire_len, own_key, &ctrl) != 0
            || fice_probe_step_keys(probe, 0, 0) < 0) {
            fprintf(stderr, "probe self-test: replay failed at %d\n", frame);
            return 1;
        }
        action[0] = 0.0f;
        action[1] = 0.0f;
        puf_step(&env);
    }
    /* Reviewer R2-prep. Frame 0 opens the round without advancing the
     * counters, as in the env, so after frames 0..19 a decision row's
     * decision_tick is 19, not 20. */
    if (probe->truth.decision_tick != 19 || probe->truth.tick != 19) {
        fprintf(stderr, "probe self-test: truth decision_tick %d after 20 frames\n",
                probe->truth.decision_tick);
        return 1;
    }
    {
        int keys[2] = {1, 2}, macros[1] = {5};
        if (fice_probe_set_context(probe, 1, 5, 2, 3, 1, keys, 2, macros, 1) != 0
            || probe->truth.latched_action[1] != 5 || probe->truth.hist_nkey[1] != 2
            || probe->truth.hist_nmacro[1] != 1 || probe->truth.ctrl_phase[1] != 3
            || fice_probe_set_context(probe, 1, FICE_NUM_MACROS, 0, 0, 1, NULL, 0, NULL, 0) != -1) {
            fprintf(stderr, "probe self-test: set_context\n");
            return 1;
        }
    }
    if (fice_probe_run(probe, 3, 4, 16, FICE_TEACHER_MEMORY_RESET,
                       FICE_PROBE_STATE_HONEST, FICE_PROBE_OPP_LIVE, 0,
                       NULL, 0, NULL, 0, NULL, 0, 1u, &diag, sizeof(diag)) != 0) {
        fprintf(stderr, "probe self-test: HONEST failed after ready\n");
        return 1;
    }
    if (diag.state_mode != FICE_PROBE_STATE_HONEST || diag.core.particles != 2
        || diag.core.starts != 2 || diag.core.k < 1) {
        fprintf(stderr, "probe self-test: bad HONEST record\n");
        return 1;
    }
    if (fice_probe_round_start(probe, 1) != 0) return 1;
    if (fice_probe_step_keys(probe, 0, 0) < 0 || fice_probe_set_action(probe, 0) != 0) return 1;
    if (fice_probe_run(probe, 3, 4, 16, FICE_TEACHER_MEMORY_RESET,
                       FICE_PROBE_STATE_TRUE, FICE_PROBE_OPP_SCRIPTED, 0,
                       NULL, 0, NULL, 0, NULL, 0, 1u, &diag, sizeof(diag)) != 0) {
        fprintf(stderr, "probe self-test: round 1 TRUE failed\n");
        return 1;
    }
    if (diag.opponent_mode != FICE_PROBE_OPP_SCRIPTED) return 1;
    fice_probe_free(probe);
    remove(bin_path);
    remove(json_path);
    rmdir(dir);
    printf("probe self-test ok\n");
    return 0;
}
#endif

/* The search observation's key history is the keys already emitted.
 * A phantom 0 on the first call, pushed after the observation, shifts
 * that history by one against the env. */
static int search_hist_self_test(void) {
    const char *chars = "third_party/FightingICE7.1/data/characters";
    char dir[] = "/tmp/oice-hist-XXXXXX";
    char bin_path[256], json_path[256];
    Env env;
    float obs[2][FICE_OBS_SIZE], action[2], reward[2], terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS];
    FiceSearch *search;
    unsigned char wire[512];
    int frame, i;
    if (mkdtemp(dir) == NULL) return 1;
    snprintf(bin_path, sizeof(bin_path), "%s/weights.bin", dir);
    snprintf(json_path, sizeof(json_path), "%s/weights.json", dir);
    if (write_tiny_checkpoint(bin_path, json_path) != 0) return 1;
    set_up(&env, obs[0], &action[0], &reward[0], &terminal[0], mask[0],
           obs[1], &action[1], &reward[1], &terminal[1], mask[1],
           chars, "ZEN", "ZEN", 1, 1, 40, 14, 4, 0, 1);
    search = fice_search_create(bin_path, chars, "ZEN", "ZEN", 0, 1, 1, 0, 1, 1, 1u);
    if (search == NULL) {
        fprintf(stderr, "search hist: create failed\n");
        return 1;
    }
    fice_search_set_match(search, 1, 40);
    if (search->shadow->env.rounds != 1 || search->shadow->env.round_frames != 40 ||
        search->shadow->env.game.cfg.round_frames != 40) {
        fprintf(stderr, "search hist: set_match did not store the round length\n");
        fice_search_free(search);
        return 1;
    }
    for (frame = 0; frame < 36 && !env.boundary_reached; ++frame) {
        const FiceFrame *view = fice_env_view(&env);
        FiceCtrl ctrl = fice_env_ctrl(&env, 0);
        int own_key = ctrl.valid ? ctrl.key : 0;
        int wire_len = fice_wire_size();
        if (wire_len > (int)sizeof(wire) || fice_wire_from_frame(view, 0, wire, wire_len) != 0) {
            fprintf(stderr, "search hist: wire failed at %d\n", frame);
            fice_search_free(search);
            return 1;
        }
        if (fice_search_observe(search, wire, wire_len, own_key, &ctrl) != 0) {
            fprintf(stderr, "search hist: observe failed at %d\n", frame);
            fice_search_free(search);
            return 1;
        }
        for (i = FICE_OBS_HIST_KEY; i < FICE_OBS_HIST_MACRO; ++i) {
            if (search->shadow->obs[0][i] != env.agents[0].observations[i]) {
                fprintf(stderr, "search hist: frame %d obs[%d] search %g env %g\n",
                        frame, i, search->shadow->obs[0][i], env.agents[0].observations[i]);
                fice_search_free(search);
                return 1;
            }
        }
        if (search->shadow->env.game.n_hist != env.game.n_hist) {
            fprintf(stderr, "search hist: frame %d n_hist search %d env %d\n",
                    frame, search->shadow->env.game.n_hist, env.game.n_hist);
            fice_search_free(search);
            return 1;
        }
        for (i = 0; i < env.game.n_hist; ++i) {
            if (search->shadow->env.game.hist[i][0] != env.game.hist[i][0]) {
                fprintf(stderr, "search hist: frame %d command[%d] search %d env %d\n",
                        frame, i, (int)search->shadow->env.game.hist[i][0], (int)env.game.hist[i][0]);
                fice_search_free(search);
                return 1;
            }
        }
        if (search->shadow->env.latched_keys[0][0] != env.latched_keys[0][0] ||
            search->shadow->env.latched_keys[0][1] != env.latched_keys[0][1] ||
            search->shadow->env.latched_keys[0][2] != env.latched_keys[0][2]) {
            fprintf(stderr, "search hist: frame %d latched search %d %d %d env %d %d %d\n",
                    frame,
                    (int)search->shadow->env.latched_keys[0][0],
                    (int)search->shadow->env.latched_keys[0][1],
                    (int)search->shadow->env.latched_keys[0][2],
                    (int)env.latched_keys[0][0], (int)env.latched_keys[0][1],
                    (int)env.latched_keys[0][2]);
            fice_search_free(search);
            return 1;
        }
        if (env.decision_tick % env.action_repeat == 0) {
            int chosen = fice_search_decide(search, env.masks[0], NULL);
            action[0] = (float)chosen;
            action[1] = 0.0f;
        }
        puf_step(&env);
    }
    fice_search_free(search);
    if (search_diag_self_test(bin_path) != 0) return 1;
    if (search_model_self_test() != 0) return 1;
    if (search_mix_self_test() != 0) return 1;
    if (search_post_self_test() != 0) return 1;
    if (search_threat_self_test() != 0) return 1;
    remove(bin_path);
    remove(json_path);
    rmdir(dir);
    printf("search hist: key history matches the env\n");
    return 0;
}

/* Task 8.10e. L = 0 matches a run that does not pass --search-lead.
 * L = 2 computed on the coordinator matches the same decisions run inline
 * on the calling thread, from the snapshot begin took. */
static int search_lead_self_test(void) {
    char dir[] = "/tmp/oice-lead-XXXXXX";
    char bin_path[256], json_path[256], plain_path[256], lead0_path[256];
    char *base[] = {
        "env_eval", "--policy", "checkpoint", "--weights", bin_path,
        "--bot", "9", "--episodes", "1", "--seed", "3",
        "--rounds", "1", "--round-frames", "64", "--delay", "14",
        "--policy-cadence", "frame", "--search", "1,1,4", "--honest", "1",
        "--search-threads", "2", NULL
    };
    char *lead0[] = {
        "env_eval", "--policy", "checkpoint", "--weights", bin_path,
        "--bot", "9", "--episodes", "1", "--seed", "3",
        "--rounds", "1", "--round-frames", "64", "--delay", "14",
        "--policy-cadence", "frame", "--search", "1,1,4", "--honest", "1",
        "--search-threads", "2", "--search-lead", "0", NULL
    };
    char *threaded[] = {
        "env_eval", "--policy", "checkpoint", "--weights", bin_path,
        "--bot", "9", "--episodes", "1", "--seed", "3",
        "--rounds", "1", "--round-frames", "64", "--delay", "14",
        "--policy-cadence", "frame", "--search", "1,1,4", "--honest", "1",
        "--search-threads", "2", "--search-lead", "2", NULL
    };
    char *inlined[] = {
        "env_eval", "--policy", "checkpoint", "--weights", bin_path,
        "--bot", "9", "--episodes", "1", "--seed", "3",
        "--rounds", "1", "--round-frames", "64", "--delay", "14",
        "--policy-cadence", "frame", "--search", "1,1,4", "--honest", "1",
        "--search-threads", "2", "--search-lead", "2", "--search-lead-inline", NULL
    };
    int status, rows, n_inline, n_thread, i;
    int saved_inline[64], saved_thread[64];
    if (mkdtemp(dir) == NULL) return 1;
    snprintf(bin_path, sizeof(bin_path), "%s/weights.bin", dir);
    snprintf(json_path, sizeof(json_path), "%s/weights.json", dir);
    snprintf(plain_path, sizeof(plain_path), "%s/plain.txt", dir);
    snprintf(lead0_path, sizeof(lead0_path), "%s/lead0.txt", dir);
    /* Spec 4, not the current spec. Search on spec 5 is refused, and this
     * test is the lead clock, which still runs on a v4 cell. */
    {
        const int hidden = 8, layers = 1, obs = FICE_OBS_V4_SIZE;
        int count = tiny_weight_count(obs, hidden, layers, FICE_NUM_ISSUABLE);
        FILE *bin = fopen(bin_path, "wb");
        FILE *json;
        int w;
        if (bin == NULL) return 1;
        for (w = 0; w < count; ++w) {
            float v = 0.0f;
            if (fwrite(&v, sizeof(v), 1, bin) != 1) {
                fclose(bin);
                return 1;
            }
        }
        fclose(bin);
        json = fopen(json_path, "w");
        if (json == NULL) return 1;
        fprintf(json,
                "{\n  \"obs_size\": %d,\n  \"hidden_size\": %d,\n  \"num_layers\": %d,\n"
                "  \"act_sizes\": [\n    %d\n  ],\n  \"obs_spec\": 4,\n  \"abi\": %d,\n"
                "  \"sampling\": \"argmax\"\n}\n",
                obs, hidden, layers, FICE_NUM_ISSUABLE, fice_abi_version());
        fclose(json);
    }
    status = capture_eval((int)(sizeof(base) / sizeof(base[0])) - 1, base, plain_path);
    if (status != 0) {
        fprintf(stderr, "search lead: L=0 base exited %d\n", status);
        return status;
    }
    status = capture_eval((int)(sizeof(lead0) / sizeof(lead0[0])) - 1, lead0, lead0_path);
    if (status != 0) {
        fprintf(stderr, "search lead: --search-lead 0 exited %d\n", status);
        return status;
    }
    rows = lines_match_except_search(plain_path, lead0_path);
    if (rows < 2) {
        fprintf(stderr, "search lead: L=0 diverged from today's search\n");
        return 1;
    }
    choice_log_on = 1;
    choice_n = 0;
    status = quiet_eval((int)(sizeof(inlined) / sizeof(inlined[0])) - 1, inlined);
    if (status != 0) {
        fprintf(stderr, "search lead: inline L=2 exited %d\n", status);
        return status;
    }
    n_inline = choice_n;
    if (n_inline < 1 || n_inline > (int)(sizeof(saved_inline) / sizeof(saved_inline[0]))) {
        fprintf(stderr, "search lead: inline decisions %d\n", n_inline);
        return 1;
    }
    memcpy(saved_inline, choice_log, (size_t)n_inline * sizeof(int));
    choice_n = 0;
    status = quiet_eval((int)(sizeof(threaded) / sizeof(threaded[0])) - 1, threaded);
    if (status != 0) {
        fprintf(stderr, "search lead: threaded L=2 exited %d\n", status);
        return status;
    }
    n_thread = choice_n;
    choice_log_on = 0;
    if (n_thread != n_inline) {
        fprintf(stderr, "search lead: inline decisions %d, threaded %d\n", n_inline, n_thread);
        return 1;
    }
    memcpy(saved_thread, choice_log, (size_t)n_thread * sizeof(int));
    for (i = 0; i < n_inline; ++i) {
        if (saved_inline[i] != saved_thread[i]) {
            fprintf(stderr, "search lead: decision %d inline %d threaded %d\n",
                    i, saved_inline[i], saved_thread[i]);
            return 1;
        }
    }
    /* L = 1 begins on the frame before the first honest decision, so the
     * coordinator builds the worker pool itself. */
    {
        char *lead1[] = {
            "env_eval", "--policy", "checkpoint", "--weights", bin_path,
            "--bot", "9", "--episodes", "1", "--seed", "3",
            "--rounds", "1", "--round-frames", "64", "--delay", "14",
            "--policy-cadence", "frame", "--search", "1,1,4", "--honest", "1",
            "--search-threads", "2", "--search-lead", "1", NULL
        };
        choice_log_on = 1;
        choice_n = 0;
        status = quiet_eval((int)(sizeof(lead1) / sizeof(lead1[0])) - 1, lead1);
        choice_log_on = 0;
        if (status != 0 || choice_n < 1) {
            fprintf(stderr, "search lead: L=1 exited %d decisions %d\n", status, choice_n);
            return status != 0 ? status : 1;
        }
    }
    remove(bin_path);
    remove(json_path);
    remove(plain_path);
    remove(lead0_path);
    rmdir(dir);
    printf("search lead: L=0 matches, L=2 inline and threaded agree (%d decisions)\n", n_inline);
    return 0;
}

/* 14.1a rework 6. One recorded prefix. solo begins only on the target's lead
 * frame; otherwise every lead frame begins, which is what the probe does. */
typedef struct {
    unsigned char wire[512];
    int own_key;
    FiceCtrl ctrl;
    unsigned char mask[FICE_NUM_MACROS];
    int decision_tick;
} SearchThreadRow;

static int search_prefix_action(const char *bin, const SearchThreadRow *rows, int wire_len,
                                int target, int threads, int solo) {
    const char *chars = "third_party/FightingICE7.1/data/characters";
    FiceSearch *search;
    int i, chosen = -1;
    search = fice_search_create(bin, chars, "ZEN", "ZEN", 0, 3, 4, 16, 4, threads, 14104u);
    if (search == NULL) return -1;
    if (fice_search_set_clock(search, 14, 4) != 0) {
        fice_search_free(search);
        return -1;
    }
    fice_search_set_match(search, 1, 80);
    fice_search_set_lead(search, 1);
    fice_search_set_policy_rng(search, 14105u);
    for (i = 0; i <= target; ++i) {
        const SearchThreadRow *row = &rows[i];
        int local = row->decision_tick;
        if (fice_search_observe(search, row->wire, wire_len, row->own_key, &row->ctrl) != 0) {
            fice_search_free(search);
            return -1;
        }
        if (local % 4 == 3 && (!solo || i + 1 == target))
            fice_search_begin(search);
        if (i == target)
            chosen = fice_search_decide(search, row->mask, NULL);
    }
    fice_search_free(search);
    return chosen;
}

/* Repeating one decision 200 times at 2 and 4 threads must match the
 * one-thread action, and that action must match a begin that does not
 * overlap another search. */
static FiceSearch *robust_open(const char *bin, const char *opp, int threads, int batched,
                               int on, int budget, int capture, int force, int forced) {
    const char *chars = "third_party/FightingICE7.1/data/characters";
    FiceSearch *search;
    const char *paths[2];
    float w[2];
    search = fice_search_create(bin, chars, "ZEN", "ZEN", 0, 3, 4, 4, 1, threads, 1u);
    if (search == NULL) return NULL;
    search->batched = batched;
    paths[0] = "self";
    paths[1] = opp;
    w[0] = 1.0f;
    w[1] = 1.0f;
    if (fice_search_set_opponent_models(search, 2, (const char *const *)paths, w) != 0
        || (on >= 0 && fice_search_set_robust(search, on, budget, 0.0f) != 0)
        || fice_search_diag_enable(search, 1) != 0) {
        fice_search_free(search);
        return NULL;
    }
    fice_search_set_match(search, 1, 80);
    search->robust_capture = capture;
    search->robust_test_a0_on = force;
    search->robust_test_a0 = forced;
    return search;
}

static int robust_seeds_paired(const FiceSearch *s) {
    int i, j, varied = 0;
    if (s->robust_seed_n < 2) return 0;
    for (i = 0; i < s->robust_seed_n; ++i) {
        for (j = i + 1; j < s->robust_seed_n; ++j) {
            if (s->robust_seed_part[i] != s->robust_seed_part[j]) continue;
            if (s->robust_seed_val[i] != s->robust_seed_val[j]) return 0;
            if (s->robust_seed_k[i] != s->robust_seed_k[j]
                || s->robust_seed_model[i] != s->robust_seed_model[j])
                varied = 1;
        }
    }
    return varied;
}

static int robust_sums_equal(const FiceSearch *a, const FiceSearch *b) {
    int m, k;
    if (a->robust_cap_models < 2 || a->robust_cap_nk < 1) return 0;
    if (a->robust_cap_models != b->robust_cap_models || a->robust_cap_nk != b->robust_cap_nk)
        return 0;
    for (m = 0; m < a->robust_cap_models; ++m)
        for (k = 0; k < a->robust_cap_nk; ++k)
            if (a->robust_cap_sums[m][k] != b->robust_cap_sums[m][k]) return 0;
    return 1;
}

/* One shared trajectory. check_rng and check_action compare every decision.
 * The last rollout decision is the snapshot. */
static int robust_play(FiceSearch **group, int ngroup, int frames, int check_rng,
                       int check_action, int *target) {
    const char *chars = "third_party/FightingICE7.1/data/characters";
    Env env;
    float obs[2][FICE_OBS_SIZE], action[2], reward[2], terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS];
    unsigned char wire[512];
    int frame, wire_len, g, decisions = 0, rollouts = 0;
    *target = -1;
    set_up(&env, obs[0], &action[0], &reward[0], &terminal[0], mask[0],
           obs[1], &action[1], &reward[1], &terminal[1], mask[1],
           chars, "ZEN", "ZEN", 141u, 1, 80, 14, 4, 0, 1);
    wire_len = fice_wire_size();
    if (wire_len > (int)sizeof(wire)) return 1;
    for (frame = 0; frame < frames && !env.boundary_reached; ++frame) {
        const FiceFrame *view = fice_env_view(&env);
        FiceCtrl ctrl = fice_env_ctrl(&env, 0);
        int own_key = ctrl.valid ? (int)ctrl.key : 0;
        int decision = env.decision_tick % env.action_repeat == 0;
        int chosen[8];
        unsigned int rng[8];
        if (ngroup > 8) return 1;
        if (fice_wire_from_frame(view, 0, wire, wire_len) != 0) return 1;
        for (g = 0; g < ngroup; ++g)
            if (fice_search_observe(group[g], wire, wire_len, own_key, &ctrl) != 0) return 1;
        if (decision) {
            for (g = 0; g < ngroup; ++g) {
                chosen[g] = fice_search_decide(group[g], env.masks[0], NULL);
                rng[g] = fice_search_policy_rng(group[g]);
                if (chosen[g] < 0) return 1;
            }
            decisions++;
            if (check_rng) {
                for (g = 1; g < ngroup; ++g)
                    if (rng[g] != rng[0]) {
                        fprintf(stderr, "search robust: policy_rng diverged at frame %d\n", frame);
                        return 1;
                    }
            }
            if (check_action > 1) {
                for (g = 1; g < check_action && g < ngroup; ++g)
                    if (chosen[g] != chosen[0]) {
                        fprintf(stderr, "search robust: action %d vs %d at frame %d\n",
                                chosen[g], chosen[0], frame);
                        return 1;
                    }
            }
            if (fice_search_last_kind(group[0]) == FICE_SEARCH_KIND_ROLLOUT) {
                *target = frame;
                rollouts++;
            }
        }
        action[0] = 0.0f;
        action[1] = 0.0f;
        puf_step(&env);
    }
    if (*target < 0 || decisions < 2 || rollouts < 2) {
        fprintf(stderr, "search robust: decisions %d rollouts %d\n", decisions, rollouts);
        return 1;
    }
    return 0;
}

static int search_robust_live_self_test(const char *bin, const char *opp) {
    FiceSearch *off = NULL, *off_set = NULL, *on_rng = NULL;
    FiceSearch *eq_s1 = NULL, *eq_b1 = NULL, *eq_b2 = NULL;
    FiceSearch *full_s1 = NULL, *full_b1 = NULL, *full_b2 = NULL;
    FiceSearch *rng_group[3], *eq_group[3], *full_group[3];
    FiceSearchDiag diag;
    int target = -1, outside, i, g;
    double off_ms, on_ms;
    off = robust_open(bin, opp, 1, 1, -1, 0, 0, 0, 0);
    off_set = robust_open(bin, opp, 1, 1, 0, 0, 0, 0, 0);
    on_rng = robust_open(bin, opp, 1, 1, 1, 0, 0, 0, 0);
    if (off == NULL || off_set == NULL || on_rng == NULL) return 1;
    rng_group[0] = off;
    rng_group[1] = off_set;
    rng_group[2] = on_rng;
    /* The explicit off call and the untouched search must agree, including
     * policy_rng. Robust on draws that same plain action once. */
    if (robust_play(rng_group, 3, 48, 1, 2, &target) != 0) return 1;
    if (fice_search_diag_get(off, &diag, sizeof(diag)) != 0) return 1;
    outside = -1;
    for (i = FICE_NUM_ISSUABLE - 1; i >= 0; --i) {
        int used = 0, c;
        for (c = 0; c < diag.core.k; ++c)
            if (diag.candidate[c] == i) used = 1;
        if (!used) {
            outside = i;
            break;
        }
    }
    if (outside < 0) {
        fprintf(stderr, "search robust: every action was already a candidate\n");
        return 1;
    }
    eq_s1 = robust_open(bin, opp, 1, 0, 1, 0, 1, 1, outside);
    eq_b1 = robust_open(bin, opp, 1, 1, 1, 0, 1, 1, outside);
    eq_b2 = robust_open(bin, opp, 2, 1, 1, 0, 1, 1, outside);
    full_s1 = robust_open(bin, opp, 1, 0, 1, 1, 1, 1, outside);
    full_b1 = robust_open(bin, opp, 1, 1, 1, 1, 1, 1, outside);
    full_b2 = robust_open(bin, opp, 2, 1, 1, 1, 1, 1, outside);
    if (eq_s1 == NULL || eq_b1 == NULL || eq_b2 == NULL
        || full_s1 == NULL || full_b1 == NULL || full_b2 == NULL)
        return 1;
    eq_group[0] = eq_s1;
    eq_group[1] = eq_b1;
    eq_group[2] = eq_b2;
    full_group[0] = full_s1;
    full_group[1] = full_b1;
    full_group[2] = full_b2;
    if (robust_play(eq_group, 3, 48, 1, 3, &target) != 0) return 1;
    if (eq_s1->robust_last_a0 != outside || eq_s1->robust_last_sound != 0) {
        fprintf(stderr, "search robust: equal budget a0 %d sound %d\n",
                eq_s1->robust_last_a0, eq_s1->robust_last_sound);
        return 1;
    }
    if (!robust_sums_equal(eq_s1, eq_b1) || !robust_sums_equal(eq_s1, eq_b2)) {
        fprintf(stderr, "search robust: equal-budget scalar and batched sums differ\n");
        return 1;
    }
    if (!robust_seeds_paired(eq_s1) || !robust_seeds_paired(eq_b2)) {
        fprintf(stderr, "search robust: equal-budget seeds were not paired\n");
        return 1;
    }
    off_ms = off->last_ms;
    on_ms = eq_b2->last_ms;
    if (robust_play(full_group, 3, 48, 1, 3, &target) != 0) return 1;
    if (full_s1->robust_last_a0 != outside || full_s1->robust_last_sound != 1) {
        fprintf(stderr, "search robust: full budget a0 %d sound %d\n",
                full_s1->robust_last_a0, full_s1->robust_last_sound);
        return 1;
    }
    if (!robust_sums_equal(full_s1, full_b1) || !robust_sums_equal(full_s1, full_b2)) {
        fprintf(stderr, "search robust: full-budget scalar and batched sums differ\n");
        return 1;
    }
    if (!robust_seeds_paired(full_s1) || !robust_seeds_paired(full_b2)) {
        fprintf(stderr, "search robust: full-budget seeds were not paired\n");
        return 1;
    }
    {
        FiceSearch *joint[2], *seq[2];
        FiceSearch *group[4];
        int budget, threads;
        for (budget = 0; budget < 2; ++budget) {
            int forced = budget == 0 ? outside : outside;
            for (threads = 1; threads <= 2; ++threads) {
                int slot = threads - 1;
                joint[slot] = robust_open(bin, opp, threads, 1, 1, budget, 1, 1, forced);
                seq[slot] = robust_open(bin, opp, threads, 1, 1, budget, 1, 1, forced);
                if (joint[slot] == NULL || seq[slot] == NULL) return 1;
                seq[slot]->robust_sequential = 1;
            }
            group[0] = joint[0];
            group[1] = seq[0];
            group[2] = joint[1];
            group[3] = seq[1];
            if (robust_play(group, 4, 48, 1, 4, &target) != 0) return 1;
            if (!robust_sums_equal(joint[0], seq[0]) || !robust_sums_equal(joint[1], seq[1])
                || joint[0]->robust_last_action != seq[0]->robust_last_action) {
                fprintf(stderr, "search robust: joint batch differs from sequential, budget %d\n",
                        budget);
                return 1;
            }
            if (seq[1]->worker_recalls < 1) {
                fprintf(stderr, "search robust: sequential workers were not recalled\n");
                return 1;
            }
            for (threads = 0; threads < 2; ++threads) {
                fice_search_free(joint[threads]);
                fice_search_free(seq[threads]);
            }
        }
        /* a0 already in the top 3, both budgets, both thread counts. */
        for (budget = 0; budget < 2; ++budget) {
            for (threads = 1; threads <= 2; ++threads) {
                int slot = threads - 1;
                joint[slot] = robust_open(bin, opp, threads, 1, 1, budget, 1, 0, 0);
                seq[slot] = robust_open(bin, opp, threads, 1, 1, budget, 1, 0, 0);
                if (joint[slot] == NULL || seq[slot] == NULL) return 1;
                joint[slot]->robust_test_inside = 1;
                seq[slot]->robust_test_inside = 1;
                seq[slot]->robust_sequential = 1;
            }
            group[0] = joint[0];
            group[1] = seq[0];
            group[2] = joint[1];
            group[3] = seq[1];
            if (robust_play(group, 4, 48, 1, 4, &target) != 0) return 1;
            if (joint[0]->robust_cap_nk > 3) {
                fprintf(stderr, "search robust: inside a0 was appended, nk %d\n",
                        joint[0]->robust_cap_nk);
                return 1;
            }
            if (!robust_sums_equal(joint[0], seq[0]) || !robust_sums_equal(joint[1], seq[1])) {
                fprintf(stderr, "search robust: inside joint batch differs, budget %d\n", budget);
                return 1;
            }
            for (threads = 0; threads < 2; ++threads) {
                fice_search_free(joint[threads]);
                fice_search_free(seq[threads]);
            }
        }
    }
    for (g = 0; g < 3; ++g) {
        fice_search_free(rng_group[g]);
        fice_search_free(eq_group[g]);
        fice_search_free(full_group[g]);
    }
    printf("search robust: shipped %.3f ms, equal-budget %.3f ms on the same decision\n",
           off_ms, on_ms);
    return 0;
}

#ifndef FICE_SEARCH_DECL_ONLY
/* Task 16.5. The search guard and common random numbers.
 *  1. CRN: every candidate's rollout n draws one seed (robust_seeds_paired reads the capture).
 *  2. A forced guard is the held key on all four frames of the decision and consecutive guard decisions
 *     leave no neutral frame, through the bridge's API path (shadow env, 46-wide mask).
 *  3. Guard off adds no candidate. Guard on adds exactly one, with the mean prior, and never in place of a top K.
 *  4. With the real ship, a scripted poke string: the defender with the guard candidate chooses it and loses
 *     fewer HP than the plain search (reported; the check is only that the guard is chosen, because one
 *     trajectory says nothing about HP and the 200-game cells do). */
static int guard_play(FiceSearch *s, int frames, int seed_env, int guard_on, int *keys_ok, int *guard_chosen,
                      int *consecutive, int *hp_lost, int poke) {
    const char *chars = "third_party/FightingICE7.1/data/characters";
    Env env;
    float obs[2][FICE_OBS_SIZE], action[2], reward[2], terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS];
    unsigned char wire[512];
    int wire_len, frame, run = 0, hp0 = 0, prev_hp, lost = 0;
    int stand_b = fice_action_index(FICE_A_STAND_B);
    int walk = fice_action_index(FICE_A_FORWARD_WALK);
    FiceKey last_hold = 0;
    int in_hold_run = 0;
    *keys_ok = 1;
    *guard_chosen = *consecutive = 0;
    set_up(&env, obs[0], &action[0], &reward[0], &terminal[0], mask[0],
           obs[1], &action[1], &reward[1], &terminal[1], mask[1],
           chars, "ZEN", "ZEN", (unsigned int)seed_env, 1, poke ? 900 : 80, 14, 4, 0, 1);
    env.hold_enabled[0] = guard_on ? 1 : 0;
    wire_len = fice_wire_size();
    puf_reset(&env);
    hp0 = env.game.s.f[0].hp;
    prev_hp = hp0;
    (void)hp0;
    for (frame = 0; frame < frames && !env.boundary_reached; ++frame) {
        const FiceFrame *view = fice_env_view(&env);
        FiceCtrl ctrl = fice_env_ctrl(&env, 0);
        int own_key = ctrl.valid ? (int)ctrl.key : 0;
        if (env.decision_tick % env.action_repeat == 0) {
            int chosen;
            if (fice_wire_from_frame(view, 0, wire, wire_len) != 0) return 1;
            if (fice_search_observe(s, wire, wire_len, own_key, &ctrl) != 0) return 1;
            chosen = fice_search_decide(s, env.masks[0], NULL);
            if (chosen < 0) return 1;
            action[0] = (float)chosen;
            action[1] = 0.0f;
            if (poke) {
                /* the attacker is scripted on the true state, as in 16.0b: walk in, then poke */
                int gap = env.game.s.f[1].x - env.game.s.f[0].x;
                if (gap < 0) gap = -gap;
                if (gap > 150 && env.masks[1][walk]) action[1] = (float)walk;
                else if (gap <= 150 && env.masks[1][stand_b]) action[1] = (float)stand_b;
            }
            if (chosen >= FICE_NUM_ISSUABLE) {
                bool front = view->empty ? fice_empty_front(0) : view->f[0].front;
                last_hold = fice_hold_key(chosen, front);
                (*guard_chosen)++;
                run++;
                if (run > *consecutive) *consecutive = run;
                in_hold_run = 1;
            } else {
                run = 0;
                in_hold_run = 0;
            }
        } else {
            if (fice_wire_from_frame(view, 0, wire, wire_len) != 0) return 1;
            if (fice_search_observe(s, wire, wire_len, own_key, &ctrl) != 0) return 1;
        }
        puf_step(&env);
        if (env.game.s.f[0].hp < prev_hp) lost += prev_hp - env.game.s.f[0].hp;
        prev_hp = env.game.s.f[0].hp;
        /* The key applied on this frame is the last ring entry. During a hold decision it is the hold key
         * on every one of the four frames, the first included. */
        if (in_hold_run && env.tick > 0 && !env.round_boundary_reached && env.own_ring_n[0] > 0
            && env.own_ring[0][env.own_ring_n[0] - 1] != last_hold)
            *keys_ok = 0;
    }
    *hp_lost = lost;
    return 0;
}

static int search_guard_self_test(void) {
    char dir[] = "/tmp/oice-guard-XXXXXX";
    char bin[256], json[256];
    const char *chars = "third_party/FightingICE7.1/data/characters";
    FiceSearch *crn, *off, *on, *force;
    int keys_ok = 1, chosen = 0, consecutive = 0, hp = 0, hp_off = 0, hp_on = 0;
    if (mkdtemp(dir) == NULL) return 1;
    snprintf(bin, sizeof(bin), "%s/a.bin", dir);
    snprintf(json, sizeof(json), "%s/a.json", dir);
    if (write_phase_checkpoint(bin, json, 8, 0.17f) != 0) return 1;
    /* 1. CRN seeds */
    crn = fice_search_create(bin, chars, "ZEN", "ZEN", 0, 3, 4, 8, 1, 2, 1u);
    if (crn == NULL) return 1;
    crn->batched = 1;
    fice_search_set_match(crn, 1, 80);
    if (fice_search_set_guard(crn, 0, 1) != 0) return 1;
    crn->robust_capture = 1;
    {
        FiceSearch *group[1];
        int target = -1;
        group[0] = crn;
        if (robust_play(group, 1, 48, 0, 0, &target) != 0) return 1;
        if (!robust_seeds_paired(crn)) {
            fprintf(stderr, "search guard: CRN seeds were not shared across candidates\n");
            return 1;
        }
    }
    /* 3. off adds nothing, on adds one with the mean prior */
    off = fice_search_create(bin, chars, "ZEN", "ZEN", 0, 3, 4, 8, 1, 1, 1u);
    on = fice_search_create(bin, chars, "ZEN", "ZEN", 0, 3, 4, 8, 1, 1, 1u);
    if (off == NULL || on == NULL) return 1;
    off->batched = on->batched = 1;
    fice_search_set_match(off, 1, 80);
    fice_search_set_match(on, 1, 80);
    if (fice_search_set_guard(on, 1, 0) != 0 || fice_search_set_guard(off, 0, 0) != 0) return 1;
    if (guard_play(off, 96, 7, 1, &keys_ok, &chosen, &consecutive, &hp, 0) != 0) return 1;
    if (off->guard_cands != 0 || chosen != 0) {
        fprintf(stderr, "search guard: off produced a guard candidate\n");
        return 1;
    }
    if (guard_play(on, 96, 7, 1, &keys_ok, &chosen, &consecutive, &hp, 0) != 0) return 1;
    if (on->guard_cands < 1 || on->guard_cands > on->guard_decisions) {
        fprintf(stderr, "search guard: on made %ld candidates in %ld decisions\n",
                on->guard_cands, on->guard_decisions);
        return 1;
    }
    if (fice_search_set_guard(on, 1, 2) == 0 || fice_search_set_guard(on, 2, 0) == 0) {
        fprintf(stderr, "search guard: a bad flag was accepted\n");
        return 1;
    }
    /* 2. forced guard: held on every frame, contiguous across decisions */
    force = fice_search_create(bin, chars, "ZEN", "ZEN", 0, 3, 4, 8, 1, 1, 1u);
    if (force == NULL) return 1;
    force->batched = 1;
    fice_search_set_match(force, 1, 80);
    if (fice_search_set_guard(force, 1, 0) != 0) return 1;
    force->guard_force = 1;
    if (guard_play(force, 96, 7, 1, &keys_ok, &chosen, &consecutive, &hp, 0) != 0) return 1;
    if (chosen < 3 || consecutive < 3) {
        fprintf(stderr, "search guard: forced guard chosen %d times, longest run %d\n", chosen, consecutive);
        return 1;
    }
    if (!keys_ok) {
        fprintf(stderr, "search guard: a frame of a guard decision was not the held key\n");
        return 1;
    }
    fice_search_free(crn);
    fice_search_free(off);
    fice_search_free(on);
    fice_search_free(force);
    /* 4. the scripted poke string, with the ship */
    {
        const char *ship = "eval/bridge_checkpoints/s41c-ctl-d14-s101/0000000099614720.bin";
        FILE *probe = fopen(ship, "rb");
        if (probe == NULL) {
            printf("search guard: poke string skipped, ship weights absent\n");
        } else {
            FiceSearch *p_off, *p_on;
            fclose(probe);
            p_off = fice_search_create(ship, chars, "ZEN", "ZEN", 0, 3, 4, 16, 4, 2, 1u);
            p_on = fice_search_create(ship, chars, "ZEN", "ZEN", 0, 3, 4, 16, 4, 2, 1u);
            if (p_off == NULL || p_on == NULL) return 1;
            p_off->batched = p_on->batched = 1;
            fice_search_set_match(p_off, 1, 900);
            fice_search_set_match(p_on, 1, 900);
            if (fice_search_set_guard(p_on, 1, 1) != 0 || fice_search_set_guard(p_off, 0, 1) != 0) return 1;
            if (guard_play(p_off, 500, 7, 0, &keys_ok, &chosen, &consecutive, &hp_off, 1) != 0) return 1;
            if (guard_play(p_on, 500, 7, 1, &keys_ok, &chosen, &consecutive, &hp_on, 1) != 0) return 1;
            printf("search guard: poke string, HP lost %d without, %d with the guard candidate "
                   "(chosen %d times, run %d)\n",
                   hp_off, hp_on, chosen, consecutive);
            if (chosen < 1) {
                fprintf(stderr, "search guard: the guard was never chosen against a poke string\n");
                return 1;
            }
            fice_search_free(p_off);
            fice_search_free(p_on);
        }
    }
    remove(bin);
    remove(json);
    rmdir(dir);
    printf("search guard: ok\n");
    return 0;
}

#endif

/* Task 16.8. The anytime deadline.
 *  1. D huge: the same actions as D off, over a whole game, at one thread and at two.
 *  2. D tiny: every decision falls back to the top prior, nothing crashes, and the stats say so.
 *  3. D in the middle: every decision's candidates have the same number of finished rollouts.
 *  4. A deadline refuses the extension and the extension refuses a deadline; the timing switch changes no
 *     action. */
static int dl_play(FiceSearch *s, int frames, int seed_env, int *acts, int cap, int *counts_ok, int *max_rounds) {
    const char *chars = "third_party/FightingICE7.1/data/characters";
    Env env;
    float obs[2][FICE_OBS_SIZE], action[2], reward[2], terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS];
    unsigned char wire[512];
    int wire_len, frame, n = 0;
    set_up(&env, obs[0], &action[0], &reward[0], &terminal[0], mask[0],
           obs[1], &action[1], &reward[1], &terminal[1], mask[1],
           chars, "ZEN", "ZEN", (unsigned int)seed_env, 1, 80, 14, 4, 0, 1);
    wire_len = fice_wire_size();
    puf_reset(&env);
    *counts_ok = 1;
    *max_rounds = 0;
    for (frame = 0; frame < frames && !env.boundary_reached; ++frame) {
        const FiceFrame *view = fice_env_view(&env);
        FiceCtrl ctrl = fice_env_ctrl(&env, 0);
        int own_key = ctrl.valid ? (int)ctrl.key : 0;
        if (fice_wire_from_frame(view, 0, wire, wire_len) != 0) return 1;
        if (fice_search_observe(s, wire, wire_len, own_key, &ctrl) != 0) return 1;
        if (env.decision_tick % env.action_repeat == 0) {
            int chosen = fice_search_decide(s, env.masks[0], NULL), counts[FICE_NUM_MACROS], k, m;
            if (chosen < 0) return 1;
            if (n < cap) acts[n++] = chosen;
            action[0] = (float)chosen;
            action[1] = 0.0f;
            m = fice_search_deadline_counts(s, counts, FICE_NUM_MACROS);
            for (k = 1; k < m; ++k)
                if (counts[k] != counts[0]) *counts_ok = 0;
            if (m > 0 && counts[0] > *max_rounds) *max_rounds = counts[0];
        }
        puf_step(&env);
    }
    return n;
}

static int search_deadline_self_test(void) {
    char dir[] = "/tmp/oice-deadline-XXXXXX";
    char bin[256], json[256];
    const char *chars = "third_party/FightingICE7.1/data/characters";
    int threads, ok_counts, max_rounds, na, nb, i;
    static int a[200], b[200];
    long st[4];
    double mean_ms;
    FiceSearch *off, *on;
    if (mkdtemp(dir) == NULL) return 1;
    snprintf(bin, sizeof(bin), "%s/a.bin", dir);
    snprintf(json, sizeof(json), "%s/a.json", dir);
    if (write_phase_checkpoint(bin, json, 8, 0.17f) != 0) return 1;
    for (threads = 1; threads <= 2; ++threads) {
        off = fice_search_create(bin, chars, "ZEN", "ZEN", 0, 3, 4, 8, 1, threads, 1u);
        on = fice_search_create(bin, chars, "ZEN", "ZEN", 0, 3, 4, 8, 1, threads, 1u);
        if (off == NULL || on == NULL) return 1;
        fice_search_set_match(off, 1, 80);
        fice_search_set_match(on, 1, 80);
        /* 1. huge deadline equals no deadline */
        if (fice_search_set_deadline(on, 1000.0) != 0) return 1;
        na = dl_play(off, 96, 7, a, 200, &ok_counts, &max_rounds);
        nb = dl_play(on, 96, 7, b, 200, &ok_counts, &max_rounds);
        if (na < 10 || na != nb || memcmp(a, b, (size_t)na * sizeof(int)) != 0) {
            fprintf(stderr, "search deadline: D=1000 changed the play (T=%d)\n", threads);
            return 1;
        }
        if (!ok_counts || max_rounds != 4) {
            fprintf(stderr, "search deadline: D=1000 finished %d rounds (T=%d)\n", max_rounds, threads);
            return 1;
        }
        mean_ms = on->work_ms / (on->work_decisions > 0 ? on->work_decisions : 1);
        fice_search_deadline_stats(on, st);
        if (st[1] != 0 || st[2] != 0) {
            fprintf(stderr, "search deadline: D=1000 cut a decision\n");
            return 1;
        }
        fice_search_free(off);
        fice_search_free(on);
        /* 2. a tiny deadline always falls back, to the top prior, and never crashes */
        on = fice_search_create(bin, chars, "ZEN", "ZEN", 0, 3, 4, 8, 1, threads, 1u);
        off = fice_search_create(bin, chars, "ZEN", "ZEN", 0, 3, 4, 8, 1, threads, 1u);
        if (on == NULL || off == NULL) return 1;
        fice_search_set_match(on, 1, 80);
        fice_search_set_match(off, 1, 80);
        if (fice_search_set_deadline(on, 0.001) != 0) return 1;
        /* the first decision of a game has no first-round estimate and runs one round; the stats still
         * say every later decision was cut */
        nb = dl_play(on, 96, 7, b, 200, &ok_counts, &max_rounds);
        fice_search_deadline_stats(on, st);
        if (nb < 10 || st[1] < st[0] - 1 || st[2] < st[0] - 1 || !ok_counts) {
            fprintf(stderr, "search deadline: D=0.001 ms: %ld decisions, %ld cut, %ld fallbacks (T=%d)\n",
                    st[0], st[1], st[2], threads);
            return 1;
        }
        fice_search_free(on);
        fice_search_free(off);
        /* 3. a deadline that bites sometimes: equal rollouts per candidate on every decision */
        on = fice_search_create(bin, chars, "ZEN", "ZEN", 0, 3, 4, 8, 1, threads, 1u);
        if (on == NULL) return 1;
        fice_search_set_match(on, 1, 80);
        if (fice_search_set_deadline(on, mean_ms * 0.6 > 0.002 ? mean_ms * 0.6 : 0.002) != 0) return 1;
        nb = dl_play(on, 96, 7, b, 200, &ok_counts, &max_rounds);
        fice_search_deadline_stats(on, st);
        if (nb < 10 || !ok_counts) {
            fprintf(stderr, "search deadline: unequal rollouts across candidates (T=%d)\n", threads);
            return 1;
        }
        printf("search deadline: T=%d mean %.3f ms, D %.3f ms: %ld decisions, %ld cut, %ld with no round, "
               "%ld rounds of %ld\n", threads, mean_ms, on->dl_ms, st[0], st[1], st[2], st[3], st[0] * 4);
        /* 4. refusals; timing on changes no action */
        if (fice_search_set_extend(on, 2, 16) == 0) {
            fprintf(stderr, "search deadline: the extension accepted a deadline\n");
            return 1;
        }
        fice_search_free(on);
        off = fice_search_create(bin, chars, "ZEN", "ZEN", 0, 3, 4, 8, 1, threads, 1u);
        on = fice_search_create(bin, chars, "ZEN", "ZEN", 0, 3, 4, 8, 1, threads, 1u);
        if (off == NULL || on == NULL) return 1;
        fice_search_set_match(off, 1, 80);
        fice_search_set_match(on, 1, 80);
        if (fice_search_set_extend(off, 2, 16) != 0 || fice_search_set_deadline(off, 5.0) == 0) {
            fprintf(stderr, "search deadline: the deadline accepted an extension\n");
            return 1;
        }
        fice_search_set_timing(on, 1);
        na = dl_play(off, 96, 7, a, 200, &ok_counts, &max_rounds);
        nb = dl_play(on, 96, 7, b, 200, &ok_counts, &max_rounds);
        (void)i;
        {
            double tm[14];
            fice_search_timing(on, tm);
            if (tm[0] <= 0.0 || tm[4] <= 0.0) {
                fprintf(stderr, "search deadline: timing on recorded nothing\n");
                return 1;
            }
        }
        fice_search_set_timing(off, 0);
        fice_search_free(off);
        off = fice_search_create(bin, chars, "ZEN", "ZEN", 0, 3, 4, 8, 1, threads, 1u);
        fice_search_set_match(off, 1, 80);
        na = dl_play(off, 96, 7, a, 200, &ok_counts, &max_rounds);
        if (na != nb || memcmp(a, b, (size_t)na * sizeof(int)) != 0) {
            fprintf(stderr, "search deadline: the timing switch changed the play\n");
            return 1;
        }
        fice_search_free(off);
        fice_search_free(on);
    }
    remove(bin);
    remove(json);
    rmdir(dir);
    printf("search deadline: ok\n");
    return 0;
}

/* Task 16.10a. The opponent-reading tracker on synthetic frames: each outcome, the first-start prior and the
 * window floor, a deciding frame that starts another class, round and game boundaries, a repeated frame, a gap. */
#define RD_FAIL(msg) do { fprintf(stderr, "read: " msg "\n"); return 1; } while (0)
static void rd_feed(FiceRead *r, int frame, FiceAction mine, FiceAction theirs, int opp_hp) {
    fice_read_update_raw(r, false, frame, mine, theirs, opp_hp);
}
static int rd_near(float a, float b) { return fabsf(a - b) < 1e-6f; }
static int read_block_self_test(void) {
    FiceRead r;
    float blk[FICE_OBS_READ_W];
    int f, k;
    fice_read_reset(&r);
    fice_read_fill(&r, blk);
    for (k = 0; k < FICE_OBS_READ_W; ++k) if (blk[k] != 0.0f) RD_FAIL("a fresh tracker is not all zero");
    /* interrupted: DBBB, then hit-stun on the deciding frame. */
    f = 0;
    rd_feed(&r, f++, FICE_A_STAND, FICE_A_STAND, 100);
    rd_feed(&r, f++, FICE_A_STAND_D_DB_BB, FICE_A_STAND, 100);
    fice_read_fill(&r, blk);
    if (blk[15] != 1.0f || blk[0] != 0.0f) RD_FAIL("a start in flight is not flagged, or counted early");
    rd_feed(&r, f++, FICE_A_STAND_D_DB_BB, FICE_A_STAND, 100);
    rd_feed(&r, f++, FICE_A_STAND_RECOV, FICE_A_STAND_B, 100);
    fice_read_fill(&r, blk);
    if (blk[15] != 0.0f || !rd_near(blk[0], 1.0f / 8.0f) || !rd_near(blk[1], 1.0f) || blk[2] != 0.0f)
        RD_FAIL("interrupted: first start has weight 1");
    /* whiffed: the move ends into a neutral frame with nothing seen. */
    rd_feed(&r, f++, FICE_A_STAND, FICE_A_STAND, 100);
    rd_feed(&r, f++, FICE_A_STAND_D_DB_BB, FICE_A_STAND, 100);
    rd_feed(&r, f++, FICE_A_STAND, FICE_A_STAND, 100);
    fice_read_fill(&r, blk);
    if (!rd_near(blk[1], 0.5f) || !rd_near(blk[4], 0.5f)) RD_FAIL("whiffed: mean of interrupted and whiffed");
    /* landed: the opponent's HP falls while the move is out. */
    rd_feed(&r, f++, FICE_A_STAND_D_DB_BB, FICE_A_STAND, 100);
    rd_feed(&r, f++, FICE_A_STAND_D_DB_BB, FICE_A_STAND_RECOV, 90);
    rd_feed(&r, f++, FICE_A_STAND, FICE_A_STAND, 90);
    fice_read_fill(&r, blk);
    if (!rd_near(blk[2], 1.0f / 3.0f) || !rd_near(blk[0], 3.0f / 8.0f)) RD_FAIL("landed: third start weight 1/3");
    /* blocked beats landed: a guard recovery entered and HP lost (chip). */
    rd_feed(&r, f++, FICE_A_STAND_D_DB_BB, FICE_A_STAND, 90);
    rd_feed(&r, f++, FICE_A_STAND_D_DB_BB, FICE_A_STAND_GUARD_RECOV, 88);
    rd_feed(&r, f++, FICE_A_STAND, FICE_A_STAND_GUARD_RECOV, 88);
    fice_read_fill(&r, blk);
    if (!rd_near(blk[3], 0.25f)) RD_FAIL("blocked: fourth start weight 1/4");
    /* The window floor: after five starts the newest weighs 0.2, not 1/n. */
    rd_feed(&r, f++, FICE_A_STAND_D_DB_BB, FICE_A_STAND, 88);
    rd_feed(&r, f++, FICE_A_STAND, FICE_A_STAND, 88);
    rd_feed(&r, f++, FICE_A_STAND_D_DB_BB, FICE_A_STAND, 88);
    rd_feed(&r, f++, FICE_A_STAND, FICE_A_STAND, 88);
    {
        float before = r.share[0][3];
        rd_feed(&r, f++, FICE_A_STAND_D_DB_BB, FICE_A_STAND, 88);
        rd_feed(&r, f++, FICE_A_STAND, FICE_A_STAND, 88);
        if (r.n[0] != 7 || !rd_near(r.share[0][3], before + 0.2f * (1.0f - before)))
            RD_FAIL("window floor 0.2 after the fifth start");
    }
    /* A deciding frame that starts another class: DBBB into DFB (a cancel). */
    fice_read_reset(&r);
    f = 0;
    rd_feed(&r, f++, FICE_A_STAND_D_DB_BB, FICE_A_STAND, 100);
    rd_feed(&r, f++, FICE_A_STAND_F_D_DFB, FICE_A_STAND_RECOV, 90);
    if (r.n[0] != 1 || r.share[0][1] != 1.0f || r.pend_class != 1) RD_FAIL("cancel: landed, then DFB in flight");
    /* A repeated frame is ignored (wire callers); a poke class change CROUCH_A -> STAND_B stays one start. */
    fice_read_reset(&r);
    f = 0;
    rd_feed(&r, f, FICE_A_CROUCH_A, FICE_A_STAND, 100);
    rd_feed(&r, f, FICE_A_CROUCH_A, FICE_A_STAND, 100);
    rd_feed(&r, ++f, FICE_A_STAND_B, FICE_A_STAND, 100);
    rd_feed(&r, ++f, FICE_A_STAND, FICE_A_STAND, 100);
    if (r.n[2] != 1 || r.share[2][3] != 1.0f) RD_FAIL("pokes: one start, whiffed");
    /* A round end (empty view) with a start in flight: dropped without a drop in HP, landed with one. */
    fice_read_reset(&r);
    rd_feed(&r, 0, FICE_A_STAND_D_DB_BB, FICE_A_STAND, 100);
    fice_read_update_raw(&r, true, 0, FICE_A_NEUTRAL, FICE_A_NEUTRAL, 0);
    if (r.n[0] != 0 || r.pend_class != -1) RD_FAIL("round end drops a start that saw nothing");
    rd_feed(&r, 0, FICE_A_STAND_D_DB_BB, FICE_A_STAND, 100);
    rd_feed(&r, 1, FICE_A_STAND_D_DB_BB, FICE_A_STAND_RECOV, 80);
    fice_read_update_raw(&r, true, 0, FICE_A_NEUTRAL, FICE_A_NEUTRAL, 0);
    if (r.n[0] != 1 || r.share[0][1] != 1.0f) RD_FAIL("round end resolves a start that landed");
    /* The state survives the round boundary and clears at a game reset. */
    if (r.n[0] != 1) RD_FAIL("round boundary cleared the counts");
    fice_read_reset(&r);
    if (r.n[0] != 0) RD_FAIL("game reset kept the counts");
    /* A round change seen only as a frame number going back closes the round too. */
    rd_feed(&r, 50, FICE_A_STAND_D_DB_BB, FICE_A_STAND, 100);
    rd_feed(&r, 3, FICE_A_STAND, FICE_A_STAND, 100);
    if (r.n[0] != 0 || r.pend_class != -1) RD_FAIL("a lower frame number is a new round");
    /* A gap: the start in flight is dropped, the gap is counted. */
    fice_read_reset(&r);
    rd_feed(&r, 10, FICE_A_STAND_D_DB_BB, FICE_A_STAND, 100);
    rd_feed(&r, 14, FICE_A_STAND, FICE_A_STAND, 100);
    if (r.n[0] != 0 || r.gaps != 3) RD_FAIL("a skipped frame drops the start and is counted");
    /* No frame numbers (the env): consecutive calls never count a gap. */
    fice_read_reset(&r);
    fice_read_update_raw(&r, false, -1, FICE_A_STAND_D_DB_BB, FICE_A_STAND, 100);
    fice_read_update_raw(&r, false, -1, FICE_A_STAND, FICE_A_STAND, 100);
    if (r.gaps != 0 || r.n[0] != 1) RD_FAIL("frame -1 is not a gap");
    /* The row: counts cap at 8; pad width. */
    for (k = 0; k < 12; ++k) {
        fice_read_update_raw(&r, false, -1, FICE_A_STAND_D_DB_BB, FICE_A_STAND, 100);
        fice_read_update_raw(&r, false, -1, FICE_A_STAND, FICE_A_STAND, 100);
    }
    fice_read_fill(&r, blk);
    if (blk[0] != 1.0f) RD_FAIL("the count caps at 8/8");
    if (fice_obs_width(8) != FICE_OBS_V8_SIZE || FICE_OBS_V8_SIZE != 280) RD_FAIL("spec 8 is 280 wide");
    printf("read block self-test: ok\n");
    return 0;
}

/* Task 16.9. --search-dfb.
 *  1. The 96-bin index of a context, against the numbers tools/dfb_context.py's test pins.
 *  2. A forced context: p = 1 turns the opponent's action into the DFB when it is grounded and the move is
 *     legal; a closed mask bit or an airborne opponent leaves it alone; p = 0 never fires.
 *  3. Outside the table nothing changes: a table with one bin set fires only in that bin.
 *  4. One draw per opponent decision whatever the context, so candidates keep paired streams under CRN.
 *  5. A game with p = 1 everywhere forces the DFB (fired == checked > 0); refusals. */
#define DFB_FAIL(msg) do { fprintf(stderr, "dfb: " msg "\n"); return 1; } while (0)
#define DFB_ACT(rng) dfb_apply(s, &env, mask[1], 0, 1, stand_b, &(rng))
static int search_dfb_self_test(void) {
    char dir[] = "/tmp/oice-dfb-XXXXXX";
    char bin[256], json[256];
    const char *chars = "third_party/FightingICE7.1/data/characters";
    Env env;
    float obs[2][FICE_OBS_SIZE], action[2], reward[2], terminal[2], p[96], bad[96];
    unsigned char mask[2][FICE_NUM_MACROS];
    int acts[200], ok_counts, max_rounds, n, i, dfb, stand_b = fice_action_index(FICE_A_STAND_B), other = 0;
    FiceSearch *s;
    FiceFighter *me, *opp;
    long st[2];
    unsigned int rng_a, rng_b;
    if (mkdtemp(dir) == NULL) return 1;
    snprintf(bin, sizeof(bin), "%s/a.bin", dir);
    snprintf(json, sizeof(json), "%s/a.json", dir);
    if (write_phase_checkpoint(bin, json, 8, 0.17f) != 0) return 1;
    s = fice_search_create(bin, chars, "ZEN", "ZEN", 0, 3, 4, 8, 1, 1, 1u);
    if (s == NULL) return 1;
    fice_search_set_match(s, 1, 80);
    set_up(&env, obs[0], &action[0], &reward[0], &terminal[0], mask[0],
           obs[1], &action[1], &reward[1], &terminal[1], mask[1],
           chars, "ZEN", "ZEN", 7u, 1, 80, 14, 4, 0, 1);
    puf_reset(&env);
    me = &env.game.s.f[0];
    opp = &env.game.s.f[1];
    /* 1. bins */
    me->state = FICE_S_STAND; me->action = FICE_A_NEUTRAL; me->x = 100; me->speed_x = 0; opp->x = 190;
    if (dfb_bin(&env, 0, 1) != 1) { fprintf(stderr, "dfb: stand bin %d\n", dfb_bin(&env, 0, 1)); return 1; }
    me->state = FICE_S_AIR; me->speed_x = 5; opp->x = 300;
    if (dfb_bin(&env, 0, 1) != 53) { fprintf(stderr, "dfb: air toward bin %d\n", dfb_bin(&env, 0, 1)); return 1; }
    me->speed_x = -5;
    if (dfb_bin(&env, 0, 1) != 50) { fprintf(stderr, "dfb: air away bin %d\n", dfb_bin(&env, 0, 1)); return 1; }
    me->state = FICE_S_STAND; me->speed_x = 0; me->x = 100; opp->x = 190; me->action = FICE_A_STAND_B;
    {
        const FiceMotion *m = &me->data->motions[FICE_A_STAND_B];
        int want[3] = {7, 13, 19}, got[3];
        me->remaining_frame = m->frame_number;
        got[0] = dfb_bin(&env, 0, 1);
        me->remaining_frame = m->frame_number - m->attack_start_up - 1;
        got[1] = dfb_bin(&env, 0, 1);
        me->remaining_frame = 2;
        got[2] = dfb_bin(&env, 0, 1);
        for (i = 0; i < 3; ++i)
            if (got[i] != want[i]) {
                fprintf(stderr, "dfb: phase %d bin %d, want %d\n", i + 1, got[i], want[i]);
                return 1;
            }
    }
    /* 2. forced context */
    me->action = FICE_A_NEUTRAL;
    me->remaining_frame = 0;
    dfb = fice_action_index(FICE_A_STAND_F_D_DFB);
    for (i = 0; i < 96; ++i) { p[i] = 1.0f; bad[i] = 1.5f; }
    if (fice_search_set_dfb(s, 1, bad) == 0 || fice_search_set_dfb(s, 1, NULL) == 0
        || fice_search_set_dfb(s, 2, p) == 0) {
        fprintf(stderr, "dfb: a bad table or flag was accepted\n");
        return 1;
    }
    if (fice_search_set_dfb(s, 1, p) != 0) return 1;
    memset(mask[1], 0, sizeof(mask[1]));
    mask[1][dfb] = 1;
    mask[1][stand_b] = 1;
    opp->state = FICE_S_STAND;
    rng_a = 12345u;
    if (DFB_ACT(rng_a) != dfb) DFB_FAIL("p=1 did not force");
    mask[1][dfb] = 0;
    rng_b = 12345u;
    if (DFB_ACT(rng_b) != stand_b) DFB_FAIL("an illegal DFB was forced");
    if (rng_a != rng_b) { fprintf(stderr, "dfb: the draw depends on legality\n"); return 1; }
    mask[1][dfb] = 1;
    opp->state = FICE_S_AIR;
    rng_b = 12345u;
    if (DFB_ACT(rng_b) != stand_b) DFB_FAIL("an airborne opponent was forced");
    if (rng_a != rng_b) { fprintf(stderr, "dfb: the draw depends on the opponent's state\n"); return 1; }
    opp->state = FICE_S_STAND;
    memset(p, 0, sizeof(p));
    if (fice_search_set_dfb(s, 1, p) != 0) return 1;
    fice_search_dfb_stats(s, st);
    rng_b = 12345u;
    if (dfb_apply(s, &env, mask[1], 0, 1, stand_b, &rng_b) != stand_b || rng_b != rng_a) {
        fprintf(stderr, "dfb: p=0 fired or changed the draw\n");
        return 1;
    }
    fice_search_dfb_stats(s, st);
    if (st[0] != 0 || st[1] != 0) { fprintf(stderr, "dfb: p=0 was counted\n"); return 1; }
    /* 3. one bin only */
    p[1] = 1.0f;  /* STAND, no phase, not toward, 60-120 */
    if (fice_search_set_dfb(s, 1, p) != 0) return 1;
    me->state = FICE_S_STAND; me->action = FICE_A_NEUTRAL; me->x = 100; opp->x = 190;
    if (DFB_ACT(rng_b) != dfb) DFB_FAIL("the table's bin did not fire");
    opp->x = 400;  /* 120+ */
    if (DFB_ACT(rng_b) != stand_b) DFB_FAIL("fired outside the table");
    for (i = 0; i < 96; ++i) if (i != 1) other += (int)s->dfb_bin_fired[i];
    if (other != 0 || s->dfb_bin_fired[1] < 1) { fprintf(stderr, "dfb: fired in another bin\n"); return 1; }
    fice_search_free(s);
    /* 5. a game with p = 1 everywhere */
    s = fice_search_create(bin, chars, "ZEN", "ZEN", 0, 3, 4, 8, 1, 2, 1u);
    if (s == NULL) return 1;
    fice_search_set_match(s, 1, 80);
    for (i = 0; i < 96; ++i) p[i] = 1.0f;
    if (fice_search_set_dfb(s, 1, p) != 0) return 1;
    n = dl_play(s, 96, 7, acts, 200, &ok_counts, &max_rounds);
    fice_search_dfb_stats(s, st);
    if (n < 10 || st[0] < 1 || st[0] != st[1]) {
        fprintf(stderr, "dfb: a p=1 game checked %ld and fired %ld\n", st[0], st[1]);
        return 1;
    }
    printf("dfb: p=1 game forced the DFB %ld times\n", st[1]);
    fice_search_free(s);
    s = fice_search_create(bin, chars, "ZEN", "ZEN", 0, 3, 4, 8, 1, 2, 1u);
    if (s == NULL) return 1;
    fice_search_set_match(s, 1, 80);
    n = dl_play(s, 96, 7, acts, 200, &ok_counts, &max_rounds);
    fice_search_dfb_stats(s, st);
    if (st[0] != 0 || st[1] != 0) { fprintf(stderr, "dfb: off counted\n"); return 1; }
    fice_search_free(s);
    remove(bin);
    remove(json);
    rmdir(dir);
    printf("search dfb: ok\n");
    return 0;
}

static double robust_median(double *values, int n) {
    int i, j;
    for (i = 1; i < n; ++i) {
        double held = values[i];
        for (j = i; j > 0 && values[j - 1] > held; --j) values[j] = values[j - 1];
        values[j] = held;
    }
    if (n <= 0) return 0.0;
    if (n % 2) return values[n / 2];
    return 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

/* Real s41c weights, H16, T=2. Same states for shipped, equal and full.
 * AddressSanitizer skips this; it is a timing report, not a correctness gate. */
static int search_robust_s41c_timing(void) {
#ifdef __SANITIZE_ADDRESS__
    printf("search robust: s41c timing skipped under address sanitizer\n");
    return 0;
#else
    const char *chars = "third_party/FightingICE7.1/data/characters";
    const char *self = "eval/bridge_checkpoints/s41c-ctl-d14-s101/0000000099614720.bin";
    const char *paths[4];
    float weights[4];
    const char *labels[3] = {"shipped", "robust_equal", "robust_full"};
    FiceSearch *group[3];
    Env env;
    float obs[2][FICE_OBS_SIZE], action[2], reward[2], terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS];
    unsigned char wire[512];
    double samples[3][8];
    int count[3];
    int frame, wire_len, g, rollouts = 0, i;
    FILE *probe;
    for (g = 0; g < 3; ++g) {
        group[g] = NULL;
        count[g] = 0;
    }
    probe = fopen(self, "rb");
    if (probe == NULL) {
        printf("search robust: s41c timing skipped, weights absent\n");
        return 0;
    }
    fclose(probe);
    paths[0] = "self";
    paths[1] = "eval/bridge_checkpoints/s32-exp-ship-s94/0000000099614720.bin";
    paths[2] = "eval/bridge_checkpoints/s40a2-exp-picksearch-frompick-s99/0000000099614720.bin";
    paths[3] = "eval/bridge_checkpoints/s39d-gen2-d14-s77/0000000299892736.bin";
    for (i = 0; i < 4; ++i) weights[i] = 1.0f;
    set_up(&env, obs[0], &action[0], &reward[0], &terminal[0], mask[0],
           obs[1], &action[1], &reward[1], &terminal[1], mask[1],
           chars, "ZEN", "ZEN", 141u, 1, 80, 14, 4, 0, 1);
    for (g = 0; g < 3; ++g) {
        group[g] = fice_search_create(self, chars, "ZEN", "ZEN", 0, 3, 4, 16, 4, 2, 1u);
        if (group[g] == NULL) return 1;
        group[g]->batched = 1;
        fice_search_set_match(group[g], 1, 80);
    }
    if (fice_search_set_opponent_models(group[1], 4, (const char *const *)paths, weights) != 0
        || fice_search_set_opponent_models(group[2], 4, (const char *const *)paths, weights) != 0
        || fice_search_set_robust(group[1], 1, 0, 0.0f) != 0
        || fice_search_set_robust(group[2], 1, 1, 0.0f) != 0)
        return 1;
    wire_len = fice_wire_size();
    for (frame = 0; frame < 80 && !env.boundary_reached && rollouts < 4; ++frame) {
        const FiceFrame *view = fice_env_view(&env);
        FiceCtrl ctrl = fice_env_ctrl(&env, 0);
        int own_key = ctrl.valid ? (int)ctrl.key : 0;
        int decision = env.decision_tick % env.action_repeat == 0;
        if (fice_wire_from_frame(view, 0, wire, wire_len) != 0) return 1;
        for (g = 0; g < 3; ++g)
            if (fice_search_observe(group[g], wire, wire_len, own_key, &ctrl) != 0) return 1;
        if (decision) {
            for (g = 0; g < 3; ++g)
                if (fice_search_decide(group[g], env.masks[0], NULL) < 0) return 1;
            if (fice_search_last_kind(group[0]) == FICE_SEARCH_KIND_ROLLOUT) {
                for (g = 0; g < 3; ++g) samples[g][count[g]++] = group[g]->last_ms;
                rollouts++;
            }
        }
        action[0] = 0.0f;
        action[1] = 0.0f;
        puf_step(&env);
    }
    if (rollouts < 4) {
        fprintf(stderr, "search robust: s41c timing saw %d rollouts\n", rollouts);
        return 1;
    }
    printf("search robust: s41c H16 T2, %d decisions\n", rollouts);
    for (g = 0; g < 3; ++g) {
        double med = robust_median(samples[g], count[g]);
        printf("  %s median %.1f ms range %.1f..%.1f\n", labels[g], med,
               samples[g][0], samples[g][count[g] - 1]);
    }
    printf("  equal/shipped %.2f  full/shipped %.2f\n",
           robust_median(samples[1], count[1]) / robust_median(samples[0], count[0]),
           robust_median(samples[2], count[2]) / robust_median(samples[0], count[0]));
    for (g = 0; g < 3; ++g) fice_search_free(group[g]);
    return 0;
#endif
}

static int search_robust_self_test(void) {
    FiceSearch *search;
#ifndef FICE_SEARCH_DECL_ONLY
    float gain[8];
    int actions[3];
    int reason = -1;
    int got;
    actions[0] = 0;
    actions[1] = 1;
    gain[0] = 0.0f;
    gain[1] = 1.0f;
    got = search_robust_pick(gain, actions, 2, 1, 0, 0.0f, &reason);
    if (got != 1 || reason != 0) {
        fprintf(stderr, "search robust: a unanimous gain did not override\n");
        return 1;
    }
    gain[0] = 0.0f;
    gain[1] = 0.0f;
    gain[2] = 2.0f;
    gain[3] = -1.0f;
    got = search_robust_pick(gain, actions, 2, 2, 0, 0.0f, &reason);
    if (got != 0 || reason != 1) {
        fprintf(stderr, "search robust: one rejecting model still overrode\n");
        return 1;
    }
    actions[0] = 5;
    actions[1] = 2;
    actions[2] = 0;
    gain[0] = 1.0f;
    gain[1] = 1.0f;
    gain[2] = 0.0f;
    got = search_robust_pick(gain, actions, 3, 1, 0, 0.0f, &reason);
    if (got != 2 || reason != 0) {
        fprintf(stderr, "search robust: tie kept %d\n", got);
        return 1;
    }
    gain[1] = 0.0f / 0.0f;
    got = search_robust_pick(gain, actions, 3, 1, 0, 0.0f, &reason);
    if (got != 0 || reason != 2) {
        fprintf(stderr, "search robust: incomplete work did not fall back\n");
        return 1;
    }
#endif
    search = fice_search_create("no-such.bin", "third_party/FightingICE7.1/data/characters",
                                "ZEN", "ZEN", 0, 3, 4, 16, 4, 1, 1u);
    if (search != NULL) return 1;
    {
        char dir[] = "/tmp/oice-robust-XXXXXX";
        char a_bin[256], a_json[256], b_bin[256], b_json[256];
        int live;
        if (mkdtemp(dir) == NULL) return 1;
        snprintf(a_bin, sizeof(a_bin), "%s/a.bin", dir);
        snprintf(a_json, sizeof(a_json), "%s/a.json", dir);
        snprintf(b_bin, sizeof(b_bin), "%s/b.bin", dir);
        snprintf(b_json, sizeof(b_json), "%s/b.json", dir);
        if (write_phase_checkpoint(a_bin, a_json, 8, 0.17f) != 0
            || write_phase_checkpoint(b_bin, b_json, 8, 0.41f) != 0)
            return 1;
        live = search_robust_live_self_test(a_bin, b_bin);
        remove(a_bin);
        remove(a_json);
        remove(b_bin);
        remove(b_json);
        rmdir(dir);
        if (live != 0) return live;
    }
    if (search_robust_s41c_timing() != 0) return 1;
#ifndef FICE_SEARCH_DECL_ONLY
    printf("search robust: override, rejection, tie and incomplete hold\n");
#endif
    return 0;
}

static int search_thread_stable_self_test(void) {
    enum { FRAMES = 40, REPEATS = 200 };
    const char *chars = "third_party/FightingICE7.1/data/characters";
    char dir[] = "/tmp/oice-thread-XXXXXX";
    char bin_path[256], json_path[256];
    Env env;
    float obs[2][FICE_OBS_SIZE], action[2], reward[2], terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS];
    SearchThreadRow *rows;
    int n = 0, target = -1, frame, wire_len, base, solo, threads, rep;
    if (mkdtemp(dir) == NULL) return 1;
    snprintf(bin_path, sizeof(bin_path), "%s/w.bin", dir);
    snprintf(json_path, sizeof(json_path), "%s/w.json", dir);
    if (write_phase_checkpoint(bin_path, json_path, 8, 0.17f) != 0) return 1;
    rows = calloc(FRAMES, sizeof(*rows));
    if (rows == NULL) return 1;
    set_up(&env, obs[0], &action[0], &reward[0], &terminal[0], mask[0],
           obs[1], &action[1], &reward[1], &terminal[1], mask[1],
           chars, "ZEN", "ZEN", 141u, 1, 80, 14, 4, 0, 1);
    wire_len = fice_wire_size();
    for (frame = 0; frame < FRAMES && !env.boundary_reached; ++frame) {
        const FiceFrame *view = fice_env_view(&env);
        SearchThreadRow *row = &rows[n];
        row->ctrl = fice_env_ctrl(&env, 0);
        row->own_key = row->ctrl.valid ? (int)row->ctrl.key : 0;
        row->decision_tick = env.decision_tick;
        memcpy(row->mask, env.masks[0], FICE_NUM_ISSUABLE);
        if (fice_wire_from_frame(view, 0, row->wire, wire_len) != 0) {
            fprintf(stderr, "search threads: wire failed at frame %d\n", frame);
            return 1;
        }
        n++;
        action[0] = 0.0f;
        action[1] = 0.0f;
        puf_step(&env);
    }
    for (frame = 0; frame < n; ++frame)
        if (rows[frame].decision_tick >= 32 && rows[frame].decision_tick % 4 == 0)
            target = frame;
    if (target < 0) {
        fprintf(stderr, "search threads: no decision in %d frames\n", n);
        return 1;
    }
    base = search_prefix_action(bin_path, rows, wire_len, target, 1, 0);
    solo = search_prefix_action(bin_path, rows, wire_len, target, 1, 1);
    if (base < 0 || base != solo) {
        fprintf(stderr, "search threads: one thread %d, single begin %d\n", base, solo);
        return 1;
    }
    for (threads = 2; threads <= 4; threads += 2) {
        for (rep = 0; rep < REPEATS; ++rep) {
            int got = search_prefix_action(bin_path, rows, wire_len, target, threads, 0);
            if (got != base) {
                fprintf(stderr, "search threads: T%d repeat %d action %d, T1 %d\n",
                        threads, rep, got, base);
                return 1;
            }
        }
    }
    free(rows);
    remove(bin_path);
    remove(json_path);
    rmdir(dir);
    printf("search threads: 200 repeats at T2 and T4 match T1 action %d\n", base);
    return 0;
}

/* 14.4a. The predicate, the common-endpoint rule, and the flag check.
 * A round boundary that leaves candidates at different frames is the
 * fallback: those scores stay at the base horizon. */
static int search_extend_self_test(void) {
    FiceFighter fighter;
    int resolved[2], blocked[2];
    FiceSearch scratch;
    memset(&fighter, 0, sizeof(fighter));
    fighter.action = FICE_A_STAND;
    fighter.state = FICE_S_STAND;
    if (fice_fighter_committed(&fighter)) {
        fprintf(stderr, "extend: a stand was committed\n");
        return 1;
    }
    fighter.action = FICE_A_STAND_A;
    if (!fice_fighter_committed(&fighter)) {
        fprintf(stderr, "extend: an attack was actionable\n");
        return 1;
    }
    fighter.action = FICE_A_STAND_RECOV;
    if (!fice_fighter_committed(&fighter)) {
        fprintf(stderr, "extend: hit-stun was actionable\n");
        return 1;
    }
    fighter.action = FICE_A_STAND_GUARD;
    if (fice_fighter_committed(&fighter)) {
        fprintf(stderr, "extend: a guard was committed\n");
        return 1;
    }
    fighter.action = FICE_A_STAND_GUARD_RECOV;
    if (!fice_fighter_committed(&fighter)) {
        fprintf(stderr, "extend: guard recovery was actionable\n");
        return 1;
    }
    fighter.action = FICE_A_LANDING;
    fighter.state = FICE_S_STAND;
    if (fice_fighter_committed(&fighter)) {
        fprintf(stderr, "extend: a landing was committed\n");
        return 1;
    }
    fighter.action = FICE_A_STAND;
    fighter.state = FICE_S_DOWN;
    if (!fice_fighter_committed(&fighter)) {
        fprintf(stderr, "extend: down was actionable\n");
        return 1;
    }
    /* Delayed punish: one candidate is done at 16, the other still committed
     * until 28. Both are scored at 28. */
    resolved[0] = 16;
    resolved[1] = 28;
    blocked[0] = blocked[1] = 0;
    if (fice_extend_common(resolved, blocked, 2, 16) != 28) {
        fprintf(stderr, "extend: the common frame was not the later resolution\n");
        return 1;
    }
    /* Round end on the short candidate, the other still going: incomparable. */
    resolved[0] = 20;
    resolved[1] = 28;
    blocked[0] = 1;
    blocked[1] = 0;
    if (fice_extend_common(resolved, blocked, 2, 16) != -1) {
        fprintf(stderr, "extend: a round boundary did not fall back\n");
        return 1;
    }
    resolved[0] = resolved[1] = 20;
    if (fice_extend_common(resolved, blocked, 2, 16) != 20) {
        fprintf(stderr, "extend: equal stops were not a common frame\n");
        return 1;
    }
    memset(&scratch, 0, sizeof(scratch));
    scratch.h = 16;
    if (fice_search_set_extend(&scratch, 4, 64) != 0) {
        fprintf(stderr, "extend: 4,64 was refused\n");
        return 1;
    }
    if (fice_search_set_extend(&scratch, 4, 63) == 0) {
        fprintf(stderr, "extend: an unaligned cap was accepted\n");
        return 1;
    }
    if (scratch.extend_cap != 64) {
        fprintf(stderr, "extend: a refused cap replaced the stored one\n");
        return 1;
    }
    if (fice_search_set_extend(&scratch, 0, 0) != 0 || scratch.extend_step != 0) {
        fprintf(stderr, "extend: disabling failed\n");
        return 1;
    }
    printf("search extend self-test ok\n");
    return 0;
}

static int work_line_copy(const char *path, char *out, size_t n) {
    FILE *file = fopen(path, "r");
    char line[4096];
    if (file == NULL) return -1;
    while (fgets(line, sizeof(line), file) != NULL) {
        if (strncmp(line, "WORK ", 5) == 0) {
            snprintf(out, n, "%s", line);
            fclose(file);
            return 0;
        }
    }
    fclose(file);
    return -1;
}

/* Parallel extension matches the serial joiner, and T=2 matches T=1. */
static int search_extend_parallel_self_test(void) {
    char dir[] = "/tmp/oice-extend-XXXXXX";
    char bin_path[256], json_path[256], serial_path[256], parallel_path[256], threads_path[256];
    char work_s[512], work_p[512], work_t[512], work_u[512];
    char unbatched_path[256];
    char *serial[] = {
        "env_eval", "--policy", "checkpoint", "--weights", bin_path,
        "--bot", "9", "--episodes", "1", "--seed", "3",
        "--rounds", "1", "--round-frames", "48", "--delay", "14",
        "--policy-cadence", "frame", "--search", "3,2,8", "--honest", "1",
        "--search-threads", "1", "--search-extend", "4,16", "--search-extend-serial", NULL
    };
    char *parallel[] = {
        "env_eval", "--policy", "checkpoint", "--weights", bin_path,
        "--bot", "9", "--episodes", "1", "--seed", "3",
        "--rounds", "1", "--round-frames", "48", "--delay", "14",
        "--policy-cadence", "frame", "--search", "3,2,8", "--honest", "1",
        "--search-threads", "1", "--search-extend", "4,16", NULL
    };
    char *unbatched[] = {
        "env_eval", "--policy", "checkpoint", "--weights", bin_path,
        "--bot", "9", "--episodes", "1", "--seed", "3",
        "--rounds", "1", "--round-frames", "48", "--delay", "14",
        "--policy-cadence", "frame", "--search", "3,2,8", "--honest", "1",
        "--search-threads", "1", "--search-extend", "4,16", "--search-extend-unbatched", NULL
    };
    char *threads[] = {
        "env_eval", "--policy", "checkpoint", "--weights", bin_path,
        "--bot", "9", "--episodes", "1", "--seed", "3",
        "--rounds", "1", "--round-frames", "48", "--delay", "14",
        "--policy-cadence", "frame", "--search", "3,2,8", "--honest", "1",
        "--search-threads", "2", "--search-extend", "4,16", NULL
    };
    int status;
    FILE *bin, *json;
    const int hidden = 8, layers = 1, obs = FICE_OBS_V4_SIZE;
    int count, w;
    if (mkdtemp(dir) == NULL) return 1;
    snprintf(bin_path, sizeof(bin_path), "%s/weights.bin", dir);
    snprintf(json_path, sizeof(json_path), "%s/weights.json", dir);
    snprintf(serial_path, sizeof(serial_path), "%s/serial.txt", dir);
    snprintf(parallel_path, sizeof(parallel_path), "%s/parallel.txt", dir);
    snprintf(threads_path, sizeof(threads_path), "%s/threads.txt", dir);
    snprintf(unbatched_path, sizeof(unbatched_path), "%s/unbatched.txt", dir);
    count = tiny_weight_count(obs, hidden, layers, FICE_NUM_ISSUABLE);
    bin = fopen(bin_path, "wb");
    if (bin == NULL) return 1;
    for (w = 0; w < count; ++w) {
        float v = 0.0f;
        if (fwrite(&v, sizeof(v), 1, bin) != 1) { fclose(bin); return 1; }
    }
    fclose(bin);
    json = fopen(json_path, "w");
    if (json == NULL) return 1;
    fprintf(json,
            "{\n  \"obs_size\": %d,\n  \"hidden_size\": %d,\n  \"num_layers\": %d,\n"
            "  \"act_sizes\": [\n    %d\n  ],\n  \"obs_spec\": 4,\n  \"abi\": %d,\n"
            "  \"sampling\": \"argmax\"\n}\n",
            obs, hidden, layers, FICE_NUM_ISSUABLE, fice_abi_version());
    fclose(json);
    status = capture_eval((int)(sizeof(serial) / sizeof(serial[0])) - 1, serial, serial_path);
    if (status != 0) {
        fprintf(stderr, "extend parallel: serial exited %d\n", status);
        return status;
    }
    status = capture_eval((int)(sizeof(parallel) / sizeof(parallel[0])) - 1, parallel, parallel_path);
    if (status != 0) {
        fprintf(stderr, "extend parallel: parallel exited %d\n", status);
        return status;
    }
    status = capture_eval((int)(sizeof(threads) / sizeof(threads[0])) - 1, threads, threads_path);
    if (status != 0) {
        fprintf(stderr, "extend parallel: T=2 exited %d\n", status);
        return status;
    }
    status = capture_eval((int)(sizeof(unbatched) / sizeof(unbatched[0])) - 1, unbatched, unbatched_path);
    if (status != 0) {
        fprintf(stderr, "extend parallel: unbatched exited %d\n", status);
        return status;
    }
    if (lines_match_except_search(unbatched_path, parallel_path) < 2
        || work_line_copy(unbatched_path, work_u, sizeof(work_u)) != 0
        || work_line_copy(parallel_path, work_p, sizeof(work_p)) != 0
        || strcmp(work_u, work_p) != 0) {
        fprintf(stderr, "extend parallel: batched differs from one-row\n");
        return 1;
    }
    if (lines_match_except_search(serial_path, parallel_path) < 2
        || lines_match_except_search(parallel_path, threads_path) < 2) {
        fprintf(stderr, "extend parallel: episode rows diverged\n");
        return 1;
    }
    if (work_line_copy(serial_path, work_s, sizeof(work_s)) != 0
        || work_line_copy(parallel_path, work_p, sizeof(work_p)) != 0
        || work_line_copy(threads_path, work_t, sizeof(work_t)) != 0
        || strcmp(work_s, work_p) != 0 || strcmp(work_p, work_t) != 0) {
        fprintf(stderr, "extend parallel: WORK serial [%s] parallel [%s] T2 [%s]\n",
                work_s, work_p, work_t);
        return 1;
    }
    printf("search extend parallel ok\n%s", work_p);
    return 0;
}

/* Task 16.1d. Replay a FICE_ROWS capture (the trainer env's own game: both seats' rows at every frame, their
 * actions at every decision) in this evaluator's Env and compare every row bit for bit.
 *   env_eval --replay-rows FILE [--chars DIR] [--as-eval] [--rounds N] [--round-frames N] [--delay N]
 *            [--action-repeat N] [--java-round-start 0|1] [--max-report N]
 * The env is built from the capture's header unless a flag overrides a field; --as-eval takes the
 * evaluator's own defaults instead (3 rounds of 3600 frames, row 784 wide for a spec 3 or 4 policy, which reads
 * its prefix) so the replay shows what a score read from env_eval would have seen. Each decision's rows are
 * also built through the bridge's calls (the wire builder, then the v7 block) and compared. Prints the first
 * differing row (frame, seat, column, block) per source, or "identical". Exit 0 identical, 1 different. */
static const char *replay_block_name(int column) {
    if (column < FICE_OBS_V2_SIZE) return "v2 fields (0-209)";
    if (column < FICE_OBS_V3_SIZE) return "v3 extras (210-263)";
    if (column < FICE_OBS_V4_SIZE) return "v4 key history (264-515)";
    if (column < FICE_OBS_V7_BLOCK + 40) return "v7 lever one-hots and ages (516-555)";
    if (column < FICE_OBS_V7_BLOCK + 52) return "v7 macro history (556-567)";
    if (column < FICE_OBS_V7_SIZE) return "v7 hold legality (568-571)";
    return "past the v7 row";
}

static const char *replay_find(const char *line, const char *key) {
    const char *at = strstr(line, key);
    return at == NULL ? NULL : at + strlen(key);
}

static int replay_floats(const char *at, float *out, int n) {
    int i;
    char *end;
    if (at == NULL) return -1;
    for (i = 0; i < n; ++i) {
        out[i] = strtof(at, &end);
        if (end == at) return -1;
        at = end;
        if (*at == ',') at++;
    }
    return *at == ']' ? 0 : -1;
}

static int replay_rows_main(int argc, char **argv) {
    const char *path = NULL, *chars_dir = "third_party/FightingICE7.1/data/characters";
    int as_eval = 0, max_report = 3;
    long over_rounds = -1, over_frames = -1, over_delay = -1, over_repeat = -1, over_java = -1;
    char *line = NULL;
    size_t cap = 0;
    FILE *in;
    Env env;
    float obs[FICE_OBS_SIZE] = {0}, action = 0.0f, reward = 0.0f, terminal = 0.0f;
    unsigned char mask[FICE_NUM_MACROS] = {0};
    float obs2[FICE_OBS_SIZE] = {0}, action2 = 0.0f, reward2 = 0.0f, terminal2 = 0.0f;
    unsigned char mask2[FICE_NUM_MACROS] = {0};
    int spec, width, delay, repeat, rounds, round_frames, java_round_start, mirror_spawn, hold0, hold1;
    char c1[40] = "", c2[40] = "";
    int i, records = 0, row_diffs[2] = {0, 0}, wire_diffs = 0, structural = 0, resets = 0;
    int first_reported = 0;
    float rows[2][FICE_OBS_SIZE], wire_row[FICE_OBS_SIZE];
    FiceRead wire_read[2];
    float *buffer[2];
    buffer[0] = obs;
    buffer[1] = obs2;
    for (i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--replay-rows") == 0 && i + 1 < argc) path = argv[++i];
        else if (strcmp(argv[i], "--chars") == 0 && i + 1 < argc) chars_dir = argv[++i];
        else if (strcmp(argv[i], "--as-eval") == 0) as_eval = 1;
        else if (strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) over_rounds = atol(argv[++i]);
        else if (strcmp(argv[i], "--round-frames") == 0 && i + 1 < argc) over_frames = atol(argv[++i]);
        else if (strcmp(argv[i], "--delay") == 0 && i + 1 < argc) over_delay = atol(argv[++i]);
        else if (strcmp(argv[i], "--action-repeat") == 0 && i + 1 < argc) over_repeat = atol(argv[++i]);
        else if (strcmp(argv[i], "--java-round-start") == 0 && i + 1 < argc) over_java = atol(argv[++i]);
        else if (strcmp(argv[i], "--max-report") == 0 && i + 1 < argc) max_report = atoi(argv[++i]);
        else {
            fprintf(stderr, "replay-rows: unknown or incomplete argument %s\n", argv[i]);
            return 2;
        }
    }
    if (path == NULL) {
        fprintf(stderr, "replay-rows: --replay-rows FILE\n");
        return 2;
    }
    in = fopen(path, "r");
    if (in == NULL) {
        perror(path);
        return 2;
    }
    if (getline(&line, &cap, in) < 0 || strstr(line, "\"header\"") == NULL) {
        fprintf(stderr, "replay-rows: %s has no header line\n", path);
        return 2;
    }
    {
        const char *h = line;
        const char *a;
        spec = (int)strtol(replay_find(h, "\"spec\":"), NULL, 10);
        width = (int)strtol(replay_find(h, "\"width\":"), NULL, 10);
        delay = (int)strtol(replay_find(h, "\"delay\":"), NULL, 10);
        repeat = (int)strtol(replay_find(h, "\"action_repeat\":"), NULL, 10);
        rounds = (int)strtol(replay_find(h, "\"rounds\":"), NULL, 10);
        round_frames = (int)strtol(replay_find(h, "\"round_frames\":"), NULL, 10);
        java_round_start = (int)strtol(replay_find(h, "\"java_round_start\":"), NULL, 10);
        mirror_spawn = (int)strtol(replay_find(h, "\"mirror_spawn\":"), NULL, 10);
        a = replay_find(h, "\"hold\":[");
        hold0 = (int)strtol(a, (char **)&a, 10);
        hold1 = (int)strtol(a + 1, NULL, 10);
        a = replay_find(h, "\"char_p1\":\"");
        for (i = 0; a[i] != '"' && i < 39; ++i) c1[i] = a[i];
        a = replay_find(h, "\"char_p2\":\"");
        for (i = 0; a[i] != '"' && i < 39; ++i) c2[i] = a[i];
    }
    printf("replay-rows: capture spec %d width %d, delay %d, action_repeat %d, rounds %d, round_frames %d, "
           "java_round_start %d, hold %d/%d, chars %s/%s\n", spec, width, delay, repeat, rounds, round_frames,
           java_round_start, hold0, hold1, c1, c2);
    if (as_eval) {
        rounds = 3;
        round_frames = 3600;
        repeat = 4;
        java_round_start = 1;
        mirror_spawn = 0;
    }
    if (over_rounds >= 0) rounds = (int)over_rounds;
    if (over_frames >= 0) round_frames = (int)over_frames;
    if (over_delay >= 0) delay = (int)over_delay;
    if (over_repeat > 0) repeat = (int)over_repeat;
    if (over_java >= 0) java_round_start = (int)over_java;
    printf("replay-rows: evaluator env: delay %d, action_repeat %d, rounds %d, round_frames %d, "
           "java_round_start %d%s\n", delay, repeat, rounds, round_frames, java_round_start,
           as_eval ? " (evaluator defaults)" : "");
    set_up(&env, obs, &action, &reward, &terminal, mask, obs2, &action2, &reward2, &terminal2, mask2, chars_dir,
           c1, c2, 1u, rounds, round_frames, delay, repeat, mirror_spawn, java_round_start);
    {
        const char *hp = replay_find(line, "\"max_hp\":");
        if (hp != NULL && (int)strtol(hp, NULL, 10) != env.game.cfg.max_hp[0]) {
            fprintf(stderr, "replay-rows: the capture's max_hp is %d, this evaluator's is %d\n",
                    (int)strtol(hp, NULL, 10), env.game.cfg.max_hp[0]);
            return 2;
        }
    }
    /* env_eval hands a v3 or v4 policy the full 784 row (obs_width 0) and a v7 policy a 572 row. */
    if (spec == 8) {
        env.obs_spec = 8;
        env.obs_width = FICE_OBS_V8_SIZE;
    } else if (spec == 7) {
        env.obs_spec = 7;
        env.obs_width = FICE_OBS_V7_SIZE;
    } else if (spec == 5 || spec == 6) {
        env.obs_spec = spec;
        env.obs_width = width;
    } else if (!as_eval) {
        env.obs_spec = spec;
        env.obs_width = width;
    }
    env.hold_enabled[0] = hold0;
    env.hold_enabled[1] = hold1;
    puf_reset(&env);
    fice_read_reset(&wire_read[0]);
    fice_read_reset(&wire_read[1]);
    while (getline(&line, &cap, in) >= 0) {
        int t, a0, a1, seat, decision;
        if (strstr(line, "\"t\":") == NULL) continue;
        if (replay_find(line, "\"t\":") == NULL || replay_find(line, "\"d\":") == NULL ||
            replay_find(line, "\"a\":[") == NULL) {
            fprintf(stderr, "replay-rows: record %d is not a FICE_ROWS line (compact JSON with t, d, a, o0, o1)\n",
                    records + 1);
            return 2;
        }
        t = (int)strtol(replay_find(line, "\"t\":"), NULL, 10);
        decision = (int)strtol(replay_find(line, "\"d\":"), NULL, 10);
        {
            const char *a = replay_find(line, "\"a\":[");
            a0 = (int)strtol(a, (char **)&a, 10);
            a1 = (int)strtol(a + 1, NULL, 10);
        }
        if (replay_floats(replay_find(line, "\"o0\":["), rows[0], width) != 0 ||
            replay_floats(replay_find(line, "\"o1\":["), rows[1], width) != 0) {
            fprintf(stderr, "replay-rows: record %d has a row that is not %d floats\n", records, width);
            return 2;
        }
        records++;
        if (env.decision_tick != t) {
            printf("replay-rows: record %d: the capture is at decision_tick %d, this env at %d "
                   "(the games have diverged or the round lengths differ); stopping\n", records, t,
                   env.decision_tick);
            structural = 1;
            break;
        }
        for (seat = 0; seat < 2; ++seat) {
            int j;
            const float *mine = buffer[seat];
            for (j = 0; j < width; ++j) {
                if (memcmp(&mine[j], &rows[seat][j], sizeof(float)) != 0) {
                    row_diffs[seat]++;
                    if (first_reported < max_report) {
                        int k, count = 0;
                        for (k = j; k < width; ++k)
                            if (memcmp(&mine[k], &rows[seat][k], sizeof(float)) != 0) count++;
                        printf("ROW DIFFERS record %d (tick %d, decision_tick %d) seat %d: first column %d [%s], "
                               "capture %.9g, evaluator %.9g; %d columns differ in this row\n", records,
                               env.tick, t, seat, j, replay_block_name(j), (double)rows[seat][j],
                               (double)mine[j], count);
                        first_reported++;
                    }
                    break;
                }
            }
        }
        /* The bridge's calls for the same state: the wire of the delayed view, then (v7) the block. */
        if (width >= FICE_OBS_V4_SIZE || spec == 8) {
            const FiceFrame *view = fice_env_view(&env);
            for (seat = 0; seat < 2; ++seat) {
                unsigned char wire[439];
                FiceCtrl ctrl = fice_env_ctrl(&env, seat);
                FicePending pend = fice_env_pending(&env, seat);
                int bad = fice_wire_from_frame(view, seat, wire, (int)sizeof(wire)) != 0;
                memset(wire_row, 0, sizeof(wire_row));
                if (!bad)
                    bad = fice_obs_from_wire_pending(wire, (int)sizeof(wire), seat, &ctrl, &pend,
                                                     fice_super_cost(chars_dir, seat == 0 ? c1 : c2), wire_row) != 0;
                if (!bad && spec == 7)
                    bad = fice_obs_fill_v7_wire(wire, (int)sizeof(wire), seat, env.own_ring[seat],
                                                env.own_ring_n[seat], &pend, wire_row) != 0;
                /* Task 16.10a. The bridge's tracker: one wire frame per record, in order, its own state. */
                if (!bad && spec == 8) {
                    bad = fice_read_update_wire(&wire_read[seat], wire, (int)sizeof(wire), seat) != 0;
                    if (!bad) fice_read_fill(&wire_read[seat], wire_row + FICE_OBS_V8_BLOCK);
                }
                if (bad || memcmp(wire_row, rows[seat], (size_t)(spec == 8 ? FICE_OBS_V8_SIZE
                                  : spec == 7 ? FICE_OBS_V7_SIZE : width) *
                                  sizeof(float)) != 0) {
                    wire_diffs++;
                    if (wire_diffs <= max_report) {
                        int j;
                        for (j = 0; !bad && j < width; ++j)
                            if (memcmp(&wire_row[j], &rows[seat][j], sizeof(float)) != 0) break;
                        printf("WIRE ROW DIFFERS record %d seat %d: %s column %d [%s]\n", records, seat,
                               bad ? "the wire builder failed at" : "first", bad ? 0 : j,
                               replay_block_name(bad ? 0 : j));
                    }
                }
            }
        }
        if (decision) {
            const char *hm = replay_find(line, "\"hm\":[");
            action = (float)a0;
            action2 = (float)a1;
            /* The trainer's mask at this decision (a pool swap can change a seat's hold flag): the
             * recorded action was validated against it. */
            if (hm != NULL) {
                int bits[2], k;
                bits[0] = (int)strtol(hm, (char **)&hm, 10);
                bits[1] = (int)strtol(hm + 1, NULL, 10);
                for (seat = 0; seat < 2; ++seat)
                    for (k = 0; k < FICE_NUM_MACROS - FICE_NUM_ISSUABLE; ++k)
                        env.masks[seat][FICE_NUM_ISSUABLE + k] = (unsigned char)((bits[seat] >> k) & 1);
            }
        }
        puf_step(&env);
        if (env.boundary_reached) {
            puf_reset(&env);
            fice_read_reset(&wire_read[0]);
            fice_read_reset(&wire_read[1]);
            resets++;
        }
    }
    free(line);
    fclose(in);
    printf("replay-rows: %d frames, %d episode resets; rows differing: seat 0 %d, seat 1 %d; "
           "wire-built rows differing: %d\n", records, resets, row_diffs[0], row_diffs[1], wire_diffs);
    if (structural) {
        printf("replay-rows: DIFFERENT (the games diverged)\n");
        return 1;
    }
    if (row_diffs[0] || row_diffs[1] || wire_diffs) {
        printf("replay-rows: DIFFERENT\n");
        return 1;
    }
    printf("replay-rows: identical\n");
    return 0;
}


/* 17.4b1. The v8 block's scope on a hand-built three-round env, both scopes. T[p] is a tracker updated by the same call
 * the env makes (once per step, on the delayed view) and reset at a round boundary only under scope round; the env's
 * trackers must equal it after every step, and the block it writes must equal the fill of T. Under scope match the
 * trackers must run on across the boundary (non-vacuous: some start has resolved by then); under scope round the first
 * row of round 2 is a fresh tracker fed that frame alone. */
static int read_scope_case(int scope_round, int *crossed_with_counts) {
    const char *chars = "third_party/FightingICE7.1/data/characters";
    Env env;
    float obs[2][FICE_OBS_SIZE], action[2], reward[2], terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS];
    FiceRead tracker[2];
    unsigned int lcg = 12345u;
    int boundaries = 0, step, p;
    set_up(&env, obs[0], &action[0], &reward[0], &terminal[0], mask[0],
           obs[1], &action[1], &reward[1], &terminal[1], mask[1], chars, "ZEN", "ZEN", 7, 3, 400, 14, 4, 0, 1);
    env.obs_spec = 8;
    env.obs_width = FICE_OBS_V8_SIZE;
    env.read_scope_round = scope_round;
    puf_reset(&env);
    fice_read_reset(&tracker[0]);
    fice_read_reset(&tracker[1]);
    for (step = 0; step < 4000 && !env.boundary_reached; ++step) {
        int boundary_step;
        for (p = 0; p < 2; ++p) {
            int a, tries = 0;
            do {
                lcg = lcg * 1664525u + 1013904223u;
                a = (int)((lcg >> 8) % FICE_NUM_ISSUABLE);
            } while (!env.masks[p][a] && ++tries < 64);
            if (!env.masks[p][a]) a = 0;
            (p == 0 ? &action[0] : &action[1])[0] = (float)a;
        }
        puf_step(&env);
        if (env.boundary_reached) break;  /* the match ended: the episode reset clears the trackers (game scope) */
        boundary_step = env.round_boundary_reached;
        if (boundary_step) {
            boundaries++;
            if (!scope_round && (env.read[0].n[0] + env.read[0].n[1] + env.read[0].n[2] +
                                 env.read[1].n[0] + env.read[1].n[1] + env.read[1].n[2]) > 0)
                (*crossed_with_counts)++;
            if (scope_round) {
                fice_read_reset(&tracker[0]);
                fice_read_reset(&tracker[1]);
            }
        }
        {
            const FiceFrame *view = fice_env_view(&env);
            for (p = 0; p < 2; ++p) {
                float block[FICE_OBS_READ_W];
                fice_read_update(&tracker[p], view, p);
                fice_read_fill(&tracker[p], block);
                if (memcmp(&tracker[p], &env.read[p], sizeof(FiceRead)) != 0 ||
                    memcmp(block, obs[p] + FICE_OBS_V8_BLOCK, sizeof(block)) != 0) {
                    fprintf(stderr, "read-scope %s: seat %d tracker or block differs at step %d%s\n",
                            scope_round ? "round" : "match", p, step, boundary_step ? " (a round start)" : "");
                    return 1;
                }
            }
        }
    }
    if (boundaries != 2) {
        fprintf(stderr, "read-scope %s: %d round boundaries, expected 2\n", scope_round ? "round" : "match",
                boundaries);
        return 1;
    }
    return 0;
}

static int read_scope_self_test(void) {
    int with_counts = 0, dummy = 0;
    if (read_scope_case(0, &with_counts) != 0) return 1;
    if (with_counts == 0) {
        fprintf(stderr, "read-scope match: no tracker had a resolved start at a round boundary, "
                        "so the test proved nothing\n");
        return 1;
    }
    if (read_scope_case(1, &dummy) != 0) return 1;
    printf("read-scope self-test ok (match: trackers carried counts across %d boundaries; round: fresh each round)\n",
           with_counts);
    return 0;
}


/* 18.4c. A rows-wide forward against one row alone (and against fice_policy_act's own forward) on a real
 * checkpoint: every logit identical bit for bit, over a few steps, a mingru net carrying its own state per row. */
static int parallel_logit_self_test(const char *path) {
    enum { ROWS = 8, STEPS = 6 };
    char err[256];
    FicePolicy *batch = fice_policy_load_batch(path, ROWS, err, (int)sizeof(err));
    FicePolicy *one[ROWS], *scalar[ROWS];
    float *obs, logits_b[FICE_NUM_MACROS], logits_1[FICE_NUM_MACROS];
    const float *ptr[ROWS];
    int r, i, step, status = 1, obs_n = FICE_OBS_SIZE;
    memset(one, 0, sizeof(one));
    memset(scalar, 0, sizeof(scalar));
    if (batch == NULL) { fprintf(stderr, "%s\n", err); return 1; }
    obs = calloc((size_t)ROWS * (size_t)obs_n, sizeof(float));
    if (obs == NULL) { fice_policy_free(batch); return 1; }
    for (r = 0; r < ROWS; ++r) {
        one[r] = fice_policy_batch_share(batch, 1);
        scalar[r] = fice_policy_load(path, err, (int)sizeof(err));
        if (one[r] == NULL || scalar[r] == NULL) { fprintf(stderr, "parallel logit test: load failed\n"); goto done; }
    }
    for (step = 0; step < STEPS; ++step) {
        for (r = 0; r < ROWS; ++r) {
            float *row = obs + (size_t)r * (size_t)obs_n;
            for (i = 0; i < obs_n; ++i)
                row[i] = sinf((float)(step * 31 + r * 7 + i) * 0.013f) * ((i % 5) ? 0.4f : 1.0f);
            ptr[r] = row;
        }
        fice_policy_forward_rows(batch, ptr, ROWS);
        for (r = 0; r < ROWS; ++r) {
            const float *p1 = ptr[r];
            fice_policy_forward_rows(one[r], &p1, 1);
            fice_policy_row_logits(batch, r, logits_b);
            fice_policy_row_logits(one[r], 0, logits_1);
            if (memcmp(logits_b, logits_1, sizeof(logits_b)) != 0) {
                fprintf(stderr, "parallel logit test: row %d step %d differs from the same row alone\n", r, step);
                goto done;
            }
            /* The single-row loader's forward: bitwise for a resmlp net (one code path). A MinGRU net's single-row
             * forward is puffercpu's loop, which the batch kernel only matches to rounding; reported, not required. */
            {
                unsigned char all[FICE_NUM_MACROS];
                unsigned int rng = 1u;
                memset(all, 1, sizeof(all));
                (void)fice_policy_act(scalar[r], p1, all, &rng);
            }
            fice_policy_row_logits(scalar[r], 0, logits_1);
            if (memcmp(logits_b, logits_1, sizeof(logits_b)) != 0 && !fice_policy_recurrent(batch)) {
                fprintf(stderr, "parallel logit test: resmlp row %d step %d differs from fice_policy_act\n", r, step);
                goto done;
            }
        }
    }
    printf("parallel logit self-test ok (%s, %d rows, %d steps, max |delta| 0 against a row alone%s)\n",
           path, ROWS, STEPS, fice_policy_recurrent(batch) ? "" : " and against fice_policy_act");
    status = 0;
done:
    for (r = 0; r < ROWS; ++r) { fice_policy_free(one[r]); fice_policy_free(scalar[r]); }
    fice_policy_free(batch);
    free(obs);
    return status;
}

int main(int argc, char **argv) {
    fs_boot();
    if (argc == 3 && strcmp(argv[1], "--parallel-logit-self-test") == 0)
        return parallel_logit_self_test(argv[2]);
    if (argc == 2 && strcmp(argv[1], "--round-reset-self-test") == 0)
        return round_reset_self_test();
    if (argc == 2 && strcmp(argv[1], "--hold-self-test") == 0)
        return hold_self_test();
    if (argc == 2 && strcmp(argv[1], "--guard-wrapper-self-test") == 0)
        return guard_wrapper_self_test();
    if (argc == 2 && strcmp(argv[1], "--search-hist-self-test") == 0)
        return search_hist_self_test();
    if (argc == 2 && strcmp(argv[1], "--search-post-self-test") == 0)
        return search_post_self_test();
#ifndef FICE_SEARCH_DECL_ONLY
    if (argc == 2 && strcmp(argv[1], "--probe-self-test") == 0)
        return probe_self_test();
#endif
    if (argc == 2 && strcmp(argv[1], "--search-robust-self-test") == 0)
        return search_robust_self_test();
#ifndef FICE_SEARCH_DECL_ONLY
    if (argc == 2 && strcmp(argv[1], "--search-guard-self-test") == 0)
        return search_guard_self_test();
    if (argc == 2 && strcmp(argv[1], "--search-deadline-self-test") == 0)
        return search_deadline_self_test();
    if (argc == 2 && strcmp(argv[1], "--search-dfb-self-test") == 0)
        return search_dfb_self_test();
    if (argc == 2 && strcmp(argv[1], "--read-block-self-test") == 0)
        return read_block_self_test();
#endif
    if (argc == 2 && strcmp(argv[1], "--search-thread-self-test") == 0)
        return search_thread_stable_self_test();
    if (argc >= 3 && strcmp(argv[1], "--replay-rows") == 0) return replay_rows_main(argc, argv);
    if (argc == 2 && strcmp(argv[1], "--search-extend-self-test") == 0)
        return search_extend_self_test();
    if (argc == 2 && strcmp(argv[1], "--search-extend-parallel-self-test") == 0)
        return search_extend_parallel_self_test();
    if (argc == 2 && strcmp(argv[1], "--search-lead-self-test") == 0)
        return search_lead_self_test();
#ifdef FICE_SEARCH_PROFILE
    if (argc == 2 && strcmp(argv[1], "--search-opp-profile") == 0)
        return search_opp_profile();
#endif
    if (argc == 2 && strcmp(argv[1], "--honest-self-test") == 0)
        return honest_self_test();
    if (argc == 2 && strcmp(argv[1], "--honest-proto-self-test") == 0)
        return honest_proto_self_test();
    if (argc == 2 && strcmp(argv[1], "--search-parity-self-test") == 0) {
        char dir[] = "/tmp/oice-parity-XXXXXX";
        char bin_path[256], json_path[256];
        int status;
        if (mkdtemp(dir) == NULL) return 1;
        snprintf(bin_path, sizeof(bin_path), "%s/weights.bin", dir);
        snprintf(json_path, sizeof(json_path), "%s/weights.json", dir);
        if (write_tiny_checkpoint(bin_path, json_path) != 0) return 1;
        status = search_parity_self_test(bin_path);
        remove(bin_path);
        remove(json_path);
        rmdir(dir);
        return status;
    }
    if (argc == 2 && strcmp(argv[1], "--search-parity-v7-self-test") == 0) {
        char dir[] = "/tmp/oice-parity7-XXXXXX";
        char bin_path[256], json_path[256];
        int status;
        if (mkdtemp(dir) == NULL) return 1;
        snprintf(bin_path, sizeof(bin_path), "%s/weights.bin", dir);
        snprintf(json_path, sizeof(json_path), "%s/weights.json", dir);
        if (write_random_checkpoint(bin_path, json_path, 7, FICE_OBS_V7_SIZE, 7u) != 0) return 1;
        status = search_parity_self_test(bin_path);
        remove(bin_path);
        remove(json_path);
        rmdir(dir);
        return status;
    }
    if (argc == 2 && strcmp(argv[1], "--search-parity-v8-round-scope-self-test") == 0) {
        char dir[] = "/tmp/oice-parity8r-XXXXXX";
        char bin_path[256], json_path[256];
        int status;
        if (mkdtemp(dir) == NULL) return 1;
        snprintf(bin_path, sizeof(bin_path), "%s/weights.bin", dir);
        snprintf(json_path, sizeof(json_path), "%s/weights.json", dir);
        if (write_random_checkpoint(bin_path, json_path, 8, FICE_OBS_V8_SIZE, 8u) != 0) return 1;
        parity_round_scope = 1;
        status = search_parity_self_test(bin_path);
        remove(bin_path);
        remove(json_path);
        rmdir(dir);
        return status;
    }
    if (argc == 2 && strcmp(argv[1], "--read-scope-self-test") == 0) return read_scope_self_test();
    if (argc == 2 && strcmp(argv[1], "--search-parity-v8-self-test") == 0) {
        char dir[] = "/tmp/oice-parity8-XXXXXX";
        char bin_path[256], json_path[256];
        int status;
        if (mkdtemp(dir) == NULL) return 1;
        snprintf(bin_path, sizeof(bin_path), "%s/weights.bin", dir);
        snprintf(json_path, sizeof(json_path), "%s/weights.json", dir);
        if (write_random_checkpoint(bin_path, json_path, 8, FICE_OBS_V8_SIZE, 8u) != 0) return 1;
        status = search_parity_self_test(bin_path);
        remove(bin_path);
        remove(json_path);
        rmdir(dir);
        return status;
    }
    if (argc == 2 && strcmp(argv[1], "--damage-self-test") == 0)
        return damage_self_test();
    if (argc == 2 && strcmp(argv[1], "--trace-self-test") == 0)
        return trace_self_test();
    if (argc == 2 && strcmp(argv[1], "--search-self-test") == 0)
        return search_self_test();
    if (argc == 3 && strcmp(argv[1], "--search-java-replay") == 0)
        return search_java_replay(argv[2], NULL, 1);
    if (argc == 3 && strcmp(argv[1], "--search-java-lookup-self-test") == 0) {
        char dir[] = "/tmp/oice-lookup-XXXXXX";
        char bin_path[256], json_path[256];
        int status;
        if (mkdtemp(dir) == NULL) return 1;
        snprintf(bin_path, sizeof(bin_path), "%s/weights.bin", dir);
        snprintf(json_path, sizeof(json_path), "%s/weights.json", dir);
        if (write_tiny_checkpoint(bin_path, json_path) != 0) return 1;
        status = search_java_replay(argv[2], bin_path, 0);
        remove(bin_path);
        remove(json_path);
        rmdir(dir);
        return status;
    }
    if (argc == 2 && strcmp(argv[1], "--batch-self-test") == 0)
        return batch_self_test(1);
    /* Kernel half only. The search half is ~1e9 dot calls; ASAN of that
     * does not finish. --search-self-test covers the threaded rollouts. */
    if (argc == 2 && strcmp(argv[1], "--batch-kernel-test") == 0)
        return batch_self_test(0);
    return eval_main(argc, argv);
}
