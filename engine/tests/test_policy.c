/* F6 Task 1: fice_policy_load/reset/act/free. Fabricates a tiny checkpoint
 * (known architecture, deterministic weights) rather than depending on a
 * real trained one -- the "Check" line in PHASE6.md's Task 1. Exercises:
 * a good load; refusal on a bumped obs_spec; refusal on a missing sidecar;
 * refusal on a weight-count mismatch; identical action sequences across two
 * runs separated by fice_policy_reset (the recurrent-state reset this task
 * exists to get right), and that *omitting* the reset changes the second
 * sequence (recurrence actually matters -- prfeedback.md S1: this test used
 * to pass with mingru() replaced by a memcpy, because both runs started
 * from the same zero state either way); a restrictive mask changes the
 * argmax winner (prfeedback.md S1: masked argmax was only ever exercised
 * against fice_action_mask_empty); and the "sample" sidecar mode (M1) is
 * deterministic given a fixed seed and starting state, and varies across
 * seeds.
 */
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fice.h"
#include "fice_policy.h"

#define TEST_HIDDEN 8
#define TEST_LAYERS 1
#define TEST_STEPS 20

static const char *BIN_PATH = "build/tmp_policy_test.bin";
static const char *JSON_PATH = "build/tmp_policy_test.json";

/* Mirrors fice_policy.c's own (deliberately unexported) alignment formula --
 * restated independently here so this test is not tautological against the
 * loader's arithmetic. */
static int align8(int n) { return (n + 7) & ~7; }

static int weight_count(int input_dim, int hidden, int layers, int act_n) {
    int n = 0;
    n = align8(n + hidden * input_dim);
    n = align8(n + (act_n + 1) * hidden);
    for (int l = 0; l < layers; ++l) n = align8(n + 3 * hidden * hidden);
    return n;
}

static void write_weights(const char *path, int count) {
    FILE *f = fopen(path, "wb");
    assert(f != NULL);
    for (int i = 0; i < count; ++i) {
        /* Large enough magnitude and non-periodic enough that the decoder's
         * argmax winner actually moves across a varying input (prfeedback.md
         * S1) -- the old (i % 13 - 6) * 0.01 pattern gave one column a
         * systematic edge, so almost every obs argmaxed to the same action. */
        float v = sinf((float)i * 0.7f) * 0.5f;
        assert(fwrite(&v, sizeof(v), 1, f) == 1);
    }
    fclose(f);
}

/* Task 16.1c. These tests write a full-width (784) row. That is the v6 layout; the current spec is v7, a
 * 572-wide row, so the tests pin the spec they model. */
#define TEST_SPEC 6

static void write_sidecar_at(const char *path, int obs_size, int obs_spec, int abi,
                             const char *sampling) {
    FILE *f = fopen(path, "w");
    assert(f != NULL);
    fprintf(f,
        "{\n"
        "  \"obs_size\": %d,\n"
        "  \"hidden_size\": %d,\n"
        "  \"num_layers\": %d,\n"
        /* Spans multiple lines on purpose: json.dumps(indent=2) (tools/
         * fabricate_checkpoint.py, tools/eval.py's own writers) puts a
         * single-element array's value on its own line, which caught a
         * real bug in json_single_act_size's whitespace handling (F6
         * Task 3) that a same-line "[%d]" never would have. */
        "  \"act_sizes\": [\n    %d\n  ],\n"
        "  \"obs_spec\": %d,\n"
        "  \"abi\": %d,\n"
        "  \"sampling\": \"%s\",\n"
        "  \"run_id\": \"test\",\n"
        "  \"global_step\": 0,\n"
        "  \"commit\": \"test\"\n"
        "}\n",
        obs_size, TEST_HIDDEN, TEST_LAYERS, FICE_NUM_ISSUABLE, obs_spec, abi, sampling);
    fclose(f);
}

static void write_sidecar(const char *path, int obs_spec, int abi, const char *sampling) {
    write_sidecar_at(path, FICE_OBS_SIZE, obs_spec, abi, sampling);
}

static void run_sequence(FicePolicy *p, int *actions) {
    float obs[FICE_OBS_SIZE];
    unsigned char mask[FICE_NUM_MACROS];
    fice_action_mask_empty(mask);
    for (int step = 0; step < TEST_STEPS; ++step) {
        for (int i = 0; i < FICE_OBS_SIZE; ++i) {
            obs[i] = sinf((float)(step * FICE_OBS_SIZE + i) * 0.017f);
        }
        actions[step] = fice_policy_act(p, obs, mask, NULL);
        assert(actions[step] >= 0 && actions[step] < FICE_NUM_ISSUABLE);
        assert(mask[actions[step]]);
    }
}

static int distinct_count(const int *actions, int n) {
    int seen[FICE_NUM_MACROS] = {0};
    int distinct = 0;
    for (int i = 0; i < n; ++i) {
        if (!seen[actions[i]]) { seen[actions[i]] = 1; distinct++; }
    }
    return distinct;
}

/* prfeedback.md S1: a restrictive mask must actually change the winner,
 * not just be present and always-true (fice_action_mask_empty). */
static void test_restrictive_mask(const char *bin_path, const char *json_path, int count) {
    char err[256];
    float obs[FICE_OBS_SIZE];
    unsigned char mask_all[FICE_NUM_MACROS], mask_one[FICE_NUM_MACROS];
    int unrestricted, restricted, other;

    write_weights(bin_path, count);
    write_sidecar(json_path, TEST_SPEC, fice_abi_version(), "argmax");
    FicePolicy *p = fice_policy_load(bin_path, err, (int)sizeof(err));
    assert(p != NULL);

    for (int i = 0; i < FICE_OBS_SIZE; ++i) obs[i] = sinf((float)i * 0.031f);
    fice_action_mask_empty(mask_all);
    unrestricted = fice_policy_act(p, obs, mask_all, NULL);

    other = (unrestricted + 1) % FICE_NUM_ISSUABLE;
    memset(mask_one, 0, sizeof(mask_one));
    mask_one[other] = 1;
    fice_policy_reset(p);
    restricted = fice_policy_act(p, obs, mask_one, NULL);
    assert(restricted == other);
    assert(restricted != unrestricted);

    fice_policy_free(p);
}

/* Task 4.1b. The stored softmax is a distribution on the legal actions,
 * and in argmax mode its mode is the action returned. observe does not
 * replace it. */
static void check_probs(const FicePolicy *p, const unsigned char *mask, int action, int argmax) {
    float probs[FICE_NUM_MACROS];
    float sum = 0.0f, best = -1.0f;
    int i, best_i = -1;
    fice_policy_last_probs(p, probs);
    for (i = 0; i < FICE_NUM_ISSUABLE; ++i) {
        if (!mask[i]) assert(probs[i] == 0.0f);
        sum += probs[i];
        if (probs[i] > best) { best = probs[i]; best_i = i; }
    }
    assert(fabsf(sum - 1.0f) < 1e-5f);
    if (argmax) assert(best_i == action);
}

static void test_last_probs(const char *bin_path, const char *json_path, int count) {
    char err[256];
    float obs[FICE_OBS_SIZE];
    float before[FICE_NUM_MACROS], after[FICE_NUM_MACROS];
    unsigned char mask_all[FICE_NUM_MACROS], mask_one[FICE_NUM_MACROS];
    unsigned int rng = 1;
    int action, i;

    write_weights(bin_path, count);
    write_sidecar(json_path, TEST_SPEC, fice_abi_version(), "argmax");
    FicePolicy *p = fice_policy_load(bin_path, err, (int)sizeof(err));
    assert(p != NULL);
    for (i = 0; i < FICE_OBS_SIZE; ++i) obs[i] = sinf((float)i * 0.031f);
    fice_action_mask_empty(mask_all);
    action = fice_policy_act(p, obs, mask_all, NULL);
    check_probs(p, mask_all, action, 1);
    fice_policy_last_probs(p, before);
    fice_policy_observe(p, obs, mask_all, NULL);
    fice_policy_last_probs(p, after);
    assert(memcmp(before, after, sizeof(before)) == 0);

    memset(mask_one, 0, sizeof(mask_one));
    mask_one[(action + 3) % FICE_NUM_ISSUABLE] = 1;
    fice_policy_reset(p);
    action = fice_policy_act(p, obs, mask_one, NULL);
    assert(mask_one[action] == 1);
    check_probs(p, mask_one, action, 1);
    fice_policy_free(p);

    write_sidecar(json_path, TEST_SPEC, fice_abi_version(), "sample");
    p = fice_policy_load(bin_path, err, (int)sizeof(err));
    assert(p != NULL);
    action = fice_policy_act(p, obs, mask_all, &rng);
    check_probs(p, mask_all, action, 0);
    fice_policy_free(p);
}

/* F7 Task 44. observe advances state and does not touch *rng. With argmax,
 * observe ×3 then act on the fourth observation matches act ×4, and the
 * distribution differs from acting on that fourth observation from a
 * reset state. */
static void fill_step_obs(float *obs, int step) {
    for (int i = 0; i < FICE_OBS_SIZE; ++i) {
        obs[i] = sinf((float)(step * FICE_OBS_SIZE + i) * 0.017f);
    }
}

static void test_observe(const char *bin_path, const char *json_path, int count) {
    char err[256];
    float obs[FICE_OBS_SIZE];
    unsigned char mask[FICE_NUM_MACROS];
    unsigned int rng = 0xA5A5A5A5u;
    unsigned int frozen;
    int from_observe, from_act, cold_act;

    write_weights(bin_path, count);
    write_sidecar(json_path, TEST_SPEC, fice_abi_version(), "argmax");
    FicePolicy *observed = fice_policy_load(bin_path, err, (int)sizeof(err));
    FicePolicy *acted = fice_policy_load(bin_path, err, (int)sizeof(err));
    FicePolicy *cold = fice_policy_load(bin_path, err, (int)sizeof(err));
    assert(observed != NULL && acted != NULL && cold != NULL);
    fice_policy_force_argmax(observed);
    fice_policy_force_argmax(acted);
    fice_policy_force_argmax(cold);
    fice_action_mask_empty(mask);
    frozen = rng;
    from_observe = from_act = cold_act = -1;
    for (int step = 0; step < 4; ++step) {
        fill_step_obs(obs, step);
        if (step < 3) {
            fice_policy_observe(observed, obs, mask, &rng);
            assert(rng == frozen);
            (void)fice_policy_act(acted, obs, mask, NULL);
        } else {
            from_observe = fice_policy_act(observed, obs, mask, NULL);
            from_act = fice_policy_act(acted, obs, mask, NULL);
            fice_policy_reset(cold);
            cold_act = fice_policy_act(cold, obs, mask, NULL);
        }
    }
    assert(from_observe == from_act);
    /* At width 728 this sin pattern's argmax can land on the same index
     * from a reset state and from three observes. The distribution still
     * moves, which is the recurrence the action used to show. */
    {
        float observed_probs[FICE_NUM_MACROS], cold_probs[FICE_NUM_MACROS];
        fice_policy_last_probs(observed, observed_probs);
        fice_policy_last_probs(cold, cold_probs);
        assert(memcmp(observed_probs, cold_probs, sizeof(observed_probs)) != 0);
    }
    assert(rng == frozen);
    fice_policy_free(observed);
    fice_policy_free(acted);
    fice_policy_free(cold);
}

/* prfeedback.md M1: the sidecar's "sample" mode draws from *rng, seeded and
 * reproducible -- never puffercpu.c's global, unseeded rand(). */
static void test_sampling(const char *bin_path, const char *json_path, int count) {
    char err[256];
    float obs[FICE_OBS_SIZE];
    unsigned char mask[FICE_NUM_MACROS];
    int actions[200];

    write_weights(bin_path, count);
    write_sidecar(json_path, TEST_SPEC, fice_abi_version(), "sample");
    FicePolicy *p = fice_policy_load(bin_path, err, (int)sizeof(err));
    assert(p != NULL);

    for (int i = 0; i < FICE_OBS_SIZE; ++i) obs[i] = sinf((float)i * 0.041f);
    fice_action_mask_empty(mask);

    {
        unsigned int rng_a = 42, rng_b = 42;
        int a, b;
        fice_policy_reset(p);
        a = fice_policy_act(p, obs, mask, &rng_a);
        fice_policy_reset(p);
        b = fice_policy_act(p, obs, mask, &rng_b);
        assert(a == b);  /* same seed, same starting state -> same draw */
    }

    for (int seed = 0; seed < 200; ++seed) {
        unsigned int rng = (unsigned int)seed;
        fice_policy_reset(p);
        actions[seed] = fice_policy_act(p, obs, mask, &rng);
        assert(actions[seed] >= 0 && actions[seed] < FICE_NUM_ISSUABLE);
        assert(mask[actions[seed]]);
    }
    assert(distinct_count(actions, 200) > 1);  /* varies -- the whole point of M1 */

    /* temperature 1.0 is the omitted field: the same seed draws the same actions. */
    {
        int again[200];
        FILE *out = fopen(json_path, "w");
        assert(out != NULL);
        fprintf(out,
            "{\n"
            "  \"obs_size\": %d,\n"
            "  \"hidden_size\": %d,\n"
            "  \"num_layers\": %d,\n"
            "  \"act_sizes\": [\n    %d\n  ],\n"
            "  \"obs_spec\": %d,\n"
            "  \"abi\": %d,\n"
            "  \"sampling\": \"sample\",\n"
            "  \"temperature\": 1.0,\n"
            "  \"run_id\": \"test\",\n"
            "  \"global_step\": 0,\n"
            "  \"commit\": \"test\"\n"
            "}\n",
            FICE_OBS_SIZE, TEST_HIDDEN, TEST_LAYERS, FICE_NUM_ISSUABLE,
            TEST_SPEC, fice_abi_version());
        fclose(out);
        fice_policy_free(p);
        p = fice_policy_load(bin_path, err, (int)sizeof(err));
        assert(p != NULL);
        for (int seed = 0; seed < 200; ++seed) {
            unsigned int rng = (unsigned int)seed;
            fice_policy_reset(p);
            again[seed] = fice_policy_act(p, obs, mask, &rng);
            assert(again[seed] == actions[seed]);
        }
    }

    fice_policy_free(p);
}

/* A v2 net reads FICE_OBS_V2_SIZE inputs. The same weights, fed a v3
 * observation whose tail differs from zero, must match the logits of
 * the v2 prefix. */
static void test_v2_prefix(void) {
    const char *bin_path = "build/tmp_policy_v2.bin";
    const char *json_path = "build/tmp_policy_v2.json";
    const int v2 = FICE_OBS_V2_SIZE;
    char err[256];
    int count = weight_count(v2, TEST_HIDDEN, TEST_LAYERS, FICE_NUM_ISSUABLE);
    float full[FICE_OBS_SIZE];
    float prefix[FICE_OBS_V2_SIZE];
    unsigned char mask[FICE_NUM_MACROS];
    float wide_probs[FICE_NUM_MACROS], narrow_probs[FICE_NUM_MACROS];
    int i, wide_action, narrow_action;
    FicePolicy *wide, *narrow;

    write_weights(bin_path, count);
    write_sidecar_at(json_path, v2, 2, fice_abi_version(), "argmax");
    err[0] = '\0';
    wide = fice_policy_load(bin_path, err, (int)sizeof(err));
    assert(wide != NULL);
    assert(fice_policy_obs_spec(wide) == 2);
    narrow = fice_policy_load(bin_path, err, (int)sizeof(err));
    assert(narrow != NULL);

    fice_action_mask_empty(mask);
    for (i = 0; i < v2; ++i) prefix[i] = full[i] = sinf((float)i * 0.013f);
    for (i = v2; i < FICE_OBS_SIZE; ++i) full[i] = 50.0f + (float)i;
    wide_action = fice_policy_act(wide, full, mask, NULL);
    narrow_action = fice_policy_act(narrow, prefix, mask, NULL);
    assert(wide_action == narrow_action);
    fice_policy_last_probs(wide, wide_probs);
    fice_policy_last_probs(narrow, narrow_probs);
    for (i = 0; i < FICE_NUM_ISSUABLE; ++i) assert(wide_probs[i] == narrow_probs[i]);
    fice_policy_free(wide);
    fice_policy_free(narrow);

    /* A v1 sidecar is refused, and so is a 230-wide one. */
    write_sidecar_at(json_path, v2, 1, fice_abi_version(), "argmax");
    err[0] = '\0';
    assert(fice_policy_load(bin_path, err, (int)sizeof(err)) == NULL);
    assert(err[0] != '\0');
    write_sidecar_at(json_path, 230, TEST_SPEC, fice_abi_version(), "argmax");
    err[0] = '\0';
    assert(fice_policy_load(bin_path, err, (int)sizeof(err)) == NULL);
    assert(strstr(err, "obs_size") != NULL);

    remove(bin_path);
    remove(json_path);
}

/* A v4 net reads FICE_OBS_V4_SIZE inputs. A tail filled with 50+i must
 * not move the logits. */
static void test_v4_prefix(void) {
    const char *bin_path = "build/tmp_policy_v4.bin";
    const char *json_path = "build/tmp_policy_v4.json";
    const int v4 = FICE_OBS_V4_SIZE;
    char err[256];
    int count = weight_count(v4, TEST_HIDDEN, TEST_LAYERS, FICE_NUM_ISSUABLE);
    float full[FICE_OBS_SIZE];
    float prefix[FICE_OBS_V4_SIZE];
    unsigned char mask[FICE_NUM_MACROS];
    float wide_probs[FICE_NUM_MACROS], narrow_probs[FICE_NUM_MACROS];
    int i, wide_action, narrow_action;
    FicePolicy *wide, *narrow;

    write_weights(bin_path, count);
    write_sidecar_at(json_path, v4, 4, fice_abi_version(), "argmax");
    err[0] = '\0';
    wide = fice_policy_load(bin_path, err, (int)sizeof(err));
    assert(wide != NULL);
    assert(fice_policy_obs_spec(wide) == 4);
    narrow = fice_policy_load(bin_path, err, (int)sizeof(err));
    assert(narrow != NULL);

    fice_action_mask_empty(mask);
    for (i = 0; i < v4; ++i) prefix[i] = full[i] = sinf((float)i * 0.013f);
    for (i = v4; i < FICE_OBS_SIZE; ++i) full[i] = 50.0f + (float)i;
    wide_action = fice_policy_act(wide, full, mask, NULL);
    narrow_action = fice_policy_act(narrow, prefix, mask, NULL);
    assert(wide_action == narrow_action);
    fice_policy_last_probs(wide, wide_probs);
    fice_policy_last_probs(narrow, narrow_probs);
    for (i = 0; i < FICE_NUM_ISSUABLE; ++i) assert(wide_probs[i] == narrow_probs[i]);
    fice_policy_free(wide);
    fice_policy_free(narrow);

    write_sidecar_at(json_path, v4, TEST_SPEC, fice_abi_version(), "argmax");
    err[0] = '\0';
    assert(fice_policy_load(bin_path, err, (int)sizeof(err)) == NULL);
    assert(strstr(err, "obs_size") != NULL);
    write_sidecar_at(json_path, fice_obs_size(), 4, fice_abi_version(), "argmax");
    err[0] = '\0';
    assert(fice_policy_load(bin_path, err, (int)sizeof(err)) == NULL);
    assert(strstr(err, "obs_spec") != NULL);

    remove(bin_path);
    remove(json_path);
}

/* A v3 net reads 264 inputs. The tail past that prefix must not move the logits. */
static void test_v3_prefix(void) {
    const char *bin_path = "build/tmp_policy_v3.bin";
    const char *json_path = "build/tmp_policy_v3.json";
    const int v3 = FICE_OBS_V3_SIZE;
    char err[256];
    int count = weight_count(v3, TEST_HIDDEN, TEST_LAYERS, FICE_NUM_ISSUABLE);
    float full[FICE_OBS_SIZE];
    float prefix[FICE_OBS_V3_SIZE];
    unsigned char mask[FICE_NUM_MACROS];
    float wide_probs[FICE_NUM_MACROS], narrow_probs[FICE_NUM_MACROS];
    int i, wide_action, narrow_action;
    FicePolicy *wide, *narrow;

    write_weights(bin_path, count);
    write_sidecar_at(json_path, v3, 3, fice_abi_version(), "argmax");
    err[0] = '\0';
    wide = fice_policy_load(bin_path, err, (int)sizeof(err));
    assert(wide != NULL);
    assert(fice_policy_obs_spec(wide) == 3);
    narrow = fice_policy_load(bin_path, err, (int)sizeof(err));
    assert(narrow != NULL);

    fice_action_mask_empty(mask);
    for (i = 0; i < v3; ++i) prefix[i] = full[i] = sinf((float)i * 0.013f);
    for (i = v3; i < FICE_OBS_SIZE; ++i) full[i] = 50.0f + (float)i;
    wide_action = fice_policy_act(wide, full, mask, NULL);
    narrow_action = fice_policy_act(narrow, prefix, mask, NULL);
    assert(wide_action == narrow_action);
    fice_policy_last_probs(wide, wide_probs);
    fice_policy_last_probs(narrow, narrow_probs);
    for (i = 0; i < FICE_NUM_ISSUABLE; ++i) assert(wide_probs[i] == narrow_probs[i]);
    fice_policy_free(wide);
    fice_policy_free(narrow);

    write_sidecar_at(json_path, v3, TEST_SPEC, fice_abi_version(), "argmax");
    err[0] = '\0';
    assert(fice_policy_load(bin_path, err, (int)sizeof(err)) == NULL);
    assert(strstr(err, "obs_size") != NULL);
    write_sidecar_at(json_path, fice_obs_size(), 3, fice_abi_version(), "argmax");
    err[0] = '\0';
    assert(fice_policy_load(bin_path, err, (int)sizeof(err)) == NULL);
    assert(strstr(err, "obs_spec") != NULL);

    remove(bin_path);
    remove(json_path);
}

/* Task 8.4. Independent of fice_policy.c: erf GELU, affine LayerNorm
 * (eps 1e-5, variance over H), then the same MinGRU and decoder the
 * linear net uses. The matmul is a plain dot, i from 0 to n-1. */
static float ref_gelu(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865476f));
}

static float ref_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static float ref_dot(const float *x, const float *w, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += x[i] * w[i];
    return s;
}

static const float *ref_take(const float *w, int n, int *idx) {
    const float *p = w + *idx;
    *idx += n;
    *idx = (*idx + 7) & ~7;
    return p;
}

static void ref_ln(float *y, const float *x, const float *gamma, const float *beta, int H) {
    float sum = 0.0f, var = 0.0f;
    for (int h = 0; h < H; ++h) sum += x[h];
    float mean = sum / (float)H;
    for (int h = 0; h < H; ++h) {
        float d = x[h] - mean;
        var += d * d;
    }
    float inv = 1.0f / sqrtf(var / (float)H + 1.0e-5f);
    for (int h = 0; h < H; ++h) {
        float xhat = (x[h] - mean) * inv;
        y[h] = xhat * gamma[h] + beta[h];
    }
}

static int mlp_weight_count(int input_dim, int hidden, int layers, int act_n) {
    int n = 0;
    n = align8(n + hidden * input_dim);
    n = align8(n + hidden * hidden);
    n = align8(n + hidden);
    n = align8(n + hidden);
    n = align8(n + (act_n + 1) * hidden);
    for (int l = 0; l < layers; ++l) n = align8(n + 3 * hidden * hidden);
    return n;
}

/* One step. state is (layers, H), updated in place. logits gets the
 * action head, not the fused value. */
static void ref_mlp_step(const float *w, int obs_n, int H, int layers,
                         const float *obs, float *state, float *logits) {
    assert(H <= 32 && layers <= 4);
    int idx = 0;
    const float *fc1 = ref_take(w, H * obs_n, &idx);
    const float *fc2 = ref_take(w, H * H, &idx);
    const float *ln_w = ref_take(w, H, &idx);
    const float *ln_b = ref_take(w, H, &idx);
    const float *dec = ref_take(w, (FICE_NUM_ISSUABLE + 1) * H, &idx);
    float h[32], pre[32];
    for (int o = 0; o < H; ++o) pre[o] = ref_gelu(ref_dot(obs, fc1 + o * obs_n, obs_n));
    for (int o = 0; o < H; ++o) h[o] = ref_dot(pre, fc2 + o * H, H);
    ref_ln(h, h, ln_w, ln_b, H);
    for (int l = 0; l < layers; ++l) {
        const float *proj = ref_take(w, 3 * H * H, &idx);
        float combined[96];
        float *sb = state + l * H;
        for (int o = 0; o < 3 * H; ++o) combined[o] = ref_dot(h, proj + o * H, H);
        for (int hh = 0; hh < H; ++hh) {
            float hidden = combined[hh];
            float gate = combined[H + hh];
            float hw = combined[2 * H + hh];
            float s = sb[hh];
            float gate_s = ref_sigmoid(gate);
            float h_tilde = (hidden >= 0.0f) ? hidden + 0.5f : ref_sigmoid(hidden);
            float mingru_out = s + gate_s * (h_tilde - s);
            float hw_s = ref_sigmoid(hw);
            pre[hh] = hw_s * mingru_out + (1.0f - hw_s) * h[hh];
            sb[hh] = mingru_out;
        }
        memcpy(h, pre, (size_t)H * sizeof(float));
    }
    for (int a = 0; a < FICE_NUM_ISSUABLE; ++a)
        logits[a] = ref_dot(h, dec + a * H, H);
}

static void write_mlp_sidecar(const char *path, int abi, const char *encoder) {
    FILE *f = fopen(path, "w");
    assert(f != NULL);
    fprintf(f,
        "{\n"
        "  \"obs_size\": %d,\n"
        "  \"hidden_size\": %d,\n"
        "  \"num_layers\": %d,\n"
        "  \"act_sizes\": [\n    %d\n  ],\n"
        "  \"obs_spec\": %d,\n"
        "  \"abi\": %d,\n"
        "  \"sampling\": \"argmax\",\n"
        "  \"encoder\": \"%s\"\n"
        "}\n",
        FICE_OBS_SIZE, TEST_HIDDEN, TEST_LAYERS, FICE_NUM_ISSUABLE,
        TEST_SPEC, abi, encoder);
    fclose(f);
}

static float *read_weights(const char *path, int count) {
    FILE *f = fopen(path, "rb");
    float *w = malloc((size_t)count * sizeof(float));
    assert(f != NULL && w != NULL);
    assert(fread(w, sizeof(float), (size_t)count, f) == (size_t)count);
    fclose(f);
    return w;
}

static void fill_obs(float *obs, int n, int step) {
    for (int i = 0; i < n; ++i)
        obs[i] = sinf((float)(i + 1) * (float)(step + 1) * 0.13f);
}

static float max_abs_diff(const float *a, const float *b, int n) {
    float m = 0.0f;
    for (int i = 0; i < n; ++i) {
        float d = fabsf(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

static void test_mlp(const char *bin_path, const char *json_path) {
    char err[256];
    int count = mlp_weight_count(FICE_OBS_SIZE, TEST_HIDDEN, TEST_LAYERS, FICE_NUM_ISSUABLE);
    float *weights;
    float state[TEST_LAYERS * TEST_HIDDEN];
    float obs[FICE_OBS_SIZE];
    float ref_logits[FICE_NUM_MACROS];
    float got[FICE_NUM_MACROS];
    float worst = 0.0f;
    FicePolicy *one;
    FicePolicy *batch;
    const float *rows[3];
    float obs_rows[3][FICE_OBS_SIZE];
    unsigned char mask[FICE_NUM_MACROS];

    /* The formula, not the implementation: gelu(1) is the erf value. */
    assert(ref_gelu(0.0f) == 0.0f);
    /* erf GELU, not the tanh approximation (0.841192). */
    assert(fabsf(ref_gelu(1.0f) - 0.8413447460685429f) < 1e-5f);

    memset(mask, 1, sizeof(mask));
    write_weights(bin_path, count);
    weights = read_weights(bin_path, count);

    write_mlp_sidecar(json_path, fice_abi_version(), "mlp");
    err[0] = '\0';
    assert(fice_policy_load(bin_path, err, (int)sizeof(err)) == NULL);
    assert(strstr(err, "mlp") != NULL);

    write_mlp_sidecar(json_path, FICE_ABI_MLP, "nope");
    err[0] = '\0';
    assert(fice_policy_load(bin_path, err, (int)sizeof(err)) == NULL);
    assert(strstr(err, "encoder") != NULL);

    write_mlp_sidecar(json_path, FICE_ABI_MLP, "mlp");
    err[0] = '\0';
    one = fice_policy_load(bin_path, err, (int)sizeof(err));
    assert(one != NULL);
    memset(state, 0, sizeof(state));
    for (int step = 0; step < 4; ++step) {
        float diff;
        fill_obs(obs, FICE_OBS_SIZE, step);
        ref_mlp_step(weights, FICE_OBS_SIZE, TEST_HIDDEN, TEST_LAYERS, obs, state, ref_logits);
        fice_policy_observe(one, obs, mask, NULL);
        fice_policy_row_logits(one, 0, got);
        diff = max_abs_diff(ref_logits, got, FICE_NUM_ISSUABLE);
        if (diff > worst) worst = diff;
    }
    /* float32 tolerance against the independent dot. The trainer CPU
     * matmul and this reference are the same sum; 1e-5 leaves room for
     * the libm erf/sqrt. */
    if (worst > 1e-5f) {
        fprintf(stderr, "mlp golden max abs logit diff %.3e\n", worst);
        assert(worst <= 1e-5f);
    }
    printf("test_policy: mlp golden max abs logit diff %.3e\n", worst);

    batch = fice_policy_load_batch(bin_path, 3, err, (int)sizeof(err));
    assert(batch != NULL);
    fice_policy_reset(one);
    for (int r = 0; r < 3; ++r) {
        fill_obs(obs_rows[r], FICE_OBS_SIZE, r + 10);
        rows[r] = obs_rows[r];
    }
    fice_policy_forward_rows(batch, rows, 3);
    for (int r = 0; r < 3; ++r) {
        float row_logits[FICE_NUM_MACROS];
        float one_logits[FICE_NUM_MACROS];
        float diff;
        fice_policy_reset(one);
        fice_policy_observe(one, obs_rows[r], mask, NULL);
        fice_policy_row_logits(one, 0, one_logits);
        fice_policy_row_logits(batch, r, row_logits);
        diff = max_abs_diff(one_logits, row_logits, FICE_NUM_ISSUABLE);
        if (diff > 1e-5f) {
            fprintf(stderr, "mlp batch row %d max abs logit diff %.3e\n", r, diff);
            assert(diff <= 1e-5f);
        }
    }

    fice_policy_free(one);
    fice_policy_free(batch);
    free(weights);

    /* An explicit linear encoder at the wire abi still loads, and a
     * missing encoder field is that same net. */
    write_weights(bin_path, weight_count(FICE_OBS_SIZE, TEST_HIDDEN, TEST_LAYERS, FICE_NUM_ISSUABLE));
    write_sidecar(json_path, TEST_SPEC, fice_abi_version(), "argmax");
    one = fice_policy_load(bin_path, err, (int)sizeof(err));
    assert(one != NULL);
    fill_obs(obs, FICE_OBS_SIZE, 0);
    fice_policy_observe(one, obs, mask, NULL);
    fice_policy_row_logits(one, 0, got);
    write_mlp_sidecar(json_path, fice_abi_version(), "linear");
    batch = fice_policy_load(bin_path, err, (int)sizeof(err));
    assert(batch != NULL);
    fice_policy_observe(batch, obs, mask, NULL);
    fice_policy_row_logits(batch, 0, ref_logits);
    assert(max_abs_diff(got, ref_logits, FICE_NUM_ISSUABLE) == 0.0f);
    fice_policy_free(one);
    fice_policy_free(batch);
    remove(bin_path);
    remove(json_path);
}

int main(void) {
    char err[256];
    int count = weight_count(FICE_OBS_SIZE, TEST_HIDDEN, TEST_LAYERS, FICE_NUM_ISSUABLE);

    write_weights(BIN_PATH, count);
    write_sidecar(JSON_PATH, TEST_SPEC, fice_abi_version(), "argmax");

    err[0] = '\0';
    FicePolicy *p = fice_policy_load(BIN_PATH, err, (int)sizeof(err));
    assert(p != NULL);
    assert(err[0] == '\0');
    assert(fice_policy_obs_spec(p) == TEST_SPEC);

    int first[TEST_STEPS], no_reset[TEST_STEPS], after_reset[TEST_STEPS];
    run_sequence(p, first);
    assert(distinct_count(first, TEST_STEPS) > 1);  /* not a "return 0" stub */

    /* No fice_policy_reset here: state carries over from `first`'s last
     * step, so a real recurrent layer must disagree with `first` somewhere. */
    run_sequence(p, no_reset);
    {
        int differs = 0;
        for (int i = 0; i < TEST_STEPS; ++i) if (first[i] != no_reset[i]) differs = 1;
        assert(differs);
    }

    fice_policy_reset(p);
    run_sequence(p, after_reset);
    for (int i = 0; i < TEST_STEPS; ++i) {
        assert(first[i] == after_reset[i]);
    }
    fice_policy_free(p);

    /* Task 8.1. save, act, act, load, act: the act after load matches the
     * first act's probabilities. The two acts in between move the state,
     * so a load that forgot the hidden state would not come back. */
    {
        float obs[FICE_OBS_SIZE];
        unsigned char mask[FICE_NUM_MACROS];
        float first_probs[FICE_NUM_MACROS], again[FICE_NUM_MACROS];
        void *saved;
        int i;
        write_sidecar(JSON_PATH, TEST_SPEC, fice_abi_version(), "argmax");
        p = fice_policy_load(BIN_PATH, err, (int)sizeof(err));
        assert(p != NULL);
        fice_action_mask_empty(mask);
        for (i = 0; i < FICE_OBS_SIZE; ++i) obs[i] = sinf((float)i * 0.013f);
        saved = malloc(fice_policy_state_size(p));
        assert(saved != NULL);
        fice_policy_state_save(p, saved);
        (void)fice_policy_act(p, obs, mask, NULL);
        fice_policy_last_probs(p, first_probs);
        for (i = 0; i < FICE_OBS_SIZE; ++i) obs[i] = cosf((float)i * 0.013f);
        (void)fice_policy_act(p, obs, mask, NULL);
        for (i = 0; i < FICE_OBS_SIZE; ++i) obs[i] = sinf((float)i * 0.013f);
        fice_policy_state_load(p, saved);
        (void)fice_policy_act(p, obs, mask, NULL);
        fice_policy_last_probs(p, again);
        for (i = 0; i < FICE_NUM_ISSUABLE; ++i) assert(again[i] == first_probs[i]);
        free(saved);
        fice_policy_free(p);
    }

    /* Spec 2 at the current width is not the accepted v2 pair, so it
     * still names obs_spec. Width FICE_OBS_V2_SIZE at the current spec still names
     * obs_size. The pair that loads is test_v2_prefix. */
    write_sidecar_at(JSON_PATH, FICE_OBS_SIZE, 2, fice_abi_version(), "argmax");
    err[0] = '\0';
    assert(fice_policy_load(BIN_PATH, err, (int)sizeof(err)) == NULL);
    assert(strstr(err, "obs_spec") != NULL);
    write_sidecar_at(JSON_PATH, FICE_OBS_V2_SIZE, TEST_SPEC, fice_abi_version(), "argmax");
    err[0] = '\0';
    assert(fice_policy_load(BIN_PATH, err, (int)sizeof(err)) == NULL);
    assert(strstr(err, "obs_size") != NULL);

    /* Refuses a bumped obs_spec. */
    write_sidecar(JSON_PATH, TEST_SPEC + 1, fice_abi_version(), "argmax");
    err[0] = '\0';
    assert(fice_policy_load(BIN_PATH, err, (int)sizeof(err)) == NULL);
    assert(err[0] != '\0');

    /* Refuses a bumped abi. */
    write_sidecar(JSON_PATH, TEST_SPEC, fice_abi_version() + 1, "argmax");
    err[0] = '\0';
    assert(fice_policy_load(BIN_PATH, err, (int)sizeof(err)) == NULL);
    assert(err[0] != '\0');

    /* Refuses an unsupported sampling mode ("sample" and "argmax" are the
     * only two -- see test_sampling below for the "sample" positive case). */
    write_sidecar(JSON_PATH, TEST_SPEC, fice_abi_version(), "top_k");
    err[0] = '\0';
    assert(fice_policy_load(BIN_PATH, err, (int)sizeof(err)) == NULL);
    assert(err[0] != '\0');

    /* temperature <= 0 or non-finite is the same refusal as a bad sampling. */
    {
        const char *bad_temps[] = {"0", "-1", "nan", NULL};
        for (int i = 0; bad_temps[i] != NULL; ++i) {
            FILE *out = fopen(JSON_PATH, "w");
            assert(out != NULL);
            fprintf(out,
                "{\n  \"obs_size\": %d,\n  \"hidden_size\": %d,\n  \"num_layers\": %d,\n"
                "  \"act_sizes\": [\n    %d\n  ],\n  \"obs_spec\": %d,\n  \"abi\": %d,\n"
                "  \"sampling\": \"sample\",\n  \"temperature\": %s\n}\n",
                FICE_OBS_SIZE, TEST_HIDDEN, TEST_LAYERS, FICE_NUM_ISSUABLE,
                TEST_SPEC, fice_abi_version(), bad_temps[i]);
            fclose(out);
            err[0] = '\0';
            assert(fice_policy_load(BIN_PATH, err, (int)sizeof(err)) == NULL);
            assert(strstr(err, "temperature") != NULL);
        }
    }

    /* Refuses a missing sidecar. */
    assert(remove(JSON_PATH) == 0);
    err[0] = '\0';
    assert(fice_policy_load(BIN_PATH, err, (int)sizeof(err)) == NULL);
    assert(err[0] != '\0');

    /* Refuses a weight-count mismatch (a truncated .bin against a
     * sidecar declaring the full architecture). */
    write_sidecar(JSON_PATH, TEST_SPEC, fice_abi_version(), "argmax");
    write_weights(BIN_PATH, count - 8);
    err[0] = '\0';
    assert(fice_policy_load(BIN_PATH, err, (int)sizeof(err)) == NULL);
    assert(err[0] != '\0');

    remove(BIN_PATH);
    remove(JSON_PATH);

    test_v2_prefix();
    test_v3_prefix();
    test_v4_prefix();
    test_restrictive_mask(BIN_PATH, JSON_PATH, count);
    test_last_probs(BIN_PATH, JSON_PATH, count);
    test_sampling(BIN_PATH, JSON_PATH, count);
    test_observe(BIN_PATH, JSON_PATH, count);
    remove(BIN_PATH);
    remove(JSON_PATH);

    test_mlp(BIN_PATH, JSON_PATH);

    printf("test_policy: OK\n");
    return 0;
}
