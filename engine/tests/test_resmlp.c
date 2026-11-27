/* 18.2c2. FICE_ABI_RESMLP on the CPU (eval/research/18.2/DESIGN_RESMLP.md sections 1, 2 and 8).
 *
 *   test_resmlp                       the self tests: weight counts, every sidecar refusal, observe as a no-op,
 * state size and
 *                                     round trip, the zero value row, a batch against single rows, an abi-6 refusal
 * by the
 *                                     legacy rules
 *   test_resmlp --eval W.bin          reads "N", then N rows of obs_size floats and 46 mask ints from stdin; prints,
 * per row,
 *                                     "argmax", 46 logits, the value and 46 probabilities
 * (tools/test_resmlp_cpu.py's reference)
 *   test_resmlp --load W.bin          prints "ok" or the loader's message (exit 1)
 *   test_resmlp --bench W.bin         1,000 single-row forwards, prints the mean and p99 in ms
 */
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "fice.h"
#include "fice_policy.h"

static int align8(int n) { return (n + 7) & ~7; }

/* Restated here, apart from the loader's own, so the pinned numbers do not test the loader against itself. */
static int count_resmlp(int obs, int H, int L)
{
    int n = 0, l;
    n = align8(n + H * obs); n = align8(n + H * H); n = align8(n + H); n = align8(n + H);
    n = align8(n + 47 * H);
    for (l = 0; l < L; ++l) { n = align8(n + H); n = align8(n + H); n = align8(n + H * H); n = align8(n + H * H); }
    n = align8(n + H); n = align8(n + H);
    return n;
}

static unsigned lcg(unsigned *s) { *s = *s * 1664525u + 1013904223u; return *s >> 8; }
static float uni(unsigned *s) { return (float)(lcg(s) & 0xffff) / 65536.0f - 0.5f; }

typedef struct {
    int abi, obs_spec, obs_size, hidden, layers, act;
    const char *arch, *encoder, *value_row, *hold;
    int floats;        /* file length; -1 is the count the sidecar implies */
    int zero_value;    /* decoder row 46 all zero */
} Spec;

static Spec good(void)
{
    Spec s = {FICE_ABI_RESMLP, 9, 752, 8, 2, 46, "resmlp", NULL, "fused", NULL, -1, 0};
    return s;
}

static const char *BIN = "build/tmp_resmlp_test.bin";
static const char *JSON = "build/tmp_resmlp_test.json";

static void write_files(const Spec *s)
{
    int hid = s->hidden > 0 ? s->hidden : 8, lay = s->layers > 0 ? s->layers : 1;
    int n = s->floats >= 0 ? s->floats : count_resmlp(s->obs_size, hid, lay);
    float *w = calloc((size_t)n + 8, sizeof(float));
    unsigned seed = 7;
    FILE *f;
    int i;
    assert(w != NULL);
    for (i = 0; i < n; ++i) w[i] = 0.2f * uni(&seed);
    if (s->zero_value && s->hidden > 0) {
        int off = align8(s->hidden * s->obs_size);
        off = align8(off + s->hidden * s->hidden);
        off = align8(off + s->hidden);
        off = align8(off + s->hidden);
        if (off + 47 * s->hidden <= n) memset(w + off + 46 * s->hidden, 0, (size_t)s->hidden * sizeof(float));
    }
    f = fopen(BIN, "wb");
    assert(f != NULL);
    fwrite(w, sizeof(float), (size_t)n, f);
    fclose(f);
    free(w);
    f = fopen(JSON, "w");
    assert(f != NULL);
    fprintf(f, "{\"abi\": %d, ", s->abi);
    if (s->arch) fprintf(f, "\"arch\": \"%s\", ", s->arch);
    if (s->encoder) fprintf(f, "\"encoder\": \"%s\", ", s->encoder);
    fprintf(f, "\"obs_size\": %d, \"obs_spec\": %d, \"hidden_size\": %d, \"num_layers\": %d, \"act_sizes\": [%d], ",
            s->obs_size, s->obs_spec, s->hidden, s->layers, s->act);
    if (s->hold) fprintf(f, "\"hold_actions\": %s, ", s->hold);
    if (s->value_row) fprintf(f, "\"value_row\": \"%s\", ", s->value_row);
    fprintf(f, "\"cadence_mode\": \"cc\", \"use_live_control\": true, \"sampling\": \"argmax\", "
               "\"priv_critic\": 1, \"priv_critic_legal_only\": 0, \"aux_pred_coef\": 0.1}\n");
    fclose(f);
}

/* 1 when the loader refuses (and the message contains want), 0 when it loads. */
static int refused(const Spec *s, const char *want)
{
    char err[512] = "";
    FicePolicy *p;
    write_files(s);
    p = fice_policy_load(BIN, err, (int)sizeof err);
    if (p != NULL) { fice_policy_free(p); return 0; }
    if (want != NULL && strstr(err, want) == NULL) {
        fprintf(stderr, "refusal message %s lacks '%s'\n", err, want);
        exit(1);
    }
    return 1;
}

static void test_counts(void)
{
    assert(fice_resmlp_weight_count(752, 512, 4) == 2774528);
    assert(count_resmlp(752, 512, 4) == 2774528);
    assert(fice_resmlp_weight_count(264, 256, 1) == 277760);
    assert(count_resmlp(264, 256, 1) == 277760);
    assert(fice_resmlp_weight_count(752, 8, 2) == count_resmlp(752, 8, 2));
    assert(fice_resmlp_weight_count(752, 24, 3) == count_resmlp(752, 24, 3));
    assert(FICE_ABI_RESMLP == 6);
}

static void test_refusals(void)
{
    Spec s = good();
    assert(!refused(&s, NULL));
    s = good(); s.abi = FICE_ABI_HOLD_MLP; assert(refused(&s, "abi"));
    s = good(); s.abi = 7; assert(refused(&s, "abi"));
    /* abi 6 with no arch is a legacy sidecar: the legacy rules (2, 3, 4, 5) refuse it */
    s = good(); s.arch = NULL; assert(refused(&s, "abi"));
    s = good(); s.arch = NULL; s.encoder = "mlp"; assert(refused(&s, "abi"));
    s = good(); s.arch = "transformer"; assert(refused(&s, "arch"));
    s = good(); s.encoder = "mlp"; assert(refused(&s, "encoder"));
    s = good(); s.encoder = "linear"; assert(refused(&s, "encoder"));
    s = good(); s.act = 42; assert(refused(&s, "act_sizes"));
    s = good(); s.hold = "true"; assert(refused(&s, "hold_actions"));
    s = good(); s.hold = "false"; assert(!refused(&s, NULL));
    s = good(); s.obs_spec = 8; s.obs_size = fice_obs_width(8); assert(refused(&s, "obs_spec"));
    s = good(); s.obs_spec = 3; s.obs_size = fice_obs_width(3); assert(refused(&s, "obs_spec"));
    s = good(); s.obs_size = 751; assert(refused(&s, "obs_size"));
    s = good(); s.hidden = 12; assert(refused(&s, "hidden_size"));
    s = good(); s.hidden = 0; s.floats = 64; assert(refused(&s, "hidden_size"));
    s = good(); s.layers = 0; s.floats = 64; assert(refused(&s, "num_layers"));
    s = good(); s.layers = 17; assert(refused(&s, "num_layers"));
    s = good(); s.layers = 16; assert(!refused(&s, NULL));
    s = good(); s.value_row = NULL; assert(refused(&s, "value_row"));
    s = good(); s.value_row = "learned"; assert(refused(&s, "value_row"));
    s = good(); s.value_row = "zero"; s.zero_value = 1; assert(!refused(&s, NULL));
    s = good(); s.floats = count_resmlp(752, 8, 2) - 1; assert(refused(&s, "floats"));
    s = good(); s.floats = count_resmlp(752, 8, 2) + 1; assert(refused(&s, "floats"));
    s = good(); s.floats = count_resmlp(752, 8, 2) - 8; assert(refused(&s, "floats"));
}

static void fill_obs(float *obs, int n, unsigned *seed)
{
    int i;
    for (i = 0; i < n; ++i) obs[i] = 0.5f + uni(seed);
}

static void test_observe_state_value_batch(void)
{
    Spec s = good();
    char err[512];
    float obs[752], obs2[752], l0[46], l1[46], l2[46], probs[46], probs2[46];
    unsigned char mask[46];
    unsigned rng = 1, seed = 5;
    FicePolicy *p, *b;
    char *buf;
    size_t sz;
    int a0, a1, i;
    s.value_row = "zero"; s.zero_value = 1;
    write_files(&s);
    p = fice_policy_load(BIN, err, (int)sizeof err);
    assert(p != NULL);
    memset(mask, 1, sizeof mask);
    fill_obs(obs, 752, &seed);
    fill_obs(obs2, 752, &seed);

    /* act runs one forward; observe runs none and changes nothing */
    assert(fice_policy_forward_count(p) == 0);
    a0 = fice_policy_act(p, obs, mask, &rng);
    assert(fice_policy_forward_count(p) == 1);
    fice_policy_last_logits(p, l0);
    fice_policy_last_probs(p, probs);
    fice_policy_observe(p, obs2, mask, &rng);
    fice_policy_observe(p, obs2, mask, &rng);
    assert(fice_policy_forward_count(p) == 1);
    fice_policy_last_logits(p, l1);
    assert(memcmp(l0, l1, sizeof l0) == 0);
    fice_policy_reset(p);   /* a clean no-op */
    fice_policy_last_logits(p, l1);
    assert(memcmp(l0, l1, sizeof l0) == 0);
    assert(fice_policy_forward_count(p) == 1);

    /* the same act after observe is the same forward: nothing recurrent leaked in */
    a1 = fice_policy_act(p, obs, mask, &rng);
    fice_policy_last_logits(p, l2);
    assert(a0 == a1 && memcmp(l0, l2, sizeof l0) == 0);

    /* the value row is zero in the file, so the value read is exactly 0 */
    assert(fice_policy_last_value(p) == 0.0f);

    /* state_size is the saved probabilities only (42 floats, no recurrent bytes) */
    assert(fice_policy_state_size(p) == (size_t)FICE_NUM_ISSUABLE * sizeof(float));
    sz = fice_policy_state_size(p);
    buf = malloc(sz);
    assert(buf != NULL);
    fice_policy_act(p, obs, mask, &rng);
    fice_policy_last_probs(p, probs);
    fice_policy_state_save(p, buf);
    fice_policy_act(p, obs2, mask, &rng);
    fice_policy_last_probs(p, probs2);
    assert(memcmp(probs, probs2, sizeof probs) != 0);
    fice_policy_state_load(p, buf);
    fice_policy_last_probs(p, probs2);
    assert(memcmp(probs, probs2, FICE_NUM_ISSUABLE * sizeof(float)) == 0);
    free(buf);

    /* a batch of three rows equals three single forwards, bit for bit */
    b = fice_policy_load_batch(BIN, 3, err, (int)sizeof err);
    assert(b != NULL);
    {
        float rows[3][752];
        const float *ptrs[3];
        float want[3][46], got[46];
        for (i = 0; i < 3; ++i) {
            fill_obs(rows[i], 752, &seed);
            ptrs[i] = rows[i];
            fice_policy_act(p, rows[i], mask, &rng);
            fice_policy_last_logits(p, want[i]);
        }
        fice_policy_forward_rows(b, ptrs, 3);
        assert(fice_policy_forward_count(b) == 3);
        for (i = 0; i < 3; ++i) {
            fice_policy_row_logits(b, i, got);
            assert(memcmp(got, want[i], sizeof got) == 0);
        }
        /* a NULL row is skipped, not run */
        ptrs[1] = NULL;
        fice_policy_forward_rows(b, ptrs, 3);
        assert(fice_policy_forward_count(b) == 5);
        /* row state is the probabilities only, and round-trips */
        {
            float saved[FICE_NUM_ISSUABLE], again[FICE_NUM_ISSUABLE];
            fice_policy_row_act(b, 0, mask, &rng);
            fice_policy_row_state_save(b, 0, saved);
            fice_policy_row_act(b, 2, mask, &rng);
            fice_policy_row_state_load(b, 2, saved);
            fice_policy_row_state_save(b, 2, again);
            assert(memcmp(saved, again, sizeof saved) == 0);
            fice_policy_row_reset(b, 0);   /* a no-op */
        }
    }
    fice_policy_free(b);
    assert(fice_policy_private_bytes(p) > 0);
    fice_policy_free(p);
}

/* A loader from before 18.2c2 checked abi against 2, 3, 4 and 5. Restated, it refuses 6. */
static void test_the_old_abi_table_refuses_six(void)
{
    static const int old_table[4] = {FICE_ABI_VERSION, FICE_ABI_MLP, FICE_ABI_HOLD, FICE_ABI_HOLD_MLP};
    int i, found = 0;
    for (i = 0; i < 4; ++i) found |= old_table[i] == FICE_ABI_RESMLP;
    assert(!found);
    assert(FICE_ABI_RESMLP == FICE_ABI_HOLD_MLP + 1);
}

static int do_load(const char *path)
{
    char err[512] = "";
    FicePolicy *p = fice_policy_load(path, err, (int)sizeof err);
    if (p == NULL) { printf("%s\n", err); return 1; }
    printf("ok\n");
    fice_policy_free(p);
    return 0;
}

static int do_eval(const char *path)
{
    char err[512] = "";
    FicePolicy *p = fice_policy_load(path, err, (int)sizeof err);
    int n, r, i, obs_size;
    float *obs;
    unsigned rng = 1;
    if (p == NULL) { fprintf(stderr, "%s\n", err); return 1; }
    obs_size = fice_obs_width(9);
    obs = malloc((size_t)obs_size * sizeof(float));
    if (scanf("%d", &n) != 1) return 2;
    for (r = 0; r < n; ++r) {
        unsigned char mask[46];
        float logits[46], probs[46];
        int act;
        for (i = 0; i < obs_size; ++i) if (scanf("%f", &obs[i]) != 1) return 2;
        for (i = 0; i < 46; ++i) { int m; if (scanf("%d", &m) != 1) return 2; mask[i] = (unsigned char)m; }
        act = fice_policy_act(p, obs, mask, &rng);
        fice_policy_last_logits(p, logits);
        fice_policy_last_probs(p, probs);
        printf("%d", act);
        for (i = 0; i < 46; ++i) printf(" %.9g", (double)logits[i]);
        printf(" %.9g", (double)fice_policy_last_value(p));
        for (i = 0; i < 46; ++i) printf(" %.9g", (double)probs[i]);
        printf("\n");
    }
    free(obs);
    fice_policy_free(p);
    return 0;
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : (x > y);
}

static int do_bench(const char *path)
{
    char err[512] = "";
    FicePolicy *p = fice_policy_load(path, err, (int)sizeof err);
    enum { N = 1000 };
    static double ms[N];
    float obs[752];
    unsigned char mask[46];
    unsigned rng = 1, seed = 11;
    double sum = 0.0;
    int i;
    if (p == NULL) { fprintf(stderr, "%s\n", err); return 1; }
    memset(mask, 1, sizeof mask);
    fill_obs(obs, 752, &seed);
    for (i = 0; i < 20; ++i) fice_policy_act(p, obs, mask, &rng);   /* warm the weights */
    for (i = 0; i < N; ++i) {
        struct timespec a, b;
        obs[i % 752] += 0.001f;
        clock_gettime(CLOCK_MONOTONIC, &a);
        fice_policy_act(p, obs, mask, &rng);
        clock_gettime(CLOCK_MONOTONIC, &b);
        ms[i] = (double)(b.tv_sec - a.tv_sec) * 1e3 + (double)(b.tv_nsec - a.tv_nsec) / 1e6;
        sum += ms[i];
    }
    qsort(ms, N, sizeof ms[0], cmp_double);
    printf("resmlp single-row forward over %d calls: mean %.3f ms, p50 %.3f ms, p99 %.3f ms, max %.3f ms\n",
           N, sum / N, ms[N / 2], ms[(N * 99) / 100], ms[N - 1]);
    fice_policy_free(p);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc == 3 && strcmp(argv[1], "--eval") == 0) return do_eval(argv[2]);
    if (argc == 3 && strcmp(argv[1], "--load") == 0) return do_load(argv[2]);
    if (argc == 3 && strcmp(argv[1], "--bench") == 0) return do_bench(argv[2]);
    test_counts();
    test_refusals();
    test_observe_state_value_batch();
    test_the_old_abi_table_refuses_six();
    printf("test_resmlp OK\n");
    return 0;
}
