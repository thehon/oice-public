/* 18.2b. The host replay of train.norm_adv's kernel (engine/fice_v2_ppo_impl.h) against a double-precision reference:
 * kept rows only, forced and draining rows written 0 and never read, constant, singleton and empty batches safe, and
 * the minibatch count. `test_v2_ppo --stdin` reads "n" then n lines "adv forced drain" and prints the normalized rows
 * and the raw std, for tools/test_v2_ppo.py to compare with its own reference. */
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../fice_v2_ppo_impl.h"

static unsigned lcg(unsigned *s) { *s = *s * 1664525u + 1013904223u; return *s >> 8; }
static float uni(unsigned *s) { return (float)(lcg(s) & 0xffff) / 65536.0f; }

/* The ticket's formula, in double, with the unbiased variance. */
static int reference(const float *adv, const float *forced, const float *drain, int n, double *out, double *raw_std)
{
    double sum = 0.0, ss = 0.0;
    int count = 0, i;
    for (i = 0; i < n; ++i) {
        out[i] = adv[i];
        if (fice_v2_row_kept(forced, drain, i)) { sum += adv[i]; count++; }
    }
    *raw_std = 0.0;
    if (count < 2) return count;
    sum /= count;
    for (i = 0; i < n; ++i)
        if (fice_v2_row_kept(forced, drain, i)) ss += ((double)adv[i] - sum) * ((double)adv[i] - sum);
    ss /= (count - 1);
    *raw_std = sqrt(ss);
    for (i = 0; i < n; ++i)
        out[i] = fice_v2_row_kept(forced, drain, i) ? ((double)adv[i] - sum) / sqrt(ss + 1e-8) : 0.0;
    return count;
}

static int run_case(int n, float forced_share, float drain_share, int use_forced, int use_drain, unsigned seed,
                    float scale, float shift)
{
    float *adv = malloc(sizeof(float) * (size_t)n), *forced = malloc(sizeof(float) * (size_t)n),
          *drain = malloc(sizeof(float) * (size_t)n), *copy = malloc(sizeof(float) * (size_t)n);
    double *want = malloc(sizeof(double) * (size_t)n), want_std, worst = 0.0;
    float raw = 0.0f;
    unsigned s = seed;
    int i, count, got;
    for (i = 0; i < n; ++i) {
        adv[i] = shift + scale * (uni(&s) - 0.5f);
        forced[i] = uni(&s) < forced_share ? 1.0f : 0.0f;
        drain[i] = uni(&s) < drain_share ? 1.0f : 0.0f;
        copy[i] = adv[i];
    }
    count = reference(adv, use_forced ? forced : NULL, use_drain ? drain : NULL, n, want, &want_std);
    got = fice_v2_adv_norm_host(copy, use_forced ? forced : NULL, use_drain ? drain : NULL, n, &raw);
    assert(got == count);
    for (i = 0; i < n; ++i) {
        double d = fabs((double)copy[i] - want[i]);
        if (d > worst) worst = d;
        assert(isfinite(copy[i]));
    }
    assert(worst < 2e-4);
    assert(fabs((double)raw - want_std) <= 1e-4 * (1.0 + want_std));
    free(adv); free(forced); free(drain); free(copy); free(want);
    return count;
}

static void test_matches_reference(void)
{
    static const int sizes[] = {2, 3, 63, 255, 256, 257, 511, 1000, 4096, 16384};
    unsigned i;
    for (i = 0; i < sizeof sizes / sizeof sizes[0]; ++i) {
        int n = sizes[i];
        run_case(n, 0.0f, 0.0f, 0, 0, 100 + i, 2.0f, 0.0f);          /* every row */
        run_case(n, 0.5f, 0.0f, 1, 0, 200 + i, 2.0f, 0.0f);          /* half forced */
        run_case(n, 0.0f, 0.3f, 0, 1, 300 + i, 2.0f, 0.0f);          /* draining only */
        run_case(n, 0.4f, 0.4f, 1, 1, 400 + i, 40.0f, 7.0f);         /* both, off-centre, wide */
        run_case(n, 0.1f, 0.2f, 1, 1, 500 + i, 0.02f, -3.0f);        /* both, narrow, far from zero */
    }
}

static void test_masked_rows_are_never_read(void)
{
    enum { N = 1000 };
    float adv[N], a2[N], forced[N], drain[N];
    unsigned s = 9;
    int i;
    for (i = 0; i < N; ++i) {
        adv[i] = uni(&s) - 0.5f;
        forced[i] = (i % 5) == 0 ? 1.0f : 0.0f;
        drain[i] = (i % 7) == 1 ? 1.0f : 0.0f;
        a2[i] = adv[i];
    }
    for (i = 0; i < N; ++i)   /* garbage, NaN and infinity on every masked row */
        if (forced[i] != 0.0f || drain[i] != 0.0f) a2[i] = (i % 3) == 0 ? NAN : ((i % 3) == 1 ? INFINITY : 1e30f);
    fice_v2_adv_norm_host(adv, forced, drain, N, NULL);
    fice_v2_adv_norm_host(a2, forced, drain, N, NULL);
    for (i = 0; i < N; ++i) {
        if (forced[i] != 0.0f || drain[i] != 0.0f) assert(adv[i] == 0.0f && a2[i] == 0.0f);
        else assert(adv[i] == a2[i]);   /* bit-identical: the masked rows contributed nothing */
    }
}

static void test_degenerate_batches(void)
{
    float adv[8] = {3, 3, 3, 3, 3, 3, 3, 3}, orig[8], forced[8] = {0}, drain[8] = {0};
    int i;
    float raw = -1.0f;
    /* constant: finite, near zero (the variance floor keeps the divisor at 1e-4) */
    fice_v2_adv_norm_host(adv, NULL, NULL, 8, &raw);
    for (i = 0; i < 8; ++i) assert(isfinite(adv[i]) && fabsf(adv[i]) < 0.1f);
    assert(raw == 0.0f);
    /* one kept row: unchanged */
    for (i = 0; i < 8; ++i) { adv[i] = (float)(i + 1); orig[i] = adv[i]; forced[i] = i == 4 ? 0.0f : 1.0f; }
    assert(fice_v2_adv_norm_host(adv, forced, NULL, 8, &raw) == 1);
    assert(memcmp(adv, orig, sizeof adv) == 0 && raw == 0.0f);
    /* no kept row, all forced / all draining / both */
    for (i = 0; i < 8; ++i) { forced[i] = 1.0f; drain[i] = 0.0f; }
    assert(fice_v2_adv_norm_host(adv, forced, NULL, 8, &raw) == 0);
    assert(memcmp(adv, orig, sizeof adv) == 0);
    for (i = 0; i < 8; ++i) { forced[i] = 0.0f; drain[i] = 1.0f; }
    assert(fice_v2_adv_norm_host(adv, forced, drain, 8, &raw) == 0);
    assert(memcmp(adv, orig, sizeof adv) == 0);
    /* a forced row that is also draining counts once and is excluded */
    for (i = 0; i < 8; ++i) { forced[i] = i < 4 ? 1.0f : 0.0f; drain[i] = i < 6 ? 1.0f : 0.0f; }
    assert(fice_v2_adv_norm_host(adv, forced, drain, 8, &raw) == 2);
    assert(adv[0] == 0.0f && adv[5] == 0.0f);
    /* two kept rows normalize to -x, +x with x = 1/sqrt(2) (unbiased) */
    assert(fabsf(adv[6] + 0.70710678f) < 1e-4f && fabsf(adv[7] - 0.70710678f) < 1e-4f);
    /* zero rows */
    assert(fice_v2_adv_norm_host(adv, NULL, NULL, 0, &raw) == 0);
}

static void test_statistics_after_normalizing(void)
{
    enum { N = 4096 };
    static float adv[N], forced[N], drain[N];
    double sum = 0.0, ss = 0.0;
    unsigned s = 31;
    int i, kept;
    for (i = 0; i < N; ++i) {
        adv[i] = 5.0f * uni(&s) + 2.0f;
        forced[i] = uni(&s) < 0.5f ? 1.0f : 0.0f;
        drain[i] = uni(&s) < 0.25f ? 1.0f : 0.0f;
    }
    kept = fice_v2_adv_norm_host(adv, forced, drain, N, NULL);
    for (i = 0; i < N; ++i) if (fice_v2_row_kept(forced, drain, i)) sum += adv[i];
    sum /= kept;
    for (i = 0; i < N; ++i)
        if (fice_v2_row_kept(forced, drain, i)) ss += ((double)adv[i] - sum) * ((double)adv[i] - sum);
    ss /= (kept - 1);
    assert(fabs(sum) < 1e-4);
    assert(fabs(ss - 1.0) < 1e-4);   /* var 1 up to the epsilon in the divisor */
}

static void test_minibatch_plan(void)
{
    int exact = -1;
    /* replay_ratio 2.0 over 1,048,576 rows in 16,384-row minibatches: 128 minibatches, half of which are opponent-only
     * under learner_rows_only, so a learner epoch is 64 optimizer steps */
    assert(fice_v2_minibatch_total(2.0f, 1048576, 16384, &exact) == 128 && exact == 1);
    assert(fice_v2_minibatch_total(1.0f, 524288, 32768, &exact) == 16 && exact == 1);
    assert(fice_v2_minibatch_total(1.5f, 1000, 400, &exact) == 3 && exact == 0);
    assert(fice_v2_minibatch_total(2.0f, 8192 * 64, 32768, NULL) == 32);
}

static int from_stdin(void)
{
    int n, i;
    float *adv, *forced, *drain, raw = 0.0f;
    if (scanf("%d", &n) != 1 || n < 0) return 2;
    adv = malloc(sizeof(float) * (size_t)(n + 1));
    forced = malloc(sizeof(float) * (size_t)(n + 1));
    drain = malloc(sizeof(float) * (size_t)(n + 1));
    for (i = 0; i < n; ++i)
        if (scanf("%f %f %f", &adv[i], &forced[i], &drain[i]) != 3) return 2;
    i = fice_v2_adv_norm_host(adv, forced, drain, n, &raw);
    printf("%d %.9g\n", i, (double)raw);
    for (i = 0; i < n; ++i) printf("%.9g\n", (double)adv[i]);
    free(adv); free(forced); free(drain);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "--stdin") == 0) return from_stdin();
    test_matches_reference();
    test_masked_rows_are_never_read();
    test_degenerate_batches();
    test_statistics_after_normalizing();
    test_minibatch_plan();
    printf("test_v2_ppo OK\n");
    return 0;
}
