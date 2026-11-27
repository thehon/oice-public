/* 17.7a. Prints the anchor arithmetic on fixed logits so tools/test_anchor.py can compare it with a NumPy reference.
 * One line per case: "case <name> q <n floats> kl <float> grad <n floats>". The learner's logp is the masked
 * log-softmax of its own logits. Also checks the coefficient line. Exit 1 on a self-check failure. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../fice_anchor_impl.h"

#define N 46

static void masked_logsoftmax(const float *z, const float *legal, int n, float *logp) {
    float p[N];
    int j;
    fice_anchor_softmax(z, legal, n, p);
    for (j = 0; j < n; ++j) logp[j] = p[j] > 0.0f ? logf(p[j]) : -1.0e4f;
}

static void one(const char *name, const float *a, const float *l, const float *legal, int n) {
    float q[N], logp[N], kl = 0.0f, sq = 0.0f;
    int j;
    fice_anchor_softmax(a, legal, n, q);
    masked_logsoftmax(l, legal, n, logp);
    printf("case %s q", name);
    for (j = 0; j < n; ++j) {
        printf(" %.9g", q[j]);
        sq += q[j];
        kl += fice_anchor_kl_term(logp[j], q[j]);
    }
    printf(" kl %.9g grad", kl);
    for (j = 0; j < n; ++j) printf(" %.9g", fice_anchor_grad_term(logp[j], q[j]));
    printf("\n");
    if (sq > 0.0f && (sq < 0.999999f || sq > 1.000001f)) {
        fprintf(stderr, "%s: q sums to %g\n", name, sq);
        exit(1);
    }
}

int main(void) {
    float a[N], l[N], legal[N];
    int j;
    for (j = 0; j < N; ++j) {
        a[j] = 0.37f * (float)((j * 7) % 11) - 1.9f;
        l[j] = 0.21f * (float)((j * 5) % 13) - 1.1f;
        legal[j] = 1.0f;
    }
    one("all_legal", a, l, legal, N);
    for (j = 42; j < N; ++j) legal[j] = 0.0f;          /* the four holds off, as in a no-hold arm */
    one("holds_masked", a, l, legal, N);
    for (j = 0; j < N; ++j) legal[j] = (j == 0 || j == 5 || j == 17) ? 1.0f : 0.0f;
    one("three_legal", a, l, legal, N);
    for (j = 0; j < N; ++j) legal[j] = (j == 3) ? 1.0f : 0.0f;
    one("one_legal", a, l, legal, N);
    for (j = 0; j < N; ++j) legal[j] = 0.0f;
    {
        float q[N];
        if (fice_anchor_softmax(a, legal, N, q) != 0) {
            fprintf(stderr, "no legal action returned 1\n");
            return 1;
        }
    }
    for (j = 0; j < N; ++j) {  /* large logits do not overflow */
        a[j] = 80.0f + (float)j;
        legal[j] = 1.0f;
    }
    one("large_logits", a, l, legal, N);
    printf("coef %.9g %.9g %.9g %.9g %.9g\n",
           fice_anchor_coef_at(1.0f, 0.0f, 0, 100), fice_anchor_coef_at(1.0f, 0.0f, 25, 100),
           fice_anchor_coef_at(1.0f, 0.0f, 100, 100), fice_anchor_coef_at(1.0f, 0.0f, 150, 100),
           fice_anchor_coef_at(0.5f, 0.2f, 50, 100));
    return 0;
}
