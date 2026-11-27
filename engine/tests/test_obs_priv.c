/* 18.2a. The training-only targets: fice_obs_priv (213) and fice_obs_aux_target (32), over 1,000 random steps of a real
 * match. Finite, inside [-10, 10], priv equal to the live undelayed v2 block, and the one-hot groups of the aux target
 * each sum to one. */
#include "../fice.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned lcg(unsigned *s) { *s = *s * 1664525u + 1013904223u; return *s >> 8; }

static FiceKey random_key(unsigned *rng) {
    static const FiceKey pool[] = {0, FICE_KEY_R, FICE_KEY_L, FICE_KEY_D, FICE_KEY_U, FICE_KEY_A, FICE_KEY_B,
                                   FICE_KEY_R | FICE_KEY_A, FICE_KEY_D | FICE_KEY_B, FICE_KEY_D | FICE_KEY_R,
                                   FICE_KEY_L | FICE_KEY_B, FICE_KEY_U | FICE_KEY_R};
    return pool[lcg(rng) % (sizeof pool / sizeof pool[0])];
}

static float sum(const float *v, int n) {
    float t = 0.0f;
    for (int i = 0; i < n; ++i) t += v[i];
    return t;
}

int main(int argc, char **argv)
{
    FiceCharData zen;
    FiceConfig cfg = {{400, 400}, {300, 300}, 3600, 3};
    char err[256];
    FiceGame *g;
    unsigned rng = 17;
    int steps = 0, distinct_classes = 0, seen_class[8] = {0};
    assert(argc == 2 && fice_load_char(argv[1], "ZEN", &zen, err, (int)sizeof err) == 0);
    g = calloc(1, sizeof *g);
    assert(g != NULL);
    fice_init(g, &cfg, &zen, &zen);
    while (steps < 1000) {
        FiceStatus status = fice_step(g, random_key(&rng), random_key(&rng));
        for (int seat = 0; seat < 2; ++seat) {
            float priv[FICE_PRIV_SIZE], aux[FICE_AUX_SIZE], full[FICE_OBS_SIZE];
            fice_obs_priv(g, seat, priv);
            fice_obs_aux_target(g, seat, aux);
            fice_obs_from_frame(&g->s, seat, full);
            for (int i = 0; i < FICE_PRIV_SIZE; ++i) {
                assert(isfinite(priv[i]) && priv[i] >= -10.0f && priv[i] <= 10.0f);
                assert(priv[i] == full[i]);
            }
            for (int i = 0; i < FICE_AUX_SIZE; ++i) assert(isfinite(aux[i]) && aux[i] >= -10.0f && aux[i] <= 10.0f);
            assert(sum(aux + 4, 4) == 1.0f);       /* opponent state */
            assert(sum(aux + 10, 5) <= 1.0f);      /* attack type: zero or one-hot, none when no attack */
            assert(sum(aux + 15, 8) == 1.0f);      /* action class */
            assert(sum(aux + 26, 4) == 1.0f);      /* ego state */
            assert(aux[31] == 1.0f);
            for (int k = 0; k < 8; ++k) if (aux[15 + k] == 1.0f) seen_class[k] = 1;
        }
        steps++;
        if (status != FICE_RUNNING) fice_start_round(g);
        if (status == FICE_GAME_END) fice_reset_match(g);
    }
    for (int k = 0; k < 8; ++k) distinct_classes += seen_class[k];
    assert(distinct_classes >= 4);   /* the random walk reaches idle, guard, attacks and recovery */
    free(g);
    printf("test_obs_priv OK (%d action classes seen)\n", distinct_classes);
    return 0;
}
