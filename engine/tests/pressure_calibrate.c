/* Task 10.6e. Engine-direct contact calibration for the pressure family.
 * One ZEN attacks a standing, non-guarding ZEN at a swept hit-box centre
 * distance. Output is JSON on stdout; tools/pressure.py calibrate runs it. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fice.h"

enum { STEP = 5, DIST_MAX = 400, FRAMES = 160 };

static int lost(const FiceGame *g) { return g->s.f[1].hp < g->cfg.max_hp[1]; }

static void place(FiceGame *g, const FiceConfig *cfg, const FiceCharData *c0,
                  const FiceCharData *c1, int distance)
{
    FiceKey none[3] = {0};
    fice_init(g, cfg, c0, c1);
    g->s.f[0].x = 400;
    g->s.f[1].x = 400 + distance - 120;
    (void)fice_step(g, none[0], none[0]);
}

static int attack_contact(int action, const FiceConfig *cfg, const FiceCharData *c0,
                          const FiceCharData *c1, int distance)
{
    FiceGame g;
    FiceKey keys[3] = {0};
    int index = fice_action_index((FiceAction)action);
    place(&g, cfg, c0, c1, distance);
    if (fice_action_keys(index, g.s.f[0].front, keys) < 0) return 0;
    for (int frame = 0; frame < FRAMES; ++frame) {
        FiceKey key = frame < 3 ? keys[frame] : 0;
        fice_step(&g, key, 0);
        if (lost(&g)) return 1;
    }
    return 0;
}

static int air_contact(int air, int delay, const FiceConfig *cfg, const FiceCharData *c0,
                       const FiceCharData *c1, int distance)
{
    FiceGame g;
    FiceKey jump[3] = {0}, keys[3] = {0};
    int jump_index = fice_action_index(FICE_A_FOR_JUMP);
    int air_index = fice_action_index((FiceAction)air);
    place(&g, cfg, c0, c1, distance);
    (void)fice_action_keys(jump_index, g.s.f[0].front, jump);
    for (int frame = 0; frame < 3; ++frame) fice_step(&g, jump[frame], 0);
    /* FOR_JUMP itself has control false; wait for the AIR state, which is
     * the first frame an air attack macro can start. */
    for (int frame = 0; frame < 40 &&
         (g.s.f[0].state != FICE_S_AIR || !g.s.f[0].control); ++frame)
        fice_step(&g, 0, 0);
    for (int frame = 0; frame < delay * 4; ++frame) fice_step(&g, 0, 0);
    (void)fice_action_keys(air_index, g.s.f[0].front, keys);
    for (int frame = 0; frame < FRAMES; ++frame) {
        FiceKey key = frame < 3 ? keys[frame] : 0;
        fice_step(&g, key, 0);
        if (lost(&g)) return 1;
    }
    return 0;
}

static void print_band_body(const int *band, int n)
{
    printf("{\"min\":%d,\"max\":%d,\"contacts\":[",
           n ? band[0] : -1, n ? band[n - 1] : -1);
    for (int i = 0; i < n; ++i) printf("%s%d", i ? "," : "", band[i]);
    printf("]}");
}

static void print_band(const char *name, const int *band, int n)
{
    printf("\"%s\":", name);
    print_band_body(band, n);
}

static void print_air_band(int delay, int effective, const int *band, int n)
{
    printf("\"delay%d\":{\"effective_delay\":%d,\"min\":%d,\"max\":%d,\"contacts\":[",
           delay, effective, n ? band[0] : -1, n ? band[n - 1] : -1);
    for (int i = 0; i < n; ++i) printf("%s%d", i ? "," : "", band[i]);
    printf("]}");
}

int main(int argc, char **argv)
{
    FiceConfig cfg;
    FiceCharData c0, c1;
    char error[256];
    const char *chars = argc > 1 ? argv[1] : "../third_party/FightingICE7.1/data/characters";
    int ground[] = {FICE_A_STAND_A, FICE_A_STAND_B, FICE_A_CROUCH_A, FICE_A_CROUCH_B,
                    FICE_A_STAND_FB, FICE_A_STAND_F_D_DFB, FICE_A_STAND_D_DB_BB,
                    FICE_A_THROW_A};
    int air[] = {FICE_A_AIR_B, FICE_A_AIR_DB};
    if (fice_load_char(chars, "ZEN", &c0, error, (int)sizeof(error)) != 0 ||
        fice_load_char(chars, "ZEN", &c1, error, (int)sizeof(error)) != 0) {
        fprintf(stderr, "%s\n", error);
        return 1;
    }
    fice_config_default(&cfg);
    printf("{\"attacks\":{");
    for (size_t a = 0; a < sizeof(ground) / sizeof(ground[0]); ++a) {
        int band[DIST_MAX / STEP + 1], n = 0;
        for (int d = 0; d <= DIST_MAX; d += STEP)
            if (attack_contact(ground[a], &cfg, &c0, &c1, d)) band[n++] = d;
        if (a) printf(",");
        print_band(fice_action_names[ground[a]], band, n);
    }
    printf("},\"air\":{");
    for (size_t a = 0; a < sizeof(air) / sizeof(air[0]); ++a) {
        if (a) printf(",");
        printf("\"%s\":{", fice_action_names[air[a]]);
        for (int delay = 1; delay <= 2; ++delay) {
            int band[DIST_MAX / STEP + 1], n = 0;
            /* AIR_B's fast startup opens at the rising apex and misses a
             * standing body; its contact window is reached five decisions
             * later. Record the effective release with the nominal delay. */
            int effective = delay + (air[a] == FICE_A_AIR_B ? 5 : 0);
            for (int d = 0; d <= DIST_MAX; d += STEP)
                if (air_contact(air[a], effective, &cfg, &c0, &c1, d)) band[n++] = d;
            if (delay > 1) printf(",");
            print_air_band(delay, effective, band, n);
        }
        printf("}");
    }
    printf("}}\n");
    return 0;
}
