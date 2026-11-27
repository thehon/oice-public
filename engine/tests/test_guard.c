/* Task 16.0b. The guard wrapper's decision function. */
#include "../fice.h"
#include "../fice_guard.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static FiceCharData zen;

static int cx(const FiceFighter *f)
{
    const FiceMotion *m = &f->data->motions[f->action];
    int left = f->front ? f->x + m->hit_area.left : f->x + f->data->graphic_size_x - m->hit_area.right;
    int right = f->front ? f->x + m->hit_area.right : f->x + f->data->graphic_size_x - m->hit_area.left;
    return (left + right) / 2;
}

/* A frame with seat 0 on the left facing right and seat 1 at centre distance d. */
static FiceGame *mk(int d)
{
    FiceConfig cfg;
    FiceGame *g = calloc(1, sizeof(*g));
    fice_config_default(&cfg);
    fice_init(g, &cfg, &zen, &zen);
    g->s.f[0].front = true;
    g->s.f[1].front = false;
    g->s.f[0].x = 250;
    g->s.f[1].x = 250 + d;
    for (int i = 0; i < 4; i++) {
        int diff = cx(&g->s.f[1]) - cx(&g->s.f[0]);
        if (diff == d) break;
        g->s.f[1].x += d - diff;
    }
    assert(cx(&g->s.f[1]) - cx(&g->s.f[0]) == d);
    return g;
}

static int decide(FiceGame *g, int mode, int margin, int seat, int intended, FiceKey *key)
{
    FiceFrame f = g->s;
    f.empty = false;
    return fice_guard_decide(mode, margin, &f, seat, intended, key);
}

int main(int argc, char **argv)
{
    char err[128];
    FiceKey key;
    FiceGame *g;
    int info;
    assert(argc == 2 && fice_load_char(argv[1], "ZEN", &zen, err, (int)sizeof err) == 0);

    /* The compiled-in contact range is the measured one. */
    assert(FICE_GUARD_POKE_CONTACT == 145);

    /* Range edge: d = 145 + M is in range, one more is not. */
    for (int margin = 0; margin <= 40; margin += 40) {
        g = mk(FICE_GUARD_POKE_CONTACT + margin);
        info = decide(g, FICE_GUARD_G1, margin, 0, 0, &key);
        assert(info & FICE_GUARD_IN_RANGE && info & FICE_GUARD_OVERRIDE);
        free(g);
        g = mk(FICE_GUARD_POKE_CONTACT + margin + 1);
        info = decide(g, FICE_GUARD_G1, margin, 0, 0, &key);
        assert(info == 0 && key == 0);
        free(g);
    }

    /* G1 replaces idle, walk, crouch, back-step and the guards; attacks, dash and jumps pass. */
    g = mk(100);
    for (int idx = 0; idx < FICE_NUM_ISSUABLE; idx++) {
        int replace = idx == 0 || idx == 1 || idx == 3 || idx == 4 || idx == 8 || idx == 9 || idx == 10;
        info = decide(g, FICE_GUARD_G1, 0, 0, idx, &key);
        assert(replace == ((info & FICE_GUARD_OVERRIDE) != 0));
        assert(fice_guard_replaceable(idx) == replace);
    }
    for (int idx = FICE_HOLD_BACK; idx <= FICE_HOLD_DOWN; idx++) {
        /* a hold is a non-attack: G1 replaces it with the wrapper's own key */
        info = decide(g, FICE_GUARD_G1, 0, 0, idx, &key);
        assert(info & FICE_GUARD_OVERRIDE);
        assert(fice_guard_replaceable(idx));
    }

    /* Down-back on both facings. Seat 0 faces right: back is left. */
    info = decide(g, FICE_GUARD_G1, 0, 0, 0, &key);
    assert(key == (FICE_KEY_D | FICE_KEY_L));
    info = decide(g, FICE_GUARD_G1, 0, 1, 0, &key);
    assert(key == (FICE_KEY_D | FICE_KEY_R));

    /* G2 overrides an attack, off outside range. */
    info = decide(g, FICE_GUARD_G2, 0, 0, 14 /* STAND_B */, &key);
    assert(info & FICE_GUARD_OVERRIDE);
    free(g);
    g = mk(300);
    info = decide(g, FICE_GUARD_G2, 0, 0, 14, &key);
    assert((info & FICE_GUARD_OVERRIDE) == 0);
    free(g);

    /* Opponent airborne: hold back only. */
    g = mk(100);
    g->s.f[1].state = FICE_S_AIR;
    info = decide(g, FICE_GUARD_G1, 0, 0, 0, &key);
    assert(info & FICE_GUARD_OPP_AIR);
    assert(key == FICE_KEY_L);
    g->s.f[1].state = FICE_S_STAND;

    /* Punish window: G2 passes the policy's choice through; G1 still replaces a non-attack. */
    {
        const FiceAction windows[] = {FICE_A_STAND_RECOV, FICE_A_CROUCH_RECOV, FICE_A_AIR_RECOV,
                                      FICE_A_STAND_GUARD_RECOV, FICE_A_CROUCH_GUARD_RECOV,
                                      FICE_A_DOWN, FICE_A_CHANGE_DOWN, FICE_A_RISE};
        for (size_t w = 0; w < sizeof windows / sizeof windows[0]; w++) {
            g->s.f[1].action = windows[w];
            g->s.f[1].remaining_frame = 5;
            info = decide(g, FICE_GUARD_G2, 0, 0, 14, &key);
            assert(info & FICE_GUARD_PUNISH);
            assert((info & FICE_GUARD_OVERRIDE) == 0);
            info = decide(g, FICE_GUARD_G1, 0, 0, 0, &key);
            assert(info & FICE_GUARD_OVERRIDE);
        }
        /* An attack past its active frames, not yet cancellable, is a punish window; during startup it is not. */
        {
            const FiceMotion *m = &zen.motions[FICE_A_STAND_B];
            g->s.f[1].action = FICE_A_STAND_B;
            g->s.f[1].remaining_frame = m->frame_number - (m->attack_start_up + m->attack_active + 2);
            info = decide(g, FICE_GUARD_G2, 0, 0, 14, &key);
            assert((info & FICE_GUARD_PUNISH) != 0 || m->cancel_able_frame >= 0);
            g->s.f[1].remaining_frame = m->frame_number - 1;
            info = decide(g, FICE_GUARD_G2, 0, 0, 14, &key);
            assert((info & FICE_GUARD_PUNISH) == 0 && (info & FICE_GUARD_OVERRIDE));
        }
    }
    free(g);

    /* Off and an empty frame never override. */
    g = mk(100);
    info = decide(g, FICE_GUARD_OFF, 0, 0, 0, &key);
    assert(info == 0 && key == 0);
    {
        FiceFrame empty;
        memset(&empty, 0, sizeof empty);
        empty.empty = true;
        assert(fice_guard_decide(FICE_GUARD_G2, 0, &empty, 0, 0, &key) == 0);
    }

    /* The wire route (the bridge's) agrees with the direct frame at delay 0. */
    {
        FiceProj *proj = fice_proj_new();
        unsigned char wire[439];
        int held = -1;
        FiceFrame viewf = g->s;
        viewf.empty = false;
        assert(fice_wire_size() == (int)sizeof wire);
        assert(fice_proj_load(proj, argv[1], "ZEN", "ZEN") == 0);
        assert(fice_wire_from_frame(&viewf, 0, wire, (int)sizeof wire) == 0);
        info = fice_proj_guard(proj, wire, (int)sizeof wire, 0, NULL, 0, 0, FICE_GUARD_G1, 0, 0, &held);
        assert(info & FICE_GUARD_OVERRIDE);
        assert(held == (FICE_KEY_D | FICE_KEY_L));
        info = fice_proj_guard(proj, wire, (int)sizeof wire, 0, NULL, 0, 0, FICE_GUARD_G1, 0, 14, &held);
        assert((info & FICE_GUARD_OVERRIDE) == 0 && held == 0);
        fice_proj_free(proj);
    }
    free(g);
    printf("guard wrapper decision ok\n");
    return 0;
}
