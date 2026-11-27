#include "../fice.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { N = 70, WIRE_BYTES = 439, FIGHTER_BYTES = 215 };

typedef struct {
    FiceFrame s;
    int32_t n_hist;
    int32_t next_frame;
    FiceKey hist[FICE_INPUT_LIMIT][2];
    FiceKey k0, k1;
} Snap;

static void encode_frame(const FiceFrame *frame, unsigned char *wire)
{
    assert(fice_wire_from_frame(frame, 0, wire, WIRE_BYTES) == 0);
}

static void body_box(const FiceFighter *f, int32_t *left, int32_t *right, int32_t *top, int32_t *bottom)
{
    const FiceHitArea *area = &f->data->motions[f->action].hit_area;
    if (f->front) {
        *left = f->x + area->left;
        *right = f->x + area->right;
    } else {
        *left = f->x + f->data->graphic_size_x - area->right;
        *right = f->x + f->data->graphic_size_x - area->left;
    }
    *top = f->y + area->top;
    *bottom = f->y + area->bottom;
}

/* Fields fice_step reads from the frame. hist is not on the wire; the
 * caller passes it. NULL means those fields match. */
static const char *attack_field(const FiceAttack *got, const FiceAttack *want, const char *name)
{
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
    return NULL;
}

static const char *step_field(const FiceFrame *got, const FiceFrame *want)
{
    int player, slot, i;
    const char *field;
    if (got->frame != want->frame) return "frame";
    if (got->round_frames != want->round_frames) return "round_frames";
    if (got->round != want->round) return "round";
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
        if (a->has_attack && (field = attack_field(&a->attack, &b->attack, "attack")) != NULL) return field;
    }
    if (got->n_proj != want->n_proj) return "n_proj";
    for (i = 0; i < got->n_proj; ++i) {
        if ((field = attack_field(&got->proj[i], &want->proj[i], "proj")) != NULL) return field;
    }
    for (player = 0; player < 2; ++player) {
        for (slot = 0; slot < 3; ++slot) {
            if (got->observer_proj_present[player][slot] != want->observer_proj_present[player][slot])
                return "observer_proj_present";
            if (got->observer_proj_updates[player][slot] != want->observer_proj_updates[player][slot])
                return "observer_proj_updates";
            if (got->observer_proj_live[player][slot] != want->observer_proj_live[player][slot])
                return "observer_proj_live";
            if (!got->observer_proj_present[player][slot]) continue;
            if ((field = attack_field(&got->observer_proj[player][slot],
                                      &want->observer_proj[player][slot], "observer_proj")) != NULL)
                return field;
        }
    }
    return NULL;
}

static int decode_frame(FiceGame *dst, const FiceCharData *zen, const FiceFrame *src, int seat, FiceFrame *out)
{
    FiceConfig cfg;
    unsigned char wire[WIRE_BYTES];
    unsigned char other[WIRE_BYTES];
    fice_config_default(&cfg);
    fice_init(dst, &cfg, zen, zen);
    if (fice_wire_from_frame(src, seat, wire, WIRE_BYTES) != 0) return -1;
    if (fice_wire_from_frame(src, 1 - seat, other, WIRE_BYTES) != 0) return -1;
    if (memcmp(wire, other, WIRE_BYTES) != 0) return -1;
    if (fice_state_from_wire(dst, seat, wire, WIRE_BYTES, 0, NULL, 0, NULL, NULL, 0, NULL, NULL) != 0)
        return -1;
    *out = dst->s;
    return 0;
}

static const char *diff_snap(const FiceGame *game, const Snap *snap)
{
    int player;
    int i;
    if (game->s.frame != snap->s.frame) return "frame";
    if (game->next_frame != snap->next_frame) return "next_frame";
    if (game->s.round != snap->s.round) return "round";
    if (game->s.round_frames != snap->s.round_frames) return "round_frames";
    if (game->s.n_proj != snap->s.n_proj) return "n_proj";
    if (game->n_hist != snap->n_hist) return "n_hist";
    if (memcmp(game->hist, snap->hist, sizeof(snap->hist)) != 0) return "hist";
    for (player = 0; player < 2; ++player) {
        const FiceFighter *got = &game->s.f[player];
        const FiceFighter *want = &snap->s.f[player];
        if (got->x != want->x) return "x";
        if (got->y != want->y) return "y";
        if (got->hp != want->hp) return "hp";
        if (got->energy != want->energy) return "energy";
        if (got->action != want->action) return "action";
        if (got->remaining_frame != want->remaining_frame) return "remaining_frame";
        if (got->state != want->state) return "state";
        if (got->speed_x != want->speed_x) return "speed_x";
        if (got->speed_y != want->speed_y) return "speed_y";
        if (got->front != want->front) return "front";
        if (got->control != want->control) return "control";
        if (got->has_attack != want->has_attack) return "has_attack";
        if (got->hit_count != want->hit_count) return "hit_count";
        if (got->last_hit_frame != want->last_hit_frame) return "last_hit_frame";
        if (got->has_attack && got->attack.current_hit_area.left != want->attack.current_hit_area.left) {
            return "attack.left";
        }
        for (i = 0; i < 3; ++i) {
            if (game->s.observer_proj_present[player][i] != snap->s.observer_proj_present[player][i]) {
                return "observer_proj_present";
            }
        }
    }
    for (i = 0; i < game->s.n_proj; ++i) {
        if (game->s.proj[i].current_hit_area.left != snap->s.proj[i].current_hit_area.left) return "proj.left";
        if (game->s.proj[i].current_frame != snap->s.proj[i].current_frame) return "proj.frame";
    }
    return NULL;
}

static void require(const char *field, const char *label)
{
    if (field == NULL) return;
    fprintf(stderr, "state rebuild mismatch (%s): %s\n", label, field);
    assert(field == NULL);
}

static Snap *play(FiceGame *live, int n, const FiceKey *k0, const FiceKey *k1)
{
    Snap *snaps = calloc((size_t)n, sizeof(*snaps));
    int s;
    assert(snaps != NULL);
    for (s = 0; s < n; ++s) {
        if (s == 5) {
            live->s.f[0].energy = 200;
            live->s.f[1].energy = 200;
        }
        (void)fice_step(live, k0[s], k1[s]);
        snaps[s].s = live->s;
        snaps[s].n_hist = live->n_hist;
        snaps[s].next_frame = live->next_frame;
        memcpy(snaps[s].hist, live->hist, sizeof(snaps[s].hist));
        snaps[s].k0 = k0[s];
        snaps[s].k1 = k1[s];
    }
    return snaps;
}

static int rebuild_frame(FiceGame *dst, const FiceCharData *zen, const Snap *snaps, int at, int delay,
                         int seat, int truth)
{
    FiceConfig cfg;
    FiceKey own_hist[FICE_INPUT_LIMIT];
    FiceKey opp_hist[FICE_INPUT_LIMIT];
    FiceKey own_keys[256];
    FiceKey opp_keys[256];
    FiceFrame *ring;
    int n_hist;
    int opp = 1 - seat;
    int i;
    int rc;
    fice_config_default(&cfg);
    fice_init(dst, &cfg, zen, zen);
    n_hist = (int)snaps[at].n_hist;
    for (i = 0; i < n_hist; ++i) {
        own_hist[i] = snaps[at].hist[i][seat];
        opp_hist[i] = snaps[at].hist[i][opp];
    }
    for (i = 0; i < delay; ++i) {
        const Snap *step = &snaps[at + 1 + i];
        own_keys[i] = seat == 0 ? step->k0 : step->k1;
        opp_keys[i] = seat == 0 ? step->k1 : step->k0;
    }
    ring = calloc((size_t)at + 1U, sizeof(*ring));
    assert(ring != NULL);
    for (i = 0; i <= at; ++i) ring[i] = snaps[i].s;
    rc = fice_state_from_frame(dst, seat, &snaps[at].s, delay, own_hist, n_hist,
                               truth ? opp_hist : NULL, ring, at + 1, own_keys, opp_keys);
    free(ring);
    return rc;
}

static int rebuild_wire(FiceGame *dst, const FiceCharData *zen, const Snap *snaps, int at, int delay, int seat)
{
    FiceConfig cfg;
    FiceKey own_hist[FICE_INPUT_LIMIT];
    FiceKey opp_hist[FICE_INPUT_LIMIT];
    FiceKey own_keys[256];
    FiceKey opp_keys[256];
    unsigned char *packed;
    unsigned char present[WIRE_BYTES];
    int n_hist;
    int opp = 1 - seat;
    int i;
    int rc;
    fice_config_default(&cfg);
    fice_init(dst, &cfg, zen, zen);
    n_hist = (int)snaps[at].n_hist;
    for (i = 0; i < n_hist; ++i) {
        own_hist[i] = snaps[at].hist[i][seat];
        opp_hist[i] = snaps[at].hist[i][opp];
    }
    for (i = 0; i < delay; ++i) {
        const Snap *step = &snaps[at + 1 + i];
        own_keys[i] = seat == 0 ? step->k0 : step->k1;
        opp_keys[i] = seat == 0 ? step->k1 : step->k0;
    }
    packed = calloc((size_t)at + 1U, WIRE_BYTES);
    assert(packed != NULL);
    for (i = 0; i <= at; ++i) encode_frame(&snaps[i].s, packed + (size_t)i * WIRE_BYTES);
    encode_frame(&snaps[at].s, present);
    rc = fice_state_from_wire(dst, seat, present, WIRE_BYTES, delay, own_hist, n_hist, opp_hist,
                              packed, at + 1, own_keys, opp_keys);
    free(packed);
    return rc;
}

static const char *present_fields(const FiceFrame *got, const FiceFrame *want)
{
    int i;
    if (got->frame != want->frame) return "frame";
    if (got->n_proj != want->n_proj) return "n_proj";
    for (i = 0; i < 2; ++i) {
        if (got->f[i].x != want->f[i].x) return "x";
        if (got->f[i].y != want->f[i].y) return "y";
        if (got->f[i].hp != want->f[i].hp) return "hp";
        if (got->f[i].energy != want->f[i].energy) return "energy";
        if (got->f[i].action != want->f[i].action) return "action";
        if (got->f[i].remaining_frame != want->f[i].remaining_frame) return "remaining_frame";
    }
    return NULL;
}

static void survey_roundtrip(FiceGame *dst, const FiceCharData *zen, const Snap *snaps, int n)
{
    int i, exact = 0, xy = 0;
    const char *first = NULL;
    for (i = 0; i < n; ++i) {
        FiceFrame out;
        const char *field;
        assert(decode_frame(dst, zen, &snaps[i].s, 0, &out) == 0);
        if (out.f[0].x == snaps[i].s.f[0].x && out.f[1].x == snaps[i].s.f[1].x &&
            out.f[0].y == snaps[i].s.f[0].y && out.f[1].y == snaps[i].s.f[1].y) xy++;
        field = step_field(&out, &snaps[i].s);
        if (field == NULL) exact++;
        else if (first == NULL) first = field;
    }
    printf("round-trip frames %d exact %d first %s x y %d/%d\n", n, exact, first != NULL ? first : "-", xy, n);
    assert(xy == n);
}

static void survey_steps(FiceGame *dst, const FiceCharData *zen, const Snap *snaps, int n, int delay)
{
    int at, exact = 0, total = 0;
    const char *first = NULL;
    for (at = 0; at + delay < n; ++at) {
        const char *field;
        int rc = rebuild_wire(dst, zen, snaps, at, delay, 0);
        total++;
        if (rc != 0) {
            if (first == NULL) first = "status";
            continue;
        }
        field = present_fields(&dst->s, &snaps[at + delay].s);
        if (field == NULL) exact++;
        else if (first == NULL) first = field;
    }
    printf("stepping %d %d/%d first %s\n", delay, exact, total, first != NULL ? first : "-");
}

static void report_projectiles(const FiceCharData *zen)
{
    int i, j, ambiguous = 0;
    for (i = 0; i < FICE_NUM_ACTIONS; ++i) {
        const FiceMotion *motion = &zen->motions[i];
        if (motion->attack_speed_x == 0 && motion->attack_speed_y == 0) continue;
        for (j = 0; j < i; ++j) {
            const FiceMotion *earlier = &zen->motions[j];
            if (earlier->attack_speed_x == 0 && earlier->attack_speed_y == 0) continue;
            if (earlier->attack_hit_damage != motion->attack_hit_damage) continue;
            if (earlier->attack_type != motion->attack_type) continue;
            printf("projectile ambiguity %s and %s damage %d type %d winner %s\n",
                   fice_action_names[j], fice_action_names[i], motion->attack_hit_damage,
                   motion->attack_type, fice_action_names[j]);
            ambiguous = 1;
        }
    }
    if (!ambiguous) printf("projectile motions: no shared hit_damage and attack_type\n");
}

static void json_attack(const FiceAttack *attack, int present)
{
    if (!present) {
        printf("null");
        return;
    }
    printf("[%d,%d,%d,%d,%d,%d,%d,%d,%d,%d]",
           attack->current_hit_area.left, attack->current_hit_area.right,
           attack->current_hit_area.top, attack->current_hit_area.bottom,
           attack->speed_x, attack->speed_y, attack->active, attack->current_frame,
           attack->hit_damage, attack->attack_type);
}

static void dump_sample(const FiceFrame *frame)
{
    unsigned char wire[WIRE_BYTES];
    int player, slot, i;
    assert(fice_wire_from_frame(frame, 0, wire, WIRE_BYTES) == 0);
    printf("{\"frame\":%d,\"round_frames\":%d,\"empty\":%d,\"fighters\":[",
           frame->frame, frame->round_frames, frame->empty ? 1 : 0);
    for (player = 0; player < 2; ++player) {
        const FiceFighter *fighter = &frame->f[player];
        int32_t left = 0, right = 0, top = 0, bottom = 0;
        if (!frame->empty) body_box(fighter, &left, &right, &top, &bottom);
        if (player) printf(",");
        printf("{\"hp\":%d,\"energy\":%d,\"left\":%d,\"right\":%d,\"top\":%d,\"bottom\":%d,",
               fighter->hp, fighter->energy, left, right, top, bottom);
        printf("\"speed_x\":%d,\"speed_y\":%d,\"remaining_frame\":%d,\"hit_count\":%d,",
               fighter->speed_x, fighter->speed_y, fighter->remaining_frame, fighter->hit_count);
        printf("\"state\":%d,\"action\":%d,\"front\":%d,\"control\":%d,\"hit_confirm\":%d,\"has_attack\":%d,",
               (int)fighter->state, (int)fighter->action, fighter->front ? 1 : 0,
               fighter->control ? 1 : 0, fighter->hit_confirm ? 1 : 0, fighter->has_attack ? 1 : 0);
        printf("\"attack\":");
        json_attack(&fighter->attack, fighter->has_attack ? 1 : 0);
        printf(",\"proj\":[");
        for (slot = 0; slot < 3; ++slot) {
            int present = frame->observer_proj_present[player][slot] ? 1 : 0;
            if (slot) printf(",");
            json_attack(&frame->observer_proj[player][slot], present);
        }
        printf("]}");
    }
    printf("],\"wire\":\"");
    for (i = 0; i < WIRE_BYTES; ++i) printf("%02x", wire[i]);
    printf("\"}\n");
}

static void project_from_snap(FiceGame *scratch, const FiceCharData *zen, const Snap *snap,
                              int delay, int seat, const FiceKey *own_keys, float *out)
{
    FiceConfig cfg;
    FiceKey own_hist[FICE_INPUT_LIMIT];
    int n = (int)snap->n_hist;
    int i;
    fice_config_default(&cfg);
    cfg.round_frames = snap->s.round_frames;
    cfg.rounds = 3;
    fice_init(scratch, &cfg, zen, zen);
    if (n > FICE_INPUT_LIMIT) n = FICE_INPUT_LIMIT;
    for (i = 0; i < n; ++i) own_hist[i] = snap->hist[i][seat];
    fice_obs_project(scratch, &snap->s, seat, delay, n > 0 ? own_hist : NULL, n, own_keys, out);
}

static FiceKey varied_opp_key(unsigned int *rng)
{
    *rng = *rng * 1664525u + 1013904223u;
    /* Always walk, and sometimes add a button, so the true future moves
     * and a short window does not end the round. */
    return (FiceKey)(FICE_KEY_L | (FiceKey)((*rng >> 16) & (unsigned)(FICE_KEY_U | FICE_KEY_D)));
}

/* Opponent idle, own keys scripted. At every decision frame whose
 * catch-up stays inside the round, the projection matches the true
 * frame `delay` steps later on entries 0-209. A second catch-up with
 * random opponent keys after `at` must not change those 212 floats. */
static void test_obs_project(const FiceCharData *zen)
{
    enum { ROUND_FRAMES = 48, ROUNDS = 3, MATCH = ROUND_FRAMES * ROUNDS };
    FiceConfig cfg;
    FiceGame live;
    FiceGame scratch;
    Snap *snaps;
    FiceKey *k0;
    FiceKey *k1;
    int delays[2] = {8, 14};
    int d;
    int seen_round[4] = {0, 0, 0, 0};
    float blank[212];
    FiceFrame empty;
    int i;

    k0 = calloc((size_t)MATCH, sizeof(*k0));
    k1 = calloc((size_t)MATCH, sizeof(*k1));
    assert(k0 != NULL && k1 != NULL);
    for (i = 0; i < MATCH; ++i) k0[i] = (i % 8 < 4) ? (FiceKey)FICE_KEY_L : (FiceKey)0;
    fice_config_default(&cfg);
    cfg.round_frames = ROUND_FRAMES;
    cfg.rounds = ROUNDS;
    fice_init(&live, &cfg, zen, zen);
    snaps = calloc((size_t)MATCH, sizeof(*snaps));
    assert(snaps != NULL);
    {
        int s = 0;
        int round;
        for (round = 0; round < ROUNDS; ++round) {
            int frame;
            if (round > 0) fice_start_round(&live);
            for (frame = 0; frame < ROUND_FRAMES; ++frame, ++s) {
                (void)fice_step(&live, k0[s], k1[s]);
                snaps[s].s = live.s;
                snaps[s].n_hist = live.n_hist;
                snaps[s].next_frame = live.next_frame;
                memcpy(snaps[s].hist, live.hist, sizeof(snaps[s].hist));
                snaps[s].k0 = k0[s];
                snaps[s].k1 = k1[s];
            }
        }
    }

    fice_config_default(&cfg);
    fice_init(&scratch, &cfg, zen, zen);
    memset(blank, 1, sizeof(blank));
    fice_obs_project(&scratch, NULL, 0, 14, NULL, 0, NULL, blank);
    for (i = 0; i < FICE_OBS_V2_SIZE; ++i) assert(blank[i] == 0.0f);
    assert(blank[FICE_OBS_V2_SIZE] == 0.0f);
    assert(blank[FICE_OBS_V2_SIZE + 1] == 14.0f / 16.0f);
    memset(&empty, 0, sizeof(empty));
    empty.empty = true;
    memset(blank, 1, sizeof(blank));
    fice_obs_project(&scratch, &empty, 0, 8, NULL, 0, NULL, blank);
    for (i = 0; i < FICE_OBS_V2_SIZE; ++i) assert(blank[i] == 0.0f);
    assert(blank[FICE_OBS_V2_SIZE] == 0.0f);
    assert(blank[FICE_OBS_V2_SIZE + 1] == 8.0f / 16.0f);

    for (d = 0; d < 2; ++d) {
        int delay = delays[d];
        int checked = 0;
        int differed = 0;
        int moved = 0;
        int limit = ROUND_FRAMES - 2 - delay;
        for (i = 0; i < MATCH; ++i) {
            int frame = snaps[i].s.frame;
            int round = snaps[i].s.round;
            if (frame % 4 != 0 || frame > limit) continue;
            if (i + delay >= MATCH || snaps[i + delay].s.round != round) continue;
            seen_round[round] = 1;
            {
                /* Seat 0's opponent is idle, which is the neutral opponent
                 * the projection uses. Seat 1's opponent is the scripted
                 * walker, so the true future is not what the projection
                 * is allowed to know. */
                const int seat = 0;
                FiceKey own_keys[16];
                FiceKey own_hist[FICE_INPUT_LIMIT];
                FiceKey opp_keys[16];
                float proj[212];
                float again[212];
                float now[FICE_OBS_SIZE];
                float future[FICE_OBS_SIZE];
                float random_future[FICE_OBS_SIZE];
                unsigned int rng = 0xC0FFEEu ^ (unsigned)i;
                int n_hist = (int)snaps[i].n_hist;
                int step;
                int rc;
                for (step = 0; step < delay; ++step) {
                    own_keys[step] = snaps[i + 1 + step].k0;
                    opp_keys[step] = varied_opp_key(&rng);
                }
                project_from_snap(&scratch, zen, &snaps[i], delay, seat, own_keys, proj);
                fice_obs_from_frame(&snaps[i + delay].s, seat, future);
                fice_obs_from_frame(&snaps[i].s, seat, now);
                assert(proj[FICE_OBS_V2_SIZE] == 1.0f);
                assert(proj[FICE_OBS_V2_SIZE + 1] == (float)delay / 16.0f);
                assert(memcmp(proj, future, (size_t)FICE_OBS_V2_SIZE * sizeof(float)) == 0);
                if (memcmp(proj, now, (size_t)FICE_OBS_V2_SIZE * sizeof(float)) != 0) moved = 1;
                if (n_hist > FICE_INPUT_LIMIT) n_hist = FICE_INPUT_LIMIT;
                for (step = 0; step < n_hist; ++step) own_hist[step] = snaps[i].hist[step][seat];
                {
                    FiceFrame present;
                    float present_obs[FICE_OBS_SIZE];
                    assert(fice_project_present(&scratch, &snaps[i].s, seat, delay,
                                                n_hist > 0 ? own_hist : NULL, n_hist,
                                                own_keys, &present) == 0);
                    assert(!present.empty);
                    fice_obs_from_frame(&present, seat, present_obs);
                    assert(memcmp(present_obs, proj,
                                  (size_t)FICE_OBS_V2_SIZE * sizeof(float)) == 0);
                    {
                        /* Different live/scratch state, same delayed view and
                         * own keys: the forecast is identical. */
                        FiceGame other;
                        FiceFrame second;
                        FiceConfig other_cfg;
                        fice_config_default(&other_cfg);
                        fice_init(&other, &other_cfg, zen, zen);
                        for (step = 0; step < 7; ++step)
                            fice_step(&other, (FiceKey)FICE_KEY_R, (FiceKey)FICE_KEY_L);
                        assert(fice_project_present(&other, &snaps[i].s, seat, delay,
                                                    n_hist > 0 ? own_hist : NULL, n_hist,
                                                    own_keys, &second) == 0);
                        assert(memcmp(&present, &second, sizeof(present)) == 0);
                    }
                }
                fice_config_default(&cfg);
                cfg.round_frames = ROUND_FRAMES;
                cfg.rounds = ROUNDS;
                fice_init(&scratch, &cfg, zen, zen);
                rc = fice_state_from_frame(&scratch, seat, &snaps[i].s, delay,
                                           n_hist > 0 ? own_hist : NULL, n_hist,
                                           NULL, NULL, 0, own_keys, opp_keys);
                if (rc == 0) {
                    fice_obs_from_frame(&scratch.s, seat, random_future);
                    if (memcmp(random_future, future, (size_t)FICE_OBS_V2_SIZE * sizeof(float)) != 0)
                        differed = 1;
                }
                fice_obs_project(&scratch, &snaps[i].s, seat, delay,
                                 n_hist > 0 ? own_hist : NULL, n_hist, own_keys, again);
                assert(memcmp(again, proj, 212 * sizeof(float)) == 0);
                checked++;
            }
        }
        assert(checked > 0);
        assert(moved);
        assert(differed);
    }
    /* Task 9.1e. The wire path is what training now writes. It is not
     * the frame path. Name the fields that differ and do not assert
     * them equal: those are the rebuild gaps, not a failed catch-up. */
    {
        int reported[FICE_OBS_V2_SIZE + 2];
        memset(reported, 0, sizeof(reported));
        for (d = 0; d < 2; ++d) {
            int delay = delays[d];
            int limit = ROUND_FRAMES - 2 - delay;
            for (i = 0; i < MATCH; ++i) {
                int frame = snaps[i].s.frame;
                int round = snaps[i].s.round;
                FiceKey own_keys[16];
                FiceKey ring[FICE_INPUT_LIMIT + 16];
                float from_frame[212];
                float from_wire[212];
                unsigned char wire[WIRE_BYTES];
                int n_hist = (int)snaps[i].n_hist;
                int n_ring = 0;
                int step;
                int field;
                if (frame % 4 != 0 || frame > limit) continue;
                if (i + delay >= MATCH || snaps[i + delay].s.round != round) continue;
                for (step = 0; step < delay; ++step) own_keys[step] = snaps[i + 1 + step].k0;
                project_from_snap(&scratch, zen, &snaps[i], delay, 0, own_keys, from_frame);
                if (n_hist > FICE_INPUT_LIMIT) n_hist = FICE_INPUT_LIMIT;
                for (step = 0; step < n_hist; ++step) ring[n_ring++] = snaps[i].hist[step][0];
                for (step = 0; step < delay; ++step) ring[n_ring++] = own_keys[step];
                assert(fice_wire_from_frame(&snaps[i].s, 0, wire, WIRE_BYTES) == 0);
                assert(fice_obs_project_wire(&scratch, wire, WIRE_BYTES, 0,
                                             ring, n_ring, delay, from_wire) == 0);
                for (field = 0; field < FICE_OBS_V2_SIZE + 2; ++field) {
                    if (memcmp(&from_frame[field], &from_wire[field], sizeof(float)) != 0)
                        reported[field] = 1;
                }
            }
        }
        for (i = 0; i < FICE_OBS_V2_SIZE + 2; ++i) {
            if (reported[i]) printf("wire-vs-frame field %d\n", i);
        }
    }
    assert(seen_round[1] && seen_round[2] && seen_round[3]);
    free(snaps);
    free(k0);
    free(k1);

    /* The :504 catch-up crosses the round end. */
    cfg.round_frames = 30;
    cfg.rounds = 1;
    fice_init(&live, &cfg, zen, zen);
    {
        FiceKey zeros[14];
        Snap end;
        float out[212];
        int n;
        memset(zeros, 0, sizeof(zeros));
        for (n = 0; n < 21; ++n) (void)fice_step(&live, 0, 0);
        end.s = live.s;
        end.n_hist = live.n_hist;
        memcpy(end.hist, live.hist, sizeof(end.hist));
        project_from_snap(&scratch, zen, &end, 14, 0, zeros, out);
        assert(out[FICE_OBS_V2_SIZE] == 0.0f);
        for (n = 0; n < FICE_OBS_V2_SIZE; ++n) assert(out[n] == 0.0f);
        assert(out[FICE_OBS_V2_SIZE + 1] == 14.0f / 16.0f);
    }
}

int main(int argc, char **argv)
{
    FiceConfig cfg;
    FiceCharData zen;
    FiceGame live;
    FiceGame rebuilt;
    Snap *snaps;
    FiceKey k0[N];
    FiceKey k1[N];
    char err[128];
    const char *field;
    int i;
    int seat;
    int spawned = -1;
    int attack_at = -1;
    unsigned char bad[8];
    unsigned char empty_wire[WIRE_BYTES];
    FiceFrame blank;
    assert(argc == 2 || (argc == 3 && strcmp(argv[2], "--wire-sample") == 0));
    assert(fice_wire_size() == WIRE_BYTES);
    assert(fice_load_char(argv[1], "ZEN", &zen, err, (int)sizeof(err)) == 0);
    fice_config_default(&cfg);
    fice_init(&live, &cfg, &zen, &zen);
    memset(&blank, 0, sizeof(blank));
    blank.empty = true;
    assert(fice_state_from_frame(&live, 0, &blank, 0, NULL, 0, NULL, NULL, 0, NULL, NULL) == -1);
    assert(live.s.frame == 0);
    assert(fice_state_from_frame(&live, 2, &live.s, 0, NULL, 0, NULL, NULL, 0, NULL, NULL) == -1);
    assert(live.s.frame == 0);
    memset(bad, 0, sizeof(bad));
    assert(fice_state_from_wire(&live, 0, bad, (int)sizeof(bad), 0, NULL, 0, NULL, NULL, 0, NULL, NULL) == -1);
    memset(empty_wire, 0, sizeof(empty_wire));
    empty_wire[0] = 1U;
    assert(fice_state_from_wire(&live, 0, empty_wire, WIRE_BYTES, 0, NULL, 0, NULL, NULL, 0, NULL, NULL) == -1);
    assert(live.s.frame == 0);

    for (i = 0; i < N; ++i) {
        k1[i] = FICE_KEY_D;
        if (i == 30) k0[i] = FICE_KEY_D;
        else if (i == 31) k0[i] = (FiceKey)(FICE_KEY_D | FICE_KEY_R);
        else if (i == 32) k0[i] = (FiceKey)(FICE_KEY_R | FICE_KEY_B);
        else if (i < 30) k0[i] = FICE_KEY_R;
        else k0[i] = 0;
    }
    snaps = play(&live, N, k0, k1);
    if (argc == 3) {
        int pick = 0;
        for (i = 0; i < N; ++i) {
            if (snaps[i].s.n_proj > 0) pick = i;
        }
        dump_sample(&snaps[pick].s);
        free(snaps);
        return 0;
    }
    assert(fice_wire_from_frame(&snaps[0].s, 2, empty_wire, WIRE_BYTES) == -1);
    assert(fice_wire_from_frame(&snaps[0].s, 0, empty_wire, 8) == -1);
    for (seat = 0; seat < 2; ++seat) {
        char label[32];
        assert(rebuild_frame(&rebuilt, &zen, snaps, 16, 14, seat, 1) == 0);
        snprintf(label, sizeof(label), "frame seat %d", seat);
        require(diff_snap(&rebuilt, &snaps[30]), label);
        assert(fice_delayed_view(&rebuilt)->frame == 16);
        assert(rebuild_wire(&rebuilt, &zen, snaps, 16, 14, seat) == 0);
        snprintf(label, sizeof(label), "wire seat %d", seat);
        require(diff_snap(&rebuilt, &snaps[30]), label);
    }
    assert(rebuild_frame(&rebuilt, &zen, snaps, 30, 14, 1, 1) == 0);
    require(diff_snap(&rebuilt, &snaps[44]), "fireball true hist");
    assert(rebuild_frame(&rebuilt, &zen, snaps, 30, 3, 1, 0) == 0);
    assert(rebuilt.s.f[0].action != snaps[33].s.f[0].action);
    assert(rebuild_wire(&rebuilt, &zen, snaps, 30, 14, 1) == 0);
    require(diff_snap(&rebuilt, &snaps[44]), "wire fireball");
    for (i = 0; i < N; ++i) {
        if (snaps[i].s.n_proj > 0) {
            spawned = i;
            break;
        }
    }
    assert(spawned >= 0 && spawned + 8 < N);
    assert(rebuild_frame(&rebuilt, &zen, snaps, spawned, 8, 0, 1) == 0);
    require(diff_snap(&rebuilt, &snaps[spawned + 8]), "projectile frame");
    assert(rebuild_wire(&rebuilt, &zen, snaps, spawned, 8, 0) == 0);
    field = diff_snap(&rebuilt, &snaps[spawned + 8]);
    require(field, "wire projectile");
    report_projectiles(&zen);
    survey_roundtrip(&rebuilt, &zen, snaps, N);
    survey_steps(&rebuilt, &zen, snaps, N, 14);
    survey_steps(&rebuilt, &zen, snaps, N, 15);
    free(snaps);

    fice_init(&live, &cfg, &zen, &zen);
    for (i = 0; i < 25; ++i) {
        k0[i] = i == 10 ? (FiceKey)FICE_KEY_A : 0;
        k1[i] = 0;
    }
    snaps = play(&live, 25, k0, k1);
    for (i = 0; i < 25; ++i) {
        if (snaps[i].s.f[0].has_attack) {
            attack_at = i;
            break;
        }
    }
    assert(attack_at >= 0 && attack_at + 2 < 25);
    assert(rebuild_wire(&rebuilt, &zen, snaps, attack_at, 2, 0) == 0);
    require(diff_snap(&rebuilt, &snaps[attack_at + 2]), "wire body attack");
    free(snaps);

    cfg.round_frames = 30;
    fice_init(&live, &cfg, &zen, &zen);
    for (i = 0; i < 21; ++i) {
        k0[i] = 0;
        k1[i] = 0;
    }
    snaps = play(&live, 21, k0, k1);
    {
        FiceKey zeros[14];
        FiceKey own_hist[FICE_INPUT_LIMIT];
        int n_hist = (int)snaps[20].n_hist;
        memset(zeros, 0, sizeof(zeros));
        for (i = 0; i < n_hist; ++i) own_hist[i] = snaps[20].hist[i][0];
        fice_config_default(&cfg);
        cfg.round_frames = 30;
        fice_init(&rebuilt, &cfg, &zen, &zen);
        assert(fice_state_from_frame(&rebuilt, 0, &snaps[20].s, 14, own_hist, n_hist, NULL,
                                     NULL, 0, zeros, zeros) == 1);
        assert(rebuilt.s.frame == 29);
    }
    free(snaps);
    test_obs_project(&zen);
    puts("state-from-frame checks passed");
    return 0;
}
