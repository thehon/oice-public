#include "fice.h"
#include <assert.h>
#include <string.h>

static int32_t hit_left(const FiceFighter *f) {
    const FiceHitArea *a = &f->data->motions[f->action].hit_area;
    return f->front ? a->left + f->x : f->data->graphic_size_x - a->right + f->x;
}

static int32_t hit_right(const FiceFighter *f) {
    const FiceHitArea *a = &f->data->motions[f->action].hit_area;
    return f->front ? a->right + f->x : f->data->graphic_size_x - a->left + f->x;
}
static int32_t hit_top(const FiceFighter *f) { return f->data->motions[f->action].hit_area.top + f->y; }
static int32_t hit_bottom(const FiceFighter *f) { return f->data->motions[f->action].hit_area.bottom + f->y; }
static int32_t hit_center_x(const FiceFighter *f) { return (hit_left(f) + hit_right(f)) / 2; }

/* Java: Character.runAction */
static void run_action(FiceFighter *f, FiceAction action, bool reset) {
    const FiceMotion *m = &f->data->motions[action];
    if (f->action != action && reset) f->has_attack = false;
    if (f->action != action) {
        f->remaining_frame = m->frame_number;
        f->hit_confirm = false;
        f->energy += m->attack_start_add_energy;
    }
    f->action = action; f->state = m->state;
    if (m->speed_x != 0) f->speed_x = f->front ? m->speed_x : -m->speed_x;
    f->speed_y += m->speed_y; f->control = m->control;
}
/* Java: Attack.setParameters */
static void attack_set_parameters(FiceAttack *a, int32_t x, int32_t y, int32_t size, bool front) {
    if (front) {
        a->current_hit_area.left = x + a->setting_hit_area.left;
        a->current_hit_area.right = x + a->setting_hit_area.right;
        a->speed_x = a->setting_speed_x;
    } else {
        a->current_hit_area.left = x + size - a->setting_hit_area.right;
        a->current_hit_area.right = x + size - a->setting_hit_area.left;
        a->speed_x = -a->setting_speed_x;
    }
    a->current_hit_area.top = y + a->setting_hit_area.top;
    a->current_hit_area.bottom = y + a->setting_hit_area.bottom;
    a->speed_y = a->setting_speed_y;
}
/* Java: Character.createAttackInstance */
static void create_attack_instance(FiceFighter *f) {
    const FiceMotion *m = &f->data->motions[f->action];
    if (m->frame_number - m->attack_start_up != f->remaining_frame) return;
    FiceAttack *a = &f->attack; memset(a, 0, sizeof(*a));
    a->observer_slot = -1;
    a->setting_hit_area = m->attack_hit_area;
    a->setting_speed_x = m->attack_speed_x;
    a->setting_speed_y = m->attack_speed_y;
    a->start_up = m->attack_start_up;
    a->active = m->attack_active;
    a->hit_damage = m->attack_hit_damage;
    a->guard_damage = m->attack_guard_damage;
    a->start_add_energy = m->attack_start_add_energy;
    a->hit_add_energy = m->attack_hit_add_energy;
    a->guard_add_energy = m->attack_guard_add_energy;
    a->give_energy = m->attack_give_energy;
    a->impact_x = m->attack_impact_x;
    a->impact_y = m->attack_impact_y;
    a->give_guard_recov = m->attack_give_guard_recov;
    a->attack_type = m->attack_type;
    a->down_prop = m->attack_down_prop;
    a->player_number = f->player_number;
    attack_set_parameters(a, f->x, f->y, f->data->graphic_size_x, f->front); f->has_attack = true;
}
static bool is_projectile(const FiceAttack *a) { return a->setting_speed_x + a->setting_speed_y != 0; }

/* Java Character.runAction marks only these projectile moves as live.  The
 * other CharacterData slots deliberately retain their source snapshot. */
static bool observer_projectile_action(FiceAction action) {
    return action == FICE_A_STAND_D_DF_FA || action == FICE_A_STAND_D_DF_FB ||
           action == FICE_A_AIR_D_DF_FA || action == FICE_A_AIR_D_DF_FB ||
           action == FICE_A_STAND_D_DF_FC;
}

static void activate_observer_projectile(FiceGame *g, int owner, FiceAction action) {
    if (!observer_projectile_action(action)) return;
    for (int slot = 0; slot < 3; ++slot) {
        if (!g->s.observer_proj_updates[owner][slot]) {
            g->s.observer_proj_updates[owner][slot] = true;
            return;
        }
    }
}

static void clear_observer_projectile(FiceGame *g, const FiceAttack *attack) {
    int owner = attack->player_number ? 0 : 1;
    int slot = attack->observer_slot;

    if (slot >= 0 && slot < 3) {
        g->s.observer_proj_present[owner][slot] = false;
        g->s.observer_proj_updates[owner][slot] = false;
        g->s.observer_proj_live[owner][slot] = false;
        g->s.observer_proj_hit[owner][slot] = false;
    }
}

/* Java: Character.update */
static void update_fighter(FiceGame *g, FiceFighter *f) {
    f->x += f->speed_x; f->y += f->speed_y;
    if (hit_bottom(f) >= FICE_STAGE_H) {
        if (f->speed_x > 0) f->speed_x--;
        else if (f->speed_x < 0) f->speed_x++;
        f->speed_y = 0;
    }
    else if (hit_top(f) <= 0) f->speed_y = 1; else f->speed_y++;
    int player = f->player_number ? 0 : 1;
    if (f->energy > g->cfg.max_energy[player]) f->energy = g->cfg.max_energy[player];
    if (hit_bottom(f) >= FICE_STAGE_H) {
        if (f->state == FICE_S_AIR) {
            FiceAction landing = f->data->motions[FICE_A_LANDING].landing_flag ?
                FICE_A_LANDING : FICE_A_STAND;
            run_action(f, landing, true);
            f->speed_y = 0;
        } else if (f->data->motions[f->action].landing_flag) {
            run_action(f, FICE_A_LANDING, true);
            f->speed_y = 0;
        }
        f->y += FICE_STAGE_H - hit_bottom(f);
    }
    f->remaining_frame--;
    if (f->remaining_frame <= 0) {
        if (f->action == FICE_A_CHANGE_DOWN) run_action(f, FICE_A_DOWN, true);
        else if (f->action == FICE_A_DOWN) run_action(f, FICE_A_RISE, true);
        else if (f->state == FICE_S_AIR || hit_bottom(f) < FICE_STAGE_H) run_action(f, FICE_A_AIR, true);
        else if (f->state == FICE_S_CROUCH) run_action(f, FICE_A_CROUCH, true);
        else run_action(f, FICE_A_STAND, true);
    }
    create_attack_instance(f);
}
/* Java: Fighting.ableAction */
static bool able_action(const FiceFighter *f, FiceAction next) {
    const FiceMotion *n=&f->data->motions[next], *now=&f->data->motions[f->action];
    if (f->energy < -n->attack_start_add_energy) return false;
    return f->control || (f->hit_confirm &&
                          now->cancel_able_frame <= now->frame_number - f->remaining_frame &&
                          now->cancel_able_motion_level >= n->motion_level);
}
static bool detection_hit(const FiceFighter *f, const FiceAttack *a) {
    return a != NULL && f->state != FICE_S_DOWN && hit_left(f) <= a->current_hit_area.right &&
           hit_right(f) >= a->current_hit_area.left && hit_top(f) <= a->current_hit_area.bottom &&
           hit_bottom(f) >= a->current_hit_area.top;
}
/* Java: Character.isGuard */
static bool is_guard(FiceFighter *f, const FiceAttack *a) {
    if (f->action == FICE_A_STAND_GUARD && (a->attack_type == 1 || a->attack_type == 2)) {
        run_action(f, FICE_A_STAND_GUARD_RECOV, false);
        return true;
    }
    if (f->action == FICE_A_CROUCH_GUARD && (a->attack_type == 1 || a->attack_type == 3)) {
        run_action(f, FICE_A_CROUCH_GUARD_RECOV, false);
        return true;
    }
    if (f->action == FICE_A_AIR_GUARD && (a->attack_type == 1 || a->attack_type == 2)) {
        run_action(f, FICE_A_STAND_GUARD_RECOV, false);
        return true;
    }
    if (f->action == FICE_A_STAND_GUARD_RECOV) { run_action(f,FICE_A_STAND_GUARD_RECOV,false); return true; }
    if (f->action == FICE_A_CROUCH_GUARD_RECOV) { run_action(f,FICE_A_CROUCH_GUARD_RECOV,false); return true; }
    if (f->action == FICE_A_AIR_GUARD_RECOV) { run_action(f,FICE_A_AIR_GUARD_RECOV,false); return true; }
    return false;
}
static int32_t extra_damage(const FiceFighter *f) { return f->hit_count < 4 ? 0 : 5 * 4 / f->hit_count; }
/* Java: Character.hitAttack */
static void hit_attack(FiceFighter *v, FiceFighter *o, const FiceAttack *a, int32_t frame) {
    int32_t d = hit_center_x(o) <= hit_center_x(v) ? 1 : -1; o->hit_count++; o->last_hit_frame = frame;
    if (is_guard(v, a)) {
        v->hp -= a->guard_damage + extra_damage(o);
        v->energy += a->give_energy;
        v->speed_x = d * a->impact_x / 2;
        v->remaining_frame = a->give_guard_recov;
        o->energy += a->guard_add_energy;
        return;
    }
    if (a->attack_type == 4) {
        if (v->state != FICE_S_AIR && v->state != FICE_S_DOWN) {
            run_action(v, FICE_A_THROW_SUFFER, false);
            if (o->action != FICE_A_THROW_SUFFER) run_action(o, FICE_A_THROW_HIT, false);
            v->hp -= a->hit_damage + extra_damage(o);
            v->energy += a->give_energy;
            o->energy += a->hit_add_energy;
        }
        return;
    }
    v->hp -= a->hit_damage + extra_damage(o); v->energy += a->give_energy;
    if (v->x <= -180 || (v->x >= 720 && !is_projectile(a))) {
        v->speed_x = 0;
        o->speed_x = -d * a->impact_x;
    } else {
        v->speed_x = d * a->impact_x;
    }
    v->speed_y=a->impact_y; o->energy += a->hit_add_energy;
    if (a->down_prop) {
        run_action(v, FICE_A_CHANGE_DOWN, false);
        v->remaining_frame = v->data->motions[v->action].frame_number;
    } else if (v->state == FICE_S_STAND) {
        run_action(v, FICE_A_STAND_RECOV, false);
    } else if (v->state == FICE_S_CROUCH) {
        run_action(v, FICE_A_CROUCH_RECOV, false);
    } else if (v->state == FICE_S_AIR) {
        run_action(v, FICE_A_AIR_RECOV, false);
    }
}
/* Java: Fighting.calculationHit */
static void calculation_hit(FiceGame *g, int32_t frame) {
    bool hit[2] = { false, false };
    int32_t count = g->s.n_proj;

    for (int32_t i = 0; i < count; i++) {
        FiceAttack attack = g->s.proj[0];
        int victim;

        (void)memmove(&g->s.proj[0], &g->s.proj[1],
                      (size_t)(g->s.n_proj - 1) * sizeof(g->s.proj[0]));
        g->s.n_proj--;
        victim = attack.player_number ? 1 : 0;
        if (detection_hit(&g->s.f[victim], &attack)) {
            hit_attack(&g->s.f[victim], &g->s.f[victim == 0 ? 1 : 0], &attack, frame);
            if (attack.observer_slot >= 0 && attack.observer_slot < 3) {
                g->s.observer_proj_hit[attack.player_number ? 0 : 1][attack.observer_slot] = true;
            }
        } else {
            g->s.proj[g->s.n_proj++] = attack;
        }
    }
    for (int i = 0; i < 2; i++) {
        int victim = i == 0 ? 1 : 0;

        if (g->s.f[i].has_attack && detection_hit(&g->s.f[victim], &g->s.f[i].attack)) {
            hit[i] = true;
            hit_attack(&g->s.f[victim], &g->s.f[i], &g->s.f[i].attack, frame);
        }
    }
    for (int i = 0; i < 2; i++) {
        if (hit[i]) {
            g->s.f[i].hit_confirm = true;
            g->s.f[i].has_attack = false;
        }
        /* Task 8.10a2. last_hit_frame 0 is the "no combo in progress"
         * rule a wire rebuild uses. A gap above 30 frames, or a fighter
         * who is down or finished with hitstun, clears hit_count. */
        if (frame - g->s.f[i].last_hit_frame > 30 ||
            !(g->s.f[i].state != FICE_S_DOWN && g->s.f[i].remaining_frame > 0)) {
            g->s.f[i].hit_count = 0;
        }
    }
}
/* Java: Fighting.updateAttackParameter */
static void update_attack_parameter(FiceGame *g) {
    int32_t keep = 0;
    for (int32_t i = 0; i < g->s.n_proj; i++) {
        FiceAttack a = g->s.proj[i];

        a.current_hit_area.left += a.speed_x;
        a.current_hit_area.right += a.speed_x;
        a.current_hit_area.top += a.speed_y;
        a.current_hit_area.bottom += a.speed_y;
        if (++a.current_frame <= a.active) {
            g->s.proj[keep++] = a;
        }
    }
    g->s.n_proj = keep;
    for (int i = 0; i < 2; i++) {
        FiceAttack *a;

        if (!g->s.f[i].has_attack) continue;
        a = &g->s.f[i].attack;
        attack_set_parameters(a, g->s.f[i].x, g->s.f[i].y,
                              g->s.f[i].data->graphic_size_x, g->s.f[i].front);
        if (++a->current_frame > a->active) g->s.f[i].has_attack = false;
    }
}

/* Java Character.update advances its three projectileAttack slots after
 * createAttackInstance.  They are independent of Fighting's global deque. */
static void update_observer_projectiles(FiceGame *g) {
    for (int owner = 0; owner < 2; ++owner) for (int slot = 0; slot < 3; ++slot) {
        FiceAttack *observed;

        if (!g->s.observer_proj_present[owner][slot] || !g->s.observer_proj_updates[owner][slot]) continue;
        observed = &g->s.observer_proj[owner][slot];
        if (g->s.observer_proj_hit[owner][slot]) {
            clear_observer_projectile(g, observed);
            continue;
        }
        observed->current_hit_area.left += observed->speed_x;
        observed->current_hit_area.right += observed->speed_x;
        observed->current_hit_area.top += observed->speed_y;
        observed->current_hit_area.bottom += observed->speed_y;
        if (++observed->current_frame > observed->active) clear_observer_projectile(g, observed);
    }
}
static bool collision(const FiceFighter *a, const FiceFighter *b) {
    return hit_left(a) <= hit_right(b) && hit_top(a) <= hit_bottom(b) &&
           hit_right(a) >= hit_left(b) && hit_bottom(a) >= hit_top(b);
}

/* Java uses an unbounded deque. The C port drops a new projectile after its
   fixed queue fills, and exposes that loss to the caller. */
static void enqueue_projectile(FiceGame *g, FiceAttack attack) {
    int owner = attack.player_number ? 0 : 1;
    int slot = -1;

    if (g->s.n_proj >= FICE_MAX_PROJECTILES) {
        assert(g->s.n_proj >= FICE_MAX_PROJECTILES);
        g->projectile_overflow = true;
        return;
    }
    for (int i = 0; i < 3; ++i) {
        if (!g->s.observer_proj_present[owner][i]) {
            slot = i;
            break;
        }
    }
    attack.observer_slot = slot;
    if (slot >= 0) {
        g->s.observer_proj[owner][slot] = attack;
        g->s.observer_proj_present[owner][slot] = true;
        g->s.observer_proj_live[owner][slot] = g->s.observer_proj_updates[owner][slot];
    }
    assert(g->s.n_proj < FICE_MAX_PROJECTILES);
    g->s.proj[g->s.n_proj++] = attack;
}

/* Java: Fighting.updateCharacter */
static void update_character(FiceGame *g) {
    for (int i = 0; i < 2; i++) {
        FiceFighter *fighter = &g->s.f[i];

        update_fighter(g, fighter);
        if (fighter->has_attack && is_projectile(&fighter->attack)) {
            enqueue_projectile(g, fighter->attack);
            fighter->has_attack = false;
        }
        if (fighter->control) {
            int32_t other = hit_center_x(&g->s.f[i == 0 ? 1 : 0]);

            if ((fighter->front && hit_center_x(fighter) >= other) ||
                (!fighter->front && hit_center_x(fighter) < other)) {
                fighter->x += fighter->front ? -fighter->data->graphic_size_x +
                                                  2 * fighter->data->graphic_adjust_x :
                                                  fighter->data->graphic_size_x -
                                                  2 * fighter->data->graphic_adjust_x;
                fighter->front = !fighter->front;
            }
        }
    }
    if (collision(&g->s.f[0], &g->s.f[1])) {
        int32_t speed0 = g->s.f[0].speed_x < 0 ? -g->s.f[0].speed_x : g->s.f[0].speed_x;
        int32_t speed1 = g->s.f[1].speed_x < 0 ? -g->s.f[1].speed_x : g->s.f[1].speed_x;

        if (speed0 > speed1) g->s.f[1].x += g->s.f[0].speed_x - g->s.f[1].speed_x;
        else if (speed0 < speed1) g->s.f[0].x += g->s.f[1].speed_x - g->s.f[0].speed_x;
        else {
            g->s.f[0].x += g->s.f[1].speed_x;
            g->s.f[1].x += g->s.f[0].speed_x;
        }
    }
    if (collision(&g->s.f[0], &g->s.f[1])) {
        int32_t direction = hit_center_x(&g->s.f[0]) < hit_center_x(&g->s.f[1]) ? 1 :
                            (hit_center_x(&g->s.f[0]) > hit_center_x(&g->s.f[1]) ? -1 :
                             (g->s.f[0].front ? 1 : -1));

        g->s.f[0].x -= direction * 2;
        g->s.f[1].x += direction * 2;
    }
    for (int i = 0; i < 2; i++) {
        FiceFighter *fighter = &g->s.f[i];

        if (hit_right(fighter) > FICE_STAGE_W) {
            if (fighter->action == FICE_A_DOWN) fighter->speed_x = -(fighter->speed_x / 2);
            fighter->x += FICE_STAGE_W - hit_right(fighter);
        } else if (hit_left(fighter) < 0) {
            if (fighter->action == FICE_A_DOWN) fighter->speed_x = -(fighter->speed_x / 2);
            fighter->x -= hit_left(fighter);
        }
    }
}

void fice_config_default(FiceConfig *c) {
    c->max_hp[0] = c->max_hp[1] = 400;
    c->max_energy[0] = c->max_energy[1] = 300;
    c->round_frames = 3600;
    c->rounds = 3;
}

void fice_init(FiceGame *g, const FiceConfig *c, const FiceCharData *p1, const FiceCharData *p2) {
    memset(g, 0, sizeof(*g));
    g->cfg = *c;
    g->s.f[0].data = p1;
    g->s.f[1].data = p2;
    g->s.f[0].player_number = true;
    g->s.f[1].player_number = false;
    g->s.round = 1;
    g->s.round_frames = c->round_frames;
    g->empty_view.empty = true;
    fice_start_round(g);
}
void fice_reset_match(FiceGame *g) {
    g->s.round = 1;
    g->next_frame = 0;
    fice_start_round(g);
}
void fice_start_round(FiceGame *g) {
    if (g->next_frame > 0) g->s.round++;
    g->next_frame = 0;
    g->n_hist = 0;
    g->s.n_proj = 0;
    memset(g->s.observer_proj, 0, sizeof(g->s.observer_proj));
    memset(g->s.observer_proj_present, 0, sizeof(g->s.observer_proj_present));
    memset(g->s.observer_proj_updates, 0, sizeof(g->s.observer_proj_updates));
    memset(g->s.observer_proj_live, 0, sizeof(g->s.observer_proj_live));
    memset(g->s.observer_proj_hit, 0, sizeof(g->s.observer_proj_hit));
    g->s.frame = 0;
    g->s.round_frames = g->cfg.round_frames;
    g->projectile_overflow = false;
    for (int i = 0; i < 2; i++) {
        FiceFighter *fighter = &g->s.f[i];

        fighter->hp = g->cfg.max_hp[i];
        fighter->energy = 0;
        fighter->speed_x = 0;
        fighter->speed_y = 0;
        fighter->state = FICE_S_STAND;
        fighter->action = FICE_A_NEUTRAL;
        fighter->control = false;
        fighter->remaining_frame = 1;
        fighter->x = (i == 0 ? 100 : 460) + fighter->data->graphic_adjust_initial_x[i];
        fighter->y = 335;
        fighter->front = i == 0;
        fighter->has_attack = false;
        fighter->hit_count = 0;
        fighter->last_hit_frame = 0;
        fighter->hit_confirm = false;
    }
    memset(g->delay_ring, 0, sizeof(g->delay_ring));
}
FiceStatus fice_step(FiceGame *g, FiceKey p1, FiceKey p2) {
    int32_t t = g->next_frame;
    if (g->n_hist == FICE_INPUT_LIMIT) {
        (void)memmove(&g->hist[0], &g->hist[1],
                      (FICE_INPUT_LIMIT - 1U) * sizeof(g->hist[0]));
    } else {
        g->n_hist++;
    }
    g->hist[g->n_hist - 1][0] = p1;
    g->hist[g->n_hist - 1][1] = p2;
    for (int i = 0; i < 2; i++) {
        FiceAction a = fice_command_table(g, i);

        if (able_action(&g->s.f[i], a)) {
            run_action(&g->s.f[i], a, true);
            activate_observer_projectile(g, i, a);
        }
    }
    calculation_hit(g, t);
    update_attack_parameter(g);
    update_character(g);
    update_observer_projectiles(g);
    g->s.frame = t;
    /* F7 Task 5: FICE_DELAY_MAX+1, not FICE_DELAY+1 -- the ring's capacity,
     * separate from the engine-faithful default this write count no longer
     * gates. fice_delayed_view below reads back with the same modulus. */
    g->delay_ring[t % (FICE_DELAY_MAX + 1)] = g->s;
    g->next_frame = t + 1;
    if (g->s.f[0].hp <= 0 || g->s.f[1].hp <= 0 || t >= g->cfg.round_frames - 1) {
        g->n_hist = 0;
        return g->s.round >= g->cfg.rounds ? FICE_GAME_END : FICE_ROUND_END;
    }
    return FICE_RUNNING;
}
/* The engine-faithful, fixed 14-frame lookback (AIController's real delay);
 * unaffected by F7 Task 5's FICE_DELAY_MAX -- only the ring's capacity grew,
 * not this function's own delay. */
const FiceFrame *fice_delayed_view(const FiceGame *g) {
    if (g->next_frame == 0 || g->s.frame < FICE_DELAY) return &g->empty_view;
    return &g->delay_ring[(g->s.frame - FICE_DELAY) % (FICE_DELAY_MAX + 1)];
}

/* Task 8.10a. Opponent fill rule (Task 8.9): when opp_hist is NULL the
 * opponent column is key 0 for every frame before the catch-up. A command
 * in progress at the restore point is dropped. Catch-up keys are applied
 * as given; this layer has no action macro to latch. */
int fice_state_from_frame(FiceGame *g, int seat, const FiceFrame *at, int delay,
                          const FiceKey *own_hist, int n_hist, const FiceKey *opp_hist,
                          const FiceFrame *ring, int n_ring,
                          const FiceKey *own_keys, const FiceKey *opp_keys) {
    const FiceCharData *c0;
    const FiceCharData *c1;
    FiceConfig cfg;
    FiceFrame empty_view;
    FiceFrame at_copy;
    int cap;
    int i;
    int step;
    if (g == NULL || at == NULL || at->empty) return -1;
    if (seat != 0 && seat != 1) return -1;
    if (delay < 0 || delay > 256 || n_hist < 0 || n_hist > FICE_INPUT_LIMIT || n_ring < 0 || n_ring > 256) {
        return -1;
    }
    if (n_hist > 0 && own_hist == NULL) return -1;
    if (n_ring > 0 && ring == NULL) return -1;
    if (delay > 0 && (own_keys == NULL || opp_keys == NULL)) return -1;
    if (g->s.f[0].data == NULL || g->s.f[1].data == NULL) return -1;
    c0 = g->s.f[0].data;
    c1 = g->s.f[1].data;
    cfg = g->cfg;
    empty_view = g->empty_view;
    at_copy = *at;
    memset(g, 0, sizeof(*g));
    g->cfg = cfg;
    g->empty_view = empty_view;
    g->s = at_copy;
    g->s.empty = false;
    g->s.f[0].data = c0;
    g->s.f[1].data = c1;
    g->next_frame = at_copy.frame + 1;
    g->n_hist = (int32_t)n_hist;
    for (i = 0; i < n_hist; ++i) {
        g->hist[i][seat] = own_hist[i];
        g->hist[i][1 - seat] = opp_hist != NULL ? opp_hist[i] : (FiceKey)0;
    }
    cap = FICE_DELAY_MAX + 1;
    for (i = 0; i < n_ring; ++i) {
        FiceFrame copy;
        int32_t depicted;
        if (ring[i].empty || ring[i].frame < 0) continue;
        depicted = ring[i].frame;
        copy = ring[i];
        copy.f[0].data = c0;
        copy.f[1].data = c1;
        g->delay_ring[depicted % cap] = copy;
    }
    for (step = 0; step < delay; ++step) {
        FiceKey k0 = seat == 0 ? own_keys[step] : opp_keys[step];
        FiceKey k1 = seat == 0 ? opp_keys[step] : own_keys[step];
        FiceStatus status = fice_step(g, k0, k1);
        if (status != FICE_RUNNING) return 1;
    }
    return 0;
}
