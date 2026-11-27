#include "fice.h"

static const char attack_type_names[5][8] = { "", "HIGH", "MIDDLE", "LOW", "THROW" };

static void keys(FILE *f, FiceKey key)
{
    fprintf(f, "\"key_a\":%s,\"key_b\":%s,\"key_c\":%s,\"key_up\":%s,\"key_down\":%s,\"key_left\":%s,\"key_right\":%s",
            (key & FICE_KEY_A) != 0U ? "true" : "false", (key & FICE_KEY_B) != 0U ? "true" : "false",
            (key & FICE_KEY_C) != 0U ? "true" : "false", (key & FICE_KEY_U) != 0U ? "true" : "false",
            (key & FICE_KEY_D) != 0U ? "true" : "false", (key & FICE_KEY_L) != 0U ? "true" : "false",
            (key & FICE_KEY_R) != 0U ? "true" : "false");
}

static void attack(FILE *f, const FiceAttack *a)
{
    const char *type = (a->attack_type > 0 && a->attack_type < 5) ? attack_type_names[a->attack_type] : "";
    fprintf(f, "{\"speed_x\":%d,\"speed_y\":%d,\"hit_damage\":%d,\"guard_damage\":%d,"
            "\"start_add_energy\":%d,\"hit_add_energy\":%d,\"guard_add_energy\":%d,\"give_energy\":%d,"
            "\"give_guard_recov\":%d,\"attack_type\":\"%s\",\"attack_type_id\":%d,\"impact_x\":%d,"
            "\"impact_y\":%d,\"hit_area\":{\"bottom\":%d,\"top\":%d,\"left\":%d,\"right\":%d}}",
            a->speed_x, a->speed_y, a->hit_damage, a->guard_damage, a->start_add_energy, a->hit_add_energy,
            a->guard_add_energy, a->give_energy, a->give_guard_recov, type, a->attack_type, a->impact_x,
            a->impact_y, a->current_hit_area.bottom, a->current_hit_area.top, a->current_hit_area.left,
            a->current_hit_area.right);
}

static void projectiles(FILE *f, const FiceGame *g, bool player_number)
{
    bool first = true;
    fputc('[', f);
    for (int32_t i = 0; i < g->s.n_proj; ++i) {
        if (g->s.proj[i].player_number != player_number) continue;
        if (!first) fputc(',', f);
        attack(f, &g->s.proj[i]);
        first = false;
    }
    fputc(']', f);
}

/* This is the pyftg CharacterData/AttackData shape, used only in _delayed.
 * Keep it separate from the Java LogWriter schema above. */
static void observation_attack(FILE *f, const FiceAttack *a, bool present, bool live)
{
    /* AttackData(null) in FightingICE defaults player_number to true. */
    const FiceAttack zero = { .player_number = true };
    if (!present) a = &zero;
    fprintf(f, "{\"active\":%d,\"attack_type\":%d,\"current_frame\":%d,"
            "\"current_hit_area\":{\"bottom\":%d,\"left\":%d,\"right\":%d,\"top\":%d},"
            "\"down_prop\":%s,\"empty_flag\":%s,\"give_energy\":%d,\"give_guard_recov\":%d,"
            "\"guard_add_energy\":%d,\"guard_damage\":%d,\"hit_add_energy\":%d,\"hit_damage\":%d,"
            "\"impact_x\":%d,\"impact_y\":%d,\"is_live\":%s,\"is_projectile\":%s,"
            "\"player_number\":%s,\"setting_hit_area\":{\"bottom\":%d,\"left\":%d,\"right\":%d,\"top\":%d},"
            "\"setting_speed_x\":%d,\"setting_speed_y\":%d,\"speed_x\":%d,\"speed_y\":%d,"
            "\"start_add_energy\":%d,\"start_up\":%d}",
            a->active, a->attack_type, present ? a->current_frame : -1,
            a->current_hit_area.bottom, a->current_hit_area.left, a->current_hit_area.right, a->current_hit_area.top,
            a->down_prop ? "true" : "false", present ? "false" : "true", a->give_energy, a->give_guard_recov,
            a->guard_add_energy, a->guard_damage, a->hit_add_energy, a->hit_damage, a->impact_x, a->impact_y,
            live ? "true" : "false", ((a->setting_speed_x != 0) || (a->setting_speed_y != 0)) ? "true" : "false",
            a->player_number ? "true" : "false", a->setting_hit_area.bottom, a->setting_hit_area.left,
            a->setting_hit_area.right, a->setting_hit_area.top, a->setting_speed_x, a->setting_speed_y,
            a->speed_x, a->speed_y, a->start_add_energy, a->start_up);
}

static void observation_projectiles(FILE *f, const FiceFrame *frame, bool player_number)
{
    int owner = player_number ? 0 : 1;

    fputc('[', f);
    for (int slot = 0; slot < 3; ++slot) {
        if (slot != 0) fputc(',', f);
        observation_attack(f, &frame->observer_proj[owner][slot],
                           frame->observer_proj_present[owner][slot],
                           frame->observer_proj_live[owner][slot]);
    }
    fputc(']', f);
}

static void fighter_observation(FILE *f, const FiceFrame *frame, int player)
{
    const FiceFighter *p = &frame->f[player];
    const FiceMotion *m = &p->data->motions[p->action];
    int32_t left = p->front ? p->x + m->hit_area.left : p->x + p->data->graphic_size_x - m->hit_area.right;
    int32_t right = p->front ? p->x + m->hit_area.right : p->x + p->data->graphic_size_x - m->hit_area.left;
    int32_t top = p->y + m->hit_area.top;
    int32_t bottom = p->y + m->hit_area.bottom;

    fprintf(f, "{\"action\":%d,\"attack_data\":", p->action);
    observation_attack(f, &p->attack, p->has_attack, false);
    fprintf(f, ",\"bottom\":%d,\"control\":%s,\"energy\":%d,\"front\":%s,"
            "\"graphic_adjust_x\":%d,\"graphic_size_x\":%d,\"graphic_size_y\":%d,"
            "\"hit_confirm\":%s,\"hit_count\":%d,\"hp\":%d,\"last_hit_frame\":%d,"
            "\"left\":%d,\"player_number\":%s,\"projectile_attack\":",
            bottom, p->control ? "true" : "false", p->energy, p->front ? "true" : "false",
            p->data->graphic_adjust_x, p->data->graphic_size_x, p->data->graphic_size_y,
            p->hit_confirm ? "true" : "false", p->hit_count, p->hp, p->last_hit_frame, left,
            p->player_number ? "true" : "false");
    observation_projectiles(f, frame, p->player_number);
    fprintf(f, ",\"remaining_frame\":%d,\"right\":%d,\"speed_x\":%d,\"speed_y\":%d,"
            "\"state\":%d,\"top\":%d,\"x\":%d,\"y\":%d}",
            p->remaining_frame, right, p->speed_x, p->speed_y, p->state, top,
            (left + right) / 2, (top + bottom) / 2);
}

static void delayed_observation(FILE *f, const FiceFrame *frame)
{
    fputs("{\"P1\":", f);
    fighter_observation(f, frame, 0);
    fputs(",\"P2\":", f);
    fighter_observation(f, frame, 1);
    fputc('}', f);
}

static void fighter(FILE *f, const FiceGame *g, const FiceFighter *p, FiceKey key)
{
    const FiceMotion *m = &p->data->motions[p->action];
    int32_t attack_frame = p->has_attack ? p->attack.current_frame : -1;
    fprintf(f, "{\"front\":%s,\"remaining_frames\":%d,\"action\":\"%s\",\"action_id\":%d,"
            "\"state\":\"%s\",\"state_id\":%d,\"hp\":%d,\"energy\":%d,\"x\":%d,\"y\":%d,"
            "\"left\":%d,\"right\":%d,\"top\":%d,\"bottom\":%d,\"speed_x\":%d,\"speed_y\":%d,",
            p->front ? "true" : "false", p->remaining_frame, fice_action_names[p->action], p->action,
            fice_state_names[p->state], p->state, p->hp, p->energy, p->x, p->y,
            p->front ? p->x + m->hit_area.left : p->x + p->data->graphic_size_x - m->hit_area.right,
            p->front ? p->x + m->hit_area.right : p->x + p->data->graphic_size_x - m->hit_area.left,
            p->y + m->hit_area.top, p->y + m->hit_area.bottom, p->speed_x, p->speed_y);
    keys(f, key);
    if (p->has_attack && p->attack.attack_type != 0) {
        fputs(",\"attack\":", f);
        attack(f, &p->attack);
    }
    fputs(",\"projectiles\":", f);
    projectiles(f, g, p->player_number);
    fprintf(f, ",\"_extra\":{\"control\":%s,\"hit_confirm\":%s,\"hit_count\":%d,"
            "\"last_hit_frame\":%d,\"attack_current_frame\":%d}}",
            p->control ? "true" : "false", p->hit_confirm ? "true" : "false", p->hit_count, p->last_hit_frame,
            attack_frame);
}

void fice_log_begin(FILE *f, const FiceGame *g)
{
    fprintf(f, "{\"max_hp\":{\"P1\":%d,\"P2\":%d},\"character_names\":{\"P1\":\"%s\",\"P2\":\"%s\"},"
            "\"stage_size\":{\"x\":%d,\"y\":%d},\"rounds\":[[", g->cfg.max_hp[0], g->cfg.max_hp[1],
            g->s.f[0].data->name, g->s.f[1].data->name, FICE_STAGE_W, FICE_STAGE_H);
}

void fice_log_frame(FILE *f, const FiceGame *g, FiceKey a, FiceKey b, bool first_in_round)
{
    const FiceFrame *delayed = fice_delayed_view(g);
    if (!first_in_round) fputc(',', f);
    fprintf(f, "{\"current_frame\":%d,\"remaining_frames\":%d,\"P1\":", g->s.frame,
            g->cfg.round_frames - g->s.frame);
    fighter(f, g, &g->s.f[0], a);
    fputs(",\"P2\":", f);
    fighter(f, g, &g->s.f[1], b);
    fprintf(f, ",\"_delayed\":{\"empty\":%s,\"frame\":%d", delayed->empty ? "true" : "false",
            delayed->empty ? -1 : delayed->frame);
    if (!delayed->empty) {
        fputs(",\"characters\":", f);
        delayed_observation(f, delayed);
    }
    fputs("}}", f);
}

void fice_log_next_round(FILE *f)
{
    fputs("],[", f);
}

void fice_log_end(FILE *f)
{
    fputs("]]}", f);
}
