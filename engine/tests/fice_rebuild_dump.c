/* Task 8.10c. Decode one wire per stdin line through fice_state_from_wire
 * and print the rebuilt frame. A line is hex, or "-" for an empty wire.
 * Delay 0: this is the state the rebuild claims to know, before catch-up. */
#include "../fice.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int unhex(const char *text, unsigned char *out, int n)
{
    int i;
    if ((int)strlen(text) != n * 2) return -1;
    for (i = 0; i < n; ++i) {
        int h, l;
        char hi = text[i * 2], lo = text[i * 2 + 1];
        if (hi >= '0' && hi <= '9') h = hi - '0';
        else if (hi >= 'a' && hi <= 'f') h = hi - 'a' + 10;
        else return -1;
        if (lo >= '0' && lo <= '9') l = lo - '0';
        else if (lo >= 'a' && lo <= 'f') l = lo - 'a' + 10;
        else return -1;
        out[i] = (unsigned char)((h << 4) | l);
    }
    return 0;
}

static void hitbox(const FiceFighter *p, int32_t *left, int32_t *right, int32_t *top, int32_t *bottom)
{
    const FiceMotion *m = &p->data->motions[p->action];
    *left = p->front ? p->x + m->hit_area.left : p->x + p->data->graphic_size_x - m->hit_area.right;
    *right = p->front ? p->x + m->hit_area.right : p->x + p->data->graphic_size_x - m->hit_area.left;
    *top = p->y + m->hit_area.top;
    *bottom = p->y + m->hit_area.bottom;
}

static void attack_json(FILE *out, const FiceAttack *a, int present)
{
    if (!present) {
        fputs("null", out);
        return;
    }
    fprintf(out,
            "{\"attack_type\":%d,\"hit_damage\":%d,\"speed_x\":%d,\"speed_y\":%d,"
            "\"active\":%d,\"current_frame\":%d,\"left\":%d,\"right\":%d,\"top\":%d,\"bottom\":%d}",
            a->attack_type, a->hit_damage, a->speed_x, a->speed_y, a->active, a->current_frame,
            a->current_hit_area.left, a->current_hit_area.right, a->current_hit_area.top,
            a->current_hit_area.bottom);
}

static void fighter_json(FILE *out, const FiceFighter *p)
{
    int32_t left, right, top, bottom;
    hitbox(p, &left, &right, &top, &bottom);
    fprintf(out,
            "{\"x\":%d,\"y\":%d,\"hp\":%d,\"energy\":%d,\"speed_x\":%d,\"speed_y\":%d,"
            "\"remaining_frame\":%d,\"state\":%d,\"action\":%d,\"front\":%d,"
            "\"control\":%d,\"hit_confirm\":%d,\"hit_count\":%d,\"last_hit_frame\":%d,"
            "\"has_attack\":%d,\"left\":%d,\"right\":%d,\"top\":%d,\"bottom\":%d,\"attack\":",
            p->x, p->y, p->hp, p->energy, p->speed_x, p->speed_y, p->remaining_frame,
            (int)p->state, (int)p->action, p->front ? 1 : 0, p->control ? 1 : 0,
            p->hit_confirm ? 1 : 0, p->hit_count, p->last_hit_frame, p->has_attack ? 1 : 0,
            left, right, top, bottom);
    attack_json(out, &p->attack, p->has_attack);
    fputc('}', out);
}

static void dump_game(const FiceGame *g)
{
    int i, first;
    fputs("{\"ok\":1,\"empty\":0,\"frame\":", stdout);
    fprintf(stdout, "%d,\"round\":%d,\"P1\":", g->s.frame, g->s.round);
    fighter_json(stdout, &g->s.f[0]);
    fputs(",\"P2\":", stdout);
    fighter_json(stdout, &g->s.f[1]);
    fputs(",\"proj\":[", stdout);
    first = 1;
    for (i = 0; i < g->s.n_proj; ++i) {
        if (!first) fputc(',', stdout);
        first = 0;
        fprintf(stdout,
                "{\"player\":%d,\"attack_type\":%d,\"hit_damage\":%d,\"speed_x\":%d,\"speed_y\":%d,"
                "\"active\":%d,\"current_frame\":%d,\"left\":%d,\"right\":%d,\"top\":%d,\"bottom\":%d}",
                g->s.proj[i].player_number ? 0 : 1, g->s.proj[i].attack_type, g->s.proj[i].hit_damage,
                g->s.proj[i].speed_x, g->s.proj[i].speed_y, g->s.proj[i].active, g->s.proj[i].current_frame,
                g->s.proj[i].current_hit_area.left, g->s.proj[i].current_hit_area.right,
                g->s.proj[i].current_hit_area.top, g->s.proj[i].current_hit_area.bottom);
    }
    fputs("]}\n", stdout);
}

int main(int argc, char **argv)
{
    const char *chars = NULL, *c1 = NULL, *c2 = NULL;
    FiceCharData p1, p2;
    FiceConfig cfg;
    FiceGame game;
    char err[256];
    char line[1200];
    int wire_n;
    int i;
    for (i = 1; i < argc; i += 2) {
        if (i + 1 >= argc) return 2;
        if (strcmp(argv[i], "--chars") == 0) chars = argv[i + 1];
        else if (strcmp(argv[i], "--c1") == 0) c1 = argv[i + 1];
        else if (strcmp(argv[i], "--c2") == 0) c2 = argv[i + 1];
        else return 2;
    }
    if (chars == NULL || c1 == NULL || c2 == NULL) return 2;
    if (fice_load_char(chars, c1, &p1, err, (int)sizeof(err)) != 0 ||
        fice_load_char(chars, c2, &p2, err, (int)sizeof(err)) != 0) {
        fprintf(stderr, "rebuild dump: %s\n", err);
        return 1;
    }
    fice_config_default(&cfg);
    fice_init(&game, &cfg, &p1, &p2);
    wire_n = fice_wire_size();
    while (fgets(line, (int)sizeof(line), stdin) != NULL) {
        unsigned char wire[512];
        char *nl = strchr(line, '\n');
        FiceGame decoded;
        if (nl != NULL) *nl = '\0';
        if (line[0] == '\0' || strcmp(line, "-") == 0) {
            fputs("{\"ok\":1,\"empty\":1}\n", stdout);
            continue;
        }
        if (unhex(line, wire, wire_n) != 0) {
            fputs("{\"ok\":0,\"error\":\"hex\"}\n", stdout);
            continue;
        }
        decoded = game;
        if (fice_state_from_wire(&decoded, 0, wire, wire_n, 0, NULL, 0, NULL, NULL, 0, NULL, NULL) != 0) {
            fputs("{\"ok\":0,\"error\":\"wire\"}\n", stdout);
            continue;
        }
        dump_game(&decoded);
    }
    return 0;
}
