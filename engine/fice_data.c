#include "fice.h"
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

const char fice_state_names[4][8] = {"STAND", "CROUCH", "AIR", "DOWN"};
const char fice_action_names[FICE_NUM_ACTIONS][24] = {
    "NEUTRAL", "STAND", "FORWARD_WALK", "DASH", "BACK_STEP", "CROUCH", "JUMP", "FOR_JUMP", "BACK_JUMP", "AIR",
    "STAND_GUARD", "CROUCH_GUARD", "AIR_GUARD", "STAND_GUARD_RECOV", "CROUCH_GUARD_RECOV", "AIR_GUARD_RECOV",
    "STAND_RECOV", "CROUCH_RECOV", "AIR_RECOV", "CHANGE_DOWN", "DOWN", "RISE", "LANDING", "THROW_A", "THROW_B",
    "THROW_HIT", "THROW_SUFFER", "STAND_A", "STAND_B", "CROUCH_A", "CROUCH_B", "AIR_A", "AIR_B", "AIR_DA", "AIR_DB",
    "STAND_FA", "STAND_FB", "CROUCH_FA", "CROUCH_FB", "AIR_FA", "AIR_FB", "AIR_UA", "AIR_UB", "STAND_D_DF_FA",
    "STAND_D_DF_FB", "STAND_F_D_DFA", "STAND_F_D_DFB", "STAND_D_DB_BA", "STAND_D_DB_BB", "AIR_D_DF_FA", "AIR_D_DF_FB",
    "AIR_F_D_DFA", "AIR_F_D_DFB", "AIR_D_DB_BA", "AIR_D_DB_BB", "STAND_D_DF_FC"
};

static int fail(char *err, int errlen, const char *message) {
    if (err != NULL && errlen > 0) (void)snprintf(err, (size_t)errlen, "%s", message);
    return -1;
}
static int parse_int(const char *text, int32_t *out) {
    char *end = NULL; long value;
    errno = 0; value = strtol(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || value < INT32_MIN || value > INT32_MAX) return -1;
    *out = (int32_t)value; return 0;
}
static int split_fields(char *line, char **fields, int max_fields) {
    int count = 0; char *part = strtok(line, ",\r\n");
    while (part != NULL && count < max_fields) { fields[count++] = part; part = strtok(NULL, ",\r\n"); }
    return count;
}
static int state_id(const char *name) {
    for (int i = 0; i < 4; i++) if (strcmp(name, fice_state_names[i]) == 0) return i;
    return -1;
}
static int parse_motion(char **v, FiceMotion *m) {
    int32_t *ints[] = {&m->frame_number, &m->speed_x, &m->speed_y, &m->hit_area.left, &m->hit_area.right,
        &m->hit_area.top, &m->hit_area.bottom, &m->attack_hit_area.left, &m->attack_hit_area.right,
        &m->attack_hit_area.top, &m->attack_hit_area.bottom, &m->attack_speed_x, &m->attack_speed_y,
        &m->attack_start_up, &m->attack_active, &m->attack_hit_damage, &m->attack_guard_damage,
        &m->attack_start_add_energy, &m->attack_hit_add_energy, &m->attack_guard_add_energy,
        &m->attack_give_energy, &m->attack_impact_x, &m->attack_impact_y, &m->attack_give_guard_recov,
        &m->attack_type, &m->cancel_able_frame, &m->cancel_able_motion_level, &m->motion_level};
    (void)snprintf(m->name, sizeof(m->name), "%s", v[0]);
    for (int i = 0; i < 7; i++) if (parse_int(v[i + 1], ints[i]) != 0) return -1;
    if (state_id(v[8]) < 0) return -1;
    m->state = (FiceState)state_id(v[8]);
    for (int i = 7; i < 25; i++) if (parse_int(v[i + 2], ints[i]) != 0) return -1;
    m->attack_down_prop = strcasecmp(v[27], "true") == 0;
    for (int i = 25; i < 28; i++) if (parse_int(v[i + 3], ints[i]) != 0) return -1;
    m->control = strcasecmp(v[31], "true") == 0;
    m->landing_flag = strcasecmp(v[32], "true") == 0;
    return 0;
}

int fice_load_char(const char *chars_dir, const char *name, FiceCharData *out, char *err, int errlen) {
    char path[1024], line[4096], *fields[40]; FILE *motion, *settings; int rows = 0; int32_t setting[4];
    if (snprintf(path, sizeof(path), "%s/%s/Motion.csv", chars_dir, name) >=
        (int)sizeof(path)) {
        return fail(err, errlen, "Motion.csv path too long");
    }
    motion = fopen(path, "r"); if (motion == NULL) return fail(err, errlen, "cannot open Motion.csv");
    if (fgets(line, sizeof(line), motion) == NULL) {
        fclose(motion);
        return fail(err, errlen, "missing Motion.csv header");
    }
    while (fgets(line, sizeof(line), motion) != NULL) {
        FiceMotion parsed; int count = split_fields(line, fields, 40);
        if (count == 0) continue;
        if (count < 33 || rows >= FICE_NUM_ACTIONS) {
            fclose(motion);
            return fail(err, errlen, "invalid Motion.csv row count or field count");
        }
        if (strcmp(fields[0], fice_action_names[rows]) != 0) {
            fclose(motion);
            return fail(err, errlen, "Motion.csv action order mismatch");
        }
        if (parse_motion(fields, &parsed) != 0) {
            fclose(motion);
            return fail(err, errlen, "invalid Motion.csv field");
        }
        out->motions[rows++] = parsed;
    }
    fclose(motion); if (rows != FICE_NUM_ACTIONS) return fail(err, errlen, "Motion.csv must contain 56 rows");
    if (snprintf(path, sizeof(path), "%s/%s/gSetting.txt", chars_dir, name) >=
        (int)sizeof(path)) {
        return fail(err, errlen, "gSetting path too long");
    }
    settings = fopen(path, "r"); if (settings == NULL) return fail(err, errlen, "cannot open gSetting.txt");
    if (fgets(line, sizeof(line), settings) == NULL || split_fields(line, fields, 8) < 2 ||
        parse_int(fields[0], &setting[0]) != 0 || parse_int(fields[1], &setting[1]) != 0) {
        fclose(settings);
        return fail(err, errlen, "invalid graphic size");
    }
    if (fgets(line, sizeof(line), settings) == NULL || split_fields(line, fields, 8) < 4 ||
        parse_int(fields[0], &setting[2]) != 0 || parse_int(fields[2], &setting[3]) != 0 ||
        parse_int(fields[3], &out->graphic_adjust_initial_x[1]) != 0) {
        fclose(settings);
        return fail(err, errlen, "invalid graphic adjustment");
    }
    fclose(settings);
    (void)snprintf(out->name, sizeof(out->name), "%s", name);
    out->graphic_size_x = setting[0];
    out->graphic_size_y = setting[1];
    out->graphic_adjust_x = setting[2];
    out->graphic_adjust_initial_x[0] = setting[3];
    return 0;
}

int fice_super_cost(const char *chars_dir, const char *name)
{
    FiceCharData data;
    char error[256];
    if (fice_load_char(chars_dir, name, &data, error, (int)sizeof(error)) != 0) return -1;
    return -data.motions[FICE_A_STAND_D_DF_FC].attack_start_add_energy;
}
