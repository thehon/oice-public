#include "../fice.h"

#include <errno.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>

typedef struct { int32_t round; FiceKey keys[2]; } Input;

static int number(const char *text, int32_t *out) {
    char *end = NULL;
    long value;
    errno = 0;
    value = strtol(text, &end, 10);
    if (end == text || *end != '\0' || errno == ERANGE || value < INT32_MIN || value > INT32_MAX) return 0;
    *out = (int32_t)value;
    return 1;
}

static int keys(const char *text, FiceKey *out) {
    FiceKey value = 0U;
    const char *p;
    if (strcmp(text, "-") == 0) { *out = value; return 1; }
    for (p = text; *p != '\0'; ++p) {
        switch (*p) {
        case 'A': value = (FiceKey)(value | FICE_KEY_A); break;
        case 'B': value = (FiceKey)(value | FICE_KEY_B); break;
        case 'C': value = (FiceKey)(value | FICE_KEY_C); break;
        case 'U': value = (FiceKey)(value | FICE_KEY_U); break;
        case 'D': value = (FiceKey)(value | FICE_KEY_D); break;
        case 'L': value = (FiceKey)(value | FICE_KEY_L); break;
        case 'R': value = (FiceKey)(value | FICE_KEY_R); break;
        default: return 0;
        }
    }
    *out = value;
    return 1;
}

static int read_inputs(const char *path, Input **out, size_t *n_out) {
    FILE *stream = fopen(path, "r");
    Input *items = NULL;
    size_t count = 0U, capacity = 0U;
    char line[128];
    if (stream == NULL) return 0;
    while (fgets(line, (int)sizeof(line), stream) != NULL) {
        char *round = strtok(line, " \t\r\n");
        char *frame = strtok(NULL, " \t\r\n");
        char *p1 = strtok(NULL, " \t\r\n");
        char *p2 = strtok(NULL, " \t\r\n");
        Input item;
        (void)frame;
        if (round == NULL || frame == NULL || p1 == NULL || p2 == NULL || !number(round, &item.round) ||
            !keys(p1, &item.keys[0]) || !keys(p2, &item.keys[1])) goto bad;
        if (count == capacity) {
            Input *grown;
            capacity = capacity == 0U ? 1024U : capacity * 2U;
            grown = realloc(items, capacity * sizeof(*items));
            if (grown == NULL) goto bad;
            items = grown;
        }
        items[count++] = item;
    }
    (void)fclose(stream);
    *out = items;
    *n_out = count;
    return 1;
bad:
    free(items);
    (void)fclose(stream);
    return 0;
}

/* --replay has the game and the keys, so it fills entries 516-727
 * through the wire, the same way training does. --proto has neither
 * and leaves that tail zero. */
static int pack_ring(const FiceFrame *delayed, const Input *inputs, size_t round_start,
                     size_t at, int seat, FiceKey *ring) {
    int n_ring = 0;
    int i;
    if (delayed->empty || at < (size_t)FICE_DELAY) return 0;
    {
        size_t delayed_at = at - (size_t)FICE_DELAY;
        if (delayed_at < round_start) return 0;
        {
            int n = (int)(delayed_at - round_start) + 1;
            size_t hist_begin;
            if (n > FICE_INPUT_LIMIT) n = FICE_INPUT_LIMIT;
            hist_begin = delayed_at - (size_t)n + 1U;
            for (i = 0; i < n; ++i) ring[n_ring++] = inputs[hist_begin + (size_t)i].keys[seat];
            for (i = 0; i < FICE_DELAY; ++i)
                ring[n_ring++] = inputs[delayed_at + 1U + (size_t)i].keys[seat];
        }
    }
    return n_ring;
}

static void fill_projection(FiceGame *scratch, const FiceGame *live, int seat,
                            const Input *inputs, size_t round_start, size_t at, float *obs) {
    const FiceFrame *delayed = fice_delayed_view(live);
    FiceKey ring[FICE_INPUT_LIMIT + FICE_DELAY];
    float tail[FICE_OBS_V2_SIZE + 2];
    unsigned char wire[439];
    int n_ring = pack_ring(delayed, inputs, round_start, at, seat, ring);
    if (fice_wire_size() != (int)sizeof(wire) ||
        fice_wire_from_frame(delayed, seat, wire, (int)sizeof(wire)) != 0 ||
        fice_obs_project_wire(scratch, wire, (int)sizeof(wire), seat,
                              n_ring > 0 ? ring : NULL, n_ring, FICE_DELAY, tail) != 0) {
        memset(tail, 0, sizeof(tail));
        tail[FICE_OBS_V2_SIZE + 1] = (float)FICE_DELAY / 16.0f;
    }
    memcpy(obs + FICE_OBS_PROJ, tail, sizeof(tail));
}

static void print_vector(size_t frame, int self, const float *values) {
    int i;
    printf("%zu %d", frame, self);
    for (i = 0; i < FICE_OBS_V5_SIZE; ++i) printf(" %a", (double)values[i]);   /* the golden is the v5 row */
    putchar('\n');
}

static int replay(int argc, char **argv) {
    const char *chars = NULL, *c1 = NULL, *c2 = NULL, *key_path = NULL;
    int32_t frames = -1, rounds = -1, hp1 = 400, hp2 = 400;
    int i;
    Input *inputs;
    size_t n_inputs, at = 0U, call = 0U;
    FiceCharData p1, p2;
    FiceConfig cfg;
    FiceGame game;
    FiceGame scratch;
    char error[256];
    size_t round_start = 0U;
    for (i = 2; i < argc; i += 2) {
        if (i + 1 >= argc) return 2;
        if (strcmp(argv[i], "--chars") == 0) chars = argv[i + 1];
        else if (strcmp(argv[i], "--c1") == 0) c1 = argv[i + 1];
        else if (strcmp(argv[i], "--c2") == 0) c2 = argv[i + 1];
        else if (strcmp(argv[i], "--keys") == 0) key_path = argv[i + 1];
        else if (strcmp(argv[i], "--frames") == 0) { if (!number(argv[i + 1], &frames)) return 2; }
        else if (strcmp(argv[i], "--rounds") == 0) { if (!number(argv[i + 1], &rounds)) return 2; }
        else if (strcmp(argv[i], "--hp1") == 0) { if (!number(argv[i + 1], &hp1)) return 2; }
        else if (strcmp(argv[i], "--hp2") == 0) { if (!number(argv[i + 1], &hp2)) return 2; }
        else return 2;
    }
    if (chars == NULL || c1 == NULL || c2 == NULL || key_path == NULL || frames < 1 || rounds < 1 ||
        !read_inputs(key_path, &inputs, &n_inputs) || fice_load_char(chars, c1, &p1, error, (int)sizeof(error)) ||
        fice_load_char(chars, c2, &p2, error, (int)sizeof(error))) return 1;
    fice_config_default(&cfg);
    cfg.round_frames = frames; cfg.rounds = rounds; cfg.max_hp[0] = hp1; cfg.max_hp[1] = hp2;
    fice_init(&game, &cfg, &p1, &p2);
    fice_init(&scratch, &cfg, &p1, &p2);
    while (at < n_inputs) {
        float obs[FICE_OBS_SIZE];
        (void)fice_step(&game, inputs[at].keys[0], inputs[at].keys[1]);
        fice_obs_from_frame(fice_delayed_view(&game), 0, obs);
        fill_projection(&scratch, &game, 0, inputs, round_start, at, obs);
        print_vector(call, 0, obs);
        fice_obs_from_frame(fice_delayed_view(&game), 1, obs);
        fill_projection(&scratch, &game, 1, inputs, round_start, at, obs);
        print_vector(call, 1, obs);
        ++at; ++call;
        if (at < n_inputs && inputs[at].round != inputs[at - 1U].round) {
            fice_start_round(&game);
            round_start = at;
        }
    }
    free(inputs);
    return 0;
}

static int proto(int argc, char **argv) {
    const char *path = argc > 2 ? argv[2] : NULL;
    const char *chars = NULL;
    const char *c1 = NULL;
    const char *c2 = NULL;
    int cost[2];
    int i;
    FILE *in;
    size_t record = 0U;
    unsigned char wire[439];
    size_t read;
    if (path != NULL && path[0] == '-') return 2;
    for (i = 3; i < argc; i += 2) {
        if (i + 1 >= argc) return 2;
        if (strcmp(argv[i], "--chars") == 0) chars = argv[i + 1];
        else if (strcmp(argv[i], "--c1") == 0) c1 = argv[i + 1];
        else if (strcmp(argv[i], "--c2") == 0) c2 = argv[i + 1];
        else return 2;
    }
    if (path == NULL || chars == NULL || c1 == NULL || c2 == NULL) return 2;
    cost[0] = fice_super_cost(chars, c1);
    cost[1] = fice_super_cost(chars, c2);
    if (cost[0] < 0 || cost[1] < 0) return 1;
    in = fopen(path, "rb");
    if (in == NULL) return 1;
    if (fice_wire_size() != (int)sizeof(wire)) { (void)fclose(in); return 1; }
    while ((read = fread(wire, 1U, sizeof(wire), in)) != 0U) {
        float obs[FICE_OBS_SIZE];
        int seat;
        if (read != sizeof(wire)) { (void)fclose(in); return 1; }
        for (seat = 0; seat < 2; ++seat) {
            if (fice_obs_from_wire_pending(wire, (int)sizeof(wire), seat, NULL, NULL, cost[seat], obs)) {
                (void)fclose(in);
                return 1;
            }
            print_vector(record, seat, obs);
        }
        ++record;
    }
    (void)fclose(in);
    return 0;
}

/* Task 9.1e. Decision frames only. mismatches counts training's wire
 * projection against fice_proj_obs, which must be 0. stderr names the
 * fields that path loses against fice_obs_project. */
static int proj_twin(int argc, char **argv) {
    const char *chars = NULL, *c1 = NULL, *c2 = NULL, *key_path = NULL;
    int32_t frames = -1, rounds = -1, hp1 = 400, hp2 = 400;
    int i;
    Input *inputs;
    size_t n_inputs, at = 0U, call = 0U;
    FiceCharData p1, p2;
    FiceConfig cfg;
    FiceGame game;
    FiceGame scratch;
    FiceProj *proj;
    char error[256];
    size_t round_start = 0U;
    int mismatches = 0;
    int decisions = 0;
    int reported[FICE_OBS_V2_SIZE + 2];
    for (i = 2; i < argc; i += 2) {
        if (i + 1 >= argc) return 2;
        if (strcmp(argv[i], "--chars") == 0) chars = argv[i + 1];
        else if (strcmp(argv[i], "--c1") == 0) c1 = argv[i + 1];
        else if (strcmp(argv[i], "--c2") == 0) c2 = argv[i + 1];
        else if (strcmp(argv[i], "--keys") == 0) key_path = argv[i + 1];
        else if (strcmp(argv[i], "--frames") == 0) { if (!number(argv[i + 1], &frames)) return 2; }
        else if (strcmp(argv[i], "--rounds") == 0) { if (!number(argv[i + 1], &rounds)) return 2; }
        else if (strcmp(argv[i], "--hp1") == 0) { if (!number(argv[i + 1], &hp1)) return 2; }
        else if (strcmp(argv[i], "--hp2") == 0) { if (!number(argv[i + 1], &hp2)) return 2; }
        else return 2;
    }
    if (chars == NULL || c1 == NULL || c2 == NULL || key_path == NULL || frames < 1 || rounds < 1 ||
        !read_inputs(key_path, &inputs, &n_inputs) || fice_load_char(chars, c1, &p1, error, (int)sizeof(error)) ||
        fice_load_char(chars, c2, &p2, error, (int)sizeof(error))) return 1;
    proj = fice_proj_new();
    if (proj == NULL || fice_proj_load(proj, chars, c1, c2) != 0) {
        fice_proj_free(proj);
        free(inputs);
        return 1;
    }
    fice_config_default(&cfg);
    cfg.round_frames = frames; cfg.rounds = rounds; cfg.max_hp[0] = hp1; cfg.max_hp[1] = hp2;
    fice_init(&game, &cfg, &p1, &p2);
    fice_init(&scratch, &cfg, &p1, &p2);
    memset(reported, 0, sizeof(reported));
    if (fice_wire_size() != (int)sizeof(unsigned char[439])) {
        fice_proj_free(proj);
        free(inputs);
        return 1;
    }
    while (at < n_inputs) {
        (void)fice_step(&game, inputs[at].keys[0], inputs[at].keys[1]);
        if (call % 4U == 0U) {
            int seat;
            decisions++;
            for (seat = 0; seat < 2; ++seat) {
                const FiceFrame *delayed = fice_delayed_view(&game);
                FiceKey ring[FICE_INPUT_LIMIT + FICE_DELAY];
                FiceKey own_hist[FICE_INPUT_LIMIT];
                FiceKey own_keys[FICE_DELAY];
                float from_frame[FICE_OBS_V2_SIZE + 2];
                float from_train[FICE_OBS_V2_SIZE + 2];
                float from_wire[FICE_OBS_V2_SIZE + 2];
                unsigned char wire[439];
                int n_hist = 0;
                int n_ring = 0;
                int field;
                if (!delayed->empty && at >= (size_t)FICE_DELAY) {
                    size_t delayed_at = at - (size_t)FICE_DELAY;
                    if (delayed_at >= round_start) {
                        int n = (int)(delayed_at - round_start) + 1;
                        size_t hist_begin;
                        if (n > FICE_INPUT_LIMIT) n = FICE_INPUT_LIMIT;
                        hist_begin = delayed_at - (size_t)n + 1U;
                        for (i = 0; i < n; ++i) own_hist[i] = inputs[hist_begin + (size_t)i].keys[seat];
                        n_hist = n;
                        for (i = 0; i < FICE_DELAY; ++i)
                            own_keys[i] = inputs[delayed_at + 1U + (size_t)i].keys[seat];
                    }
                }
                fice_obs_project(&scratch, delayed, seat, FICE_DELAY,
                                 n_hist > 0 ? own_hist : NULL, n_hist,
                                 n_hist > 0 ? own_keys : NULL, from_frame);
                for (i = 0; i < n_hist; ++i) ring[n_ring++] = own_hist[i];
                for (i = 0; i < (n_hist > 0 ? FICE_DELAY : 0); ++i) ring[n_ring++] = own_keys[i];
                if (fice_wire_from_frame(delayed, seat, wire, (int)sizeof(wire)) != 0 ||
                    fice_obs_project_wire(&scratch, wire, (int)sizeof(wire), seat,
                                          n_ring > 0 ? ring : NULL, n_ring, FICE_DELAY, from_train) != 0 ||
                    fice_proj_obs(proj, wire, (int)sizeof(wire), seat,
                                  n_ring > 0 ? ring : NULL, n_ring, FICE_DELAY, from_wire) != 0) {
                    fice_proj_free(proj);
                    free(inputs);
                    return 1;
                }
                for (field = 0; field < FICE_OBS_V2_SIZE + 2; ++field) {
                    if (memcmp(&from_train[field], &from_wire[field], sizeof(float)) != 0)
                        mismatches++;
                    if (memcmp(&from_frame[field], &from_train[field], sizeof(float)) == 0) continue;
                    if (!reported[field]) {
                        reported[field] = 1;
                        fprintf(stderr, "proj-twin first seat %d field %d frame %a wire %a\n",
                                seat, field, (double)from_frame[field], (double)from_train[field]);
                    }
                }
            }
        }
        ++at; ++call;
        if (at < n_inputs && inputs[at].round != inputs[at - 1U].round) {
            fice_start_round(&game);
            round_start = at;
        }
    }
    fice_proj_free(proj);
    free(inputs);
    printf("PROJ TWIN decisions %d mismatches %d\n", decisions, mismatches);
    return 0;
}

int main(int argc, char **argv) {
    if (argc >= 3 && strcmp(argv[1], "--proto") == 0) return proto(argc, argv);
    if (argc >= 2 && strcmp(argv[1], "--replay") == 0) return replay(argc, argv);
    if (argc >= 2 && strcmp(argv[1], "--proj-twin") == 0) return proj_twin(argc, argv);
    fprintf(stderr, "usage: %s --proto WIRE --chars DIR --c1 X --c2 Y | --replay --chars DIR --c1 X --c2 Y --frames N "
            "--rounds N --keys FILE | --proj-twin --chars DIR --c1 X --c2 Y --frames N --rounds N --keys FILE\n",
            argv[0]);
    return 2;
}
