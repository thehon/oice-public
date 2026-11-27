/* Task 18.3b. Rebuilds a behavioural-cloning game's observation rows by stepping the C engine through both seats'
 * recorded keys.
 *
 *   bc_materialize --chars DIR --c1 X --c2 Y --frames N --rounds R --seat S --in FILE --out FILE
 * [--hp1 N --hp2 N --energy1 N --energy2 N --action-repeat N --live-control 0|1]
 *
 * FILE lines: "<round> <frame> <key_p1> <key_p2> <label> <is_decision>", keys as engine bits (A1 B2 C4 U8 D16 L32
 * R64), label the seat's cc_action_id (-1 unmapped), is_decision 0 or 1. The output is "BCM1", int32 rows, int32
 * width, int32 mismatches, then per row int32 label, int32 round, int32 frame, 48 mask bytes (the 46 legal-action
 * bytes, then 2 zero), width float32. A row is every decision frame whose label is 0..41; mismatches counts
 * decision flags that disagree with the cc queue (they should be zero).
 *
 * The first line of every round is the env's opening frame (java_round_start, 1 in the env's default): the engine
 * steps it with the recorded keys, but it is not a policy frame, so it gets no row and no history. The env's own
 * bookkeeping is reset around it, so a macro the bot began on that frame shows as draining frames the cc queue
 * does not know: those are counted as mismatches and carry no row.
 * */
#include "../fice.h"
#include "../fice_bc_obs.h"
#include <errno.h>
#include <stdlib.h>
#include <string.h>

typedef struct { int32_t round, frame; FiceKey key[2]; int32_t label, decision; } Input;

static int number(const char *text, int32_t *out)
{
    char *end = NULL;
    long value;
    errno = 0;
    value = strtol(text, &end, 10);
    if (end == text || *end != '\0' || errno == ERANGE || value < INT32_MIN || value > INT32_MAX) return 0;
    *out = (int32_t)value;
    return 1;
}

static int read_inputs(const char *path, Input **out, size_t *n_out)
{
    FILE *stream = fopen(path, "r");
    Input *inputs = NULL;
    size_t size = 0U, capacity = 0U;
    char line[160];
    if (stream == NULL) return 0;
    while (fgets(line, (int)sizeof(line), stream) != NULL) {
        int32_t v[6];
        char *tok = strtok(line, " \t\r\n");
        int i;
        for (i = 0; i < 6; ++i) {
            if (tok == NULL || !number(tok, &v[i])) {
                fprintf(stderr, "invalid input line %zu\n", size + 1U);
                free(inputs);
                (void)fclose(stream);
                return 0;
            }
            tok = strtok(NULL, " \t\r\n");
        }
        if (size == capacity) {
            size_t next = capacity == 0U ? 1024U : capacity * 2U;
            Input *grown = realloc(inputs, next * sizeof(*inputs));
            if (grown == NULL) { free(inputs); (void)fclose(stream); return 0; }
            inputs = grown;
            capacity = next;
        }
        inputs[size].round = v[0];
        inputs[size].frame = v[1];
        inputs[size].key[0] = (FiceKey)v[2];
        inputs[size].key[1] = (FiceKey)v[3];
        inputs[size].label = v[4];
        inputs[size].decision = v[5];
        size++;
    }
    (void)fclose(stream);
    *out = inputs;
    *n_out = size;
    return 1;
}

static void usage(const char *program)
{
    fprintf(stderr, "usage: %s --chars DIR --c1 X --c2 Y --frames N --rounds R --seat S --in FILE --out FILE "
            "[--hp1 N --hp2 N --energy1 N --energy2 N --action-repeat N --live-control 0|1]\n", program);
}

int main(int argc, char **argv)
{
    const char *chars = NULL, *c1 = NULL, *c2 = NULL, *in_path = NULL, *out_path = NULL;
    int32_t frames = -1, rounds = -1, seat = -1, hp1 = 400, hp2 = 400, energy1 = 300, energy2 = 300, repeat = 4;
    int32_t live = 0;
    Input *inputs = NULL;
    size_t n_inputs = 0U, at = 0U, rows = 0U;
    int32_t mismatches = 0, width = FICE_OBS_V9_SIZE, round;
    FiceCharData p1, p2;
    char error[256];
    FiceConfig cfg;
    FiceGame *game;
    FiceBcSeat *tracker;
    FILE *out;
    float *row;
    int i;
    for (i = 1; i < argc; i += 2) {
        if (i + 1 >= argc) { usage(argv[0]); return 2; }
        if (strcmp(argv[i], "--chars") == 0) chars = argv[i + 1];
        else if (strcmp(argv[i], "--c1") == 0) c1 = argv[i + 1];
        else if (strcmp(argv[i], "--c2") == 0) c2 = argv[i + 1];
        else if (strcmp(argv[i], "--in") == 0) in_path = argv[i + 1];
        else if (strcmp(argv[i], "--out") == 0) out_path = argv[i + 1];
        else if (strcmp(argv[i], "--frames") == 0) { if (!number(argv[i + 1], &frames)) return 2; }
        else if (strcmp(argv[i], "--rounds") == 0) { if (!number(argv[i + 1], &rounds)) return 2; }
        else if (strcmp(argv[i], "--seat") == 0) { if (!number(argv[i + 1], &seat)) return 2; }
        else if (strcmp(argv[i], "--hp1") == 0) { if (!number(argv[i + 1], &hp1)) return 2; }
        else if (strcmp(argv[i], "--hp2") == 0) { if (!number(argv[i + 1], &hp2)) return 2; }
        else if (strcmp(argv[i], "--energy1") == 0) { if (!number(argv[i + 1], &energy1)) return 2; }
        else if (strcmp(argv[i], "--energy2") == 0) { if (!number(argv[i + 1], &energy2)) return 2; }
        else if (strcmp(argv[i], "--action-repeat") == 0) { if (!number(argv[i + 1], &repeat)) return 2; }
        else if (strcmp(argv[i], "--live-control") == 0) {
            if (!number(argv[i + 1], &live) || (live != 0 && live != 1)) { usage(argv[0]); return 2; }
        }
        else { usage(argv[0]); return 2; }
    }
    if (chars == NULL || c1 == NULL || c2 == NULL || in_path == NULL || out_path == NULL || frames < 1 || rounds < 1 ||
        (seat != 0 && seat != 1) || hp1 < 1 || hp2 < 1 || energy1 < 0 || energy2 < 0 || repeat < 1) {
        usage(argv[0]);
        return 2;
    }
    if (!read_inputs(in_path, &inputs, &n_inputs)) { perror("input file"); return 1; }
    if (fice_load_char(chars, c1, &p1, error, (int)sizeof(error)) != 0 ||
        fice_load_char(chars, c2, &p2, error, (int)sizeof(error)) != 0) {
        fprintf(stderr, "character load failed: %s\n", error);
        free(inputs);
        return 1;
    }
    fice_config_default(&cfg);
    cfg.round_frames = frames;
    cfg.rounds = rounds;
    cfg.max_hp[0] = hp1;
    cfg.max_hp[1] = hp2;
    cfg.max_energy[0] = energy1;
    cfg.max_energy[1] = energy2;
    game = (FiceGame *)calloc(1, sizeof(*game));
    tracker = (FiceBcSeat *)calloc(1, sizeof(*tracker));
    row = (float *)calloc((size_t)width, sizeof(float));
    out = fopen(out_path, "wb");
    if (game == NULL || tracker == NULL || row == NULL || out == NULL) { perror("setup"); free(inputs); return 1; }
    fice_init(game, &cfg, &p1, &p2);
    fice_bc_init(tracker, seat, repeat);
    fice_bc_set_live_control(tracker, live);
    (void)fwrite("BCM1", 1, 4, out);
    (void)fwrite(&rows, sizeof(int32_t), 1, out);   /* patched at the end */
    (void)fwrite(&width, sizeof(int32_t), 1, out);
    (void)fwrite(&mismatches, sizeof(int32_t), 1, out);
    for (round = 0; round < rounds; ++round) {
        int first = 1;
        while (at < n_inputs && inputs[at].round < round) at++;
        while (at < n_inputs && inputs[at].round == round) {
            const Input *in = &inputs[at];
            FiceStatus status;
            int decides = fice_bc_decides(tracker) ? 1 : 0;
            if (first) {   /* the opening frame: engine only */
                status = fice_step(game, in->key[0], in->key[1]);
                first = 0;
                at++;
                if (status != FICE_RUNNING) break;
                continue;
            }
            fice_bc_observe(tracker, game, row);
            if (decides != in->decision) mismatches++;
            if (decides && in->decision && in->label >= 0 && in->label < FICE_NUM_ISSUABLE) {
                int32_t head[3];
                head[0] = in->label;
                head[1] = round;
                head[2] = in->frame;
                unsigned char mask[48];
                memset(mask, 0, sizeof(mask));
                fice_bc_mask(tracker, game, mask);
                (void)fwrite(head, sizeof(int32_t), 3, out);
                (void)fwrite(mask, 1, sizeof(mask), out);
                (void)fwrite(row, sizeof(float), (size_t)width, out);
                rows++;
            }
            fice_bc_issue(tracker, game, decides, decides && in->decision ? in->label : -1, in->key[seat]);
            status = fice_step(game, in->key[0], in->key[1]);
            first = 0;
            at++;
            if (status != FICE_RUNNING) {
                if (at < n_inputs && inputs[at].round == round) {
                    fprintf(stderr, "C round %d ended at frame %d, the record has more\n", round + 1, game->s.frame);
                    while (at < n_inputs && inputs[at].round == round) at++;
                }
                break;
            }
        }
        if (first) fprintf(stderr, "the record ran out before round %d\n", round + 1);
        if (round + 1 < rounds) {
            fice_start_round(game);
            fice_bc_round_reset(tracker);
        }
    }
    (void)fseek(out, 4, SEEK_SET);
    {
        int32_t n = (int32_t)rows;
        (void)fwrite(&n, sizeof(int32_t), 1, out);
        (void)fwrite(&width, sizeof(int32_t), 1, out);
        (void)fwrite(&mismatches, sizeof(int32_t), 1, out);
    }
    (void)fclose(out);
    fprintf(stderr, "rows %zu mismatches %d\n", rows, (int)mismatches);
    free(inputs);
    free(game);
    free(tracker);
    free(row);
    return 0;
}
