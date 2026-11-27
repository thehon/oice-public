#include "../fice.h"
#include <errno.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { int32_t round, frame; FiceKey key[2]; } Input;

static int number(const char *text, int32_t *out)
{
    char *end = NULL;
    errno = 0;
    long value = strtol(text, &end, 10);
    if (end == text || *end != '\0' || errno == ERANGE || value < INT32_MIN || value > INT32_MAX) return 0;
    *out = (int32_t)value; return 1;
}

static int parse_keys(const char *text, FiceKey *out)
{
    FiceKey key = 0U;
    if (strcmp(text, "-") == 0) { *out = key; return 1; }
    for (const char *p = text; *p != '\0'; ++p) {
        switch (*p) {
        case 'A': key = (FiceKey)(key | FICE_KEY_A); break;
        case 'B': key = (FiceKey)(key | FICE_KEY_B); break;
        case 'C': key = (FiceKey)(key | FICE_KEY_C); break;
        case 'U': key = (FiceKey)(key | FICE_KEY_U); break;
        case 'D': key = (FiceKey)(key | FICE_KEY_D); break;
        case 'L': key = (FiceKey)(key | FICE_KEY_L); break;
        case 'R': key = (FiceKey)(key | FICE_KEY_R); break;
        default: return 0;
        }
    }
    *out = key; return 1;
}

static int read_inputs(const char *path, Input **out, size_t *n_out)
{
    FILE *stream = fopen(path, "r");
    if (stream == NULL) return 0;
    Input *inputs = NULL; size_t size = 0U, capacity = 0U; char line[128];
    while (fgets(line, (int)sizeof(line), stream) != NULL) {
        char *round = strtok(line, " \t\r\n"), *frame = strtok(NULL, " \t\r\n");
        char *p1 = strtok(NULL, " \t\r\n"), *p2 = strtok(NULL, " \t\r\n");
        Input input;
        if (round == NULL || frame == NULL || p1 == NULL || p2 == NULL || !number(round, &input.round) ||
            !number(frame, &input.frame) || !parse_keys(p1, &input.key[0]) || !parse_keys(p2, &input.key[1])) {
            fprintf(stderr, "invalid key line %zu\n", size + 1U); free(inputs); (void)fclose(stream); return 0;
        }
        if (size == capacity) {
            size_t next = capacity == 0U ? 1024U : capacity * 2U;
            Input *grown = realloc(inputs, next * sizeof(*inputs));
            if (grown == NULL) { free(inputs); (void)fclose(stream); return 0; }
            inputs = grown; capacity = next;
        }
        inputs[size++] = input;
    }
    (void)fclose(stream); *out = inputs; *n_out = size; return 1;
}

static void usage(const char *program)
{
    fprintf(stderr, "usage: %s --chars DIR --c1 X --c2 Y --frames N --rounds R --keys FILE "
            "--out FILE [--hp1 N --hp2 N --energy1 N --energy2 N]\n", program);
}

int main(int argc, char **argv)
{
    const char *chars = NULL, *c1 = NULL, *c2 = NULL, *key_path = NULL, *out_path = NULL;
    int32_t frames = -1, rounds = -1, hp1 = 400, hp2 = 400, energy1 = 300, energy2 = 300;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 >= argc) { usage(argv[0]); return 2; }
        if (strcmp(argv[i], "--chars") == 0) chars = argv[i + 1];
        else if (strcmp(argv[i], "--c1") == 0) c1 = argv[i + 1];
        else if (strcmp(argv[i], "--c2") == 0) c2 = argv[i + 1];
        else if (strcmp(argv[i], "--frames") == 0) { if (!number(argv[i + 1], &frames)) return 2; }
        else if (strcmp(argv[i], "--rounds") == 0) { if (!number(argv[i + 1], &rounds)) return 2; }
        else if (strcmp(argv[i], "--hp1") == 0) { if (!number(argv[i + 1], &hp1)) return 2; }
        else if (strcmp(argv[i], "--hp2") == 0) { if (!number(argv[i + 1], &hp2)) return 2; }
        else if (strcmp(argv[i], "--energy1") == 0) { if (!number(argv[i + 1], &energy1)) return 2; }
        else if (strcmp(argv[i], "--energy2") == 0) { if (!number(argv[i + 1], &energy2)) return 2; }
        else if (strcmp(argv[i], "--keys") == 0) key_path = argv[i + 1];
        else if (strcmp(argv[i], "--out") == 0) out_path = argv[i + 1];
        else { usage(argv[0]); return 2; }
    }
    if (chars == NULL || c1 == NULL || c2 == NULL || key_path == NULL || out_path == NULL ||
        frames < 1 || rounds < 1 || hp1 < 1 || hp2 < 1 || energy1 < 0 || energy2 < 0) {
        usage(argv[0]); return 2;
    }
    Input *inputs = NULL; size_t n_inputs = 0U;
    if (!read_inputs(key_path, &inputs, &n_inputs)) { perror("key file"); return 1; }
    FiceCharData p1, p2; char error[256];
    if (fice_load_char(chars, c1, &p1, error, (int)sizeof(error)) != 0 ||
        fice_load_char(chars, c2, &p2, error, (int)sizeof(error)) != 0) {
        fprintf(stderr, "character load failed: %s\n", error); free(inputs); return 1;
    }
    bool write_log = strcmp(out_path, "-") != 0;
    FILE *out = write_log ? fopen(out_path, "w") : NULL;
    if (write_log && out == NULL) { perror("output file"); free(inputs); return 1; }
    FiceConfig cfg; fice_config_default(&cfg); cfg.round_frames = frames; cfg.rounds = rounds;
    cfg.max_hp[0] = hp1; cfg.max_hp[1] = hp2;
    cfg.max_energy[0] = energy1; cfg.max_energy[1] = energy2;
    FiceGame game; fice_init(&game, &cfg, &p1, &p2);
    if (write_log) fice_log_begin(out, &game);
    clock_t start = clock(); size_t at = 0U, stepped = 0U;
    for (int32_t round = 0; round < rounds; ++round) {
        bool first = true;
        while (at < n_inputs && inputs[at].round < round) at++;
        while (at < n_inputs && inputs[at].round == round) {
            FiceStatus status = fice_step(&game, inputs[at].key[0], inputs[at].key[1]);
            if (write_log) fice_log_frame(out, &game, inputs[at].key[0], inputs[at].key[1], first);
            first = false; stepped++; at++;
            if (status != FICE_RUNNING) {
                if (at < n_inputs && inputs[at].round == round) {
                    fprintf(stderr, "C round %d ended at frame %d, Java has more\n", round + 1, game.s.frame);
                    while (at < n_inputs && inputs[at].round == round) at++;
                }
                break;
            }
        }
        if (first) fprintf(stderr, "Java keys ran out before round %d\n", round + 1);
        if (round + 1 < rounds) {
            if (write_log) fice_log_next_round(out);
            fice_start_round(&game);
        }
    }
    if (write_log) { fice_log_end(out); (void)fclose(out); }
    clock_t elapsed = clock() - start;
    if (elapsed > 0) fprintf(stderr, "%.0f frames/s\n", (double)stepped * (double)CLOCKS_PER_SEC / (double)elapsed);
    free(inputs); return 0;
}
