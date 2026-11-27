/* F6 Task 1: see fice_policy.h. Not part of libfice.a's SRC list -- see the
 * header comment for why -- so it is compiled and linked directly into
 * whatever consumes it (libfice.so's PIC objects; engine/tests/env_eval.c
 * and engine/tests/test_policy.c as extra sources). */
#include "fice_policy.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fice.h"

/* One translation unit, per D2: PufferLib's own CPU forward pass, not a
 * second reimplementation. This is also the only place engine/ reaches
 * outside itself into third_party/ -- deliberate, see fice_policy.h. */
#include "../third_party/PufferLib/src/puffercpu.c"

/* One residual block's tensors, pointing into the weight buffer: LN gamma, LN beta, fc1 (H x H), fc2 (H x H). */
struct FiceResBlock {
    float *ln_w;
    float *ln_b;
    float *fc1;
    float *fc2;
};

struct FicePolicy {
    PufferNet *net;
    Weights *weights;
    int hidden_size;
    int num_layers;
    int obs_size;    /* floats this net reads; FICE_OBS_V2_SIZE for an observation-v2 policy */
    int obs_spec;
    int stochastic;  /* sidecar's sampling: "sample" (1) or "argmax" (0). */
    float temperature; /* sidecar temperature, default 1. Argmax ignores it. */
    /* Task 8.4. mlp is Linear, GELU, Linear, LayerNorm. fc1 is net->encoder.
     * ln_w/ln_b point into the weight buffer. enc_out is the mingru input. */
    int mlp;
    Linear *fc2;
    float *ln_w;
    float *ln_b;
    float *enc_out;
    /* Masked softmax of the last fice_policy_act. observe leaves it.
     * A batched policy keeps one vector per row in row_probs instead,
     * and last_probs stays unused there. */
    float last_probs[FICE_NUM_MACROS];
    /* Task 16.1b. 1 lets this net pick the four hold actions (42 to 45); 0 masks them,
     * whatever the env's mask says. A 42-wide checkpoint is always 0. */
    int hold_actions;
    /* Task 18.1c. Sidecar cadence_mode ("cc" is 1, absent or "repeat" is 0) and use_live_control. */
    int cadence_cc;
    int use_live_control;
    /* Task 8.1b. Zero on a fice_policy_load policy: that loader's body
     * does not set these, and its forward still goes through puffercpu. */
    int shared_weights;
    float *row_probs;
    int *active_idx;
    /* Task 18.2c2. arch "resmlp" (FICE_ABI_RESMLP): the stem above, then L pre-LN residual blocks, an output LayerNorm
     * and the fused 46+1 decoder. Feedforward: net->mingru is NULL, observe is a no-op and no state is carried. rx,
     * rt and rh
     * are rows x hidden scratch (the running x, a LayerNorm output, the block's hidden layer). forwards counts rows run
     * through the net (a test reads it through fice_policy_forward_count). */
    int resmlp;
    struct FiceResBlock *blocks;
    float *out_ln_w;
    float *out_ln_b;
    float *rx;
    float *rt;
    float *rh;
    long forwards;
};

static void set_err(char *err, int errlen, const char *fmt, ...) {
    va_list ap;
    if (err == NULL || errlen <= 0) return;
    va_start(ap, fmt);
    vsnprintf(err, (size_t)errlen, fmt, ap);
    va_end(ap);
}

static char *read_file(const char *path) {
    FILE *f = fopen(path, "rb");
    long size;
    char *buf;
    size_t n;
    if (f == NULL) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    size = ftell(f);
    if (size < 0) { fclose(f); return NULL; }
    rewind(f);
    buf = malloc((size_t)size + 1);
    if (buf == NULL) { fclose(f); return NULL; }
    n = fread(buf, 1, (size_t)size, f);
    fclose(f);
    buf[n] = '\0';
    return buf;
}

/* Minimal, deliberately narrow parsing for a sidecar this project's own
 * tooling writes (F6 Task 4's checkpoint saver). Not a general JSON parser:
 * it finds "key" and reads the value that immediately follows, which is
 * sufficient and exact for the fixed schema in fice_policy.h. */
static const char *skip_ws_colon(const char *p) {
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == ':') p++;
    return p;
}

static int find_key(const char *text, const char *key, const char **value) {
    char pattern[64];
    const char *p;
    snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    p = strstr(text, pattern);
    if (p == NULL) return 0;
    p += strlen(pattern);
    *value = skip_ws_colon(p);
    return 1;
}

static int json_long(const char *text, const char *key, long *out) {
    const char *v;
    char *end;
    long val;
    if (!find_key(text, key, &v)) return 0;
    val = strtol(v, &end, 10);
    if (end == v) return 0;
    *out = val;
    return 1;
}

/* 1 found, 0 absent, -1 present but not a float. */
static int json_float(const char *text, const char *key, float *out) {
    const char *v;
    char *end;
    float val;
    if (!find_key(text, key, &v)) return 0;
    val = strtof(v, &end);
    if (end == v) return -1;
    *out = val;
    return 1;
}

static int json_str(const char *text, const char *key, char *out, int outlen) {
    const char *v;
    int i = 0;
    if (!find_key(text, key, &v)) return 0;
    if (*v != '"') return 0;
    v++;
    while (*v != '\0' && *v != '"' && i + 1 < outlen) out[i++] = *v++;
    out[i] = '\0';
    return *v == '"';
}

/* 1 found, 0 absent, -1 present but not a string. */
static int json_str_opt(const char *text, const char *key, char *out, int outlen) {
    const char *v;
    int i = 0;
    if (!find_key(text, key, &v)) return 0;
    if (*v != '"') return -1;
    v++;
    while (*v != '\0' && *v != '"' && i + 1 < outlen) out[i++] = *v++;
    out[i] = '\0';
    if (*v != '"') return -1;
    return 1;
}

/* act_sizes is always a single-element array [N] in this project (NUM_ATNS
 * == 1, one discrete head); reject anything else rather than misreading a
 * second element. */
static int json_single_act_size(const char *text, long *out) {
    const char *v;
    char *end;
    long val;
    if (!find_key(text, "act_sizes", &v)) return 0;
    if (*v != '[') return 0;
    v++;
    val = strtol(v, &end, 10);  /* strtol itself skips leading whitespace, incl. '\n'. */
    if (end == v) return 0;
    end = (char *)skip_ws_colon(end);
    if (*end != ']') return 0;
    *out = val;
    return 1;
}

/* 1 true, 0 false or absent, -1 present but neither. */
static int json_flag(const char *text, const char *key) {
    const char *v;
    if (!find_key(text, key, &v)) return 0;
    if (strncmp(v, "true", 4) == 0) return 1;
    if (strncmp(v, "false", 5) == 0) return 0;
    return -1;
}

static int puf_align8_(int n) {
    return (n + 7) & ~7;
}

/* Mirrors puffercpu.c's own static puffernet_weight_count -- unreachable
 * here because it is compiled out unless PUFFERCPU_EVAL_MAIN is defined,
 * which pulls in an env header and a CLI main() this file has no use for.
 * Discrete-only (this project has no continuous action head), so the
 * log_std branch puffercpu.c's version carries is omitted, not ported. */
static int fice_weight_count(int input_dim, int hidden, int layers, int act_n, int mlp) {
    int n = 0;
    int l;
    /* fc1, or the whole linear encoder. */
    n = puf_align8_(n + hidden * input_dim);
    if (mlp) {
        n = puf_align8_(n + hidden * hidden);
        n = puf_align8_(n + hidden);
        n = puf_align8_(n + hidden);
    }
    n = puf_align8_(n + (act_n + 1) * hidden);
    for (l = 0; l < layers; ++l) {
        n = puf_align8_(n + 3 * hidden * hidden);
    }
    return n;
}

/* Task 18.2c2. eval/research/18.2/DESIGN_RESMLP.md section 2: stem (fc1, fc2, LN gamma, LN beta), the fused 46+1
 * decoder, then
 * per block LN gamma, LN beta, fc1, fc2, then the output LayerNorm. Every tensor starts on 8 floats, bias-free
 * matrices. */
int fice_resmlp_weight_count(int obs_size, int hidden, int layers) {
    int n = 0;
    int l;
    n = puf_align8_(n + hidden * obs_size);
    n = puf_align8_(n + hidden * hidden);
    n = puf_align8_(n + hidden);
    n = puf_align8_(n + hidden);
    n = puf_align8_(n + (FICE_NUM_MACROS + 1) * hidden);
    for (l = 0; l < layers; ++l) {
        n = puf_align8_(n + hidden);
        n = puf_align8_(n + hidden);
        n = puf_align8_(n + hidden * hidden);
        n = puf_align8_(n + hidden * hidden);
    }
    n = puf_align8_(n + hidden);
    n = puf_align8_(n + hidden);
    return n;
}

/* The size of a 42-wide checkpoint file (the only kind before 16.1b). */
int fice_policy_weight_count(int input_dim, int hidden, int layers, int mlp) {
    return fice_weight_count(input_dim, hidden, layers, FICE_NUM_ISSUABLE, mlp);
}

/* The size of a 46-wide checkpoint file, and of every loaded policy's own buffer. */
int fice_policy_weight_count_macros(int input_dim, int hidden, int layers, int mlp) {
    return fice_weight_count(input_dim, hidden, layers, FICE_NUM_MACROS, mlp);
}

/* Task 16.1b. A 42-wide file in the 46-wide layout: the decoder's rows 0 to 41
 * stay, rows 42 to 45 are new (zero), and the old row 42 (the value) moves to
 * row 46. Every tensor after the decoder moves with the new alignment. The tap
 * rows (copy init for a warm start) are 16.2's tools/pad_actions.py, not this:
 * a padded old checkpoint is masked, so its new rows are never read. */
static void relayout_42_to_46(const float *src, float *dst, int input_dim, int hidden, int layers, int mlp) {
    int before = puf_align8_(hidden * input_dim);
    int old_dec, new_dec;
    int tail_src, tail_dst, total_old;
    if (mlp) {
        before = puf_align8_(before + hidden * hidden);
        before = puf_align8_(before + hidden);
        before = puf_align8_(before + hidden);
    }
    old_dec = puf_align8_(before + (FICE_NUM_ISSUABLE + 1) * hidden);
    new_dec = puf_align8_(before + (FICE_NUM_MACROS + 1) * hidden);
    memcpy(dst, src, (size_t)before * sizeof(float));
    memcpy(dst + before, src + before, (size_t)FICE_NUM_ISSUABLE * (size_t)hidden * sizeof(float));
    memset(dst + before + (size_t)FICE_NUM_ISSUABLE * hidden, 0,
           (size_t)FICE_NUM_HOLDS * (size_t)hidden * sizeof(float));
    memcpy(dst + before + (size_t)FICE_NUM_MACROS * hidden,
           src + before + (size_t)FICE_NUM_ISSUABLE * hidden, (size_t)hidden * sizeof(float));
    memset(dst + before + (size_t)(FICE_NUM_MACROS + 1) * hidden, 0,
           (size_t)(new_dec - before - (FICE_NUM_MACROS + 1) * hidden) * sizeof(float));
    total_old = fice_weight_count(input_dim, hidden, layers, FICE_NUM_ISSUABLE, mlp);
    tail_src = old_dec;
    tail_dst = new_dec;
    memcpy(dst + tail_dst, src + tail_src, (size_t)(total_old - tail_src) * sizeof(float));
}

static void sidecar_path_for(const char *weights_path, char *out, size_t outlen) {
    size_t plen = strlen(weights_path);
    if (plen >= 4 && strcmp(weights_path + plen - 4, ".bin") == 0) {
        snprintf(out, outlen, "%.*s.json", (int)(plen - 4), weights_path);
    } else {
        snprintf(out, outlen, "%s.json", weights_path);
    }
}

/* Task 8.4. Same weight order as the trainer: fc1, fc2, ln gamma, ln beta,
 * then the decoder and MinGRU. fc1 is stored as net->encoder so free_puffernet
 * releases it. */
static PufferNet *make_fice_mlp(Weights *weights, int rows, int input_dim, int hidden, int layers,
                                Linear **fc2, float **ln_w, float **ln_b, float **enc_out) {
    PufferNet *net = calloc(1, sizeof(PufferNet));
    int logit_sizes[1];
    if (net == NULL) return NULL;
    net->num_agents = rows;
    net->obs = calloc((size_t)rows * (size_t)input_dim, sizeof(float));
    net->is_continuous = 0;
    net->num_actions = 1;
    logit_sizes[0] = FICE_NUM_MACROS;
    net->encoder = make_linear(weights, rows, input_dim, hidden);
    *fc2 = make_linear(weights, rows, hidden, hidden);
    *ln_w = get_weights_aligned(weights, hidden);
    *ln_b = get_weights_aligned(weights, hidden);
    *enc_out = calloc((size_t)rows * (size_t)hidden, sizeof(float));
    net->decoder = make_linear(weights, rows, hidden, FICE_NUM_MACROS + 1);
    net->mingru = make_mingru(weights, rows, hidden, layers);
    net->multidiscrete = make_multidiscrete(rows, logit_sizes, 1);
    return net;
}

/* Task 18.2c2. The first five tensors are the mlp encoder's walk (fc1, fc2, LN gamma, LN beta, decoder); the blocks
 * and the
 * output LayerNorm follow. No MinGRU is made, so net->mingru stays NULL. */
static PufferNet *make_fice_resmlp(Weights *weights, int rows, int input_dim, int hidden, int layers,
                                   Linear **fc2, float **ln_w, float **ln_b, float **enc_out,
                                   struct FiceResBlock **blocks, float **out_w, float **out_b) {
    PufferNet *net = calloc(1, sizeof(PufferNet));
    int logit_sizes[1];
    int l;
    if (net == NULL) return NULL;
    net->num_agents = rows;
    net->obs = calloc((size_t)rows * (size_t)input_dim, sizeof(float));
    net->is_continuous = 0;
    net->num_actions = 1;
    logit_sizes[0] = FICE_NUM_MACROS;
    net->encoder = make_linear(weights, rows, input_dim, hidden);
    *fc2 = make_linear(weights, rows, hidden, hidden);
    *ln_w = get_weights_aligned(weights, hidden);
    *ln_b = get_weights_aligned(weights, hidden);
    *enc_out = calloc((size_t)rows * (size_t)hidden, sizeof(float));
    net->decoder = make_linear(weights, rows, hidden, FICE_NUM_MACROS + 1);
    *blocks = calloc((size_t)layers, sizeof(struct FiceResBlock));
    if (*blocks == NULL) return net;
    for (l = 0; l < layers; ++l) {
        (*blocks)[l].ln_w = get_weights_aligned(weights, hidden);
        (*blocks)[l].ln_b = get_weights_aligned(weights, hidden);
        (*blocks)[l].fc1 = get_weights_aligned(weights, hidden * hidden);
        (*blocks)[l].fc2 = get_weights_aligned(weights, hidden * hidden);
    }
    *out_w = get_weights_aligned(weights, hidden);
    *out_b = get_weights_aligned(weights, hidden);
    net->multidiscrete = make_multidiscrete(rows, logit_sizes, 1);
    return net;
}

/* batch_buffers is 0 for fice_policy_load: that policy keeps a single
 * last_probs and the puffercpu forward. load_batch sets it so each row
 * has its own probability vector. rows is 1 for fice_policy_load.
 * Task 9.3m. A share walks a stack copy of the source Weights. The
 * source cursor is not written, and p->weights still points at it. */
static FicePolicy *policy_adopt(Weights *weights, int rows, int batch_buffers, int shared,
                                int obs_size, int hidden_size, int num_layers, int obs_spec,
                                int stochastic, float temperature, int mlp, int resmlp) {
    FicePolicy *p = calloc(1, sizeof(FicePolicy));
    Weights cursor;
    Weights *walk;
    int logit_sizes[1];
    if (p == NULL) return NULL;
    if (shared) {
        cursor.data = weights->data;
        cursor.size = weights->size;
        cursor.idx = 0;
        walk = &cursor;
    } else {
        weights->idx = 0;
        walk = weights;
    }
    logit_sizes[0] = FICE_NUM_MACROS;
    if (resmlp) {
        p->net = make_fice_resmlp(walk, rows, obs_size, hidden_size, num_layers, &p->fc2, &p->ln_w, &p->ln_b,
                                  &p->enc_out, &p->blocks, &p->out_ln_w, &p->out_ln_b);
        p->mlp = 1;
        p->resmlp = 1;
        p->rx = calloc((size_t)rows * (size_t)hidden_size, sizeof(float));
        p->rt = calloc((size_t)rows * (size_t)hidden_size, sizeof(float));
        p->rh = calloc((size_t)rows * (size_t)hidden_size, sizeof(float));
        if (p->net == NULL || p->blocks == NULL || p->rx == NULL || p->rt == NULL || p->rh == NULL) {
            p->weights = NULL;
            p->shared_weights = 1;
            fice_policy_free(p);
            return NULL;
        }
    } else if (mlp) {
        p->net = make_fice_mlp(walk, rows, obs_size, hidden_size, num_layers,
                               &p->fc2, &p->ln_w, &p->ln_b, &p->enc_out);
        p->mlp = 1;
    } else {
        p->net = make_puffernet(walk, rows, obs_size, hidden_size, num_layers, logit_sizes, 1);
    }
    p->weights = weights;
    p->shared_weights = shared;
    p->hidden_size = hidden_size;
    p->num_layers = num_layers;
    p->obs_size = obs_size;
    p->obs_spec = obs_spec;
    p->stochastic = stochastic;
    p->temperature = temperature;
    if (batch_buffers) {
        p->row_probs = calloc((size_t)rows * FICE_NUM_MACROS, sizeof(float));
        p->active_idx = malloc((size_t)rows * sizeof(int));
        if (p->row_probs == NULL || p->active_idx == NULL) {
            /* Weights stay with the caller. */
            p->weights = NULL;
            fice_policy_free(p);
            return NULL;
        }
    }
    return p;
}

FicePolicy *fice_policy_blank(int obs_size, int hidden, int layers, int obs_spec, int mlp) {
    int n;
    Weights *weights;
    if (obs_size < 1 || hidden < 1 || layers < 1) return NULL;
    n = fice_weight_count(obs_size, hidden, layers, FICE_NUM_MACROS, mlp);
    weights = (Weights *)calloc(1, sizeof(Weights));
    if (weights == NULL) return NULL;
    weights->data = (float *)calloc((size_t)n + 7, sizeof(float));
    if (weights->data == NULL) {
        free(weights);
        return NULL;
    }
    weights->size = n + 7;
    weights->idx = 0;
    return policy_adopt(weights, 1, 0, 0, obs_size, hidden, layers, obs_spec, 1, 1.0f, mlp, 0);
}

void fice_policy_copy_weights(FicePolicy *p, const float *src, int n) {
    int expect;
    if (p == NULL || src == NULL || p->weights == NULL || p->weights->data == NULL) return;
    expect = p->resmlp ? fice_resmlp_weight_count(p->obs_size, p->hidden_size, p->num_layers)
                       : fice_weight_count(p->obs_size, p->hidden_size, p->num_layers, FICE_NUM_MACROS, p->mlp);
    if (!p->resmlp && n == fice_weight_count(p->obs_size, p->hidden_size, p->num_layers, FICE_NUM_ISSUABLE, p->mlp)) {
        /* A 42-wide buffer: pad it, as the loader does. The net cannot pick a hold. */
        relayout_42_to_46(src, p->weights->data, p->obs_size, p->hidden_size, p->num_layers, p->mlp);
        p->hold_actions = 0;
        return;
    }
    if (n != expect) {
        fprintf(stderr, "fice_policy: weight copy is %d floats, architecture needs %d\n", n, expect);
        exit(1);
    }
    memcpy(p->weights->data, src, (size_t)n * sizeof(float));
    p->weights->idx = 0;
}

static FicePolicy *load_rows(const char *weights_path, int rows, int batch_buffers,
                             char *err, int errlen) {
    char sidecar_path[4096];
    char *sidecar;
    long obs_size = -1, hidden_size = -1, num_layers = -1, act_size = -1, obs_spec = -1, abi = -1;
    char sampling[32] = {0};
    char encoder[16] = {0};
    float temperature = 1.0f;
    int temp_rc;
    int enc_rc;
    int mlp;
    int ok;
    int hold_flag = 0;
    int cadence_cc = 0;
    int live_flag = 0;
    char cadence[16] = "";
    int cadence_rc = 0;
    char arch[16] = "";
    int arch_rc = 0;
    char value_row[16] = "";
    int value_rc = 0;
    int resmlp = 0;
    int wide;
    Weights *weights;
    int expect;
    FicePolicy *p;

    sidecar_path_for(weights_path, sidecar_path, sizeof(sidecar_path));
    sidecar = read_file(sidecar_path);
    if (sidecar == NULL) {
        set_err(err, errlen, "fice_policy: missing mandatory sidecar %s", sidecar_path);
        return NULL;
    }

    ok = json_long(sidecar, "obs_size", &obs_size)
        && json_long(sidecar, "hidden_size", &hidden_size)
        && json_long(sidecar, "num_layers", &num_layers)
        && json_single_act_size(sidecar, &act_size)
        && json_long(sidecar, "obs_spec", &obs_spec)
        && json_long(sidecar, "abi", &abi)
        && json_str(sidecar, "sampling", sampling, (int)sizeof(sampling));
    temp_rc = json_float(sidecar, "temperature", &temperature);
    enc_rc = json_str_opt(sidecar, "encoder", encoder, (int)sizeof(encoder));
    hold_flag = ok ? json_flag(sidecar, "hold_actions") : 0;
    live_flag = ok ? json_flag(sidecar, "use_live_control") : 0;
    cadence_rc = ok ? json_str_opt(sidecar, "cadence_mode", cadence, (int)sizeof(cadence)) : 0;
    arch_rc = ok ? json_str_opt(sidecar, "arch", arch, (int)sizeof(arch)) : 0;
    value_rc = ok ? json_str_opt(sidecar, "value_row", value_row, (int)sizeof(value_row)) : 0;
    free(sidecar);
    if (temp_rc < 0 || (temp_rc == 1 && (!(temperature > 0.0f) || !isfinite(temperature)))) {
        set_err(err, errlen, "fice_policy: %s temperature must be a finite float > 0", sidecar_path);
        return NULL;
    }
    if (!ok) {
        set_err(err, errlen, "fice_policy: %s is missing a required field "
            "(obs_size/hidden_size/num_layers/act_sizes/obs_spec/abi/sampling)", sidecar_path);
        return NULL;
    }
    /* v2 is entries 0-209, v3 0-263, v4 0-515 (prefixes of the v5 and v6 rows). v5 is 0-727
     * (projected present), v6 is 0-783 (v5 plus the hold block), v7 is 0-571 (v4 plus the hold block,
     * Task 16.1c). Only a spec at its own width loads; anything else is a contract mismatch. */
    if (obs_spec < 2 || obs_spec > fice_obs_spec_version() || fice_obs_width((int)obs_spec) != (int)obs_size) {
        set_err(err, errlen, "fice_policy: %s obs_spec=%ld obs_size=%ld is not an observation spec "
                "of this engine (current spec %d, width %d)",
            sidecar_path, obs_spec, obs_size, fice_obs_spec_version(), fice_obs_width(fice_obs_spec_version()));
        return NULL;
    }
    /* Task 16.1b. 42 is a checkpoint from before the hold actions: it loads, padded in
     * memory, and can never pick one. 46 is the current head; its sidecar says
     * whether the net may. */
    if (act_size != FICE_NUM_ISSUABLE && act_size != FICE_NUM_MACROS) {
        set_err(err, errlen, "fice_policy: %s act_sizes=[%ld], engine is [%d] or [%d]",
            sidecar_path, act_size, FICE_NUM_ISSUABLE, FICE_NUM_MACROS);
        return NULL;
    }
    wide = act_size == FICE_NUM_MACROS;
    if (hold_flag < 0) {
        set_err(err, errlen, "fice_policy: %s hold_actions must be true or false", sidecar_path);
        return NULL;
    }
    /* Task 18.1c. cadence_mode is "repeat" or "cc" (absent is repeat); use_live_control is true or false
     * (absent is false). Anything else is a load error, and a cc policy cannot have holds. */
    if (cadence_rc < 0 || (cadence_rc == 1 && strcmp(cadence, "repeat") != 0 && strcmp(cadence, "cc") != 0)) {
        set_err(err, errlen, "fice_policy: %s cadence_mode must be \"repeat\" or \"cc\"", sidecar_path);
        return NULL;
    }
    cadence_cc = cadence_rc == 1 && strcmp(cadence, "cc") == 0;
    if (live_flag < 0) {
        set_err(err, errlen, "fice_policy: %s use_live_control must be true or false", sidecar_path);
        return NULL;
    }
    if (cadence_cc && hold_flag > 0) {
        set_err(err, errlen, "fice_policy: %s cadence_mode cc cannot have hold_actions true", sidecar_path);
        return NULL;
    }
    if (!wide && hold_flag) {
        set_err(err, errlen, "fice_policy: %s act_sizes=[%ld] cannot have hold_actions true",
            sidecar_path, act_size);
        return NULL;
    }
    if (enc_rc < 0) {
        set_err(err, errlen, "fice_policy: %s encoder is not a string", sidecar_path);
        return NULL;
    }
    /* Task 18.2c2. arch is absent or "mingru" (every checkpoint before this task) or "resmlp". Every rule of
     * DESIGN_RESMLP.md section 1 is a load error naming its field. */
    if (arch_rc < 0 || (arch_rc == 1 && strcmp(arch, "mingru") != 0 && strcmp(arch, "resmlp") != 0)) {
        set_err(err, errlen, "fice_policy: %s arch must be \"mingru\" or \"resmlp\"", sidecar_path);
        return NULL;
    }
    resmlp = arch_rc == 1 && strcmp(arch, "resmlp") == 0;
    if (resmlp) {
        if (abi != FICE_ABI_RESMLP) {
            set_err(err, errlen, "fice_policy: %s arch resmlp abi=%ld, resmlp abi is %d",
                sidecar_path, abi, FICE_ABI_RESMLP);
            return NULL;
        }
        if (enc_rc != 0) {
            set_err(err, errlen, "fice_policy: %s arch resmlp must not have an encoder field "
                "(the stem is part of the arch)", sidecar_path);
            return NULL;
        }
        if (act_size != FICE_NUM_MACROS) {
            set_err(err, errlen, "fice_policy: %s arch resmlp act_sizes=[%ld], must be [%d]",
                sidecar_path, act_size, FICE_NUM_MACROS);
            return NULL;
        }
        if (hold_flag != 0) {
            set_err(err, errlen, "fice_policy: %s arch resmlp hold_actions must be absent or false", sidecar_path);
            return NULL;
        }
        if (obs_spec != 9 || obs_size != fice_obs_width(9)) {
            set_err(err, errlen, "fice_policy: %s arch resmlp needs obs_spec 9 and obs_size %d (got %ld, %ld)",
                sidecar_path, fice_obs_width(9), obs_spec, obs_size);
            return NULL;
        }
        if (hidden_size <= 0 || hidden_size % 8 != 0) {
            set_err(err, errlen, "fice_policy: %s arch resmlp hidden_size %ld must be positive and a multiple of 8",
                sidecar_path, hidden_size);
            return NULL;
        }
        if (num_layers < 1 || num_layers > 16) {
            set_err(err, errlen, "fice_policy: %s arch resmlp num_layers %ld must be 1 to 16",
                sidecar_path, num_layers);
            return NULL;
        }
        if (value_rc != 1 || (strcmp(value_row, "fused") != 0 && strcmp(value_row, "zero") != 0)) {
            set_err(err, errlen, "fice_policy: %s arch resmlp value_row must be \"fused\" or \"zero\"", sidecar_path);
            return NULL;
        }
        mlp = 0;
    } else if (enc_rc == 0 || strcmp(encoder, "linear") == 0) {
        mlp = 0;
    } else if (strcmp(encoder, "mlp") == 0) {
        mlp = 1;
    } else {
        set_err(err, errlen, "fice_policy: %s encoder \"%s\" is not linear or mlp",
            sidecar_path, encoder);
        return NULL;
    }
    /* Linear keeps the wire abi, including a sidecar written before 8.4.
     * mlp records FICE_ABI_MLP so an older loader, which requires abi ==
     * fice_abi_version(), refuses the file. A resmlp sidecar's abi was checked above. */
    if (resmlp) {
        /* checked above */
    } else if (mlp) {
        int want = wide ? FICE_ABI_HOLD_MLP : FICE_ABI_MLP;
        if (abi != want) {
            set_err(err, errlen, "fice_policy: %s encoder mlp abi=%ld, mlp abi is %d",
                sidecar_path, abi, want);
            return NULL;
        }
    } else if (abi != (wide ? FICE_ABI_HOLD : fice_abi_version())) {
        set_err(err, errlen, "fice_policy: %s abi=%ld, engine is %d",
            sidecar_path, abi, wide ? FICE_ABI_HOLD : fice_abi_version());
        return NULL;
    }
    if (hidden_size <= 0 || num_layers <= 0) {
        set_err(err, errlen, "fice_policy: %s hidden_size and num_layers must be positive", sidecar_path);
        return NULL;
    }
    if (strcmp(sampling, "argmax") != 0 && strcmp(sampling, "sample") != 0) {
        set_err(err, errlen, "fice_policy: %s sampling=\"%s\", only \"argmax\" or \"sample\" loads here",
            sidecar_path, sampling);
        return NULL;
    }

    weights = load_weights(weights_path);
    if (weights == NULL) {
        set_err(err, errlen, "fice_policy: cannot read %s", weights_path);
        return NULL;
    }
    expect = resmlp ? fice_resmlp_weight_count((int)obs_size, (int)hidden_size, (int)num_layers)
                    : fice_weight_count((int)obs_size, (int)hidden_size, (int)num_layers, (int)act_size, mlp);
    /* load_weights pads its buffer by +7 floats (get_weights_aligned's
     * worst-case overrun margin); weights->size includes that pad. */
    if (weights->size - 7 != expect) {
        set_err(err, errlen, "fice_policy: %s has %d floats, sidecar architecture needs %d",
            weights_path, weights->size - 7, expect);
        free(weights);
        return NULL;
    }
    if (!wide && !resmlp) {
        /* Pad the 42-wide file into the 46-wide layout in memory, value row last.
         * One block like load_weights, so fice_policy_free's single free is right. */
        int n46 = fice_weight_count((int)obs_size, (int)hidden_size, (int)num_layers, FICE_NUM_MACROS, mlp);
        Weights *padded = (Weights *)calloc(1, sizeof(Weights) + ((size_t)n46 + 7) * sizeof(float));
        if (padded == NULL) {
            free(weights);
            return NULL;
        }
        padded->data = (float *)(padded + 1);
        relayout_42_to_46(weights->data, padded->data, (int)obs_size, (int)hidden_size, (int)num_layers, mlp);
        padded->size = n46 + 7;
        padded->idx = 0;
        free(weights);
        weights = padded;
    }

    p = policy_adopt(weights, rows, batch_buffers, 0, (int)obs_size, (int)hidden_size,
                     (int)num_layers, (int)obs_spec, strcmp(sampling, "sample") == 0,
                     temperature, mlp, resmlp);
    if (p == NULL) {
        free(weights);
    } else {
        p->hold_actions = hold_flag;
        p->cadence_cc = cadence_cc;
        p->use_live_control = live_flag;
    }
    return p;
}

FicePolicy *fice_policy_load(const char *weights_path, char *err, int errlen) {
    return load_rows(weights_path, 1, 0, err, errlen);
}

FicePolicy *fice_policy_load_batch(const char *weights_path, int rows, char *err, int errlen) {
    if (rows < 1) {
        set_err(err, errlen, "fice_policy: batch rows must be >= 1");
        return NULL;
    }
    return load_rows(weights_path, rows, 1, err, errlen);
}

FicePolicy *fice_policy_batch_share(const FicePolicy *src, int rows) {
    if (src == NULL || rows < 1 || src->weights == NULL) return NULL;
    FicePolicy *q = policy_adopt(src->weights, rows, 1, 1, src->obs_size, src->hidden_size,
                                 src->num_layers, src->obs_spec, src->stochastic, src->temperature,
                                 src->mlp, src->resmlp);
    if (q != NULL) {
        q->hold_actions = src->hold_actions;
        q->cadence_cc = src->cadence_cc;
        q->use_live_control = src->use_live_control;
    }
    return q;
}

const void *fice_policy_weight_buf(const FicePolicy *p) {
    if (p == NULL || p->weights == NULL) return NULL;
    return p->weights;
}

int fice_policy_obs_spec(const FicePolicy *p) {
    return p == NULL ? -1 : p->obs_spec;
}

int fice_policy_num_layers(const FicePolicy *p) {
    return p == NULL ? 0 : p->num_layers;
}

int fice_policy_hidden_size(const FicePolicy *p) {
    return p == NULL ? 0 : p->hidden_size;
}

void fice_policy_reset(FicePolicy *p) {
    int batch;
    if (p == NULL || p->resmlp) return;   /* Task 18.2c2: feedforward, nothing to clear */
    /* batch_size is 1 for fice_policy_load, so this is the same byte
     * count that loader's policies have always cleared. */
    batch = p->net->mingru->batch_size;
    memset(p->net->mingru->state, 0,
           (size_t)p->num_layers * (size_t)batch * (size_t)p->hidden_size * sizeof(float));
}

/* batch_size is 1 (fice_policy_load). State is (num_layers, 1, hidden). */
static size_t mingru_state_bytes(const FicePolicy *p) {
    if (p->resmlp) return 0;   /* Task 18.2c2: state_size is the saved probabilities only */
    return (size_t)p->num_layers * (size_t)p->hidden_size * sizeof(float);
}

/* Task 16.1b. The probabilities that travel with a saved state are the 42 old
 * ones, byte for byte what every state hash before this task covered, unless the
 * net has the holds (then all 46). A net without them never has a nonzero hold
 * probability, so nothing is lost. */
static size_t saved_probs_bytes(const FicePolicy *p) {
    return (size_t)(p->hold_actions ? FICE_NUM_MACROS : FICE_NUM_ISSUABLE) * sizeof(float);
}

size_t fice_policy_state_size(const FicePolicy *p) {
    if (p == NULL) return 0;
    return mingru_state_bytes(p) + saved_probs_bytes(p);
}

void fice_policy_state_save(const FicePolicy *p, void *buf) {
    char *out;
    if (p == NULL || buf == NULL) return;
    out = buf;
    if (!p->resmlp) memcpy(out, p->net->mingru->state, mingru_state_bytes(p));
    memcpy(out + mingru_state_bytes(p), p->last_probs, saved_probs_bytes(p));
}

void fice_policy_state_load(FicePolicy *p, const void *buf) {
    const char *in;
    if (p == NULL || buf == NULL) return;
    in = buf;
    if (!p->resmlp) memcpy(p->net->mingru->state, in, mingru_state_bytes(p));
    memcpy(p->last_probs, in + mingru_state_bytes(p), saved_probs_bytes(p));
}

/* Same LCG + Murmur3 fmix32 finalizer as engine/fice_bot.c's advance_rng
 * (F5 review S10): a bare LCG's low bits are exactly periodic mod a power
 * of two, so this mixes state before turning it into a probability.
 * Duplicated rather than shared -- fice_bot.c's copy is `static` and this
 * file is compiled outside libfice.a on purpose (see fice_policy.h). */
static uint32_t fice_policy_mix32(uint32_t x) {
    x ^= x >> 16; x *= UINT32_C(0x7feb352d);
    x ^= x >> 15; x *= UINT32_C(0x846ca68b);
    x ^= x >> 16;
    return x;
}

static uint32_t fice_policy_advance_rng(unsigned int *rng) {
    uint32_t state = (uint32_t)*rng;
    state = state * UINT32_C(1664525) + UINT32_C(1013904223);
    *rng = state;
    return fice_policy_mix32(state);
}

static float fice_policy_uniform(unsigned int *rng) {
    return (float)fice_policy_advance_rng(rng) / (float)UINT32_MAX;
}

/* One masked-softmax draw over decoder_output[0..FICE_NUM_ISSUABLE), the
 * hard=0 branch of puffercpu.c's _multidiscrete inlined for this project's
 * one-agent, one-head call shape (in_adr == mask_adr == 0 there always,
 * since batch_size == num_actions == 1) -- with fice_policy_uniform's
 * seeded draw in place of that branch's global, unseeded PRNG call. */
static int fice_policy_sample(const float *decoder_output, const unsigned char *mask,
                              unsigned int *rng, float temperature) {
    int n = FICE_NUM_MACROS;
    int first = -1;
    float max_logit, logit_exp_sum, prob, logit_prob, logit;
    int i;
    for (i = 0; i < n; i++) {
        if (mask == NULL || mask[i]) { first = i; break; }
    }
    if (first < 0) return 0;
    max_logit = decoder_output[first] / temperature;
    for (i = first + 1; i < n; i++) {
        if (mask != NULL && !mask[i]) continue;
        logit = decoder_output[i] / temperature;
        if (logit > max_logit) max_logit = logit;
    }
    logit_exp_sum = 0.0f;
    for (i = 0; i < n; i++) {
        if (mask == NULL || mask[i])
            logit_exp_sum += expf(decoder_output[i] / temperature - max_logit);
    }
    prob = fice_policy_uniform(rng);
    logit_prob = 0.0f;
    for (i = 0; i < n; i++) {
        if (mask != NULL && !mask[i]) continue;
        logit_prob += expf(decoder_output[i] / temperature - max_logit) / logit_exp_sum;
        if (prob < logit_prob) return i;
    }
    return first;
}

/* The distribution fice_policy_sample draws from. Stored so a caller can
 * read entropy without a second forward pass. Illegal actions stay 0. */
static void fice_policy_write_probs(float *dest, const float *decoder_output, const unsigned char *mask) {
    int n = FICE_NUM_MACROS;
    int first = -1;
    float max_logit, sum;
    int i;
    for (i = 0; i < n; i++) dest[i] = 0.0f;
    for (i = 0; i < n; i++) {
        if (mask == NULL || mask[i]) { first = i; break; }
    }
    if (first < 0) return;
    max_logit = decoder_output[first];
    for (i = first + 1; i < n; i++) {
        if ((mask == NULL || mask[i]) && decoder_output[i] > max_logit) max_logit = decoder_output[i];
    }
    sum = 0.0f;
    for (i = 0; i < n; i++) {
        if (mask != NULL && !mask[i]) continue;
        dest[i] = expf(decoder_output[i] - max_logit);
        sum += dest[i];
    }
    if (sum > 0.0f) {
        for (i = 0; i < n; i++) dest[i] /= sum;
    }
}

void fice_policy_last_probs(const FicePolicy *p, float *out) {
    if (p == NULL || out == NULL) return;
    memcpy(out, p->last_probs, sizeof(p->last_probs));
}

/* Task 16.1b. The value head of the last forward: the decoder's row after the 46
 * logits. A padded checkpoint must give the same value as the original. */
float fice_policy_last_value(const FicePolicy *p) {
    if (p == NULL || p->net == NULL || p->net->decoder == NULL || p->net->decoder->output == NULL) return 0.0f;
    return p->net->decoder->output[FICE_NUM_MACROS];
}

void fice_policy_last_logits(const FicePolicy *p, float *out) {
    if (p == NULL || out == NULL || p->net == NULL || p->net->decoder == NULL
            || p->net->decoder->output == NULL) {
        return;
    }
    memcpy(out, p->net->decoder->output, sizeof(float) * (size_t)FICE_NUM_MACROS);
}

/* Task 16.1b. The mask this net may use: the caller's, with the four hold
 * actions cleared unless the net's own sidecar says it has them. The env's
 * per-seat flag and this one are ANDed, so an old net in any seat of any
 * search or rollout can never draw a hold. buf is FICE_NUM_MACROS bytes. */
static const unsigned char *effective_mask(const FicePolicy *p, const unsigned char *mask,
                                           unsigned char *buf) {
    int i;
    if (p->hold_actions) return mask;
    for (i = 0; i < FICE_NUM_MACROS; ++i) buf[i] = mask == NULL ? 1U : mask[i];
    for (i = FICE_NUM_ISSUABLE; i < FICE_NUM_MACROS; ++i) buf[i] = 0U;
    return buf;
}

void fice_policy_store_probs(FicePolicy *p, const unsigned char *mask) {
    unsigned char eff[FICE_NUM_MACROS];
    if (p == NULL || p->net == NULL || p->net->decoder == NULL) return;
    mask = effective_mask(p, mask, eff);
    fice_policy_write_probs(p->last_probs, p->net->decoder->output, mask);
}

void fice_policy_force_argmax(FicePolicy *p) {
    if (p) p->stochastic = 0;
}

/* Not forward_puffernet: its own multidiscrete call hard-codes hard=0
 * sampling from puffercpu.c's global, unseeded libc PRNG. This inlines
 * the identical encoder -> mingru -> decoder pass. linear()/mingru() only
 * read their `input`; puffercpu.c's signatures just predate a const-correct
 * API. */
/* Task 8.4. erf GELU and affine LayerNorm, eps 1e-5, variance over H.
 * The same formulas as the trainer's mlp encoder. */
static float fice_gelu(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865476f));
}

static void fice_gelu_inplace(float *x, int n) {
    int i;
    for (i = 0; i < n; ++i) x[i] = fice_gelu(x[i]);
}

static void fice_ln_row(float *y, const float *x, const float *gamma, const float *beta, int H) {
    float sum = 0.0f;
    float var = 0.0f;
    float mean, inv;
    int h;
    for (h = 0; h < H; ++h) sum += x[h];
    mean = sum / (float)H;
    for (h = 0; h < H; ++h) {
        float d = x[h] - mean;
        var += d * d;
    }
    var /= (float)H;
    inv = 1.0f / sqrtf(var + 1.0e-5f);
    for (h = 0; h < H; ++h) {
        float xhat = (x[h] - mean) * inv;
        y[h] = xhat * gamma[h] + beta[h];
    }
}

/* One row, through puffercpu's linear. That is the trainer CPU matmul. */
static void fice_mlp_encode_one(FicePolicy *p, float *obs) {
    int H = p->hidden_size;
    linear(p->net->encoder, obs);
    fice_gelu_inplace(p->net->encoder->output, H);
    linear(p->fc2, p->net->encoder->output);
    fice_ln_row(p->enc_out, p->fc2->output, p->ln_w, p->ln_b, H);
}

/* Task 18.2c2. A dot with 8 independent lanes (four accumulators of 8 on long rows), summed in a fixed tree, so it is
 * vectorizable without -ffast-math and gives the same float result in every build flavour (no contraction is
 * assumed). The
 * legacy fice_dot is one running sum, which at ~2.8 M multiply-adds a forward is about 10 ms; this is the resmlp's
 * only dot.
 * target_clones picks AVX2 at load on a machine that has it, never FMA. */
typedef float fice_v8 __attribute__((vector_size(32), aligned(4), may_alias));
#if defined(__clang__) || !defined(__x86_64__)
#define FICE_RDOT_ATTR __attribute__((noinline))
#else
#define FICE_RDOT_ATTR __attribute__((noinline, target_clones("avx2", "default")))
#endif

FICE_RDOT_ATTR
static float fice_rdot(const float *x, const float *w, int n) {
    fice_v8 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
    fice_v8 s;
    float sum;
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        a0 += *(const fice_v8 *)(x + i) * *(const fice_v8 *)(w + i);
        a1 += *(const fice_v8 *)(x + i + 8) * *(const fice_v8 *)(w + i + 8);
        a2 += *(const fice_v8 *)(x + i + 16) * *(const fice_v8 *)(w + i + 16);
        a3 += *(const fice_v8 *)(x + i + 24) * *(const fice_v8 *)(w + i + 24);
    }
    for (; i + 8 <= n; i += 8) a0 += *(const fice_v8 *)(x + i) * *(const fice_v8 *)(w + i);
    s = (a0 + a1) + (a2 + a3);
    sum = ((s[0] + s[4]) + (s[1] + s[5])) + ((s[2] + s[6]) + (s[3] + s[7]));
    for (; i < n; ++i) sum += x[i] * w[i];
    return sum;
}

static void fice_rlinear(const float *weights, const float *input, float *output, int input_dim, int output_dim,
                         const int *active, int n_active) {
    int ai, o;
    for (ai = 0; ai < n_active; ++ai) {
        int b = active[ai];
        const float *x = input + (size_t)b * (size_t)input_dim;
        float *y = output + (size_t)b * (size_t)output_dim;
        for (o = 0; o < output_dim; ++o) y[o] = fice_rdot(x, weights + (size_t)o * (size_t)input_dim, input_dim);
    }
}

/* DESIGN_RESMLP.md section 2, for the rows in active (their observations are in net->obs):
 *   x = LN(fc2 . GELU(fc1 . obs));  x += blk_fc2 . GELU(blk_fc1 . LN_l(x)) per block;  logits, value = dec .
 * LN_out(x). */
static void fice_resmlp_rows(FicePolicy *p, const int *active, int n_active) {
    int H = p->hidden_size;
    PufferNet *net = p->net;
    int ai, l, h;
    fice_rlinear(net->encoder->weights, net->obs, net->encoder->output, net->encoder->input_dim, H, active, n_active);
    for (ai = 0; ai < n_active; ++ai) fice_gelu_inplace(net->encoder->output + (size_t)active[ai] * (size_t)H, H);
    fice_rlinear(p->fc2->weights, net->encoder->output, p->fc2->output, H, H, active, n_active);
    for (ai = 0; ai < n_active; ++ai) {
        size_t o = (size_t)active[ai] * (size_t)H;
        fice_ln_row(p->rx + o, p->fc2->output + o, p->ln_w, p->ln_b, H);
    }
    for (l = 0; l < p->num_layers; ++l) {
        const struct FiceResBlock *blk = &p->blocks[l];
        for (ai = 0; ai < n_active; ++ai) {
            size_t o = (size_t)active[ai] * (size_t)H;
            fice_ln_row(p->rt + o, p->rx + o, blk->ln_w, blk->ln_b, H);
        }
        fice_rlinear(blk->fc1, p->rt, p->rh, H, H, active, n_active);
        for (ai = 0; ai < n_active; ++ai) fice_gelu_inplace(p->rh + (size_t)active[ai] * (size_t)H, H);
        fice_rlinear(blk->fc2, p->rh, p->rt, H, H, active, n_active);
        for (ai = 0; ai < n_active; ++ai) {
            size_t o = (size_t)active[ai] * (size_t)H;
            for (h = 0; h < H; ++h) p->rx[o + (size_t)h] += p->rt[o + (size_t)h];
        }
    }
    for (ai = 0; ai < n_active; ++ai) {
        size_t o = (size_t)active[ai] * (size_t)H;
        fice_ln_row(p->rt + o, p->rx + o, p->out_ln_w, p->out_ln_b, H);
    }
    fice_rlinear(net->decoder->weights, p->rt, net->decoder->output, H, net->decoder->output_dim, active, n_active);
    p->forwards += n_active;
}

static void fice_policy_forward(FicePolicy *p, const float *obs) {
    float terminal = 0.0f;
    PufferNet *net = p->net;
    if (p->resmlp) {
        static const int row0[1] = {0};
        memcpy(net->obs, obs, (size_t)p->obs_size * sizeof(float));
        fice_resmlp_rows(p, row0, 1);
        return;
    }
    mingru_zero_term(net->mingru, &terminal);
    /* The encoder's input_dim is this policy's obs_size, so a wider
     * observation contributes only its first obs_size floats. */
    (void)p->obs_size;
    if (p->mlp) {
        fice_mlp_encode_one(p, (float *)obs);
        mingru(net->mingru, p->enc_out);
    } else {
        linear(net->encoder, (float *)obs);
        mingru(net->mingru, net->encoder->output);
    }
    linear(net->decoder, net->mingru->output);
}

void fice_policy_observe(FicePolicy *p, const float *obs, const unsigned char *mask, unsigned int *rng) {
    (void)mask;
    (void)rng;
    /* Task 18.2c2: nothing recurrent to advance, so no forward is spent on a non-decision frame */
    if (p->resmlp) return;
    fice_policy_forward(p, obs);
}

long fice_policy_forward_count(const FicePolicy *p) {
    return p == NULL ? 0 : p->forwards;
}

int fice_policy_hold_actions(const FicePolicy *p) {
    return p == NULL ? 0 : p->hold_actions;
}

int fice_policy_cadence_cc(const FicePolicy *p) {
    return p == NULL ? 0 : p->cadence_cc;
}

int fice_policy_use_live_control(const FicePolicy *p) {
    return p == NULL ? 0 : p->use_live_control;
}

void fice_policy_set_hold_actions(FicePolicy *p, int enabled) {
    if (p != NULL) p->hold_actions = enabled ? 1 : 0;
}

int fice_policy_act(FicePolicy *p, const float *obs, const unsigned char *mask, unsigned int *rng) {
    float action = 0.0f;
    PufferNet *net = p->net;
    unsigned char eff[FICE_NUM_MACROS];
    mask = effective_mask(p, mask, eff);
    fice_policy_forward(p, obs);
    fice_policy_write_probs(p->last_probs, net->decoder->output, mask);
    if (p->stochastic) return fice_policy_sample(net->decoder->output, mask, rng, p->temperature);
    multidiscrete(net->multidiscrete, net->decoder->output, &action, 1, mask);
    return (int)action;
}

/* Task 8.1b. One dot, one order: i from 0 to n-1. noipa keeps the
 * compiler from cloning this per call site, so the sum does not depend
 * on the batch size, the row or the output block. This net's linear has
 * no bias (puffercpu's linear does not add one); adding a zero would
 * change signed-zero bits, so the dot is the whole output. */
#if defined(__clang__)
#define FICE_DOT_ATTR __attribute__((noinline))
#elif defined(FICE_POLICY_FAST)
/* Task 8.10b2. The search copy only. The -O2 bridge policy must not dispatch
 * to another ISA: the bridge golden is bit-exact at -O2. avx512f is what
 * -march=native picked for fice_dot on the VM; the .so itself stays
 * x86-64-v3 so another machine can still load it. noipa implies noclone,
 * which rejects target_clones, so this copy is noinline only. The resolver
 * runs once, at load. */
#define FICE_DOT_ATTR __attribute__((noinline, target_clones("avx512f", "avx2", "default")))
#else
#define FICE_DOT_ATTR __attribute__((noinline, noipa))
#endif

/* 16 weight rows of a 256-wide layer are 16 KiB, reused by every batch
 * row while they sit in L1. 32 rows is 32 KiB and fills a small L1. */
enum { FICE_LINEAR_BLOCK = 16 };

FICE_DOT_ATTR
static float fice_dot(const float *x, const float *w, int n) {
    float sum = 0.0f;
    int i;
    for (i = 0; i < n; ++i) sum += x[i] * w[i];
    return sum;
}

/* Output block outside the batch, so each block of weight rows is read
 * once per forward and then reused for every active row. */
static void fice_linear_rows(const float *weights, const float *input, float *output,
                             int input_dim, int output_dim, const int *active, int n_active) {
    int o0;
    for (o0 = 0; o0 < output_dim; o0 += FICE_LINEAR_BLOCK) {
        int o1 = o0 + FICE_LINEAR_BLOCK;
        int ai;
        if (o1 > output_dim) o1 = output_dim;
        for (ai = 0; ai < n_active; ++ai) {
            int b = active[ai];
            int o;
            const float *x = input + (size_t)b * (size_t)input_dim;
            float *y = output + (size_t)b * (size_t)output_dim;
            for (o = o0; o < o1; ++o)
                y[o] = fice_dot(x, weights + (size_t)o * (size_t)input_dim, input_dim);
        }
    }
}

/* The gate itself is the puffercpu loop. One row per call, so a change
 * in how many rows are active cannot retile the sigmoid. */
FICE_DOT_ATTR
static void fice_mingru_gate_row(float *cb, float *sb, const float *xb, float *ob, int H) {
    int h;
    for (h = 0; h < H; ++h) {
        float hidden = cb[h];
        float gate = cb[H + h];
        float hw = cb[2 * H + h];
        float s = sb[h];
        float gate_s = _sigmoid(gate);
        float h_tilde = (hidden >= 0.0f) ? hidden + 0.5f : _sigmoid(hidden);
        float mingru_out = s + gate_s * (h_tilde - s);
        float hw_s = _sigmoid(hw);
        ob[h] = hw_s * mingru_out + (1.0f - hw_s) * xb[h];
        sb[h] = mingru_out;
    }
}

static void fice_mingru_rows(MinGRU *layer, float *input, const int *active, int n_active) {
    int B = layer->batch_size;
    int H = layer->hidden_size;
    float *x = input;
    int l;
    for (l = 0; l < layer->num_layers; ++l) {
        float *state_l = layer->state + (size_t)l * (size_t)B * (size_t)H;
        float *combined;
        int ai;
        fice_linear_rows(layer->proj[l]->weights, x, layer->proj[l]->output,
                         H, 3 * H, active, n_active);
        combined = layer->proj[l]->output;
        for (ai = 0; ai < n_active; ++ai) {
            int b = active[ai];
            fice_mingru_gate_row(combined + (size_t)b * 3 * (size_t)H,
                                 state_l + (size_t)b * (size_t)H,
                                 x + (size_t)b * (size_t)H,
                                 layer->output + (size_t)b * (size_t)H, H);
        }
        x = layer->output;
    }
}

static int fice_policy_argmax(const float *decoder_output, const unsigned char *mask) {
    int n = FICE_NUM_MACROS;
    int first = -1;
    int i, best;
    float max_logit;
    for (i = 0; i < n; ++i) {
        if (mask == NULL || mask[i]) { first = i; break; }
    }
    if (first < 0) return 0;
    max_logit = decoder_output[first];
    best = first;
    for (i = first + 1; i < n; ++i) {
        if (mask != NULL && !mask[i]) continue;
        if (decoder_output[i] > max_logit) {
            max_logit = decoder_output[i];
            best = i;
        }
    }
    return best;
}

static float *row_probs_slot(FicePolicy *p, int row) {
    if (p->row_probs != NULL) return p->row_probs + (size_t)row * FICE_NUM_MACROS;
    return p->last_probs;
}

static const float *row_probs_slot_const(const FicePolicy *p, int row) {
    if (p->row_probs != NULL) return p->row_probs + (size_t)row * FICE_NUM_MACROS;
    return p->last_probs;
}

static int row_ok(const FicePolicy *p, int row) {
    return p != NULL && p->net != NULL && row >= 0 && row < p->net->num_agents;
}

void fice_policy_forward_rows(FicePolicy *p, const float **obs_rows, int n) {
    int limit, n_active, r, obs_size;
    int *active;
    int local_active = 0;
    if (p == NULL || p->net == NULL || obs_rows == NULL || n <= 0) return;
    limit = p->net->num_agents;
    if (n > limit) n = limit;
    active = p->active_idx;
    if (active == NULL) {
        active = malloc((size_t)n * sizeof(int));
        if (active == NULL) return;
        local_active = 1;
    }
    obs_size = p->obs_size;
    n_active = 0;
    for (r = 0; r < n; ++r) {
        if (obs_rows[r] == NULL) continue;
        memcpy(p->net->obs + (size_t)r * (size_t)obs_size, obs_rows[r],
               (size_t)obs_size * sizeof(float));
        active[n_active++] = r;
    }
    if (n_active > 0 && p->resmlp) {
        fice_resmlp_rows(p, active, n_active);
    } else if (n_active > 0) {
        if (p->mlp) {
            int H = p->hidden_size;
            int ai;
            fice_linear_rows(p->net->encoder->weights, p->net->obs, p->net->encoder->output,
                             p->net->encoder->input_dim, H, active, n_active);
            for (ai = 0; ai < n_active; ++ai)
                fice_gelu_inplace(p->net->encoder->output + (size_t)active[ai] * (size_t)H, H);
            fice_linear_rows(p->fc2->weights, p->net->encoder->output, p->fc2->output,
                             H, H, active, n_active);
            for (ai = 0; ai < n_active; ++ai) {
                int b = active[ai];
                fice_ln_row(p->enc_out + (size_t)b * (size_t)H,
                            p->fc2->output + (size_t)b * (size_t)H,
                            p->ln_w, p->ln_b, H);
            }
            fice_mingru_rows(p->net->mingru, p->enc_out, active, n_active);
        } else {
            fice_linear_rows(p->net->encoder->weights, p->net->obs, p->net->encoder->output,
                             p->net->encoder->input_dim, p->net->encoder->output_dim,
                             active, n_active);
            fice_mingru_rows(p->net->mingru, p->net->encoder->output, active, n_active);
        }
        fice_linear_rows(p->net->decoder->weights, p->net->mingru->output, p->net->decoder->output,
                         p->net->decoder->input_dim, p->net->decoder->output_dim,
                         active, n_active);
    }
    if (local_active) free(active);
}

void fice_policy_row_state_save(const FicePolicy *p, int row, void *buf) {
    char *out;
    int B, H, l;
    if (!row_ok(p, row) || buf == NULL) return;
    out = buf;
    if (p->resmlp) {
        memcpy(out, row_probs_slot_const(p, row), saved_probs_bytes(p));
        return;
    }
    B = p->net->mingru->batch_size;
    H = p->hidden_size;
    for (l = 0; l < p->num_layers; ++l) {
        memcpy(out, p->net->mingru->state + ((size_t)l * (size_t)B + (size_t)row) * (size_t)H,
               (size_t)H * sizeof(float));
        out += (size_t)H * sizeof(float);
    }
    memcpy(out, row_probs_slot_const(p, row), saved_probs_bytes(p));
}

void fice_policy_row_state_load(FicePolicy *p, int row, const void *buf) {
    const char *in;
    int B, H, l;
    if (!row_ok(p, row) || buf == NULL) return;
    in = buf;
    if (p->resmlp) {
        memcpy(row_probs_slot(p, row), in, saved_probs_bytes(p));
        return;
    }
    B = p->net->mingru->batch_size;
    H = p->hidden_size;
    for (l = 0; l < p->num_layers; ++l) {
        memcpy(p->net->mingru->state + ((size_t)l * (size_t)B + (size_t)row) * (size_t)H, in,
               (size_t)H * sizeof(float));
        in += (size_t)H * sizeof(float);
    }
    memcpy(row_probs_slot(p, row), in, saved_probs_bytes(p));
}

void fice_policy_row_reset(FicePolicy *p, int row) {
    int B, H, l;
    if (!row_ok(p, row) || p->resmlp) return;
    B = p->net->mingru->batch_size;
    H = p->hidden_size;
    for (l = 0; l < p->num_layers; ++l)
        memset(p->net->mingru->state + ((size_t)l * (size_t)B + (size_t)row) * (size_t)H, 0,
               (size_t)H * sizeof(float));
}

/* Task 10.2c2. A prefix state is saved after its row's observe. Using it for
 * the first rollout action must not forward that observation again, so sample
 * from the probabilities that travelled with the state. */
int fice_policy_row_act_saved(FicePolicy *p, int row, const unsigned char *mask,
                              unsigned int *rng) {
    const float *probs;
    int i, best = -1;
    float sum = 0.0f, draw;
    unsigned char eff[FICE_NUM_MACROS];
    if (!row_ok(p, row)) return 0;
    mask = effective_mask(p, mask, eff);
    probs = row_probs_slot_const(p, row);
    if (!p->stochastic) {
        for (i = 0; i < FICE_NUM_MACROS; ++i) {
            if (mask != NULL && !mask[i]) continue;
            if (best < 0 || probs[i] > probs[best]) best = i;
        }
        return best < 0 ? 0 : best;
    }
    for (i = 0; i < FICE_NUM_MACROS; ++i)
        if (mask == NULL || mask[i]) sum += probs[i];
    if (sum <= 0.0f) {
        for (i = 0; i < FICE_NUM_MACROS; ++i)
            if (mask == NULL || mask[i]) return i;
        return 0;
    }
    draw = fice_policy_uniform(rng) * sum;
    for (i = 0; i < FICE_NUM_MACROS; ++i) {
        if (mask != NULL && !mask[i]) continue;
        draw -= probs[i];
        if (draw <= 0.0f) return i;
    }
    for (i = FICE_NUM_MACROS - 1; i >= 0; --i)
        if (mask == NULL || mask[i]) return i;
    return 0;
}

int fice_policy_row_act(FicePolicy *p, int row, const unsigned char *mask, unsigned int *rng) {
    int width;
    const float *logits;
    unsigned char eff[FICE_NUM_MACROS];
    if (!row_ok(p, row)) return 0;
    mask = effective_mask(p, mask, eff);
    width = p->net->decoder->output_dim;
    logits = p->net->decoder->output + (size_t)row * (size_t)width;
    fice_policy_write_probs(row_probs_slot(p, row), logits, mask);
    if (p->stochastic) return fice_policy_sample(logits, mask, rng, p->temperature);
    return fice_policy_argmax(logits, mask);
}

/* 18.4c. The masked softmax fice_policy_row_act wrote for `row`. fice_policy_recurrent: 1 when a skipped frame
 * would lose state (a MinGRU net), 0 for a feedforward resmlp. */
void fice_policy_row_probs(const FicePolicy *p, int row, float *out) {
    if (!row_ok(p, row) || out == NULL) return;
    memcpy(out, row_probs_slot_const(p, row), FICE_NUM_MACROS * sizeof(float));
}

int fice_policy_recurrent(const FicePolicy *p) {
    return p != NULL && !p->resmlp;
}

void fice_policy_row_logits(const FicePolicy *p, int row, float *out) {
    int width;
    if (!row_ok(p, row) || out == NULL) return;
    width = p->net->decoder->output_dim;
    memcpy(out, p->net->decoder->output + (size_t)row * (size_t)width,
           FICE_NUM_MACROS * sizeof(float));
}

static size_t linear_private_bytes(const Linear *layer) {
    if (layer == NULL) return 0;
    return sizeof(Linear)
        + (size_t)layer->batch_size * (size_t)layer->output_dim * sizeof(float);
}

static size_t mingru_private_bytes(const MinGRU *layer) {
    size_t n;
    int l;
    if (layer == NULL) return 0;
    n = sizeof(MinGRU);
    n += (size_t)layer->num_layers * (size_t)layer->batch_size
        * (size_t)layer->hidden_size * sizeof(float);
    n += (size_t)layer->batch_size * (size_t)layer->hidden_size * sizeof(float);
    n += (size_t)layer->num_layers * sizeof(Linear *);
    for (l = 0; l < layer->num_layers; ++l)
        n += linear_private_bytes(layer->proj[l]);
    return n;
}

size_t fice_policy_private_bytes(const FicePolicy *p) {
    size_t n;
    int rows;
    if (p == NULL || p->net == NULL) return 0;
    rows = p->net->num_agents;
    n = sizeof(*p) + sizeof(*p->net);
    n += (size_t)rows * (size_t)p->obs_size * sizeof(float);
    n += linear_private_bytes(p->net->encoder);
    n += linear_private_bytes(p->net->decoder);
    if (p->net->mingru != NULL) n += mingru_private_bytes(p->net->mingru);
    if (p->resmlp) {
        n += (size_t)p->num_layers * sizeof(struct FiceResBlock);
        n += 3 * (size_t)rows * (size_t)p->hidden_size * sizeof(float);
    }
    if (p->net->multidiscrete != NULL) n += sizeof(*p->net->multidiscrete);
    if (p->mlp) {
        n += linear_private_bytes(p->fc2);
        if (p->enc_out != NULL)
            n += (size_t)rows * (size_t)p->hidden_size * sizeof(float);
    }
    if (p->row_probs != NULL)
        n += (size_t)rows * (size_t)FICE_NUM_MACROS * sizeof(float);
    if (p->active_idx != NULL) n += (size_t)rows * sizeof(int);
    return n;
}

void fice_policy_free(FicePolicy *p) {
    if (p == NULL) return;
    free(p->fc2);
    free(p->enc_out);
    free(p->blocks);
    free(p->rx);
    free(p->rt);
    free(p->rh);
    if (p->net != NULL && p->resmlp) {
        /* free_puffernet would free a MinGRU this net does not have. */
        free(p->net->obs);
        free(p->net->encoder);
        free(p->net->decoder);
        free(p->net->multidiscrete);
        free(p->net);
    } else if (p->net != NULL) {
        free_puffernet(p->net);
    }
    if (!p->shared_weights) free(p->weights);
    free(p->row_probs);
    free(p->active_idx);
    free(p);
}
