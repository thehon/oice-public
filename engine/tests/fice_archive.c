/* Task 12.6a. Play a learned-policy round and restore a decision by
 * replaying the action prefix. t is the true state before that decision
 * is applied. The prefix is every earlier decision, held for
 * action_repeat frames, the same latch the training env uses.
 * A bot, when one seat is one, is only pool bot 8 or 9. */
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fice.h"
#include "fice_policy.h"

static int number(const char *text, int *out) {
    char *end = NULL;
    long value;
    errno = 0;
    value = strtol(text, &end, 10);
    if (end == text || *end != '\0' || errno == ERANGE || value < 0 || value > 1000000000L) return 0;
    *out = (int)value;
    return 1;
}

static unsigned long long mix(unsigned long long h, unsigned long long v) {
    h ^= v;
    h *= 0x100000001b3ull;
    return h;
}

static int body_centre_x(const FiceFighter *f) {
    const FiceHitArea *area = &f->data->motions[f->action].hit_area;
    int left = f->front ? area->left + f->x : f->data->graphic_size_x - area->right + f->x;
    int right = f->front ? area->right + f->x : f->data->graphic_size_x - area->left + f->x;
    return (left + right) / 2;
}

/* Value fields only. The fighter's character pointer is not part of the state. */
static unsigned long long hash_state(const FiceGame *g) {
    unsigned long long h = 0xcbf29ce484222325ull;
    int i;
    h = mix(h, (unsigned long long)g->s.frame);
    h = mix(h, (unsigned long long)g->s.round);
    h = mix(h, (unsigned long long)g->s.n_proj);
    for (i = 0; i < 2; ++i) {
        const FiceFighter *f = &g->s.f[i];
        h = mix(h, (unsigned long long)f->hp);
        h = mix(h, (unsigned long long)f->energy);
        h = mix(h, (unsigned long long)f->x);
        h = mix(h, (unsigned long long)f->y);
        h = mix(h, (unsigned long long)f->speed_x);
        h = mix(h, (unsigned long long)f->speed_y);
        h = mix(h, (unsigned long long)f->remaining_frame);
        h = mix(h, (unsigned long long)f->state);
        h = mix(h, (unsigned long long)f->action);
        h = mix(h, f->control ? 1ull : 0ull);
        h = mix(h, f->front ? 1ull : 0ull);
        h = mix(h, (unsigned long long)f->hit_count);
        h = mix(h, (unsigned long long)body_centre_x(f));
    }
    for (i = 0; i < g->s.n_proj; ++i) {
        const FiceAttack *a = &g->s.proj[i];
        h = mix(h, (unsigned long long)a->speed_x);
        h = mix(h, (unsigned long long)a->speed_y);
        h = mix(h, (unsigned long long)a->current_hit_area.left);
        h = mix(h, (unsigned long long)a->current_hit_area.right);
        h = mix(h, (unsigned long long)a->hit_damage);
        h = mix(h, a->player_number ? 1ull : 0ull);
        h = mix(h, (unsigned long long)a->current_frame);
    }
    return h;
}

static void bind_env(Env *env, float obs[2][FICE_OBS_SIZE], float action[2], float reward[2],
                      float terminal[2], unsigned char mask[2][FICE_NUM_MACROS]) {
    int player;
    memset(env, 0, sizeof(*env));
    for (player = 0; player < 2; ++player) {
        env->agents[player].observations = obs[player];
        env->agents[player].actions = &action[player];
        env->agents[player].rewards = &reward[player];
        env->agents[player].terminals = &terminal[player];
        env->agents[player].action_mask = mask[player];
    }
    env->num_agents = 2;
    env->bot_seat = -1;
}

static int open_match(Env *env, const char *chars, const char *c1, const char *c2,
                       int rounds, int round_frames, int delay, int action_repeat,
                       int seat, unsigned int seed, int java_round_start, int mirror_spawn,
                       int obs_spec) {
    FiceConfig config;
    char error[256];
    int player;
    env->rounds = rounds;
    env->round_frames = round_frames;
    env->delay = delay;
    env->action_repeat = action_repeat;
    env->hp_shaping = 0.0f;
    env->rng = seed;
    env->java_round_start = java_round_start;
    env->policy_seat = seat;
    env->mirror_spawn = mirror_spawn;
    if (obs_spec >= 3 && obs_spec <= 7) env->obs_spec = obs_spec;
    if (fice_load_char(chars, c1, &env->chars[0], error, (int)sizeof(error)) != 0 ||
        fice_load_char(chars, c2, &env->chars[1], error, (int)sizeof(error)) != 0) {
        fprintf(stderr, "character load failed: %s\n", error);
        return 0;
    }
    fice_config_default(&config);
    config.rounds = rounds;
    config.round_frames = round_frames;
    fice_init(&env->game, &config, &env->chars[0], &env->chars[1]);
    for (player = 0; player < 2; ++player) fice_bot_state_reset(&env->bot_state[player]);
    puf_reset(env);
    return 1;
}

static int clamp_action(int action, const unsigned char *mask) {
    if (action < 0 || action >= FICE_NUM_ISSUABLE || !mask[action]) return 0;
    return action;
}

typedef struct {
    char state[8];
    char action[24];
    int control, front, x, y, sx, sy, rem, cx, hp;
} Snap;

static void snap_fighter(Snap *s, const FiceFighter *f) {
    snprintf(s->state, sizeof(s->state), "%s", fice_state_names[f->state]);
    snprintf(s->action, sizeof(s->action), "%s", fice_action_names[f->action]);
    s->control = f->control ? 1 : 0;
    s->front = f->front ? 1 : 0;
    s->x = f->x;
    s->y = f->y;
    s->sx = f->speed_x;
    s->sy = f->speed_y;
    s->rem = f->remaining_frame;
    s->cx = body_centre_x(f);
    s->hp = f->hp;
}

static void write_snap(FILE *out, const Snap *s) {
    fprintf(out,
            "{\"state\":\"%s\",\"action\":\"%s\",\"control\":%d,\"front\":%d,"
            "\"x\":%d,\"y\":%d,\"sx\":%d,\"sy\":%d,\"rem\":%d,\"cx\":%d,\"hp\":%d}",
            s->state, s->action, s->control, s->front, s->x, s->y, s->sx, s->sy,
            s->rem, s->cx, s->hp);
}

static void write_fighter(FILE *out, const FiceFighter *f) {
    Snap snap;
    snap_fighter(&snap, f);
    write_snap(out, &snap);
}

static void write_decision(FILE *out, int round, int frame, int index, unsigned long long hash,
                           const int actions[2], const unsigned int rng[2], const Snap p[2],
                           const int *keys, int nkeys) {
    int i;
    fprintf(out,
            "{\"type\":\"decision\",\"round\":%d,\"frame\":%d,\"index\":%d,"
            "\"hash\":\"%016llx\",\"actions\":[%d,%d],\"rng\":[%u,%u],\"keys\":[",
            round, frame, index, hash, actions[0], actions[1], rng[0], rng[1]);
    for (i = 0; i < nkeys; ++i) {
        if (i) fputc(',', out);
        fprintf(out, "[%d,%d]", keys[i * 2], keys[i * 2 + 1]);
    }
    fputs("],\"p\":[", out);
    write_snap(out, &p[0]);
    fputc(',', out);
    write_snap(out, &p[1]);
    fputs("]}\n", out);
}

static int json_token(const char *text) {
    const unsigned char *p;
    if (text == NULL || text[0] == '\0') return 0;
    for (p = (const unsigned char *)text; *p != '\0'; ++p) {
        if (*p < 0x20 || *p == '"' || *p == '\\') return 0;
    }
    return 1;
}

static int hex64(const char *text) {
    int i;
    if (text == NULL || strlen(text) != 64) return 0;
    for (i = 0; i < 64; ++i) {
        char c = text[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return 0;
    }
    return 1;
}

static void free_pols(FicePolicy *pols[2]) {
    int i;
    for (i = 0; i < 2; ++i) {
        if (pols[i] != NULL) fice_policy_free(pols[i]);
        pols[i] = NULL;
    }
}

static int load_seat(FicePolicy **out, const char *weights) {
    char err[256];
    *out = fice_policy_load(weights, err, (int)sizeof(err));
    if (*out == NULL) {
        fprintf(stderr, "%s\n", err[0] ? err : "policy load failed");
        return 0;
    }
    return 1;
}

/* A branch is a second env and a second pair of policies. It replays the
 * prefix, then draws on rollout and repeat seeds. Those seeds are not the
 * live game's RNGs, and this function does not receive the live RNGs. */
static void side_branch(const char *chars, const char *c1, const char *c2,
                        const char *policy_weights, const char *opponent_weights,
                        int seat, int policy_bot, int opponent_bot,
                        int rounds, int round_frames, int delay, int action_repeat,
                        int java_round_start, int mirror_spawn, int spec,
                        const int (*past)[2], int n_past,
                        unsigned int rollout_seed, unsigned int repeat_seed) {
    Env env;
    float obs[2][FICE_OBS_SIZE];
    float action[2], reward[2], terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS];
    FicePolicy *pols[2] = {NULL, NULL};
    unsigned int rollout_rng = rollout_seed;
    unsigned int repeat_rng = repeat_seed;
    unsigned char *state0 = NULL, *state1 = NULL;
    size_t n0 = 0, n1 = 0;
    int i, player, chosen0 = 0, chosen1 = 0;
    unsigned long long hidden = 0xcbf29ce484222325ull;
    bind_env(&env, obs, action, reward, terminal, mask);
    if (policy_bot < 0 && !load_seat(&pols[seat], policy_weights)) return;
    if (opponent_bot < 0 && !load_seat(&pols[1 - seat], opponent_weights)) {
        free_pols(pols);
        return;
    }
    if (!open_match(&env, chars, c1, c2, rounds, round_frames, delay, action_repeat,
                    seat, 1u, java_round_start, mirror_spawn, spec)) {
        free_pols(pols);
        return;
    }
    for (player = 0; player < 2; ++player) {
        if (pols[player] != NULL) fice_policy_reset(pols[player]);
    }
    for (i = 0; i < n_past; ++i) {
        int phase;
        env.agents[0].actions[0] = (float)past[i][0];
        env.agents[1].actions[0] = (float)past[i][1];
        for (phase = 0; phase < action_repeat; ++phase) {
            if (env.boundary_reached) break;
            if (pols[0] != NULL)
                fice_policy_observe(pols[0], env.agents[0].observations, env.masks[0], NULL);
            if (pols[1] != NULL)
                fice_policy_observe(pols[1], env.agents[1].observations, env.masks[1], NULL);
            puf_step(&env);
            if (env.round_boundary_reached) {
                for (player = 0; player < 2; ++player) {
                    if (pols[player] != NULL) fice_policy_reset(pols[player]);
                }
                /* The recorder starts the next round's grid here. A full
                 * action_repeat window would step into that round. */
                break;
            }
        }
    }
    if (pols[0] != NULL) {
        n0 = fice_policy_state_size(pols[0]);
        state0 = (unsigned char *)malloc(n0 ? n0 : 1);
        if (state0 == NULL) {
            free_pols(pols);
            return;
        }
        fice_policy_state_save(pols[0], state0);
        chosen0 = fice_policy_act(pols[0], env.agents[0].observations, env.masks[0], &rollout_rng);
    }
    if (pols[1] != NULL) {
        n1 = fice_policy_state_size(pols[1]);
        state1 = (unsigned char *)malloc(n1 ? n1 : 1);
        if (state1 == NULL) {
            free(state0);
            free_pols(pols);
            return;
        }
        fice_policy_state_save(pols[1], state1);
        chosen1 = fice_policy_act(pols[1], env.agents[1].observations, env.masks[1], &repeat_rng);
    }
    for (i = 0; i < (int)n0; ++i) hidden = mix(hidden, state0[i]);
    for (i = 0; i < (int)n1; ++i) hidden = mix(hidden, state1[i]);
    fprintf(stderr, "branch %d %d %016llx\n", chosen0, chosen1, hidden);
    free(state0);
    free(state1);
    free_pols(pols);
}

/* weights is the policy on `seat`. opponent_weights is the other seat.
 * A bot id of -1 means that side is a checkpoint. Bot 8 or 9 may be one side.
 * branch_at < 0 plays the live game only. */
static int play(const char *chars, const char *c1, const char *c2, const char *source,
                const char *policy_id, const char *opponent_id,
                const char *policy_weights, const char *opponent_weights,
                const char *cadence, const char *engine_sha,
                int seed, int seat, int policy_bot, int opponent_bot, int rounds,
                int round_frames, int delay, int action_repeat,
                int java_round_start, int mirror_spawn, FILE *out,
                int branch_at, unsigned int rollout_seed, unsigned int repeat_seed) {
    Env env;
    float obs[2][FICE_OBS_SIZE];
    float action[2], reward[2], terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS];
    FicePolicy *pols[2] = {NULL, NULL};
    int bots[2] = {-1, -1};
    unsigned int *rngs[2];
    unsigned int policy_rng, opponent_rng;
    int index = 0;
    int spec = 0;
    int rc = 1;
    int hold = 0;
    int hold_round = 0, hold_frame = 0, hold_index = 0;
    int hold_actions[2] = {0, 0};
    unsigned int hold_rng[2] = {0, 0};
    unsigned long long hold_hash = 0;
    Snap hold_p[2];
    int hold_keys[16];
    int hold_nkeys = 0;
    int past[4096][2];
    int n_past = 0;
    int player;
    if (action_repeat > 8) {
        fprintf(stderr, "action_repeat %d exceeds the key buffer\n", action_repeat);
        return 1;
    }
    if (seat < 0 || seat > 1) return 1;
    if (policy_bot >= 0) bots[seat] = policy_bot;
    else if (!load_seat(&pols[seat], policy_weights)) goto done;
    if (opponent_bot >= 0) bots[1 - seat] = opponent_bot;
    else if (!load_seat(&pols[1 - seat], opponent_weights)) goto done;
    if (pols[0] != NULL && pols[1] != NULL &&
        fice_policy_obs_spec(pols[0]) != fice_policy_obs_spec(pols[1])) {
        fprintf(stderr, "the two policies disagree on obs_spec\n");
        goto done;
    }
    if (pols[0] != NULL) spec = fice_policy_obs_spec(pols[0]);
    else if (pols[1] != NULL) spec = fice_policy_obs_spec(pols[1]);
    bind_env(&env, obs, action, reward, terminal, mask);
    if (!open_match(&env, chars, c1, c2, rounds, round_frames, delay, action_repeat,
                    seat, (unsigned int)seed, java_round_start, mirror_spawn, spec))
        goto done;
    policy_rng = (unsigned int)seed ^ 0x9E3779B9u;
    opponent_rng = (unsigned int)seed ^ 0x85EBCA77u;
    for (player = 0; player < 2; ++player) {
        if (pols[player] != NULL) fice_policy_reset(pols[player]);
        if (bots[player] >= 0) rngs[player] = &env.rng;
        else rngs[player] = player == seat ? &policy_rng : &opponent_rng;
    }
    fprintf(out,
            "{\"type\":\"header\",\"source_id\":\"%s\",\"producer\":\"sim\","
            "\"c1\":\"%s\",\"c2\":\"%s\",\"seed\":%d,\"seat\":%d,"
            "\"policy_id\":\"%s\",\"opponent_id\":\"%s\","
            "\"policy_weights\":\"%s\",\"opponent_weights\":\"%s\","
            "\"policy_bot\":%d,\"opponent_bot\":%d,"
            "\"rounds\":%d,\"round_frames\":%d,\"delay\":%d,\"action_repeat\":%d,"
            "\"java_round_start\":%d,\"mirror_spawn\":%d,\"policy_cadence\":\"%s\","
            "\"engine_sha256\":\"%s\","
            "\"policy_rng\":%u,\"opponent_rng\":%u,\"env_rng\":%u}\n",
            source, c1, c2, seed, seat, policy_id, opponent_id,
            policy_weights != NULL ? policy_weights : "",
            opponent_weights != NULL ? opponent_weights : "",
            policy_bot, opponent_bot, rounds, round_frames, delay, action_repeat,
            java_round_start, mirror_spawn, cadence, engine_sha,
            policy_rng, opponent_rng, env.rng);
    while (!env.boundary_reached) {
        int decision = env.decision_tick % env.action_repeat == 0;
        if (decision) {
            const FiceFrame *view = fice_env_view(&env);
            if (hold) {
                write_decision(out, hold_round, hold_frame, hold_index, hold_hash,
                               hold_actions, hold_rng, hold_p, hold_keys, hold_nkeys);
                hold = 0;
            }
            hold = 1;
            hold_round = env.game.s.round;
            hold_frame = env.game.s.frame;
            hold_index = index;
            hold_hash = hash_state(&env.game);
            hold_rng[0] = *rngs[0];
            hold_rng[1] = *rngs[1];
            snap_fighter(&hold_p[0], &env.game.s.f[0]);
            snap_fighter(&hold_p[1], &env.game.s.f[1]);
            hold_nkeys = 0;
            if (branch_at == index) {
                side_branch(chars, c1, c2, policy_weights, opponent_weights,
                            seat, policy_bot, opponent_bot, rounds, round_frames,
                            delay, action_repeat, java_round_start, mirror_spawn, spec,
                            past, n_past, rollout_seed, repeat_seed);
            }
            for (player = 0; player < 2; ++player) {
                int chosen;
                if (pols[player] != NULL) {
                    chosen = fice_policy_act(pols[player], env.agents[player].observations,
                                             env.masks[player], rngs[player]);
                } else {
                    chosen = fice_bot_act_state(bots[player], view, player, env.masks[player],
                                                rngs[player], &env.bot_state[player]);
                }
                hold_actions[player] = clamp_action(chosen, env.masks[player]);
                action[player] = (float)hold_actions[player];
            }
            if (n_past < 4096) {
                past[n_past][0] = hold_actions[0];
                past[n_past][1] = hold_actions[1];
                n_past++;
            }
            index++;
        } else if (strcmp(cadence, "frame") == 0) {
            for (player = 0; player < 2; ++player) {
                if (pols[player] == NULL) continue;
                fice_policy_observe(pols[player], env.agents[player].observations,
                                    env.masks[player], rngs[player]);
            }
        }
        puf_step(&env);
        if (hold && hold_nkeys < action_repeat) {
            hold_keys[hold_nkeys * 2] = env.ctrl_key[0];
            hold_keys[hold_nkeys * 2 + 1] = env.ctrl_key[1];
            hold_nkeys++;
        }
        if (env.round_boundary_reached) {
            for (player = 0; player < 2; ++player) {
                if (pols[player] != NULL) fice_policy_reset(pols[player]);
            }
        }
        if (env.boundary_reached) break;
    }
    if (hold) {
        write_decision(out, hold_round, hold_frame, hold_index, hold_hash, hold_actions,
                       hold_rng, hold_p, hold_keys, hold_nkeys);
    }
    rc = 0;
done:
    free_pols(pols);
    return rc;
}

static int replay_prefix(Env *env, int action_repeat, FILE *actions) {
    char line[128];
    while (fgets(line, (int)sizeof(line), actions) != NULL) {
        int a0, a1, phase;
        char *end = NULL;
        if (line[0] == '\n' || line[0] == '\0') continue;
        a0 = (int)strtol(line, &end, 10);
        if (end == line) {
            fprintf(stderr, "bad action line\n");
            return 0;
        }
        a1 = (int)strtol(end, &end, 10);
        env->agents[0].actions[0] = (float)a0;
        env->agents[1].actions[0] = (float)a1;
        for (phase = 0; phase < action_repeat; ++phase) {
            if (env->boundary_reached) {
                fprintf(stderr, "prefix ran past the match\n");
                return 0;
            }
            puf_step(env);
            /* decision_tick restarts at the round boundary. Stop this
             * action's window there, the same place the recorder does. */
            if (env->round_boundary_reached) break;
        }
    }
    if (env->decision_tick % env->action_repeat != 0) {
        fprintf(stderr, "restore did not land on a decision\n");
        return 0;
    }
    return 1;
}

enum {
    CFG_JAVA = 1 << 0, CFG_MIRROR = 1 << 1, CFG_DELAY = 1 << 2, CFG_REPEAT = 1 << 3,
    CFG_ROUNDS = 1 << 4, CFG_FRAMES = 1 << 5, CFG_SEED = 1 << 6, CFG_CADENCE = 1 << 7,
    CFG_C1 = 1 << 8, CFG_C2 = 1 << 9, CFG_ENGINE = 1 << 10,
    CFG_ALL = (1 << 11) - 1
};

typedef struct {
    int java_round_start, mirror_spawn, delay, action_repeat, rounds, round_frames, seed;
    char cadence[32];
    char c1[32];
    char c2[32];
    char engine_sha[80];
    int seen;
} EntryConfig;

static int config_once(EntryConfig *cfg, int bit) {
    if (cfg->seen & bit) return 0;
    cfg->seen |= bit;
    return 1;
}

static int config_put(EntryConfig *cfg, const char *key, const char *value) {
    if (strcmp(key, "java_round_start") == 0) {
        if (!config_once(cfg, CFG_JAVA) || !number(value, &cfg->java_round_start)) return 0;
    } else if (strcmp(key, "mirror_spawn") == 0) {
        if (!config_once(cfg, CFG_MIRROR) || !number(value, &cfg->mirror_spawn)) return 0;
    } else if (strcmp(key, "delay") == 0) {
        if (!config_once(cfg, CFG_DELAY) || !number(value, &cfg->delay)) return 0;
    } else if (strcmp(key, "action_repeat") == 0) {
        if (!config_once(cfg, CFG_REPEAT) || !number(value, &cfg->action_repeat)) return 0;
    } else if (strcmp(key, "rounds") == 0) {
        if (!config_once(cfg, CFG_ROUNDS) || !number(value, &cfg->rounds)) return 0;
    } else if (strcmp(key, "round_frames") == 0) {
        if (!config_once(cfg, CFG_FRAMES) || !number(value, &cfg->round_frames)) return 0;
    } else if (strcmp(key, "seed") == 0) {
        if (!config_once(cfg, CFG_SEED) || !number(value, &cfg->seed)) return 0;
    } else if (strcmp(key, "policy_cadence") == 0) {
        if (!config_once(cfg, CFG_CADENCE) || !json_token(value) ||
            strlen(value) >= sizeof(cfg->cadence))
            return 0;
        snprintf(cfg->cadence, sizeof(cfg->cadence), "%s", value);
    } else if (strcmp(key, "c1") == 0) {
        if (!config_once(cfg, CFG_C1) || !json_token(value) || strlen(value) >= sizeof(cfg->c1))
            return 0;
        snprintf(cfg->c1, sizeof(cfg->c1), "%s", value);
    } else if (strcmp(key, "c2") == 0) {
        if (!config_once(cfg, CFG_C2) || !json_token(value) || strlen(value) >= sizeof(cfg->c2))
            return 0;
        snprintf(cfg->c2, sizeof(cfg->c2), "%s", value);
    } else if (strcmp(key, "engine_sha256") == 0) {
        if (!config_once(cfg, CFG_ENGINE) || !hex64(value)) return 0;
        snprintf(cfg->engine_sha, sizeof(cfg->engine_sha), "%s", value);
    } else {
        return 0;
    }
    return 1;
}

/* The entry's config is a block on stdin. The CLI is the env. Differing fields refuse. */
static int read_config(FILE *in, EntryConfig *cfg) {
    char line[256];
    memset(cfg, 0, sizeof(*cfg));
    if (fgets(line, (int)sizeof(line), in) == NULL) {
        fprintf(stderr, "missing config block\n");
        return 0;
    }
    if (strcmp(line, "config\n") != 0 && strcmp(line, "config") != 0) {
        fprintf(stderr, "missing config block\n");
        return 0;
    }
    while (fgets(line, (int)sizeof(line), in) != NULL) {
        char key[64], value[80];
        if (strcmp(line, "end\n") == 0 || strcmp(line, "end") == 0) {
            if (cfg->seen != CFG_ALL) {
                fprintf(stderr, "config is missing a field\n");
                return 0;
            }
            return 1;
        }
        if (sscanf(line, "%63s %79s", key, value) != 2) {
            fprintf(stderr, "bad config line\n");
            return 0;
        }
        if (!config_put(cfg, key, value)) {
            fprintf(stderr, "bad config field %s\n", key);
            return 0;
        }
    }
    fprintf(stderr, "config block did not end\n");
    return 0;
}

static int same_text(const char *field, const char *entry, const char *env) {
    if (strcmp(entry, env) == 0) return 1;
    fprintf(stderr, "config %s entry %s env %s\n", field, entry, env);
    return 0;
}

static int same_int(const char *field, int entry, int env) {
    if (entry == env) return 1;
    fprintf(stderr, "config %s entry %d env %d\n", field, entry, env);
    return 0;
}

static int config_matches(const EntryConfig *cfg, const char *c1, const char *c2,
                          const char *cadence, const char *engine_sha, int seed,
                          int rounds, int round_frames, int delay, int action_repeat,
                          int java_round_start, int mirror_spawn) {
    int ok = 1;
    if (!same_int("java_round_start", cfg->java_round_start, java_round_start)) ok = 0;
    if (!same_int("mirror_spawn", cfg->mirror_spawn, mirror_spawn)) ok = 0;
    if (!same_int("delay", cfg->delay, delay)) ok = 0;
    if (!same_int("action_repeat", cfg->action_repeat, action_repeat)) ok = 0;
    if (!same_int("rounds", cfg->rounds, rounds)) ok = 0;
    if (!same_int("round_frames", cfg->round_frames, round_frames)) ok = 0;
    if (!same_int("seed", cfg->seed, seed)) ok = 0;
    if (!same_text("policy_cadence", cfg->cadence, cadence)) ok = 0;
    if (!same_text("c1", cfg->c1, c1)) ok = 0;
    if (!same_text("c2", cfg->c2, c2)) ok = 0;
    if (!same_text("engine_sha256", cfg->engine_sha, engine_sha)) ok = 0;
    return ok;
}

static int verify(const char *chars, const char *c1, const char *c2, const char *cadence,
                  const char *engine_sha, int seed, int seat, int rounds, int round_frames,
                  int delay, int action_repeat, int java_round_start, int mirror_spawn,
                  unsigned long long want, int show, FILE *actions) {
    Env env;
    float obs[2][FICE_OBS_SIZE];
    float action[2], reward[2], terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS];
    EntryConfig cfg;
    unsigned long long got;
    if (!read_config(actions, &cfg)) return 1;
    if (!config_matches(&cfg, c1, c2, cadence, engine_sha, seed, rounds, round_frames, delay,
                        action_repeat, java_round_start, mirror_spawn))
        return 1;
    bind_env(&env, obs, action, reward, terminal, mask);
    if (!open_match(&env, chars, c1, c2, rounds, round_frames, delay, action_repeat,
                    seat, (unsigned int)seed, java_round_start, mirror_spawn, 0))
        return 1;
    if (!replay_prefix(&env, action_repeat, actions)) return 1;
    got = hash_state(&env.game);
    if (show) {
        printf("{\"hash\":\"%016llx\",\"frame\":%d,\"p\":[", got, env.game.s.frame);
        write_fighter(stdout, &env.game.s.f[0]);
        fputc(',', stdout);
        write_fighter(stdout, &env.game.s.f[1]);
        fputs("]}\n", stdout);
    }
    if (want != ~(unsigned long long)0 && got != want) {
        fprintf(stderr, "mismatch want %016llx got %016llx\n", want, got);
        return 1;
    }
    if (!show) printf("ok %016llx\n", got);
    return 0;
}

/* Replay the prefix through the current weights. Decision frames take one
 * draw, the same call the bridge's plain policy makes, and the frames
 * between them only observe. The RNG starts at the game seed and is not
 * reseeded when a round resets. `draw` is that sample at the restored
 * decision. */
static int probe_probs(const char *chars, const char *c1, const char *c2, const char *cadence,
                       const char *engine_sha, int seed, int seat, int rounds, int round_frames,
                       int delay, int action_repeat, int java_round_start, int mirror_spawn,
                       const char *weights, FILE *actions) {
    Env env;
    float obs[2][FICE_OBS_SIZE];
    float action[2], reward[2], terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS];
    float probs[FICE_NUM_MACROS];
    FicePolicy *pol = NULL;
    EntryConfig cfg;
    int spec = 0;
    int i;
    int draw;
    unsigned int policy_rng;
    unsigned long long got;
    if (!read_config(actions, &cfg)) return 1;
    if (!config_matches(&cfg, c1, c2, cadence, engine_sha, seed, rounds, round_frames, delay,
                        action_repeat, java_round_start, mirror_spawn))
        return 1;
    if (!load_seat(&pol, weights)) return 1;
    spec = fice_policy_obs_spec(pol);
    bind_env(&env, obs, action, reward, terminal, mask);
    if (!open_match(&env, chars, c1, c2, rounds, round_frames, delay, action_repeat,
                    seat, (unsigned int)seed, java_round_start, mirror_spawn, spec)) {
        fice_policy_free(pol);
        return 1;
    }
    fice_policy_reset(pol);
    policy_rng = (unsigned int)seed;
    {
        char line[128];
        while (fgets(line, (int)sizeof(line), actions) != NULL) {
            int a0, a1, phase;
            char *end = NULL;
            if (line[0] == '\n' || line[0] == '\0') continue;
            a0 = (int)strtol(line, &end, 10);
            if (end == line) {
                fprintf(stderr, "bad action line\n");
                fice_policy_free(pol);
                return 1;
            }
            a1 = (int)strtol(end, &end, 10);
            if (env.decision_tick % env.action_repeat != 0) {
                fprintf(stderr, "prefix line is not a decision\n");
                fice_policy_free(pol);
                return 1;
            }
            (void)fice_policy_act(pol, env.agents[seat].observations, env.masks[seat], &policy_rng);
            env.agents[0].actions[0] = (float)a0;
            env.agents[1].actions[0] = (float)a1;
            for (phase = 0; phase < action_repeat; ++phase) {
                if (env.boundary_reached) break;
                puf_step(&env);
                if (env.round_boundary_reached) {
                    fice_policy_reset(pol);
                    break;
                }
                if (phase + 1 < action_repeat)
                    fice_policy_observe(pol, env.agents[seat].observations, env.masks[seat], NULL);
            }
        }
    }
    if (env.decision_tick % env.action_repeat != 0) {
        fprintf(stderr, "restore did not land on a decision\n");
        fice_policy_free(pol);
        return 1;
    }
    draw = fice_policy_act(pol, env.agents[seat].observations, env.masks[seat], &policy_rng);
    fice_policy_last_probs(pol, probs);
    got = hash_state(&env.game);
    printf("{\"hash\":\"%016llx\",\"frame\":%d,\"seat\":%d,\"draw\":%d,\"probs\":[",
           got, env.game.s.frame, seat, draw);
    for (i = 0; i < FICE_NUM_ISSUABLE; ++i) {
        if (i) fputc(',', stdout);
        printf("%.8g", probs[i]);
    }
    printf("]}\n");
    fice_policy_free(pol);
    return 0;
}

/* 14.3b rework 1. One position of the fidelity measurement.
 * The own-seat policy is carried from the round start (ref) and, for W32 and
 * W64, zeroed at decision n-W. Probs at the first free decision and along the
 * next 8 decisions are on the reference trajectory. Rollouts share seeds. */
enum { FID_NEXT = 8, FID_ROLL_MAX = 64, FID_LAYER_MAX = 16 };

typedef struct {
    float first[FICE_NUM_MACROS];
    float next[FID_NEXT][FICE_NUM_MACROS];
    float hp[FID_ROLL_MAX];
    float wins[FID_ROLL_MAX];
    float l2[FID_LAYER_MAX];
    int nlayer;
} FidArm;

typedef struct {
    FidArm ref, w32, w64;
    int rollouts;
    int layers;
} FidRec;

static void fid_see(FicePolicy *pol, Env *env, int seat) {
    if (pol == NULL) return;
    fice_policy_observe(pol, env->agents[seat].observations, env->masks[seat], NULL);
}

static void fid_see_all(FicePolicy *ref, FicePolicy *w32, FicePolicy *w64, FicePolicy *opp,
                        Env *env, int own, int other) {
    fid_see(ref, env, own);
    fid_see(w32, env, own);
    fid_see(w64, env, own);
    fid_see(opp, env, other);
}

/* Apply one decision and observe the frames between this decision and the next.
 * The decision-frame forward has already run. Returns 0 if the round ends. */
static int fid_apply(Env *env, int a0, int a1, FicePolicy *ref, FicePolicy *w32, FicePolicy *w64,
                     FicePolicy *opp, int own, int other) {
    int phase;
    env->agents[0].actions[0] = (float)a0;
    env->agents[1].actions[0] = (float)a1;
    for (phase = 0; phase < env->action_repeat; ++phase) {
        puf_step(env);
        if (env->boundary_reached || env->round_boundary_reached) return 0;
        if (phase + 1 < env->action_repeat) fid_see_all(ref, w32, w64, opp, env, own, other);
    }
    return 1;
}

static void fid_masked(FicePolicy *pol, const unsigned char *mask, float *dst) {
    fice_policy_store_probs(pol, mask);
    fice_policy_last_probs(pol, dst);
}

static void fid_l2(const void *ref_state, const void *w_state, int layers, int hidden, float *out) {
    const float *ref = (const float *)ref_state;
    const float *w = (const float *)w_state;
    int layer, h;
    for (layer = 0; layer < layers; ++layer) {
        const float *a = ref + (size_t)layer * (size_t)hidden;
        const float *b = w + (size_t)layer * (size_t)hidden;
        double num = 0.0, den = 0.0;
        for (h = 0; h < hidden; ++h) {
            double d = (double)b[h] - (double)a[h];
            num += d * d;
            den += (double)a[h] * (double)a[h];
        }
        if (num <= 1e-24 && den <= 1e-24) out[layer] = 0.0f;
        else out[layer] = (float)(sqrt(num) / sqrt(den > 1e-24 ? den : 1e-24));
    }
}

static void fid_pad(FidArm *arm, const float *last, int have) {
    int i;
    for (i = have; i < FID_NEXT; ++i) memcpy(arm->next[i], last, sizeof(arm->first));
}

static int fid_bot_act(Env *env, int bot, int seat, unsigned int *rng) {
    const FiceFrame *view = fice_env_view(env);
    return fice_bot_act_state(bot, view, seat, env->masks[seat], rng, &env->bot_state[seat]);
}

static int fidelity_compute(const char *chars, const char *c1, const char *c2,
                            const char *weights, const char *opponent_weights, int opponent_bot,
                            int own, int rounds, int round_frames, int delay, int action_repeat,
                            int java_round_start, int mirror_spawn, unsigned int game_seed,
                            const int (*acts)[2], int n_acts, int rollouts, unsigned int rollout_seed,
                            FidRec *rec) {
    Env env;
    Env *snap = NULL;
    float obs[2][FICE_OBS_SIZE];
    float action[2], reward[2], terminal[2];
    unsigned char mask[2][FICE_NUM_MACROS];
    FicePolicy *ref = NULL, *w32 = NULL, *w64 = NULL, *opp = NULL;
    unsigned char *pre_ref = NULL, *pre_32 = NULL, *pre_64 = NULL, *pre_opp = NULL;
    size_t nstate = 0;
    int other = 1 - own;
    int spec = 0;
    int i, rep, layers, hidden;
    int rc = 1;
    unsigned int traj_own = rollout_seed ^ 0xA5A5u;
    unsigned int traj_opp = rollout_seed ^ 0x3C3Cu;
    unsigned int bot_rng = game_seed ^ 0x85EBCA77u;
    memset(rec, 0, sizeof(*rec));
    if (rollouts < 1 || rollouts > FID_ROLL_MAX || n_acts < 0 || own < 0 || own > 1) return 1;
    rec->rollouts = rollouts;
    if (!load_seat(&ref, weights) || !load_seat(&w32, weights) || !load_seat(&w64, weights)) goto done;
    if (opponent_bot < 0 && !load_seat(&opp, opponent_weights)) goto done;
    spec = fice_policy_obs_spec(ref);
    if (opp != NULL && fice_policy_obs_spec(opp) != spec) {
        fprintf(stderr, "fidelity: policies disagree on obs_spec\n");
        goto done;
    }
    layers = fice_policy_num_layers(ref);
    hidden = fice_policy_hidden_size(ref);
    if (layers < 1 || layers > FID_LAYER_MAX || hidden < 1) {
        fprintf(stderr, "fidelity: %d layers is outside 1..%d\n", layers, FID_LAYER_MAX);
        goto done;
    }
    rec->layers = layers;
    rec->w32.nlayer = layers;
    rec->w64.nlayer = layers;
    nstate = fice_policy_state_size(ref);
    pre_ref = (unsigned char *)malloc(nstate);
    pre_32 = (unsigned char *)malloc(nstate);
    pre_64 = (unsigned char *)malloc(nstate);
    if (opp != NULL) pre_opp = (unsigned char *)malloc(fice_policy_state_size(opp));
    if (pre_ref == NULL || pre_32 == NULL || pre_64 == NULL || (opp != NULL && pre_opp == NULL))
        goto done;
    bind_env(&env, obs, action, reward, terminal, mask);
    if (opponent_bot >= 0) {
        env.bot_policy = opponent_bot;
        /* Leave bot_seat at -1. The collector calls the bot itself, so a
         * recorded prefix action is not replaced and a rollout can still
         * ask the bot for its own action. */
    }
    if (!open_match(&env, chars, c1, c2, rounds, round_frames, delay, action_repeat,
                    own, game_seed, java_round_start, mirror_spawn, spec))
        goto done;
    fice_policy_reset(ref);
    fice_policy_reset(w32);
    fice_policy_reset(w64);
    if (opp != NULL) fice_policy_reset(opp);
    for (i = 0; i < n_acts; ++i) {
        int phase;
        if (n_acts >= 32 && i == n_acts - 32) fice_policy_reset(w32);
        if (n_acts >= 64 && i == n_acts - 64) fice_policy_reset(w64);
        fid_see_all(ref, w32, w64, opp, &env, own, other);
        if (opponent_bot >= 0)
            (void)fid_bot_act(&env, opponent_bot, other, &bot_rng);
        env.agents[0].actions[0] = (float)acts[i][0];
        env.agents[1].actions[0] = (float)acts[i][1];
        for (phase = 0; phase < action_repeat; ++phase) {
            puf_step(&env);
            if (env.boundary_reached || env.round_boundary_reached) {
                fprintf(stderr, "fidelity: prefix ended the round at decision %d\n", i);
                goto done;
            }
            if (phase + 1 < action_repeat) fid_see_all(ref, w32, w64, opp, &env, own, other);
        }
    }
    if (env.decision_tick % env.action_repeat != 0) {
        fprintf(stderr, "fidelity: prefix did not land on a decision\n");
        goto done;
    }
    /* State carried into the first free decision, before that observation. */
    fice_policy_state_save(ref, pre_ref);
    fice_policy_state_save(w32, pre_32);
    fice_policy_state_save(w64, pre_64);
    if (opp != NULL) fice_policy_state_save(opp, pre_opp);
    snap = (Env *)malloc(sizeof(Env));
    if (snap == NULL) goto done;
    memcpy(snap, &env, sizeof(env));
    fid_l2(pre_ref, pre_32, layers, hidden, rec->w32.l2);
    fid_l2(pre_ref, pre_64, layers, hidden, rec->w64.l2);

    /* Reference trajectory. The reference and the opponent choose; W only watches. */
    {
        int a_ref, a_opp, d, have = 0;
        int alive;
        a_ref = fice_policy_act(ref, env.agents[own].observations, env.masks[own], &traj_own);
        fid_see(w32, &env, own);
        fid_masked(w32, env.masks[own], rec->w32.first);
        fid_see(w64, &env, own);
        fid_masked(w64, env.masks[own], rec->w64.first);
        fice_policy_last_probs(ref, rec->ref.first);
        if (opp != NULL)
            a_opp = fice_policy_act(opp, env.agents[other].observations, env.masks[other], &traj_opp);
        else if (opponent_bot >= 0)
            a_opp = fid_bot_act(&env, opponent_bot, other, &traj_opp);
        else
            a_opp = 0;
        if (own == 0) alive = fid_apply(&env, a_ref, a_opp, ref, w32, w64, opp, own, other);
        else alive = fid_apply(&env, a_opp, a_ref, ref, w32, w64, opp, own, other);
        for (d = 0; d < FID_NEXT; ++d) {
            int ar, ao;
            if (!alive) break;
            ar = fice_policy_act(ref, env.agents[own].observations, env.masks[own], &traj_own);
            fice_policy_last_probs(ref, rec->ref.next[d]);
            fid_see(w32, &env, own);
            fid_masked(w32, env.masks[own], rec->w32.next[d]);
            fid_see(w64, &env, own);
            fid_masked(w64, env.masks[own], rec->w64.next[d]);
            if (opp != NULL)
                ao = fice_policy_act(opp, env.agents[other].observations, env.masks[other], &traj_opp);
            else if (opponent_bot >= 0)
                ao = fid_bot_act(&env, opponent_bot, other, &traj_opp);
            else
                ao = 0;
            have = d + 1;
            if (own == 0) alive = fid_apply(&env, ar, ao, ref, w32, w64, opp, own, other);
            else alive = fid_apply(&env, ao, ar, ref, w32, w64, opp, own, other);
        }
        {
            const float *pad = have > 0 ? rec->ref.next[have - 1] : rec->ref.first;
            const float *p32 = have > 0 ? rec->w32.next[have - 1] : rec->w32.first;
            const float *p64 = have > 0 ? rec->w64.next[have - 1] : rec->w64.first;
            fid_pad(&rec->ref, pad, have);
            fid_pad(&rec->w32, p32, have);
            fid_pad(&rec->w64, p64, have);
        }
    }

    for (rep = 0; rep < rollouts; ++rep) {
        FidArm *arms[3] = {&rec->ref, &rec->w32, &rec->w64};
        unsigned char *pres[3] = {pre_ref, pre_32, pre_64};
        FicePolicy *pols[3] = {ref, w32, w64};
        int arm;
        unsigned int own_rng0 = rollout_seed + (unsigned int)rep * 2u;
        unsigned int opp_rng0 = rollout_seed + (unsigned int)rep * 2u + 1u;
        for (arm = 0; arm < 3; ++arm) {
            int guard = 0;
            unsigned int own_rng = own_rng0;
            unsigned int opp_rng = opp_rng0;
            float diff;
            memcpy(&env, snap, sizeof(env));
            fice_policy_state_load(pols[arm], pres[arm]);
            if (opp != NULL) fice_policy_state_load(opp, pre_opp);
            env.rng = own_rng0 ^ 0x9E3779B9u;
            while (!env.boundary_reached && guard < round_frames + action_repeat + 4) {
                if (env.decision_tick % env.action_repeat == 0) {
                    int a_own = fice_policy_act(pols[arm], env.agents[own].observations,
                                                env.masks[own], &own_rng);
                    int a_opp;
                    env.agents[own].actions[0] = (float)a_own;
                    if (opp != NULL)
                        a_opp = fice_policy_act(opp, env.agents[other].observations,
                                                env.masks[other], &opp_rng);
                    else if (opponent_bot >= 0)
                        a_opp = fid_bot_act(&env, opponent_bot, other, &opp_rng);
                    else
                        a_opp = 0;
                    env.agents[other].actions[0] = (float)a_opp;
                }
                puf_step(&env);
                guard++;
                if (env.boundary_reached || env.round_boundary_reached) break;
                if (env.decision_tick % env.action_repeat != 0) {
                    fid_see(pols[arm], &env, own);
                    fid_see(opp, &env, other);
                }
            }
            if (!env.boundary_reached) {
                fprintf(stderr, "fidelity: rollout %d arm %d did not finish\n", rep, arm);
                goto done;
            }
            diff = (float)env.last_hp[own] - (float)env.last_hp[other];
            arms[arm]->hp[rep] = diff;
            arms[arm]->wins[rep] = env.last_hp[own] > env.last_hp[other] ? 1.0f
                : env.last_hp[own] == env.last_hp[other] ? 0.5f : 0.0f;
        }
    }
    rc = 0;
done:
    free(snap);
    free(pre_ref); free(pre_32); free(pre_64); free(pre_opp);
    fice_policy_free(ref); fice_policy_free(w32); fice_policy_free(w64); fice_policy_free(opp);
    return rc;
}

static void fid_write_probs(FILE *out, const float *p) {
    int i;
    fputc('[', out);
    for (i = 0; i < FICE_NUM_ISSUABLE; ++i) {
        if (i) fputc(',', out);
        fprintf(out, "%.8g", p[i]);
    }
    fputc(']', out);
}

static void fid_write_arm(FILE *out, const FidArm *arm, int rollouts, int with_l2) {
    int i;
    fputs("{\"first_probs\":", out);
    fid_write_probs(out, arm->first);
    fputs(",\"next_probs\":[", out);
    for (i = 0; i < FID_NEXT; ++i) {
        if (i) fputc(',', out);
        fid_write_probs(out, arm->next[i]);
    }
    fputs("],\"hp_diffs\":[", out);
    for (i = 0; i < rollouts; ++i) {
        if (i) fputc(',', out);
        fprintf(out, "%.8g", arm->hp[i]);
    }
    fputs("],\"wins\":[", out);
    for (i = 0; i < rollouts; ++i) {
        if (i) fputc(',', out);
        fprintf(out, "%.8g", arm->wins[i]);
    }
    fputc(']', out);
    if (with_l2) {
        fputs(",\"hidden_rel_l2\":[", out);
        for (i = 0; i < arm->nlayer; ++i) {
            if (i) fputc(',', out);
            fprintf(out, "%.8g", arm->l2[i]);
        }
        fputc(']', out);
    }
    fputc('}', out);
}

static void fid_write(FILE *out, const char *checkpoint, const char *tag, const char *position,
                      const FidRec *rec) {
    fputs("{\"checkpoint\":", out);
    fprintf(out, "\"%s\",\"tag\":\"%s\",\"position\":\"%s\",\"arms\":{\"ref\":", checkpoint, tag, position);
    fid_write_arm(out, &rec->ref, rec->rollouts, 0);
    fputs(",\"32\":", out);
    fid_write_arm(out, &rec->w32, rec->rollouts, 1);
    fputs(",\"64\":", out);
    fid_write_arm(out, &rec->w64, rec->rollouts, 1);
    fputs("}}\n", out);
}

static int fid_read_actions(FILE *in, int (**out)[2], int *n_out) {
    int cap = 64, n = 0;
    int (*acts)[2] = (int (*)[2])malloc((size_t)cap * sizeof(*acts));
    char line[128];
    if (acts == NULL) return 0;
    while (fgets(line, (int)sizeof(line), in) != NULL) {
        char *end = NULL;
        long a0, a1;
        int (*grown)[2];
        if (line[0] == '\n' || line[0] == '\0' || line[0] == '#') continue;
        errno = 0;
        a0 = strtol(line, &end, 10);
        if (end == line || errno != 0) { free(acts); return 0; }
        a1 = strtol(end, &end, 10);
        if (errno != 0 || a0 < 0 || a1 < 0 || a0 > 255 || a1 > 255) { free(acts); return 0; }
        if (n == cap) {
            cap *= 2;
            grown = (int (*)[2])realloc(acts, (size_t)cap * sizeof(*acts));
            if (grown == NULL) { free(acts); return 0; }
            acts = grown;
        }
        acts[n][0] = (int)a0;
        acts[n][1] = (int)a1;
        n++;
    }
    *out = acts;
    *n_out = n;
    return 1;
}

static int fid_same(const float *a, const float *b, int n) {
    return memcmp(a, b, (size_t)n * sizeof(float)) == 0;
}

/* Tiny non-zero checkpoint, two prefixes, 20 paired rollouts. Writes the
 * measurement file the scorer reads. */
static int fidelity_self_test(void) {
    const char *bin_path = "engine/build/fidelity_tiny.bin";
    const char *json_path = "engine/build/fidelity_tiny.json";
    const char *out_path = "engine/build/fidelity_fixture.json";
    int hidden = 8, layers = 1, i, count, n;
    FILE *bin, *json, *out;
    int short_n = 4, long_n = 40;
    int (*short_acts)[2], (*long_acts)[2];
    FidRec a, b, again;
    const char *chars = "third_party/FightingICE7.1/data/characters";
    if (system("mkdir -p engine/build") != 0) return 1;
    count = fice_policy_weight_count(fice_obs_width(fice_obs_spec_version()), hidden, layers, 0);
    bin = fopen(bin_path, "wb");
    if (bin == NULL) return 1;
    {
        /* obs[0] is own HP/400, about 1 at the round start. One encoder weight
         * copies it into hidden unit 0. The MinGRU gate on that unit is -3, so
         * the state approaches its fixed point slowly enough that 32 burn-in
         * frames and 40 still differ in float32. */
        int obs = fice_obs_width(fice_obs_spec_version());
        int dec_at = (hidden * obs + 7) & ~7;
        int gru_at = (dec_at + (FICE_NUM_ISSUABLE + 1) * hidden + 7) & ~7;
        float *w = (float *)calloc((size_t)count, sizeof(float));
        if (w == NULL) { fclose(bin); return 1; }
        w[0] = 1.0f;
        w[gru_at + hidden * hidden] = -3.0f;
        if (fwrite(w, sizeof(float), (size_t)count, bin) != (size_t)count) {
            free(w);
            fclose(bin);
            return 1;
        }
        free(w);
    }
    fclose(bin);
    json = fopen(json_path, "w");
    if (json == NULL) return 1;
    fprintf(json,
            "{\n  \"obs_size\": %d,\n  \"hidden_size\": %d,\n  \"num_layers\": %d,\n"
            "  \"act_sizes\": [\n    %d\n  ],\n  \"obs_spec\": %d,\n  \"abi\": %d,\n"
            "  \"sampling\": \"sample\",\n  \"run_id\": \"fidelity-fixture\",\n"
            "  \"global_step\": 0,\n  \"commit\": \"test\"\n}\n",
            fice_obs_width(fice_obs_spec_version()), hidden, layers, FICE_NUM_ISSUABLE,
            fice_obs_spec_version(), fice_abi_version());
    fclose(json);
    short_acts = (int (*)[2])calloc((size_t)short_n, sizeof(*short_acts));
    long_acts = (int (*)[2])calloc((size_t)long_n, sizeof(*long_acts));
    if (short_acts == NULL || long_acts == NULL) return 1;
    for (i = 0; i < long_n; ++i) {
        long_acts[i][0] = i % 5;
        long_acts[i][1] = (i + 2) % 5;
    }
    for (i = 0; i < short_n; ++i) {
        short_acts[i][0] = long_acts[i][0];
        short_acts[i][1] = long_acts[i][1];
    }
    if (fidelity_compute(chars, "ZEN", "ZEN", bin_path, bin_path, -1, 0, 1, 240, 14, 4,
                         1, 0, 7u, short_acts, short_n, 20, 14303u, &a) != 0)
        return 1;
    if (fidelity_compute(chars, "ZEN", "ZEN", bin_path, bin_path, -1, 0, 1, 240, 14, 4,
                         1, 0, 7u, short_acts, short_n, 20, 14303u, &again) != 0)
        return 1;
    if (fidelity_compute(chars, "ZEN", "ZEN", bin_path, bin_path, -1, 0, 1, 240, 14, 4,
                         1, 0, 11u, long_acts, long_n, 20, 14303u, &b) != 0)
        return 1;
    /* n < 32: zeroing is before the prefix, so every arm matches the reference. */
    if (!fid_same(a.ref.first, a.w32.first, FICE_NUM_ISSUABLE)
        || !fid_same(a.ref.first, a.w64.first, FICE_NUM_ISSUABLE)
        || !fid_same(a.ref.hp, a.w32.hp, 20) || !fid_same(a.ref.hp, a.w64.hp, 20)
        || !fid_same(a.ref.wins, a.w32.wins, 20)) {
        fprintf(stderr, "fidelity-self-test: short prefix arms diverged\n");
        return 1;
    }
    if (a.w32.l2[0] != 0.0f || a.w64.l2[0] != 0.0f) {
        fprintf(stderr, "fidelity-self-test: short prefix hidden l2 %g %g\n",
                a.w32.l2[0], a.w64.l2[0]);
        return 1;
    }
    if (!fid_same(a.ref.first, again.ref.first, FICE_NUM_ISSUABLE)
        || !fid_same(a.ref.hp, again.ref.hp, 20)) {
        fprintf(stderr, "fidelity-self-test: repeat is not deterministic\n");
        return 1;
    }
    /* n = 40 < 64, so W64 is the full prefix. W32 was zeroed 32 decisions back. */
    if (!fid_same(b.ref.first, b.w64.first, FICE_NUM_ISSUABLE) || b.w64.l2[0] != 0.0f) {
        fprintf(stderr, "fidelity-self-test: W64 did not match the reference\n");
        return 1;
    }
    if (b.w32.l2[0] == 0.0f && fid_same(b.ref.first, b.w32.first, FICE_NUM_ISSUABLE)) {
        fprintf(stderr, "fidelity-self-test: W32 did not leave the reference state\n");
        return 1;
    }
    for (n = 0; n < 3; ++n) {
        const FidArm *arm = n == 0 ? &b.ref : n == 1 ? &b.w32 : &b.w64;
        for (i = 0; i < 20; ++i) {
            if (arm->wins[i] != 0.0f && arm->wins[i] != 0.5f && arm->wins[i] != 1.0f) {
                fprintf(stderr, "fidelity-self-test: win %g\n", arm->wins[i]);
                return 1;
            }
        }
    }
    out = fopen(out_path, "w");
    if (out == NULL) return 1;
    fputs("{\"checkpoints\":[\"fixture\"],\"records\":[\n", out);
    fid_write(out, "fixture", "neutral_close", "short", &a);
    fputs(",\n", out);
    fid_write(out, "fixture", "neutral_close", "long", &b);
    fputs("]}\n", out);
    fclose(out);
    free(short_acts);
    free(long_acts);
    printf("fidelity-self-test ok\n");
    return 0;
}

static void usage(const char *program) {
    fprintf(stderr,
            "usage: %s play --chars DIR --c1 X --c2 Y --source ID --seed N --seat 0|1\n"
            "       --policy-weights PATH | --policy-bot 8|9 --policy-id ID\n"
            "       --opponent-weights PATH | --opponent-bot 8|9 --opponent-id ID\n"
            "       --java-round-start 0|1 --mirror-spawn 0|1 --policy-cadence frame\n"
            "       --engine-sha HEX --rounds N --round-frames N --delay N --action-repeat N\n"
            "       [--out FILE]\n"
            "       %s verify|show --chars DIR --c1 X --c2 Y --seed N --seat 0|1 --hash HEX\n"
            "       --java-round-start 0|1 --mirror-spawn 0|1 --policy-cadence frame\n"
            "       --engine-sha HEX --rounds N --round-frames N --delay N --action-repeat N\n"
            "       The entry config is a `config` ... `end` block on stdin, then actions.\n"
            "       %s fidelity --chars DIR --c1 X --c2 Y --policy-weights PATH\n"
            "       --opponent-weights PATH | --opponent-bot 8|9 --seat 0|1 --seed N\n"
            "       --rounds N --round-frames N --delay N --action-repeat N\n"
            "       --java-round-start 0|1 --mirror-spawn 0|1\n"
            "       --checkpoint NAME --tag TAG --position ID\n"
            "       [--rollouts 20] [--rollout-seed N]\n"
            "       Action lines `a0 a1` on stdin. One measurement record on stdout.\n"
            "       %s fidelity-self-test\n",
            program, program, program, program);
}

static int one_seat(const char *weights, int bot, const char *who) {
    int has_w = weights != NULL && weights[0] != '\0';
    int has_b = bot >= 0;
    if (has_w == has_b) {
        fprintf(stderr, "%s needs weights or bot 8 or 9\n", who);
        return 0;
    }
    if (has_b && bot != 8 && bot != 9) {
        fprintf(stderr, "%s bot %d is below 8\n", who, bot);
        return 0;
    }
    return 1;
}

static int flag_set(int *slot) {
    if (*slot) return 0;
    *slot = 1;
    return 1;
}

int main(int argc, char **argv) {
    const char *chars = NULL, *c1 = NULL, *c2 = NULL, *source = NULL, *out_path = NULL;
    const char *hash_text = NULL, *mode = NULL, *cadence = NULL, *engine_sha = NULL;
    const char *policy_weights = NULL, *opponent_weights = NULL;
    const char *policy_id = NULL, *opponent_id = NULL;
    int seed = 0, seat = 0, policy_bot = -1, opponent_bot = -1;
    int rounds = 0, round_frames = 0, delay = 0, action_repeat = 0;
    int java_round_start = 0, mirror_spawn = 0;
    int got_seed = 0, got_seat = 0, got_rounds = 0, got_frames = 0, got_delay = 0, got_repeat = 0;
    int got_java = 0, got_mirror = 0, got_policy_bot = 0, got_opponent_bot = 0;
    int branch_at = -1, got_rollout = 0, got_repeat_seed = 0;
    unsigned int rollout_seed = 0, repeat_seed = 0;
    const char *checkpoint = NULL, *fid_tag = NULL, *position = NULL;
    int fid_rollouts = 20, got_fid_rollouts = 0;
    int i;
    if (argc < 2) {
        usage(argv[0]);
        return 2;
    }
    mode = argv[1];
    for (i = 2; i < argc; i += 2) {
        if (i + 1 >= argc) {
            usage(argv[0]);
            return 2;
        }
        if (strcmp(argv[i], "--chars") == 0) chars = argv[i + 1];
        else if (strcmp(argv[i], "--c1") == 0) c1 = argv[i + 1];
        else if (strcmp(argv[i], "--c2") == 0) c2 = argv[i + 1];
        else if (strcmp(argv[i], "--source") == 0) source = argv[i + 1];
        else if (strcmp(argv[i], "--out") == 0) out_path = argv[i + 1];
        else if (strcmp(argv[i], "--hash") == 0) hash_text = argv[i + 1];
        else if (strcmp(argv[i], "--policy-weights") == 0) policy_weights = argv[i + 1];
        else if (strcmp(argv[i], "--opponent-weights") == 0) opponent_weights = argv[i + 1];
        else if (strcmp(argv[i], "--policy-id") == 0) policy_id = argv[i + 1];
        else if (strcmp(argv[i], "--opponent-id") == 0) opponent_id = argv[i + 1];
        else if (strcmp(argv[i], "--policy-cadence") == 0) cadence = argv[i + 1];
        else if (strcmp(argv[i], "--engine-sha") == 0) engine_sha = argv[i + 1];
        else if (strcmp(argv[i], "--seed") == 0) {
            if (!flag_set(&got_seed) || !number(argv[i + 1], &seed)) return 2;
        } else if (strcmp(argv[i], "--seat") == 0) {
            if (!flag_set(&got_seat) || !number(argv[i + 1], &seat)) return 2;
        } else if (strcmp(argv[i], "--policy-bot") == 0) {
            if (!flag_set(&got_policy_bot) || !number(argv[i + 1], &policy_bot)) return 2;
        } else if (strcmp(argv[i], "--opponent-bot") == 0) {
            if (!flag_set(&got_opponent_bot) || !number(argv[i + 1], &opponent_bot)) return 2;
        } else if (strcmp(argv[i], "--rounds") == 0) {
            if (!flag_set(&got_rounds) || !number(argv[i + 1], &rounds)) return 2;
        } else if (strcmp(argv[i], "--round-frames") == 0) {
            if (!flag_set(&got_frames) || !number(argv[i + 1], &round_frames)) return 2;
        } else if (strcmp(argv[i], "--delay") == 0) {
            if (!flag_set(&got_delay) || !number(argv[i + 1], &delay)) return 2;
        } else if (strcmp(argv[i], "--action-repeat") == 0) {
            if (!flag_set(&got_repeat) || !number(argv[i + 1], &action_repeat)) return 2;
        } else if (strcmp(argv[i], "--java-round-start") == 0) {
            if (!flag_set(&got_java) || !number(argv[i + 1], &java_round_start)) return 2;
        }         else if (strcmp(argv[i], "--mirror-spawn") == 0) {
            if (!flag_set(&got_mirror) || !number(argv[i + 1], &mirror_spawn)) return 2;
        } else if (strcmp(argv[i], "--branch-at") == 0) {
            if (!number(argv[i + 1], &branch_at)) return 2;
        } else if (strcmp(argv[i], "--rollout-seed") == 0) {
            int value = 0;
            if (!flag_set(&got_rollout) || !number(argv[i + 1], &value)) return 2;
            rollout_seed = (unsigned int)value;
        } else if (strcmp(argv[i], "--repeat-seed") == 0) {
            int value = 0;
            if (!flag_set(&got_repeat_seed) || !number(argv[i + 1], &value)) return 2;
            repeat_seed = (unsigned int)value;
        } else if (strcmp(argv[i], "--checkpoint") == 0) checkpoint = argv[i + 1];
        else if (strcmp(argv[i], "--tag") == 0) fid_tag = argv[i + 1];
        else if (strcmp(argv[i], "--position") == 0) position = argv[i + 1];
        else if (strcmp(argv[i], "--rollouts") == 0) {
            if (!flag_set(&got_fid_rollouts) || !number(argv[i + 1], &fid_rollouts)) return 2;
        } else {
            usage(argv[0]);
            return 2;
        }
    }
    if (!got_policy_bot) policy_bot = -1;
    if (!got_opponent_bot) opponent_bot = -1;
    (void)got_fid_rollouts;
    if (strcmp(mode, "fidelity-self-test") == 0) return fidelity_self_test();
    if (strcmp(mode, "fidelity") == 0) {
        int (*acts)[2] = NULL;
        int n_acts = 0;
        FidRec rec;
        unsigned int use_seed = got_rollout ? rollout_seed : 14303u;
        if (chars == NULL || c1 == NULL || c2 == NULL || policy_weights == NULL || checkpoint == NULL
            || fid_tag == NULL || position == NULL || !got_seed || !got_seat || !got_rounds
            || !got_frames || !got_delay || !got_repeat || !got_java || !got_mirror
            || !json_token(c1) || !json_token(c2) || !json_token(checkpoint) || !json_token(fid_tag)
            || !json_token(position) || seat > 1 || fid_rollouts < 1 || fid_rollouts > FID_ROLL_MAX
            || (opponent_bot < 0 && (opponent_weights == NULL || opponent_weights[0] == '\0'))) {
            usage(argv[0]);
            return 2;
        }
        if (!fid_read_actions(stdin, &acts, &n_acts)) return 1;
        if (fidelity_compute(chars, c1, c2, policy_weights, opponent_weights, opponent_bot, seat,
                            rounds, round_frames, delay, action_repeat, java_round_start, mirror_spawn,
                            (unsigned int)seed, acts, n_acts, fid_rollouts, use_seed, &rec) != 0) {
            free(acts);
            return 1;
        }
        fid_write(stdout, checkpoint, fid_tag, position, &rec);
        free(acts);
        return 0;
    }
    if (chars == NULL || c1 == NULL || c2 == NULL || cadence == NULL || engine_sha == NULL ||
        !got_seed || !got_seat || !got_rounds || !got_frames || !got_delay || !got_repeat ||
        !got_java || !got_mirror || seat > 1 || rounds < 1 || round_frames < 1 ||
        action_repeat < 1 || delay < 0 || delay > FICE_DELAY_MAX ||
        (java_round_start != 0 && java_round_start != 1) ||
        (mirror_spawn != 0 && mirror_spawn != 1) || strcmp(cadence, "frame") != 0 ||
        !hex64(engine_sha) || !json_token(c1) || !json_token(c2) || !json_token(cadence)) {
        usage(argv[0]);
        return 2;
    }
    if (strcmp(mode, "play") == 0) {
        FILE *out = stdout;
        int rc;
        char policy_bot_name[16], opponent_bot_name[16];
        if (source == NULL || !json_token(source)) {
            usage(argv[0]);
            return 2;
        }
        if (!one_seat(policy_weights, policy_bot, "policy")) return 2;
        if (!one_seat(opponent_weights, opponent_bot, "opponent")) return 2;
        if (policy_bot >= 0 && opponent_bot >= 0) {
            fprintf(stderr, "both seats are bots\n");
            return 2;
        }
        if (policy_bot >= 0) {
            snprintf(policy_bot_name, sizeof(policy_bot_name), "bot%d", policy_bot);
            policy_id = policy_bot_name;
            policy_weights = "";
        }
        if (opponent_bot >= 0) {
            snprintf(opponent_bot_name, sizeof(opponent_bot_name), "bot%d", opponent_bot);
            opponent_id = opponent_bot_name;
            opponent_weights = "";
        }
        if (policy_id == NULL || opponent_id == NULL || !json_token(policy_id) ||
            !json_token(opponent_id) ||
            (policy_weights[0] != '\0' && !json_token(policy_weights)) ||
            (opponent_weights[0] != '\0' && !json_token(opponent_weights))) {
            usage(argv[0]);
            return 2;
        }
        if (out_path != NULL) {
            out = fopen(out_path, "w");
            if (out == NULL) {
                perror(out_path);
                return 1;
            }
        }
        rc = play(chars, c1, c2, source, policy_id, opponent_id, policy_weights, opponent_weights,
                  cadence, engine_sha, seed, seat, policy_bot, opponent_bot, rounds, round_frames,
                  delay, action_repeat, java_round_start, mirror_spawn, out,
                  branch_at, rollout_seed, repeat_seed);
        if (out_path != NULL) fclose(out);
        return rc;
    }
    if (strcmp(mode, "probs") == 0) {
        if (policy_weights == NULL) {
            usage(argv[0]);
            return 2;
        }
        return probe_probs(chars, c1, c2, cadence, engine_sha, seed, seat, rounds, round_frames,
                           delay, action_repeat, java_round_start, mirror_spawn, policy_weights, stdin);
    }
    if (strcmp(mode, "verify") == 0 || strcmp(mode, "show") == 0) {
        unsigned long long want = ~(unsigned long long)0;
        int show = strcmp(mode, "show") == 0;
        if (hash_text != NULL) {
            char *end = NULL;
            errno = 0;
            want = strtoull(hash_text, &end, 16);
            if (end == hash_text || *end != '\0' || errno == ERANGE) return 2;
        } else if (!show) {
            usage(argv[0]);
            return 2;
        }
        return verify(chars, c1, c2, cadence, engine_sha, seed, seat, rounds, round_frames, delay,
                      action_repeat, java_round_start, mirror_spawn, want, show, stdin);
    }
    usage(argv[0]);
    return 2;
}
