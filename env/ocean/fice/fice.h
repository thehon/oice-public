#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

#include "buffer_profile.h"
#include "fice_core.h"
#include "fice_guard.h"

#ifdef __cplusplus
#define FICE_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define FICE_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif
FICE_STATIC_ASSERT(FICE_OBS_PROJ + FICE_OBS_V2_SIZE + 2 == FICE_OBS_V5_SIZE,
                   "projection tail is the v5 vector");

typedef float obs_t;
#define PUF_HAS_BOT_POLICY
#define PUF_HAS_ONE_EPISODE
#include "pufferenv.h"

#define OBS_SIZE FICE_OBS_SIZE
#define NUM_ATNS 1
#define ACT_SIZES {FICE_NUM_MACROS}

/* build_env.sh copies the verified engine implementation beside this header.
 * PufferLib compiles a header-only environment, so this is the one translation
 * unit where the engine is embedded. */
#include "fice_data.c"
#include "fice_command.c"
#include "fice_action.c"
#include "fice_bot.c"
#include "fice_engine.c"
#include "fice_log.c"
#include "fice_obs.c"
/* Task 9.1e. The projection packs a wire and calls fice_obs_project_wire.
 * env_eval and the bridge .so already link fice_wire.c on its own, so
 * they define FICE_WIRE_SEPARATE and must not embed a second copy. */
#ifndef FICE_WIRE_SEPARATE
#include "fice_wire.c"
#endif

/* Task 9.3. The trainer's loss and teacher install are compiled only
 * when this env is the one in the translation unit. */
#define FICE_DISTIL 1

/* Task 12.1. Incomplete on purpose: this header does not include the
 * search. A TU that never installs the ops steps with the pointers NULL. */
typedef struct FiceSearch FiceSearch;
typedef struct FicePolicy FicePolicy;

/* Same numbers as FICE_SEARCH_KIND_* in engine/fice_search_impl.h. */
#define FICE_FROZEN_KIND_FAIL 0
#define FICE_FROZEN_KIND_WARMUP 1
#define FICE_FROZEN_KIND_ROLLOUT 2
enum { FICE_FROZEN_MS_BUCKETS = 200 };

/* Not inside Env. bind_rollout copies Env, and the histogram must stay
 * with the training env. */
typedef struct FiceFrozenStats {
    long long searches, warmup, locked, fail, rollouts, eligible, served;
    long long honest_seen;
    double ms_sum;
    long long ms_n;
    long long ms_bucket[FICE_FROZEN_MS_BUCKETS];
    long long ms_over;
    /* 14P.0b. Thread-owned. The join in the trainer is the reader. */
    BufferCallCounts calls;
} FiceFrozenStats;

/* 14.3b. Tags in the reset table, in the order tools/reset_archive.py writes. */
#define FICE_RESET_TAGS 5

struct Log {
    float perf, score, episode_return, episode_length;
    float policy_0_score, policy_1_score, draw_rate, n;
    /* F5 Task 3: per-episode means/rates, never raw counts (D6). F7 Task 20:
     * entropy_in_range, attacks_into_block, fireballs_per_round,
     * time_cornered and attacks_landed_per_round describe policy_seat.
     * mean_distance is symmetric and is not one of those five. */
    float entropy_in_range, attacks_into_block, mean_distance, fireballs_per_round, time_cornered;
    /* F5 review S2: attacks_into_block is 0.0 both when nothing connected and
     * when nothing was blocked; this rate is how a reader tells them apart. */
    float attacks_landed_per_round;
    /* PHASE8.md Task B1. The level at episode end, summed like the other
     * fields. The dashboard divides by n, so the final frame is the level
     * the last episodes finished at. */
    float gas_level;
    /* 14.3b. Restored episodes stay out of every field above. All zero
     * when env.reset_share is 0. */
    float reset_n, reset_ordinary_n, reset_fallback, reset_hash_bad, reset_bad;
    float reset_replay_frames, reset_forced_frames, reset_free_frames;
    float reset_tag[FICE_RESET_TAGS];
};

struct Env {
    Log log;
    int num_agents;
    unsigned int rng;
    Agent agents[2];
    int tag, boundary_reached;
    FiceGame game;
    FiceCharData chars[2];
    unsigned char masks[2][FICE_NUM_MACROS];
    /* Task 16.1b. 0 masks the four hold actions (indices 42 to 45) for that
     * seat, whatever the state. Default 0: a seat plays only the old actions
     * until its checkpoint or config says holds. A scripted bot seat stays 0. */
    int hold_enabled[2];
    float bot_observations[OBS_SIZE];
    float bot_actions[NUM_ATNS];
    int num_bots, bot_policy, rounds, round_frames, delay, action_repeat;
    /* Task 10.6a. Per-seat pressure-bot state, reset with the controller. */
    FiceBotState bot_state[2];
    /* F7 Task 13. num_agents==1 puts the policy at policy_seat and the bot
     * on the other seat (the ladder's historical seat is 0). one_episode
     * makes puf_step a no-op after the first completed episode so a parallel
     * ladder cannot fill its game quota with a second episode from the envs
     * that finished first. prfeedback M1: agents[0]'s reward is that seat's
     * score, not score0. log.perf stays score0. */
    int policy_seat, one_episode;
    /* F7 Task 23. 0 is the committed spawn. 1, after fice_start_round
     * returns, exchanges the two fighters' x and front so index 0 stands
     * on the right. fice_start_round itself is unchanged. Not a config
     * key: mirror_spawn is never read from kwargs, so a training ini
     * cannot turn it on. Tests set the field. */
    int mirror_spawn;
    /* Task 6.6a. -1 leaves both seats on the agent buffers. 0 or 1, set
     * only by puf_set_bot_seat, plays that seat from fice_bot_act. Not a
     * kwargs key, so an ini cannot turn it on. 0 is a real seat, so a
     * zeroed Env is not off: puf_init stores -1, and a test that builds
     * an Env by hand must too. */
    int bot_seat;
    /* tick counts every frame of the configured match, so episode length
     * still spans every round. decision_tick is the controller clock and
     * restarts at each round. round_boundary_reached is set for the one
     * puf_step that handled a nonterminal FICE_ROUND_END. */
    int tick, decision_tick, round_boundary_reached, latched_action[2];
    FiceKey latched_keys[2][3];
    /* Most recently emitted key this round. Cleared with the latched macro
     * in fice_env_reset_round_control. The observation is built after the
     * key is chosen, so a decision still sees the previous emission. */
    bool ctrl_emitted[2];
    FiceKey ctrl_key[2];
    int ctrl_phase[2];
    /* Task 18.1b. Native CommandCenter cadence. cadence_cc is the ini key cadence_mode = cc; seat_cc[p] starts as
     * {cadence_cc, cadence_cc} and puf_set_seat_cc lets an evaluator put a cc seat against a legacy repeat seat. A cc
     * seat decides whenever its queue is empty (cc_pos >= cc_len): it issues one action, fice_cc_keys fills cc_keys
     * (1 or 3 keys) and each following step emits the next key, with no neutral padding. A repeat seat is the old
     * decision_tick % action_repeat clock, unchanged. is_decision[p] is 1 on a step where seat p issued an action, and
     * 0 while it drains a 3-key motion. live_control[p] is the engine's live control flag of each fighter after every step
     * (the policy's view is delayed; this is not); use_live_control = 1 tells observation builders to read it. */
    int cadence_cc, seat_cc[2], use_live_control;
    FiceKey cc_keys[2][3];
    int cc_pos[2], cc_len[2], is_decision[2];
    bool live_control[2];
    /* Task 18.1c. The last step's record, for evaluators and the bridge parity test. Unlike ctrl_* it survives the
     * round reset the step may have triggered. step_act is the validated action a seat issued this step (-1 when it
     * only drained or waited), step_front / step_empty the facing and emptiness of the delayed view a cc seat issued
     * from, step_key / step_phase the key emitted and its position in the queue. */
    int step_act[2], step_front[2], step_empty[2], step_phase[2];
    FiceKey step_key[2];
    /* Task 16.0b. Guard wrapper. guard_mode 0 is off (the default, and what a
     * rollout copy gets). When on it wraps guard_seat's decision: the key it
     * picks is held on every frame of the decision and is the key of record
     * (latched_keys, ctrl_key, the key history and the frame log all see it).
     * hold_forced_* is the catch-up's way to replay a recorded hold instead of
     * deciding. guard_info / guard_intended describe the last decision. */
    int guard_mode, guard_margin, guard_seat;
    bool hold_on[2];
    FiceKey hold_key[2];
    bool hold_forced_on[2];
    FiceKey hold_forced_key[2];
    int guard_info[2], guard_intended[2];
    bool guard_dec_on[2];   /* the last decision's hold, kept across a round reset */
    FiceKey guard_dec_key[2];
    /* Task 8.6. Last 12 emitted keys and last 3 macros this round.
     * Index 0 is the oldest retained. Cleared with the controller.
     * The observation's legality mask is the delayed fighter's state
     * mask. Gas and the decision mask stay on action_mask only. */
    FiceKey hist_key[2][FICE_OBS_HIST_KEYS];
    int hist_nkey[2];
    int hist_macro[2][FICE_OBS_HIST_MACROS];
    /* Task 18.2a. Observation v9: the last five issued macros, oldest first, and the delayed-snapshot tracker (both
     * cleared with the controller at every round start). priv_obs / aux_target, when the trainer points them at
     * per-seat buffers, receive the training-only live targets after every step; NULL (the default) is off. */
    int32_t macro9[2][FICE_OBS_V9_MACROS];
    int n_macro9[2];
    /* The emitted own keys, newest last, 30 deep. Unlike own_ring (the applied keys, dropped as soon as the engine ends a
     * round) it is dropped when the controller is, so the round's last call still sees its full history, as the bridge
     * does. */
    FiceKey keys9[2][FICE_INPUT_LIMIT];
    int n_keys9[2];
    FiceSnap snap[2];
    float *priv_obs[2];
    float *aux_target[2];
    int hist_nmacro[2];
    float hp_shaping, episode_return[2];
    /* 17.6a-env. Style reward terms, in units of the base term. All 0 (style_dist_pref 200) is today's env exactly. */
    float style_dealt, style_taken, style_time, style_dist, style_dist_pref;
    /* F5 Task 3 behavioural-metric accumulators, reset every episode. */
    int action_hist_in_range[FICE_NUM_MACROS];
    int attacks_connected, attacks_into_block_count, fireballs_spawned, cornered_frames;
    double distance_sum;
    /* HP at the moment the episode ended, captured before fice_reset_match
     * restores full HP for the next one. */
    int last_hp[2];
    /* prfeedback.md M2: score0 is round wins (best-of-`rounds`), not the
     * final round's HP alone -- a game with rounds > 1 must not have
     * rounds 1..rounds-1 decide nothing. Accumulated at every ROUND_END
     * and GAME_END, before fice_start_round/fice_reset_match clears HP;
     * reset every episode alongside the other F5 Task 3 accumulators. */
    float round_wins[2], hp_diff_sum;
    /* Task 8.0. HP each physical seat lost, summed over rounds:
     * max_hp[p] - hp at the round's end. Overkill (hp below 0) makes a
     * round's term larger than max_hp. Training does not read it. */
    float hp_lost_sum[2];
    /* PHASE7.md Task 2: hp_diff_sum's value at the moment the episode
     * ended, captured alongside last_hp[] (same reason: fice_env_reset_metrics
     * below zeroes hp_diff_sum for the next episode before a caller could
     * otherwise read it). This is the *episode's* margin (every round,
     * summed); last_hp[0]-last_hp[1] is only the final round's -- PHASE6.md
     * M2 fixed which one decides score0 but left env_eval.c reporting only
     * the final-round margin as if it summarised the whole match. */
    float last_hp_diff_sum;
    /* Task 8.0. hp_lost_sum captured at episode end, same reason. */
    float last_hp_lost_sum[2];
    /* Task 8.1. HP each seat finished the latest round at, written by
     * fice_env_record_round before start_round or reset_match restores
     * full HP. A search rollout reads it after puf_step. */
    int round_end_hp[2];
    /* PHASE8.md Task B1. frames_total counts per-env frames. puf_reset does
     * not clear it. gas_frames <= 0 is the native mask. num_bots > 0 turns
     * the curriculum off, so the on-box ladder is not measured at level 2.
     * gas_level is the level whose mask the current observation used. */
    long frames_total;
    int gas_frames;
    int gas_level;
    /* Task 4.1. 0 keeps the legal mask on every frame. Nonzero forces
     * neutral on frames the next puf_step will ignore. */
    int decision_mask;
    /* Task 8.6b. 3 writes 264 floats, 4 writes 516, 5 writes 728. 0, from
     * a hand-built Env that never called puf_init, writes the full buffer
     * and does not project: the projection runs only at FICE_OBS_SIZE. */
    int obs_spec;
    int obs_width;
    /* Task 16.10a. Spec 8's opponent-reading tracker, one per seat, game-scoped (puf_reset clears it, a round
     * boundary does not). read_off writes zeros for the block and nothing else changes (16.10b's control). */
    FiceRead read[2];
    int read_off;
    /* 17.4b1. 1 resets both trackers at every round boundary (env.read_scope round); 0, the default, is the game scope above. */
    int read_scope_round;
    /* Task 9.1b. Applied keys, one column per seat, oldest first. Longer
     * than game.hist by FICE_DELAY_MAX so a projection can take the last
     * `delay` keys as the catch-up and the 30 before those as own_hist.
     * hist_key stays the 12-key observation block; this ring is not it.
     * The scratch is outside the struct: one FiceGame is 103320 bytes,
     * and copying it on every search rollout was 1.83 µs against 2.62 µs
     * per puf_step, 7.9% of an 8-frame rollout. */
    FiceKey own_ring[2][FICE_INPUT_LIMIT + FICE_DELAY_MAX];
    int own_ring_n[2];
    float proj[2][FICE_OBS_V2_SIZE + 2];
    FiceGame *proj_scratch;
    /* Task 8.10d. 1 is Java's round: frame 0 is stepped before the first
     * observation, the key chosen at iteration i applies at frame i+1, and
     * the call on the round-ending frame is not applied in that round.
     * 0 is the previous environment. A hand-built Env leaves this 0.
     * puf_init's absent key is 1, matching env/config/fice.ini. */
    int java_round_start;
    /* Set once the round-ending frame has been stepped. The next puf_step
     * is the call whose key is not applied here. java_hold_game selects
     * the match reset over the next round. */
    int java_hold, java_hold_game;
    /* Task 8.0. Eval-only match trace. NULL in training. puf_step writes
     * one fice_log_frame per step, at the post-step state, before a round
     * reset drops that frame. trace_first_in_round is the log's
     * first-in-round flag and restarts after fice_log_next_round. */
    FILE *trace;
    int trace_first_in_round;
    /* Task 9.3. NULL leaves observations alone. The trainer installs one
     * policy per env and points the targets at the host pins. Eval,
     * search and smoke leave the pointers NULL, so a copied Env cannot
     * write a live buffer from a translation unit whose write function
     * is also NULL. */
    void *distil_policy;
    float *distil_target[2];
    float *distil_flag[2];
    int distil_every;
    int distil_decisions[2];
    unsigned int distil_seed0;
    /* Task 9.3j. HP in the completed-Q scale. 0 means 40, one big hit.
     * The trainer copies train.distil_q_scale here. max_hp is not the scale. */
    float distil_q_scale;
    /* Task 9.3k. Rollout frames. 0 means 16. The trainer copies
     * train.distil_horizon and refuses a value outside 1..64 at start. */
    int distil_horizon;
    /* Task 12.1. NULL is off. Rollout copies clear the pointer so a
     * shadow cannot search again. frozen_seat 0 is a real seat, so the
     * pointer is the switch, and puf_init stores -1. */
    FiceSearch *frozen_search;
    FiceFrozenStats *frozen_stats;
    int frozen_seat;
    int frozen_episode;
    int frozen_env_id;
    int frozen_lead;
    /* 14P.0b. The search budget installed with this env. 0 until set. */
    int frozen_k, frozen_n, frozen_h;
    unsigned int frozen_run_seed;
    /* Set for the step that closed the match. The trainer zeroes log.n
     * on a flush, and boundary_reached stays 1, so the episode count
     * cannot come from the log. */
    int frozen_match_end;
    /* 14.3b. NULL is off, and then none of the fields below is read. The
     * table is shared and read-only. */
    const struct FiceResetTable *reset_tab;
    float reset_share;
    int reset_burnin;    /* decisions; 0 is the full prefix */
    int reset_mode;      /* 0 targeted, 1 broad */
    unsigned int reset_rng;
    char char_name[2][32];
    /* The recorded actions being applied, or NULL. rs_next is the next
     * decision to apply, counted from the round start. */
    const unsigned char *rs_actions;
    int rs_n, rs_next, rs_tag;
    /* Frames of burn-in still to step. Rows with forced_left > 0 are forced. */
    int forced_left;
    int reset_active;    /* this episode began as a restore */
    int reset_pending;   /* the last step closed an episode */
    int reset_start_tick;
    unsigned long long rs_hash; /* archive state hash, 0 for broad */
    /* One float per physical seat, in the trainer's pin. NULL off. */
    float *forced_flag[2];
    /* Task 18.2b. One float per physical seat, in the trainer's pin; NULL off (train.mask_draining_frames 0, or a seat the
     * learner did not play). 1 on a row whose action the env will not use: a cc seat whose queue still holds keys, so the
     * next step is a draining frame of a 3-key motion. It describes the NEXT step, the same alignment as the observation. */
    float *actor_forced_flag[2];
};

static FiceKey fice_env_key(const Env *env, int player);

/* Whether the next step is a decision for `player`: an empty cc queue, or tick 0 of the repeat clock. */
static bool fice_env_decides(const Env *env, int player) {
    if (env->seat_cc[player]) return env->cc_pos[player] >= env->cc_len[player];
    return env->decision_tick % env->action_repeat == 0;
}

/* The key a cc seat emits this step. The queue is never empty here: fice_env_choose refilled it. */
static FiceKey fice_env_cc_key(Env *env, int player) {
    assert(env->cc_pos[player] < env->cc_len[player]);
    return env->cc_keys[player][env->cc_pos[player]++];
}

static FiceKey fice_env_seat_key(Env *env, int player) {
    return env->seat_cc[player] ? fice_env_cc_key(env, player) : fice_env_key(env, player);
}

static int fice_env_phase(const Env *env, int player) {
    return env->seat_cc[player] ? env->cc_pos[player] - 1 : env->decision_tick % env->action_repeat;
}

static FiceKey fice_env_key(const Env *env, int player) {
    int at = env->decision_tick % env->action_repeat;
    if (at >= 3) return env->hold_on[player] ? env->hold_key[player] : 0;
    return env->latched_keys[player][at];
}

static const FiceFrame *fice_env_view(const Env *env) {
    int index;
    if (env->delay == 0) return &env->game.s;
    /* F7 Task 5: only the exact engine-faithful default reuses
     * fice_delayed_view's own fixed 14-frame lookback; any other configured
     * delay (below 14, or above it up to FICE_DELAY_MAX -- the delay
     * ablation's 20-frame point) computes its own index into the now-larger
     * ring instead of wrapping into frames the ring at the old, smaller
     * capacity never retained. */
    if (env->delay == FICE_DELAY) return fice_delayed_view(&env->game);
    index = env->game.next_frame - 1 - env->delay;
    if (index < 0) return &env->game.empty_view;
    return &env->game.delay_ring[index % (FICE_DELAY_MAX + 1)];
}

/* num_agents==2: both seats are agents, in order. num_agents==1: the single
 * agent buffer is the policy, sitting at policy_seat (0 unless a seat-1
 * differential test moved it). The other seat is the scripted bot. */
static int fice_env_agent_index(const Env *env, int player) {
    if (env->num_agents >= 2) return player < env->num_agents ? player : -1;
    return player == env->policy_seat ? 0 : -1;
}

/* AND the curriculum into the state mask. Level 0 is all ones, so
 * gas_frames <= 0 leaves the bytes unchanged. num_bots > 0 skips the AND. */
static void fice_env_and_gas(Env *env, int player) {
    int index;
    int level;
    if (env->num_bots > 0) {
        env->gas_level = 0;
        return;
    }
    level = fice_gas_level_at(env->frames_total, (long)env->gas_frames);
    env->gas_level = level;
    /* The curriculum table is the 42 motion actions; holds are not staged. */
    for (index = 0; index < FICE_NUM_ISSUABLE; ++index) {
        env->masks[player][index] = (unsigned char)(
            env->masks[player][index] & fice_gas_level[level][index]);
    }
}

static void fice_env_push_key(Env *env, int player, FiceKey key) {
    int n = env->hist_nkey[player];
    if (env->n_keys9[player] >= FICE_INPUT_LIMIT) {
        memmove(env->keys9[player], env->keys9[player] + 1, (FICE_INPUT_LIMIT - 1) * sizeof(env->keys9[player][0]));
        env->n_keys9[player] = FICE_INPUT_LIMIT - 1;
    }
    env->keys9[player][env->n_keys9[player]++] = key;
    if (n < 0) n = 0;
    if (n >= FICE_OBS_HIST_KEYS) {
        memmove(env->hist_key[player], env->hist_key[player] + 1,
                (size_t)(FICE_OBS_HIST_KEYS - 1) * sizeof(env->hist_key[player][0]));
        env->hist_key[player][FICE_OBS_HIST_KEYS - 1] = key;
        env->hist_nkey[player] = FICE_OBS_HIST_KEYS;
        return;
    }
    env->hist_key[player][n] = key;
    env->hist_nkey[player] = n + 1;
}

static void fice_env_push_macro9(Env *env, int player, int action);

static void fice_env_push_macro(Env *env, int player, int action) {
    int n = env->hist_nmacro[player];
    fice_env_push_macro9(env, player, action);
    if (n < 0) n = 0;
    if (n >= FICE_OBS_HIST_MACROS) {
        memmove(env->hist_macro[player], env->hist_macro[player] + 1,
                (size_t)(FICE_OBS_HIST_MACROS - 1) * sizeof(env->hist_macro[player][0]));
        env->hist_macro[player][FICE_OBS_HIST_MACROS - 1] = action;
        env->hist_nmacro[player] = FICE_OBS_HIST_MACROS;
        return;
    }
    env->hist_macro[player][n] = action;
    env->hist_nmacro[player] = n + 1;
}

static void fice_env_push_macro9(Env *env, int player, int action) {
    int n = env->n_macro9[player];
    if (n >= FICE_OBS_V9_MACROS) {
        memmove(env->macro9[player], env->macro9[player] + 1, (FICE_OBS_V9_MACROS - 1) * sizeof(env->macro9[player][0]));
        env->macro9[player][FICE_OBS_V9_MACROS - 1] = action;
        return;
    }
    env->macro9[player][n] = action;
    env->n_macro9[player] = n + 1;
}

static FicePending fice_env_pending(const Env *env, int player) {
    FicePending pending;
    int slot;
    int n_keys = env->hist_nkey[player];
    int n_macros = env->hist_nmacro[player];
    memset(&pending, 0, sizeof(pending));
    if (n_keys < 0) n_keys = 0;
    if (n_keys > FICE_OBS_HIST_KEYS) n_keys = FICE_OBS_HIST_KEYS;
    if (n_macros < 0) n_macros = 0;
    if (n_macros > FICE_OBS_HIST_MACROS) n_macros = FICE_OBS_HIST_MACROS;
    pending.n_keys = n_keys;
    pending.n_macros = n_macros;
    for (slot = 0; slot < n_keys; ++slot) pending.keys[slot] = env->hist_key[player][slot];
    for (slot = 0; slot < n_macros; ++slot) pending.macros[slot] = env->hist_macro[player][slot];
    return pending;
}

static FiceCtrl fice_env_ctrl(const Env *env, int player) {
    FiceCtrl ctrl;
    ctrl.action = env->latched_action[player];
    ctrl.key = env->ctrl_key[player];
    ctrl.phase = env->ctrl_phase[player];
    ctrl.action_repeat = env->action_repeat;
    ctrl.valid = env->ctrl_emitted[player];
    return ctrl;
}

static void fice_env_push_own(Env *env, int player, FiceKey key) {
    enum { cap = FICE_INPUT_LIMIT + FICE_DELAY_MAX };
    int n = env->own_ring_n[player];
    if (n < 0) n = 0;
    if (n >= cap) {
        memmove(env->own_ring[player], env->own_ring[player] + 1,
                (size_t)(cap - 1) * sizeof(env->own_ring[player][0]));
        env->own_ring[player][cap - 1] = key;
        env->own_ring_n[player] = cap;
        return;
    }
    env->own_ring[player][n] = key;
    env->own_ring_n[player] = n + 1;
}

/* fice_step appends the applied key, then drops the whole history when
 * the round ends. The ring does the same, so its last min(n, 30) keys
 * stay equal to game.hist's own column. */
static void fice_env_note_applied(Env *env, FiceKey k0, FiceKey k1, FiceStatus status) {
    fice_env_push_own(env, 0, k0);
    fice_env_push_own(env, 1, k1);
    if (status != FICE_RUNNING) {
        env->own_ring_n[0] = 0;
        env->own_ring_n[1] = 0;
    }
}

static void fice_env_check_own_ring(const Env *env) {
    int player;
    int n_hist = (int)env->game.n_hist;
    if (n_hist < 0) n_hist = 0;
    if (n_hist > FICE_INPUT_LIMIT) n_hist = FICE_INPUT_LIMIT;
    for (player = 0; player < 2; ++player) {
        int n = env->own_ring_n[player];
        int take = n < FICE_INPUT_LIMIT ? n : FICE_INPUT_LIMIT;
        int i;
        assert(take == n_hist);
        for (i = 0; i < n_hist; ++i)
            assert(env->own_ring[player][n - n_hist + i] == env->game.hist[i][player]);
    }
}

static void fice_env_init_scratch(Env *env) {
    if (env->proj_scratch == NULL) {
        env->proj_scratch = (FiceGame *)calloc(1, sizeof(*env->proj_scratch));
        if (env->proj_scratch == NULL) {
            fprintf(stderr, "fice: projection scratch allocation failed\n");
            abort();
        }
    }
    fice_init(env->proj_scratch, &env->game.cfg, &env->chars[0], &env->chars[1]);
}

/* Task 9.1e. Pack the delayed frame and project with the bridge's
 * function. The ring is oldest first; fice_obs_project_wire splits off
 * the catch-up. A short ring (the round just ended, or the opening
 * frames) leaves the catch-up at zero, and a catch-up that crosses the
 * round end still comes back valid 0. */
static void fice_env_fill_projection(Env *env, int player, const FiceFrame *view) {
    unsigned char wire[439];
    int delay = env->delay;
    int n = env->own_ring_n[player];
    int rc;
    assert(env->proj_scratch != NULL);
    if (delay < 0) delay = 0;
    if (delay > FICE_DELAY_MAX) delay = FICE_DELAY_MAX;
    assert(fice_wire_size() == (int)sizeof(wire));
    rc = fice_wire_from_frame(view, player, wire, (int)sizeof(wire));
    if (rc == 0) {
        rc = fice_obs_project_wire(env->proj_scratch, wire, (int)sizeof(wire), player,
                                   n > 0 ? env->own_ring[player] : NULL, n, delay,
                                   env->proj[player]);
    }
    if (rc != 0) {
        memset(env->proj[player], 0, sizeof(env->proj[player]));
        env->proj[player][FICE_OBS_V2_SIZE + 1] = (float)delay / 16.0f;
    }
}

/* Task 16.1c. Observation v7's block, entries 516 to 571 of `row`, from a view: the facing and state are
 * the delayed view's. A caller with no history (the belief's blind row) passes no keys and no pending. */
static void fice_env_fill_v7_view(const FiceFrame *view, int player, const FiceKey *keys, int n_keys,
                                  const FicePending *pending, float *row) {
    bool front = view->empty ? fice_empty_front(player) : view->f[player].front;
    FiceState state = view->empty ? FICE_S_STAND : view->f[player].state;
    fice_obs_fill_v7(row, keys, n_keys, front, state, pending);
}

/* Task 16.10a. Feed the seat's tracker the delayed view (once per observation; a repeated frame is ignored)
 * and write the 16-float block at 264 of a v8 row. */
static void fice_env_read_block(Env *env, int player, const FiceFrame *view, float *row) {
    fice_read_update(&env->read[player], view, player);
    if (env->read_off) memset(row + FICE_OBS_V8_BLOCK, 0, FICE_OBS_READ_W * sizeof(float));
    else fice_read_fill(&env->read[player], row + FICE_OBS_V8_BLOCK);
}

/* Task 18.2a. Entries 264 to 751 of a v9 row. The delayed view feeds the snapshot tracker (once per frame number), the
 * keys are the emitted own keys, the macros the last five issued; live control is the live fighter's flag when the env
 * asks for it, and the queue remainder is what a cc seat has left to send. */
static void fice_env_fill_v9(Env *env, int player, const FiceFrame *view, float *row) {
    FiceProtoView proto;
    int n = env->n_keys9[player];
    int rem = env->seat_cc[player] ? env->cc_len[player] - env->cc_pos[player] : 0;
    fice_proto_from_frame(view, &proto);
    fice_snap_update_proto(&env->snap[player], &proto, player);
    fice_obs_fill_v9(row, &proto, player, n > 0 ? env->keys9[player] : NULL, n, env->macro9[player],
                     env->n_macro9[player], &env->snap[player],
                     env->use_live_control && env->game.s.f[player].control ? 1.0f : 0.0f, rem > 0 ? rem : 0);
}

static int fice_env_row_width(const Env *env) {
    /* 516 is spec 4. FICE_OBS_SIZE is 728 after 9.1a, so a v4 row must
     * match FICE_OBS_V4_SIZE or this copies the v5 tail into a 516-float
     * trainer buffer. */
    if (env->obs_width == FICE_OBS_V2_SIZE || env->obs_width == FICE_OBS_V3_SIZE
        || env->obs_width == FICE_OBS_V4_SIZE || env->obs_width == FICE_OBS_V5_SIZE
        || env->obs_width == FICE_OBS_SIZE || env->obs_width == FICE_OBS_V7_SIZE
        || env->obs_width == FICE_OBS_V8_SIZE || env->obs_width == FICE_OBS_V9_SIZE)
        return env->obs_width;
    return FICE_OBS_SIZE;
}

/* Task 9.3. Each translation unit has its own pointer. The trainer
 * installs fice_distil_bonus (9.3h: the target buffer holds the
 * improvement b, not a distribution). A search or eval binary leaves it
 * NULL. */
static void (*fice_distil_write)(Env *env, void *policy, int seat,
                                 unsigned int seed, float *target) = NULL;

static unsigned int fice_distil_row_seed(unsigned int seed0, int seat, int decision) {
    unsigned int x = seed0 * 1664525u + (unsigned int)seat + 1u;
    x = x * 1664525u + (unsigned int)decision + 1u;
    x ^= x >> 16;
    return x ? x : 1u;
}

/* Decision rows are decision_tick % action_repeat == 0, the same rows
 * the mask describes. The first decision of an episode is 1 and is not
 * flagged when distil_every is 8. The counter restarts in puf_reset and
 * at episode close, not at a round boundary. */
static void fice_distil_maybe(Env *env) {
    int seat;
    int active;
    if (env->action_repeat < 1) return;
    active = env->distil_policy != NULL && fice_distil_write != NULL && env->distil_every > 0;
    for (seat = 0; seat < 2; ++seat) {
        int dec, flagged;
        /* Task 18.1c. The decision rows are the 4-frame clock. A repeat seat keeps them; a cc seat is refused. */
        if (!fice_env_decides(env, seat) || !active || seat >= env->num_agents) {
            if (env->distil_flag[seat]) env->distil_flag[seat][0] = 0.0f;
            continue;
        }
        if (env->seat_cc[seat]) {
            fprintf(stderr, "cadence cc is refused with distillation rows (seat %d): they follow the 4-frame clock\n",
                    seat);
            abort();
        }
        dec = ++env->distil_decisions[seat];
        flagged = (dec % env->distil_every) == 0;
        if (env->distil_flag[seat])
            env->distil_flag[seat][0] = flagged ? 1.0f : 0.0f;
        if (!flagged || env->distil_target[seat] == NULL) continue;
        fice_distil_write(env, env->distil_policy, seat,
                          fice_distil_row_seed(env->distil_seed0, seat, dec),
                          env->distil_target[seat]);
    }
}

static void fice_env_observations(Env *env) {
    int player;
    int width = fice_env_row_width(env);
    const FiceFrame *view = fice_env_view(env);
    for (player = 0; player < 2; ++player) {
        int agent = fice_env_agent_index(env, player);
        float *observation = agent >= 0 ? env->agents[agent].observations : env->bot_observations;
        if (observation != NULL) {
            float full[FICE_OBS_SIZE];
            FiceCtrl ctrl = fice_env_ctrl(env, player);
            FicePending pending = fice_env_pending(env, player);
            fice_obs_from_frame_pending(view, player, &ctrl, &pending, full);
            /* Task 16.1c. A v7 row is entries 0 to 515, then the hold block at 516. */
            memcpy(observation, full,
                   (size_t)(width == FICE_OBS_V7_SIZE ? FICE_OBS_V7_BLOCK
                            : width == FICE_OBS_V8_SIZE ? FICE_OBS_V8_BLOCK
                            : width == FICE_OBS_V9_SIZE ? FICE_OBS_V3_SIZE : width) * sizeof(float));
            if (width == FICE_OBS_V9_SIZE) fice_env_fill_v9(env, player, view, observation);
            if (width == FICE_OBS_V8_SIZE) fice_env_read_block(env, player, view, observation);
            /* Task 9.1b. Decision rows recompute the projection. The rows
             * between them repeat that block. obs_width 0 writes 728 and
             * does not project, so a v3 or v4 cell pays nothing here. */
            if (env->obs_width == FICE_OBS_V5_SIZE || env->obs_width == FICE_OBS_SIZE) {
                if (env->action_repeat > 0 && fice_env_decides(env, player))
                    fice_env_fill_projection(env, player, view);
                memcpy(observation + FICE_OBS_PROJ, env->proj[player],
                       (size_t)(FICE_OBS_V2_SIZE + 2) * sizeof(float));
            }
            /* Task 16.1b. v6: the lever list and the hold legality. The keys are the
             * applied ones (own_ring, oldest first), the facing and state are
             * the delayed view's, so the policy sees what it may. */
            if (env->obs_width == FICE_OBS_V7_SIZE)
                fice_env_fill_v7_view(view, player, env->own_ring[player], env->own_ring_n[player], &pending,
                                      observation);
            if (env->obs_width == FICE_OBS_SIZE) {
                bool front = view->empty ? fice_empty_front(player) : view->f[player].front;
                FiceState state = view->empty ? FICE_S_STAND : view->f[player].state;
                fice_obs_fill_v6(observation, env->own_ring[player], env->own_ring_n[player], front,
                                 state, &pending);
            }
        }
        /* Delay-ring frames preserve the character-data pointer.  Empty views
         * deliberately have no valid fighter data, so use the frozen mask. */
        if (view->empty) fice_action_mask_empty(env->masks[player]);
        else fice_action_mask(&view->f[player], env->masks[player]);
        fice_hold_mask(view->empty ? FICE_S_STAND : view->f[player].state, env->hold_enabled[player],
                       env->masks[player] + FICE_NUM_ISSUABLE);
        fice_env_and_gas(env, player);
        /* Task 4.1. The mask is for the next puf_step, and decision_tick
         * has already advanced. A nonzero remainder is a frame that step
         * will ignore. Neutral stays; every other entry goes. Decision
         * frames (remainder 0) keep the mask just built. */
        if (env->decision_mask && !fice_env_decides(env, player)) {
            int index;
            env->masks[player][0] = 1;
            for (index = 1; index < FICE_NUM_MACROS; ++index) env->masks[player][index] = 0;
        }
        if (agent >= 0 && env->agents[agent].action_mask != NULL) {
            memcpy(env->agents[agent].action_mask, env->masks[player], FICE_NUM_MACROS);
        }
    }
    for (player = 0; player < 2; ++player) {
        env->live_control[player] = env->game.s.f[player].control;
        /* 18.2a. Training-only targets: the live state, never part of an actor row. */
        if (env->priv_obs[player] != NULL) fice_obs_priv(&env->game, player, env->priv_obs[player]);
        if (env->aux_target[player] != NULL) fice_obs_aux_target(&env->game, player, env->aux_target[player]);
    }
    fice_env_check_own_ring(env);
    fice_distil_maybe(env);
}

/* Task 16.1d. Row capture for the trainer-against-evaluator replay. With FICE_ROWS=<path> in the environment,
 * the first Env to take a step owns the file and writes one header line, then one line per FRAME: the row each
 * seat's buffer holds before the step (every frame's row, not only the decision's, because a recurrent policy
 * reads all of them), d = 1 on a decision frame, and the validated action of each seat there. FICE_ROWS_MAX caps
 * the frames (default 8000). Off by default; a rollout copy is not the owner. */
static FILE *fice_rows_out;
static const Env *fice_rows_owner;
static long fice_rows_left;
static int fice_rows_state;

static void fice_row_dump(const Env *env) {
    int player, width, i, state;
    state = __atomic_load_n(&fice_rows_state, __ATOMIC_ACQUIRE);
    if (state == 1 || state == 3) return;
    if (state == 0) {
        int expect = 0;
        const char *path, *cap;
        /* The trainer steps envs on several threads; one of them opens the file and owns it. */
        if (!__atomic_compare_exchange_n(&fice_rows_state, &expect, 3, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
            return;
        path = getenv("FICE_ROWS");
        cap = getenv("FICE_ROWS_MAX");
        if (path == NULL || path[0] == '\0') {
            __atomic_store_n(&fice_rows_state, 1, __ATOMIC_RELEASE);
            return;
        }
        fice_rows_out = fopen(path, "w");
        if (fice_rows_out == NULL) {
            fprintf(stderr, "FICE_ROWS: cannot open %s\n", path);
            exit(1);
        }
        fice_rows_left = cap != NULL && cap[0] != '\0' ? atol(cap) : 8000;
        fice_rows_owner = env;
        fprintf(fice_rows_out,
                "{\"header\":1,\"spec\":%d,\"width\":%d,\"delay\":%d,\"action_repeat\":%d,\"rounds\":%d,"
                "\"round_frames\":%d,\"java_round_start\":%d,\"mirror_spawn\":%d,\"max_hp\":%d,"
                "\"hold\":[%d,%d],\"char_p1\":\"%s\",\"char_p2\":\"%s\"}\n",
                env->obs_spec, fice_env_row_width(env), env->delay, env->action_repeat, env->rounds,
                env->round_frames, env->java_round_start, env->mirror_spawn, env->game.cfg.max_hp[0],
                env->hold_enabled[0] ? 1 : 0, env->hold_enabled[1] ? 1 : 0, env->char_name[0], env->char_name[1]);
        __atomic_store_n(&fice_rows_state, 2, __ATOMIC_RELEASE);
    }
    if (env != fice_rows_owner || fice_rows_left <= 0) return;
    fice_rows_left--;
    width = fice_env_row_width(env);
    {
        int decision = env->action_repeat > 0 && env->decision_tick % env->action_repeat == 0;
        int hm[2] = {0, 0};
        /* The hold bits of each seat's mask at this decision: the flag can change under a pool swap, and
         * the action was validated against exactly these. */
        for (player = 0; player < 2; ++player)
            for (i = 0; decision && i < FICE_NUM_MACROS - FICE_NUM_ISSUABLE; ++i)
                if (env->masks[player][FICE_NUM_ISSUABLE + i]) hm[player] |= 1 << i;
        fprintf(fice_rows_out, "{\"t\":%d,\"d\":%d,\"tick\":%d,\"a\":[%d,%d],\"hm\":[%d,%d]", env->decision_tick,
                decision, env->tick, decision ? env->latched_action[0] : -1, decision ? env->latched_action[1] : -1,
                hm[0], hm[1]);
    }
    for (player = 0; player < 2; ++player) {
        int agent = fice_env_agent_index(env, player);
        const float *row = agent >= 0 ? env->agents[agent].observations : env->bot_observations;
        fprintf(fice_rows_out, ",\"o%d\":[", player);
        for (i = 0; row != NULL && i < width; ++i) fprintf(fice_rows_out, i ? ",%.9g" : "%.9g", (double)row[i]);
        fputc(']', fice_rows_out);
    }
    fputs("}\n", fice_rows_out);
    fflush(fice_rows_out);
}

/* Task 16.1b. Whether `seat` may play the four hold actions (the mask's bits 42 to 45). The trainer calls this
 * for a frozen opponent's seat from its checkpoint's sidecar (hold_actions); the learner's seats come from
 * the ini key. A scripted bot seat stays 0. The next puf_reset or step rebuilds the mask. */
/* Task 18.1b. Put one seat on the native CommandCenter queue (1) or the legacy repeat clock (0), for evaluators
 * and the trainer's mixed matches. Takes effect at the next round start or reset; the queue is cleared now. */
static void puf_set_seat_cc(Env *env, int seat, int cc) {
    if (seat < 0 || seat > 1) {
        fprintf(stderr, "seat_cc seat %d\n", seat);
        abort();
    }
    if (cc && env->hold_enabled[seat]) {
        fprintf(stderr, "a cc seat cannot play hold actions (seat %d)\n", seat);
        abort();
    }
    if (cc && env->frozen_search != NULL && env->frozen_seat == seat) {
        fprintf(stderr, "cadence cc is refused with frozen search (seat %d)\n", seat);
        abort();
    }
    if (cc && getenv("FICE_ROWS") != NULL) {
        fprintf(stderr, "cadence cc is refused with the FICE_ROWS dump: its rows follow the 4-frame clock\n");
        abort();
    }
    env->seat_cc[seat] = cc ? 1 : 0;
    env->cc_pos[seat] = env->cc_len[seat] = 0;
}

static void puf_set_hold_enabled(Env *env, int seat, int enabled) {
    if (seat < 0 || seat > 1) {
        fprintf(stderr, "hold_enabled seat %d\n", seat);
        abort();
    }
    if (enabled && env->seat_cc[seat]) {
        fprintf(stderr, "hold actions are refused for a cc seat (seat %d)\n", seat);
        abort();
    }
    env->hold_enabled[seat] = enabled ? 1 : 0;
    /* The mask already built for the next decision is stale when a slot swaps its member between
     * steps. Turning the holds off clears bits 42 to 45 at once, so a masked member never sees a
     * hold it may not play. Turning them on leaves the bits as built (a one-decision restriction,
     * never an illegal action); the next puf_step rebuilds them. */
    if (!enabled) {
        int agent = fice_env_agent_index(env, seat);
        memset(env->masks[seat] + FICE_NUM_ISSUABLE, 0, FICE_NUM_HOLDS);
        if (agent >= 0 && env->agents[agent].action_mask != NULL)
            memset(env->agents[agent].action_mask + FICE_NUM_ISSUABLE, 0, FICE_NUM_HOLDS);
    }
}

static void puf_set_bot_policy(Env *env, int policy) {
    if (policy < 0 || policy >= FICE_NUM_BOTS) {
        fprintf(stderr, "unknown bot policy %d (engine/BOTS.md defines 0..%d)\n", policy, FICE_NUM_BOTS - 1);
        abort();
    }
    env->bot_policy = policy;
}

static void puf_set_bot_seat(Env *env, int seat, int policy) {
    if (seat != 0 && seat != 1) {
        fprintf(stderr, "bot seat %d is not 0 or 1\n", seat);
        abort();
    }
    if (policy < 0 || policy >= FICE_NUM_BOTS) {
        fprintf(stderr, "unknown bot policy %d (engine/BOTS.md defines 0..%d)\n", policy, FICE_NUM_BOTS - 1);
        abort();
    }
    env->bot_seat = seat;
    env->bot_policy = policy;
}

static void puf_set_policy_seat(Env *env, int seat) {
    if (seat != 0 && seat != 1) {
        fprintf(stderr, "policy seat %d is not 0 or 1\n", seat);
        abort();
    }
    env->policy_seat = seat;
}

static void puf_set_one_episode(Env *env, int on) {
    env->one_episode = on ? 1 : 0;
}

/* Task 12.1. Installed by the trainer and by the frozen-search test.
 * Every other TU leaves this zero, so the hook is a null check. */
typedef struct FiceFrozenOps {
    FiceSearch *(*create)(const FicePolicy *weights, const char *chars, const char *c1,
                          const char *c2, int seat, int k, int n, int h, int honest,
                          int threads, unsigned int seed);
    int (*set_clock)(FiceSearch *s, int delay, int action_repeat);
    void (*set_match)(FiceSearch *s, int rounds, int round_frames);
    void (*set_lead)(FiceSearch *s, int lead);
    void (*set_lead_inline)(FiceSearch *s, int on);
    int (*prepare)(FiceSearch *s);
    int (*set_episode)(FiceSearch *s, int episode, unsigned int seed);
    void (*round_reset)(FiceSearch *s);
    int (*observe)(FiceSearch *s, const void *wire, int len, int own_key, const void *ctrl);
    int (*begin)(FiceSearch *s);
    int (*decide)(FiceSearch *s, const unsigned char *mask, int *action);
    int (*last_kind)(const FiceSearch *s);
    double (*last_ms)(const FiceSearch *s);
    void (*free_search)(FiceSearch *s);
    int (*honest_misses)(const FiceSearch *s);
    /* 14P.0b. NULL leaves peak bytes at 0. */
    size_t (*private_bytes)(const FiceSearch *s);
} FiceFrozenOps;

static FiceFrozenOps fice_frozen_ops;

/* Task 12.1. run_seed is the low 32 bits of the trainer seed
 * (pufferl->seed, hypers.seed + rank). env_id is the index in the
 * vector, not the worker. episode is how many episodes this env has
 * already finished. The mix does not read env->rng or the opponent
 * pool, so which worker runs the env cannot move it.
 *   x = run_seed
 *   x = x * 1664525 + env_id + 1
 *   x = x * 1664525 + episode + 1
 *   x ^= x >> 16
 * 0 becomes 1. */
static unsigned int fice_frozen_search_seed(unsigned int run_seed, int env_id, int episode) {
    unsigned int x = run_seed;
    x = x * 1664525u + (unsigned int)env_id + 1u;
    x = x * 1664525u + (unsigned int)episode + 1u;
    x ^= x >> 16;
    return x ? x : 1u;
}

static void fice_env_clear_frozen(Env *env) {
    env->frozen_search = NULL;
    env->frozen_stats = NULL;
    env->frozen_seat = -1;
}

static void fice_frozen_reseed(Env *env) {
    unsigned int seed;
    if (env->frozen_search == NULL || fice_frozen_ops.set_episode == NULL) return;
    seed = fice_frozen_search_seed(env->frozen_run_seed, env->frozen_env_id, env->frozen_episode);
    fice_frozen_ops.set_episode(env->frozen_search, env->frozen_episode, seed);
}

static int fice_frozen_nlegal(const unsigned char *mask) {
    int i, n = 0;
    for (i = 0; i < FICE_NUM_MACROS; ++i)
        if (mask[i]) n++;
    return n;
}

static void fice_frozen_note_ms(FiceFrozenStats *st, double ms) {
    int bucket;
    if (ms < 0.0) ms = 0.0;
    st->ms_sum += ms;
    st->ms_n++;
    bucket = (int)(ms * 2.0);
    if (bucket < 0) bucket = 0;
    if (bucket >= FICE_FROZEN_MS_BUCKETS) st->ms_over++;
    else st->ms_bucket[bucket]++;
}

static void fice_frozen_note_work(Env *env, FiceFrozenStats *st) {
    size_t bytes = 0;
    if (fice_frozen_ops.private_bytes != NULL && env->frozen_search != NULL)
        bytes = fice_frozen_ops.private_bytes(env->frozen_search);
    buffer_profile_work(&st->calls, env->frozen_k, env->frozen_n, env->frozen_h, bytes);
}

static void fice_frozen_force0(Env *env, int seat) {
    if ((seat == 0 || seat == 1) && env->agents[seat].actions)
        env->agents[seat].actions[0] = 0.0f;
}

/* Eligible ticks are the ones a rollout should have served. Warm-up and
 * a mask with one legal action are valid API results and stay out of the
 * ratio. A failure on any frame is counted, and a decision-tick failure
 * also enters the ratio, so the share is 1 only when decide never failed
 * and begin/observe never failed. The discarded trainer action is not
 * written back: a failure forces neutral 0. */
static void fice_frozen_before(Env *env) {
    FiceSearch *s = env->frozen_search;
    FiceFrozenStats *st = env->frozen_stats;
    int seat, repeat, at, lead, wire_len, decision;
    unsigned char wire[512];
    const FiceFrame *view;
    FiceCtrl ctrl;
    if (s == NULL || st == NULL || fice_frozen_ops.observe == NULL) return;
    seat = env->frozen_seat;
    if (seat != 0 && seat != 1) return;
    repeat = env->action_repeat;
    at = repeat > 0 ? env->decision_tick % repeat : 0;
    decision = repeat > 0 && at == 0;
    wire_len = fice_wire_size();
    view = fice_env_view(env);
    if (wire_len > (int)sizeof(wire)
        || fice_wire_from_frame(view, seat, wire, wire_len) != 0) {
        st->fail++;
        buffer_profile_note(&st->calls, BUFFER_CALL_FAILED);
        st->eligible++;
        if (decision) {
            st->searches++;
            buffer_profile_request(&st->calls);
            fice_frozen_force0(env, seat);
        }
        return;
    }
    ctrl = fice_env_ctrl(env, seat);
    if (fice_frozen_ops.observe(s, wire, wire_len,
                                ctrl.valid ? (int)ctrl.key : 0, &ctrl) != 0) {
        st->fail++;
        buffer_profile_note(&st->calls, BUFFER_CALL_FAILED);
        st->eligible++;
        if (decision) {
            st->searches++;
            buffer_profile_request(&st->calls);
            fice_frozen_force0(env, seat);
        }
        return;
    }
    lead = env->frozen_lead;
    if (lead > 0 && repeat > 0 && at != 0 && at == (repeat - lead) % repeat) {
        if (fice_frozen_ops.begin == NULL || fice_frozen_ops.begin(s) != 0) {
            st->fail++;
            buffer_profile_note(&st->calls, BUFFER_CALL_FAILED);
            st->eligible++;
        }
    }
    if (!decision) return;
    {
        int action = 0;
        int got = fice_frozen_ops.decide == NULL
            ? -1
            : fice_frozen_ops.decide(s, env->masks[seat], &action);
        int kind;
        st->searches++;
        buffer_profile_request(&st->calls);
        if (got < 0) {
            st->fail++;
            buffer_profile_note(&st->calls, BUFFER_CALL_FAILED);
            st->eligible++;
            fice_frozen_force0(env, seat);
            return;
        }
        kind = fice_frozen_ops.last_kind ? fice_frozen_ops.last_kind(s) : FICE_FROZEN_KIND_ROLLOUT;
        if (kind == FICE_FROZEN_KIND_WARMUP) {
            st->warmup++;
            buffer_profile_note(&st->calls, BUFFER_CALL_WARMUP);
        } else if (fice_frozen_nlegal(env->masks[seat]) <= 1) {
            st->locked++;
            buffer_profile_note(&st->calls, BUFFER_CALL_LOCKED);
            st->rollouts++;
            fice_frozen_note_work(env, st);
            if (fice_frozen_ops.last_ms)
                fice_frozen_note_ms(st, fice_frozen_ops.last_ms(s));
        } else {
            st->rollouts++;
            st->served++;
            buffer_profile_note(&st->calls, BUFFER_CALL_SERVED);
            st->eligible++;
            fice_frozen_note_work(env, st);
            if (fice_frozen_ops.last_ms)
                fice_frozen_note_ms(st, fice_frozen_ops.last_ms(s));
        }
        if (env->agents[seat].actions)
            env->agents[seat].actions[0] = (float)action;
    }
}

static void fice_frozen_after(Env *env) {
    int match_end = env->frozen_match_end;
    env->frozen_match_end = 0;
    if (env->frozen_search == NULL) return;
    /* The step that closed the match, in both puf_step and the java
     * hold. A log flush must not hide the next one. */
    if (match_end) {
        env->frozen_episode++;
        if (env->frozen_stats != NULL)
            buffer_profile_note(&env->frozen_stats->calls, BUFFER_CALL_TERMINAL);
        fice_frozen_reseed(env);
        return;
    }
    if (env->round_boundary_reached && fice_frozen_ops.round_reset)
        fice_frozen_ops.round_reset(env->frozen_search);
}

/* seat < 0 removes the search. Otherwise threads is 1 and the search is
 * prepared on this thread before any worker steps it. A seat change
 * frees the old search and builds another. The owner policy is not freed. */
static int puf_set_frozen_search(Env *env, int seat, FicePolicy *weights, const char *chars,
                                 const char *c1, const char *c2, int k, int n, int h, int honest,
                                 int lead, unsigned int run_seed, int env_id) {
    FiceSearch *s;
    unsigned int seed;
    if (env->frozen_search != NULL && fice_frozen_ops.free_search != NULL)
        fice_frozen_ops.free_search(env->frozen_search);
    env->frozen_search = NULL;
    env->frozen_seat = -1;
    if (seat < 0) return 0;
    if (seat != 0 && seat != 1) return -1;
    if (env->seat_cc[seat]) {
        fprintf(stderr, "cadence cc is refused with frozen search (seat %d): its clock is the 4-frame decision tick\n",
                seat);
        abort();
    }
    if (fice_frozen_ops.create == NULL || fice_frozen_ops.set_clock == NULL
        || fice_frozen_ops.prepare == NULL || fice_frozen_ops.set_episode == NULL)
        return -1;
    if (env->action_repeat < 1 || lead < 0 || lead >= env->action_repeat) return -1;
    if (env->frozen_stats == NULL) {
        env->frozen_stats = (FiceFrozenStats *)calloc(1, sizeof(FiceFrozenStats));
        if (env->frozen_stats == NULL) return -1;
    }
    env->frozen_stats->honest_seen = 0;
    env->frozen_run_seed = run_seed;
    env->frozen_env_id = env_id;
    env->frozen_lead = lead;
    env->frozen_k = k;
    env->frozen_n = n;
    env->frozen_h = h;
    seed = fice_frozen_search_seed(run_seed, env_id, env->frozen_episode);
    s = fice_frozen_ops.create(weights, chars, c1, c2, seat, k, n, h, honest, 1, seed);
    if (s == NULL) return -1;
    if (fice_frozen_ops.set_clock(s, env->delay, env->action_repeat) != 0) {
        fice_frozen_ops.free_search(s);
        return -1;
    }
    if (fice_frozen_ops.set_match) fice_frozen_ops.set_match(s, env->rounds, env->round_frames);
    if (fice_frozen_ops.set_lead) fice_frozen_ops.set_lead(s, lead);
    /* Every training env runs the lead on its own worker. A NULL here
     * would start one pthread per env. */
    if (lead > 0 && fice_frozen_ops.set_lead_inline == NULL) {
        fice_frozen_ops.free_search(s);
        return -1;
    }
    if (fice_frozen_ops.set_lead_inline) fice_frozen_ops.set_lead_inline(s, 1);
    if (fice_frozen_ops.prepare(s) != 0) {
        fice_frozen_ops.free_search(s);
        return -1;
    }
    if (fice_frozen_ops.set_episode(s, env->frozen_episode, seed) != 0) {
        fice_frozen_ops.free_search(s);
        return -1;
    }
    env->frozen_search = s;
    env->frozen_seat = seat;
    return 0;
}

static const struct FiceResetTable *fice_reset_get(const char *path, const Env *env, char *err, int errn);

void puf_init(Env *env, Dict *kwargs) {
    char error[256];
    FiceConfig config;
    const char *char_p1;
    const char *char_p2;
    int max_hp;
    DictItem *gas_item;
    DictItem *decision_item;
    {
        char gas_err[128];
        if (fice_gas_check_table(fice_gas_level, gas_err, (int)sizeof(gas_err)) != 0) {
            fprintf(stderr, "%s\n", gas_err);
            abort();
        }
    }
    env->num_agents = (int)dict_get(kwargs, "num_agents");
    env->num_bots = (int)dict_get(kwargs, "num_bots");
    env->bot_policy = (int)dict_get(kwargs, "bot_policy");
    env->rounds = (int)dict_get(kwargs, "rounds");
    env->round_frames = (int)dict_get(kwargs, "round_frames");
    env->delay = (int)dict_get(kwargs, "delay");
    env->action_repeat = (int)dict_get(kwargs, "action_repeat");
    {
        /* 18.1b. Absent (a hand-built Env) is the legacy repeat clock; a present key must be "repeat" or "cc". */
        DictItem *cadence_item = dict_find(kwargs, "cadence_mode");
        DictItem *live_item = dict_find(kwargs, "use_live_control");
        const char *mode = cadence_item && cadence_item->str ? cadence_item->str : "repeat";
        if (strcmp(mode, "repeat") != 0 && strcmp(mode, "cc") != 0) {
            fprintf(stderr, "env.cadence_mode %s: expected repeat or cc\n", mode);
            abort();
        }
        env->cadence_cc = strcmp(mode, "cc") == 0;
        if (env->cadence_cc && getenv("FICE_ROWS") != NULL) {
            fprintf(stderr, "env.cadence_mode cc is refused with the FICE_ROWS dump: its rows follow the 4-frame clock\n");
            abort();
        }
        env->seat_cc[0] = env->seat_cc[1] = env->cadence_cc;
        env->use_live_control = live_item ? (live_item->value != 0.0) : 0;
        memset(env->cc_keys, 0, sizeof(env->cc_keys));
        env->cc_pos[0] = env->cc_pos[1] = env->cc_len[0] = env->cc_len[1] = 0;
        env->is_decision[0] = env->is_decision[1] = 0;
        env->live_control[0] = env->live_control[1] = false;
    }
    env->hp_shaping = (float)dict_get(kwargs, "hp_shaping");
    {
        /* 17.6a-env. Hand-built kwargs (env_smoke, the bridge tests) omit these: absent is off. */
        DictItem *si;
        si = dict_find(kwargs, "style_dealt"); env->style_dealt = si ? (float)si->value : 0.0f;
        si = dict_find(kwargs, "style_taken"); env->style_taken = si ? (float)si->value : 0.0f;
        si = dict_find(kwargs, "style_time"); env->style_time = si ? (float)si->value : 0.0f;
        si = dict_find(kwargs, "style_dist"); env->style_dist = si ? (float)si->value : 0.0f;
        si = dict_find(kwargs, "style_dist_pref"); env->style_dist_pref = si ? (float)si->value : 200.0f;
        if (env->style_dist_pref <= 0.0f || env->round_frames <= 0) {
            fprintf(stderr, "env.style_dist_pref must be > 0 and round_frames > 0\n");
            abort();
        }
    }
    char_p1 = dict_get_str(kwargs, "char_p1");
    char_p2 = dict_get_str(kwargs, "char_p2");
    max_hp = (int)dict_get(kwargs, "max_hp");
    /* dict_get exits when the key is absent. env_smoke, wrapper_diff and the
     * bridge tests build kwargs by hand, so a missing gas_frames is 0. */
    gas_item = dict_find(kwargs, "gas_frames");
    env->gas_frames = gas_item ? (int)gas_item->value : 0;
    /* Same reason as gas_frames: env_smoke, wrapper_diff and the bridge
     * tests build kwargs by hand. A missing key is the historical mask. */
    decision_item = dict_find(kwargs, "decision_mask");
    env->decision_mask = decision_item ? (int)decision_item->value : 0;
    /* Task 8.6b / 9.1b. Absent is 3, so a trainer ini that forgot the key
     * still trains at the s19 width. 4 is the v4 vector. 5 is the
     * projected present. */
    {
        DictItem *spec_item = dict_find(kwargs, "obs_spec");
        int spec = spec_item ? (int)spec_item->value : 3;
        int width = fice_obs_width(spec);
        if (width < 0 || (spec != 3 && spec != 4 && spec != 5 && spec != 6 && spec != 7 && spec != 8 && spec != 9)) {
            fprintf(stderr, "env.obs_spec %d is not 3, 4, 5, 6, 7, 8 or 9\n", spec);
            abort();
        }
        env->obs_spec = spec;
        env->obs_width = width;
    }
    {
        DictItem *read_item = dict_find(kwargs, "read_block_off");
        env->read_off = read_item ? (read_item->value != 0.0) : 0;
        /* 17.4b1. env.read_scope is the word round or match; absent is match, the game scope. */
        DictItem *scope_item = dict_find(kwargs, "read_scope");
        env->read_scope_round = 0;
        if (scope_item != NULL) {
            if (scope_item->str != NULL && strcmp(scope_item->str, "round") == 0) env->read_scope_round = 1;
            else if (scope_item->str == NULL || strcmp(scope_item->str, "match") != 0) {
                fprintf(stderr, "env.read_scope must be round or match\n");
                abort();
            }
        }
        fice_read_reset(&env->read[0]);
        fice_read_reset(&env->read[1]);
    }
    /* Task 16.1b. Absent is 0: no seat plays the four hold actions. The trainer
     * ini key hold_actions turns them on for the agent seats; a frozen
     * opponent's seat is set from its own sidecar. */
    {
        DictItem *hold_item = dict_find(kwargs, "hold_actions");
        env->hold_enabled[0] = env->hold_enabled[1] = hold_item ? (hold_item->value != 0.0) : 0;
        if (env->cadence_cc && env->hold_enabled[0]) {
            fprintf(stderr, "env.cadence_mode cc is refused with env.hold_actions (holds are native under cc)\n");
            abort();
        }
    }
    /* Task 8.10d. Absent is 1. env_smoke's gas hash passes 0 so that
     * stream stays the pre-change clock. dict_get would abort the
     * hand-built kwargs in env_smoke, wrapper_diff and the bridge tests. */
    {
        DictItem *round_item = dict_find(kwargs, "java_round_start");
        env->java_round_start = round_item ? (int)round_item->value : 1;
    }
    /* Task 9.3. Absent is 8. A hand-built Env leaves distil_every at 0,
     * which is off. The raw seed, before the rng mix below, so a row's
     * target depends on the ini seed and not on how many steps this env
     * has taken. */
    {
        DictItem *every_item = dict_find(kwargs, "distil_every");
        DictItem *seed_item = dict_find(kwargs, "seed");
        env->distil_every = every_item ? (int)every_item->value : 8;
        env->distil_seed0 = seed_item ? (unsigned int)seed_item->value : 0u;
    }
    env->frames_total = 0;
    env->gas_level = 0;
    env->bot_seat = -1;
    env->guard_mode = FICE_GUARD_OFF;
    env->guard_margin = 0;
    env->guard_seat = 0;
    env->hold_forced_on[0] = env->hold_forced_on[1] = false;
    snprintf(env->char_name[0], sizeof(env->char_name[0]), "%s", char_p1);
    snprintf(env->char_name[1], sizeof(env->char_name[1]), "%s", char_p2);
    env->reset_tab = NULL;
    env->reset_share = 0.0f;
    env->frozen_search = NULL;
    env->frozen_stats = NULL;
    env->frozen_seat = -1;
    env->frozen_episode = 0;
    env->frozen_env_id = 0;
    env->frozen_lead = 0;
    env->frozen_run_seed = 0;
    env->frozen_match_end = 0;
    fice_bot_state_reset(&env->bot_state[0]);
    fice_bot_state_reset(&env->bot_state[1]);
    /* pufferl.cu sets env->rng = num_envs before calling puf_init, to give
     * every vectorized env a distinct stream; replacing it here instead of
     * mixing it in made every env's bot RNG identical (F5 review M6). */
    env->rng = (unsigned int)dict_get(kwargs, "seed") * UINT32_C(2654435761) + env->rng;
    /* 14.3b. Absent or empty reset_archive, or a share of 0, is off, and the
     * step is the unchanged one. The table is checked against this env here. */
    {
        DictItem *arc_item = dict_find(kwargs, "reset_archive");
        DictItem *share_item = dict_find(kwargs, "reset_share");
        DictItem *burn_item = dict_find(kwargs, "reset_burnin");
        DictItem *mode_item = dict_find(kwargs, "reset_mode");
        float share = share_item ? (float)share_item->value : 0.0f;
        const char *arc = arc_item && arc_item->str ? arc_item->str : "";
        env->reset_burnin = burn_item ? (int)burn_item->value : 32;
        env->reset_mode = mode_item ? (int)mode_item->value : 0;
        if (share > 0.0f) {
            char reset_err[512];
            /* Share 1 would make every episode a restore, so log.n stays 0 and
             * PFSP and the sweep objective stop updating. (0, 1) keeps an
             * ordinary episode in the mix. */
            if (env->cadence_cc) {
                fprintf(stderr, "env.cadence_mode cc is refused with env.reset_share (restores replay 4-frame decisions)\n");
                abort();
            }
            if (arc[0] == '\0' || share >= 1.0f || env->reset_burnin < 0 ||
                (env->reset_mode != 0 && env->reset_mode != 1)) {
                fprintf(stderr, "env.reset_share %g needs env.reset_archive, a share in (0, 1), "
                        "reset_burnin >= 0 and reset_mode 0 or 1\n", (double)share);
                abort();
            }
            env->reset_tab = NULL;
            env->reset_share = share;
            env->reset_rng = env->rng * 2246822519u + 3266489917u;
            env->reset_tab = fice_reset_get(arc, env, reset_err, (int)sizeof(reset_err));
            if (env->reset_tab == NULL) {
                fprintf(stderr, "env.reset_archive: %s\n", reset_err);
                abort();
            }
        }
    }
    assert(env->num_agents + env->num_bots == 2);
    if (env->bot_policy < 0 || env->bot_policy >= FICE_NUM_BOTS) {
        fprintf(stderr, "unknown bot policy %d (engine/BOTS.md defines 0..%d)\n",
                env->bot_policy, FICE_NUM_BOTS - 1);
        abort();
    }
    assert(env->delay >= 0 && env->delay <= FICE_DELAY_MAX);  /* F7 Task 5 */
    assert(env->action_repeat >= 1 && max_hp > 0);
    if (fice_load_char("../FightingICE7.1/data/characters", char_p1, &env->chars[0], error,
                       (int)sizeof(error)) != 0) {
        fprintf(stderr, "FICE char_p1=%s: %s\n", char_p1, error);
        abort();
    }
    if (fice_load_char("../FightingICE7.1/data/characters", char_p2, &env->chars[1], error,
                       (int)sizeof(error)) != 0) {
        fprintf(stderr, "FICE char_p2=%s: %s\n", char_p2, error);
        abort();
    }
    fice_config_default(&config);
    config.rounds = env->rounds;
    config.round_frames = env->round_frames;
    config.max_hp[0] = max_hp;
    config.max_hp[1] = max_hp;
    fice_init(&env->game, &config, &env->chars[0], &env->chars[1]);
    env->proj_scratch = NULL;
    if (env->obs_spec == 5 || env->obs_spec == 6) fice_env_init_scratch(env);
    for (int player = 0; player < env->num_agents; ++player) env->agents[player].policy = player;
    /* prfeedback N. The ladder (patched pufferl.cu) is what calls the three
     * setters. This translation unit includes them and does not. puf_web_vsync
     * is the same shape in pufferenv.h. Taking the addresses keeps
     * -Wunused-function from printing on every build. */
    (void)puf_set_bot_policy;
    (void)puf_set_hold_enabled;
    (void)puf_set_seat_cc;
    (void)puf_set_bot_seat;
    (void)puf_set_policy_seat;
    (void)puf_set_one_episode;
    (void)puf_set_frozen_search;
    (void)fice_env_clear_frozen;
    (void)puf_web_vsync;
}

void puf_log(Log *log, Dict *out) {
    dict_set(out, "perf", log->perf); dict_set(out, "score", log->score);
    dict_set(out, "episode_return", log->episode_return); dict_set(out, "episode_length", log->episode_length);
    dict_set(out, "policy_0_score", log->policy_0_score); dict_set(out, "policy_1_score", log->policy_1_score);
    dict_set(out, "draw_rate", log->draw_rate); dict_set(out, "n", log->n);
    dict_set(out, "entropy_in_range", log->entropy_in_range);
    dict_set(out, "attacks_into_block", log->attacks_into_block);
    dict_set(out, "mean_distance", log->mean_distance);
    dict_set(out, "fireballs_per_round", log->fireballs_per_round);
    dict_set(out, "time_cornered", log->time_cornered);
    dict_set(out, "attacks_landed_per_round", log->attacks_landed_per_round);
    dict_set(out, "gas_level", log->gas_level);
    /* 14.3b. Present only when a reset table ran, so an off run logs the same keys. */
    if (log->reset_n + log->reset_ordinary_n + log->reset_fallback + log->reset_bad > 0.0f) {
        dict_set(out, "reset_n", log->reset_n); dict_set(out, "reset_ordinary_n", log->reset_ordinary_n);
        dict_set(out, "reset_fallback", log->reset_fallback); dict_set(out, "reset_hash_bad", log->reset_hash_bad);
        dict_set(out, "reset_bad", log->reset_bad);
        dict_set(out, "reset_replay_frames", log->reset_replay_frames);
        dict_set(out, "reset_forced_frames", log->reset_forced_frames);
        dict_set(out, "reset_free_frames", log->reset_free_frames);
        dict_set(out, "reset_tag0", log->reset_tag[0]); dict_set(out, "reset_tag1", log->reset_tag[1]);
        dict_set(out, "reset_tag2", log->reset_tag[2]); dict_set(out, "reset_tag3", log->reset_tag[3]);
        dict_set(out, "reset_tag4", log->reset_tag[4]);
    }
}

/* 14.3b rework 1. reset_* are raw sums. vec_log calls this when no ordinary
 * episode closed, so the keys still reach the dashboard and the ordinary
 * ratios are not written as zeros. */
void puf_log_reset(Log *log, Dict *out) {
    int live = log->reset_n != 0.0f || log->reset_ordinary_n != 0.0f || log->reset_fallback != 0.0f
        || log->reset_hash_bad != 0.0f || log->reset_bad != 0.0f
        || log->reset_replay_frames != 0.0f || log->reset_forced_frames != 0.0f
        || log->reset_free_frames != 0.0f;
    int tag;
    for (tag = 0; tag < FICE_RESET_TAGS && !live; ++tag)
        if (log->reset_tag[tag] != 0.0f) live = 1;
    if (!live) return;
    dict_set(out, "reset_n", log->reset_n); dict_set(out, "reset_ordinary_n", log->reset_ordinary_n);
    dict_set(out, "reset_fallback", log->reset_fallback); dict_set(out, "reset_hash_bad", log->reset_hash_bad);
    dict_set(out, "reset_bad", log->reset_bad);
    dict_set(out, "reset_replay_frames", log->reset_replay_frames);
    dict_set(out, "reset_forced_frames", log->reset_forced_frames);
    dict_set(out, "reset_free_frames", log->reset_free_frames);
    dict_set(out, "reset_tag0", log->reset_tag[0]); dict_set(out, "reset_tag1", log->reset_tag[1]);
    dict_set(out, "reset_tag2", log->reset_tag[2]); dict_set(out, "reset_tag3", log->reset_tag[3]);
    dict_set(out, "reset_tag4", log->reset_tag[4]);
}

/* F5 Task 3 accumulators: fresh every episode, folded into env->log by
 * fice_env_end_episode before this runs again. */
static void fice_env_reset_metrics(Env *env) {
    memset(env->action_hist_in_range, 0, sizeof(env->action_hist_in_range));
    env->attacks_connected = 0; env->attacks_into_block_count = 0;
    env->fireballs_spawned = 0; env->cornered_frames = 0;
    env->distance_sum = 0.0;
    env->round_wins[0] = 0.0f; env->round_wins[1] = 0.0f; env->hp_diff_sum = 0.0f;
    env->hp_lost_sum[0] = 0.0f; env->hp_lost_sum[1] = 0.0f;
}

/* prfeedback.md M2: called once per round, right after fice_step reports
 * FICE_ROUND_END or FICE_GAME_END and before the caller resets HP (via
 * fice_start_round or fice_reset_match). A round draw (equal HP) splits
 * 0.5/0.5, same convention as the old whole-match score0. */
static void fice_env_record_round(Env *env) {
    float hp0 = (float)env->game.s.f[0].hp;
    float hp1 = (float)env->game.s.f[1].hp;
    float round_score = hp0 > hp1 ? 1.0f : hp0 == hp1 ? 0.5f : 0.0f;
    env->round_wins[0] += round_score;
    env->round_wins[1] += 1.0f - round_score;
    env->hp_diff_sum += hp0 - hp1;
    /* Task 8.0. hp here is the round's ending HP, before the caller
     * restores full HP. Overkill leaves it negative, so the term can
     * exceed max_hp. */
    env->round_end_hp[0] = env->game.s.f[0].hp;
    env->round_end_hp[1] = env->game.s.f[1].hp;
    env->hp_lost_sum[0] += (float)env->game.cfg.max_hp[0] - hp0;
    env->hp_lost_sum[1] += (float)env->game.cfg.max_hp[1] - hp1;
}

/* Round-local controller state. Match score and env->tick stay put.
 * Called on a full episode reset and after a nonterminal fice_start_round. */
/* 17.4b1. env.read_scope round: the opponent-reading block starts again with each round. Called right after the round
 * control reset at both round boundaries; env.read_scope match (the default) leaves the trackers to run on. */
static void fice_env_round_read_scope(Env *env) {
    if (!env->read_scope_round) return;
    fice_read_reset(&env->read[0]);
    fice_read_reset(&env->read[1]);
}

static void fice_env_reset_round_control(Env *env) {
    env->decision_tick = 0;
    env->round_boundary_reached = 0;
    env->latched_action[0] = 0;
    env->latched_action[1] = 0;
    memset(env->latched_keys, 0, sizeof(env->latched_keys));
    env->ctrl_emitted[0] = false;
    env->ctrl_emitted[1] = false;
    env->ctrl_key[0] = 0;
    env->ctrl_key[1] = 0;
    env->ctrl_phase[0] = 0;
    env->ctrl_phase[1] = 0;
    memset(env->cc_keys, 0, sizeof(env->cc_keys));
    env->cc_pos[0] = env->cc_pos[1] = 0;
    env->cc_len[0] = env->cc_len[1] = 0;
    /* is_decision is the last step's record and survives the round reset that step may have triggered. */
    env->hold_on[0] = env->hold_on[1] = false;
    env->hold_key[0] = env->hold_key[1] = 0;
    env->hist_nkey[0] = 0;
    env->hist_nkey[1] = 0;
    env->hist_nmacro[0] = 0;
    env->hist_nmacro[1] = 0;
    memset(env->hist_key, 0, sizeof(env->hist_key));
    env->own_ring_n[0] = 0;
    env->own_ring_n[1] = 0;
    memset(env->own_ring, 0, sizeof(env->own_ring));
    memset(env->proj, 0, sizeof(env->proj));
    env->hist_macro[0][0] = env->hist_macro[0][1] = env->hist_macro[0][2] = -1;
    env->hist_macro[1][0] = env->hist_macro[1][1] = env->hist_macro[1][2] = -1;
    memset(env->macro9, 0, sizeof(env->macro9));
    env->n_macro9[0] = env->n_macro9[1] = 0;
    memset(env->keys9, 0, sizeof(env->keys9));
    env->n_keys9[0] = env->n_keys9[1] = 0;
    fice_snap_reset(&env->snap[0]);
    fice_snap_reset(&env->snap[1]);
    fice_bot_state_reset(&env->bot_state[0]);
    fice_bot_state_reset(&env->bot_state[1]);
}

/* F7 Task 23. Runs only after fice_start_round has placed the committed
 * spawn. Swapping x and front puts index 0 on the right and index 1 on the
 * left, facing each other. Character data, HP and player_number stay with
 * the index. */
static void fice_env_open_frame0(Env *env, FiceKey k0, FiceKey k1);

static void fice_env_mirror_spawn(Env *env) {
    FiceFighter *left;
    FiceFighter *right;
    int32_t x;
    bool front;
    if (!env->mirror_spawn) return;
    left = &env->game.s.f[0];
    right = &env->game.s.f[1];
    x = left->x;
    front = left->front;
    left->x = right->x;
    left->front = right->front;
    right->x = x;
    right->front = front;
}

void puf_reset(Env *env) {
    int player;
    fice_reset_match(&env->game);
    fice_env_mirror_spawn(env);
    env->tick = 0; env->boundary_reached = 0;
    memset(env->episode_return, 0, sizeof(env->episode_return));
    fice_env_reset_round_control(env);
    env->is_decision[0] = env->is_decision[1] = 0;
    fice_env_reset_metrics(env);
    fice_read_reset(&env->read[0]);
    fice_read_reset(&env->read[1]);
    for (player = 0; player < env->num_agents; ++player) {
        env->agents[player].rewards[0] = 0.0f;
        env->agents[player].terminals[0] = 0.0f;
    }
    env->forced_left = 0;
    /* Task 18.2b. A fresh episode opens on an empty queue: the first action is a decision. */
    if (env->actor_forced_flag[0] != NULL) env->actor_forced_flag[0][0] = 0.0f;
    if (env->actor_forced_flag[1] != NULL) env->actor_forced_flag[1][0] = 0.0f;
    env->rs_actions = NULL;
    env->reset_active = 0;
    env->java_hold = 0;
    env->java_hold_game = 0;
    env->distil_decisions[0] = 0;
    env->distil_decisions[1] = 0;
    /* Frame 0 before the first observation. Iteration 0 then applies its
     * key at frame 1. Flag 0 leaves the unstepped spawn, as before. */
    if (env->java_round_start)
        fice_env_open_frame0(env, 0, 0);
    fice_env_observations(env);
    fice_frozen_reseed(env);
}

/* episode_return[] is per physical seat. log.episode_return records seat 0,
 * the same side as log.perf (score0). The buffer an agent is paid through is
 * the seat that agent occupies: with num_agents==1 that is agents[0] at
 * policy_seat, and it must not be handed score0 when that seat is 1. */
static void fice_env_credit(Env *env, int physical, float amount) {
    int agent = fice_env_agent_index(env, physical);
    env->episode_return[physical] += amount;
    if (agent >= 0) env->agents[agent].rewards[0] += amount;
}

/* prfeedback.md M2: round wins decide the match; hp_diff_sum only breaks a
 * tie. At rounds=1 round_wins cannot tie, so this is the old comparison. */
static float fice_env_score0(const Env *env) {
    return env->round_wins[0] > env->round_wins[1] ? 1.0f :
        env->round_wins[0] < env->round_wins[1] ? 0.0f :
        env->hp_diff_sum > 0.0f ? 1.0f : env->hp_diff_sum < 0.0f ? 0.0f : 0.5f;
}

/* The match score, onto the step that processed the ending frame.
 * Task 8.10d pays it there and closes the episode one call later. */
static void fice_env_pay_match(Env *env) {
    float score0 = fice_env_score0(env);
    int player;
    for (player = 0; player < 2; ++player) {
        float score = player == 0 ? score0 : 1.0f - score0;
        fice_env_credit(env, player, score);
    }
}

/* Log, terminal, and the next episode's spawn. Does not pay the match
 * score: fice_env_end_episode pays immediately before this, and the Java
 * round pays on the ending frame, one call earlier. */
static void fice_env_close_episode(Env *env) {
    float score0 = fice_env_score0(env);
    int player;
    /* fice_reset_match below restores full HP; a caller wanting the final
     * HP differential (F5 Task 2's eval harness) must read it here first. */
    env->last_hp[0] = env->game.s.f[0].hp;
    env->last_hp[1] = env->game.s.f[1].hp;
    /* PHASE7.md Task 2: same reasoning, for the whole-episode margin. */
    env->last_hp_diff_sum = env->hp_diff_sum;
    /* Task 8.0. Same capture, for damage taken by each seat. */
    env->last_hp_lost_sum[0] = env->hp_lost_sum[0];
    env->last_hp_lost_sum[1] = env->hp_lost_sum[1];
    float entropy = 0.0f;
    int total_in_range = 0;
    for (int index = 0; index < FICE_NUM_MACROS; ++index) total_in_range += env->action_hist_in_range[index];
    for (int index = 0; index < FICE_NUM_MACROS && total_in_range > 0; ++index) {
        if (env->action_hist_in_range[index] == 0) continue;
        float p = (float)env->action_hist_in_range[index] / (float)total_in_range;
        entropy -= p * logf(p);
    }
    for (player = 0; player < 2; ++player) {
        int agent = fice_env_agent_index(env, player);
        if (agent >= 0) env->agents[agent].terminals[0] = 1.0f;
    }
    if (env->reset_active) {
        /* 14.3b. A restored episode plays the tail of a round. Its score and
         * length are not comparable, so it stays out of log.* and PFSP. */
        env->log.reset_n += 1.0f;
        env->log.reset_free_frames += (float)(env->tick - env->reset_start_tick);
        if (env->rs_tag >= 0 && env->rs_tag < FICE_RESET_TAGS) env->log.reset_tag[env->rs_tag] += 1.0f;
        env->reset_active = 0;
    } else {
        if (env->reset_tab != NULL) env->log.reset_ordinary_n += 1.0f;
        env->log.perf += score0; env->log.score += score0;
        env->log.episode_return += env->episode_return[0]; env->log.episode_length += (float)env->tick;
        env->log.policy_0_score += score0; env->log.policy_1_score += 1.0f - score0;
        env->log.draw_rate += score0 == 0.5f ? 1.0f : 0.0f; env->log.n += 1.0f;
        env->log.entropy_in_range += entropy;
        env->log.attacks_into_block += env->attacks_connected > 0 ?
            (float)env->attacks_into_block_count / (float)env->attacks_connected : 0.0f;
        env->log.attacks_landed_per_round += (float)env->attacks_connected / (float)env->rounds;
        env->log.mean_distance += env->tick > 0 ? (float)(env->distance_sum / (double)env->tick) : 0.0f;
        /* env->rounds is the configured constant; env->game.s.round is live
         * state that happens to equal it whenever FICE_GAME_END fires today,
         * but the two are not the same thing (F5 review S8). */
        env->log.fireballs_per_round += (float)env->fireballs_spawned / (float)env->rounds;
        env->log.time_cornered += env->tick > 0 ? (float)env->cornered_frames / (float)env->tick : 0.0f;
        env->log.gas_level += (float)env->gas_level;
    }
    env->boundary_reached = 1;
    env->reset_pending = 1;
    env->distil_decisions[0] = 0;
    env->distil_decisions[1] = 0;
    fice_reset_match(&env->game);
    fice_env_mirror_spawn(env);
    env->tick = 0;
    memset(env->episode_return, 0, sizeof(env->episode_return));
    fice_env_reset_round_control(env);
    env->is_decision[0] = env->is_decision[1] = 0;
    fice_env_reset_metrics(env);
    /* Task 16.10a. The opponent-reading block is game-scoped: a new episode starts it again. */
    fice_read_reset(&env->read[0]);
    fice_read_reset(&env->read[1]);
}

static void fice_env_end_episode(Env *env) {
    fice_env_pay_match(env);
    fice_env_close_episode(env);
}

/* F7 Task 21. Hit-box centre, the same quantity as centre_x() in fice_obs.c.
 * That function is static and takes a FiceProtoFighter; obs code stays
 * untouched, so the counters cannot call it. hit_center_x() in fice_engine.c
 * is the integer collision centre of the same box. These three counters use
 * this float mean so a half-pixel box does not disagree with the observation
 * frame. One frame for all three: none of them read sprite origin f->x. */
static float fice_body_centre_x(const FiceFighter *f) {
    const FiceHitArea *area = &f->data->motions[f->action].hit_area;
    float left = f->front ? (float)area->left + (float)f->x
                          : (float)f->data->graphic_size_x - (float)area->right + (float)f->x;
    float right = f->front ? (float)area->right + (float)f->x
                           : (float)f->data->graphic_size_x - (float)area->left + (float)f->x;
    return (left + right) * 0.5f;
}

/* 17.6a-env. Per engine frame, for every agent seat, like the base reward (in a 1-agent env only the policy seat; in training num_agents is 2, so
 * both seats are paid, the frozen or bot seat too, and learner_rows_only 1 keeps its rows out of the loss):
 *   style_dealt*dealt/max_hp - style_taken*taken/max_hp - style_time/R
 *     - style_dist/R * max(0, pref - dx)/pref
 * dealt/taken are the HP lost by the opponent/by this seat this frame (never negative), R is round_frames, dx the
 * body-centre distance. All five keys 0 adds nothing and this is not called. */
static int fice_env_style_on(const Env *env) {
    return env->style_dealt != 0.0f || env->style_taken != 0.0f || env->style_time != 0.0f || env->style_dist != 0.0f;
}
static float fice_env_style_term(const Env *env, int player, const int hp_before[2], float dx_abs) {
    int opp = 1 - player;
    float max_hp = (float)env->game.cfg.max_hp[0];
    float dealt = (float)(hp_before[opp] - env->game.s.f[opp].hp);
    float taken = (float)(hp_before[player] - env->game.s.f[player].hp);
    float r = (float)env->round_frames;
    float near = env->style_dist_pref - dx_abs;
    if (dealt < 0.0f) dealt = 0.0f;
    if (taken < 0.0f) taken = 0.0f;
    if (near < 0.0f) near = 0.0f;
    float term = env->style_dealt * dealt / max_hp - env->style_taken * taken / max_hp - env->style_time / r;
    if (env->style_dist != 0.0f) term -= env->style_dist / r * near / env->style_dist_pref;
    return term;
}
static void fice_env_style_credit(Env *env, const int hp_before[2]) {
    float dx = fice_body_centre_x(&env->game.s.f[1]) - fice_body_centre_x(&env->game.s.f[0]);
    if (dx < 0.0f) dx = -dx;
    for (int player = 0; player < 2; ++player) {
        if (fice_env_agent_index(env, player) < 0) continue;
        fice_env_credit(env, player, fice_env_style_term(env, player, hp_before, dx));
    }
}

/* One engine frame. Clocks stay with the caller: frame 0 is not an agent
 * step, and the call on the ending frame does not step. */
static FiceStatus fice_env_engine_frame(Env *env, FiceKey k0, FiceKey k1) {
    FiceStatus status;
    int hp_before[2];
    int me = env->policy_seat;
    int them = 1 - me;
    int player;
    assert(me == 0 || me == 1);
    hp_before[0] = env->game.s.f[0].hp;
    hp_before[1] = env->game.s.f[1].hp;
    {
        bool proj_present_before[3];
        bool hit_confirm_before = env->game.s.f[me].hit_confirm;
        for (int slot = 0; slot < 3; ++slot)
            proj_present_before[slot] = env->game.s.observer_proj_present[me][slot];
        status = fice_step(&env->game, k0, k1);
        fice_env_note_applied(env, k0, k1, status);
        for (int slot = 0; slot < 3; ++slot) {
            if (!proj_present_before[slot] && env->game.s.observer_proj_present[me][slot])
                env->fireballs_spawned++;
        }
        if (!hit_confirm_before && env->game.s.f[me].hit_confirm) {
            env->attacks_connected++;
            if (fice_is_guard_recov(env->game.s.f[them].action)) env->attacks_into_block_count++;
        }
    }
    {
        float dx = fice_body_centre_x(&env->game.s.f[1]) - fice_body_centre_x(&env->game.s.f[0]);
        float x_me = fice_body_centre_x(&env->game.s.f[me]);
        env->distance_sum += (double)(dx < 0.0f ? -dx : dx);
        if (x_me < (float)FICE_CORNER_MARGIN ||
            x_me > (float)(FICE_STAGE_W - FICE_CORNER_MARGIN))
            env->cornered_frames++;
    }
    if (env->hp_shaping != 0.0f) {
        float change = (float)((env->game.s.f[0].hp - hp_before[0]) -
                               (env->game.s.f[1].hp - hp_before[1])) /
                       (float)env->game.cfg.max_hp[0];
        for (player = 0; player < 2; ++player) {
            float reward = player == 0 ? change : -change;
            fice_env_credit(env, player, env->hp_shaping * reward);
        }
    }
    if (fice_env_style_on(env)) fice_env_style_credit(env, hp_before);
    if (env->trace != NULL) {
        fice_log_frame(env->trace, &env->game, k0, k1, env->trace_first_in_round);
        env->trace_first_in_round = 0;
    }
    return status;
}

static void fice_env_arm_hold(Env *env, FiceStatus status) {
    fice_env_record_round(env);
    if (status == FICE_ROUND_END && env->game.s.round < env->rounds) {
        env->java_hold = 1;
        env->java_hold_game = 0;
        return;
    }
    fice_env_pay_match(env);
    env->java_hold = 1;
    env->java_hold_game = 1;
}

static void fice_env_open_frame0(Env *env, FiceKey k0, FiceKey k1) {
    FiceStatus status = fice_env_engine_frame(env, k0, k1);
    if (status != FICE_RUNNING)
        fice_env_arm_hold(env, status);
}

/* Task 16.1b. Turn the latched action into the decision's keys. A hold action
 * (42 to 45) holds one key on all four frames: hold_on / hold_key give the
 * fourth slot (fice_env_key), latched_keys carries it on slots 0 to 2. Every
 * other action is the old three keys and a neutral fourth frame. The 16.0b
 * guard wrapper, when on, decides after this and may replace either. */
static void fice_env_expand(Env *env, int player, const FiceFrame *view) {
    bool front = view->empty ? fice_empty_front(player) : view->f[player].front;
    int action = env->latched_action[player];
    env->hold_on[player] = false;
    if (action >= FICE_NUM_ISSUABLE) {
        FiceKey key = fice_hold_key(action, front);
        env->hold_on[player] = true;
        env->hold_key[player] = key;
        env->latched_keys[player][0] = env->latched_keys[player][1] = env->latched_keys[player][2] = key;
    } else {
        (void)fice_action_keys(action, front, env->latched_keys[player]);
    }
}

/* Task 16.0b. The wrapper's decision for one seat at a decision tick, from
 * the delayed frame and its projected present only. */
static void fice_env_guard(Env *env, int player, const FiceFrame *view) {
    FiceFrame proj;
    unsigned char wire[439];
    FiceKey key = 0;
    int info = 0;
    int delay = env->delay;
    int n = env->own_ring_n[player];
    env->guard_info[player] = 0;
    env->guard_intended[player] = env->latched_action[player];
    if (env->hold_forced_on[player]) {
        env->hold_on[player] = true;
        env->hold_key[player] = env->hold_forced_key[player];
        env->guard_info[player] = FICE_GUARD_OVERRIDE;
    } else if (env->guard_mode != FICE_GUARD_OFF && player == env->guard_seat && !view->empty) {
        if (env->proj_scratch == NULL) fice_env_init_scratch(env);
        if (delay < 0) delay = 0;
        if (delay > FICE_DELAY_MAX) delay = FICE_DELAY_MAX;
        if (fice_wire_from_frame(view, player, wire, (int)sizeof(wire)) == 0
            && fice_project_wire_frame(env->proj_scratch, wire, (int)sizeof(wire), player,
                                       n > 0 ? env->own_ring[player] : NULL, n, delay, &proj) == 0) {
            info = fice_guard_decide(env->guard_mode, env->guard_margin, &proj, player,
                                     env->latched_action[player], &key);
            env->guard_info[player] = info;
            if (info & FICE_GUARD_OVERRIDE) {
                env->hold_on[player] = true;
                env->hold_key[player] = key;
            }
        }
    }
    env->guard_dec_on[player] = env->hold_on[player];
    env->guard_dec_key[player] = env->hold_key[player];
    if (env->hold_on[player]) {
        env->latched_keys[player][0] = env->latched_keys[player][1] =
            env->latched_keys[player][2] = env->hold_key[player];
    }
}

/* Task 18.1b. A cc seat's decision: the chosen action fills its key queue. Holds, the guard wrapper and the restore
 * replay are 4-frame constructs and are refused with cc (puf_init and here). */
static void fice_env_cc_issue(Env *env, int player, const FiceFrame *view) {
    bool front = view->empty ? fice_empty_front(player) : view->f[player].front;
    int n;
    if (env->guard_mode != FICE_GUARD_OFF || env->hold_forced_on[player] || env->rs_actions != NULL) {
        fprintf(stderr, "cadence cc is refused with the guard wrapper, forced holds and restore replays\n");
        abort();
    }
    if (env->latched_action[player] >= FICE_NUM_ISSUABLE) env->latched_action[player] = 0;
    env->step_act[player] = env->latched_action[player];
    env->step_front[player] = front ? 1 : 0;
    env->step_empty[player] = view->empty ? 1 : 0;
    fice_env_push_macro(env, player, env->latched_action[player]);
    n = fice_cc_keys(env->latched_action[player], front, env->cc_keys[player]);
    assert(n == 1 || n == 3);
    env->cc_len[player] = n;
    env->cc_pos[player] = 0;
    env->hold_on[player] = false;
}

static void fice_env_choose(Env *env) {
    int player;
    int me = env->policy_seat;
    assert(me == 0 || me == 1);
    bool decide[2];
    for (player = 0; player < 2; ++player) {
        decide[player] = fice_env_decides(env, player);
        env->is_decision[player] = decide[player] ? 1 : 0;
        env->step_act[player] = -1;
        env->step_front[player] = -1;
        env->step_empty[player] = 0;
    }
    if (!decide[0] && !decide[1]) return;
    {
        const FiceFrame *view = fice_env_view(env);
        for (player = 0; player < 2; ++player) {
            int agent = fice_env_agent_index(env, player);
            if (!decide[player]) continue;
            if (env->num_agents == 2 && env->bot_seat == player)
                env->latched_action[player] = fice_bot_act_state(env->bot_policy, view, player,
                                                             env->masks[player], &env->rng,
                                                             &env->bot_state[player]);
            else if (agent >= 0) env->latched_action[player] = (int)env->agents[agent].actions[0];
            else env->latched_action[player] = fice_bot_act_state(env->bot_policy, view, player,
                                                             env->masks[player], &env->rng,
                                                             &env->bot_state[player]);
            /* 14.3b. A restore applies the recorded action to both seats after the
             * seat's own chooser ran, so bot and search state advance as in a game. */
            if (env->rs_actions != NULL && env->rs_next < env->rs_n)
                env->latched_action[player] = (int)env->rs_actions[2 * env->rs_next + player];
            if (env->latched_action[player] < 0 || env->latched_action[player] >= FICE_NUM_MACROS ||
                !env->masks[player][env->latched_action[player]]) env->latched_action[player] = 0;
            if (env->seat_cc[player]) {
                fice_env_cc_issue(env, player, view);
                continue;
            }
            env->step_act[player] = env->latched_action[player];
            fice_env_push_macro(env, player, env->latched_action[player]);
            fice_env_expand(env, player, view);
            if (env->guard_mode != FICE_GUARD_OFF || env->hold_forced_on[player])
                fice_env_guard(env, player, view);
        }
        if (env->rs_actions != NULL && env->rs_next < env->rs_n) env->rs_next++;
        if (!view->empty && decide[me]) {
            float dx = fice_body_centre_x(&view->f[1]) - fice_body_centre_x(&view->f[0]);
            if ((dx < 0.0f ? -dx : dx) < (float)FICE_RANGE_CLOSE)
                env->action_hist_in_range[env->latched_action[me]]++;
        }
    }
}

static void fice_env_emit(Env *env, const FiceKey keys[2]) {
    int player;
    for (player = 0; player < 2; ++player) {
        env->ctrl_emitted[player] = true;
        env->ctrl_key[player] = keys[player];
        env->ctrl_phase[player] = fice_env_phase(env, player);
        env->step_key[player] = keys[player];
        env->step_phase[player] = env->ctrl_phase[player];
        fice_env_push_key(env, player, keys[player]);
    }
}

/* Java's call loop. At entry, frame `decision_tick` has already been
 * stepped. This call's key applies at frame decision_tick+1, unless that
 * frame already ended the round: then the key is frame 0 of the next
 * round, or it is never applied when the match is over. */
static void puf_step_java(Env *env) {
    FiceKey keys[2];
    FiceStatus status;
    int player;
    env->round_boundary_reached = 0;
    if (env->one_episode && env->log.n >= 1.0f) {
        for (player = 0; player < env->num_agents; ++player) {
            if (env->agents[player].rewards) env->agents[player].rewards[0] = 0.0f;
            if (env->agents[player].terminals) env->agents[player].terminals[0] = 0.0f;
        }
        return;
    }
    for (player = 0; player < env->num_agents; ++player) {
        env->agents[player].rewards[0] = 0.0f;
        env->agents[player].terminals[0] = 0.0f;
    }
    fice_env_choose(env);
    fice_row_dump(env);
    keys[0] = fice_env_seat_key(env, 0);
    keys[1] = fice_env_seat_key(env, 1);
    fice_env_emit(env, keys);
    if (env->java_hold) {
        int game = env->java_hold_game;
        env->java_hold = 0;
        env->java_hold_game = 0;
        env->tick++;
        env->frames_total++;
        if (game) {
            FILE *saved = env->trace;
            fice_env_close_episode(env);
            /* Frame 0 of the next episode is the observation after this
             * terminal step. It is not a frame of the match being traced.
             * env_eval logs it when the next episode opens its trace. */
            env->trace = NULL;
            fice_env_open_frame0(env, 0, 0);
            env->trace = saved;
            env->frozen_match_end = 1;
        } else {
            if (env->trace != NULL) {
                fice_log_next_round(env->trace);
                env->trace_first_in_round = 1;
            }
            fice_start_round(&env->game);
            fice_env_mirror_spawn(env);
            fice_env_reset_round_control(env);
            fice_env_round_read_scope(env);
            fice_env_open_frame0(env, keys[0], keys[1]);
            env->round_boundary_reached = 1;
        }
        fice_env_observations(env);
        return;
    }
    status = fice_env_engine_frame(env, keys[0], keys[1]);
    env->tick++;
    env->decision_tick++;
    env->frames_total++;
    if (status != FICE_RUNNING)
        fice_env_arm_hold(env, status);
    fice_env_observations(env);
}

static void fice_env_step_core(Env *env) {
    FiceKey keys[2];
    FiceStatus status;
    int hp_before[2];
    int player;
    int frozen_idle = env->one_episode && env->log.n >= 1.0f;
    if (!frozen_idle) fice_frozen_before(env);
    if (env->java_round_start) {
        puf_step_java(env);
        if (!frozen_idle) fice_frozen_after(env);
        return;
    }
    /* One frame only. The CPU ladder reads it after this step returns. */
    env->round_boundary_reached = 0;
    /* F7 Task 13: a finished ladder env must not start another episode.
     * eval_loop stops on the global game count, so a second episode from a
     * fast env would be counted in place of a slow env's first one. */
    if (env->one_episode && env->log.n >= 1.0f) {
        for (player = 0; player < env->num_agents; ++player) {
            if (env->agents[player].rewards) env->agents[player].rewards[0] = 0.0f;
            if (env->agents[player].terminals) env->agents[player].terminals[0] = 0.0f;
        }
        return;
    }
    for (player = 0; player < env->num_agents; ++player) {
        env->agents[player].rewards[0] = 0.0f;
        env->agents[player].terminals[0] = 0.0f;
    }
    /* F7 Task 20: the five behavioural counters follow policy_seat, the
     * same seat fice_env_agent_index treats as the policy when num_agents
     * is 1, and the seat env_eval sets from --seat when both are agents.
     * Default 0, so a seat-0 ladder and self-play's player-0 log match
     * every number measured before this. */
    int me = env->policy_seat;
    int them = 1 - me;
    assert(me == 0 || me == 1);
    bool decide[2];
    for (player = 0; player < 2; ++player) {
        decide[player] = fice_env_decides(env, player);
        env->is_decision[player] = decide[player] ? 1 : 0;
        env->step_act[player] = -1;
        env->step_front[player] = -1;
        env->step_empty[player] = 0;
    }
    if (decide[0] || decide[1]) {
        const FiceFrame *view = fice_env_view(env);
        for (player = 0; player < 2; ++player) {
            int agent = fice_env_agent_index(env, player);
            if (!decide[player]) continue;
            /* Task 6.6a. bot_seat == -1 keeps the branch below. A set seat
             * ignores that buffer and plays the scripted bot. The other
             * seat, the rewards, and the logs are unchanged, and the bot
             * seat's buffer still receives its observation. */
            if (env->num_agents == 2 && env->bot_seat == player)
                env->latched_action[player] = fice_bot_act_state(env->bot_policy, view, player,
                                                             env->masks[player], &env->rng,
                                                             &env->bot_state[player]);
            else if (agent >= 0) env->latched_action[player] = (int)env->agents[agent].actions[0];
            else env->latched_action[player] = fice_bot_act_state(env->bot_policy, view, player,
                                                             env->masks[player], &env->rng,
                                                             &env->bot_state[player]);
            /* 14.3b. A restore applies the recorded action to both seats after the
             * seat's own chooser ran, so bot and search state advance as in a game. */
            if (env->rs_actions != NULL && env->rs_next < env->rs_n)
                env->latched_action[player] = (int)env->rs_actions[2 * env->rs_next + player];
            if (env->latched_action[player] < 0 || env->latched_action[player] >= FICE_NUM_MACROS ||
                !env->masks[player][env->latched_action[player]]) env->latched_action[player] = 0;
            if (env->seat_cc[player]) {
                fice_env_cc_issue(env, player, view);
                continue;
            }
            env->step_act[player] = env->latched_action[player];
            fice_env_push_macro(env, player, env->latched_action[player]);
            fice_env_expand(env, player, view);
            if (env->guard_mode != FICE_GUARD_OFF || env->hold_forced_on[player])
                fice_env_guard(env, player, view);
        }
        /* F5 Task 3 entropy_in_range: the policy's issued-action distribution
         * over decisions where the delayed view had the fighters close.
         * F7 Task 21: close means hit-box centres, not sprite origins. */
        if (env->rs_actions != NULL && env->rs_next < env->rs_n) env->rs_next++;
        if (!view->empty && decide[me]) {
            float dx = fice_body_centre_x(&view->f[1]) - fice_body_centre_x(&view->f[0]);
            if ((dx < 0.0f ? -dx : dx) < (float)FICE_RANGE_CLOSE) env->action_hist_in_range[env->latched_action[me]]++;
        }
    }
    fice_row_dump(env);
    keys[0] = fice_env_seat_key(env, 0); keys[1] = fice_env_seat_key(env, 1);
    /* Record the emission before the step. A round reset below clears it
     * again, so the observation after a boundary is a fresh round. */
    for (player = 0; player < 2; ++player) {
        env->ctrl_emitted[player] = true;
        env->ctrl_key[player] = keys[player];
        env->ctrl_phase[player] = fice_env_phase(env, player);
        env->step_key[player] = keys[player];
        env->step_phase[player] = env->ctrl_phase[player];
        fice_env_push_key(env, player, keys[player]);
    }
    hp_before[0] = env->game.s.f[0].hp;
    hp_before[1] = env->game.s.f[1].hp;
    {
        bool proj_present_before[3];
        bool hit_confirm_before = env->game.s.f[me].hit_confirm;
        for (int slot = 0; slot < 3; ++slot) proj_present_before[slot] = env->game.s.observer_proj_present[me][slot];
        status = fice_step(&env->game, keys[0], keys[1]);
        fice_env_note_applied(env, keys[0], keys[1], status);
        for (int slot = 0; slot < 3; ++slot) {
            if (!proj_present_before[slot] && env->game.s.observer_proj_present[me][slot]) env->fireballs_spawned++;
        }
        /* hit_confirm stays true until the attacker's action next changes
         * (fice_engine.c's run_action), so only its rising edge is one hit. */
        if (!hit_confirm_before && env->game.s.f[me].hit_confirm) {
            env->attacks_connected++;
            if (fice_is_guard_recov(env->game.s.f[them].action)) env->attacks_into_block_count++;
        }
    }
    env->tick++;
    env->decision_tick++;
    /* Curriculum clock. Not cleared by puf_reset or by the tick = 0 below. */
    env->frames_total++;
    /* F5 Task 3: mean_distance is the symmetric hit-box centre distance.
     * time_cornered is the policy's own hit-box centre, from live state
     * rather than the delayed view a policy sees. F7 Task 21: both use
     * fice_body_centre_x, not sprite origin. The right-wall test on sprite
     * origin is unreachable for ZEN. */
    {
        float dx = fice_body_centre_x(&env->game.s.f[1]) - fice_body_centre_x(&env->game.s.f[0]);
        float x_me = fice_body_centre_x(&env->game.s.f[me]);
        env->distance_sum += (double)(dx < 0.0f ? -dx : dx);
        if (x_me < (float)FICE_CORNER_MARGIN || x_me > (float)(FICE_STAGE_W - FICE_CORNER_MARGIN)) env->cornered_frames++;
    }
    if (env->hp_shaping != 0.0f) {
        float change = (float)((env->game.s.f[0].hp - hp_before[0]) -
                               (env->game.s.f[1].hp - hp_before[1])) /
                       (float)env->game.cfg.max_hp[0];
        for (player = 0; player < 2; ++player) {
            float reward = player == 0 ? change : -change;
            fice_env_credit(env, player, env->hp_shaping * reward);
        }
    }
    if (fice_env_style_on(env)) fice_env_style_credit(env, hp_before);
    /* Task 8.0. The frame just stepped, before a round or match reset
     * replaces it. Keys are the two that fice_step applied. */
    if (env->trace != NULL) {
        fice_log_frame(env->trace, &env->game, keys[0], keys[1], env->trace_first_in_round);
        env->trace_first_in_round = 0;
    }
    if (status == FICE_ROUND_END && env->game.s.round < env->rounds) {
        fice_env_record_round(env);
        if (env->trace != NULL) {
            fice_log_next_round(env->trace);
            env->trace_first_in_round = 1;
        }
        fice_start_round(&env->game);
        fice_env_mirror_spawn(env);
        fice_env_reset_round_control(env);
        fice_env_round_read_scope(env);
        env->round_boundary_reached = 1;
    }
    if (status == FICE_GAME_END) {
        fice_env_record_round(env);
        fice_env_end_episode(env);
        env->frozen_match_end = 1;
    }
    fice_env_observations(env);
    if (!frozen_idle) fice_frozen_after(env);
}

/* ---- 14.3b. Restore an archived position at an episode reset. ----
 *
 * The table is a plain-text file written by tools/reset_archive.py from the
 * train split of a qualified archive:
 *   #reset-table v1 delay=14 action_repeat=4 rounds=1 round_frames=3600 java=1 mirror=0 c1=ZEN c2=ZEN
 *   E <tag> <n> <state_hash hex16> <2n bytes of recorded actions, hex>
 * An entry is the n decisions (both seats, physical order) from the round
 * start to the restored state t. A restore replays all of them through the
 * ordinary step. Decisions before n - burnin run unseen by the trainer (fast
 * prefix). The last burnin decisions are stepped by the trainer with the
 * recorded actions forced on both seats, so the recurrent states of both
 * policies are rebuilt by the current weights. Everything the env keeps
 * (delay ring, controller and key history, bot and search state) comes from
 * the replay itself, so it does not depend on burnin. */
typedef struct FiceResetEntry {
    int tag, n;
    unsigned long long hash;
    unsigned char *act;
} FiceResetEntry;

typedef struct FiceResetTable {
    int n;
    FiceResetEntry *e;
    char path[512];
} FiceResetTable;

static int fice_reset_hex(int c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}

static void fice_reset_free_table(FiceResetTable *t) {
    int i;
    if (t == NULL) return;
    for (i = 0; i < t->n; ++i) free(t->e[i].act);
    free(t->e);
    free(t);
}

/* A line of any length. Returns a malloc'd buffer or NULL at end of file. */
static char *fice_reset_line(FILE *in) {
    size_t cap = 4096, len = 0;
    char *buf = (char *)malloc(cap);
    if (buf == NULL) return NULL;
    for (;;) {
        if (fgets(buf + len, (int)(cap - len), in) == NULL) {
            if (len == 0) { free(buf); return NULL; }
            return buf;
        }
        len += strlen(buf + len);
        if (len > 0 && buf[len - 1] == '\n') return buf;
        cap *= 2;
        {
            char *grown = (char *)realloc(buf, cap);
            if (grown == NULL) { free(buf); return NULL; }
            buf = grown;
        }
    }
}

/* Returns a table or NULL with a message in err. Every field of the header
 * must equal the env's, or the replay would not land on the recorded state. */
static FiceResetTable *fice_reset_load(const char *path, const Env *env, char *err, int errn) {
    FILE *in = fopen(path, "r");
    FiceResetTable *t;
    char *line;
    int cap = 0, delay = -1, ar = -1, rounds = -1, rf = -1, java = -1, mirror = -1;
    char c1[40] = "", c2[40] = "";
    if (in == NULL) { snprintf(err, (size_t)errn, "cannot open %s", path); return NULL; }
    line = fice_reset_line(in);
    if (line == NULL || strncmp(line, "#reset-table v1", 15) != 0) {
        snprintf(err, (size_t)errn, "%s: no #reset-table v1 header", path);
        free(line); fclose(in); return NULL;
    }
    {
        char *tok = strtok(line + 15, " \n");
        while (tok != NULL) {
            sscanf(tok, "delay=%d", &delay);
            sscanf(tok, "action_repeat=%d", &ar);
            sscanf(tok, "rounds=%d", &rounds);
            sscanf(tok, "round_frames=%d", &rf);
            sscanf(tok, "java=%d", &java);
            sscanf(tok, "mirror=%d", &mirror);
            sscanf(tok, "c1=%31s", c1);
            sscanf(tok, "c2=%31s", c2);
            tok = strtok(NULL, " \n");
        }
    }
    free(line);
    if (delay != env->delay || ar != env->action_repeat || rounds != env->rounds ||
        rf != env->round_frames || java != env->java_round_start || mirror != env->mirror_spawn ||
        strcmp(c1, env->char_name[0]) != 0 || strcmp(c2, env->char_name[1]) != 0) {
        snprintf(err, (size_t)errn,
                 "%s: table is delay %d repeat %d rounds %d frames %d java %d mirror %d %s/%s; "
                 "env is delay %d repeat %d rounds %d frames %d java %d mirror %d %s/%s",
                 path, delay, ar, rounds, rf, java, mirror, c1, c2, env->delay,
                 env->action_repeat, env->rounds, env->round_frames, env->java_round_start,
                 env->mirror_spawn, env->char_name[0], env->char_name[1]);
        fclose(in); return NULL;
    }
    t = (FiceResetTable *)calloc(1, sizeof(*t));
    if (t == NULL) { fclose(in); return NULL; }
    snprintf(t->path, sizeof(t->path), "%s", path);
    while ((line = fice_reset_line(in)) != NULL) {
        int tag = 0, n = 0, used = 0, i;
        unsigned long long hash = 0;
        char *hex;
        if (line[0] == '\n' || line[0] == '\0') { free(line); continue; }
        if (sscanf(line, "E %d %d %llx %n", &tag, &n, &hash, &used) < 3 || used == 0 ||
            tag < 0 || tag >= FICE_RESET_TAGS || n < 1) {
            snprintf(err, (size_t)errn, "%s: bad entry line %d", path, t->n + 1);
            free(line); fclose(in); fice_reset_free_table(t); return NULL;
        }
        hex = line + used;
        if ((int)strspn(hex, "0123456789abcdef") != 4 * n) {
            snprintf(err, (size_t)errn, "%s: entry %d has the wrong action length", path, t->n + 1);
            free(line); fclose(in); fice_reset_free_table(t); return NULL;
        }
        if (t->n == cap) {
            FiceResetEntry *grown;
            cap = cap ? cap * 2 : 1024;
            grown = (FiceResetEntry *)realloc(t->e, (size_t)cap * sizeof(*grown));
            if (grown == NULL) { free(line); fclose(in); fice_reset_free_table(t); return NULL; }
            t->e = grown;
        }
        t->e[t->n].tag = tag; t->e[t->n].n = n; t->e[t->n].hash = hash;
        t->e[t->n].act = (unsigned char *)malloc((size_t)(2 * n));
        if (t->e[t->n].act == NULL) { free(line); fclose(in); fice_reset_free_table(t); return NULL; }
        for (i = 0; i < 2 * n; ++i)
            t->e[t->n].act[i] = (unsigned char)(fice_reset_hex(hex[2 * i]) * 16 + fice_reset_hex(hex[2 * i + 1]));
        t->n++;
        free(line);
    }
    fclose(in);
    if (t->n == 0) {
        snprintf(err, (size_t)errn, "%s: no entries", path);
        fice_reset_free_table(t); return NULL;
    }
    return t;
}

/* One table per path per process, shared by every env. */
static pthread_mutex_t fice_reset_lock = PTHREAD_MUTEX_INITIALIZER;
static FiceResetTable *fice_reset_shared;

static const FiceResetTable *fice_reset_get(const char *path, const Env *env, char *err, int errn) {
    const FiceResetTable *t;
    pthread_mutex_lock(&fice_reset_lock);
    if (fice_reset_shared == NULL) fice_reset_shared = fice_reset_load(path, env, err, errn);
    else if (strcmp(fice_reset_shared->path, path) != 0) {
        snprintf(err, (size_t)errn, "two reset tables in one process: %.200s and %.200s",
                 fice_reset_shared->path, path);
        t = NULL;
        pthread_mutex_unlock(&fice_reset_lock);
        return t;
    }
    t = fice_reset_shared;
    pthread_mutex_unlock(&fice_reset_lock);
    return t;
}

static unsigned long long fice_env_mix(unsigned long long h, unsigned long long v) {
    h ^= v;
    h *= 0x100000001b3ull;
    return h;
}

static int fice_env_body_centre_int(const FiceFighter *f) {
    const FiceHitArea *area = &f->data->motions[f->action].hit_area;
    int left = f->front ? area->left + f->x : f->data->graphic_size_x - area->right + f->x;
    int right = f->front ? area->right + f->x : f->data->graphic_size_x - area->left + f->x;
    return (left + right) / 2;
}

/* The archive's state hash (tools/position_archive.py, fice_archive.c). */
static unsigned long long fice_env_state_hash(const FiceGame *g) {
    unsigned long long h = 0xcbf29ce484222325ull;
    int i;
    h = fice_env_mix(h, (unsigned long long)g->s.frame);
    h = fice_env_mix(h, (unsigned long long)g->s.round);
    h = fice_env_mix(h, (unsigned long long)g->s.n_proj);
    for (i = 0; i < 2; ++i) {
        const FiceFighter *f = &g->s.f[i];
        h = fice_env_mix(h, (unsigned long long)f->hp);
        h = fice_env_mix(h, (unsigned long long)f->energy);
        h = fice_env_mix(h, (unsigned long long)f->x);
        h = fice_env_mix(h, (unsigned long long)f->y);
        h = fice_env_mix(h, (unsigned long long)f->speed_x);
        h = fice_env_mix(h, (unsigned long long)f->speed_y);
        h = fice_env_mix(h, (unsigned long long)f->remaining_frame);
        h = fice_env_mix(h, (unsigned long long)f->state);
        h = fice_env_mix(h, (unsigned long long)f->action);
        h = fice_env_mix(h, f->control ? 1ull : 0ull);
        h = fice_env_mix(h, f->front ? 1ull : 0ull);
        h = fice_env_mix(h, (unsigned long long)f->hit_count);
        h = fice_env_mix(h, (unsigned long long)fice_env_body_centre_int(f));
    }
    for (i = 0; i < g->s.n_proj; ++i) {
        const FiceAttack *a = &g->s.proj[i];
        h = fice_env_mix(h, (unsigned long long)a->speed_x);
        h = fice_env_mix(h, (unsigned long long)a->speed_y);
        h = fice_env_mix(h, (unsigned long long)a->current_hit_area.left);
        h = fice_env_mix(h, (unsigned long long)a->current_hit_area.right);
        h = fice_env_mix(h, (unsigned long long)a->hit_damage);
        h = fice_env_mix(h, a->player_number ? 1ull : 0ull);
        h = fice_env_mix(h, (unsigned long long)a->current_frame);
    }
    return h;
}

static float fice_reset_uniform(Env *env) {
    env->reset_rng = env->reset_rng * 1664525u + 1013904223u;
    return (float)(env->reset_rng >> 8) / 16777216.0f;
}

static void fice_env_burnin_done(Env *env) {
    env->rs_actions = NULL;
    env->reset_start_tick = env->tick;
    if (env->rs_hash != 0 && fice_env_state_hash(&env->game) != env->rs_hash)
        env->log.reset_hash_bad += 1.0f;
}

/* Called right after a step closed an episode. Returns 1 if it restored. */
static int fice_env_restore(Env *env) {
    const FiceResetTable *t = env->reset_tab;
    const FiceResetEntry *e;
    float saved_reward[2] = {0.0f, 0.0f}, saved_term[2] = {0.0f, 0.0f};
    long saved_frames = env->frames_total;
    int player, k, target, steps = 0;
    if (!(fice_reset_uniform(env) < env->reset_share)) return 0;
    e = &t->e[(int)(fice_reset_uniform(env) * (float)t->n) % t->n];
    k = e->n;
    if (env->reset_mode == 1) k = 1 + (int)(fice_reset_uniform(env) * (float)e->n) % e->n;
    target = env->reset_burnin > 0 && k > env->reset_burnin ? k - env->reset_burnin : 0;
    for (player = 0; player < env->num_agents; ++player) {
        saved_reward[player] = env->agents[player].rewards[0];
        saved_term[player] = env->agents[player].terminals[0];
    }
    env->rs_actions = e->act;
    env->rs_n = k;
    env->rs_next = 0;
    {
        /* The fast prefix calls close_episode with reset_active still 0.
         * A prefix that ends the match would otherwise join log.* and PFSP.
         * Put that log back and count the episode in reset_bad only. */
        Log log_at_replay = env->log;
        int prefix_closed = 0;
        while (!(env->decision_tick % env->action_repeat == 0 && env->rs_next == target)) {
            int tick_before = env->tick;
            int decision_before = env->decision_tick;
            fice_env_step_core(env);
            steps++;
            if (env->reset_pending) {
                env->reset_pending = 0;
                env->rs_actions = NULL;
                env->log = log_at_replay;
                env->log.reset_bad += 1.0f;
                prefix_closed = 1;
                break;
            }
            /* A step that does not advance is the ladder's finished env
             * (one_episode returns immediately once log.n is 1). Stepping
             * it again never reaches the prefix target. */
            if (env->tick == tick_before && env->decision_tick == decision_before) {
                env->rs_actions = NULL;
                env->log = log_at_replay;
                env->log.reset_bad += 1.0f;
                prefix_closed = 1;
                break;
            }
        }
        if (env->rs_actions == NULL) {
            if (!prefix_closed) env->log.reset_fallback += 1.0f;
            for (player = 0; player < env->num_agents; ++player) {
                env->agents[player].rewards[0] = saved_reward[player];
                env->agents[player].terminals[0] = saved_term[player];
            }
            return 0;
        }
    }
    env->frames_total = saved_frames;
    fice_env_reset_metrics(env);
    memset(env->episode_return, 0, sizeof(env->episode_return));
    for (player = 0; player < env->num_agents; ++player) {
        env->agents[player].rewards[0] = saved_reward[player];
        env->agents[player].terminals[0] = saved_term[player];
    }
    env->reset_active = 1;
    env->rs_tag = e->tag;
    env->rs_hash = env->reset_mode == 1 && k != e->n ? 0ull : e->hash;
    env->forced_left = (k - target) * env->action_repeat;
    env->log.reset_replay_frames += (float)steps;
    env->log.reset_forced_frames += (float)env->forced_left;
    if (env->forced_left == 0) fice_env_burnin_done(env);
    return 1;
}

static void fice_env_publish_forced(Env *env) {
    int seat;
    for (seat = 0; seat < env->num_agents && seat < 2; ++seat) {
        if (env->forced_flag[seat] != NULL)
            env->forced_flag[seat][0] = env->forced_left > 0 ? 1.0f : 0.0f;
        if (env->forced_left > 0 && env->distil_flag[seat] != NULL)
            env->distil_flag[seat][0] = 0.0f;
    }
}

/* Task 18.2b. Published after the step (and any reset it triggered), so it is the state the next observation describes:
 * an empty queue decides, a non-empty one drains. is_decision is the record of the step just taken, one row behind. */
static void fice_env_publish_actor_forced(Env *env) {
    int seat;
    for (seat = 0; seat < env->num_agents && seat < 2; ++seat) {
        int player = env->num_agents >= 2 ? seat : env->policy_seat;
        if (env->actor_forced_flag[seat] != NULL)
            env->actor_forced_flag[seat][0] = (env->seat_cc[player] && !fice_env_decides(env, player)) ? 1.0f : 0.0f;
    }
}

void puf_step(Env *env) {
    int was_forced, player;
    if (env->reset_tab == NULL) {
        fice_env_step_core(env);
        env->reset_pending = 0;
        fice_env_publish_actor_forced(env);
        return;
    }
    was_forced = env->forced_left > 0;
    fice_env_step_core(env);
    if (was_forced) {
        /* Steps taken during burn-in pay nothing. This covers the step whose
         * result is the first free row. The terminal stays as the core set it. */
        for (player = 0; player < env->num_agents; ++player) env->agents[player].rewards[0] = 0.0f;
        if (env->reset_pending) {
            env->forced_left = 0;
            env->rs_actions = NULL;
            env->log.reset_bad += 1.0f;
        } else {
            env->forced_left--;
            if (env->forced_left == 0) fice_env_burnin_done(env);
        }
    }
    if (env->reset_pending) {
        env->reset_pending = 0;
        /* The post-train ladder sets one_episode and stops when log.n
         * reaches 1. Restoring another episode there replays into a step
         * that no longer advances, and the buffer threads spin. */
        if (!(env->one_episode && env->log.n >= 1.0f))
            (void)fice_env_restore(env);
    }
    fice_env_publish_forced(env);
    fice_env_publish_actor_forced(env);
}

void puf_render(Env *env) { (void)env; /* The F4 bridge provides rendering. */ }
void puf_close(Env *env) {
    if (env->frozen_search != NULL && fice_frozen_ops.free_search != NULL)
        fice_frozen_ops.free_search(env->frozen_search);
    env->frozen_search = NULL;
    free(env->frozen_stats);
    env->frozen_stats = NULL;
    free(env->proj_scratch);
    env->proj_scratch = NULL;
}
