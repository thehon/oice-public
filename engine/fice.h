#ifndef FICE_H
#define FICE_H

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#define FICE_NUM_ACTIONS 56
#define FICE_NUM_ISSUABLE 42
/* Task 16.1b. The action head: the 42 motion-backed actions, then four hold
 * actions (a key held on all four frames of a decision, no new motion). A mask,
 * a probability row or a decoder output indexed by action index is this wide.
 * FICE_NUM_ISSUABLE stays the width of the motion table and of the observation's
 * v4 and v5 macro and legality blocks. */
#define FICE_NUM_HOLDS 4
#define FICE_NUM_MACROS (FICE_NUM_ISSUABLE + FICE_NUM_HOLDS)
enum { FICE_HOLD_BACK = FICE_NUM_ISSUABLE, FICE_HOLD_DOWN_BACK, FICE_HOLD_FORWARD, FICE_HOLD_DOWN };
#define FICE_OBS_V2_SIZE 210
#define FICE_OBS_V3_SIZE 264
/* Task 8.6. Twelve keys times seven bits, three macros times the issuable
 * width, and the legality mask. 264 + 84 + 126 + 42. */
#define FICE_OBS_HIST_KEYS 12
#define FICE_OBS_HIST_MACROS 3
#define FICE_OBS_V4_SIZE 516
/* Task 9.1a. The v2 block of the frame projected `delay` steps from the
 * delayed view, then valid, then delay/16. 516 + 210 + 1 + 1. */
#define FICE_OBS_PROJ 516
#define FICE_OBS_PROJ_VALID 726
#define FICE_OBS_PROJ_DELAY 727
#define FICE_OBS_V5_SIZE 728
/* Task 16.1b. Observation v6 is v5 plus 56 floats at the end: the command
 * table's compressed lever list (4 one-hots of 9 and 4 ages), the macro
 * history's extension to the four holds, and the holds' legality. Old
 * policies read a prefix of the row. */
#define FICE_OBS_V6_LEVER 728
#define FICE_OBS_V6_LEVER_W 40
#define FICE_OBS_V6_MACRO 768
#define FICE_OBS_V6_LEGAL 780
#define FICE_OBS_SIZE 784
/* Task 16.1c. Observation v7 is v4 (entries 0 to 515) plus the same 56-float block as v6,
 * written at 516 instead of 728: no projected-present tail, so search supports it. */
#define FICE_OBS_BLOCK_W 56
#define FICE_OBS_V7_BLOCK FICE_OBS_V4_SIZE
#define FICE_OBS_V7_SIZE (FICE_OBS_V4_SIZE + FICE_OBS_BLOCK_W)
/* Task 16.10a. Observation v8 is v3 (entries 0 to 263) plus a 16-float opponent-reading block at 264:
 * how our last committed attacks (STAND_D_DB_BB, STAND_F_D_DFB, the pokes) have gone this game. It is
 * running state (FiceRead below), fed only the delayed frames. v8 has no key or macro history. */
#define FICE_OBS_READ_W 16
#define FICE_OBS_V8_BLOCK FICE_OBS_V3_SIZE
#define FICE_OBS_V8_SIZE (FICE_OBS_V3_SIZE + FICE_OBS_READ_W)
/* Task 18.2a. Observation v9 (752) is v3 (entries 0 to 263) plus the delay-complete block: the last 20 emitted own
 * keys, the last 5 issued own macros, the compressed lever list, three older delayed snapshots, the live control flag
 * and the cc queue remainder. It fits the existing 784-float buffer. See OBS_SPEC.md. */
#define FICE_OBS_V9_KEYS 20
#define FICE_OBS_V9_MACROS 5
#define FICE_OBS_V9_KEY FICE_OBS_V3_SIZE
#define FICE_OBS_V9_MACRO (FICE_OBS_V9_KEY + FICE_OBS_V9_KEYS * 7)
#define FICE_OBS_V9_LEVER (FICE_OBS_V9_MACRO + FICE_OBS_V9_MACROS * FICE_NUM_ISSUABLE)
#define FICE_OBS_V9_SNAP (FICE_OBS_V9_LEVER + FICE_OBS_V6_LEVER_W)
#define FICE_SNAP_W 32
#define FICE_SNAP_COUNT 3
#define FICE_SNAP_STRIDE 4
#define FICE_SNAP_RING (FICE_SNAP_COUNT * FICE_SNAP_STRIDE + 1)
#define FICE_OBS_V9_LIVE (FICE_OBS_V9_SNAP + FICE_SNAP_COUNT * FICE_SNAP_W)
#define FICE_OBS_V9_QUEUE (FICE_OBS_V9_LIVE + 1)
#define FICE_OBS_V9_SIZE 752   /* FICE_OBS_V9_QUEUE + 1, checked in fice_obs.c */
/* Training-only, never part of an actor row: the live undelayed v2 block with the walls and floor, and a compact
 * live-state target for the auxiliary head. */
#define FICE_PRIV_SIZE 213
#define FICE_AUX_SIZE 32
#define FICE_WIRE_VERSION 1
#define FICE_ABI_VERSION 2
/* Task 8.4. An mlp sidecar records this. The wire ABI above stays 2:
 * no C struct changed. A loader from before this task requires the
 * sidecar abi to equal FICE_ABI_VERSION, so it refuses an mlp file. */
#define FICE_ABI_MLP (FICE_ABI_VERSION + 1)
/* Task 16.1b. A checkpoint with a 46-wide action head records this (or
 * FICE_ABI_HOLD_MLP with the mlp encoder), so a loader from before this task,
 * which requires the sidecar abi to be FICE_ABI_VERSION or FICE_ABI_MLP, refuses
 * it instead of reading a shifted decoder. A 42-wide file keeps its old abi. */
#define FICE_ABI_HOLD (FICE_ABI_VERSION + 2)
#define FICE_ABI_HOLD_MLP (FICE_ABI_VERSION + 3)
/* Task 18.2c2. arch "resmlp": the residual-MLP actor of eval/research/18.2/DESIGN_RESMLP.md. Every loader from
 * before it checks the
 * abi against 2, 3, 4 or 5 and refuses 6. */
#define FICE_ABI_RESMLP (FICE_ABI_VERSION + 4)
/* OBS_SPEC.md's own "version: N" line. A checkpoint sidecar (F6 D7) is only
 * valid for the version it was trained against; this is the one place code
 * checks it instead of only the doc saying so. */
#define FICE_OBS_SPEC_VERSION 9
/* OBS_SPEC.md. Entries 0-263 are observation v3. 264-515 are the pending
 * inputs and the legality mask. None of that tail is in the wire record. */
enum {
    FICE_OBS_EMPTY = 209,
    FICE_OBS_FORWARD_WALL = 210,
    FICE_OBS_BACK_WALL = 211,
    FICE_OBS_FLOOR = 212,
    FICE_OBS_CTRL_VALID = 213,
    FICE_OBS_CTRL_PHASE = 214,
    FICE_OBS_CTRL_MACRO = 215,
    FICE_OBS_CTRL_KEY = 257,
    FICE_OBS_HIST_KEY = 264,
    FICE_OBS_HIST_MACRO = 348,
    FICE_OBS_LEGAL = 474
};
#define FICE_INPUT_LIMIT 30
#define FICE_MAX_PROJECTILES 32
#define FICE_DELAY 14
/* F7 Task 5: the delay-ring's *capacity*, separate from FICE_DELAY (the
 * engine-faithful default, and fice_delayed_view's fixed lookback -- that
 * one stays 14 and does not grow). Only the ring needs to grow, for the
 * delay ablation's 20-frame point (PHASE6.md Task 8 / PHASE7.md Task 11):
 * FICE_DELAY=14 was doing double duty as both the default delay and the
 * ring's capacity, so a configured delay above 14 wrapped into frames it
 * hadn't actually retained instead of failing loudly. */
#define FICE_DELAY_MAX 20
#define FICE_STAGE_W 960
#define FICE_STAGE_H 640
/* engine/BOTS.md documents both. FICE_RANGE_CLOSE ~= STAND_A/STAND_FA's attack
 * hit area reach (Motion.csv attack.hitAreaRight is 245-270 for ZEN's basic
 * grounded normals): a bot at this centre distance can throw a basic attack
 * rather than needing to close in further. FICE_CORNER_MARGIN is how near a
 * stage edge counts as "cornered" for the time_cornered metric (F5 Task 3). */
#define FICE_RANGE_CLOSE 250
/* F6 Task 2: the outer edge of the band FICE_BOT_ZONE (rung 7) holds.
 * ZEN's STAND_FB -- the longest-reaching grounded normal that isn't a
 * dedicated projectile -- has attack.hitAreaRight 350 (Motion.csv), the
 * same row-reading FICE_RANGE_CLOSE used for STAND_A/STAND_FA's 245/270. */
#define FICE_RANGE_FAR 350
#define FICE_CORNER_MARGIN 100

typedef enum { FICE_S_STAND, FICE_S_CROUCH, FICE_S_AIR, FICE_S_DOWN } FiceState;
typedef enum {
    FICE_A_NEUTRAL, FICE_A_STAND, FICE_A_FORWARD_WALK, FICE_A_DASH,
    FICE_A_BACK_STEP, FICE_A_CROUCH, FICE_A_JUMP, FICE_A_FOR_JUMP,
    FICE_A_BACK_JUMP, FICE_A_AIR, FICE_A_STAND_GUARD, FICE_A_CROUCH_GUARD,
    FICE_A_AIR_GUARD, FICE_A_STAND_GUARD_RECOV, FICE_A_CROUCH_GUARD_RECOV,
    FICE_A_AIR_GUARD_RECOV, FICE_A_STAND_RECOV, FICE_A_CROUCH_RECOV,
    FICE_A_AIR_RECOV, FICE_A_CHANGE_DOWN, FICE_A_DOWN, FICE_A_RISE,
    FICE_A_LANDING, FICE_A_THROW_A, FICE_A_THROW_B, FICE_A_THROW_HIT,
    FICE_A_THROW_SUFFER, FICE_A_STAND_A, FICE_A_STAND_B, FICE_A_CROUCH_A,
    FICE_A_CROUCH_B, FICE_A_AIR_A, FICE_A_AIR_B, FICE_A_AIR_DA,
    FICE_A_AIR_DB, FICE_A_STAND_FA, FICE_A_STAND_FB, FICE_A_CROUCH_FA,
    FICE_A_CROUCH_FB, FICE_A_AIR_FA, FICE_A_AIR_FB, FICE_A_AIR_UA,
    FICE_A_AIR_UB, FICE_A_STAND_D_DF_FA, FICE_A_STAND_D_DF_FB,
    FICE_A_STAND_F_D_DFA, FICE_A_STAND_F_D_DFB, FICE_A_STAND_D_DB_BA,
    FICE_A_STAND_D_DB_BB, FICE_A_AIR_D_DF_FA, FICE_A_AIR_D_DF_FB,
    FICE_A_AIR_F_D_DFA, FICE_A_AIR_F_D_DFB, FICE_A_AIR_D_DB_BA,
    FICE_A_AIR_D_DB_BB, FICE_A_STAND_D_DF_FC
} FiceAction;

extern const char fice_action_names[FICE_NUM_ACTIONS][24];
extern const char fice_state_names[4][8];

enum { FICE_KEY_A = 1, FICE_KEY_B = 2, FICE_KEY_C = 4, FICE_KEY_U = 8,
       FICE_KEY_D = 16, FICE_KEY_L = 32, FICE_KEY_R = 64 };
typedef uint8_t FiceKey;
typedef struct { int32_t left, right, top, bottom; } FiceHitArea;

typedef struct {
    char name[32];
    int32_t frame_number, speed_x, speed_y;
    FiceHitArea hit_area;
    FiceState state;
    FiceHitArea attack_hit_area;
    int32_t attack_speed_x, attack_speed_y, attack_start_up, attack_active;
    int32_t attack_hit_damage, attack_guard_damage, attack_start_add_energy;
    int32_t attack_hit_add_energy, attack_guard_add_energy, attack_give_energy;
    int32_t attack_impact_x, attack_impact_y, attack_give_guard_recov, attack_type;
    bool attack_down_prop;
    int32_t cancel_able_frame, cancel_able_motion_level, motion_level;
    bool control, landing_flag;
} FiceMotion;

typedef struct {
    char name[16];
    int32_t graphic_size_x, graphic_size_y, graphic_adjust_x, graphic_adjust_initial_x[2];
    FiceMotion motions[FICE_NUM_ACTIONS];
} FiceCharData;

typedef struct {
    FiceHitArea setting_hit_area, current_hit_area;
    int32_t setting_speed_x, setting_speed_y, speed_x, speed_y;
    int32_t start_up, active, current_frame, observer_slot;
    int32_t hit_damage, guard_damage, start_add_energy, hit_add_energy;
    int32_t guard_add_energy, give_energy, impact_x, impact_y, give_guard_recov, attack_type;
    bool down_prop, player_number;
} FiceAttack;

typedef struct {
    const FiceCharData *data;
    bool player_number;
    int32_t hp, energy, x, y, speed_x, speed_y, remaining_frame;
    int32_t hit_count, last_hit_frame;
    FiceState state;
    FiceAction action;
    bool front, control, hit_confirm, has_attack;
    FiceAttack attack;
} FiceFighter;

typedef struct {
    FiceFighter f[2];
    FiceAttack proj[FICE_MAX_PROJECTILES];
    /* CharacterData has three projectile slots per fighter.  These are
       separate from the live global deque and are copied into delay frames. */
    FiceAttack observer_proj[2][3];
    bool observer_proj_present[2][3];
    /* Character.isProjectileLive controls slot updates.  Attack.isLive is
       captured when the slot's source attack is created and is logged below. */
    bool observer_proj_updates[2][3];
    bool observer_proj_live[2][3];
    bool observer_proj_hit[2][3];
    int32_t n_proj, frame, round, round_frames;
    bool empty;
} FiceFrame;

typedef struct { int32_t max_hp[2], max_energy[2], round_frames, rounds; } FiceConfig;
typedef enum { FICE_RUNNING, FICE_ROUND_END, FICE_GAME_END } FiceStatus;
typedef struct {
    FiceConfig cfg;
    FiceFrame s;
    FiceKey hist[FICE_INPUT_LIMIT][2];
    int32_t n_hist;
    FiceFrame delay_ring[FICE_DELAY_MAX + 1];  /* F7 Task 5: capacity, not the default delay. */
    FiceFrame empty_view;
    int32_t next_frame;
    /* True when a live projectile was dropped because the fixed C queue is full.
       Cleared when fice_start_round begins the next round. */
    bool projectile_overflow;
} FiceGame;

/* A dependency-free representation of the fields shared by FiceFrame and
 * pyftg's delayed CharacterData records.  The bridge owns conversion from its
 * protobuf objects to this structure. */
typedef struct {
    int32_t hp, energy, left, right, top, bottom;
    int32_t speed_x, speed_y, remaining_frame, hit_count;
    FiceState state;
    FiceAction action;
    bool front, control, hit_confirm;
    bool has_attack;
    FiceAttack attack;
    FiceAttack projectile[3];
    bool projectile_present[3];
} FiceProtoFighter;

typedef struct {
    FiceProtoFighter f[2];
    int32_t frame, round_frames;
    bool empty;
} FiceProtoView;

/* Local agent state. Not a field of FiceProtoView or the wire record: those
 * are observed game data. The observation describes the most recently
 * emitted key, not the macro the policy is about to choose. valid is false
 * until the first emission of the round. Layout is part of the ctypes
 * boundary (bridge/fice.py): key at 4, phase at 8, valid at 16, size 20. */
typedef struct {
    int action;
    FiceKey key;
    int phase;
    int action_repeat;
    bool valid;
} FiceCtrl;

/* Task 8.6. Local agent state, like FiceCtrl. Not on the wire.
 * keys[0] is the oldest retained emission; a short history occupies
 * keys[0 .. n_keys). The observation right-aligns it, so the newest key
 * is always the last of the twelve slots. macros[i] is an issuable index.
 * n_macros is 0..3. Padding in the observation is an all-zero one-hot,
 * which is not the neutral macro. Layout is part of the ctypes boundary
 * (bridge/fice.py): n_keys at 12, macros at 16, n_macros at 28, size 32. */
typedef struct {
    uint8_t keys[FICE_OBS_HIST_KEYS];
    int32_t n_keys;
    int32_t macros[FICE_OBS_HIST_MACROS];
    int32_t n_macros;
} FicePending;

int fice_load_char(const char *chars_dir, const char *name, FiceCharData *out, char *err, int errlen);
/* The character's super-move energy cost, read from Motion.csv. -1 if name is unknown. */
int fice_super_cost(const char *chars_dir, const char *name);
void fice_config_default(FiceConfig *cfg);
void fice_init(FiceGame *g, const FiceConfig *cfg, const FiceCharData *p1, const FiceCharData *p2);
void fice_reset_match(FiceGame *g);
void fice_start_round(FiceGame *g);
FiceStatus fice_step(FiceGame *g, FiceKey p1, FiceKey p2);
/* Returns state t-14 after a step.  During the first FICE_DELAY frames the
 * returned frame has empty=true; consumers must not dereference its fighter
 * data pointers. */
const FiceFrame *fice_delayed_view(const FiceGame *g);
FiceAction fice_command_table(const FiceGame *g, int player);
int fice_lever(FiceKey k, bool front);
int fice_macro(FiceAction a, bool front, FiceKey out[3]);
extern const FiceAction fice_issuable[FICE_NUM_ISSUABLE];
int fice_action_index(FiceAction a);
void fice_action_mask(const FiceFighter *f, unsigned char *mask);
void fice_action_mask_state(FiceState state, int energy, int super_cost, unsigned char *mask);
/* Mask used for an empty delayed view: legal grounded actions, no super. */
void fice_action_mask_empty(unsigned char *mask);
bool fice_empty_front(int player);
/* True while a fighter is in guard-recovery, i.e. the frame after a guarded
 * hit landed on them (fice_engine.c's is_guard() transitions here). Used by
 * F5 Task 3's attacks_into_block metric. */
bool fice_is_guard_recov(FiceAction action);
/* 14.4a. A fighter is committed in an attack or throw, hit-stun
 * (STAND/CROUCH/AIR_RECOV), guard recovery, or down (state DOWN, or
 * CHANGE_DOWN/DOWN/RISE). Anything else is actionable, including a walk,
 * a guard, and a landing. `control` is not the test. */
static inline int fice_fighter_committed(const FiceFighter *f) {
    FiceAction a;
    if (f == NULL) return 0;
    if (f->state == FICE_S_DOWN) return 1;
    a = f->action;
    if (a == FICE_A_STAND_RECOV || a == FICE_A_CROUCH_RECOV || a == FICE_A_AIR_RECOV) return 1;
    if (a == FICE_A_STAND_GUARD_RECOV || a == FICE_A_CROUCH_GUARD_RECOV
        || a == FICE_A_AIR_GUARD_RECOV) return 1;
    if (a == FICE_A_CHANGE_DOWN || a == FICE_A_DOWN || a == FICE_A_RISE) return 1;
    if ((int)a >= (int)FICE_A_THROW_A) return 1;
    return 0;
}
int fice_action_keys(int index, bool front, FiceKey out[3]);
/* Task 18.1a. CommandCenter-faithful expansion: the keys a seat feeds on consecutive frames for one
 * issued action, with no neutral padding. Returns the frame count (1 or 3) and clears the unused slots;
 * index 0 (NEUTRAL) is one frame of no keys (fice_action_keys returns 0 there). AIR_GUARD is the back key
 * alone (lever 4, as air_action tests), not fice_macro's lever 7. -1 outside 0..41 and out is left alone.
 * fice_macro, fice_action_keys and fice_command_table are unchanged. */
int fice_cc_keys(int index, bool front, FiceKey out[3]);
/* Task 16.1b. Four slots. Index 0 to 41 is fice_action_keys with slot 3 neutral
 * and returns its count; 42 to 45 is the hold key on all four slots and
 * returns 4. -1 outside 0 to 45. */
int fice_action_keys4(int index, bool front, FiceKey out[4]);
/* The key a hold action sends (index 42 to 45). back and forward follow `front`. */
FiceKey fice_hold_key(int index, bool front);
/* Legality of the four holds in a state: back in both states, the rest on the
 * ground. `enabled` 0 writes zeros. mask4 is FICE_NUM_HOLDS bytes. */
void fice_hold_mask(FiceState state, int enabled, unsigned char *mask4);
/* The 42-wide legacy mask, then the four holds. mask is FICE_NUM_MACROS bytes. */
void fice_action_mask_macros(FiceState state, int energy, int super_cost, int hold_enabled,
                             unsigned char *mask);
const char *fice_macro_name(int index);
/* PHASE8.md Task B1. Row 0 is the native space, row 1 the medium set,
 * row 2 the coarse set. 1 means the index is legal at that level. */
extern const unsigned char fice_gas_level[3][FICE_NUM_ISSUABLE];
/* 2 below gas_frames/2, 1 below gas_frames, else 0. gas_frames <= 0 is 0. */
int fice_gas_level_at(long frames, long gas_frames);
/* 0 when every level contains index 0 and the sets nest. On failure the
 * message names the level. puf_init aborts on that message. */
int fice_gas_check_table(const unsigned char table[3][FICE_NUM_ISSUABLE], char *err, int errlen);

/* Task 10.6a. Per-player, per-instance pressure-bot state. It contains only
 * the bot's own decisions and timers; opponent information stays in the
 * delayed FiceFrame. Ids 0-9 ignore it. Zero it with fice_bot_state_reset at
 * every round and episode reset. */
enum { FICE_PRESS_RECENT = 8 };
typedef struct {
    int recent[FICE_PRESS_RECENT];
    int n_recent;
    int decisions;
    int opener;             /* issuable index, -1 when none pending */
    int opener_at;
    int follow;             /* issuable index */
    int follow_at;
    int follow_done;
    int guard_until;
    int guard_streak;
    int jump_at;
    int jump_air_at;
    int jump_air_done;
    int jump_was_air;
    int throw_until;
    int busy_until;         /* reviewer 10.6: own committed motion ends */
    /* Task 10.7a. Keys this bot emitted, oldest first, 4 per decision. The
     * last FICE_DELAY are the forecast catch-up; the 30 before them are the
     * delayed history. */
    FiceKey own_keys[FICE_INPUT_LIMIT + FICE_DELAY_MAX];
    int n_own_keys;
} FiceBotState;

/* Frozen like OBS_SPEC.md/WIRE.md: BOTS.md documents each rung; add ids only
 * at the end. Weakest first. */
typedef enum {
    FICE_BOT_IDLE = 0,
    FICE_BOT_RANDOM,
    FICE_BOT_ATTACK,
    FICE_BOT_BLOCK,
    FICE_BOT_SPACING,
    FICE_BOT_FIREBALL,
    /* F6 Task 2: new ids, not edits -- rungs 0-5 are frozen (F5 D5). */
    FICE_BOT_PUNISH,
    FICE_BOT_ZONE,
    /* F7 Task 1, Appendix B: rungs 6-7's lowest_legal_strike replaced with
     * best_legal_strike (highest attack_hit_damage). D2: rungs 6/7 stay
     * exactly as they are -- wrong move selection and all -- every number
     * in BOTS.md/FINDINGS.md and three committed run manifests is stated
     * against them. */
    FICE_BOT_STRIKE,
    FICE_BOT_ZONE_HARD,
    /* Task 10.6a-c. tal-pressure-v1: 80 frozen parameter combinations,
     * appended in style order. The manifests map each id to its parameters.
     * Do not renumber. */
    FICE_BOT_PRESS_POKE_00,
    FICE_BOT_PRESS_POKE_01,
    FICE_BOT_PRESS_POKE_02,
    FICE_BOT_PRESS_POKE_03,
    FICE_BOT_PRESS_POKE_04,
    FICE_BOT_PRESS_POKE_05,
    FICE_BOT_PRESS_POKE_06,
    FICE_BOT_PRESS_POKE_07,
    FICE_BOT_PRESS_POKE_08,
    FICE_BOT_PRESS_POKE_09,
    FICE_BOT_PRESS_POKE_10,
    FICE_BOT_PRESS_POKE_11,
    FICE_BOT_PRESS_POKE_12,
    FICE_BOT_PRESS_POKE_13,
    FICE_BOT_PRESS_POKE_14,
    FICE_BOT_PRESS_POKE_15,
    FICE_BOT_PRESS_POKE_16,
    FICE_BOT_PRESS_POKE_17,
    FICE_BOT_PRESS_POKE_18,
    FICE_BOT_PRESS_POKE_19,
    FICE_BOT_PRESS_POKE_20,
    FICE_BOT_PRESS_POKE_21,
    FICE_BOT_PRESS_POKE_22,
    FICE_BOT_PRESS_POKE_23,
    FICE_BOT_PRESS_POKE_24,
    FICE_BOT_PRESS_POKE_25,
    FICE_BOT_PRESS_POKE_26,
    FICE_BOT_PRESS_POKE_27,
    FICE_BOT_PRESS_POKE_28,
    FICE_BOT_PRESS_POKE_29,
    FICE_BOT_PRESS_POKE_30,
    FICE_BOT_PRESS_POKE_31,
    FICE_BOT_PRESS_POKE_32,
    FICE_BOT_PRESS_POKE_33,
    FICE_BOT_PRESS_POKE_34,
    FICE_BOT_PRESS_POKE_35,
    FICE_BOT_PRESS_POKE_36,
    FICE_BOT_PRESS_POKE_37,
    FICE_BOT_PRESS_POKE_38,
    FICE_BOT_PRESS_POKE_39,
    FICE_BOT_PRESS_POKE_40,
    FICE_BOT_PRESS_POKE_41,
    FICE_BOT_PRESS_POKE_42,
    FICE_BOT_PRESS_POKE_43,
    FICE_BOT_PRESS_POKE_44,
    FICE_BOT_PRESS_POKE_45,
    FICE_BOT_PRESS_POKE_46,
    FICE_BOT_PRESS_POKE_47,

    FICE_BOT_PRESS_JUMP_00,
    FICE_BOT_PRESS_JUMP_01,
    FICE_BOT_PRESS_JUMP_02,
    FICE_BOT_PRESS_JUMP_03,
    FICE_BOT_PRESS_JUMP_04,
    FICE_BOT_PRESS_JUMP_05,
    FICE_BOT_PRESS_JUMP_06,
    FICE_BOT_PRESS_JUMP_07,
    FICE_BOT_PRESS_JUMP_08,
    FICE_BOT_PRESS_JUMP_09,
    FICE_BOT_PRESS_JUMP_10,
    FICE_BOT_PRESS_JUMP_11,
    FICE_BOT_PRESS_JUMP_12,
    FICE_BOT_PRESS_JUMP_13,
    FICE_BOT_PRESS_JUMP_14,
    FICE_BOT_PRESS_JUMP_15,

    FICE_BOT_PRESS_WHIFF_00,
    FICE_BOT_PRESS_WHIFF_01,
    FICE_BOT_PRESS_WHIFF_02,
    FICE_BOT_PRESS_WHIFF_03,
    FICE_BOT_PRESS_WHIFF_04,
    FICE_BOT_PRESS_WHIFF_05,
    FICE_BOT_PRESS_WHIFF_06,
    FICE_BOT_PRESS_WHIFF_07,

    FICE_BOT_PRESS_THROW_00,
    FICE_BOT_PRESS_THROW_01,
    FICE_BOT_PRESS_THROW_02,
    FICE_BOT_PRESS_THROW_03,
    FICE_BOT_PRESS_THROW_04,
    FICE_BOT_PRESS_THROW_05,
    FICE_BOT_PRESS_THROW_06,
    FICE_BOT_PRESS_THROW_07,
    /* Task 10.7a. Forecast ids: the same v2 poke/jump grids, reading the
     * projected present frame. */
    FICE_BOT_PRESS_FPOKE_00,
    FICE_BOT_PRESS_FPOKE_01,
    FICE_BOT_PRESS_FPOKE_02,
    FICE_BOT_PRESS_FPOKE_03,
    FICE_BOT_PRESS_FPOKE_04,
    FICE_BOT_PRESS_FPOKE_05,
    FICE_BOT_PRESS_FPOKE_06,
    FICE_BOT_PRESS_FPOKE_07,
    FICE_BOT_PRESS_FPOKE_08,
    FICE_BOT_PRESS_FPOKE_09,
    FICE_BOT_PRESS_FPOKE_10,
    FICE_BOT_PRESS_FPOKE_11,
    FICE_BOT_PRESS_FPOKE_12,
    FICE_BOT_PRESS_FPOKE_13,
    FICE_BOT_PRESS_FPOKE_14,
    FICE_BOT_PRESS_FPOKE_15,
    FICE_BOT_PRESS_FPOKE_16,
    FICE_BOT_PRESS_FPOKE_17,
    FICE_BOT_PRESS_FPOKE_18,
    FICE_BOT_PRESS_FPOKE_19,
    FICE_BOT_PRESS_FPOKE_20,
    FICE_BOT_PRESS_FPOKE_21,
    FICE_BOT_PRESS_FPOKE_22,
    FICE_BOT_PRESS_FPOKE_23,
    FICE_BOT_PRESS_FPOKE_24,
    FICE_BOT_PRESS_FPOKE_25,
    FICE_BOT_PRESS_FPOKE_26,
    FICE_BOT_PRESS_FPOKE_27,
    FICE_BOT_PRESS_FPOKE_28,
    FICE_BOT_PRESS_FPOKE_29,
    FICE_BOT_PRESS_FPOKE_30,
    FICE_BOT_PRESS_FPOKE_31,
    FICE_BOT_PRESS_FPOKE_32,
    FICE_BOT_PRESS_FPOKE_33,
    FICE_BOT_PRESS_FPOKE_34,
    FICE_BOT_PRESS_FPOKE_35,
    FICE_BOT_PRESS_FPOKE_36,
    FICE_BOT_PRESS_FPOKE_37,
    FICE_BOT_PRESS_FPOKE_38,
    FICE_BOT_PRESS_FPOKE_39,
    FICE_BOT_PRESS_FPOKE_40,
    FICE_BOT_PRESS_FPOKE_41,
    FICE_BOT_PRESS_FPOKE_42,
    FICE_BOT_PRESS_FPOKE_43,
    FICE_BOT_PRESS_FPOKE_44,
    FICE_BOT_PRESS_FPOKE_45,
    FICE_BOT_PRESS_FPOKE_46,
    FICE_BOT_PRESS_FPOKE_47,

    FICE_BOT_PRESS_FJUMP_00,
    FICE_BOT_PRESS_FJUMP_01,
    FICE_BOT_PRESS_FJUMP_02,
    FICE_BOT_PRESS_FJUMP_03,
    FICE_BOT_PRESS_FJUMP_04,
    FICE_BOT_PRESS_FJUMP_05,
    FICE_BOT_PRESS_FJUMP_06,
    FICE_BOT_PRESS_FJUMP_07,
    FICE_BOT_PRESS_FJUMP_08,
    FICE_BOT_PRESS_FJUMP_09,
    FICE_BOT_PRESS_FJUMP_10,
    FICE_BOT_PRESS_FJUMP_11,
    FICE_BOT_PRESS_FJUMP_12,
    FICE_BOT_PRESS_FJUMP_13,
    FICE_BOT_PRESS_FJUMP_14,
    FICE_BOT_PRESS_FJUMP_15,

    /* Task 18.3a. Six tactical bots written for the cc cadence. Their timers are in delayed-view frames, not in
     * decisions,
     * so they play the same at the 4-frame clock and at CommandCenter's 1 to 3 frames. Ids 154 to 159. */
    FICE_BOT_CC_GUARD_PUNISH,
    FICE_BOT_CC_POKE_CONFIRM,
    FICE_BOT_CC_JUMPER,
    FICE_BOT_CC_ZONER,
    FICE_BOT_CC_RUSHDOWN,
    FICE_BOT_CC_SUPER_TRAP,
    FICE_NUM_BOTS
} FiceBotId;

/* Numeric range helpers for the pressure family. These are macros, not enum
 * entries, so tools/eval.py's FiceBotId count stays the number of bot ids. */
#define FICE_BOT_PRESS_POKE_LAST (FICE_BOT_PRESS_POKE_00 + 47)
#define FICE_BOT_PRESS_JUMP_LAST (FICE_BOT_PRESS_JUMP_00 + 15)
#define FICE_BOT_PRESS_WHIFF_LAST (FICE_BOT_PRESS_WHIFF_00 + 7)
#define FICE_BOT_PRESS_THROW_LAST (FICE_BOT_PRESS_THROW_00 + 7)
#define FICE_BOT_PRESS_COUNT 80
#define FICE_BOT_PRESS_FPOKE_LAST (FICE_BOT_PRESS_FPOKE_00 + 47)
#define FICE_BOT_PRESS_FJUMP_LAST (FICE_BOT_PRESS_FJUMP_00 + 15)
#define FICE_BOT_FORECAST_COUNT 64

/* Every fice_bot_* function reads only the delayed view, respects the mask,
 * and is a deterministic function of *rng (advanced in place, no rand()). */
int fice_bot_idle(const FiceFrame *view, int player, const unsigned char *mask, unsigned int *rng);
int fice_bot_random(const FiceFrame *view, int player, const unsigned char *mask, unsigned int *rng);
int fice_bot_attack(const FiceFrame *view, int player, const unsigned char *mask, unsigned int *rng);
int fice_bot_block(const FiceFrame *view, int player, const unsigned char *mask, unsigned int *rng);
int fice_bot_spacing(const FiceFrame *view, int player, const unsigned char *mask, unsigned int *rng);
int fice_bot_fireball(const FiceFrame *view, int player, const unsigned char *mask, unsigned int *rng);
int fice_bot_punish(const FiceFrame *view, int player, const unsigned char *mask, unsigned int *rng);
int fice_bot_zone(const FiceFrame *view, int player, const unsigned char *mask, unsigned int *rng);
int fice_bot_strike(const FiceFrame *view, int player, const unsigned char *mask, unsigned int *rng);
int fice_bot_zone_hard(const FiceFrame *view, int player, const unsigned char *mask, unsigned int *rng);
/* Dispatches on a FiceBotId. Returns -1 for an id >= FICE_NUM_BOTS rather
 * than asserting, so a caller can reject an unknown id with a clear message. */
int fice_bot_act(int bot_id, const FiceFrame *view, int player, const unsigned char *mask, unsigned int *rng);
/* Task 10.6a. State-aware dispatch. Ids 0-9 ignore `state` and consume `rng`
 * exactly as fice_bot_act does; pressure ids require a state. */
int fice_bot_act_state(int bot_id, const FiceFrame *view, int player,
                       const unsigned char *mask, unsigned int *rng,
                       FiceBotState *state);
void fice_bot_state_reset(FiceBotState *state);

void fice_log_begin(FILE *f, const FiceGame *g);
void fice_log_frame(FILE *f, const FiceGame *g, FiceKey p1, FiceKey p2, bool first_in_round);
void fice_log_next_round(FILE *f);
void fice_log_end(FILE *f);
int fice_obs_size(void);
int fice_obs_spec_version(void);
/* Task 8.6b. 2 is FICE_OBS_V2_SIZE, 3 is 264, 4 is FICE_OBS_V4_SIZE.
 * Task 9.1a. 5 is FICE_OBS_V5_SIZE. Task 16.1b. 6 is FICE_OBS_SIZE. Task 16.1c. 7 is
 * FICE_OBS_V7_SIZE. Anything else is -1. 2, 3 and 4 stay
 * prefixes. The trainer's row is 3 or 4 until spec 5 is wired; 2 is
 * only a reader. */
int fice_obs_width(int spec);
/* Task 16.10a. The opponent-reading tracker, one per seat, game-scoped. Update it once per delayed frame, in
 * order, with that frame and nothing fresher. Classes: 0 STAND_D_DB_BB, 1 STAND_F_D_DFB, 2 CROUCH_A or
 * STAND_B. Outcomes, decided on the first frame our action leaves the class (first match): interrupted
 * (hit-stun or THROW_SUFFER), blocked, landed, whiffed. Shares are stored in the order interrupted, landed,
 * blocked, whiffed. */
typedef struct {
    int32_t prev_frame;      /* -1: none yet this round */
    int32_t prev_opp_action; /* -1: none */
    int32_t pend_class;      /* -1: no start in flight */
    int32_t pend_opp_hp;
    int32_t saw_guard, saw_drop;
    int32_t n[3];
    float share[3][4];
    int32_t gaps;            /* frames skipped inside a round (real time only) */
} FiceRead;
void fice_read_reset(FiceRead *r);
void fice_read_update_raw(FiceRead *r, bool empty, int32_t frame, FiceAction self_action,
                          FiceAction opp_action, int32_t opp_hp);
void fice_read_update(FiceRead *r, const FiceFrame *view, int self);
void fice_read_update_proto(FiceRead *r, const FiceProtoView *view, int self);
/* Writes FICE_OBS_READ_W floats. */
void fice_read_fill(const FiceRead *r, float *block);
/* Task 16.1b. Writes entries 728 to 783 of a v6 row; see fice_obs.c. keys is
 * oldest first, the keys applied before this frame. Task 16.1c: fice_obs_fill_v7 writes the same
 * block at entries 516 to 571 of a v7 row; fice_obs_fill_block writes it at `block`. */
void fice_obs_fill_v6(float *row, const FiceKey *keys, int n_keys, bool front, FiceState state,
                      const FicePending *pending);
void fice_obs_fill_v7(float *row, const FiceKey *keys, int n_keys, bool front, FiceState state,
                      const FicePending *pending);
void fice_obs_fill_block(float *block, const FiceKey *keys, int n_keys, bool front, FiceState state,
                         const FicePending *pending);
/* Task 18.2a. The delayed-snapshot tracker behind observation v9, one per seat, round-scoped: reset it at every
 * round start. Feed it each delayed view once, in order; a view that is empty is skipped, and a frame number seen
 * again overwrites its slot. frame[i] is the number held in slot i (-1 when none), vec[i] its 32 features. */
typedef struct {
    int32_t frame[FICE_SNAP_RING];
    float vec[FICE_SNAP_RING][FICE_SNAP_W];
} FiceSnap;
void fice_snap_reset(FiceSnap *s);
void fice_snap_update_proto(FiceSnap *s, const FiceProtoView *view, int self);
/* Writes entries 264 to 751 of a v9 row (the caller has written 0 to 263, the v3 block). keys is the agent's own
 * applied keys oldest first (the last 20 are used), macros its issued macros oldest first (the last 5), live_control
 * the value of entry 750 (the caller applies use_live_control), queue_rem the keys still queued for this seat (0 to 2).
 * The view is the delayed view the v3 block was built from. */
void fice_obs_fill_v9(float *row, const FiceProtoView *view, int self, const FiceKey *keys, int n_keys,
                      const int32_t *macros, int n_macros, const FiceSnap *snap, float live_control, int queue_rem);
/* The proto view of a FiceFrame, the form fice_obs_from_frame_pending builds its row from. */
void fice_proto_from_frame(const FiceFrame *view, FiceProtoView *out);
/* Training only. The live undelayed v2 block with the walls and floor (213), and a 32-float live-state target.
 * Both read g->s, which at observation time is the state before the next action is applied. */
void fice_obs_priv(const FiceGame *g, int seat, float out[FICE_PRIV_SIZE]);
void fice_obs_aux_target(const FiceGame *g, int seat, float out[FICE_AUX_SIZE]);
void fice_obs_from_frame(const FiceFrame *view, int self, float *out);
void fice_obs_from_frame_ctrl(const FiceFrame *view, int self, const FiceCtrl *ctrl, float *out);
void fice_obs_from_frame_pending(const FiceFrame *view, int self, const FiceCtrl *ctrl,
                                 const FicePending *pending, float *out);
void fice_obs_from_proto(const FiceProtoView *view, int self, float *out);
void fice_obs_from_proto_ctrl(const FiceProtoView *view, int self, const FiceCtrl *ctrl, float *out);
/* super_cost is the character's super energy cost. The thin proto and wire
 * wrappers pass 150, which is ZEN, GARNET and NEZ. A frame observation reads
 * the loaded motion instead. pending NULL writes a zero history. */
void fice_obs_from_proto_pending(const FiceProtoView *view, int self, const FiceCtrl *ctrl,
                                 const FicePending *pending, int super_cost, float *out);
int fice_wire_size(void);
int fice_obs_from_wire(const void *buf, int len, int self, float *out);
int fice_obs_from_wire_ctrl(const void *buf, int len, int self, const FiceCtrl *ctrl, float *out);
int fice_obs_from_wire_pending(const void *buf, int len, int self, const FiceCtrl *ctrl,
                               const FicePending *pending, int super_cost, float *out);
int fice_mask_from_wire_cost(const void *buf, int len, int player, int super_cost, unsigned char *mask);
int fice_abi_version(void);

/* Task 8.10a. Rebuild an estimate of the present in a game fice_init has
 * already prepared. `at` is the engine state at t - delay. Its character
 * pointers are ignored and replaced with g's. `own_hist` is the searching
 * seat's hist column at that state, length n_hist. Opponent fill rule, the
 * same as Task 8.9: a NULL opp_hist stores key 0 in the other column, so a
 * command already in progress at `at` is dropped. There is no latched macro
 * at this layer; fice_step consumes the catch-up keys directly.
 * `ring` prefills delay_ring[frame % (FICE_DELAY_MAX + 1)] from frames the
 * agent has received. Empty frames and negative frame numbers are skipped.
 * `ring` must not point into g. `at` is copied first, so it may be g->s.
 * Then `delay` calls to fice_step run. own_keys[i] is seat's key on catch-up
 * step i, opp_keys[i] the other
 * seat's. delay and n_ring above 256 are rejected, as is n_hist above
 * FICE_INPUT_LIMIT.
 * Returns 0 when every step is FICE_RUNNING, 1 when a step ends the round
 * or the match (later keys are not applied, and fice_start_round is not
 * called), and -1 on a bad argument. On -1, g is unchanged. */
int fice_state_from_frame(FiceGame *g, int seat, const FiceFrame *at, int delay,
                          const FiceKey *own_hist, int n_hist, const FiceKey *opp_hist,
                          const FiceFrame *ring, int n_ring,
                          const FiceKey *own_keys, const FiceKey *opp_keys);
/* Task 8.10a. The same rebuild from WIRE.md records. present is one record.
 * ring is n_ring records packed back to back, each fice_wire_size() bytes.
 * A wire is not a FiceFrame. x and y are recovered from the body hitbox and
 * that action's motion. last_hit_frame is 0. round is 1, because the wire
 * has no round counter. An in-progress body attack's guard damage, impact
 * and setting hitbox come from the current hitbox and that action's motion.
 * The live projectile deque is rebuilt from the three observer slots, in
 * slot order, each rewound by one update. The slot the wire shows is one
 * frame ahead of the projectile that can hit, because
 * update_observer_projectiles runs after that deque update. Hist is not
 * in the wire; the caller still passes it. An empty present returns -1.
 * Empty ring records are skipped. */
int fice_state_from_wire(FiceGame *g, int seat, const void *present, int present_len,
                         int delay, const FiceKey *own_hist, int n_hist, const FiceKey *opp_hist,
                         const void *ring, int n_ring,
                         const FiceKey *own_keys, const FiceKey *opp_keys);
/* Task 8.10a2. The bridge packer, for a simulator frame. The record is
 * WIRE.md: both fighters, in order, not a seat-relative view. seat must
 * be 0 or 1 and does not change the bytes. Returns 0, or -1 on a bad
 * argument. Internal to libfice.a; libfice.so does not export it. */
int fice_wire_from_frame(const FiceFrame *frame, int seat, void *buf, int len);

/* Task 9.1a. Writes out[0..211]: the v2 block of the frame projected
 * `delay` steps from `at`, then valid, then delay/16 (floating
 * division). Scratch must be fice_init'd. Reads nothing but its
 * arguments. The opponent is neutral: opp_hist is NULL and every
 * catch-up key on the other seat is 0. Valid is 0, and the block is
 * zeros, when `at` is NULL or empty, or when the catch-up returns
 * anything but 0. */
void fice_obs_project(FiceGame *scratch, const FiceFrame *at, int self,
                      int delay, const FiceKey *own_hist, int n_hist,
                      const FiceKey *own_keys, float *out);
/* Task 10.7a. The same rebuild as fice_obs_project, returning the projected
 * present frame instead of its v2 observation block. fice_obs_project calls
 * this, so the bot forecast and the observation forecast cannot drift.
 * Returns 0 (including an empty out when at is empty/NULL) or -1 on a bad
 * argument or a failed rebuild. */
int fice_project_present(FiceGame *scratch, const FiceFrame *at, int self,
                         int delay, const FiceKey *own_hist, int n_hist,
                         const FiceKey *own_keys, FiceFrame *out);

/* Task 9.1d. The bridge's projection. State lives in the object; there
 * is no process-global game. fice_proj_load is what fice_init's character
 * data: the wire does not name the fighters, and x/y recovery needs them.
 * fice_proj_obs writes 212 floats, the same layout as fice_obs_project.
 * own_keys is the emitted ring, oldest first. The last `delay` keys are
 * the catch-up and the 30 before those are own_hist. Returns 0, or -1
 * on a bad argument or a wire the decoder rejects. An empty wire is
 * valid 0, not an error. */
typedef struct FiceProj FiceProj;
FiceProj *fice_proj_new(void);
void fice_proj_free(FiceProj *proj);
int fice_proj_load(FiceProj *proj, const char *chars_dir, const char *c1, const char *c2);
int fice_proj_obs(FiceProj *proj, const void *wire, int len, int self,
                  const FiceKey *own_keys, int n_own, int delay, float *out);
/* Task 9.1e. The body of fice_proj_obs, on a caller-owned scratch that
 * is already fice_init'd. Training packs the delayed frame with
 * fice_wire_from_frame and calls this, so the env and the bridge share
 * one projection. Not exported from libfice.so. Returns 0, or -1 on a
 * bad argument or a wire the decoder rejects. An empty wire is valid
 * 0, not an error. own_keys is oldest first: the last `delay` keys are
 * the catch-up and the 30 before those are own_hist. */
int fice_obs_project_wire(FiceGame *scratch, const void *wire, int len, int self,
                          const FiceKey *own_keys, int n_own, int delay, float *out);

#endif
