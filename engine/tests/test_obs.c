#include "../fice.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

static void fixture(FiceProtoView *view) {
    memset(view, 0, sizeof(*view));
    view->round_frames = 3600;
    view->frame = 17;
    view->f[0].hp = 400;
    view->f[0].energy = 100;
    view->f[0].left = 100;
    view->f[0].right = 140;
    view->f[0].top = 500;
    view->f[0].bottom = 600;
    view->f[0].front = true;
    view->f[0].state = FICE_S_STAND;
    view->f[0].action = FICE_A_STAND;
    view->f[1].hp = 400;
    view->f[1].energy = 100;
    view->f[1].left = 700;
    view->f[1].right = 740;
    view->f[1].top = 500;
    view->f[1].bottom = 600;
    view->f[1].front = false;
    view->f[1].state = FICE_S_STAND;
    view->f[1].action = FICE_A_STAND;
}

static void test_empty(void) {
    FiceProtoView view;
    float observation[FICE_OBS_SIZE];
    unsigned char mask[FICE_NUM_MACROS];
    int i;
    memset(&view, 0, sizeof(view));
    view.empty = true;
    fice_action_mask_empty(mask);
    fice_obs_from_proto(&view, 0, observation);
    for (i = 0; i < FICE_OBS_V4_SIZE; ++i) {
        if (i == FICE_OBS_EMPTY) assert(observation[i] == 1.0f);
        else if (i >= FICE_OBS_LEGAL) assert(observation[i] == (mask[i - FICE_OBS_LEGAL] ? 1.0f : 0.0f));
        else assert(observation[i] == 0.0f);
    }
    for (i = FICE_OBS_V4_SIZE; i < FICE_OBS_SIZE; ++i) assert(observation[i] == 0.0f);
}

static void test_mirror(void) {
    FiceProtoView view;
    FiceProtoView swapped;
    float left[FICE_OBS_SIZE];
    float right[FICE_OBS_SIZE];
    fixture(&view);
    swapped = view;
    swapped.f[0] = view.f[1];
    swapped.f[1] = view.f[0];
    swapped.f[0].left = 960 - view.f[1].right;
    swapped.f[0].right = 960 - view.f[1].left;
    swapped.f[1].left = 960 - view.f[0].right;
    swapped.f[1].right = 960 - view.f[0].left;
    swapped.f[0].front = !view.f[1].front;
    swapped.f[1].front = !view.f[0].front;
    fice_obs_from_proto(&view, 0, left);
    fice_obs_from_proto(&swapped, 0, right);
    /* Entries 0-209 are ego-relative and survive the seat swap. Wall
     * distances are absolute, and these two fighters are not the same
     * distance from the stage centre, so the append is checked apart. */
    assert(memcmp(left, right, (size_t)FICE_OBS_FORWARD_WALL * sizeof(float)) == 0);
}

static void test_translate(void) {
    FiceProtoView view;
    FiceProtoView moved;
    float before[FICE_OBS_SIZE];
    float after[FICE_OBS_SIZE];
    int player;
    fixture(&view);
    fice_obs_from_proto(&view, 0, before);
    moved = view;
    for (player = 0; player < 2; ++player) {
        moved.f[player].left += 80;
        moved.f[player].right += 80;
    }
    fice_obs_from_proto(&moved, 0, after);
    assert(memcmp(before, after, (size_t)FICE_OBS_FORWARD_WALL * sizeof(float)) == 0);
    assert(after[FICE_OBS_FORWARD_WALL] != before[FICE_OBS_FORWARD_WALL]);
    assert(after[FICE_OBS_BACK_WALL] != before[FICE_OBS_BACK_WALL]);
    assert(after[FICE_OBS_FLOOR] == before[FICE_OBS_FLOOR]);
}

static void test_mirror_walls(void) {
    FiceProtoView view;
    FiceProtoView mirrored;
    float before[FICE_OBS_SIZE];
    float after[FICE_OBS_SIZE];
    float centre;
    int player;
    fixture(&view);
    fice_obs_from_proto(&view, 0, before);
    mirrored = view;
    for (player = 0; player < 2; ++player) {
        int32_t left = mirrored.f[player].left;
        mirrored.f[player].left = 960 - mirrored.f[player].right;
        mirrored.f[player].right = 960 - left;
        mirrored.f[player].front = !view.f[player].front;
    }
    fice_obs_from_proto(&mirrored, 0, after);
    assert(before[FICE_OBS_FORWARD_WALL] == after[FICE_OBS_FORWARD_WALL]);
    assert(before[FICE_OBS_BACK_WALL] == after[FICE_OBS_BACK_WALL]);
    centre = ((float)view.f[0].left + (float)view.f[0].right) * 0.5f;
    /* Facing right, forward is the right wall and back is the left wall.
     * The mirror swaps those physical distances and keeps the names. */
    assert(before[FICE_OBS_FORWARD_WALL] == (960.0f - centre) / 960.0f);
    assert(before[FICE_OBS_BACK_WALL] == centre / 960.0f);
    centre = ((float)mirrored.f[0].left + (float)mirrored.f[0].right) * 0.5f;
    assert(mirrored.f[0].front == false);
    assert(after[FICE_OBS_FORWARD_WALL] == centre / 960.0f);
    assert(after[FICE_OBS_BACK_WALL] == (960.0f - centre) / 960.0f);
}

static void test_floor(void) {
    FiceProtoView view;
    float observation[FICE_OBS_SIZE];
    fixture(&view);
    view.f[0].bottom = 640;
    fice_obs_from_proto(&view, 0, observation);
    assert(observation[FICE_OBS_FLOOR] == 0.0f);
    view.f[0].bottom = 600;
    fice_obs_from_proto(&view, 0, observation);
    assert(observation[FICE_OBS_FLOOR] == (640.0f - 600.0f) / 640.0f);
    assert(observation[FICE_OBS_FLOOR] > 0.0f);
}

static void put_i32(unsigned char *wire, int *at, int32_t value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    wire[(*at)++] = (unsigned char)bits;
    wire[(*at)++] = (unsigned char)(bits >> 8);
    wire[(*at)++] = (unsigned char)(bits >> 16);
    wire[(*at)++] = (unsigned char)(bits >> 24);
}

static void pack_view(unsigned char *wire, const FiceProtoView *view) {
    int at = 0;
    int player;
    int slot;
    memset(wire, 0, 439);
    wire[at++] = view->empty ? 1U : 0U;
    put_i32(wire, &at, view->frame);
    put_i32(wire, &at, view->round_frames);
    for (player = 0; player < 2; ++player) {
        const FiceProtoFighter *fighter = &view->f[player];
        put_i32(wire, &at, fighter->hp);
        put_i32(wire, &at, fighter->energy);
        put_i32(wire, &at, fighter->left);
        put_i32(wire, &at, fighter->right);
        put_i32(wire, &at, fighter->top);
        put_i32(wire, &at, fighter->bottom);
        put_i32(wire, &at, fighter->speed_x);
        put_i32(wire, &at, fighter->speed_y);
        put_i32(wire, &at, fighter->remaining_frame);
        put_i32(wire, &at, fighter->hit_count);
        put_i32(wire, &at, (int32_t)fighter->state);
        put_i32(wire, &at, (int32_t)fighter->action);
        wire[at++] = fighter->front ? 1U : 0U;
        wire[at++] = fighter->control ? 1U : 0U;
        wire[at++] = fighter->hit_confirm ? 1U : 0U;
        wire[at++] = fighter->has_attack ? 1U : 0U;
        put_i32(wire, &at, fighter->attack.current_hit_area.left);
        put_i32(wire, &at, fighter->attack.current_hit_area.right);
        put_i32(wire, &at, fighter->attack.current_hit_area.top);
        put_i32(wire, &at, fighter->attack.current_hit_area.bottom);
        put_i32(wire, &at, fighter->attack.speed_x);
        put_i32(wire, &at, fighter->attack.speed_y);
        put_i32(wire, &at, fighter->attack.active);
        put_i32(wire, &at, fighter->attack.current_frame);
        put_i32(wire, &at, fighter->attack.hit_damage);
        put_i32(wire, &at, fighter->attack.attack_type);
        for (slot = 0; slot < 3; ++slot) {
            wire[at++] = fighter->projectile_present[slot] ? 1U : 0U;
            put_i32(wire, &at, fighter->projectile[slot].current_hit_area.left);
            put_i32(wire, &at, fighter->projectile[slot].current_hit_area.right);
            put_i32(wire, &at, fighter->projectile[slot].current_hit_area.top);
            put_i32(wire, &at, fighter->projectile[slot].current_hit_area.bottom);
            put_i32(wire, &at, fighter->projectile[slot].speed_x);
            put_i32(wire, &at, fighter->projectile[slot].speed_y);
            put_i32(wire, &at, fighter->projectile[slot].active);
            put_i32(wire, &at, fighter->projectile[slot].current_frame);
            put_i32(wire, &at, fighter->projectile[slot].hit_damage);
            put_i32(wire, &at, fighter->projectile[slot].attack_type);
        }
    }
    assert(at == 439);
}

static void assert_key_bits(const float *observation, FiceKey key) {
    static const unsigned char bits[7] = {
        FICE_KEY_A, FICE_KEY_B, FICE_KEY_C, FICE_KEY_U, FICE_KEY_D, FICE_KEY_L, FICE_KEY_R
    };
    int bit;
    for (bit = 0; bit < 7; ++bit) {
        float want = (key & bits[bit]) != 0 ? 1.0f : 0.0f;
        assert(observation[FICE_OBS_CTRL_KEY + bit] == want);
    }
}

static void test_controller(void) {
    FiceProtoView view;
    FiceFrame frame;
    FiceCtrl ctrl;
    float proto[FICE_OBS_SIZE];
    float from_frame[FICE_OBS_SIZE];
    float from_wire[FICE_OBS_SIZE];
    float plain[FICE_OBS_SIZE];
    unsigned char wire[439];
    int macro;
    FiceKey keys[3];
    int length;
    int phase;
    memset(&ctrl, 0, sizeof(ctrl));
    ctrl.action = 2;
    ctrl.key = (FiceKey)(FICE_KEY_A | FICE_KEY_D);
    ctrl.phase = 1;
    ctrl.action_repeat = 4;
    ctrl.valid = true;
    memset(&frame, 0, sizeof(frame));
    frame.empty = true;
    memset(&view, 0, sizeof(view));
    view.empty = true;
    fice_obs_from_frame_ctrl(&frame, 0, &ctrl, from_frame);
    fice_obs_from_proto_ctrl(&view, 0, &ctrl, proto);
    pack_view(wire, &view);
    assert(fice_obs_from_wire_ctrl(wire, 439, 0, &ctrl, from_wire) == 0);
    assert(memcmp(from_frame, proto, sizeof(proto)) == 0);
    assert(memcmp(proto, from_wire, sizeof(proto)) == 0);
    assert(proto[FICE_OBS_EMPTY] == 1.0f);
    assert(proto[FICE_OBS_FORWARD_WALL] == 0.0f);
    assert(proto[FICE_OBS_BACK_WALL] == 0.0f);
    assert(proto[FICE_OBS_FLOOR] == 0.0f);
    assert(proto[FICE_OBS_CTRL_VALID] == 1.0f);
    assert(proto[FICE_OBS_CTRL_PHASE] == 1.0f / 3.0f);
    for (macro = 0; macro < FICE_NUM_ISSUABLE; ++macro) {
        assert(proto[FICE_OBS_CTRL_MACRO + macro] == (macro == 2 ? 1.0f : 0.0f));
    }
    assert_key_bits(proto, ctrl.key);

    fixture(&view);
    fice_obs_from_proto(&view, 0, plain);
    fice_obs_from_proto_ctrl(&view, 0, &ctrl, proto);
    pack_view(wire, &view);
    assert(fice_obs_from_wire_ctrl(wire, 439, 0, &ctrl, from_wire) == 0);
    assert(memcmp(proto, from_wire, sizeof(proto)) == 0);
    assert(memcmp(plain, proto, (size_t)FICE_OBS_CTRL_VALID * sizeof(float)) == 0);
    assert(plain[FICE_OBS_CTRL_VALID] == 0.0f);
    assert(proto[FICE_OBS_CTRL_VALID] == 1.0f);

    /* A three-key macro: phases 0, 1, 2, then the action-repeat idle. */
    length = fice_action_keys(2, true, keys);
    assert(length == 3);
    fixture(&view);
    for (phase = 0; phase < 4; ++phase) {
        FiceKey key = phase < 3 ? keys[phase] : 0;
        ctrl.phase = phase;
        ctrl.key = key;
        ctrl.action = 2;
        ctrl.action_repeat = 4;
        ctrl.valid = true;
        fice_obs_from_proto_ctrl(&view, 0, &ctrl, proto);
        assert(proto[FICE_OBS_CTRL_PHASE] == (float)phase / 3.0f);
        assert_key_bits(proto, key);
        assert(proto[FICE_OBS_CTRL_MACRO + 2] == 1.0f);
    }
    ctrl.valid = false;
    fice_obs_from_proto_ctrl(&view, 0, &ctrl, proto);
    for (macro = FICE_OBS_CTRL_VALID; macro < FICE_OBS_LEGAL; ++macro) assert(proto[macro] == 0.0f);
}

static void assert_bits_at(const float *observation, int base, FiceKey key) {
    static const unsigned char bits[7] = {
        FICE_KEY_A, FICE_KEY_B, FICE_KEY_C, FICE_KEY_U, FICE_KEY_D, FICE_KEY_L, FICE_KEY_R
    };
    int bit;
    for (bit = 0; bit < 7; ++bit) {
        float want = (key & bits[bit]) != 0 ? 1.0f : 0.0f;
        assert(observation[base + bit] == want);
    }
}

/* The v4 tail is the last 12 keys, the last 3 macros, and the state mask.
 * Entries 0-263 do not move when the tail does. Padding is not neutral. */
static void test_pending(void) {
    FiceProtoView view;
    FicePending pending;
    float plain[FICE_OBS_SIZE];
    float with[FICE_OBS_SIZE];
    unsigned char mask[FICE_NUM_MACROS];
    int i;
    int slot;
    int super_index;
    fixture(&view);
    fice_obs_from_proto(&view, 0, plain);
    memset(&pending, 0, sizeof(pending));
    pending.n_keys = 2;
    pending.keys[0] = (FiceKey)(FICE_KEY_L | FICE_KEY_D);
    pending.keys[1] = FICE_KEY_A;
    pending.n_macros = 2;
    pending.macros[0] = 0;
    pending.macros[1] = 2;
    fice_obs_from_proto_pending(&view, 0, NULL, &pending, 150, with);
    assert(memcmp(plain, with, (size_t)FICE_OBS_V3_SIZE * sizeof(float)) == 0);
    for (slot = 0; slot < 10; ++slot) assert_bits_at(with, FICE_OBS_HIST_KEY + slot * 7, 0);
    assert_bits_at(with, FICE_OBS_HIST_KEY + 10 * 7, pending.keys[0]);
    assert_bits_at(with, FICE_OBS_HIST_KEY + 11 * 7, pending.keys[1]);
    for (i = 0; i < FICE_NUM_ISSUABLE; ++i) assert(with[FICE_OBS_HIST_MACRO + i] == 0.0f);
    for (i = 0; i < FICE_NUM_ISSUABLE; ++i) {
        assert(with[FICE_OBS_HIST_MACRO + FICE_NUM_ISSUABLE + i] == (i == 0 ? 1.0f : 0.0f));
        assert(with[FICE_OBS_HIST_MACRO + 2 * FICE_NUM_ISSUABLE + i] == (i == 2 ? 1.0f : 0.0f));
    }
    fice_action_mask_state(FICE_S_STAND, 100, 150, mask);
    for (i = 0; i < FICE_NUM_ISSUABLE; ++i) {
        assert(with[FICE_OBS_LEGAL + i] == (mask[i] ? 1.0f : 0.0f));
    }
    super_index = fice_action_index(FICE_A_STAND_D_DF_FC);
    assert(super_index > 0);
    assert(with[FICE_OBS_LEGAL + super_index] == 0.0f);
    view.f[0].energy = 300;
    fice_obs_from_proto_pending(&view, 0, NULL, NULL, 150, with);
    fice_action_mask_state(FICE_S_STAND, 300, 150, mask);
    for (i = 0; i < FICE_NUM_ISSUABLE; ++i) {
        assert(with[FICE_OBS_LEGAL + i] == (mask[i] ? 1.0f : 0.0f));
    }
    assert(with[FICE_OBS_LEGAL + super_index] == 1.0f);
    view.f[0].state = FICE_S_AIR;
    fice_obs_from_proto_pending(&view, 0, NULL, NULL, 150, with);
    fice_action_mask_state(FICE_S_AIR, 300, 150, mask);
    for (i = 0; i < FICE_NUM_ISSUABLE; ++i) {
        assert(with[FICE_OBS_LEGAL + i] == (mask[i] ? 1.0f : 0.0f));
    }
    for (i = FICE_OBS_HIST_KEY; i < FICE_OBS_LEGAL; ++i) assert(with[i] == 0.0f);
}

static void test_bounds(void) {
    FiceProtoView view;
    float observation[FICE_OBS_SIZE];
    int i;
    fixture(&view);
    view.f[1].left = 10000000;
    view.f[1].right = 10000020;
    view.f[1].speed_x = 10000000;
    fice_obs_from_proto(&view, 0, observation);
    for (i = 0; i < FICE_OBS_SIZE; ++i) {
        assert(!isnan(observation[i]));
        assert(observation[i] >= -10.0f && observation[i] <= 10.0f);
    }
}

/* Task 16.1c. The v7 block is the v6 block, written at 516 instead of 728, and touches nothing else. */
static void test_v7_block(void) {
    float v6[FICE_OBS_SIZE], v7[FICE_OBS_SIZE];
    FiceKey keys[8] = {0, 0, FICE_KEY_D, FICE_KEY_D, 0, FICE_KEY_L, FICE_KEY_L, FICE_KEY_D};
    FicePending pending;
    int i;
    memset(&pending, 0, sizeof(pending));
    pending.n_macros = 2;
    pending.macros[0] = FICE_NUM_ISSUABLE + 1;
    pending.macros[1] = FICE_NUM_ISSUABLE;
    for (i = 0; i < FICE_OBS_SIZE; ++i) v6[i] = v7[i] = -3.0f;
    fice_obs_fill_v6(v6, keys, 8, true, FICE_S_STAND, &pending);
    fice_obs_fill_v7(v7, keys, 8, true, FICE_S_STAND, &pending);
    assert(memcmp(v6 + FICE_OBS_V6_LEVER, v7 + FICE_OBS_V7_BLOCK, FICE_OBS_BLOCK_W * sizeof(float)) == 0);
    for (i = 0; i < FICE_OBS_V7_BLOCK; ++i) assert(v7[i] == -3.0f);
    for (i = FICE_OBS_V7_SIZE; i < FICE_OBS_SIZE; ++i) assert(v7[i] == -3.0f);
    for (i = 0; i < FICE_OBS_V6_LEVER; ++i) assert(v6[i] == -3.0f);
    assert(v7[FICE_OBS_V7_BLOCK + 52] == 1.0f);   /* hold back is legal */
    assert(v7[FICE_OBS_V7_BLOCK + 44 + 1] == 1.0f || v7[FICE_OBS_V7_BLOCK + 40 + 4 + 0] == 1.0f);
}

/* ---- Task 18.2a. Observation v9. ---- */
static void at_frame(FiceProtoView *view, int frame) {
    fixture(view);
    view->frame = frame;
    view->f[0].hp = 400 - frame;
}

static void test_v9_layout(void) {
    float row[FICE_OBS_SIZE];
    float block[FICE_OBS_BLOCK_W];
    FiceKey keys[25];
    int32_t macros[7] = {3, 11, 5, 0, 41, 8, 13};
    FiceProtoView view;
    FiceSnap snap;
    int i, slot, bit;
    for (i = 0; i < 25; ++i) keys[i] = (FiceKey)(i + 1);   /* 1..25, so the last 20 are 6..25 */
    for (i = 0; i < FICE_OBS_SIZE; ++i) row[i] = -3.0f;
    at_frame(&view, 40);
    fice_snap_reset(&snap);
    fice_obs_fill_v9(row, &view, 0, keys, 25, macros, 7, &snap, 1.0f, 2);
    for (i = 0; i < FICE_OBS_V9_KEY; ++i) assert(row[i] == -3.0f);          /* the v3 block is the caller's */
    for (i = FICE_OBS_V9_SIZE; i < FICE_OBS_SIZE; ++i) assert(row[i] == -3.0f);
    /* keys: oldest of the last 20 first, 7 bits each (A B C U D L R). */
    for (slot = 0; slot < FICE_OBS_V9_KEYS; ++slot) {
        FiceKey key = keys[5 + slot];
        for (bit = 0; bit < 7; ++bit) {
            static const unsigned char bits[7] = {FICE_KEY_A, FICE_KEY_B, FICE_KEY_C, FICE_KEY_U,
                                                  FICE_KEY_D, FICE_KEY_L, FICE_KEY_R};
            assert(row[FICE_OBS_V9_KEY + slot * 7 + bit] == ((key & bits[bit]) ? 1.0f : 0.0f));
        }
    }
    /* macros: the last 5 of 7, oldest first. */
    for (slot = 0; slot < FICE_OBS_V9_MACROS; ++slot)
        for (i = 0; i < FICE_NUM_ISSUABLE; ++i)
            assert(row[FICE_OBS_V9_MACRO + slot * FICE_NUM_ISSUABLE + i] == (macros[2 + slot] == i ? 1.0f : 0.0f));
    /* lever list: exactly the v6/v7 code on the same keys. */
    fice_obs_fill_block(block, keys + 5, 20, true, FICE_S_STAND, NULL);
    assert(memcmp(row + FICE_OBS_V9_LEVER, block, FICE_OBS_V6_LEVER_W * sizeof(float)) == 0);
    /* live control and the queue remainder. */
    assert(row[FICE_OBS_V9_LIVE] == 1.0f && row[FICE_OBS_V9_QUEUE] == 2.0f / 3.0f);
    fice_obs_fill_v9(row, &view, 0, keys, 0, macros, 0, &snap, 0.0f, 0);
    assert(row[FICE_OBS_V9_LIVE] == 0.0f && row[FICE_OBS_V9_QUEUE] == 0.0f);
    for (i = FICE_OBS_V9_KEY; i < FICE_OBS_V9_LEVER; ++i) assert(row[i] == 0.0f);   /* no history: all zero */
    /* A short history right-aligns: 3 keys fill the last 3 slots only. */
    fice_obs_fill_v9(row, &view, 0, keys, 3, macros, 2, &snap, 0.0f, 1);
    for (i = 0; i < (FICE_OBS_V9_KEYS - 3) * 7; ++i) assert(row[FICE_OBS_V9_KEY + i] == 0.0f);
    assert(row[FICE_OBS_V9_KEY + (FICE_OBS_V9_KEYS - 3) * 7 + 0] == 1.0f);   /* key 1 = A */
    assert(row[FICE_OBS_V9_MACRO + 3 * FICE_NUM_ISSUABLE + 3] == 1.0f);
    assert(row[FICE_OBS_V9_MACRO + 4 * FICE_NUM_ISSUABLE + 11] == 1.0f);
}

static void test_v9_snapshots(void) {
    float row[FICE_OBS_SIZE];
    FiceProtoView view;
    FiceSnap snap;
    int frame, k, i;
    fice_snap_reset(&snap);
    for (frame = 0; frame <= 40; ++frame) {
        at_frame(&view, frame);
        if (frame == 32) view.empty = true;     /* an empty delayed frame is never stored */
        fice_snap_update_proto(&snap, &view, 0);
    }
    at_frame(&view, 40);
    fice_obs_fill_v9(row, &view, 0, NULL, 0, NULL, 0, &snap, 0.0f, 0);
    /* snapshots at frame 28, 32, 36, oldest first: ego hp is the first float of each. */
    assert(row[FICE_OBS_V9_SNAP + 0 * FICE_SNAP_W + 0] == (float)(400 - 28) / 400.0f);
    assert(row[FICE_OBS_V9_SNAP + 0 * FICE_SNAP_W + 31] == 1.0f);
    for (i = 0; i < FICE_SNAP_W; ++i) assert(row[FICE_OBS_V9_SNAP + 1 * FICE_SNAP_W + i] == 0.0f);   /* 32 was empty */
    assert(row[FICE_OBS_V9_SNAP + 2 * FICE_SNAP_W + 0] == (float)(400 - 36) / 400.0f);
    /* The features of one snapshot: ego 13, opponent 17, global 2. */
    {
        const float *f = row + FICE_OBS_V9_SNAP + 2 * FICE_SNAP_W;
        assert(f[1] == 100.0f / 300.0f);                       /* energy */
        assert(f[7] == 1.0f && f[8] == 0.0f);                  /* state STAND one-hot */
        assert(f[13 + 4] == 400.0f / 400.0f);                  /* opponent hp */
        assert(f[30] == (720.0f - 120.0f) / 960.0f);           /* |dx| of the two body centres */
    }
    /* Before the round: frame 6 has snapshots at 2, -2 and -6 only the first exists. */
    fice_snap_reset(&snap);
    for (frame = 0; frame <= 6; ++frame) {
        at_frame(&view, frame);
        fice_snap_update_proto(&snap, &view, 0);
    }
    at_frame(&view, 6);
    fice_obs_fill_v9(row, &view, 0, NULL, 0, NULL, 0, &snap, 0.0f, 0);
    for (i = 0; i < 2 * FICE_SNAP_W; ++i) assert(row[FICE_OBS_V9_SNAP + i] == 0.0f);
    assert(row[FICE_OBS_V9_SNAP + 2 * FICE_SNAP_W + 0] == (float)(400 - 2) / 400.0f);
    /* A snapshot older than the ring is overwritten and reads as absent. */
    fice_snap_reset(&snap);
    at_frame(&view, 28);
    fice_snap_update_proto(&snap, &view, 0);
    at_frame(&view, 41);                                 /* 41 % 13 == 28 % 13: the slot now holds frame 41 */
    fice_snap_update_proto(&snap, &view, 0);
    at_frame(&view, 40);
    fice_obs_fill_v9(row, &view, 0, NULL, 0, NULL, 0, &snap, 0.0f, 0);
    for (k = 0; k < 3; ++k) assert(row[FICE_OBS_V9_SNAP + k * FICE_SNAP_W + 31] == 0.0f);
    /* Seat 1 sees the mirrored scene: its own hp first. */
    fice_snap_reset(&snap);
    at_frame(&view, 8);
    fice_snap_update_proto(&snap, &view, 1);
    at_frame(&view, 12);
    fice_obs_fill_v9(row, &view, 1, NULL, 0, NULL, 0, &snap, 0.0f, 0);
    assert(row[FICE_OBS_V9_SNAP + 2 * FICE_SNAP_W + 0] == 400.0f / 400.0f);
    assert(row[FICE_OBS_V9_SNAP + 2 * FICE_SNAP_W + 13 + 4] == (float)(400 - 8) / 400.0f);
}

static void test_v9_empty_and_reset(void) {
    float row[FICE_OBS_SIZE];
    FiceProtoView view;
    FiceSnap snap;
    FiceKey keys[2] = {FICE_KEY_R, FICE_KEY_D};
    int32_t macro = 4;
    int i;
    fice_snap_reset(&snap);
    at_frame(&view, 12);
    fice_snap_update_proto(&snap, &view, 0);
    /* An empty current view writes keys and macros, the empty-front lever list, and no snapshot. */
    memset(&view, 0, sizeof(view));
    view.empty = true;
    for (i = 0; i < FICE_OBS_SIZE; ++i) row[i] = -3.0f;
    fice_obs_fill_v9(row, &view, 0, keys, 2, &macro, 1, &snap, 0.0f, 0);
    for (i = FICE_OBS_V9_SNAP; i < FICE_OBS_V9_LIVE; ++i) assert(row[i] == 0.0f);
    assert(row[FICE_OBS_V9_KEY + 18 * 7 + 6] == 1.0f && row[FICE_OBS_V9_KEY + 19 * 7 + 4] == 1.0f);
    assert(row[FICE_OBS_V9_MACRO + 4 * FICE_NUM_ISSUABLE + 4] == 1.0f);
    /* A reset tracker forgets everything. */
    at_frame(&view, 16);
    fice_snap_reset(&snap);
    fice_obs_fill_v9(row, &view, 0, NULL, 0, NULL, 0, &snap, 0.0f, 0);
    for (i = FICE_OBS_V9_SNAP; i < FICE_OBS_V9_LIVE; ++i) assert(row[i] == 0.0f);
}

int main(void) {
    assert(fice_obs_size() == FICE_OBS_SIZE);
    assert(fice_obs_width(2) == FICE_OBS_V2_SIZE);
    assert(fice_obs_width(3) == FICE_OBS_V3_SIZE);
    assert(fice_obs_width(4) == FICE_OBS_V4_SIZE);
    assert(fice_obs_width(5) == FICE_OBS_V5_SIZE);
    assert(fice_obs_width(6) == FICE_OBS_SIZE);
    assert(fice_obs_width(1) < 0);
    assert(fice_obs_width(7) == FICE_OBS_V7_SIZE);
    assert(FICE_OBS_V7_SIZE == 572 && FICE_OBS_V7_BLOCK == 516);
    assert(fice_obs_width(8) == FICE_OBS_V8_SIZE && FICE_OBS_V8_SIZE == 280 && FICE_OBS_V8_BLOCK == 264);
    assert(fice_obs_width(9) == FICE_OBS_V9_SIZE && FICE_OBS_V9_SIZE == 752 && fice_obs_spec_version() == 9);
    assert(fice_obs_width(10) < 0);
    test_v9_layout();
    test_v9_snapshots();
    test_v9_empty_and_reset();
    test_v7_block();
    test_empty();
    test_mirror();
    test_translate();
    test_mirror_walls();
    test_floor();
    test_controller();
    test_pending();
    test_bounds();
    return 0;
}
