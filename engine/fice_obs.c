#include "fice.h"

#include <assert.h>
#include <math.h>
#include <stddef.h>
#include <string.h>

/* The trainer compiles this file as C++ (env fice.h is included into
 * pufferl.cu under nvcc), where the keyword is static_assert. */
#ifdef __cplusplus
#define FICE_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define FICE_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif

FICE_STATIC_ASSERT(offsetof(FiceCtrl, key) == 4, "FiceCtrl.key");
FICE_STATIC_ASSERT(offsetof(FiceCtrl, phase) == 8, "FiceCtrl.phase");
FICE_STATIC_ASSERT(offsetof(FiceCtrl, action_repeat) == 12, "FiceCtrl.action_repeat");
FICE_STATIC_ASSERT(offsetof(FiceCtrl, valid) == 16, "FiceCtrl.valid");
FICE_STATIC_ASSERT(sizeof(FiceCtrl) == 20, "FiceCtrl size");
FICE_STATIC_ASSERT(sizeof(FicePending) == 32, "FicePending size");
FICE_STATIC_ASSERT(offsetof(FicePending, n_keys) == 12, "FicePending.n_keys");
FICE_STATIC_ASSERT(offsetof(FicePending, macros) == 16, "FicePending.macros");
FICE_STATIC_ASSERT(offsetof(FicePending, n_macros) == 28, "FicePending.n_macros");
FICE_STATIC_ASSERT(FICE_OBS_CTRL_KEY + 7 == FICE_OBS_V3_SIZE, "controller tail");
FICE_STATIC_ASSERT(FICE_OBS_HIST_KEY == FICE_OBS_V3_SIZE, "v4 append");
FICE_STATIC_ASSERT(FICE_OBS_HIST_MACRO == FICE_OBS_HIST_KEY + FICE_OBS_HIST_KEYS * 7, "key history");
FICE_STATIC_ASSERT(FICE_OBS_LEGAL == FICE_OBS_HIST_MACRO + FICE_OBS_HIST_MACROS * FICE_NUM_ISSUABLE, "macro history");
FICE_STATIC_ASSERT(FICE_OBS_LEGAL + FICE_NUM_ISSUABLE == FICE_OBS_V4_SIZE, "legality tail");
FICE_STATIC_ASSERT(FICE_OBS_PROJ == FICE_OBS_V4_SIZE, "projection starts after v4");
FICE_STATIC_ASSERT(FICE_OBS_PROJ_VALID == FICE_OBS_PROJ + FICE_OBS_V2_SIZE, "proj valid");
FICE_STATIC_ASSERT(FICE_OBS_PROJ_DELAY == FICE_OBS_PROJ_VALID + 1, "proj delay");
FICE_STATIC_ASSERT(FICE_OBS_PROJ_DELAY + 1 == FICE_OBS_V5_SIZE, "v5 width");
FICE_STATIC_ASSERT(FICE_OBS_V6_LEVER == FICE_OBS_V5_SIZE, "v6 appends to v5");
FICE_STATIC_ASSERT(FICE_OBS_V6_MACRO == FICE_OBS_V6_LEVER + FICE_OBS_V6_LEVER_W, "v6 macro extension");
FICE_STATIC_ASSERT(FICE_OBS_V6_LEGAL == FICE_OBS_V6_MACRO + FICE_OBS_HIST_MACROS * FICE_NUM_HOLDS, "v6 legality");
FICE_STATIC_ASSERT(FICE_OBS_V6_LEGAL + FICE_NUM_HOLDS == FICE_OBS_SIZE, "v6 width");
FICE_STATIC_ASSERT(FICE_OBS_V6_LEGAL - FICE_OBS_V6_LEVER + FICE_NUM_HOLDS == FICE_OBS_BLOCK_W, "block width");
FICE_STATIC_ASSERT(FICE_OBS_V7_SIZE == FICE_OBS_V7_BLOCK + FICE_OBS_BLOCK_W, "v7 width");
FICE_STATIC_ASSERT(FICE_OBS_V8_SIZE == FICE_OBS_V8_BLOCK + FICE_OBS_READ_W, "v8 width");
FICE_STATIC_ASSERT(FICE_OBS_READ_W == 3 * 5 + 1, "v8 block layout");
FICE_STATIC_ASSERT(FICE_OBS_V9_KEY == 264 && FICE_OBS_V9_MACRO == 404 && FICE_OBS_V9_LEVER == 614, "v9 layout");
FICE_STATIC_ASSERT(FICE_OBS_V9_SNAP == 654 && FICE_OBS_V9_LIVE == 750 && FICE_OBS_V9_QUEUE == 751, "v9 tail");
FICE_STATIC_ASSERT(FICE_OBS_V9_SIZE == FICE_OBS_V9_QUEUE + 1 && FICE_OBS_V9_SIZE <= FICE_OBS_SIZE,
                   "v9 fits the buffer");
FICE_STATIC_ASSERT(FICE_SNAP_RING == 13, "v9 snapshot ring");

static float bounded(float value) {
    assert(!isnan(value));
    if (value < -10.0f) return -10.0f;
    if (value > 10.0f) return 10.0f;
    /* Canonicalise signed zero so mirrored vectors can use memcmp safely. */
    return value == 0.0f ? 0.0f : value;
}

static void put(float *out, int *index, float value) {
    assert(*index < FICE_OBS_V4_SIZE);
    out[(*index)++] = bounded(value);
}

static float centre_x(const FiceProtoFighter *fighter) {
    return ((float)fighter->left + (float)fighter->right) * 0.5f;
}

static float centre_y(const FiceProtoFighter *fighter) {
    return ((float)fighter->top + (float)fighter->bottom) * 0.5f;
}

static float mirrored_x(float x, float self_x, float sign) {
    return (x - self_x) * sign / 960.0f;
}

static void put_fighter(float *out, int *index, const FiceProtoFighter *fighter,
                        const FiceProtoFighter *ego) {
    int action;
    int state;
    int type;
    float sign = ego->front ? 1.0f : -1.0f;
    float self_x = centre_x(ego);
    float self_y = centre_y(ego);
    float fighter_x = centre_x(fighter);
    float fighter_y = centre_y(fighter);

    put(out, index, (float)fighter->hp / 400.0f);
    put(out, index, (float)fighter->energy / 300.0f);
    put(out, index, (fighter_x - self_x) * sign / 960.0f);
    put(out, index, (fighter_y - self_y) / 640.0f);
    {
        float left = mirrored_x((float)fighter->left, self_x, sign);
        float right = mirrored_x((float)fighter->right, self_x, sign);
        put(out, index, left < right ? left : right);
        put(out, index, left > right ? left : right);
    }
    put(out, index, ((float)fighter->top - self_y) / 640.0f);
    put(out, index, ((float)fighter->bottom - self_y) / 640.0f);
    put(out, index, (float)fighter->speed_x * sign / 30.0f);
    put(out, index, (float)fighter->speed_y / 30.0f);
    for (state = 0; state < 4; ++state) {
        put(out, index, fighter->state == (FiceState)state ? 1.0f : 0.0f);
    }
    for (action = 0; action < FICE_NUM_ACTIONS; ++action) {
        put(out, index, fighter->action == (FiceAction)action ? 1.0f : 0.0f);
    }
    put(out, index, (float)fighter->remaining_frame / 60.0f);
    /* This is the fighter's forward direction in the ego coordinate system. */
    put(out, index, (fighter->front ? 1.0f : -1.0f) * sign);
    put(out, index, fighter->control ? 1.0f : 0.0f);
    put(out, index, fighter->hit_confirm ? 1.0f : 0.0f);
    put(out, index, (float)fighter->hit_count / 8.0f);
    put(out, index, fighter->has_attack ? 1.0f : 0.0f);
    if (fighter->has_attack) {
        float left = mirrored_x((float)fighter->attack.current_hit_area.left, self_x, sign);
        float right = mirrored_x((float)fighter->attack.current_hit_area.right, self_x, sign);
        put(out, index, left < right ? left : right);
        put(out, index, left > right ? left : right);
    } else {
        put(out, index, 0.0f);
        put(out, index, 0.0f);
    }
    put(out, index, fighter->has_attack ?
        ((float)fighter->attack.current_hit_area.top - self_y) / 640.0f : 0.0f);
    put(out, index, fighter->has_attack ?
        ((float)fighter->attack.current_hit_area.bottom - self_y) / 640.0f : 0.0f);
    for (type = 0; type < 5; ++type) put(out, index, fighter->attack.attack_type == type ? 1.0f : 0.0f);
    put(out, index, (float)fighter->attack.current_frame / 60.0f);
    put(out, index, (float)fighter->attack.active / 60.0f);
    put(out, index, (float)fighter->attack.hit_damage / 50.0f);
}

static void put_stage(float *out, int *index, const FiceProtoFighter *ego) {
    float centre = centre_x(ego);
    float forward = ego->front ? 960.0f - centre : centre;
    float behind = ego->front ? centre : 960.0f - centre;
    put(out, index, forward / 960.0f);
    put(out, index, behind / 960.0f);
    put(out, index, (640.0f - (float)ego->bottom) / 640.0f);
}

static const unsigned char fice_key_bits[7] = {
    FICE_KEY_A, FICE_KEY_B, FICE_KEY_C, FICE_KEY_U,
    FICE_KEY_D, FICE_KEY_L, FICE_KEY_R
};

static void put_key_bits(float *out, int *index, FiceKey key) {
    int bit;
    for (bit = 0; bit < 7; ++bit) {
        put(out, index, (key & fice_key_bits[bit]) != 0 ? 1.0f : 0.0f);
    }
}

static void put_ctrl(float *out, int *index, const FiceCtrl *ctrl) {
    FiceCtrl none;
    int macro;
    int denom;
    memset(&none, 0, sizeof(none));
    if (ctrl == NULL || !ctrl->valid) ctrl = &none;
    put(out, index, ctrl->valid ? 1.0f : 0.0f);
    denom = ctrl->action_repeat - 1;
    if (denom < 1) denom = 1;
    put(out, index, ctrl->valid ? (float)ctrl->phase / (float)denom : 0.0f);
    for (macro = 0; macro < FICE_NUM_ISSUABLE; ++macro) {
        put(out, index, (ctrl->valid && ctrl->action == macro) ? 1.0f : 0.0f);
    }
    put_key_bits(out, index, ctrl->valid ? ctrl->key : 0);
}

/* Newest key and newest macro sit in the last slot. A slot that has not
 * been emitted is zero. A real neutral key is also zero bits; the macro
 * one-hot is what distinguishes it from padding, because padding is not
 * one-hot of action 0. */
static void put_pending(float *out, int *index, const FicePending *pending) {
    int n_keys;
    int n_macros;
    int slot;
    int pad;
    int macro;
    if (pending == NULL) {
        n_keys = 0;
        n_macros = 0;
    } else {
        n_keys = pending->n_keys;
        n_macros = pending->n_macros;
    }
    if (n_keys < 0) n_keys = 0;
    if (n_keys > FICE_OBS_HIST_KEYS) n_keys = FICE_OBS_HIST_KEYS;
    if (n_macros < 0) n_macros = 0;
    if (n_macros > FICE_OBS_HIST_MACROS) n_macros = FICE_OBS_HIST_MACROS;
    pad = FICE_OBS_HIST_KEYS - n_keys;
    for (slot = 0; slot < FICE_OBS_HIST_KEYS; ++slot) {
        FiceKey key = 0;
        if (slot >= pad && pending != NULL) key = pending->keys[slot - pad];
        put_key_bits(out, index, key);
    }
    pad = FICE_OBS_HIST_MACROS - n_macros;
    for (slot = 0; slot < FICE_OBS_HIST_MACROS; ++slot) {
        int action = -1;
        if (slot >= pad && pending != NULL) action = pending->macros[slot - pad];
        if (action < 0 || action >= FICE_NUM_ISSUABLE) action = -1;
        for (macro = 0; macro < FICE_NUM_ISSUABLE; ++macro) {
            put(out, index, action == macro ? 1.0f : 0.0f);
        }
    }
}

static void put_legal(float *out, int *index, const FiceProtoView *view, int self, int super_cost) {
    unsigned char mask[FICE_NUM_ISSUABLE];
    int i;
    if (view == NULL || view->empty) fice_action_mask_empty(mask);
    else fice_action_mask_state(view->f[self].state, view->f[self].energy, super_cost, mask);
    for (i = 0; i < FICE_NUM_ISSUABLE; ++i) put(out, index, mask[i] ? 1.0f : 0.0f);
}

static void put_projectiles(float *out, int *index, const FiceProtoFighter *fighter,
                            const FiceProtoFighter *ego) {
    int slot;
    float sign = ego->front ? 1.0f : -1.0f;
    float self_x = centre_x(ego);
    float self_y = centre_y(ego);
    for (slot = 0; slot < 3; ++slot) {
        const FiceAttack *projectile = &fighter->projectile[slot];
        float x = ((float)projectile->current_hit_area.left +
                   (float)projectile->current_hit_area.right) * 0.5f;
        float y = ((float)projectile->current_hit_area.top +
                   (float)projectile->current_hit_area.bottom) * 0.5f;
        put(out, index, fighter->projectile_present[slot] ? 1.0f : 0.0f);
        put(out, index, fighter->projectile_present[slot] ? (x - self_x) * sign / 960.0f : 0.0f);
        put(out, index, fighter->projectile_present[slot] ? (y - self_y) / 640.0f : 0.0f);
        put(out, index, fighter->projectile_present[slot] ? (float)projectile->speed_x * sign / 30.0f : 0.0f);
        put(out, index, fighter->projectile_present[slot] ? (float)projectile->speed_y / 30.0f : 0.0f);
    }
}

int fice_obs_size(void) {
    return FICE_OBS_SIZE;
}

int fice_obs_spec_version(void) {
    return FICE_OBS_SPEC_VERSION;
}

int fice_obs_width(int spec) {
    if (spec == 2) return FICE_OBS_V2_SIZE;
    if (spec == 3) return FICE_OBS_V3_SIZE;
    if (spec == 4) return FICE_OBS_V4_SIZE;
    if (spec == 5) return FICE_OBS_V5_SIZE;
    if (spec == 6) return FICE_OBS_SIZE;
    if (spec == 7) return FICE_OBS_V7_SIZE;
    if (spec == 8) return FICE_OBS_V8_SIZE;
    if (spec == 9) return FICE_OBS_V9_SIZE;
    return -1;
}

void fice_obs_from_proto_pending(const FiceProtoView *view, int self, const FiceCtrl *ctrl,
                                 const FicePending *pending, int super_cost, float *out) {
    int index = 0;
    int opponent = self ^ 1;
    float sign;
    float self_x;
    float self_y;
    assert(view != NULL && out != NULL);
    assert(self == 0 || self == 1);
    assert(super_cost >= 0);
    memset(out, 0, sizeof(*out) * FICE_OBS_SIZE);
    if (view->empty) {
        /* Walls and floor stay zero: an empty frame has no fighter. The
         * controller block is the agent's own last emission, so it is
         * still written. The legality mask is the empty-frame mask. */
        out[FICE_OBS_EMPTY] = 1.0f;
        index = FICE_OBS_CTRL_VALID;
        put_ctrl(out, &index, ctrl);
        put_pending(out, &index, pending);
        put_legal(out, &index, view, self, super_cost);
        assert(index == FICE_OBS_V4_SIZE);
        return;
    }
    put_fighter(out, &index, &view->f[self], &view->f[self]);
    put_fighter(out, &index, &view->f[opponent], &view->f[self]);
    put_projectiles(out, &index, &view->f[self], &view->f[self]);
    put_projectiles(out, &index, &view->f[opponent], &view->f[self]);
    sign = view->f[self].front ? 1.0f : -1.0f;
    self_x = centre_x(&view->f[self]);
    self_y = centre_y(&view->f[self]);
    put(out, &index, (centre_x(&view->f[opponent]) - self_x) * sign / 960.0f);
    put(out, &index, (centre_y(&view->f[opponent]) - self_y) / 640.0f);
    put(out, &index, (float)(view->round_frames - view->frame) / 3600.0f);
    put(out, &index, 0.0f);
    assert(index == FICE_OBS_FORWARD_WALL);
    put_stage(out, &index, &view->f[self]);
    assert(index == FICE_OBS_CTRL_VALID);
    put_ctrl(out, &index, ctrl);
    put_pending(out, &index, pending);
    put_legal(out, &index, view, self, super_cost);
    assert(index == FICE_OBS_V4_SIZE);
}

void fice_obs_from_proto_ctrl(const FiceProtoView *view, int self, const FiceCtrl *ctrl, float *out) {
    fice_obs_from_proto_pending(view, self, ctrl, NULL, 150, out);
}

void fice_obs_from_proto(const FiceProtoView *view, int self, float *out) {
    fice_obs_from_proto_ctrl(view, self, NULL, out);
}

static int frame_super_cost(const FiceFrame *view, int self) {
    const FiceFighter *fighter;
    if (view->empty) return 150;
    fighter = &view->f[self];
    if (fighter->data == NULL) return 150;
    return -fighter->data->motions[FICE_A_STAND_D_DF_FC].attack_start_add_energy;
}

/* Task 18.2a. The proto view of a frame, split out of fice_obs_from_frame_pending unchanged. */
void fice_proto_from_frame(const FiceFrame *view, FiceProtoView *proto) {
    int player;
    int slot;
    assert(view != NULL && proto != NULL);
    memset(proto, 0, sizeof(*proto));
    proto->empty = view->empty;
    proto->frame = view->frame;
    proto->round_frames = view->round_frames;
    if (view->empty) return;
    for (player = 0; player < 2; ++player) {
        const FiceFighter *source = &view->f[player];
        FiceProtoFighter *target = &proto->f[player];
        const FiceHitArea *area = &source->data->motions[source->action].hit_area;
        target->hp = source->hp;
        target->energy = source->energy;
        target->left = source->front ? source->x + area->left :
            source->x + source->data->graphic_size_x - area->right;
        target->right = source->front ? source->x + area->right :
            source->x + source->data->graphic_size_x - area->left;
        target->top = source->y + area->top;
        target->bottom = source->y + area->bottom;
        target->speed_x = source->speed_x;
        target->speed_y = source->speed_y;
        target->remaining_frame = source->remaining_frame;
        target->hit_count = source->hit_count;
        target->state = source->state;
        target->action = source->action;
        target->front = source->front;
        target->control = source->control;
        target->hit_confirm = source->hit_confirm;
        target->has_attack = source->has_attack;
        target->attack = source->attack;
        if (!source->has_attack) {
            memset(&target->attack, 0, sizeof(target->attack));
            target->attack.current_frame = -1;
        }
        for (slot = 0; slot < 3; ++slot) {
            target->projectile[slot] = view->observer_proj[player][slot];
            target->projectile_present[slot] = view->observer_proj_present[player][slot];
        }
    }
}

void fice_obs_from_frame_pending(const FiceFrame *view, int self, const FiceCtrl *ctrl,
                                 const FicePending *pending, float *out) {
    FiceProtoView proto;
    int cost;
    assert(view != NULL && out != NULL);
    fice_proto_from_frame(view, &proto);
    cost = frame_super_cost(view, self);
    fice_obs_from_proto_pending(&proto, self, ctrl, pending, cost, out);
}

void fice_obs_from_frame_ctrl(const FiceFrame *view, int self, const FiceCtrl *ctrl, float *out) {
    fice_obs_from_frame_pending(view, self, ctrl, NULL, out);
}

void fice_obs_from_frame(const FiceFrame *view, int self, float *out) {
    fice_obs_from_frame_ctrl(view, self, NULL, out);
}

int fice_project_present(FiceGame *scratch, const FiceFrame *at, int self,
                         int delay, const FiceKey *own_hist, int n_hist,
                         const FiceKey *own_keys, FiceFrame *out) {
    FiceKey zeros[256];
    int rc;
    if (scratch == NULL || out == NULL || (self != 0 && self != 1)
        || delay < 0 || delay > 256) return -1;
    memset(out, 0, sizeof(*out));
    out->empty = true;
    if (at == NULL || at->empty) return 0;
    memset(zeros, 0, sizeof(zeros));
    rc = fice_state_from_frame(scratch, self, at, delay, own_hist, n_hist,
                               NULL, NULL, 0, own_keys, delay > 0 ? zeros : NULL);
    if (rc != 0) return -1;
    *out = scratch->s;
    out->empty = false;
    return 0;
}

void fice_obs_project(FiceGame *scratch, const FiceFrame *at, int self,
                      int delay, const FiceKey *own_hist, int n_hist,
                      const FiceKey *own_keys, float *out) {
    FiceFrame present;
    float tmp[FICE_OBS_SIZE];
    assert(scratch != NULL && out != NULL);
    assert(self == 0 || self == 1);
    /* The whole vector is 728. This function writes the 212-float tail
     * the caller copies to entries 516-727. 516-727 stay zero in the
     * v4 builders, which have no game and no keys to project from. */
    memset(out, 0, (size_t)(FICE_OBS_V2_SIZE + 2) * sizeof(*out));
    out[FICE_OBS_V2_SIZE + 1] = (float)delay / 16.0f;
    if (fice_project_present(scratch, at, self, delay, own_hist, n_hist,
                             own_keys, &present) != 0 || present.empty) return;
    fice_obs_from_frame_pending(&present, self, NULL, NULL, tmp);
    memcpy(out, tmp, (size_t)FICE_OBS_V2_SIZE * sizeof(*out));
    out[FICE_OBS_V2_SIZE] = 1.0f;
    out[FICE_OBS_V2_SIZE + 1] = (float)delay / 16.0f;
}

/* Task 16.1b. Observation v6's appended block, entries 728 to 783 of `row`
 * (the caller has written 0 to 727, or leaves them). It reads only things the
 * policy may know: its own emitted keys, its macro history, its facing and
 * state in the delayed view.
 *   728..767  the command table's compressed lever list c[0..3], newest first,
 *             neutral frames skipped, over the last 30 keys: four 9-way one-hots
 *             (lever 1 to 9, 5 means the entry is absent) and four ages over 30.
 *   768..779  the macro history's one-hot extended to the four holds, three slots.
 *   780..783  the holds' legality in the delayed state (back in both states).
 * `keys` is oldest first and holds the keys applied up to and including the
 * previous frame. */
void fice_obs_fill_block(float *block, const FiceKey *keys, int n_keys, bool front, FiceState state,
                         const FicePending *pending) {
    int c[4] = {5, 5, 5, 5};
    int age[4] = {0, 0, 0, 0};
    int length = 0;
    int i, k, slot, hold;
    unsigned char legal[FICE_NUM_HOLDS];
    float *lever = block;
    memset(block, 0, sizeof(*block) * FICE_OBS_BLOCK_W);
    if (n_keys > FICE_INPUT_LIMIT) {
        keys += n_keys - FICE_INPUT_LIMIT;
        n_keys = FICE_INPUT_LIMIT;
    }
    for (i = n_keys - 1; i >= 0 && length < 3; --i) {
        int l = fice_lever(keys[i], front);
        if (l != c[length]) {
            if (c[length] != 5) length++;
            c[length] = l;
            age[length] = n_keys - 1 - i;
        }
    }
    for (k = 0; k < 4; ++k) {
        int l = c[k];
        if (l < 1 || l > 9) l = 5;
        lever[k * 9 + (l - 1)] = 1.0f;
        lever[36 + k] = l == 5 ? 0.0f : (float)age[k] / (float)FICE_INPUT_LIMIT;
    }
    if (pending != NULL) {
        int n_macros = pending->n_macros;
        int pad;
        if (n_macros < 0) n_macros = 0;
        if (n_macros > FICE_OBS_HIST_MACROS) n_macros = FICE_OBS_HIST_MACROS;
        pad = FICE_OBS_HIST_MACROS - n_macros;
        for (slot = pad; slot < FICE_OBS_HIST_MACROS; ++slot) {
            int action = pending->macros[slot - pad];
            if (action >= FICE_NUM_ISSUABLE && action < FICE_NUM_MACROS)
                block[(FICE_OBS_V6_MACRO - FICE_OBS_V6_LEVER) + slot * FICE_NUM_HOLDS
                      + (action - FICE_NUM_ISSUABLE)] = 1.0f;
        }
    }
    fice_hold_mask(state, 1, legal);
    for (hold = 0; hold < FICE_NUM_HOLDS; ++hold)
        block[(FICE_OBS_V6_LEGAL - FICE_OBS_V6_LEVER) + hold] = legal[hold] ? 1.0f : 0.0f;
}

void fice_obs_fill_v6(float *row, const FiceKey *keys, int n_keys, bool front, FiceState state,
                      const FicePending *pending) {
    fice_obs_fill_block(row + FICE_OBS_V6_LEVER, keys, n_keys, front, state, pending);
}

/* Task 16.1c. v7 is v4 plus the block at 516; the caller has written entries 0 to 515. */
void fice_obs_fill_v7(float *row, const FiceKey *keys, int n_keys, bool front, FiceState state,
                      const FicePending *pending) {
    fice_obs_fill_block(row + FICE_OBS_V7_BLOCK, keys, n_keys, front, state, pending);
}

/* Task 16.10a. The opponent-reading tracker (see fice.h). One update per delayed frame, in order. */
enum { READ_INTERRUPTED, READ_LANDED, READ_BLOCKED, READ_WHIFFED };

void fice_read_reset(FiceRead *r) {
    memset(r, 0, sizeof(*r));
    r->prev_frame = -1;
    r->prev_opp_action = -1;
    r->pend_class = -1;
}

static int read_class(FiceAction a) {
    if (a == FICE_A_STAND_D_DB_BB) return 0;
    if (a == FICE_A_STAND_F_D_DFB) return 1;
    if (a == FICE_A_CROUCH_A || a == FICE_A_STAND_B) return 2;
    return -1;
}

static int read_hit_stun(FiceAction a) {
    return a == FICE_A_STAND_RECOV || a == FICE_A_CROUCH_RECOV || a == FICE_A_AIR_RECOV
        || a == FICE_A_THROW_SUFFER;
}

static void read_resolve(FiceRead *r, int outcome) {
    int cls = r->pend_class;
    float weight;
    int k;
    r->n[cls] += r->n[cls] < 1000 ? 1 : 0;
    weight = 1.0f / (float)r->n[cls];
    if (weight < 0.2f) weight = 0.2f;
    for (k = 0; k < 4; ++k) r->share[cls][k] += weight * ((k == outcome ? 1.0f : 0.0f) - r->share[cls][k]);
    r->pend_class = -1;
}

/* A start in flight when the round (or the run of frames) ends has no deciding frame: blocked or landed if
 * the flags say so, otherwise it is dropped. */
static void read_close_round(FiceRead *r) {
    if (r->pend_class >= 0) {
        if (r->saw_guard) read_resolve(r, READ_BLOCKED);
        else if (r->saw_drop) read_resolve(r, READ_LANDED);
        else r->pend_class = -1;
    }
    r->prev_frame = -1;
    r->prev_opp_action = -1;
}

void fice_read_update_raw(FiceRead *r, bool empty, int32_t frame, FiceAction self_action,
                          FiceAction opp_action, int32_t opp_hp) {
    int cls;
    if (empty) {
        read_close_round(r);
        return;
    }
    /* frame < 0: the caller has no frame numbers (the env and the rollouts step every frame, so there is no
     * gap to see). A wire caller passes the frame: a repeat is ignored, a lower number is a new round, and a
     * jump is a gap (the real-time agent skipped frames), which drops the start in flight. */
    if (frame >= 0) {
        if (r->prev_frame >= 0) {
            if (frame == r->prev_frame) return;
            if (frame < r->prev_frame) read_close_round(r);
            else if (frame > r->prev_frame + 1) {
                r->gaps += frame - r->prev_frame - 1;
                r->pend_class = -1;
                r->prev_opp_action = -1;
            }
        }
        r->prev_frame = frame;
    }
    cls = read_class(self_action);
    if (r->pend_class >= 0) {
        if (fice_is_guard_recov(opp_action) && r->prev_opp_action >= 0
            && !fice_is_guard_recov((FiceAction)r->prev_opp_action)) r->saw_guard = 1;
        if (opp_hp < r->pend_opp_hp) r->saw_drop = 1;
        if (cls != r->pend_class) {
            if (read_hit_stun(self_action)) read_resolve(r, READ_INTERRUPTED);
            else if (r->saw_guard) read_resolve(r, READ_BLOCKED);
            else if (r->saw_drop) read_resolve(r, READ_LANDED);
            else read_resolve(r, READ_WHIFFED);
        }
    }
    if (r->pend_class < 0 && cls >= 0) {
        r->pend_class = cls;
        r->pend_opp_hp = opp_hp;
        r->saw_guard = 0;
        r->saw_drop = 0;
    }
    r->prev_opp_action = (int32_t)opp_action;
}

void fice_read_update(FiceRead *r, const FiceFrame *view, int self) {
    if (view->empty) fice_read_update_raw(r, true, 0, FICE_A_NEUTRAL, FICE_A_NEUTRAL, 0);
    else fice_read_update_raw(r, false, -1, view->f[self].action, view->f[self ^ 1].action,
                              view->f[self ^ 1].hp);
}

void fice_read_update_proto(FiceRead *r, const FiceProtoView *view, int self) {
    if (view->empty) fice_read_update_raw(r, true, 0, FICE_A_NEUTRAL, FICE_A_NEUTRAL, 0);
    else fice_read_update_raw(r, false, view->frame, view->f[self].action, view->f[self ^ 1].action,
                              view->f[self ^ 1].hp);
}

void fice_read_fill(const FiceRead *r, float *block) {
    int cls, k;
    memset(block, 0, sizeof(*block) * FICE_OBS_READ_W);
    for (cls = 0; cls < 3; ++cls) {
        int n = r->n[cls] < 8 ? r->n[cls] : 8;
        block[cls * 5] = (float)n / 8.0f;
        for (k = 0; k < 4; ++k) block[cls * 5 + 1 + k] = r->share[cls][k];
    }
    block[15] = r->pend_class >= 0 ? 1.0f : 0.0f;
}

/* ---- Task 18.2a. Observation v9: entries 264 to 751. See OBS_SPEC.md. ---- */

static void v9_put(float *out, int *index, float value) {
    out[(*index)++] = bounded(value);
}

/* One delayed snapshot, 32 floats, from the seat's side: 13 ego, 17 opponent, 2 global. */
static void snap_features(const FiceProtoView *view, int self, float *out) {
    const FiceProtoFighter *ego = &view->f[self];
    const FiceProtoFighter *opp = &view->f[self ^ 1];
    float sign = ego->front ? 1.0f : -1.0f;
    float cx = centre_x(ego), cy = centre_y(ego);
    float ox = centre_x(opp), oy = centre_y(opp);
    float centre = cx;
    float forward = ego->front ? 960.0f - centre : centre;
    float behind = ego->front ? centre : 960.0f - centre;
    int index = 0;
    int k;
    v9_put(out, &index, (float)ego->hp / 400.0f);
    v9_put(out, &index, (float)ego->energy / 300.0f);
    v9_put(out, &index, forward / 960.0f);
    v9_put(out, &index, behind / 960.0f);
    v9_put(out, &index, (640.0f - (float)ego->bottom) / 640.0f);
    v9_put(out, &index, (float)ego->speed_x * sign / 30.0f);
    v9_put(out, &index, (float)ego->speed_y / 30.0f);
    for (k = 0; k < 4; ++k) v9_put(out, &index, ego->state == (FiceState)k ? 1.0f : 0.0f);
    v9_put(out, &index, ego->control ? 1.0f : 0.0f);
    v9_put(out, &index, ego->hit_confirm ? 1.0f : 0.0f);
    v9_put(out, &index, (ox - cx) * sign / 960.0f);
    v9_put(out, &index, (oy - cy) / 640.0f);
    v9_put(out, &index, (float)opp->speed_x * sign / 30.0f);
    v9_put(out, &index, (float)opp->speed_y / 30.0f);
    v9_put(out, &index, (float)opp->hp / 400.0f);
    v9_put(out, &index, (float)opp->energy / 300.0f);
    for (k = 0; k < 4; ++k) v9_put(out, &index, opp->state == (FiceState)k ? 1.0f : 0.0f);
    v9_put(out, &index, opp->control ? 1.0f : 0.0f);
    v9_put(out, &index, (float)opp->remaining_frame / 60.0f);
    v9_put(out, &index, opp->has_attack ? 1.0f : 0.0f);
    for (k = 1; k <= 4; ++k) v9_put(out, &index, (opp->has_attack && opp->attack.attack_type == k) ? 1.0f : 0.0f);
    v9_put(out, &index, (ox > cx ? ox - cx : cx - ox) / 960.0f);
    v9_put(out, &index, 1.0f);
    assert(index == FICE_SNAP_W);
}

void fice_snap_reset(FiceSnap *s) {
    int i;
    assert(s != NULL);
    memset(s, 0, sizeof(*s));
    for (i = 0; i < FICE_SNAP_RING; ++i) s->frame[i] = -1;
}

void fice_snap_update_proto(FiceSnap *s, const FiceProtoView *view, int self) {
    int slot;
    assert(s != NULL && view != NULL && (self == 0 || self == 1));
    if (view->empty || view->frame < 0) return;
    slot = view->frame % FICE_SNAP_RING;
    s->frame[slot] = view->frame;
    snap_features(view, self, s->vec[slot]);
}

void fice_obs_fill_v9(float *row, const FiceProtoView *view, int self, const FiceKey *keys, int n_keys,
                      const int32_t *macros, int n_macros, const FiceSnap *snap, float live_control, int queue_rem) {
    float block[FICE_OBS_BLOCK_W];
    bool front;
    FiceState state;
    int i, k, slot, bit;
    assert(row != NULL && view != NULL && (self == 0 || self == 1));
    assert(n_keys >= 0 && n_macros >= 0 && (n_keys == 0 || keys != NULL) && (n_macros == 0 || macros != NULL));
    memset(row + FICE_OBS_V9_KEY, 0, (size_t)(FICE_OBS_V9_SIZE - FICE_OBS_V9_KEY) * sizeof(*row));
    /* 264..403: the last 20 applied own keys, oldest first, right-aligned. */
    if (n_keys > FICE_OBS_V9_KEYS) {
        keys += n_keys - FICE_OBS_V9_KEYS;
        n_keys = FICE_OBS_V9_KEYS;
    }
    for (slot = FICE_OBS_V9_KEYS - n_keys, i = 0; slot < FICE_OBS_V9_KEYS; ++slot, ++i)
        for (bit = 0; bit < 7; ++bit)
            row[FICE_OBS_V9_KEY + slot * 7 + bit] = (keys[i] & fice_key_bits[bit]) != 0 ? 1.0f : 0.0f;
    /* 404..613: the last 5 issued macros, one-hot over the 42, all zero when absent. */
    if (n_macros > FICE_OBS_V9_MACROS) {
        macros += n_macros - FICE_OBS_V9_MACROS;
        n_macros = FICE_OBS_V9_MACROS;
    }
    for (slot = FICE_OBS_V9_MACROS - n_macros, i = 0; slot < FICE_OBS_V9_MACROS; ++slot, ++i)
        if (macros[i] >= 0 && macros[i] < FICE_NUM_ISSUABLE)
            row[FICE_OBS_V9_MACRO + slot * FICE_NUM_ISSUABLE + macros[i]] = 1.0f;
    /* 614..653: the command table's compressed lever list, the same code as v6 and v7. */
    front = view->empty ? fice_empty_front(self) : view->f[self].front;
    state = view->empty ? FICE_S_STAND : view->f[self].state;
    fice_obs_fill_block(block, keys, n_keys, front, state, NULL);
    memcpy(row + FICE_OBS_V9_LEVER, block, FICE_OBS_V6_LEVER_W * sizeof(*row));
    /* 654..749: delayed snapshots at t-delay-4, -8, -12, oldest first. A slot that was empty, or is before the
     * round, stays zero (its valid float is the last of its 32). */
    if (snap != NULL && !view->empty && view->frame >= 0) {
        for (k = 0; k < FICE_SNAP_COUNT; ++k) {
            int frame = view->frame - (FICE_SNAP_COUNT - k) * FICE_SNAP_STRIDE;
            int at;
            if (frame < 0) continue;
            at = frame % FICE_SNAP_RING;
            if (snap->frame[at] != frame) continue;
            memcpy(row + FICE_OBS_V9_SNAP + k * FICE_SNAP_W, snap->vec[at], FICE_SNAP_W * sizeof(*row));
        }
    }
    if (queue_rem < 0) queue_rem = 0;
    row[FICE_OBS_V9_LIVE] = live_control != 0.0f ? 1.0f : 0.0f;
    row[FICE_OBS_V9_QUEUE] = (float)queue_rem / 3.0f;
}

/* ---- Task 18.2a. Training-only targets. Never written into an actor row. ---- */

void fice_obs_priv(const FiceGame *g, int seat, float out[FICE_PRIV_SIZE]) {
    float full[FICE_OBS_SIZE];
    assert(g != NULL && out != NULL && (seat == 0 || seat == 1));
    fice_obs_from_frame(&g->s, seat, full);
    memcpy(out, full, FICE_PRIV_SIZE * sizeof(*out));
}

/* 0 idle or move, 1 guard, 2 poke, 3 jump attack, 4 DB_BB, 5 DFB, 6 fireball or super, 7 recovery or down. */
static int aux_action_class(FiceAction a) {
    switch (a) {
    case FICE_A_STAND_GUARD: case FICE_A_CROUCH_GUARD: case FICE_A_AIR_GUARD:
        return 1;
    case FICE_A_STAND_D_DB_BB: case FICE_A_AIR_D_DB_BB:
        return 4;
    case FICE_A_STAND_F_D_DFB: case FICE_A_AIR_F_D_DFB:
        return 5;
    case FICE_A_STAND_D_DF_FA: case FICE_A_STAND_D_DF_FB: case FICE_A_STAND_D_DF_FC:
    case FICE_A_AIR_D_DF_FA: case FICE_A_AIR_D_DF_FB:
        return 6;
    case FICE_A_AIR_A: case FICE_A_AIR_B: case FICE_A_AIR_DA: case FICE_A_AIR_DB: case FICE_A_AIR_FA:
    case FICE_A_AIR_FB: case FICE_A_AIR_UA: case FICE_A_AIR_UB: case FICE_A_AIR_F_D_DFA: case FICE_A_AIR_D_DB_BA:
        return 3;
    case FICE_A_STAND_GUARD_RECOV: case FICE_A_CROUCH_GUARD_RECOV: case FICE_A_AIR_GUARD_RECOV:
    case FICE_A_STAND_RECOV: case FICE_A_CROUCH_RECOV: case FICE_A_AIR_RECOV: case FICE_A_CHANGE_DOWN:
    case FICE_A_DOWN: case FICE_A_RISE: case FICE_A_LANDING: case FICE_A_THROW_SUFFER: case FICE_A_THROW_HIT:
        return 7;
    case FICE_A_THROW_A: case FICE_A_THROW_B: case FICE_A_STAND_A: case FICE_A_STAND_B: case FICE_A_CROUCH_A:
    case FICE_A_CROUCH_B: case FICE_A_STAND_FA: case FICE_A_STAND_FB: case FICE_A_CROUCH_FA: case FICE_A_CROUCH_FB:
    case FICE_A_STAND_F_D_DFA: case FICE_A_STAND_D_DB_BA:
        return 2;
    default:
        return 0;
    }
}

void fice_obs_aux_target(const FiceGame *g, int seat, float out[FICE_AUX_SIZE]) {
    FiceProtoView view;
    const FiceProtoFighter *ego;
    const FiceProtoFighter *opp;
    float sign, cx, cy, centre, forward;
    int index = 0;
    int k;
    assert(g != NULL && out != NULL && (seat == 0 || seat == 1));
    memset(out, 0, FICE_AUX_SIZE * sizeof(*out));
    fice_proto_from_frame(&g->s, &view);
    if (view.empty) return;
    ego = &view.f[seat];
    opp = &view.f[seat ^ 1];
    sign = ego->front ? 1.0f : -1.0f;
    cx = centre_x(ego);
    cy = centre_y(ego);
    centre = cx;
    forward = ego->front ? 960.0f - centre : centre;
    v9_put(out, &index, (centre_x(opp) - cx) * sign / 960.0f);
    v9_put(out, &index, (centre_y(opp) - cy) / 640.0f);
    v9_put(out, &index, (float)opp->speed_x * sign / 30.0f);
    v9_put(out, &index, (float)opp->speed_y / 30.0f);
    for (k = 0; k < 4; ++k) v9_put(out, &index, opp->state == (FiceState)k ? 1.0f : 0.0f);
    v9_put(out, &index, (float)opp->remaining_frame / 60.0f);
    v9_put(out, &index, opp->has_attack ? 1.0f : 0.0f);
    for (k = 0; k < 5; ++k) v9_put(out, &index, (opp->has_attack && opp->attack.attack_type == k) ? 1.0f : 0.0f);
    for (k = 0; k < 8; ++k) v9_put(out, &index, aux_action_class(opp->action) == k ? 1.0f : 0.0f);
    v9_put(out, &index, forward / 960.0f);
    v9_put(out, &index, ego->control ? 1.0f : 0.0f);
    v9_put(out, &index, ego->hit_confirm ? 1.0f : 0.0f);
    for (k = 0; k < 4; ++k) v9_put(out, &index, ego->state == (FiceState)k ? 1.0f : 0.0f);
    v9_put(out, &index, (float)(ego->hp - opp->hp) / 400.0f);
    v9_put(out, &index, 1.0f);
    assert(index == FICE_AUX_SIZE);
}
