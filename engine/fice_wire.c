#include "fice.h"
#include "fice_guard.h"

#include <limits.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

enum { FICE_WIRE_ATTACK_BYTES = 40, FICE_WIRE_FIGHTER_BYTES = 215,
       FICE_WIRE_HEADER_BYTES = 9, FICE_WIRE_BYTES = 439 };

typedef struct { const unsigned char *data; size_t at; } Reader;

static int read_i32(Reader *reader, int32_t *out)
{
    uint32_t value;
    if (reader->at > FICE_WIRE_BYTES - 4U) return -1;
    value = (uint32_t)reader->data[reader->at] |
        ((uint32_t)reader->data[reader->at + 1U] << 8) |
        ((uint32_t)reader->data[reader->at + 2U] << 16) |
        ((uint32_t)reader->data[reader->at + 3U] << 24);
    reader->at += 4U;
    memcpy(out, &value, sizeof(*out));
    return 0;
}

static int read_bool(Reader *reader, bool *out)
{
    unsigned char value;
    if (reader->at >= FICE_WIRE_BYTES) return -1;
    value = reader->data[reader->at++];
    if (value > 1U) return -1;
    *out = value != 0U;
    return 0;
}

static int read_attack(Reader *reader, FiceAttack *attack)
{
    return read_i32(reader, &attack->current_hit_area.left) ||
        read_i32(reader, &attack->current_hit_area.right) ||
        read_i32(reader, &attack->current_hit_area.top) ||
        read_i32(reader, &attack->current_hit_area.bottom) ||
        read_i32(reader, &attack->speed_x) || read_i32(reader, &attack->speed_y) ||
        read_i32(reader, &attack->active) || read_i32(reader, &attack->current_frame) ||
        read_i32(reader, &attack->hit_damage) || read_i32(reader, &attack->attack_type);
}

static int read_fighter(Reader *reader, FiceProtoFighter *fighter)
{
    int slot;
    int32_t state;
    int32_t action;
    if (read_i32(reader, &fighter->hp) || read_i32(reader, &fighter->energy) ||
        read_i32(reader, &fighter->left) || read_i32(reader, &fighter->right) ||
        read_i32(reader, &fighter->top) || read_i32(reader, &fighter->bottom) ||
        read_i32(reader, &fighter->speed_x) || read_i32(reader, &fighter->speed_y) ||
        read_i32(reader, &fighter->remaining_frame) || read_i32(reader, &fighter->hit_count) ||
        read_i32(reader, &state) || read_i32(reader, &action) ||
        read_bool(reader, &fighter->front) || read_bool(reader, &fighter->control) ||
        read_bool(reader, &fighter->hit_confirm) || read_bool(reader, &fighter->has_attack) ||
        read_attack(reader, &fighter->attack)) return -1;
    if (state < FICE_S_STAND || state > FICE_S_DOWN || action < FICE_A_NEUTRAL || action >= FICE_NUM_ACTIONS) {
        return -1;
    }
    fighter->state = (FiceState)state;
    fighter->action = (FiceAction)action;
    for (slot = 0; slot < 3; ++slot) {
        if (read_bool(reader, &fighter->projectile_present[slot]) ||
            read_attack(reader, &fighter->projectile[slot])) return -1;
    }
    return 0;
}

static int decode(const void *buf, int len, FiceProtoView *view)
{
    Reader reader;
    unsigned char empty;
    if (buf == NULL || view == NULL || len != FICE_WIRE_BYTES) return -1;
    reader.data = (const unsigned char *)buf;
    reader.at = 0U;
    empty = reader.data[reader.at++];
    if (empty > 1U || read_i32(&reader, &view->frame) || read_i32(&reader, &view->round_frames) ||
        read_fighter(&reader, &view->f[0]) || read_fighter(&reader, &view->f[1]) || reader.at != FICE_WIRE_BYTES) {
        return -1;
    }
    view->empty = empty != 0U;
    return 0;
}

int fice_wire_size(void)
{
    return FICE_WIRE_BYTES;
}

int fice_obs_from_wire_pending(const void *buf, int len, int self, const FiceCtrl *ctrl,
                              const FicePending *pending, int super_cost, float *out)
{
    FiceProtoView view;
    if (out == NULL || (self != 0 && self != 1) || super_cost < 0) return -1;
    memset(&view, 0, sizeof(view));
    if (decode(buf, len, &view)) return -1;
    fice_obs_from_proto_pending(&view, self, ctrl, pending, super_cost, out);
    return 0;
}

int fice_obs_from_wire_ctrl(const void *buf, int len, int self, const FiceCtrl *ctrl, float *out)
{
    return fice_obs_from_wire_pending(buf, len, self, ctrl, NULL, 150, out);
}

int fice_obs_from_wire(const void *buf, int len, int self, float *out)
{
    return fice_obs_from_wire_ctrl(buf, len, self, NULL, out);
}

int fice_mask_from_wire_cost(const void *buf, int len, int player, int super_cost, unsigned char *mask)
{
    FiceProtoView view;
    if (mask == NULL || (player != 0 && player != 1) || super_cost < 0) return -1;
    memset(&view, 0, sizeof(view));
    if (decode(buf, len, &view)) return -1;
    if (view.empty) {
        fice_action_mask_empty(mask);
        return 0;
    }
    fice_action_mask_state(view.f[player].state, view.f[player].energy, super_cost, mask);
    return 0;
}

/* Task 16.1b. Observation v6's appended block from a wire record: the facing and
 * state are the delayed view's, the keys are the agent's own, oldest first. */
int fice_obs_fill_v6_wire(const void *buf, int len, int self, const FiceKey *keys, int n_keys,
                          const FicePending *pending, float *row)
{
    FiceProtoView view;
    bool front;
    FiceState state;
    if (row == NULL || (self != 0 && self != 1) || n_keys < 0 || (n_keys > 0 && keys == NULL)) return -1;
    memset(&view, 0, sizeof(view));
    if (decode(buf, len, &view)) return -1;
    front = view.empty ? fice_empty_front(self) : view.f[self].front;
    state = view.empty ? FICE_S_STAND : view.f[self].state;
    fice_obs_fill_v6(row, keys, n_keys, front, state, pending);
    return 0;
}

/* Task 16.1c. Observation v7's block (entries 516 to 571) from a wire record: the facing and
 * state are the delayed view's, the keys are the agent's own, oldest first. */
int fice_obs_fill_v7_wire(const void *buf, int len, int self, const FiceKey *keys, int n_keys,
                          const FicePending *pending, float *row)
{
    FiceProtoView view;
    bool front;
    FiceState state;
    if (row == NULL || (self != 0 && self != 1) || n_keys < 0 || (n_keys > 0 && keys == NULL)) return -1;
    memset(&view, 0, sizeof(view));
    if (decode(buf, len, &view)) return -1;
    front = view.empty ? fice_empty_front(self) : view.f[self].front;
    state = view.empty ? FICE_S_STAND : view.f[self].state;
    fice_obs_fill_v7(row, keys, n_keys, front, state, pending);
    return 0;
}

/* Task 16.10a. The opponent-reading tracker from wire records: one call per delayed frame, in order. */
int fice_read_size(void)
{
    return (int)sizeof(FiceRead);
}

int fice_read_update_wire(FiceRead *state, const void *buf, int len, int self)
{
    FiceProtoView view;
    if (state == NULL || (self != 0 && self != 1)) return -1;
    memset(&view, 0, sizeof(view));
    if (decode(buf, len, &view)) return -1;
    fice_read_update_proto(state, &view, self);
    return 0;
}

/* Task 18.2a. The v9 tracker and block from wire records. One call per delayed frame, in order: it feeds the
 * tracker the frame, then writes entries 264 to 751 of `row`. keys oldest first; macros the issued macros. */
int fice_snap_size(void)
{
    return (int)sizeof(FiceSnap);
}

void fice_snap_reset_buf(FiceSnap *state)
{
    if (state != NULL) fice_snap_reset(state);
}

int fice_obs_fill_v9_wire(FiceSnap *snap, const void *buf, int len, int self, const FiceKey *keys, int n_keys,
                          const int32_t *macros, int n_macros, float live_control, int queue_rem, float *row)
{
    FiceProtoView view;
    if (snap == NULL || row == NULL || (self != 0 && self != 1) || n_keys < 0 || n_macros < 0
        || (n_keys > 0 && keys == NULL) || (n_macros > 0 && macros == NULL)) return -1;
    memset(&view, 0, sizeof(view));
    if (decode(buf, len, &view)) return -1;
    fice_snap_update_proto(snap, &view, self);
    fice_obs_fill_v9(row, &view, self, keys, n_keys, macros, n_macros, snap, live_control, queue_rem);
    return 0;
}

int fice_read_gaps(const FiceRead *state)
{
    return state == NULL ? -1 : state->gaps;
}

/* Task 16.1b. The 46-wide mask. hold_enabled 1 writes the holds' legality (the
 * state's), 0 writes zeros. A net still ANDs its own flag. */
int fice_mask_macros_from_wire_cost(const void *buf, int len, int player, int super_cost,
                                    int hold_enabled, unsigned char *mask)
{
    FiceProtoView view;
    if (mask == NULL || (player != 0 && player != 1) || super_cost < 0) return -1;
    memset(&view, 0, sizeof(view));
    if (decode(buf, len, &view)) return -1;
    if (view.empty) {
        fice_action_mask_empty(mask);
        fice_hold_mask(FICE_S_STAND, hold_enabled, mask + FICE_NUM_ISSUABLE);
        return 0;
    }
    fice_action_mask_macros(view.f[player].state, view.f[player].energy, super_cost, hold_enabled, mask);
    return 0;
}

int fice_abi_version(void)
{
    return FICE_ABI_VERSION;
}

static void put_i32(unsigned char *wire, size_t offset, int32_t value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    wire[offset] = (unsigned char)(bits & 255u);
    wire[offset + 1u] = (unsigned char)((bits >> 8) & 255u);
    wire[offset + 2u] = (unsigned char)((bits >> 16) & 255u);
    wire[offset + 3u] = (unsigned char)((bits >> 24) & 255u);
}

static void put_attack(unsigned char *wire, size_t offset, const FiceAttack *attack, int present)
{
    if (!present) {
        put_i32(wire, offset + 28u, -1);
        return;
    }
    put_i32(wire, offset + 0u, attack->current_hit_area.left);
    put_i32(wire, offset + 4u, attack->current_hit_area.right);
    put_i32(wire, offset + 8u, attack->current_hit_area.top);
    put_i32(wire, offset + 12u, attack->current_hit_area.bottom);
    put_i32(wire, offset + 16u, attack->speed_x);
    put_i32(wire, offset + 20u, attack->speed_y);
    put_i32(wire, offset + 24u, attack->active);
    put_i32(wire, offset + 28u, attack->current_frame);
    put_i32(wire, offset + 32u, attack->hit_damage);
    put_i32(wire, offset + 36u, attack->attack_type);
}

/* The same edges the bridge packer writes, and the inverse of body_x/body_y. */
static void encode_body(const FiceFighter *f, int32_t *left, int32_t *right, int32_t *top, int32_t *bottom)
{
    const FiceHitArea *area = &f->data->motions[f->action].hit_area;
    if (f->front) {
        *left = f->x + area->left;
        *right = f->x + area->right;
    } else {
        *left = f->x + f->data->graphic_size_x - area->right;
        *right = f->x + f->data->graphic_size_x - area->left;
    }
    *top = f->y + area->top;
    *bottom = f->y + area->bottom;
}

int fice_wire_from_frame(const FiceFrame *frame, int seat, void *buf, int len)
{
    unsigned char *wire;
    int player;
    if (frame == NULL || buf == NULL || len != FICE_WIRE_BYTES) return -1;
    if (seat != 0 && seat != 1) return -1;
    if (!frame->empty && (frame->f[0].data == NULL || frame->f[1].data == NULL)) return -1;
    wire = (unsigned char *)buf;
    memset(wire, 0, (size_t)FICE_WIRE_BYTES);
    wire[0] = frame->empty ? 1u : 0u;
    put_i32(wire, 1u, frame->frame);
    put_i32(wire, 5u, frame->round_frames);
    for (player = 0; player < 2; ++player) {
        const FiceFighter *fighter = &frame->f[player];
        int32_t left = 0, right = 0, top = 0, bottom = 0;
        size_t base = (size_t)FICE_WIRE_HEADER_BYTES + (size_t)player * (size_t)FICE_WIRE_FIGHTER_BYTES;
        int slot;
        size_t off;
        if (!frame->empty) encode_body(fighter, &left, &right, &top, &bottom);
        put_i32(wire, base + 0u, fighter->hp);
        put_i32(wire, base + 4u, fighter->energy);
        put_i32(wire, base + 8u, left);
        put_i32(wire, base + 12u, right);
        put_i32(wire, base + 16u, top);
        put_i32(wire, base + 20u, bottom);
        put_i32(wire, base + 24u, fighter->speed_x);
        put_i32(wire, base + 28u, fighter->speed_y);
        put_i32(wire, base + 32u, fighter->remaining_frame);
        put_i32(wire, base + 36u, fighter->hit_count);
        put_i32(wire, base + 40u, (int32_t)fighter->state);
        put_i32(wire, base + 44u, (int32_t)fighter->action);
        wire[base + 48u] = fighter->front ? 1u : 0u;
        wire[base + 49u] = fighter->control ? 1u : 0u;
        wire[base + 50u] = fighter->hit_confirm ? 1u : 0u;
        wire[base + 51u] = fighter->has_attack ? 1u : 0u;
        put_attack(wire, base + 52u, &fighter->attack, fighter->has_attack ? 1 : 0);
        off = base + 92u;
        for (slot = 0; slot < 3; ++slot) {
            int present = frame->observer_proj_present[player][slot] ? 1 : 0;
            wire[off] = (unsigned char)present;
            put_attack(wire, off + 1u, &frame->observer_proj[player][slot], present);
            off += 41u;
        }
    }
    return 0;
}

static int32_t body_x(const FiceCharData *data, FiceAction action, bool front, int32_t left)
{
    const FiceHitArea *area = &data->motions[action].hit_area;
    if (front) return left - area->left;
    return left - data->graphic_size_x + area->right;
}

static int32_t body_y(const FiceCharData *data, FiceAction action, int32_t top)
{
    return top - data->motions[action].hit_area.top;
}

/* setting_* is what the next attack_set_parameters call consumes. The wire
 * only has the current, absolute hitbox. */
static void fill_hidden_attack(FiceAttack *attack, const FiceMotion *motion, int32_t x, int32_t y,
                               int32_t size, bool front)
{
    if (front) {
        attack->setting_hit_area.left = attack->current_hit_area.left - x;
        attack->setting_hit_area.right = attack->current_hit_area.right - x;
        attack->setting_speed_x = attack->speed_x;
    } else {
        attack->setting_hit_area.right = x + size - attack->current_hit_area.left;
        attack->setting_hit_area.left = x + size - attack->current_hit_area.right;
        attack->setting_speed_x = -attack->speed_x;
    }
    attack->setting_hit_area.top = attack->current_hit_area.top - y;
    attack->setting_hit_area.bottom = attack->current_hit_area.bottom - y;
    attack->setting_speed_y = attack->speed_y;
    if (motion == NULL) return;
    attack->guard_damage = motion->attack_guard_damage;
    attack->start_add_energy = motion->attack_start_add_energy;
    attack->hit_add_energy = motion->attack_hit_add_energy;
    attack->guard_add_energy = motion->attack_guard_add_energy;
    attack->give_energy = motion->attack_give_energy;
    attack->impact_x = motion->attack_impact_x;
    attack->impact_y = motion->attack_impact_y;
    attack->give_guard_recov = motion->attack_give_guard_recov;
    attack->down_prop = motion->attack_down_prop;
    attack->start_up = motion->attack_start_up;
}

static const FiceMotion *match_projectile(const FiceCharData *data, int32_t hit_damage, int32_t attack_type)
{
    int i;
    for (i = 0; i < FICE_NUM_ACTIONS; ++i) {
        const FiceMotion *motion = &data->motions[i];
        if (motion->attack_speed_x == 0 && motion->attack_speed_y == 0) continue;
        if (motion->attack_hit_damage == hit_damage && motion->attack_type == attack_type) return motion;
    }
    return NULL;
}

static int frame_from_wire(const FiceGame *g, const void *buf, int len, FiceFrame *out)
{
    FiceProtoView view;
    int player;
    if (g == NULL || out == NULL) return -1;
    if (g->s.f[0].data == NULL || g->s.f[1].data == NULL) return -1;
    memset(&view, 0, sizeof(view));
    memset(out, 0, sizeof(*out));
    if (decode(buf, len, &view)) return -1;
    out->empty = view.empty;
    out->frame = view.frame;
    out->round_frames = view.round_frames;
    /* The wire has no round counter. Round 1 is fice_init's value. */
    out->round = 1;
    if (view.empty) return 0;
    for (player = 0; player < 2; ++player) {
        const FiceProtoFighter *src = &view.f[player];
        const FiceCharData *data = g->s.f[player].data;
        FiceFighter *dst = &out->f[player];
        int slot;
        dst->data = data;
        dst->player_number = player == 0 ? true : false;
        dst->hp = src->hp;
        dst->energy = src->energy;
        dst->speed_x = src->speed_x;
        dst->speed_y = src->speed_y;
        dst->remaining_frame = src->remaining_frame;
        dst->hit_count = src->hit_count;
        /* "no combo in progress". The wire has no last_hit_frame. The
         * combo test in calculation_hit reads this zero. */
        dst->last_hit_frame = 0;
        dst->state = src->state;
        dst->action = src->action;
        dst->front = src->front;
        dst->control = src->control;
        dst->hit_confirm = src->hit_confirm;
        dst->has_attack = src->has_attack;
        dst->x = body_x(data, src->action, src->front, src->left);
        dst->y = body_y(data, src->action, src->top);
        if (src->has_attack) {
            dst->attack = src->attack;
            dst->attack.player_number = player == 0 ? true : false;
            dst->attack.observer_slot = -1;
            fill_hidden_attack(&dst->attack, &data->motions[src->action], dst->x, dst->y,
                               data->graphic_size_x, src->front);
        }
        for (slot = 0; slot < 3; ++slot) {
            FiceAttack attack;
            const FiceMotion *motion;
            if (!src->projectile_present[slot]) continue;
            if (out->n_proj >= FICE_MAX_PROJECTILES) break;
            attack = src->projectile[slot];
            attack.player_number = player == 0 ? true : false;
            attack.observer_slot = slot;
            motion = match_projectile(data, attack.hit_damage, attack.attack_type);
            /* setting_* is the owner's present position plus the current
             * hitbox. A projectile already in the deque is stepped from
             * speed and current_hit_area. The next attack_set_parameters
             * copies setting_* from the motion, not from this fill. */
            fill_hidden_attack(&attack, motion, dst->x, dst->y, data->graphic_size_x, src->front);
            out->observer_proj[player][slot] = attack;
            out->observer_proj_present[player][slot] = true;
            out->observer_proj_updates[player][slot] = true;
            out->observer_proj_live[player][slot] = true;
            /* The observer slot is one update ahead of the live deque. */
            attack.current_hit_area.left -= attack.speed_x;
            attack.current_hit_area.right -= attack.speed_x;
            attack.current_hit_area.top -= attack.speed_y;
            attack.current_hit_area.bottom -= attack.speed_y;
            attack.current_frame -= 1;
            out->proj[out->n_proj++] = attack;
        }
    }
    return 0;
}

int fice_state_from_wire(FiceGame *g, int seat, const void *present, int present_len, int delay,
                         const FiceKey *own_hist, int n_hist, const FiceKey *opp_hist,
                         const void *ring, int n_ring, const FiceKey *own_keys, const FiceKey *opp_keys)
{
    FiceFrame present_frame;
    FiceFrame *ring_frames = NULL;
    int wire = fice_wire_size();
    int i;
    int rc;
    if (n_ring < 0 || n_ring > 256) return -1;
    if (frame_from_wire(g, present, present_len, &present_frame)) return -1;
    if (present_frame.empty) return -1;
    if (n_ring > 0) {
        const unsigned char *bytes;
        if (ring == NULL) return -1;
        bytes = (const unsigned char *)ring;
        ring_frames = (FiceFrame *)calloc((size_t)n_ring, sizeof(*ring_frames));
        if (ring_frames == NULL) return -1;
        for (i = 0; i < n_ring; ++i) {
            if (frame_from_wire(g, bytes + (size_t)i * (size_t)wire, wire, &ring_frames[i])) {
                free(ring_frames);
                return -1;
            }
        }
    }
    rc = fice_state_from_frame(g, seat, &present_frame, delay, own_hist, n_hist, opp_hist,
                               ring_frames, n_ring, own_keys, opp_keys);
    free(ring_frames);
    return rc;
}

struct FiceProj {
    FiceGame scratch;
    FiceCharData chars[2];
    int ready;
};

FiceProj *fice_proj_new(void) {
    return (FiceProj *)calloc(1, sizeof(FiceProj));
}

void fice_proj_free(FiceProj *proj) {
    free(proj);
}

int fice_proj_load(FiceProj *proj, const char *chars_dir, const char *c1, const char *c2) {
    char err[256];
    FiceConfig cfg;
    if (proj == NULL || chars_dir == NULL || c1 == NULL || c2 == NULL) return -1;
    if (fice_load_char(chars_dir, c1, &proj->chars[0], err, (int)sizeof(err)) != 0) return -1;
    if (fice_load_char(chars_dir, c2, &proj->chars[1], err, (int)sizeof(err)) != 0) return -1;
    fice_config_default(&cfg);
    fice_init(&proj->scratch, &cfg, &proj->chars[0], &proj->chars[1]);
    proj->ready = 1;
    return 0;
}

/* Shared by fice_obs_project_wire and fice_project_wire_frame: rebuilds the
 * projected present into scratch->s. Returns -1 on a bad argument, 1 when the
 * wire is empty or the catch-up crosses a round end (no valid projection), and
 * 0 with the present in scratch->s. */
static int wire_project_state(FiceGame *scratch, const void *wire, int len, int self,
                              const FiceKey *own_keys, int n_own, int delay) {
    FiceKey own_hist[FICE_INPUT_LIMIT];
    FiceKey catch_up[256];
    FiceKey zeros[256];
    const unsigned char *bytes;
    uint32_t round_bits;
    int32_t round_frames;
    int n_hist = 0;
    int i;
    int rc;
    if (scratch == NULL || wire == NULL) return -1;
    if (self != 0 && self != 1) return -1;
    if (delay < 0 || delay > 256 || n_own < 0 || n_own > 4096) return -1;
    if (n_own > 0 && own_keys == NULL) return -1;
    if (len < FICE_WIRE_BYTES) return -1;
    bytes = (const unsigned char *)wire;
    if (bytes[0] != 0) return 1;
    memset(catch_up, 0, sizeof(catch_up));
    memset(zeros, 0, sizeof(zeros));
    if (n_own >= delay) {
        int start = n_own - delay;
        n_hist = start > FICE_INPUT_LIMIT ? FICE_INPUT_LIMIT : start;
        for (i = 0; i < n_hist; ++i) own_hist[i] = own_keys[start - n_hist + i];
        for (i = 0; i < delay; ++i) catch_up[i] = own_keys[start + i];
    }
    round_bits = (uint32_t)bytes[5] | ((uint32_t)bytes[6] << 8) |
        ((uint32_t)bytes[7] << 16) | ((uint32_t)bytes[8] << 24);
    memcpy(&round_frames, &round_bits, sizeof(round_frames));
    if (round_frames > 0) scratch->cfg.round_frames = round_frames;
    rc = fice_state_from_wire(scratch, self, wire, len, delay,
                              n_hist > 0 ? own_hist : NULL, n_hist,
                              NULL, NULL, 0,
                              delay > 0 ? catch_up : NULL, delay > 0 ? zeros : NULL);
    if (rc < 0) return -1;
    if (rc != 0) return 1;
    return 0;
}

int fice_obs_project_wire(FiceGame *scratch, const void *wire, int len, int self,
                          const FiceKey *own_keys, int n_own, int delay, float *out) {
    float tmp[FICE_OBS_SIZE];
    int rc;
    if (scratch == NULL || wire == NULL || out == NULL) return -1;
    if (self != 0 && self != 1) return -1;
    if (delay < 0 || delay > 256 || n_own < 0 || n_own > 4096) return -1;
    if (n_own > 0 && own_keys == NULL) return -1;
    if (len < FICE_WIRE_BYTES) return -1;
    memset(out, 0, (size_t)(FICE_OBS_V2_SIZE + 2) * sizeof(*out));
    out[FICE_OBS_V2_SIZE + 1] = (float)delay / 16.0f;
    rc = wire_project_state(scratch, wire, len, self, own_keys, n_own, delay);
    if (rc < 0) return -1;
    if (rc != 0) return 0;
    fice_obs_from_frame(&scratch->s, self, tmp);
    memcpy(out, tmp, (size_t)FICE_OBS_V2_SIZE * sizeof(*out));
    out[FICE_OBS_V2_SIZE] = 1.0f;
    out[FICE_OBS_V2_SIZE + 1] = (float)delay / 16.0f;
    return 0;
}

/* Task 16.0b. The same projection as fice_obs_project_wire, returning the
 * projected present frame. 0 valid (out is the frame), 1 not valid (out is
 * empty), -1 bad argument. The guard wrapper reads this and nothing truer. */
int fice_project_wire_frame(FiceGame *scratch, const void *wire, int len, int self,
                            const FiceKey *own_keys, int n_own, int delay, FiceFrame *out) {
    int rc;
    if (out == NULL) return -1;
    memset(out, 0, sizeof(*out));
    out->empty = true;
    rc = wire_project_state(scratch, wire, len, self, own_keys, n_own, delay);
    if (rc != 0) return rc;
    *out = scratch->s;
    out->empty = false;
    return 0;
}

/* Task 16.0b. The guard wrapper's decision, a pure function of the projected
 * present, the seat and the intended action. */
static int guard_centre(const FiceFighter *f) {
    const FiceMotion *m = &f->data->motions[f->action];
    int left = f->front ? f->x + m->hit_area.left : f->x + f->data->graphic_size_x - m->hit_area.right;
    int right = f->front ? f->x + m->hit_area.right : f->x + f->data->graphic_size_x - m->hit_area.left;
    return (left + right) / 2;
}

int fice_guard_replaceable(int intended) {
    switch (intended) {
    case 0: case 1: case 3: case 4: case 8: case 9: case 10:
    /* Task 16.1b. The four holds are non-attacks: the wrapper replaces them with its own key. */
    case FICE_HOLD_BACK: case FICE_HOLD_DOWN_BACK: case FICE_HOLD_FORWARD: case FICE_HOLD_DOWN: return 1;
    default: return 0;
    }
}

/* In a punish window the opponent cannot act: hit stun or any reaction
 * (*_RECOV that is not an attack's own recovery is how this engine names
 * them), guard recovery, down, or a recovery after an attack that is past its
 * active frames and not yet cancellable. */
static int guard_punish_window(const FiceFighter *o) {
    const FiceMotion *m = &o->data->motions[o->action];
    int elapsed;
    switch (o->action) {
    case FICE_A_STAND_RECOV: case FICE_A_CROUCH_RECOV: case FICE_A_AIR_RECOV:
    case FICE_A_STAND_GUARD_RECOV: case FICE_A_CROUCH_GUARD_RECOV: case FICE_A_AIR_GUARD_RECOV:
    case FICE_A_CHANGE_DOWN: case FICE_A_DOWN: case FICE_A_RISE: case FICE_A_THROW_SUFFER:
        return 1;
    default:
        break;
    }
    if (o->state == FICE_S_DOWN) return 1;
    if (m->attack_type < 1 || m->attack_type > 3 || m->attack_active <= 0) return 0;
    elapsed = m->frame_number - o->remaining_frame;
    if (elapsed <= m->attack_start_up + m->attack_active) return 0;
    if (m->cancel_able_frame >= 0 && elapsed >= m->cancel_able_frame) return 0;
    return 1;
}

int fice_guard_decide(int mode, int margin, const FiceFrame *proj, int seat, int intended,
                      FiceKey *key_out) {
    int info = 0;
    int dist;
    const FiceFighter *me, *opp;
    if (key_out != NULL) *key_out = 0;
    if (mode != FICE_GUARD_G1 && mode != FICE_GUARD_G2) return 0;
    if (proj == NULL || proj->empty || (seat != 0 && seat != 1)) return 0;
    me = &proj->f[seat];
    opp = &proj->f[1 - seat];
    dist = guard_centre(opp) - guard_centre(me);
    if (dist < 0) dist = -dist;
    if (dist > FICE_GUARD_POKE_CONTACT + margin) return 0;
    info |= FICE_GUARD_IN_RANGE;
    if (opp->state == FICE_S_AIR) info |= FICE_GUARD_OPP_AIR;
    if (guard_punish_window(opp)) info |= FICE_GUARD_PUNISH;
    if (mode == FICE_GUARD_G1) {
        if (!fice_guard_replaceable(intended)) return info;
    } else if (info & FICE_GUARD_PUNISH) {
        return info;
    }
    if (key_out != NULL) {
        FiceKey back = me->front ? FICE_KEY_L : FICE_KEY_R;
        *key_out = (info & FICE_GUARD_OPP_AIR) ? back : (FiceKey)(back | FICE_KEY_D);
    }
    return info | FICE_GUARD_OVERRIDE;
}

int fice_proj_obs(FiceProj *proj, const void *wire, int len, int self,
                  const FiceKey *own_keys, int n_own, int delay, float *out) {
    if (proj == NULL || !proj->ready) return -1;
    return fice_obs_project_wire(&proj->scratch, wire, len, self, own_keys, n_own, delay, out);
}

/* Task 16.0b. The bridge's guard decision from a wire record and its own key
 * history, the same inputs as fice_proj_obs. Returns the info bits, or -1. */
int fice_proj_guard(FiceProj *proj, const void *wire, int len, int self,
                    const FiceKey *own_keys, int n_own, int delay,
                    int mode, int margin, int intended, int *key_out) {
    FiceFrame frame;
    FiceKey key = 0;
    int rc, info;
    if (proj == NULL || !proj->ready || key_out == NULL) return -1;
    *key_out = 0;
    rc = fice_project_wire_frame(&proj->scratch, wire, len, self, own_keys, n_own, delay, &frame);
    if (rc < 0) return -1;
    if (rc > 0) return 0;
    info = fice_guard_decide(mode, margin, &frame, self, intended, &key);
    *key_out = (int)key;
    return info;
}
