/* Task 18.3b. Observation rows for behavioural cloning, built from a recorded game's key streams and labels.
 *
 * A clone is trained on the rows the cc training env would show a seat that played the recorded actions: obs spec
 * 9, delay 14, cadence cc, use_live_control 0 (18.3b.1: or 1, set by fice_bc_set_live_control).
 * The Java replay carries keys, not observations (18.0b reviewer note
 * 1), so this header steps a FiceGame through both seats' recorded keys and rebuilds the target seat's row after
 * every frame exactly as the env's fice_env_observations does for a spec-9 row: the v3 block from the delayed view
 * with the seat's control echo and pending history, then fice_obs_fill_v9 with the seat's applied keys, issued
 * macros, snapshot tracker and a queue remainder.
 *
 * What the labels stand in for. The env records the macro a seat issued (latched action, the three-deep and five-
 * deep macro histories) and the control echo of the last emitted key; here the macro is the recorded cc_action_id
 * (-1, a key pattern that matches no macro, stands in as NEUTRAL, which is what the env records for an action its
 * mask refuses) and the key is the bot's real one. A frame is a decision when the recorded is_decision says so;
 * the draining frames of a 3-key macro are not. engine/tests/test_bc_materialize.c plays the real cc env against
 * this code and compares every row bit for bit.
 *
 * Include after fice.h (the engine's, or the env's through fice_core.h). Plain C, no allocation.
 * */
#ifndef FICE_BC_OBS_H
#define FICE_BC_OBS_H

#include <string.h>

typedef struct {
    int seat;
    int action_repeat;
    FiceKey keys9[FICE_INPUT_LIMIT];
    int n_keys9;
    int32_t macro9[FICE_OBS_V9_MACROS];
    int n_macro9;
    FiceKey hist_key[FICE_OBS_HIST_KEYS];
    int hist_nkey;
    int hist_macro[FICE_OBS_HIST_MACROS];
    int hist_nmacro;
    int latched_action;
    FiceKey ctrl_key;
    int ctrl_phase;
    bool ctrl_emitted;
    int cc_pos;
    int cc_len;
    int use_live_control;   /* 18.3b.1: 1 fills v9's live-control entry from the live fighter, as the env does */
    FiceSnap snap;
} FiceBcSeat;

/* The env's fice_env_reset_round_control, for the one seat this header follows. */
static inline void fice_bc_round_reset(FiceBcSeat *s) {
    int i;
    s->n_keys9 = 0;
    memset(s->keys9, 0, sizeof(s->keys9));
    s->n_macro9 = 0;
    memset(s->macro9, 0, sizeof(s->macro9));
    s->hist_nkey = 0;
    memset(s->hist_key, 0, sizeof(s->hist_key));
    s->hist_nmacro = 0;
    for (i = 0; i < FICE_OBS_HIST_MACROS; ++i) s->hist_macro[i] = -1;
    s->latched_action = 0;
    s->ctrl_key = 0;
    s->ctrl_phase = 0;
    s->ctrl_emitted = false;
    s->cc_pos = 0;
    s->cc_len = 0;
    fice_snap_reset(&s->snap);
}

static inline void fice_bc_init(FiceBcSeat *s, int seat, int action_repeat) {
    memset(s, 0, sizeof(*s));
    s->seat = seat;
    s->action_repeat = action_repeat;
    fice_bc_round_reset(s);
}

/* 18.3b.1. The env's use_live_control for this seat's rows: the v9 live-control entry is the live (undelayed)
 * fighter's control flag when on, 0 when off. Set after fice_bc_init; a round reset keeps it. */
static inline void fice_bc_set_live_control(FiceBcSeat *s, int on) { s->use_live_control = on ? 1 : 0; }

/* Whether the seat's next frame is a decision: its queue is empty. The recorded is_decision must agree. */
static inline bool fice_bc_decides(const FiceBcSeat *s) { return s->cc_pos >= s->cc_len; }

/* The env's observation step for a spec-9 row, written to row[FICE_OBS_V9_SIZE]. Feeds the snapshot tracker, so
 * call it once per frame, including draining frames, in order, exactly as the env builds a row after every step. */
static inline void fice_bc_observe(FiceBcSeat *s, const FiceGame *g, float *row) {
    const FiceFrame *view = fice_delayed_view(g);
    float full[FICE_OBS_SIZE];
    FiceCtrl ctrl;
    FicePending pending;
    FiceProtoView proto;
    int slot;
    int rem = s->cc_len - s->cc_pos;
    ctrl.action = s->latched_action;
    ctrl.key = s->ctrl_key;
    ctrl.phase = s->ctrl_phase;
    ctrl.action_repeat = s->action_repeat;
    ctrl.valid = s->ctrl_emitted;
    memset(&pending, 0, sizeof(pending));
    pending.n_keys = s->hist_nkey;
    pending.n_macros = s->hist_nmacro;
    for (slot = 0; slot < s->hist_nkey; ++slot) pending.keys[slot] = s->hist_key[slot];
    for (slot = 0; slot < s->hist_nmacro; ++slot) pending.macros[slot] = s->hist_macro[slot];
    fice_obs_from_frame_pending(view, s->seat, &ctrl, &pending, full);
    memcpy(row, full, (size_t)FICE_OBS_V3_SIZE * sizeof(float));
    fice_proto_from_frame(view, &proto);
    fice_snap_update_proto(&s->snap, &proto, s->seat);
    fice_obs_fill_v9(row, &proto, s->seat, s->n_keys9 > 0 ? s->keys9 : NULL, s->n_keys9, s->macro9, s->n_macro9,
                     &s->snap, s->use_live_control && g->s.f[s->seat].control ? 1.0f : 0.0f, rem > 0 ? rem : 0);
}

/* The legal-action mask the env builds with the row (fice_env_observations): the 42 motions from the delayed view,
 * the four holds off. A decision row's label has to be legal under it for a masked cross-entropy to be finite. */
static inline void fice_bc_mask(const FiceBcSeat *s, const FiceGame *g, unsigned char mask[FICE_NUM_MACROS]) {
    const FiceFrame *view = fice_delayed_view(g);
    if (view->empty) fice_action_mask_empty(mask);
    else fice_action_mask(&view->f[s->seat], mask);
    fice_hold_mask(view->empty ? FICE_S_STAND : view->f[s->seat].state, false, mask + FICE_NUM_ISSUABLE);
}

/* The env's fice_env_cc_issue plus the key push of the step that follows, for the recorded frame: `decision` and
 * `label` from the export, `key` the seat's real key this frame. Call after fice_bc_observe and before fice_step. */
static inline void fice_bc_issue(FiceBcSeat *s, const FiceGame *g, int decision, int label, FiceKey key) {
    if (decision) {
        const FiceFrame *view = fice_delayed_view(g);
        bool front = view->empty ? fice_empty_front(s->seat) : view->f[s->seat].front;
        FiceKey scratch[3];
        int n;
        int action = label >= 0 && label < FICE_NUM_ISSUABLE ? label : 0;
        s->latched_action = action;
        if (s->n_macro9 >= FICE_OBS_V9_MACROS) {
            memmove(s->macro9, s->macro9 + 1, (FICE_OBS_V9_MACROS - 1) * sizeof(s->macro9[0]));
            s->macro9[FICE_OBS_V9_MACROS - 1] = action;
        } else {
            s->macro9[s->n_macro9++] = action;
        }
        if (s->hist_nmacro >= FICE_OBS_HIST_MACROS) {
            memmove(s->hist_macro, s->hist_macro + 1, (FICE_OBS_HIST_MACROS - 1) * sizeof(s->hist_macro[0]));
            s->hist_macro[FICE_OBS_HIST_MACROS - 1] = action;
        } else {
            s->hist_macro[s->hist_nmacro++] = action;
        }
        n = fice_cc_keys(action, front, scratch);
        s->cc_len = n;
        s->cc_pos = 0;
    }
    if (s->cc_pos < s->cc_len) s->cc_pos++;
    s->ctrl_emitted = true;
    s->ctrl_key = key;
    s->ctrl_phase = s->cc_pos - 1;
    if (s->n_keys9 >= FICE_INPUT_LIMIT) {
        memmove(s->keys9, s->keys9 + 1, (FICE_INPUT_LIMIT - 1) * sizeof(s->keys9[0]));
        s->n_keys9 = FICE_INPUT_LIMIT - 1;
    }
    s->keys9[s->n_keys9++] = key;
    if (s->hist_nkey >= FICE_OBS_HIST_KEYS) {
        memmove(s->hist_key, s->hist_key + 1, (size_t)(FICE_OBS_HIST_KEYS - 1) * sizeof(s->hist_key[0]));
        s->hist_key[FICE_OBS_HIST_KEYS - 1] = key;
        s->hist_nkey = FICE_OBS_HIST_KEYS;
    } else {
        s->hist_key[s->hist_nkey++] = key;
    }
}

#endif
