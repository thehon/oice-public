#ifndef FICE_POLICY_H
#define FICE_POLICY_H

#include <stddef.h>

/* F6 Task 1: CheckpointPolicy, wrapping PufferLib's own puffercpu.c forward
 * pass (D2 -- one inference implementation, shared by the trainer, the CPU
 * eval harness and the bridge; never reimplemented in Python).
 *
 * A checkpoint is a bare float32[] with no header (PHASE4.md Appendix D).
 * fice_policy_load refuses to load one without a matching sidecar recording
 * the architecture it needs, and refuses again if that sidecar disagrees
 * with this build's fice_obs_size()/fice_abi_version()/
 * fice_obs_spec_version() (F6 D7). Three older pairs still load, each as a
 * prefix of the current vector: observation v2 (obs_spec 2, obs_size
 * FICE_OBS_V2_SIZE), observation v3 (obs_spec 3, obs_size 264), and
 * observation v4 (obs_spec 4, obs_size FICE_OBS_V4_SIZE). Any other spec
 * or width is refused with the same message.
 *
 * Task 8.4. "encoder" is optional: missing or "linear" is today's
 * bias-free matrix. "mlp" is Linear, GELU, Linear, LayerNorm, and the
 * sidecar abi must be FICE_ABI_MLP. A linear sidecar keeps abi
 * FICE_ABI_VERSION, so an s10 anchor still loads.
 *
 * Compiled separately from libfice.a on purpose: it pulls in
 * third_party/PufferLib/src/puffercpu.c, whose unused continuous-action
 * helpers (_randn/_gaussian_sample) carry function-local static state that
 * would trip engine/Makefile's "no mutable globals in libfice.a" invariant.
 * This file is linked only into libfice.so and standalone driver binaries
 * (engine/tests/env_eval.c; bridge/policy.py and tools/eval_bridge.py via
 * ctypes), never into libfice.a. See engine/Makefile.
 */

typedef struct FicePolicy FicePolicy;

/* Loads weights_path plus its mandatory sidecar: weights_path with a
 * trailing ".bin" replaced by ".json", or weights_path + ".json"
 * otherwise. Required sidecar fields: obs_size, hidden_size, num_layers,
 * act_sizes (a single-element array -- this project has one discrete
 * action head), obs_spec, abi, sampling ("argmax" or "sample"; see
 * fice_policy_act). "encoder" may be absent. On any mismatch -- a missing
 * sidecar, a disagreeing field, an unsupported sampling mode or encoder,
 * or a float count that does not match the declared architecture --
 * writes a message into err (when err != NULL and errlen > 0) and
 * returns NULL.
 */
FicePolicy *fice_policy_load(const char *weights_path, char *err, int errlen);

/* The sidecar's obs_spec. 2 is the accepted v2 prefix; the current engine
 * spec is what a checkpoint trained on this build records. */
int fice_policy_obs_spec(const FicePolicy *p);

/* Recurrent layout: num_layers vectors of hidden_size. 0 if p is NULL. */
int fice_policy_num_layers(const FicePolicy *p);
int fice_policy_hidden_size(const FicePolicy *p);

/* Zeroes the recurrent state. A round is the recurrent episode boundary:
 * call at match start and at every nonterminal round boundary. Does not
 * reseed the caller's sampling RNG. Training's episodes are one round, so
 * this matches fice_env_end_episode's terminals, which still fire only on
 * FICE_GAME_END. */
void fice_policy_reset(FicePolicy *p);

/* Task 8.1. Bytes of the recurrent state: every MinGRU layer's hidden
 * vector, then last_probs. save writes that many bytes; load reads them.
 * A NULL policy has size 0. */
size_t fice_policy_state_size(const FicePolicy *p);
void fice_policy_state_save(const FicePolicy *p, void *buf);
void fice_policy_state_load(FicePolicy *p, const void *buf);

/* Task 8.1b. One checkpoint, `rows` independent recurrent states, one
 * shared weight buffer. fice_policy_load stays the single-row loader and
 * its forward path is unchanged. rows < 1 fails. */
FicePolicy *fice_policy_load_batch(const char *weights_path, int rows, char *err, int errlen);

/* A batch policy that reads src's weights and does not free them.
 * src must outlive this policy. Used so search threads share one
 * read-only checkpoint. */
FicePolicy *fice_policy_batch_share(const FicePolicy *src, int rows);

/* The source weight object. Every share of one teacher returns the same
 * pointer. The distillation workspace keys on it, so a thread builds its
 * rollout nets once per teacher. */
const void *fice_policy_weight_buf(const FicePolicy *p);

/* Task 12.1. Heap this policy owns: the net, activations, recurrent
 * state, and per-row buffers. The weight buffer is not included. A share
 * and its teacher return the same pointer from fice_policy_weight_buf;
 * that buffer is process-wide and is not one env's memory. */
size_t fice_policy_private_bytes(const FicePolicy *p);

/* Runs rows 0..n-1. obs_rows[r] is a full fice_obs_size() observation,
 * or NULL to leave row r out of this pass. The net reads the first
 * obs_size floats of each present row. */
void fice_policy_forward_rows(FicePolicy *p, const float **obs_rows, int n);

/* One row's recurrent buffer, the same bytes fice_policy_state_save
 * writes for a single-row policy: every layer's hidden vector, then
 * that row's probabilities. */
void fice_policy_row_state_save(const FicePolicy *p, int row, void *buf);
void fice_policy_row_state_load(FicePolicy *p, int row, const void *buf);
void fice_policy_row_reset(FicePolicy *p, int row);

/* Sample or argmax row `row` of the last forward. Writes that row's
 * probabilities. Does not run the forward. */
int fice_policy_row_act(FicePolicy *p, int row, const unsigned char *mask, unsigned int *rng);

/* 18.4c. Row `row`'s masked softmax from its last fice_policy_row_act (FICE_NUM_MACROS floats). */
void fice_policy_row_probs(const FicePolicy *p, int row, float *out);
/* 18.4c. 1 when observing a frame advances state (a MinGRU net), 0 for a feedforward resmlp. */
int fice_policy_recurrent(const FicePolicy *p);

/* Action logits of one row of the last forward, not the fused value. */
void fice_policy_row_logits(const FicePolicy *p, int row, float *out);
/* Task 10.2c2. Sample from the probabilities restored by
 * fice_policy_row_state_load. Does not advance the recurrent state. */
int fice_policy_row_act_saved(FicePolicy *p, int row, const unsigned char *mask,
                              unsigned int *rng);

/* obs must hold fice_obs_size() floats (the delayed-frame observation for
 * this policy's own seat). The net reads the first obs_size of them: the
 * whole vector for a current-spec checkpoint, FICE_OBS_V4_SIZE for v4,
 * 264 for v3, FICE_OBS_V2_SIZE for v2.
 * mask must hold FICE_NUM_MACROS bytes in
 * fice_action_mask's layout (1 = legal). Returns the chosen issuable-action
 * index. Which of two things happens depends on the sidecar's "sampling"
 * field, decided once at fice_policy_load and fixed for the policy's
 * lifetime:
 *  - "argmax": masked argmax, deterministic, *rng is never read. The right
 *    choice for a repeatable playback (bridge/watch.py).
 *  - "sample": one masked-softmax draw from *rng (a seeded LCG, advanced in
 *    place -- never the global libc rand() puffercpu.c's own hard=0 path
 *    uses), matching the trainer's own sample_logits (pufferl.cu:871). This
 *    is the mode a real trained checkpoint's sidecar should declare: it is
 *    the only one under which repeated episodes against a deterministic
 *    engine and a deterministic opponent actually vary, which is what
 *    turns win_rate/mean_score into a real interval instead of one match
 *    reported n times (prfeedback.md M1). rng may be NULL only when the
 *    loaded sidecar says "argmax". */
int fice_policy_act(FicePolicy *p, const float *obs, const unsigned char *mask, unsigned int *rng);

/* Task 4.1b. Copies the masked softmax of the last fice_policy_act call
 * into out (FICE_NUM_MACROS floats). Zero where that call's mask was
 * zero. fice_policy_observe does not update it. */
void fice_policy_last_probs(const FicePolicy *p, float *out);

/* Action logits of the last forward (act or observe): FICE_NUM_MACROS
 * floats, the decoder row before the value. */
void fice_policy_last_logits(const FicePolicy *p, float *out);

/* Task 8.9. Writes the masked softmax of the last forward into last_probs.
 * fice_policy_observe advances the recurrent state and does not do this;
 * honest search calls it on an opponent decision so the recorded belief
 * distribution is the forward observe just ran. It does not sample. */
void fice_policy_store_probs(FicePolicy *p, const unsigned char *mask);

/* F7 Task 44. The same forward pass as fice_policy_act — encoder, mingru,
 * decoder — so the recurrent state advances, and then nothing else. No
 * sample, so *rng is never read and a non-NULL pointer is left unchanged.
 * rng may be NULL. mask is unused: there is no draw to restrict. This is
 * the three non-decision frames of a frame-cadence eval, where training
 * ran the forward pass and the env discarded the action. */
void fice_policy_observe(FicePolicy *p, const float *obs, const unsigned char *mask, unsigned int *rng);

/* F7 Task 30. The agreement check compares argmax actions. The sidecar may
 * say "sample"; that draw is a different RNG from the GPU's and is not the
 * forward-pass comparison. */
void fice_policy_force_argmax(FicePolicy *p);

void fice_policy_free(FicePolicy *p);

/* Task 9.3. Floats in a checkpoint of this architecture, the same count
 * load_weights checks against weights->size - 7. mlp is 0 or 1. */
int fice_policy_weight_count(int input_dim, int hidden, int layers, int mlp);
/* Task 18.2c2. The float count of an arch "resmlp" checkpoint (FICE_ABI_RESMLP), eval/research/18.2/DESIGN_RESMLP.md
 * section 2:
 * 2,774,528 for obs 752, hidden 512, 4 blocks. Always 46-wide. */
int fice_resmlp_weight_count(int obs_size, int hidden, int layers);
/* Task 18.2c2. Rows run through the net by act, observe and forward_rows since load. A resmlp's observe adds none. */
long fice_policy_forward_count(const FicePolicy *p);
/* Task 16.1b. The same for a 46-wide head. fice_policy_weight_count is a 42-wide file
 * (every checkpoint before the hold actions); a loaded policy's own buffer is the
 * 46-wide layout, and fice_policy_copy_weights takes either. */
int fice_policy_weight_count_macros(int input_dim, int hidden, int layers, int mlp);
/* 1 when this net may pick the four hold actions. A 42-wide checkpoint, or a
 * 46-wide one whose sidecar has no hold_actions, is 0; the policy ANDs that into
 * every mask it is given. */
int fice_policy_hold_actions(const FicePolicy *p);
/* The value output of the last forward (decoder row 46). */
float fice_policy_last_value(const FicePolicy *p);
void fice_policy_set_hold_actions(FicePolicy *p, int enabled);
/* Task 18.1c. The sidecar's cadence_mode (1 for "cc", 0 for "repeat" or absent) and use_live_control (0 when absent).
 * A policy that does not come from fice_policy_load reads 0 for both. */
int fice_policy_cadence_cc(const FicePolicy *p);
int fice_policy_use_live_control(const FicePolicy *p);

/* A stochastic policy with zero weights. The caller fills them with
 * fice_policy_copy_weights. Sampling is on, temperature is 1. */
FicePolicy *fice_policy_blank(int obs_size, int hidden, int layers, int obs_spec, int mlp);

/* Copy n floats into the weight buffer. n must be fice_policy_weight_count
 * of this policy. Does not touch the recurrent state. */
void fice_policy_copy_weights(FicePolicy *p, const float *src, int n);

#endif
