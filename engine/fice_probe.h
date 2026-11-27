#ifndef FICE_PROBE_H
#define FICE_PROBE_H
/* Task 10.2c2-c4. Opaque row-oriented adapter around the search's honest
 * reconstruction and the wide diagnostic evaluator. The record layout is
 * FiceProbeDiag in engine/fice_distil_impl.h; this header keeps it opaque to
 * callers that only pass a ctypes buffer. */
#include <stddef.h>
#include "fice_teacher_diag.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct FiceProbe FiceProbe;

FiceProbe *fice_probe_create(const char *self_weights, const char *opp_weights,
                             const char *chars_dir, const char *c1, const char *c2,
                             int seat, unsigned int seed, int honest_p, int threads,
                             int bot);
void fice_probe_free(FiceProbe *p);

/* One match round. `round` 0 resets the match; later rounds call
 * fice_start_round. Both the truth replay and the honest search reset. */
int fice_probe_round_start(FiceProbe *p, int round);
int fice_probe_set_match(FiceProbe *p, int rounds, int round_frames);

/* Truth replay: apply the two issued keys for one frame. Returns 0 while the
 * round continues, 1 when it ends, and -1 on a bad handle. */
int fice_probe_step_keys(FiceProbe *p, int key0, int key1);

/* Reviewer R2-prep. Overwrite one player's controller context and
 * history, then rebuild the truth observations. */
int fice_probe_set_context(FiceProbe *p, int player, int action, int key, int phase,
                           int valid, const int *keys, int nkeys,
                           const int *macros, int nmacros);

/* The recorded behaviour seat's chosen macro, for the truth observation's
 * controller context. Does not affect the simulator. */
int fice_probe_set_action(FiceProbe *p, int action);

/* Bridge-visible history: one wire/controller call per frame from the round
 * reset. Feeds the honest reconstruction. */
int fice_probe_observe(FiceProbe *p, const void *wire, int wire_len,
                       int own_key, const void *ctrl);

/* Reviewer R2-prep. Copy the truth replay's observation for `player`. */
int fice_probe_truth_obs(const FiceProbe *p, int player, float *out, int n);

/* Run a union of top-K, greedy and the fixed defensive set. `crn` nonzero
 * gives rollout n the same learner and opponent streams for every
 * candidate (the two seats keep distinct streams); zero keeps the
 * independent-stream default. */
int fice_probe_run(FiceProbe *p, int k, int n, int h, int memory,
                   int state_mode, int opponent_mode, int crn,
                   const void *self_state, size_t self_len,
                   const void *opp_state, size_t opp_len,
                   const int *extra, int n_extra,
                   unsigned int seed, void *out, size_t out_len);

/* Explicit legal/unique candidate list. */
int fice_probe_run_list(FiceProbe *p, int k, int n, int h, int memory,
                        int state_mode, int opponent_mode, int crn,
                        const void *self_state, size_t self_len,
                        const void *opp_state, size_t opp_len,
                        const int *candidates, int ncand,
                        unsigned int seed, void *out, size_t out_len);

/* Task 15.3a.3. The same explicit list plus per-branch damage timing, in the
 * versioned FiceProbeBranchDiag (engine/fice_distil_impl.h). `out_len` must
 * hold the whole record, else -1. */
int fice_probe_run_branches(FiceProbe *p, int k, int n, int h, int memory,
                            int state_mode, int opponent_mode, int crn,
                            const void *self_state, size_t self_len,
                            const void *opp_state, size_t opp_len,
                            const int *candidates, int ncand,
                            unsigned int seed, void *out, size_t out_len);

#ifdef __cplusplus
}
#endif
#endif
