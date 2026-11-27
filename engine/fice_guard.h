#ifndef FICE_GUARD_H
#define FICE_GUARD_H
/* Task 16.0b. Guard wrapper declarations. Kept out of fice.h, which the 14.x
 * manifests pin by hash. Include after fice.h (or fice_core.h). */
/* Task 16.0b. Guard wrapper (G1, G2). FICE_GUARD_POKE_CONTACT is the measured
 * contact range, eval/research/16.0a/contact_range.json (a test checks it). */
#define FICE_GUARD_POKE_CONTACT 145
enum { FICE_GUARD_OFF = 0, FICE_GUARD_G1 = 1, FICE_GUARD_G2 = 2 };
enum { FICE_GUARD_IN_RANGE = 1, FICE_GUARD_PUNISH = 2, FICE_GUARD_OPP_AIR = 4,
       FICE_GUARD_OVERRIDE = 8 };
/* Task 16.1b. fice_mask_from_wire_cost's 46-wide form (the four holds' legality
 * appended); exported for the bridge. */
int fice_mask_macros_from_wire_cost(const void *buf, int len, int player, int super_cost,
                                    int hold_enabled, unsigned char *mask);
int fice_obs_fill_v6_wire(const void *buf, int len, int self, const FiceKey *keys, int n_keys,
                          const FicePending *pending, float *row);
int fice_obs_fill_v7_wire(const void *buf, int len, int self, const FiceKey *keys, int n_keys,
                          const FicePending *pending, float *row);
int fice_read_size(void);
int fice_read_update_wire(FiceRead *state, const void *buf, int len, int self);
int fice_read_gaps(const FiceRead *state);
int fice_project_wire_frame(FiceGame *scratch, const void *wire, int len, int self,
                            const FiceKey *own_keys, int n_own, int delay, FiceFrame *out);
int fice_guard_replaceable(int intended);
/* Returns the info bits. *key_out is the key to hold on all four frames when
 * FICE_GUARD_OVERRIDE is set. Reads only the projected present. */
int fice_guard_decide(int mode, int margin, const FiceFrame *proj, int seat, int intended,
                      FiceKey *key_out);
int fice_proj_guard(FiceProj *proj, const void *wire, int len, int self,
                    const FiceKey *own_keys, int n_own, int delay,
                    int mode, int margin, int intended, int *key_out);
#endif
