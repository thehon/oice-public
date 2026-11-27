/* Task 9.3i. The trainer's link, without nvcc: this TU includes the env
 * header and the distillation search the way pufferl.cu does, so the
 * embedded fice_obs.c and fice_wire.c are C++. fice_policy_train.o is C
 * and needs C names for fice_obs_size, fice_obs_spec_version, and
 * fice_abi_version. The shim provides them. Without it this link fails
 * the way the s30a73 canary did. */
#include "fice.h"
#include "fice_distil_impl.h"
#include "fice_search_impl.h"

#include <stdio.h>

extern "C" void fice_policy_train_shim_values(int *obs_size, int *obs_spec, int *abi);

int main(void) {
    int obs_size = 0, obs_spec = 0, abi = 0;
    FicePolicy *pol;

    fice_policy_train_shim_values(&obs_size, &obs_spec, &abi);
    if (obs_size != FICE_OBS_SIZE || obs_spec != FICE_OBS_SPEC_VERSION || abi != FICE_ABI_VERSION) {
        fprintf(stderr, "shim %d %d %d, trainer macros %d %d %d\n",
            obs_size, obs_spec, abi, FICE_OBS_SIZE, FICE_OBS_SPEC_VERSION, FICE_ABI_VERSION);
        return 1;
    }
    /* The trainer TU's own copies, compiled in from fice_obs.c and fice_wire.c. */
    if (fice_obs_size() != FICE_OBS_SIZE || fice_obs_spec_version() != FICE_OBS_SPEC_VERSION
        || fice_abi_version() != FICE_ABI_VERSION) {
        fprintf(stderr, "trainer TU %d %d %d, macros %d %d %d\n",
            fice_obs_size(), fice_obs_spec_version(), fice_abi_version(),
            FICE_OBS_SIZE, FICE_OBS_SPEC_VERSION, FICE_ABI_VERSION);
        return 1;
    }

    pol = fice_policy_blank(FICE_OBS_SIZE, 8, 1, FICE_OBS_SPEC_VERSION, 0);
    if (pol == NULL) {
        fprintf(stderr, "fice_policy_blank returned NULL\n");
        return 1;
    }
    /* The address keeps the search in this TU. A NULL bonus returns
     * before it reads the env or the policy. */
    {
        void (*write)(Env *, void *, int, unsigned int, float *) = fice_distil_bonus;
        volatile void *keep_fn = (void *)write;
        (void)keep_fn;
        write(NULL, pol, 0, 1u, NULL);
    }
    fice_policy_free(pol);
    /* Task 12.1. The same ops table pufferl.cu installs. A signature
     * drift fails this TU the way it would fail the trainer. */
    fice_frozen_ops.create = fice_search_create_shared;
    fice_frozen_ops.set_clock = fice_search_set_clock;
    fice_frozen_ops.set_match = fice_search_set_match;
    fice_frozen_ops.set_lead = fice_search_set_lead;
    fice_frozen_ops.set_lead_inline = fice_search_set_lead_inline;
    fice_frozen_ops.prepare = fice_search_prepare;
    fice_frozen_ops.set_episode = fice_search_set_episode;
    fice_frozen_ops.round_reset = fice_search_round_reset;
    fice_frozen_ops.observe = fice_search_observe;
    fice_frozen_ops.begin = fice_search_begin;
    fice_frozen_ops.decide = fice_search_decide;
    fice_frozen_ops.last_kind = fice_search_last_kind;
    fice_frozen_ops.last_ms = fice_search_last_ms;
    fice_frozen_ops.free_search = fice_search_free;
    fice_frozen_ops.honest_misses = fice_search_honest_misses;
    if (fice_frozen_ops.set_lead_inline == NULL || fice_frozen_ops.create == NULL) {
        fprintf(stderr, "frozen search ops were not installed\n");
        return 1;
    }
    printf("train-link-check ok\n");
    return 0;
}
