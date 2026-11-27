/* Task 9.3i. C definitions of the three symbols fice_policy.c calls.
 * pufferl.cu includes fice_obs.c and fice_wire.c, and nvcc compiles that
 * translation unit as C++, so those definitions are mangled. This file is
 * compiled as C and linked beside build/fice_policy_train.o. The copies in
 * the trainer TU stay C++ linkage: one name cannot be declared both ways.
 * Four symbols now. The values are the same macros the trainer TU compiles against. */
#include "fice.h"

int fice_obs_size(void) {
    return FICE_OBS_SIZE;
}

int fice_obs_spec_version(void) {
    return FICE_OBS_SPEC_VERSION;
}

/* Task 16.1c. fice_policy.c checks a sidecar's pair with fice_obs_width. Same table as fice_obs.c. */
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

int fice_abi_version(void) {
    return FICE_ABI_VERSION;
}

/* The trainer TU already declared these three with C++ linkage, so the
 * link check reads the C definitions through this name. */
void fice_policy_train_shim_values(int *obs_size, int *obs_spec, int *abi) {
    *obs_size = fice_obs_size();
    *obs_spec = fice_obs_spec_version();
    *abi = fice_abi_version();
}
