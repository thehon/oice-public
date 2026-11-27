#ifndef FICE_TEACHER_DIAG_H
#define FICE_TEACHER_DIAG_H
/* Task 10.2a/10.2b. Plain caller-owned diagnostic records. No pointers, no
 * live search memory, and no behavior change when diagnostics are off.
 *
 * FiceTeacherDiagCore is the scalar prefix shared by the training teacher
 * (FiceDistilDiag, engine/fice_distil_impl.h) and the deployed search
 * (FiceSearchDiag, engine/fice_search_impl.h). The versions are separate
 * because the two records have different fixed array capacities; `size`
 * names the struct the caller passed and `version` names the field set. */
#define FICE_TEACHER_DIAG_VERSION 1

/* Recurrent memory a rollout starts from. This is not the simulator-state
 * reconstruction: honest particles are reported separately in `particles`.
 * 10.2a's training teacher resets every rollout. 10.2b's deployed search
 * keeps the live accumulated state. Prefix replay is added by 10.2c2. */
enum {
    FICE_TEACHER_MEMORY_LIVE = 0,
    FICE_TEACHER_MEMORY_RESET = 1,
    FICE_TEACHER_MEMORY_PREFIX = 2
};

typedef struct {
    int version;            /* FICE_TEACHER_DIAG_VERSION */
    int size;               /* sizeof(FiceDistilDiag) or sizeof(FiceSearchDiag) */
    int k;                  /* candidates actually evaluated */
    int n;                  /* rollouts per candidate actually evaluated */
    int starts;             /* starting states: 1 live/reset, honest_p for search */
    int horizon;            /* rollout frames actually used */
    unsigned int seed;      /* base seed handed to the teacher */
    int initial_memory;     /* FICE_TEACHER_MEMORY_* */
    int informative;        /* any nonzero target bonus, or differing candidate Q */
    int chosen_action;      /* the teacher's selected action */
    int chosen_index;       /* index into candidate[0..k), -1 if k == 0 */
    int particles;         /* 0 when the teacher has no particle set */
    int lead;               /* async lead frames; 0 for the training teacher */
    int has_bonus;          /* 1 only when bonus[] is a composed target */
    float qbar;             /* prior-weighted candidate mean, when has_bonus */
    float q_scale;          /* HP scale actually used, 0 when not applicable */
} FiceTeacherDiagCore;

#endif
