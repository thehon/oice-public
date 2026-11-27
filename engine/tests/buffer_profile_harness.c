/* 14P.0b. The reduction the trainer calls, compiled on its own. */
#define _POSIX_C_SOURCE 200809L
#include "buffer_profile.h"

#include <stdio.h>
#include <string.h>
#include <time.h>

static int fail(const char *msg) {
    fprintf(stderr, "buffer_profile: %s\n", msg);
    return 1;
}

int main(void) {
    float uneven[4] = {1.0f, 1.0f, 1.0f, 100.0f};
    float one[1] = {100.0f};
    float packed[8];
    BufferReduce slow, alone, legacy_check;
    BufferCallCounts counts;
    struct timespec a, b;
    volatile float sink = 0.0f;
    double off_ns, on_ns, extra_ns;
    int i, reps = 200000;
    int stride = 2;

    slow = buffer_profile_reduce_list(uneven, 4);
    if (!(slow.maximum == 100.0f)) return fail("slow maximum hidden");
    if (!(slow.mean < 30.0f)) return fail("mean was not low");
    if (!(slow.mean == buffer_profile_legacy_mean(uneven, 4))) return fail("mean left the legacy figure");
    alone = buffer_profile_reduce_list(one, 1);
    if (!(alone.sum == 100.0f && alone.mean == 100.0f && alone.maximum == 100.0f))
        return fail("one buffer did not match itself");
    if (!(slow.maximum == alone.maximum)) return fail("maximum did not match the one-buffer reference");

    memset(packed, 0, sizeof(packed));
    for (i = 0; i < 4; i++) packed[i * stride + 1] = uneven[i];
    legacy_check = buffer_profile_reduce(packed, 4, stride, 1);
    if (!(legacy_check.maximum == slow.maximum && legacy_check.sum == slow.sum))
        return fail("strided reduction disagreed");

    memset(&counts, 0, sizeof(counts));
    buffer_profile_request(&counts);
    buffer_profile_note(&counts, BUFFER_CALL_WARMUP);
    buffer_profile_request(&counts);
    buffer_profile_note(&counts, BUFFER_CALL_SERVED);
    buffer_profile_work(&counts, 3, 2, 4, 1000);
    buffer_profile_note(&counts, BUFFER_CALL_TERMINAL);
    buffer_profile_note(&counts, BUFFER_CALL_FAILED);
    if (counts.warmup != 1 || counts.served != 1 || counts.terminal != 1 || counts.failed != 1)
        return fail("call counts");
    if (counts.requests != 2) return fail("requests");
    if (counts.sim_frames != 24 || counts.infer_requests != 8 || counts.active_rows != 6)
        return fail("rollout work");
    if (counts.peak_bytes != 1000) return fail("peak bytes");
    buffer_profile_work(&counts, 1, 1, 1, 50);
    if (counts.peak_bytes != 1000 || counts.active_rows != 6) return fail("peak moved backwards");

    clock_gettime(CLOCK_MONOTONIC, &a);
    for (i = 0; i < reps; i++) sink += buffer_profile_legacy_mean(uneven, 4);
    clock_gettime(CLOCK_MONOTONIC, &b);
    off_ns = ((double)(b.tv_sec - a.tv_sec) * 1e9 + (double)(b.tv_nsec - a.tv_nsec)) / (double)reps;
    clock_gettime(CLOCK_MONOTONIC, &a);
    for (i = 0; i < reps; i++) {
        BufferReduce reduced = buffer_profile_reduce_list(uneven, 4);
        sink += reduced.sum + reduced.maximum;
    }
    clock_gettime(CLOCK_MONOTONIC, &b);
    on_ns = ((double)(b.tv_sec - a.tv_sec) * 1e9 + (double)(b.tv_nsec - a.tv_nsec)) / (double)reps;
    extra_ns = on_ns - off_ns;
    (void)sink;
    printf("max %.1f mean %.4f one_max %.1f off_ns %.3f on_ns %.3f extra_ns %.3f\n",
           slow.maximum, slow.mean, alone.maximum, off_ns, on_ns, extra_ns);
    return 0;
}
