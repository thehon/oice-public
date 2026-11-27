#include "../fice.h"
#include <stdio.h>

/* Task 12.1. sizeof here is the game, not one frozen opponent. The heap
 * (particles, rollout scratch, shadows, histories, activations) is
 * fice_search_private_bytes, printed by tests/test_frozen_search.
 * Shared weight buffers are not part of that number. */
int main(void)
{
    printf("FiceGame %zu\n", sizeof(FiceGame));
    printf("FiceFrame %zu\n", sizeof(FiceFrame));
    return 0;
}
