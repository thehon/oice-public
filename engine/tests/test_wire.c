#include "fice.h"

#include <assert.h>
#include <string.h>

enum { WIRE_BYTES = 439, FIGHTER0_ENERGY = 9 + 4, FIGHTER0_STATE = 9 + 40 };

static void put_i32(unsigned char *wire, int offset, int32_t value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    wire[offset] = (unsigned char)bits;
    wire[offset + 1] = (unsigned char)(bits >> 8);
    wire[offset + 2] = (unsigned char)(bits >> 16);
    wire[offset + 3] = (unsigned char)(bits >> 24);
}

/* Sweep every character's roster against the two masking entry points: the
 * live FiceFighter path (fice_action_mask) and the wire path
 * (fice_mask_from_wire_cost), fed the same state/energy and the cost that
 * fice_super_cost reads from the same Motion.csv row. */
static void check_mask_agreement(const char *chars_dir, const char *name)
{
    FiceCharData data;
    char error[256];
    int cost = fice_super_cost(chars_dir, name);
    assert(fice_load_char(chars_dir, name, &data, error, (int)sizeof(error)) == 0);
    assert(cost >= 0);
    static const FiceState states[] = {FICE_S_STAND, FICE_S_CROUCH, FICE_S_AIR, FICE_S_DOWN};
    for (size_t s = 0; s < sizeof(states) / sizeof(states[0]); ++s) {
        for (int energy = 0; energy <= cost + 50; energy += 25) {
            FiceFighter fighter = {0};
            unsigned char wire[WIRE_BYTES] = {0};
            unsigned char mask_a[FICE_NUM_MACROS], mask_b[FICE_NUM_MACROS];
            fighter.data = &data;
            fighter.state = states[s];
            fighter.energy = energy;
            fice_action_mask(&fighter, mask_a);
            put_i32(wire, FIGHTER0_ENERGY, energy);
            put_i32(wire, FIGHTER0_STATE, (int32_t)states[s]);
            assert(fice_mask_from_wire_cost(wire, WIRE_BYTES, 0, cost, mask_b) == 0);
            assert(memcmp(mask_a, mask_b, FICE_NUM_ISSUABLE) == 0);
        }
    }
}

int main(int argc, char **argv)
{
    unsigned char wire[WIRE_BYTES] = {0};
    float obs[FICE_OBS_SIZE];
    unsigned char mask[FICE_NUM_MACROS];
    assert(fice_wire_size() == WIRE_BYTES);
    wire[0] = 1U;
    put_i32(wire, 1, -1);
    put_i32(wire, 5, 3600);
    assert(fice_obs_from_wire(wire, WIRE_BYTES, 0, obs) == 0);
    assert(obs[FICE_OBS_EMPTY] == 1.0f);
    assert(obs[FICE_OBS_SIZE - 1] == 0.0f);
    assert(fice_mask_from_wire_cost(wire, WIRE_BYTES, 0, 150, mask) == 0);
    assert(mask[0] == 1U && mask[10] == 0U && mask[41] == 0U);
    assert(fice_obs_from_wire(wire, WIRE_BYTES - 1, 0, obs) != 0);
    wire[0] = 2U;
    assert(fice_obs_from_wire(wire, WIRE_BYTES, 0, obs) != 0);

    assert(argc == 2);
    assert(fice_super_cost(argv[1], "NOPE") == -1);
    static const char *const names[] = {"ZEN", "NEZ", "GARNET", "LUD"};
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); ++i) check_mask_agreement(argv[1], names[i]);
    return 0;
}
