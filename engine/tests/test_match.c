#include "../fice.h"
#include <assert.h>
#include <string.h>

static uint32_t next_random(uint32_t *state)
{
    uint32_t value = *state;
    value ^= value << 13;
    value ^= value >> 17;
    value ^= value << 5;
    *state = value;
    return value;
}

static FiceKey next_key(uint32_t value)
{
    static const FiceKey keys[] = {
        0U, FICE_KEY_L, FICE_KEY_R, FICE_KEY_D, FICE_KEY_U,
        FICE_KEY_A, FICE_KEY_B, FICE_KEY_D | FICE_KEY_L,
        FICE_KEY_D | FICE_KEY_R, FICE_KEY_A | FICE_KEY_D,
        FICE_KEY_B | FICE_KEY_R, FICE_KEY_C | FICE_KEY_D
    };
    return keys[value % (sizeof(keys) / sizeof(keys[0]))];
}

static bool guard_recovery(FiceAction action)
{
    return action == FICE_A_STAND_GUARD_RECOV || action == FICE_A_CROUCH_GUARD_RECOV ||
           action == FICE_A_AIR_GUARD_RECOV;
}

static FiceGame play(const FiceCharData *p1, const FiceCharData *p2, uint32_t seed)
{
    FiceConfig cfg;
    FiceGame game;
    fice_config_default(&cfg);
    fice_init(&game, &cfg, p1, p2);
    for (int32_t round = 0; round < cfg.rounds; ++round) {
        int32_t held = 0;
        FiceKey key[2] = { 0U, 0U };
        for (;;) {
            if (held-- <= 0) {
                key[0] = next_key(next_random(&seed));
                key[1] = next_key(next_random(&seed));
                held = (int32_t)(next_random(&seed) % 12U) + 1;
            }
            FiceStatus status = fice_step(&game, key[0], key[1]);
            assert(game.s.f[0].action >= 0 && game.s.f[0].action < FICE_NUM_ACTIONS);
            assert(game.s.f[1].action >= 0 && game.s.f[1].action < FICE_NUM_ACTIONS);
            assert(game.s.f[0].state >= FICE_S_STAND && game.s.f[0].state <= FICE_S_DOWN);
            assert(game.s.f[1].state >= FICE_S_STAND && game.s.f[1].state <= FICE_S_DOWN);
            assert(game.s.n_proj >= 0 && game.s.n_proj <= FICE_MAX_PROJECTILES);
            assert(guard_recovery(game.s.f[0].action) ||
                   game.s.f[0].remaining_frame <= game.s.f[0].data->motions[game.s.f[0].action].frame_number);
            assert(guard_recovery(game.s.f[1].action) ||
                   game.s.f[1].remaining_frame <= game.s.f[1].data->motions[game.s.f[1].action].frame_number);
            if (status != FICE_RUNNING) {
                assert(game.s.frame <= cfg.round_frames - 1);
                assert(status == (round == cfg.rounds - 1 ? FICE_GAME_END : FICE_ROUND_END));
                break;
            }
        }
        if (round + 1 < cfg.rounds) fice_start_round(&game);
    }
    return game;
}

int main(int argc, char **argv)
{
    const char *names[] = { "ZEN", "GARNET", "LUD", "NEZ" };
    assert(argc == 2);
    FiceCharData data[4];
    char error[256];
    for (int i = 0; i < 4; ++i) assert(fice_load_char(argv[1], names[i], &data[i], error, (int)sizeof(error)) == 0);
    for (int p1 = 0; p1 < 4; ++p1) for (int p2 = 0; p2 < 4; ++p2) {
        uint32_t seed = (uint32_t)(1 + p1 * 4 + p2);
        FiceGame first = play(&data[p1], &data[p2], seed);
        FiceGame second = play(&data[p1], &data[p2], seed);
        assert(memcmp(&first, &second, sizeof(first)) == 0);
    }
    return 0;
}
