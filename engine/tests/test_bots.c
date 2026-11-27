/* F5 Task 1: every bot in engine/BOTS.md's ladder must only ever return a
 * legal index (D2), and must be a deterministic function of *rng: same
 * seed, same character matchup, same 10,000-decision action sequence. */
#include "../fice.h"
#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

static void mask_for_view(const FiceFrame *view, int player, unsigned char *mask)
{
    if (view->empty) fice_action_mask_empty(mask);
    else fice_action_mask(&view->f[player], mask);
}

static bool front_for_view(const FiceFrame *view, int player)
{
    return view->empty ? fice_empty_front(player) : view->f[player].front;
}

/* Drives both seats through fice_step directly (no Env/Dict): player 0 is
 * the bot under test, player 1 is a fixed BOT_RANDOM opponent so the match
 * actually evolves -- attacks land, characters go airborne, guards come up
 * -- instead of testing a bot against an idle dummy. */
static void run_bot(int bot_id, const FiceCharData *c0, const FiceCharData *c1, unsigned int seed,
                     int decisions, int *actions)
{
    FiceConfig cfg;
    FiceGame game;
    unsigned int rng0 = seed, rng1 = seed * UINT32_C(2654435761) + 1U;
    FiceBotState state;
    memset(&state, 0, sizeof(state));
    fice_bot_state_reset(&state);
    fice_config_default(&cfg);
    fice_init(&game, &cfg, c0, c1);
    for (int decision = 0; decision < decisions; ++decision) {
        const FiceFrame *view = fice_delayed_view(&game);
        unsigned char mask0[FICE_NUM_MACROS], mask1[FICE_NUM_MACROS];
        FiceKey keys0[3] = {0}, keys1[3] = {0};
        int action0, action1;
        mask_for_view(view, 0, mask0);
        mask_for_view(view, 1, mask1);
        action0 = fice_bot_act_state(bot_id, view, 0, mask0, &rng0, &state);
        action1 = fice_bot_act(FICE_BOT_RANDOM, view, 1, mask1, &rng1);
        assert(action0 >= 0 && action0 < FICE_NUM_ISSUABLE && mask0[action0]);
        assert(action1 >= 0 && action1 < FICE_NUM_ISSUABLE && mask1[action1]);
        if (actions != NULL) actions[decision] = action0;
        (void)fice_action_keys(action0, front_for_view(view, 0), keys0);
        (void)fice_action_keys(action1, front_for_view(view, 1), keys1);
        for (int frame = 0; frame < 4; ++frame) {
            FiceStatus status = fice_step(&game, frame < 3 ? keys0[frame] : 0, frame < 3 ? keys1[frame] : 0);
            if (status == FICE_ROUND_END) fice_start_round(&game);
            else if (status == FICE_GAME_END) fice_reset_match(&game);
        }
    }
}


/* Task 10.6a-b fixture: a fixed opponent and close positions let the test
 * observe the opener, the engine-accepted follow-up, and the jump-in. */
static void pressure_fixture(int bot_id, int other_x, int opponent_guard,
                             int decisions, int *chosen, int *actual)
{
    FiceConfig cfg;
    FiceGame game;
    FiceCharData c0, c1;
    FiceBotState state;
    unsigned int rng = 1U;
    char error[256];
    memset(&state, 0, sizeof(state));
    FiceKey guard_keys[3] = {0};
    fice_config_default(&cfg);
    assert(fice_load_char("../third_party/FightingICE7.1/data/characters", "ZEN", &c0,
                          error, (int)sizeof(error)) == 0);
    assert(fice_load_char("../third_party/FightingICE7.1/data/characters", "ZEN", &c1,
                          error, (int)sizeof(error)) == 0);
    fice_init(&game, &cfg, &c0, &c1);
    game.s.f[0].x = 200;
    game.s.f[1].x = other_x;
    (void)fice_action_keys(fice_action_index(FICE_A_STAND_GUARD), game.s.f[1].front,
                           guard_keys);
    fice_bot_state_reset(&state);
    fice_step(&game, 0, 0);
    for (int decision = 0; decision < decisions; ++decision) {
        const FiceFrame *view = fice_delayed_view(&game);
        unsigned char mask[FICE_NUM_MACROS];
        FiceKey keys[3] = {0};
        int action;
        mask_for_view(view, 0, mask);
        action = fice_bot_act_state(bot_id, view, 0, mask, &rng, &state);
        chosen[decision] = action;
        assert(action >= 0 && action < FICE_NUM_ISSUABLE && mask[action]);
        (void)fice_action_keys(action, front_for_view(view, 0), keys);
        for (int frame = 0; frame < 4; ++frame) {
            FiceKey other = opponent_guard && frame < 3 ? guard_keys[frame] : 0;
            if (opponent_guard) {
                game.s.f[1].action = FICE_A_STAND_GUARD;
                game.s.f[1].state = FICE_S_STAND;
                game.s.f[1].control = true;
                game.s.f[1].remaining_frame = 100;
            }
            fice_step(&game, frame < 3 ? keys[frame] : 0, other);
            actual[decision * 4 + frame] = (int)game.s.f[0].action;
        }
    }
}

/* 18.3a. A scripted opponent for player 1: walks in until close, then spams STAND_B and CROUCH_B (a mid and a low
 * attack), one a
 * decision. Returns the hit points player 0 lost over `decisions` decisions (rounds restart, damage counted frame by
 * frame). */
static int spam_damage(int bot_id, const char *chars_dir, int decisions)
{
    FiceConfig cfg;
    FiceGame game;
    FiceCharData zen;
    FiceBotState state;
    unsigned int rng = 3U;
    char error[256];
    int lost = 0, prev_hp;
    int spam[2] = {fice_action_index(FICE_A_STAND_B), fice_action_index(FICE_A_CROUCH_B)};
    assert(fice_load_char(chars_dir, "ZEN", &zen, error, (int)sizeof(error)) == 0);
    memset(&state, 0, sizeof(state));
    fice_bot_state_reset(&state);
    fice_config_default(&cfg);
    fice_init(&game, &cfg, &zen, &zen);
    prev_hp = game.s.f[0].hp;
    for (int decision = 0; decision < decisions; ++decision) {
        const FiceFrame *view = fice_delayed_view(&game);
        unsigned char mask0[FICE_NUM_MACROS], mask1[FICE_NUM_MACROS];
        FiceKey keys0[3] = {0}, keys1[3] = {0};
        int action0, action1, dx = game.s.f[0].x - game.s.f[1].x;
        mask_for_view(view, 0, mask0);
        mask_for_view(view, 1, mask1);
        action0 = fice_bot_act_state(bot_id, view, 0, mask0, &rng, &state);
        action1 = (dx < 0 ? -dx : dx) > 40 ? fice_action_index(FICE_A_FORWARD_WALK) : spam[decision & 1];
        if (!mask1[action1]) action1 = 0;
        (void)fice_action_keys(action0, front_for_view(view, 0), keys0);
        (void)fice_action_keys(action1, front_for_view(view, 1), keys1);
        for (int frame = 0; frame < 4; ++frame) {
            FiceStatus status = fice_step(&game, frame < 3 ? keys0[frame] : 0, frame < 3 ? keys1[frame] : 0);
            if (game.s.f[0].hp < prev_hp) lost += prev_hp - game.s.f[0].hp;
            prev_hp = game.s.f[0].hp;
            if (status == FICE_ROUND_END) { fice_start_round(&game); prev_hp = game.s.f[0].hp; }
            else if (status == FICE_GAME_END) { fice_reset_match(&game); prev_hp = game.s.f[0].hp; }
        }
    }
    return lost;
}

/* One full game of bot_id (player 0) against FICE_BOT_RANDOM, ZEN against ZEN. Returns the sum over its rounds of
 * (own hp - opponent hp) at the round's end. */
static int duel_margin(int bot_id, const char *chars_dir, unsigned int seed)
{
    FiceConfig cfg;
    FiceGame game;
    FiceCharData zen;
    FiceBotState state;
    unsigned int rng0 = seed, rng1 = seed * UINT32_C(2654435761) + 1U;
    char error[256];
    int margin = 0;
    assert(fice_load_char(chars_dir, "ZEN", &zen, error, (int)sizeof(error)) == 0);
    memset(&state, 0, sizeof(state));
    fice_bot_state_reset(&state);
    fice_config_default(&cfg);
    fice_init(&game, &cfg, &zen, &zen);
    for (;;) {
        const FiceFrame *view = fice_delayed_view(&game);
        unsigned char mask0[FICE_NUM_MACROS], mask1[FICE_NUM_MACROS];
        FiceKey keys0[3] = {0}, keys1[3] = {0};
        int action0, action1;
        bool over = false;
        mask_for_view(view, 0, mask0);
        mask_for_view(view, 1, mask1);
        action0 = fice_bot_act_state(bot_id, view, 0, mask0, &rng0, &state);
        action1 = fice_bot_act(FICE_BOT_RANDOM, view, 1, mask1, &rng1);
        (void)fice_action_keys(action0, front_for_view(view, 0), keys0);
        (void)fice_action_keys(action1, front_for_view(view, 1), keys1);
        for (int frame = 0; frame < 4 && !over; ++frame) {
            FiceStatus status = fice_step(&game, frame < 3 ? keys0[frame] : 0, frame < 3 ? keys1[frame] : 0);
            if (status == FICE_ROUND_END || status == FICE_GAME_END) {
                margin += game.s.f[0].hp - game.s.f[1].hp;
                if (status == FICE_GAME_END) over = true;
                else { fice_start_round(&game); fice_bot_state_reset(&state); }
            }
        }
        if (over) return margin;
    }
}

/* 18.3a. A hash of what rungs 0 to 153 chose, ZEN against ZEN, 1,500 decisions each. It was taken before the cc bots
 * were added,
 * so a change to any frozen rung's behaviour (or to the enum order that numbers them) moves it. */
static uint64_t frozen_ladder_hash(const char *chars_dir)
{
    enum { N = 1500 };
    FiceCharData zen;
    char error[256];
    uint64_t h = UINT64_C(1469598103934665603);
    assert(fice_load_char(chars_dir, "ZEN", &zen, error, (int)sizeof(error)) == 0);
    for (int bot_id = 0; bot_id <= FICE_BOT_PRESS_FJUMP_15; ++bot_id) {
        static int actions[N];
        run_bot(bot_id, &zen, &zen, 7U, N, actions);
        for (int i = 0; i < N; ++i) {
            h ^= (uint64_t)(unsigned)(actions[i] + 1);
            h *= UINT64_C(1099511628211);
        }
    }
    return h;
}

int main(int argc, char **argv)
{
    static const char *const names[] = {"ZEN", "NEZ", "GARNET", "LUD"};
    enum { DECISIONS = 10000 };
    char error[256];
    int cc_only = argc == 3;   /* test_bots DIR --cc-only: skip the 10,000-decision determinism loop, for quick runs */
    assert(argc == 2 || argc == 3);
    for (int bot_id = 0; bot_id < FICE_NUM_BOTS && !cc_only; ++bot_id) {
        for (size_t character = 0; character < sizeof(names) / sizeof(names[0]); ++character) {
            FiceCharData c0, c1;
            int first[DECISIONS], second[DECISIONS];
            assert(fice_load_char(argv[1], names[character], &c0, error, (int)sizeof(error)) == 0);
            assert(fice_load_char(argv[1], "ZEN", &c1, error, (int)sizeof(error)) == 0);
            run_bot(bot_id, &c0, &c1, 1U, DECISIONS, first);
            run_bot(bot_id, &c0, &c1, 1U, DECISIONS, second);
            assert(memcmp(first, second, sizeof(first)) == 0);
        }
    }
    {
        enum { FIX_DECISIONS = 40 };
        int chosen[FIX_DECISIONS], actual[FIX_DECISIONS * 4];
        int opener = fice_issuable[fice_action_index(FICE_A_STAND_B)];
        int follow = fice_issuable[fice_action_index(FICE_A_STAND_D_DB_BB)];
        int jump = fice_issuable[fice_action_index(FICE_A_FOR_JUMP)];
        int air = fice_issuable[fice_action_index(FICE_A_AIR_B)];
        int saw_opener = 0, saw_follow = 0, saw_jump = 0, saw_air = 0;
        /* Hit: the opener and the engine-accepted follow-up both appear. */
        pressure_fixture(FICE_BOT_PRESS_POKE_08, 180, 0, FIX_DECISIONS,
                         chosen, actual);
        for (int i = 0; i < FIX_DECISIONS * 4; ++i) {
            if (actual[i] == opener) saw_opener = 1;
            if (actual[i] == follow) saw_follow = 1;
        }
        assert(saw_opener && saw_follow);
        /* Jump-in: range triggers a forward jump and the air attack. */
        pressure_fixture(FICE_BOT_PRESS_JUMP_00, 380, 0, FIX_DECISIONS,
                         chosen, actual);
        for (int i = 0; i < FIX_DECISIONS * 4; ++i) {
            if (actual[i] == jump) saw_jump = 1;
            if (actual[i] == air) saw_air = 1;
        }
        assert(saw_jump && saw_air);
    }
    {
        FiceFrame degenerate;
        unsigned char mask[FICE_NUM_MACROS] = {0};
        unsigned int rng = 1U;
        memset(&degenerate, 0, sizeof(degenerate));
        degenerate.empty = true;
        assert(fice_bot_act(FICE_NUM_BOTS, &degenerate, 0, mask, &rng) == -1);
    }
    /* rungs 0 to 153 are byte-identical to before 18.3a */
    assert(frozen_ladder_hash(argv[1]) == UINT64_C(0xc496aa0f4dc400d9));
    {
        /* 154 guards: against a spam of a mid and a low attack it loses at most 30% of what an idle fighter loses. */
        int idle = spam_damage(FICE_BOT_IDLE, argv[1], 600);
        int guard = spam_damage(FICE_BOT_CC_GUARD_PUNISH, argv[1], 600);
        printf("spam: idle lost %d hp, cc_guard_punish lost %d hp (blocked %.1f%%)\n", idle, guard,
               100.0 * (1.0 - (double)guard / (double)idle));
        assert(idle > 0 && (double)guard <= 0.30 * (double)idle);
        /* Each of 154 to 159 beats uniform random by more than 400 hp a game, over 20 games. */
        for (int bot_id = FICE_BOT_CC_GUARD_PUNISH; bot_id <= FICE_BOT_CC_SUPER_TRAP; ++bot_id) {
            long total = 0;
            unsigned int games = 20U;
            for (unsigned int game = 0; game < games; ++game) total += duel_margin(bot_id, argv[1], 100U + game);
            printf("duel: bot %d vs random, mean margin %.1f hp over %u games\n", bot_id,
                   (double)total / (double)games, games);
            assert((double)total / (double)games > 400.0);
        }
    }
    puts("bot ladder: ok");
    return 0;
}
