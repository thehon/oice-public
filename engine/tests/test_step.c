#include "../fice.h"
#include <assert.h>
#include <stdio.h>

int main(int argc, char **argv) {
    FiceConfig cfg; FiceCharData zen; FiceGame game; char err[128];
    assert(argc == 2); assert(fice_load_char(argv[1], "ZEN", &zen, err, (int)sizeof(err)) == 0);
    fice_config_default(&cfg);
    cfg.max_energy[0] = 120;
    cfg.max_energy[1] = 120;
    fice_init(&game, &cfg, &zen, &zen);
    game.s.f[0].energy = 200;
    game.s.f[1].energy = 200;
    assert(fice_step(&game, 0, 0) == FICE_RUNNING);
    assert(game.s.f[0].energy == cfg.max_energy[0]);
    assert(game.s.f[1].energy == cfg.max_energy[1]);
    assert(game.s.f[0].action == FICE_A_STAND && game.s.f[1].action == FICE_A_STAND);
    assert(game.s.f[0].remaining_frame == 48 && game.s.f[1].remaining_frame == 48);
    assert(game.s.f[0].x == 100 && game.s.f[1].x == 460 && game.s.f[0].y == 335);
    assert(game.s.f[0].has_attack && game.s.f[0].attack.attack_type == 0);
    assert(game.s.f[0].attack.current_hit_area.left == 100 && game.s.f[0].attack.current_hit_area.top == 335);
    for (int i = 0; i < 13; i++) (void)fice_step(&game, 0, 0);
    assert(fice_delayed_view(&game)->empty);
    (void)fice_step(&game, 0, 0);
    assert(!fice_delayed_view(&game)->empty && fice_delayed_view(&game)->frame == 0);

    fice_start_round(&game);
    for (int player = 0; player < 2; ++player) for (int slot = 0; slot < 3; ++slot) {
        assert(!game.s.observer_proj_present[player][slot]);
        assert(!game.s.observer_proj_updates[player][slot]);
        assert(!game.s.observer_proj_live[player][slot]);
        assert(!game.s.observer_proj_hit[player][slot]);
    }
    for (int i = 0; i < FICE_MAX_PROJECTILES; i++) {
        game.s.proj[i].active = 100;
        game.s.proj[i].current_frame = 0;
        game.s.proj[i].current_hit_area.left = 10000;
        game.s.proj[i].current_hit_area.right = 10001;
    }
    game.s.n_proj = FICE_MAX_PROJECTILES;
    game.s.f[0].action = FICE_A_STAND;
    game.s.f[0].state = FICE_S_STAND;
    game.s.f[0].remaining_frame = 100;
    game.s.f[0].has_attack = true;
    game.s.f[0].attack.setting_speed_x = 1;
    game.s.f[0].attack.active = 100;
    assert(fice_step(&game, 0, 0) == FICE_RUNNING);
    assert(game.projectile_overflow);
    assert(game.s.n_proj == FICE_MAX_PROJECTILES);
    assert(!game.s.f[0].has_attack);
    fice_start_round(&game);
    assert(!game.projectile_overflow);
    puts("first-frame checks passed"); return 0;
}
