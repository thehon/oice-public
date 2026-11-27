/* 14.5b-def. Which hist envs face the fixed population.

   Share 0 leaves every hist env on the recipe: slot 1+(index/2)%frozen_n,
   learner seat index%2. A positive share takes that many envs off the
   front of each buffer. Those envs have PFSP slot 0, so their episodes
   are not credited, and they are not pool anchors. */
#ifndef OICE_POPULATION_H
#define OICE_POPULATION_H

#include <string.h>

/* 18.3c. The trainer takes up to 16 population members (4 before), each a checkpoint or a C bot. */
#define POPULATION_MAX 16

static int population_envs(int hist_count, float share) {
    if (!(share > 0.0f) || hist_count <= 0) {
        return 0;
    }
    return (int)(share * (float)hist_count + 0.5f);
}

typedef struct PopAssign {
    int population;
    int member;
    int learner_seat;
    int slot;
    int policy;
} PopAssign;

static void population_assign(int hist_index, int pop_count, int pop_n,
        int frozen_n, PopAssign* out) {
    out->population = 0;
    out->member = -1;
    out->learner_seat = 0;
    out->slot = 0;
    out->policy = 0;
    if (hist_index < 0 || frozen_n < 1) {
        return;
    }
    if (pop_count > 0 && pop_n > 0 && hist_index < pop_count) {
        out->population = 1;
        out->member = (hist_index / 2) % pop_n;
        out->learner_seat = hist_index % 2;
        out->slot = 0;
        out->policy = frozen_n + 1 + out->member;
        return;
    }
    {
        int recipe = hist_index - (pop_count > 0 ? pop_count : 0);
        out->learner_seat = recipe % 2;
        out->slot = 1 + (recipe / 2) % frozen_n;
        out->policy = out->slot;
    }
}

/* Same skip as slot_log_take: slot 0 is not a PFSP slot. */
static void population_slot_credit(int slot, float* slot_n, float dn) {
    if (slot <= 0 || !(dn > 0.0f) || slot_n == 0) {
        return;
    }
    slot_n[slot - 1] += dn;
}

/* 18.3c. The env census the trainer's layout produces for one buffer of env_count two-agent envs, from the same
 * arithmetic (create_pufferl's loop in tools/puffer_league_v2.patch): the last hist_pct of the envs are hist envs,
 * the first pop_share of those face the population (member index/2 % pop_n, learner seat index % 2), the rest the
 * frozen or own-snapshot slots (slot 1 + (index/2) % frozen_n, learner seat index % 2), and the envs before them
 * are live self-play, where both seats are learner rows. Returns 0, or -1 / -2 for the two divisibility refusals
 * the trainer exits on. */
#define LEAGUE_SLOTS_MAX 8
typedef struct LeagueLayout {
    int envs, live, hist, population, recipe;
    int slot_envs[LEAGUE_SLOTS_MAX], slot_seat0[LEAGUE_SLOTS_MAX], slot_seat1[LEAGUE_SLOTS_MAX];
    int member_envs[POPULATION_MAX], member_seat0[POPULATION_MAX], member_seat1[POPULATION_MAX];
    int learner_rows, rows;
} LeagueLayout;

static int league_layout(int env_count, float hist_pct, float pop_share, int pop_n, int frozen_n, LeagueLayout* out) {
    int frozen_start = env_count;
    int hist_count, pop_count = 0, i;
    memset(out, 0, sizeof(*out));
    if (hist_pct > 0.0f) {
        frozen_start = env_count - (int)(hist_pct * (float)env_count);
    }
    hist_count = env_count - frozen_start;
    if (pop_n > 0 && hist_count > 0) {
        pop_count = population_envs(hist_count, pop_share);
    }
    if (frozen_n > 0 && pop_count == 0 && (hist_count % (2 * frozen_n)) != 0) {
        return -1;
    }
    if (pop_count > 0 && (pop_count % (2 * pop_n) != 0
            || (frozen_n > 0 && (hist_count - pop_count) % (2 * frozen_n) != 0))) {
        return -2;
    }
    out->envs = env_count;
    out->live = frozen_start;
    out->hist = hist_count;
    out->population = pop_count;
    out->recipe = hist_count - pop_count;
    for (i = 0; i < hist_count && frozen_n > 0; i++) {
        PopAssign placed;
        population_assign(i, pop_count, pop_n, frozen_n, &placed);
        if (placed.population) {
            out->member_envs[placed.member]++;
            if (placed.learner_seat == 0) out->member_seat0[placed.member]++;
            else out->member_seat1[placed.member]++;
        } else {
            out->slot_envs[placed.slot - 1]++;
            if (placed.learner_seat == 0) out->slot_seat0[placed.slot - 1]++;
            else out->slot_seat1[placed.slot - 1]++;
        }
    }
    out->rows = 2 * env_count;
    out->learner_rows = 2 * out->live + out->hist;
    return 0;
}

#endif
