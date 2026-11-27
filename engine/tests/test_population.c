/* 14.5b-def. Share 0 matches today's opponent map. Share 0.25 takes the
 * front of each buffer, keeps both seats, and does not credit PFSP. */
#include <assert.h>
#include <stdio.h>

#include "population.h"

static int classic_slot(int index, int frozen_n) {
    return 1 + (index / 2) % frozen_n;
}

int main(void) {
    int i;
    for (i = 0; i < 16; i++) {
        PopAssign assigned;
        population_assign(i, 0, 0, 2, &assigned);
        assert(assigned.population == 0);
        assert(assigned.slot == classic_slot(i, 2));
        assert(assigned.learner_seat == i % 2);
        assert(assigned.policy == assigned.slot);
    }
    {
        int pop = population_envs(16, 0.25f);
        int member_n[2] = {0, 0};
        int seats[2][2] = {{0, 0}, {0, 0}};
        int recipe_slots[2] = {0, 0};
        assert(pop == 4);
        for (i = 0; i < 16; i++) {
            PopAssign assigned;
            population_assign(i, pop, 2, 2, &assigned);
            if (assigned.population) {
                member_n[assigned.member]++;
                seats[assigned.member][assigned.learner_seat]++;
                assert(assigned.slot == 0);
            } else {
                recipe_slots[assigned.slot - 1]++;
                assert(assigned.learner_seat == (i - pop) % 2);
                assert(assigned.slot == classic_slot(i - pop, 2));
            }
        }
        assert(member_n[0] == 2 && member_n[1] == 2);
        assert(seats[0][0] == 1 && seats[0][1] == 1);
        assert(seats[1][0] == 1 && seats[1][1] == 1);
        assert(recipe_slots[0] == 6 && recipe_slots[1] == 6);
    }
    {
        float slot_n[2] = {0.0f, 0.0f};
        population_slot_credit(0, slot_n, 3.0f);
        assert(slot_n[0] == 0.0f && slot_n[1] == 0.0f);
        population_slot_credit(1, slot_n, 3.0f);
        assert(slot_n[0] == 3.0f && slot_n[1] == 0.0f);
    }
    {
        int pop = population_envs(1024, 0.25f);
        int member_n[2] = {0, 0};
        assert(pop == 256);
        assert((1024 - pop) % 16 == 0);
        for (i = 0; i < pop; i++) {
            PopAssign assigned;
            population_assign(i, pop, 2, 8, &assigned);
            member_n[assigned.member]++;
        }
        assert(member_n[0] == 128 && member_n[1] == 128);
        printf("population ok buffer0 %d/1024\n", pop);
    }
    {
        /* 16.12: two members, share 0.40625, eight frozen anchors. 416 of 1024 per buffer, 208 per member, 104 per
         * member and learner seat; the other 608 envs keep the recipe (1024 - 416 is a multiple of 16). */
        int pop = population_envs(1024, 0.40625f);
        int member_n[2] = {0, 0}, seats[2][2] = {{0, 0}, {0, 0}}, recipe[8] = {0}, buffer;
        int total_pop = 0, total_member[2] = {0, 0};
        assert(pop == 416 && pop % (2 * 2) == 0 && (1024 - pop) % 16 == 0);
        for (i = 0; i < 1024; i++) {
            PopAssign assigned;
            population_assign(i, pop, 2, 8, &assigned);
            if (assigned.population) {
                member_n[assigned.member]++;
                seats[assigned.member][assigned.learner_seat]++;
                assert(assigned.slot == 0 && assigned.policy == 8 + 1 + assigned.member);
            } else {
                recipe[assigned.slot - 1]++;
            }
        }
        assert(member_n[0] == 208 && member_n[1] == 208);
        assert(seats[0][0] == 104 && seats[0][1] == 104 && seats[1][0] == 104 && seats[1][1] == 104);
        for (i = 0; i < 8; i++) assert(recipe[i] == 76);
        /* Four buffers: the line the trainer prints is 1664 envs, 832 per member, buffer0 416/1024. */
        for (buffer = 0; buffer < 4; buffer++) {
            total_pop += pop;
            total_member[0] += member_n[0];
            total_member[1] += member_n[1];
        }
        assert(total_pop == 1664 && total_member[0] == 832 && total_member[1] == 832);
        printf("population 16.12 ok buffer0 %d/1024 members %d,%d\n", pop, member_n[0], member_n[1]);
    }
    return 0;
}
