#include "../fice.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

/* PHASE8.md Task B1. The mask stream (frame counts, reset, gas_frames 0,
 * num_bots) drives puf_init and lives in engine/tests/env_smoke.c. */

static int row_ones(const unsigned char *row)
{
    int count = 0;
    int index;
    for (index = 0; index < FICE_NUM_ISSUABLE; index++) count += row[index] ? 1 : 0;
    return count;
}

static int air_index(int index)
{
    return index == 10 || (index >= 17 && index <= 20) ||
        (index >= 25 && index <= 28) || (index >= 35 && index <= 40);
}

static void check_table(void)
{
    static const int groups[][2] = {
        {0, 0}, {1, 7}, {8, 10}, {11, 12}, {13, 28}, {29, 40}, {41, 41},
    };
    static const int coarse[] = {0, 1, 3, 6, 8, 10, 14, 18};
    static const int medium_extra[] = {
        2, 4, 5, 7, 9, 11, 13, 16, 20, 22, 24, 26, 30, 32, 34, 36, 41,
    };
    unsigned char expect[3][FICE_NUM_ISSUABLE];
    char err[128];
    int level, group, index, item;
    memset(expect, 0, sizeof(expect));
    for (index = 0; index < FICE_NUM_ISSUABLE; index++) expect[0][index] = 1U;
    for (item = 0; item < 8; item++) {
        expect[2][coarse[item]] = 1U;
        expect[1][coarse[item]] = 1U;
    }
    for (item = 0; item < 17; item++) expect[1][medium_extra[item]] = 1U;
    assert(memcmp(expect, fice_gas_level, sizeof(expect)) == 0);
    assert(fice_gas_check_table(fice_gas_level, err, (int)sizeof(err)) == 0);
    for (level = 0; level < 3; level++) assert(fice_gas_level[level][0] == 1U);
    for (index = 0; index < FICE_NUM_ISSUABLE; index++) {
        assert(fice_gas_level[0][index] == 1U);
        if (fice_gas_level[2][index]) assert(fice_gas_level[1][index]);
        if (fice_gas_level[1][index]) assert(fice_gas_level[0][index]);
    }
    assert(row_ones(fice_gas_level[2]) == 8);
    assert(row_ones(fice_gas_level[1]) == 25);
    assert(row_ones(fice_gas_level[0]) == 42);
    for (level = 0; level < 3; level++) {
        for (group = 0; group < 7; group++) {
            int lo = groups[group][0];
            int hi = groups[group][1];
            int included = 0, ground_all = 0, air_all = 0, held_ground = 0, held_air = 0;
            for (index = lo; index <= hi; index++) {
                int is_air = air_index(index);
                if (is_air) air_all = 1;
                else ground_all = 1;
                if (fice_gas_level[level][index]) {
                    included = 1;
                    if (is_air) held_air = 1;
                    else held_ground = 1;
                }
            }
            if (included && ground_all && air_all) assert(held_ground && held_air);
        }
    }
}

static void check_clock(void)
{
    assert(fice_gas_level_at(0, 0) == 0);
    assert(fice_gas_level_at(100, -1) == 0);
    assert(fice_gas_level_at(0, 400) == 2);
    assert(fice_gas_level_at(199, 400) == 2);
    assert(fice_gas_level_at(200, 400) == 1);
    assert(fice_gas_level_at(399, 400) == 1);
    assert(fice_gas_level_at(400, 400) == 0);
    assert(fice_gas_level_at(1000, 400) == 0);
}

/* puf_init prints this message and aborts. The committed table is const,
 * so the refusal is exercised on a copy. init calls this same function. */
static void must_fail(void)
{
    unsigned char bad[3][FICE_NUM_ISSUABLE];
    char err[128];
    memcpy(bad, fice_gas_level, sizeof(bad));
    bad[2][0] = 0U;
    assert(fice_gas_check_table(bad, err, (int)sizeof(err)) != 0);
    assert(strstr(err, "level 2") != NULL);
    assert(strstr(err, "lacks index 0") != NULL);
    memcpy(bad, fice_gas_level, sizeof(bad));
    bad[1][1] = 0U;
    assert(fice_gas_check_table(bad, err, (int)sizeof(err)) != 0);
    assert(strstr(err, "level 1") != NULL);
    assert(strstr(err, "superset") != NULL);
}

int main(void)
{
    check_table();
    check_clock();
    must_fail();
    return 0;
}
