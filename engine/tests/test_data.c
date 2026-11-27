#define _GNU_SOURCE
#include "../fice.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static void copy_file(const char *src, const char *dst) {
    FILE *in = fopen(src, "rb"); FILE *out = fopen(dst, "wb"); int ch;
    assert(in != NULL && out != NULL);
    while ((ch = fgetc(in)) != EOF) assert(fputc(ch, out) != EOF);
    fclose(in); fclose(out);
}

int main(int argc, char **argv) {
    FiceCharData data; char err[128];
    assert(argc == 2);
    const char *names[] = {"ZEN", "GARNET", "LUD", "NEZ", NULL};
    for (const char **name = names; *name != NULL; name++)
        assert(fice_load_char(argv[1], *name, &data, err, (int)sizeof(err)) == 0);
    assert(fice_load_char(argv[1], "ZEN", &data, err, (int)sizeof(err)) == 0);
    assert(data.motions[FICE_A_STAND].frame_number == 48);
    assert(data.motions[FICE_A_STAND].hit_area.left == 120);
    assert(data.motions[FICE_A_STAND].hit_area.right == 160);
    assert(data.motions[FICE_A_STAND].hit_area.top == 100);
    assert(data.motions[FICE_A_STAND].hit_area.bottom == 305);
    assert(data.graphic_size_x == 400);
    assert(fice_load_char(argv[1], "GARNET", &data, err, (int)sizeof(err)) == 0);
    assert(data.graphic_adjust_initial_x[0] == -60 && data.graphic_adjust_initial_x[1] == 40);

    char temp[] = "/tmp/fice-data-XXXXXX"; char dir[256], motion[512], setting[512];
    int fd = mkstemp(temp); assert(fd >= 0); close(fd); unlink(temp); assert(mkdir(temp, 0700) == 0);
    (void)snprintf(dir, sizeof(dir), "%s/ZEN", temp); assert(mkdir(dir, 0700) == 0);
    (void)snprintf(motion, sizeof(motion), "%s/ZEN/Motion.csv", argv[1]);
    (void)snprintf(setting, sizeof(setting), "%s/ZEN/gSetting.txt", argv[1]);
    char dst_motion[512], dst_setting[512];
    (void)snprintf(dst_motion, sizeof(dst_motion), "%s/Motion.csv", dir);
    (void)snprintf(dst_setting, sizeof(dst_setting), "%s/gSetting.txt", dir);
    copy_file(motion, dst_motion); copy_file(setting, dst_setting);
    FILE *f = fopen(dst_motion, "r"); assert(f != NULL); char lines[58][4096]; int n = 0;
    while (n < 58 && fgets(lines[n], sizeof(lines[n]), f) != NULL) n++;
    fclose(f);
    for (int i = 0; i < n; i++) {
        for (char *p = lines[i]; (p = strstr(p, "TRUE")) != NULL; p += 4) memcpy(p, "tRuE", 4);
    }
    f = fopen(dst_motion, "w"); assert(f != NULL); for (int i = 0; i < n; i++) fputs(lines[i], f); fclose(f);
    assert(fice_load_char(temp, "ZEN", &data, err, (int)sizeof(err)) == 0);
    assert(n >= 3);
    char swap[4096];
    memcpy(swap, lines[1], sizeof(swap));
    memcpy(lines[1], lines[2], sizeof(lines[1]));
    memcpy(lines[2], swap, sizeof(lines[2]));
    f = fopen(dst_motion, "w"); assert(f != NULL); for (int i = 0; i < n; i++) fputs(lines[i], f); fclose(f);
    assert(fice_load_char(temp, "ZEN", &data, err, (int)sizeof(err)) != 0);
    assert(unlink(dst_motion) == 0);
    assert(unlink(dst_setting) == 0);
    assert(rmdir(dir) == 0);
    assert(rmdir(temp) == 0);
    return 0;
}
