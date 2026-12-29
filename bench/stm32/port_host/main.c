/* Host build: the logger in virtual time.
 *
 *   logger_host schedule.txt store.bin start_ms stop_ms [wrap]
 *
 * schedule.txt: lines "t_ms unit level" sorted by time, in bench time. The run
 * covers [start_ms, stop_ms); a power cut is made by stopping and starting again
 * with the same store. With `wrap` the millisecond counter starts 5 s before it
 * overflows. Records go to standard output. */
#include "../core/logger.h"
#include <stdio.h>
#include <stdlib.h>

static uint64_t t;
static uint32_t base;
static uint8_t level[LOG_UNITS];
static const char *store;

uint32_t board_millis(void) { return base + (uint32_t)t; }
int board_unit(int i) { return level[i]; }
void board_send(const char *s, int n) { fwrite(s, 1, (size_t)n, stdout); }

int board_load(void *p, int n)
{
    FILE *f = fopen(store, "rb");
    if (!f) return 0;
    int ok = fread(p, 1, (size_t)n, f) == (size_t)n;
    fclose(f);
    return ok;
}

void board_save(const void *p, int n)
{
    FILE *f = fopen(store, "wb");
    if (!f) exit(3);
    fwrite(p, 1, (size_t)n, f);
    fclose(f);
}

int main(int argc, char **argv)
{
    if (argc < 5) return 2;
    FILE *f = fopen(argv[1], "r");
    if (!f) return 2;
    store = argv[2];
    uint64_t start = strtoull(argv[3], 0, 10), stop = strtoull(argv[4], 0, 10);
    base = argc > 5 ? 0xFFFFFFFFu - 5000u : 0u;
    static const uint8_t ref[LOG_UNITS] = {1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4};
    log_config_t cfg = {1, LOG_UNITS, ref};
    for (int i = 0; i < LOG_UNITS; i++) level[i] = 1;
    unsigned long long te;
    int unit, lv, more = fscanf(f, "%llu %d %d", &te, &unit, &lv) == 3;
    while (more && te < start) {
        level[unit] = (uint8_t)lv;
        more = fscanf(f, "%llu %d %d", &te, &unit, &lv) == 3;
    }
    log_init(&cfg);
    for (t = 0; start + t < stop; t++) {
        while (more && te <= start + t) {
            level[unit] = (uint8_t)lv;
            more = fscanf(f, "%llu %d %d", &te, &unit, &lv) == 3;
        }
        if (t % 2 == 0) log_step();
    }
    fclose(f);
    return 0;
}
