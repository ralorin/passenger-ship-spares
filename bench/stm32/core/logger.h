/* Failure and exposure logger for up to LOG_UNITS emulated units.
 *
 * Portable C99, no heap, no floating point. The board supplies five functions
 * (see below); everything else is the same on the microcontroller and in the
 * host build used for the software-in-the-loop tests.
 *
 * A unit is one digital input: level 1 = powered and healthy, 0 = failed or off.
 * Exposure is the time at level 1. Units whose inputs drop within LOG_COMMON_MS of
 * each other are given the same incident number.
 */
#ifndef LOGGER_H
#define LOGGER_H
#include <stdint.h>

#define LOG_UNITS       16
#define LOG_DEBOUNCE_MS 20u
#define LOG_COMMON_MS   50u
#define LOG_COMMON_MIN  3        /* drops needed to call it a common event */
#define LOG_REPORT_MS   60000u   /* periodic exposure report */
#define LOG_SAVE_MS     10000u   /* exposure saved to non-volatile memory */
#define LOG_LINE        112

typedef struct {
    uint32_t magic, seq, boots, incident;
    uint64_t clock_ms;                      /* running time over all boots */
    uint64_t exposure_ms[LOG_UNITS];
    uint8_t  state[LOG_UNITS];
    uint8_t  pad[4];
    uint32_t crc;
} log_store_t;

/* supplied by the board */
uint32_t board_millis(void);                        /* may wrap */
int      board_unit(int i);                         /* raw level, 0 or 1 */
void     board_send(const char *line, int n);
int      board_load(void *p, int n);                /* 1 if a saved copy was read */
void     board_save(const void *p, int n);

typedef struct { uint8_t asset; uint8_t units; const uint8_t *ref; } log_config_t;

void     log_init(const log_config_t *cfg);
void     log_step(void);                            /* call at least every 5 ms */
void     log_action(int unit, char code);           /* maintenance action: R replaced, P preventive, I inspected */
uint16_t log_crc16(const char *s, int n);
uint32_t log_crc32(const void *p, int n);
#endif
