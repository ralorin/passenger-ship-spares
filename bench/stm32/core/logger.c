#include "logger.h"
#include <stddef.h>

#define MAGIC 0x53504C32u

static log_store_t st;
static log_config_t cfg;
static uint32_t last_ms, saved_ms, report_ms;
static uint8_t  raw[LOG_UNITS];
static uint32_t since[LOG_UNITS];
/* drops waiting for their neighbours before an incident number is given */
static uint8_t  held[LOG_UNITS];
static uint32_t held_at[LOG_UNITS];
static uint64_t held_clock[LOG_UNITS], held_expo[LOG_UNITS];

uint16_t log_crc16(const char *s, int n)
{
    uint16_t c = 0xFFFF;
    while (n--) {
        c ^= (uint16_t)((uint8_t)*s++) << 8;
        for (int k = 0; k < 8; k++)
            c = (c & 0x8000) ? (uint16_t)((c << 1) ^ 0x1021) : (uint16_t)(c << 1);
    }
    return c;
}

uint32_t log_crc32(const void *p, int n)
{
    const uint8_t *b = p;
    uint32_t c = 0xFFFFFFFFu;
    while (n--) {
        c ^= *b++;
        for (int k = 0; k < 8; k++)
            c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
    }
    return ~c;
}

static char *put_u64(char *p, uint64_t v)
{
    char t[20];
    int n = 0;
    do { t[n++] = (char)('0' + v % 10); v /= 10; } while (v);
    while (n) *p++ = t[--n];
    return p;
}

static char *put_hex4(char *p, uint16_t v)
{
    for (int s = 12; s >= 0; s -= 4) *p++ = "0123456789ABCDEF"[(v >> s) & 15];
    return p;
}

/* $asset,ref,unit,clock_ms,boot,seq,state,exposure_ms,event,incident,action*CRC16\n
 * event: B boot, E exposure report, F drop, U unit back, M maintenance */
static void emit(int unit, uint64_t clock, uint64_t expo, int state, char event, uint32_t incident, char action)
{
    char line[LOG_LINE], *p = line;
    *p++ = '$';
    p = put_u64(p, cfg.asset); *p++ = ',';
    p = put_u64(p, unit < 0 ? 0 : cfg.ref[unit]); *p++ = ',';
    p = put_u64(p, unit < 0 ? 99 : (uint64_t)unit); *p++ = ',';
    p = put_u64(p, clock); *p++ = ',';
    p = put_u64(p, st.boots); *p++ = ',';
    p = put_u64(p, st.seq++); *p++ = ',';
    p = put_u64(p, (uint64_t)state); *p++ = ',';
    p = put_u64(p, expo); *p++ = ',';
    *p++ = event; *p++ = ',';
    p = put_u64(p, incident); *p++ = ',';
    *p++ = action;
    uint16_t c = log_crc16(line + 1, (int)(p - line - 1));
    *p++ = '*';
    p = put_hex4(p, c);
    *p++ = '\n';
    board_send(line, (int)(p - line));
}

static void save(void)
{
    st.crc = log_crc32(&st, (int)offsetof(log_store_t, crc));
    board_save(&st, (int)sizeof st);
}

void log_init(const log_config_t *c)
{
    cfg = *c;
    if (!board_load(&st, (int)sizeof st) || st.magic != MAGIC
        || st.crc != log_crc32(&st, (int)offsetof(log_store_t, crc))) {
        uint8_t *b = (uint8_t *)&st;
        for (unsigned i = 0; i < sizeof st; i++) b[i] = 0;
        st.magic = MAGIC;
        for (int i = 0; i < LOG_UNITS; i++) st.state[i] = 1;
    }
    st.boots++;
    st.seq += 1000;             /* records sent after the last save leave a visible jump, never a repeat */
    last_ms = saved_ms = report_ms = board_millis();
    for (int i = 0; i < cfg.units; i++) {
        raw[i] = st.state[i];
        since[i] = last_ms;
        held[i] = 0;
    }
    save();
    emit(-1, st.clock_ms, 0, 1, 'B', 0, '-');
}

static void release(uint32_t now)
{
    int first = -1, n = 0;
    for (int i = 0; i < cfg.units; i++)
        if (held[i] && (first < 0 || (int32_t)(held_at[i] - held_at[first]) < 0)) first = i;
    if (first < 0 || now - held_at[first] < LOG_COMMON_MS + LOG_DEBOUNCE_MS) return;
    uint32_t t0 = held_at[first];
    for (int i = 0; i < cfg.units; i++) n += held[i] && held_at[i] - t0 <= LOG_COMMON_MS;
    uint32_t id = n >= LOG_COMMON_MIN ? ++st.incident : 0;
    for (int i = 0; i < cfg.units; i++)
        if (held[i] && held_at[i] - t0 <= LOG_COMMON_MS) {
            emit(i, held_clock[i], held_expo[i], 0, 'F', id, '-');
            held[i] = 0;
        }
    save();
}

void log_step(void)
{
    uint32_t now = board_millis(), dt = now - last_ms;      /* right across the wrap */
    last_ms = now;
    st.clock_ms += dt;
    for (int i = 0; i < cfg.units; i++) {
        if (st.state[i]) st.exposure_ms[i] += dt;
        uint8_t v = board_unit(i) ? 1 : 0;
        if (v != raw[i]) { raw[i] = v; since[i] = now; }
        if (raw[i] != st.state[i] && now - since[i] >= LOG_DEBOUNCE_MS) {
            uint32_t late = now - since[i];                 /* the change was seen `late` ms ago */
            st.state[i] = raw[i];
            if (raw[i]) {
                st.exposure_ms[i] += late;
                emit(i, st.clock_ms - late, st.exposure_ms[i] - late, 1, 'U', 0, '-');
            } else {
                st.exposure_ms[i] -= late < st.exposure_ms[i] ? late : st.exposure_ms[i];
                held[i] = 1;
                held_at[i] = since[i];
                held_clock[i] = st.clock_ms - late;
                held_expo[i] = st.exposure_ms[i];
            }
        }
    }
    release(now);
    if (now - report_ms >= LOG_REPORT_MS) {
        report_ms += LOG_REPORT_MS;
        for (int i = 0; i < cfg.units; i++) emit(i, st.clock_ms, st.exposure_ms[i], st.state[i], 'E', 0, '-');
    }
    if (now - saved_ms >= LOG_SAVE_MS) { saved_ms = now; save(); }
}

void log_action(int unit, char code)
{
    if (unit >= 0 && unit < cfg.units)
        emit(unit, st.clock_ms, st.exposure_ms[unit], st.state[unit], 'M', 0, code);
}
