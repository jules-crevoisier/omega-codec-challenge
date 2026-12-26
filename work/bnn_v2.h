#ifndef BNN_V2_H
#define BNN_V2_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define BNN2_H 384
#define BNN2_W 512
#define BNN2_PAD 8
#define BNN2_PW (BNN2_W + 2 * BNN2_PAD)
#define BNN2_PH (BNN2_H + 2 * BNN2_PAD)
#define BNN2_HD1 64
#define BNN2_HD2 32
#define BNN2_NF 117
#define BNN2_HTBL 4096
#define BNN2_CAP 16384
#define BNN2_BASE 1132
#define BNN2_V (BNN2_BASE + BNN2_HTBL)

typedef struct {
    float W1[BNN2_V][BNN2_HD1];
    float b1[BNN2_HD1];
    float W_mid[BNN2_HD2][BNN2_HD1];
    float b_mid[BNN2_HD2];
    float W2[5][BNN2_HD2];
    float b2[5];
    float W_lin[BNN2_V][5];
    float ema_w1[BNN2_V];
    float ema_lin[BNN2_V];
    float ema_mid[BNN2_HD2];
    float ema_w2[5];
    float h1[BNN2_HD1];
    float a1[BNN2_HD1];
    float h2[BNN2_HD2];
    float a2[BNN2_HD2];
    float p[5];
    uint16_t idx[BNN2_NF];
    int last_active;
    double active_bits;
    long active_cnt;
    uint32_t rep_rng;
    int rep_len;
    int rep_pos;
    uint16_t rep_idx[BNN2_CAP][BNN2_NF];
    uint8_t rep_tok[BNN2_CAP];
    float rep_w[BNN2_CAP];
} BNN2State;

static inline uint32_t bnn2_xorshift32(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static inline float bnn2_rand_sym(uint32_t *s, float scale) {
    uint32_t r = bnn2_xorshift32(s);
    float u = (float)(r & 0xFFFFFFu) / (float)0x1000000u;
    return (u * 2.0f - 1.0f) * scale;
}

static inline uint32_t bnn2_hash4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    uint64_t h = ((uint64_t)a) | ((uint64_t)b << 8) | ((uint64_t)c << 16) | ((uint64_t)d << 24);
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return (uint32_t)(h & (BNN2_HTBL - 1));
}

static inline uint32_t bnn2_hash5(uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t e) {
    uint64_t h = ((uint64_t)a) | ((uint64_t)b << 8) | ((uint64_t)c << 16) | ((uint64_t)d << 24) | ((uint64_t)e << 32);
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return (uint32_t)(h & (BNN2_HTBL - 1));
}

static inline uint32_t bnn2_hash5_id(uint32_t id, uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t e) {
    uint64_t h = ((uint64_t)id << 40) | ((uint64_t)a) | ((uint64_t)b << 8) | ((uint64_t)c << 16) | ((uint64_t)d << 24) | ((uint64_t)e << 32);
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return (uint32_t)(h & (BNN2_HTBL - 1));
}

static void bnn2_init(BNN2State *st) {
    memset(st, 0, sizeof(*st));
    uint32_t rng = 0x12345678u;
    for (int i = 0; i < BNN2_V; i++) {
        for (int j = 0; j < BNN2_HD1; j++) {
            st->W1[i][j] = bnn2_rand_sym(&rng, 0.025f);
        }
    }
    for (int i = 0; i < BNN2_HD2; i++) {
        for (int j = 0; j < BNN2_HD1; j++) {
            st->W_mid[i][j] = bnn2_rand_sym(&rng, 0.12f);
        }
    }
    for (int c = 0; c < 5; c++) {
        for (int j = 0; j < BNN2_HD2; j++) {
            st->W2[c][j] = bnn2_rand_sym(&rng, 0.15f);
        }
    }
    st->rep_rng = 0x9E3779B9u;
}

static inline int bnn2_at(const uint8_t *buf, int y, int x) {
    if (!buf) return 5;
    if ((unsigned)y >= BNN2_H || (unsigned)x >= BNN2_W) return 5;
    return (int)buf[(size_t)(y + BNN2_PAD) * BNN2_PW + (x + BNN2_PAD)];
}

static inline void bnn2_forward_idx(BNN2State *st, const uint16_t *idx) {
    for (int j = 0; j < BNN2_HD1; j++) st->h1[j] = st->b1[j];
    float z_lin[5] = {st->b2[0], st->b2[1], st->b2[2], st->b2[3], st->b2[4]};
    for (int k = 0; k < BNN2_NF; k++) {
        int r = (int)idx[k];
        const float *row = st->W1[r];
        for (int j = 0; j < BNN2_HD1; j++) {
            st->h1[j] += row[j];
        }
        const float *wl = st->W_lin[r];
        z_lin[0] += wl[0];
        z_lin[1] += wl[1];
        z_lin[2] += wl[2];
        z_lin[3] += wl[3];
        z_lin[4] += wl[4];
    }
    for (int j = 0; j < BNN2_HD1; j++) {
        float hj = st->h1[j];
        st->a1[j] = (hj > 0.0f) ? hj : 0.05f * hj;
    }
    for (int i = 0; i < BNN2_HD2; i++) {
        float acc = st->b_mid[i];
        const float *wm = st->W_mid[i];
        for (int j = 0; j < BNN2_HD1; j++) {
            acc += wm[j] * st->a1[j];
        }
        st->h2[i] = acc;
        st->a2[i] = (acc > 0.0f) ? acc : 0.05f * acc;
    }
    float z[5];
    float zmax = -1e30f;
    for (int c = 0; c < 5; c++) {
        float acc = z_lin[c];
        const float *w2c = st->W2[c];
        for (int j = 0; j < BNN2_HD2; j++) {
            acc += w2c[j] * st->a2[j];
        }
        z[c] = acc;
        if (acc > zmax) zmax = acc;
    }
    float sum_e = 0.0f;
    for (int c = 0; c < 5; c++) {
        st->p[c] = expf(z[c] - zmax);
        sum_e += st->p[c];
    }
    float inv_sum = 1.0f / sum_e;
    for (int c = 0; c < 5; c++) {
        st->p[c] *= inv_sum;
    }
}

static inline void bnn2_backward_idx(BNN2State *st, const uint16_t *idx, int tok, float sw) {
    float dz[5];
    float dz_norm2 = 0.0f;
    for (int c = 0; c < 5; c++) {
        float d = st->p[c] - (c == tok ? 1.0f : 0.0f);
        dz[c] = d;
        dz_norm2 += d * d;
    }

    float da2[BNN2_HD2];
    for (int i = 0; i < BNN2_HD2; i++) {
        da2[i] = dz[0] * st->W2[0][i]
               + dz[1] * st->W2[1][i]
               + dz[2] * st->W2[2][i]
               + dz[3] * st->W2[3][i]
               + dz[4] * st->W2[4][i];
    }

    float dh2[BNN2_HD2];
    for (int i = 0; i < BNN2_HD2; i++) {
        dh2[i] = da2[i] * (st->h2[i] > 0.0f ? 1.0f : 0.05f);
    }

    float da1[BNN2_HD1];
    memset(da1, 0, sizeof(da1));
    for (int i = 0; i < BNN2_HD2; i++) {
        float g = dh2[i];
        const float *wm = st->W_mid[i];
        for (int j = 0; j < BNN2_HD1; j++) {
            da1[j] += g * wm[j];
        }
    }

    float dh1[BNN2_HD1];
    float dh1_norm2 = 0.0f;
    for (int j = 0; j < BNN2_HD1; j++) {
        float d = da1[j] * (st->h1[j] > 0.0f ? 1.0f : 0.05f);
        dh1[j] = d;
        dh1_norm2 += d * d;
    }

    float a1_norm2 = 0.0f;
    for (int j = 0; j < BNN2_HD1; j++) a1_norm2 += st->a1[j] * st->a1[j];
    float a2_norm2 = 0.0f;
    for (int i = 0; i < BNN2_HD2; i++) a2_norm2 += st->a2[i] * st->a2[i];

    for (int c = 0; c < 5; c++) {
        float gn2 = dz[c] * dz[c] * (a2_norm2 + 1.0f);
        st->ema_w2[c] = 0.998f * st->ema_w2[c] + 0.002f * gn2;
        float lr2 = sw * 0.0030f / sqrtf(0.05f + st->ema_w2[c]);
        float g_c = lr2 * dz[c];
        float *w2c = st->W2[c];
        for (int i = 0; i < BNN2_HD2; i++) {
            float v = w2c[i] * 0.99998f - g_c * st->a2[i];
            if (v > 2.0f) v = 2.0f;
            else if (v < -2.0f) v = -2.0f;
            w2c[i] = v;
        }
        st->b2[c] -= g_c;
    }

    for (int i = 0; i < BNN2_HD2; i++) {
        float gn2 = dh2[i] * dh2[i] * (a1_norm2 + 1.0f);
        st->ema_mid[i] = 0.998f * st->ema_mid[i] + 0.002f * gn2;
        float lrm = sw * 0.0025f / sqrtf(0.05f + st->ema_mid[i]);
        float g_i = lrm * dh2[i];
        float *wm = st->W_mid[i];
        for (int j = 0; j < BNN2_HD1; j++) {
            float v = wm[j] * 0.99998f - g_i * st->a1[j];
            if (v > 1.5f) v = 1.5f;
            else if (v < -1.5f) v = -1.5f;
            wm[j] = v;
        }
        st->b_mid[i] -= g_i;
    }

    for (int k = 0; k < BNN2_NF; k++) {
        int r = (int)idx[k];
        st->ema_lin[r] = 0.998f * st->ema_lin[r] + 0.002f * dz_norm2;
        float step_lin = sw * 0.0018f / sqrtf(0.05f + st->ema_lin[r]);
        float *wl = st->W_lin[r];
        for (int c = 0; c < 5; c++) {
            float v = wl[c] * 0.99995f - step_lin * dz[c];
            if (v > 2.0f) v = 2.0f;
            else if (v < -2.0f) v = -2.0f;
            wl[c] = v;
        }

        st->ema_w1[r] = 0.998f * st->ema_w1[r] + 0.002f * dh1_norm2;
        float step_w1 = sw * 0.0014f / sqrtf(0.01f + st->ema_w1[r]);
        float *w1r = st->W1[r];
        for (int j = 0; j < BNN2_HD1; j++) {
            float u = w1r[j] * 0.99998f - step_w1 * dh1[j];
            if (u > 1.0f) u = 1.0f;
            else if (u < -1.0f) u = -1.0f;
            w1r[j] = u;
        }
    }
    for (int j = 0; j < BNN2_HD1; j++) {
        st->b1[j] -= sw * 0.0005f * dh1[j];
    }
}

static void bnn2_predict_pix(
    BNN2State *st,
    const uint8_t *cur,
    const uint8_t *pv,
    const uint8_t *p2,
    const uint8_t *cmap,
    const uint8_t *cmap2,
    const uint8_t *cmap3,
    const uint8_t *omap,
    int k_frame,
    int y,
    int x,
    int16_t *out_q8
) {
    int cW  = bnn2_at(cur, y, x - 1);
    int cN  = bnn2_at(cur, y - 1, x);
    int cNW = bnn2_at(cur, y - 1, x - 1);
    int cNE = bnn2_at(cur, y - 1, x + 1);
    int cW2 = bnn2_at(cur, y, x - 2);
    int cN2 = bnn2_at(cur, y - 2, x);

    const uint8_t *pv_use  = (k_frame > 0) ? pv : NULL;
    const uint8_t *cm1_use = (k_frame > 0 && cmap) ? cmap : NULL;
    const uint8_t *cm2_use = (k_frame > 0 && cmap2) ? cmap2 : NULL;
    const uint8_t *cm3_use = (k_frame >= 2 && cmap3) ? cmap3 : NULL;
    const uint8_t *p2_use  = (k_frame >= 2) ? p2 : NULL;
    const uint8_t *om_use  = (k_frame > 0 && omap) ? omap : NULL;

    int t1C  = bnn2_at(pv_use, y, x);
    int cm1C = bnn2_at(cm1_use, y, x);
    int cm1_gate = (k_frame > 0) ? (cmap ? cm1C : t1C) : 5;

    if (cW < 5 && cN == cW && cNW == cW && cNE == cW &&
        (k_frame == 0 || (t1C == cW && cm1_gate == cW))) {
        for (int c = 0; c < 5; c++) {
            out_q8[c] = (c == cW) ? (int16_t)(-1) : (int16_t)(-2048);
        }
        st->last_active = 0;
        return;
    }

    int t1S  = bnn2_at(pv_use, y + 1, x);
    int t1E  = bnn2_at(pv_use, y, x + 1);
    int cm1S = bnn2_at(cm1_use, y + 1, x);
    int cm1E = bnn2_at(cm1_use, y, x + 1);
    int cm2C = bnn2_at(cm2_use, y, x);
    int omC  = bnn2_at(om_use, y, x);

    static const int8_t cur_off[20][2] = {
        {0, -1}, {0, -2}, {0, -3},
        {-1, -2}, {-1, -1}, {-1, 0}, {-1, 1}, {-1, 2},
        {-2, -1}, {-2, 0}, {-2, 1}, {-3, 0},
        {0, -4}, {0, -8}, {-2, -2}, {-2, 2}, {-4, -4}, {-4, 0}, {-4, 4}, {-8, 0}
    };
    static const int8_t pv_off[29][2] = {
        {-1, -1}, {-1, 0}, {-1, 1},
        {0, -1}, {0, 0}, {0, 1},
        {1, -1}, {1, 0}, {1, 1},
        {0, -2}, {0, 2}, {-2, 0}, {2, 0},
        {0, -3}, {0, 3}, {-3, 0}, {3, 0},
        {-4, 0}, {4, 0}, {0, -4}, {0, 4},
        {-4, -4}, {-4, 4}, {4, -4}, {4, 4},
        {-8, 0}, {8, 0}, {0, -8}, {0, 8}
    };
    static const int8_t cm1_off[17][2] = {
        {-1, -1}, {-1, 0}, {-1, 1},
        {0, -1}, {0, 0}, {0, 1},
        {1, -1}, {1, 0}, {1, 1},
        {-2, 0}, {2, 0}, {0, -2}, {0, 2},
        {-4, 0}, {4, 0}, {0, -4}, {0, 4}
    };
    static const int8_t nbr5_off[5][2] = {
        {0, 0}, {-1, 0}, {1, 0}, {0, -1}, {0, 1}
    };
    static const int8_t nbr9_off[9][2] = {
        {-1, -1}, {-1, 0}, {-1, 1},
        {0, -1}, {0, 0}, {0, 1},
        {1, -1}, {1, 0}, {1, 1}
    };

    uint16_t *idx = st->idx;
    int m = 0;
    int base = 0;

    for (int i = 0; i < 20; i++) {
        idx[m++] = (uint16_t)(base + bnn2_at(cur, y + cur_off[i][0], x + cur_off[i][1]));
        base += 6;
    }
    for (int i = 0; i < 29; i++) {
        idx[m++] = (uint16_t)(base + bnn2_at(pv_use, y + pv_off[i][0], x + pv_off[i][1]));
        base += 6;
    }
    for (int i = 0; i < 17; i++) {
        idx[m++] = (uint16_t)(base + bnn2_at(cm1_use, y + cm1_off[i][0], x + cm1_off[i][1]));
        base += 6;
    }
    for (int i = 0; i < 5; i++) {
        idx[m++] = (uint16_t)(base + bnn2_at(cm2_use, y + nbr5_off[i][0], x + nbr5_off[i][1]));
        base += 6;
    }
    for (int i = 0; i < 5; i++) {
        idx[m++] = (uint16_t)(base + bnn2_at(cm3_use, y + nbr5_off[i][0], x + nbr5_off[i][1]));
        base += 6;
    }
    for (int i = 0; i < 5; i++) {
        idx[m++] = (uint16_t)(base + bnn2_at(p2_use, y + nbr5_off[i][0], x + nbr5_off[i][1]));
        base += 6;
    }
    for (int i = 0; i < 9; i++) {
        idx[m++] = (uint16_t)(base + bnn2_at(om_use, y + nbr9_off[i][0], x + nbr9_off[i][1]));
        base += 6;
    }

    idx[m++] = (uint16_t)(base + cW * 6 + cN);   base += 36;
    idx[m++] = (uint16_t)(base + cW * 6 + cNW);  base += 36;
    idx[m++] = (uint16_t)(base + cN * 6 + cNE);  base += 36;
    idx[m++] = (uint16_t)(base + cW * 6 + t1C);  base += 36;
    idx[m++] = (uint16_t)(base + cN * 6 + t1C);  base += 36;
    idx[m++] = (uint16_t)(base + t1C * 6 + cm1C); base += 36;
    idx[m++] = (uint16_t)(base + t1C * 6 + cm2C); base += 36;
    idx[m++] = (uint16_t)(base + t1C * 6 + omC);  base += 36;

    int run_W = 0;
    if (cW < 5) {
        int r = 1;
        while (r < 32 && bnn2_at(cur, y, x - 1 - r) == cW) r++;
        run_W = r - 1;
    }
    int run_W_b = (run_W == 0) ? 0 : (run_W == 1) ? 1 : (run_W <= 3) ? 2 : (run_W <= 7) ? 3 : (run_W <= 15) ? 4 : 5;

    int run_N = 0;
    if (cN < 5) {
        int r = 1;
        while (r < 32 && bnn2_at(cur, y - 1 - r, x) == cN) r++;
        run_N = r - 1;
    }
    int run_N_b = (run_N == 0) ? 0 : (run_N == 1) ? 1 : (run_N <= 3) ? 2 : (run_N <= 7) ? 3 : (run_N <= 15) ? 4 : 5;

    idx[m++] = (uint16_t)(base + cW * 6 + run_W_b); base += 36;
    idx[m++] = (uint16_t)(base + cN * 6 + run_N_b); base += 36;

    idx[m++] = (uint16_t)(base + (y >> 4)); base += 24;
    idx[m++] = (uint16_t)(base + (x >> 5)); base += 16;
    idx[m++] = (uint16_t)(base + (y >> 5) * 16 + (x >> 5)); base += 192;

    int t1W   = bnn2_at(pv_use, y, x - 1);
    int t1N   = bnn2_at(pv_use, y - 1, x);
    int t1NW  = bnn2_at(pv_use, y - 1, x - 1);
    int t1NE  = bnn2_at(pv_use, y - 1, x + 1);
    int cm1W  = bnn2_at(cm1_use, y, x - 1);
    int cm1N  = bnn2_at(cm1_use, y - 1, x);
    int p2C   = bnn2_at(p2_use, y, x);

    idx[m++] = (uint16_t)(base + bnn2_hash5_id(0,  cW, cN, cNW, cNE, 0));
    idx[m++] = (uint16_t)(base + bnn2_hash5_id(1,  cW, cN, cW2, cN2, 0));
    idx[m++] = (uint16_t)(base + bnn2_hash5_id(2,  cW, cN, t1C, cm1C, 0));
    idx[m++] = (uint16_t)(base + bnn2_hash5_id(3,  t1C, t1W, t1N, t1E, t1S));
    idx[m++] = (uint16_t)(base + bnn2_hash5_id(4,  cm1C, cm1W, cm1N, cm1E, cm1S));
    idx[m++] = (uint16_t)(base + bnn2_hash5_id(5,  t1C, cm1C, cm2C, omC, p2C));
    idx[m++] = (uint16_t)(base + bnn2_hash5_id(6,  cW, cN, t1S, t1E, 0));
    idx[m++] = (uint16_t)(base + bnn2_hash5_id(7,  cW, cN, cm1S, cm1E, 0));
    idx[m++] = (uint16_t)(base + bnn2_hash5_id(8,  cW, cN, run_W_b, run_N_b, 0));
    idx[m++] = (uint16_t)(base + bnn2_hash5_id(9,  cW, cN, t1C, y >> 5, 0));
    idx[m++] = (uint16_t)(base + bnn2_hash5_id(10, cW, cNW, t1C, t1NW, 0));
    idx[m++] = (uint16_t)(base + bnn2_hash5_id(11, cN, cNE, t1C, t1NE, 0));
    idx[m++] = (uint16_t)(base + bnn2_hash5_id(12, cW, cN, omC, cm2C, 0));
    idx[m++] = (uint16_t)(base + bnn2_hash5_id(13, t1C, cm1C, y >> 5, x >> 6, 0));

    bnn2_forward_idx(st, idx);

    for (int c = 0; c < 5; c++) {
        float pc = st->p[c] < 1e-4f ? 1e-4f : st->p[c];
        int li = (int)roundf(log2f(pc) * 256.0f);
        if (li > 0) li = 0;
        if (li < -8192) li = -8192;
        out_q8[c] = (int16_t)li;
    }
    st->last_active = 1;
}

static void bnn2_update_pix(BNN2State *st, int tok, int32_t pix_q4) {
    if (!st->last_active) return;

    float p_tok = st->p[tok] < 1e-4f ? 1e-4f : st->p[tok];
    st->active_bits += -log2((double)p_tok);
    st->active_cnt++;

    int32_t q4c = pix_q4 < 0 ? 0 : (pix_q4 > 128 ? 128 : pix_q4);
    float w = 0.5f + 0.10f * (float)q4c;
    float sw = sqrtf(w);

    bnn2_backward_idx(st, st->idx, tok, sw);

    if (pix_q4 >= 8) {
        int pos = st->rep_pos;
        memcpy(st->rep_idx[pos], st->idx, sizeof(uint16_t) * BNN2_NF);
        st->rep_tok[pos] = (uint8_t)tok;
        st->rep_w[pos] = w;
        st->rep_pos = (pos + 1) & (BNN2_CAP - 1);
        if (st->rep_len < BNN2_CAP) st->rep_len++;
    }
}

static void bnn2_replay_frame(BNN2State *st, int n_steps) {
    if (st->rep_len <= 0) return;
    int n_run = (st->rep_len < n_steps) ? st->rep_len : n_steps;
    for (int s = 0; s < n_run; s++) {
        int pos = (int)(bnn2_xorshift32(&st->rep_rng) % (uint32_t)st->rep_len);
        const uint16_t *idx = st->rep_idx[pos];
        int tok = (int)st->rep_tok[pos];
        float sw = 0.5f * sqrtf(st->rep_w[pos]);
        bnn2_forward_idx(st, idx);
        bnn2_backward_idx(st, idx, tok, sw);
    }
}

#endif
