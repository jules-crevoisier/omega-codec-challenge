#ifndef BNN_ONLINE_H
#define BNN_ONLINE_H

#include <math.h>
#include <stdint.h>
#include <string.h>

#define BNN_H 384
#define BNN_W 512
#define BNN_PAD 8
#define BNN_PW (BNN_W + 2 * BNN_PAD)
#define BNN_PH (BNN_H + 2 * BNN_PAD)
#define BNN_NF 91
#define BNN_V 814
#define BNN_HD 64

typedef struct {
    float W1[BNN_V][BNN_HD];
    float b1[BNN_HD];
    float W2[5][BNN_HD];
    float b2[5];
    float W_lin[BNN_V][5];
    float ema_w1[BNN_V];
    float ema_lin[BNN_V];
    float ema_w2[5];
    float h[BNN_HD];
    float a[BNN_HD];
    float p[5];
    int idx[BNN_NF];
    int last_active;
    double active_bits;
    long active_cnt;
} BNNState;

static inline uint32_t bnn_xorshift32(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static inline float bnn_rand_sym(uint32_t *s, float scale) {
    uint32_t r = bnn_xorshift32(s);
    float u = (float)(r & 0xFFFFFFu) / (float)0x1000000u;
    return (u * 2.0f - 1.0f) * scale;
}

static void bnn_init(BNNState *st) {
    memset(st, 0, sizeof(*st));
    uint32_t rng = 0x12345678u;
    for (int i = 0; i < BNN_V; i++) {
        for (int j = 0; j < BNN_HD; j++) {
            st->W1[i][j] = bnn_rand_sym(&rng, 0.03f);
        }
    }
    for (int c = 0; c < 5; c++) {
        for (int j = 0; j < BNN_HD; j++) {
            st->W2[c][j] = bnn_rand_sym(&rng, 0.05f);
        }
    }
}

static inline int bnn_at(const uint8_t *buf, int y, int x) {
    if (!buf) return 5;
    int py = y + BNN_PAD, px = x + BNN_PAD;
    if ((unsigned)py >= BNN_PH || (unsigned)px >= BNN_PW) return 5;
    return (int)buf[(size_t)py * BNN_PW + px];
}

static void bnn_predict_pix(
    BNNState *st,
    const uint8_t *cur,
    const uint8_t *pv,
    const uint8_t *p2,
    const uint8_t *cmap,
    const uint8_t *cmap2,
    const uint8_t *cmap3,
    int k_frame,
    int y,
    int x,
    int16_t *out_q8
) {
    int cW = bnn_at(cur, y, x - 1);
    int cN = bnn_at(cur, y - 1, x);
    int cNW = bnn_at(cur, y - 1, x - 1);
    int cNE = bnn_at(cur, y - 1, x + 1);
    int t1C = (k_frame > 0) ? bnn_at(pv, y, x) : 5;
    int cm1C = (k_frame > 0) ? (cmap ? bnn_at(cmap, y, x) : t1C) : 5;

    if (cW < 5 && cN == cW && cNW == cW && cNE == cW &&
        (k_frame == 0 || (t1C == cW && cm1C == cW))) {
        for (int c = 0; c < 5; c++) {
            out_q8[c] = (c == cW) ? (int16_t)(-1) : (int16_t)(-2048);
        }
        st->last_active = 0;
        return;
    }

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

    int *idx = st->idx;
    int m = 0;
    int base = 0;

    for (int i = 0; i < 20; i++) {
        idx[m++] = base + bnn_at(cur, y + cur_off[i][0], x + cur_off[i][1]);
        base += 6;
    }
    const uint8_t *pv_use = (k_frame > 0) ? pv : NULL;
    for (int i = 0; i < 29; i++) {
        idx[m++] = base + bnn_at(pv_use, y + pv_off[i][0], x + pv_off[i][1]);
        base += 6;
    }
    const uint8_t *cm1_use = (k_frame > 0 && cmap) ? cmap : NULL;
    for (int i = 0; i < 17; i++) {
        idx[m++] = base + bnn_at(cm1_use, y + cm1_off[i][0], x + cm1_off[i][1]);
        base += 6;
    }
    const uint8_t *cm2_use = (k_frame > 0 && cmap2) ? cmap2 : NULL;
    for (int i = 0; i < 5; i++) {
        idx[m++] = base + bnn_at(cm2_use, y + nbr5_off[i][0], x + nbr5_off[i][1]);
        base += 6;
    }
    const uint8_t *cm3_use = (k_frame >= 2 && cmap3) ? cmap3 : NULL;
    for (int i = 0; i < 5; i++) {
        idx[m++] = base + bnn_at(cm3_use, y + nbr5_off[i][0], x + nbr5_off[i][1]);
        base += 6;
    }
    const uint8_t *p2_use = (k_frame >= 2) ? p2 : NULL;
    for (int i = 0; i < 5; i++) {
        idx[m++] = base + bnn_at(p2_use, y + nbr5_off[i][0], x + nbr5_off[i][1]);
        base += 6;
    }

    int cm2C = bnn_at(cm2_use, y, x);
    int p2C = bnn_at(p2_use, y, x);
    int cm1_val = (k_frame > 0 && cmap) ? bnn_at(cmap, y, x) : 5;
    idx[m++] = base + cW * 6 + cN;       base += 36;
    idx[m++] = base + cW * 6 + cNW;      base += 36;
    idx[m++] = base + cN * 6 + cNE;      base += 36;
    idx[m++] = base + cW * 6 + t1C;      base += 36;
    idx[m++] = base + cN * 6 + t1C;      base += 36;
    idx[m++] = base + t1C * 6 + cm1_val; base += 36;
    idx[m++] = base + t1C * 6 + cm2C;    base += 36;
    idx[m++] = base + t1C * 6 + p2C;     base += 36;

    idx[m++] = base + (y >> 4);          base += 24;
    idx[m++] = base + (x >> 5);          base += 16;

    for (int j = 0; j < BNN_HD; j++) st->h[j] = st->b1[j];
    float z_lin[5] = {st->b2[0], st->b2[1], st->b2[2], st->b2[3], st->b2[4]};
    for (int k = 0; k < BNN_NF; k++) {
        int r = idx[k];
        const float *row = st->W1[r];
        for (int j = 0; j < BNN_HD; j++) {
            st->h[j] += row[j];
        }
        const float *wl = st->W_lin[r];
        z_lin[0] += wl[0];
        z_lin[1] += wl[1];
        z_lin[2] += wl[2];
        z_lin[3] += wl[3];
        z_lin[4] += wl[4];
    }
    for (int j = 0; j < BNN_HD; j++) {
        float hj = st->h[j];
        st->a[j] = (hj > 0.0f) ? hj : 0.05f * hj;
    }

    float z[5];
    float zmax = -1e30f;
    for (int c = 0; c < 5; c++) {
        float acc = z_lin[c];
        const float *w2c = st->W2[c];
        for (int j = 0; j < BNN_HD; j++) {
            acc += w2c[j] * st->a[j];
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
        float pc = st->p[c] < 1e-4f ? 1e-4f : st->p[c];
        int li = (int)roundf(log2f(pc) * 256.0f);
        if (li > 0) li = 0;
        if (li < -8192) li = -8192;
        out_q8[c] = (int16_t)li;
    }
    st->last_active = 1;
}

static void bnn_update_pix(BNNState *st, int tok) {
    if (!st->last_active) return;

    float p_tok = st->p[tok] < 1e-4f ? 1e-4f : st->p[tok];
    st->active_bits += -log2((double)p_tok);
    st->active_cnt++;

    float dz[5];
    float dz_norm2 = 0.0f;
    for (int c = 0; c < 5; c++) {
        float d = st->p[c] - (c == tok ? 1.0f : 0.0f);
        dz[c] = d;
        dz_norm2 += d * d;
    }

    float da[BNN_HD];
    for (int j = 0; j < BNN_HD; j++) {
        da[j] = dz[0] * st->W2[0][j]
              + dz[1] * st->W2[1][j]
              + dz[2] * st->W2[2][j]
              + dz[3] * st->W2[3][j]
              + dz[4] * st->W2[4][j];
    }

    float dh[BNN_HD];
    float dh_norm2 = 0.0f;
    for (int j = 0; j < BNN_HD; j++) {
        float d = da[j] * (st->h[j] > 0.0f ? 1.0f : 0.05f);
        dh[j] = d;
        dh_norm2 += d * d;
    }

    float a_norm2 = 0.0f;
    for (int j = 0; j < BNN_HD; j++) {
        a_norm2 += st->a[j] * st->a[j];
    }

    for (int c = 0; c < 5; c++) {
        float gn2 = dz[c] * dz[c] * (a_norm2 + 1.0f);
        st->ema_w2[c] = 0.998f * st->ema_w2[c] + 0.002f * gn2;
        float lr2 = 0.0025f / sqrtf(0.05f + st->ema_w2[c]);
        float g_c = lr2 * dz[c];
        float *w2c = st->W2[c];
        for (int j = 0; j < BNN_HD; j++) {
            w2c[j] = w2c[j] * 0.99998f - g_c * st->a[j];
        }
        st->b2[c] -= g_c;
    }

    for (int k = 0; k < BNN_NF; k++) {
        int r = st->idx[k];
        st->ema_lin[r] = 0.998f * st->ema_lin[r] + 0.002f * dz_norm2;
        float step_lin = 0.0012f / sqrtf(0.05f + st->ema_lin[r]);
        float *wl = st->W_lin[r];
        for (int c = 0; c < 5; c++) {
            float v = wl[c] * 0.99995f - step_lin * dz[c];
            if (v > 1.5f) v = 1.5f;
            else if (v < -1.5f) v = -1.5f;
            wl[c] = v;
        }

        st->ema_w1[r] = 0.998f * st->ema_w1[r] + 0.002f * dh_norm2;
        float step_w1 = 0.0012f / sqrtf(0.01f + st->ema_w1[r]);
        float *w1r = st->W1[r];
        for (int j = 0; j < BNN_HD; j++) {
            float u = w1r[j] * 0.99998f - step_w1 * dh[j];
            if (u > 1.0f) u = 1.0f;
            else if (u < -1.0f) u = -1.0f;
            w1r[j] = u;
        }
    }
    for (int j = 0; j < BNN_HD; j++) {
        st->b1[j] -= 0.0005f * dh[j];
    }
}

#endif
