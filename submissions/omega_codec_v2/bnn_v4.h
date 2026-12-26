#ifndef BNN_V4_H
#define BNN_V4_H

#include <math.h>
#include <stdint.h>
#include <string.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif

#define BNN4_H 384
#define BNN4_W 512
#define BNN4_PAD 8
#define BNN4_PW (BNN4_W + 2 * BNN4_PAD)
#define BNN4_PH (BNN4_H + 2 * BNN4_PAD)

/* bnn_v4a: Upgraded compact online BNN (NF=101, V=1024, HD=64, AVX2).
 * Keeps bnn_online's exact proven HD=64 & 91 base features, plus ONLY
 * small-cardinality high-signal additions: omap 5-nbr, run_W/run_N,
 * and (cW,cm1C), (cN,cm1C), (t1C,omC) pairs. */
#define BNN4_NF 101
#define BNN4_V 1024
#define BNN4_HD 64

typedef struct {
    float W1[BNN4_V][BNN4_HD];
    float b1[BNN4_HD];
    float W2[5][BNN4_HD];
    float b2[5];
    float W_lin[BNN4_V][5];
    float ema_w1[BNN4_V];
    float ema_lin[BNN4_V];
    float ema_w2[5];
    float h[BNN4_HD];
    float a[BNN4_HD];
    float p[5];
    int idx[BNN4_NF];
    int last_active;
    double active_bits;
    long active_cnt;
} BNN4State;

/* BNNFastState: Fast-adapting dual-timescale companion BNN (NF=91, V=814, HD=32, AVX2).
 * 2.5x learning rate, faster EMA (0.99), stronger decay (0.9999). */
#define BNNF_NF 91
#define BNNF_V 814
#define BNNF_HD 32

typedef struct {
    float W1[BNNF_V][BNNF_HD];
    float b1[BNNF_HD];
    float W2[5][BNNF_HD];
    float b2[5];
    float W_lin[BNNF_V][5];
    float ema_w1[BNNF_V];
    float ema_lin[BNNF_V];
    float ema_w2[5];
    float h[BNNF_HD];
    float a[BNNF_HD];
    float p[5];
    int idx[BNNF_NF];
    int last_active;
    double active_bits;
    long active_cnt;
} BNNFastState;

static inline uint32_t bnn4_xorshift32(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static inline float bnn4_rand_sym(uint32_t *s, float scale) {
    uint32_t r = bnn4_xorshift32(s);
    float u = (float)(r & 0xFFFFFFu) / (float)0x1000000u;
    return (u * 2.0f - 1.0f) * scale;
}

static inline int bnn4_at(const uint8_t *buf, int y, int x) {
    if (!buf) return 5;
    int py = y + BNN4_PAD, px = x + BNN4_PAD;
    if ((unsigned)py >= BNN4_PH || (unsigned)px >= BNN4_PW) return 5;
    return (int)buf[(size_t)py * BNN4_PW + px];
}

static void bnn4_init(BNN4State *st) {
    memset(st, 0, sizeof(*st));
    uint32_t rng = 0x12345678u;
    for (int i = 0; i < BNN4_V; i++) {
        for (int j = 0; j < BNN4_HD; j++) {
            st->W1[i][j] = bnn4_rand_sym(&rng, 0.03f);
        }
    }
    for (int c = 0; c < 5; c++) {
        for (int j = 0; j < BNN4_HD; j++) {
            st->W2[c][j] = bnn4_rand_sym(&rng, 0.05f);
        }
    }
}

static void bnnf_init(BNNFastState *st) {
    memset(st, 0, sizeof(*st));
    uint32_t rng = 0x9E3779B9u;
    for (int i = 0; i < BNNF_V; i++) {
        for (int j = 0; j < BNNF_HD; j++) {
            st->W1[i][j] = bnn4_rand_sym(&rng, 0.035f);
        }
    }
    for (int c = 0; c < 5; c++) {
        for (int j = 0; j < BNNF_HD; j++) {
            st->W2[c][j] = bnn4_rand_sym(&rng, 0.06f);
        }
    }
}

static void bnn4_predict_pix(
    BNN4State *st,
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
    int cW = bnn4_at(cur, y, x - 1);
    int cN = bnn4_at(cur, y - 1, x);
    int cNW = bnn4_at(cur, y - 1, x - 1);
    int cNE = bnn4_at(cur, y - 1, x + 1);
    int t1C = (k_frame > 0) ? bnn4_at(pv, y, x) : 5;
    int cm1C = (k_frame > 0) ? (cmap ? bnn4_at(cmap, y, x) : t1C) : 5;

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
    int m = 0, base = 0;

    for (int i = 0; i < 20; i++) { idx[m++] = base + bnn4_at(cur, y + cur_off[i][0], x + cur_off[i][1]); base += 6; }
    const uint8_t *pv_use = (k_frame > 0) ? pv : NULL;
    for (int i = 0; i < 29; i++) { idx[m++] = base + bnn4_at(pv_use, y + pv_off[i][0], x + pv_off[i][1]); base += 6; }
    const uint8_t *cm1_use = (k_frame > 0 && cmap) ? cmap : NULL;
    for (int i = 0; i < 17; i++) { idx[m++] = base + bnn4_at(cm1_use, y + cm1_off[i][0], x + cm1_off[i][1]); base += 6; }
    const uint8_t *cm2_use = (k_frame > 0 && cmap2) ? cmap2 : NULL;
    for (int i = 0; i < 5; i++) { idx[m++] = base + bnn4_at(cm2_use, y + nbr5_off[i][0], x + nbr5_off[i][1]); base += 6; }
    const uint8_t *cm3_use = (k_frame >= 2 && cmap3) ? cmap3 : NULL;
    for (int i = 0; i < 5; i++) { idx[m++] = base + bnn4_at(cm3_use, y + nbr5_off[i][0], x + nbr5_off[i][1]); base += 6; }
    const uint8_t *p2_use = (k_frame >= 2) ? p2 : NULL;
    for (int i = 0; i < 5; i++) { idx[m++] = base + bnn4_at(p2_use, y + nbr5_off[i][0], x + nbr5_off[i][1]); base += 6; }
    const uint8_t *om_use = (k_frame > 0 && omap) ? omap : NULL;
    for (int i = 0; i < 5; i++) { idx[m++] = base + bnn4_at(om_use, y + nbr5_off[i][0], x + nbr5_off[i][1]); base += 6; }

    int cm2C = bnn4_at(cm2_use, y, x);
    int p2C = bnn4_at(p2_use, y, x);
    int omC = bnn4_at(om_use, y, x);
    int cm1_val = (k_frame > 0 && cmap) ? bnn4_at(cmap, y, x) : 5;

    idx[m++] = base + cW * 6 + cN;      base += 36;
    idx[m++] = base + cW * 6 + cNW;     base += 36;
    idx[m++] = base + cN * 6 + cNE;     base += 36;
    idx[m++] = base + cW * 6 + t1C;     base += 36;
    idx[m++] = base + cN * 6 + t1C;     base += 36;
    idx[m++] = base + t1C * 6 + cm1_val; base += 36;
    idx[m++] = base + t1C * 6 + cm2C;   base += 36;
    idx[m++] = base + t1C * 6 + p2C;    base += 36;
    idx[m++] = base + cW * 6 + cm1_val; base += 36;
    idx[m++] = base + cN * 6 + cm1_val; base += 36;
    idx[m++] = base + t1C * 6 + omC;    base += 36;

    int run_W = 0;
    if (cW < 5) {
        int r = 1;
        while (r < 32 && bnn4_at(cur, y, x - 1 - r) == cW) r++;
        run_W = r - 1;
    }
    int run_W_b = (run_W == 0) ? 0 : (run_W == 1) ? 1 : (run_W <= 3) ? 2 : (run_W <= 7) ? 3 : (run_W <= 15) ? 4 : 5;

    int run_N = 0;
    if (cN < 5) {
        int r = 1;
        while (r < 32 && bnn4_at(cur, y - 1 - r, x) == cN) r++;
        run_N = r - 1;
    }
    int run_N_b = (run_N == 0) ? 0 : (run_N == 1) ? 1 : (run_N <= 3) ? 2 : (run_N <= 7) ? 3 : (run_N <= 15) ? 4 : 5;

    idx[m++] = base + cW * 6 + run_W_b; base += 36;
    idx[m++] = base + cN * 6 + run_N_b; base += 36;

    idx[m++] = base + (y >> 4);         base += 24;
    idx[m++] = base + (x >> 5);         base += 16;

    float z_lin[5] = {st->b2[0], st->b2[1], st->b2[2], st->b2[3], st->b2[4]};
#ifdef __AVX2__
    __m256 hvec[BNN4_HD / 8];
    for (int jb = 0; jb < BNN4_HD / 8; jb++) hvec[jb] = _mm256_loadu_ps(st->b1 + jb * 8);
    for (int k = 0; k < BNN4_NF; k++) {
        int r = idx[k];
        const float *row = st->W1[r];
        for (int jb = 0; jb < BNN4_HD / 8; jb++) hvec[jb] = _mm256_add_ps(hvec[jb], _mm256_loadu_ps(row + jb * 8));
        const float *wl = st->W_lin[r];
        z_lin[0] += wl[0]; z_lin[1] += wl[1]; z_lin[2] += wl[2]; z_lin[3] += wl[3]; z_lin[4] += wl[4];
    }
    __m256 vzero = _mm256_setzero_ps(), vleak = _mm256_set1_ps(0.05f);
    for (int jb = 0; jb < BNN4_HD / 8; jb++) {
        __m256 hv = hvec[jb];
        _mm256_storeu_ps(st->h + jb * 8, hv);
        __m256 av = _mm256_blendv_ps(_mm256_mul_ps(hv, vleak), hv, _mm256_cmp_ps(hv, vzero, _CMP_GT_OQ));
        _mm256_storeu_ps(st->a + jb * 8, av);
    }
    float z[5], zmax = -1e30f;
    for (int c = 0; c < 5; c++) {
        const float *w2c = st->W2[c];
        __m256 sumv = _mm256_setzero_ps();
        for (int jb = 0; jb < BNN4_HD / 8; jb++) sumv = _mm256_add_ps(sumv, _mm256_mul_ps(_mm256_loadu_ps(w2c + jb * 8), _mm256_loadu_ps(st->a + jb * 8)));
        float tmp[8]; _mm256_storeu_ps(tmp, sumv);
        float acc = z_lin[c] + (tmp[0] + tmp[1] + tmp[2] + tmp[3]) + (tmp[4] + tmp[5] + tmp[6] + tmp[7]);
        z[c] = acc; if (acc > zmax) zmax = acc;
    }
#else
    for (int j = 0; j < BNN4_HD; j++) st->h[j] = st->b1[j];
    for (int k = 0; k < BNN4_NF; k++) {
        int r = idx[k];
        const float *row = st->W1[r];
        for (int j = 0; j < BNN4_HD; j++) st->h[j] += row[j];
        const float *wl = st->W_lin[r];
        z_lin[0] += wl[0]; z_lin[1] += wl[1]; z_lin[2] += wl[2]; z_lin[3] += wl[3]; z_lin[4] += wl[4];
    }
    for (int j = 0; j < BNN4_HD; j++) { float hj = st->h[j]; st->a[j] = (hj > 0.0f) ? hj : 0.05f * hj; }
    float z[5], zmax = -1e30f;
    for (int c = 0; c < 5; c++) {
        float acc = z_lin[c];
        const float *w2c = st->W2[c];
        for (int j = 0; j < BNN4_HD; j++) acc += w2c[j] * st->a[j];
        z[c] = acc; if (acc > zmax) zmax = acc;
    }
#endif
    float sum_e = 0.0f;
    for (int c = 0; c < 5; c++) { st->p[c] = expf(z[c] - zmax); sum_e += st->p[c]; }
    float inv_sum = 1.0f / sum_e;
    for (int c = 0; c < 5; c++) {
        st->p[c] *= inv_sum;
        float pc = st->p[c] < 1e-4f ? 1e-4f : st->p[c];
        int li = (int)roundf(log2f(pc) * 256.0f);
        if (li > 0) li = 0; if (li < -8192) li = -8192;
        out_q8[c] = (int16_t)li;
    }
    st->last_active = 1;
}

static void bnn4_update_pix(BNN4State *st, int tok) {
    if (!st->last_active) return;
    float p_tok = st->p[tok] < 1e-4f ? 1e-4f : st->p[tok];
    st->active_bits += -log2((double)p_tok);
    st->active_cnt++;

    float dz[5], dz_norm2 = 0.0f;
    for (int c = 0; c < 5; c++) { float d = st->p[c] - (c == tok ? 1.0f : 0.0f); dz[c] = d; dz_norm2 += d * d; }
    float dh[BNN4_HD], dh_norm2 = 0.0f, a_norm2 = 0.0f;

#ifdef __AVX2__
    __m256 vdz0 = _mm256_set1_ps(dz[0]), vdz1 = _mm256_set1_ps(dz[1]), vdz2 = _mm256_set1_ps(dz[2]);
    __m256 vdz3 = _mm256_set1_ps(dz[3]), vdz4 = _mm256_set1_ps(dz[4]);
    __m256 vzero = _mm256_setzero_ps(), v1 = _mm256_set1_ps(1.0f), vleak = _mm256_set1_ps(0.05f);
    __m256 vdh2 = _mm256_setzero_ps(), va2 = _mm256_setzero_ps();
    for (int jb = 0; jb < BNN4_HD / 8; jb++) {
        int off = jb * 8;
        __m256 da = _mm256_mul_ps(vdz0, _mm256_loadu_ps(st->W2[0] + off));
        da = _mm256_add_ps(da, _mm256_mul_ps(vdz1, _mm256_loadu_ps(st->W2[1] + off)));
        da = _mm256_add_ps(da, _mm256_mul_ps(vdz2, _mm256_loadu_ps(st->W2[2] + off)));
        da = _mm256_add_ps(da, _mm256_mul_ps(vdz3, _mm256_loadu_ps(st->W2[3] + off)));
        da = _mm256_add_ps(da, _mm256_mul_ps(vdz4, _mm256_loadu_ps(st->W2[4] + off)));
        __m256 hv = _mm256_loadu_ps(st->h + off);
        __m256 dhv = _mm256_mul_ps(da, _mm256_blendv_ps(vleak, v1, _mm256_cmp_ps(hv, vzero, _CMP_GT_OQ)));
        _mm256_storeu_ps(dh + off, dhv);
        vdh2 = _mm256_add_ps(vdh2, _mm256_mul_ps(dhv, dhv));
        __m256 av = _mm256_loadu_ps(st->a + off);
        va2 = _mm256_add_ps(va2, _mm256_mul_ps(av, av));
    }
    {
        float t1[8], t2[8]; _mm256_storeu_ps(t1, vdh2); _mm256_storeu_ps(t2, va2);
        dh_norm2 = (t1[0] + t1[1] + t1[2] + t1[3]) + (t1[4] + t1[5] + t1[6] + t1[7]);
        a_norm2  = (t2[0] + t2[1] + t2[2] + t2[3]) + (t2[4] + t2[5] + t2[6] + t2[7]);
    }
    __m256 vdec2 = _mm256_set1_ps(0.99998f);
    for (int c = 0; c < 5; c++) {
        float gn2 = dz[c] * dz[c] * (a_norm2 + 1.0f);
        st->ema_w2[c] = 0.998f * st->ema_w2[c] + 0.002f * gn2;
        float lr2 = 0.0025f / sqrtf(0.05f + st->ema_w2[c]);
        float g_c = lr2 * dz[c];
        __m256 vg = _mm256_set1_ps(g_c);
        float *w2c = st->W2[c];
        for (int jb = 0; jb < BNN4_HD / 8; jb++) {
            int off = jb * 8;
            __m256 wv = _mm256_sub_ps(_mm256_mul_ps(_mm256_loadu_ps(w2c + off), vdec2), _mm256_mul_ps(vg, _mm256_loadu_ps(st->a + off)));
            _mm256_storeu_ps(w2c + off, wv);
        }
        st->b2[c] -= g_c;
    }
    __m256 vmax1 = _mm256_set1_ps(1.0f), vmin1 = _mm256_set1_ps(-1.0f);
    for (int k = 0; k < BNN4_NF; k++) {
        int r = st->idx[k];
        st->ema_lin[r] = 0.998f * st->ema_lin[r] + 0.002f * dz_norm2;
        float step_lin = 0.0012f / sqrtf(0.05f + st->ema_lin[r]);
        float *wl = st->W_lin[r];
        for (int c = 0; c < 5; c++) {
            float v = wl[c] * 0.99995f - step_lin * dz[c];
            if (v > 1.5f) v = 1.5f; else if (v < -1.5f) v = -1.5f;
            wl[c] = v;
        }
        st->ema_w1[r] = 0.998f * st->ema_w1[r] + 0.002f * dh_norm2;
        float step_w1 = 0.0012f / sqrtf(0.01f + st->ema_w1[r]);
        __m256 vst = _mm256_set1_ps(step_w1);
        float *w1r = st->W1[r];
        for (int jb = 0; jb < BNN4_HD / 8; jb++) {
            int off = jb * 8;
            __m256 uv = _mm256_sub_ps(_mm256_mul_ps(_mm256_loadu_ps(w1r + off), vdec2), _mm256_mul_ps(vst, _mm256_loadu_ps(dh + off)));
            _mm256_storeu_ps(w1r + off, _mm256_min_ps(vmax1, _mm256_max_ps(vmin1, uv)));
        }
    }
    __m256 vblr = _mm256_set1_ps(0.0005f);
    for (int jb = 0; jb < BNN4_HD / 8; jb++) {
        int off = jb * 8;
        _mm256_storeu_ps(st->b1 + off, _mm256_sub_ps(_mm256_loadu_ps(st->b1 + off), _mm256_mul_ps(vblr, _mm256_loadu_ps(dh + off))));
    }
#else
    float da[BNN4_HD];
    for (int j = 0; j < BNN4_HD; j++) da[j] = dz[0]*st->W2[0][j] + dz[1]*st->W2[1][j] + dz[2]*st->W2[2][j] + dz[3]*st->W2[3][j] + dz[4]*st->W2[4][j];
    for (int j = 0; j < BNN4_HD; j++) { float d = da[j] * (st->h[j] > 0.0f ? 1.0f : 0.05f); dh[j] = d; dh_norm2 += d*d; a_norm2 += st->a[j]*st->a[j]; }
    for (int c = 0; c < 5; c++) {
        float gn2 = dz[c]*dz[c]*(a_norm2 + 1.0f);
        st->ema_w2[c] = 0.998f*st->ema_w2[c] + 0.002f*gn2;
        float g_c = (0.0025f / sqrtf(0.05f + st->ema_w2[c])) * dz[c];
        for (int j = 0; j < BNN4_HD; j++) st->W2[c][j] = st->W2[c][j]*0.99998f - g_c*st->a[j];
        st->b2[c] -= g_c;
    }
    for (int k = 0; k < BNN4_NF; k++) {
        int r = st->idx[k];
        st->ema_lin[r] = 0.998f*st->ema_lin[r] + 0.002f*dz_norm2;
        float sl = 0.0012f / sqrtf(0.05f + st->ema_lin[r]);
        for (int c = 0; c < 5; c++) { float v = st->W_lin[r][c]*0.99995f - sl*dz[c]; if (v>1.5f) v=1.5f; else if (v<-1.5f) v=-1.5f; st->W_lin[r][c]=v; }
        st->ema_w1[r] = 0.998f*st->ema_w1[r] + 0.002f*dh_norm2;
        float sw = 0.0012f / sqrtf(0.01f + st->ema_w1[r]);
        for (int j = 0; j < BNN4_HD; j++) { float u = st->W1[r][j]*0.99998f - sw*dh[j]; if (u>1.0f) u=1.0f; else if (u<-1.0f) u=-1.0f; st->W1[r][j]=u; }
    }
    for (int j = 0; j < BNN4_HD; j++) st->b1[j] -= 0.0005f*dh[j];
#endif
}

static void bnnf_predict_pix(
    BNNFastState *st,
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
    int cW = bnn4_at(cur, y, x - 1);
    int cN = bnn4_at(cur, y - 1, x);
    int cNW = bnn4_at(cur, y - 1, x - 1);
    int cNE = bnn4_at(cur, y - 1, x + 1);
    int t1C = (k_frame > 0) ? bnn4_at(pv, y, x) : 5;
    int cm1C = (k_frame > 0) ? (cmap ? bnn4_at(cmap, y, x) : t1C) : 5;

    if (cW < 5 && cN == cW && cNW == cW && cNE == cW &&
        (k_frame == 0 || (t1C == cW && cm1C == cW))) {
        for (int c = 0; c < 5; c++) out_q8[c] = (c == cW) ? (int16_t)(-1) : (int16_t)(-2048);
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
    int m = 0, base = 0;
    for (int i = 0; i < 20; i++) { idx[m++] = base + bnn4_at(cur, y + cur_off[i][0], x + cur_off[i][1]); base += 6; }
    const uint8_t *pv_use = (k_frame > 0) ? pv : NULL;
    for (int i = 0; i < 29; i++) { idx[m++] = base + bnn4_at(pv_use, y + pv_off[i][0], x + pv_off[i][1]); base += 6; }
    const uint8_t *cm1_use = (k_frame > 0 && cmap) ? cmap : NULL;
    for (int i = 0; i < 17; i++) { idx[m++] = base + bnn4_at(cm1_use, y + cm1_off[i][0], x + cm1_off[i][1]); base += 6; }
    const uint8_t *cm2_use = (k_frame > 0 && cmap2) ? cmap2 : NULL;
    for (int i = 0; i < 5; i++) { idx[m++] = base + bnn4_at(cm2_use, y + nbr5_off[i][0], x + nbr5_off[i][1]); base += 6; }
    const uint8_t *cm3_use = (k_frame >= 2 && cmap3) ? cmap3 : NULL;
    for (int i = 0; i < 5; i++) { idx[m++] = base + bnn4_at(cm3_use, y + nbr5_off[i][0], x + nbr5_off[i][1]); base += 6; }
    const uint8_t *p2_use = (k_frame >= 2) ? p2 : NULL;
    for (int i = 0; i < 5; i++) { idx[m++] = base + bnn4_at(p2_use, y + nbr5_off[i][0], x + nbr5_off[i][1]); base += 6; }

    int cm2C = bnn4_at(cm2_use, y, x);
    int p2C = bnn4_at(p2_use, y, x);
    int cm1_val = (k_frame > 0 && cmap) ? bnn4_at(cmap, y, x) : 5;
    idx[m++] = base + cW * 6 + cN;      base += 36;
    idx[m++] = base + cW * 6 + cNW;     base += 36;
    idx[m++] = base + cN * 6 + cNE;     base += 36;
    idx[m++] = base + cW * 6 + t1C;     base += 36;
    idx[m++] = base + cN * 6 + t1C;     base += 36;
    idx[m++] = base + t1C * 6 + cm1_val; base += 36;
    idx[m++] = base + t1C * 6 + cm2C;   base += 36;
    idx[m++] = base + t1C * 6 + p2C;    base += 36;
    idx[m++] = base + (y >> 4);         base += 24;
    idx[m++] = base + (x >> 5);         base += 16;

    float z_lin[5] = {st->b2[0], st->b2[1], st->b2[2], st->b2[3], st->b2[4]};
#ifdef __AVX2__
    __m256 hvec[BNNF_HD / 8];
    for (int jb = 0; jb < BNNF_HD / 8; jb++) hvec[jb] = _mm256_loadu_ps(st->b1 + jb * 8);
    for (int k = 0; k < BNNF_NF; k++) {
        int r = idx[k];
        const float *row = st->W1[r];
        for (int jb = 0; jb < BNNF_HD / 8; jb++) hvec[jb] = _mm256_add_ps(hvec[jb], _mm256_loadu_ps(row + jb * 8));
        const float *wl = st->W_lin[r];
        z_lin[0] += wl[0]; z_lin[1] += wl[1]; z_lin[2] += wl[2]; z_lin[3] += wl[3]; z_lin[4] += wl[4];
    }
    __m256 vzero = _mm256_setzero_ps(), vleak = _mm256_set1_ps(0.05f);
    for (int jb = 0; jb < BNNF_HD / 8; jb++) {
        __m256 hv = hvec[jb];
        _mm256_storeu_ps(st->h + jb * 8, hv);
        __m256 av = _mm256_blendv_ps(_mm256_mul_ps(hv, vleak), hv, _mm256_cmp_ps(hv, vzero, _CMP_GT_OQ));
        _mm256_storeu_ps(st->a + jb * 8, av);
    }
    float z[5], zmax = -1e30f;
    for (int c = 0; c < 5; c++) {
        const float *w2c = st->W2[c];
        __m256 sumv = _mm256_setzero_ps();
        for (int jb = 0; jb < BNNF_HD / 8; jb++) sumv = _mm256_add_ps(sumv, _mm256_mul_ps(_mm256_loadu_ps(w2c + jb * 8), _mm256_loadu_ps(st->a + jb * 8)));
        float tmp[8]; _mm256_storeu_ps(tmp, sumv);
        float acc = z_lin[c] + (tmp[0] + tmp[1] + tmp[2] + tmp[3]) + (tmp[4] + tmp[5] + tmp[6] + tmp[7]);
        z[c] = acc; if (acc > zmax) zmax = acc;
    }
#else
    for (int j = 0; j < BNNF_HD; j++) st->h[j] = st->b1[j];
    for (int k = 0; k < BNNF_NF; k++) {
        int r = idx[k];
        const float *row = st->W1[r];
        for (int j = 0; j < BNNF_HD; j++) st->h[j] += row[j];
        const float *wl = st->W_lin[r];
        z_lin[0] += wl[0]; z_lin[1] += wl[1]; z_lin[2] += wl[2]; z_lin[3] += wl[3]; z_lin[4] += wl[4];
    }
    for (int j = 0; j < BNNF_HD; j++) { float hj = st->h[j]; st->a[j] = (hj > 0.0f) ? hj : 0.05f * hj; }
    float z[5], zmax = -1e30f;
    for (int c = 0; c < 5; c++) {
        float acc = z_lin[c];
        const float *w2c = st->W2[c];
        for (int j = 0; j < BNNF_HD; j++) acc += w2c[j] * st->a[j];
        z[c] = acc; if (acc > zmax) zmax = acc;
    }
#endif
    float sum_e = 0.0f;
    for (int c = 0; c < 5; c++) { st->p[c] = expf(z[c] - zmax); sum_e += st->p[c]; }
    float inv_sum = 1.0f / sum_e;
    for (int c = 0; c < 5; c++) {
        st->p[c] *= inv_sum;
        float pc = st->p[c] < 1e-4f ? 1e-4f : st->p[c];
        int li = (int)roundf(log2f(pc) * 256.0f);
        if (li > 0) li = 0; if (li < -8192) li = -8192;
        out_q8[c] = (int16_t)li;
    }
    st->last_active = 1;
}

static void bnnf_update_pix(BNNFastState *st, int tok) {
    if (!st->last_active) return;
    float p_tok = st->p[tok] < 1e-4f ? 1e-4f : st->p[tok];
    st->active_bits += -log2((double)p_tok);
    st->active_cnt++;

    float dz[5], dz_norm2 = 0.0f;
    for (int c = 0; c < 5; c++) { float d = st->p[c] - (c == tok ? 1.0f : 0.0f); dz[c] = d; dz_norm2 += d * d; }
    float dh[BNNF_HD], dh_norm2 = 0.0f, a_norm2 = 0.0f;

#ifdef __AVX2__
    __m256 vdz0 = _mm256_set1_ps(dz[0]), vdz1 = _mm256_set1_ps(dz[1]), vdz2 = _mm256_set1_ps(dz[2]);
    __m256 vdz3 = _mm256_set1_ps(dz[3]), vdz4 = _mm256_set1_ps(dz[4]);
    __m256 vzero = _mm256_setzero_ps(), v1 = _mm256_set1_ps(1.0f), vleak = _mm256_set1_ps(0.05f);
    __m256 vdh2 = _mm256_setzero_ps(), va2 = _mm256_setzero_ps();
    for (int jb = 0; jb < BNNF_HD / 8; jb++) {
        int off = jb * 8;
        __m256 da = _mm256_mul_ps(vdz0, _mm256_loadu_ps(st->W2[0] + off));
        da = _mm256_add_ps(da, _mm256_mul_ps(vdz1, _mm256_loadu_ps(st->W2[1] + off)));
        da = _mm256_add_ps(da, _mm256_mul_ps(vdz2, _mm256_loadu_ps(st->W2[2] + off)));
        da = _mm256_add_ps(da, _mm256_mul_ps(vdz3, _mm256_loadu_ps(st->W2[3] + off)));
        da = _mm256_add_ps(da, _mm256_mul_ps(vdz4, _mm256_loadu_ps(st->W2[4] + off)));
        __m256 hv = _mm256_loadu_ps(st->h + off);
        __m256 dhv = _mm256_mul_ps(da, _mm256_blendv_ps(vleak, v1, _mm256_cmp_ps(hv, vzero, _CMP_GT_OQ)));
        _mm256_storeu_ps(dh + off, dhv);
        vdh2 = _mm256_add_ps(vdh2, _mm256_mul_ps(dhv, dhv));
        __m256 av = _mm256_loadu_ps(st->a + off);
        va2 = _mm256_add_ps(va2, _mm256_mul_ps(av, av));
    }
    {
        float t1[8], t2[8]; _mm256_storeu_ps(t1, vdh2); _mm256_storeu_ps(t2, va2);
        dh_norm2 = (t1[0] + t1[1] + t1[2] + t1[3]) + (t1[4] + t1[5] + t1[6] + t1[7]);
        a_norm2  = (t2[0] + t2[1] + t2[2] + t2[3]) + (t2[4] + t2[5] + t2[6] + t2[7]);
    }
    __m256 vdec2 = _mm256_set1_ps(0.9999f);
    for (int c = 0; c < 5; c++) {
        float gn2 = dz[c] * dz[c] * (a_norm2 + 1.0f);
        st->ema_w2[c] = 0.99f * st->ema_w2[c] + 0.01f * gn2;
        float lr2 = 0.006f / sqrtf(0.05f + st->ema_w2[c]);
        float g_c = lr2 * dz[c];
        __m256 vg = _mm256_set1_ps(g_c);
        float *w2c = st->W2[c];
        for (int jb = 0; jb < BNNF_HD / 8; jb++) {
            int off = jb * 8;
            __m256 wv = _mm256_sub_ps(_mm256_mul_ps(_mm256_loadu_ps(w2c + off), vdec2), _mm256_mul_ps(vg, _mm256_loadu_ps(st->a + off)));
            _mm256_storeu_ps(w2c + off, wv);
        }
        st->b2[c] -= g_c;
    }
    __m256 vmax1 = _mm256_set1_ps(1.0f), vmin1 = _mm256_set1_ps(-1.0f);
    for (int k = 0; k < BNNF_NF; k++) {
        int r = st->idx[k];
        st->ema_lin[r] = 0.99f * st->ema_lin[r] + 0.01f * dz_norm2;
        float step_lin = 0.003f / sqrtf(0.05f + st->ema_lin[r]);
        float *wl = st->W_lin[r];
        for (int c = 0; c < 5; c++) {
            float v = wl[c] * 0.9999f - step_lin * dz[c];
            if (v > 1.5f) v = 1.5f; else if (v < -1.5f) v = -1.5f;
            wl[c] = v;
        }
        st->ema_w1[r] = 0.99f * st->ema_w1[r] + 0.01f * dh_norm2;
        float step_w1 = 0.003f / sqrtf(0.01f + st->ema_w1[r]);
        __m256 vst = _mm256_set1_ps(step_w1);
        float *w1r = st->W1[r];
        for (int jb = 0; jb < BNNF_HD / 8; jb++) {
            int off = jb * 8;
            __m256 uv = _mm256_sub_ps(_mm256_mul_ps(_mm256_loadu_ps(w1r + off), vdec2), _mm256_mul_ps(vst, _mm256_loadu_ps(dh + off)));
            _mm256_storeu_ps(w1r + off, _mm256_min_ps(vmax1, _mm256_max_ps(vmin1, uv)));
        }
    }
    __m256 vblr = _mm256_set1_ps(0.0012f);
    for (int jb = 0; jb < BNNF_HD / 8; jb++) {
        int off = jb * 8;
        _mm256_storeu_ps(st->b1 + off, _mm256_sub_ps(_mm256_loadu_ps(st->b1 + off), _mm256_mul_ps(vblr, _mm256_loadu_ps(dh + off))));
    }
#else
    float da[BNNF_HD];
    for (int j = 0; j < BNNF_HD; j++) da[j] = dz[0]*st->W2[0][j] + dz[1]*st->W2[1][j] + dz[2]*st->W2[2][j] + dz[3]*st->W2[3][j] + dz[4]*st->W2[4][j];
    for (int j = 0; j < BNNF_HD; j++) { float d = da[j] * (st->h[j] > 0.0f ? 1.0f : 0.05f); dh[j] = d; dh_norm2 += d*d; a_norm2 += st->a[j]*st->a[j]; }
    for (int c = 0; c < 5; c++) {
        float gn2 = dz[c]*dz[c]*(a_norm2 + 1.0f);
        st->ema_w2[c] = 0.99f*st->ema_w2[c] + 0.01f*gn2;
        float g_c = (0.006f / sqrtf(0.05f + st->ema_w2[c])) * dz[c];
        for (int j = 0; j < BNNF_HD; j++) st->W2[c][j] = st->W2[c][j]*0.9999f - g_c*st->a[j];
        st->b2[c] -= g_c;
    }
    for (int k = 0; k < BNNF_NF; k++) {
        int r = st->idx[k];
        st->ema_lin[r] = 0.99f*st->ema_lin[r] + 0.01f*dz_norm2;
        float sl = 0.003f / sqrtf(0.05f + st->ema_lin[r]);
        for (int c = 0; c < 5; c++) { float v = st->W_lin[r][c]*0.9999f - sl*dz[c]; if (v>1.5f) v=1.5f; else if (v<-1.5f) v=-1.5f; st->W_lin[r][c]=v; }
        st->ema_w1[r] = 0.99f*st->ema_w1[r] + 0.01f*dh_norm2;
        float sw = 0.003f / sqrtf(0.01f + st->ema_w1[r]);
        for (int j = 0; j < BNNF_HD; j++) { float u = st->W1[r][j]*0.9999f - sw*dh[j]; if (u>1.0f) u=1.0f; else if (u<-1.0f) u=-1.0f; st->W1[r][j]=u; }
    }
    for (int j = 0; j < BNNF_HD; j++) st->b1[j] -= 0.0012f*dh[j];
#endif
}

#endif
