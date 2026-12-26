#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#define CH 874
#define CW 1164
#define EH 384
#define EW 512

typedef struct {
    int y0, y1, x0, x1;
    float w[4];       /* sorted descending */
    int ord[4];       /* original index 0..3 for each sorted weight */
    int row[4];       /* y0, y0, y1, y1 */
    int col[4];       /* x0, x1, x0, x1 */
} PixelTap;

static PixelTap g_taps[EH * EW];
static int g_init = 0;

static float g_near_abc[125][3];
static float g_near_lo[125];
static float g_near_hi[125];

static float g_wide_ab[1089][2];
static float g_wide_lo[1089];
static float g_wide_hi[1089];

typedef struct { int a, b, c, l1, l2; } Triplet;
static int cmp_triplet(const void *pa, const void *pb) {
    const Triplet *x = (const Triplet *)pa;
    const Triplet *y = (const Triplet *)pb;
    if (x->l1 != y->l1) return x->l1 - y->l1;
    return x->l2 - y->l2;
}

static void compute_1d_taps(int n_in, int n_out, int *i0_out, int *i1_out, float *fr_out) {
    float scale = (float)n_in / (float)n_out;
    for (int i = 0; i < n_out; i++) {
        float src = scale * ((float)i + 0.5f) - 0.5f;
        if (src < 0.0f) src = 0.0f;
        int i0 = (int)src;
        int i1 = i0 + 1;
        if (i1 > n_in - 1) i1 = n_in - 1;
        i0_out[i] = i0;
        i1_out[i] = i1;
        fr_out[i] = src - (float)i0;
    }
}

void dither_init(void) {
    if (g_init) return;
    int y0[EH], y1[EH], x0[EW], x1[EW];
    float fy[EH], fx[EW];
    compute_1d_taps(CH, EH, y0, y1, fy);
    compute_1d_taps(CW, EW, x0, x1, fx);

    for (int y = 0; y < EH; y++) {
        for (int x = 0; x < EW; x++) {
            PixelTap *pt = &g_taps[y * EW + x];
            float w_raw[4];
            w_raw[0] = (1.0f - fy[y]) * (1.0f - fx[x]);
            w_raw[1] = (1.0f - fy[y]) * fx[x];
            w_raw[2] = fy[y] * (1.0f - fx[x]);
            w_raw[3] = fy[y] * fx[x];
            int idx[4] = {0, 1, 2, 3};
            for (int i = 0; i < 4; i++) {
                for (int j = i + 1; j < 4; j++) {
                    if (w_raw[idx[j]] > w_raw[idx[i]]) {
                        int tmp = idx[i]; idx[i] = idx[j]; idx[j] = tmp;
                    }
                }
            }
            for (int k = 0; k < 4; k++) {
                pt->ord[k] = idx[k];
                pt->w[k] = w_raw[idx[k]];
            }
            pt->row[0] = y0[y]; pt->row[1] = y0[y]; pt->row[2] = y1[y]; pt->row[3] = y1[y];
            pt->col[0] = x0[x]; pt->col[1] = x1[x]; pt->col[2] = x0[x]; pt->col[3] = x1[x];
        }
    }

    Triplet near_t[125];
    int k = 0;
    for (int a = -2; a <= 2; a++) {
        for (int b = -2; b <= 2; b++) {
            for (int c = -2; c <= 2; c++) {
                near_t[k].a = a; near_t[k].b = b; near_t[k].c = c;
                near_t[k].l1 = abs(a) + abs(b) + abs(c);
                near_t[k].l2 = a * a + b * b + c * c;
                k++;
            }
        }
    }
    qsort(near_t, 125, sizeof(Triplet), cmp_triplet);
    for (k = 0; k < 125; k++) {
        int a = near_t[k].a, b = near_t[k].b, c = near_t[k].c;
        g_near_abc[k][0] = (float)a;
        g_near_abc[k][1] = (float)b;
        g_near_abc[k][2] = (float)c;
        int mn = 0, mx = 0;
        if (a < mn) mn = a; if (b < mn) mn = b; if (c < mn) mn = c;
        if (a > mx) mx = a; if (b > mx) mx = b; if (c > mx) mx = c;
        g_near_lo[k] = (float)(-mn);
        g_near_hi[k] = 255.0f - (float)mx;
    }

    Triplet wide_t[1089];
    k = 0;
    for (int a = -16; a <= 16; a++) {
        for (int b = -16; b <= 16; b++) {
            wide_t[k].a = a; wide_t[k].b = b; wide_t[k].c = 0;
            wide_t[k].l1 = abs(a) + abs(b);
            wide_t[k].l2 = a * a + b * b;
            k++;
        }
    }
    qsort(wide_t, 1089, sizeof(Triplet), cmp_triplet);
    for (k = 0; k < 1089; k++) {
        int a = wide_t[k].a, b = wide_t[k].b;
        g_wide_ab[k][0] = (float)a;
        g_wide_ab[k][1] = (float)b;
        int mn = 0, mx = 0;
        if (a < mn) mn = a; if (b < mn) mn = b;
        if (a > mx) mx = a; if (b > mx) mx = b;
        g_wide_lo[k] = (float)(-mn);
        g_wide_hi[k] = 255.0f - (float)mx;
    }
    g_init = 1;
}

void dither_full_u8(const float *T, uint8_t *out, int B, float tol, float early_tol) {
    if (!g_init) dither_init();
    const size_t plane_in = (size_t)EH * EW;
    const size_t plane_out = (size_t)CH * CW;
    const int n_planes = B * 3;

    for (int bc = 0; bc < n_planes; bc++) {
        const float *Tp = T + (size_t)bc * plane_in;
        uint8_t *Op = out + (size_t)bc * plane_out;

        #pragma omp parallel for schedule(static)
        for (int p = 0; p < EH * EW; p++) {
            float t = Tp[p];
            if (t < 0.0f) t = 0.0f;
            if (t > 255.0f) t = 255.0f;

            const PixelTap *pt = &g_taps[p];
            const float w0 = pt->w[0], w1 = pt->w[1], w2 = pt->w[2];

            float best_err = 1e9f;
            float best_n = 0.0f, best_a = 0.0f, best_b = 0.0f, best_c = 0.0f;

            for (int k = 0; k < 125; k++) {
                float a = g_near_abc[k][0], bb = g_near_abc[k][1], cc = g_near_abc[k][2];
                float rem = t - (w0 * a + w1 * bb + w2 * cc);
                float n = rintf(rem);
                if (n < g_near_lo[k]) n = g_near_lo[k];
                if (n > g_near_hi[k]) n = g_near_hi[k];
                float err = fabsf(rem - n);
                if (err < best_err) {
                    best_err = err;
                    best_n = n; best_a = a; best_b = bb; best_c = cc;
                    if (err <= early_tol) break;
                }
            }

            if (best_err > tol) {
                for (int k = 0; k < 1089; k++) {
                    float a = g_wide_ab[k][0], bb = g_wide_ab[k][1];
                    float rem = t - (w0 * a + w1 * bb);
                    float n = rintf(rem);
                    if (n < g_wide_lo[k]) n = g_wide_lo[k];
                    if (n > g_wide_hi[k]) n = g_wide_hi[k];
                    float err = fabsf(rem - n);
                    if (err < best_err) {
                        best_err = err;
                        best_n = n; best_a = a; best_b = bb; best_c = 0.0f;
                        if (err <= early_tol) break;
                    }
                }
            }

            float vals[4] = {best_n + best_a, best_n + best_b, best_n + best_c, best_n};
            for (int j = 0; j < 4; j++) {
                int idx = pt->ord[j];
                int iv = (int)vals[j];
                if (iv < 0) iv = 0;
                if (iv > 255) iv = 255;
                Op[pt->row[idx] * CW + pt->col[idx]] = (uint8_t)iv;
            }
        }
    }
}
