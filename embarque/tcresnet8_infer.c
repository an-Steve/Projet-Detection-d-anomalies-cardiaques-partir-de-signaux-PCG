/* Inférence C99 autonome pour TC-ResNet8 (poids int8, zéro allocation dynamique). */
#include "tcresnet8_int8.h"
#include <math.h>

#define MAX_BUF (15 * 38)  /* 10*75 = 750 > 15*38 = 570 */
#define BUF_SIZE 750

static float relu_f(float v) { return v > 0.0f ? v : 0.0f; }

static void conv1d_int8(
    const float *x, int c_in, int t_in,
    const int8_t *w, const float *s, const float *b,
    int c_out, int k, int stride, int pad, int apply_relu,
    float *y
) {
    int t_out = (t_in + 2 * pad - k) / stride + 1;
    for (int co = 0; co < c_out; co++) {
        float sc = s[co];
        float bi = b[co];
        for (int to = 0; to < t_out; to++) {
            float acc = 0.0f;
            int base_t = to * stride - pad;
            for (int ci = 0; ci < c_in; ci++) {
                const float *xp = x + ci * t_in;
                const int8_t *wp = w + (co * c_in + ci) * k;
                for (int ki = 0; ki < k; ki++) {
                    int ti = base_t + ki;
                    if (ti >= 0 && ti < t_in) {
                        acc += xp[ti] * ((float)wp[ki] * sc);
                    }
                }
            }
            float val = acc + bi;
            y[co * t_out + to] = apply_relu ? relu_f(val) : val;
        }
    }
}

static void bloc_residuel(
    const float *x, int c_in, int c_out, int t_in,
    const int8_t *w0, const float *s0, const float *b0,
    const int8_t *w1, const float *s1, const float *b1,
    const int8_t *wr, const float *sr, const float *br,
    float *tmp, float *racc, float *y
) {
    int t_out = (t_in + 2 * 4 - 9) / 2 + 1;
    conv1d_int8(x, c_in, t_in, w0, s0, b0, c_out, 9, 2, 4, 1, tmp);
    conv1d_int8(tmp, c_out, t_out, w1, s1, b1, c_out, 9, 1, 4, 0, y);
    conv1d_int8(x, c_in, t_in, wr, sr, br, c_out, 1, 2, 0, 0, racc);
    int n = c_out * t_out;
    for (int i = 0; i < n; i++) {
        y[i] = relu_f(y[i] + racc[i]);
    }
}

void tcresnet8_normaliser(float x[TCRESNET8_MFCC_C][TCRESNET8_MFCC_T]) {
    for (int c = 0; c < TCRESNET8_MFCC_C; c++) {
        float m = TCRESNET8_MU[c];
        float s = TCRESNET8_SD[c];
        for (int t = 0; t < TCRESNET8_MFCC_T; t++) {
            x[c][t] = (x[c][t] - m) / s;
        }
    }
}

float tcresnet8_logit(const float x[TCRESNET8_MFCC_C][TCRESNET8_MFCC_T]) {
    static float buf_a[BUF_SIZE];
    static float buf_b[BUF_SIZE];
    static float buf_tmp[BUF_SIZE];
    static float buf_racc[BUF_SIZE];

    conv1d_int8(&x[0][0], 13, 75, W_ENTREE_0, S_ENTREE_0, B_ENTREE_0, 10, 3, 1, 1, 1, buf_a);
    bloc_residuel(buf_a, 10, 15, 75, W_B0_CONV0, S_B0_CONV0, B_B0_CONV0, W_B0_CONV3, S_B0_CONV3, B_B0_CONV3, W_B0_RACC, S_B0_RACC, B_B0_RACC, buf_tmp, buf_racc, buf_b);
    bloc_residuel(buf_b, 15, 20, 38, W_B1_CONV0, S_B1_CONV0, B_B1_CONV0, W_B1_CONV3, S_B1_CONV3, B_B1_CONV3, W_B1_RACC, S_B1_RACC, B_B1_RACC, buf_tmp, buf_racc, buf_a);
    bloc_residuel(buf_a, 20, 30, 19, W_B2_CONV0, S_B2_CONV0, B_B2_CONV0, W_B2_CONV3, S_B2_CONV3, B_B2_CONV3, W_B2_RACC, S_B2_RACC, B_B2_RACC, buf_tmp, buf_racc, buf_b);

    float acc = 0.0f;
    float sc = S_SORTIE[0];
    for (int c = 0; c < 30; c++) {
        float moy = 0.0f;
        for (int t = 0; t < 10; t++) {
            moy += buf_b[c * 10 + t];
        }
        moy /= 10.0f;
        acc += moy * ((float)W_SORTIE[c] * sc);
    }
    return acc + B_SORTIE[0];
}

float tcresnet8_predire_proba(const float x[TCRESNET8_MFCC_C][TCRESNET8_MFCC_T]) {
    float z = tcresnet8_logit(x);
    return 1.0f / (1.0f + expf(-z));
}
