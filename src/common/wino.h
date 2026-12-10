/* Winograd 3x3 convolution on AVX2, shared by the two CPU backends. Tensors are packed by 8 channels; one multiply
 * kernel call handles 6 tiles and 16 output channels.
 */
#ifndef WINO_H
#define WINO_H

#include <assert.h>
#include <immintrin.h>
#include <stdlib.h>

/* 1-D B^T (6 -> 6) */
#define WINO_BT(d0, d1, d2, d3, d4, d5, r0, r1, r2, r3, r4, r5) do { \
  __m256 _4 = _mm256_set1_ps(4.0f), _5 = _mm256_set1_ps(5.0f), _2 = _mm256_set1_ps(2.0f); \
  __m256 _t0 = _mm256_fnmadd_ps(_4, d2, d4);          /* d4 - 4 d2 */ \
  __m256 _t1 = _mm256_fnmadd_ps(_4, d1, d3);          /* d3 - 4 d1 */ \
  __m256 _t2 = _mm256_sub_ps(d4, d2);                 /* d4 - d2   */ \
  __m256 _t3 = _mm256_mul_ps(_2, _mm256_sub_ps(d3, d1)); /* 2(d3 - d1) */ \
  r0 = _mm256_fnmadd_ps(_5, d2, _mm256_fmadd_ps(_4, d0, d4)); \
  r1 = _mm256_add_ps(_t0, _t1); \
  r2 = _mm256_sub_ps(_t0, _t1); \
  r3 = _mm256_add_ps(_t2, _t3); \
  r4 = _mm256_sub_ps(_t2, _t3); \
  r5 = _mm256_fnmadd_ps(_5, d3, _mm256_fmadd_ps(_4, d1, d5)); \
} while (0)

/* 1-D A^T (6 -> 4) */
#define WINO_AT(m0, m1, m2, m3, m4, m5, o0, o1, o2, o3) do { \
  __m256 _a = _mm256_add_ps(m1, m2), _b = _mm256_sub_ps(m1, m2); \
  __m256 _c = _mm256_add_ps(m3, m4), _d = _mm256_sub_ps(m3, m4); \
  o0 = _mm256_add_ps(_mm256_add_ps(m0, _a), _c); \
  o1 = _mm256_fmadd_ps(_mm256_set1_ps(2.0f), _d, _b); \
  o2 = _mm256_fmadd_ps(_mm256_set1_ps(4.0f), _c, _a); \
  o3 = _mm256_add_ps(_mm256_fmadd_ps(_mm256_set1_ps(8.0f), _d, _b), m5); \
} while (0)

/* raw [OC][IC][3][3] -> U [K][OC/16][IC][16], U = G g G^T, for F(m x m, 3x3) */
static float *wino_weights(const float *raw, int OC, int IC, int m) {
  static const double G4[6][3] = {
    { 1.0 / 4,  0,         0       },
    {-1.0 / 6, -1.0 / 6,  -1.0 / 6 },
    {-1.0 / 6,  1.0 / 6,  -1.0 / 6 },
    { 1.0 / 24, 1.0 / 12,  1.0 / 6 },
    { 1.0 / 24, -1.0 / 12, 1.0 / 6 },
    { 0,        0,         1       },
  };
  static const double G6[8][3] = {
    { 1,          0,          0         },
    {-2.0 / 9,   -2.0 / 9,   -2.0 / 9   },
    {-2.0 / 9,    2.0 / 9,   -2.0 / 9   },
    { 1.0 / 90,   1.0 / 45,   2.0 / 45  },
    { 1.0 / 90,  -1.0 / 45,   2.0 / 45  },
    { 32.0 / 45,  16.0 / 45,  8.0 / 45  },
    { 32.0 / 45, -16.0 / 45,  8.0 / 45  },
    { 0,          0,          1         },
  };
  const double (*G)[3] = m == 6 ? G6 : G4;
  int T = m + 2, K = T * T;
  int nob = OC / 16;
  size_t n = (size_t)K * OC * IC;
  float *U = (float *)aligned_alloc(64, (n * sizeof(float) + 63) & ~(size_t)63);
  assert(U);
  for (int oc = 0; oc < OC; oc++) {
    for (int ic = 0; ic < IC; ic++) {
      const float *g = raw + ((size_t)oc * IC + ic) * 9;
      double t[8][3];
      for (int i = 0; i < T; i++)
        for (int j = 0; j < 3; j++)
          t[i][j] = G[i][0] * g[0 * 3 + j] + G[i][1] * g[1 * 3 + j] + G[i][2] * g[2 * 3 + j];
      for (int i = 0; i < T; i++) {
        for (int j = 0; j < T; j++) {
          double u = t[i][0] * G[j][0] + t[i][1] * G[j][1] + t[i][2] * G[j][2];
          int k = i * T + j;
          U[(((size_t)k * nob + oc / 16) * IC + ic) * 16 + oc % 16] = (float)u;
        }
      }
    }
  }
  return U;
}

/* Input transform of one 6x6 tile of 8 channels, for F(4x4, 3x3): src is its top-left pixel, rs the row stride in
 * floats. Writes 36 vectors, k-th at dst + k*ks. */
static inline void wino_in(const float *src, size_t rs, float *dst, size_t ks) {
  __m256 r[6][6];
  for (int c = 0; c < 6; c++) {
    const float *s = src + c * 8;
    __m256 d0 = _mm256_loadu_ps(s), d1 = _mm256_loadu_ps(s + rs), d2 = _mm256_loadu_ps(s + 2 * rs);
    __m256 d3 = _mm256_loadu_ps(s + 3 * rs), d4 = _mm256_loadu_ps(s + 4 * rs), d5 = _mm256_loadu_ps(s + 5 * rs);
    WINO_BT(d0, d1, d2, d3, d4, d5, r[0][c], r[1][c], r[2][c], r[3][c], r[4][c], r[5][c]);
  }
  for (int i = 0; i < 6; i++) {
    __m256 v0, v1, v2, v3, v4, v5;
    WINO_BT(r[i][0], r[i][1], r[i][2], r[i][3], r[i][4], r[i][5], v0, v1, v2, v3, v4, v5);
    _mm256_storeu_ps(dst + (i * 6 + 0) * ks, v0);
    _mm256_storeu_ps(dst + (i * 6 + 1) * ks, v1);
    _mm256_storeu_ps(dst + (i * 6 + 2) * ks, v2);
    _mm256_storeu_ps(dst + (i * 6 + 3) * ks, v3);
    _mm256_storeu_ps(dst + (i * 6 + 4) * ks, v4);
    _mm256_storeu_ps(dst + (i * 6 + 5) * ks, v5);
  }
}

/* 6 tiles x 16 OC microkernel over IC = 8*ICb. v: [ICb][6][8] (tile-major within
 * a channel block), u: [IC][16]. Writes tile j's 16 outputs to m + j*ts. */
static inline void wino_gemm_6x16(const float *v, const float *u, int ICb, float *m, size_t ts) {
  __m256 c00 = _mm256_setzero_ps(), c01 = c00, c10 = c00, c11 = c00, c20 = c00, c21 = c00;
  __m256 c30 = c00, c31 = c00, c40 = c00, c41 = c00, c50 = c00, c51 = c00;
  for (int cb = 0; cb < ICb; cb++, v += 48) {
    for (int l = 0; l < 8; l++) {
      __m256 w0 = _mm256_load_ps(u), w1 = _mm256_load_ps(u + 8), b;
      u += 16;
      b = _mm256_broadcast_ss(v + l + 0);  c00 = _mm256_fmadd_ps(b, w0, c00); c01 = _mm256_fmadd_ps(b, w1, c01);
      b = _mm256_broadcast_ss(v + l + 8);  c10 = _mm256_fmadd_ps(b, w0, c10); c11 = _mm256_fmadd_ps(b, w1, c11);
      b = _mm256_broadcast_ss(v + l + 16); c20 = _mm256_fmadd_ps(b, w0, c20); c21 = _mm256_fmadd_ps(b, w1, c21);
      b = _mm256_broadcast_ss(v + l + 24); c30 = _mm256_fmadd_ps(b, w0, c30); c31 = _mm256_fmadd_ps(b, w1, c31);
      b = _mm256_broadcast_ss(v + l + 32); c40 = _mm256_fmadd_ps(b, w0, c40); c41 = _mm256_fmadd_ps(b, w1, c41);
      b = _mm256_broadcast_ss(v + l + 40); c50 = _mm256_fmadd_ps(b, w0, c50); c51 = _mm256_fmadd_ps(b, w1, c51);
    }
  }
  _mm256_storeu_ps(m + 0 * ts, c00); _mm256_storeu_ps(m + 0 * ts + 8, c01);
  _mm256_storeu_ps(m + 1 * ts, c10); _mm256_storeu_ps(m + 1 * ts + 8, c11);
  _mm256_storeu_ps(m + 2 * ts, c20); _mm256_storeu_ps(m + 2 * ts + 8, c21);
  _mm256_storeu_ps(m + 3 * ts, c30); _mm256_storeu_ps(m + 3 * ts + 8, c31);
  _mm256_storeu_ps(m + 4 * ts, c40); _mm256_storeu_ps(m + 4 * ts + 8, c41);
  _mm256_storeu_ps(m + 5 * ts, c50); _mm256_storeu_ps(m + 5 * ts + 8, c51);
}

#endif
