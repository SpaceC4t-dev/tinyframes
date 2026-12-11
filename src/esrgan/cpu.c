/* Real-ESRGAN on the CPU (AVX2/FMA + OpenMP), fp32: the CPU backend of esrgan.h.
 *
 * Tensors are packed by 8 channels, [C/8][rows][cols][8], with a zero border of one pixel (and padding on the right and
 * bottom up to whole 4x4 tiles), so a convolution needs no bounds checks. Channel concatenation is a contiguous range of
 * channel blocks, so the RRDB dense blocks write each conv's output straight into its slice of one buffer (as the GL
 * backend does). All work is one Winograd F(4x4, 3x3) convolution, with the activation and residuals fused into its
 * output transform.
 */
#include <immintrin.h>
#include <math.h>
#include <omp.h>

#include "common.h"
#include "esrgan.h"
#include "model.h"
#include "wino.h"

#define MAX_TENSORS 10

typedef struct {
  int c, h, w;           /* channels (a multiple of 8) and logical size */
  float *data;
} Tensor;

/* One layer's weights in the Winograd domain: [36][oc/16][ic][16], with oc rounded up to 16 and ic to 8. */
typedef struct {
  int oc, ic;
  float *u, *bias, *slope;
} Layer;

#define MAX_IC 192
#define MAX_OC 64
/* floats of per-thread scratch: 6 transformed input tiles, then their products */
#define KS(icb) ((size_t)(icb) * 48 + 16)   /* stride between the 36 input slices; + 1 cache line for L1 sets */
#define SCRATCH (36 * KS(MAX_IC / 8) + (size_t)6 * 36 * MAX_OC)

typedef struct {
  Tensor t[MAX_TENSORS];
  int nt;
} Net;

struct Esrgan {
  Model m;
  Layer *layers;
  int nh, nw;            /* window size the tensors were allocated for */
  /* TTA (-x): every window also runs flipped and transposed (8 variants); a transposed variant of a window that is not
   * square has tensors of its own (net[1]). acc: the outputs averaged in the window's orientation, 3 planes at 4x. */
  int tta;
  Net net[2];
  Tensor *t;             /* the tensors of the variant running */
  float *acc;
  float *scratch;        /* SCRATCH floats per thread */
  char device[64];
};

/* allocated rows or columns for n pixels: whole 4x4 tiles plus the border */
static int padded(int n) { return (n + 3) / 4 * 4 + 2; }

static size_t plane(const Tensor *t) { return (size_t)padded(t->h) * padded(t->w) * 8; }

/* 8 channels of block cb at pixel (y, x); y and x may be -1 or reach into the zero padding */
static inline float *at(const Tensor *t, int cb, int y, int x) {
  return t->data + (size_t)cb * plane(t) + ((size_t)(y + 1) * padded(t->w) + (x + 1)) * 8;
}

static Tensor *new_tensor(Net *n, int c, int h, int w) {
  if (n->nt >= MAX_TENSORS) die("too many tensors");
  Tensor *t = &n->t[n->nt++];
  t->c = c, t->h = h, t->w = w;
  size_t bytes = (size_t)(c / 8) * plane(t) * sizeof(float);
  t->data = xalloc64(bytes);
  memset(t->data, 0, bytes);
  return t;
}

static void free_tensors(Esrgan *e) {
  for (int k = 0; k < 2; k++) {
    for (int i = 0; i < e->net[k].nt; i++) free64(e->net[k].t[i].data);
    e->net[k].nt = 0;
  }
  free(e->acc);
  e->acc = NULL;
  e->nh = e->nw = 0;
}

/* ------------------------------------------------------------------ convolution */

/* out[oco..] = act(conv(in[0..ic]) + bias) * as  [+ r1s * r1]  [+ r2] */
typedef struct {
  const Tensor *in, *r1, *r2;
  Tensor *out;
  int oco;               /* first output channel */
  int linear;            /* no activation (default: LeakyReLU, or PReLU if the layer has slopes) */
  float as, r1s;         /* 0 means 1 */
} Conv;

/* Output transform of the tile at (4ty, 4tx) for output channel block cb, then bias, activation and residuals.
 * m: 36 vectors, k-th at m + k*ks. */
static inline void out_tile(const Layer *l, const Conv *c, const float *m, size_t ks, int cb, int ty, int tx) {
  __m256 s[4][6];
  for (int j = 0; j < 6; j++) {
    WINO_AT(_mm256_loadu_ps(m + (0 * 6 + j) * ks), _mm256_loadu_ps(m + (1 * 6 + j) * ks),
            _mm256_loadu_ps(m + (2 * 6 + j) * ks), _mm256_loadu_ps(m + (3 * 6 + j) * ks),
            _mm256_loadu_ps(m + (4 * 6 + j) * ks), _mm256_loadu_ps(m + (5 * 6 + j) * ks),
            s[0][j], s[1][j], s[2][j], s[3][j]);
  }
  const __m256 zero = _mm256_setzero_ps();
  __m256 bias = _mm256_loadu_ps(l->bias + cb * 8);
  __m256 slope = l->slope ? _mm256_loadu_ps(l->slope + cb * 8) : _mm256_set1_ps(0.2f);
  __m256 vas = _mm256_set1_ps(c->as != 0 ? c->as : 1.0f), vr1s = _mm256_set1_ps(c->r1s != 0 ? c->r1s : 1.0f);
  int ny = c->out->h - 4 * ty < 4 ? c->out->h - 4 * ty : 4;
  int nx = c->out->w - 4 * tx < 4 ? c->out->w - 4 * tx : 4;
  for (int i = 0; i < ny; i++) {
    __m256 o[4];
    WINO_AT(s[i][0], s[i][1], s[i][2], s[i][3], s[i][4], s[i][5], o[0], o[1], o[2], o[3]);
    int y = 4 * ty + i;
    for (int j = 0; j < nx; j++) {
      int x = 4 * tx + j;
      __m256 r = _mm256_add_ps(o[j], bias);
      if (!c->linear) r = _mm256_fmadd_ps(slope, _mm256_min_ps(r, zero), _mm256_max_ps(r, zero));
      r = _mm256_mul_ps(r, vas);
      if (c->r1) r = _mm256_fmadd_ps(vr1s, _mm256_load_ps(at(c->r1, cb, y, x)), r);
      if (c->r2) r = _mm256_add_ps(r, _mm256_load_ps(at(c->r2, cb, y, x)));
      _mm256_store_ps(at(c->out, c->oco / 8 + cb, y, x), r);
    }
  }
}

/* Each thread takes 6 tiles at a time: transform their input, multiply, transform back. */
static void conv(const Esrgan *e, const Layer *l, Conv c) {
  int tw = (c.out->w + 3) / 4, tiles = (c.out->h + 3) / 4 * tw;
  int icb = l->ic / 8, nob = l->oc / 16;
  size_t ks = KS(icb), ms = (size_t)36 * l->oc;     /* floats per tile of products */
  size_t row = (size_t)padded(c.in->w) * 8;
  #pragma omp parallel
  {
    float *v = e->scratch + (size_t)omp_get_thread_num() * SCRATCH;   /* [36][icb][6][8] */
    float *m = v + 36 * ks;                                           /* [6][36][oc] */
    #pragma omp for schedule(dynamic, 1)
    for (int t0 = 0; t0 < tiles; t0 += 6) {
      int n = tiles - t0 < 6 ? tiles - t0 : 6;
      for (int i = 0; i < 6; i++) {
        int ty = (t0 + i) / tw, tx = (t0 + i) % tw;
        for (int cb = 0; cb < icb; cb++) {
          float *dst = v + (size_t)cb * 48 + i * 8;
          if (i < n) wino_in(at(c.in, cb, 4 * ty - 1, 4 * tx - 1), row, dst, ks);
          else for (int k = 0; k < 36; k++) _mm256_storeu_ps(dst + k * ks, _mm256_setzero_ps());
        }
      }
      for (int k = 0; k < 36; k++)
        for (int ob = 0; ob < nob; ob++)
          wino_gemm_6x16(v + k * ks, l->u + ((size_t)k * nob + ob) * l->ic * 16, icb, m + (size_t)k * l->oc + ob * 16, ms);
      for (int i = 0; i < n; i++)
        for (int cb = 0; cb < nob * 2; cb++)
          out_tile(l, &c, m + (size_t)i * ms + cb * 8, l->oc, cb, (t0 + i) / tw, (t0 + i) % tw);
    }
  }
}

#define CONV(l, ...) conv(e, (l), (Conv){__VA_ARGS__})

/* nearest 2x */
static void upsample(const Tensor *in, Tensor *out) {
  #pragma omp parallel for collapse(2) schedule(static)
  for (int cb = 0; cb < in->c / 8; cb++)
    for (int y = 0; y < out->h; y++)
      for (int x = 0; x < out->w; x++)
        _mm256_store_ps(at(out, cb, y, x), _mm256_load_ps(at(in, cb, y / 2, x / 2)));
}

/* ------------------------------------------------------------------ networks */

/* Tensor slots. IMG is the input window (rgb in the first 3 of its 8 channels). */
enum { IMG, FEAT, BODY, X, Y, Z, IN2, OUT2, IN4, OUT4 };   /* RRDBNet */
enum { PING = 1, PONG };                                   /* SRVGGNetCompact */

static void alloc_tensors(const Esrgan *e, Net *n, int h, int w) {
  new_tensor(n, 8, h, w);
  if (!e->m.blocks) {
    new_tensor(n, 64, h, w);
    new_tensor(n, 64, h, w);
    return;
  }
  new_tensor(n, 64, h, w);
  new_tensor(n, 64, h, w);
  for (int i = 0; i < 3; i++) new_tensor(n, 192, h, w);
  new_tensor(n, 64, 2 * h, 2 * w);
  new_tensor(n, 64, 2 * h, 2 * w);
  new_tensor(n, 64, 4 * h, 4 * w);
  new_tensor(n, 64, 4 * h, 4 * w);
}

static void alloc_net(Esrgan *e, int h, int w) {
  free_tensors(e);
  e->nh = h, e->nw = w;
  alloc_tensors(e, &e->net[0], h, w);
  if (e->tta) {
    if (h != w) alloc_tensors(e, &e->net[1], w, h);
    e->acc = xmalloc_c((size_t)3 * SCALE * SCALE * h * w * sizeof(float));
  }
  e->t = e->net[0].t;
}

/* Returns the 4x output, rgb in the first 3 channels. */
static const Tensor *run_rrdb(Esrgan *e) {
  Tensor *feat = &e->t[FEAT], *x = &e->t[X], *y = &e->t[Y], *z = &e->t[Z];
  const Layer *l = e->layers;
  CONV(l, .in = &e->t[IMG], .out = feat, .linear = 1);
  /* the first 64 channels of x are the first 8 channel blocks */
  memcpy(x->data, feat->data, 8 * plane(feat) * sizeof(float));
  l++;
  for (int b = 0; b < e->m.blocks; b++) {
    /* rdb1: x -> y, rdb2: y -> z, rdb3: z -> y (+ RRDB residual from x); the next RRDB reads y */
    Tensor *io[3][2] = {{x, y}, {y, z}, {z, y}};
    for (int k = 0; k < 3; k++) {
      Tensor *src = io[k][0], *dst = io[k][1];
      for (int c = 0; c < 4; c++) CONV(l++, .in = src, .out = src, .oco = 64 + 32 * c);
      if (k < 2) CONV(l++, .in = src, .out = dst, .linear = 1, .as = 0.2f, .r1 = src);
      else CONV(l++, .in = src, .out = dst, .linear = 1, .as = 0.04f, .r1 = src, .r1s = 0.2f, .r2 = x);
    }
    Tensor *t = x; x = y; y = t;
  }
  CONV(l++, .in = x, .out = &e->t[BODY], .linear = 1, .r1 = feat);
  upsample(&e->t[BODY], &e->t[IN2]);
  CONV(l++, .in = &e->t[IN2], .out = &e->t[OUT2]);
  upsample(&e->t[OUT2], &e->t[IN4]);
  CONV(l++, .in = &e->t[IN4], .out = &e->t[OUT4]);
  CONV(l++, .in = &e->t[OUT4], .out = &e->t[IN4]);
  CONV(l++, .in = &e->t[IN4], .out = &e->t[OUT4], .linear = 1);
  return &e->t[OUT4];
}

/* Returns 48 channels at input size; PixelShuffle(4) and the input residual happen in store_srvgg(). */
static const Tensor *run_srvgg(Esrgan *e) {
  const Tensor *cur = &e->t[IMG];
  for (int i = 0; i < SRVGG_CONVS - 1; i++) {
    Tensor *dst = cur != &e->t[PING] ? &e->t[PING] : &e->t[PONG];
    CONV(&e->layers[i], .in = cur, .out = dst);
    cur = dst;
  }
  Tensor *dst = cur != &e->t[PING] ? &e->t[PING] : &e->t[PONG];
  CONV(&e->layers[SRVGG_CONVS - 1], .in = cur, .out = dst, .linear = 1);
  return dst;
}

static uint8_t to_u8(float v) { return (uint8_t)(v <= 0 ? 0 : v >= 1 ? 255 : v * 255.0f + 0.5f); }

/* Channel k of the network's output at pixel (y, x) of the window's 4x output. */
static inline float out_at(const Esrgan *e, const Tensor *r, int y, int x, int k) {
  if (e->m.blocks) return at(r, 0, y, x)[k];
  int c = k * 16 + (y % 4) * 4 + x % 4;   /* pixel shuffle plus the nearest-upsampled input */
  return at(r, c / 8, y / 4, x / 4)[c % 8] + at(&e->t[IMG], 0, y / 4, x / 4)[k];
}

/* Write the valid region (window output pixels) of a window's result into the full image; (ox, oy) is where the
 * window's output starts there. With TTA the result is e->acc. */
static void store(const Esrgan *e, const Tensor *r, uint8_t *out, int stride, int ox, int oy, const int valid[4]) {
  size_t plane = (size_t)SCALE * SCALE * e->nh * e->nw;
  #pragma omp parallel for schedule(static)
  for (int y = valid[1]; y < valid[3]; y++) {
    for (int x = valid[0]; x < valid[2]; x++) {
      uint8_t *dst = out + ((size_t)(oy + y) * stride + ox + x) * 3;
      for (int k = 0; k < 3; k++)
        dst[k] = to_u8(e->tta ? e->acc[k * plane + (size_t)y * SCALE * e->nw + x] : out_at(e, r, y, x, k));
    }
  }
}

/* TTA: add 1/8 of variant v's output (v: bit 0 flip x, bit 1 flip y, bit 2 transpose after the flips) to e->acc, in
 * the window's orientation; the first variant stores it. */
static void tta_add(const Esrgan *e, const Tensor *r, int v) {
  int cw = SCALE * e->nw, ch = SCALE * e->nh, vw = v & 4 ? ch : cw, vh = v & 4 ? cw : ch;
  size_t plane = (size_t)cw * ch;
  #pragma omp parallel for schedule(static)
  for (int y = 0; y < vh; y++)
    for (int x = 0; x < vw; x++) {
      int cx = v & 4 ? y : x, cy = v & 4 ? x : y;
      if (v & 1) cx = cw - 1 - cx;
      if (v & 2) cy = ch - 1 - cy;
      float *a = e->acc + (size_t)cy * cw + cx;
      for (int k = 0; k < 3; k++) a[k * plane] = (v ? a[k * plane] : 0.0f) + out_at(e, r, y, x, k) * 0.125f;
    }
}

/* ------------------------------------------------------------------ API */

static const char *init(int gpu_id) {
  (void)gpu_id;
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") ? NULL : "the CPU backend needs AVX2 and FMA";
}

static Layer pack(const Weights *s) {
  Layer l;
  l.oc = (s->outc + 15) / 16 * 16, l.ic = (s->inc + 7) / 8 * 8;
  if (l.oc > MAX_OC || l.ic > MAX_IC) die("unsupported layer size %dx%d", s->inc, s->outc);
  size_t bytes = (size_t)l.oc * l.ic * 9 * sizeof(float);
  float *full = xmalloc_c(bytes);            /* the weights padded with zeros to oc x ic */
  memset(full, 0, bytes);
  for (int o = 0; o < s->outc; o++)
    memcpy(full + (size_t)o * l.ic * 9, s->w + (size_t)o * s->inc * 9, (size_t)s->inc * 9 * sizeof(float));
  l.u = wino_weights(full, l.oc, l.ic, 4);
  free(full);
  l.bias = xmalloc_c((size_t)l.oc * sizeof(float));
  memset(l.bias, 0, (size_t)l.oc * sizeof(float));
  memcpy(l.bias, s->bias, (size_t)s->outc * sizeof(float));
  l.slope = NULL;
  if (s->slope) {
    l.slope = xmalloc_c((size_t)l.oc * sizeof(float));
    memset(l.slope, 0, (size_t)l.oc * sizeof(float));
    memcpy(l.slope, s->slope, (size_t)s->outc * sizeof(float));
  }
  return l;
}

static Esrgan *create(const char *model_dir, const char *name, int tile, int tta) {
  Esrgan *e = xmalloc_c(sizeof *e);
  memset(e, 0, sizeof *e);
  e->tta = tta;
  model_load(&e->m, model_dir, name, tile);
  e->layers = xmalloc_c((size_t)e->m.n * sizeof(Layer));
  for (int i = 0; i < e->m.n; i++) e->layers[i] = pack(&e->m.layers[i]);
  size_t bytes = (size_t)omp_get_max_threads() * SCRATCH * sizeof(float);
  e->scratch = xalloc64(bytes);
  snprintf(e->device, sizeof e->device, "CPU, AVX2, %d threads", omp_get_max_threads());
  return e;
}

static void destroy(Esrgan *e) {
  free_tensors(e);
  for (int i = 0; i < e->m.n; i++) free64(e->layers[i].u), free(e->layers[i].bias), free(e->layers[i].slope);
  free(e->layers);
  free64(e->scratch);
  model_free(&e->m);
  free(e);
}

static const char *device(const Esrgan *e) { return e->device; }

static void upscale(Esrgan *e, const uint8_t *rgb, int w, int h, uint8_t *out) {
  if ((int64_t)w * h > (1 << 24)) die("image too large: %dx%d", w, h);
  Grid g = model_grid(&e->m, w, h);
  if (g.nh != e->nh || g.nw != e->nw) alloc_net(e, g.nh, g.nw);
  for (int y0 = 0; y0 < h; y0 += g.th)
    for (int x0 = 0; x0 < w; x0 += g.tw) {
      int wx, wy, valid[4];
      model_window(&e->m, &g, w, h, x0, y0, &wx, &wy, valid);
      const Tensor *r = NULL;
      for (int v = 0; v < (e->tta ? 8 : 1); v++) {   /* TTA: the window flipped (bits 0, 1), then transposed (bit 2) */
        e->t = e->net[v & 4 && e->net[1].nt ? 1 : 0].t;
        Tensor *img = &e->t[IMG];
        for (int y = 0; y < img->h; y++)
          for (int x = 0; x < img->w; x++) {
            int cx = v & 4 ? y : x, cy = v & 4 ? x : y;
            if (v & 1) cx = g.nw - 1 - cx;
            if (v & 2) cy = g.nh - 1 - cy;
            for (int k = 0; k < 3; k++) at(img, 0, y, x)[k] = rgb[((size_t)(wy + cy) * w + wx + cx) * 3 + k] / 255.0f;
          }
        r = e->m.blocks ? run_rrdb(e) : run_srvgg(e);
        if (e->tta) tta_add(e, r, v);
      }
      store(e, r, out, SCALE * w, SCALE * wx, SCALE * wy, valid);
    }
}

const EsrganBackend esrgan_cpu = {init, create, destroy, device, upscale, NULL, NULL};
