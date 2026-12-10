/* Real-ESRGAN on the CPU (AVX2/FMA + OpenMP), fp32: the CPU backend of esrgan.h.
 *
 * Tensors are packed by 8 channels, [C/8][H+2][W+2][8], with a zero border of one pixel, so a 3x3 convolution needs no
 * bounds checks. Channel concatenation is a contiguous range of channel blocks, so the RRDB dense blocks write each
 * conv's output straight into its slice of one buffer (as the GL backend does). All work is one direct convolution that
 * computes 16 output channels for 6 pixels at a time, with the activation and residuals fused into it.
 */
#include <immintrin.h>
#include <math.h>
#include <omp.h>

#include "common.h"
#include "esrgan.h"
#include "model.h"

#define TILE_PX 6        /* pixels per kernel call: 12 accumulator registers */
#define MAX_TENSORS 10

typedef struct {
  int c, h, w;           /* channels (a multiple of 8) and logical size */
  float *data;
} Tensor;

/* One layer's weights packed for the kernel: [oc/16][ic][9][16], with oc rounded up to 16 and ic to 8. */
typedef struct {
  int oc, ic;
  float *w, *bias, *slope;
} Layer;

struct Esrgan {
  Model m;
  Layer *layers;
  int nh, nw;            /* window size the tensors were allocated for */
  Tensor t[MAX_TENSORS];
  int nt;
  char device[64];
};

static size_t plane(const Tensor *t) { return (size_t)(t->h + 2) * (t->w + 2) * 8; }

/* 8 channels of block cb at pixel (y, x); y and x may be -1 or h / w (the zero border) */
static inline float *at(const Tensor *t, int cb, int y, int x) {
  return t->data + (size_t)cb * plane(t) + ((size_t)(y + 1) * (t->w + 2) + (x + 1)) * 8;
}

static Tensor *new_tensor(Esrgan *e, int c, int h, int w) {
  if (e->nt >= MAX_TENSORS) die("too many tensors");
  Tensor *t = &e->t[e->nt++];
  t->c = c, t->h = h, t->w = w;
  size_t bytes = (size_t)(c / 8) * plane(t) * sizeof(float);
  t->data = aligned_alloc(64, (bytes + 63) & ~(size_t)63);
  if (!t->data) die("out of memory (%zu MiB)", bytes >> 20);
  memset(t->data, 0, bytes);
  return t;
}

static void free_tensors(Esrgan *e) {
  for (int i = 0; i < e->nt; i++) free(e->t[i].data);
  e->nt = 0;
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

/* n pixels (n <= TILE_PX) of output block ob (16 channels) starting at (y, x). Inlined with constant n. */
static inline __attribute__((always_inline)) void kernel(const Layer *l, const Conv *c, int ob, int y, int x, const int n) {
  __m256 acc[TILE_PX][2];
  __m256 b0 = _mm256_loadu_ps(l->bias + ob * 16), b1 = _mm256_loadu_ps(l->bias + ob * 16 + 8);
  for (int p = 0; p < n; p++) acc[p][0] = b0, acc[p][1] = b1;
  const float *w = l->w + (size_t)ob * l->ic * 9 * 16;
  size_t row = (size_t)(c->in->w + 2) * 8;
  for (int ic = 0; ic < l->ic; ic++) {
    const float *src = at(c->in, ic / 8, y - 1, x - 1) + ic % 8;
    for (int ky = 0; ky < 3; ky++) {
      for (int kx = 0; kx < 3; kx++, w += 16) {
        __m256 w0 = _mm256_load_ps(w), w1 = _mm256_load_ps(w + 8);
        const float *s = src + ky * row + kx * 8;
        for (int p = 0; p < n; p++) {
          __m256 v = _mm256_broadcast_ss(s + p * 8);
          acc[p][0] = _mm256_fmadd_ps(v, w0, acc[p][0]);
          acc[p][1] = _mm256_fmadd_ps(v, w1, acc[p][1]);
        }
      }
    }
  }
  const __m256 zero = _mm256_setzero_ps();
  __m256 vas = _mm256_set1_ps(c->as != 0 ? c->as : 1.0f), vr1s = _mm256_set1_ps(c->r1s != 0 ? c->r1s : 1.0f);
  for (int half = 0; half < 2; half++) {
    int cb = ob * 2 + half;                       /* output channel block, relative to oco */
    __m256 slope = l->slope ? _mm256_loadu_ps(l->slope + cb * 8) : _mm256_set1_ps(0.2f);
    for (int p = 0; p < n; p++) {
      __m256 r = acc[p][half];
      if (!c->linear) r = _mm256_fmadd_ps(slope, _mm256_min_ps(r, zero), _mm256_max_ps(r, zero));
      r = _mm256_mul_ps(r, vas);
      if (c->r1) r = _mm256_fmadd_ps(vr1s, _mm256_load_ps(at(c->r1, cb, y, x + p)), r);
      if (c->r2) r = _mm256_add_ps(r, _mm256_load_ps(at(c->r2, cb, y, x + p)));
      _mm256_store_ps(at(c->out, c->oco / 8 + cb, y, x + p), r);
    }
  }
}

static void conv(const Layer *l, Conv c) {
  int h = c.out->h, w = c.out->w;
  #pragma omp parallel for collapse(2) schedule(dynamic, 2)
  for (int ob = 0; ob < l->oc / 16; ob++) {
    for (int y = 0; y < h; y++) {
      int x = 0;
      for (; x + TILE_PX <= w; x += TILE_PX) kernel(l, &c, ob, y, x, TILE_PX);
      for (; x < w; x++) kernel(l, &c, ob, y, x, 1);
    }
  }
}

#define CONV(l, ...) conv((l), (Conv){__VA_ARGS__})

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

static void alloc_net(Esrgan *e, int h, int w) {
  free_tensors(e);
  e->nh = h, e->nw = w;
  new_tensor(e, 8, h, w);
  if (!e->m.blocks) {
    new_tensor(e, 64, h, w);
    new_tensor(e, 64, h, w);
    return;
  }
  new_tensor(e, 64, h, w);
  new_tensor(e, 64, h, w);
  for (int i = 0; i < 3; i++) new_tensor(e, 192, h, w);
  new_tensor(e, 64, 2 * h, 2 * w);
  new_tensor(e, 64, 2 * h, 2 * w);
  new_tensor(e, 64, 4 * h, 4 * w);
  new_tensor(e, 64, 4 * h, 4 * w);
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

/* Write the valid region (window output pixels) of a window's result into the full image; (ox, oy) is where the
 * window's output starts there. */
static void store(const Esrgan *e, const Tensor *r, uint8_t *out, int stride, int ox, int oy, const int valid[4]) {
  const Tensor *img = &e->t[IMG];
  #pragma omp parallel for schedule(static)
  for (int y = valid[1]; y < valid[3]; y++) {
    for (int x = valid[0]; x < valid[2]; x++) {
      uint8_t *dst = out + ((size_t)(oy + y) * stride + ox + x) * 3;
      for (int k = 0; k < 3; k++) {
        if (e->m.blocks) {
          dst[k] = to_u8(at(r, 0, y, x)[k]);
        } else {   /* pixel shuffle plus the nearest-upsampled input */
          int c = k * 16 + (y % 4) * 4 + x % 4;
          dst[k] = to_u8(at(r, c / 8, y / 4, x / 4)[c % 8] + at(img, 0, y / 4, x / 4)[k]);
        }
      }
    }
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
  size_t n = (size_t)l.oc * l.ic * 9;
  l.w = aligned_alloc(64, (n * sizeof(float) + 63) & ~(size_t)63);
  if (!l.w) die("out of memory");
  memset(l.w, 0, n * sizeof(float));
  for (int o = 0; o < s->outc; o++)
    for (int i = 0; i < s->inc; i++)
      for (int k = 0; k < 9; k++)
        l.w[(((size_t)(o / 16) * l.ic + i) * 9 + k) * 16 + o % 16] = s->w[((size_t)o * s->inc + i) * 9 + k];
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

static Esrgan *create(const char *model_dir, const char *name, int tile) {
  Esrgan *e = xmalloc_c(sizeof *e);
  memset(e, 0, sizeof *e);
  model_load(&e->m, model_dir, name, tile);
  e->layers = xmalloc_c((size_t)e->m.n * sizeof(Layer));
  for (int i = 0; i < e->m.n; i++) e->layers[i] = pack(&e->m.layers[i]);
  snprintf(e->device, sizeof e->device, "CPU, AVX2, %d threads", omp_get_max_threads());
  return e;
}

static void destroy(Esrgan *e) {
  free_tensors(e);
  for (int i = 0; i < e->m.n; i++) free(e->layers[i].w), free(e->layers[i].bias), free(e->layers[i].slope);
  free(e->layers);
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
      Tensor *img = &e->t[IMG];
      for (int y = 0; y < g.nh; y++)
        for (int x = 0; x < g.nw; x++)
          for (int k = 0; k < 3; k++) at(img, 0, y, x)[k] = rgb[((size_t)(wy + y) * w + wx + x) * 3 + k] / 255.0f;
      const Tensor *r = e->m.blocks ? run_rrdb(e) : run_srvgg(e);
      store(e, r, out, SCALE * w, SCALE * wx, SCALE * wy, valid);
    }
}

const EsrganBackend esrgan_cpu = {init, create, destroy, device, upscale};
