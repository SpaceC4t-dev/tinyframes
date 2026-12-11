#include <errno.h>
#include <math.h>

#include "common.h"
#include "model.h"

static const struct { const char *name, *file; int blocks, tile, pad; } MODELS[] = {
  /* blocks 0 = SRVGGNetCompact. Its receptive field radius is 18, so with that padding tiling is exact. */
  {"realesr-animevideov3", "realesr-animevideov3-x4", 0, 512, 18},
  {"realesrgan-x4plus", "realesrgan-x4plus", 23, 256, 10},
  {"realesrnet-x4plus", "realesrnet-x4plus", 23, 256, 10},
  {"realesrgan-x4plus-anime", "realesrgan-x4plus-anime", 6, 256, 10},
};

static float half_to_float(uint16_t h) {
  int e = (h >> 10) & 31, m = h & 1023;
  float f = e == 0 ? ldexpf((float)m, -24) : e == 31 ? (m ? NAN : INFINITY) : ldexpf((float)(m | 1024), e - 25);
  return (h >> 15) ? -f : f;
}

static void read_exact(FILE *f, void *dst, size_t bytes, const char *path) {
  if (fread(dst, 1, bytes, f) != bytes) die("%s: truncated weights", path);
}

/* One ncnn convolution: fp16 tag, halves padded to 4 bytes, fp32 bias. */
static Weights *read_conv(Model *m, FILE *f, const char *path, int outc, int inc) {
  size_t n = (size_t)outc * inc * 9, hbytes = (n * 2 + 3) / 4 * 4;
  uint32_t tag = 0;
  read_exact(f, &tag, 4, path);
  if (tag != 0x01306B47u) die("%s: bad weight tag (wrong model file for this -n?)", path);
  uint16_t *half = xmalloc_c(hbytes);
  read_exact(f, half, hbytes, path);
  Weights *l = &m->layers[m->n++];
  l->outc = outc, l->inc = inc, l->slope = NULL;
  l->w = xmalloc_c(n * sizeof(float));
  for (size_t i = 0; i < n; i++) l->w[i] = half_to_float(half[i]);
  l->bias = xmalloc_c((size_t)outc * sizeof(float));
  read_exact(f, l->bias, (size_t)outc * sizeof(float), path);
  free(half);
  return l;
}

void model_load(Model *m, const char *model_dir, const char *name, int tile) {
  int k = -1;
  for (size_t i = 0; i < sizeof MODELS / sizeof *MODELS; i++)
    if (!strcmp(MODELS[i].name, name)) k = (int)i;
  if (k < 0)
    die("unknown model %s (realesr-animevideov3, realesrgan-x4plus, realesrgan-x4plus-anime, realesrnet-x4plus)", name);
  m->blocks = MODELS[k].blocks;
  m->tile = tile ? tile : MODELS[k].tile;
  m->pad = MODELS[k].pad;
  m->n = 0;
  int count = m->blocks ? 1 + 15 * m->blocks + 5 : SRVGG_CONVS;
  m->layers = xmalloc_c((size_t)count * sizeof *m->layers);

  char *path = fmt_alloc("%s/%s.bin", model_dir, MODELS[k].file);
  FILE *f = fopen(path, "rb");
  if (!f) die("cannot open %s: %s (./fetch_models.sh downloads the models)", path, strerror(errno));
  if (!m->blocks) {   /* SRVGG: 17 x (conv, PReLU), then the 48-channel conv */
    for (int i = 0; i < SRVGG_CONVS - 1; i++) {
      Weights *l = read_conv(m, f, path, 64, i ? 64 : 3);
      l->slope = xmalloc_c(64 * sizeof(float));
      read_exact(f, l->slope, 64 * sizeof(float), path);
    }
    read_conv(m, f, path, 48, 64);
  } else {            /* RRDBNet: conv_first, blocks x 3 dense blocks x 5 convs, conv_body, up1, up2, hr, last */
    read_conv(m, f, path, 64, 3);
    for (int b = 0; b < m->blocks * 3; b++)
      for (int c = 0; c < 5; c++) read_conv(m, f, path, c < 4 ? 32 : 64, 64 + 32 * c);
    for (int i = 0; i < 4; i++) read_conv(m, f, path, 64, 64);
    read_conv(m, f, path, 3, 64);
  }
  if (fgetc(f) != EOF) die("%s: unexpected trailing data (wrong model file for this -n?)", path);
  fclose(f);
  free(path);
}

void model_free(Model *m) {
  for (int i = 0; i < m->n; i++) free(m->layers[i].w), free(m->layers[i].bias), free(m->layers[i].slope);
  free(m->layers);
  m->layers = NULL;
  m->n = 0;
}

static int imin(int a, int b) { return a < b ? a : b; }
static int imax(int a, int b) { return a > b ? a : b; }
static int up(int a, int b) { return (a + b - 1) / b; }

Grid model_grid(const Model *m, int w, int h) {
  Grid g;
  /* core tile size, split evenly so no tile is mostly padding (e.g. 640 wide, tile 256 -> 3 x 214) */
  g.th = up(h, up(h, m->tile)), g.tw = up(w, up(w, m->tile));
  g.nh = imin(h, g.th + 2 * m->pad), g.nw = imin(w, g.tw + 2 * m->pad);
  if (g.nh == h && g.nw == w) g.th = h, g.tw = w;   /* fits in one window: run untiled */
  return g;
}

void model_window(const Model *m, const Grid *g, int w, int h, int x0, int y0, int *wx, int *wy, int valid[4]) {
  int y1 = imin(y0 + g->th, h), x1 = imin(x0 + g->tw, w);
  *wy = imin(imax(y0 - m->pad, 0), h - g->nh);
  *wx = imin(imax(x0 - m->pad, 0), w - g->nw);
  valid[0] = SCALE * (x0 - *wx), valid[1] = SCALE * (y0 - *wy);
  valid[2] = SCALE * (x1 - *wx), valid[3] = SCALE * (y1 - *wy);
}
