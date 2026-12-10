/* Real-ESRGAN on OpenGL 4.3 compute shaders, fp32. The GLSL lives in shaders/ (embedded at build time as shaders.h).
 *
 * Two fixed architectures are hardcoded, and the ncnn .bin is read in export order:
 *   RRDBNet          realesrgan-x4plus, realesrnet-x4plus (23 blocks), realesrgan-x4plus-anime (6 blocks)
 *   SRVGGNetCompact  realesr-animevideov3
 * Channel concatenation is a contiguous range of planes, so the RRDB dense blocks write each conv's output straight into
 * its slice of one buffer.
 */
#include <math.h>

#include "common.h"
#include "esrgan.h"
#include "glctx.h"
#include "shaders.h"

#define SCALE 4
#define MAX_LAYERS 400
#define MAX_STEPS 400
#define MAX_BUFS 16
#define FLUSH_FLOPS 100e9   /* submit roughly every 0.1 s of GPU work on a 1 TFLOP/s iGPU */
#define SRVGG_CONVS 18

enum { PX = 1, OT = 4, LX = 16, LY = 4 };   /* conv tiling: pixels per thread, out-channel groups per workgroup, local size */

static const struct { const char *name, *file; int blocks, tile, pad; } MODELS[] = {
  /* blocks 0 = SRVGGNetCompact. Its receptive field radius is 18, so with that padding tiling is exact. */
  {"realesr-animevideov3", "realesr-animevideov3-x4", 0, 512, 18},
  {"realesrgan-x4plus", "realesrgan-x4plus", 23, 256, 10},
  {"realesrnet-x4plus", "realesrnet-x4plus", 23, 256, 10},
  {"realesrgan-x4plus-anime", "realesrgan-x4plus-anime", 6, 256, 10},
};

typedef struct { GLuint wt, bias, slope; } Layer;

typedef struct {
  GLuint prog, buf[8], groups[3];
  int is_output, flush;
} Step;

struct Esrgan {
  int blocks, tile, pad;
  Layer layers[MAX_LAYERS];
  int nlayers;
  /* the network, built for one window size */
  int nh, nw;
  GLuint img, unpack;
  GLuint act[MAX_BUFS];
  int nact;
  Step steps[MAX_STEPS];
  int nsteps;
  double flops;
  /* upload / download buffers for one image size */
  int h, w;
  GLuint raw_in, out, raw_out;
};

/* ------------------------------------------------------------------ weights */

static float half_to_float(uint16_t h) {
  int e = (h >> 10) & 31, m = h & 1023;
  float f = e == 0 ? ldexpf((float)m, -24) : e == 31 ? (m ? NAN : INFINITY) : ldexpf((float)(m | 1024), e - 25);
  return (h >> 15) ? -f : f;
}

static void read_exact(FILE *f, void *dst, size_t bytes, const char *path) {
  if (fread(dst, 1, bytes, f) != bytes) die("%s: truncated weights", path);
}

/* One ncnn convolution (fp16 tag, halves padded to 4 bytes, fp32 bias), packed as wt[oc4][ic4][tap] = mat4 with column
 * i = input channel and row j = output channel (std430: column major). */
static void read_conv(Esrgan *e, FILE *f, const char *path, int outc, int inc) {
  size_t n = (size_t)outc * inc * 9, hbytes = (n * 2 + 3) / 4 * 4;
  uint32_t tag = 0;
  read_exact(f, &tag, 4, path);
  if (tag != 0x01306B47u) die("%s: bad weight tag (wrong model file for this -n?)", path);
  uint16_t *half = xmalloc_c(hbytes);
  read_exact(f, half, hbytes, path);
  int oc4 = cdiv(outc, 4), ic4 = cdiv(inc, 4);
  size_t wn = (size_t)oc4 * ic4 * 9 * 16;
  float *wt = xmalloc_c(wn * sizeof(float));
  memset(wt, 0, wn * sizeof(float));
  for (int o = 0; o < outc; o++)
    for (int i = 0; i < inc; i++)
      for (int tap = 0; tap < 9; tap++)
        wt[((((size_t)(o / 4) * ic4 + i / 4) * 9 + tap) * 4 + i % 4) * 4 + o % 4] =
            half_to_float(half[((size_t)o * inc + i) * 9 + tap]);
  float *bias = xmalloc_c((size_t)oc4 * 4 * sizeof(float));
  memset(bias, 0, (size_t)oc4 * 4 * sizeof(float));
  read_exact(f, bias, (size_t)outc * sizeof(float), path);
  if (e->nlayers >= MAX_LAYERS) die("too many layers");
  Layer *l = &e->layers[e->nlayers++];
  l->wt = gl_buffer(wn * sizeof(float), wt);
  l->bias = gl_buffer((size_t)oc4 * 16, bias);
  l->slope = 0;
  free(half);
  free(wt);
  free(bias);
}

static void load_model(Esrgan *e, const char *path) {
  FILE *f = fopen(path, "rb");
  if (!f) die("cannot open %s", path);
  if (!e->blocks) {   /* SRVGG: 17 x (conv, PReLU), then the 48-channel conv */
    for (int i = 0; i < SRVGG_CONVS - 1; i++) {
      read_conv(e, f, path, 64, i ? 64 : 3);
      float slope[64];
      read_exact(f, slope, sizeof slope, path);
      e->layers[e->nlayers - 1].slope = gl_buffer(sizeof slope, slope);
    }
    read_conv(e, f, path, 48, 64);
  } else {            /* RRDBNet: conv_first, blocks x 3 dense blocks x 5 convs, conv_body, up1, up2, hr, last */
    read_conv(e, f, path, 64, 3);
    for (int b = 0; b < e->blocks * 3; b++)
      for (int c = 0; c < 5; c++) read_conv(e, f, path, c < 4 ? 32 : 64, 64 + 32 * c);
    for (int i = 0; i < 4; i++) read_conv(e, f, path, 64, 64);
    read_conv(e, f, path, 3, 64);
  }
  if (fgetc(f) != EOF) die("%s: unexpected trailing data (wrong model file for this -n?)", path);
  fclose(f);
}

/* ------------------------------------------------------------------ network construction */

typedef struct {
  GLuint in, out;
  int h, w, ic4, oc4, ico, oco, outmode, ot;
  int up2;          /* nearest 2x upsample of the input */
  int linear;       /* no activation (default: LeakyReLU, or PReLU if the layer has slopes) */
  float as, r1s;    /* output and residual scale; 0 means 1 */
  GLuint r1, r2;
} Conv;

#define CONV(...) ((Conv){__VA_ARGS__})

static void add_conv(Esrgan *e, const Layer *l, Conv c) {
  int ot = c.ot;
  if (!ot)
    for (ot = OT; c.oc4 % ot;) ot /= 2;
  int act = l->slope ? 2 : !c.linear;
  GLuint prog = gl_program(SRC_CONV,
      "#define IC4 %d\n#define ICO %d\n#define HI %d\n#define WI %d\n#define UP %d\n#define OCO %d\n#define ACT %d\n"
      "#define AS %.9e\n#define R1 %d\n#define R1O 0\n#define R1S %.9e\n#define R2 %d\n#define R2O 0\n#define OUT %d\n"
      "#define PX %d\n#define OT %d\n#define LX %d\n#define LY %d\n",
      c.ic4, c.ico, c.h, c.w, c.up2 ? 2 : 1, c.oco, act, c.as != 0 ? (double)c.as : 1.0, c.r1 != 0,
      c.r1s != 0 ? (double)c.r1s : 1.0, c.r2 != 0, c.outmode, PX, ot, LX, LY);
  if (e->nsteps >= MAX_STEPS) die("too many steps");
  Step *s = &e->steps[e->nsteps++];
  memset(s, 0, sizeof *s);
  s->prog = prog;
  s->buf[0] = c.in, s->buf[1] = l->wt, s->buf[2] = l->bias, s->buf[3] = c.out;
  s->buf[4] = c.r1, s->buf[5] = c.r2, s->buf[6] = l->slope;
  if (c.outmode == 2) s->buf[7] = e->img;
  s->is_output = c.outmode != 0;
  s->groups[0] = cdiv(cdiv(c.w, PX), LX), s->groups[1] = cdiv(c.h, LY), s->groups[2] = c.oc4 / ot;
  e->flops += 2.0 * 9 * 16 * c.ic4 * c.oc4 * c.h * c.w;
  if (e->flops >= FLUSH_FLOPS) s->flush = 1, e->flops = 0;
}

static GLuint act_buffer(Esrgan *e, size_t bytes) {
  if (e->nact >= MAX_BUFS) die("too many buffers");
  return e->act[e->nact++] = gl_buffer(bytes, NULL);
}

static void build_rrdb(Esrgan *e) {
  int h = e->nh, w = e->nw;
  size_t n = (size_t)h * w * 16;   /* one vec4 plane */
  GLuint F = act_buffer(e, 16 * n), T = act_buffer(e, 16 * n), x, y, z;
  x = act_buffer(e, 48 * n), y = act_buffer(e, 48 * n), z = act_buffer(e, 48 * n);
  const Layer *l = e->layers;
  add_conv(e, l, CONV(.in = e->img, .out = F, .h = h, .w = w, .ic4 = 1, .oc4 = 16, .linear = 1));
  add_conv(e, l, CONV(.in = e->img, .out = x, .h = h, .w = w, .ic4 = 1, .oc4 = 16, .linear = 1));
  l++;
  for (int b = 0; b < e->blocks; b++) {
    /* rdb1: x -> y, rdb2: y -> z, rdb3: z -> y (+ RRDB residual from x); the next RRDB reads y */
    GLuint io[3][2] = {{x, y}, {y, z}, {z, y}};
    for (int k = 0; k < 3; k++) {
      GLuint src = io[k][0], dst = io[k][1];
      for (int c = 0; c < 4; c++)
        add_conv(e, l++, CONV(.in = src, .out = src, .h = h, .w = w, .ic4 = 16 + 8 * c, .oc4 = 8, .oco = 16 + 8 * c));
      if (k < 2)
        add_conv(e, l++, CONV(.in = src, .out = dst, .h = h, .w = w, .ic4 = 48, .oc4 = 16, .linear = 1, .as = 0.2f, .r1 = src));
      else
        add_conv(e, l++, CONV(.in = src, .out = dst, .h = h, .w = w, .ic4 = 48, .oc4 = 16, .linear = 1, .as = 0.04f, .r1 = src,
                              .r1s = 0.2f, .r2 = x));
    }
    GLuint t = x; x = y; y = t;
  }
  add_conv(e, l++, CONV(.in = x, .out = T, .h = h, .w = w, .ic4 = 16, .oc4 = 16, .linear = 1, .r1 = F));
  GLuint U2 = act_buffer(e, 4 * 16 * n), U4a = act_buffer(e, 16 * 16 * n), U4b = act_buffer(e, 16 * 16 * n);
  add_conv(e, l++, CONV(.in = T, .out = U2, .h = 2 * h, .w = 2 * w, .ic4 = 16, .oc4 = 16, .up2 = 1));
  add_conv(e, l++, CONV(.in = U2, .out = U4a, .h = 4 * h, .w = 4 * w, .ic4 = 16, .oc4 = 16, .up2 = 1));
  add_conv(e, l++, CONV(.in = U4a, .out = U4b, .h = 4 * h, .w = 4 * w, .ic4 = 16, .oc4 = 16));
  add_conv(e, l++, CONV(.in = U4b, .h = 4 * h, .w = 4 * w, .ic4 = 16, .oc4 = 1, .linear = 1, .outmode = 1));
}

static void build_srvgg(Esrgan *e) {
  int h = e->nh, w = e->nw;
  size_t n = (size_t)h * w * 16;
  GLuint A = act_buffer(e, 16 * n), B = act_buffer(e, 16 * n), cur = e->img;
  int ic4 = 1;
  for (int i = 0; i < SRVGG_CONVS - 1; i++) {
    GLuint dst = cur != A ? A : B;
    add_conv(e, &e->layers[i], CONV(.in = cur, .out = dst, .h = h, .w = w, .ic4 = ic4, .oc4 = 16));
    cur = dst, ic4 = 16;
  }
  add_conv(e, &e->layers[SRVGG_CONVS - 1],
           CONV(.in = cur, .h = h, .w = w, .ic4 = 16, .oc4 = 12, .linear = 1, .outmode = 2, .ot = 12));
}

static void free_net(Esrgan *e) {
  if (!e->nh) return;
  glDeleteBuffers(e->nact, e->act);
  glDeleteBuffers(1, &e->img);
  gl_programs_clear();
  e->nact = e->nsteps = 0;
  e->nh = e->nw = 0;
  e->flops = 0;
}

static void build_net(Esrgan *e, int h, int w) {
  free_net(e);
  e->nh = h, e->nw = w;
  e->img = gl_buffer((size_t)h * w * 16, NULL);
  e->unpack = gl_program(SRC_UNPACK, "#define W %d\n#define H %d\n", w, h);
  if (e->blocks) build_rrdb(e);
  else build_srvgg(e);
}

/* ------------------------------------------------------------------ API */

const char *esrgan_init(int gpu_id) { return gl_init(gpu_id); }

Esrgan *esrgan_new(const char *model_dir, const char *name, int tile) {
  int m = -1;
  for (size_t i = 0; i < sizeof MODELS / sizeof *MODELS; i++)
    if (!strcmp(MODELS[i].name, name)) m = (int)i;
  if (m < 0)
    die("unknown model %s (realesr-animevideov3, realesrgan-x4plus, realesrgan-x4plus-anime, realesrnet-x4plus)", name);
  Esrgan *e = xmalloc_c(sizeof *e);
  memset(e, 0, sizeof *e);
  e->blocks = MODELS[m].blocks;
  e->tile = tile ? tile : MODELS[m].tile;
  e->pad = MODELS[m].pad;
  char *path = fmt_alloc("%s/%s.bin", model_dir, MODELS[m].file);
  load_model(e, path);
  free(path);
  return e;
}

void esrgan_free(Esrgan *e) {
  free(e);
  gl_shutdown();   /* the GL buffers and programs go away with the context */
}

const char *esrgan_device(const Esrgan *e) {
  (void)e;
  return (const char *)glGetString(GL_RENDERER);
}

static int imin(int a, int b) { return a < b ? a : b; }
static int imax(int a, int b) { return a > b ? a : b; }

static void run_tile(Esrgan *e, int wx, int wy, const int valid[4]) {
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, e->raw_in);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, e->img);
  glUseProgram(e->unpack);
  glUniform2i(glGetUniformLocation(e->unpack, "off"), wx, wy);
  glUniform1i(glGetUniformLocation(e->unpack, "iw"), e->w);
  glDispatchCompute(cdiv(e->nw, 8), cdiv(e->nh, 8), 1);
  glMemoryBarrier(GL_ALL_BARRIER_BITS);
  for (int i = 0; i < e->nsteps; i++) {
    const Step *s = &e->steps[i];
    for (int b = 0; b < 8; b++)
      if (s->buf[b]) glBindBufferBase(GL_SHADER_STORAGE_BUFFER, b, s->buf[b]);
    glUseProgram(s->prog);
    if (s->is_output) {
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, e->out);
      glUniform2i(glGetUniformLocation(s->prog, "dst_off"), SCALE * wx, SCALE * wy);
      glUniform4i(glGetUniformLocation(s->prog, "valid"), valid[0], valid[1], valid[2], valid[3]);
      glUniform1i(glGetUniformLocation(s->prog, "dst_w"), SCALE * e->w);
    }
    glDispatchCompute(s->groups[0], s->groups[1], s->groups[2]);
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    /* Mesa queues dispatches into one submission until a sync point, and the kernel kills a submission that runs longer
     * than its job timeout (amdgpu: 2 s), so long runs are split by flushing. */
    if (s->flush) glFlush();
  }
  glFinish();
}

void esrgan_upscale(Esrgan *e, const uint8_t *rgb, int w, int h, uint8_t *out) {
  if ((int64_t)w * h > (1 << 24)) die("image too large: %dx%d", w, h);
  /* core tile size, split evenly so no tile is mostly padding (e.g. 640 wide, tile 256 -> 3 x 214) */
  int th = cdiv(h, cdiv(h, e->tile)), tw = cdiv(w, cdiv(w, e->tile));
  int nh = imin(h, th + 2 * e->pad), nw = imin(w, tw + 2 * e->pad);
  if (nh == h && nw == w) th = h, tw = w;   /* fits in one window: run untiled */
  if (nh != e->nh || nw != e->nw) build_net(e, nh, nw);

  size_t in_bytes = (size_t)w * h * 3, n_out = (size_t)w * h * SCALE * SCALE;
  if (w != e->w || h != e->h) {
    if (e->w) {
      GLuint old[3] = {e->raw_in, e->out, e->raw_out};
      glDeleteBuffers(3, old);
    }
    e->w = w, e->h = h;
    e->raw_in = gl_buffer((in_bytes + 3) / 4 * 4, NULL);
    e->out = gl_buffer(n_out * 4, NULL);
    e->raw_out = gl_buffer((n_out + 3) / 4 * 12, NULL);
  }
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, e->raw_in);
  glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, (GLsizeiptr)in_bytes, rgb);

  /* Windows have one fixed size; edge windows shift inward and get extra context instead of shrinking. */
  for (int y0 = 0; y0 < h; y0 += th)
    for (int x0 = 0; x0 < w; x0 += tw) {
      int y1 = imin(y0 + th, h), x1 = imin(x0 + tw, w);
      int wy = imin(imax(y0 - e->pad, 0), h - nh), wx = imin(imax(x0 - e->pad, 0), w - nw);
      int valid[4] = {SCALE * (x0 - wx), SCALE * (y0 - wy), SCALE * (x1 - wx), SCALE * (y1 - wy)};
      run_tile(e, wx, wy, valid);
    }

  GLuint pack = gl_program(SRC_PACK, "#define N %zu\n", n_out);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, e->out);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, e->raw_out);
  glUseProgram(pack);
  int groups = cdiv((int)((n_out + 3) / 4), 64);
  glDispatchCompute(imin(groups, 1024), cdiv(groups, 1024), 1);
  glMemoryBarrier(GL_ALL_BARRIER_BITS);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, e->raw_out);
  glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, (GLsizeiptr)(n_out * 3), out);
  if (glGetError() != GL_NO_ERROR) die("OpenGL error while upscaling a %dx%d image", w, h);
}
