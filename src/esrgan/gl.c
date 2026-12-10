/* Real-ESRGAN on OpenGL 4.3 compute shaders, fp32: the GL backend of esrgan.h. The GLSL lives in shaders/ (embedded at
 * build time as shaders.h).
 *
 * Channel concatenation is a contiguous range of planes, so the RRDB dense blocks write each conv's output straight into
 * its slice of one buffer.
 */
#include "common.h"
#include "esrgan.h"
#include "glctx.h"
#include "model.h"
#include "shaders.h"

#define MAX_LAYERS 400
#define MAX_STEPS 400
#define MAX_BUFS 16
#define FLUSH_FLOPS 100e9   /* submit roughly every 0.1 s of GPU work on a 1 TFLOP/s iGPU */

enum { PX = 1, OT = 4, LX = 16, LY = 4 };   /* conv tiling: pixels per thread, out-channel groups per workgroup, local size */

typedef struct { GLuint wt, bias, slope; } Layer;

typedef struct {
  GLuint prog, buf[8], groups[3];
  int is_output, flush;
} Step;

struct Esrgan {
  Model m;          /* architecture and tile layout; its weights are freed once uploaded */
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

/* Upload one convolution, packed as wt[oc4][ic4][tap] = mat4 with column i = input channel and row j = output channel
 * (std430: column major). */
static void upload(Esrgan *e, const Weights *s) {
  int oc4 = cdiv(s->outc, 4), ic4 = cdiv(s->inc, 4);
  size_t wn = (size_t)oc4 * ic4 * 9 * 16;
  float *wt = xmalloc_c(wn * sizeof(float));
  memset(wt, 0, wn * sizeof(float));
  for (int o = 0; o < s->outc; o++)
    for (int i = 0; i < s->inc; i++)
      for (int tap = 0; tap < 9; tap++)
        wt[((((size_t)(o / 4) * ic4 + i / 4) * 9 + tap) * 4 + i % 4) * 4 + o % 4] = s->w[((size_t)o * s->inc + i) * 9 + tap];
  float *bias = xmalloc_c((size_t)oc4 * 4 * sizeof(float));
  memset(bias, 0, (size_t)oc4 * 4 * sizeof(float));
  memcpy(bias, s->bias, (size_t)s->outc * sizeof(float));
  if (e->nlayers >= MAX_LAYERS) die("too many layers");
  Layer *l = &e->layers[e->nlayers++];
  l->wt = gl_buffer(wn * sizeof(float), wt);
  l->bias = gl_buffer((size_t)oc4 * 16, bias);
  l->slope = s->slope ? gl_buffer((size_t)s->outc * sizeof(float), s->slope) : 0;
  free(wt);
  free(bias);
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
  for (int b = 0; b < e->m.blocks; b++) {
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
  if (e->m.blocks) build_rrdb(e);
  else build_srvgg(e);
}

/* ------------------------------------------------------------------ API */

static Esrgan *create(const char *model_dir, const char *name, int tile) {
  Esrgan *e = xmalloc_c(sizeof *e);
  memset(e, 0, sizeof *e);
  model_load(&e->m, model_dir, name, tile);
  for (int i = 0; i < e->m.n; i++) upload(e, &e->m.layers[i]);
  model_free(&e->m);
  return e;
}

static void destroy(Esrgan *e) {
  free(e);
  gl_shutdown();   /* the GL buffers and programs go away with the context */
}

static const char *device(const Esrgan *e) {
  (void)e;
  return (const char *)glGetString(GL_RENDERER);
}

static int imin(int a, int b) { return a < b ? a : b; }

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

static void upscale(Esrgan *e, const uint8_t *rgb, int w, int h, uint8_t *out) {
  if ((int64_t)w * h > (1 << 24)) die("image too large: %dx%d", w, h);
  Grid g = model_grid(&e->m, w, h);
  if (g.nh != e->nh || g.nw != e->nw) build_net(e, g.nh, g.nw);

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

  for (int y0 = 0; y0 < h; y0 += g.th)
    for (int x0 = 0; x0 < w; x0 += g.tw) {
      int wx, wy, valid[4];
      model_window(&e->m, &g, w, h, x0, y0, &wx, &wy, valid);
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

const EsrganBackend esrgan_gl = {gl_init, create, destroy, device, upscale};
