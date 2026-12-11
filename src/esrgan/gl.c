/* Real-ESRGAN on OpenGL 4.3 compute shaders, fp32: the GL backend of esrgan.h. The GLSL lives in shaders/ (embedded at
 * build time as shaders.h).
 *
 * Channel concatenation is a contiguous range of planes, so the RRDB dense blocks write each conv's output straight into
 * its slice of one buffer.
 */
#include <math.h>

#include "common.h"
#include "esrgan.h"
#include "glctx.h"
#include "model.h"
#include "shaders.h"

#define MAX_LAYERS 400
#define MAX_STEPS 4096
#define MAX_BUFS 16
#define FLUSH_FLOPS 100e9   /* submit roughly every 0.1 s of GPU work on a 1 TFLOP/s iGPU */

enum { PX = 1, OT = 4, LX = 16, LY = 4 };   /* conv tiling: pixels per thread, out-channel groups per workgroup, local size */
enum { WINO_LX = 64, WINO_PT = 1, WINO_OT = 16 };

typedef struct { GLuint wt, bias, slope; } Layer;

/* kinds of step, for the profile */
enum { K_CONV, K_CONV_HR, K_WINO_IN, K_WINO_GEMM, K_WINO_OUT, NKINDS };
static const char *const kind_name[NKINDS] = {"direct conv", "direct conv, 2x/4x", "winograd input", "winograd gemm",
                                              "winograd output"};

typedef struct {
  GLuint prog, buf[8], groups[3];
  int is_output, flush, kind;
  GLint loc_dst_off, loc_valid, loc_dst_w;   /* output steps' uniforms */
  GLint loc_row0;                            /* direct conv: first workgroup row of this band, -1 if unused */
  GLint loc_tta;                             /* TTA output steps: the variant, -1 if unused */
  int row0;
  GLuint query;                              /* GL_TIME_ELAPSED, when profiling */
} Step;

struct Esrgan {
  Model m;          /* architecture and tile layout; its weights are freed once uploaded */
  Layer layers[MAX_LAYERS];
  int nlayers;
  /* the network, built for one window size */
  int nh, nw;
  GLuint img, unpack[2];
  GLuint act[MAX_BUFS];
  int nact, reuse;  /* reuse: act_buffer() hands out the buffers made so far again, in order */
  /* TTA (-x): 8 variants per window; the steps for window shape s (0: as is, 1: transposed, if not square) are
   * from[s] .. to[s] - 1. The outputs are averaged into acc, which tta_store writes out. */
  int tta, from[2], to[2];
  char ttadefs[96];   /* defines of the TTA output steps */
  int bh, bw;       /* size of the window being built: nh x nw, or transposed */
  GLuint acc, store;
  Step steps[MAX_STEPS];
  int nsteps;
  double flops;
  /* upload / download buffers for one image size */
  int h, w;
  GLuint raw_in, out, raw_out;
  /* profile: GPU ms per kind of step, summed over all tiles */
  int profiling;
  double kind_ms[NKINDS];
  double max_ms;   /* longest single dispatch: must stay well under the job timeout */
};

/* ------------------------------------------------------------------ weights */

/* Upload one convolution, packed as wt[oc4][ic4][tap] (direct) or wt[36][oc4][ic4] (Winograd F(4x4, 3x3)) of mat4
 * with column i = input channel and row j = output channel (std430: column major). The Winograd weights are 4x larger
 * than the 3x3 ones, so they are transformed on the GPU (src/common/shaders/wino_weights.comp): less to upload, and no slow CPU
 * pass over them. */
static void upload(Esrgan *e, const Weights *s, int wino) {
  int oc4 = cdiv(s->outc, 4), ic4 = cdiv(s->inc, 4);
  float *wt = NULL;
  size_t wn;
  GLuint wbuf;
  if (wino) {
    wn = (size_t)36 * oc4 * ic4 * 16;
    wbuf = gl_buffer(wn * sizeof(float), NULL);
    GLuint raw = gl_buffer((size_t)s->outc * s->inc * 9 * sizeof(float), s->w);
    GLuint prog = gl_program(SRC_WINO_WEIGHTS, "#define OC %d\n#define IC %d\n#define OC4 %d\n#define IC4 %d\n",
                             s->outc, s->inc, oc4, ic4);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, raw);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, wbuf);
    glUseProgram(prog);
    glDispatchCompute(cdiv(oc4 * ic4 * 16, 64), 1, 1);
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    glDeleteBuffers(1, &raw);   /* GL keeps it alive until the dispatch is done */
  } else {
    wn = (size_t)oc4 * ic4 * 9 * 16;
    wt = xmalloc_c(wn * sizeof(float));
    memset(wt, 0, wn * sizeof(float));
    for (int o = 0; o < s->outc; o++)
      for (int i = 0; i < s->inc; i++)
        for (int tap = 0; tap < 9; tap++)
          wt[((((size_t)(o / 4) * ic4 + i / 4) * 9 + tap) * 4 + i % 4) * 4 + o % 4] = s->w[((size_t)o * s->inc + i) * 9 + tap];
    wbuf = gl_buffer(wn * sizeof(float), wt);
  }
  float *bias = xmalloc_c((size_t)oc4 * 4 * sizeof(float));
  memset(bias, 0, (size_t)oc4 * 4 * sizeof(float));
  memcpy(bias, s->bias, (size_t)s->outc * sizeof(float));
  if (e->nlayers >= MAX_LAYERS) die("too many layers");
  Layer *l = &e->layers[e->nlayers++];
  l->wt = wbuf;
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

static int imin(int a, int b) { return a < b ? a : b; }
static int imax(int a, int b) { return a > b ? a : b; }

static Step *add_step(Esrgan *e, GLuint prog, int kind, int gx, int gy, int gz, double flops) {
  if (e->nsteps >= MAX_STEPS) die("too many steps");
  Step *s = &e->steps[e->nsteps++];
  memset(s, 0, sizeof *s);
  s->prog = prog;
  s->kind = kind;
  s->loc_row0 = -1, s->loc_tta = -1;
  s->groups[0] = (GLuint)gx, s->groups[1] = (GLuint)gy, s->groups[2] = (GLuint)gz;
  e->flops += flops;
  if (e->flops >= FLUSH_FLOPS) s->flush = 1, e->flops = 0;
  return s;
}

static void add_conv(Esrgan *e, const Layer *l, Conv c) {
  int ot = c.ot;
  if (!ot)
    for (ot = OT; c.oc4 % ot;) ot /= 2;
  int act = l->slope ? 2 : !c.linear;
  GLuint prog = gl_program(SRC_CONV,
      "#define IC4 %d\n#define ICO %d\n#define HI %d\n#define WI %d\n#define UP %d\n#define OCO %d\n#define ACT %d\n"
      "#define AS %.9e\n#define R1 %d\n#define R1O 0\n#define R1S %.9e\n#define R2 %d\n#define R2O 0\n#define OUT %d\n"
      "#define PX %d\n#define OT %d\n#define LX %d\n#define LY %d\n%s",
      c.ic4, c.ico, c.h, c.w, c.up2 ? 2 : 1, c.oco, act, c.as != 0 ? (double)c.as : 1.0, c.r1 != 0,
      c.r1s != 0 ? (double)c.r1s : 1.0, c.r2 != 0, c.outmode, PX, ot, LX, LY, c.outmode && e->tta ? e->ttadefs : "");
  /* A conv at 4x resolution over a large tile is too much work for one dispatch (the job timeout below), so it runs in
   * bands of workgroup rows of at most FLUSH_FLOPS each, with a flush between them. */
  int rows = cdiv(c.h, LY);
  double flops = 2.0 * 9 * 16 * c.ic4 * c.oc4 * c.h * c.w;
  int nbands = imin(rows, imax(1, (int)ceil(flops / FLUSH_FLOPS))), band = cdiv(rows, nbands);
  for (int r0 = 0; r0 < rows; r0 += band) {
    int n = imin(band, rows - r0);
    Step *s = add_step(e, prog, c.h > e->bh ? K_CONV_HR : K_CONV, cdiv(cdiv(c.w, PX), LX), n, c.oc4 / ot,
                       flops * n / rows);
    s->buf[0] = c.in, s->buf[1] = l->wt, s->buf[2] = l->bias, s->buf[3] = c.out;
    s->buf[4] = c.r1, s->buf[5] = c.r2, s->buf[6] = l->slope;
    if (c.outmode == 2) s->buf[7] = e->img;
    s->loc_row0 = glGetUniformLocation(prog, "row0");
    s->row0 = r0;
    s->is_output = c.outmode != 0;
    if (s->is_output) {
      s->loc_dst_off = glGetUniformLocation(prog, "dst_off");
      s->loc_valid = glGetUniformLocation(prog, "valid");
      s->loc_dst_w = glGetUniformLocation(prog, "dst_w");
      s->loc_tta = glGetUniformLocation(prog, "tta");
    }
  }
}

static void add_wino_in(Esrgan *e, GLuint in, GLuint vbuf, int h, int w, int ico, int ic4, int vo, int vs) {
  int ntx = cdiv(w, 4), ntiles = ntx * cdiv(h, 4);
  GLuint prog = gl_program(SRC_WINO_IN,
      "#define HI %d\n#define WI %d\n#define ICO %d\n#define VO %d\n#define VS %d\n"
      "#define NTX %d\n#define NTILES %d\n#define LX %d\n",
      h, w, ico, vo, vs, ntx, ntiles, WINO_LX);
  Step *s = add_step(e, prog, K_WINO_IN, cdiv(ntiles, 32), ic4, 1, 0.0);
  s->buf[0] = in, s->buf[3] = vbuf;
}

static void add_wino_conv(Esrgan *e, const Layer *l, GLuint vbuf, GLuint mbuf, int vs, Conv c) {
  int ntx = cdiv(c.w, 4), ntiles = ntx * cdiv(c.h, 4);
  int ot = WINO_OT;
  while (c.oc4 % ot) ot /= 2;
  int pt = ot <= 8 ? 2 : WINO_PT;
  GLuint gprog = gl_program(SRC_WINO_GEMM,
      "#define IC4 %d\n#define OC4 %d\n#define VS %d\n#define NTILES %d\n"
      "#define PT %d\n#define OT %d\n#define LX %d\n",
      c.ic4, c.oc4, vs, ntiles, pt, ot, WINO_LX);
  Step *gs = add_step(e, gprog, K_WINO_GEMM, cdiv(ntiles, WINO_LX * pt), 1, 36 * (c.oc4 / ot),
                      2.0 * 36 * 16 * c.ic4 * c.oc4 * ntiles);
  gs->buf[0] = vbuf, gs->buf[1] = l->wt, gs->buf[3] = mbuf;

  int act = l->slope ? 2 : !c.linear;
  GLuint oprog = gl_program(SRC_WINO_OUT,
      "#define HI %d\n#define WI %d\n#define OC4 %d\n#define OCO %d\n#define NTX %d\n#define NTILES %d\n"
      "#define LX %d\n#define ACT %d\n#define AS %.9e\n#define R1 %d\n#define R1O 0\n#define R1S %.9e\n"
      "#define R2 %d\n#define R2O 0\n",
      c.h, c.w, c.oc4, c.oco, ntx, ntiles, WINO_LX, act, c.as != 0 ? (double)c.as : 1.0,
      c.r1 != 0, c.r1s != 0 ? (double)c.r1s : 1.0, c.r2 != 0);
  Step *os = add_step(e, oprog, K_WINO_OUT, cdiv(ntiles, 32), c.oc4, 1, 0.0);
  os->buf[0] = mbuf, os->buf[2] = l->bias, os->buf[3] = c.out;
  os->buf[4] = c.r1, os->buf[5] = c.r2, os->buf[6] = l->slope;
}

static GLuint act_buffer(Esrgan *e, size_t bytes) {
  if (e->reuse) return e->act[e->reuse++ - 1];   /* the transposed shape: same buffers, same order */
  if (e->nact >= MAX_BUFS) die("too many buffers");
  return e->act[e->nact++] = gl_buffer(bytes, NULL);
}

static void build_rrdb(Esrgan *e) {
  int h = e->bh, w = e->bw;
  size_t n = (size_t)h * w * 16;   /* one vec4 plane */
  size_t ntiles = (size_t)cdiv(w, 4) * cdiv(h, 4);
  GLuint F = act_buffer(e, 16 * n), T = act_buffer(e, 16 * n), x, y, z;
  x = act_buffer(e, 48 * n), y = act_buffer(e, 48 * n), z = act_buffer(e, 48 * n);
  GLuint V = act_buffer(e, (size_t)36 * 48 * ntiles * 16);
  GLuint M = act_buffer(e, (size_t)36 * 16 * ntiles * 16);
  const Layer *l = e->layers;
  add_conv(e, l, CONV(.in = e->img, .out = F, .h = h, .w = w, .ic4 = 1, .oc4 = 16, .linear = 1));
  add_conv(e, l, CONV(.in = e->img, .out = x, .h = h, .w = w, .ic4 = 1, .oc4 = 16, .linear = 1));
  l++;
  for (int b = 0; b < e->m.blocks; b++) {
    /* rdb1: x -> y, rdb2: y -> z, rdb3: z -> y (+ RRDB residual from x); the next RRDB reads y */
    GLuint io[3][2] = {{x, y}, {y, z}, {z, y}};
    for (int k = 0; k < 3; k++) {
      GLuint src = io[k][0], dst = io[k][1];
      add_wino_in(e, src, V, h, w, 0, 16, 0, 48);
      for (int c = 0; c < 4; c++) {
        if (c > 0) add_wino_in(e, src, V, h, w, 16 + 8 * (c - 1), 8, 16 + 8 * (c - 1), 48);
        add_wino_conv(e, l++, V, M, 48,
                      CONV(.out = src, .h = h, .w = w, .ic4 = 16 + 8 * c, .oc4 = 8, .oco = 16 + 8 * c));
      }
      add_wino_in(e, src, V, h, w, 40, 8, 40, 48);
      if (k < 2)
        add_wino_conv(e, l++, V, M, 48,
                      CONV(.out = dst, .h = h, .w = w, .ic4 = 48, .oc4 = 16, .linear = 1, .as = 0.2f, .r1 = src));
      else
        add_wino_conv(e, l++, V, M, 48,
                      CONV(.out = dst, .h = h, .w = w, .ic4 = 48, .oc4 = 16, .linear = 1, .as = 0.04f, .r1 = src,
                           .r1s = 0.2f, .r2 = x));
    }
    GLuint t = x; x = y; y = t;
  }
  add_wino_in(e, x, V, h, w, 0, 16, 0, 48);
  add_wino_conv(e, l++, V, M, 48, CONV(.out = T, .h = h, .w = w, .ic4 = 16, .oc4 = 16, .linear = 1, .r1 = F));
  GLuint U2 = act_buffer(e, 4 * 16 * n), U4a = act_buffer(e, 16 * 16 * n), U4b = act_buffer(e, 16 * 16 * n);
  add_conv(e, l++, CONV(.in = T, .out = U2, .h = 2 * h, .w = 2 * w, .ic4 = 16, .oc4 = 16, .up2 = 1));
  add_conv(e, l++, CONV(.in = U2, .out = U4a, .h = 4 * h, .w = 4 * w, .ic4 = 16, .oc4 = 16, .up2 = 1));
  add_conv(e, l++, CONV(.in = U4a, .out = U4b, .h = 4 * h, .w = 4 * w, .ic4 = 16, .oc4 = 16));
  add_conv(e, l++, CONV(.in = U4b, .h = 4 * h, .w = 4 * w, .ic4 = 16, .oc4 = 1, .linear = 1, .outmode = 1));
}

static void build_srvgg(Esrgan *e) {
  int h = e->bh, w = e->bw;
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
  for (int i = 0; i < e->nsteps; i++)
    if (e->steps[i].query) glDeleteQueries(1, &e->steps[i].query);
  glDeleteBuffers(e->nact, e->act);
  glDeleteBuffers(1, &e->img);
  if (e->acc) glDeleteBuffers(1, &e->acc), e->acc = 0;
  gl_programs_clear();
  e->nact = e->nsteps = 0;
  e->nh = e->nw = 0;
  e->flops = 0;
}

static void build_net(Esrgan *e, int h, int w) {
  free_net(e);
  e->nh = h, e->nw = w;
  e->img = gl_buffer((size_t)h * w * 16, NULL);
  int shapes = e->tta && h != w ? 2 : 1;
  if (e->tta) {
    e->acc = gl_buffer((size_t)SCALE * SCALE * h * w * 16, NULL);
    snprintf(e->ttadefs, sizeof e->ttadefs, "#define TTA 1\n#define CWO %d\n#define CHO %d\n", SCALE * w, SCALE * h);
    e->store = gl_program(SRC_TTA_STORE, "#define CWO %d\n", SCALE * w);
  }
  for (int sh = 0; sh < shapes; sh++) {
    e->bh = sh ? w : h, e->bw = sh ? h : w;
    e->from[sh] = e->nsteps;
    e->unpack[sh] = e->tta ? gl_program(SRC_UNPACK, "#define W %d\n#define H %d\n#define TTA 1\n#define CW %d\n#define CH %d\n",
                                        e->bw, e->bh, w, h)
                           : gl_program(SRC_UNPACK, "#define W %d\n#define H %d\n", w, h);
    e->reuse = sh;   /* 1: hand out act[0], act[1], ... again */
    if (e->m.blocks) build_rrdb(e);
    else build_srvgg(e);
    e->reuse = 0;
    e->to[sh] = e->nsteps;
  }
  if (shapes == 1) e->from[1] = e->from[0], e->to[1] = e->to[0], e->unpack[1] = e->unpack[0];
}

/* ------------------------------------------------------------------ API */

static Esrgan *create(const char *model_dir, const char *name, int tile, int tta) {
  Esrgan *e = xmalloc_c(sizeof *e);
  memset(e, 0, sizeof *e);
  e->tta = tta;
  model_load(&e->m, model_dir, name, tile);
  for (int i = 0; i < e->m.n; i++) {
    int wino = e->m.blocks && i >= 1 && i <= 15 * e->m.blocks + 1;
    upload(e, &e->m.layers[i], wino);
  }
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

static void run_steps(Esrgan *e, int from, int to, int wx, int wy, const int valid[4], int tta) {
  for (int i = from; i < to; i++) {
    Step *s = &e->steps[i];
    if (e->profiling) {
      if (!s->query) glGenQueries(1, &s->query);
      glBeginQuery(GL_TIME_ELAPSED, s->query);
    }
    for (int b = 0; b < 8; b++)
      if (s->buf[b]) glBindBufferBase(GL_SHADER_STORAGE_BUFFER, b, s->buf[b]);
    glUseProgram(s->prog);
    if (s->loc_row0 >= 0) glUniform1i(s->loc_row0, s->row0);
    if (s->is_output) {
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, e->tta ? e->acc : e->out);
      glUniform2i(s->loc_dst_off, SCALE * wx, SCALE * wy);
      glUniform4i(s->loc_valid, valid[0], valid[1], valid[2], valid[3]);
      glUniform1i(s->loc_dst_w, SCALE * e->w);
      if (s->loc_tta >= 0) glUniform1i(s->loc_tta, tta);
    }
    glDispatchCompute(s->groups[0], s->groups[1], s->groups[2]);
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    if (e->profiling) glEndQuery(GL_TIME_ELAPSED);
    /* Mesa queues dispatches into one submission until a sync point, and the kernel kills a submission that runs longer
     * than its job timeout (amdgpu: 2 s), so long runs are split by flushing. */
    if (s->flush) glFlush();
  }
  glFinish();
  if (e->profiling)
    for (int i = from; i < to; i++) {
      GLuint64 ns;
      glGetQueryObjectui64v(e->steps[i].query, GL_QUERY_RESULT, &ns);
      e->kind_ms[e->steps[i].kind] += (double)ns / 1e6;
      if ((double)ns / 1e6 > e->max_ms) e->max_ms = (double)ns / 1e6;
    }
}

static void run_tile(Esrgan *e, int wx, int wy, const int valid[4]) {
  for (int v = 0; v < (e->tta ? 8 : 1); v++) {   /* TTA: v = the variant's tta bits 0-2 */
    int sh = v & 4 ? 1 : 0, tta = v | (v == 0) << 4;
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, e->raw_in);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, e->img);
    glUseProgram(e->unpack[sh]);
    glUniform2i(glGetUniformLocation(e->unpack[sh], "off"), wx, wy);
    glUniform1i(glGetUniformLocation(e->unpack[sh], "iw"), e->w);
    if (e->tta) glUniform1i(glGetUniformLocation(e->unpack[sh], "tta"), tta);
    glDispatchCompute(cdiv(sh ? e->nh : e->nw, 8), cdiv(sh ? e->nw : e->nh, 8), 1);
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    run_steps(e, e->from[sh], e->to[sh], wx, wy, valid, tta);
  }
  if (e->tta) {
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, e->acc);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, e->out);
    glUseProgram(e->store);
    glUniform2i(glGetUniformLocation(e->store, "dst_off"), SCALE * wx, SCALE * wy);
    glUniform4i(glGetUniformLocation(e->store, "valid"), valid[0], valid[1], valid[2], valid[3]);
    glUniform1i(glGetUniformLocation(e->store, "dst_w"), SCALE * e->w);
    glDispatchCompute(cdiv(SCALE * e->nw, 8), cdiv(SCALE * e->nh, 8), 1);
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
  }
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

static void profile(Esrgan *e) { e->profiling = 1; }

static void print_profile(const Esrgan *e) {
  double total = 0;
  for (int k = 0; k < NKINDS; k++) total += e->kind_ms[k];
  if (total <= 0) return;
  fprintf(stderr, "GPU time:\n");
  for (int k = 0; k < NKINDS; k++)
    if (e->kind_ms[k] > 0)
      fprintf(stderr, "  %-20s %9.1f ms  %3.0f%%\n", kind_name[k], e->kind_ms[k], 100 * e->kind_ms[k] / total);
  fprintf(stderr, "  %-20s %9.1f ms\n", "total", total);
  fprintf(stderr, "  %-20s %9.1f ms\n", "longest dispatch", e->max_ms);
}

const EsrganBackend esrgan_gl = {gl_init, create, destroy, device, upscale, profile, print_profile};
