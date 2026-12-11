/* RIFE v4.6 on OpenGL 4.3 compute shaders: the GL backend of rife.h. The GLSL lives in shaders/ (embedded at build
 * time as shaders.h). */
#include <errno.h>
#include <math.h>

#include "common.h"
#include "glctx.h"
#include "rife.h"
#include "shaders.h"

/* ------------------------------------------------------------------ weights */

/* The network is fixed, so the layer shapes are hardcoded and flownet.bin is read in export order (the same way
 * cpu.c does): 4 IFBlocks x (2 stride-2 convs, 8 residual convs, 1 deconv). Each layer is an fp16 tag, the weights as
 * halves (padded to 4 bytes) and an fp32 bias. */
typedef struct {
  int outc, inc, k;
  float *w, *b;
} Layer;

enum { N_BLOCKS = 4, BLOCK_LAYERS = 11, N_LAYERS = N_BLOCKS * BLOCK_LAYERS };
static const int BLOCK_C[N_BLOCKS] = {192, 128, 96, 64};   /* IFBlock width */
static const int BLOCK_CIN[N_BLOCKS] = {7, 12, 12, 12};    /* input channels */
static const int SCALES[N_BLOCKS] = {8, 4, 2, 1};          /* input downscale (x2 in UHD mode) */

static void read_layer(FILE *f, const char *path, Layer *l, int outc, int inc, int k) {
  size_t n = (size_t)outc * inc * k * k, hbytes = (n * 2 + 3) / 4 * 4;
  uint16_t *h = malloc(hbytes);
  l->outc = outc, l->inc = inc, l->k = k;
  l->w = malloc(n * sizeof(float)), l->b = malloc((size_t)outc * sizeof(float));
  if (!h || !l->w || !l->b) die("out of memory");
  uint32_t tag = 0;
  if (fread(&tag, 4, 1, f) != 1 || tag != 0x01306B47u || fread(h, 1, hbytes, f) != hbytes ||
      fread(l->b, sizeof(float), (size_t)outc, f) != (size_t)outc)
    die("%s: truncated weights (is this a RIFE v4.6 flownet.bin?)", path);
  for (size_t i = 0; i < n; i++) l->w[i] = half_to_float(h[i]);
  free(h);
}

static void load_model(const char *dir, Layer *L) {
  char path[1024];
  snprintf(path, sizeof path, "%s/flownet.bin", dir);
  FILE *f = fopen(path, "rb");
  if (!f) die("cannot open %s: %s (./fetch_models.sh downloads the models)", path, strerror(errno));
  for (int bi = 0; bi < N_BLOCKS; bi++) {
    Layer *B = &L[bi * BLOCK_LAYERS];
    int c = BLOCK_C[bi];
    read_layer(f, path, &B[0], c / 2, BLOCK_CIN[bi], 3);
    read_layer(f, path, &B[1], c, c / 2, 3);
    for (int i = 0; i < 8; i++) read_layer(f, path, &B[2 + i], c, c, 3);
    read_layer(f, path, &B[10], 24, c, 4);   /* deconv: 6 channels x PixelShuffle(2) */
  }
  if (fgetc(f) != EOF) die("%s: unexpected trailing data (is this a RIFE v4.6 flownet.bin?)", path);
  fclose(f);
}

/* ------------------------------------------------------------------ pipeline state */

typedef struct {
  GLuint prog;
  GLuint buf[4]; /* SSBO bound at binding 0..3 (0 = leave as is) */
  GLuint groups[3];
  GLint timestep_loc; /* -1 if the shader has no timestep uniform */
  GLint tta_loc;      /* -1 if the shader has no tta uniform */
  int block;          /* IFBlock index and stage name, for the profile */
  const char *name;
  GLuint query;       /* timer query, created by the first rife_time_ms() */
  int flush;          /* submit the work queued so far after this step */
  double ms;          /* GPU time summed over the rife_time_ms() calls */
} Step;

#define MAX_STEPS 512
#define FLUSH_FLOPS 100e9   /* submit roughly every 0.1 s of GPU work on a 1 TFLOP/s iGPU */

struct Rife {
  int h, w, H, W; /* image and padded size */
  size_t nbytes;
  GLuint img[3], out, raw_in, raw_out, res; /* img[]: 2 live frames + 1 spare, rotated by push(); res: block outputs */
  int prev, last, count;
  Step steps[MAX_STEPS];
  int nsteps;
  GLuint unpack, pack;
  int block;  /* IFBlock being built (-1: none), stamped on each added step */
  int timed;  /* number of rife_time_ms() calls */
  double flops;  /* work queued since the last flush, while building */
  /* TTA: nspatial (1 or 8) orientations x ntemporal (1 or 2) frame orders. The steps of block b for a variant of shape
   * s (0: as is, 1: transposed) are from[s][b] .. to[s][b] - 1; the final step is the last one. */
  int nspatial, ntemporal, from[2][N_BLOCKS], to[2][N_BLOCKS];
  /* while building: the model, and its weights on the GPU, made once for both shapes */
  const Layer *L;
  GLuint wbuf[N_LAYERS], bbuf[N_LAYERS];
};

static Step *add_step(Rife *r, const char *name, GLuint prog, unsigned gx, unsigned gy, unsigned gz, double flops) {
  if (r->nsteps >= MAX_STEPS) die("too many steps");
  Step *s = &r->steps[r->nsteps++];
  memset(s, 0, sizeof *s);
  s->prog = prog, s->groups[0] = gx, s->groups[1] = gy, s->groups[2] = gz;
  s->block = r->block, s->name = name;
  s->timestep_loc = glGetUniformLocation(prog, "timestep");
  s->tta_loc = glGetUniformLocation(prog, "tta");
  r->flops += flops;
  if (r->flops >= FLUSH_FLOPS) s->flush = 1, r->flops = 0;
  return s;
}

/* wt[oc4][ic4][tap] = mat4, column i = input channel, row j = output channel (std430: column major). */
static float *pack_conv(const Layer *l, int ic_pad) {
  int oc4 = l->outc / 4, ic4 = ic_pad / 4;
  float *wt = calloc((size_t)oc4 * ic4 * 9 * 16, sizeof(float));
  for (int og = 0; og < oc4; og++)
    for (int k = 0; k < ic4; k++)
      for (int tap = 0; tap < 9; tap++)
        for (int i = 0; i < 4; i++)
          for (int j = 0; j < 4; j++) {
            int ic = k * 4 + i;
            if (ic < l->inc) wt[((((size_t)og * ic4 + k) * 9 + tap) * 4 + i) * 4 + j] = l->w[(((size_t)(og * 4 + j) * l->inc + ic) * 9) + tap];
          }
  return wt;
}

/* wt[ky][kx][ic4][oc] = vec4 over 4 input channels. */
static float *pack_deconv(const Layer *l) {
  int ic4 = l->inc / 4;
  float *wt = malloc((size_t)16 * ic4 * l->outc * 4 * sizeof(float));
  for (int ky = 0; ky < 4; ky++)
    for (int kx = 0; kx < 4; kx++)
      for (int k = 0; k < ic4; k++)
        for (int oc = 0; oc < l->outc; oc++)
          for (int i = 0; i < 4; i++)
            wt[((((size_t)ky * 4 + kx) * ic4 + k) * l->outc + oc) * 4 + i] =
                l->w[(((size_t)oc * l->inc + k * 4 + i) * 4 + ky) * 4 + kx];
  return wt;
}

/* ------------------------------------------------------------------ pipeline construction */

/* conv tiling: pixels per thread, output channel groups per workgroup (stride 1, stride 2), local size (16x4 or 8x8,
 * whichever wastes fewer threads on the edges: block 0 is only 40x23 at 720p) */
enum { PX = 1, OT = 4, OT_S2 = 8 };

static void add_conv(Rife *r, const char *name, GLuint in, const Layer *l, GLuint out, int ic4, int stride, int resid, int hi, int wi, int ho, int wo) {
  int oc4 = l->outc / 4, ot = stride == 2 ? OT_S2 : OT;
  int LX = 16, LY = 4;
  if (cdiv(wo, 8) * 8 * cdiv(ho, 8) * 8 < cdiv(wo, 16) * 16 * cdiv(ho, 4) * 4) LX = 8, LY = 8;
  while (oc4 % ot) ot /= 2;
  int li = (int)(l - r->L);
  if (!r->wbuf[li]) {
    float *wt = pack_conv(l, ic4 * 4);
    r->wbuf[li] = gl_buffer((size_t)oc4 * ic4 * 9 * 64, wt), r->bbuf[li] = gl_buffer(l->outc * 4, l->b);
    free(wt);
  }
  GLuint wbuf = r->wbuf[li], bbuf = r->bbuf[li];
  GLuint prog = gl_program(SRC_CONV, "#define IC4 %d\n#define S %d\n#define RESID %d\n#define HI %d\n#define WI %d\n"
                           "#define HO %d\n#define WO %d\n#define PX %d\n#define OT %d\n#define LX %d\n#define LY %d\n",
                           ic4, stride, resid, hi, wi, ho, wo, PX, ot, LX, LY);
  Step *s = add_step(r, name, prog, cdiv(cdiv(wo, PX), LX), cdiv(ho, LY), oc4 / ot, 2.0 * 9 * 16 * ic4 * oc4 * ho * wo);
  s->buf[0] = in, s->buf[1] = wbuf, s->buf[2] = bbuf, s->buf[3] = out;
}

/* A residual conv (3x3, stride 1, c -> c, + input, LeakyReLU) as Winograd F(4x4, 3x3): input transform into V, a
 * batched GEMM over the 36 transformed positions into M, output transform with bias, residual and activation. The
 * weights are transformed on the GPU. */
enum { WINO_LX = 64, WINO_OT = 16 };

static void add_wino_res(Rife *r, GLuint in, const Layer *l, GLuint out, int c4, int h, int w, GLuint V, GLuint M) {
  int ntx = cdiv(w, 4), ntiles = ntx * cdiv(h, 4), li = (int)(l - r->L);
  if (!r->wbuf[li]) {
    r->wbuf[li] = gl_buffer((size_t)36 * c4 * c4 * 64, NULL);
    GLuint raw = gl_buffer((size_t)l->outc * l->inc * 9 * sizeof(float), l->w);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, raw);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, r->wbuf[li]);
    glUseProgram(gl_program(SRC_WINO_WEIGHTS, "#define OC %d\n#define IC %d\n#define OC4 %d\n#define IC4 %d\n",
                            l->outc, l->inc, c4, c4));
    glDispatchCompute(cdiv(c4 * c4 * 16, 64), 1, 1);
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    glDeleteBuffers(1, &raw);
    r->bbuf[li] = gl_buffer(l->outc * 4, l->b);
  }
  GLuint wbuf = r->wbuf[li], bbuf = r->bbuf[li];

  GLuint iprog = gl_program(SRC_WINO_IN, "#define HI %d\n#define WI %d\n#define ICO 0\n#define VO 0\n#define VS %d\n"
                            "#define NTX %d\n#define NTILES %d\n", h, w, c4, ntx, ntiles);
  Step *s = add_step(r, "res x8", iprog, cdiv(ntiles, 32), c4, 1, 0.0);
  s->buf[0] = in, s->buf[3] = V;
  int ot = WINO_OT;
  while (c4 % ot) ot /= 2;
  GLuint gprog = gl_program(SRC_WINO_GEMM, "#define IC4 %d\n#define OC4 %d\n#define VS %d\n#define NTILES %d\n"
                            "#define PT 1\n#define OT %d\n#define LX %d\n", c4, c4, c4, ntiles, ot, WINO_LX);
  s = add_step(r, "res x8", gprog, cdiv(ntiles, WINO_LX), 1, 36 * (c4 / ot), 2.0 * 36 * 16 * c4 * c4 * ntiles);
  s->buf[0] = V, s->buf[1] = wbuf, s->buf[3] = M;
  GLuint oprog = gl_program(SRC_WINO_OUT, "#define HI %d\n#define WI %d\n#define OC4 %d\n#define NTX %d\n"
                            "#define NTILES %d\n", h, w, c4, ntx, ntiles);
  s = add_step(r, "res x8", oprog, cdiv(ntiles, 32), c4, 1, 0.0);
  s->buf[0] = M, s->buf[1] = in, s->buf[2] = bbuf, s->buf[3] = out;
}

/* Buffers an IFBlock works in, shared by both TTA shapes (a transposed variant needs the same sizes). */
typedef struct {
  GLuint xin, conv[2], pp1, V, M;
} BlockBufs;

/* The steps of IFBlock bi for a frame of H x W (transposed: the canonical frame is W x H), writing its output to the
 * block's region of r->res, in the canonical orientation. */
static void build_block(Rife *r, int bi, int H, int W, int down, int transposed, const char *blocks, BlockBufs *bb) {
  const Layer *B = &r->L[bi * BLOCK_LAYERS];
  int tta = r->nspatial * r->ntemporal > 1, CH = transposed ? W : H, CW = transposed ? H : W;
  r->block = bi;
  int s = SCALES[bi] * down, first = bi == 0, hs = H / s, ws = W / s, cin4 = first ? 2 : 3;
  if (!bb->xin) bb->xin = gl_buffer((size_t)cin4 * hs * ws * 16, NULL);
  char ttadefs[128] = "";
  if (tta) snprintf(ttadefs, sizeof ttadefs, "#define TTA 1\n#define CW %d\n#define CH %d\n", CW, CH);
  GLuint prep = gl_program(SRC_PREP, "#define W %d\n#define H %d\n#define S %d\n#define FIRST %d\n#define WO %d\n#define HO %d\n"
                           "#define NB %d\n%s%s", W, H, s, first, ws, hs, bi, blocks, ttadefs);
  add_step(r, "prep", prep, cdiv(ws, 8), cdiv(hs, 8), 1, 0.0)->buf[3] = bb->xin;

  GLuint cur = bb->xin;
  int ch = hs, cw = ws, c4 = cin4;
  for (int li = 0; li < 2; li++) { /* conv0: two stride-2 convs */
    int oc4 = B[li].outc / 4, oh = ch / 2, ow = cw / 2;
    if (!bb->conv[li]) bb->conv[li] = gl_buffer((size_t)oc4 * oh * ow * 16, NULL);
    add_conv(r, li ? "conv0b" : "conv0a", cur, &B[li], bb->conv[li], c4, 2, 0, ch, cw, oh, ow);
    cur = bb->conv[li], ch = oh, cw = ow, c4 = oc4;
  }
  if (!bb->pp1) bb->pp1 = gl_buffer((size_t)c4 * ch * cw * 16, NULL);
  GLuint pp[2] = {cur, bb->pp1};
  /* Winograd pays off from 96 channels (blocks 0-2); at 64 (block 3) its transforms cost more than they save, and
   * below 16 tiles (tiny frames) there is too little work to fill the GPU */
  int wino = c4 >= 24 && cdiv(cw, 4) * cdiv(ch, 4) >= 16;
  if (wino && !bb->V) {
    size_t nt = (size_t)cdiv(cw, 4) * cdiv(ch, 4);
    bb->V = gl_buffer(36 * c4 * nt * 16, NULL), bb->M = gl_buffer(36 * c4 * nt * 16, NULL);
  }
  for (int k = 0; k < 8; k++) /* residual convs ping-pong; 8 is even so the result lands back in pp[0] */
    if (wino) add_wino_res(r, pp[k % 2], &B[2 + k], pp[(k + 1) % 2], c4, ch, cw, bb->V, bb->M);
    else add_conv(r, "res x8", pp[k % 2], &B[2 + k], pp[(k + 1) % 2], c4, 1, 1, ch, cw, ch, cw);

  /* deconv + PixelShuffle -> (flow4, mask) at block input resolution */
  int dl = bi * BLOCK_LAYERS + 10, ro = 0;
  for (int i = 0; i < bi; i++) ro += 2 * (H / (SCALES[i] * down)) * (W / (SCALES[i] * down));
  if (!r->wbuf[dl]) {
    float *dwt = pack_deconv(&B[10]);
    r->wbuf[dl] = gl_buffer((size_t)16 * c4 * B[10].outc * 16, dwt), r->bbuf[dl] = gl_buffer(B[10].outc * 4, B[10].b);
    free(dwt);
  }
  if (tta) snprintf(ttadefs, sizeof ttadefs, "#define TTA 1\n#define CWO %d\n#define CHO %d\n#define TTA_W %.9g\n",
                    CW / s, CH / s, 1.0 / (r->nspatial * r->ntemporal));
  GLuint dprog = gl_program(SRC_DECONV, "#define NO_FRAMES 1\n#define IC4 %d\n#define HI %d\n#define WI %d\n#define HO %d\n"
                            "#define WO %d\n#define OO %d\n%s", c4, ch, cw, hs, ws, ro, ttadefs);
  Step *ds = add_step(r, "deconv", dprog, cdiv(cw, 8), cdiv(ch, 8), 2,   /* z: output row parity */
                      2.0 * 16 * 4 * c4 * 20 * ch * cw);
  ds->buf[0] = pp[0], ds->buf[1] = r->wbuf[dl], ds->buf[2] = r->bbuf[dl], ds->buf[3] = r->res;
}

static Rife *create(int h, int w, const char *model_dir, int uhd, int tta) {
  Rife *r = calloc(1, sizeof *r);
  if (!r) die("out of memory");
  int down = uhd ? 2 : 1, pad = 32 * down;   /* block 0 runs at 1/(8 * down), then two stride-2 convs */
  r->h = h, r->w = w, r->H = cdiv(h, pad) * pad, r->W = cdiv(w, pad) * pad;
  r->nspatial = tta & RIFE_TTA_SPATIAL ? 8 : 1, r->ntemporal = tta & RIFE_TTA_TEMPORAL ? 2 : 1;
  int H = r->H, W = r->W;
  Layer *L = calloc(N_LAYERS, sizeof(Layer));
  if (!L) die("out of memory");
  load_model(model_dir, L);
  r->L = L;

  for (int i = 0; i < 3; i++) r->img[i] = gl_buffer((size_t)H * W * 4, NULL);
  r->out = gl_buffer((size_t)H * W * 4, NULL);
  r->nbytes = (size_t)h * w * 3;
  r->raw_in = gl_buffer(cdiv((int)r->nbytes, 4) * 4, NULL);
  r->raw_out = gl_buffer((size_t)cdiv(h * w, 4) * 12, NULL);
  r->unpack = gl_program(SRC_UNPACK, "#define W %d\n#define H %d\n#define IW %d\n#define IH %d\n", W, H, w, h);
  r->pack = gl_program(SRC_PACK, "#define W %d\n#define H %d\n#define IW %d\n#define IH %d\n", W, H, w, h);
  r->prev = 0, r->last = 1;
  /* the block outputs, one after another (see shaders/common.glsl), and their layout as defines for prep and final */
  int ro[N_BLOCKS + 1] = {0};
  for (int bi = 0; bi < N_BLOCKS; bi++) ro[bi + 1] = ro[bi] + 2 * (H / (SCALES[bi] * down)) * (W / (SCALES[bi] * down));
  r->res = gl_buffer((size_t)ro[N_BLOCKS] * 16, NULL);
  char blocks[256];
  snprintf(blocks, sizeof blocks, "#define S0 %d\n#define S1 %d\n#define S2 %d\n#define S3 %d\n"
           "#define RO0 %d\n#define RO1 %d\n#define RO2 %d\n#define RO3 %d\n",
           SCALES[0] * down, SCALES[1] * down, SCALES[2] * down, SCALES[3] * down, ro[0], ro[1], ro[2], ro[3]);

  /* the transposed TTA variants need their own steps unless the frame is square */
  int shapes = r->nspatial > 1 && H != W ? 2 : 1;
  for (int bi = 0; bi < N_BLOCKS; bi++) {
    BlockBufs bb = {0};
    for (int sh = 0; sh < shapes; sh++) {
      r->from[sh][bi] = r->nsteps;
      build_block(r, bi, sh ? W : H, sh ? H : W, down, sh, blocks, &bb);
      r->to[sh][bi] = r->nsteps;
    }
    if (shapes == 1) r->from[1][bi] = r->from[0][bi], r->to[1][bi] = r->to[0][bi];
  }
  r->block = -1;
  GLuint fprog = gl_program(SRC_FINAL, "#define W %d\n#define H %d\n%s", W, H, blocks);
  add_step(r, "final", fprog, cdiv(W, 8), cdiv(H, 8), 1, 0.0)->buf[3] = r->out;

  for (int i = 0; i < N_LAYERS; i++) free(L[i].w), free(L[i].b);
  free(L);
  r->L = NULL;
  return r;
}

static void destroy(Rife *r) {
  free(r);
  gl_shutdown();   /* the GL buffers and programs go away with the context */
}

static const char *name(const Rife *r) {
  (void)r;
  return (const char *)glGetString(GL_RENDERER);
}

/* ------------------------------------------------------------------ runtime */

/* Upload the next frame (tight RGB24). Interpolation runs between the last two pushed frames. */
static void push(Rife *r, const uint8_t *rgb) {
  int dst = 3 - r->prev - r->last; /* the spare slot becomes the newest frame */
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, r->raw_in);
  glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, (GLsizeiptr)r->nbytes, rgb);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, r->raw_in);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, r->img[dst]);
  glUseProgram(r->unpack);
  glDispatchCompute(cdiv(r->W, 8), cdiv(r->H, 8), 1);
  glMemoryBarrier(GL_ALL_BARRIER_BITS);
  r->prev = r->last, r->last = dst;
  r->count++;
}

static void run_steps(Rife *r, int from, int to, float timestep, int tta, int timed) {
  for (int i = from; i < to; i++) {
    Step *s = &r->steps[i];
    for (int b = 0; b < 4; b++)
      if (s->buf[b]) glBindBufferBase(GL_SHADER_STORAGE_BUFFER, b, s->buf[b]);
    glUseProgram(s->prog);
    if (s->timestep_loc >= 0) glUniform1f(s->timestep_loc, timestep);
    if (s->tta_loc >= 0) glUniform1i(s->tta_loc, tta);
    if (timed) {
      if (!s->query) glGenQueries(1, &s->query);
      glBeginQuery(GL_TIME_ELAPSED, s->query);
    }
    glDispatchCompute(s->groups[0], s->groups[1], s->groups[2]);
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    if (timed) glEndQuery(GL_TIME_ELAPSED);
    /* Mesa queues dispatches into one submission until a sync point, and the kernel kills a submission that runs longer
     * than its job timeout (amdgpu: 2 s): a 4K frame is about 1 s on an iGPU, so long runs are split by flushing. */
    if (s->flush) glFlush();
  }
}

static void bind_frames(Rife *r, int swapped) {
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, r->img[swapped ? r->last : r->prev]);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, r->img[swapped ? r->prev : r->last]);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6, r->res);
}

static void rife_run(Rife *r, float timestep, int timed) {
  int nv = r->nspatial * r->ntemporal;
  if (nv == 1) {
    bind_frames(r, 0);
    run_steps(r, 0, r->nsteps, timestep, 0, timed);
    return;
  }
  /* TTA: each block runs for every variant before the next block starts, adding into the canonical flow (deconv) */
  for (int bi = 0; bi < N_BLOCKS; bi++)
    for (int v = 0; v < nv; v++) {
      int t = v % r->nspatial, swapped = v / r->nspatial, sh = t & 4 ? 1 : 0;
      bind_frames(r, swapped);
      run_steps(r, r->from[sh][bi], r->to[sh][bi], swapped ? 1.0f - timestep : timestep,
                t | swapped << 3 | (v == 0) << 4, 0);
      glFlush();   /* the steps' flush points assume one pass over them */
    }
  bind_frames(r, 0);
  run_steps(r, r->nsteps - 1, r->nsteps, timestep, 0, 0);
}

/* Interpolated frame between the last two pushed frames, as tight RGB24. */
static void interpolate(Rife *r, float timestep, uint8_t *rgb_out) {
  if (r->count < 2) die("push two frames first");
  rife_run(r, timestep, 0);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, r->out);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, r->raw_out);
  glUseProgram(r->pack);
  int groups = cdiv(cdiv(r->h * r->w, 4), 64);
  glDispatchCompute(groups < 1024 ? groups : 1024, cdiv(groups, 1024), 1);
  glMemoryBarrier(GL_ALL_BARRIER_BITS);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, r->raw_out);
  glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, (GLsizeiptr)r->nbytes, rgb_out);
}

/* GPU time of one interpolation between the last two pushed frames: one timer query per step, read back after the
 * last dispatch so that reading them does not stall the pipeline. */
static double time_ms(Rife *r, float timestep) {
  if (r->count < 2) die("push two frames first");
  if (r->nspatial * r->ntemporal > 1) {   /* TTA runs steps more than once: no per-step queries, wall time */
    glFinish();
    double t0 = now_s();
    rife_run(r, timestep, 0);
    glFinish();
    return (now_s() - t0) * 1e3;
  }
  rife_run(r, timestep, 1);
  double total = 0;
  for (int i = 0; i < r->nsteps; i++) {
    GLuint64 ns;
    glGetQueryObjectui64v(r->steps[i].query, GL_QUERY_RESULT, &ns);
    r->steps[i].ms += (double)ns / 1e6;
    total += (double)ns / 1e6;
  }
  r->timed++;
  return total;
}

static void print_profile(const Rife *r) {
  if (r->nspatial * r->ntemporal > 1) { printf("  (no per-stage profile with TTA)\n"); return; }
  for (int i = 0; i < r->nsteps && r->timed;) {
    const Step *s = &r->steps[i];
    double ms = 0;
    for (; i < r->nsteps && r->steps[i].block == s->block && r->steps[i].name == s->name; i++) ms += r->steps[i].ms;
    if (s->block >= 0) printf("  b%d %-8s %7.2f ms\n", s->block, s->name, ms / r->timed);
    else printf("  %-11s %7.2f ms\n", s->name, ms / r->timed);
  }
}

const RifeBackend rife_gl = {gl_init, create, destroy, name, push, interpolate, time_ms, print_profile};
