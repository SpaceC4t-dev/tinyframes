/* A stand-in for both backends: no model, no GPU, and the "interpolated" frame is the linear blend of the two pushed
 * frames at the requested timestep, so the output of the command line tool can be predicted exactly. */
#include "common.h"
#include "rife.h"

struct Rife {
  int count;
  size_t nbytes;
  uint8_t *prev, *last;
};

static const char *init(int gpu_id) { return gpu_id > 0 ? "no such GPU id" : NULL; }

static Rife *create(int h, int w, const char *model_dir, int uhd, int tta) {
  (void)model_dir; (void)uhd; (void)tta;
  Rife *r = xmalloc_c(sizeof *r);
  r->count = 0;
  r->nbytes = (size_t)h * w * 3;
  r->prev = xmalloc_c(r->nbytes), r->last = xmalloc_c(r->nbytes);
  return r;
}

static void destroy(Rife *r) { free(r->prev); free(r->last); free(r); }
static const char *name(const Rife *r) { (void)r; return "fake"; }

static void push(Rife *r, const uint8_t *rgb) {
  uint8_t *t = r->prev; r->prev = r->last; r->last = t;   /* the older slot becomes the newest frame */
  memcpy(r->last, rgb, r->nbytes);
  r->count++;
}

/* prev * (1 - t) + last * t, rounded. At t = 0.5 this is (a + b + 1) / 2. */
static void interpolate(Rife *r, float timestep, uint8_t *out) {
  if (r->count < 2) die("push two frames first");
  double t = (double)timestep;
  for (size_t i = 0; i < r->nbytes; i++) out[i] = (uint8_t)((double)r->prev[i] * (1.0 - t) + (double)r->last[i] * t + 0.5);
}

static double time_ms(Rife *r, float timestep) { (void)r; (void)timestep; return 0; }
static void print_profile(const Rife *r) { (void)r; }

const RifeBackend rife_gl = {init, create, destroy, name, push, interpolate, time_ms, print_profile};
const RifeBackend rife_cpu = {init, create, destroy, name, push, interpolate, time_ms, print_profile};
