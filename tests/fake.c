/* A stand-in for gl.c: no model, no GPU, and "upscaling" is nearest-neighbour 4x, so the output of the command line
 * tool can be predicted. */
#include "common.h"
#include "esrgan.h"

struct Esrgan { int unused; };

const char *esrgan_init(int gpu_id) { return gpu_id > 0 ? "no such GPU id" : NULL; }

Esrgan *esrgan_new(const char *model_dir, const char *name, int tile) {
  (void)model_dir; (void)name; (void)tile;
  return xmalloc_c(sizeof(Esrgan));
}

void esrgan_free(Esrgan *e) { free(e); }
const char *esrgan_device(const Esrgan *e) { (void)e; return "fake"; }

void esrgan_upscale(Esrgan *e, const uint8_t *rgb, int w, int h, uint8_t *out) {
  (void)e;
  for (int y = 0; y < 4 * h; y++)
    for (int x = 0; x < 4 * w; x++)
      memcpy(out + ((size_t)y * 4 * w + x) * 3, rgb + ((size_t)(y / 4) * w + x / 4) * 3, 3);
}
