/* A stand-in for both backends: no model, no GPU, and "upscaling" is nearest-neighbour 4x, so the output of the command line
 * tool can be predicted. */
#include "common.h"
#include "esrgan.h"

struct Esrgan { int unused; };

static const char *init(int gpu_id) { return gpu_id > 0 ? "no such GPU id" : NULL; }

static Esrgan *create(const char *model_dir, const char *name, int tile, int tta) {
  (void)model_dir; (void)name; (void)tile; (void)tta;
  return xmalloc_c(sizeof(Esrgan));
}

static void destroy(Esrgan *e) { free(e); }
static const char *device(const Esrgan *e) { (void)e; return "fake"; }

static void upscale(Esrgan *e, const uint8_t *rgb, int w, int h, uint8_t *out) {
  (void)e;
  for (int y = 0; y < 4 * h; y++)
    for (int x = 0; x < 4 * w; x++)
      memcpy(out + ((size_t)y * 4 * w + x) * 3, rgb + ((size_t)(y / 4) * w + x / 4) * 3, 3);
}

const EsrganBackend esrgan_gl = {init, create, destroy, device, upscale, NULL, NULL};
const EsrganBackend esrgan_cpu = {init, create, destroy, device, upscale, NULL, NULL};
