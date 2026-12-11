/* Real-ESRGAN 4x upscaling: the interface both backends implement (gl.c: OpenGL 4.3 compute shaders, cpu.c: AVX2 +
 * OpenMP). Not thread-safe: keep every call on the thread that called init(). Images are tight RGB24. */
#ifndef ESRGAN_H
#define ESRGAN_H

#include <stdint.h>

typedef struct Esrgan Esrgan;

typedef struct {
  /* Check that the backend can run (gpu_id -1: automatic). NULL on success, else why not. */
  const char *(*init)(int gpu_id);
  /* Load model `name` (ncnn weights) from model_dir. tile: core tile size in input pixels, 0 = automatic. tta: as
   * realesrgan-ncnn-vulkan's -x, run every tile also flipped and transposed (8 orientations) and average the outputs
   * (8x the work). Exits with a message if it cannot be set up. */
  Esrgan *(*create)(const char *model_dir, const char *name, int tile, int tta);
  void (*destroy)(Esrgan *e);
  const char *(*device)(const Esrgan *e);   /* what is running it, for logs */
  /* Upscale a w x h image 4x into out (16 * w * h * 3 bytes). */
  void (*upscale)(Esrgan *e, const uint8_t *rgb, int w, int h, uint8_t *out);
  /* Optional (NULL if the backend has none): from now on, time every stage of upscale(); print_profile() writes the
   * total time per kind of stage so far to stderr. */
  void (*profile)(Esrgan *e);
  void (*print_profile)(const Esrgan *e);
} EsrganBackend;

extern const EsrganBackend esrgan_gl, esrgan_cpu;

#endif
