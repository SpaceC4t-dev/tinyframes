/* Real-ESRGAN 4x upscaling on OpenGL 4.3 compute shaders (gl.c). Not thread-safe: keep every call on the thread that
 * called esrgan_init(). Images are tight RGB24. */
#ifndef ESRGAN_H
#define ESRGAN_H

#include <stdint.h>

typedef struct Esrgan Esrgan;

/* Check that a GPU can be used (gpu_id -1: automatic). NULL on success, else why not. */
const char *esrgan_init(int gpu_id);
/* Load model `name` (ncnn weights) from model_dir. tile: core tile size in input pixels, 0 = automatic. Exits with a
 * message if it cannot be set up. */
Esrgan *esrgan_new(const char *model_dir, const char *name, int tile);
void esrgan_free(Esrgan *e);
const char *esrgan_device(const Esrgan *e);   /* what is running it, for logs */
/* Upscale a w x h image 4x into out (16 * w * h * 3 bytes). */
void esrgan_upscale(Esrgan *e, const uint8_t *rgb, int w, int h, uint8_t *out);

#endif
