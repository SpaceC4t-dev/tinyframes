/* RIFE v4.6 frame interpolation: the interface both backends implement (gl.c: OpenGL 4.3 compute shaders, cpu.c:
 * AVX2 + OpenMP). One Rife per process; not thread-safe: keep every call on the thread that called init().
 * Frames are tight RGB24 (h * w * 3 bytes). */
#ifndef RIFE_H
#define RIFE_H

#include <stdint.h>

typedef struct Rife Rife;

/* Test-time augmentation, as rife-ncnn-vulkan's -x and -z: after every IFBlock the flow and mask are averaged over the
 * network's estimates for the frames flipped and transposed (8 orientations) and/or swapped at 1 - timestep. Costs 8x,
 * 2x or 16x the work. */
enum { RIFE_TTA_SPATIAL = 1, RIFE_TTA_TEMPORAL = 2 };

typedef struct {
  /* Check that the backend can run (gpu_id -1: automatic). NULL on success, else why not. */
  const char *(*init)(int gpu_id);
  /* A pipeline for h x w frames; model_dir holds flownet.bin. uhd: run the flow network at half resolution
   * (Practical-RIFE's scale = 0.5; only the final warp is at full resolution), for 4K or large motion. tta: RIFE_TTA_*
   * flags. Exits with a message if it cannot be set up. */
  Rife *(*create)(int h, int w, const char *model_dir, int uhd, int tta);
  void (*destroy)(Rife *r);
  const char *(*name)(const Rife *r);   /* what is running it, for logs */
  /* Hand over the next frame. Interpolation is between the last two pushed frames, so each frame is converted once. */
  void (*push)(Rife *r, const uint8_t *rgb);
  /* The frame at `timestep` (0..1) between the last two pushed frames. */
  void (*interpolate)(Rife *r, float timestep, uint8_t *rgb_out);
  /* For benchmarking: time in ms of one interpolation without the conversion to RGB24, and the mean time per stage over
   * the time_ms() calls so far, printed to stdout. */
  double (*time_ms)(Rife *r, float timestep);
  void (*print_profile)(const Rife *r);
} RifeBackend;

extern const RifeBackend rife_gl, rife_cpu;

#endif
