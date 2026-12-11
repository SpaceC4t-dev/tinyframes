/* Helpers shared by tinyrife and tinyesrgan (common.c): errors, a bounded queue,
 * paths, image files, and a pool of threads that writes results. */
#ifndef COMMON_H
#define COMMON_H

#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* printf format checking; mingw's printf (the Makefile selects it on Windows) is gnu_printf, not the MS one */
#ifdef __MINGW_PRINTF_FORMAT
#define PRINTF_LIKE(f, a) __attribute__((format(__MINGW_PRINTF_FORMAT, f, a)))
#else
#define PRINTF_LIKE(f, a) __attribute__((format(printf, f, a)))
#endif

#ifdef _WIN32
/* Windows: paths are UTF-8 everywhere in this code (see utf8_args()) and reach the system through its wide-character
 * API, as the C library's narrow functions would read them in the legacy code page. */
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
static inline wchar_t *utf8_to_wide(const char *s) {   /* free() it; NULL if s is not valid UTF-8 */
  int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s, -1, NULL, 0);
  wchar_t *w = n > 0 ? malloc((size_t)n * sizeof *w) : NULL;
  if (w) MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s, -1, w, n);
  return w;
}
static inline FILE *utf8_fopen(const char *path, const char *mode) {
  wchar_t *wp = utf8_to_wide(path), *wm = utf8_to_wide(mode);
  FILE *f = wp && wm ? _wfopen(wp, wm) : NULL;
  free(wp), free(wm);
  return f;
}
#define fopen utf8_fopen
#endif

/* On Windows, replace argv with the UTF-8 command line (the C runtime's argv is in the legacy code page, which cannot
 * hold every file name); elsewhere nothing to do. Call first thing in main(). */
void utf8_args(int *argc, char ***argv);

#ifndef TF_VERSION
#define TF_VERSION "dev"   /* the Makefile passes git describe */
#endif

/* A progress bar is on the current stderr line (see progress_update()). Weak, so that programs built without common.c
 * still have it. */
__attribute__((weak)) int progress_shown;

/* Print a message to stderr and exit(1). */
__attribute__((noreturn)) PRINTF_LIKE(1, 2) static inline void die(const char *fmt, ...) {
  va_list ap;
  if (progress_shown) fputc('\n', stderr);
  va_start(ap, fmt);
  vfprintf(stderr, fmt, ap);
  va_end(ap);
  fputc('\n', stderr);
  exit(1);
}

static inline double now_s(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

void *xmalloc_c(size_t bytes);

/* IEEE half to float, exact (subnormals too): the models store their weights as fp16. Bit operations only, about 50x
 * faster than through ldexpf(). */
static inline float half_to_float(uint16_t h) {
  uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 31, m = h & 1023, u;
  if (e == 31) {
    u = s | 0x7F800000u | (m << 13);   /* infinity, NaN */
  } else if (e) {
    u = s | ((e + 112) << 23) | (m << 13);
  } else if (!m) {
    u = s;
  } else {   /* subnormal: m * 2^-24, normalized */
    uint32_t k = 0;
    while (!(m & 1024)) m <<= 1, k++;
    u = s | ((113 - k) << 23) | ((m & 1023) << 13);
  }
  float f;
  memcpy(&f, &u, sizeof f);
  return f;
}

/* 64-byte aligned memory for the AVX2 code, uninitialized; release it with free64(), never free(). Not
 * aligned_alloc(), which Windows lacks; a mismatched free() shows up as a bad free under AddressSanitizer. */
static inline void *xalloc64(size_t bytes) {
  uint8_t *p = malloc(bytes + 64 + sizeof(void *));
  if (!p) die("out of memory (%zu MiB)", bytes >> 20);
  void **a = (void **)(((uintptr_t)p + sizeof(void *) + 63) & ~(uintptr_t)63);
  a[-1] = p;
  return a;
}
static inline void free64(void *a) {
  if (a) free(((void **)a)[-1]);
}
PRINTF_LIKE(1, 2) char *fmt_alloc(const char *fmt, ...);

/* ---- bounded blocking queue ---- */
typedef struct {
  void **items;
  int cap, head, count, closed;
  pthread_mutex_t mu;
  pthread_cond_t not_empty, not_full;
} Queue;

void q_init(Queue *q, int cap);
void q_destroy(Queue *q);
void q_push(Queue *q, void *item);   /* blocks while full */
void *q_pop(Queue *q);               /* blocks while empty; NULL once closed and drained */
void q_close(Queue *q);

/* ---- paths ---- */
int is_dir(const char *path);
int same_file(const char *a, const char *b);        /* both exist and are the same file or directory */
void make_dirs(const char *path);                   /* mkdir -p */
char **list_images(const char *dir, int *count);    /* sorted *.png, *.jpg, *.jpeg paths */
char *exe_relative(const char *name);               /* `name` next to the running executable */

/* ---- images (RGB24) ---- */
const char *path_ext(const char *path);             /* "png", "jpg" (also for .jpeg), or NULL */
uint8_t *load_rgb(const char *path, int *w, int *h);   /* NULL on failure; free() it */
/* Like load_rgb(), and *alpha gets the w * h alpha channel if the image has any transparency, else NULL. */
uint8_t *load_rgb_alpha(const char *path, int *w, int *h, uint8_t **alpha);
/* Why the last load_rgb() or load_rgb_alpha() of `path` on this thread failed, e.g. "not a PNG or JPEG image". */
const char *image_error(const char *path);

/* ---- saver: threads that encode or copy output files ---- */
typedef struct {
  Queue q;
  pthread_t *threads;
  int n;
} Saver;

void saver_start(Saver *s, int threads);
/* Copy file `src` to `dst`; takes ownership of dst. */
void saver_copy(Saver *s, const char *src, char *dst);
/* Encode rgb to dst (format from its extension); takes ownership of dst and rgb. */
void saver_write(Saver *s, char *dst, uint8_t *rgb, int w, int h);
/* The same for RGBA pixels; dst must be a PNG. */
void saver_write_rgba(Saver *s, char *dst, uint8_t *rgba, int w, int h);
void saver_finish(Saver *s);   /* waits for all files; dies if any failed */
const char *saver_error(void); /* first failure so far, or NULL */

/* ---- video through ffmpeg (video.c): the ffmpeg and ffprobe programs on PATH, frames as raw RGB over a pipe ---- */
int is_video(const char *path);   /* by extension: mp4, mkv, mov, avi, webm, gif ... */
typedef struct VideoIn VideoIn;
typedef struct VideoOut VideoOut;
/* Dies if ffprobe or ffmpeg cannot be run or the file is no video. Gives the size, the frame rate and the frame count. */
VideoIn *video_open(const char *path, int *w, int *h, double *fps, int *frames);
uint8_t *video_next(VideoIn *v);                 /* the next frame, free() it; NULL at the end or on failure */
const char *video_in_error(const VideoIn *v);   /* after NULL from video_next(): why it stopped early, or NULL */
void video_in_close(VideoIn *v);
/* Overwrites path; the encoder is ffmpeg's default. With audio_from (a video file), its first audio track goes along. */
VideoOut *video_create(const char *path, int w, int h, double fps, const char *audio_from, const char *codec, int quality);
/* codec: an ffmpeg encoder name (libx264 ...) or NULL for the default of the file type. quality: CRF for the x264, x265,
 * vpx and av1 encoders (lower is better), else ffmpeg's -q:v; -1 for the encoder's default. */
int parse_codec(const char *s);   /* 1 if s looks like an encoder name */
void video_put(VideoOut *o, const uint8_t *rgb);                      /* dies if ffmpeg stopped */
void video_finish(VideoOut *o);                                       /* waits for ffmpeg; dies if it failed */

/* ---- progress bar on stderr, tqdm style:  45%|███████▏        | 45/100 [00:12<00:15, 3.71frame/s] ---- */
typedef struct {
  int total, on, len;   /* len: characters of the last bar drawn */
  const char *unit;
  double t0, last;
} Progress;

/* The bar shows only when `on` and stderr is a terminal. */
void progress_start(Progress *p, int total, const char *unit, int on);
void progress_update(Progress *p, int done);   /* redraws at most 10 times a second, and always at the end */
void progress_clear(Progress *p);              /* blank the bar's line, to print a message; the next update redraws */
void progress_end(Progress *p);                /* final bar, then a newline */

/* Parse "-j load:proc:save" (nihui syntax) or a single number; returns the save thread count, -1 if malformed. */
int parse_jobs(const char *s);
/* Parse a whole-string integer / float; returns 0 if malformed. */
int parse_int(const char *s, int *out);
int parse_float(const char *s, float *out);

#endif
