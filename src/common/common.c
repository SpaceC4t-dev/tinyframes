#define _GNU_SOURCE
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <strings.h>
#include <sys/stat.h>
#include <unistd.h>
#ifndef O_BINARY
#define O_BINARY 0
#endif

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STBI_WINDOWS_UTF8    /* stb opens files itself: UTF-8 paths through _wfopen on Windows */
#define STBIW_WINDOWS_UTF8
#include "stb_image.h"
#include "stb_image_write.h"
#include "common.h"
#include "png.h"
#ifdef _WIN32
#include <shellapi.h>   /* CommandLineToArgvW; after windows.h, from common.h */
#include <direct.h>     /* _wmkdir */
#include <io.h>         /* _wopen */
#endif

#ifdef _WIN32
static char *wide_to_utf8(const wchar_t *w) {
  int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, NULL, 0, NULL, NULL);
  char *s = xmalloc_c(n > 0 ? (size_t)n : 1);
  if (n <= 0) *s = 0; else WideCharToMultiByte(CP_UTF8, 0, w, -1, s, n, NULL, NULL);
  return s;
}

static wchar_t *wpath(const char *path) {   /* never NULL: invalid UTF-8 becomes a path that does not exist */
  wchar_t *w = utf8_to_wide(path);
  if (!w) w = utf8_to_wide("?");
  if (!w) die("out of memory");
  return w;
}

void utf8_args(int *argc, char ***argv) {
  int n;
  wchar_t **w = CommandLineToArgvW(GetCommandLineW(), &n);
  if (!w) return;
  char **a = xmalloc_c(((size_t)n + 1) * sizeof *a);   /* kept for the life of the process */
  for (int i = 0; i < n; i++) a[i] = wide_to_utf8(w[i]);
  a[n] = NULL;
  LocalFree(w);
  *argc = n, *argv = a;
  SetConsoleOutputCP(CP_UTF8);   /* so that messages with file names show right */
}
#else
void utf8_args(int *argc, char ***argv) { (void)argc, (void)argv; }
#endif

static int is_sep(char c) {
#ifdef _WIN32
  return c == '/' || c == '\\';
#else
  return c == '/';
#endif
}

void *xmalloc_c(size_t bytes) {
  void *p = malloc(bytes ? bytes : 1);
  if (!p) die("out of memory (%zu bytes)", bytes);
  return p;
}

char *fmt_alloc(const char *fmt, ...) {
  va_list ap, ap2;
  va_start(ap, fmt);
  va_copy(ap2, ap);
  int n = vsnprintf(NULL, 0, fmt, ap);
  va_end(ap);
  if (n < 0) die("format error");
  char *s = xmalloc_c((size_t)n + 1);
  vsnprintf(s, (size_t)n + 1, fmt, ap2);
  va_end(ap2);
  return s;
}

/* ------------------------------------------------------------------ queue */

void q_init(Queue *q, int cap) {
  memset(q, 0, sizeof *q);
  q->cap = cap;
  q->items = xmalloc_c((size_t)cap * sizeof(void *));
  pthread_mutex_init(&q->mu, NULL);
  pthread_cond_init(&q->not_empty, NULL);
  pthread_cond_init(&q->not_full, NULL);
}

void q_destroy(Queue *q) {
  free((void *)q->items);
  pthread_mutex_destroy(&q->mu);
  pthread_cond_destroy(&q->not_empty);
  pthread_cond_destroy(&q->not_full);
}

void q_push(Queue *q, void *item) {
  pthread_mutex_lock(&q->mu);
  while (q->count == q->cap) pthread_cond_wait(&q->not_full, &q->mu);
  q->items[(q->head + q->count++) % q->cap] = item;
  pthread_cond_signal(&q->not_empty);
  pthread_mutex_unlock(&q->mu);
}

void *q_pop(Queue *q) {
  pthread_mutex_lock(&q->mu);
  while (q->count == 0 && !q->closed) pthread_cond_wait(&q->not_empty, &q->mu);
  void *item = NULL;
  if (q->count > 0) {
    item = q->items[q->head];
    q->head = (q->head + 1) % q->cap;
    q->count--;
    pthread_cond_signal(&q->not_full);
  }
  pthread_mutex_unlock(&q->mu);
  return item;
}

void q_close(Queue *q) {
  pthread_mutex_lock(&q->mu);
  q->closed = 1;
  pthread_cond_broadcast(&q->not_empty);
  pthread_mutex_unlock(&q->mu);
}

/* ------------------------------------------------------------------ paths */

int is_dir(const char *path) {
#ifdef _WIN32
  wchar_t *w = wpath(path);
  DWORD a = GetFileAttributesW(w);
  free(w);
  return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY);
#else
  struct stat st;
  return stat(path, &st) == 0 && S_ISDIR(st.st_mode);
#endif
}

#ifdef _WIN32
/* stat() has no inode numbers on Windows: compare volume and file index instead */
static int file_id(const char *path, BY_HANDLE_FILE_INFORMATION *info) {
  wchar_t *w = wpath(path);
  HANDLE h = CreateFileW(w, 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL, OPEN_EXISTING,
                         FILE_FLAG_BACKUP_SEMANTICS, NULL);   /* the flag lets it open directories too */
  free(w);
  if (h == INVALID_HANDLE_VALUE) return 0;
  int ok = GetFileInformationByHandle(h, info) != 0;
  CloseHandle(h);
  return ok;
}

int same_file(const char *a, const char *b) {
  BY_HANDLE_FILE_INFORMATION x, y;
  return file_id(a, &x) && file_id(b, &y) && x.dwVolumeSerialNumber == y.dwVolumeSerialNumber &&
         x.nFileIndexHigh == y.nFileIndexHigh && x.nFileIndexLow == y.nFileIndexLow;
}
#else
int same_file(const char *a, const char *b) {
  struct stat x, y;
  return stat(a, &x) == 0 && stat(b, &y) == 0 && x.st_dev == y.st_dev && x.st_ino == y.st_ino;
}
#endif

static int make_dir(const char *path) {
#ifdef _WIN32
  wchar_t *w = wpath(path);
  int r = _wmkdir(w);
  free(w);
  return r;
#else
  return mkdir(path, 0777);
#endif
}

void make_dirs(const char *path) {
  char *p = fmt_alloc("%s", path);
  for (char *s = p + 1; *s; s++) {
    if (!is_sep(*s) || is_sep(s[-1]) || s[-1] == ':') continue;   /* not after "C:" or a second separator */
    char c = *s;
    *s = 0;
    if (make_dir(p) != 0 && errno != EEXIST && !is_dir(p)) die("cannot create %s: %s", p, strerror(errno));
    *s = c;
  }
  if (make_dir(p) != 0 && errno != EEXIST) die("cannot create %s: %s", p, strerror(errno));
  if (!is_dir(p)) die("%s is not a directory", p);
  free(p);
}

const char *path_ext(const char *path) {
  const char *dot = strrchr(path, '.');
  if (!dot) return NULL;
  for (const char *s = dot; *s; s++)
    if (is_sep(*s)) return NULL;
  if (!strcasecmp(dot, ".png")) return "png";
  if (!strcasecmp(dot, ".jpg") || !strcasecmp(dot, ".jpeg")) return "jpg";
  return NULL;
}

static int cmp_str(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }

/* directory entries' names, UTF-8 on every system; free() each */
#ifdef _WIN32
typedef _WDIR Dir;
static Dir *dir_open(const char *path) {
  wchar_t *w = wpath(path);
  Dir *d = _wopendir(w);
  free(w);
  return d;
}
static char *dir_next(Dir *d) {
  struct _wdirent *e = _wreaddir(d);
  return e ? wide_to_utf8(e->d_name) : NULL;
}
static void dir_close(Dir *d) { _wclosedir(d); }
#else
typedef DIR Dir;
static Dir *dir_open(const char *path) { return opendir(path); }
static char *dir_next(Dir *d) {
  struct dirent *e = readdir(d);
  return e ? fmt_alloc("%s", e->d_name) : NULL;
}
static void dir_close(Dir *d) { closedir(d); }
#endif

char **list_images(const char *dir, int *count) {
  Dir *d = dir_open(dir);
  if (!d) die("cannot open directory %s: %s", dir, strerror(errno));
  char **paths = NULL;
  int n = 0, cap = 0;
  for (char *name; (name = dir_next(d)) != NULL; free(name)) {
    if (name[0] == '.' || !path_ext(name)) continue;
    if (n == cap) {
      cap = cap ? cap * 2 : 64;
      paths = realloc((void *)paths, (size_t)cap * sizeof(char *));
      if (!paths) die("out of memory");
    }
    paths[n++] = fmt_alloc("%s/%s", dir, name);
  }
  dir_close(d);
  if (n > 1) qsort((void *)paths, (size_t)n, sizeof(char *), cmp_str);
  *count = n;
  return paths;
}

char *exe_relative(const char *name) {
  char exe[4096];
#ifdef _WIN32
  wchar_t wexe[2048];
  DWORD n = GetModuleFileNameW(NULL, wexe, sizeof wexe / sizeof *wexe);
  if (n == 0 || n >= sizeof wexe / sizeof *wexe) return fmt_alloc("%s", name);
  char *u = wide_to_utf8(wexe);
  snprintf(exe, sizeof exe, "%s", u);
  free(u);
#else
  ssize_t n = readlink("/proc/self/exe", exe, sizeof exe - 1);
  if (n <= 0) return fmt_alloc("%s", name);
  exe[n] = 0;
#endif
  char *slash = NULL;
  for (char *s = exe; *s; s++)
    if (is_sep(*s)) slash = s;
  if (!slash) return fmt_alloc("%s", name);
  *slash = 0;
  return fmt_alloc("%s/%s", exe, name);
}

/* ------------------------------------------------------------------ images */

/* EXIF orientation of a JPEG (1-8, 1 = upright), or 1 if it has none or is not a JPEG. Reads the APP1 "Exif" segment's
 * first IFD for tag 0x0112. */
static int jpeg_orientation(const char *path) {
  FILE *f = fopen(path, "rb");
  if (!f) return 1;
  uint8_t b[65536];
  size_t n = fread(b, 1, sizeof b, f);
  fclose(f);
  if (n < 4 || b[0] != 0xFF || b[1] != 0xD8) return 1;
  for (size_t p = 2; p + 4 <= n && b[p] == 0xFF;) {
    int marker = b[p + 1];
    size_t len = (size_t)b[p + 2] << 8 | b[p + 3];   /* includes the 2 length bytes */
    if (marker == 0xDA || len < 2) break;            /* start of scan: no more metadata */
    if (marker == 0xE1 && len >= 8 && p + 2 + len <= n && !memcmp(b + p + 4, "Exif\0\0", 6)) {
      const uint8_t *t = b + p + 10;   /* TIFF header */
      size_t tn = len - 8;
      if (tn < 8) return 1;
      int le = t[0] == 'I';
      #define U16(o) (le ? t[o] | t[(o) + 1] << 8 : t[o] << 8 | t[(o) + 1])
      #define U32(o) (le ? (uint32_t)t[o] | (uint32_t)t[(o) + 1] << 8 | (uint32_t)t[(o) + 2] << 16 | (uint32_t)t[(o) + 3] << 24 \
                         : (uint32_t)t[o] << 24 | (uint32_t)t[(o) + 1] << 16 | (uint32_t)t[(o) + 2] << 8 | (uint32_t)t[(o) + 3])
      size_t ifd = U32(4);
      if (ifd > tn - 2) return 1;   /* no wraparound: tn >= 8 */
      int entries = U16(ifd);
      for (int i = 0; i < entries && 12 * (size_t)(i + 1) <= tn - ifd - 2; i++) {
        size_t e = ifd + 2 + 12 * (size_t)i;
        if (U16(e) == 0x0112) {
          int v = U16(e + 8);
          return v >= 1 && v <= 8 ? v : 1;
        }
      }
      #undef U16
      #undef U32
      return 1;
    }
    p += 2 + len;
  }
  return 1;
}

/* Apply EXIF orientation o to a w x h image of c bytes per pixel, so that it displays upright; swaps *w and *h for the
 * orientations that rotate by 90 degrees. Returns the new image and frees the old one. */
static uint8_t *orient(uint8_t *px, int *w, int *h, int c, int o) {
  if (o <= 1) return px;
  int W = *w, H = *h, swap = o >= 5, ow = swap ? H : W, oh = swap ? W : H;
  uint8_t *out = xmalloc_c((size_t)W * H * c);
  for (int y = 0; y < oh; y++)
    for (int x = 0; x < ow; x++) {
      int sx, sy;   /* source pixel of output (x, y) */
      switch (o) {
        case 2: sx = W - 1 - x, sy = y; break;           /* mirrored */
        case 3: sx = W - 1 - x, sy = H - 1 - y; break;   /* rotated 180 */
        case 4: sx = x, sy = H - 1 - y; break;           /* mirrored vertically */
        case 5: sx = y, sy = x; break;                   /* transposed */
        case 6: sx = y, sy = H - 1 - x; break;           /* stored rotated 90 counterclockwise: turn clockwise */
        case 7: sx = W - 1 - y, sy = H - 1 - x; break;   /* transversed */
        default: sx = W - 1 - y, sy = x; break;          /* 8: stored rotated 90 clockwise: turn counterclockwise */
      }
      memcpy(out + ((size_t)y * ow + x) * c, px + ((size_t)sy * W + sx) * c, (size_t)c);
    }
  free(px);
  *w = ow, *h = oh;
  return out;
}

/* stbi_load, then turned upright by the JPEG's EXIF orientation */
static uint8_t *load_upright(const char *path, int *w, int *h, int c) {
  int n;
  uint8_t *px = stbi_load(path, w, h, &n, c);
  return px ? orient(px, w, h, c, jpeg_orientation(path)) : NULL;
}

uint8_t *load_rgb(const char *path, int *w, int *h) { return load_upright(path, w, h, 3); }

const char *image_error(const char *path) {
  FILE *f = fopen(path, "rb");
  if (!f) return strerror(errno);
  fclose(f);
  const char *r = stbi_failure_reason();   /* per thread */
  if (r && !strcmp(r, "unknown image type")) return "not a PNG or JPEG image";
  if (r && !strcmp(r, "outofmem")) return "out of memory";
  if (r && (!strcmp(r, "too large") || !strcmp(r, "Image too large to decode"))) return "image too large";
  if (r && !strcmp(r, "outofdata")) return "truncated image";
  return "damaged or unsupported image";   /* stb's other reasons are terse codes such as "bad huffman code" */
}

uint8_t *load_rgb_alpha(const char *path, int *w, int *h, uint8_t **alpha) {
  *alpha = NULL;
  uint8_t *px = load_upright(path, w, h, 4);
  if (!px) return NULL;
  size_t n = (size_t)*w * *h;
  int transparent = 0;
  for (size_t i = 0; i < n && !transparent; i++) transparent = px[i * 4 + 3] != 255;
  if (transparent) {
    *alpha = xmalloc_c(n);
    for (size_t i = 0; i < n; i++) (*alpha)[i] = px[i * 4 + 3];
  }
  uint8_t *rgb = xmalloc_c(n * 3);
  for (size_t i = 0; i < n; i++) memcpy(rgb + i * 3, px + i * 4, 3);
  free(px);
  return rgb;
}

static int save_pixels(const char *path, const uint8_t *px, int w, int h, int channels) {
  const char *ext = path_ext(path);
  if (ext && !strcmp(ext, "jpg")) return stbi_write_jpg(path, w, h, channels, px, 95);
  /* PNG: our encoder, 7x faster than stb's and smaller; encoding runs beside the GPU and, on an APU, competes with it
   * for memory bandwidth and power */
  size_t len;
  uint8_t *png = png_encode(px, w, h, channels, (size_t)w * channels, &len);
  if (!png) return 0;
  FILE *f = fopen(path, "wb");
  int ok = f && fwrite(png, 1, len, f) == len;
  if (f && fclose(f) != 0) ok = 0;
  free(png);
  return ok;
}

/* ------------------------------------------------------------------ saver */

typedef struct {
  char *src, *dst;
  uint8_t *pixels;
  int w, h, channels;
} Job;

static pthread_mutex_t g_err_mu = PTHREAD_MUTEX_INITIALIZER;
static char *g_err;

static void set_error(char *msg) { /* takes ownership; keeps the first error only */
  pthread_mutex_lock(&g_err_mu);
  if (!g_err) g_err = msg; else free(msg);
  pthread_mutex_unlock(&g_err_mu);
}

const char *saver_error(void) {
  pthread_mutex_lock(&g_err_mu);
  const char *e = g_err;
  pthread_mutex_unlock(&g_err_mu);
  return e;
}

static int copy_file(const char *src, const char *dst) {
  if (same_file(src, dst)) return 0;   /* opening it for writing would destroy it */
#ifdef _WIN32
  wchar_t *ws = wpath(src), *wd = wpath(dst);
  int in = _wopen(ws, O_RDONLY | O_BINARY);
  int out = in < 0 ? -1 : _wopen(wd, O_WRONLY | O_CREAT | O_TRUNC | O_BINARY, 0644);
  free(ws), free(wd);
  if (in < 0) return -1;
#else
  int in = open(src, O_RDONLY | O_BINARY);
  if (in < 0) return -1;
  int out = open(dst, O_WRONLY | O_CREAT | O_TRUNC | O_BINARY, 0644);
#endif
  if (out < 0) { close(in); return -1; }
  char buf[1 << 15];
  int rc = 0;
  for (ssize_t n; rc == 0 && (n = read(in, buf, sizeof buf)) != 0;) {
    if (n < 0) { rc = -1; break; }
    for (ssize_t off = 0; off < n;) {
      ssize_t k = write(out, buf + off, (size_t)(n - off));
      if (k < 0) { rc = -1; break; }
      off += k;
    }
  }
  if (close(out) != 0) rc = -1;
  close(in);
  return rc;
}

static void *saver_main(void *p) {
  Saver *s = p;
  Job *j;
  while ((j = q_pop(&s->q)) != NULL) {
    if (j->src) {
      if (copy_file(j->src, j->dst) != 0) set_error(fmt_alloc("cannot copy %s to %s: %s", j->src, j->dst, strerror(errno)));
    } else if (!save_pixels(j->dst, j->pixels, j->w, j->h, j->channels)) {
      set_error(fmt_alloc("cannot write %s", j->dst));
    }
    free(j->src); free(j->dst); free(j->pixels); free(j);
  }
  return NULL;
}

void saver_start(Saver *s, int threads) {
  s->n = threads;
  s->threads = xmalloc_c((size_t)threads * sizeof(pthread_t));
  q_init(&s->q, 2 * threads + 2);
  for (int i = 0; i < threads; i++)
    if (pthread_create(&s->threads[i], NULL, saver_main, s) != 0) die("cannot start a writer thread");
}

static Job *new_job(char *dst) {
  Job *j = xmalloc_c(sizeof *j);
  memset(j, 0, sizeof *j);
  j->dst = dst;
  return j;
}

void saver_copy(Saver *s, const char *src, char *dst) {
  Job *j = new_job(dst);
  j->src = fmt_alloc("%s", src);
  q_push(&s->q, j);
}

static void write_job(Saver *s, char *dst, uint8_t *pixels, int w, int h, int channels) {
  Job *j = new_job(dst);
  j->pixels = pixels, j->w = w, j->h = h, j->channels = channels;
  q_push(&s->q, j);
}

void saver_write(Saver *s, char *dst, uint8_t *rgb, int w, int h) { write_job(s, dst, rgb, w, h, 3); }

void saver_write_rgba(Saver *s, char *dst, uint8_t *rgba, int w, int h) { write_job(s, dst, rgba, w, h, 4); }

void saver_finish(Saver *s) {
  q_close(&s->q);
  for (int i = 0; i < s->n; i++) pthread_join(s->threads[i], NULL);
  q_destroy(&s->q);
  free(s->threads);
  if (saver_error()) die("%s", saver_error());
}

/* ------------------------------------------------------------------ option parsing */

int parse_int(const char *s, int *out) {
  char *end;
  errno = 0;
  long v = strtol(s, &end, 10);
  if (end == s || *end || errno || v < -1000000000 || v > 1000000000) return 0;
  *out = (int)v;
  return 1;
}

int parse_float(const char *s, float *out) {
  char *end;
  *out = strtof(s, &end);
  return end != s && !*end;
}

int parse_jobs(const char *s) {
  int load, proc, save, used = 0;
  if (sscanf(s, "%d:%d:%d%n", &load, &proc, &save, &used) == 3 && !s[used]) {
    if (load < 1 || proc < 1) return -1;
  } else if (!parse_int(s, &save)) {
    return -1;
  }
  return save >= 1 && save <= 64 ? save : -1;
}

/* ---- progress bar ---- */

void progress_start(Progress *p, int total, const char *unit, int on) {
  *p = (Progress){.total = total, .unit = unit, .on = on && isatty(fileno(stderr)), .t0 = now_s(), .last = -1};
  progress_update(p, 0);
}

static void hms(char *buf, size_t n, double s) {   /* 01:05, or 1:02:05 past an hour */
  long t = (long)(s + 0.5);
  if (t >= 3600) snprintf(buf, n, "%ld:%02ld:%02ld", t / 3600, t / 60 % 60, t % 60);
  else snprintf(buf, n, "%02ld:%02ld", t / 60, t % 60);
}

void progress_update(Progress *p, int done) {
  if (!p->on) return;
  double now = now_s(), el = now - p->t0;
  if (done < p->total && now - p->last < 0.1) return;
  p->last = now;
  enum { W = 25 };
  static const char *part[8] = {" ", "▏", "▎", "▍", "▌", "▋", "▊", "▉"};
  double f = p->total ? (double)done / p->total : 1;
  int eighths = (int)(f * W * 8), full = eighths / 8;
  char bar[W * 3 + 1] = "", *b = bar;
  for (int i = 0; i < full; i++) b += sprintf(b, "█");
  if (full < W) b += sprintf(b, "%s", part[eighths % 8]);
  int cells = full + (full < W);
  char elapsed[16], left[16] = "?", rate[32];
  hms(elapsed, sizeof elapsed, el);
  snprintf(rate, sizeof rate, "?%s/s", p->unit);
  if (done > 0 && el > 0) {
    double r = done / el;
    hms(left, sizeof left, (p->total - done) / r);
    if (r >= 1) snprintf(rate, sizeof rate, "%.2f%s/s", r, p->unit);
    else snprintf(rate, sizeof rate, "%.2fs/%s", 1 / r, p->unit);
  }
  char line[256];
  int n = snprintf(line, sizeof line, "\r%3d%%|%s%*s| %d/%d [%s<%s, %s]", (int)(f * 100), bar, W - cells, "", done,
                   p->total, elapsed, left, rate);
  int len = n - 1 - (int)(b - bar) + cells;   /* on-screen width: each bar character is several bytes */
  fputs(line, stderr);
  if (len < p->len) fprintf(stderr, "%*s", p->len - len, "");
  fflush(stderr);
  p->len = len > p->len ? len : p->len;
  progress_shown = 1;
}

void progress_clear(Progress *p) {
  if (!p->on || !progress_shown) return;
  fprintf(stderr, "\r%*s\r", p->len, "");
  progress_shown = 0;
  p->last = -1;
}

void progress_end(Progress *p) {
  if (!p->on) return;
  p->last = -1;
  progress_update(p, p->total);
  fputc('\n', stderr);
  progress_shown = 0;
}
