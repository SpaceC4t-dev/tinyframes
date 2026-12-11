#define _GNU_SOURCE
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <strings.h>
#include <sys/stat.h>
#include <unistd.h>

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image.h"
#include "stb_image_write.h"
#include "common.h"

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
  struct stat st;
  return stat(path, &st) == 0 && S_ISDIR(st.st_mode);
}

int same_file(const char *a, const char *b) {
  struct stat x, y;
  return stat(a, &x) == 0 && stat(b, &y) == 0 && x.st_dev == y.st_dev && x.st_ino == y.st_ino;
}

void make_dirs(const char *path) {
  char *p = fmt_alloc("%s", path);
  for (char *s = p + 1; *s; s++) {
    if (*s != '/') continue;
    *s = 0;
    if (mkdir(p, 0777) != 0 && errno != EEXIST) die("cannot create %s: %s", p, strerror(errno));
    *s = '/';
  }
  if (mkdir(p, 0777) != 0 && errno != EEXIST) die("cannot create %s: %s", p, strerror(errno));
  if (!is_dir(p)) die("%s is not a directory", p);
  free(p);
}

const char *path_ext(const char *path) {
  const char *dot = strrchr(path, '.');
  if (!dot || strchr(dot, '/')) return NULL;
  if (!strcasecmp(dot, ".png")) return "png";
  if (!strcasecmp(dot, ".jpg") || !strcasecmp(dot, ".jpeg")) return "jpg";
  return NULL;
}

static int cmp_str(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }

char **list_images(const char *dir, int *count) {
  DIR *d = opendir(dir);
  if (!d) die("cannot open directory %s: %s", dir, strerror(errno));
  char **paths = NULL;
  int n = 0, cap = 0;
  for (struct dirent *e; (e = readdir(d)) != NULL;) {
    if (e->d_name[0] == '.' || !path_ext(e->d_name)) continue;
    if (n == cap) {
      cap = cap ? cap * 2 : 64;
      paths = realloc((void *)paths, (size_t)cap * sizeof(char *));
      if (!paths) die("out of memory");
    }
    paths[n++] = fmt_alloc("%s/%s", dir, e->d_name);
  }
  closedir(d);
  if (n > 1) qsort((void *)paths, (size_t)n, sizeof(char *), cmp_str);
  *count = n;
  return paths;
}

char *exe_relative(const char *name) {
  char exe[4096];
  ssize_t n = readlink("/proc/self/exe", exe, sizeof exe - 1);
  if (n <= 0) return fmt_alloc("%s", name);
  exe[n] = 0;
  char *slash = strrchr(exe, '/');
  if (!slash) return fmt_alloc("%s", name);
  *slash = 0;
  return fmt_alloc("%s/%s", exe, name);
}

/* ------------------------------------------------------------------ images */

uint8_t *load_rgb(const char *path, int *w, int *h) {
  int c;
  return stbi_load(path, w, h, &c, 3);
}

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
  int c;
  uint8_t *px = stbi_load(path, w, h, &c, 4);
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
  return stbi_write_png(path, w, h, channels, px, w * channels);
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
  int in = open(src, O_RDONLY);
  if (in < 0) return -1;
  int out = open(dst, O_WRONLY | O_CREAT | O_TRUNC, 0644);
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
  stbi_write_png_compression_level = 5;   /* stb's fastest: encoding can take as long as the model */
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
