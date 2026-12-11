/* tinyesrgan: command line in the style of realesrgan-ncnn-vulkan. */
#include <math.h>

#include "common.h"
#include "esrgan.h"

#define AHEAD 2   /* images decoded ahead of the upscaling */

static const char USAGE[] =
    "Usage: tinyesrgan -i infile -o outfile [options]...\n"
    "       tinyesrgan -i indir -o outdir [options]...\n\n"
    "  -h                   show this help\n"
    "  -V                   show the version\n"
    "  -v                   verbose output: a progress bar and a line per image, and with the GPU,\n"
    "                       GPU time per kind of shader\n"
    "  -i input-path        input image path (jpg/png), directory, or video file (needs ffmpeg)\n"
    "  -o output-path       output image path (jpg/png), directory, or video file (needs ffmpeg)\n"
    "  -s scale             upscale ratio (2, 3, 4. default=4)\n"
    "  -t tile-size         tile size (>=32/0=auto, default=0)\n"
    "  -x                   TTA mode: average over 8 flips/rotations (8x slower)\n"
    "  -m model-path        folder with the models (default=models next to the program)\n"
    "  -n model-name        realesr-animevideov3 (default) | realesrgan-x4plus | realesrgan-x4plus-anime |\n"
    "                       realesrnet-x4plus (not downloaded by fetch_models.sh)\n"
    "  -g gpu-id            gpu device to use (-1=cpu, default=auto)\n"
    "  -j load:proc:save    thread count (default=1:1:2; only the save count has an effect)\n"
    "  -f format            output image format in directory mode (png/jpg, default=png)\n"
    "  -c codec             video output: ffmpeg encoder, e.g. libsvtav1 (default: ffmpeg's for the file type)\n"
    "  -q quality           video output: CRF 0-63, lower is better (libx264/x265, vp9, av1; else ffmpeg's -q:v)\n";

typedef struct {
  const char *in, *out, *model_dir, *model, *format, *codec;
  int quality, scale, tile, gpu, auto_gpu, save_threads, verbose, tta;
} Options;

typedef struct {
  char *src, *dst;
  uint8_t *rgb;   /* NULL if src could not be read */
  uint8_t *alpha; /* NULL if the image is opaque */
  const char *why; /* why it could not be read */
  int w, h;
} Image;

typedef struct {
  Image *images;
  int n;
  Queue q;
  VideoIn *video;   /* the frames come from this video, not from files */
  double fps;
} Loader;

static void *loader_main(void *p) {
  Loader *l = p;
  for (int i = 0; i < l->n; i++) {
    Image *im = &l->images[i];
    if (l->video) {
      im->rgb = video_next(l->video);
      if (!im->rgb) im->why = video_in_error(l->video) ? video_in_error(l->video) : "the video ended early";
    } else {
      im->rgb = load_rgb_alpha(im->src, &im->w, &im->h, &im->alpha);
      if (!im->rgb) im->why = image_error(im->src);
    }
    q_push(&l->q, im);
  }
  q_close(&l->q);
  return NULL;
}

/* Bicubic (a = -0.75, no antialiasing, as ncnn's Interp): takes the 4x result down to -s, and upscales alpha. */
static void cubic_weights(double t, double c[4]) {
  const double a = -0.75;
  double d[4] = {1 + t, t, 1 - t, 2 - t};
  for (int k = 0; k < 4; k++)
    c[k] = d[k] <= 1 ? ((a + 2) * d[k] - (a + 3)) * d[k] * d[k] + 1 : ((a * d[k] - 5 * a) * d[k] + 8 * a) * d[k] - 4 * a;
}

static uint8_t *resize(const uint8_t *src, int sw, int sh, int dw, int dh, int channels) {
  uint8_t *dst = xmalloc_c((size_t)dw * dh * channels);
  #pragma omp parallel for schedule(static)
  for (int y = 0; y < dh; y++) {
    double fy = (y + 0.5) * sh / dh - 0.5, cy[4];
    int iy = (int)floor(fy);
    cubic_weights(fy - iy, cy);
    for (int x = 0; x < dw; x++) {
      double fx = (x + 0.5) * sw / dw - 0.5, cx[4], sum[3] = {0, 0, 0};
      int ix = (int)floor(fx);
      cubic_weights(fx - ix, cx);
      for (int j = 0; j < 4; j++) {
        int yy = iy - 1 + j;
        yy = yy < 0 ? 0 : yy >= sh ? sh - 1 : yy;
        for (int i = 0; i < 4; i++) {
          int xx = ix - 1 + i;
          xx = xx < 0 ? 0 : xx >= sw ? sw - 1 : xx;
          for (int c = 0; c < channels; c++) sum[c] += cy[j] * cx[i] * src[((size_t)yy * sw + xx) * channels + c];
        }
      }
      for (int c = 0; c < channels; c++)
        dst[((size_t)y * dw + x) * channels + c] = (uint8_t)(sum[c] < 0 ? 0 : sum[c] > 255 ? 255 : sum[c] + 0.5);
    }
  }
  return dst;
}

/* The model only sees RGB; transparency is upscaled with bicubic and put back. */
static uint8_t *add_alpha(const uint8_t *rgb, const uint8_t *alpha, int w, int h, int W, int H) {
  uint8_t *a = resize(alpha, w, h, W, H, 1);
  uint8_t *rgba = xmalloc_c((size_t)W * H * 4);
  for (size_t i = 0; i < (size_t)W * H; i++) {
    memcpy(rgba + i * 4, rgb + i * 3, 3);
    rgba[i * 4 + 3] = a[i];
  }
  free(a);
  return rgba;
}

static int cmp_dst(const void *a, const void *b) { return strcmp(((const Image *)a)->dst, ((const Image *)b)->dst); }

/* The work list: one image, or every image in a directory as <outdir>/<name>.<format>. */
static Image *plan(const Options *o, Loader *l, int *count) {
  Image *v;
  int to_video = is_video(o->out);
  if (!is_dir(o->in) && is_video(o->in)) {   /* every frame of a video: <outdir>/<number>.<format>, or a video */
    int w, h, n;
    l->video = video_open(o->in, &w, &h, &l->fps, &n);
    if (to_video) {
      if (same_file(o->in, o->out)) die("input and output are the same file");
    } else {
      make_dirs(o->out);
    }
    v = xmalloc_c((size_t)n * sizeof *v);
    for (int i = 0; i < n; i++)
      v[i] = (Image){.src = fmt_alloc("%s, frame %d", o->in, i + 1), .w = w, .h = h,
                     .dst = to_video ? NULL : fmt_alloc("%s/%08d.%s", o->out, i + 1, o->format)};
    *count = n;
    return v;
  }
  if (!is_dir(o->in)) {
    if (!path_ext(o->out) && !to_video) die("output must end in .png or .jpg: %s", o->out);
    v = xmalloc_c(sizeof *v);
    v[0] = (Image){.src = fmt_alloc("%s", o->in), .dst = fmt_alloc("%s", o->out)};
    *count = 1;
    return v;
  }
  int n;
  char **src = list_images(o->in, &n);
  if (!n) die("no .png or .jpg images in %s", o->in);
  if (!to_video) make_dirs(o->out);
  if (same_file(o->in, o->out)) die("input and output directory are the same: outputs would overwrite inputs");
  v = xmalloc_c((size_t)n * sizeof *v);
  for (int i = 0; i < n; i++) {
    const char *base = strrchr(src[i], '/') + 1;
    int stem = (int)(strrchr(base, '.') - base);
    v[i] = (Image){.src = src[i], .dst = to_video ? NULL : fmt_alloc("%s/%.*s.%s", o->out, stem, base, o->format)};
  }
  free((void *)src);
  if (!to_video) qsort(v, (size_t)n, sizeof *v, cmp_dst);   /* a video is in the order of the input names */
  for (int i = 1; !to_video && i < n; i++)
    if (!strcmp(v[i - 1].dst, v[i].dst)) die("%s and %s would both be written to %s", v[i - 1].src, v[i].src, v[i].dst);
  *count = n;
  return v;
}

static const EsrganBackend *open_backend(const Options *o) {
  if (!o->auto_gpu && o->gpu < 0) {
    const char *err = esrgan_cpu.init(-1);
    if (err) die("%s", err);
    return &esrgan_cpu;
  }
  const char *err = esrgan_gl.init(o->auto_gpu ? -1 : o->gpu);
  if (!err) return &esrgan_gl;
  if (!o->auto_gpu) die("GPU %d: %s", o->gpu, err);
  fprintf(stderr, "no usable GPU (%s), using the CPU\n", err);
  err = esrgan_cpu.init(-1);
  if (err) die("%s", err);
  return &esrgan_cpu;
}

int main(int argc, char **argv) {
  utf8_args(&argc, &argv);
  Options o = {.quality = -1, .model = "realesr-animevideov3", .format = "png", .scale = 4, .auto_gpu = 1, .save_threads = 2};
  for (int i = 1; i < argc; i++) {
    const char *a = argv[i];
    if (!strcmp(a, "-h")) { fputs(USAGE, stdout); return 0; }
    if (!strcmp(a, "-V")) { printf("tinyesrgan %s\n", TF_VERSION); return 0; }
    if (!strcmp(a, "-v")) { o.verbose = 1; continue; }
    if (!strcmp(a, "-x")) { o.tta = 1; continue; }
    if (a[0] != '-' || !a[1] || a[2] || !strchr("iostmngjfcq", a[1]) || i + 1 >= argc) die("bad argument: %s\n\n%s", a, USAGE);
    const char *v = argv[++i];
    int ok = 1;
    switch (a[1]) {
      case 'i': o.in = v; break;
      case 'o': o.out = v; break;
      case 'm': o.model_dir = v; break;
      case 'n': o.model = v; break;
      case 's': ok = parse_int(v, &o.scale) && o.scale >= 2 && o.scale <= 4; break;
      case 't': ok = parse_int(v, &o.tile) && (o.tile == 0 || o.tile >= 32); break;
      case 'g': ok = parse_int(v, &o.gpu) && o.gpu >= -1; o.auto_gpu = 0; break;
      case 'j': ok = (o.save_threads = parse_jobs(v)) > 0; break;
      case 'f': o.format = v; ok = !strcmp(v, "png") || !strcmp(v, "jpg"); break;
      case 'c': o.codec = v; ok = parse_codec(v); break;
      case 'q': ok = parse_int(v, &o.quality) && o.quality >= 0 && o.quality <= 63; break;
    }
    if (!ok) die("bad value for %s: %s", a, v);
  }
  if (!o.in || !o.out) die("%s", USAGE);

  Loader l = {0};
  l.images = plan(&o, &l, &l.n);
  const EsrganBackend *be = open_backend(&o);
  char *default_models = exe_relative("models");
  Esrgan *e = be->create(o.model_dir ? o.model_dir : default_models, o.model, o.tile, o.tta);
  if (o.verbose) fprintf(stderr, "tinyesrgan %s, device: %s\n", TF_VERSION, be->device(e));
  if (o.verbose && be->profile) be->profile(e);

  q_init(&l.q, AHEAD);
  pthread_t loader;
  if (pthread_create(&loader, NULL, loader_main, &l) != 0) die("cannot start the loader thread");
  Saver s;
  saver_start(&s, o.save_threads);

  int failed = 0, done = 0;
  VideoOut *vout = NULL;
  int to_video = is_video(o.out), vw = 0, vh = 0;
  Progress bar;
  progress_start(&bar, l.n, "img", o.verbose);   /* silent without -v */
  for (Image *im; (im = q_pop(&l.q)) != NULL;) {
    done++;
    if (!im->rgb && (l.video || to_video)) die("cannot read %s: %s", im->src, im->why);   /* a gap would shift the video */
    if (!im->rgb) {   /* report it and carry on with the rest */
      progress_clear(&bar);
      fprintf(stderr, "cannot read %s: %s\n", im->src, im->why);
      failed++;
      progress_update(&bar, done);
      continue;
    }
    if (saver_error()) die("%s", saver_error());
    double t0 = now_s();
    int W = 4 * im->w, H = 4 * im->h;
    uint8_t *big = xmalloc_c((size_t)W * H * 3);
    be->upscale(e, im->rgb, im->w, im->h, big);
    if (o.scale != 4) {
      uint8_t *small = resize(big, W, H, o.scale * im->w, o.scale * im->h, 3);
      free(big);
      big = small, W = o.scale * im->w, H = o.scale * im->h;
    }
    if (to_video) {   /* every frame has the size of the first; no transparency */
      if (!vout) vout = video_create(o.out, W, H, l.video ? l.fps : 24.0, l.video ? o.in : NULL, o.codec, o.quality), vw = W, vh = H;
      if (W != vw || H != vh) die("%s is %dx%d after upscaling, the video is %dx%d", im->src, W, H, vw, vh);
      video_put(vout, big);
      free(big);
      free(im->alpha);
      im->alpha = NULL;
    } else if (im->alpha && !strcmp(path_ext(im->dst), "png")) {   /* JPEG has no alpha */
      saver_write_rgba(&s, fmt_alloc("%s", im->dst), add_alpha(big, im->alpha, im->w, im->h, W, H), W, H);
      free(big);
    } else {
      saver_write(&s, fmt_alloc("%s", im->dst), big, W, H);
    }
    free(im->rgb);
    free(im->alpha);
    if (o.verbose) {
      progress_clear(&bar);
      fprintf(stderr, "%d/%d %s -> %s (%dx%d, %.2fs)\n", done, l.n, im->src, im->dst ? im->dst : o.out, W, H, now_s() - t0);
    }
    progress_update(&bar, done);
  }
  pthread_join(loader, NULL);
  saver_finish(&s);
  if (vout) video_finish(vout);
  if (l.video) video_in_close(l.video);
  progress_end(&bar);

  q_destroy(&l.q);
  if (o.verbose && be->print_profile) be->print_profile(e);
  be->destroy(e);
  for (int i = 0; i < l.n; i++) free(l.images[i].src), free(l.images[i].dst);
  free(l.images);
  free(default_models);
  return failed != 0;
}
