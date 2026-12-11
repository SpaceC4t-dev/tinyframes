/* tinyrife: command line in the style of rife-ncnn-vulkan. */
#include "common.h"
#include "rife.h"

#define AHEAD 4   /* frames decoded ahead of the interpolation */

static const char USAGE[] =
    "Usage: tinyrife -0 infile -1 infile1 -o outfile [options]...\n"
    "       tinyrife -i indir -o outdir [options]...\n\n"
    "  -h                   show this help\n"
    "  -V                   show the version\n"
    "  -v                   verbose output (a progress bar and a line per frame)\n"
    "  -u                   UHD mode: flow at half resolution (faster for 4K, more robust to large motion)\n"
    "  -x                   spatial TTA mode: average over 8 flips/rotations (8x slower)\n"
    "  -z                   temporal TTA mode: average with the frames swapped (2x slower)\n"
    "  -0 input0-path       input image0 path (jpg/png)\n"
    "  -1 input1-path       input image1 path (jpg/png)\n"
    "  -i input-path        input image directory (jpg/png) or video file (needs ffmpeg)\n"
    "  -o output-path       output image path (jpg/png), directory, or video file (needs ffmpeg)\n"
    "  -n num-frame         target frame count (default=N*2)\n"
    "  -s time-step         time step (0~1, default=0.5)\n"
    "  -m model-path        rife v4.6 model path (default=models/rife-v4.6 next to the program)\n"
    "  -g gpu-id            gpu device to use (-1=cpu, default=auto)\n"
    "  -j load:proc:save    thread count (default=1:1:4; only the save count has an effect)\n"
    "  -f format            output image format in directory mode (png/jpg, default=png)\n"
    "  -c codec             video output: ffmpeg encoder, e.g. libsvtav1 (default: ffmpeg's for the file type)\n"
    "  -q quality           video output: CRF 0-63, lower is better (libx264/x265, vp9, av1; else ffmpeg's -q:v)\n"
    "  -b runs              pair mode: also time this many interpolations\n";

typedef struct {
  const char *in0, *in1, *indir, *out, *model, *format, *codec;
  int quality, numframe, gpu, auto_gpu, save_threads, verbose, bench, uhd, tta;
  float timestep;
} Options;

static const RifeBackend *open_backend(const Options *o) {
  if (!o->auto_gpu && o->gpu < 0) {
    const char *err = rife_cpu.init(-1);
    if (err) die("%s", err);
    return &rife_cpu;
  }
  const char *err = rife_gl.init(o->auto_gpu ? -1 : o->gpu);
  if (!err) return &rife_gl;
  if (!o->auto_gpu) die("GPU %d: %s", o->gpu, err);
  fprintf(stderr, "no usable GPU (%s), using the CPU\n", err);
  err = rife_cpu.init(-1);
  if (err) die("%s", err);
  return &rife_cpu;
}

static int cmp_d(const void *a, const void *b) { return (*(const double *)a > *(const double *)b) - (*(const double *)a < *(const double *)b); }

typedef struct {
  const char *path;
  uint8_t *rgb;
  const char *why;   /* why it could not be read */
  int w, h;
} Input;

static void *read_input(void *p) {
  Input *in = p;
  in->rgb = load_rgb(in->path, &in->w, &in->h);
  if (!in->rgb) in->why = image_error(in->path);   /* on this thread: stb keeps the reason per thread */
  return NULL;
}

static void run_pair(const Options *o) {
  /* decode both frames at once: a 720p PNG takes about 25 ms */
  Input in[2] = {{.path = o->in0}, {.path = o->in1}};
  pthread_t t;
  int threaded = pthread_create(&t, NULL, read_input, &in[1]) == 0;
  read_input(&in[0]);
  if (threaded) pthread_join(t, NULL); else read_input(&in[1]);
  for (int i = 0; i < 2; i++)
    if (!in[i].rgb) die("cannot read %s: %s", in[i].path, in[i].why);
  uint8_t *a = in[0].rgb, *b = in[1].rgb;
  int w = in[0].w, h = in[0].h, w1 = in[1].w, h1 = in[1].h;
  if (w != w1 || h != h1) die("frame sizes differ: %dx%d vs %dx%d", w, h, w1, h1);
  if (!path_ext(o->out)) die("output must end in .png or .jpg: %s", o->out);

  const RifeBackend *be = open_backend(o);
  Rife *r = be->create(h, w, o->model, o->uhd, o->tta);
  if (o->verbose) fprintf(stderr, "tinyrife %s, backend: %s\n", TF_VERSION, be->name(r));
  uint8_t *out = xmalloc_c((size_t)h * w * 3);
  be->push(r, a);
  be->push(r, b);
  be->interpolate(r, o->timestep, out);

  if (o->bench > 0) {
    double *ms = xmalloc_c((size_t)o->bench * sizeof(double));
    for (int i = 0; i < o->bench; i++) ms[i] = be->time_ms(r, o->timestep);
    qsort(ms, (size_t)o->bench, sizeof(double), cmp_d);
    printf("%dx%d: interpolation %.1f ms median, %.1f ms min\n", w, h, ms[o->bench / 2], ms[0]);
    if (o->verbose) be->print_profile(r);
    free(ms);
  }
  Saver s;
  saver_start(&s, 1);
  saver_write(&s, fmt_alloc("%s", o->out), out, w, h);
  saver_finish(&s);
  if (o->verbose) fprintf(stderr, "%s %s %g -> %s done\n", o->in0, o->in1, o->timestep, o->out);
  be->destroy(r);
  free(a);
  free(b);
}

typedef struct {
  char **paths;   /* the frame files, or NULL when the frames come from a video */
  VideoIn *video;
  int n, w, h;
  Queue q;
  char *error;   /* written before q_close(), read after q_pop() returns NULL */
} Loader;

static void *loader_main(void *p) {
  Loader *l = p;
  for (int i = 0; l->video && i < l->n; i++) {
    uint8_t *rgb = video_next(l->video);
    if (!rgb) {
      const char *why = video_in_error(l->video);
      l->error = fmt_alloc("the video ended after %d of %d frames%s%s", i, l->n, why ? ": " : "", why ? why : "");
      break;
    }
    q_push(&l->q, rgb);
  }
  for (int i = 0; l->paths && i < l->n; i++) {
    int w, h;
    uint8_t *rgb = load_rgb(l->paths[i], &w, &h);
    if (!rgb) {
      l->error = fmt_alloc("cannot read %s: %s", l->paths[i], image_error(l->paths[i]));
      break;
    }
    if (w != l->w || h != l->h) {
      l->error = fmt_alloc("size mismatch at %s: %dx%d, expected %dx%d", l->paths[i], w, h, l->w, l->h);
      free(rgb);
      break;
    }
    q_push(&l->q, rgb);
  }
  q_close(&l->q);
  return NULL;
}

static void run_dir(const Options *o) {
  int n, from_video = !is_dir(o->indir) && is_video(o->indir), to_video = is_video(o->out);
  char **src = NULL;
  Loader l = {0};
  double fps = 0;
  if (from_video) {
    l.video = video_open(o->indir, &l.w, &l.h, &fps, &n);
    if (n < 2) die("need at least 2 frames in %s (found %d)", o->indir, n);
  } else {
    src = list_images(o->indir, &n);
    if (n < 2) die("need at least 2 images in %s (found %d)", o->indir, n);
    l.paths = src;
    uint8_t *first = load_rgb(src[0], &l.w, &l.h);
    if (!first) die("cannot read %s: %s", src[0], image_error(src[0]));
    free(first);
  }
  l.n = n;
  int total = o->numframe ? o->numframe : 2 * n;
  VideoOut *vout = NULL;
  if (to_video) {
    if (same_file(o->indir, o->out)) die("input and output are the same file");
  } else {
    make_dirs(o->out);
    if (!from_video && same_file(o->indir, o->out)) die("input and output directory are the same: outputs would overwrite inputs");
  }

  const RifeBackend *be = open_backend(o);
  Rife *r = be->create(l.h, l.w, o->model, o->uhd, o->tta);
  if (o->verbose) fprintf(stderr, "tinyrife %s, backend: %s\n", TF_VERSION, be->name(r));
  size_t nbytes = (size_t)l.h * l.w * 3;
  /* the same duration as the input: the frame rate grows with the frame count; started only now, so that a bad model
   * does not leave an encoder behind */
  if (to_video) vout = video_create(o->out, l.w, l.h, (from_video ? fps : 24.0) * total / n, from_video ? o->indir : NULL, o->codec, o->quality);

  q_init(&l.q, AHEAD);
  pthread_t loader;
  if (pthread_create(&loader, NULL, loader_main, &l) != 0) die("cannot start the loader thread");
  Saver s;
  saver_start(&s, to_video ? 1 : o->save_threads);

  uint8_t *pair[2] = {NULL, NULL};   /* pixels of the last two pushed frames */
  int pushed = 0;
  double scale = (double)n / total, t0 = now_s();
  Progress bar;
  progress_start(&bar, total, "frame", o->verbose);   /* silent without -v */
  for (int i = 0; i < total; i++) {
    /* output i sits at input position i * n / total (as in rife-ncnn-vulkan) */
    double pos = i * scale;
    int left = (int)pos;
    float t = (float)(pos - left);
    if (left >= n - 1) left = n - 2, t = 1.0f;
    while (pushed < left + 2) {
      uint8_t *rgb = q_pop(&l.q);
      if (!rgb) die("%s", l.error ? l.error : "image loader stopped early");
      free(pair[0]);
      pair[0] = pair[1], pair[1] = rgb;
      be->push(r, rgb);
      pushed++;
    }
    if (saver_error()) die("%s", saver_error());
    if (vout) {
      if (t == 0.0f || t == 1.0f) {
        video_put(vout, pair[t == 1.0f]);
      } else {
        uint8_t *mid = xmalloc_c(nbytes);
        be->interpolate(r, t, mid);
        video_put(vout, mid);
        free(mid);
      }
    } else if (t == 0.0f || t == 1.0f) {   /* an input frame: copy the file if the format matches */
      char *dst = fmt_alloc("%s/%08d.%s", o->out, i + 1, o->format);
      int k = left + (t == 1.0f);
      if (src && !strcmp(path_ext(src[k]), o->format)) {
        saver_copy(&s, src[k], dst);
      } else {
        uint8_t *rgb = xmalloc_c(nbytes);
        memcpy(rgb, pair[t == 1.0f], nbytes);
        saver_write(&s, dst, rgb, l.w, l.h);
      }
    } else {
      char *dst = fmt_alloc("%s/%08d.%s", o->out, i + 1, o->format);
      uint8_t *mid = xmalloc_c(nbytes);
      be->interpolate(r, t, mid);
      saver_write(&s, dst, mid, l.w, l.h);
    }
    if (o->verbose) {
      progress_clear(&bar);
      fprintf(stderr, "%d/%d done\n", i + 1, total);
    }
    progress_update(&bar, i + 1);
  }
  /* drain frames a small -n never reached, so the loader can finish and bad files are still reported */
  for (uint8_t *rgb; (rgb = q_pop(&l.q)) != NULL;) free(rgb);
  pthread_join(loader, NULL);
  if (l.error) die("%s", l.error);
  saver_finish(&s);
  if (vout) video_finish(vout);
  if (l.video) video_in_close(l.video);
  progress_end(&bar);
  if (o->verbose) fprintf(stderr, "%d -> %d frames (%dx%d) in %.1fs\n", n, total, l.w, l.h, now_s() - t0);

  q_destroy(&l.q);
  be->destroy(r);
  free(pair[0]);
  free(pair[1]);
  for (int i = 0; src && i < n; i++) free(src[i]);
  free((void *)src);
}

int main(int argc, char **argv) {
  utf8_args(&argc, &argv);
  Options o = {.quality = -1, .format = "png", .auto_gpu = 1, .save_threads = 4, .timestep = 0.5f};
  for (int i = 1; i < argc; i++) {
    const char *a = argv[i];
    if (!strcmp(a, "-h")) { fputs(USAGE, stdout); return 0; }
    if (!strcmp(a, "-V")) { printf("tinyrife %s\n", TF_VERSION); return 0; }
    if (!strcmp(a, "-v")) { o.verbose = 1; continue; }
    if (!strcmp(a, "-u")) { o.uhd = 1; continue; }
    if (!strcmp(a, "-x")) { o.tta |= RIFE_TTA_SPATIAL; continue; }
    if (!strcmp(a, "-z")) { o.tta |= RIFE_TTA_TEMPORAL; continue; }
    if (a[0] != '-' || !a[1] || a[2] || !strchr("01ionsmgjfbcq", a[1]) || i + 1 >= argc) die("bad argument: %s\n\n%s", a, USAGE);
    const char *v = argv[++i];
    int ok = 1;
    switch (a[1]) {
      case '0': o.in0 = v; break;
      case '1': o.in1 = v; break;
      case 'i': o.indir = v; break;
      case 'o': o.out = v; break;
      case 'm': o.model = v; break;
      case 'n': ok = parse_int(v, &o.numframe) && o.numframe > 0; break;
      case 's': ok = parse_float(v, &o.timestep) && o.timestep >= 0 && o.timestep <= 1; break;
      case 'g': ok = parse_int(v, &o.gpu) && o.gpu >= -1; o.auto_gpu = 0; break;
      case 'j': ok = (o.save_threads = parse_jobs(v)) > 0; break;
      case 'f': o.format = v; ok = !strcmp(v, "png") || !strcmp(v, "jpg"); break;
      case 'b': ok = parse_int(v, &o.bench) && o.bench > 0; break;
      case 'c': o.codec = v; ok = parse_codec(v); break;
      case 'q': ok = parse_int(v, &o.quality) && o.quality >= 0 && o.quality <= 63; break;
    }
    if (!ok) die("bad value for %s: %s", a, v);
  }
  int pair = o.in0 && o.in1 && !o.indir, dir = o.indir && !o.in0 && !o.in1;
  if (!o.out || (!pair && !dir)) die("%s", USAGE);
  char *default_model = exe_relative("models/rife-v4.6");
  if (!o.model) o.model = default_model;
  if (pair) run_pair(&o);
  else run_dir(&o);
  free(default_model);
  return 0;
}
