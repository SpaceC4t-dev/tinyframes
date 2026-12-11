/* Stand-ins for ffmpeg and ffprobe in the tests (built as both: -DPROBE makes the ffprobe). A "video" is a file of raw
 * RGB frames of FAKE_W x FAKE_H at FAKE_FPS (default 25/1); FAKE_NB overrides the frame count ffprobe reports. The
 * command line is appended to the file FAKE_LOG. ffmpeg decoding (-i FILE ... -) copies FILE to stdout; encoding
 * (-i - ... FILE) stores stdin as FILE. Compiled programs, not scripts, so that Windows can run them too. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

int main(int argc, char **argv) {
#ifdef _WIN32
  _setmode(0, _O_BINARY);
  _setmode(1, _O_BINARY);
#endif
  const char *log = getenv("FAKE_LOG");
  if (log && *log) {
    FILE *f = fopen(log, "a");
    if (f) {
      for (int i = 1; i < argc; i++) fprintf(f, "%s%s", i > 1 ? " " : "", argv[i]);
      fputc('\n', f);
      fclose(f);
    }
  }
  const char *last = argc > 1 ? argv[argc - 1] : "";
#ifdef PROBE
  FILE *f = fopen(last, "rb");
  if (!f) {
    fprintf(stderr, "%s: No such file or directory\n", last);
    return 1;
  }
  fseek(f, 0, SEEK_END);
  long size = ftell(f);
  fclose(f);
  int w = atoi(getenv("FAKE_W") ? getenv("FAKE_W") : "0"), h = atoi(getenv("FAKE_H") ? getenv("FAKE_H") : "0");
  const char *nb = getenv("FAKE_NB"), *fps = getenv("FAKE_FPS");
  printf("width=%d\nheight=%d\nr_frame_rate=%s\n", w, h, fps ? fps : "25/1");
  if (nb) printf("nb_frames=%s\n", nb);
  else printf("nb_frames=%ld\n", w && h ? size / ((long)w * h * 3) : 0);
  printf("duration=1.0\n");
  return 0;
#else
  const char *in = NULL;
  for (int i = 1; i + 1 < argc; i++)
    if (!strcmp(argv[i], "-i")) {
      in = argv[i + 1];
      break;
    }
  int decode = in && strcmp(in, "-");
  FILE *src = decode ? fopen(in, "rb") : stdin, *dst = decode ? stdout : fopen(last, "wb");
  if (!src || !dst) {
    fprintf(stderr, "fake ffmpeg: cannot open %s\n", src ? last : in);
    return 1;
  }
  char buf[65536];
  size_t n;
  while ((n = fread(buf, 1, sizeof buf, src)) > 0)
    if (fwrite(buf, 1, n, dst) != n) return 1;
  return fclose(dst) ? 1 : 0;
#endif
}
