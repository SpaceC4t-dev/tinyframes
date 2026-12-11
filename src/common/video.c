/* Video files through the ffmpeg and ffprobe programs found on PATH: frames travel as raw RGB over a pipe, so there is no
 * library to link. Paths are passed as arguments, never through a shell. */
#include "common.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>

#ifdef _WIN32
#include <io.h>
#else
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

typedef struct {
  FILE *f;
#ifdef _WIN32
  HANDLE h;
#else
  pid_t pid;
#endif
} Proc;

#ifdef _WIN32

/* One argument, quoted so that CommandLineToArgvW() gives it back unchanged. */
static void quote_arg(char **cmd, size_t *len, size_t *cap, const char *a) {
  size_t need = strlen(a) * 2 + 4;
  if (*len + need > *cap) {
    *cap = (*len + need) * 2;
    *cmd = realloc(*cmd, *cap);
    if (!*cmd) die("out of memory");
  }
  char *d = *cmd + *len;
  if (*len) *d++ = ' ';
  *d++ = '"';
  for (const char *s = a;; s++) {
    int slashes = 0;
    while (*s == '\\') s++, slashes++;
    if (!*s) {   /* backslashes before the closing quote double */
      for (int i = 0; i < slashes * 2; i++) *d++ = '\\';
      break;
    }
    if (*s == '"') slashes = slashes * 2 + 1;   /* and before a quote, which gets one more */
    for (int i = 0; i < slashes; i++) *d++ = '\\';
    *d++ = *s;
  }
  *d++ = '"';
  *d = 0;
  *len = (size_t)(d - *cmd);
}

/* Start argv[0] with a pipe on its stdin (to_child) or stdout. 0 on success; else errno-like message in *why. */
static int proc_start(Proc *p, char *const argv[], int to_child, const char **why) {
  SECURITY_ATTRIBUTES sa = {sizeof sa, NULL, TRUE};
  HANDLE rd, wr;
  if (!CreatePipe(&rd, &wr, &sa, 0)) return *why = "cannot create a pipe", -1;
  HANDLE mine = to_child ? wr : rd, theirs = to_child ? rd : wr;
  SetHandleInformation(mine, HANDLE_FLAG_INHERIT, 0);
  HANDLE nul = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, NULL);
  STARTUPINFOW si = {.cb = sizeof si, .dwFlags = STARTF_USESTDHANDLES};
  si.hStdInput = to_child ? theirs : nul;
  si.hStdOutput = to_child ? GetStdHandle(STD_OUTPUT_HANDLE) : theirs;
  si.hStdError = GetStdHandle(STD_ERROR_HANDLE);
  char *cmd = NULL;
  size_t len = 0, cap = 0;
  for (int i = 0; argv[i]; i++) quote_arg(&cmd, &len, &cap, argv[i]);
  wchar_t *wcmd = utf8_to_wide(cmd);
  PROCESS_INFORMATION pi;
  BOOL ok = wcmd && CreateProcessW(NULL, wcmd, NULL, NULL, TRUE, CREATE_NO_WINDOW, NULL, NULL, &si, &pi);
  free(wcmd), free(cmd);
  CloseHandle(theirs);
  if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
  if (!ok) {
    CloseHandle(mine);
    return *why = "cannot run it", -1;
  }
  CloseHandle(pi.hThread);
  p->h = pi.hProcess;
  int fd = _open_osfhandle((intptr_t)mine, _O_BINARY | (to_child ? _O_WRONLY : _O_RDONLY));
  p->f = fd >= 0 ? _fdopen(fd, to_child ? "wb" : "rb") : NULL;
  return p->f ? 0 : (*why = "cannot open its pipe", -1);
}

static int proc_wait(Proc *p) {   /* closes the pipe, waits; the exit status */
  if (p->f) fclose(p->f);
  p->f = NULL;
  DWORD code = 1;
  WaitForSingleObject(p->h, INFINITE);
  GetExitCodeProcess(p->h, &code);
  CloseHandle(p->h);
  return (int)code;
}

#else

static int proc_start(Proc *p, char *const argv[], int to_child, const char **why) {
  int fds[2], err[2];
  if (pipe(fds) || pipe(err)) return *why = "cannot create a pipe", -1;
  fcntl(err[1], F_SETFD, FD_CLOEXEC);   /* closes on a successful exec: the parent then reads EOF */
  signal(SIGPIPE, SIG_IGN);             /* a child that stopped shows as a write error, not as a signal */
  fflush(NULL);
  pid_t pid = fork();
  if (pid < 0) return *why = "cannot fork", -1;
  if (pid == 0) {
    int dev = to_child ? -1 : open("/dev/null", O_RDONLY);
    dup2(to_child ? fds[0] : dev, 0);
    if (!to_child) dup2(fds[1], 1);
    close(fds[0]), close(fds[1]), close(err[0]);
    signal(SIGPIPE, SIG_DFL);
    execvp(argv[0], argv);
    int e = errno;
    if (write(err[1], &e, sizeof e) < 0) _exit(127);
    _exit(127);
  }
  close(to_child ? fds[0] : fds[1]), close(err[1]);
  int e = 0;
  ssize_t got = read(err[0], &e, sizeof e);
  close(err[0]);
  int mine = to_child ? fds[1] : fds[0];
  if (got > 0) {
    close(mine);
    waitpid(pid, NULL, 0);
    return *why = e == ENOENT ? "not found on PATH" : strerror(e), -1;
  }
  p->pid = pid;
  p->f = fdopen(mine, to_child ? "w" : "r");
  return p->f ? 0 : (*why = "cannot open its pipe", -1);
}

static int proc_wait(Proc *p) {
  if (p->f) fclose(p->f);
  p->f = NULL;
  int st = 0;
  waitpid(p->pid, &st, 0);
  return WIFEXITED(st) ? WEXITSTATUS(st) : 128 + (WIFSIGNALED(st) ? WTERMSIG(st) : 0);
}

#endif

int parse_codec(const char *s) {
  if (!*s) return 0;
  if (!isalnum((unsigned char)*s)) return 0;   /* never an option */
  for (; *s; s++)
    if (!isalnum((unsigned char)*s) && *s != '_' && *s != '-' && *s != '.') return 0;
  return 1;
}

int is_video(const char *path) {
  const char *dot = strrchr(path, '.');
  if (!dot) return 0;
  static const char *const ext[] = {"mp4", "mkv", "mov", "avi", "webm", "m4v", "ts", "flv", "wmv", "gif", "mpg", "mpeg"};
  for (size_t i = 0; i < sizeof ext / sizeof *ext; i++) {
    const char *a = dot + 1, *b = ext[i];
    while (*a && tolower((unsigned char)*a) == *b) a++, b++;
    if (!*a && !*b) return 1;
  }
  return 0;
}

static void start_or_die(Proc *p, char *const argv[], int to_child) {
  const char *why = NULL;
  if (proc_start(p, argv, to_child, &why)) die("cannot run %s: %s (is ffmpeg installed and on PATH?)", argv[0], why);
}

/* ---- decoding ---- */

struct VideoIn {
  Proc p;
  size_t bytes;
  int status;   /* once the stream ended: ffmpeg's exit status */
  char *path;
};

static double parse_rate(const char *s) {   /* "30000/1001" or "25" */
  char *end;
  double a = strtod(s, &end), b = 1;
  if (*end == '/') b = strtod(end + 1, NULL);
  return b > 0 ? a / b : 0;
}

VideoIn *video_open(const char *path, int *w, int *h, double *fps, int *frames) {
  char *probe[] = {"ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                   "stream=width,height,r_frame_rate,nb_frames:format=duration", "-of", "default=noprint_wrappers=1",
                   "-i", (char *)path, NULL};
  Proc p;
  start_or_die(&p, probe, 0);
  int width = 0, height = 0, nb = 0;
  double rate = 0, duration = 0;
  char line[256];
  while (fgets(line, sizeof line, p.f)) {
    char *eq = strchr(line, '=');
    if (!eq) continue;
    *eq++ = 0;
    if (!strcmp(line, "width")) width = atoi(eq);
    else if (!strcmp(line, "height")) height = atoi(eq);
    else if (!strcmp(line, "r_frame_rate")) rate = parse_rate(eq);
    else if (!strcmp(line, "nb_frames")) nb = atoi(eq);   /* N/A gives 0 */
    else if (!strcmp(line, "duration")) duration = atof(eq);
  }
  int status = proc_wait(&p);
  if (status || width <= 0 || height <= 0) die("cannot read the video %s (ffprobe failed)", path);
  if (rate <= 0 || rate > 1000) die("cannot tell the frame rate of %s", path);
  if (nb <= 0) nb = (int)floor(duration * rate + 0.5);
  if (nb <= 0) die("cannot tell how many frames %s has", path);
  *w = width, *h = height, *fps = rate, *frames = nb;

  VideoIn *v = xmalloc_c(sizeof *v);
  v->bytes = (size_t)width * height * 3;
  v->status = 0;
  v->path = fmt_alloc("%s", path);
  /* passthrough: exactly the decoded frames, none repeated or dropped to match a frame rate; -noautorotate: the size
   * ffprobe reported */
  char *dec[] = {"ffmpeg", "-nostdin", "-v", "error", "-noautorotate", "-i", (char *)path, "-map", "0:v:0", "-fps_mode",
                 "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-", NULL};
  start_or_die(&v->p, dec, 0);
  return v;
}

uint8_t *video_next(VideoIn *v) {
  if (!v->p.f) return NULL;
  uint8_t *rgb = xmalloc_c(v->bytes);
  size_t got = fread(rgb, 1, v->bytes, v->p.f);
  if (got == v->bytes) return rgb;
  free(rgb);
  v->status = proc_wait(&v->p);
  if (!v->status && got) v->status = 1;   /* a cut-off frame */
  return NULL;
}

const char *video_in_error(const VideoIn *v) {
  return v->status ? "ffmpeg failed to decode it" : NULL;
}

void video_in_close(VideoIn *v) {
  if (v->p.f) proc_wait(&v->p);   /* stopped early: closing the pipe ends ffmpeg */
  free(v->path);
  free(v);
}

/* ---- encoding ---- */

struct VideoOut {
  Proc p;
  size_t bytes;
  char *path;
};

static int same_ext(const char *a, const char *b) {
  const char *x = strrchr(a, '.'), *y = strrchr(b, '.');
  if (!x || !y) return 0;
  for (x++, y++; *x && tolower((unsigned char)*x) == tolower((unsigned char)*y); x++, y++) {}
  return !*x && !*y;
}

VideoOut *video_create(const char *path, int w, int h, double fps, const char *audio_from, const char *codec, int quality) {
  char size[32], rate[32];
  snprintf(size, sizeof size, "%dx%d", w, h);
  snprintf(rate, sizeof rate, "%.5f", fps);
  const char *ext = strrchr(path, '.');
  int gif = ext && !strcmp(ext, ".gif");
  char *enc[48], q[16];
  int n = 0;
#define ARG(s) (enc[n++] = (char *)(s))
  ARG("ffmpeg"), ARG("-y"), ARG("-v"), ARG("error");
  ARG("-f"), ARG("rawvideo"), ARG("-pix_fmt"), ARG("rgb24"), ARG("-s"), ARG(size), ARG("-framerate"), ARG(rate), ARG("-i"), ARG("-");
  if (audio_from && !gif) {   /* the first audio track of the source; copied as is if the container stays the same */
    ARG("-i"), ARG(audio_from), ARG("-map"), ARG("0:v"), ARG("-map"), ARG("1:a:0?");
    if (same_ext(path, audio_from)) ARG("-c:a"), ARG("copy");
    ARG("-shortest");
  }
  if (codec) ARG("-c:v"), ARG(codec);
  if (quality >= 0) {   /* CRF for the encoders that have one, else ffmpeg's -q:v scale */
    int crf = codec && (strstr(codec, "264") || strstr(codec, "265") || strstr(codec, "vpx") || strstr(codec, "av1"));
    snprintf(q, sizeof q, "%d", quality);
    ARG(crf ? "-crf" : "-q:v"), ARG(q);
    if (codec && strstr(codec, "vpx")) ARG("-b:v"), ARG("0");   /* constant quality, not a bitrate cap */
  }
  /* yuv420p plays everywhere but needs even sides: pad by a pixel if odd. GIF has its own palette. */
  if (!gif) ARG("-vf"), ARG("pad=ceil(iw/2)*2:ceil(ih/2)*2"), ARG("-pix_fmt"), ARG("yuv420p");
  ARG(path);
  enc[n] = NULL;
#undef ARG
  VideoOut *o = xmalloc_c(sizeof *o);
  o->bytes = (size_t)w * h * 3;
  o->path = fmt_alloc("%s", path);
  start_or_die(&o->p, enc, 1);
  return o;
}

void video_put(VideoOut *o, const uint8_t *rgb) {
  if (fwrite(rgb, 1, o->bytes, o->p.f) != o->bytes) {
    proc_wait(&o->p);
    die("ffmpeg stopped while writing %s", o->path);
  }
}

void video_finish(VideoOut *o) {
  int status = proc_wait(&o->p);
  if (status) die("ffmpeg failed to write %s (exit status %d)", o->path, status);
  free(o->path);
  free(o);
}
