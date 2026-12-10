#include <dlfcn.h>

#include "common.h"
#include "glctx.h"

typedef void *EGLDisplay, *EGLConfig, *EGLContext, *EGLSurface, *EGLDevice;
typedef int32_t EGLint;
typedef unsigned EGLBoolean, EGLenum;

#define EGL_NONE 0x3038
#define EGL_SURFACE_TYPE 0x3033
#define EGL_PBUFFER_BIT 0x0001
#define EGL_RENDERABLE_TYPE 0x3040
#define EGL_OPENGL_BIT 0x0008
#define EGL_OPENGL_API 0x30A2
#define EGL_CONTEXT_MAJOR_VERSION 0x3098
#define EGL_CONTEXT_MINOR_VERSION 0x30FB
#define EGL_CONTEXT_OPENGL_PROFILE_MASK 0x30FD
#define EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT 0x0001
#define EGL_PLATFORM_DEVICE_EXT 0x313F
#define EGL_PLATFORM_SURFACELESS_MESA 0x31DD
#define MAX_DEVICES 16

#define X(ret, name, args) ret(*gl##name) args;
GL_FUNCS(X)
#undef X

static struct {
  EGLDisplay (*getDisplay)(void *);
  EGLBoolean (*initialize)(EGLDisplay, EGLint *, EGLint *);
  EGLBoolean (*bindAPI)(EGLenum);
  EGLBoolean (*chooseConfig)(EGLDisplay, const EGLint *, EGLConfig *, EGLint, EGLint *);
  EGLContext (*createContext)(EGLDisplay, EGLConfig, EGLContext, const EGLint *);
  EGLBoolean (*makeCurrent)(EGLDisplay, EGLSurface, EGLSurface, EGLContext);
  EGLBoolean (*destroyContext)(EGLDisplay, EGLContext);
  EGLBoolean (*terminate)(EGLDisplay);
  void *(*getProc)(const char *);
  EGLDisplay dpy;
  EGLContext ctx;
} egl;

/* Is the current context rendered on the CPU by Mesa or SwiftShader? */
static int is_software(void) {
  const unsigned char *(*getString)(GLenum) = NULL;
  *(void **)&getString = egl.getProc("glGetString");
  const char *r = getString ? (const char *)getString(GL_RENDERER) : NULL;
  return r && (strstr(r, "llvmpipe") || strstr(r, "softpipe") || strstr(r, "SwiftShader"));
}

static const char *try_display(EGLDisplay dpy, int allow_software) {
  EGLint maj, min, n = 0;
  if (!dpy || !egl.initialize(dpy, &maj, &min)) return "eglInitialize failed";
  const EGLint cfg_attr[] = {EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT, EGL_NONE};
  const EGLint ctx_attr[] = {EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION, 3,
                             EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, EGL_NONE};
  EGLConfig cfg;
  EGLContext ctx = NULL;
  const char *err = NULL;
  if (!egl.bindAPI(EGL_OPENGL_API)) err = "eglBindAPI(OpenGL) failed";
  else if (!egl.chooseConfig(dpy, cfg_attr, &cfg, 1, &n) || n < 1) err = "no EGL config";
  else if (!(ctx = egl.createContext(dpy, cfg, NULL, ctx_attr))) err = "cannot create an OpenGL 4.3 core context";
  else if (!egl.makeCurrent(dpy, NULL, NULL, ctx)) err = "eglMakeCurrent failed";
  else if (!allow_software && is_software()) {
    err = "only software OpenGL found";
    egl.makeCurrent(dpy, NULL, NULL, NULL);
  }
  if (err) {
    if (ctx) egl.destroyContext(dpy, ctx);
    egl.terminate(dpy);
    return err;
  }
  egl.dpy = dpy, egl.ctx = ctx;
  return NULL;
}

const char *gl_init(int gpu_id) {
  void *lib = dlopen("libEGL.so.1", RTLD_NOW | RTLD_GLOBAL);
  if (!lib) return "cannot load libEGL.so.1";
#define SYM(field, name) if (!(*(void **)&egl.field = dlsym(lib, name))) return "libEGL is missing " name
  SYM(getDisplay, "eglGetDisplay");
  SYM(initialize, "eglInitialize");
  SYM(bindAPI, "eglBindAPI");
  SYM(chooseConfig, "eglChooseConfig");
  SYM(createContext, "eglCreateContext");
  SYM(makeCurrent, "eglMakeCurrent");
  SYM(destroyContext, "eglDestroyContext");
  SYM(terminate, "eglTerminate");
  SYM(getProc, "eglGetProcAddress");
#undef SYM
  EGLDisplay (*platformDisplay)(EGLenum, void *, const EGLint *) = NULL;
  EGLBoolean (*queryDevices)(EGLint, EGLDevice *, EGLint *) = NULL;
  *(void **)&platformDisplay = egl.getProc("eglGetPlatformDisplayEXT");
  *(void **)&queryDevices = egl.getProc("eglQueryDevicesEXT");
  EGLDevice devs[MAX_DEVICES];
  EGLint ndev = 0;
  if (!platformDisplay || !queryDevices || !queryDevices(MAX_DEVICES, devs, &ndev)) ndev = 0;

  const char *err = "no EGL display";
  if (gpu_id >= 0) {
    if (gpu_id >= ndev) return "no such GPU id";
    err = try_display(platformDisplay(EGL_PLATFORM_DEVICE_EXT, devs[gpu_id], NULL), 1);
  } else {
    /* surfaceless (Mesa picks the GPU), then each device, then the window system's default display. Software renderers
     * are skipped: the CPU backends are far faster than shaders emulated on the CPU. */
    if (platformDisplay) err = try_display(platformDisplay(EGL_PLATFORM_SURFACELESS_MESA, NULL, NULL), 0);
    for (int i = 0; err && i < ndev; i++) err = try_display(platformDisplay(EGL_PLATFORM_DEVICE_EXT, devs[i], NULL), 0);
    if (err) err = try_display(egl.getDisplay(NULL), 0);
  }
  if (err) return err;

#define X(ret, name, args) if (!(*(void **)&gl##name = egl.getProc("gl" #name))) return "missing GL function gl" #name;
  GL_FUNCS(X)
#undef X
  return NULL;
}

#define MAX_PROGS 256
static struct { char *src; GLuint prog; } g_progs[MAX_PROGS];
static int g_nprogs;

GLuint gl_program(const char *body, const char *defines_fmt, ...) {
  char defs[2048];
  va_list ap;
  va_start(ap, defines_fmt);
  int n = vsnprintf(defs, sizeof defs, defines_fmt, ap);
  va_end(ap);
  if (n < 0 || n >= (int)sizeof defs) die("shader defines too long");
  char *src = fmt_alloc("#version 430\n%s%s", defs, body);
  for (int i = 0; i < g_nprogs; i++)
    if (!strcmp(g_progs[i].src, src)) { free(src); return g_progs[i].prog; }

  GLuint sh = glCreateShader(GL_COMPUTE_SHADER);
  glShaderSource(sh, 1, (const GLchar *const *)&src, NULL);
  glCompileShader(sh);
  GLint ok;
  char log[4096];
  glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
  if (!ok) {
    glGetShaderInfoLog(sh, sizeof log, NULL, log);
    die("shader compile failed:\n%s", log);
  }
  GLuint prog = glCreateProgram();
  glAttachShader(prog, sh);
  glLinkProgram(prog);
  glGetProgramiv(prog, GL_LINK_STATUS, &ok);
  if (!ok) {
    glGetProgramInfoLog(prog, sizeof log, NULL, log);
    die("shader link failed:\n%s", log);
  }
  glDeleteShader(sh);
  if (g_nprogs >= MAX_PROGS) die("program cache full");
  g_progs[g_nprogs].src = src;
  g_progs[g_nprogs++].prog = prog;
  return prog;
}

void gl_programs_clear(void) {
  for (int i = 0; i < g_nprogs; i++) glDeleteProgram(g_progs[i].prog), free(g_progs[i].src);
  g_nprogs = 0;
}

GLuint gl_buffer(size_t bytes, const void *data) {
  if (bytes < 16) bytes = 16;
  GLint64 max = 0;
  glGetInteger64v(GL_MAX_SHADER_STORAGE_BLOCK_SIZE, &max);
  if ((GLint64)bytes > max) die("image too large for this GPU: needs a %zu MiB buffer, limit is %lld MiB", bytes >> 20, (long long)(max >> 20));
  while (glGetError() != GL_NO_ERROR) {}
  GLuint b;
  glGenBuffers(1, &b);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, b);
  glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)bytes, data, GL_DYNAMIC_DRAW);
  if (glGetError() != GL_NO_ERROR) die("cannot allocate a %zu MiB GPU buffer", bytes >> 20);
  return b;
}

void gl_shutdown(void) {
  if (!egl.dpy) return;
  gl_programs_clear();
  egl.makeCurrent(egl.dpy, NULL, NULL, NULL);
  egl.destroyContext(egl.dpy, egl.ctx);
  egl.terminate(egl.dpy);
  egl.dpy = NULL;
}
