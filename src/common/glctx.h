/* Headless OpenGL 4.3 compute context, shared by tinyrife and tinyesrgan (glctx.c).
 * No GL headers. Linux: nothing to link, libEGL is dlopen()ed and every GL entry point comes from eglGetProcAddress.
 * Windows: WGL on a hidden window, entry points from wglGetProcAddress (opengl32.dll for the OpenGL 1.1 ones). */
#ifndef GLCTX_H
#define GLCTX_H

#include <stddef.h>
#include <stdint.h>
#include "common.h"   /* PRINTF_LIKE */

typedef unsigned GLuint, GLenum, GLbitfield;
typedef int GLint, GLsizei;
typedef intptr_t GLsizeiptr, GLintptr;
typedef char GLchar;
typedef int64_t GLint64;
typedef uint64_t GLuint64;

#define GL_NO_ERROR 0
#define GL_COMPUTE_SHADER 0x91B9
#define GL_COMPILE_STATUS 0x8B81
#define GL_LINK_STATUS 0x8B82
#define GL_SHADER_STORAGE_BUFFER 0x90D2
#define GL_MAX_SHADER_STORAGE_BLOCK_SIZE 0x90DE
#define GL_DYNAMIC_DRAW 0x88E8
#define GL_ALL_BARRIER_BITS 0xFFFFFFFFu
#define GL_TIME_ELAPSED 0x88BF
#define GL_QUERY_RESULT 0x8866
#define GL_RENDERER 0x1F01

#define GL_FUNCS(X)                                                                                                    \
  X(GLuint, CreateShader, (GLenum)) X(void, ShaderSource, (GLuint, GLsizei, const GLchar *const *, const GLint *))     \
  X(void, CompileShader, (GLuint)) X(void, GetShaderiv, (GLuint, GLenum, GLint *))                                     \
  X(void, GetShaderInfoLog, (GLuint, GLsizei, GLsizei *, GLchar *)) X(GLuint, CreateProgram, (void))                   \
  X(void, AttachShader, (GLuint, GLuint)) X(void, LinkProgram, (GLuint))                                               \
  X(void, GetProgramiv, (GLuint, GLenum, GLint *)) X(void, GetProgramInfoLog, (GLuint, GLsizei, GLsizei *, GLchar *))  \
  X(void, DeleteShader, (GLuint)) X(void, DeleteProgram, (GLuint)) X(void, UseProgram, (GLuint))                       \
  X(GLint, GetUniformLocation, (GLuint, const GLchar *)) X(void, Uniform1f, (GLint, float))                            \
  X(void, Uniform1i, (GLint, GLint)) X(void, Uniform2i, (GLint, GLint, GLint))                                         \
  X(void, Uniform4i, (GLint, GLint, GLint, GLint, GLint)) X(void, GenBuffers, (GLsizei, GLuint *))                     \
  X(void, DeleteBuffers, (GLsizei, const GLuint *))                                                                    \
  X(void, BindBuffer, (GLenum, GLuint)) X(void, BindBufferBase, (GLenum, GLuint, GLuint))                              \
  X(void, BufferData, (GLenum, GLsizeiptr, const void *, GLenum))                                                      \
  X(void, BufferSubData, (GLenum, GLintptr, GLsizeiptr, const void *))                                                 \
  X(void, GetBufferSubData, (GLenum, GLintptr, GLsizeiptr, void *))                                                    \
  X(void, DispatchCompute, (GLuint, GLuint, GLuint)) X(void, MemoryBarrier, (GLbitfield)) X(void, Finish, (void))      \
  X(void, Flush, (void)) X(GLenum, GetError, (void)) X(void, GetInteger64v, (GLenum, GLint64 *))                       \
  X(void, GenQueries, (GLsizei, GLuint *)) X(void, BeginQuery, (GLenum, GLuint)) X(void, EndQuery, (GLenum))           \
  X(void, DeleteQueries, (GLsizei, const GLuint *))                                                                    \
  X(void, GetQueryObjectui64v, (GLuint, GLenum, GLuint64 *)) X(const unsigned char *, GetString, (GLenum))

#define X(ret, name, args) extern ret(*gl##name) args;
GL_FUNCS(X)
#undef X

/* Make a GL 4.3 core context current. gpu_id -1 picks a hardware GPU, N >= 0 is the N-th EGL device. No display server
 * is needed. Returns NULL on success, else why it failed. */
const char *gl_init(int gpu_id);
void gl_shutdown(void);   /* releases the context and with it every GL object */

/* Compile (once per distinct source) a compute shader: "#version 430", then the printf-formatted #define lines, then body. */
PRINTF_LIKE(2, 3) GLuint gl_program(const char *body, const char *defines_fmt, ...);
void gl_programs_clear(void);

GLuint gl_buffer(size_t bytes, const void *data);   /* shader storage buffer; dies if it cannot be allocated */

static inline int cdiv(int a, int b) { return (a + b - 1) / b; }

#endif
