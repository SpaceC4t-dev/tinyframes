/* Unit test of the PNG encoder (src/common/png.c): each image is encoded, decoded with stb_image, and must come back
 * exactly. Covers the cases its deflate treats apart: runs past 258 bytes, incompressible data (stored blocks, also past
 * 64 KiB), tiny and odd sizes, RGBA, strided rows, and several Huffman blocks. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#include "png.h"

static unsigned g_seed = 12345;
static unsigned rnd(void) { return g_seed = g_seed * 1103515245u + 12345u, g_seed >> 16; }

static int failed, checks;

static void check(const char *name, int w, int h, int ch, int pad, int kind) {
  size_t stride = (size_t)w * ch + (size_t)pad;
  uint8_t *px = malloc(stride * (size_t)h + 1);
  for (int y = 0; y < h; y++)
    for (size_t i = 0; i < stride; i++) {
      uint8_t v;
      switch (kind) {
        case 0: v = 77; break;                                                    /* flat: long runs */
        case 1: v = (uint8_t)rnd(); break;                                        /* noise: stored blocks */
        case 2: v = (uint8_t)(i / (size_t)ch + (size_t)y * 3 + i % (size_t)ch * 40); break;   /* gradients */
        default: v = (y / 7 + (int)(i / 50)) % 3 ? (uint8_t)(rnd() & 7) : (uint8_t)(rnd()); break;   /* mixed */
      }
      px[(size_t)y * stride + i] = v;
    }
  size_t len;
  uint8_t *png = png_encode(px, w, h, ch, stride, &len);
  int w2 = 0, h2 = 0, c2, ok = png != NULL;
  uint8_t *back = ok ? stbi_load_from_memory(png, (int)len, &w2, &h2, &c2, ch) : NULL;
  ok = back && w2 == w && h2 == h && c2 == ch;
  for (int y = 0; ok && y < h; y++) ok = !memcmp(back + (size_t)y * w * ch, px + (size_t)y * stride, (size_t)w * ch);
  checks++;
  if (!ok) {
    failed++;
    printf("FAIL  png %s (%dx%dx%d)%s%s\n", name, w, h, ch, back ? "" : ": ", back ? "" : stbi_failure_reason());
  }
  free(px), free(png), stbi_image_free(back);
}

int main(void) {
  for (int ch = 3; ch <= 4; ch++) {
    check("1x1", 1, 1, ch, 0, 1);
    check("1 column", 1, 300, ch, 0, 2);
    check("1 row", 1000, 1, ch, 0, 3);
    check("flat", 333, 211, ch, 0, 0);
    check("flat, wide (runs past 258)", 4000, 3, ch, 0, 0);
    check("noise (stored blocks)", 257, 129, ch, 0, 1);
    check("noise past 64 KiB a block", 700, 600, ch, 0, 1);
    check("gradients", 640, 360, ch, 0, 2);
    check("mixed, several Huffman blocks", 1280, 720, ch, 0, 3);
    check("strided rows", 101, 77, ch, 13, 3);
  }
  printf("png tests: %d checks, %d failed\n", checks, failed);
  return failed != 0;
}
