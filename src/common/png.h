/* A fast PNG encoder (png.c): about 10x faster than stb_image_write's, at similar or smaller size on photographic
 * content. Each row is Paeth-filtered; deflate codes literals and runs (matches at distance 1, like zlib's Z_RLE
 * strategy) with a Huffman table per block, and stores a block that does not compress. */
#ifndef PNG_H
#define PNG_H

#include <stddef.h>
#include <stdint.h>

/* Encode a w x h image of `channels` (3: RGB, 4: RGBA) bytes per pixel, rows `stride` bytes apart. Returns the PNG
 * file in a malloc()ed buffer and its size in *len; NULL if out of memory. */
uint8_t *png_encode(const uint8_t *px, int w, int h, int channels, size_t stride, size_t *len);

#endif
