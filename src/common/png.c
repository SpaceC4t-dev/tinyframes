/* Fast PNG encoder: see png.h. Format references: PNG (ISO/IEC 15948), zlib (RFC 1950), deflate (RFC 1951). */
#include <stdlib.h>
#include <string.h>

#include "png.h"

/* ------------------------------------------------------------------ output with a bit writer */

typedef struct {
  uint8_t *buf;
  size_t len, cap;
  uint64_t bits;   /* pending bits, least significant first, as deflate packs them */
  int nbits;
  int oom;
} Out;

static int reserve(Out *o, size_t more) {
  if (o->oom) return 0;
  if (o->len + more <= o->cap) return 1;
  size_t cap = o->cap ? o->cap : 1 << 16;
  while (cap < o->len + more) cap *= 2;
  uint8_t *b = realloc(o->buf, cap);
  if (!b) return o->oom = 1, 0;
  o->buf = b, o->cap = cap;
  return 1;
}

static void put_byte(Out *o, uint8_t b) { o->buf[o->len++] = b; }   /* after reserve() */

static void put_be32(Out *o, uint32_t v) {
  put_byte(o, (uint8_t)(v >> 24)), put_byte(o, (uint8_t)(v >> 16)), put_byte(o, (uint8_t)(v >> 8)), put_byte(o, (uint8_t)v);
}

/* n <= 32 bits; space was reserved by the caller */
static inline void put_bits(Out *o, uint32_t v, int n) {
  o->bits |= (uint64_t)v << o->nbits;
  o->nbits += n;
  while (o->nbits >= 8) {
    o->buf[o->len++] = (uint8_t)o->bits;
    o->bits >>= 8, o->nbits -= 8;
  }
}

static void flush_bits(Out *o) {   /* to a byte boundary */
  if (o->nbits > 0) put_bits(o, 0, 8 - o->nbits);
}

/* ------------------------------------------------------------------ checksums */

typedef struct { uint32_t t[8][256]; } Crc;   /* slicing-by-8 tables, built per image: cheap next to the encoding */

static void crc_init(Crc *c) {
  for (uint32_t i = 0; i < 256; i++) {
    uint32_t r = i;
    for (int k = 0; k < 8; k++) r = r & 1 ? 0xEDB88320u ^ (r >> 1) : r >> 1;
    c->t[0][i] = r;
  }
  for (int s = 1; s < 8; s++)
    for (int i = 0; i < 256; i++) c->t[s][i] = (c->t[s - 1][i] >> 8) ^ c->t[0][c->t[s - 1][i] & 0xFF];
}

static uint32_t crc32_of(const Crc *c, const uint8_t *p, size_t n) {
  uint32_t r = 0xFFFFFFFFu;
  for (; n >= 8; p += 8, n -= 8) {
    uint32_t a = r ^ (p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24);
    r = c->t[7][a & 0xFF] ^ c->t[6][(a >> 8) & 0xFF] ^ c->t[5][(a >> 16) & 0xFF] ^ c->t[4][a >> 24] ^
        c->t[3][p[4]] ^ c->t[2][p[5]] ^ c->t[1][p[6]] ^ c->t[0][p[7]];
  }
  while (n--) r = c->t[0][(r ^ *p++) & 0xFF] ^ (r >> 8);
  return r ^ 0xFFFFFFFFu;
}

static void adler_update(uint32_t *a, uint32_t *b, const uint8_t *p, size_t n) {
  while (n > 0) {
    size_t k = n < 5552 ? n : 5552;   /* the most bytes before the sums can overflow 32 bits */
    n -= k;
    while (k--) *a += *p++, *b += *a;
    *a %= 65521, *b %= 65521;
  }
}

/* ------------------------------------------------------------------ Huffman codes */

/* Code lengths for n symbols from their frequencies, at most maxbits long. At least two symbols get a code, so that
 * the code is complete, as every inflater accepts. */
static void huff_lengths(const uint32_t *freq_in, int n, int maxbits, uint8_t *len) {
  uint32_t freq[288];
  int sym[288], nsym = 0;
  memcpy(freq, freq_in, (size_t)n * sizeof *freq);
  for (int i = 0; i < n; i++) len[i] = 0;
  for (int i = 0; i < n && nsym < 2; i++)
    if (!freq[i]) continue; else nsym++;
  for (int i = 0; nsym < 2 && i < n; i++)   /* too few symbols used: add some */
    if (!freq[i]) freq[i] = 1, nsym++;
  for (;;) {
    nsym = 0;
    for (int i = 0; i < n; i++)
      if (freq[i]) sym[nsym++] = i;
    /* sort by frequency (insertion sort: n <= 288) */
    for (int i = 1; i < nsym; i++) {
      int s = sym[i], j = i;
      while (j > 0 && freq[sym[j - 1]] > freq[s]) sym[j] = sym[j - 1], j--;
      sym[j] = s;
    }
    /* two-queue Huffman: leaves in sym order, internal nodes in creation order (also sorted) */
    uint64_t w[576];
    int parent[576], depth[576];
    for (int i = 0; i < nsym; i++) w[i] = freq[sym[i]];
    int leaf = 0, node = nsym, inode = nsym;
    while (node < 2 * nsym - 1) {
      int pick[2];
      for (int k = 0; k < 2; k++) {
        if (leaf < nsym && (inode >= node || w[leaf] <= w[inode])) pick[k] = leaf++;
        else pick[k] = inode++;
      }
      w[node] = w[pick[0]] + w[pick[1]];
      parent[pick[0]] = parent[pick[1]] = node;
      node++;
    }
    int root = 2 * nsym - 2, maxd = 0;
    depth[root] = 0;
    for (int i = root - 1; i >= 0; i--) {
      depth[i] = depth[parent[i]] + 1;
      if (i < nsym && depth[i] > maxd) maxd = depth[i];
    }
    if (maxd <= maxbits) {
      for (int i = 0; i < nsym; i++) len[sym[i]] = (uint8_t)depth[i];
      return;
    }
    for (int i = 0; i < n; i++)   /* too deep: flatten the distribution and try again */
      if (freq[i]) freq[i] = (freq[i] >> 1) | 1;
  }
}

/* Canonical codes for the lengths (RFC 1951 3.2.2), bit-reversed for writing least significant bit first. */
static void huff_codes(const uint8_t *len, int n, uint16_t *code) {
  int count[16] = {0}, next[16];
  for (int i = 0; i < n; i++) count[len[i]]++;
  count[0] = 0;
  for (int b = 1, c = 0; b < 16; b++) c = (c + count[b - 1]) << 1, next[b] = c;
  for (int i = 0; i < n; i++) {
    if (!len[i]) { code[i] = 0; continue; }
    unsigned c = (unsigned)next[len[i]]++, r = 0;
    for (int k = 0; k < len[i]; k++) r = (r << 1) | ((c >> k) & 1);
    code[i] = (uint16_t)r;
  }
}

/* ------------------------------------------------------------------ deflate */

static const uint16_t LEN_BASE[29] = {3,  4,  5,  6,  7,  8,  9,  10, 11,  13,  15,  17,  19,  23, 27,
                                      31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
static const uint8_t LEN_EXTRA[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
static const uint8_t CL_ORDER[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};

typedef struct {
  uint8_t sym[259], extra[259];   /* match length -> length symbol - 257, extra bit count */
  uint16_t extra_val[259];
} LenTab;

static void lentab_init(LenTab *t) {
  for (int s = 0; s < 29; s++) {
    int hi = s == 28 ? 258 : (s == 27 ? 257 : LEN_BASE[s + 1] - 1);   /* 258 has its own code */
    for (int l = LEN_BASE[s]; l <= hi && l <= 258; l++)
      t->sym[l] = (uint8_t)s, t->extra[l] = LEN_EXTRA[s], t->extra_val[l] = (uint16_t)(l - LEN_BASE[s]);
  }
}

/* Tokens: a literal byte (< 256) or 256 + a match length (3..258) at distance 1. */
static size_t tokenize(const uint8_t *d, size_t n, int *prev, uint16_t *tok) {
  size_t nt = 0, i = 0;
  while (i < n) {
    if (*prev >= 0 && d[i] == *prev) {
      size_t r = 1;
      while (r < 258 && i + r < n && d[i + r] == *prev) r++;
      if (r >= 3) {
        tok[nt++] = (uint16_t)(256 + r);
        i += r;
        continue;
      }
    }
    *prev = d[i];
    tok[nt++] = d[i++];
  }
  return nt;
}

/* One deflate block of raw bytes d[0..n), tokenized as tok[0..nt): Huffman-coded, or stored if that is smaller. */
static void deflate_block(Out *o, const uint8_t *d, size_t n, const uint16_t *tok, size_t nt, int final,
                          const LenTab *lt) {
  uint32_t lfreq[286] = {0}, dfreq[2] = {1, 0};
  for (size_t i = 0; i < nt; i++) lfreq[tok[i] < 256 ? tok[i] : 257 + lt->sym[tok[i] - 256]]++;
  lfreq[256] = 1;   /* end of block */
  uint8_t llen[286], dlen[2];
  uint16_t lcode[286], dcode[2];
  huff_lengths(lfreq, 286, 15, llen);
  huff_lengths(dfreq, 2, 15, dlen);   /* distance 1 only: two 1-bit codes, one unused */
  huff_codes(llen, 286, lcode);
  huff_codes(dlen, 2, dcode);

  /* code lengths of both alphabets, run-length coded with symbols 16, 17 and 18 */
  int hlit = 286;
  while (hlit > 257 && !llen[hlit - 1]) hlit--;
  uint8_t all[288];
  memcpy(all, llen, (size_t)hlit), all[hlit] = dlen[0], all[hlit + 1] = dlen[1];
  int nall = hlit + 2;
  uint8_t cl[320], clx[320];   /* code-length symbols and their extra values */
  int ncl = 0;
  uint32_t cfreq[19] = {0};
  for (int i = 0; i < nall;) {
    int v = all[i], r = 1;
    while (i + r < nall && all[i + r] == v) r++;
    i += r;
    if (v == 0 && r >= 3) {
      while (r >= 11) { int k = r < 138 ? r : 138; cl[ncl] = 18, clx[ncl++] = (uint8_t)(k - 11), r -= k; }
      if (r >= 3) cl[ncl] = 17, clx[ncl++] = (uint8_t)(r - 3), r = 0;
    } else if (r >= 4) {
      cl[ncl] = (uint8_t)v, clx[ncl++] = 0, r--;
      while (r >= 3) { int k = r < 6 ? r : 6; cl[ncl] = 16, clx[ncl++] = (uint8_t)(k - 3), r -= k; }
    }
    while (r-- > 0) cl[ncl] = (uint8_t)v, clx[ncl++] = 0;
  }
  for (int i = 0; i < ncl; i++) cfreq[cl[i]]++;
  uint8_t clen[19];
  uint16_t ccode[19];
  huff_lengths(cfreq, 19, 7, clen);
  huff_codes(clen, 19, ccode);
  int hclen = 19;
  while (hclen > 4 && !clen[CL_ORDER[hclen - 1]]) hclen--;

  /* size in bits either way */
  uint64_t bits = 3 + 5 + 5 + 4 + 3 * (uint64_t)hclen;
  static const uint8_t CL_EXTRA[19] = {[16] = 2, [17] = 3, [18] = 7};
  for (int i = 0; i < 19; i++) bits += (uint64_t)cfreq[i] * (clen[i] + CL_EXTRA[i]);
  for (int s = 0; s < 286; s++) bits += (uint64_t)lfreq[s] * llen[s];
  for (int s = 0; s < 29; s++) bits += (uint64_t)lfreq[257 + s] * (LEN_EXTRA[s] + dlen[0]);
  uint64_t stored = 8 * ((uint64_t)n + 5 * ((n + 65534) / 65535 + (n == 0)) + 1);

  if (stored <= bits) {
    if (!reserve(o, n + 5 * (n / 65535 + 2) + 8)) return;
    size_t off = 0;
    do {
      size_t k = n - off < 65535 ? n - off : 65535;
      put_bits(o, (final && off + k == n) ? 1 : 0, 1), put_bits(o, 0, 2);
      flush_bits(o);
      put_byte(o, (uint8_t)k), put_byte(o, (uint8_t)(k >> 8)), put_byte(o, (uint8_t)~k), put_byte(o, (uint8_t)(~k >> 8));
      memcpy(o->buf + o->len, d + off, k), o->len += k;
      off += k;
    } while (off < n);
    return;
  }

  if (!reserve(o, (size_t)(bits / 8) + 16)) return;
  put_bits(o, final, 1), put_bits(o, 2, 2);
  put_bits(o, (uint32_t)(hlit - 257), 5), put_bits(o, 1, 5), put_bits(o, (uint32_t)(hclen - 4), 4);
  for (int i = 0; i < hclen; i++) put_bits(o, clen[CL_ORDER[i]], 3);
  for (int i = 0; i < ncl; i++) {
    put_bits(o, ccode[cl[i]], clen[cl[i]]);
    if (cl[i] >= 16) put_bits(o, clx[i], CL_EXTRA[cl[i]]);
  }
  for (size_t i = 0; i < nt; i++) {
    unsigned t = tok[i];
    if (t < 256) {
      put_bits(o, lcode[t], llen[t]);
    } else {
      unsigned l = t - 256, s = 257 + lt->sym[l];
      put_bits(o, lcode[s], llen[s]);
      if (lt->extra[l]) put_bits(o, lt->extra_val[l], lt->extra[l]);
      put_bits(o, dcode[0], dlen[0]);
    }
  }
  put_bits(o, lcode[256], llen[256]);
}

/* ------------------------------------------------------------------ PNG */

static void paeth_row(const uint8_t *cur, const uint8_t *up, size_t n, int bpp, uint8_t *out) {
  for (int i = 0; i < bpp; i++) out[i] = (uint8_t)(cur[i] - up[i]);   /* no left neighbor: Paeth picks up */
  for (size_t i = (size_t)bpp; i < n; i++) {
    int a = cur[i - bpp], b = up[i], c = up[i - bpp];
    int pa = abs(b - c), pb = abs(a - c), pc = abs(a + b - 2 * c);
    int p = (pa <= pb && pa <= pc) ? a : (pb <= pc ? b : c);
    out[i] = (uint8_t)(cur[i] - p);
  }
}

static void chunk_end(Out *o, size_t start, const Crc *crc) {   /* start: offset of the chunk's length field */
  size_t n = o->len - start - 8;
  uint8_t *p = o->buf + start;
  p[0] = (uint8_t)(n >> 24), p[1] = (uint8_t)(n >> 16), p[2] = (uint8_t)(n >> 8), p[3] = (uint8_t)n;
  put_be32(o, crc32_of(crc, o->buf + start + 4, n + 4));
}

uint8_t *png_encode(const uint8_t *px, int w, int h, int channels, size_t stride, size_t *len) {
  Out o = {0};
  Crc *crc = malloc(sizeof *crc);
  LenTab *lt = malloc(sizeof *lt);
  size_t rowbytes = (size_t)w * channels, line = rowbytes + 1;
  int rows_per_block = (int)((1u << 18) / line) + 1;   /* about 256 KiB of filtered data per Huffman table */
  size_t blockbytes = line * (size_t)rows_per_block;
  uint8_t *filt = malloc(blockbytes), *zero = calloc(rowbytes + 1, 1);
  uint16_t *tok = malloc(blockbytes * sizeof *tok);
  if (!crc || !lt || !filt || !zero || !tok || !reserve(&o, 64)) goto fail;
  crc_init(crc);
  lentab_init(lt);

  static const uint8_t SIG[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
  memcpy(o.buf, SIG, 8), o.len = 8;
  size_t at = o.len;
  put_be32(&o, 0), memcpy(o.buf + o.len, "IHDR", 4), o.len += 4;
  put_be32(&o, (uint32_t)w), put_be32(&o, (uint32_t)h);
  put_byte(&o, 8), put_byte(&o, channels == 4 ? 6 : 2), put_byte(&o, 0), put_byte(&o, 0), put_byte(&o, 0);
  chunk_end(&o, at, crc);

  at = o.len;
  put_be32(&o, 0), memcpy(o.buf + o.len, "IDAT", 4), o.len += 4;
  put_byte(&o, 0x78), put_byte(&o, 0x01);   /* zlib: deflate, 32 KiB window, fastest */
  uint32_t a1 = 1, a2 = 0;
  int prev = -1;
  for (int y0 = 0; y0 < h; y0 += rows_per_block) {
    int y1 = y0 + rows_per_block < h ? y0 + rows_per_block : h;
    size_t n = 0;
    for (int y = y0; y < y1; y++, n += line) {
      filt[n] = 4;   /* Paeth */
      paeth_row(px + (size_t)y * stride, y ? px + (size_t)(y - 1) * stride : zero, rowbytes, channels, filt + n + 1);
    }
    adler_update(&a1, &a2, filt, n);
    size_t nt = tokenize(filt, n, &prev, tok);
    deflate_block(&o, filt, n, tok, nt, y1 == h, lt);
  }
  if (h == 0) deflate_block(&o, filt, 0, tok, 0, 1, lt);
  if (!reserve(&o, 32)) goto fail;
  flush_bits(&o);
  put_be32(&o, (a2 << 16) | a1);
  chunk_end(&o, at, crc);

  at = o.len;
  put_be32(&o, 0), memcpy(o.buf + o.len, "IEND", 4), o.len += 4;
  chunk_end(&o, at, crc);
  if (o.oom) goto fail;
  free(crc), free(lt), free(filt), free(zero), free(tok);
  *len = o.len;
  return o.buf;
fail:
  free(crc), free(lt), free(filt), free(zero), free(tok), free(o.buf);
  return NULL;
}
