#ifndef TTA
#define TTA 0
#endif
#if TTA
// TTA (-x): the network also runs on the tile flipped and transposed (8 orientations, "variants"), and the outputs are
// averaged in the tile's own orientation. tta: bit 0 flip x, bit 1 flip y, bit 2 transpose (after the flips), bit 4
// first variant.
uniform int tta;
// variant pixel -> pixel of the canonical cw x ch grid
ivec2 to_canon(int x, int y, int cw, int ch) {
  if ((tta & 4) != 0) { int t = x; x = y; y = t; }
  if ((tta & 1) != 0) x = cw - 1 - x;
  if ((tta & 2) != 0) y = ch - 1 - y;
  return ivec2(x, y);
}
#endif
