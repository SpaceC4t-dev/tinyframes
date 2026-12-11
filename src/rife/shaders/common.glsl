#ifndef TTA
#define TTA 0
#endif
#if TTA
// TTA (-x, -z): the network also runs on flipped / transposed copies of the frames (spatial) and on the frames swapped
// at 1 - timestep (temporal), in the orientation of each copy (a "variant"). The flow and mask between blocks are kept
// once, in the canonical orientation; each variant reads them through these maps and adds its block output back
// through them (deconv), averaged over the variants.
// tta: bit 0 flip x, bit 1 flip y, bit 2 transpose (after the flips), bit 3 frames swapped, bit 4 first variant.
uniform int tta;
// variant pixel -> pixel of the canonical cw x ch grid
ivec2 to_canon(int x, int y, int cw, int ch) {
  if ((tta & 4) != 0) { int t = x; x = y; y = t; }
  if ((tta & 1) != 0) x = cw - 1 - x;
  if ((tta & 2) != 0) y = ch - 1 - y;
  return ivec2(x, y);
}
// the two flow vectors (frame 0, frame 1), canonical -> variant and back
vec4 flow_to_variant(vec4 f) {
  if ((tta & 8) != 0) f = f.zwxy;
  if ((tta & 1) != 0) f.xz = -f.xz;
  if ((tta & 2) != 0) f.yw = -f.yw;
  if ((tta & 4) != 0) f = f.yxwz;
  return f;
}
vec4 flow_to_canon(vec4 f) {
  if ((tta & 4) != 0) f = f.yxwz;
  if ((tta & 1) != 0) f.xz = -f.xz;
  if ((tta & 2) != 0) f.yw = -f.yw;
  if ((tta & 8) != 0) f = f.zwxy;
  return f;
}
// the mask logit weights frame 0: swapping the frames negates it
float mask_sign() { return (tta & 8) != 0 ? -1.0 : 1.0; }
#endif
#ifndef NO_FRAMES
// W x H: the grid this shader works on; CW x CH: the canonical frame (they differ only for a transposed TTA variant)
#ifndef CW
#define CW W
#define CH H
#endif
layout(std430, binding = 4) readonly buffer Img0 { uint img0[]; };
layout(std430, binding = 5) readonly buffer Img1 { uint img1[]; };
// The IFBlock outputs, one after another: block b at vec4 offset ROb, 2 planes of (CH/Sb) x (CW/Sb): flow residual
// (f0x, f0y, f1x, f1y) and (mask residual, 0, 0, 0). The flow and mask so far are never stored at full resolution: they
// are summed from these where they are needed (bilinear upsample, align_corners=False; flow x Sb).
layout(std430, binding = 6) readonly buffer Res { vec4 res[]; };
void add_block(int x, int y, int sb, int ro, inout vec4 f, inout float m) {
  if (sb == 1) { f += res[ro + y * CW + x]; m += res[ro + CH * CW + y * CW + x].x; return; }
  int WL = CW / sb, HL = CH / sb, n = HL * WL;
  float sx = max((float(x) + 0.5) / float(sb) - 0.5, 0.0), sy = max((float(y) + 0.5) / float(sb) - 0.5, 0.0);
  int x0 = int(sx), y0 = int(sy); int x1 = min(x0 + 1, WL - 1), y1 = min(y0 + 1, HL - 1);
  float ax = sx - float(x0), ay = sy - float(y0);
  int i00 = ro + y0 * WL + x0, i01 = ro + y0 * WL + x1, i10 = ro + y1 * WL + x0, i11 = ro + y1 * WL + x1;
  f += mix(mix(res[i00], res[i01], ax), mix(res[i10], res[i11], ax), ay) * float(sb);
  m += mix(mix(res[n + i00].x, res[n + i01].x, ax), mix(res[n + i10].x, res[n + i11].x, ax), ay);
}
// flow and mask logit after the first `nb` blocks, at canonical full-res pixel (x, y)
void flow_mask(int x, int y, int nb, out vec4 f, out float m) {
  f = vec4(0.0); m = 0.0;
  if (nb > 0) add_block(x, y, S0, RO0, f, m);
  if (nb > 1) add_block(x, y, S1, RO1, f, m);
  if (nb > 2) add_block(x, y, S2, RO2, f, m);
  if (nb > 3) add_block(x, y, S3, RO3, f, m);
}
#if TTA
vec4 px0(int x, int y) { ivec2 p = to_canon(x, y, CW, CH); return unpackUnorm4x8(img0[p.y * CW + p.x]); }
vec4 px1(int x, int y) { ivec2 p = to_canon(x, y, CW, CH); return unpackUnorm4x8(img1[p.y * CW + p.x]); }
#else
vec4 px0(int x, int y) { return unpackUnorm4x8(img0[y * W + x]); }
vec4 px1(int x, int y) { return unpackUnorm4x8(img1[y * W + x]); }
#endif
// backward warp == grid_sample(bilinear, border, align_corners=True), flow in pixels
#define WARP(PX, fx, fy) { \
  float gx = clamp(float(x) + fx, 0.0, float(W - 1)), gy = clamp(float(y) + fy, 0.0, float(H - 1)); \
  int x0 = int(floor(gx)), y0 = int(floor(gy)); int x1 = min(x0 + 1, W - 1), y1 = min(y0 + 1, H - 1); \
  float ax = gx - float(x0), ay = gy - float(y0); \
  res = mix(mix(PX(x0, y0), PX(x1, y0), ax), mix(PX(x0, y1), PX(x1, y1), ax), ay); }
vec3 warp0(int x, int y, vec2 f) { vec4 res; WARP(px0, f.x, f.y) return res.rgb; }
vec3 warp1(int x, int y, vec2 f) { vec4 res; WARP(px1, f.x, f.y) return res.rgb; }
#endif
