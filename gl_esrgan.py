"""Real-ESRGAN (RealESRGAN_x4plus, realesr-animevideov3) with OpenGL 4.3 core compute shaders, fp32 only, no extensions.

Tensor layout ("pack4"): SSBO of vec4, index ((c4 * H + y) * W + x), 4 channels per vec4. Channel concatenation is a
contiguous range of planes, so the RRDB dense blocks write each conv's output straight into its slice of one buffer.
Output images: SSBO of uint (RGBA8, packUnorm4x8) at full output resolution; tiles write into it directly.
"""
from __future__ import annotations
import ctypes, ctypes.util, os, numpy as np, moderngl
from pth_weights import load_pth

def _gl_flush():
  # moderngl has no glFlush. Mesa queues every dispatch into one GPU submission until a sync point, and the kernel kills
  # a submission that runs longer than its job timeout (amdgpu gfx: 2 s by default), so long runs are split by flushing.
  for name in ("libOpenGL.so.0", "libGL.so.1", ctypes.util.find_library("GL")):
    try: return ctypes.CDLL(name).glFlush
    except (OSError, TypeError): pass
  return lambda: None
glFlush = _gl_flush()
FLUSH_FLOPS = 100e9   # submit roughly every ~0.1 s of GPU work on a ~1 TFLOP/s iGPU

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = {
  "x4plus": os.path.join(HERE, "ext/weights/RealESRGAN_x4plus.pth"),
  "animevideov3": os.path.join(HERE, "ext/weights/realesr-animevideov3.pth"),
}
SCALE = 4
HEADER = "#version 430\n"

# ---------------------------------------------------------------- shaders

# 3x3 conv, stride 1, zero padding, optional nearest 2x upsample of the input (UP=2), fused epilogue:
#   r = act(conv(x) + b) * AS  [+ R1S * res1]  [+ res2]
# OUT 0: vec4 planes at plane offset OCO.  OUT 1: RGBA8 (first 3 channels).  OUT 2: PixelShuffle(4) of 48 channels plus
# nearest 4x of the input image (SRVGGNetCompact tail), RGBA8.  RGBA8 outputs go to a full-size image at `dst_off`,
# clipped to the tile's valid region `valid` (x0, y0, x1, y1 in tile output pixels).
CONV_SRC = """
layout(local_size_x = LX, local_size_y = LY, local_size_z = 1) in;
layout(std430, binding = 0) readonly buffer In  { vec4 inp[]; };
layout(std430, binding = 1) readonly buffer Wt  { mat4 wt[]; };    // [oc4][ic4][9], column i = input ch i
layout(std430, binding = 2) readonly buffer Bs  { vec4 bias[]; };  // [oc4]
#if OUT == 0
layout(std430, binding = 3) writeonly buffer Out { vec4 outp[]; };
#else
layout(std430, binding = 3) writeonly buffer Out { uint outp[]; };
uniform ivec2 dst_off; uniform ivec4 valid; uniform int dst_w;
#endif
#if R1
layout(std430, binding = 4) readonly buffer Res1 { vec4 res1[]; };
#endif
#if R2
layout(std430, binding = 5) readonly buffer Res2 { vec4 res2[]; };
#endif
#if ACT == 2
layout(std430, binding = 6) readonly buffer Slope { vec4 slope[]; };
#endif
#if OUT == 2
layout(std430, binding = 7) readonly buffer Img { vec4 img[]; };
#endif
const int HP = HI / UP, WP = WI / UP;   // physical input size

void main() {
  int ox0 = int(gl_GlobalInvocationID.x) * PX;
  int oy = int(gl_GlobalInvocationID.y);
  int og0 = int(gl_WorkGroupID.z) * OT;          // workgroup-uniform -> scalar weight loads
  if (oy >= HI || ox0 >= WI) return;
  vec4 acc[OT][PX];
  for (int t = 0; t < OT; t++) for (int p = 0; p < PX; p++) acc[t][p] = bias[og0 + t];
  for (int ic = 0; ic < IC4; ic++) {
    for (int ky = 0; ky < 3; ky++) {
      int iy = oy - 1 + ky;
      if (iy < 0 || iy >= HI) continue;
      int rowbase = ((ICO + ic) * HP + iy / UP) * WP;
      for (int kx = 0; kx < 3; kx++) {
        vec4 v[PX];
        for (int p = 0; p < PX; p++) {
          int ix = ox0 + p - 1 + kx;
          v[p] = (ix >= 0 && ix < WI) ? inp[rowbase + ix / UP] : vec4(0.0);
        }
        for (int t = 0; t < OT; t++) {
          mat4 w = wt[((og0 + t) * IC4 + ic) * 9 + ky * 3 + kx];
          for (int p = 0; p < PX; p++) acc[t][p] += w * v[p];
        }
      }
    }
  }
  for (int p = 0; p < PX; p++) {
    int ox = ox0 + p;
    if (ox >= WI) break;
    for (int t = 0; t < OT; t++) {
      vec4 r = acc[t][p];
#if ACT == 1
      r = max(r, 0.2 * r);
#elif ACT == 2
      r = max(r, 0.0) + slope[og0 + t] * min(r, 0.0);
#endif
      r *= AS;
#if R1
      r += R1S * res1[((R1O + og0 + t) * HI + oy) * WI + ox];
#endif
#if R2
      r += res2[((R2O + og0 + t) * HI + oy) * WI + ox];
#endif
      acc[t][p] = r;
    }
#if OUT == 0
    for (int t = 0; t < OT; t++) outp[((OCO + og0 + t) * HI + oy) * WI + ox] = acc[t][p];
#elif OUT == 1
    if (ox >= valid.x && ox < valid.z && oy >= valid.y && oy < valid.w)
      outp[(dst_off.y + oy) * dst_w + dst_off.x + ox] = packUnorm4x8(vec4(acc[0][p].rgb, 1.0));
#else
    vec3 base = img[oy * WI + ox].rgb;
    for (int s = 0; s < 16; s++) {
      int X = ox * 4 + (s & 3), Y = oy * 4 + (s >> 2);
      if (X < valid.x || X >= valid.z || Y < valid.y || Y >= valid.w) continue;
      vec3 c = vec3(acc[s >> 2][p][s & 3], acc[4 + (s >> 2)][p][s & 3], acc[8 + (s >> 2)][p][s & 3]) + base;
      outp[(dst_off.y + Y) * dst_w + dst_off.x + X] = packUnorm4x8(vec4(c, 1.0));
    }
#endif
  }
}
"""

# window (W x H at `off`) of a tight RGB24 image (`iw` wide, bytes in a uint SSBO) -> one vec4 plane (rgb, 0)
UNPACK_SRC = """
layout(local_size_x = 8, local_size_y = 8) in;
layout(std430, binding = 0) readonly buffer Raw { uint raw[]; };
layout(std430, binding = 3) writeonly buffer Out { vec4 outp[]; };
uniform ivec2 off; uniform int iw;
uint byte_at(int i) { return (raw[i >> 2] >> uint((i & 3) * 8)) & 0xffu; }
void main() {
  int x = int(gl_GlobalInvocationID.x), y = int(gl_GlobalInvocationID.y);
  if (x >= W || y >= H) return;
  int i = ((off.y + y) * iw + off.x + x) * 3;
  outp[y * W + x] = vec4(vec3(byte_at(i), byte_at(i + 1), byte_at(i + 2)) / 255.0, 0.0);
}
"""

# RGBA8 (N pixels) -> tight RGB24; each thread packs 4 pixels into 3 uints (no byte-write races)
PACK_SRC = """
layout(local_size_x = 64) in;
layout(std430, binding = 0) readonly buffer Src { uint src[]; };
layout(std430, binding = 3) writeonly buffer Dst { uint dst[]; };
void main() {
  int t = int(gl_GlobalInvocationID.x), p0 = t * 4;
  if (p0 >= N) return;
  uint b[12];
  for (int k = 0; k < 4; k++) {
    uint v = p0 + k < N ? src[p0 + k] : 0u;
    b[3 * k] = v & 0xffu; b[3 * k + 1] = (v >> 8) & 0xffu; b[3 * k + 2] = (v >> 16) & 0xffu;
  }
  for (int j = 0; j < 3; j++) dst[t * 3 + j] = b[4 * j] | (b[4 * j + 1] << 8) | (b[4 * j + 2] << 16) | (b[4 * j + 3] << 24);
}
"""

def cdiv(a, b): return (a + b - 1) // b

# ---------------------------------------------------------------- weight packing

def pack_conv(w: np.ndarray, b: np.ndarray):
  oc, ic = w.shape[:2]
  ocp, icp = cdiv(oc, 4) * 4, cdiv(ic, 4) * 4
  w = np.pad(w, ((0, ocp - oc), (0, icp - ic), (0, 0), (0, 0)))
  b = np.pad(b, (0, ocp - oc))
  # wt[og][k][tap] = mat4 with column i (input ch k*4+i), row j (output ch og*4+j); std430 mat4 is column major
  wt = w.reshape(ocp // 4, 4, icp // 4, 4, 9).transpose(0, 2, 4, 3, 1)
  return np.ascontiguousarray(wt, np.float32), np.ascontiguousarray(b, np.float32)

# ---------------------------------------------------------------- runtime

class _Net:
  """The network for one fixed input size (h, w), writing into a caller-provided full-size RGBA8 image."""
  def __init__(self, gl: "GLESRGAN", h: int, w: int):
    self.gl, self.h, self.w = gl, h, w
    self.img = gl._buf(h * w * 16)
    self.unpack = gl._prog(UNPACK_SRC, W=w, H=h)
    self.steps = []     # (program, {binding: buffer}, groups, is_output, flush_after)
    self._flops = 0.0
    (self._x4plus if gl.model == "x4plus" else self._srvgg)()

  def conv(self, name, inp, out, h, w, ic4, oc4, ico=0, oco=0, up=1, act=1, as_=1.0, r1=None, r1o=0, r1s=1.0,
           r2=None, r2o=0, slope=None, outmode=0, ot=None):
    gl, c = self.gl, self.gl.cfg
    wt, bs = gl.weights[name]
    if ot is None:
      ot = c["OT"]
      while oc4 % ot: ot //= 2
    defs = dict(IC4=ic4, ICO=ico, HI=h, WI=w, UP=up, OCO=oco, ACT=act, AS=f"{as_:.9e}", R1=int(r1 is not None), R1O=r1o,
                R1S=f"{r1s:.9e}", R2=int(r2 is not None), R2O=r2o, OUT=outmode, PX=c["PX"], OT=ot, LX=c["LX"], LY=c["LY"])
    p = gl._prog(CONV_SRC, **defs)
    binds = {0: inp, 1: wt, 2: bs}
    if outmode == 0: binds[3] = out
    if r1 is not None: binds[4] = r1
    if r2 is not None: binds[5] = r2
    if slope is not None: binds[6] = slope
    if outmode == 2: binds[7] = self.img
    groups = (cdiv(cdiv(w, c["PX"]), c["LX"]), cdiv(h, c["LY"]), oc4 // ot)
    self._flops += 2 * 9 * 16 * ic4 * oc4 * h * w
    flush = self._flops >= FLUSH_FLOPS
    if flush: self._flops = 0.0
    self.steps.append((p, binds, groups, outmode != 0, flush))

  def _x4plus(self):
    h, w, buf = self.h, self.w, self.gl._buf
    n = h * w * 16
    F, T = buf(16 * n), buf(16 * n)
    D = [buf(48 * n) for _ in range(3)]
    self.conv("conv_first", self.img, F, h, w, 1, 16, act=0)
    self.conv("conv_first", self.img, D[0], h, w, 1, 16, act=0)
    x, y, z = D
    for b in range(23):
      # rdb1: x -> y, rdb2: y -> z, rdb3: z -> y (+ RRDB residual from x); next RRDB input is y
      for k, (src, dst) in enumerate(((x, y), (y, z), (z, y)), 1):
        p = f"body.{b}.rdb{k}.conv"
        for c in range(1, 5): self.conv(f"{p}{c}", src, src, h, w, 16 + 8 * (c - 1), 8, oco=16 + 8 * (c - 1))
        if k < 3: self.conv(f"{p}5", src, dst, h, w, 48, 16, act=0, as_=0.2, r1=src)
        else: self.conv(f"{p}5", src, dst, h, w, 48, 16, act=0, as_=0.04, r1=src, r1s=0.2, r2=x)
      x, y, z = y, x, z
    self.conv("conv_body", x, T, h, w, 16, 16, act=0, r1=F)
    U2, U4a, U4b = buf(4 * 16 * n), buf(16 * 16 * n), buf(16 * 16 * n)
    self.conv("conv_up1", T, U2, 2 * h, 2 * w, 16, 16, up=2)
    self.conv("conv_up2", U2, U4a, 4 * h, 4 * w, 16, 16, up=2)
    self.conv("conv_hr", U4a, U4b, 4 * h, 4 * w, 16, 16)
    self.conv("conv_last", U4b, None, 4 * h, 4 * w, 16, 1, act=0, outmode=1)

  def _srvgg(self):
    h, w, buf, gl = self.h, self.w, self.gl._buf, self.gl
    A, B = buf(16 * h * w * 16), buf(16 * h * w * 16)
    cur, ic4 = self.img, 1
    for i in range(0, 34, 2):
      dst = A if cur is not A else B
      self.conv(f"body.{i}", cur, dst, h, w, ic4, 16, act=2, slope=gl.weights[f"body.{i + 1}"])
      cur, ic4 = dst, 16
    self.conv("body.34", cur, None, h, w, 16, 12, act=0, outmode=2, ot=12)

  def run(self, raw, iw, off, out, dst_off, valid):
    ctx = self.gl.ctx
    raw.bind_to_storage_buffer(0); self.img.bind_to_storage_buffer(3)
    self.unpack["off"] = off; self.unpack["iw"] = iw
    self.unpack.run(cdiv(self.w, 8), cdiv(self.h, 8), 1)
    ctx.memory_barrier()
    for prog, binds, groups, is_out, flush in self.steps:
      for k, b in binds.items(): b.bind_to_storage_buffer(k)
      if is_out:
        out.bind_to_storage_buffer(3)
        prog["dst_off"] = dst_off; prog["valid"] = valid; prog["dst_w"] = iw * SCALE
      prog.run(*groups)
      ctx.memory_barrier()
      if flush: glFlush()
    glFlush()


class GLESRGAN:
  """4x upscaler. `tile`: core tile size in input pixels (0 = whole image), `tile_pad`: context around each tile.
  Images that fit in tile + 2 * tile_pad run in one pass, exactly matching the PyTorch model."""
  def __init__(self, model: str = "x4plus", tile: int | None = None, tile_pad: int = 10, ctx: moderngl.Context | None = None,
               px: int = 1, ot: int = 4, lx: int = 16, ly: int = 4, weights: str | None = None, progress: bool = False):
    assert model in MODELS, f"model must be one of {list(MODELS)}"
    self.model, self.progress = model, progress
    self.tile = (256 if model == "x4plus" else 0) if tile is None else tile
    self.tile_pad = tile_pad
    self.ctx = ctx or moderngl.create_standalone_context(backend="egl", require=430)
    self.cfg = dict(PX=px, OT=ot, LX=lx, LY=ly)
    self._progs, self._nets, self._io = {}, {}, {}
    sd = load_pth(weights or MODELS[model])
    self.weights = {}
    for k in sd:
      if not k.endswith(".weight"): continue
      name, w = k[:-7], sd[k]
      if w.ndim == 4: wt, bs = pack_conv(w, sd[name + ".bias"]); self.weights[name] = (self.ctx.buffer(wt.tobytes()), self.ctx.buffer(bs.tobytes()))
      else: self.weights[name] = self.ctx.buffer(np.ascontiguousarray(w, np.float32).tobytes())   # PReLU slopes

  def _buf(self, nbytes): return self.ctx.buffer(reserve=max(16, nbytes))

  def _prog(self, src: str, **defs):
    key = (src, tuple(sorted(defs.items())))
    if key not in self._progs:
      head = HEADER + "".join(f"#define {k} {v}\n" for k, v in defs.items())
      self._progs[key] = self.ctx.compute_shader(head + src)
    return self._progs[key]

  def _grid(self, h: int, w: int):
    """Core tile size, split evenly so no tile is mostly padding (e.g. 640 wide, tile 256 -> 3 x 214)."""
    if not self.tile: return h, w
    return cdiv(h, cdiv(h, self.tile)), cdiv(w, cdiv(w, self.tile))

  def net_size(self, h: int, w: int):
    th, tw = self._grid(h, w)
    return min(h, th + 2 * self.tile_pad), min(w, tw + 2 * self.tile_pad)

  def tiles(self, h: int, w: int):
    """Yields (window offset (x, y), valid output region (x0, y0, x1, y1) in window output pixels).
    Windows have a fixed size (one compiled network); edge windows shift inward and get extra context instead."""
    nh, nw = self.net_size(h, w)
    th, tw = (h, w) if (nh, nw) == (h, w) else self._grid(h, w)
    for y0 in range(0, h, th):
      for x0 in range(0, w, tw):
        y1, x1 = min(y0 + th, h), min(x0 + tw, w)
        wy, wx = min(max(y0 - self.tile_pad, 0), h - nh), min(max(x0 - self.tile_pad, 0), w - nw)
        yield (wx, wy), tuple(SCALE * v for v in (x0 - wx, y0 - wy, x1 - wx, y1 - wy))

  def _get_io(self, h, w):
    if (h, w) not in self._io:
      self._io.clear()   # keep only the current image size
      n_out = h * w * SCALE * SCALE
      self._io[(h, w)] = (self._buf(cdiv(h * w * 3, 4) * 4), self._buf(n_out * 4), self._buf(cdiv(n_out, 4) * 12),
                          self._prog(PACK_SRC, N=n_out))
    return self._io[(h, w)]

  def run(self, frame, h: int, w: int):
    """Upload + upscale one HxWx3 uint8 frame (array or raw RGB24 bytes); result stays in the RGBA8 output buffer."""
    data = frame if isinstance(frame, (bytes, bytearray, memoryview)) else np.ascontiguousarray(frame, np.uint8)
    assert len(memoryview(data).cast("B")) == h * w * 3, "frame size mismatch"
    raw, out, _, _ = self._get_io(h, w)
    raw.write(data)
    self.run_gpu(h, w)

  def run_gpu(self, h, w):
    raw, out, _, _ = self._get_io(h, w)
    nh, nw = self.net_size(h, w)
    if (nh, nw) not in self._nets: self._nets[(nh, nw)] = _Net(self, nh, nw)
    net = self._nets[(nh, nw)]
    tiles = list(self.tiles(h, w))
    show = self.progress and len(tiles) > 1
    if show:
      from tqdm import tqdm
      tiles = tqdm(tiles, desc=f"{self.model} {w}x{h}", unit="tile", leave=False)
    for off, valid in tiles:
      net.run(raw, w, off, out, (SCALE * off[0], SCALE * off[1]), valid)
      if show: self.ctx.finish()   # dispatches are async; wait so the bar tracks real progress

  def upscale_bytes(self, frame, h: int, w: int) -> bytes:
    """4x upscale; returns tight RGB24 bytes (4H x 4W), ready for an ffmpeg rawvideo pipe."""
    self.run(frame, h, w)
    _, out, raw_out, pack = self._get_io(h, w)
    n_out = h * w * SCALE * SCALE
    out.bind_to_storage_buffer(0); raw_out.bind_to_storage_buffer(3)
    pack.run(cdiv(cdiv(n_out, 4), 64), 1, 1)
    self.ctx.memory_barrier()
    return raw_out.read(size=n_out * 3)

  def __call__(self, img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    return np.frombuffer(self.upscale_bytes(img, h, w), np.uint8).reshape(h * SCALE, w * SCALE, 3)

if __name__ == "__main__":
  import argparse
  from PIL import Image
  ap = argparse.ArgumentParser()
  ap.add_argument("input"); ap.add_argument("-o", "--out", default="out.png")
  ap.add_argument("-m", "--model", default="x4plus", choices=list(MODELS))
  ap.add_argument("--tile", type=int, help="tile size in input pixels (0 = no tiling; default 256 x4plus, 0 anime)")
  ap.add_argument("--tile-pad", type=int, default=10)
  ap.add_argument("--no-progress", action="store_true", help="hide the per-tile progress bar")
  args = ap.parse_args()
  img = np.asarray(Image.open(args.input).convert("RGB"))
  Image.fromarray(GLESRGAN(args.model, args.tile, args.tile_pad, progress=not args.no_progress)(img)).save(args.out)
  print("wrote", args.out)
