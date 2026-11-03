"""Benchmark the OpenGL Real-ESRGAN. Usage: python bench_gl.py WxH [-m x4plus|animevideov3] [-n N] [--tile T]
[--px 1 --ot 4 --lx 16 --ly 4] [--breakdown]"""
import argparse, time, numpy as np
import gl_esrgan

ap = argparse.ArgumentParser()
ap.add_argument("res", nargs="?", default="320x180")
ap.add_argument("-m", "--model", default="animevideov3", choices=list(gl_esrgan.MODELS))
ap.add_argument("-n", type=int, default=5)
ap.add_argument("--tile", type=int); ap.add_argument("--tile-pad", type=int, default=10)
ap.add_argument("--px", type=int, default=1); ap.add_argument("--ot", type=int, default=4)
ap.add_argument("--lx", type=int, default=16); ap.add_argument("--ly", type=int, default=4)
ap.add_argument("--breakdown", action="store_true")
args = ap.parse_args()
w, h = map(int, args.res.split("x"))
a = np.random.default_rng(0).integers(0, 255, (h, w, 3), dtype=np.uint8)
g = gl_esrgan.GLESRGAN(args.model, tile=args.tile, tile_pad=args.tile_pad, px=args.px, ot=args.ot, lx=args.lx, ly=args.ly)
ctx = g.ctx
g(a); g.run(a, h, w)
q = ctx.query(time=True)
gpu = []
for _ in range(args.n):
  ctx.finish(); t0 = time.perf_counter()
  with q: g.run_gpu(h, w)
  ctx.finish(); wall = (time.perf_counter() - t0) * 1e3
  gpu.append(q.elapsed / 1e6 if wall < 4000 else wall)   # moderngl reads the timer query as 32 bit: wraps at 4.29 s
t0 = time.perf_counter()
for _ in range(args.n): g.upscale_bytes(a, h, w)
e2e = (time.perf_counter() - t0) / args.n * 1e3
gm = float(np.median(gpu))
nh, nw = g.net_size(h, w)
ntiles = len(list(g.tiles(h, w)))
print(f"GL {args.model} {w}x{h} -> {4*w}x{4*h} (net {nw}x{nh}, {ntiles} tile{'s' * (ntiles > 1)}) px={args.px} ot={args.ot} "
      f"lx={args.lx} ly={args.ly}: gpu {gm:.1f} ms ({1e3/gm:.2f} fps) | end-to-end {e2e:.1f} ms ({1e3/e2e:.2f} fps)")

if args.breakdown:
  net = g._nets[(nh, nw)]
  raw, out, _, _ = g._get_io(h, w)
  (off, valid), = list(g.tiles(h, w))[:1]
  times = {}
  for prog, binds, groups, is_out, _ in net.steps:
    for k, b in binds.items(): b.bind_to_storage_buffer(k)
    if is_out:
      out.bind_to_storage_buffer(3); prog["dst_off"] = (0, 0); prog["valid"] = valid; prog["dst_w"] = w * 4
    with q: prog.run(*groups); ctx.memory_barrier()
    key = f"{groups}"
    times.setdefault(key, [0, 0.0]); times[key][0] += 1; times[key][1] += q.elapsed / 1e6
  for k, (c, t) in times.items(): print(f"  groups {k:22s} x{c:3d} {t:8.2f} ms")
  print(f"  total {sum(t for _, t in times.values()):8.2f} ms")
