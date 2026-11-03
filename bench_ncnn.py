"""Benchmark realesrgan-ncnn-vulkan per-image time, excluding startup/model load.
Runs directory mode with two image counts and takes the slope. Usage: python bench_ncnn.py WxH [-n MODEL] [extra args]"""
import os, subprocess, sys, time, tempfile, numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
BIN_DIR = os.path.join(HERE, "ext/ncnn-bin")
NCNN_MODELS = {"x4plus": "realesrgan-x4plus", "animevideov3": "realesr-animevideov3-x4"}

def ncnn_cmd(model, i, o, extra=()):
  return [os.path.join(BIN_DIR, "realesrgan-ncnn-vulkan"), "-i", i, "-o", o, "-n", NCNN_MODELS[model], "-s", "4",
          "-m", os.path.join(BIN_DIR, "models"), "-g", "0", *extra]

def run(model, n, w, h, extra):
  rng = np.random.default_rng(0)
  with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as d:
    i, o = os.path.join(d, "in"), os.path.join(d, "out"); os.makedirs(i); os.makedirs(o)
    for k in range(n): Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(os.path.join(i, f"{k:04d}.png"))
    t0 = time.perf_counter(); p = subprocess.run(ncnn_cmd(model, i, o, extra), capture_output=True, text=True)
    if p.returncode: sys.exit(p.stderr[-2000:])
    return time.perf_counter() - t0

if __name__ == "__main__":
  w, h = map(int, sys.argv[1].split("x"))
  args = sys.argv[2:]
  model = "x4plus"
  if args[:1] == ["-n"]: model, args = args[1], args[2:]
  n1, n2, reps = (int(os.environ.get(k, d)) for k, d in (("N1", 1), ("N2", 4), ("REPS", 2)))
  run(model, 1, w, h, args)    # warm the driver shader cache
  pers = [(run(model, n2, w, h, args) - run(model, n1, w, h, args)) / (n2 - n1) for _ in range(reps)]
  per = float(np.median(pers))
  print(f"ncnn-vulkan {model} {w}x{h} {' '.join(args)}: {per*1e3:.1f} ms/image ({1/per:.2f} fps)  "
        f"[{', '.join(f'{x*1e3:.1f}' for x in pers)} ms]")
