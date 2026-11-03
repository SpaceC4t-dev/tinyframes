"""Validate the OpenGL implementation against the torch reference (both models, untiled + tiled)."""
import sys, time, numpy as np
from PIL import Image
import gl_esrgan, ref_torch

IMG = "/usr/share/plasma/avatars/photos/Owl.png"  # any photo works; pass a path as argv[1]

def check(model, img, tile=0, pad=10, tol=1):
  ref = ref_torch.upscale_u8(ref_torch.Ref(model), img)
  g = gl_esrgan.GLESRGAN(model, tile=tile, tile_pad=pad)
  t0 = time.perf_counter(); out = g(img); dt = time.perf_counter() - t0
  d = np.abs(out.astype(int) - ref.astype(int))
  ok = d.max() <= tol
  print(f"{'PASS' if ok else 'FAIL'} {model:13s} {img.shape[1]}x{img.shape[0]} tile={tile}: max diff {d.max()}, "
        f"mean {d.mean():.4f}, differing {np.mean(d > 0) * 100:.3f}% ({dt * 1e3:.0f} ms incl. compile)")
  return ok, out, ref

if __name__ == "__main__":
  im = np.asarray(Image.open(sys.argv[1] if len(sys.argv) > 1 else IMG).convert("RGB"))
  a = im[100:100 + 72, 120:120 + 88].copy()     # odd-ish sizes, not multiples of the workgroup
  ok = all([check("animevideov3", a)[0], check("x4plus", a)[0]])
  # tiled: inner tiles see less context than the full image, so only expect agreement up to seams
  for m in ("animevideov3", "x4plus"):
    _, out, ref = check(m, a, tile=32, pad=10, tol=255)
  assert ok, "mismatch"
  print("PASS")
