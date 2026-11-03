"""Output correctness: GL and realesrgan-ncnn-vulkan vs the fp32 torch reference, plus PSNR vs the original for a
downscale -> 4x upscale round trip. Usage: python compare_outputs.py [image]"""
import os, subprocess, sys, tempfile, numpy as np
from PIL import Image
import gl_esrgan, ref_torch
from bench_ncnn import ncnn_cmd

IMG = "/usr/share/plasma/avatars/photos/Owl.png"

def ncnn(model, img):
  with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as d:
    pi, po = os.path.join(d, "i.png"), os.path.join(d, "o.png")
    Image.fromarray(img).save(pi)
    subprocess.run(ncnn_cmd(model, pi, po), check=True, capture_output=True)
    return np.asarray(Image.open(po).convert("RGB"))

def psnr(x, y, m=8):
  x, y = x[m:-m, m:-m].astype(np.float64), y[m:-m, m:-m].astype(np.float64)
  return 10 * np.log10(255 ** 2 / np.mean((x - y) ** 2))

def stats(name, out, ref, gt):
  d = np.abs(out.astype(int) - ref.astype(int))
  print(f"  {name:10s} vs torch: max {d.max():3d}  mean {d.mean():.4f}  >1: {np.mean(d > 1)*100:6.3f}%  >8: {np.mean(d > 8)*100:6.3f}%"
        f"  | PSNR vs original {psnr(out, gt):.2f} dB")

if __name__ == "__main__":
  im = Image.open(sys.argv[1] if len(sys.argv) > 1 else IMG).convert("RGB")
  gt = np.asarray(im.crop((0, 0, im.width // 4 * 4, im.height // 4 * 4)))
  lr = np.asarray(Image.fromarray(gt).resize((gt.shape[1] // 4, gt.shape[0] // 4), Image.BICUBIC))
  print(f"{os.path.basename(IMG)} {lr.shape[1]}x{lr.shape[0]} -> {gt.shape[1]}x{gt.shape[0]}; "
        f"bicubic baseline PSNR {psnr(np.asarray(Image.fromarray(lr).resize(gt.shape[1::-1], Image.BICUBIC)), gt):.2f} dB")
  for model in ("animevideov3", "x4plus"):
    print(model)
    ref = ref_torch.upscale_u8(ref_torch.Ref(model), lr)
    print(f"  {'torch fp32':10s} (reference)                                          | PSNR vs original {psnr(ref, gt):.2f} dB")
    stats("GL fp32", gl_esrgan.GLESRGAN(model, tile=0)(lr), ref, gt)
    stats("GL tiled", gl_esrgan.GLESRGAN(model, tile=64)(lr), ref, gt)
    stats("ncnn-vk", ncnn(model, lr), ref, gt)
