"""Independent PyTorch references (stock torch ops) of RRDBNet (RealESRGAN_x4plus) and SRVGGNetCompact
(realesr-animevideov3), mirroring basicsr / realesrgan archs. Used to validate the OpenGL port."""
import torch, torch.nn.functional as F
from pth_weights import load_pth
from gl_esrgan import MODELS

class Ref:
  def __init__(self, model: str):
    self.model = model
    self.sd = {k: torch.from_numpy(v) for k, v in load_pth(MODELS[model]).items()}

  def conv(self, name, x): return F.conv2d(x, self.sd[name + ".weight"], self.sd[name + ".bias"], padding=1)

  def rrdbnet(self, x):
    lrelu = lambda t: F.leaky_relu(t, 0.2)
    feat = self.conv("conv_first", x)
    h = feat
    for b in range(23):
      r = h
      for k in (1, 2, 3):
        p, xs = f"body.{b}.rdb{k}.conv", [r]
        for c in range(1, 5): xs.append(lrelu(self.conv(f"{p}{c}", torch.cat(xs, 1))))
        r = self.conv(f"{p}5", torch.cat(xs, 1)) * 0.2 + r
      h = r * 0.2 + h
    feat = feat + self.conv("conv_body", h)
    feat = lrelu(self.conv("conv_up1", F.interpolate(feat, scale_factor=2, mode="nearest")))
    feat = lrelu(self.conv("conv_up2", F.interpolate(feat, scale_factor=2, mode="nearest")))
    return self.conv("conv_last", lrelu(self.conv("conv_hr", feat)))

  def srvgg(self, x):
    h = x
    for i in range(0, 34, 2): h = F.prelu(self.conv(f"body.{i}", h), self.sd[f"body.{i + 1}.weight"])
    out = F.pixel_shuffle(self.conv("body.34", h), 4)
    return out + F.interpolate(x, scale_factor=4, mode="nearest")

  @torch.no_grad()
  def __call__(self, x):  # NCHW float in [0,1] -> NCHW float (unclamped)
    return self.rrdbnet(x) if self.model == "x4plus" else self.srvgg(x)

def upscale_u8(model, img):  # HxWx3 uint8 -> 4Hx4Wx3 uint8, rounding like RealESRGANer
  x = torch.from_numpy(img.transpose(2, 0, 1)[None].astype("float32") / 255)
  y = model(x)[0].clamp(0, 1).permute(1, 2, 0).numpy()
  return (y * 255).round().astype("uint8")
