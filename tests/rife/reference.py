#!/usr/bin/env python3
"""RIFE v4.6 (Practical-RIFE's IFNet) in plain PyTorch, reading the same ncnn flownet.bin as tinyrife.

The reference that both backends are checked against: tests/rife/run.sh compares them with it when torch, numpy and
Pillow are installed (optional; skipped otherwise). Frames are padded with zeros to a multiple of 32 / scale, like
tinyrife does.

usage: reference.py MODEL_DIR img0.png img1.png out.png [scale] [timestep]
       scale: 1 (default) or 0.5 (tinyrife -u); timestep: 0..1, default 0.5
"""
import sys
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

if len(sys.argv) not in (5, 6, 7):
    sys.exit(__doc__)
model_dir, p0, p1, pout = sys.argv[1:5]
scale = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
ts = float(sys.argv[6]) if len(sys.argv) > 6 else 0.5
torch.set_grad_enabled(False)

C = [192, 128, 96, 64]
CIN = [7, 12, 12, 12]
raw = open(f"{model_dir}/flownet.bin", "rb").read()
pos = 0


def layer(outc, inc, k):
    global pos
    n = outc * inc * k * k
    assert np.frombuffer(raw, np.uint32, 1, pos)[0] == 0x01306B47
    pos += 4
    w = np.frombuffer(raw, np.float16, n, pos).astype(np.float32)
    pos += (n * 2 + 3) // 4 * 4
    b = np.frombuffer(raw, np.float32, outc, pos).copy()
    pos += outc * 4
    return torch.from_numpy(w.reshape(outc, inc, k, k).copy()), torch.from_numpy(b)


blocks = []
for i in range(4):
    c = C[i]
    L = [layer(c // 2, CIN[i], 3), layer(c, c // 2, 3)] + [layer(c, c, 3) for _ in range(8)] + [layer(24, c, 4)]
    blocks.append(L)
assert pos == len(raw)

lrelu = lambda x: F.leaky_relu(x, 0.2)


def ifblock(L, x):
    x = lrelu(F.conv2d(x, *L[0], stride=2, padding=1))
    x = lrelu(F.conv2d(x, *L[1], stride=2, padding=1))
    for k in range(8):
        x = lrelu(F.conv2d(x, *L[2 + k], padding=1) + x)
    w, b = L[10]
    t = F.conv_transpose2d(x, w.transpose(0, 1), b, stride=2, padding=1)
    return F.pixel_shuffle(t, 2)


def interp(x, s):
    return x if s == 1 else F.interpolate(x, scale_factor=s, mode="bilinear", align_corners=False)


def warp(img, f):
    _, _, H, W = img.shape
    ys, xs = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing="ij")
    gx = (xs + f[:, 0]) / (W - 1) * 2 - 1
    gy = (ys + f[:, 1]) / (H - 1) * 2 - 1
    return F.grid_sample(img, torch.stack([gx, gy], -1), mode="bilinear", padding_mode="border", align_corners=True)


def load(p):
    return torch.from_numpy(np.asarray(Image.open(p).convert("RGB"), np.float32) / 255).permute(2, 0, 1)[None]


i0, i1 = load(p0), load(p1)
h, w = i0.shape[2:]
pad = int(32 / scale)
H, W = (h + pad - 1) // pad * pad, (w + pad - 1) // pad * pad
i0 = F.pad(i0, (0, W - w, 0, H - h))
i1 = F.pad(i1, (0, W - w, 0, H - h))
tmap = torch.full((1, 1, H, W), ts)

flow = mask = None
for i, s in enumerate([8 / scale, 4 / scale, 2 / scale, 1 / scale]):
    if flow is None:
        x = interp(torch.cat([i0, i1, tmap], 1), 1 / s)
    else:
        x = interp(torch.cat([warp(i0, flow[:, :2]), warp(i1, flow[:, 2:4]), tmap, mask], 1), 1 / s)
        x = torch.cat([x, interp(flow, 1 / s) / s], 1)
    t = interp(ifblock(blocks[i], x), s)
    f, m = t[:, :4] * s, t[:, 4:5]
    flow, mask = (f, m) if flow is None else (flow + f, mask + m)

m = torch.sigmoid(mask)
out = warp(i0, flow[:, :2]) * m + warp(i1, flow[:, 2:4]) * (1 - m)
out = (out[0, :, :h, :w].clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy()
Image.fromarray(out).save(pout)
