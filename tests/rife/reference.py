#!/usr/bin/env python3
"""RIFE v4.6 (Practical-RIFE's IFNet) in plain PyTorch, reading the same ncnn flownet.bin as tinyrife.

The reference that both backends are checked against: tests/rife/run.sh compares them with it when torch, numpy and
Pillow are installed (optional; skipped otherwise). Frames are padded with zeros to a multiple of 32 / scale, like
tinyrife does.

usage: reference.py MODEL_DIR img0.png img1.png out.png [scale] [timestep] [tta]
       scale: 1 (default) or 0.5 (tinyrife -u); timestep: 0..1, default 0.5
       tta: x, z or xz (tinyrife -x / -z): as rife-ncnn-vulkan, the network also runs on the frames flipped and
       transposed (x) and swapped at 1 - timestep (z), and after every block the accumulated flow and mask are
       averaged over these variants, mapped back to the frames as they are
"""
import sys
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

if len(sys.argv) not in (5, 6, 7, 8):
    sys.exit(__doc__)
model_dir, p0, p1, pout = sys.argv[1:5]
scale = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
ts = float(sys.argv[6]) if len(sys.argv) > 6 else 0.5
tta = sys.argv[7] if len(sys.argv) > 7 else ""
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

# variants: (flip x, flip y, transpose, frames swapped); the transpose comes after the flips
variants = [(t & 1, t & 2, t & 4, sw) for sw in ((0, 1) if "z" in tta else (0,)) for t in (range(8) if "x" in tta else (0,))]


def to_variant(x, v, flow=False, mask=False):
    fx, fy, tr, sw = v
    if flow:
        if sw:
            x = x[:, [2, 3, 0, 1]]
        x = x * torch.tensor([-1.0 if fx else 1.0, -1.0 if fy else 1.0] * 2).view(1, 4, 1, 1)
    if mask and sw:
        x = -x
    if fx:
        x = x.flip(3)
    if fy:
        x = x.flip(2)
    if tr:
        x = x.transpose(2, 3)
        if flow:
            x = x[:, [1, 0, 3, 2]]
    return x


def to_canon(x, v, flow=False, mask=False):
    fx, fy, tr, sw = v
    if tr:
        x = x.transpose(2, 3)
        if flow:
            x = x[:, [1, 0, 3, 2]]
    if fy:
        x = x.flip(2)
    if fx:
        x = x.flip(3)
    if flow:
        x = x * torch.tensor([-1.0 if fx else 1.0, -1.0 if fy else 1.0] * 2).view(1, 4, 1, 1)
        if sw:
            x = x[:, [2, 3, 0, 1]]
    if mask and sw:
        x = -x
    return x


flow = mask = None
for i, s in enumerate([8 / scale, 4 / scale, 2 / scale, 1 / scale]):
    fsum = msum = 0
    for v in variants:
        a, b = to_variant(i1 if v[3] else i0, v), to_variant(i0 if v[3] else i1, v)
        tm = to_variant(torch.full_like(tmap, 1 - ts if v[3] else ts), v)
        if flow is None:
            x = interp(torch.cat([a, b, tm], 1), 1 / s)
        else:
            fv, mv = to_variant(flow, v, flow=True), to_variant(mask, v, mask=True)
            x = interp(torch.cat([warp(a, fv[:, :2]), warp(b, fv[:, 2:4]), tm, mv], 1), 1 / s)
            x = torch.cat([x, interp(fv, 1 / s) / s], 1)
        t = interp(ifblock(blocks[i], x), s)
        f, m = t[:, :4] * s, t[:, 4:5]
        if flow is not None:
            f, m = fv + f, mv + m
        fsum = fsum + to_canon(f, v, flow=True)
        msum = msum + to_canon(m, v, mask=True)
    flow, mask = fsum / len(variants), msum / len(variants)

m = torch.sigmoid(mask)
out = warp(i0, flow[:, :2]) * m + warp(i1, flow[:, 2:4]) * (1 - m)
out = (out[0, :, :h, :w].clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy()
Image.fromarray(out).save(pout)
