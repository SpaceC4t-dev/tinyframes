# tinyesrgan

[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) 4x upscaling (**RealESRGAN_x4plus** and
**realesr-animevideov3**) implemented with **OpenGL 4.3 core compute shaders**, fp32 only, no extensions. Weights are the
official `.pth` files, read without torch.

## Setup

```sh
pip install moderngl numpy pillow tqdm   # torch only needed for tests/compare; tqdm only for the tile bar
./fetch_model.sh                         # weights -> ext/weights; add --ncnn-bin for the comparison binary
```

Runs headless through EGL (`moderngl.create_standalone_context(backend="egl")`).

## Usage

```sh
python gl_esrgan.py in.png -o out.png [-m x4plus|animevideov3] [--tile 256 --tile-pad 10] [--no-progress]
python run_gl_video.py in.mp4 out.mkv [-m animevideov3] [-s 2] [-t SECONDS]   # ffmpeg pipes, audio copied
```

```python
from gl_esrgan import GLESRGAN
g = GLESRGAN("animevideov3")           # or "x4plus"; tile=0 disables tiling; progress=True shows a tile bar
big = g(img)                           # uint8 HxWx3 -> uint8 4Hx4Wx3
raw = g.upscale_bytes(rgb24, h, w)     # tight RGB24 in/out, for ffmpeg rawvideo pipes
```

## Implementation

Tensors live in SSBOs in a pack4 layout (`vec4[C/4][H][W]`); conv weights are pre-packed as `mat4`, so each 4-in/4-out
step is one `mat4 * vec4`. Everything is one generic 3x3 conv shader specialised with `#define`s:

| feature | used for |
|---|---|
| input/output plane offsets | RRDB dense blocks: concatenation is a contiguous plane range, so each conv reads planes `0..16+8k` and writes its 32 channels straight into its slice of one 192-channel buffer. No copies. |
| fused epilogue `act(conv)*a + b*res1 + res2` | RDB residual (x0.2), RRDB residual (folded into the third RDB's last conv), trunk residual |
| LeakyReLU / PReLU | x4plus / animevideov3 |
| nearest 2x input (`UP=2`) | x4plus `conv_up1`/`conv_up2`: upsampling is folded into the conv's input reads |
| RGBA8 output into the full image | `conv_last` (x4plus); animevideov3's last conv also does PixelShuffle(4) + nearest-4x input residual |

Tiling: windows have one fixed size (one compiled network per size), the grid is split evenly, and edge windows move
inward to get extra context instead of shrinking. Images that fit in one window run untiled and match the model exactly.
Mesa queues every dispatch into one GPU submission and amdgpu kills a submission that runs longer than 2 s, so the
runtime calls `glFlush` about every 100 GFLOP.

## Correctness

`test_gl.py` checks both models against an independent stock-op PyTorch reference (`ref_torch.py`).
`compare_outputs.py` (Owl photo, downscaled 4x with bicubic to 128x128, then upscaled back):

| model | GL vs torch (max / mean) | GL tiled 64 vs torch | ncnn-vulkan vs torch | PSNR vs original torch / GL / ncnn |
|---|---|---|---|---|
| animevideov3 | 1 / 0.0000 | 1 / 0.0000 | 69 / 0.39 | 26.15 / 26.15 / 26.18 dB |
| x4plus | 1 / 0.0001 | 21 / 0.58 | 106 / 1.19 | 25.22 / 25.22 / 25.30 dB |

GL untiled reproduces the fp32 model. ncnn differs from it (fp16, its own tiling). Tiling is exact for animevideov3 once
the context is at least its receptive-field radius (18 px). For x4plus the receptive field is larger than any practical
pad, so tiles differ slightly at the seams, the same as in upstream Real-ESRGAN's tile mode.

## Performance

AMD Renoir iGPU (Radeon Vega 6 CU, Mesa 26.2 radeonsi), `bench_gl.py` (GPU time) / `bench_ncnn.py`
(realesrgan-ncnn-vulkan 20220424, per-image slope with startup excluded):

| model | input | GL | realesrgan-ncnn-vulkan |
|---|---|---|---|
| animevideov3 | 320x180 | **78 ms** | 171 ms |
| animevideov3 | 640x360 | **315-380 ms** | 652 ms |
| animevideov3 | 640x480 | **515 ms** | 931 ms |
| animevideov3 | 1280x720 | **1.29 s** | 2.68 s |
| x4plus | 64x64 | **206 ms** | 526 ms |
| x4plus | 128x128 | **732 ms** | 1.71 s |
| x4plus | 256x256 | **2.91 s** | 6.56 s |
| x4plus | 640x480 (6 tiles) | **18.6 s** | 28.7 s |

The 64->64 convs run at ~0.85 TFLOP/s, about 75% of the iGPU's fp32 peak (1.15 TFLOP/s). End-to-end time (upload +
upscale + download) is within 1-2% of GPU time. `run_gl_video.py` on the 640x480 One Piece demo clip with animevideov3
runs at 1.86 fps, including SVT-AV1 encoding at 2560x1920.
