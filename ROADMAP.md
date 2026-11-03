# Roadmap

Current state: RealESRGAN_x4plus and realesr-animevideov3 run as an OpenGL 4.3 / fp32 port that matches the PyTorch
reference within 1 uint8 level. On an AMD Renoir iGPU it is ~2x faster than realesrgan-ncnn-vulkan, and the 64->64 convs
run at ~75% of fp32 peak.

## 1. Other models (small)
- realesr-animevideov3 x2/x3 heads (same SRVGG body, `body.34` with 12/27 channels, PixelShuffle 2/3).
- RealESRGAN_x4plus_anime_6B (RRDBNet, 6 blocks): only the block count changes.
- RealESRGAN_x2plus: pixel-unshuffle(2) in front of RRDBNet (a small prep shader).
- realesr-general-x4v3 (SRVGG, 32 convs) and its denoise-strength weight interpolation.

## 2. x4plus speed (medium)
- The upsampling tail (conv_up2, conv_hr, conv_last at 4x res, 64 ch) is ~10% of FLOPs but writes 2 x 256 B/px at
  output res; fuse conv_hr + conv_last per output tile through shared memory.
- Dense-block convs (oc=32, 8 oc4 groups) only get 2 workgroups along z; try OT=8 for those shapes.
- Tile overlap costs ~15-20% at the default tile 256 / pad 10; larger tiles help once the tail uses less memory.

## 3. Long dispatches (small)
Each GPU submission must finish within the kernel job timeout (amdgpu gfx: 2 s). Work is flushed every ~100 GFLOP, but a
single conv over a huge untiled frame (animevideov3 on 4K input: ~0.6 TFLOP) can still exceed it. Split such dispatches
into row bands, or pick the tile size automatically from the frame size.

## 4. Portability (medium)
Verified on one AMD GPU only. Run `test_gl.py` / `bench_gl.py` on Intel and NVIDIA; OpenGL ES 3.1 variant.

## 5. Packaging
pip package with a CLI; directory mode; alpha channel (upscale alpha separately like RealESRGANer).
