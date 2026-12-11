# Roadmap

## tinyrife

Current state: the OpenGL 4.3 / fp32 port matches the PyTorch reference within 1 uint8 level and is GPU-bound end to end
(1080p: 225 ms GPU on an AMD Renoir iGPU; 1.8-2.1x faster than rife-ncnn-vulkan at 540p+).
Main convs run at 74-80% of fp32 peak, so the remaining work is mostly features, polish and portability.

Priority order:

### 1. Shader tuning (speed, small gains left)

Done: 720p 108 -> 98 ms (deconv split by output row parity, 8 output channel groups for the stride-2 convs, 8x8
workgroups where they waste fewer threads (block 0), no full-res flow/mask buffers). The residual convs are now 75% of
the time at 74-80% of fp32 peak. Tried and slower: deconv split by both parities, more pixels per thread for conv0a,
other tilings for the residual convs.

- Residual convs as Winograd, as in tinyesrgan: worth it only for the wide blocks (192/128 channels), where the GEMM
  outweighs the transforms; blocks 0-1 are ~17 ms at 720p.
- **block 0** still runs at ~60% of peak (920 pixels cannot fill 6 CUs): split input channels across workgroups.

Method: `./tinyrife -v -b N ...` for GPU time per stage, convert to % of peak
(6 CU x 64 x 2 x 1.5 GHz = 1.15 TFLOP/s), and check `MESA_SHADER_CACHE_DISABLE=true AMD_DEBUG=cs,stats,asm` for
VGPRs / waves / spills / instruction mix. Lock clocks
(`echo high > /sys/class/drm/card1/device/power_dpm_force_performance_level`) for stable numbers.

### 2. Portability (medium)

GL 4.3 core + fp32 was chosen for compatibility but has only been verified on one AMD GPU.

- Run `make test` and `./tinyrife -b 10` on Intel and NVIDIA (Linux and Windows).
- OpenGL ES 3.1 variant (same GLSL plus precision qualifiers) for Raspberry Pi 5 / Android.

### 3. Newer RIFE models (larger)

RIFE 4.7-4.26 add a small feature encoder and wider blocks; noticeably better on hard motion than 4.6.

- Same layer types (3x3 conv, LeakyReLU, deconv + PixelShuffle, warp), so the shaders mostly carry over.
- Needs a weight loader for those models and an updated reference.

### 4. Integration (larger)

- VapourSynth plugin or ffmpeg filter on top of `rife.h`.

## tinyesrgan

### 1. Speed of the GPU backend (small gains left)
The RRDB trunk is Winograd and bandwidth-bound, the direct convs run near fp32 peak; see "What did not pay off" in
`docs/esrgan.md`.
- Fuse the Winograd output transform into the GEMM so that its output never goes through memory (about 18% of x4plus
  GPU time is the output transform). Needs a workgroup to cover all 36 positions of its tiles without running out of
  registers.
- Fuse conv_hr and conv_last per output tile through shared memory: saves one pass over a 4x-resolution 64-channel
  buffer, roughly 15 ms of 2.1 s at 256x256.

### 2. Long dispatches (small)
Each GPU submission must finish within the kernel job timeout (amdgpu: 2 s). Work is flushed every 100 GFLOP, but a
single conv over a very large tile can still exceed it. Split such dispatches into row bands.

### 3. Features (small)
RealESRGAN_x2plus; realesr-general-x4v3.

### 4. Portability (medium)
Verified on one AMD GPU only. Run `make test` on Intel and NVIDIA.
