# Roadmap

## 1. Speed of x4plus (medium)
- The upsampling tail (conv_up2, conv_hr, conv_last at 4x resolution, 64 channels) writes a lot of memory; fuse conv_hr
  and conv_last per output tile through shared memory.
- Dense-block convs (32 output channels) only get 2 workgroups along z; try OT=8 for those shapes.

## 2. Long dispatches (small)
Each GPU submission must finish within the kernel job timeout (amdgpu: 2 s). Work is flushed every 100 GFLOP, but a
single conv over a very large tile can still exceed it. Split such dispatches into row bands.

## 3. Features (small)
Alpha channel; RealESRGAN_x2plus; realesr-general-x4v3.

## 4. Portability (medium)
Verified on one AMD GPU only. Run `make test` on Intel and NVIDIA.
