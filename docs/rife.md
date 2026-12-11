# tinyrife

RIFE v4.6 frame interpolation ([Practical-RIFE](https://github.com/hzwer/Practical-RIFE) weights, via the
[rife-ncnn-vulkan](https://github.com/nihui/rife-ncnn-vulkan) model files) in plain C, with two backends behind one
small API (`src/rife/rife.h`):

- **gl**: OpenGL 4.3 core compute shaders, fp32, no extensions; links nothing (libEGL is `dlopen`ed) and needs no
  display server.
- **cpu**: AVX2/FMA + OpenMP.

Both are hardcoded to this one network and match the PyTorch reference within 1 uint8 level. The command line follows
rife-ncnn-vulkan.

## Usage

Build as described in the [top-level README](../README.md).

```sh
./tinyrife -0 0.png -1 1.png -o 01.png
./tinyrife -i input_frames -o output_frames
```

```console
Usage: tinyrife -0 infile -1 infile1 -o outfile [options]...
       tinyrife -i indir -o outdir [options]...

  -h                   show this help
  -V                   show the version
  -v                   verbose output (a progress bar and a line per frame)
  -u                   UHD mode: flow at half resolution (faster for 4K, more robust to large motion)
  -x                   spatial TTA mode: average over 8 flips/rotations (8x slower)
  -z                   temporal TTA mode: average with the frames swapped (2x slower)
  -0 input0-path       input image0 path (jpg/png)
  -1 input1-path       input image1 path (jpg/png)
  -i input-path        input image directory (jpg/png) or video file (needs ffmpeg)
  -o output-path       output image path (jpg/png), directory, or video file (needs ffmpeg)
  -n num-frame         target frame count (default=N*2)
  -s time-step         time step (0~1, default=0.5)
  -m model-path        rife v4.6 model path (default=models/rife-v4.6 next to the program)
  -g gpu-id            gpu device to use (-1=cpu, default=auto)
  -j load:proc:save    thread count (default=1:1:4; only the save count has an effect)
  -f format            output image format in directory mode (png/jpg, default=png)
  -c codec             video output: ffmpeg encoder, e.g. libsvtav1 (default: ffmpeg's for the file type)
  -q quality           video output: CRF 0-63, lower is better (libx264/x265, vp9, av1; else ffmpeg's -q:v)
  -b runs              pair mode: also time this many interpolations
```

Differences from rife-ncnn-vulkan: only the v4.6 model, no webp, one device at a time. With `-g` unset the GPU is used, falling back to the CPU.

## Video

With `-i` a video file (mp4, mkv, mov, avi, webm, gif ...) and/or `-o` a video file, tinyrife runs the `ffmpeg` and
`ffprobe` programs found on `PATH`; nothing is linked. Frames travel as raw RGB over a pipe, so a video can go to a
directory of images, a directory to a video, or a video to a video. The output keeps the input's duration: the frame
rate grows with the frame count (24 fps for a directory). The encoder is ffmpeg's default for the file extension
(yuv420p, so an odd size gets one pixel of padding); `-c` picks another encoder, `-q` the quality. Run
`ffmpeg -encoders` to see which ones your ffmpeg has: a build without libx264 falls back to the poor MPEG-4 part 2. The first audio track of a video input goes along: copied as is
when the output has the same extension, else re-encoded by ffmpeg. A rotation flag in the file is ignored
(frames are processed as stored).

## Implementation

Tensors live in SSBOs in a pack4 layout (`vec4[C/4][H][W]`); conv weights are pre-packed as `mat4` so each 4-in/4-out
step is one `mat4 * vec4`. Shaders:

| shader | role |
|---|---|
| prep | warp + concat + bilinear downscale (align_corners=False) into the block input, fused |
| conv3x3 | stride 1/2, bias, LeakyReLU(0.2), optional residual add; output-channel group per workgroup (uniform weight loads) |
| wino_in / wino_gemm / wino_out | the residual convs of blocks 0-2 (96-192 channels) as Winograd F(4x4, 3x3); block 3 (64 channels) stays direct, where the transforms would cost more than they save |
| deconv | ConvTranspose 4x4/s2 fused with PixelShuffle(2); one thread per input pixel, compile-time taps |
| final | sigmoid mask, two warps, blend, pack RGBA8 |

The flow and mask are never stored at full resolution: the deconvs write each block's (small) output into one buffer,
and `prep` and `final` sum the earlier blocks' outputs, bilinearly upsampled, at the pixels they read
(`shaders/common.glsl`).
| unpack / pack | tight RGB24 <-> padded RGBA8 on the GPU, so the host does no per-pixel work |

Warp matches `grid_sample(bilinear, padding="border", align_corners=True)`.

The CPU backend runs the same network: 4 IFBlocks (192/128/96/64 channels at 1/8..1/1 scale) refine a flow field and a
blend mask, then a fused warp + blend produces the frame. The residual 3x3 convs run as Winograd F(4x4)/F(6x6) in a
packed-8 channel layout (the tile grouping is sized from the detected caches; `RIFE_CACHE=L2,L3slice,L3total`
overrides), the strided convs and the deconv(+PixelShuffle) are direct AVX2/FMA kernels, and warp + concat + downscale
and the final warp + sigmoid blend are fused.

## Measurements

The PyTorch reference is `tests/rife/reference.py`: Practical-RIFE's IFNet in plain PyTorch, reading the same
`flownet.bin` (`python3 tests/rife/reference.py models/rife-v4.6 0.png 1.png out.png [scale] [timestep]`). `make test`
compares the CPU backend with it when torch, numpy and Pillow are installed, and skips that check otherwise.

Accuracy against the PyTorch reference and against ground truth (translated photo crops), with rife-ncnn-vulkan
20221029 (fp16) for comparison:

| motion | GL vs torch (max diff) | ncnn vs torch (max diff) | PSNR vs GT torch / GL / ncnn |
|---|---|---|---|
| 12,6 px (448x384) | 1 | 2 | 39.48 / 39.48 / 39.46 dB |
| 24,10 px (720p) | 1 | 6 | 36.85 / 36.85 / 36.84 dB |
| 64,0 px (720p) | 1 | 26 | 35.34 / 35.34 / 35.30 dB |
| 120,40 px (720p) | 1 | 94 | 25.04 / 25.04 / 25.05 dB |

GL time per frame, AMD Renoir iGPU (Radeon Vega, Mesa 26.2):

| resolution | GL GPU time | rife-ncnn-vulkan |
|---|---|---|
| 128x128 | 7.6 ms | **5.2 ms** |
| 256x256 | **11.1 ms** | 13.8 ms |
| 640x360 | **27.1 ms** | 45.5 ms |
| 960x540 | **54.9 ms** | 99.9 ms |
| 1280x720 | **91.2 ms** | 184.1 ms |
| 1920x1080 | **208.4 ms** | 462.1 ms |

In directory mode, loading, the GPU and writing overlap (a loader thread, the GPU on the main thread, `-j` writer
threads), so the run takes about as long as its GPU work: 40 photo-like 720p frames to 80 in 3.85 s, against 3.65 s of
interpolation. PNG output uses our own encoder (`src/common/png.c`), 7x faster than stb's and 15% smaller: with stb, the
writers' CPU load slowed the iGPU it shares memory and power with by 10%, and the run took 4.35 s.

UHD mode (`-u`) is Practical-RIFE's `scale = 0.5`: every IFBlock runs at half its usual resolution (scales 16, 8, 4, 2,
frames padded to a multiple of 64) and only the final warp is at full resolution. Both backends match the PyTorch
reference with `scale=0.5` within 1 uint8 level. Its output differs from normal mode (it is a different, coarser flow
estimate), so use it where normal mode is too slow or the motion is too large. Time per frame on the same machine:

| resolution | GL | GL `-u` | CPU | CPU `-u` |
|---|---|---|---|---|
| 1920x1080 | 208 ms | 58 ms | 305 ms | 142 ms |
| 3840x2160 | 865 ms | 230 ms | 1181 ms | 562 ms |

TTA (`-x`, `-z`) works as in rife-ncnn-vulkan: the network also runs on the frames flipped and transposed (8
orientations, `-x`) and on the frames swapped at 1 - timestep (`-z`), and after every IFBlock the flow and mask are
averaged over these variants, mapped back to the frames as given. Both together run 16 variants. Each variant's block
output is mapped back and averaged into the single flow and mask, so TTA needs no buffers per variant (the CPU backend
keeps one orientated copy of the frames and flow). This is the same as averaging the accumulated flow as
rife-ncnn-vulkan does: the sum over the blocks is linear, and the upsampling of a block's output commutes with the
flips and transposes. Both backends match `tests/rife/reference.py` with its `tta` argument, a direct port of
rife-ncnn-vulkan's averaging, within 1 uint8 level (0 on the test frames). It costs 8x (`-x`), 2x (`-z`) or 16x
(both) the time: GL at 256x256, 11.1 / 23.0 / 91.1 / 181.3 ms.

CPU time per frame against the same graph in stock PyTorch (same weights; torch 2.15.0+cpu from pip, with oneDNN),
mean ms, Ryzen 5 4650U (6C/12T, Zen 2):

1280x704:

| threads | PyTorch | C impl | speedup |
|--------:|--------:|-------:|--------:|
| 1       | 1079    | 472    | 2.3x    |
| 4       | 523     | 179    | 2.9x    |
| 6       | 516     | 148    | 3.5x    |
| 12      | 607     | 151    | 4.0x    |

256x256:

| threads | PyTorch | C impl | speedup |
|--------:|--------:|-------:|--------:|
| 4       | 38.8    | 16.2   | 2.4x    |
| 12      | 39.2    | 13.7   | 2.9x    |
