# tinyrife

RIFE v4.6 frame interpolation ([Practical-RIFE](https://github.com/hzwer/Practical-RIFE) weights, via the
[rife-ncnn-vulkan](https://github.com/nihui/rife-ncnn-vulkan) model files) in plain C, with two backends behind one
small API (`src/rife.h`):

- **gl**: OpenGL 4.3 core compute shaders, fp32, no extensions; links nothing (libEGL is `dlopen`ed) and needs no
  display server.
- **cpu**: AVX2/FMA + OpenMP.

Both are hardcoded to this one network and match the PyTorch reference within 1 uint8 level. The command line follows
rife-ncnn-vulkan.

## Build and run

Needs a C compiler, make and sh. Fetching the model also needs curl and sha256sum.

```sh
./fetch_model.sh        # model -> models/
make                    # ./tinyrife
make test
./tinyrife -0 0.png -1 1.png -o 01.png
./tinyrife -i input_frames -o output_frames
```

```console
Usage: tinyrife -0 infile -1 infile1 -o outfile [options]...
       tinyrife -i indir -o outdir [options]...

  -h                   show this help
  -v                   verbose output
  -0 input0-path       input image0 path (jpg/png)
  -1 input1-path       input image1 path (jpg/png)
  -i input-path        input image directory (jpg/png)
  -o output-path       output image path (jpg/png) or directory
  -n num-frame         target frame count (default=N*2)
  -s time-step         time step (0~1, default=0.5)
  -m model-path        rife v4.6 model path (default=models/rife-v4.6 next to the program)
  -g gpu-id            gpu device to use (-1=cpu, default=auto)
  -j load:proc:save    thread count (default=1:1:4; only the save count has an effect)
  -f format            output image format in directory mode (png/jpg, default=png)
  -b runs              pair mode: also time this many interpolations
```

Differences from rife-ncnn-vulkan: only the v4.6 model, no webp, no TTA or UHD modes (`-x`, `-z`, `-u`), one device at
a time. With `-g` unset the GPU is used, falling back to the CPU.

## Layout

```
src/main.c               command line, load and save threads
src/rife.h               the interface both backends implement
src/gl.c                 GL backend          shaders/   its GLSL, embedded into the build by embed.sh
src/cpu.c                CPU backend         (net_forward() is the whole pipeline: read it first)
src/glctx.c, common.c    headless GL context; queue, paths, images (both identical to tinyesrgan's)
tests/                   kernel unit tests, end-to-end tests, golden images
third_party/             stb_image, stb_image_write
```

## Tests

```sh
make test       # needs the model for the end-to-end part; GPU cases are skipped without OpenGL 4.3
make sanitize   # the same suite under AddressSanitizer + UBSan
make lint       # warnings as errors
```

- `tests/test_kernels.c` checks the CPU kernels against naive references (no model needed).
- `tests/run.sh` checks both backends against golden images (tolerance 1 uint8 level) and each other, and the command
  line against a fake backend (`tests/fake.c`), without a model or GPU.

## Implementation

Tensors live in SSBOs in a pack4 layout (`vec4[C/4][H][W]`); conv weights are pre-packed as `mat4` so each 4-in/4-out
step is one `mat4 * vec4`. Shaders:

| shader | role |
|---|---|
| prep | warp + concat + bilinear downscale (align_corners=False) into the block input, fused |
| conv3x3 | stride 1/2, bias, LeakyReLU(0.2), optional residual add; output-channel group per workgroup (uniform weight loads) |
| deconv | ConvTranspose 4x4/s2 fused with PixelShuffle(2); one thread per input pixel, compile-time taps |
| update | bilinear upsample of block output, accumulate flow (x scale) and mask |
| final | sigmoid mask, two warps, blend, pack RGBA8 |
| unpack / pack | tight RGB24 <-> padded RGBA8 on the GPU, so the host does no per-pixel work |

Warp matches `grid_sample(bilinear, padding="border", align_corners=True)`.

The CPU backend runs the same network: 4 IFBlocks (192/128/96/64 channels at 1/8..1/1 scale) refine a flow field and a
blend mask, then a fused warp + blend produces the frame. The residual 3x3 convs run as Winograd F(4x4)/F(6x6) in a
packed-8 channel layout (the tile grouping is sized from the detected caches; `RIFE_CACHE=L2,L3slice,L3total`
overrides), the strided convs and the deconv(+PixelShuffle) are direct AVX2/FMA kernels, and warp + concat + downscale
and the final warp + sigmoid blend are fused.

## Measurements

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
| 128x128 | 8.1 ms | **5.2 ms** |
| 256x256 | **12.1 ms** | 13.8 ms |
| 640x360 | **32.4 ms** | 45.5 ms |
| 960x540 | **66.5 ms** | 99.9 ms |
| 1280x720 | **110.8 ms** | 184.1 ms |
| 1920x1080 | **249.7 ms** | 462.1 ms |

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
