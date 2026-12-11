# tinyesrgan

[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) upscaling in plain C, with a command line in the style of
[realesrgan-ncnn-vulkan](https://github.com/xinntao/Real-ESRGAN-ncnn-vulkan) and two backends behind one small API
(`src/esrgan/esrgan.h`):

- **gl**: OpenGL 4.3 core compute shaders, fp32, no extensions; links nothing (libEGL is `dlopen`ed) and needs no
  display server.
- **cpu**: AVX2/FMA + OpenMP.

## Usage

Build as described in the [top-level README](../README.md).

```sh
./tinyesrgan -i input.jpg -o output.png
./tinyesrgan -i input_dir -o output_dir -n realesrgan-x4plus
```

```console
Usage: tinyesrgan -i infile -o outfile [options]...
       tinyesrgan -i indir -o outdir [options]...

  -h                   show this help
  -V                   show the version
  -v                   verbose output: a progress bar and a line per image, and with the GPU,
                       GPU time per kind of shader
  -i input-path        input image path (jpg/png), directory, or video file (needs ffmpeg)
  -o output-path       output image path (jpg/png), directory, or video file (needs ffmpeg)
  -s scale             upscale ratio (2, 3, 4. default=4)
  -t tile-size         tile size (>=32/0=auto, default=0)
  -x                   TTA mode: average over 8 flips/rotations (8x slower)
  -m model-path        folder with the models (default=models next to the program)
  -n model-name        realesr-animevideov3 (default) | realesrgan-x4plus | realesrgan-x4plus-anime |
                       realesrnet-x4plus (not downloaded by fetch_models.sh)
  -g gpu-id            gpu device to use (-1=cpu, default=auto)
  -j load:proc:save    thread count (default=1:1:2; only the save count has an effect)
  -f format            output image format in directory mode (png/jpg, default=png)
  -c codec             video output: ffmpeg encoder, e.g. libsvtav1 (default: ffmpeg's for the file type)
  -q quality           video output: CRF 0-63, lower is better (libx264/x265, vp9, av1; else ffmpeg's -q:v)
```

With `-g` unset the GPU is used, falling back to the CPU.

Differences from realesrgan-ncnn-vulkan: no webp, and one GPU at a time.
TTA (`-x`) works as in realesrgan-ncnn-vulkan: every tile is also upscaled flipped and transposed (8 orientations), and
the 8 outputs are averaged before they are rounded to 8 bits. It takes 8x the time.
Video: with `-i` a video file (mp4, mkv, mov, avi, webm, gif ...) and/or `-o` a video file, tinyesrgan runs the `ffmpeg`
and `ffprobe` programs found on `PATH`; nothing is linked. A video goes to a directory of images
(`00000001.png`, ...) or to a video of the same frame rate, and a directory of equally sized images to a video (24 fps).
The encoder is ffmpeg's default for the extension (yuv420p, one pixel of padding for an odd size); `-c` picks another
encoder, `-q` the quality. A build of ffmpeg without libx264 falls back to the poor MPEG-4 part 2: see
`ffmpeg -encoders`. The first audio track of a video input goes along: copied as is when the output has the same
extension, else re-encoded by ffmpeg. A rotation flag is ignored, and transparency is dropped.
Transparency is kept in PNG output (the alpha channel is upscaled with bicubic, not by the model).
`-s 2` and `-s 3` run the 4x model and downscale the result (bicubic). `realesrnet-x4plus` is not part of the fetched
release; put `realesrnet-x4plus.bin` in the model folder to use it.

## Implementation

Tensors live in SSBOs in a pack4 layout (`vec4[C/4][H][W]`); conv weights are pre-packed as `mat4`. Everything is one
generic 3x3 conv shader specialised with `#define`s: plane offsets make the RRDB dense-block concatenation free,
residuals and activations are fused into the conv, and the nearest 2x upsample is folded into its input reads.

The trunk of the RRDB models (x4plus, x4plus-anime: all convs between the first and the upsampling) runs as Winograd
F(4x4, 3x3) instead: an input transform, a batched GEMM over the 36 transformed positions, and an output transform with
the activation and residuals fused in. Each dense-block conv transforms only the input planes the previous convs added.
The weights are transformed on the GPU at load time.

What did not pay off on the Renoir iGPU, so nobody tries it again (`-v` shows GPU time per kind of shader):
- Winograd for the 64-to-64-channel convs (animevideov3, the x4plus upsampling): the direct shader already runs at
  about 75% of fp32 peak, and with 64 input channels the transforms cost as much as the GEMM; slower overall.
- fp16 storage (`packHalf2x16`) of the transformed inputs or of the GEMM output: a third less time in the Winograd
  shaders, but up to 4 uint8 levels off on x4plus, either way.
- Other GEMM tilings (32-256 threads per workgroup, 1-4 tiles per thread, 4-16 output channel groups): all slower.
  The trunk is limited by memory bandwidth: its GEMM alone moves about 30 GB/s.

GPU work is submitted about every 100 GFLOP, and a conv with more work than that (the 4x-resolution convs of a large
tile) is dispatched in bands of rows, so no submission comes near the kernel's job timeout (amdgpu: 2 s); `-v` prints
the longest single dispatch.

Large images are processed in tiles. animevideov3 pads tiles by its receptive field radius (18 px), so tiling does not
change its output. The x4plus models have a larger receptive field, so their tiles differ slightly at the seams.

The CPU backend packs 8 channels per element and runs every conv as Winograd F(4x4, 3x3) (shared with tinyrife, in
`src/common/wino.h`), with the activation and residuals fused into its output transform. The transformed weights take
4x the space: about 550 MB peak memory for x4plus.

## Speed

One image including setup, Ryzen 5 PRO 4650U (6 threads) and its Radeon iGPU:

| model | input | GPU | CPU |
|---|---|---|---|
| animevideov3 | 320x180 | 0.20 s | 0.12 s |
| animevideov3 | 640x480 | 0.69 s | 0.56 s |
| x4plus-anime | 128x128 | 0.30 s | 0.38 s |
| x4plus | 128x128 | 0.73 s | 1.15 s |

At 256x256, x4plus takes 2.8 s on the GPU; of the 2.1 s of GPU time, the Winograd GEMM is about half and its input and
output transforms about a fifth each.

A directory runs as fast as its GPU work: 20 photo-like 320x180 frames to 1280x720 take 1.82 s for 1.62 s of GPU time.
Writing overlaps the GPU, and PNG output uses our own encoder (`src/common/png.c`), 7x faster than stb's; with stb,
the writers' CPU load slowed the iGPU by 13% and the run took 2.10 s.

Against realesrgan-ncnn-vulkan 20220424 (fp16, Vulkan via RADV) on the same iGPU, both at their defaults, wall time:

| model | input | GL | ncnn |
|---|---|---|---|
| animevideov3 | 320x180 | **0.23 s** | 0.41 s |
| animevideov3 | 640x480 | **0.73 s** | 1.17 s |
| animevideov3 | 1280x720 | **1.91 s** | 3.08 s |
| animevideov3 | 1920x1080 | **4.19 s** | 6.60 s |
| x4plus-anime | 128x128 | **0.34 s** | 0.93 s |
| x4plus-anime | 256x256 | **0.93 s** | 2.32 s |
| x4plus | 128x128 | **0.87 s** | 2.63 s |
| x4plus | 256x256 | **2.46 s** | 6.89 s (`-t 128`) |

20 frames in directory mode:

| model | input | GL | ncnn |
|---|---|---|---|
| animevideov3 | 640x480 | **9.5 s** | 15.9 s |
| animevideov3 | 1280x720 | **31.6 s** | 46.3 s |
| x4plus-anime | 256x256 | **14.1 s** | 36.4 s (`-t 128`) |
| x4plus | 128x128 | **11.0 s** | 32.3 s (`-t 128`) |

With its automatic tile size, ncnn's x4plus at 256x256 (and `-t 200` or more) and x4plus-anime in directory mode
fail with `vkQueueSubmit failed -4`: the GPU job runs past the amdgpu timeout and is killed, and the output is mostly
black. Its numbers above marked `-t 128` use the largest tile that worked. Where ncnn works, its output is on average
0.1-1.2 uint8 levels from tinyesrgan's.

## Accuracy

Weights are the fp16 ncnn files, computed in fp32. Against the PyTorch models with the official `.pth` weights (through
the earlier Python implementation, which matched PyTorch within 1 level) the output differs by at most 1 uint8 level for
animevideov3 and 2 for x4plus on the test images.

The CPU and GPU backends agree within 1 uint8 level on the test images.
