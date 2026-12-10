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
  -v                   verbose output
  -i input-path        input image path (jpg/png) or directory
  -o output-path       output image path (jpg/png) or directory
  -s scale             upscale ratio (2, 3, 4. default=4)
  -t tile-size         tile size (>=32/0=auto, default=0)
  -m model-path        folder with the models (default=models next to the program)
  -n model-name        realesr-animevideov3 (default) | realesrgan-x4plus | realesrgan-x4plus-anime |
                       realesrnet-x4plus
  -g gpu-id            gpu device to use (-1=cpu, default=auto)
  -j load:proc:save    thread count (default=1:1:2; only the save count has an effect)
  -f format            output image format in directory mode (png/jpg, default=png)
```

With `-g` unset the GPU is used, falling back to the CPU.

Differences from realesrgan-ncnn-vulkan: no webp, no TTA (`-x`), and one GPU at a time.
Transparency is kept in PNG output (the alpha channel is upscaled with bicubic, not by the model).
`-s 2` and `-s 3` run the 4x model and downscale the result (bicubic). `realesrnet-x4plus` is not part of the fetched
release; put `realesrnet-x4plus.bin` in the model folder to use it.

## Implementation

Tensors live in SSBOs in a pack4 layout (`vec4[C/4][H][W]`); conv weights are pre-packed as `mat4`. Everything is one
generic 3x3 conv shader specialised with `#define`s: plane offsets make the RRDB dense-block concatenation free,
residuals and activations are fused into the conv, and the nearest 2x upsample is folded into its input reads.

Large images are processed in tiles. animevideov3 pads tiles by its receptive field radius (18 px), so tiling does not
change its output. The x4plus models have a larger receptive field, so their tiles differ slightly at the seams.

The CPU backend packs 8 channels per element and runs every conv as Winograd F(4x4, 3x3) (shared with tinyrife, in
`src/common/wino.h`), with the activation and residuals fused into its output transform. The transformed weights take
4x the space: about 550 MB peak memory for x4plus.

## Speed

One image including setup, Ryzen 5 PRO 4650U (6 threads) and its Radeon iGPU:

| model | input | GPU | CPU |
|---|---|---|---|
| animevideov3 | 320x180 | 0.11 s | 0.12 s |
| animevideov3 | 640x480 | 0.48 s | 0.52 s |
| x4plus-anime | 128x128 | 0.24 s | 0.26 s |
| x4plus | 128x128 | 0.71 s | 0.67 s |

## Accuracy

Weights are the fp16 ncnn files, computed in fp32. Against the PyTorch models with the official `.pth` weights (through
the earlier Python implementation, which matched PyTorch within 1 level) the output differs by at most 1 uint8 level for
animevideov3 and 2 for x4plus on the test images.

The CPU and GPU backends agree within 1 uint8 level on the test images.
