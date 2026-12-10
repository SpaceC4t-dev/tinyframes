# tinyesrgan

[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) upscaling in plain C with OpenGL 4.3 core compute shaders (fp32,
no extensions), with a command line in the style of
[realesrgan-ncnn-vulkan](https://github.com/xinntao/Real-ESRGAN-ncnn-vulkan). No libraries to link: libEGL is
`dlopen`ed, and no display server is needed.

## Build and run

Needs a C compiler, make and sh. Fetching the models also needs curl, sha256sum and unzip.

```sh
./fetch_model.sh        # models -> models/
make                    # ./tinyesrgan
make test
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
  -g gpu-id            gpu device to use (default=auto)
  -j load:proc:save    thread count (default=1:1:2; only the save count has an effect)
  -f format            output image format in directory mode (png/jpg, default=png)
```

Differences from realesrgan-ncnn-vulkan: no webp, no TTA (`-x`), one GPU at a time, and the alpha channel is dropped.
`-s 2` and `-s 3` run the 4x model and downscale the result (bicubic). `realesrnet-x4plus` is not part of the fetched
release; put `realesrnet-x4plus.bin` in the model folder to use it.

## Layout

```
src/main.c               command line, load and save threads
src/gl.c, esrgan.h       the networks
src/glctx.c, common.c    headless GL context; queue, paths, images (both identical to tinyrife's)
shaders/                 GLSL, embedded into the build by embed.sh
tests/                   end-to-end tests and golden images; fake.c tests the command line without a GPU
third_party/             stb_image, stb_image_write
```

## Implementation

Tensors live in SSBOs in a pack4 layout (`vec4[C/4][H][W]`); conv weights are pre-packed as `mat4`. Everything is one
generic 3x3 conv shader specialised with `#define`s: plane offsets make the RRDB dense-block concatenation free,
residuals and activations are fused into the conv, and the nearest 2x upsample is folded into its input reads.

Large images are processed in tiles. animevideov3 pads tiles by its receptive field radius (18 px), so tiling does not
change its output. The x4plus models have a larger receptive field, so their tiles differ slightly at the seams.

## Accuracy

Weights are the fp16 ncnn files, computed in fp32. Against the PyTorch models with the official `.pth` weights (through
the earlier Python implementation, which matched PyTorch within 1 level) the output differs by at most 1 uint8 level for
animevideov3 and 2 for x4plus on the test images.
