# tinyframes

Small, portable spatial and temporal super-resolution in plain C:

- **tinyrife**: frame interpolation with RIFE v4.6, on the GPU or CPU. [Details](docs/rife.md)
- **tinyesrgan**: image upscaling with Real-ESRGAN, on the GPU or CPU. [Details](docs/esrgan.md)

The command lines follow [rife-ncnn-vulkan](https://github.com/nihui/rife-ncnn-vulkan) and
[realesrgan-ncnn-vulkan](https://github.com/xinntao/Real-ESRGAN-ncnn-vulkan). The GPU code is OpenGL 4.3 compute
shaders; libEGL is `dlopen`ed and no display server is needed. The CPU code is AVX2/FMA + OpenMP (`-g -1`).

## Build and run

Needs Linux on x86-64, a C compiler, make and sh. Fetching the models also needs curl, sha256sum and unzip.

```sh
./fetch_models.sh       # models -> models/ (or: ./fetch_models.sh rife|esrgan)
make                    # ./tinyrife ./tinyesrgan
make test

./tinyrife -i input_frames -o output_frames
./tinyesrgan -i input.jpg -o output.png
```

JPEG EXIF orientation is applied on reading, so photos come out upright (the output carries no orientation tag).

## Layout

```
src/common/     headless GL context, queue, paths, images, shader embedding, Winograd kernels and shaders
src/rife/       command line, GL and CPU backends, shaders
src/esrgan/     command line, GL and CPU backends, shaders
tests/          per-program tests and golden images; shared test images
third_party/    stb_image, stb_image_write
```

## Tests

```sh
make test       # or test-rife, test-esrgan; model and GPU cases are skipped when unavailable
make sanitize   # the same under AddressSanitizer + UBSan
make lint       # warnings as errors
```

## License

The code is under the [MIT License](LICENSE). `third_party/` holds [stb](https://github.com/nothings/stb) headers
(public domain or MIT).

The models are not part of this repository; `fetch_models.sh` downloads them from their publishers, under their own
licenses:

- RIFE: [Practical-RIFE](https://github.com/hzwer/Practical-RIFE) (MIT), model files from
  [rife-ncnn-vulkan](https://github.com/nihui/rife-ncnn-vulkan) (MIT)
- Real-ESRGAN: [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) (BSD 3-Clause)
