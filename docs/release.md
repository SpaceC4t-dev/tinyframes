# tinyframes

Two small command-line programs:

- **tinyrife**: frame interpolation with RIFE v4.6. Details: [tinyrife.md](tinyrife.md)
- **tinyesrgan**: image upscaling with Real-ESRGAN. Details: [tinyesrgan.md](tinyesrgan.md)

The models are in `models/`, so the programs work as unpacked. Source code:
[github.com/SpaceC4t-dev/tinyframes](https://github.com/SpaceC4t-dev/tinyframes).

## Requirements

- A 64-bit x86 CPU.
- Linux with glibc 2.35 or later (Ubuntu 22.04, Debian 12, Fedora 36 and newer), or Windows 10 version 1903 or later.
- For the GPU: a driver with OpenGL 4.3. On Linux that means `libEGL.so.1` (Mesa, or NVIDIA's driver); no display
  server is needed.
- Without a usable GPU, the programs run on the CPU, which needs AVX2 and FMA (Intel since 2013, AMD since 2015).

## Use

Linux:

```sh
./tinyrife -0 frame0.png -1 frame1.png -o middle.png
./tinyrife -i frames/ -o frames_x2/
./tinyesrgan -i photo.jpg -o photo_x4.png
```

Windows, in a Command Prompt or PowerShell in this folder:

```bat
tinyrife.exe -0 frame0.png -1 frame1.png -o middle.png
tinyesrgan.exe -i photo.jpg -o photo_x4.png
```

`-h` lists the options; `-v` prints the version and which GPU or CPU is used.

On Windows, `-g 0` is the only GPU id: the programs use the GPU that Windows picks for them, and on laptops with two GPUs
they ask for the faster one. The work is split into short GPU jobs, but if Windows still
resets the GPU (its timeout is 2 seconds a job), `-g -1` runs on the CPU instead.

## Licenses

The programs are under the MIT License (`LICENSE.txt`). They include stb (`licenses/stb.txt`) and, on Windows,
winpthreads (`licenses/winpthreads.txt`). The models are under their publishers' licenses, in `models/licenses/`: RIFE
from Practical-RIFE and rife-ncnn-vulkan (MIT), Real-ESRGAN (BSD 3-Clause).
