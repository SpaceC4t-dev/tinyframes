#!/bin/sh
# Fetch the Real-ESRGAN weights (RealESRGAN_x4plus, realesr-animevideov3) and, optionally, the realesrgan-ncnn-vulkan
# binary + models used for comparison.
set -e
cd "$(dirname "$0")"
mkdir -p ext/weights
R=https://github.com/xinntao/Real-ESRGAN/releases/download
[ -f ext/weights/RealESRGAN_x4plus.pth ] || curl -sSL -o ext/weights/RealESRGAN_x4plus.pth $R/v0.1.0/RealESRGAN_x4plus.pth
[ -f ext/weights/realesr-animevideov3.pth ] || curl -sSL -o ext/weights/realesr-animevideov3.pth $R/v0.2.5.0/realesr-animevideov3.pth
echo "weights: ext/weights"
if [ "$1" = "--ncnn-bin" ]; then
  mkdir -p ext/ncnn-bin && cd ext/ncnn-bin
  [ -f realesrgan-ncnn-vulkan ] || {
    curl -sSLO $R/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-ubuntu.zip
    unzip -qo realesrgan-ncnn-vulkan-20220424-ubuntu.zip && chmod +x realesrgan-ncnn-vulkan
  }
  echo "ncnn binary: ext/ncnn-bin/realesrgan-ncnn-vulkan"
fi
