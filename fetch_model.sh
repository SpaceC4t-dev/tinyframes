#!/bin/sh
# Fetch the Real-ESRGAN ncnn models into models/ from the official realesrgan-ncnn-vulkan release.
# Needs curl, sha256sum and unzip.
set -e
cd "$(dirname "$0")"
url=https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-ubuntu.zip
sum=e5aa6eb131234b87c0c51f82b89390f5e3e642b7b70f2b9bbe95b6a285a40c96
mkdir -p models
if [ ! -f models/realesr-animevideov3-x4.bin ] || [ ! -f models/realesrgan-x4plus.bin ] || [ ! -f models/realesrgan-x4plus-anime.bin ]; then
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  curl -fsSL -o "$tmp/models.zip" $url
  echo "$sum  $tmp/models.zip" | sha256sum -c --quiet
  unzip -qoj "$tmp/models.zip" models/realesr-animevideov3-x4.bin models/realesrgan-x4plus.bin models/realesrgan-x4plus-anime.bin -d models
fi
echo "models: models"
