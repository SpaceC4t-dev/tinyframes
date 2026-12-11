#!/bin/sh
# Fetch the ncnn models into models/: RIFE v4.6 from rife-ncnn-vulkan, and Real-ESRGAN from the official
# realesrgan-ncnn-vulkan release, with their licenses (models/licenses/). Needs curl, sha256sum and unzip.
#
# Usage: ./fetch_models.sh [rife|esrgan]   (default: both)
set -e
cd "$(dirname "$0")"
want=${1:-all}
case $want in all|rife|esrgan) ;; *) echo "usage: $0 [rife|esrgan]" >&2; exit 2 ;; esac
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
download() { # url, sha256, destination
  curl -fsSL -o "$tmp/download" "$1"
  echo "$2  $tmp/download" | sha256sum -c --quiet
  mv "$tmp/download" "$3"
}

mkdir -p models/licenses
if [ $want != esrgan ] && [ ! -f models/licenses/Practical-RIFE.txt ]; then
  download https://raw.githubusercontent.com/hzwer/Practical-RIFE/bbfd2ea90910789a860ea3e2b32a240cd577b75e/LICENSE \
    7932fb49341512b959b1744a6d9cbb39e5a1ec89da438a34d0454d5d8df9fecd models/licenses/Practical-RIFE.txt
  download https://raw.githubusercontent.com/nihui/rife-ncnn-vulkan/a7532fc3f9f8f008cd6eecd6f2ffe2a9698e0cf7/LICENSE \
    a73beab18143600af0b10c6050a953ec233775ce31c2bf3373a794db535329fd models/licenses/rife-ncnn-vulkan.txt
fi
if [ $want != rife ] && [ ! -f models/licenses/Real-ESRGAN.txt ]; then
  download https://raw.githubusercontent.com/xinntao/Real-ESRGAN/v0.2.5.0/LICENSE \
    4a699ec4863d96a91fc265948a0c90033f7e8735d515524dcf3444736406e0c2 models/licenses/Real-ESRGAN.txt
fi

if [ $want != esrgan ] && [ ! -f models/rife-v4.6/flownet.bin ]; then
  mkdir -p models/rife-v4.6
  download https://raw.githubusercontent.com/nihui/rife-ncnn-vulkan/a7532fc3f9f8f008cd6eecd6f2ffe2a9698e0cf7/models/rife-v4.6/flownet.bin \
    f334ed2260149ce0188a6dcf049844e8b0cdd912e01cbcfb63553157d2508958 models/rife-v4.6/flownet.bin
fi

if [ $want != rife ] && { [ ! -f models/realesr-animevideov3-x4.bin ] || [ ! -f models/realesrgan-x4plus.bin ] ||
                          [ ! -f models/realesrgan-x4plus-anime.bin ]; }; then
  mkdir -p models
  download https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-ubuntu.zip \
    e5aa6eb131234b87c0c51f82b89390f5e3e642b7b70f2b9bbe95b6a285a40c96 "$tmp/esrgan.zip"
  unzip -qoj "$tmp/esrgan.zip" models/realesr-animevideov3-x4.bin models/realesrgan-x4plus.bin models/realesrgan-x4plus-anime.bin -d models
fi
echo "models: models"
