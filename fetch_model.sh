#!/bin/sh
# Fetch the RIFE v4.6 ncnn model (flownet.bin) from rife-ncnn-vulkan into models/. Needs curl and sha256sum.
set -e
cd "$(dirname "$0")"
commit=a7532fc3f9f8f008cd6eecd6f2ffe2a9698e0cf7
sum=f334ed2260149ce0188a6dcf049844e8b0cdd912e01cbcfb63553157d2508958
f=models/rife-v4.6/flownet.bin
mkdir -p models/rife-v4.6
if [ ! -f $f ]; then
  curl -fsSL -o $f.part https://raw.githubusercontent.com/nihui/rife-ncnn-vulkan/$commit/models/rife-v4.6/flownet.bin
  echo "$sum  $f.part" | sha256sum -c --quiet
  mv $f.part $f
fi
echo "model: models/rife-v4.6"
