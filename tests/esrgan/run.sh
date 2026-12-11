#!/bin/sh
# End-to-end checks of the command line tool. Run by `make test`. The part that needs the models (./fetch_models.sh) is
# skipped without them, and the GPU cases without a GPU.
#
# The golden images were produced by this implementation after checking it against the PyTorch Real-ESRGAN models
# (within 2 uint8 levels); the tolerance of 1 here covers differences between GL drivers.
cd "$(dirname "$0")/../.." || exit 2
B=${BUILD:-build/esrgan}
BIN=${BIN:-./tinyesrgan}
PNGDIFF=${PNGDIFF:-build/pngdiff}
TO=; command -v timeout >/dev/null 2>&1 && TO="timeout 120"
MODELS=${MODELS:-models}
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
pass=0; fail=0; skip=0
ok()  { echo "PASS  $1"; pass=$((pass + 1)); }
bad() { echo "FAIL  $1${2:+ -- $2}"; fail=$((fail + 1)); }
skp() { echo "SKIP  $1 ($2)"; skip=$((skip + 1)); }
summary() { echo; echo "end-to-end: $pass passed, $fail failed, $skip skipped"; [ "$fail" -eq 0 ]; }

for f in $BIN $B/fake $PNGDIFF; do [ -x "$f" ] || { echo "missing $f: run make first"; exit 2; }; done

check() { d=$1; shift; if $TO "$@" >"$T/log" 2>&1; then ok "$d"; else bad "$d" "$(tail -1 "$T/log")"; fi; }
rejects() { # description, expected message, command...
  d=$1; want=$2; shift 2
  $TO "$@" >"$T/log" 2>&1; rc=$?
  if [ $rc -eq 0 ]; then bad "$d" "exited 0"; elif grep -q -- "$want" "$T/log"; then ok "$d"; else bad "$d" "exit $rc: $(grep -v '^$' "$T/log" | tail -1)"; fi
}

# ---- command line with the fake backend: no GPU, no model ----
check "single file" $B/fake -i tests/data/tiny0.png -o "$T/a.png"
for s in 2 3; do check "-s $s" $B/fake -s $s -i tests/data/tiny0.png -o "$T/s$s.png"; done
check "jpg output" $B/fake -i tests/data/tiny0.png -o "$T/a.jpg"
check "-x is accepted" $B/fake -x -i tests/data/tiny0.png -o "$T/x.png"
check "jpg input" $B/fake -i "$T/a.jpg" -o "$T/b.png"
colortype() { od -An -tu1 -j25 -N1 "$1" | tr -d ' '; }   # PNG header: 2 = RGB, 6 = RGBA
# EXIF orientation: oN.jpg is stored with orientation N, oN_upright.png is it turned upright by PIL (JPEG decoders differ
# by a few levels; a wrong orientation is off by up to 255)
for o in 1 2 3 4 5 6 7 8; do
  $B/fake -i tests/data/exif/o$o.jpg -o "$T/exif$o.png" >/dev/null 2>&1
  $B/fake -i tests/data/exif/o${o}_upright.png -o "$T/exif${o}_ref.png" >/dev/null 2>&1
  check "EXIF orientation $o" $PNGDIFF "$T/exif$o.png" "$T/exif${o}_ref.png" 4
done
check "transparent input" $B/fake -i tests/data/alpha.png -o "$T/alpha.png"
[ "$(colortype "$T/alpha.png")" = 6 ] && ok "transparency is kept" || bad "transparency is kept" "color type $(colortype "$T/alpha.png")"
check "transparent input with -s 2" $B/fake -s 2 -i tests/data/alpha.png -o "$T/alpha2.png"
[ "$(colortype "$T/alpha2.png")" = 6 ] && ok "-s 2 keeps transparency" || bad "-s 2 keeps transparency"
[ "$(colortype "$T/a.png")" = 2 ] && ok "opaque input gives an RGB file" || bad "opaque input gives an RGB file"
check "transparent input to jpg" $B/fake -i tests/data/alpha.png -o "$T/alpha.jpg"
S="$T/in"; mkdir "$S"; cp tests/data/tiny0.png "$S/x.png"; cp tests/data/odd0.png "$S/y.png"; echo notes > "$S/readme.txt"
check "directory, mixed sizes" $B/fake -j 1:2:4 -i "$S" -o "$T/deep/out/"
[ "$(ls "$T/deep/out" | tr '\n' ' ')" = "x.png y.png " ] && ok "directory: output names" || bad "directory: output names" "$(ls "$T/deep/out")"
check "directory: same result as single file" $PNGDIFF "$T/a.png" "$T/deep/out/x.png" 0
check "directory -f jpg" $B/fake -f jpg -i "$S" -o "$T/outj"

# ---- video through ffmpeg: tests/fakeffmpeg stands in for ffmpeg and ffprobe, a "video" is raw RGB frames ----
W=$(od -An -tu1 -j19 -N1 tests/data/tiny0.png | tr -d ' '); H=$(od -An -tu1 -j23 -N1 tests/data/tiny0.png | tr -d ' ')
FAKEFF=${FAKEFF:-build/fakeffmpeg}
LOG="$(cd "$T" && { pwd -W 2>/dev/null || pwd; })/ff.log"; : >"$LOG"   # a path the fakes can open on Windows too
FF="env FAKE_W=$((4 * W)) FAKE_H=$((4 * H)) FAKE_LOG=$LOG"
OLDPATH=$PATH; PATH="$PWD/$FAKEFF:$PATH"   # the fakes first; put back below
V="$T/two"; mkdir "$V"; cp tests/data/tiny0.png "$V/a.png"; cp tests/data/tiny0.png "$V/b.png"
check "directory to video" $FF $B/fake -i "$V" -o "$T/out.mp4"
[ "$(wc -c <"$T/out.mp4")" = $((2 * 16 * W * H * 3)) ] && ok "directory to video: 2 frames, 4x size" || bad "directory to video: size" "$(wc -c <"$T/out.mp4")"
grep -q -- "-s $((4 * W))x$((4 * H)) -framerate 24.00000 -i - .* [^ ]*out.mp4\$" "$LOG" && ok "directory to video: size and frame rate go to ffmpeg" \
  || bad "directory to video: ffmpeg command" "$(tail -1 "$LOG")"
check "video to directory" $FF $B/fake -i "$T/out.mp4" -o "$T/vd"
[ "$(ls "$T/vd" | tr '\n' ' ')" = "00000001.png 00000002.png " ] && ok "video to directory: frame names" || bad "video to directory: names" "$(ls "$T/vd")"
$B/fake -i "$T/a.png" -o "$T/a16.png" >/dev/null 2>&1
check "video to directory: frame content" $PNGDIFF "$T/a16.png" "$T/vd/00000002.png" 0
check "video to video" $FF $B/fake -s 2 -i "$T/out.mp4" -o "$T/out2.webm"
[ "$(wc -c <"$T/out2.webm")" = $((2 * 64 * W * H * 3)) ] && ok "video to video -s 2" || bad "video to video: size" "$(wc -c <"$T/out2.webm")"
check "video: keeps the frame rate" env FAKE_FPS=30000/1001 $FF $B/fake -i "$T/out.mp4" -o "$T/out3.mp4"
grep -q -- "-framerate 29.97003 " "$LOG" && ok "video to video keeps the frame rate" || bad "video to video: frame rate" "$(tail -1 "$LOG")"
rejects "video: sizes must match" "after upscaling" $FF $B/fake -i "$S" -o "$T/mixed.mp4"
check "video -c -q" $TO $FF $B/fake -c libsvtav1 -q 30 -i "$T/out.mp4" -o "$T/cq.mp4"
grep -q -- "-c:v libsvtav1 -crf 30 " "$LOG" && ok "video -c -q go to ffmpeg" || bad "video -c -q: ffmpeg command" "$(tail -1 "$LOG")"
check "video -c libx264 -q is a CRF too" $TO $FF $B/fake -c libvpx-vp9 -q 20 -i "$T/out.mp4" -o "$T/cq2.webm"
grep -q -- "-c:v libvpx-vp9 -crf 20 -b:v 0 " "$LOG" && ok "vp9 gets -b:v 0" || bad "vp9 command" "$(tail -1 "$LOG")"
check "video -q with the default codec uses -q:v" $TO $FF $B/fake -q 5 -i "$T/out.mp4" -o "$T/cq3.mp4"
grep -q -- " -q:v 5 " "$LOG" && ok "default codec: -q:v" || bad "default codec command" "$(tail -1 "$LOG")"
rejects "rejects a bad codec name" "bad value" $FF $B/fake -c "x;y" -i "$T/out.mp4" -o "$T/cq4.mp4"
rejects "rejects -q 64" "bad value" $FF $B/fake -q 64 -i "$T/out.mp4" -o "$T/cq4.mp4"
rejects "video: ffmpeg missing" "cannot run ffprobe" env PATH=/nonexistent $B/fake -i "$T/out.mp4" -o "$T/vd2"
rejects "video: same input and output" "same file" $FF $B/fake -i "$T/out.mp4" -o "$T/out.mp4"
rejects "video: a frame is missing" "ended early" env FAKE_NB=5 $FF $B/fake -i "$T/out.mp4" -o "$T/vd3"
PATH=$OLDPATH

before=$(cat "$S"/*.png | cksum)
rejects "refuses input dir == output dir" "same" $B/fake -i "$S" -o "$S"
[ "$(cat "$S"/*.png | cksum)" = "$before" ] && ok "inputs untouched afterwards" || bad "inputs were modified"
mkdir "$T/clash"; cp tests/data/tiny0.png "$T/clash/a.png"; cp "$T/a.jpg" "$T/clash/a.jpg"
rejects "rejects two inputs with one output name" "would both be written" $B/fake -i "$T/clash" -o "$T/e1"
mkdir "$T/corrupt"; head -c 100 tests/data/tiny0.png > "$T/corrupt/a.png"; cp tests/data/tiny0.png "$T/corrupt/b.png"
rejects "reports a corrupt image" "a.png: truncated image" $B/fake -i "$T/corrupt" -o "$T/e2"
rejects "says why an input is unreadable" "README.md: not a PNG or JPEG image" $B/fake -i README.md -o "$T/e.png"
[ -f "$T/e2/b.png" ] && ok "carries on after a corrupt image" || bad "carries on after a corrupt image"
# file names beyond ASCII (on Windows this needs the UTF-8 code page from src/common/win.manifest)
mkdir "$T/zażółć"; cp tests/data/tiny0.png "$T/zażółć/ćma.png"
check "UTF-8 file names" $B/fake -i "$T/zażółć" -o "$T/zażółć/wynik"
[ -f "$T/zażółć/wynik/ćma.png" ] && ok "UTF-8 output name" || bad "UTF-8 output name"
mkdir "$T/empty"
rejects "rejects an empty directory"   "no .png or .jpg" $B/fake -i "$T/empty" -o "$T/e3"
rejects "rejects an unknown extension" "must end in"     $B/fake -i tests/data/tiny0.png -o "$T/a.webp"
rejects "rejects -s 5"                 "bad value"       $B/fake -s 5 -i tests/data/tiny0.png -o "$T/e.png"
rejects "rejects -t 8"                 "bad value"       $B/fake -t 8 -i tests/data/tiny0.png -o "$T/e.png"
rejects "rejects unknown options"      "bad argument"    $B/fake -k 1
rejects "rejects no arguments"         "Usage"           $B/fake
rejects "rejects a missing GPU id"     "no such GPU"     $B/fake -g 7 -i tests/data/tiny0.png -o "$T/e.png"
check "-h exits 0" $BIN -h
$BIN -V >"$T/ver" 2>&1 && grep -q "^tinyesrgan ." "$T/ver" && ok "-V prints the version" || bad "-V prints the version" "$(cat "$T/ver")"
# the usage in docs/esrgan.md is the -h output
$BIN -h | tr -d '\r' >"$T/help"
sed -n '/^```console$/,/^```$/p' docs/esrgan.md | sed '1d;$d' >"$T/dochelp"
cmp -s "$T/help" "$T/dochelp" && ok "docs/esrgan.md shows the -h output" || bad "docs/esrgan.md shows the -h output" "differs"

[ -f "$MODELS/realesr-animevideov3-x4.bin" ] || { skp "model tests" "no models in $MODELS: run ./fetch_models.sh"; summary; exit; }
# ---- real models ----
mkdir "$T/m_trunc" "$T/m_trail"
head -c 100000 "$MODELS/realesr-animevideov3-x4.bin" > "$T/m_trunc/realesr-animevideov3-x4.bin"
{ cat "$MODELS/realesr-animevideov3-x4.bin"; echo x; } > "$T/m_trail/realesr-animevideov3-x4.bin"

backend() { # name, -g value
  b=$1; run="$BIN -g $2"
  for n in realesr-animevideov3 realesrgan-x4plus realesrgan-x4plus-anime; do
    if $TO $run -m "$MODELS" -n $n -i tests/data/tiny0.png -o "$T/${b}_$n.png" >"$T/log" 2>&1; then
      check "$b $n matches golden" $PNGDIFF "$T/${b}_$n.png" tests/esrgan/golden/$n.png 1
    else bad "$b $n" "$(tail -1 "$T/log")"; fi
  done
  # animevideov3 pads tiles by its receptive field radius, so tiling must not change the result
  $run -m "$MODELS" -i tests/data/frame0.png -o "$T/${b}_whole.png" >/dev/null 2>&1
  $run -m "$MODELS" -t 64 -i tests/data/frame0.png -o "$T/${b}_tiled.png" >/dev/null 2>&1
  check "$b tiled equals untiled" $PNGDIFF "$T/${b}_whole.png" "$T/${b}_tiled.png" 1
  check "$b directory with changing image sizes" $run -m "$MODELS" -i "$S" -o "$T/real_$b"
  check "$b size change does not affect results" $PNGDIFF "$T/real_$b/x.png" "$T/${b}_realesr-animevideov3.png" 0
  # TTA: golden, and tiled (windows that are not square: the transposed variants have a shape of their own) must equal
  # untiled, as without TTA
  if $TO $run -x -m "$MODELS" -i tests/data/odd0.png -o "$T/${b}_tta.png" >"$T/log" 2>&1; then
    check "$b -x matches golden" $PNGDIFF "$T/${b}_tta.png" tests/esrgan/golden/realesr-animevideov3-tta.png 1
  else bad "$b -x" "$(tail -1 "$T/log")"; fi
  $run -x -m "$MODELS" -t 48 -i tests/data/odd0.png -o "$T/${b}_tta_tiled.png" >/dev/null 2>&1
  check "$b -x tiled equals untiled" $PNGDIFF "$T/${b}_tta.png" "$T/${b}_tta_tiled.png" 1

  rejects "$b rejects a truncated model"   "truncated"                $run -m "$T/m_trunc" -i tests/data/tiny0.png -o "$T/r.png"
  rejects "$b rejects trailing model data" "unexpected trailing data" $run -m "$T/m_trail" -i tests/data/tiny0.png -o "$T/r.png"
  rejects "$b rejects a missing model"     "cannot open"              $run -m "$T/nonexistent" -i tests/data/tiny0.png -o "$T/r.png"
  rejects "$b rejects an unknown model"    "unknown model"            $run -m "$MODELS" -n nope -i tests/data/tiny0.png -o "$T/r.png"
}

backend cpu -1
# with only software OpenGL available (forced here, on Mesa), automatic mode must not pick it over the CPU backend
if LIBGL_ALWAYS_SOFTWARE=1 $TO $BIN -v -m "$MODELS" -i tests/data/tiny0.png -o "$T/sw.png" >"$T/log" 2>&1 && ! grep -q "llvmpipe\|softpipe" "$T/log"; then
  ok "auto mode skips software OpenGL"
else bad "auto mode skips software OpenGL" "$(grep -m1 'device\|backend' "$T/log")"; fi
# GPU: skip (not fail) on machines without a GL 4.3 device
if $BIN -g 0 -m "$MODELS" -i tests/data/tiny0.png -o "$T/probe.png" >"$T/log" 2>&1 || ! grep -q "^GPU 0:" "$T/log"; then
  backend gl 0
else skp "gl" "$(tail -1 "$T/log")"; fi

summary
