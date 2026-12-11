#!/bin/sh
# End-to-end checks of the command line tool. Run by `make test`. The part that needs the model (./fetch_models.sh) is
# skipped without it.
#
# The golden images matched the PyTorch RIFE v4.6 reference (tests/rife/reference.py, also run here when torch is
# installed) within 1 uint8 level, which is also the tolerance here: the CPU Winograd tile choice depends on cache
# sizes and GL drivers differ in the last bit.
cd "$(dirname "$0")/../.." || exit 2
B=${BUILD:-build/rife}
BIN=${BIN:-./tinyrife}
PNGDIFF=${PNGDIFF:-build/pngdiff}
TO=; command -v timeout >/dev/null 2>&1 && TO="timeout 60"   # a hung pipeline must fail a test, not stall the suite
MODEL=${MODEL:-models/rife-v4.6}
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
pass=0; fail=0; skip=0
ok()  { echo "PASS  $1"; pass=$((pass + 1)); }
bad() { echo "FAIL  $1${2:+ -- $2}"; fail=$((fail + 1)); }
skp() { echo "SKIP  $1 ($2)"; skip=$((skip + 1)); }
summary() { echo; echo "end-to-end: $pass passed, $fail failed, $skip skipped"; [ "$fail" -eq 0 ]; }

for f in $BIN $B/fake $PNGDIFF; do [ -x "$f" ] || { echo "missing $f: run make first"; exit 2; }; done

same() { cmp -s "$1" "$2"; }
check() { d=$1; shift; if "$@" >"$T/log" 2>&1; then ok "$d"; else bad "$d" "$(tail -1 "$T/log")"; fi; }
rejects() { # description, expected message, command...
  d=$1; want=$2; shift 2
  $TO "$@" >"$T/log" 2>&1; rc=$?
  if [ $rc -eq 0 ]; then bad "$d" "exited 0"; elif grep -q -- "$want" "$T/log"; then ok "$d"; else bad "$d" "exit $rc: $(grep -v '^$' "$T/log" | tail -1)"; fi
}
count() { ls "$1" | wc -l; }

# ---- directory mode with the fake backend: no GPU, no model ----
S="$T/seq"; mkdir "$S"; cp tests/data/tiny0.png "$S/a.png"; cp tests/data/tiny1.png "$S/b.png"; cp tests/data/tiny0.png "$S/c.png"
for j in 1 3 1:2:16; do
  rm -rf "$T/o"
  check "dir -j $j" $TO $B/fake -j $j -i "$S" -o "$T/o"
  [ "$(count "$T/o")" = 6 ] && same "$S/a.png" "$T/o/00000001.png" && same "$S/b.png" "$T/o/00000003.png" \
    && same "$S/c.png" "$T/o/00000005.png" && same "$S/c.png" "$T/o/00000006.png" \
    && ok "dir -j $j: 3 -> 6 frames, inputs copied byte for byte" || bad "dir -j $j: layout" "$(ls "$T/o")"
done
$B/fake -0 "$S/a.png" -1 "$S/b.png" -o "$T/mid.png" >/dev/null 2>&1
check "dir: in-between frame equals pair mode" $PNGDIFF "$T/mid.png" "$T/o/00000002.png" 0
check "dir -n 9" $TO $B/fake -n 9 -i "$S" -o "$T/o9"
[ "$(count "$T/o9")" = 9 ] && ok "dir -n 9 writes 9 frames" || bad "dir -n 9 count" "$(count "$T/o9")"
check "dir -n 1 (fewer than inputs)" $TO $B/fake -n 1 -i "$S" -o "$T/o1"
check "dir -f jpg" $TO $B/fake -f jpg -i "$S" -o "$T/oj"
[ -f "$T/oj/00000006.jpg" ] && ok "dir -f jpg names" || bad "dir -f jpg names"
check "jpg frames can be read back" $TO $B/fake -i "$T/oj" -o "$T/ojj"
check "dir: nested output, trailing slash" $TO $B/fake -i "$S/" -o "$T/deep/nested/out/"

before=$(cat "$S"/*.png | cksum)
rejects "dir refuses input == output"       "same"                  $B/fake -i "$S" -o "$S"
rejects "dir refuses input == output (alias)" "same"                $B/fake -i "$S" -o "$S/../seq/."
[ "$(cat "$S"/*.png | cksum)" = "$before" ] && ok "inputs untouched afterwards" || bad "inputs were modified"

mkdir "$T/one"; cp tests/data/tiny0.png "$T/one/a.png"
mkdir "$T/mismatch"; cp tests/data/tiny0.png "$T/mismatch/a.png"; cp tests/data/frame0.png "$T/mismatch/b.png"
mkdir "$T/corrupt"; cp tests/data/tiny0.png "$T/corrupt/a.png"; head -c 100 tests/data/tiny1.png > "$T/corrupt/b.png"
: > "$T/afile"
rejects "dir rejects a single frame"        "need at least 2"       $B/fake -i "$T/one" -o "$T/e1"
rejects "dir rejects a size mismatch"       "size mismatch"         $B/fake -i "$T/mismatch" -o "$T/e2"
rejects "dir rejects a corrupt PNG"         "b.png: truncated image" $B/fake -i "$T/corrupt" -o "$T/e3"
rejects "says why an input is missing"      "No such file"          $B/fake -0 "$T/none.png" -1 tests/data/tiny1.png -o "$T/e.png"
rejects "dir rejects a missing input dir"   "cannot open directory" $B/fake -i "$T/nonexistent" -o "$T/e4"
rejects "dir rejects output path = a file"  "not a directory"       $B/fake -i "$S" -o "$T/afile"
rejects "rejects -j 0"                      "bad value"             $B/fake -j 0 -i "$S" -o "$T/e5"
rejects "rejects -s 2"                      "bad value"             $B/fake -s 2 -0 tests/data/tiny0.png -1 tests/data/tiny1.png -o "$T/e.png"
rejects "rejects unknown options"           "bad argument"          $B/fake -k 1
rejects "rejects no arguments"              "Usage"                 $B/fake
rejects "rejects mismatched frame sizes"    "frame sizes differ"    $B/fake -0 tests/data/tiny0.png -1 tests/data/frame1.png -o "$T/e.png"
rejects "rejects a missing GPU id"          "no such GPU"           $B/fake -g 7 -0 tests/data/tiny0.png -1 tests/data/tiny1.png -o "$T/e.png"
$B/fake -0 tests/data/exif/o6.jpg -1 tests/data/exif/o6.jpg -o "$T/exif.png" >/dev/null 2>&1
$B/fake -0 tests/data/exif/o6_upright.png -1 tests/data/exif/o6_upright.png -o "$T/exif_ref.png" >/dev/null 2>&1
check "JPEG EXIF orientation is applied" $PNGDIFF "$T/exif.png" "$T/exif_ref.png" 4
check "-u is accepted" $B/fake -u -0 tests/data/tiny0.png -1 tests/data/tiny1.png -o "$T/u.png"
check "-x -z are accepted" $B/fake -x -z -0 tests/data/tiny0.png -1 tests/data/tiny1.png -o "$T/xz.png"

# ---- video through ffmpeg: tests/fakeffmpeg stands in for ffmpeg and ffprobe, a "video" is raw RGB frames ----
W=$(od -An -tu1 -j19 -N1 tests/data/tiny0.png | tr -d ' '); H=$(od -An -tu1 -j23 -N1 tests/data/tiny0.png | tr -d ' ')
FAKEFF=${FAKEFF:-build/fakeffmpeg}
LOG="$(cd "$T" && { pwd -W 2>/dev/null || pwd; })/ff.log"; : >"$LOG"   # a path the fakes can open on Windows too
FF="env FAKE_W=$W FAKE_H=$H FAKE_LOG=$LOG"
OLDPATH=$PATH; PATH="$PWD/$FAKEFF:$PATH"   # the fakes first; put back below
check "dir to video" $TO $FF $B/fake -i "$S" -o "$T/out.mp4"
[ "$(wc -c <"$T/out.mp4")" = $((6 * W * H * 3)) ] && ok "dir to video: 3 -> 6 frames" || bad "dir to video: size" "$(wc -c <"$T/out.mp4")"
grep -q -- "-s ${W}x${H} -framerate 48.00000 -i - .* [^ ]*out.mp4\$" "$LOG" && ok "dir to video: size and frame rate go to ffmpeg" \
  || bad "dir to video: ffmpeg command" "$(tail -1 "$LOG")"
check "video to dir" $TO $FF $B/fake -i "$T/out.mp4" -o "$T/vd"
[ "$(count "$T/vd")" = 12 ] && ok "video to dir: 6 -> 12 frames" || bad "video to dir: count" "$(count "$T/vd")"
check "video to dir: first frame is the input" $PNGDIFF "$S/a.png" "$T/vd/00000001.png" 0
check "video to video" $TO $FF $B/fake -n 9 -i "$T/out.mp4" -o "$T/out2.mkv"
[ "$(wc -c <"$T/out2.mkv")" = $((9 * W * H * 3)) ] && ok "video to video -n 9" || bad "video to video: size" "$(wc -c <"$T/out2.mkv")"
grep -q -- "-framerate 37.50000 " "$LOG" && ok "video to video keeps the duration (25 fps * 9 / 6)" || bad "video to video: frame rate" "$(tail -1 "$LOG")"
check "video -c -q" $TO $FF $B/fake -c libsvtav1 -q 30 -i "$T/out.mp4" -o "$T/cq.mp4"
grep -q -- "-c:v libsvtav1 -crf 30 " "$LOG" && ok "video -c -q go to ffmpeg" || bad "video -c -q: ffmpeg command" "$(tail -1 "$LOG")"
check "video -c libx264 -q is a CRF too" $TO $FF $B/fake -c libvpx-vp9 -q 20 -i "$T/out.mp4" -o "$T/cq2.webm"
grep -q -- "-c:v libvpx-vp9 -crf 20 -b:v 0 " "$LOG" && ok "vp9 gets -b:v 0" || bad "vp9 command" "$(tail -1 "$LOG")"
check "video -q with the default codec uses -q:v" $TO $FF $B/fake -q 5 -i "$T/out.mp4" -o "$T/cq3.mp4"
grep -q -- " -q:v 5 " "$LOG" && ok "default codec: -q:v" || bad "default codec command" "$(tail -1 "$LOG")"
rejects "rejects a bad codec name" "bad value" $FF $B/fake -c "x;y" -i "$T/out.mp4" -o "$T/cq4.mp4"
rejects "rejects -q 64" "bad value" $FF $B/fake -q 64 -i "$T/out.mp4" -o "$T/cq4.mp4"
rejects "video: ffmpeg missing" "cannot run ffprobe" env PATH=/nonexistent $B/fake -i "$T/out.mp4" -o "$T/vd2"
rejects "video: not found" "cannot read the video" $FF $B/fake -i "$T/none.mp4" -o "$T/vd3"
rejects "video: ends early" "ended after 6 of 9 frames" env FAKE_NB=9 $FF $B/fake -i "$T/out.mp4" -o "$T/vd4"
rejects "video: same input and output" "same file" $FF $B/fake -i "$T/out.mp4" -o "$T/out.mp4"
PATH=$OLDPATH
check "-h exits 0" $BIN -h
$BIN -V >"$T/ver" 2>&1 && grep -q "^tinyrife ." "$T/ver" && ok "-V prints the version" || bad "-V prints the version" "$(cat "$T/ver")"
# the usage in docs/rife.md is the -h output
$BIN -h | tr -d '\r' >"$T/help"
sed -n '/^```console$/,/^```$/p' docs/rife.md | sed '1d;$d' >"$T/dochelp"
cmp -s "$T/help" "$T/dochelp" && ok "docs/rife.md shows the -h output" || bad "docs/rife.md shows the -h output" "differs"

[ -f "$MODEL/flownet.bin" ] || { skp "model tests" "no model at $MODEL: run ./fetch_models.sh"; summary; exit; }

# ---- real backends ----
for m in trunc trail zeros; do mkdir "$T/m_$m"; done
head -c 5000000 "$MODEL/flownet.bin" > "$T/m_trunc/flownet.bin"
{ cat "$MODEL/flownet.bin"; echo x; } > "$T/m_trail/flownet.bin"
head -c 4096 /dev/zero > "$T/m_zeros/flownet.bin"

# End to end with the real ffmpeg and the real model: a 2 s clip with a sine tone, 10 fps, goes through tinyrife.
HAVE_FFMPEG=
command -v ffmpeg >/dev/null 2>&1 && command -v ffprobe >/dev/null 2>&1 && HAVE_FFMPEG=1
probe() { ffprobe -v error -select_streams "$2" -show_entries "$3" -of csv=p=0 "$1" 2>/dev/null | head -1; }   # file, stream, entry
near() { awk -v a="$1" -v b="$2" -v d="$3" 'BEGIN { x = a - b; exit !((x < 0 ? -x : x) <= d) }'; }
video_e2e() { # name, -g value
  n=$1; g=$2
  if [ -z "$HAVE_FFMPEG" ]; then skp "$n video" "ffmpeg and ffprobe not on PATH"; return; fi
  V="$T/vid_$n"; mkdir "$V"
  if ! ffmpeg -v error -f lavfi -i testsrc=size=96x64:rate=10:duration=2 -f lavfi -i sine=frequency=440:duration=2 \
       -c:v mpeg4 -q:v 2 -c:a aac -shortest "$V/in.mp4" >"$T/log" 2>&1 \
     || ! ffmpeg -v error -i "$V/in.mp4" -an -c:v copy "$V/silent.mp4" >"$T/log" 2>&1; then
    skp "$n video" "this ffmpeg cannot make the test clip: $(tail -1 "$T/log")"; return
  fi
  check "$n video to video (mp4, audio copied)" $BIN -g $g -m "$MODEL" -i "$V/in.mp4" -o "$V/out.mp4"
  [ "$(probe "$V/out.mp4" v:0 stream=width,height)" = 96,64 ] && ok "$n video: size kept" || bad "$n video: size" "$(probe "$V/out.mp4" v:0 stream=width,height)"
  [ "$(probe "$V/out.mp4" v:0 stream=nb_frames)" = 40 ] && ok "$n video: 20 -> 40 frames" || bad "$n video: frames" "$(probe "$V/out.mp4" v:0 stream=nb_frames)"
  [ "$(probe "$V/out.mp4" v:0 stream=r_frame_rate)" = 20/1 ] && ok "$n video: 20 fps" || bad "$n video: frame rate" "$(probe "$V/out.mp4" v:0 stream=r_frame_rate)"
  [ "$(probe "$V/out.mp4" a:0 stream=codec_name)" = aac ] && ok "$n video: audio is there, still aac" || bad "$n video: audio" "$(probe "$V/out.mp4" a:0 stream=codec_name)"
  vd=$(probe "$V/out.mp4" v:0 stream=duration); ad=$(probe "$V/out.mp4" a:0 stream=duration)
  near "$vd" 2 0.1 && near "$ad" "$vd" 0.1 && ok "$n video: 2 s of picture and sound, in step" || bad "$n video: durations" "video $vd s, audio $ad s"
  check "$n video to mkv (audio re-encoded)" $BIN -g $g -m "$MODEL" -i "$V/in.mp4" -o "$V/out.mkv"
  [ -n "$(probe "$V/out.mkv" a:0 stream=codec_name)" ] && ok "$n video: audio survives a container change" || bad "$n video: mkv audio"
  check "$n video without audio" $BIN -g $g -m "$MODEL" -i "$V/silent.mp4" -o "$V/silent_out.mp4"
  [ -z "$(probe "$V/silent_out.mp4" a:0 stream=codec_name)" ] && [ "$(probe "$V/silent_out.mp4" v:0 stream=nb_frames)" = 40 ] \
    && ok "$n video: no audio in, none out" || bad "$n video: silent input"
  check "$n video to directory" $BIN -g $g -m "$MODEL" -i "$V/in.mp4" -o "$V/frames"
  [ "$(count "$V/frames")" = 40 ] && ok "$n video to directory: 40 frames" || bad "$n video to directory: count" "$(count "$V/frames")"
  ffmpeg -v error -y -i "$V/in.mp4" -frames:v 1 "$V/first.png" >/dev/null 2>&1
  check "$n video to directory: first frame is the input's" $PNGDIFF "$V/first.png" "$V/frames/00000001.png" 1
  check "$n directory to video" $BIN -g $g -m "$MODEL" -i "$V/frames" -o "$V/again.mp4"
  [ "$(probe "$V/again.mp4" v:0 stream=nb_frames)" = 80 ] && ok "$n directory to video: 40 -> 80 frames" || bad "$n directory to video: frames" "$(probe "$V/again.mp4" v:0 stream=nb_frames)"
}

backend() { # name, -g value
  n=$1; g=$2
  # name, timestep, frames, extra options (uhd: padded to 64, every block at half resolution; tta: both TTA modes, on a
  # frame that is not square, so the transposed variants have a shape of their own)
  for c in "frames 0.5 frame0 frame1" "odd 0.3 odd0 odd1" "tiny 0.5 tiny0 tiny1" "uhd 0.5 odd0 odd1 -u" "tta 0.3 odd0 odd1 -x -z"; do
    set -- $c
    if $BIN -g $g -m "$MODEL" -s $2 $5 $6 -0 tests/data/$3.png -1 tests/data/$4.png -o "$T/${n}_$1.png" >"$T/log" 2>&1; then
      check "$n $1 matches golden" $PNGDIFF "$T/${n}_$1.png" "tests/rife/golden/${n}_$1.png" 1
    else bad "$n $1" "$(tail -1 "$T/log")"; fi
  done
  S4="$T/seq_$n"; mkdir "$S4"; cp tests/data/frame0.png "$S4/a.png"; cp tests/data/frame1.png "$S4/b.png"
  check "$n directory mode" $BIN -g $g -m "$MODEL" -i "$S4" -o "$T/o_$n"
  check "$n directory mode equals pair mode" $PNGDIFF "$T/${n}_frames.png" "$T/o_$n/00000002.png" 0
  rejects "$n rejects a truncated model"   "truncated"                $BIN -g $g -m "$T/m_trunc" -0 tests/data/tiny0.png -1 tests/data/tiny1.png -o "$T/r.png"
  rejects "$n rejects trailing model data" "unexpected trailing data" $BIN -g $g -m "$T/m_trail" -0 tests/data/tiny0.png -1 tests/data/tiny1.png -o "$T/r.png"
  rejects "$n rejects an all-zero model"   "flownet.bin"              $BIN -g $g -m "$T/m_zeros" -0 tests/data/tiny0.png -1 tests/data/tiny1.png -o "$T/r.png"
  rejects "$n rejects a missing model"     "cannot open"              $BIN -g $g -m "$T/nonexistent" -0 tests/data/tiny0.png -1 tests/data/tiny1.png -o "$T/r.png"
  video_e2e $n $g
}

backend cpu -1
# the PyTorch reference (optional: needs torch, numpy and Pillow)
PYTHON=${PYTHON:-python3}
if $PYTHON -c "import torch, numpy, PIL" >/dev/null 2>&1; then
  for c in "frames 0.5 frame0 frame1 1" "odd 0.3 odd0 odd1 1" "uhd 0.5 odd0 odd1 0.5" "tta 0.3 odd0 odd1 1 xz"; do
    set -- $c
    if $PYTHON tests/rife/reference.py "$MODEL" tests/data/$3.png tests/data/$4.png "$T/ref_$1.png" $5 $2 $6 >"$T/log" 2>&1; then
      check "cpu $1 matches the PyTorch reference" $PNGDIFF "$T/cpu_$1.png" "$T/ref_$1.png" 1
    else bad "PyTorch reference $1" "$(tail -1 "$T/log")"; fi
  done
else skp "PyTorch reference" "needs torch, numpy and Pillow for $PYTHON"; fi
# with only software OpenGL available (forced here, on Mesa), automatic mode must not pick it over the CPU backend
if LIBGL_ALWAYS_SOFTWARE=1 $TO $BIN -v -m "$MODEL" -0 tests/data/tiny0.png -1 tests/data/tiny1.png -o "$T/sw.png" >"$T/log" 2>&1 && ! grep -q "llvmpipe\|softpipe" "$T/log"; then
  ok "auto mode skips software OpenGL"
else bad "auto mode skips software OpenGL" "$(grep -m1 'device\|backend' "$T/log")"; fi
# GPU: skip (not fail) on machines without a GL 4.3 device
if $BIN -g 0 -m "$MODEL" -0 tests/data/tiny0.png -1 tests/data/tiny1.png -o "$T/probe.png" >"$T/log" 2>&1 || ! grep -q "^GPU 0:" "$T/log"; then
  backend gl 0
  check "cpu and gl agree" $PNGDIFF "$T/cpu_frames.png" "$T/gl_frames.png" 1
  check "cpu and gl agree in UHD mode" $PNGDIFF "$T/cpu_uhd.png" "$T/gl_uhd.png" 1
  check "cpu and gl agree with TTA" $PNGDIFF "$T/cpu_tta.png" "$T/gl_tta.png" 1
else skp "gl" "$(tail -1 "$T/log")"; fi

summary
