#!/bin/sh
# End-to-end checks of the command line tool. Run by `make test`. The part that needs the models (./fetch_model.sh) and a
# GPU is skipped without them.
#
# The golden images were produced by this implementation after checking it against the PyTorch Real-ESRGAN models
# (within 2 uint8 levels); the tolerance of 1 here covers differences between GL drivers.
cd "$(dirname "$0")/.." || exit 2
B=${BUILD:-build}
BIN=${BIN:-./tinyesrgan}
TO=; command -v timeout >/dev/null 2>&1 && TO="timeout 120"
MODELS=${MODELS:-models}
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
pass=0; fail=0; skip=0
ok()  { echo "PASS  $1"; pass=$((pass + 1)); }
bad() { echo "FAIL  $1${2:+ -- $2}"; fail=$((fail + 1)); }
skp() { echo "SKIP  $1 ($2)"; skip=$((skip + 1)); }
summary() { echo; echo "end-to-end: $pass passed, $fail failed, $skip skipped"; [ "$fail" -eq 0 ]; }

for f in $BIN $B/fake $B/pngdiff; do [ -x "$f" ] || { echo "missing $f: run make first"; exit 2; }; done

check() { d=$1; shift; if $TO "$@" >"$T/log" 2>&1; then ok "$d"; else bad "$d" "$(tail -1 "$T/log")"; fi; }
rejects() { # description, expected message, command...
  d=$1; want=$2; shift 2
  if $TO "$@" >"$T/log" 2>&1; then bad "$d" "exited 0"; elif grep -q -- "$want" "$T/log"; then ok "$d"; else bad "$d" "$(tail -1 "$T/log")"; fi
}

# ---- command line with the fake backend: no GPU, no model ----
check "single file" $B/fake -i data/tiny0.png -o "$T/a.png"
for s in 2 3; do check "-s $s" $B/fake -s $s -i data/tiny0.png -o "$T/s$s.png"; done
check "jpg output" $B/fake -i data/tiny0.png -o "$T/a.jpg"
check "jpg input" $B/fake -i "$T/a.jpg" -o "$T/b.png"
S="$T/in"; mkdir "$S"; cp data/tiny0.png "$S/x.png"; cp data/odd0.png "$S/y.png"; echo notes > "$S/readme.txt"
check "directory, mixed sizes" $B/fake -j 1:2:4 -i "$S" -o "$T/deep/out/"
[ "$(ls "$T/deep/out" | tr '\n' ' ')" = "x.png y.png " ] && ok "directory: output names" || bad "directory: output names" "$(ls "$T/deep/out")"
check "directory: same result as single file" $B/pngdiff "$T/a.png" "$T/deep/out/x.png" 0
check "directory -f jpg" $B/fake -f jpg -i "$S" -o "$T/outj"

before=$(cat "$S"/*.png | cksum)
rejects "refuses input dir == output dir" "same" $B/fake -i "$S" -o "$S"
[ "$(cat "$S"/*.png | cksum)" = "$before" ] && ok "inputs untouched afterwards" || bad "inputs were modified"
mkdir "$T/clash"; cp data/tiny0.png "$T/clash/a.png"; cp "$T/a.jpg" "$T/clash/a.jpg"
rejects "rejects two inputs with one output name" "would both be written" $B/fake -i "$T/clash" -o "$T/e1"
mkdir "$T/corrupt"; head -c 100 data/tiny0.png > "$T/corrupt/a.png"; cp data/tiny0.png "$T/corrupt/b.png"
rejects "reports a corrupt image" "cannot read" $B/fake -i "$T/corrupt" -o "$T/e2"
[ -f "$T/e2/b.png" ] && ok "carries on after a corrupt image" || bad "carries on after a corrupt image"
mkdir "$T/empty"
rejects "rejects an empty directory"   "no .png or .jpg" $B/fake -i "$T/empty" -o "$T/e3"
rejects "rejects an unknown extension" "must end in"     $B/fake -i data/tiny0.png -o "$T/a.webp"
rejects "rejects -s 5"                 "bad value"       $B/fake -s 5 -i data/tiny0.png -o "$T/e.png"
rejects "rejects -t 8"                 "bad value"       $B/fake -t 8 -i data/tiny0.png -o "$T/e.png"
rejects "rejects unknown options"      "bad argument"    $B/fake -q 1
rejects "rejects no arguments"         "Usage"           $B/fake
rejects "rejects a missing GPU id"     "no such GPU"     $B/fake -g 7 -i data/tiny0.png -o "$T/e.png"
check "-h exits 0" $BIN -h

[ -f "$MODELS/realesr-animevideov3-x4.bin" ] || { skp "model tests" "no models in $MODELS: run ./fetch_model.sh"; summary; exit; }
if ! $BIN -m "$MODELS" -i data/tiny0.png -o "$T/probe.png" >"$T/log" 2>&1 && grep -q "^no usable GPU" "$T/log"; then
  skp "model tests" "$(tail -1 "$T/log")"; summary; exit
fi

# ---- real models ----
for n in realesr-animevideov3 realesrgan-x4plus realesrgan-x4plus-anime; do
  if $TO $BIN -m "$MODELS" -n $n -i data/tiny0.png -o "$T/$n.png" >"$T/log" 2>&1; then
    check "$n matches golden" $B/pngdiff "$T/$n.png" tests/golden/$n.png 1
  else bad "$n" "$(tail -1 "$T/log")"; fi
done
# animevideov3 pads tiles by its receptive field radius, so tiling must not change the result
$BIN -m "$MODELS" -i data/frame0.png -o "$T/whole.png" >/dev/null 2>&1
$BIN -m "$MODELS" -t 64 -i data/frame0.png -o "$T/tiled.png" >/dev/null 2>&1
check "tiled equals untiled" $B/pngdiff "$T/whole.png" "$T/tiled.png" 1
check "directory with changing image sizes" $BIN -m "$MODELS" -i "$S" -o "$T/real"
check "size change does not affect results" $B/pngdiff "$T/real/x.png" "$T/realesr-animevideov3.png" 0

mkdir "$T/m_trunc" "$T/m_trail"
head -c 100000 "$MODELS/realesr-animevideov3-x4.bin" > "$T/m_trunc/realesr-animevideov3-x4.bin"
{ cat "$MODELS/realesr-animevideov3-x4.bin"; echo x; } > "$T/m_trail/realesr-animevideov3-x4.bin"
rejects "rejects a truncated model"    "truncated"                $BIN -m "$T/m_trunc" -i data/tiny0.png -o "$T/r.png"
rejects "rejects trailing model data"  "unexpected trailing data" $BIN -m "$T/m_trail" -i data/tiny0.png -o "$T/r.png"
rejects "rejects a missing model"      "cannot open"              $BIN -m "$T/nonexistent" -i data/tiny0.png -o "$T/r.png"
rejects "rejects an unknown model"     "unknown model"            $BIN -m "$MODELS" -n nope -i data/tiny0.png -o "$T/r.png"

summary
