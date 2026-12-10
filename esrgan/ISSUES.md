# Known issues

Review of 2026-12-10 (commit `af5d370`, the Python implementation), updated after the port to C.

| Issue | State |
|---|---|
| Video tool hangs if the encoder dies | Gone: video support removed |
| Decoder failure is ignored | Gone: video support removed |
| Rotated video decoded with the wrong dimensions | Gone: video support removed |
| CLI crashes without `tqdm` | Gone: no Python |
| GPU memory grows with each new image size | Fixed: buffers are deleted on size change |
| `fetch_model.sh` keeps bad downloads | Fixed: `curl -f` and SHA-256 check |
| Tiled test cannot fail | Fixed: `tests/run.sh` compares tiled with untiled |
| Pack dispatch exceeds the guaranteed work group limit | Fixed: two-dimensional dispatch |

Open: no LICENSE file, no CI.
