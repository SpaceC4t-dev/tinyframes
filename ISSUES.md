# Known issues

Review of 2026-12-10 (commit `2e5e002`), updated after the CLI rewrite.

| Issue | State |
|---|---|
| `dir` destroys its input when `out_dir` equals `in_dir` | Fixed: refused, with a test |
| GL backend fails without a display | Fixed: surfaceless / device EGL platforms |
| Test failures hidden when the model is missing | Fixed |
| Rotated video decoded with the wrong dimensions | Gone: video support removed |
| GL buffer allocation errors not checked | Fixed |
| Dead code and duplicated documentation | Fixed |
| Vendored `stb_image_write.h` crashes writing JPEG to a file | Worked around in `src/common.c` |

Open: no LICENSE file, no CI. `third_party/stb_image_write.h` differs from upstream stb in its file-writing functions
(`stbi__start_write_file` passes the wrong context); replace it with an unmodified upstream copy.
