# Known issues

- No LICENSE file.
- No CI.
- `third_party/stb_image_write.h` differs from upstream stb in its file-writing functions
  (`stbi__start_write_file` passes the wrong context), so `stbi_write_jpg` crashes. `src/common/common.c` works around
  it; replace the header with an unmodified upstream copy.
- Verified on one AMD GPU only.
