# Known issues

- CI runners have no GPU, so the GL backends are only tested locally.
- Verified on one AMD GPU only.
- The Windows GPU path (WGL) has not run on a Windows GPU yet: CI's Windows runner has none, and wine here has no
  display. The CPU path and the file handling are tested on Windows in CI.
- `-g` on Windows accepts only 0 (the GPU Windows picks); WGL cannot choose among GPUs.
