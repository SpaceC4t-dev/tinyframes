"""Minimal torch-free reader for PyTorch zip checkpoints (.pth) holding plain float tensors -> dict of numpy arrays."""
import collections, pickle, zipfile, numpy as np

_DTYPES = {"FloatStorage": np.float32, "HalfStorage": np.float16, "DoubleStorage": np.float64, "LongStorage": np.int64}

def _rebuild_tensor(storage, offset, size, stride, *_):
  buf, dtype = storage
  it = np.dtype(dtype).itemsize
  return np.lib.stride_tricks.as_strided(buf[offset:], tuple(size), tuple(s * it for s in stride)).astype(np.float32)

def load_pth(path: str) -> dict:
  zf = zipfile.ZipFile(path)
  root = zf.namelist()[0].split("/")[0]
  class U(pickle.Unpickler):
    def find_class(self, mod, name):
      if mod == "torch._utils" and name == "_rebuild_tensor_v2": return _rebuild_tensor
      if mod == "torch" and name in _DTYPES: return _DTYPES[name]
      if mod == "collections" and name == "OrderedDict": return collections.OrderedDict
      raise pickle.UnpicklingError(f"unsupported global {mod}.{name}")
    def persistent_load(self, pid):  # ('storage', dtype, key, location, numel)
      _, dtype, key, _, numel = pid
      return np.frombuffer(zf.read(f"{root}/data/{key}"), dtype, numel), dtype
  sd = U(zf.open(f"{root}/data.pkl")).load()
  for k in ("params_ema", "params"):
    if isinstance(sd, dict) and k in sd: return dict(sd[k])
  return dict(sd)

if __name__ == "__main__":
  import sys
  for k, v in load_pth(sys.argv[1]).items(): print(f"{k:32s} {tuple(v.shape)}")
