"""Video -> video 4x upscaling with the OpenGL Real-ESRGAN, piping raw RGB24 through ffmpeg (no intermediate files).
Usage: python run_gl_video.py in.mp4 out.mkv [-m animevideov3|x4plus] [-s OUTSCALE] [-t SECONDS] [--vcodec ...]
Audio is copied when present."""
import argparse, json, queue, subprocess, threading, time
import gl_esrgan

ap = argparse.ArgumentParser()
ap.add_argument("input"); ap.add_argument("output")
ap.add_argument("-m", "--model", default="animevideov3", choices=list(gl_esrgan.MODELS))
ap.add_argument("-s", "--outscale", type=float, default=4.0, help="final scale; != 4 resizes the 4x result (lanczos)")
ap.add_argument("-t", "--duration", type=float, help="only process the first N seconds")
ap.add_argument("--tile", type=int, help="tile size in input pixels (0 = whole frame)")
ap.add_argument("--vcodec", default="libsvtav1 -preset 8 -crf 28", help="ffmpeg video encoder + options")
args = ap.parse_args()

info = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                           "stream=width,height,r_frame_rate", "-of", "json", args.input]))["streams"][0]
w, h, rate = info["width"], info["height"], info["r_frame_rate"]
nbytes, W, H = w * h * 3, w * 4, h * 4
trim = ["-t", str(args.duration)] if args.duration else []
ow, oh = (round(w * args.outscale / 2) * 2, round(h * args.outscale / 2) * 2)
vf = [] if args.outscale == 4 else ["-vf", f"scale={ow}:{oh}:flags=lanczos"]

dec = subprocess.Popen(["ffmpeg", "-v", "error", *trim, "-i", args.input, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                       stdout=subprocess.PIPE, bufsize=nbytes * 4)
enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y",
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", rate, "-i", "-",
                        *trim, "-i", args.input, "-map", "0:v:0", "-map", "1:a?", "-c:a", "copy", *vf,
                        "-c:v", *args.vcodec.split(), "-pix_fmt", "yuv420p", args.output],
                       stdin=subprocess.PIPE, bufsize=W * H * 3 * 2)

# decode and encode run on threads (pipe I/O releases the GIL); all GL calls stay on the main thread
q_in, q_out = queue.Queue(4), queue.Queue(4)
def reader():
  while (buf := dec.stdout.read(nbytes)) and len(buf) == nbytes: q_in.put(buf)
  q_in.put(None)
def writer():
  while (buf := q_out.get()) is not None: enc.stdin.write(buf)
  enc.stdin.close()
threads = [threading.Thread(target=reader, daemon=True), threading.Thread(target=writer, daemon=True)]
for t in threads: t.start()

g = gl_esrgan.GLESRGAN(args.model, tile=args.tile)
t0, n, gpu_s = time.perf_counter(), 0, 0.0
while (frame := q_in.get()) is not None:
  tg = time.perf_counter(); q_out.put(g.upscale_bytes(frame, h, w)); gpu_s += time.perf_counter() - tg
  n += 1
  if n % 25 == 0: print(f"  {n} frames, {n / (time.perf_counter() - t0):.2f} fps", flush=True)
q_out.put(None)
for t in threads: t.join()
enc.wait(); dec.wait()
el = time.perf_counter() - t0
print(f"done: {n} frames {w}x{h} -> {ow}x{oh} in {el:.1f}s | {n / el:.2f} fps overall, "
      f"{gpu_s / max(1, n) * 1e3:.0f} ms per frame upscale")
if enc.returncode: raise SystemExit(f"encoder failed ({enc.returncode})")
