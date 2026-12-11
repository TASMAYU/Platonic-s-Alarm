"""Render all frames in parallel chunks, then join them."""
import subprocess, os, sys
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "build")
os.makedirs(OUT, exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__))
N, FR = 10, 5400
step = FR // N
procs = []
for k in range(N):
    a, b = k * step, (FR if k == N - 1 else (k + 1) * step)
    procs.append(subprocess.Popen([sys.executable, os.path.join(HERE, "scenes.py"), "render", str(a), str(b), f"{OUT}/part{k:02d}.mp4"],
                                  stderr=subprocess.DEVNULL))
for p in procs: p.wait()
open(f"{OUT}/parts.txt", "w").write("".join(f"file '{OUT}/part{k:02d}.mp4'\n" for k in range(N)))
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", f"{OUT}/parts.txt", "-c", "copy", f"{OUT}/bg.mp4"], check=True)
print("bg done", [p.returncode for p in procs])
