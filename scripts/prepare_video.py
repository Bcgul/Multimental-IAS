#!/usr/bin/env python3
"""Extract the video frames used by train_benchmark.py.

For every <release>/<participant>/<condition>/<trial>/face.mp4, ffmpeg writes
<out>/<participant>_<condition>_<trial>.raw: 8-bit grayscale frames of 64x64
pixels at 5 fps (area interpolation), stored as raw bytes. train_benchmark.py
resizes these frames to --video-size (48x48 in the paper).

Requires ffmpeg on the PATH. Existing non-empty .raw files are skipped.

Usage:
    python scripts/prepare_video.py --data <release folder> --out video_frames [--jobs 4]
"""
import argparse
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FPS = 5
SIZE = 64


def extract(src: Path, dst: Path):
    if dst.exists() and dst.stat().st_size > 0:
        return dst.name, "exists"
    tmp = dst.with_suffix(".raw.part")
    cmd = ["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(src),
           "-vf", f"fps={FPS},scale={SIZE}:{SIZE}:flags=area,format=gray", "-f", "rawvideo", str(tmp)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not tmp.exists() or tmp.stat().st_size == 0:
        tmp.unlink(missing_ok=True)
        err = res.stderr.strip().splitlines()
        return dst.name, "failed" + (f": {err[-1]}" if err else "")
    os.replace(tmp, dst)
    return dst.name, f"{dst.stat().st_size // (SIZE * SIZE)} frames"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, type=Path, help="MultiMental-IAS release folder")
    ap.add_argument("--out", required=True, type=Path, help="output folder for the .raw files")
    ap.add_argument("--jobs", type=int, default=2, help="parallel ffmpeg processes")
    a = ap.parse_args()
    if shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg was not found on the PATH")
    videos = sorted(a.data.glob("*/*/*/face.mp4"))
    if not videos:
        sys.exit(f"no face.mp4 files found under {a.data}")
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(v, a.out / f"{v.parts[-4]}_{v.parts[-3]}_{v.parts[-2]}.raw") for v in videos]
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        for name, status in pool.map(lambda j: extract(*j), jobs):
            print(f"{name}: {status}", flush=True)
    print(f"{len(jobs)} videos -> {a.out}")


if __name__ == "__main__":
    main()
