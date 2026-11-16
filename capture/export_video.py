#!/usr/bin/env python3
"""Export a take as an .mp4 for presentations / demo videos (does not touch the take).

Modes (--mode):
  color    clean color stream (default)
  overlay  color with tag detections, elapsed time and blur score (the "capture UI" look)
  depth    color | colorized depth aligned to color, side by side

Output: work/<session>/<take>/<take>_<mode>.mp4 at the recording frame rate.

Example:
  python capture/export_video.py data/2026-11-13_classroom/take01.db3 --mode overlay
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording", type=Path, help="path to takeNN.db3 (or .bag)")
    ap.add_argument("--mode", choices=("color", "overlay", "depth"), default="color")
    ap.add_argument("--scale", type=float, default=1.0, help="output scale (default 1.0 = 1280x720 per panel)")
    ap.add_argument("--max-depth-m", type=float, default=1.5, help="depth colormap range (default 1.5 m)")
    ap.add_argument("--codec", default="mp4v", help="fourcc (default mp4v; avc1 if your OpenCV has H.264)")
    ap.add_argument("--work-root", type=Path, default=common.WORK_ROOT)
    ap.add_argument("--out", type=Path, default=None, help="output file (default work/<session>/<take>/...)")
    args = ap.parse_args()

    rec = args.recording.resolve()
    if not rec.exists():
        sys.exit(f"not found: {rec}")
    out = args.out or args.work_root / rec.parent.name / rec.stem / f"{rec.stem}_{args.mode}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)

    rs = common.rs()
    align = rs.align(rs.stream.color) if args.mode == "depth" else None
    det = common.TagDetector() if args.mode == "overlay" else None
    # cv2.VideoWriter cannot open non-ASCII paths on Windows: write to a temp file, then move.
    tmp = Path(tempfile.mkdtemp(prefix="gsw_video_")) / "out.mp4"
    writer, n, t0, depth_scale = None, 0, None, 0.001

    for prof, fs, c, d in common.iter_recording(rec):
        if c is None:
            continue
        if t0 is None:
            t0 = c.get_timestamp()
            try:
                depth_scale = prof.get_device().first_depth_sensor().get_depth_scale()
            except Exception:
                pass
        rgb = np.asanyarray(c.get_data())
        frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if args.mode == "overlay":
            gray = common.to_gray(rgb)
            tags = det.detect(gray)
            common.draw_tags(frame, tags)
            el = (c.get_timestamp() - t0) / 1000.0
            common.put_lines(frame, [
                (f"REC {rec.stem}  {int(el // 60):02d}:{el % 60:04.1f}  frame {n}", (0, 0, 255)),
                (f"blur {common.blur_score(gray):.0f}", (255, 255, 255)),
                (f"tags {sorted(tags)}" + ("  ALL 4" if len(tags) == 4 else ""),
                 (0, 255, 0) if len(tags) == 4 else (255, 255, 255)),
            ])
        elif args.mode == "depth":
            vis = np.zeros_like(frame)
            if d is not None:
                ad = align.process(fs).get_depth_frame()
                if ad:
                    z = np.asanyarray(ad.get_data()).astype(np.float32) * depth_scale
                    valid = (z > 0) & (z < 60.0)
                    vis = cv2.applyColorMap(
                        np.clip(z / args.max_depth_m * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
                    vis[~valid] = 0
            frame = np.hstack([frame, vis])
        if args.scale != 1.0:
            frame = cv2.resize(frame, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)
        if writer is None:
            h, w = frame.shape[:2]
            fps = prof.get_stream(rs.stream.color).fps()
            writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*args.codec), fps, (w, h))
            if not writer.isOpened():
                sys.exit(f"cannot open video writer with codec {args.codec}")
        writer.write(frame)
        n += 1
        if n % 300 == 0:
            print(f"  {n} frames", flush=True)

    if writer is None:
        sys.exit("no color frames in recording")
    writer.release()
    shutil.move(str(tmp), str(out))
    shutil.rmtree(tmp.parent, ignore_errors=True)
    print(f"wrote {out} ({n} frames, {out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
