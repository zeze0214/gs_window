#!/usr/bin/env python3
"""On-site validation of one take (run right after recording).

Reads a recording (data/<session>/takeNN.db3 or .bag), computes frame/drop statistics,
exposure/gain constancy from frame metadata, blur distribution, and AprilTag
visibility, prints a PASS/FAIL summary and writes <take>_check.json next to the
recording.

Example:
  python capture/check_take.py data/2026-11-13_classroom/take01.db3
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def frame_gaps(numbers: list[int]) -> tuple[int, list[list[int]]]:
    """Return (#dropped, list of [after_frame, missing_count]) from sorted frame numbers."""
    nums = sorted(set(numbers))
    dropped, gaps = 0, []
    for a, b in zip(nums, nums[1:]):
        if b - a > 1:
            dropped += b - a - 1
            gaps.append([a, b - a - 1])
    return dropped, gaps


def stats(values) -> dict | None:
    v = np.asarray([x for x in values if x is not None], dtype=np.float64)
    if v.size == 0:
        return None
    return {"min": float(v.min()), "p10": float(np.percentile(v, 10)), "median": float(np.median(v)),
            "p90": float(np.percentile(v, 90)), "max": float(v.max()), "n": int(v.size)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording", type=Path, help="path to takeNN.db3 (or .bag)")
    ap.add_argument("--min-all4", type=int, default=10, help="min frames with all 4 tags visible (default 10)")
    ap.add_argument("--blur-abs-min", type=float, default=60.0,
                    help="absolute Laplacian-variance floor for a sharp frame (default 60, 640px-wide gray)")
    ap.add_argument("--blur-rel-min", type=float, default=0.6,
                    help="sharp if score >= this x rolling p90 of +-1 s neighbourhood (default 0.6)")
    ap.add_argument("--min-sharp-ratio", type=float, default=0.5, help="FAIL below this sharp-frame ratio")
    ap.add_argument("--max-drop-ratio", type=float, default=0.05, help="FAIL above this color drop ratio")
    ap.add_argument("--min-tag-px", type=float, default=50.0, help="WARN if median tag side is below this (px)")
    ap.add_argument("--settle-frames", type=int, default=5,
                    help="ignore this many first frames for exposure/gain constancy (default 5)")
    ap.add_argument("--min-duration", type=float, default=45.0, help="WARN if take is shorter (s)")
    ap.add_argument("--detect-scale", type=float, default=1.0, help="tag detection scale (default 1.0)")
    ap.add_argument("--out", type=Path, default=None, help="output json (default <take>_check.json)")
    args = ap.parse_args()

    rec = args.recording.resolve()
    if not rec.exists():
        sys.exit(f"not found: {rec}")
    out_path = args.out or rec.with_name(f"{rec.stem}_check.json")

    det = common.TagDetector(scale=args.detect_scale)
    color_fn, depth_fn = [], []
    color_ts = []
    exposure, gain = [], []
    blur = []
    tag_frames = {i: 0 for i in common.TAG_IDS}
    all4_frames = []
    tag_sides = []
    stream_info = {}
    seen_c = set()
    t_start = time.time()

    for prof, fs, c, d in common.iter_recording(rec, dedupe_color=False):
        if not stream_info:
            for sp in prof.get_streams():
                vp = sp.as_video_stream_profile()
                stream_info[str(sp.stream_type()).split(".")[-1]] = {
                    "format": str(sp.format()).split(".")[-1], "fps": sp.fps(),
                    "width": vp.width(), "height": vp.height()}
            try:
                stream_info["device"] = common.device_info_dict(prof.get_device())
            except Exception:
                pass
        if d is not None:
            depth_fn.append(d.get_frame_number())
        if c is None:
            continue
        fn = c.get_frame_number()
        if fn in seen_c:
            continue
        seen_c.add(fn)
        color_fn.append(fn)
        color_ts.append(c.get_timestamp())
        exposure.append(common.frame_md(c, "actual_exposure"))
        gain.append(common.frame_md(c, "gain_level"))
        rgb = np.asanyarray(c.get_data())
        gray = common.to_gray(rgb)
        blur.append(common.blur_score(gray))
        tags = det.detect(gray)
        for tid, corners in tags.items():
            tag_frames[tid] += 1
            tag_sides.append(common.tag_side_px(corners))
        if all(t in tags for t in common.TAG_IDS):
            all4_frames.append(fn)
        if len(color_fn) % 150 == 0:
            print(f"  ... {len(color_fn)} color frames", flush=True)

    n_c, n_d = len(color_fn), len(set(depth_fn))
    results: dict = {"recording": rec.name, "checked_at": common.now_iso(),
                     "analysis_seconds": round(time.time() - t_start, 1), "streams": stream_info}
    checks = []  # (name, status, message)

    def add(name, status, msg):
        checks.append({"check": name, "status": status, "message": msg})

    # --- streams --------------------------------------------------------
    exp_cfg = {"color": ("RGB8", common.STREAM_W, common.STREAM_H), "depth": ("Z16", common.STREAM_W, common.STREAM_H)}
    for s, (fmt, w, h) in exp_cfg.items():
        si = stream_info.get(s)
        if si is None:
            add(f"stream_{s}", "FAIL", f"{s} stream missing")
        elif (si["format"].upper(), si["width"], si["height"], si["fps"]) != (fmt, w, h, common.STREAM_FPS):
            add(f"stream_{s}", "WARN", f"{s} is {si['format']} {si['width']}x{si['height']}@{si['fps']} "
                                       f"(expected {fmt} {w}x{h}@{common.STREAM_FPS})")
        else:
            add(f"stream_{s}", "PASS", f"{fmt} {w}x{h}@{common.STREAM_FPS}")

    # --- frames / fps / drops -----------------------------------------------
    duration = (max(color_ts) - min(color_ts)) / 1000.0 if n_c > 1 else 0.0
    eff_fps = (n_c - 1) / duration if duration > 0 else 0.0
    c_drop, c_gaps = frame_gaps(color_fn)
    d_drop, d_gaps = frame_gaps(depth_fn)
    c_ratio = c_drop / max(1, c_drop + n_c)
    d_ratio = d_drop / max(1, d_drop + n_d)
    results["frames"] = {"color": n_c, "depth": n_d, "duration_s": round(duration, 2),
                         "effective_fps": round(eff_fps, 2),
                         "color_dropped": c_drop, "color_drop_ratio": round(c_ratio, 4), "color_gaps": c_gaps[:50],
                         "depth_dropped": d_drop, "depth_drop_ratio": round(d_ratio, 4), "depth_gaps": d_gaps[:50]}
    if n_c == 0 or n_d == 0:
        add("frames", "FAIL", f"color={n_c}, depth={n_d} frames")
    else:
        add("frames", "PASS", f"color={n_c}, depth={n_d}, {duration:.1f}s")
    if duration < args.min_duration:
        add("duration", "WARN", f"take is {duration:.1f}s (< {args.min_duration:.0f}s; target 60-90s)")
    if eff_fps < common.STREAM_FPS * 0.9:
        add("fps", "WARN", f"effective fps {eff_fps:.2f} < {common.STREAM_FPS * 0.9:.1f}")
    for s, ratio, dropped in (("color", c_ratio, c_drop), ("depth", d_ratio, d_drop)):
        status = "FAIL" if ratio > args.max_drop_ratio else ("WARN" if ratio > 0.01 else "PASS")
        add(f"drops_{s}", status, f"{dropped} dropped ({ratio * 100:.1f}%)")

    # --- exposure / gain constancy -----------------------------------------
    results["metadata"] = {}
    for name, vals in (("actual_exposure", exposure), ("gain_level", gain)):
        v = [x for x in vals[args.settle_frames:] if x is not None]
        uniq = sorted(set(v))
        results["metadata"][name] = {"available": len(v), "unique_values": uniq[:20], "stats": stats(v)}
        if not v:
            add(name, "WARN", "frame metadata not available - cannot verify (Windows: enable metadata)")
        elif len(uniq) == 1:
            add(name, "PASS", f"constant {uniq[0]}")
        else:
            add(name, "FAIL", f"varies within take: {uniq[:8]}{' ...' if len(uniq) > 8 else ''}")

    # --- blur ------------------------------------------------------------------
    b = np.asarray(blur)
    sharp = common.sharp_mask(b, args.blur_abs_min, args.blur_rel_min, window=2 * common.STREAM_FPS + 1)
    sharp_ratio = float(sharp.mean()) if b.size else 0.0
    results["blur"] = {"stats": stats(blur), "sharp_ratio": round(sharp_ratio, 3),
                       "abs_min": args.blur_abs_min, "rel_min": args.blur_rel_min}
    st = "FAIL" if sharp_ratio < args.min_sharp_ratio else ("WARN" if sharp_ratio < 0.7 else "PASS")
    add("sharpness", st, f"{sharp_ratio * 100:.0f}% sharp frames (median score {np.median(b) if b.size else 0:.0f})")

    # --- tags -------------------------------------------------------------------
    med_side = float(np.median(tag_sides)) if tag_sides else 0.0
    results["tags"] = {"frames_per_tag": tag_frames, "all4_frames": len(all4_frames),
                       "all4_frame_numbers": all4_frames[:200],
                       "side_px": stats(tag_sides)}
    missing = [t for t, k in tag_frames.items() if k == 0]
    if missing:
        add("tags_each", "FAIL", f"never detected: IDs {missing}")
    else:
        add("tags_each", "PASS", ", ".join(f"ID{t}:{k}" for t, k in tag_frames.items()))
    add("tags_all4", "PASS" if len(all4_frames) >= args.min_all4 else "FAIL",
        f"{len(all4_frames)} frames with all 4 tags (need >= {args.min_all4})")
    if tag_sides:
        add("tag_size", "WARN" if med_side < args.min_tag_px else "PASS",
            f"median tag side {med_side:.0f}px (warn < {args.min_tag_px:.0f}px)")

    overall = "FAIL" if any(c["status"] == "FAIL" for c in checks) else "PASS"
    results["checks"] = checks
    results["overall"] = overall
    common.write_json(out_path, results)

    # --- print summary ------------------------------------------------------
    print()
    print(f"=== {rec.name}: {overall} ===")
    for c in checks:
        print(f"  [{c['status']:4}] {c['check']:<16} {c['message']}")
    print(f"saved {out_path}")
    sys.exit(0 if overall == "PASS" else 1)


if __name__ == "__main__":
    main()
