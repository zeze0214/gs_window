#!/usr/bin/env python3
"""Extract and select frames from a take for COLMAP / 3DGS (OS-independent; reused in Phase B).

Pass 1 scores every color frame (Laplacian variance) and detects AprilTags.
Selection: the sharpest frame in each of N time bins, plus a guaranteed number of
frames where all four tags are visible (also spread over time).
Pass 2 writes the selected color PNGs and depth aligned to color (16-bit PNG, raw Z16
units; multiply by depth_scale for metres) to

  work/<session>/<take>/frames/        <take>_<frameNumber>.png   (RGB -> 8-bit PNG)
  work/<session>/<take>/depth_aligned/ <take>_<frameNumber>.png   (uint16)
  work/<session>/<take>/selection.json

<session> is the recording's parent folder name and <take> its file stem.

Example:
  python capture/extract_frames.py data/2026-11-13_classroom/take01.db3 --num 200
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def score_pass(rec: Path, det: common.TagDetector):
    rows = []
    for _, fs, c, d in common.iter_recording(rec):
        if c is None:
            continue
        gray = common.to_gray(np.asanyarray(c.get_data()))
        tags = det.detect(gray)
        rows.append({
            "frame_number": int(c.get_frame_number()),
            "timestamp_ms": float(c.get_timestamp()),
            "has_depth": d is not None,
            "blur": common.blur_score(gray),
            "tags": sorted(tags.keys()),
            "all4": all(t in tags for t in common.TAG_IDS),
        })
        if len(rows) % 150 == 0:
            print(f"  scored {len(rows)} frames", flush=True)
    return rows


def best_per_bin(cands: list[int], rows, n_bins: int) -> list[int]:
    """Split candidate indices (time-ordered) into n_bins contiguous bins; pick max blur."""
    if not cands or n_bins <= 0:
        return []
    n_bins = min(n_bins, len(cands))
    picks = []
    for chunk in np.array_split(np.asarray(cands), n_bins):
        if len(chunk):
            picks.append(int(max(chunk, key=lambda i: rows[i]["blur"])))
    return picks


def select(rows, num: int, min_tag_frames: int, blur_abs_min: float, blur_rel_min: float):
    n = len(rows)
    blur = np.array([r["blur"] for r in rows])
    sharp = common.sharp_mask(blur, blur_abs_min, blur_rel_min, window=2 * common.STREAM_FPS + 1)
    eligible = [i for i in range(n) if rows[i]["has_depth"]]
    tag_cands = [i for i in eligible if rows[i]["all4"]]
    tag_picks = best_per_bin(tag_cands, rows, min_tag_frames)
    rest = max(0, num - len(tag_picks))
    time_picks = best_per_bin(eligible, rows, rest)
    chosen = sorted(set(tag_picks) | set(time_picks))
    # If dedup left us short, fill with the sharpest remaining eligible frames.
    if len(chosen) < min(num, len(eligible)):
        remaining = sorted(set(eligible) - set(chosen), key=lambda i: -blur[i])
        chosen = sorted(set(chosen) | set(remaining[: min(num, len(eligible)) - len(chosen)]))
    reasons = {}
    for i in chosen:
        r = []
        if i in tag_picks:
            r.append("all4_tags")
        if i in time_picks:
            r.append("time_bin")
        reasons[i] = r or ["fill"]
    return chosen, reasons, sharp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording", type=Path, help="path to takeNN.db3 (or .bag)")
    ap.add_argument("--num", type=int, default=200, help="number of frames to select (spec: 150-300, default 200)")
    ap.add_argument("--min-tag-frames", type=int, default=20,
                    help="frames with all 4 tags that must be included (default 20)")
    ap.add_argument("--blur-abs-min", type=float, default=60.0, help="absolute sharpness floor (default 60)")
    ap.add_argument("--blur-rel-min", type=float, default=0.6, help="relative sharpness floor (default 0.6)")
    ap.add_argument("--detect-scale", type=float, default=1.0, help="tag detection scale (default 1.0)")
    ap.add_argument("--work-root", type=Path, default=common.WORK_ROOT,
                    help=f"work root (default {common.WORK_ROOT})")
    ap.add_argument("--session", default=None, help="override session name (default: recording's folder)")
    ap.add_argument("--no-depth", action="store_true", help="skip aligned depth output")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing output folder")
    args = ap.parse_args()

    rec = args.recording.resolve()
    if not rec.exists():
        sys.exit(f"not found: {rec}")
    session = args.session or rec.parent.name
    take = rec.stem
    out_dir = args.work_root / session / take
    frames_dir, depth_dir = out_dir / "frames", out_dir / "depth_aligned"
    if out_dir.exists() and any(out_dir.iterdir()):
        if not args.overwrite:
            sys.exit(f"output exists: {out_dir} (use --overwrite)")
        for sub in (frames_dir, depth_dir):
            if sub.exists():
                shutil.rmtree(sub)
    frames_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_depth:
        depth_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"[1/2] scoring {rec.name} ...")
    rows = score_pass(rec, common.TagDetector(scale=args.detect_scale))
    if not rows:
        sys.exit("no color frames in recording")
    chosen, reasons, sharp = select(rows, args.num, args.min_tag_frames, args.blur_abs_min, args.blur_rel_min)
    by_fn = {rows[i]["frame_number"]: i for i in chosen}
    print(f"      {len(rows)} frames scored, {len(chosen)} selected "
          f"({sum('all4_tags' in reasons[i] for i in chosen)} with all 4 tags)")

    print("[2/2] writing selected frames ...")
    rs = common.rs()
    align = rs.align(rs.stream.color)
    written = {}
    meta = {}
    for prof, fs, c, d in common.iter_recording(rec):
        if not meta:
            dev = prof.get_device()
            cs = prof.get_stream(rs.stream.color).as_video_stream_profile()
            meta["color_intrinsics"] = common.intrinsics_to_dict(cs.get_intrinsics())
            try:
                ds = prof.get_stream(rs.stream.depth).as_video_stream_profile()
                meta["depth_intrinsics_raw"] = common.intrinsics_to_dict(ds.get_intrinsics())
                meta["depth_to_color_extrinsics"] = common.extrinsics_to_dict(ds.get_extrinsics_to(cs))
                meta["depth_scale_m"] = dev.first_depth_sensor().get_depth_scale()
            except Exception as e:
                meta["depth_info_error"] = str(e)
            meta["device"] = common.device_info_dict(dev)
        if c is None:
            continue
        fn = c.get_frame_number()
        if fn not in by_fn or fn in written:
            continue
        name = f"{take}_{fn:06d}.png"
        rgb = np.asanyarray(c.get_data())
        common.imwrite(frames_dir / name, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 3])
        entry = {"color": f"frames/{name}"}
        if not args.no_depth and d is not None:
            aligned = align.process(fs)
            ad = aligned.get_depth_frame()
            if ad:
                common.imwrite(depth_dir / name, np.asanyarray(ad.get_data()).astype(np.uint16),
                               [cv2.IMWRITE_PNG_COMPRESSION, 3])
                entry["depth_aligned"] = f"depth_aligned/{name}"
                entry["depth_frame_number"] = int(d.get_frame_number())
        written[fn] = entry
        if len(written) % 50 == 0:
            print(f"      wrote {len(written)}/{len(chosen)}", flush=True)

    missing = sorted(set(by_fn) - set(written))
    frames_json = []
    for i in chosen:
        r = rows[i]
        e = dict(r)
        e["sharp"] = bool(sharp[i])
        e["reasons"] = reasons[i]
        e.update(written.get(r["frame_number"], {"missing": True}))
        frames_json.append(e)

    selection = {
        "recording": str(rec.name), "session": session, "take": take,
        "created_at": common.now_iso(),
        "params": {"num": args.num, "min_tag_frames": args.min_tag_frames,
                   "blur_abs_min": args.blur_abs_min, "blur_rel_min": args.blur_rel_min,
                   "blur_ref_width": common.BLUR_REF_WIDTH, "tag_family": common.TAG_FAMILY},
        "total_color_frames": len(rows),
        "total_all4_frames": int(sum(r["all4"] for r in rows)),
        "selected": len(written),
        "selected_all4": int(sum(rows[i]["all4"] for i in chosen)),
        "missing_on_write": missing,
        "depth_png_units": "raw Z16; metres = value * depth_scale_m; 0 and 65535 = invalid "
                           "(65535 = rare rs.align artefact)",
        **meta,
        "frames": frames_json,
    }
    common.write_json(out_dir / "selection.json", selection)
    print(f"done in {time.time() - t0:.0f}s -> {out_dir}")
    print(f"  selected {len(written)} frames ({selection['selected_all4']} with all 4 tags)"
          + (f", {len(missing)} could not be written" if missing else ""))


if __name__ == "__main__":
    main()
