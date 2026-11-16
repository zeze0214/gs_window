#!/usr/bin/env python3
"""Phase B step 1: SfM (COLMAP via pycolmap) on the frames selected by extract_frames.py.

Takes with the same tag layout are merged into one reconstruction (layout A = take01+take02,
layout B = take04). One shared camera, OPENCV model initialised from the D455 factory
intrinsics and refined by bundle adjustment. Output:

  work/<session>/<name>/images/           symlinks to the selected color frames
  work/<session>/<name>/database.db
  work/<session>/<name>/sparse/0/         largest model (distorted, OPENCV camera)
  work/<session>/<name>/sfm_report.json

Example:
  python phaseB/sfm.py --name layoutA --takes take01 take02
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import pycolmap

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default="2026-11-13_classroom")
    ap.add_argument("--name", required=True)
    ap.add_argument("--takes", nargs="+", required=True)
    ap.add_argument("--max-features", type=int, default=8192)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    sess = ROOT / "work" / args.session
    out = sess / args.name
    if (out / "selection.json").exists() or args.name in args.takes:
        raise SystemExit(f"--name {args.name} collides with an extract_frames output folder; pick another name")
    if out.exists() and args.overwrite:
        shutil.rmtree(out)
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    intr = None
    n = 0
    for take in args.takes:
        sel = json.loads((sess / take / "selection.json").read_text())
        intr = intr or sel["color_intrinsics"]
        for fr in sel["frames"]:
            if fr.get("missing"):
                continue
            src = sess / take / fr["color"]
            dst = img_dir / src.name
            if not dst.exists():
                os.symlink(src, dst)
            n += 1
    print(f"{n} images from {args.takes}")

    db = out / "database.db"
    t0 = time.time()
    rep = {"name": args.name, "takes": args.takes, "images": n}

    if not db.exists():
        reader = pycolmap.ImageReaderOptions()
        reader.camera_model = "OPENCV"
        reader.camera_params = f"{intr['fx']},{intr['fy']},{intr['ppx']},{intr['ppy']},0,0,0,0"
        ext = pycolmap.FeatureExtractionOptions()
        ext.sift.max_num_features = args.max_features
        pycolmap.extract_features(db, img_dir, camera_mode=pycolmap.CameraMode.SINGLE,
                                  reader_options=reader, extraction_options=ext,
                                  device=pycolmap.Device.cpu)
        rep["extract_s"] = round(time.time() - t0, 1)
        print(f"features: {rep['extract_s']} s", flush=True)
        t1 = time.time()
        pycolmap.match_exhaustive(db, device=pycolmap.Device.cpu)
        rep["match_s"] = round(time.time() - t1, 1)
        print(f"matching: {rep['match_s']} s", flush=True)

    t2 = time.time()
    sparse = out / "sparse"
    if sparse.exists():
        shutil.rmtree(sparse)
    sparse.mkdir()
    tmp = out / "sparse_all"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    opts = pycolmap.IncrementalPipelineOptions()
    recs = pycolmap.incremental_mapping(db, img_dir, tmp, opts)
    rep["mapping_s"] = round(time.time() - t2, 1)
    rep["models"] = {int(k): {"images": r.num_reg_images(), "points": r.num_points3D()} for k, r in recs.items()}
    best = max(recs.values(), key=lambda r: r.num_reg_images())
    (sparse / "0").mkdir()
    best.write(sparse / "0")
    cam = next(iter(best.cameras.values()))
    rep.update({
        "registered": best.num_reg_images(),
        "points3D": best.num_points3D(),
        "mean_reproj_error_px": best.compute_mean_reprojection_error(),
        "mean_track_length": best.compute_mean_track_length(),
        "camera_model": str(cam.model),
        "camera_params_refined": [float(x) for x in cam.params],
        "camera_params_factory": [intr["fx"], intr["fy"], intr["ppx"], intr["ppy"]],
        "factory_distortion": {"model": intr["model"], "coeffs": intr["coeffs"]},
    })
    reg = {im.name for im in best.images.values() if im.has_pose}
    rep["unregistered"] = sorted(p.name for p in img_dir.iterdir() if p.name not in reg)
    (out / "sfm_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "unregistered"}, indent=1))
    print(f"unregistered: {len(rep['unregistered'])}")


if __name__ == "__main__":
    main()
