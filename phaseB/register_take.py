#!/usr/bin/env python3
"""Register the frames of ANOTHER take (same tag layout) into an existing aligned SfM model.

Used for the independent evaluation set (PHASE_B_REVISION.md section 6): the map is trained
on take02 only; take01 frames are localised against the take02 model with COLMAP features,
matches and LO-RANSAC absolute pose (2D-3D correspondences through the take02 keypoints that
carry a 3D point). The take02 model is not modified (no bundle adjustment), intrinsics are
the refined take02 intrinsics.

Output: work/<session>/<name>/eval_<take>/
          images/<frame>.png   undistorted to the SAME pinhole camera as dense/
          poses.json           per frame: w2c (metric tag frame), inliers, camera centre
          depth_aligned/       symlinks to the take's aligned depth (distorted color geometry)

Example:
  python phaseB/register_take.py --name sfm_take02 --take take01
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pycolmap

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default="2026-11-13_classroom")
    ap.add_argument("--name", required=True)
    ap.add_argument("--take", required=True)
    ap.add_argument("--ref-stride", type=int, default=2, help="match against every n-th model image")
    ap.add_argument("--min-inliers", type=int, default=60)
    args = ap.parse_args()

    sess = ROOT / "work" / args.session
    base = sess / args.name
    out = base / f"eval_{args.take}"
    if out.exists():
        shutil.rmtree(out)
    (out / "images").mkdir(parents=True)

    rec = pycolmap.Reconstruction(base / "sparse_aligned")
    cam = next(iter(rec.cameras.values()))
    ref = {im.name: im for im in rec.images.values() if im.has_pose}

    # --- database copy with the new take added ------------------------------------------
    db_path = out / "database.db"
    shutil.copy(base / "database.db", db_path)
    img_dir = out / "images_all"
    img_dir.mkdir()
    for p in (base / "images").iterdir():
        os.symlink(os.path.realpath(p), img_dir / p.name)
    sel = json.loads((sess / args.take / "selection.json").read_text())
    new_names = []
    for fr in sel["frames"]:
        if fr.get("missing"):
            continue
        src = sess / args.take / fr["color"]
        os.symlink(src, img_dir / src.name)
        new_names.append(src.name)
    reader = pycolmap.ImageReaderOptions()
    reader.existing_camera_id = int(cam.camera_id)
    pycolmap.extract_features(db_path, img_dir, image_names=new_names, camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=reader, device=pycolmap.Device.cpu)
    ref_names = sorted(ref)[:: args.ref_stride]
    pairs = out / "pairs.txt"
    pairs.write_text("\n".join(f"{a} {b}" for a in new_names for b in ref_names))
    po = pycolmap.ImportedPairingOptions()
    po.match_list_path = str(pairs)
    pycolmap.match_image_pairs(db_path, pairing_options=po, device=pycolmap.Device.cpu)

    # --- 2D-3D correspondences + absolute pose --------------------------------------------
    db = pycolmap.Database.open(db_path)
    db_images = {im.name: im.image_id for im in db.read_all_images()}
    ref_p3d = {}
    for name in ref_names:
        im = ref[name]
        ids = np.array([p.point3D_id if p.has_point3D() else -1 for p in im.points2D], dtype=np.int64)
        ref_p3d[name] = ids
    xyz = {pid: p.xyz for pid, p in rec.points3D.items()}

    # undistortion target = the pinhole camera of dense/
    dense = pycolmap.Reconstruction(base / "dense" / "sparse")
    dcam = next(iter(dense.cameras.values()))
    dp = dcam.params
    Kd = np.array([[dp[0], 0, dp[2]], [0, dp[1], dp[3]], [0, 0, 1]]) if len(dp) == 4 else \
        np.array([[dp[0], 0, dp[1]], [0, dp[0], dp[2]], [0, 0, 1]])
    Wd, Hd = int(dcam.width), int(dcam.height)
    cp = cam.params            # OPENCV: fx fy cx cy k1 k2 p1 p2
    Kc = np.array([[cp[0], 0, cp[2]], [0, cp[1], cp[3]], [0, 0, 1]])
    dist = np.array([cp[4], cp[5], cp[6], cp[7]])
    m1, m2 = cv2.initUndistortRectifyMap(Kc, dist, None, Kd, (Wd, Hd), cv2.CV_32FC1)

    est = pycolmap.AbsolutePoseEstimationOptions()
    est.ransac.max_error = 4.0
    poses, failed = {}, []
    for name in new_names:
        iid = db_images[name]
        kp = np.asarray(db.read_keypoints(iid))[:, :2]
        votes = defaultdict(list)          # keypoint idx -> list of point3D ids
        for rname in ref_names:
            rid = db_images[rname]
            if not db.exists_two_view_geometry(iid, rid):
                continue
            tvg = db.read_two_view_geometry(iid, rid)
            m = np.asarray(tvg.inlier_matches)
            if m.size == 0:
                continue
            p3 = ref_p3d[rname][m[:, 1]]
            for a, b in zip(m[:, 0], p3):
                if b >= 0:
                    votes[int(a)].append(int(b))
        p2, p3 = [], []
        for a, lst in votes.items():
            vals, cnt = np.unique(lst, return_counts=True)
            pid = int(vals[np.argmax(cnt)])
            if pid in xyz:
                p2.append(kp[a])
                p3.append(xyz[pid])
        if len(p2) < args.min_inliers:
            failed.append({"name": name, "correspondences": len(p2)})
            continue
        ans = pycolmap.estimate_and_refine_absolute_pose(np.array(p2), np.array(p3), cam, est)
        if ans is None or ans["num_inliers"] < args.min_inliers:
            failed.append({"name": name, "correspondences": len(p2),
                           "inliers": None if ans is None else int(ans["num_inliers"])})
            continue
        T = ans["cam_from_world"]
        M = np.eye(4)
        M[:3, :4] = np.asarray(T.matrix())[:3, :4]
        # reprojection error of the inliers (pixels, distorted image)
        mask = np.asarray(ans["inlier_mask"], bool)
        P3 = np.array(p3)[mask]
        pc = P3 @ M[:3, :3].T + M[:3, 3]
        proj = np.array([cam.img_from_cam(c) for c in pc])
        err = float(np.sqrt(np.mean(np.sum((proj - np.array(p2)[mask]) ** 2, axis=1))))
        img = cv2.imread(str(img_dir / name), cv2.IMREAD_COLOR)
        und = cv2.remap(img, m1, m2, cv2.INTER_LINEAR)
        cv2.imwrite(str(out / "images" / name), und)
        poses[name] = {"w2c": M.tolist(), "inliers": int(ans["num_inliers"]), "correspondences": len(p2),
                       "reproj_rms_px": round(err, 3),
                       "center": (-M[:3, :3].T @ M[:3, 3]).tolist()}
    db.close()
    meta = {"take": args.take, "model": args.name, "K": Kd.tolist(), "W": Wd, "H": Hd,
            "camera_distorted": {"model": "OPENCV", "params": [float(x) for x in cp]},
            "registered": len(poses), "failed": failed, "frames": poses}
    (out / "poses.json").write_text(json.dumps(meta, indent=1))
    shutil.rmtree(img_dir)
    inl = [p["inliers"] for p in poses.values()]
    err = [p["reproj_rms_px"] for p in poses.values()]
    print(f"registered {len(poses)}/{len(new_names)} frames of {args.take}; inliers median {np.median(inl):.0f} "
          f"(min {np.min(inl)}), reproj rms median {np.median(err):.2f} px (max {np.max(err):.2f}); failed {len(failed)}")


if __name__ == "__main__":
    main()
