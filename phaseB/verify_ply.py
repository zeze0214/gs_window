#!/usr/bin/env python3
"""Independent check of an exported PLY (PHASE_B_REVISION.md section 6).

Deliberately does NOT import the training / rendering code: only numpy, plyfile and OpenCV.
It re-reads the PLY as a third party would and measures, in the PLY's own coordinates:
  1. the Rubik Pi box (ruler: 120 x 92 x 30 mm): oriented extents of the opaque Gaussians
     around the box position
  2. the centre of AprilTag ID 1: a top-down orthographic picture of the Gaussians near the
     tag is drawn (one filled ellipse per Gaussian) and the tag is detected with OpenCV
If the file still carried a normalised / rescaled world, both numbers would be off.

Example:
  python phaseB/verify_ply.py work/.../gs/baseline/point_cloud.ply --report work/.../align_report.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from plyfile import PlyData

C0 = 0.28209479177387814


def read_ply(path):
    v = PlyData.read(str(path))["vertex"]
    xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    opa = 1.0 / (1.0 + np.exp(-np.asarray(v["opacity"], np.float64)))
    scale = np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], 1).astype(np.float64))
    q = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], 1).astype(np.float64)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    rgb = np.clip(0.5 + C0 * np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], 1), 0, 1)
    return xyz, opa, scale, q, rgb


def rotmat(q):
    w, x, y, z = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], 1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], 1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1)], 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ply", type=Path)
    ap.add_argument("--report", type=Path, required=True, help="align_report.json (expected tag centre, rough box position)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    rep = json.loads(args.report.read_text())
    ratio = rep["scale"]["decision"]["m_per_sfm_unit"] / rep["scale"]["a_tag_edge"]["m_per_sfm_unit"]
    xyz, opa, scale, q, rgb = read_ply(args.ply)
    res = {"ply": str(args.ply), "gaussians": int(len(xyz)),
           "bounds_m": {"min": xyz.min(0).round(3).tolist(), "max": xyz.max(0).round(3).tolist()}}

    # ---- 1. box -------------------------------------------------------------------------------------
    runs = rep["scale"]["c_box"]["runs"]
    corners = np.array([c for r in runs for c in r["corners_tag_frame_mm_at_scale_a"].values()]) / 1000.0 * ratio
    lo, hi = corners.min(0) - 0.015, corners.max(0) + 0.015
    m = (xyz >= lo).all(1) & (xyz <= hi).all(1) & (opa > 0.5) & (xyz[:, 2] > 0.012)
    pts = xyz[m]
    # the box is light cardboard: keep bright Gaussians (rejects the dark mat / shadows / cat figure)
    bright = rgb[m].mean(1) > 0.45
    pts = pts[bright]
    c = pts[:, :2].mean(0)
    _, _, vt = np.linalg.svd(pts[:, :2] - c, full_matrices=False)
    loc = (pts[:, :2] - c) @ vt.T
    ext = lambda a: float(np.percentile(a, 99.5) - np.percentile(a, 0.5))
    width, depth = ext(loc[:, 0]), ext(loc[:, 1])
    floor_z = float(np.median(xyz[(xyz >= lo - 0.03).all(1) & (xyz <= hi + 0.03).all(1) & (np.abs(xyz[:, 2]) < 0.006) & (opa > 0.5)][:, 2]))
    height = float(np.percentile(pts[:, 2], 99.5)) - floor_z
    res["box"] = {"gaussians_used": int(len(pts)),
                  "measured_mm": {"width": round(width * 1000, 1), "height": round(height * 1000, 1), "depth": round(depth * 1000, 1)},
                  "ruler_mm": {"width": 120, "height": 92, "depth": 30},
                  "ratio_measured_over_ruler": {"width": round(width / 0.120, 4), "height": round(height / 0.092, 4),
                                                "depth": round(depth / 0.030, 4)},
                  "floor_z_under_box_mm": round(floor_z * 1000, 2),
                  "note": "extents of opaque bright Gaussians (0.5-99.5 percentile); a Gaussian blob extends past the true "
                          "surface, so expect +1-3 mm on each dimension"}

    # ---- 2. tag ID1 centre ------------------------------------------------------------------------------
    exp = np.array(rep["tag_centers_mm"]["tag1"]) / 1000.0
    half, ppm = 0.075, 4000.0                       # 15 cm window, 0.25 mm per pixel
    m = (np.abs(xyz[:, 0] - exp[0]) < half) & (np.abs(xyz[:, 1] - exp[1]) < half) & (np.abs(xyz[:, 2] - exp[2]) < 0.02) & (opa > 0.3)
    order = np.argsort(xyz[m, 2])
    P, S, R, Cc = xyz[m][order], scale[m][order], rotmat(q[m][order]), rgb[m][order]
    cov = np.einsum("nij,nj,nkj->nik", R, S ** 2, R)[:, :2, :2]
    n_px = int(2 * half * ppm)
    img = np.full((n_px, n_px, 3), 128, np.uint8)
    for p, cv_, col in zip(P, cov, Cc):
        w, v = np.linalg.eigh(cv_)
        ax = np.sqrt(np.maximum(w, 1e-12)) * 1.5 * ppm
        ang = np.degrees(np.arctan2(v[1, 1], v[0, 1]))
        u = (p[0] - exp[0] + half) * ppm
        vv = (half - (p[1] - exp[1])) * ppm          # image up = +y
        cv2.ellipse(img, (int(round(u)), int(round(vv))), (max(1, int(round(ax[1]))), max(1, int(round(ax[0])))),
                    -ang, 0, 360, tuple(int(255 * x) for x in col[::-1]), -1, cv2.LINE_AA)
    gray = cv2.cvtColor(cv2.GaussianBlur(img, (0, 0), 1.5), cv2.COLOR_BGR2GRAY)
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), cv2.aruco.DetectorParameters())
    found = None
    for sc in (1.0, 0.5, 0.25):
        g = gray if sc == 1.0 else cv2.resize(gray, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        cs, ids_, _ = det.detectMarkers(g)
        if ids_ is not None and 1 in ids_.flatten():
            found = cs[list(ids_.flatten()).index(1)].reshape(4, 2) / sc
            break
    if found is not None:
        cpx = found.mean(0)
        cx = exp[0] - half + cpx[0] / ppm
        cy = exp[1] + half - cpx[1] / ppm
        edge = float(np.mean([np.linalg.norm(found[k] - found[(k + 1) % 4]) for k in range(4)])) / ppm
        res["tag_id1"] = {"detected": True, "center_measured_mm": [round(cx * 1000, 2), round(cy * 1000, 2)],
                          "center_expected_mm": [round(exp[0] * 1000, 2), round(exp[1] * 1000, 2)],
                          "difference_mm": [round((cx - exp[0]) * 1000, 2), round((cy - exp[1]) * 1000, 2)],
                          "edge_measured_mm": round(edge * 1000, 2), "edge_expected_mm": round(73.0 * ratio, 2),
                          "z_of_tag_gaussians_mm": round(float(np.median(P[:, 2])) * 1000, 2)}
    else:
        res["tag_id1"] = {"detected": False, "note": "tag not detected in the top-down drawing (was the tag square removed from this PLY?)"}
    out = args.out or args.ply.with_name(args.ply.stem + "_verify.json")
    out.write_text(json.dumps(res, indent=1))
    cv2.imwrite(str(out.with_suffix(".tag1.png")), cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
