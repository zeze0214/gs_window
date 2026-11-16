#!/usr/bin/env python3
"""Phase B step 2 (B3): put the SfM model into the metric tag frame, decide the scale, undistort.

Frame (tag_layout.yaml): origin = centre of tag ID 0, +x = ID0 -> ID1, +z = table normal
(up, towards the cameras), +y = z cross x. The axes are built from the four tag CENTRES
only (centre = mean of a tag's four triangulated corners, which does not depend on the
detector's corner order).

Scale candidates (PHASE_B_REVISION.md section 3), all written to align_report.json:
  (a) tag edge 73.0 mm (16 triangulated edges)
  (b) keyboard width 430.2 mm        } endpoints designated in >= 3 images by >= 2
  (c) Rubik Pi box 120 x 92 x 30 mm  } independent annotators (--annotations), triangulated
  ref: D455 aligned depth / SfM depth
Rule: |a - b| <= 1 % -> use (a); otherwise use (b) and keep the tags for the frame only.

B3 pass criteria (section 2): plane-fit RMS < 2 mm, std of the 16 tag edges < 1 mm,
ID1 x > 0, ID2/ID3 y > 0, all camera centres z > 0.

Outputs: sparse_aligned/ (metric, tag frame), dense/ (undistorted PINHOLE), align_report.json

Example:
  python phaseB/align.py --name sfm_take02 --annotations work/<session>/sfm_take02/annotations.json
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pycolmap
import yaml
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "capture"))
import common  # noqa: E402

KEYBOARD_MM = 430.2
BOX_MM = {"width": 120.0, "height": 92.0, "depth": 30.0}
# point-pair definitions (annotation keys) for each known length
KEYBOARD_PAIRS = [("front_left", "front_right"), ("back_left", "back_right")]
BOX_PAIRS = {
    "width": [("front_top_left", "front_top_right"), ("front_bottom_left", "front_bottom_right")],
    "height": [("front_top_left", "front_bottom_left"), ("front_top_right", "front_bottom_right")],
    "depth": [("front_top_left", "back_top_left"), ("front_top_right", "back_top_right")],
}


def pose_of(im):
    """3x4 cam_from_world of a registered pycolmap image."""
    T = im.cam_from_world
    T = T() if callable(T) else T
    return np.asarray(T.matrix())[:3, :4]


def normalized(cam, xy):
    """Distorted pixel -> undistorted normalised image coordinates (x/z, y/z)."""
    v = np.asarray(cam.cam_from_img(np.asarray(xy, dtype=np.float64)))
    return v[:2] / v[2] if v.shape[0] == 3 else v[:2]


def triangulate(obs, f, min_keep=3):
    """obs: list of (P 3x4, xn 2). Robust DLT + nonlinear refinement.
    Returns X, rms_px (inliers), n_used, max_px (all views)."""
    Ps = np.stack([o[0] for o in obs])
    xs = np.stack([o[1] for o in obs])
    allv = np.arange(len(obs))

    def dlt(idx):
        A = []
        for P, x in zip(Ps[idx], xs[idx]):
            A.append(x[0] * P[2] - P[0])
            A.append(x[1] * P[2] - P[1])
        _, _, vt = np.linalg.svd(np.asarray(A))
        X = vt[-1]
        return X[:3] / X[3]

    def resid(X, idx):
        Xc = Ps[idx] @ np.append(X, 1.0)
        return ((Xc[:, :2] / Xc[:, 2:3]) - xs[idx]) * f

    idx = allv
    X = dlt(idx)
    if len(obs) > min_keep:
        for _ in range(4):
            r = np.linalg.norm(resid(X, allv), axis=1)
            thr = max(1.5, 2.5 * np.median(r))
            new = np.where(r < thr)[0]
            if len(new) < min_keep or np.array_equal(new, idx):
                break
            idx = new
            X = dlt(idx)
    X = least_squares(lambda p: resid(p, idx).ravel(), X, loss="soft_l1", f_scale=1.0).x
    r = np.linalg.norm(resid(X, idx), axis=1)
    r_all = np.linalg.norm(resid(X, allv), axis=1)
    return X, float(np.sqrt(np.mean(r ** 2))), int(len(idx)), float(r_all.max())


def tri_points(rec, cam, f, per_image: dict):
    """per_image: {image_name: {point_name: [u, v]}} -> {point_name: (X, rms_px, n_views, max_px)}."""
    by_name = {im.name: im for im in rec.images.values() if im.has_pose}
    obs = defaultdict(list)
    for name, pts in per_image.items():
        if name not in by_name:
            continue
        P = pose_of(by_name[name])
        for pn, uv in pts.items():
            if uv is None:
                continue
            obs[pn].append((P, normalized(cam, uv)))
    out = {}
    for pn, o in obs.items():
        if len(o) >= 3:
            out[pn] = triangulate(o, f)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default="2026-11-13_classroom")
    ap.add_argument("--name", required=True)
    ap.add_argument("--layout", choices=["A", "B"], default="A")
    ap.add_argument("--annotations", type=Path, default=None, help="annotations.json (scale refs b, c)")
    ap.add_argument("--no-undistort", action="store_true")
    args = ap.parse_args()

    sess = ROOT / "work" / args.session
    out = sess / args.name
    layout = yaml.safe_load((ROOT / "data" / args.session / "tag_layout.yaml").read_text())
    edge_m = float(np.mean(list(layout["tag_edge_mm"].values()))) / 1000.0

    rec = pycolmap.Reconstruction(out / "sparse" / "0")
    cam = next(iter(rec.cameras.values()))
    f = float(cam.params[0])
    det = common.TagDetector()

    # ---- 1. detect + triangulate the 16 tag corners (SfM units) -------------------
    obs = defaultdict(list)
    dets = {}
    for im in rec.images.values():
        if not im.has_pose:
            continue
        gray = cv2.imread(str(out / "images" / im.name), cv2.IMREAD_GRAYSCALE)
        tags = det.detect(gray)
        dets[im.name] = tags
        P = pose_of(im)
        for tid, c in tags.items():
            for k in range(4):
                obs[(tid, k)].append((P, normalized(cam, c[k])))
    X, tri = {}, {}
    for key, o in sorted(obs.items()):
        if len(o) < 3:
            continue
        X[key], rms, n, mx = triangulate(o, f)
        tri[f"tag{key[0]}_c{key[1]}"] = {"views": len(o), "used": n, "rms_px": round(rms, 3)}
    missing = [(t, k) for t in common.TAG_IDS for k in range(4) if (t, k) not in X]
    if missing:
        sys.exit(f"could not triangulate tag corners: {missing}")
    C = np.array([[X[(t, k)] for k in range(4)] for t in common.TAG_IDS])  # 4 tags x 4 corners x 3
    edges = np.array([[np.linalg.norm(C[t, k] - C[t, (k + 1) % 4]) for k in range(4)] for t in range(4)])
    s_a = edge_m / float(edges.mean())          # (a) metres per SfM unit from the tag edge

    # ---- 2. frame from the four tag centres ---------------------------------------
    centers = C.mean(axis=1)
    _, _, vt = np.linalg.svd(centers - centers.mean(0))
    n = vt[2]
    cams = [im for im in rec.images.values() if im.has_pose]
    cam_centers = np.array([-pose_of(im)[:, :3].T @ pose_of(im)[:, 3] for im in cams])
    if np.dot(cam_centers.mean(0) - centers.mean(0), n) < 0:
        n = -n
    x = centers[1] - centers[0]
    x = x - np.dot(x, n) * n
    x /= np.linalg.norm(x)
    y = np.cross(n, x)
    R = np.stack([x, y, n])            # tag_from_sfm rotation (rows = new axes)

    def to_tag(p, s):                  # SfM coords -> tag frame (metres) for scale s
        return s * (np.atleast_2d(p) - centers[0]) @ R.T

    # ---- 3. scale candidates (b), (c) from annotations ----------------------------
    scale = {"a_tag_edge": {"m_per_sfm_unit": s_a, "edge_mm": edge_m * 1000}}
    s_b = None
    card_pts = None
    if args.annotations and args.annotations.exists():
        ann = json.loads(args.annotations.read_text())
        kb_runs, box_runs, card_runs = [], [], []
        for a in ann["annotators"]:
            aid, obj, per_image = a["id"], a["object"], a["images"]
            T = tri_points(rec, cam, f, per_image)
            info = {"annotator": aid, "images": len(per_image),
                    "points": {k: {"views": v[2], "rms_px": round(v[1], 2), "max_px": round(v[3], 2)} for k, v in T.items()}}
            if obj == "keyboard":
                L = {}
                for p, q in KEYBOARD_PAIRS:
                    if p in T and q in T:
                        L[f"{p}-{q}"] = float(np.linalg.norm(T[p][0] - T[q][0]))
                info["length_sfm"] = L
                info["length_mm_at_scale_a"] = {k: round(v * s_a * 1000, 2) for k, v in L.items()}
                kb_runs.append(info)
            elif obj == "box":
                L = {}
                for dim, pairs in BOX_PAIRS.items():
                    for p, q in pairs:
                        if p in T and q in T:
                            L[f"{dim}:{p}-{q}"] = float(np.linalg.norm(T[p][0] - T[q][0]))
                info["length_sfm"] = L
                info["length_mm_at_scale_a"] = {k: round(v * s_a * 1000, 2) for k, v in L.items()}
                info["corners_tag_frame_mm_at_scale_a"] = {k: [round(float(c) * 1000, 1) for c in to_tag(v[0], s_a)[0]] for k, v in T.items()}
                box_runs.append(info)
            elif obj == "card":
                info["corners_sfm"] = {k: [float(c) for c in v[0]] for k, v in T.items()}
                cs = info["corners_sfm"]
                # the card is partly tucked under the scarf: complete a missing corner of the rectangle
                order = ["card_a", "card_b", "card_c", "card_d"]
                have = [k for k in order if k in cs]
                if len(have) == 3:
                    miss = next(k for k in order if k not in cs)
                    i = order.index(miss)
                    opp, n1, n2 = order[(i + 2) % 4], order[(i + 1) % 4], order[(i - 1) % 4]
                    cs[miss] = (np.array(cs[n1]) + np.array(cs[n2]) - np.array(cs[opp])).tolist()
                    info["inferred_corner"] = miss
                if all(k in cs for k in order):
                    info["card_edges_mm_at_scale_a"] = [
                        round(float(np.linalg.norm(np.array(cs[order[k]]) - np.array(cs[order[(k + 1) % 4]]))) * s_a * 1000, 1)
                        for k in range(4)]
                card_runs.append(info)
        # (b) keyboard
        if kb_runs:
            per_run = [np.mean(list(r["length_sfm"].values())) for r in kb_runs if r["length_sfm"]]
            allL = [v for r in kb_runs for v in r["length_sfm"].values()]
            s_b = KEYBOARD_MM / 1000.0 / float(np.mean(per_run))
            scale["b_keyboard"] = {
                "m_per_sfm_unit": s_b, "true_mm": KEYBOARD_MM,
                "measured_mm_at_scale_a": {"mean": round(float(np.mean(per_run)) * s_a * 1000, 2),
                                           "per_annotator": [round(float(v) * s_a * 1000, 2) for v in per_run],
                                           "std_over_annotators": round(float(np.std(per_run)) * s_a * 1000, 2),
                                           "all_pairs_std": round(float(np.std(allL)) * s_a * 1000, 2)},
                "ratio_b_over_a": round(s_b / s_a, 5),
                "designation_error_pct": round(float(np.std(per_run) / np.mean(per_run)) * 100, 3),
                "runs": kb_runs,
            }
        # (c) box: one scale per dimension, combined by least squares over all measurements
        if box_runs:
            dims = defaultdict(list)
            for r in box_runs:
                per_dim = defaultdict(list)
                for k, v in r["length_sfm"].items():
                    per_dim[k.split(":")[0]].append(v)
                for d_, vs in per_dim.items():
                    dims[d_].append(float(np.mean(vs)))
            per_dim_out, num, den = {}, 0.0, 0.0
            for d_, vs in dims.items():
                true = BOX_MM[d_] / 1000.0
                m = float(np.mean(vs))
                per_dim_out[d_] = {"true_mm": BOX_MM[d_],
                                   "measured_mm_at_scale_a": round(m * s_a * 1000, 2),
                                   "per_annotator_mm_at_scale_a": [round(v * s_a * 1000, 2) for v in vs],
                                   "std_over_annotators_mm": round(float(np.std(vs)) * s_a * 1000, 2),
                                   "m_per_sfm_unit": true / m, "ratio_over_a": round(true / m / s_a, 5)}
                num += true * m * len(vs)
                den += m * m * len(vs)
            s_c = num / den
            scale["c_box"] = {"m_per_sfm_unit": s_c, "ratio_c_over_a": round(s_c / s_a, 5),
                              "note": "least-squares scale over width/height/depth; width+height dominate (depth is only 30 mm)",
                              "per_dimension": per_dim_out, "runs": box_runs}
        if card_runs:
            pts = [np.array(list(r["corners_sfm"].values())) for r in card_runs if r["corners_sfm"]]
            if pts:
                card_pts = np.concatenate(pts)
                scale_card_runs = card_runs
    # ---- decision -------------------------------------------------------------------
    if s_b is None:
        s, used, why = s_a, "a_tag_edge", "no keyboard measurement available yet (provisional)"
    else:
        diff = abs(s_b / s_a - 1.0) * 100
        if diff <= 1.0:
            s, used, why = s_a, "a_tag_edge", f"|a-b| = {diff:.2f} % <= 1 %"
        else:
            s, used, why = s_b, "b_keyboard", f"|a-b| = {diff:.2f} % > 1 %: scale from keyboard, tags for frame only"
    scale["decision"] = {"used": used, "m_per_sfm_unit": s, "reason": why}

    # ---- 4. apply ---------------------------------------------------------------------
    t = -s * R @ centers[0]
    rec.transform(pycolmap.Sim3d(s, pycolmap.Rotation3d(R), t))
    aligned = out / "sparse_aligned"
    if aligned.exists():
        shutil.rmtree(aligned)
    aligned.mkdir()
    rec.write(aligned)

    Ct = to_tag(C.reshape(-1, 3), s).reshape(4, 4, 3)     # tag corners, tag frame, metres (final scale)
    ct = Ct.mean(axis=1)
    cam_t = to_tag(cam_centers, s)
    mm = lambda v: round(float(v) * 1000, 2)
    d = lambda a, b: mm(np.linalg.norm(ct[a] - ct[b]))
    dist = {"d01": d(0, 1), "d12": d(1, 2), "d23": d(2, 3), "d30": d(3, 0), "d02": d(0, 2), "d13": d(1, 3)}
    phaseA = layout.get("estimated_distances_mm_layout_B" if args.layout == "B" else "estimated_distances_mm", {})
    # plane residuals of the 16 corners: (i) w.r.t. z = 0 of the frame, (ii) own best-fit plane
    pts16 = Ct.reshape(-1, 3)
    _, sv, _ = np.linalg.svd(pts16 - pts16.mean(0))
    rms_best = float(sv[2] / np.sqrt(len(pts16)))
    rms_frame = float(np.sqrt(np.mean(pts16[:, 2] ** 2)))
    edges_mm_a = edges * s_a * 1000
    crit = {
        "plane_fit_rms_mm": round(rms_best * 1000, 3),
        "plane_rms_vs_frame_z0_mm": round(rms_frame * 1000, 3),
        "plane_fit_rms_lt_2mm": bool(rms_best * 1000 < 2.0 and rms_frame * 1000 < 2.0),
        "tag_edge_std_mm": round(float(edges_mm_a.std()), 3),
        "tag_edge_std_lt_1mm": bool(edges_mm_a.std() < 1.0),
        "id1_x_gt_0": bool(ct[1, 0] > 0),
        "id2_id3_y_gt_0": bool(ct[2, 1] > 0 and ct[3, 1] > 0),
        "camera_z_min_m": round(float(cam_t[:, 2].min()), 4),
        "all_cameras_z_gt_0": bool((cam_t[:, 2] > 0).all()),
    }
    crit["B3_pass"] = bool(crit["plane_fit_rms_lt_2mm"] and crit["tag_edge_std_lt_1mm"] and crit["id1_x_gt_0"]
                           and crit["id2_id3_y_gt_0"] and crit["all_cameras_z_gt_0"])
    report = {
        "name": args.name, "layout": args.layout,
        "registered_images": len(cams),
        "B3_criteria": crit,
        "scale": scale,
        "tag_edges_mm_at_scale_a": {f"tag{i}": [round(float(e), 2) for e in edges_mm_a[i]] for i in range(4)},
        "tag_centers_mm": {f"tag{i}": [mm(v) for v in ct[i]] for i in range(4)},
        "tag_corners_mm": {f"tag{i}": [[mm(v) for v in c] for c in Ct[i]] for i in range(4)},
        "tag_center_distances_mm": dist,
        "phaseA_camera_estimate_mm": phaseA,
        "diff_vs_phaseA_mm": {k: round(dist[k] - phaseA[k], 1) for k in dist if k in phaseA},
        "diff_vs_phaseA_within_5mm": bool(all(abs(dist[k] - phaseA[k]) <= 5 for k in dist if k in phaseA)),
        "camera_centers_m": {"x": [round(float(cam_t[:, 0].min()), 3), round(float(cam_t[:, 0].max()), 3)],
                             "y": [round(float(cam_t[:, 1].min()), 3), round(float(cam_t[:, 1].max()), 3)],
                             "z": [round(float(cam_t[:, 2].min()), 3), round(float(cam_t[:, 2].max()), 3)]},
        "triangulation": tri,
    }
    if card_pts is not None:
        cp = to_tag(card_pts, s)
        report["privacy_card"] = {
            "corners_tag_frame_m": [[round(float(v), 4) for v in p] for p in cp],
            "aabb_min_m": [round(float(v), 4) for v in cp.min(0)],
            "aabb_max_m": [round(float(v), 4) for v in cp.max(0)],
            "runs": scale_card_runs,
        }

    # ---- 5. depth cross-check (reference only) -----------------------------------------
    ratios, zs, tag_ratios = [], [], []
    per_take = {}
    for im in cams:
        take = im.name.split("_")[0]
        dp = sess / take / "depth_aligned" / im.name
        if not dp.exists():
            continue
        if take not in per_take:
            per_take[take] = [json.loads((sess / take / "selection.json").read_text())["depth_scale_m"], []]
        ds = per_take[take][0]
        depth = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED)
        P = pose_of(im)
        for p2 in im.points2D:
            if not p2.has_point3D():
                continue
            u, v = int(round(p2.xy[0])), int(round(p2.xy[1]))
            if not (2 <= u < depth.shape[1] - 2 and 2 <= v < depth.shape[0] - 2):
                continue
            win = depth[v - 2:v + 3, u - 2:u + 3].astype(np.float64)
            if win.min() == 0 or win.max() == 65535 or (win.max() - win.min()) * ds > 0.01:
                continue          # invalid or on a depth edge
            z = (P @ np.append(rec.points3D[p2.point3D_id].xyz, 1.0))[2]
            if z <= 0.2:
                continue
            r = float(np.median(win)) * ds / z
            ratios.append(r)
            zs.append(z)
            per_take[take][1].append(r)
        for tid, c in dets.get(im.name, {}).items():
            u, v = np.round(c.mean(0)).astype(int)
            if not (3 <= u < depth.shape[1] - 3 and 3 <= v < depth.shape[0] - 3):
                continue
            win = depth[v - 3:v + 4, u - 3:u + 4]
            if win.min() == 0 or win.max() == 65535:
                continue
            z = (P @ np.append(ct[tid], 1.0))[2]
            tag_ratios.append(float(np.median(win)) * ds / z)
    ratios, zs = np.array(ratios), np.array(zs)
    keep = (ratios > 0.8) & (ratios < 1.25)
    by_range = {}
    for lo, hi in [(0.3, 0.5), (0.5, 0.7), (0.7, 1.0), (1.0, 2.0)]:
        m = keep & (zs >= lo) & (zs < hi)
        if m.sum() > 50:
            by_range[f"{lo}-{hi}m"] = {"n": int(m.sum()), "median": round(float(np.median(ratios[m])), 4)}
    report["depth_over_sfm_reference"] = {
        "note": "D455 aligned depth / metric SfM depth at the FINAL scale; x (s/s_a) gives the ratio at scale (a). "
                "Phase A measured depth/tag = 0.973-0.976 by single-view PnP.",
        "sfm_points": {"n": int(keep.sum()), "median": round(float(np.median(ratios[keep])), 4),
                       "p25": round(float(np.percentile(ratios[keep], 25)), 4),
                       "p75": round(float(np.percentile(ratios[keep], 75)), 4)} if keep.sum() else None,
        "by_range": by_range,
        "tag_centers": {"n": len(tag_ratios), "median": round(float(np.median(tag_ratios)), 4) if tag_ratios else None},
        "ratio_at_scale_a": {"sfm_points": round(float(np.median(ratios[keep])) * s / s_a, 4) if keep.sum() else None,
                             "tag_centers": round(float(np.median(tag_ratios)) * s / s_a, 4) if tag_ratios else None},
    }
    (out / "align_report.json").write_text(json.dumps(report, indent=1))
    short = {k: v for k, v in report.items() if k not in ("triangulation", "tag_corners_mm", "scale", "privacy_card")}
    print(json.dumps(short, indent=1))
    for k, v in scale.items():
        print(k, json.dumps({kk: vv for kk, vv in v.items() if kk != "runs"}))
    print("tag-corner triangulation rms px:", sorted(v["rms_px"] for v in tri.values()))

    # ---- 6. undistort ------------------------------------------------------------------
    if not args.no_undistort:
        dense = out / "dense"
        if dense.exists():
            shutil.rmtree(dense)
        pycolmap.undistort_images(dense, aligned, out / "images")
        print("undistorted ->", dense)


if __name__ == "__main__":
    main()
