#!/usr/bin/env python3
"""Second, independent measurement of the keyboard width (scale candidate b).

The by-eye designation gives the two back corners of the keyboard plate. Here the width is
measured from the two SIDE EDGES instead: in every registered image the straight part of
the left and right side edge is located with sub-pixel accuracy from the image gradient
(dark keyboard against the lighter desk), each 2D line defines a plane through the camera
centre, the planes of all views are intersected into a 3D line per edge, and the width is
the distance between the two (parallel) 3D lines. The by-eye corners are only used to know
roughly where to look (search window +-8 px across the edge).

Output: work/<session>/<name>/kb_edges.json (+ kb_edges_debug.jpg)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pycolmap

sys.path.insert(0, str(Path(__file__).resolve().parent))
from align import KEYBOARD_MM, pose_of, tri_points  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def fit_edge(gray, p0, p1, half=8, n=24):
    """Sub-pixel edge points near the segment p0-p1 (pixels). Returns (points Nx2, strength)."""
    d = (p1 - p0) / np.linalg.norm(p1 - p0)
    nrm = np.array([-d[1], d[0]])
    ts = np.linspace(0.05, 0.95, n)
    offs = np.arange(-half, half + 1)
    pts, strength = [], []
    for t in ts:
        c = p0 + t * (p1 - p0)
        xy = c[None] + offs[:, None] * nrm[None]
        prof = cv2.remap(gray, xy[:, 0].astype(np.float32)[None], xy[:, 1].astype(np.float32)[None], cv2.INTER_LINEAR)[0]
        g = np.gradient(prof)
        k = int(np.argmax(np.abs(g[2:-2]))) + 2
        den = g[k - 1] - 2 * g[k] + g[k + 1]
        sub = 0.5 * (g[k - 1] - g[k + 1]) / den if abs(den) > 1e-9 else 0.0
        pts.append(c + (offs[k] + np.clip(sub, -1, 1)) * nrm)
        strength.append(g[k])
    return np.array(pts), np.array(strength)


def robust_line(pts, thr=0.7, iters=200, seed=0):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iters):
        a, b = pts[rng.choice(len(pts), 2, replace=False)]
        d = b - a
        if np.linalg.norm(d) < 5:
            continue
        nrm = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        inl = np.abs((pts - a) @ nrm) < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    c = pts[best].mean(0)
    _, _, vt = np.linalg.svd(pts[best] - c)
    d = vt[0]
    nrm = np.array([-d[1], d[0]])
    res = (pts[best] - c) @ nrm
    return c, d, best, float(np.sqrt(np.mean(res ** 2)))


def line_from_planes(N, D):
    """Planes n_i . X = d_i -> 3D line (point, unit direction)."""
    _, _, vt = np.linalg.svd(N)
    v = vt[2]
    A = np.vstack([N, v[None]])
    b = np.append(D, 0.0)
    p = np.linalg.lstsq(A, b, rcond=None)[0]
    return p, v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default="2026-11-13_classroom")
    ap.add_argument("--name", default="sfm_take02")
    args = ap.parse_args()
    base = ROOT / "work" / args.session / args.name
    rec = pycolmap.Reconstruction(base / "sparse_aligned")          # metric, tag frame (current scale decision)
    cam = next(iter(rec.cameras.values()))
    f = float(cam.params[0])
    rep = json.loads((base / "align_report.json").read_text())
    s_used = rep["scale"]["decision"]["m_per_sfm_unit"]
    s_a = rep["scale"]["a_tag_edge"]["m_per_sfm_unit"]
    ann = json.loads((base / "annotations.json").read_text())
    kb = next(a for a in ann["annotators"] if a["object"] == "keyboard")
    T = tri_points(rec, cam, f, kb["images"])
    BL, BR = T["back_left"][0], T["back_right"][0]
    xdir = (BR - BL) / np.linalg.norm(BR - BL)
    side = -np.cross([0, 0, 1.0], xdir)                 # from the back edge towards the viewer
    side /= np.linalg.norm(side)
    t0, t1 = 0.018, 0.085                               # straight part of the side edge (m from the back corner)

    planes = {"left": [], "right": []}
    debug = []
    for im in sorted((i for i in rec.images.values() if i.has_pose), key=lambda i: i.name):
        P = pose_of(im)
        C = -P[:, :3].T @ P[:, 3]
        gray = None
        for edge, corner in (("left", BL), ("right", BR)):
            ends = []
            for t in (t0, t1):
                Xc = P @ np.append(corner + t * side, 1.0)
                if Xc[2] <= 0.1:
                    break
                ends.append(np.asarray(cam.img_from_cam(Xc)))
            if len(ends) < 2:
                continue
            p0, p1 = ends
            if np.linalg.norm(p1 - p0) < 30 or not all(12 < p[0] < cam.width - 12 and 12 < p[1] < cam.height - 12 for p in ends):
                continue
            if gray is None:
                gray = cv2.GaussianBlur(cv2.imread(str(base / "images" / im.name), cv2.IMREAD_GRAYSCALE).astype(np.float32), (0, 0), 1.0)
            pts, strength = fit_edge(gray, p0, p1)
            # outside the keyboard must be brighter: sign of the gradient along the outward normal
            d = (p1 - p0) / np.linalg.norm(p1 - p0)
            nrm = np.array([-d[1], d[0]])
            Xo = P @ np.append(corner + 0.05 * side + (0.02 if edge == "right" else -0.02) * xdir, 1.0)
            outward = np.asarray(cam.img_from_cam(Xo)) - (p0 + p1) / 2
            sgn = np.sign(outward @ nrm)
            good = (strength * sgn > 2.0)
            if good.sum() < 12:
                continue
            c, dd, inl, rms = robust_line(pts[good])
            if inl.sum() < 12 or rms > 0.5 or abs(dd @ d) < 0.995:
                continue
            a_px, b_px = c - 30 * dd, c + 30 * dd
            ra = np.asarray(cam.cam_from_img(a_px))
            rb = np.asarray(cam.cam_from_img(b_px))
            ra = np.append(ra[:2] / (ra[2] if len(ra) == 3 else 1.0), 1.0)
            rb = np.append(rb[:2] / (rb[2] if len(rb) == 3 else 1.0), 1.0)
            n_c = np.cross(ra, rb)
            n_w = P[:, :3].T @ (n_c / np.linalg.norm(n_c))
            planes[edge].append((n_w, float(n_w @ C), im.name, rms, int(inl.sum())))
            if len(debug) < 8 and edge == "right" and len(planes["left"]) and planes["left"][-1][2] == im.name:
                debug.append(im.name)

    out = {"method": "sub-pixel side-edge line fit in every view, 3D line per edge from intersecting view planes",
           "views": {k: len(v) for k, v in planes.items()}}
    lines = {}
    for edge, pl in planes.items():
        N = np.array([p[0] for p in pl])
        D = np.array([p[1] for p in pl])
        p, v = line_from_planes(N, D)
        res = N @ p - D          # metres (point-to-plane); convert roughly to px at ~0.6 m
        lines[edge] = (p, v * np.sign(v @ side), N, D)
        out[edge] = {"direction": [round(float(x), 4) for x in lines[edge][1]], "height_z_mm": round(float(p[2]) * 1000, 1),
                     "plane_residual_rms_mm": round(float(np.sqrt(np.mean(res ** 2))) * 1000, 3),
                     "mean_fit_rms_px": round(float(np.mean([q[3] for q in pl])), 3)}

    def width(lL, lR):
        v = lL[1] + lR[1]
        v /= np.linalg.norm(v)
        dlt = lR[0] - lL[0]
        return float(np.linalg.norm(dlt - (dlt @ v) * v))
    w = width(lines["left"], lines["right"])
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(200):
        ls = {}
        for edge in ("left", "right"):
            N, D = lines[edge][2], lines[edge][3]
            k = rng.integers(0, len(N), len(N))
            p, v = line_from_planes(N[k], D[k])
            ls[edge] = (p, v * np.sign(v @ side))
        boots.append(width(ls["left"], ls["right"]))
    ang = float(np.degrees(np.arccos(np.clip(lines["left"][1] @ lines["right"][1], -1, 1))))
    w_a = w / s_used * s_a
    out.update({
        "width_mm_at_current_scale": round(w * 1000, 2), "width_mm_at_scale_a": round(w_a * 1000, 2),
        "bootstrap_std_mm": round(float(np.std(boots)) * 1000, 2), "angle_between_edges_deg": round(ang, 3),
        "true_mm": KEYBOARD_MM, "ratio_b_over_a": round(KEYBOARD_MM / 1000 / w_a, 5),
        "edge_vs_back_edge_deg": round(float(np.degrees(np.arccos(abs(np.clip(lines['left'][1] @ xdir, -1, 1))))), 2),
    })
    (base / "kb_edges.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    # debug picture: fitted 3D lines projected back into a few views
    tiles = []
    by_name = {i.name: i for i in rec.images.values()}
    for name in debug[:6]:
        im = by_name[name]
        P = pose_of(im)
        img = cv2.imread(str(base / "images" / name))
        for edge, col in (("left", (0, 255, 0)), ("right", (0, 128, 255))):
            p, v = lines[edge][0], lines[edge][1]
            t_c = (((BL if edge == "left" else BR) - p) @ v)
            a = np.asarray(cam.img_from_cam(P @ np.append(p + (t_c - 0.005) * v, 1.0)))
            b = np.asarray(cam.img_from_cam(P @ np.append(p + (t_c + 0.11) * v, 1.0)))
            cv2.line(img, (int(round(a[0])), int(round(a[1]))), (int(round(b[0])), int(round(b[1]))), col, 1, cv2.LINE_AA)
        a = np.asarray(cam.img_from_cam(P @ np.append(BL, 1.0)))
        b = np.asarray(cam.img_from_cam(P @ np.append(BR, 1.0)))
        x0, y0 = int(max(0, min(a[0], b[0]) - 60)), int(max(0, min(a[1], b[1]) - 40))
        crop = img[y0:y0 + 260, x0:x0 + 640]
        tiles.append(cv2.copyMakeBorder(crop, 0, 260 - crop.shape[0], 0, 640 - crop.shape[1], cv2.BORDER_CONSTANT))
    if tiles:
        rows = [np.concatenate(tiles[i:i + 2], 1) for i in range(0, len(tiles) - len(tiles) % 2, 2)]
        cv2.imwrite(str(base / "kb_edges_debug.jpg"), cv2.resize(np.concatenate(rows, 0), None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == "__main__":
    main()
