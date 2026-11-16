#!/usr/bin/env python3
"""Top-down (near-orthographic) render of a trained model with the crop box, tag squares,
object boxes and camera positions drawn on it. The privacy region is painted over.

Example:
  python phaseB/topview.py --name sfm_take02 --run baseline --out work/.../topview_crop.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gslib  # noqa: E402
from gslib import ROOT  # noqa: E402


def ortho_camera(x0, x1, y0, y1, ppm, height=6.0):
    """Camera far above the desk looking straight down; image up = +y (away from the viewer)."""
    W, H = int(round((x1 - x0) * ppm)), int(round((y1 - y0) * ppm))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    R = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], float)
    e = np.array([cx, cy, height])
    w2c = np.eye(4)
    w2c[:3, :3] = R
    w2c[:3, 3] = -R @ e
    f = ppm * height
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    return w2c.astype(np.float32), K.astype(np.float32), W, H


def side_camera(x0, x1, z0, z1, ppm, y=-6.0):
    """Camera far in front (viewer side) looking along +y; image up = +z."""
    W, H = int(round((x1 - x0) * ppm)), int(round((z1 - z0) * ppm))
    R = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
    e = np.array([(x0 + x1) / 2, y, (z0 + z1) / 2])
    w2c = np.eye(4)
    w2c[:3, :3] = R
    w2c[:3, 3] = -R @ e
    f = ppm * abs(y)
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    return w2c.astype(np.float32), K.astype(np.float32), W, H


def project(pts, w2c, K):
    pc = np.asarray(pts, float) @ w2c[:3, :3].T + w2c[:3, 3]
    uv = pc[:, :2] / pc[:, 2:3]
    return uv * np.array([K[0, 0], K[1, 1]]) + np.array([K[0, 2], K[1, 2]])


def draw_box(img, w2c, K, lo, hi, color, label=None, thick=2):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    uv = project(c, w2c, K)
    hull = cv2.convexHull(uv.astype(np.float32)).astype(np.int32)
    cv2.polylines(img, [hull], True, color, thick, cv2.LINE_AA)
    if label:
        p = hull.reshape(-1, 2).min(0)
        cv2.putText(img, label, (int(p[0]) + 4, int(p[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)


def draw_obb(img, w2c, K, reg, color, fill=False, thick=2):
    uv = project(gslib.obb_corners(reg["center"], reg["axes"], reg["half"]), w2c, K)
    hull = cv2.convexHull(uv.astype(np.float32)).astype(np.int32)
    if fill:
        cv2.fillConvexPoly(img, hull, color)
    else:
        cv2.polylines(img, [hull], True, color, thick, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default="2026-11-13_classroom")
    ap.add_argument("--name", required=True)
    ap.add_argument("--run", default="baseline")
    ap.add_argument("--ply", type=Path, default=None, help="render this PLY instead of gs/<run>/ckpt.pt")
    ap.add_argument("--extent", type=float, nargs=4, default=[-0.35, 1.10, -0.40, 0.95], metavar=("X0", "X1", "Y0", "Y1"))
    ap.add_argument("--zrange", type=float, nargs=2, default=[-0.05, 0.60])
    ap.add_argument("--ppm", type=float, default=1000.0)
    ap.add_argument("--objects", type=Path, default=None, help="objects.json with boxes to draw")
    ap.add_argument("--no-cameras", action="store_true")
    ap.add_argument("--alt", type=float, nargs=6, default=None, help="alternative crop box to draw (yellow)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    base = ROOT / "work" / args.session / args.name
    if args.ply:
        P = gslib.to_torch(gslib.load_ply(args.ply))
    else:
        P = {k: v.cuda() for k, v in torch.load(base / "gs" / args.run / "ckpt.pt").items()}
    regions = gslib.load_regions(base / "regions.json")
    # drop everything above the z range (ceiling / monitor arm) so the desk is visible from above
    keep = (P["means"][:, 2] > args.zrange[0]) & (P["means"][:, 2] < args.zrange[1])
    P = gslib.subset(P, keep)
    objects = json.loads(args.objects.read_text()) if args.objects and args.objects.exists() else []
    cams = None
    if not args.no_cameras and (base / "dense").exists():
        S = gslib.load_colmap_scene(base / "dense", load_images=False)
        cams = -np.einsum("nji,nj->ni", S["w2c"][:, :3, :3], S["w2c"][:, :3, 3])

    x0, x1, y0, y1 = args.extent
    panels = []
    for kind in ("top", "front"):
        if kind == "top":
            w2c, K, W, H = ortho_camera(x0, x1, y0, y1, args.ppm)
        else:
            w2c, K, W, H = side_camera(x0, x1, args.zrange[0], args.zrange[1], args.ppm)
        with torch.no_grad():
            img, _, _ = gslib.render(P, torch.from_numpy(w2c).cuda(), torch.from_numpy(K).cuda(), W, H,
                                     bg=[0.25, 0.25, 0.25], near=0.5, far=50.0)
        im = cv2.cvtColor((img.clamp(0, 1) * 255).byte().cpu().numpy(), cv2.COLOR_RGB2BGR).copy()
        for r in regions.get("privacy", []):
            draw_obb(im, w2c, K, r, (40, 40, 40), fill=True)
            draw_obb(im, w2c, K, r, (255, 0, 255))
        for t in regions.get("tags", []):
            draw_obb(im, w2c, K, t, (0, 165, 255))
        for o in objects:
            draw_box(im, w2c, K, o["min"], o["max"], (255, 255, 0), o.get("name"), 1)
        if args.alt:
            draw_box(im, w2c, K, args.alt[:3], args.alt[3:], (0, 255, 255), "option B (tight)", 2)
        draw_box(im, w2c, K, regions["crop"]["min"], regions["crop"]["max"], (0, 255, 0), "crop box (option A)", 3)
        if cams is not None:
            for uv in project(cams, w2c, K):
                cv2.circle(im, (int(uv[0]), int(uv[1])), 2, (255, 200, 0), -1, cv2.LINE_AA)
        # metric grid ticks every 0.1 m
        for gx in np.arange(np.ceil(x0 * 10) / 10, x1, 0.1):
            p = project([[gx, y0 if kind == "top" else 0, 0 if kind == "top" else args.zrange[0]]], w2c, K)[0]
            cv2.line(im, (int(p[0]), H - 1), (int(p[0]), H - 9), (255, 255, 255), 1)
            if abs(gx * 10 - round(gx * 10)) < 1e-6 and int(round(gx * 10)) % 2 == 0:
                cv2.putText(im, f"x={gx:.1f}", (int(p[0]) - 18, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        rng = np.arange(np.ceil(y0 * 10) / 10, y1, 0.1) if kind == "top" else np.arange(0, args.zrange[1], 0.1)
        for g in rng:
            pt = [[x0, g, 0]] if kind == "top" else [[x0, 0, g]]
            p = project(pt, w2c, K)[0]
            cv2.line(im, (0, int(p[1])), (8, int(p[1])), (255, 255, 255), 1)
            if int(round(g * 10)) % 2 == 0:
                cv2.putText(im, f"{'y' if kind == 'top' else 'z'}={g:.1f}", (10, int(p[1]) + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.putText(im, f"{kind} view  (green = crop box, orange = tag squares, magenta = privacy box"
                        f"{', blue dots = capture cameras' if cams is not None else ''})",
                    (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(im)
    Wm = max(p.shape[1] for p in panels)
    panels = [cv2.copyMakeBorder(p, 0, 6, 0, Wm - p.shape[1], cv2.BORDER_CONSTANT, value=(0, 0, 0)) for p in panels]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), np.concatenate(panels, 0))
    print(args.out)


if __name__ == "__main__":
    main()
