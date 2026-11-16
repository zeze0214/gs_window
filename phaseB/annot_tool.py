#!/usr/bin/env python3
"""Helper for designating image points (scale references, privacy card) by eye.

All coordinates are ORIGINAL image pixels (1280x720, origin top-left, u right, v down).

  list                                   candidate images (sharp, spread over viewpoints)
  overview IMAGE OUT.png                 full image x1.5 with a labelled 100 px grid
  crop IMAGE U V OUT.png [--half 40] [--zoom 8] [--mark U V ...]
                                         zoomed crop around (U, V): grid line every 10 px
                                         (labels = original pixel coordinates), optional
                                         cross-hairs at --mark points to check a pick

IMAGE is a file name inside work/<session>/<name>/images/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def pick_candidates(base: Path, n: int):
    import pycolmap
    rec = pycolmap.Reconstruction(base / "sparse" / "0")
    sel = {}
    for take_dir in base.parent.iterdir():
        sj = take_dir / "selection.json"
        if sj.exists():
            for fr in json.loads(sj.read_text())["frames"]:
                sel[Path(fr.get("color", "x")).name] = fr
    ims = [im for im in rec.images.values() if im.has_pose and im.name in sel]
    blur = np.array([sel[im.name]["blur"] for im in ims])
    ok = blur >= np.percentile(blur, 40)
    ims = [im for im, k in zip(ims, ok) if k]

    def center(im):
        T = im.cam_from_world
        T = T() if callable(T) else T
        M = np.asarray(T.matrix())[:3, :4]
        return -M[:, :3].T @ M[:, 3]
    C = np.array([center(im) for im in ims])
    chosen = [int(np.argmin(np.linalg.norm(C - C.mean(0), axis=1)))]
    dmin = np.linalg.norm(C - C[chosen[0]], axis=1)
    while len(chosen) < min(n, len(ims)):
        j = int(np.argmax(dmin))
        chosen.append(j)
        dmin = np.minimum(dmin, np.linalg.norm(C - C[j], axis=1))
    return sorted(ims[j].name for j in chosen)


def overview(img, out):
    s = 1.5
    big = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    h, w = img.shape[:2]
    for u in range(0, w, 100):
        cv2.line(big, (int(u * s), 0), (int(u * s), big.shape[0] - 1), (0, 255, 255), 1)
        cv2.putText(big, str(u), (int(u * s) + 3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        cv2.putText(big, str(u), (int(u * s) + 3, big.shape[0] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    for v in range(0, h, 100):
        cv2.line(big, (0, int(v * s)), (big.shape[1] - 1, int(v * s)), (0, 255, 255), 1)
        cv2.putText(big, str(v), (3, int(v * s) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        cv2.putText(big, str(v), (big.shape[1] - 40, int(v * s) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    cv2.imwrite(str(out), big)


def crop(img, u, v, out, half, zoom, marks):
    h, w = img.shape[:2]
    u0, v0 = int(round(u)) - half, int(round(v)) - half
    pad = cv2.copyMakeBorder(img, half, half, half, half, cv2.BORDER_CONSTANT, value=(60, 0, 60))
    c = pad[v0 + half:v0 + 3 * half + 1, u0 + half:u0 + 3 * half + 1]
    big = cv2.resize(c, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    # pixel (u, v) centre maps to ((u - u0) + 0.5) * zoom
    pos = lambda p, p0: int(round((p - p0 + 0.5) * zoom))
    m = 34   # margin for labels
    canvas = np.full((big.shape[0] + 2 * m, big.shape[1] + 2 * m, 3), 30, np.uint8)
    canvas[m:m + big.shape[0], m:m + big.shape[1]] = big
    for uu in range(u0 - u0 % 10 + 10, u0 + 2 * half + 1, 10):
        x = pos(uu, u0) + m
        cv2.line(canvas, (x, m), (x, m + big.shape[0] - 1), (0, 255, 255), 1)
        cv2.putText(canvas, str(uu), (x - 14, m - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        cv2.putText(canvas, str(uu), (x - 14, canvas.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    for vv in range(v0 - v0 % 10 + 10, v0 + 2 * half + 1, 10):
        y = pos(vv, v0) + m
        cv2.line(canvas, (m, y), (m + big.shape[1] - 1, y), (0, 255, 255), 1)
        cv2.putText(canvas, str(vv), (2, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        cv2.putText(canvas, str(vv), (canvas.shape[1] - m + 2, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    for mu, mv in marks:
        x, y = int(round((mu - u0 + 0.5) * zoom)) + m, int(round((mv - v0 + 0.5) * zoom)) + m
        cv2.drawMarker(canvas, (x, y), (0, 0, 255), cv2.MARKER_CROSS, 28, 1)
        cv2.circle(canvas, (x, y), 10, (0, 0, 255), 1)
    cv2.imwrite(str(out), canvas)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default="2026-11-13_classroom")
    ap.add_argument("--name", default="sfm_take02")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list")
    p.add_argument("--n", type=int, default=14)
    p = sub.add_parser("overview")
    p.add_argument("image")
    p.add_argument("out", type=Path)
    p = sub.add_parser("crop")
    p.add_argument("image")
    p.add_argument("u", type=float)
    p.add_argument("v", type=float)
    p.add_argument("out", type=Path)
    p.add_argument("--half", type=int, default=40)
    p.add_argument("--zoom", type=int, default=8)
    p.add_argument("--mark", type=float, nargs="+", default=[])
    args = ap.parse_args()
    base = ROOT / "work" / args.session / args.name
    if args.cmd == "list":
        cand = base / "annot_candidates.json"
        if not cand.exists():
            cand.write_text(json.dumps(pick_candidates(base, args.n), indent=1))
        print("\n".join(json.loads(cand.read_text())))
        return
    img = cv2.imread(str(base / "images" / args.image), cv2.IMREAD_COLOR)
    if img is None:
        sys.exit(f"cannot read {args.image}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.cmd == "overview":
        overview(img, args.out)
    else:
        marks = list(zip(args.mark[0::2], args.mark[1::2]))
        crop(img, args.u, args.v, args.out, args.half, args.zoom, marks)
    print(args.out)


if __name__ == "__main__":
    main()
