#!/usr/bin/env python3
"""Build regions.json (crop box, tag squares, privacy box) for a model from align_report.json.

  crop     axis-aligned box in the tag frame (metres). PROVISIONAL until the user approves it.
  tags     one oriented square per AprilTag: black-border outline + 10 mm, |z| < 10 mm
           (only the tag itself is removed, not the paper around it)
  privacy  oriented box around the ID-like card (triangulated corners of all annotators + margin);
           Gaussians inside are removed in every variant and its image footprint is masked
  floor_z  Gaussians below this height are dropped in the "floor removed" variants

Example:
  python phaseB/make_regions.py --name sfm_take02 --crop -0.10 -0.08 -0.02 0.84 0.60 0.45
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default="2026-11-13_classroom")
    ap.add_argument("--name", required=True)
    ap.add_argument("--crop", type=float, nargs=6, default=[-0.10, -0.08, -0.02, 0.84, 0.60, 0.45],
                    metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"))
    ap.add_argument("--crop-status", default="provisional - awaiting user approval")
    ap.add_argument("--tag-margin", type=float, default=0.010)
    ap.add_argument("--privacy-margin", type=float, default=0.015)
    ap.add_argument("--floor-z", type=float, default=0.005)
    ap.add_argument("--apply-privacy", action="store_true",
                    help="remove/mask the ID-card box (default off: the user decided on 2026-11-13 that the card "
                         "may stay because the map is not shared externally; the box is still recorded)")
    args = ap.parse_args()

    base = ROOT / "work" / args.session / args.name
    rep = json.loads((base / "align_report.json").read_text())
    regions = {"frame": "tag (metres)", "crop": {"min": args.crop[:3], "max": args.crop[3:], "status": args.crop_status},
               "tags": [], "privacy": [], "floor_z": args.floor_z}
    for i in range(4):
        c = np.array(rep["tag_corners_mm"][f"tag{i}"]) / 1000.0
        center = c.mean(0)
        e = np.mean([np.linalg.norm(c[k] - c[(k + 1) % 4]) for k in range(4)])
        u = c[0] - c[1]
        u[2] = 0
        u /= np.linalg.norm(u)
        v = np.array([-u[1], u[0], 0.0])
        regions["tags"].append({"id": i, "center": [round(float(x), 5) for x in center],
                                "axes": [u.round(6).tolist(), v.round(6).tolist(), [0.0, 0.0, 1.0]],
                                "half": [round(e / 2 + args.tag_margin, 5), round(e / 2 + args.tag_margin, 5), 0.010],
                                "edge_m": round(float(e), 5)})
    if "privacy_card" in rep:
        pts = np.array(rep["privacy_card"]["corners_tag_frame_m"])
        c = pts.mean(0)
        _, _, vt = np.linalg.svd(pts - c)
        local = (pts - c) @ vt.T
        lo, hi = local.min(0), local.max(0)
        center = c + ((lo + hi) / 2) @ vt
        half = (hi - lo) / 2 + args.privacy_margin
        regions["privacy" if args.apply_privacy else "privacy_not_applied"] = [({"name": "id_card", "center": [round(float(x), 5) for x in center],
                                   "axes": vt.round(6).tolist(), "half": [round(float(x), 5) for x in half],
                                   "margin_m": args.privacy_margin, "n_corner_points": int(len(pts))})]
    (base / "regions.json").write_text(json.dumps(regions, indent=1))
    print(json.dumps(regions, indent=1))


if __name__ == "__main__":
    main()
