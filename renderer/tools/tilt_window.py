#!/usr/bin/env python3
"""Make a scene_meta.json for a screen that leans back (a portable monitor on its stand).

The window keeps its bottom edge where it was (on the desk, same left-right position) and is turned about that
edge by the given angle, top edge away from the viewer. Everything else in the file is copied; the map-frame
eye volumes are recomputed as the bounding boxes of the tilted screen-frame boxes.

    python renderer/tools/tilt_window.py --meta out/<session>/scene_meta.json --tilt-deg 14.9 --out scene_meta_tilt.json
    python renderer/tools/tilt_window.py --meta ... --rise-over-run 15 4 --out ...     # 15 cm up per 4 cm back

Then pack the scene again with the new file (renderer/pack.py --meta ...): positions, covariances and the draw
order in the .gsw are in the screen frame, so a .gsw is valid for one screen pose only. The audience view needs
the same file (it draws the window from it).
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--tilt-deg", type=float, help="angle from vertical, top edge away from the viewer")
    g.add_argument("--rise-over-run", type=float, nargs=2, metavar=("UP", "BACK"),
                   help="measured on the screen: UP cm of height per BACK cm towards the back")
    ap.add_argument("--eye-z-max", type=float, default=None,
                    help="largest distance of the eye from the screen [m, map units] for both eye volumes. With "
                         "render.scene_scale k the real distance is k times this: a map made for a 53 cm screen and "
                         "shown at 0.65 on a 34.5 cm one allows only 39 cm with the usual 0.6; 1.0 allows 65 cm")
    args = ap.parse_args()

    tilt = math.radians(args.tilt_deg) if args.tilt_deg is not None else math.atan2(args.rise_over_run[1], args.rise_over_run[0])
    m = json.loads(args.meta.read_text(encoding="utf-8"))
    win = m["window"]
    M = np.asarray(win["map_from_screen"], np.float64)
    right, up, normal, centre = M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3]      # normal points towards the viewer
    h = float(win["screen"]["height_m"])
    bottom = centre - up * h / 2
    # turn up and normal about the right axis: the top edge moves away from the viewer (along -normal)
    up2 = math.cos(tilt) * up - math.sin(tilt) * normal
    normal2 = math.cos(tilt) * normal + math.sin(tilt) * up
    centre2 = bottom + up2 * h / 2
    M2 = np.eye(4)
    M2[:3, 0], M2[:3, 1], M2[:3, 2], M2[:3, 3] = right, up2, normal2, centre2
    win["map_from_screen"] = M2.round(6).tolist()
    win["screen_from_map"] = np.linalg.inv(M2).round(6).tolist()
    win["window_anchor"] = {"center_m": centre2.round(5).tolist(), "right": right.round(6).tolist(), "up": up2.round(6).tolist(),
                            "normal_towards_viewer": normal2.round(6).tolist()}
    win["tilt_deg_from_vertical"] = round(math.degrees(tilt), 2)
    win["status"] = f"tilted {math.degrees(tilt):.1f} deg back about its bottom edge (renderer/tools/tilt_window.py)"
    for key in ("eye_volume_seated", "eye_volume_max"):
        v = m.get(key)
        if isinstance(v, dict) and "screen_frame" in v:
            lo, hi = np.asarray(v["screen_frame"]["min"], float), np.asarray(v["screen_frame"]["max"], float)
            if args.eye_z_max is not None:
                hi[2] = max(hi[2], args.eye_z_max)
                v["screen_frame"]["max"] = hi.tolist()
            corners = np.array([[x, y, z, 1.0] for x, y, z in itertools.product(*zip(lo, hi))])
            pm = (M2 @ corners.T).T[:, :3]
            v["map_frame"] = {"min": pm.min(0).round(4).tolist(), "max": pm.max(0).round(4).tolist()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(m, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"tilt {math.degrees(tilt):.2f} deg; window centre {centre2.round(4).tolist()}, up {up2.round(4).tolist()} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
