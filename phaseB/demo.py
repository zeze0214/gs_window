#!/usr/bin/env python3
"""Demo viewing conditions: demo_view.yaml (screen, window anchor, eye volumes) + helpers.

  python phaseB/demo.py init --name sfm_take02      write a PROVISIONAL demo_view.yaml (TBD values)
                                                    and the capture-camera height statistics
All values in demo_view.yaml are provisional until the team fixes them; every consumer
(variants, sweep, hide spots, scene_meta) reads this file, so changing it and re-running is enough.

Frames
  map    : metric tag frame (x right, y away from the viewer, z up)
  screen : origin = screen centre, +x right, +y up, +z towards the viewer (scene at z < 0)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gslib  # noqa: E402
from gslib import ROOT  # noqa: E402


def load(base: Path) -> dict:
    d = yaml.safe_load((base / "demo_view.yaml").read_text())
    s = d["screen"]
    r = np.asarray(s["right"], float)
    u = np.asarray(s["up"], float)
    r /= np.linalg.norm(r)
    u = u - np.dot(u, r) * r
    u /= np.linalg.norm(u)
    n = np.cross(r, u)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = r, u, n, np.asarray(s["center_m"], float)
    d["map_from_screen"] = M
    d["screen_dict"] = {"center": s["center_m"], "right": r.tolist(), "up": u.tolist(),
                        "width_m": s["width_m"], "height_m": s["height_m"]}
    return d


def eye_to_map(d: dict, eye_screen) -> np.ndarray:
    e = np.atleast_2d(np.asarray(eye_screen, float))
    return e @ d["map_from_screen"][:3, :3].T + d["map_from_screen"][:3, 3]


def map_to_screen(d: dict, p_map) -> np.ndarray:
    p = np.atleast_2d(np.asarray(p_map, float))
    return (p - d["map_from_screen"][:3, 3]) @ d["map_from_screen"][:3, :3]


def volume(d: dict, which: str):
    v = d[which]["screen_frame"]
    return np.asarray(v["min"], float), np.asarray(v["max"], float)


def sample_eyes(d: dict, which: str, n: int, seed=0, corners=True) -> np.ndarray:
    """Eye positions (screen frame): the 8 corners + centre + uniform samples."""
    lo, hi = volume(d, which)
    rng = np.random.default_rng(seed)
    pts = [rng.uniform(lo, hi, size=(n, 3))]
    if corners:
        pts.insert(0, np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]))
        pts.insert(0, ((lo + hi) / 2)[None])
    return np.concatenate(pts)[: max(n, 9) if corners else n]


def camera(d: dict, eye_screen, W=None, H=None):
    """Off-axis window camera (w2c, K, W, H) for an eye given in the screen frame."""
    W = W or d["screen"]["resolution_px"][0]
    H = H or d["screen"]["resolution_px"][1]
    w2c, K = gslib.offaxis_camera(eye_to_map(d, eye_screen)[0], d["screen_dict"], W, H)
    return w2c, K, W, H


def in_volume_strict(d: dict, which: str, cam_map: np.ndarray) -> np.ndarray:
    lo, hi = volume(d, which)
    p = map_to_screen(d, cam_map)
    return ((p >= lo) & (p <= hi)).all(1)


def in_volume_extruded(d: dict, which: str, cam_map: np.ndarray) -> np.ndarray:
    """Relaxed membership for REAL evaluation frames: lateral (x) and height (y) inside the eye
    volume, and anywhere in front of the screen plane up to the far limit of the volume (the
    capture camera was held closer to the scene than a seated viewer's eye)."""
    lo, hi = volume(d, which)
    p = map_to_screen(d, cam_map)
    return (p[:, 0] >= lo[0]) & (p[:, 0] <= hi[0]) & (p[:, 1] >= lo[1]) & (p[:, 1] <= hi[1]) & \
           (p[:, 2] > 0.0) & (p[:, 2] <= hi[2])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["init", "stats"])
    ap.add_argument("--session", default="2026-11-13_classroom")
    ap.add_argument("--name", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    base = ROOT / "work" / args.session / args.name

    S = gslib.load_colmap_scene(base / "dense", load_images=False)
    C = {"take02": -np.einsum("nji,nj->ni", S["w2c"][:, :3, :3], S["w2c"][:, :3, 3])}
    for ev in sorted(base.glob("eval_*/poses.json")):
        p = json.loads(ev.read_text())
        C[p["take"]] = np.array([f["center"] for f in p["frames"].values()])
    edges = np.arange(0.10, 0.651, 0.05)
    hist = {}
    for take, c in C.items():
        hist[take] = {"n": int(len(c)), "z_min_m": round(float(c[:, 2].min()), 3), "z_max_m": round(float(c[:, 2].max()), 3),
                      "x_range_m": [round(float(c[:, 0].min()), 3), round(float(c[:, 0].max()), 3)],
                      "y_range_m": [round(float(c[:, 1].min()), 3), round(float(c[:, 1].max()), 3)],
                      "frames_per_height_band": {f"{a:.2f}-{b:.2f}": int(((c[:, 2] >= a) & (c[:, 2] < b)).sum())
                                                 for a, b in zip(edges[:-1], edges[1:])}}
    (base / "camera_height_stats.json").write_text(json.dumps(hist, indent=1))
    print(json.dumps(hist, indent=1))
    if args.cmd == "stats":
        return
    out = base / "demo_view.yaml"
    if out.exists() and not args.force:
        sys.exit(f"{out} exists (use --force to overwrite the provisional file)")
    align = json.loads((base / "align_report.json").read_text())
    t1 = np.array(align["tag_centers_mm"]["tag1"]) / 1000
    cx = round(float(t1[0]) / 2, 3)
    h = 0.299
    text = f"""# Demo viewing conditions for the window display.
# STATUS: TBD - every number below is a PROVISIONAL placeholder chosen by Claude on 2026-11-13.
# The team decides the real values (monitor, where the window sits in the map, how far the
# viewer's head may move). Edit this file and re-run the Phase B post-processing.
status: "TBD (provisional)"

screen:                      # the physical monitor = the window
  width_m: 0.531             # TBD: placeholder = 24-inch 16:9 panel
  height_m: {h}
  resolution_px: [1280, 720]
  # window anchor = pose of the screen in the MAP frame (metres)
  center_m: [{cx}, -0.03, {h / 2:.4f}]   # TBD: centred between the tag columns, 3 cm in front of the front tag row, bottom edge on the desk plane
  right: [1, 0, 0]           # screen +x in the map frame
  up: [0, 0, 1]              # screen +y in the map frame (vertical screen); normal = right x up = -y (towards the viewer)

# Eye volumes in the SCREEN frame (x right, y up, z = distance in front of the screen), metres.
# Height limits follow the capture: see camera_height_stats.json (no extrapolation above the
# highest band that has frames spread over several positions).
eye_volume_seated:
  screen_frame: {{min: [-0.20, 0.00, 0.30], max: [0.20, 0.20, 0.60]}}    # TBD
eye_volume_max:
  screen_frame: {{min: [-0.25, 0.00, 0.30], max: [0.25, 0.35, 0.60]}}    # TBD; top = map z 0.50 m
"""
    out.write_text(text)
    d = load(base)
    for which in ("eye_volume_seated", "eye_volume_max"):
        lo, hi = volume(d, which)
        mlo, mhi = eye_to_map(d, lo)[0], eye_to_map(d, hi)[0]
        print(which, "map frame min", np.minimum(mlo, mhi).round(3), "max", np.maximum(mlo, mhi).round(3))
        for take, c in C.items():
            print(f"  {take}: strict {int(in_volume_strict(d, which, c).sum())}  extruded {int(in_volume_extruded(d, which, c).sum())} of {len(c)}")
    print("wrote", out)


if __name__ == "__main__":
    main()
