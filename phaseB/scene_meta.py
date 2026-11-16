#!/usr/bin/env python3
"""Write scene_meta.json for a PLY exported from Phase B (the interface to the renderer / pack tool).

Collects what exists so far: frame + scale decision (align_report.json), crop box and tag
squares (regions.json), window anchor and eye volumes (demo_view.yaml, provisional = TBD),
capture-height evidence (camera_height_stats.json), and - when present - floor plane,
object boxes and hide spots (floor_plane.json, objects.json, hide_spots.json).

Example:
  python phaseB/scene_meta.py --name sfm_take02 --ply out/<session>/early/scene_50k.ply --status "early delivery"
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo  # noqa: E402
import gslib  # noqa: E402
from gslib import ROOT  # noqa: E402


def opt_json(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default="2026-11-13_classroom")
    ap.add_argument("--name", required=True)
    ap.add_argument("--ply", type=Path, required=True)
    ap.add_argument("--status", default="draft")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    base = ROOT / "work" / args.session / args.name
    align = json.loads((base / "align_report.json").read_text())
    regions = gslib.load_regions(base / "regions.json")
    dv = demo.load(base)
    P = gslib.load_ply(args.ply)
    n = len(P["means"])
    k_sh = P["shN"].shape[1] + 1
    M = dv["map_from_screen"]

    def vol(which):
        lo, hi = demo.volume(dv, which)
        c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        m = demo.eye_to_map(dv, c)
        return {"screen_frame": {"min": lo.tolist(), "max": hi.tolist()},
                "map_frame": {"min": m.min(0).round(4).tolist(), "max": m.max(0).round(4).tolist()}}

    stats = opt_json(base / "camera_height_stats.json")
    sc = align["scale"]
    scale = {"used": sc["decision"]["used"], "reason": sc["decision"]["reason"],
             "candidates_relative_to_tag_edge": {
                 "a_tag_edge_73mm": 1.0,
                 "b_keyboard_430.2mm": sc.get("b_keyboard", {}).get("ratio_b_over_a"),
                 "c_box_120x92x30mm": sc.get("c_box", {}).get("ratio_c_over_a"),
                 "depth_sensor": align["depth_over_sfm_reference"]["ratio_at_scale_a"]["sfm_points"]},
             "note": "a value r means: lengths in the map are r x the lengths obtained with the tag-edge scale"}
    meta = {
        "schema_version": 1,
        "status": args.status,
        "session": args.session,
        "units": "m",
        "frame": {"name": "tag", "origin": "centre of AprilTag ID0", "x": "ID0 -> ID1 (right)",
                  "y": "away from the viewer, into the scene", "z": "up (normal of the plane through the four tag centres)",
                  "handedness": "right",
                  "axes_from": "tag CENTRES only (independent of the detector corner order)"},
        "ply": {"file": args.ply.name, "format": "standard INRIA 3DGS PLY, float32, metric tag frame (no normalisation)",
                "properties": "x y z nx ny nz f_dc_0..2 f_rest_0..{} opacity scale_0..2 rot_0..3".format(3 * (k_sh - 1) - 1)
                              + (" object_id" if "object_id" in P else ""),
                "num_gaussians": n, "sh_degree": int(round(k_sh ** 0.5)) - 1,
                "activations": {"opacity": "sigmoid", "scale": "exp", "rotation": "normalise, order (w, x, y, z)",
                                "color": "0.5 + SH; f_rest is channel-major: [R coeffs][G coeffs][B coeffs]"},
                "bounds_m": {"min": P["means"].min(0).round(4).tolist(), "max": P["means"].max(0).round(4).tolist()},
                "trained_with": "gsplat classic rasterisation (no antialiasing)"},
        "alignment": {"B3_criteria": align["B3_criteria"],
                      "B3_note": "plane-fit RMS of the 16 tag corners exceeds 2 mm because the tag sheets are physically tilted "
                                 "(1-6 deg, they straddle the mat edge); each tag is planar to < 0.3 mm and the four centres are "
                                 "coplanar to < 0.7 mm. The frame uses the centres only.",
                      "scale": scale},
        "tags": {"edge_m_nominal": 0.073,
                 "centers_m": {k: [round(x / 1000, 5) for x in v] for k, v in align["tag_centers_mm"].items()},
                 "removed_squares": regions["tags"]},
        "crop_box": regions["crop"],
        "floor_plane": opt_json(base / "floor_plane.json") or {
            "status": "not measured yet", "normal": [0, 0, 1], "d": 0.0, "equation": "z = 0 (plane of the tag centres)"},
        "objects": opt_json(base / "objects.json") or [],
        "hide_spots": opt_json(base / "hide_spots.json") or [],
        "window": {"status": dv.get("status", "TBD"),
                   "screen": {"width_m": dv["screen"]["width_m"], "height_m": dv["screen"]["height_m"],
                              "resolution_px": dv["screen"]["resolution_px"]},
                   "window_anchor": {"center_m": dv["screen"]["center_m"], "right": dv["screen_dict"]["right"],
                                     "up": dv["screen_dict"]["up"], "normal_towards_viewer": M[:3, 2].round(6).tolist()},
                   "screen_frame": "origin = screen centre, +x right, +y up, +z towards the viewer; scene at z < 0",
                   "map_from_screen": M.round(6).tolist(), "screen_from_map": np.linalg.inv(M).round(6).tolist(),
                   "projection": "off-axis frustum through the screen rectangle: focal_px = eye_z * resolution / size, "
                                 "principal point = foot of the eye on the screen"},
        "eye_volume_seated": {"status": dv.get("status", "TBD"), **vol("eye_volume_seated")},
        "eye_volume_max": {"status": dv.get("status", "TBD"), **vol("eye_volume_max"),
                           "upper_limit_basis": "top of the volume = highest map z at which capture frames exist at several "
                                                "positions (no extrapolation); see capture_camera_height",
                           "caveat": "capture cameras were 0.0-0.25 m in front of the front tag row, looking down 25-75 deg; "
                                     "a viewer further back sees the scene along flatter rays than most capture frames"},
        "capture_camera_height": stats,
    }
    out = args.out or args.ply.parent / "scene_meta.json"
    out.write_text(json.dumps(meta, indent=1))
    print(out, f"({n} Gaussians, SH degree {meta['ply']['sh_degree']})")


if __name__ == "__main__":
    main()
