#!/usr/bin/env python3
"""Phase B: assemble the deliverables in out/<session>/ from the evaluated variants.

  baseline.ply                 cropped baseline (SH3), kept as the reference
  scene_<N>k.ply               viewing-volume pruned + fine-tuned, SH degree 3
  scene_<N>k_sh1.ply / _sh0    the same budget with SH degree 1 / 0 (fine-tuned)
  *_nofloor.ply                floor Gaussians removed (z < floor_z of regions.json); use the analytic
                               floor plane of scene_meta.json instead (black background otherwise)
  scene_meta.json              frame, scale, crop, floor plane, objects, hide spots, window, eye volumes
  early/scene_50k.ply (+meta)  early delivery for the board bring-up
Every PLY is a standard INRIA 3DGS PLY in the metric tag frame plus one extra uchar property
`object_id` (0 = none; ids are listed in scene_meta.json "objects").
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gslib  # noqa: E402
from floor_objects import assign_ids  # noqa: E402
from gslib import ROOT  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default="2026-11-13_classroom")
    ap.add_argument("--name", required=True)
    ap.add_argument("--status", default="provisional crop / window / eye volume (awaiting the team's values)")
    args = ap.parse_args()
    base = ROOT / "work" / args.session / args.name
    out = ROOT / "out" / args.session
    var = out / "variants"
    regions = gslib.load_regions(base / "regions.json")
    grid = dict(np.load(base / "object_grid.npz"))
    table = []

    def emit(src: str, dst: str, floor=True):
        if not (var / f"{src}.ply").exists():
            return
        P = gslib.load_ply(var / f"{src}.ply")
        if not floor:
            keep = P["means"][:, 2] >= regions["floor_z"]
            P = {k: v[keep] for k, v in P.items()}
        P["object_id"] = assign_ids(P["means"], grid)
        gslib.save_ply(out / dst, P)
        table.append({"file": dst, "from_variant": src, "gaussians": int(len(P["means"])),
                      "sh_degree": int(round((P["shN"].shape[1] + 1) ** 0.5)) - 1,
                      "floor": "included" if floor else f"removed below z = {regions['floor_z']} m",
                      "with_object_id": int((P["object_id"] > 0).sum()), "mb": round((out / dst).stat().st_size / 1e6, 1)})

    emit("baseline", "baseline.ply")
    emit("baseline", "baseline_nofloor.ply", floor=False)
    for n in (300, 200, 100, 50):
        emit(f"vv_{n}k_ft", f"scene_{n}k.ply")
        emit(f"vv_{n}k_ft", f"scene_{n}k_nofloor.ply", floor=False)
        emit(f"vv_{n}k_sh1_ft", f"scene_{n}k_sh1.ply")
        emit(f"vv_{n}k_sh1_ft", f"scene_{n}k_sh1_nofloor.ply", floor=False)
        emit(f"vv_{n}k_sh0_ft", f"scene_{n}k_sh0.ply")
    (out / "deliverables.json").write_text(json.dumps(table, indent=1))
    py = sys.executable
    subprocess.run([py, str(Path(__file__).with_name("scene_meta.py")), "--name", args.name, "--session", args.session,
                    "--ply", str(out / "scene_100k.ply" if (out / "scene_100k.ply").exists() else out / "baseline.ply"),
                    "--status", args.status, "--out", str(out / "scene_meta.json")], check=True)
    (out / "early").mkdir(exist_ok=True)
    if (out / "scene_50k.ply").exists():
        (out / "early" / "scene_50k.ply").write_bytes((out / "scene_50k.ply").read_bytes())
        subprocess.run([py, str(Path(__file__).with_name("scene_meta.py")), "--name", args.name, "--session", args.session,
                        "--ply", str(out / "early" / "scene_50k.ply"), "--status", "EARLY delivery: " + args.status], check=True)
    for r in table:
        print(r)


if __name__ == "__main__":
    main()
