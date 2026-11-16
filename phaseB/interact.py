#!/usr/bin/env python3
"""Phase B: interaction checks on the cropped baseline (PHASE_B_REVISION2 "물체 분할", REVISION3 A3).

1. move test: translate the Gaussians of candidate objects by 0.1 m and render from the
   window (centre / left / right eyes): holes on the underside or back of the object and the
   remnant left at the original place become visible. Reports, per object, how many capture
   views saw it from each side (azimuth coverage) and the remnant left behind.
2. hide spots: positions for a small virtual object that are occluded by a real occluder
   (box, scarf, cup) from the centre of the eye volume and become visible
     lateral : when the head moves left/right
     vertical: when the viewer stands up (eye moves up to the top of eye_volume_max)
   Visibility of a point from an eye = transmittance of the map along the eye -> point
   segment (rendered alpha of the Gaussians in front of the point). For every candidate the
   smallest eye displacement that reveals it is reported; candidates that never become
   visible inside eye_volume_max are discarded.

Outputs: work/.../hide_spots.json, out/<session>/move_test.jpg, out/<session>/hide_spots.jpg, out/<session>/interact.json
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
import demo  # noqa: E402
import gslib  # noqa: E402
from floor_objects import assign_ids  # noqa: E402
from gslib import ROOT  # noqa: E402

DEV = "cuda"


@torch.no_grad()
def visibility(P, dv, eye_screen, pts_map, W=640, H=360, margin=0.01):
    """Transmittance of the map between the eye and each point (1 = fully visible, 0 = hidden).
    Uses a depth-limited render: Gaussians farther than the point are ignored via far plane per group."""
    w2c, K, W, H = demo.camera(dv, eye_screen, W, H)
    w2c_t, K_t = torch.from_numpy(w2c).to(DEV), torch.from_numpy(K).to(DEV)
    pc = pts_map @ w2c_t[:3, :3].T + w2c_t[:3, 3]
    uv = pc[:, :2] / pc[:, 2:3] * torch.stack([K_t[0, 0], K_t[1, 1]]) + torch.stack([K_t[0, 2], K_t[1, 2]])
    out = torch.full((len(pts_map),), float("nan"), device=DEV)
    inside = (pc[:, 2] > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    # group points by depth bins so that one render (far plane = bin depth) serves many points
    z = pc[:, 2]
    if inside.sum() == 0:
        return out
    edges = torch.linspace(float(z[inside].min()), float(z[inside].max()) + 1e-4, 13, device=DEV)
    for a, b in zip(edges[:-1], edges[1:]):
        sel = inside & (z >= a) & (z < b)
        if sel.sum() == 0:
            continue
        _, alpha, _ = gslib.render(P, w2c_t, K_t, W, H, far=float(a) - margin)
        ui, vi = uv[sel, 0].long().clamp(0, W - 1), uv[sel, 1].long().clamp(0, H - 1)
        out[sel] = 1.0 - alpha[vi, ui]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default="2026-11-13_classroom")
    ap.add_argument("--name", required=True)
    ap.add_argument("--run", default="baseline")
    ap.add_argument("--object-size", type=float, default=0.04, help="virtual object edge (m)")
    args = ap.parse_args()
    base = ROOT / "work" / args.session / args.name
    out = ROOT / "out" / args.session
    regions = gslib.load_regions(base / "regions.json")
    floor = json.loads((base / "floor_plane.json").read_text())
    objects = json.loads((base / "objects.json").read_text())
    grid = dict(np.load(base / "object_grid.npz"))
    dv = demo.load(base)
    P_full = {k: v.to(DEV) for k, v in torch.load(base / "gs" / args.run / "ckpt.pt").items()}
    P = gslib.subset(P_full, gslib.region_masks(P_full["means"], regions, floor=True))
    ids = torch.from_numpy(assign_ids(P["means"].cpu().numpy(), grid)).to(DEV)
    n_f = np.array(floor["normal"])
    lo_s, hi_s = demo.volume(dv, "eye_volume_seated")
    lo, hi = demo.volume(dv, "eye_volume_max")
    c = (lo_s + hi_s) / 2
    W, H = dv["screen"]["resolution_px"]
    report = {"status": dv.get("status")}

    # ---- 1. move test -------------------------------------------------------------------------------
    S = gslib.load_colmap_scene(base / "dense", load_images=False)
    cams = -np.einsum("nji,nj->ni", S["w2c"][:, :3, :3], S["w2c"][:, :3, 3])
    cover = []
    for o in objects:
        d = cams[:, :2] - np.array(o["center"][:2])
        az = np.degrees(np.arctan2(d[:, 1], d[:, 0]))          # 0 = seen from +x (right), -90 = from the viewer side
        hist, _ = np.histogram(az, bins=np.arange(-180, 181, 45))
        elev = np.degrees(np.arctan2(cams[:, 2] - o["center"][2], np.linalg.norm(d, axis=1)))
        cover.append({"id": o["id"], "name": o["name"], "views_per_45deg_azimuth_from_-180": hist.tolist(),
                      "azimuth_sectors_with_views": int((hist >= 5).sum()), "elevation_deg_range": [round(float(elev.min())), round(float(elev.max()))]})
    report["capture_coverage"] = cover
    movable = [o for o in objects if not o["name"].startswith(("keyboard", "unknown")) and o["size"][0] < 0.25]
    movable.sort(key=lambda o: -next(cv["azimuth_sectors_with_views"] for cv in cover if cv["id"] == o["id"]))
    cands = movable[:2]
    eyes = {"centre": c, "left": [lo[0], c[1], c[2]], "right": [hi[0], c[1], c[2]], "top": [c[0], hi[1], c[2]]}
    tiles, moves = [], []
    for o in cands:
        shift = torch.tensor([0.0, 0.0, 0.0], device=DEV)
        # move along x towards the emptier side of the mat
        shift[0] = 0.1 if o["center"][0] < dv["screen"]["center_m"][0] else -0.1
        Pm = {k: v.clone() for k, v in P.items()}
        sel = ids == o["id"]
        Pm["means"][sel] += shift
        # remnant = what is still rendered inside the original box after the object left
        row = []
        for ename, e in eyes.items():
            w2c, K, _, _ = demo.camera(dv, e)
            with torch.no_grad():
                a, _, _ = gslib.render(P, torch.from_numpy(w2c).to(DEV), torch.from_numpy(K).to(DEV), W, H)
                b, _, _ = gslib.render(Pm, torch.from_numpy(w2c).to(DEV), torch.from_numpy(K).to(DEV), W, H)
            pair = np.concatenate([cv2.cvtColor((x.clamp(0, 1) * 255).byte().cpu().numpy(), cv2.COLOR_RGB2BGR) for x in (a, b)], 0)
            cv2.putText(pair, f"{o['name']} moved {float(shift[0]):+.1f} m in x | eye {ename}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            row.append(cv2.resize(pair, None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA))
        tiles.append(np.concatenate(row, 1))
        box_lo = torch.tensor(o["min"], device=DEV) - 0.01
        box_hi = torch.tensor(o["max"], device=DEV) + 0.01
        rem = ((P["means"] >= box_lo) & (P["means"] <= box_hi)).all(-1) & ~sel & (torch.sigmoid(P["opacities"]) > 0.3)
        h = (P["means"][rem].cpu().numpy() @ n_f - floor["d"]) if rem.any() else np.zeros(0)
        moves.append({"id": o["id"], "name": o["name"], "shift_m": [round(float(v), 2) for v in shift], "gaussians_moved": int(sel.sum()),
                      "opaque_gaussians_left_in_original_box": int(rem.sum()),
                      "of_which_above_floor_by_more_than_1cm": int((h > 0.01).sum()),
                      "sh_note": "translation only keeps the SH lighting valid; a rotation needs SH rotation or SH degree 0"})
    if tiles:
        cv2.imwrite(str(out / "move_test.jpg"), np.concatenate(tiles, 0), [cv2.IMWRITE_JPEG_QUALITY, 88])
    report["move_test"] = moves

    # ---- 2. hide spots --------------------------------------------------------------------------------
    occluders = [o for o in objects if any(k in o["name"] for k in ("box", "scarf", "cup"))]
    half = args.object_size / 2
    cand_pts, cand_occ = [], []
    for o in occluders:
        # desk positions in a band behind the occluder (larger y) and beside it
        for x in np.arange(o["min"][0] - 0.02, o["max"][0] + 0.021, 0.01):
            for y in np.arange(o["max"][1] + half + 0.005, o["max"][1] + 0.14, 0.01):
                cand_pts.append([x, y])
                cand_occ.append(o["name"])
    cand_pts = np.array(cand_pts)
    crop_lo, crop_hi = np.array(regions["crop"]["min"]), np.array(regions["crop"]["max"])
    okc = (cand_pts[:, 0] > crop_lo[0] + half) & (cand_pts[:, 0] < crop_hi[0] - half) & (cand_pts[:, 1] < crop_hi[1] - half)
    cand_pts, cand_occ = cand_pts[okc], [n for n, k in zip(cand_occ, okc) if k]
    # the virtual object is a cube standing on the floor plane; test its centre and top-centre
    z_floor = (floor["d"] - n_f[0] * cand_pts[:, 0] - n_f[1] * cand_pts[:, 1]) / n_f[2]
    centre = np.c_[cand_pts, z_floor + half]
    top = np.c_[cand_pts, z_floor + 2 * half]
    # reject spots occupied by real geometry (opaque Gaussians inside the cube)
    occ_grid = grid["labels"]
    free = assign_ids(centre, grid) == 0
    pts = torch.from_numpy(np.concatenate([centre, top])).float().to(DEV)
    n = len(centre)

    def vis(e):
        v = visibility(P, dv, e, pts)
        return torch.minimum(v[:n], v[n:]), torch.maximum(v[:n], v[n:])    # (both points visible?, any point visible?)
    v_c_min, v_c_max = vis(c)
    hidden = (v_c_max < 0.15) & torch.from_numpy(free).to(DEV)             # hidden from the centre (centre AND top occluded)
    spots = []
    steps = np.linspace(0.0, 1.0, 21)[1:]
    lateral_reveal = torch.full((n,), float("nan"), device=DEV)
    lateral_dir = torch.zeros(n, device=DEV)
    for sgn, lim in ((-1, lo[0]), (1, hi[0])):
        for t in steps:
            e = [c[0] + (lim - c[0]) * t, c[1], c[2]]
            vmin, _ = vis(e)
            newly = hidden & (vmin > 0.7) & torch.isnan(lateral_reveal)
            lateral_reveal[newly] = abs(e[0] - c[0])
            lateral_dir[newly] = sgn
    vertical_reveal = torch.full((n,), float("nan"), device=DEV)
    for t in steps:
        e = [c[0], c[1] + (hi[1] - c[1]) * t, c[2]]
        vmin, _ = vis(e)
        newly = hidden & (vmin > 0.7) & torch.isnan(vertical_reveal)
        vertical_reveal[newly] = e[1] - c[1]
    lat = lateral_reveal.cpu().numpy()
    ver = vertical_reveal.cpu().numpy()
    hid = hidden.cpu().numpy()
    ldir = lateral_dir.cpu().numpy()

    def pick(kind, need, k=3, min_sep=0.06):
        order = np.argsort(need)
        chosen = []
        for i in order:
            if not np.isfinite(need[i]) or not hid[i]:
                continue
            # prefer spots that need a clear but feasible movement (>= 5 cm)
            if need[i] < 0.05:
                continue
            if all(np.linalg.norm(centre[i, :2] - centre[j, :2]) >= min_sep for j in chosen):
                chosen.append(i)
            if len(chosen) == k:
                break
        return [{"type": kind, "position_m": [round(float(v), 3) for v in centre[i]], "object_size_m": args.object_size,
                 "occluder": cand_occ[i],
                 "eye_move_to_reveal_m": round(float(need[i]), 3),
                 "direction": ({-1: "head to the left", 1: "head to the right"}[int(ldir[i])] if kind == "lateral" else "head up (stand)"),
                 "also_revealed_by": ({"vertical_m": round(float(ver[i]), 3)} if kind == "lateral" and np.isfinite(ver[i])
                                      else {"lateral_m": round(float(lat[i]), 3)} if kind == "vertical" and np.isfinite(lat[i]) else {}),
                 "visibility_from_centre": round(float(v_c_max[i]), 3)} for i in chosen]
    spots = pick("lateral", lat) + pick("vertical", np.where(np.isfinite(lat), np.nan, ver)) if np.isfinite(np.where(np.isfinite(lat), np.nan, ver)).any() \
        else pick("lateral", lat) + pick("vertical", ver)
    report["hide_spots"] = {
        "candidates_tested": int(n), "hidden_from_centre": int(hid.sum()),
        "revealed_by_lateral_move": int(np.isfinite(lat).sum()), "revealed_by_standing": int(np.isfinite(ver).sum()),
        "revealed_only_by_standing": int((np.isfinite(ver) & ~np.isfinite(lat)).sum()),
        "discarded_never_visible_in_eye_volume_max": int((hid & ~np.isfinite(lat) & ~np.isfinite(ver)).sum()),
        "rule": "hidden = centre and top of the virtual cube both < 15 % visible from the centre of the seated volume; "
                "revealed = both > 70 % visible", "spots": spots}
    (base / "hide_spots.json").write_text(json.dumps(spots, indent=1))
    (out / "interact.json").write_text(json.dumps(report, indent=1))
    # picture: each spot as a magenta cube from the centre eye and from the revealing eye
    tiles = []
    for s in spots:
        p = torch.tensor(s["position_m"], device=DEV)
        g = torch.linspace(-half, half, 9, device=DEV)
        cube = torch.stack(torch.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3) + p
        Pc = {k: v for k, v in P.items()}
        nq = len(cube)
        add = {"means": cube, "scales": torch.full((nq, 3), float(np.log(half / 8)), device=DEV),
               "quats": torch.tensor([[1.0, 0, 0, 0]], device=DEV).repeat(nq, 1), "opacities": torch.full((nq,), 6.0, device=DEV),
               "sh0": ((torch.tensor([1.0, 0.0, 1.0], device=DEV) - 0.5) / gslib.C0)[None, None].repeat(nq, 1, 1),
               "shN": torch.zeros(nq, P["shN"].shape[1], 3, device=DEV)}
        Pc = {k: torch.cat([P[k], add[k]], 0) for k in P}
        e2 = [c[0] + s["eye_move_to_reveal_m"] * (-1 if "left" in s["direction"] else 1), c[1], c[2]] if s["type"] == "lateral" \
            else [c[0], c[1] + s["eye_move_to_reveal_m"], c[2]]
        row = []
        for e, lab in ((c, "centre"), (e2, f"revealed: {s['direction']} {s['eye_move_to_reveal_m']} m")):
            w2c, K, _, _ = demo.camera(dv, e)
            with torch.no_grad():
                im, _, _ = gslib.render(Pc, torch.from_numpy(w2c).to(DEV), torch.from_numpy(K).to(DEV), W, H)
            im = cv2.cvtColor((im.clamp(0, 1) * 255).byte().cpu().numpy(), cv2.COLOR_RGB2BGR)
            cv2.putText(im, f"{s['type']} spot behind {s['occluder']}: {lab}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            row.append(cv2.resize(im, None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA))
        tiles.append(np.concatenate(row, 1))
    if tiles:
        cv2.imwrite(str(out / "hide_spots.jpg"), np.concatenate(tiles, 0), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(json.dumps(report, indent=1)[:6000])


if __name__ == "__main__":
    main()
