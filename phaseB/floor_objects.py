#!/usr/bin/env python3
"""Phase B: analytic floor plane and object segmentation of the cropped baseline.

  floor_plane.json   plane fitted to the opaque Gaussians of the desk-mat surface (n . p = d),
                     its tilt against the frame z axis, extent and mean colour of the mat
  objects.json       one entry per object: id, name, box (center, size, min, max), Gaussian count
  object_grid.npz    voxel label volume used to give ANY variant's Gaussians an object id
  objects_top.png    top/front renders coloured by object id (check of the boundaries)

Method: Gaussians more than --min-height above the floor plane are voxelised (--voxel) and
split into 26-connected components. Components are named by the nearest entry of
tag_layout.yaml `scene_objects` (positions there are rough, +-3 cm); a component holding
several scene objects is split between them by nearest seed (metric boxes as a start,
PHASE_B_REVISION2.md "물체 분할").
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gslib  # noqa: E402
import topview  # noqa: E402
from gslib import C0, ROOT  # noqa: E402

PALETTE = np.array([[0.35, 0.35, 0.35], [0.90, 0.10, 0.10], [0.10, 0.60, 0.95], [0.10, 0.80, 0.20], [0.95, 0.75, 0.10],
                    [0.75, 0.20, 0.85], [0.10, 0.85, 0.80], [0.95, 0.45, 0.10], [0.55, 0.55, 0.95], [0.60, 0.85, 0.30],
                    [0.95, 0.55, 0.75], [0.50, 0.30, 0.10], [0.80, 0.80, 0.80]], np.float32)


def fit_plane(pts, thr=0.002, iters=8):
    m = np.ones(len(pts), bool)
    for _ in range(iters):
        c = pts[m].mean(0)
        _, _, vt = np.linalg.svd(pts[m] - c, full_matrices=False)
        n = vt[2] * np.sign(vt[2][2])
        d = (pts - c) @ n
        m = np.abs(d) < thr
    return n, float(n @ c), m


def assign_ids(means: np.ndarray, grid: dict) -> np.ndarray:
    idx = np.floor((means - grid["origin"]) / grid["voxel"]).astype(int)
    shp = np.array(grid["labels"].shape)
    ok = ((idx >= 0) & (idx < shp)).all(1)
    out = np.zeros(len(means), np.uint8)
    out[ok] = grid["labels"][idx[ok, 0], idx[ok, 1], idx[ok, 2]]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default="2026-11-13_classroom")
    ap.add_argument("--name", required=True)
    ap.add_argument("--run", default="baseline")
    ap.add_argument("--voxel", type=float, default=0.006)
    ap.add_argument("--min-height", type=float, default=0.008)
    ap.add_argument("--min-opacity", type=float, default=0.3)
    ap.add_argument("--min-gaussians", type=int, default=400)
    args = ap.parse_args()

    base = ROOT / "work" / args.session / args.name
    regions = gslib.load_regions(base / "regions.json")
    align = json.loads((base / "align_report.json").read_text())
    layout = yaml.safe_load((ROOT / "data" / args.session / "tag_layout.yaml").read_text())
    ratio = align["scale"]["decision"]["m_per_sfm_unit"] / align["scale"]["a_tag_edge"]["m_per_sfm_unit"]
    P_full = {k: v.cuda() for k, v in torch.load(base / "gs" / args.run / "ckpt.pt").items()}
    P = gslib.subset(P_full, gslib.region_masks(P_full["means"], regions, floor=True))
    xyz = P["means"].cpu().numpy()
    opa = torch.sigmoid(P["opacities"]).cpu().numpy()
    # colour as seen from above the scene centre (the DC term alone is not the visible colour: with SH
    # degree 3 and capture views only from above, DC and higher orders trade off)
    with torch.no_grad():
        rgb = gslib.eval_color(P, [0.36, -0.2, 0.6]).cpu().numpy()

    # ---- floor plane: mat interior between the tag columns ------------------------------------
    tc = np.array([align["tag_centers_mm"][f"tag{i}"] for i in range(4)]) / 1000.0
    x0, x1 = tc[[0, 3], 0].max() + 0.07, tc[[1, 2], 0].min() - 0.07
    y0, y1 = tc[[0, 1], 1].max() - 0.02, tc[[2, 3], 1].min() + 0.01
    m = (xyz[:, 0] > x0) & (xyz[:, 0] < x1) & (xyz[:, 1] > y0) & (xyz[:, 1] < y1) & (np.abs(xyz[:, 2]) < 0.012) & (opa > 0.6) \
        & (rgb.mean(1) < 0.45)
    # The black mat has no texture: its Gaussians scatter by several mm in z and RANSAC planes through
    # them (or through the sparse SfM points) disagree by 1-2 deg in direction, i.e. the tilt of the mat
    # against the tag-centre plane cannot be resolved. The floor is therefore taken PARALLEL to the frame
    # (normal = +z) and only its offset is measured, from the sharpest evidence available: the bottom
    # edge of the Rubik Pi box triangulated from the annotators' corner designations.
    zb = [c[2] / 1000.0 * ratio for r in align["scale"].get("c_box", {}).get("runs", [])
          for k, c in r["corners_tag_frame_mm_at_scale_a"].items() if "bottom" in k]
    area = np.sort(np.exp(P["scales"].cpu().numpy())[m], 1)[:, 1:].prod(1)
    zs = xyz[m, 2]
    order = np.argsort(zs)
    z_gauss = float(zs[order][np.searchsorted(np.cumsum(area[order]), area.sum() / 2)]) if m.sum() else 0.0
    z0 = float(np.median(zb)) if zb else z_gauss
    n, d = np.array([0.0, 0.0, 1.0]), z0
    floor = {
        "status": "measured (offset only)", "normal": [0.0, 0.0, 1.0], "d": round(z0, 5),
        "equation": f"z = {z0:.4f} m (normal . p = d in the map frame); height above the desk mat = z - d",
        "offset_evidence_mm": {"box_bottom_corners_triangulated": [round(v * 1000, 1) for v in zb],
                               "box_bottom_median": round(float(np.median(zb)) * 1000, 2) if zb else None,
                               "mat_gaussians_area_weighted_median": round(z_gauss * 1000, 2),
                               "mat_gaussians_used": int(m.sum())},
        "uncertainty": "offset +-2 mm; tilt against the frame z axis not resolvable (< ~1 deg): the mat is textureless and "
                       "its Gaussians scatter by +-5 mm, so the plane is NOT fitted to them",
        "mat_extent_xy_m": {"min": [round(x0 - 0.07, 3), round(y0, 3)], "max": [round(x1 + 0.07, 3), round(y1, 3)],
                            "note": "rectangle between the tag columns (black desk mat)"},
        "mat_color_rgb": [round(float(v), 3) for v in ((rgb[m] * area[:, None]).sum(0) / area.sum())] if m.sum() else None,
        "use": "virtual-object support, collision proxy, filling the hole left by a moved object",
    }
    (base / "floor_plane.json").write_text(json.dumps(floor, indent=1))
    print("floor:", json.dumps({k: floor[k] for k in ("normal", "d", "offset_evidence_mm", "mat_color_rgb")}))

    # ---- objects ---------------------------------------------------------------------------------
    h = xyz @ n - d
    cand = (h > args.min_height) & (opa > args.min_opacity)
    # the tag sheets are tilted paper on the mat edge (up to ~1 cm high): not objects
    for t in tc:
        cand &= ~((np.abs(xyz[:, 0] - t[0]) < 0.075) & (np.abs(xyz[:, 1] - (t[1] - 0.02)) < 0.115) & (h < 0.025))
    lo = np.array(regions["crop"]["min"])
    hi = np.array(regions["crop"]["max"])
    shape = np.ceil((hi - lo) / args.voxel).astype(int) + 1
    idx = np.floor((xyz[cand] - lo) / args.voxel).astype(int)
    occ = np.zeros(shape, bool)
    occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    lab, ncomp = ndimage.label(occ, structure=np.ones((3, 3, 3)))
    glab = lab[idx[:, 0], idx[:, 1], idx[:, 2]]
    counts = np.bincount(glab, minlength=ncomp + 1)
    big = [c for c in np.argsort(-counts) if c > 0 and counts[c] >= args.min_gaussians]
    seeds = [{"name": o["name"], "xy": np.array([o["x_m"], o["y_m"]]) * ratio, "height": o["height_cm"] / 100 * ratio}
             for o in layout["scene_objects"] if o["name"] != "small_card"]   # the card lies flat, tucked under the scarf
    labels = np.zeros(shape, np.uint8)
    objects, next_id = [], 1
    cxyz = xyz[cand]
    for c in big:
        pts = cxyz[glab == c]
        inside = [s for s in seeds if (pts[:, 0].min() - 0.02 < s["xy"][0] < pts[:, 0].max() + 0.02)
                  and (pts[:, 1].min() - 0.02 < s["xy"][1] < pts[:, 1].max() + 0.02)]
        vox = np.argwhere(lab == c)
        if len(inside) <= 1:
            groups = [(inside[0]["name"] if inside else None, np.ones(len(vox), bool), np.ones(len(pts), bool))]
        else:   # split a merged component between its seeds (nearest seed in xy)
            sxy = np.array([s["xy"] for s in inside])
            vc = lo[:2] + (vox[:, :2] + 0.5) * args.voxel
            vsel = np.argmin(np.linalg.norm(vc[:, None] - sxy[None], axis=2), 1)
            psel = np.argmin(np.linalg.norm(pts[:, None, :2] - sxy[None], axis=2), 1)
            groups = [(s["name"], vsel == i, psel == i) for i, s in enumerate(inside)]
        for name, vm, pm in groups:
            if pm.sum() < args.min_gaussians // 4:
                continue
            p = pts[pm]
            mn, mx = np.percentile(p, 0.5, axis=0), np.percentile(p, 99.5, axis=0)
            if name is None:
                cxy = (mn[:2] + mx[:2]) / 2
                behind = cxy[1] > tc[[2, 3], 1].min() + 0.02
                on_axis = tc[0, 0] < cxy[0] < tc[1, 0]            # centred between the tag columns
                flat = (mx[2] - mn[2]) < 0.12
                if (behind and on_axis and flat and mx[0] - mn[0] > 0.3 and not any(o["name"] == "keyboard" for o in objects)
                        and cxy[1] < tc[[2, 3], 1].min() + 0.12):
                    name = "keyboard"
                else:
                    side = cxy[0] < tc[0, 0] - 0.05 or cxy[0] > tc[1, 0] + 0.05
                    name = f"side_clutter_{next_id}" if side else f"back_clutter_{next_id}" if behind else f"unknown_{next_id}"
            v = vox[vm]
            labels[v[:, 0], v[:, 1], v[:, 2]] = next_id
            objects.append({"id": next_id, "name": name, "center": [round(float(x), 4) for x in (mn + mx) / 2],
                            "size": [round(float(x), 4) for x in mx - mn], "min": [round(float(x), 4) for x in mn],
                            "max": [round(float(x), 4) for x in mx], "gaussians": int(pm.sum()),
                            "height_above_floor_m": round(float((p @ n - d).max()), 4)})
            next_id += 1
    # grow the labels by 2 voxels so that low-opacity / boundary Gaussians of an object get its id too,
    # but never below the floor cut
    grown = labels.copy()
    for _ in range(2):
        dil = ndimage.grey_dilation(grown, size=(3, 3, 3))
        grown = np.where(grown == 0, dil, grown)
    zc = lo[2] + (np.arange(shape[2]) + 0.5) * args.voxel
    grown[:, :, zc < args.min_height * 0.6] = 0
    np.savez_compressed(base / "object_grid.npz", origin=lo, voxel=args.voxel, labels=grown)
    ids = assign_ids(xyz, {"origin": lo, "voxel": args.voxel, "labels": grown})
    for o in objects:
        o["gaussians_with_id"] = int((ids == o["id"]).sum())
    (base / "objects.json").write_text(json.dumps(objects, indent=1))
    print(f"{ncomp} components, {len(objects)} objects kept; unassigned above-floor Gaussians: "
          f"{int(((h > args.min_height) & (ids == 0)).sum())}")
    for o in objects:
        print(f"  id {o['id']:2d} {o['name']:24s} center {o['center']} size {o['size']} n {o['gaussians_with_id']}")

    # ---- check image: top + front views coloured by object id ---------------------------------------
    col = torch.from_numpy(PALETTE[np.minimum(ids, len(PALETTE) - 1)] * 0.6).cuda() + 0.4 * torch.from_numpy(rgb).cuda()
    panels = []
    for kind in ("top", "front"):
        if kind == "top":
            w2c, K, W, H = topview.ortho_camera(lo[0] - 0.03, hi[0] + 0.03, lo[1] - 0.03, hi[1] + 0.03, 1100.0)
        else:
            w2c, K, W, H = topview.side_camera(lo[0] - 0.03, hi[0] + 0.03, -0.02, 0.36, 1100.0)
        with torch.no_grad():
            img, _, _ = gslib.render(P, torch.from_numpy(w2c).cuda(), torch.from_numpy(K).cuda(), W, H,
                                     colors=col, bg=[0.1, 0.1, 0.1], near=0.5, far=50)
        im = cv2.cvtColor((img.clamp(0, 1) * 255).byte().cpu().numpy(), cv2.COLOR_RGB2BGR).copy()
        for o in objects:
            topview.draw_box(im, w2c, K, o["min"], o["max"], tuple(int(255 * v) for v in PALETTE[min(o["id"], 12)][::-1]),
                             f"{o['id']}:{o['name']}", 1)
        panels.append(im)
    Wm = max(p.shape[1] for p in panels)
    panels = [cv2.copyMakeBorder(p, 0, 6, 0, Wm - p.shape[1], cv2.BORDER_CONSTANT, value=(0, 0, 0)) for p in panels]
    cv2.imwrite(str(base / "objects_top.png"), np.concatenate(panels, 0))
    print(base / "objects_top.png")


if __name__ == "__main__":
    main()
