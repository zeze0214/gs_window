#!/usr/bin/env python3
"""Phase B: depth quality of the map (PHASE_B_REVISION2.md "depth 품질").

1. Rendered depth vs the D455 depth aligned to colour (valid pixels only) on real frames:
   error statistics on object surfaces (pixels whose map point is above the floor plane and
   inside the crop box). The sensor depth is undistorted to the pinhole camera first. Because
   the sensor and the map disagree in scale (see align_report.json), statistics are given
   raw and after removing the median ratio.
2. Floaters seen from the eye volume: opaque Gaussians above the floor are voxelised and
   split into connected components; a component that is small, detached from every object
   and from the floor is a candidate. For each candidate the window renders (eyes sampled
   in eye_volume_max) are compared with and without it: the number of pixels whose depth
   changes by more than 2 cm tells how visible the floating piece is.

Outputs: out/<session>/depth_quality.json, out/<session>/depth_compare.jpg, out/<session>/floaters.jpg
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo  # noqa: E402
import gslib  # noqa: E402
from gslib import ROOT  # noqa: E402

DEV = "cuda"


@torch.no_grad()
def render_depth(P, w2c, K, W, H):
    """Returns (rgb, expected depth along z normalised by alpha, alpha)."""
    out, alpha, _ = gslib.render(P, w2c, K, W, H, render_mode="RGB+ED")
    return out[..., :3], out[..., 3], alpha


def colorize(d, lo, hi):
    x = np.clip((d - lo) / (hi - lo), 0, 1)
    im = cv2.applyColorMap((255 - x * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    im[~np.isfinite(d) | (d <= 0)] = 0
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default="2026-11-13_classroom")
    ap.add_argument("--name", required=True)
    ap.add_argument("--run", default="baseline")
    ap.add_argument("--take", default="take01")
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--voxel", type=float, default=0.006)
    args = ap.parse_args()

    sess = ROOT / "work" / args.session
    base = sess / args.name
    out = ROOT / "out" / args.session
    out.mkdir(parents=True, exist_ok=True)
    regions = gslib.load_regions(base / "regions.json")
    floor = json.loads((base / "floor_plane.json").read_text())
    n_f, d_f = torch.tensor(floor["normal"], device=DEV), floor["d"]
    dv = demo.load(base)
    P_full = {k: v.to(DEV) for k, v in torch.load(base / "gs" / args.run / "ckpt.pt").items()}
    keep = gslib.region_masks(P_full["means"], regions, floor=True)
    P = gslib.subset(P_full, keep)

    # ---- 1. rendered vs sensor depth ---------------------------------------------------------------
    poses = json.loads((base / f"eval_{args.take}" / "poses.json").read_text())
    K = np.array(poses["K"], np.float32)
    W, H = poses["W"], poses["H"]
    cp = poses["camera_distorted"]["params"]
    Kc = np.array([[cp[0], 0, cp[2]], [0, cp[1], cp[3]], [0, 0, 1]])
    m1, m2 = cv2.initUndistortRectifyMap(Kc, np.array(cp[4:8]), None, K, (W, H), cv2.CV_32FC1)
    ds = json.loads((sess / args.take / "selection.json").read_text())["depth_scale_m"]
    names = sorted(poses["frames"])[:: args.stride]
    lo = torch.tensor(regions["crop"]["min"], device=DEV)
    hi = torch.tensor(regions["crop"]["max"], device=DEV)
    Kt = torch.from_numpy(K).to(DEV)
    ys, xs = torch.meshgrid(torch.arange(H, device=DEV) + 0.5, torch.arange(W, device=DEV) + 0.5, indexing="ij")
    rays = torch.stack([(xs - K[0, 2]) / K[0, 0], (ys - K[1, 2]) / K[1, 1], torch.ones_like(xs)], -1)
    ratios, errs, per_frame, example = [], [], [], None
    objects = json.loads((base / "objects.json").read_text())
    og = np.load(base / "object_grid.npz")
    g_lab = torch.from_numpy(og["labels"]).to(DEV)
    g_org = torch.from_numpy(og["origin"]).float().to(DEV)
    g_vox = float(og["voxel"])
    g_shape = torch.tensor(og["labels"].shape, device=DEV)
    obj_ratio = {o["id"]: [] for o in objects}
    for name in names:
        raw = cv2.imread(str(sess / args.take / "depth_aligned" / name), cv2.IMREAD_UNCHANGED)
        if raw is None:
            continue
        raw = raw.astype(np.float32)
        raw[raw == 65535] = 0
        sd = cv2.remap(raw, m1, m2, cv2.INTER_NEAREST) * ds
        # reject sensor pixels on depth edges (mixed pixels)
        edge = cv2.morphologyEx(sd, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)) > 0.02
        sdt = torch.from_numpy(sd).to(DEV)
        w2c = torch.tensor(poses["frames"][name]["w2c"], dtype=torch.float32, device=DEV)
        rgb, rd, alpha = render_depth(P, w2c, Kt, W, H)
        pc = rays * rd[..., None]
        pw = (pc - w2c[:3, 3]) @ w2c[:3, :3]                      # camera -> map
        height = pw @ n_f - d_f
        obj = (alpha > 0.95) & (height > 0.008) & ((pw >= lo) & (pw <= hi)).all(-1)
        valid = obj & (sdt > 0.15) & ~torch.from_numpy(edge).to(DEV)
        if valid.sum() < 500:
            continue
        r = (sdt[valid] / rd[valid]).cpu().numpy()
        gi = torch.floor((pw[valid] - g_org) / g_vox).long()
        inb = ((gi >= 0) & (gi < g_shape)).all(-1)
        lab = torch.zeros(len(gi), dtype=torch.long, device=DEV)
        lab[inb] = g_lab[gi[inb, 0], gi[inb, 1], gi[inb, 2]].long()
        lab = lab.cpu().numpy()
        for oid in obj_ratio:
            if (lab == oid).any():
                obj_ratio[oid].append(r[lab == oid])
        ratios.append(r)
        errs.append(((rd[valid] - sdt[valid])).cpu().numpy())
        per_frame.append({"frame": name, "pixels": int(valid.sum()), "median_ratio_sensor_over_map": round(float(np.median(r)), 4)})
        if example is None and valid.sum() > 30000:
            example = (name, rgb.clamp(0, 1).cpu().numpy(), rd.cpu().numpy() * (alpha > 0.5).cpu().numpy(), sd, valid.cpu().numpy())
    r = np.concatenate(ratios)
    e = np.concatenate(errs)
    med = float(np.median(r))
    # relative error after removing the global scale disagreement: (map - sensor / med) / map = 1 - r / med
    e_corr = 1.0 - r / med
    q = lambda a, p: round(float(np.percentile(a, p)), 5)
    depth = {
        "frames": len(per_frame), "pixels": int(len(r)), "take": args.take,
        "region": "object surfaces: map point above the floor plane by > 8 mm, inside the crop box, alpha > 0.95, "
                  "sensor depth valid and not on a depth edge",
        "sensor_over_map_ratio": {"median": round(med, 4), "p10": q(r, 10), "p90": q(r, 90),
                                  "note": "same scale disagreement as in align_report.json (the sensor reads shorter)"},
        "raw_error_m (map - sensor)": {"median": q(e, 50), "mean_abs": round(float(np.abs(e).mean()), 5),
                                        "p10": q(e, 10), "p90": q(e, 90)},
        "relative_error_after_removing_median_ratio": {
            "median_abs_pct": round(float(np.median(np.abs(e_corr)) * 100), 3),
            "p90_abs_pct": round(float(np.percentile(np.abs(e_corr), 90) * 100), 3),
            "p99_abs_pct": round(float(np.percentile(np.abs(e_corr), 99) * 100), 3),
            "at_0.5m_median_abs_mm": round(float(np.median(np.abs(e_corr)) * 500), 2)},
        "per_frame": per_frame,
    }
    per_obj = []
    for o in objects:
        if not obj_ratio[o["id"]]:
            continue
        ro = np.concatenate(obj_ratio[o["id"]])
        rel = 1.0 - ro / med
        per_obj.append({"id": o["id"], "name": o["name"], "pixels": int(len(ro)),
                        "sensor_over_map_median": round(float(np.median(ro)), 4),
                        "abs_rel_error_pct_median": round(float(np.median(np.abs(rel)) * 100), 2),
                        "abs_rel_error_pct_p90": round(float(np.percentile(np.abs(rel), 90) * 100), 2),
                        "abs_error_mm_at_0.5m_median": round(float(np.median(np.abs(rel)) * 500), 1),
                        "frac_within_1cm_at_0.5m": round(float((np.abs(rel) < 0.02).mean()), 3)})
    depth["per_object"] = per_obj
    if example:
        name, rgb, rd, sd, valid = example
        lo_d, hi_d = np.percentile(rd[rd > 0], 2), np.percentile(rd[rd > 0], 98)
        diff = np.abs(rd - sd / med)
        diff[~valid] = 0
        tile = np.concatenate([cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR), colorize(rd, lo_d, hi_d),
                               colorize(sd / med, lo_d, hi_d),
                               cv2.applyColorMap(np.clip(diff / 0.03 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)], 1)
        cv2.putText(tile, f"{name}: render | rendered depth | sensor depth (scaled) | abs diff on objects (0-3 cm)", (12, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imwrite(str(out / "depth_compare.jpg"), cv2.resize(tile, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])

    # ---- 2. floaters ------------------------------------------------------------------------------------
    xyz = P["means"]
    opa = torch.sigmoid(P["opacities"])
    height = xyz @ n_f - d_f
    cand = ((height > 0.010) & (opa > 0.1)).cpu().numpy()
    X = xyz.cpu().numpy()
    lo_n = np.array(regions["crop"]["min"])
    shape = np.ceil((np.array(regions["crop"]["max"]) - lo_n) / args.voxel).astype(int) + 1
    idx = np.floor((X[cand] - lo_n) / args.voxel).astype(int)
    occ = np.zeros(shape, bool)
    occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    lab, ncomp = ndimage.label(occ, structure=np.ones((3, 3, 3)))
    glab = np.zeros(len(X), int)
    glab[cand] = lab[idx[:, 0], idx[:, 1], idx[:, 2]]
    counts = np.bincount(glab, minlength=ncomp + 1)
    hnp = height.cpu().numpy()
    eyes = demo.sample_eyes(dv, "eye_volume_max", 24, seed=3)
    cams = [demo.camera(dv, e) for e in eyes]
    floaters = []
    small = [c for c in range(1, ncomp + 1) if 3 <= counts[c] < 400]
    # a floating piece does not touch the floor: its lowest Gaussian is well above the plane
    small = [c for c in small if hnp[glab == c].min() > 0.02]
    base_depth = []
    for w2c, K_, W_, H_ in cams:
        _, rd, a = render_depth(P, torch.from_numpy(w2c).to(DEV), torch.from_numpy(K_).to(DEV), W_, H_)
        base_depth.append((rd, a))
    glab_t = torch.from_numpy(glab).to(DEV)
    for c in sorted(small, key=lambda c: -counts[c])[:60]:
        Pm = gslib.subset(P, glab_t != c)
        changed, worst = 0, 0
        for (w2c, K_, W_, H_), (rd0, a0) in zip(cams, base_depth):
            _, rd1, a1 = render_depth(Pm, torch.from_numpy(w2c).to(DEV), torch.from_numpy(K_).to(DEV), W_, H_)
            ch = int((((rd1 - rd0).abs() > 0.02) & (a0 > 0.5)).sum())
            changed += ch
            worst = max(worst, ch)
        pts = X[glab == c]
        if worst >= 30:
            floaters.append({"component": int(c), "gaussians": int(counts[c]), "center_m": [round(float(v), 3) for v in pts.mean(0)],
                             "extent_mm": [round(float(v) * 1000, 1) for v in (pts.max(0) - pts.min(0))],
                             "height_above_floor_m": round(float(hnp[glab == c].min()), 3),
                             "mean_opacity": round(float(opa[glab_t == c].mean()), 2),
                             "pixels_changed_worst_view": worst, "pixels_changed_mean_view": round(changed / len(cams), 1)})
    floaters.sort(key=lambda f: -f["pixels_changed_worst_view"])
    ids = [f["component"] for f in floaters]
    np.save(base / "floater_mask.npy", np.isin(glab, ids))
    # picture: the view where the worst floater is most visible, with the floaters painted red
    if floaters:
        mark = torch.from_numpy(np.isin(glab, ids)).to(DEV)
        col = (0.5 + gslib.C0 * P["sh0"][:, 0]).clamp(0, 1)
        col = torch.where(mark[:, None], torch.tensor([1.0, 0.0, 0.0], device=DEV), col)
        tiles = []
        for w2c, K_, W_, H_ in cams[:3]:
            with torch.no_grad():
                im, _, _ = gslib.render(P, torch.from_numpy(w2c).to(DEV), torch.from_numpy(K_).to(DEV), W_, H_, colors=col)
            tiles.append(cv2.cvtColor((im.clamp(0, 1) * 255).byte().cpu().numpy(), cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(out / "floaters.jpg"), cv2.resize(np.concatenate(tiles, 1), None, fx=0.5, fy=0.5), [cv2.IMWRITE_JPEG_QUALITY, 88])
    result = {"depth_vs_sensor": depth,
              "floaters": {"method": "connected components (6 mm voxels) of Gaussians with opacity > 0.1 more than 10 mm above the floor; "
                                     "kept if < 400 Gaussians, lowest point > 20 mm above the floor, and removing the component changes "
                                     "the window depth map by > 2 cm on >= 30 pixels in some eye_volume_max view",
                           "components_total": int(ncomp), "small_detached_candidates": len(small),
                           "visible_floaters": len(floaters), "gaussians_in_floaters": int(np.isin(glab, ids).sum()),
                           "eyes_tested": len(cams), "list": floaters[:25]}}
    (out / "depth_quality.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in depth.items() if k not in ("per_frame", "per_object")}, indent=1))
    for o in depth["per_object"]:
        print("  ", o)
    print(json.dumps({k: v for k, v in result["floaters"].items() if k != "list"}, indent=1))
    for f in floaters[:8]:
        print("  ", f)


if __name__ == "__main__":
    main()
