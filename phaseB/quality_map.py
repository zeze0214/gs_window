#!/usr/bin/env python3
"""Phase B: where on the desk is the map good enough to be included in the scene?

For every real evaluation frame (take01, never trained on) the UNCROPPED baseline is
rendered; each rendered pixel is assigned to the map position it shows (from the rendered
depth), and the colour error against the photo is accumulated per 4 cm cell of the desk
plane (all heights up to --zmax). A second pass counts, per cell, in how many TRAINING
frames (take02) the cell was seen. The result tells how far the crop box can grow before
the reconstruction error rises / the view support drops.

Outputs (out/<session>/):
  quality_map.json   per-cell PSNR, pixel counts, training-view support, summary per band
  quality_map.png    top view with PSNR and support heat maps and the current crop box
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
import topview  # noqa: E402
from gslib import ROOT  # noqa: E402

DEV = "cuda"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default="2026-11-13_classroom")
    ap.add_argument("--name", required=True)
    ap.add_argument("--run", default="baseline")
    ap.add_argument("--take", default="take01")
    ap.add_argument("--extent", type=float, nargs=4, default=[-0.70, 1.50, -0.30, 1.20], metavar=("X0", "X1", "Y0", "Y1"))
    ap.add_argument("--cell", type=float, default=0.04)
    ap.add_argument("--zmax", type=float, default=0.60)
    args = ap.parse_args()
    base = ROOT / "work" / args.session / args.name
    out = ROOT / "out" / args.session
    regions = gslib.load_regions(base / "regions.json")
    P = {k: v.to(DEV) for k, v in torch.load(base / "gs" / args.run / "ckpt.pt").items()}
    x0, x1, y0, y1 = args.extent
    nx, ny = int(round((x1 - x0) / args.cell)), int(round((y1 - y0) / args.cell))
    se = torch.zeros(nx * ny, device=DEV, dtype=torch.float64)
    npx = torch.zeros(nx * ny, device=DEV, dtype=torch.float64)
    nfr = torch.zeros(nx * ny, device=DEV)
    support = torch.zeros(nx * ny, device=DEV)

    def cells_of(w2c, K, W, H):
        with torch.no_grad():
            o, alpha, _ = gslib.render(P, w2c, K, W, H, render_mode="RGB+ED")
        ys, xs = torch.meshgrid(torch.arange(H, device=DEV) + 0.5, torch.arange(W, device=DEV) + 0.5, indexing="ij")
        rays = torch.stack([(xs - K[0, 2]) / K[0, 0], (ys - K[1, 2]) / K[1, 1], torch.ones_like(xs)], -1)
        pw = (rays * o[..., 3:4] - w2c[:3, 3]) @ w2c[:3, :3]
        ix = torch.floor((pw[..., 0] - x0) / args.cell).long()
        iy = torch.floor((pw[..., 1] - y0) / args.cell).long()
        ok = (alpha > 0.9) & (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (pw[..., 2] > -0.05) & (pw[..., 2] < args.zmax)
        return o[..., :3].clamp(0, 1), ok, (iy * nx + ix)

    # ---- error on real frames ----------------------------------------------------------------
    ev = base / f"eval_{args.take}"
    poses = json.loads((ev / "poses.json").read_text())
    K = torch.tensor(poses["K"], dtype=torch.float32, device=DEV)
    W, H = poses["W"], poses["H"]
    for name in sorted(poses["frames"]):
        w2c = torch.tensor(poses["frames"][name]["w2c"], dtype=torch.float32, device=DEV)
        gt = torch.from_numpy(cv2.cvtColor(cv2.imread(str(ev / "images" / name)), cv2.COLOR_BGR2RGB)).to(DEV).float() / 255
        rgb, ok, idx = cells_of(w2c, K, W, H)
        e = ((rgb - gt) ** 2).mean(-1)
        se.index_add_(0, idx[ok], e[ok].double())
        cnt = torch.zeros(nx * ny, device=DEV, dtype=torch.float64).index_add_(0, idx[ok], torch.ones(int(ok.sum()), device=DEV, dtype=torch.float64))
        npx += cnt
        nfr += (cnt >= 150).float()
    # ---- training-view support ------------------------------------------------------------------
    S = gslib.load_colmap_scene(base / "dense", load_images=False)
    for i in range(len(S["names"])):
        _, ok, idx = cells_of(torch.from_numpy(S["w2c"][i]).to(DEV), torch.from_numpy(S["K"][i]).to(DEV), S["W"], S["H"])
        cnt = torch.zeros(nx * ny, device=DEV).index_add_(0, idx[ok], torch.ones(int(ok.sum()), device=DEV))
        support += (cnt >= 150).float()

    psnr = (-10 * torch.log10((se / npx.clamp_min(1)).clamp_min(1e-9))).reshape(ny, nx).cpu().numpy()
    npx_m = npx.reshape(ny, nx).cpu().numpy()
    nfr_m = nfr.reshape(ny, nx).cpu().numpy()
    sup = support.reshape(ny, nx).cpu().numpy()
    valid = nfr_m >= 10                       # the cell must be seen in at least 10 evaluation frames
    psnr[~valid] = np.nan
    xs = x0 + (np.arange(nx) + 0.5) * args.cell
    ys = y0 + (np.arange(ny) + 0.5) * args.cell
    lo, hi = np.array(regions["crop"]["min"]), np.array(regions["crop"]["max"])
    inx = (xs > lo[0]) & (xs < hi[0])
    iny = (ys > lo[1]) & (ys < hi[1])
    in_crop = iny[:, None] & inx[None, :]
    ref = float(np.nanmedian(psnr[in_crop]))

    def band(mask):
        m = mask & valid
        if m.sum() == 0:
            return None
        return {"cells": int(m.sum()), "psnr_median": round(float(np.nanmedian(psnr[m])), 2),
                "psnr_p25": round(float(np.nanpercentile(psnr[m], 25)), 2),
                "train_views_median": int(np.median(sup[m])), "cells_seen_in_eval": int(m.sum()), "cells_total": int(mask.sum())}
    bands = {"inside_current_crop": band(in_crop)}
    step = 0.12
    for k in range(1, 6):
        a, b = (k - 1) * step, k * step
        bands[f"left  x {lo[0] - b:.2f}..{lo[0] - a:.2f}"] = band(iny[:, None] & ((xs > lo[0] - b) & (xs <= lo[0] - a))[None, :])
        bands[f"right x {hi[0] + a:.2f}..{hi[0] + b:.2f}"] = band(iny[:, None] & ((xs >= hi[0] + a) & (xs < hi[0] + b))[None, :])
        bands[f"back  y {hi[1] + a:.2f}..{hi[1] + b:.2f}"] = band(((ys >= hi[1] + a) & (ys < hi[1] + b))[:, None] & inx[None, :])
    result = {"cell_m": args.cell, "extent": args.extent, "eval_take": args.take, "reference_psnr_inside_crop": round(ref, 2),
              "note": "PSNR per desk cell of the uncropped baseline against real take01 photos; a cell counts when it is seen "
                      "(>= 150 px) in >= 10 evaluation frames; train_views = number of take02 frames that see the cell",
              "bands": bands, "x_centers": xs.round(3).tolist(), "y_centers": ys.round(3).tolist(),
              "psnr": np.where(np.isnan(psnr), -1, psnr).round(2).tolist(), "train_views": sup.astype(int).tolist()}
    (out / "quality_map.json").write_text(json.dumps(result))
    for k, v in bands.items():
        print(f"{k:28s} {v}")

    # ---- picture ---------------------------------------------------------------------------------------
    ppm = 500.0
    w2c, Kt, Wt, Ht = topview.ortho_camera(x0, x1, y0, y1, ppm)
    Pz = gslib.subset(P, (P["means"][:, 2] > -0.05) & (P["means"][:, 2] < args.zmax))
    with torch.no_grad():
        img, _, _ = gslib.render(Pz, torch.from_numpy(w2c).to(DEV), torch.from_numpy(Kt).to(DEV), Wt, Ht, bg=[0.2, 0.2, 0.2], near=0.5, far=50)
    top = cv2.cvtColor((img.clamp(0, 1) * 255).byte().cpu().numpy(), cv2.COLOR_RGB2BGR)

    def heat(vals, vmin, vmax, cmap, label):
        v = np.flipud(vals)                                  # image up = +y
        n = np.clip((v - vmin) / (vmax - vmin), 0, 1)
        h = cv2.applyColorMap((n * 255).astype(np.uint8), cmap)
        h = cv2.resize(h, (Wt, Ht), interpolation=cv2.INTER_NEAREST)
        mask = cv2.resize((~np.isnan(v)).astype(np.uint8), (Wt, Ht), interpolation=cv2.INTER_NEAREST).astype(bool)
        o = top.copy()
        o[mask] = (0.35 * top[mask] + 0.65 * h[mask]).astype(np.uint8)
        topview.draw_box(o, w2c, Kt, lo, [hi[0], hi[1], lo[2]], (0, 255, 0), "current crop", 2)
        for gx in np.arange(np.ceil(x0 * 5) / 5, x1, 0.2):
            p = topview.project([[gx, y0, 0]], w2c, Kt)[0]
            cv2.putText(o, f"{gx:.1f}", (int(p[0]) - 10, Ht - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        for gy in np.arange(np.ceil(y0 * 5) / 5, y1, 0.2):
            p = topview.project([[x0, gy, 0]], w2c, Kt)[0]
            cv2.putText(o, f"y={gy:.1f}", (4, int(p[1]) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.putText(o, label, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return o
    a = heat(psnr, ref - 8, ref + 2, cv2.COLORMAP_TURBO, f"PSNR vs real take01 photos per cell (blue = {ref - 8:.0f} dB or worse, red = {ref + 2:.0f} dB; inside-crop median {ref:.1f})")
    s2 = sup.astype(float)
    s2[sup < 1] = np.nan
    b = heat(s2, 0, 300, cv2.COLORMAP_TURBO, "number of take02 training frames that see the cell (blue = few, red = all 300)")
    cv2.imwrite(str(out / "quality_map.png"), np.concatenate([a, b], 0))
    print(out / "quality_map.png")


if __name__ == "__main__":
    main()
