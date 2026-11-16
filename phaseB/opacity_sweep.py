#!/usr/bin/env python3
"""Phase B experiment: opacity-threshold pruning of the cropped baseline.

Gaussians with opacity <= t are deleted for each threshold t (default 0.1 .. 0.5). For every
threshold the script reports the remaining count, the quality on the real evaluation frames
(same frames and mask as variants.py), the window-view PSNR against the unpruned baseline,
the overdraw at the demo views and the file size, each without and with a short fine-tune
(background outside the crop frozen).

Outputs: out/<session>/opacity_sweep.json, opacity_sweep.md, variants/opa_t<NN>[_ft].ply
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
from gslib import ROOT  # noqa: E402
from variants import DEV, evaluate, finetune, overdraw, ply_bytes  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default="2026-11-13_classroom")
    ap.add_argument("--name", required=True)
    ap.add_argument("--run", default="baseline")
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.4, 0.5])
    ap.add_argument("--ft-steps", type=int, default=3000)
    ap.add_argument("--eval-take", default="take01")
    ap.add_argument("--window-eyes", type=int, default=40)
    args = ap.parse_args()
    torch.manual_seed(0)
    base = ROOT / "work" / args.session / args.name
    out = ROOT / "out" / args.session
    regions = gslib.load_regions(base / "regions.json")
    dv = demo.load(base)
    P_full = {k: v.to(DEV) for k, v in torch.load(base / "gs" / args.run / "ckpt.pt").items()}
    keep = gslib.region_masks(P_full["means"], regions, floor=True)
    P0, P_bg = gslib.subset(P_full, keep), gslib.subset(P_full, ~keep)
    N0 = int(keep.sum())
    opa = torch.sigmoid(P0["opacities"])
    k_sh = P0["shN"].shape[1] + 1

    # ---- data (same as variants.py) -------------------------------------------------------------
    S = gslib.load_colmap_scene(base / "dense")
    cam02 = -np.einsum("nji,nj->ni", S["w2c"][:, :3, :3], S["w2c"][:, :3, 3])
    scene_scale = float(np.linalg.norm(cam02 - cam02.mean(0), axis=1).max()) * 1.1
    idx = np.arange(len(S["names"]))
    train_idx = np.setdiff1d(idx, idx[::8])
    tt = lambda a: torch.from_numpy(a).to(DEV)
    train = {"w2c": tt(S["w2c"][train_idx]), "K": tt(S["K"][train_idx]), "images": tt(S["images"][train_idx]), "W": S["W"], "H": S["H"]}
    ev_dir = base / f"eval_{args.eval_take}"
    poses = json.loads((ev_dir / "poses.json").read_text())
    names = sorted(poses["frames"])
    ctr = np.array([poses["frames"][n]["center"] for n in names])
    sel = np.where(demo.in_volume_extruded(dv, "eye_volume_max", ctr))[0]
    seat = demo.in_volume_extruded(dv, "eye_volume_seated", ctr)[sel]
    w2c = np.array([poses["frames"][names[i]]["w2c"] for i in sel], np.float32)
    Kev = np.repeat(np.array(poses["K"], np.float32)[None], len(sel), 0)
    imgs = np.stack([cv2.cvtColor(cv2.imread(str(ev_dir / "images" / names[i])), cv2.COLOR_BGR2RGB) for i in sel])
    ev = {"w2c": tt(w2c), "K": tt(Kev), "images": tt(imgs), "W": poses["W"], "H": poses["H"]}
    with torch.no_grad():
        masks = [gslib.render(P0, ev["w2c"][i], ev["K"][i], ev["W"], ev["H"])[1] > 0.99 for i in range(len(sel))]
    eyes = demo.sample_eyes(dv, "eye_volume_max", args.window_eyes, seed=11)
    lo_s, hi_s = demo.volume(dv, "eye_volume_seated")
    eye_seat = eyes[:, 1] <= hi_s[1] + 1e-9
    cams = []
    for e in eyes:
        w, K, W, H = demo.camera(dv, e)
        cams.append((tt(w), tt(K), W, H))
    with torch.no_grad():
        ref = [gslib.render(P0, *c)[0].clamp(0, 1) for c in cams]
    canon = demo.sample_eyes(dv, "eye_volume_max", 0)

    def measure(P, name):
        ps, ss = evaluate(P, ev, masks)
        wp = []
        with torch.no_grad():
            for c, g in zip(cams, ref):
                wp.append(min(gslib.psnr_ssim(gslib.render(P, *c)[0].clamp(0, 1), g)[0], 60.0))
        wp = np.array(wp)
        n = int(P["means"].shape[0])
        od = overdraw(P, dv, canon)
        gslib.save_ply(out / "variants" / f"{name}.ply", P)
        return {"gaussians": n, "kept_pct": round(100.0 * n / N0, 1),
                "psnr": round(float(ps.mean()), 2), "ssim": round(float(ss.mean()), 4),
                "psnr_seated_band": round(float(ps[seat].mean()), 2), "psnr_above_seated": round(float(ps[~seat].mean()), 2),
                "window_psnr_vs_baseline": round(float(wp.mean()), 2), "window_psnr_seated_eyes": round(float(wp[eye_seat].mean()), 2),
                "window_psnr_standing_eyes": round(float(wp[~eye_seat].mean()), 2), "window_psnr_worst_eye": round(float(wp.min()), 2),
                "quads_per_pixel_sqrt8": od["quads_per_pixel_sqrt8"], "ply_mb_fp32": round(ply_bytes(n, k_sh) / 1e6, 1),
                "fp16_mb": round(ply_bytes(n, k_sh, fp16=True) / 1e6, 1)}

    rows = [{"threshold": None, "label": "baseline (cropped)", **measure(P0, "baseline")}]
    print(rows[0], flush=True)
    for t in args.thresholds:
        tag = f"opa_t{int(round(t * 100)):02d}"
        Pp = gslib.subset(P0, opa > t)
        r = {"threshold": t, "label": f"opacity <= {t} removed", **measure(Pp, tag)}
        Pf = finetune(Pp, P_bg, train, args.ft_steps, scene_scale)
        r["finetuned"] = measure(Pf, tag + "_ft")
        rows.append(r)
        print(r, flush=True)
    res = {"model": args.name, "crop": regions["crop"], "baseline_gaussians": N0, "eval_frames": int(len(sel)),
           "seated_band_frames": int(seat.sum()), "window_eyes": int(len(eyes)), "finetune_steps": args.ft_steps,
           "note": "real-frame PSNR/SSIM inside the mask where the cropped baseline has alpha > 0.99; window PSNR = against the "
                   "unpruned baseline rendered from the same eye (60 dB cap)", "rows": rows}
    (out / "opacity_sweep.json").write_text(json.dumps(res, indent=1))
    md = ["| 제거 기준 | 남은 개수 | 실제 프레임 PSNR / SSIM | fine-tune 후 | 창문 시점 PSNR | fine-tune 후 | quad/px | PLY MB |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        f = r.get("finetuned")
        md.append(f"| {'없음 (기준)' if r['threshold'] is None else 'opacity ≤ ' + str(r['threshold'])} | {r['gaussians']:,} ({r['kept_pct']} %) | "
                  f"{r['psnr']:.2f} / {r['ssim']:.3f} | {f'{f['psnr']:.2f} / {f['ssim']:.3f}' if f else '–'} | "
                  f"{'–' if r['threshold'] is None else r['window_psnr_vs_baseline']} | {f['window_psnr_vs_baseline'] if f else '–'} | "
                  f"{r['quads_per_pixel_sqrt8']} | {r['ply_mb_fp32']} |")
    (out / "opacity_sweep.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
