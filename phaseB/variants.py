#!/usr/bin/env python3
"""Phase B: lightweight variants of the baseline model, made by post-processing, and their evaluation.

(PHASE_B_REVISION2.md "학습과 변형", PHASE_B_REVISION3.md A2.)

Scene = baseline Gaussians inside the crop box minus the tag squares (regions.json). Variants:
  opa_<N>        opacity pruning: keep the N most opaque Gaussians
  vv_<N>         viewing-volume pruning: keep the N Gaussians with the largest contribution to
                 window renders from eyes sampled in eye_volume_max (off-axis frustum, screen resolution)
  vvseat_<N>     same, eyes sampled in eye_volume_seated only (for the standing-view comparison)
  vv_<N>_ft      vv_<N> + short fine-tune (background outside the crop frozen)
  sh1_trunc      SH degree 3 -> 1 by truncation;   sh1_ft: truncation + short fine-tune
  sh0_trunc/_ft  the same for SH degree 0 (the stage-C1 renderer starts with degree 0)
  fp16           all attributes rounded to float16 (quality after the round trip; PLY stays fp32)
  vv_<N>_sh1_ft  deploy candidates: viewing-volume pruning + SH1 + fine-tune
  clean          cropped baseline without very transparent / very large Gaussians
  extra runs     e.g. the MCMC-capped training run (--extra mcmc_100k=gs/mcmc_100k/ckpt.pt)

Evaluation set = real take01 frames (registered against the take02 model, never used for
training) whose camera lies in eye_volume_max, split into the seated height band and above.
PSNR / SSIM are computed inside a fixed per-frame mask = pixels the cropped baseline covers
with alpha > 0.99 (the exported scene has no background outside the crop box).

Outputs: out/<session>/variants/*.ply, out/<session>/eval.json, out/<session>/eval.md
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo  # noqa: E402
import gslib  # noqa: E402
from gslib import ROOT  # noqa: E402

DEV = "cuda"


def importance(P, cams):
    """cams: list of (w2c, K, W, H) tensors. Returns (sum, max) over views of the per-Gaussian
    blending weight summed over pixels (sum_pixels T*alpha)."""
    N = P["means"].shape[0]
    s = torch.zeros(N, device=DEV)
    m = torch.zeros(N, device=DEV)
    Pd = {k: v.detach() for k, v in P.items()}
    for w2c, K, W, H in cams:
        col = torch.ones(N, 3, device=DEV, requires_grad=True)
        img, _, _ = gslib.render(Pd, w2c, K, W, H, colors=col)
        img.sum().backward()
        g = col.grad[:, 0]
        s += g
        m = torch.maximum(m, g)
    return s, m


def top_n(score, n):
    keep = torch.zeros_like(score, dtype=torch.bool)
    keep[torch.topk(score, min(n, len(score))).indices] = True
    return keep


def truncate_sh(P, deg):
    Q = dict(P)
    Q["shN"] = P["shN"][:, : (deg + 1) ** 2 - 1].contiguous()
    return Q


def fp16_roundtrip(P):
    return {k: v.half().float() for k, v in P.items()}


def pad_sh(shN, k_total):
    if shN.shape[1] == k_total:
        return shN
    return torch.cat([shN, torch.zeros(shN.shape[0], k_total - shN.shape[1], 3, device=shN.device)], 1)


def finetune(P_scene, P_bg, train, steps, scene_scale, seed=0):
    """Optimise the scene Gaussians only (no densification); the background outside the crop is frozen."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    P = {k: torch.nn.Parameter(v.clone()) for k, v in P_scene.items()}
    lrs = {"means": 1.6e-5 * scene_scale, "scales": 1e-3, "quats": 5e-4, "opacities": 1e-2, "sh0": 1e-3, "shN": 1e-3 / 20}
    opt = torch.optim.Adam([{"params": [P[k]], "lr": lr} for k, lr in lrs.items()], eps=1e-15)
    k_bg = P_bg["shN"].shape[1]
    n = len(train["w2c"])
    for step in range(steps):
        i = int(rng.integers(n))
        full = {k: torch.cat([P[k] if k != "shN" else pad_sh(P[k], k_bg), P_bg[k]], 0) for k in P}
        pred, _, _ = gslib.render(full, train["w2c"][i], train["K"][i], train["W"], train["H"])
        gt = train["images"][i].float() / 255.0
        l1 = (pred - gt).abs().mean()
        ssim = gslib.ssim_map(pred.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]).mean()
        loss = 0.8 * l1 + 0.2 * (1 - ssim)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return {k: v.detach() for k, v in P.items()}


@torch.no_grad()
def evaluate(P, ev, masks):
    """Masked PSNR / SSIM of the scene-only render (black background) against real frames."""
    ps, ss = [], []
    for i in range(len(ev["w2c"])):
        pred, _, _ = gslib.render(P, ev["w2c"][i], ev["K"][i], ev["W"], ev["H"])
        p, s = gslib.psnr_ssim(pred.clamp(0, 1), ev["images"][i].float() / 255.0, masks[i])
        ps.append(p)
        ss.append(s)
    return np.array(ps), np.array(ss)


@torch.no_grad()
def overdraw(P, dv, eyes):
    """Mean number of splat quads covering a pixel at the demo views (instanced-quad renderer model:
    oriented quad of +-k sigma, k = sqrt(8) and sqrt(5)), plus projected size statistics."""
    out = {"quads_per_pixel_sqrt8": [], "quads_per_pixel_sqrt5": [], "visible": [], "sigma_px_p50": [], "sigma_px_p99": []}
    for e in eyes:
        w2c, K, W, H = demo.camera(dv, e)
        _, _, info = gslib.render(P, torch.from_numpy(w2c).to(DEV), torch.from_numpy(K).to(DEV), W, H)
        radii = info["radii"][0]
        vis = (radii > 0).all(-1) if radii.ndim == 2 else radii > 0
        con = info["conics"][0][vis]
        det = (con[:, 0] * con[:, 2] - con[:, 1] ** 2).clamp_min(1e-12)      # det of the inverse 2D covariance
        m2 = info["means2d"][0][vis]
        inside = (m2[:, 0] > 0) & (m2[:, 0] < W) & (m2[:, 1] > 0) & (m2[:, 1] < H)
        area8 = (32.0 / det.sqrt()).clamp_max(W * H)[inside]
        out["quads_per_pixel_sqrt8"].append(float(area8.sum() / (W * H)))
        out["quads_per_pixel_sqrt5"].append(float((area8 * 5 / 8).sum() / (W * H)))
        out["visible"].append(int(inside.sum()))
        # larger 2D sigma = sqrt(largest eigenvalue of the covariance) = 1 / sqrt(smallest eigenvalue of the conic)
        tr = con[:, 0] + con[:, 2]
        lam_min = (tr / 2 - ((tr / 2) ** 2 - det).clamp_min(0).sqrt()).clamp_min(1e-12)
        sig = (1.0 / lam_min.sqrt())[inside]
        if len(sig):
            out["sigma_px_p50"].append(float(sig.median()))
            out["sigma_px_p99"].append(float(torch.quantile(sig, 0.99)))
    return {k: round(float(np.mean(v)), 2) for k, v in out.items()} | {
        "quads_per_pixel_sqrt8_max_view": round(float(np.max(out["quads_per_pixel_sqrt8"])), 2)}


def size_stats(P):
    sig = torch.exp(P["scales"]).max(1).values * 1000.0      # mm
    q = torch.quantile(sig, torch.tensor([0.5, 0.9, 0.99], device=sig.device))
    op = torch.sigmoid(P["opacities"])
    return {"sigma_max_mm_p50": round(float(q[0]), 2), "sigma_max_mm_p90": round(float(q[1]), 2),
            "sigma_max_mm_p99": round(float(q[2]), 2), "sigma_max_mm_max": round(float(sig.max()), 1),
            "n_sigma_gt_50mm": int((sig > 50).sum()), "opacity_lt_0.05": int((op < 0.05).sum()),
            "opacity_p50": round(float(op.median()), 3)}


def ply_bytes(n, k_sh, fp16=False):
    n_attr = 3 + 3 + 3 * k_sh + 1 + 3 + 4       # xyz, (unused normals), SH, opacity, scale, rotation
    return n * (n_attr - (3 if fp16 else 0)) * (2 if fp16 else 4)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default="2026-11-13_classroom")
    ap.add_argument("--name", required=True)
    ap.add_argument("--run", default="baseline")
    ap.add_argument("--targets", type=int, nargs="+", default=[300_000, 200_000, 100_000, 50_000])
    ap.add_argument("--eyes", type=int, default=96, help="eye positions sampled per volume for the importance")
    ap.add_argument("--ft-steps", type=int, default=3000)
    ap.add_argument("--extra", nargs="*", default=[], help="name=relative/ckpt.pt (other training runs to evaluate)")
    ap.add_argument("--eval-take", default="take01")
    args = ap.parse_args()
    t0 = time.time()
    torch.manual_seed(0)

    base = ROOT / "work" / args.session / args.name
    out = ROOT / "out" / args.session
    (out / "variants").mkdir(parents=True, exist_ok=True)
    regions = gslib.load_regions(base / "regions.json")
    dv = demo.load(base)
    P_full = {k: v.to(DEV) for k, v in torch.load(base / "gs" / args.run / "ckpt.pt").items()}
    keep = gslib.region_masks(P_full["means"], regions, floor=True)
    P0 = gslib.subset(P_full, keep)
    P_bg = gslib.subset(P_full, ~keep)
    N0 = int(keep.sum())
    k_full = P0["shN"].shape[1] + 1
    print(f"baseline {len(keep)} Gaussians, {N0} in the exported scene", flush=True)

    # ---- data ----------------------------------------------------------------------------
    S = gslib.load_colmap_scene(base / "dense")
    cam02 = -np.einsum("nji,nj->ni", S["w2c"][:, :3, :3], S["w2c"][:, :3, 3])
    scene_scale = float(np.linalg.norm(cam02 - cam02.mean(0), axis=1).max()) * 1.1
    idx_all = np.arange(len(S["names"]))
    test8 = idx_all[::8]
    train_idx = np.setdiff1d(idx_all, test8)
    tt = lambda a: torch.from_numpy(a).to(DEV)
    train = {"w2c": tt(S["w2c"][train_idx]), "K": tt(S["K"][train_idx]), "images": tt(S["images"][train_idx]), "W": S["W"], "H": S["H"]}
    hold8 = {"w2c": tt(S["w2c"][test8]), "K": tt(S["K"][test8]), "images": tt(S["images"][test8]), "W": S["W"], "H": S["H"]}

    ev_dir = base / f"eval_{args.eval_take}"
    poses = json.loads((ev_dir / "poses.json").read_text())
    names = sorted(poses["frames"])
    w2c = np.array([poses["frames"][n]["w2c"] for n in names], np.float32)
    ctr = np.array([poses["frames"][n]["center"] for n in names])
    Kev = np.repeat(np.array(poses["K"], np.float32)[None], len(names), 0)
    in_max = demo.in_volume_extruded(dv, "eye_volume_max", ctr)
    in_seat = demo.in_volume_extruded(dv, "eye_volume_seated", ctr)
    strict_max = demo.in_volume_strict(dv, "eye_volume_max", ctr)
    sel = np.where(in_max)[0]
    imgs = np.stack([cv2.cvtColor(cv2.imread(str(ev_dir / "images" / names[i])), cv2.COLOR_BGR2RGB) for i in sel])
    ev = {"w2c": tt(w2c[sel]), "K": tt(Kev[sel]), "images": tt(imgs), "W": poses["W"], "H": poses["H"]}
    band_seat = in_seat[sel]
    all_imgs = np.stack([cv2.cvtColor(cv2.imread(str(ev_dir / "images" / n)), cv2.COLOR_BGR2RGB) for n in names])
    ev_all = {"w2c": tt(w2c), "K": tt(Kev), "images": tt(all_imgs), "W": poses["W"], "H": poses["H"]}
    print(f"eval frames ({args.eval_take}): {len(names)} registered, {int(strict_max.sum())} strictly inside eye_volume_max, "
          f"{len(sel)} in the extruded volume ({int(band_seat.sum())} seated band, {int((~band_seat).sum())} above)", flush=True)

    with torch.no_grad():
        masks = []
        for i in range(len(sel)):
            _, a, _ = gslib.render(P0, ev["w2c"][i], ev["K"][i], ev["W"], ev["H"])
            masks.append(a > 0.99)
        mask_frac = float(np.mean([float(m.float().mean()) for m in masks]))

    # ---- importance ------------------------------------------------------------------------
    def eye_cams(which, n, seed):
        cams = []
        for e in demo.sample_eyes(dv, which, n, seed):
            w, K, W, H = demo.camera(dv, e)
            cams.append((tt(w), tt(K), W, H))
        return cams
    opa = torch.sigmoid(P0["opacities"])
    imp_sum, imp_max = importance(P0, eye_cams("eye_volume_max", args.eyes, 0))
    imps_sum, imps_max = importance(P0, eye_cams("eye_volume_seated", args.eyes, 1))
    print(f"importance done ({time.time() - t0:.0f} s); never visible from eye_volume_max: "
          f"{int((imp_max <= 0).sum())} of {N0}", flush=True)

    # ---- variants ----------------------------------------------------------------------------
    V = {"baseline": P0}
    notes = {"baseline": "cropped baseline (SH3)"}
    for n in args.targets:
        if n >= N0:
            continue
        tag = f"{n // 1000}k"
        V[f"opa_{tag}"] = gslib.subset(P0, top_n(opa, n))
        V[f"vv_{tag}"] = gslib.subset(P0, top_n(imp_max, n))
        V[f"vvsum_{tag}"] = gslib.subset(P0, top_n(imp_sum, n))
        V[f"vvseat_{tag}"] = gslib.subset(P0, top_n(imps_max, n))
    V["sh1_trunc"] = truncate_sh(P0, 1)
    V["sh0_trunc"] = truncate_sh(P0, 0)
    V["fp16"] = fp16_roundtrip(P0)
    big = torch.exp(P0["scales"]).max(1).values > 0.05
    weak = opa < 0.05
    V["clean"] = gslib.subset(P0, ~(big | weak))
    notes["clean"] = f"removed {int(weak.sum())} with opacity < 0.05 and {int((big & ~weak).sum())} more with sigma > 50 mm"
    # fine-tuned variants
    ft = {}
    ft["sh1_ft"] = (truncate_sh(P0, 1), "sh1_trunc")
    ft["sh0_ft"] = (truncate_sh(P0, 0), "sh0_trunc")
    for n in args.targets:
        if n >= N0:
            continue
        tag = f"{n // 1000}k"
        ft[f"vv_{tag}_ft"] = (V[f"vv_{tag}"], f"vv_{tag}")
        ft[f"opa_{tag}_ft"] = (V[f"opa_{tag}"], f"opa_{tag}")
        ft[f"vv_{tag}_sh1_ft"] = (truncate_sh(V[f"vv_{tag}"], 1), f"vv_{tag} + SH1")
        ft[f"vv_{tag}_sh0_ft"] = (truncate_sh(V[f"vv_{tag}"], 0), f"vv_{tag} + SH0")
    for name, (Pin, src) in ft.items():
        t1 = time.time()
        V[name] = finetune(Pin, P_bg, train, args.ft_steps, scene_scale)
        notes[name] = f"{src}, {args.ft_steps}-step fine-tune (background frozen)"
        print(f"fine-tuned {name} in {time.time() - t1:.0f} s", flush=True)
    for name in list(V):
        if name.endswith("_sh1_ft"):
            V[name + "_fp16"] = fp16_roundtrip(V[name])
            notes[name + "_fp16"] = "fp16 round trip of " + name
    for spec in args.extra:
        nm, rel = spec.split("=")
        Pe = {k: v.to(DEV) for k, v in torch.load(base / rel).items()}
        V[nm] = gslib.subset(Pe, gslib.region_masks(Pe["means"], regions, floor=True))
        notes[nm] = f"separate training run {rel}, cropped"

    # ---- evaluation ----------------------------------------------------------------------------
    canon_eyes = demo.sample_eyes(dv, "eye_volume_max", 0)          # centre + 8 corners
    rows = []
    for name, P in V.items():
        ps, ss = evaluate(P, ev, masks)
        k_sh = P["shN"].shape[1] + 1
        is16 = "fp16" in name
        if not is16:
            gslib.save_ply(out / "variants" / f"{name}.ply", P)
        row = {"variant": name, "gaussians": int(P["means"].shape[0]), "sh_degree": int(round(k_sh ** 0.5)) - 1,
               "psnr": round(float(ps.mean()), 3), "ssim": round(float(ss.mean()), 4),
               "psnr_seated_band": round(float(ps[band_seat].mean()), 3) if band_seat.any() else None,
               "psnr_above_seated": round(float(ps[~band_seat].mean()), 3) if (~band_seat).any() else None,
               "ssim_seated_band": round(float(ss[band_seat].mean()), 4) if band_seat.any() else None,
               "ssim_above_seated": round(float(ss[~band_seat].mean()), 4) if (~band_seat).any() else None,
               "file_mb_fp32_ply": round(ply_bytes(P["means"].shape[0], k_sh) / 1e6, 1),
               "file_mb_fp16_packed": round(ply_bytes(P["means"].shape[0], k_sh, fp16=True) / 1e6, 1),
               "overdraw": overdraw(P, dv, canon_eyes), "sizes": size_stats(P), "note": notes.get(name, "")}
        rows.append(row)
        print({k: row[k] for k in ("variant", "gaussians", "sh_degree", "psnr", "ssim", "psnr_seated_band", "psnr_above_seated")}, flush=True)

    # full-frame references for the uncropped baseline (PHASE_B_REVISION.md section 6)
    with torch.no_grad():
        def full_frame(data):
            ps, ss = [], []
            for i in range(len(data["w2c"])):
                pred, _, _ = gslib.render(P_full, data["w2c"][i], data["K"][i], data["W"], data["H"])
                p, s = gslib.psnr_ssim(pred.clamp(0, 1), data["images"][i].float() / 255.0)
                ps.append(p)
                ss.append(s)
            return round(float(np.mean(ps)), 3), round(float(np.mean(ss)), 4)
        h8 = full_frame(hold8)
        t01 = full_frame(ev_all)
    result = {
        "model": args.name, "baseline_run": args.run,
        "baseline_full_frame": {
            "note": "uncropped baseline against whole images. holdout8 = every 8th take02 frame (inflated by "
                    "neighbouring frames); take01 = all registered take01 frames (independent take, never trained on)",
            "take02_holdout8": {"frames": int(len(test8)), "psnr": h8[0], "ssim": h8[1]},
            f"{args.eval_take}_registered": {"frames": len(names), "psnr": t01[0], "ssim": t01[1]}},
        "variant_eval": {
            "frames": {"registered": len(names), "strictly_inside_eye_volume_max": int(strict_max.sum()),
                       "used_extruded_eye_volume_max": int(len(sel)), "seated_band": int(band_seat.sum()),
                       "above_seated": int((~band_seat).sum())},
            "membership_rule": "camera x / height inside the eye volume and anywhere between the screen plane and the far "
                               "limit of the volume (capture cameras were held closer to the scene than the eye volume)",
            "mask": f"pixels where the cropped baseline has alpha > 0.99 (mean {mask_frac:.2f} of the image)",
            "eye_volumes_status": dv.get("status"),
            "importance_eyes_per_volume": args.eyes, "finetune_steps": args.ft_steps},
        "variants": rows,
    }
    (out / "eval.json").write_text(json.dumps(result, indent=1))
    md = ["| variant | Gaussians | SH | PSNR | SSIM | PSNR seated | PSNR above | PLY MB (fp32) | fp16 MB | quads/px (√8σ) | note |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        md.append(f"| {r['variant']} | {r['gaussians']} | {r['sh_degree']} | {r['psnr']:.2f} | {r['ssim']:.4f} | "
                  f"{r['psnr_seated_band'] if r['psnr_seated_band'] is not None else '-'} | "
                  f"{r['psnr_above_seated'] if r['psnr_above_seated'] is not None else '-'} | {r['file_mb_fp32_ply']} | "
                  f"{r['file_mb_fp16_packed']} | {r['overdraw']['quads_per_pixel_sqrt8']} | {r['note']} |")
    (out / "eval.md").write_text("\n".join(md) + "\n")
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {out / 'eval.json'}")


if __name__ == "__main__":
    main()
