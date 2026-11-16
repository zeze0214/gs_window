#!/usr/bin/env python3
"""Phase B step 3: train a 3D Gaussian Splatting map (gsplat) in the metric tag frame.

Input : work/<session>/<name>/dense/        undistorted images + PINHOLE model (align.py)
        work/<session>/<name>/regions.json  crop box / tag squares / privacy box (optional)
Output: work/<session>/<name>/gs/<run>/
          ckpt.pt            full scene (crop NOT applied; privacy box already removed)
          point_cloud.ply    same, standard INRIA 3DGS PLY, metres, tag frame
          metrics.json, train_log.json

Board-renderer safe defaults (PHASE_B_REVISION.md section 8): classic rasterisation
(no antialiasing), SH degree 1, INRIA PLY.

Gaussian-count control
  --strategy mcmc --cap-max N   hard cap on the total number of Gaussians (relocation instead
                                of densify/prune); --opacity-reg / --scale-reg as in 3DGS-MCMC
  --strategy default            classic densification; --prune-opa raises the opacity below which
                                a Gaussian is deleted (default 0.005), --opacity-reg pushes weak
                                Gaussians under it, and pruning keeps running after densification
  --target-in-crop N            late in training, delete the least important Gaussians INSIDE the
                                crop box until N remain there, then keep optimising (fine-tune)

Privacy: pixels covered by the privacy box (regions.json) are excluded from the loss and no
Gaussian is allowed to stay inside the box.

Example:
  python phaseB/train.py --name sfm_take02 --run v100k --strategy mcmc --cap-max 300000 --target-in-crop 100000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from gsplat.strategy import DefaultStrategy, MCMCStrategy
from gsplat.strategy.ops import remove
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gslib  # noqa: E402
from gslib import C0, ROOT  # noqa: E402


@torch.no_grad()
def _noop():
    pass


def blend_importance(P, w2c_t, K_t, W, H, idx):
    """Per-Gaussian sum over views/pixels of its blending weight (T * alpha)."""
    N = P["means"].shape[0]
    imp = torch.zeros(N, device=P["means"].device)
    for i in idx:
        col = torch.ones(N, 3, device=P["means"].device, requires_grad=True)
        with torch.enable_grad():
            img, _, _ = gslib.render({k: v.detach() for k, v in P.items()}, w2c_t[i], K_t[i], W, H, colors=col)
            img.sum().backward()
        imp += col.grad[:, 0]
    return imp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default="2026-11-13_classroom")
    ap.add_argument("--name", required=True)
    ap.add_argument("--run", default="default")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--test-every", type=int, default=8)
    ap.add_argument("--sh-degree", type=int, default=1)
    ap.add_argument("--strategy", choices=["default", "mcmc"], default="mcmc")
    ap.add_argument("--cap-max", type=int, default=300_000, help="max Gaussians (mcmc)")
    ap.add_argument("--prune-opa", type=float, default=0.005, help="opacity pruning / relocation threshold")
    ap.add_argument("--opacity-reg", type=float, default=0.01, help="L1 opacity penalty weight")
    ap.add_argument("--scale-reg", type=float, default=0.01, help="L1 scale penalty weight")
    ap.add_argument("--grow-grad2d", type=float, default=0.0002)
    ap.add_argument("--late-prune-every", type=int, default=1000,
                    help="default strategy: keep pruning below --prune-opa after densification (0 = off)")
    ap.add_argument("--target-in-crop", type=int, default=0, help="trim Gaussians inside the crop box to this count")
    ap.add_argument("--trim-before-end", type=int, default=4000, help="steps of fine-tuning left after the trim")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = "cuda"

    base = ROOT / "work" / args.session / args.name
    out = base / "gs" / args.run
    out.mkdir(parents=True, exist_ok=True)
    S = gslib.load_colmap_scene(base / "dense")
    names, W, H = S["names"], S["W"], S["H"]
    N = len(names)
    test_idx = np.arange(N)[:: args.test_every]
    train_idx = np.setdiff1d(np.arange(N), test_idx)
    cam_pos = -np.einsum("nji,nj->ni", S["w2c"][:, :3, :3], S["w2c"][:, :3, 3])
    scene_scale = float(np.linalg.norm(cam_pos - cam_pos.mean(0), axis=1).max()) * 1.1
    regions = gslib.load_regions(base / "regions.json") if (base / "regions.json").exists() else None
    priv = gslib.privacy_masks(regions, S["w2c"], S["K"], W, H) if regions and regions.get("privacy") else None
    ok = S["err"] < 2.0
    xyz, rgb = S["xyz"][ok], S["rgb"][ok]
    print(f"{N} images {W}x{H} ({len(train_idx)} train / {len(test_idx)} test), {len(xyz)} init points, "
          f"scene_scale {scene_scale:.3f} m, privacy mask: {'yes' if priv is not None else 'no'}", flush=True)

    w2c_t = torch.from_numpy(S["w2c"]).to(dev)
    K_t = torch.from_numpy(S["K"]).to(dev)
    imgs_t = torch.from_numpy(S["images"]).to(dev)            # uint8 [N,H,W,3]
    valid_t = None if priv is None else torch.from_numpy(~priv).to(dev)   # True = use pixel

    # ---- init ---------------------------------------------------------------
    xyz_t = torch.from_numpy(xyz)
    if regions and regions.get("privacy"):
        inside = torch.zeros(len(xyz), dtype=torch.bool)
        for r in regions["privacy"]:
            inside |= gslib.in_obb(xyz_t, r["center"], r["axes"], r["half"])
        xyz, rgb, xyz_t = xyz[~inside.numpy()], rgb[~inside.numpy()], xyz_t[~inside]
    d, _ = cKDTree(xyz).query(xyz, k=4)
    dist = np.clip(d[:, 1:].mean(1), 1e-4, None)
    K_sh = (args.sh_degree + 1) ** 2
    n0 = len(xyz)
    mcmc = args.strategy == "mcmc"
    init_opa, init_scale = (0.5, 0.1) if mcmc else (0.1, 1.0)
    P = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(xyz_t.clone()),
        "scales": torch.nn.Parameter(torch.log(torch.from_numpy(dist).float() * init_scale)[:, None].repeat(1, 3)),
        "quats": torch.nn.Parameter(torch.rand(n0, 4)),
        "opacities": torch.nn.Parameter(torch.logit(torch.full((n0,), init_opa))),
        "sh0": torch.nn.Parameter(((torch.from_numpy(rgb) - 0.5) / C0)[:, None, :]),
        "shN": torch.nn.Parameter(torch.zeros(n0, K_sh - 1, 3)),
    }).to(dev)
    lrs = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2,
           "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    opt = {k: torch.optim.Adam([{"params": P[k], "lr": lr, "name": k}], eps=1e-15) for k, lr in lrs.items()}
    sched = torch.optim.lr_scheduler.ExponentialLR(opt["means"], gamma=0.01 ** (1.0 / args.steps))

    trim_step = args.steps - args.trim_before_end if args.target_in_crop > 0 else -1
    if mcmc:
        refine_stop = min(int(args.steps * 0.8), trim_step - 500 if trim_step > 0 else args.steps)
        strat = MCMCStrategy(cap_max=args.cap_max, min_opacity=args.prune_opa,
                             refine_start_iter=500, refine_stop_iter=refine_stop, verbose=False)
        strat.check_sanity(P, opt)
        state = strat.initialize_state()
    else:
        refine_stop = min(15000, args.steps // 2)
        strat = DefaultStrategy(prune_opa=args.prune_opa, grow_grad2d=args.grow_grad2d,
                                refine_start_iter=500, refine_stop_iter=refine_stop,
                                reset_every=3000, refine_every=100, pause_refine_after_reset=200,
                                verbose=False)
        strat.check_sanity(P, opt)
        state = strat.initialize_state(scene_scale=scene_scale)

    # gsplat's remove() indexes every tensor in the strategy state by Gaussian; the MCMC state only
    # holds a binomial table, so it must not be passed there
    rm_state = {} if mcmc else state

    def remove_private():
        if not (regions and regions.get("privacy")):
            return 0
        m = torch.zeros(P["means"].shape[0], dtype=torch.bool, device=dev)
        for r in regions["privacy"]:
            m |= gslib.in_obb(P["means"].detach(), r["center"], r["axes"], r["half"])
        if m.any():
            remove(P, opt, rm_state, m)
        return int(m.sum())

    # ---- train --------------------------------------------------------------
    log, trim_info = [], None
    t0 = time.time()
    perm = np.random.permutation(train_idx)
    for step in range(args.steps):
        i = int(perm[step % len(perm)])
        if (step + 1) % len(perm) == 0:
            perm = np.random.permutation(train_idx)
        gt = imgs_t[i].float() / 255.0
        sh_deg = min(step // 1000, args.sh_degree)
        pred, _, info = gslib.render(P, w2c_t[i], K_t[i], W, H, sh_degree=sh_deg)
        if valid_t is not None:          # privacy: make the masked pixels contribute nothing
            v = valid_t[i][..., None].float()
            pred_l, gt_l = pred * v + pred.detach() * (1 - v), gt * v + pred.detach() * (1 - v)
        else:
            pred_l, gt_l = pred, gt
        l1 = (pred_l - gt_l).abs().mean()
        ssim = gslib.ssim_map(pred_l.permute(2, 0, 1)[None], gt_l.permute(2, 0, 1)[None]).mean()
        loss = 0.8 * l1 + 0.2 * (1 - ssim)
        if args.opacity_reg > 0:
            loss = loss + args.opacity_reg * torch.sigmoid(P["opacities"]).mean()
        if args.scale_reg > 0:
            loss = loss + args.scale_reg * torch.exp(P["scales"]).mean()
        if hasattr(strat, "step_pre_backward"):
            strat.step_pre_backward(P, opt, state, step, info)
        loss.backward()
        for o in opt.values():
            o.step()
            o.zero_grad(set_to_none=True)
        sched.step()
        if mcmc:
            strat.step_post_backward(P, opt, state, step, info, lr=sched.get_last_lr()[0])
        else:
            strat.step_post_backward(P, opt, state, step, info, packed=False)
            if (args.late_prune_every > 0 and refine_stop <= step < args.steps - 2000
                    and step % args.late_prune_every == 0):
                m = torch.sigmoid(P["opacities"]) < args.prune_opa
                if m.any():
                    remove(P, opt, rm_state, m)
        if step % 500 == 0 and step > 0:
            remove_private()
        if step == trim_step and regions is not None:
            remove_private()
            with torch.no_grad():
                in_crop = gslib.region_masks(P["means"].detach(), regions, floor=True)
            n_in = int(in_crop.sum())
            trim_info = {"step": step, "total_before": int(P["means"].shape[0]), "in_crop_before": n_in,
                         "target": args.target_in_crop, "removed": 0}
            if n_in > args.target_in_crop:
                sel = np.random.choice(train_idx, size=min(120, len(train_idx)), replace=False)
                imp = blend_importance(P, w2c_t, K_t, W, H, [int(s) for s in sel])
                imp_in = imp.clone()
                imp_in[~in_crop] = float("inf")
                order = torch.argsort(imp_in)
                kill = torch.zeros_like(in_crop)
                kill[order[: n_in - args.target_in_crop]] = True
                remove(P, opt, rm_state, kill)
                trim_info["removed"] = int(kill.sum())
            print("trim:", trim_info, flush=True)
        if step % 1000 == 0 or step == args.steps - 1:
            rec_ = {"step": step, "loss": round(float(loss), 5), "l1": round(float(l1), 5), "ssim": round(float(ssim), 4),
                    "gaussians": int(P["means"].shape[0]), "elapsed_s": round(time.time() - t0, 1)}
            log.append(rec_)
            print(rec_, flush=True)
    train_s = time.time() - t0
    remove_private()
    if not mcmc:
        m = torch.sigmoid(P["opacities"]) < args.prune_opa
        if m.any():
            remove(P, opt, rm_state, m)

    # ---- quick in-take hold-out metrics (full evaluation: evaluate.py) -------
    psnrs, ssims = [], []
    with torch.no_grad():
        for i in test_idx:
            gt = imgs_t[i].float() / 255.0
            pred, _, _ = gslib.render(P, w2c_t[i], K_t[i], W, H, sh_degree=args.sh_degree)
            p, s = gslib.psnr_ssim(pred.clamp(0, 1), gt, None if valid_t is None else valid_t[i])
            psnrs.append(p)
            ssims.append(s)
        opa = torch.sigmoid(P["opacities"]).detach()
        in_crop = gslib.region_masks(P["means"].detach(), regions, floor=True) if regions else None
    metrics = {
        "name": args.name, "run": args.run, "args": vars(args),
        "images": N, "train": len(train_idx), "test": len(test_idx), "resolution": [W, H],
        "gaussians_total": int(P["means"].shape[0]),
        "gaussians_in_crop": int(in_crop.sum()) if in_crop is not None else None,
        "trim": trim_info,
        "holdout8_psnr": round(float(np.mean(psnrs)), 3), "holdout8_ssim": round(float(np.mean(ssims)), 4),
        "opacity_quantiles": {str(q): round(float(torch.quantile(opa, q)), 3) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
        "opacity_frac_above_0.5": round(float((opa > 0.5).float().mean()), 3),
        "train_minutes": round(train_s / 60, 1),
    }
    Pd = {k: v.detach() for k, v in P.items()}
    gslib.save_ply(out / "point_cloud.ply", Pd)
    torch.save({k: v.cpu() for k, v in Pd.items()}, out / "ckpt.pt")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    (out / "train_log.json").write_text(json.dumps(log, indent=1))
    print(json.dumps({k: v for k, v in metrics.items() if k != "args"}, indent=1))


if __name__ == "__main__":
    main()
