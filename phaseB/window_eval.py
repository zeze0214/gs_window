#!/usr/bin/env python3
"""Phase B: variant quality IN THE WINDOW VIEWS (no real frames exist inside the eye volume).

For eyes sampled in eye_volume_max, every variant is rendered with the off-axis window camera
and compared with the cropped baseline rendered from the same eye (pseudo ground truth).
This measures what viewing-volume pruning is designed to preserve; the real-frame numbers in
eval.json measure how the variant holds up for the (closer, steeper) capture viewpoints.
Results are merged into out/<session>/eval.json under "window_views" and printed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo  # noqa: E402
import gslib  # noqa: E402
from gslib import ROOT  # noqa: E402

DEV = "cuda"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default="2026-11-13_classroom")
    ap.add_argument("--name", required=True)
    ap.add_argument("--eyes", type=int, default=40)
    args = ap.parse_args()
    base = ROOT / "work" / args.session / args.name
    out = ROOT / "out" / args.session
    dv = demo.load(base)
    lo_s, hi_s = demo.volume(dv, "eye_volume_seated")
    eyes = demo.sample_eyes(dv, "eye_volume_max", args.eyes, seed=11)       # centre + corners + random (different seed from the pruning)
    seated = (eyes[:, 1] <= hi_s[1] + 1e-9)
    cams = []
    for e in eyes:
        w2c, K, W, H = demo.camera(dv, e)
        cams.append((torch.from_numpy(w2c).to(DEV), torch.from_numpy(K).to(DEV), W, H))
    P0 = gslib.to_torch(gslib.load_ply(out / "variants" / "baseline.ply"))
    with torch.no_grad():
        ref = [gslib.render(P0, *c)[0].clamp(0, 1) for c in cams]
    ev = json.loads((out / "eval.json").read_text())
    rows = {}
    for r in ev["variants"]:
        name = r["variant"]
        p = out / "variants" / f"{name}.ply"
        if name.endswith("_fp16"):
            src = out / "variants" / f"{name[:-5]}.ply"
            P = {k: v.half().float() for k, v in gslib.to_torch(gslib.load_ply(src)).items()}
        elif name == "fp16":
            P = {k: v.half().float() for k, v in P0.items()}
        elif p.exists():
            P = gslib.to_torch(gslib.load_ply(p))
        else:
            continue
        ps, ss = [], []
        with torch.no_grad():
            for c, g in zip(cams, ref):
                img = gslib.render(P, *c)[0].clamp(0, 1)
                a, b = gslib.psnr_ssim(img, g)
                ps.append(min(a, 60.0))
                ss.append(b)
        ps, ss = np.array(ps), np.array(ss)
        rows[name] = {"psnr_vs_baseline": round(float(ps.mean()), 2), "ssim_vs_baseline": round(float(ss.mean()), 4),
                      "psnr_seated_eyes": round(float(ps[seated].mean()), 2), "psnr_standing_eyes": round(float(ps[~seated].mean()), 2),
                      "psnr_worst_eye": round(float(ps.min()), 2)}
        r["window_views"] = rows[name]
        print(f"{name:22s} {r['gaussians']:7d}  window PSNR {rows[name]['psnr_vs_baseline']:6.2f}  seated {rows[name]['psnr_seated_eyes']:6.2f}  "
              f"standing {rows[name]['psnr_standing_eyes']:6.2f}  worst {rows[name]['psnr_worst_eye']:6.2f}  | real frames {r['psnr']:6.2f}")
    ev["window_view_eval"] = {"eyes": int(len(eyes)), "seated_eyes": int(seated.sum()), "standing_eyes": int((~seated).sum()),
                              "reference": "cropped baseline rendered from the same eye (pseudo ground truth); 60 dB cap",
                              "note": "no real frame lies inside the provisional eye volume, so this is the only measure of quality at "
                                      "the demo viewpoints; fine-tuned variants also drift from the baseline where the baseline itself "
                                      "is wrong, so compare variants with each other rather than reading the absolute value"}
    (out / "eval.json").write_text(json.dumps(ev, indent=1))


if __name__ == "__main__":
    main()
