#!/usr/bin/env python3
"""Phase B: window sweeps with the off-axis frustum + edge-distortion check.

The eye moves inside eye_volume_max (demo_view.yaml); every frame is rendered with the
asymmetric frustum through the screen rectangle (NOT a camera looking at the scene centre):
  lr        left <-> right at the seated centre
  fb        far -> near at the seated centre
  vertical  seated height -> upper limit of eye_volume_max (standing up)
  corner    closest distance, sweeping sideways along the top and bottom of the volume

Edge-distortion check: at extreme eye positions the same eye is also rendered with a
conventional on-axis camera looking at the screen centre (higher resolution), warped onto
the screen by the exact homography, and compared with the off-axis render. A splat
rasteriser linearises the projection per Gaussian, so the two differ where the frustum is
very oblique; the report gives the error for the whole screen, the bottom strip and the
far-side strip.

Outputs: out/<session>/sweep/<variant>_<traj>.mp4, <variant>_sheet.jpg, <variant>_edge_check.jpg,
         sweep_report.json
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

DEV = "cuda"


def trajectories(dv, n=90):
    lo_s, hi_s = demo.volume(dv, "eye_volume_seated")
    lo, hi = demo.volume(dv, "eye_volume_max")
    c = (lo_s + hi_s) / 2
    t = np.linspace(0, 1, n)
    tri = 1 - np.abs(2 * t - 1)                     # 0 -> 1 -> 0
    T = {}
    T["lr"] = np.stack([lo[0] + (hi[0] - lo[0]) * tri, np.full(n, c[1]), np.full(n, c[2])], 1)
    T["fb"] = np.stack([np.full(n, c[0]), np.full(n, c[1]), hi[2] + (lo[2] - hi[2]) * tri], 1)
    T["vertical"] = np.stack([np.full(n, c[0]), lo_s[1] + (hi[1] - lo_s[1]) * tri, np.full(n, c[2])], 1)
    half = n // 2
    top = np.stack([np.linspace(lo[0], hi[0], half), np.full(half, hi[1]), np.full(half, lo[2])], 1)
    bot = np.stack([np.linspace(hi[0], lo[0], n - half), np.full(n - half, lo[1]), np.full(n - half, lo[2])], 1)
    T["corner"] = np.concatenate([top, bot])
    return T


@torch.no_grad()
def render_eye(P, dv, eye, W=None, H=None, mode="RGB"):
    w2c, K, W, H = demo.camera(dv, eye, W, H)
    img, alpha, _ = gslib.render(P, torch.from_numpy(w2c).to(DEV), torch.from_numpy(K).to(DEV), W, H, render_mode=mode)
    return img, alpha, w2c, K


@torch.no_grad()
def onaxis_reference(P, dv, eye, w2c_off, K_off, W, H, ss=2.0):
    """Render with a symmetric camera at the same eye looking at the screen centre, then warp to the screen."""
    e = demo.eye_to_map(dv, eye)[0]
    c = np.asarray(dv["screen_dict"]["center"], float)
    up = np.asarray(dv["screen_dict"]["up"], float)
    z = (c - e) / np.linalg.norm(c - e)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    w2c = np.eye(4, dtype=np.float32)
    w2c[:3, :3] = R
    w2c[:3, 3] = -R @ e
    # focal: cover the four screen corners
    r = np.asarray(dv["screen_dict"]["right"], float)
    hw, hh = dv["screen"]["width_m"] / 2, dv["screen"]["height_m"] / 2
    corners = np.array([c + sx * hw * r + sy * hh * up for sx in (-1, 1) for sy in (-1, 1)])
    pc = (corners - e) @ R.T
    tx, ty = np.abs(pc[:, 0] / pc[:, 2]).max(), np.abs(pc[:, 1] / pc[:, 2]).max()
    Wr, Hr = int(W * ss), int(H * ss)
    f = min(Wr / 2 / tx, Hr / 2 / ty) * 0.98
    Kr = np.array([[f, 0, Wr / 2], [0, f, Hr / 2], [0, 0, 1]], np.float32)
    img, _, _ = gslib.render(P, torch.from_numpy(w2c).to(DEV), torch.from_numpy(Kr).to(DEV), Wr, Hr)
    Hm = K_off.astype(np.float64) @ w2c_off[:3, :3].astype(np.float64) @ R.T @ np.linalg.inv(Kr.astype(np.float64))
    # gsplat puts pixel centres at (i + 0.5); OpenCV warps with centres at integer coordinates
    S = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1]])
    Hm = np.linalg.inv(S) @ Hm @ S
    ref = cv2.warpPerspective(img.clamp(0, 1).cpu().numpy(), Hm, (W, H), flags=cv2.INTER_AREA)
    return torch.from_numpy(ref).to(DEV)


def to_bgr(img):
    return cv2.cvtColor((img.clamp(0, 1) * 255).byte().cpu().numpy(), cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default="2026-11-13_classroom")
    ap.add_argument("--name", required=True)
    ap.add_argument("--ply", type=Path, nargs="+", required=True)
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()
    base = ROOT / "work" / args.session / args.name
    dv = demo.load(base)
    out = ROOT / "out" / args.session / "sweep"
    out.mkdir(parents=True, exist_ok=True)
    W, H = dv["screen"]["resolution_px"]
    T = trajectories(dv, args.frames)
    lo, hi = demo.volume(dv, "eye_volume_max")
    lo_s, hi_s = demo.volume(dv, "eye_volume_seated")
    c = (lo_s + hi_s) / 2
    extremes = {"centre": c, "near_left_bottom": [lo[0], lo[1], lo[2]], "near_right_top": [hi[0], hi[1], lo[2]],
                "near_centre_top": [c[0], hi[1], lo[2]], "far_left_top": [lo[0], hi[1], hi[2]]}
    report = {"status": dv.get("status"), "resolution": [W, H], "variants": {}}
    for ply in args.ply:
        P = gslib.to_torch(gslib.load_ply(ply))
        P.pop("object_id", None)
        vname = ply.stem
        rep = {"gaussians": int(P["means"].shape[0]), "trajectories": {}, "edge_check": {}}
        sheet = []
        for tname, eyes in T.items():
            vw = None if args.no_video else cv2.VideoWriter(str(out / f"{vname}_{tname}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
            cover = []
            for k, e in enumerate(eyes):
                img, alpha, _, _ = render_eye(P, dv, e)
                cover.append(float((alpha > 0.5).float().mean()))
                fr = to_bgr(img)
                cv2.putText(fr, f"{vname}  {tname}  eye (screen frame, m) x {e[0]:+.2f} y {e[1]:+.2f} z {e[2]:.2f}", (12, 26),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
                if vw is not None:
                    vw.write(fr)
                if k in (0, len(eyes) // 4, len(eyes) // 2):
                    sheet.append(cv2.resize(fr, (W // 2, H // 2), interpolation=cv2.INTER_AREA))
            if vw is not None:
                vw.release()
            rep["trajectories"][tname] = {"frames": len(eyes), "start": [round(float(v), 3) for v in eyes[0]],
                                          "mid": [round(float(v), 3) for v in eyes[len(eyes) // 2]],
                                          "screen_coverage_min": round(min(cover), 3), "screen_coverage_mean": round(float(np.mean(cover)), 3)}
        rows = [np.concatenate(sheet[i:i + 3], 1) for i in range(0, len(sheet), 3)]
        cv2.imwrite(str(out / f"{vname}_sheet.jpg"), np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 88])
        # ---- edge distortion --------------------------------------------------------------------
        tiles = []
        for ename, e in extremes.items():
            e = np.asarray(e, float)
            img, alpha, w2c, K = render_eye(P, dv, e)
            ref = onaxis_reference(P, dv, e, w2c, K, W, H)
            a = img.clamp(0, 1)
            err = (a - ref).abs().mean(-1)
            valid = (alpha > 0.5)
            far_side = slice(0, W // 6) if e[0] > c[0] else slice(W - W // 6, W)

            def stat(m):
                if m.sum() == 0:
                    return None
                mse = ((a - ref) ** 2).mean(-1)[m].mean()
                return {"psnr": round(float(-10 * torch.log10(mse.clamp_min(1e-12))), 2),
                        "mean_abs_8bit": round(float(err[m].mean() * 255), 2), "p99_abs_8bit": round(float(torch.quantile(err[m], 0.99) * 255), 1)}
            bottom = torch.zeros_like(valid)
            bottom[H - H // 6:, :] = True
            side = torch.zeros_like(valid)
            side[:, far_side] = True
            rep["edge_check"][ename] = {"eye_screen": [round(float(v), 3) for v in e], "whole": stat(valid),
                                        "bottom_sixth": stat(valid & bottom), "far_side_sixth": stat(valid & side)}
            tile = np.concatenate([to_bgr(a), to_bgr(ref), to_bgr((err * 6)[..., None].repeat(1, 1, 3))], 1)
            cv2.putText(tile, f"{ename}: off-axis | on-axis warped | abs diff x6", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            tiles.append(cv2.resize(tile, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
        cv2.imwrite(str(out / f"{vname}_edge_check.jpg"), np.concatenate(tiles, 0), [cv2.IMWRITE_JPEG_QUALITY, 88])
        report["variants"][vname] = rep
        print(vname, json.dumps(rep["edge_check"]))
    (out / "sweep_report.json").write_text(json.dumps(report, indent=1))
    print(out / "sweep_report.json")


if __name__ == "__main__":
    main()
