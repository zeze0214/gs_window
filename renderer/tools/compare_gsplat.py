#!/usr/bin/env python3
"""compare_gsplat.py - stage C1 check: GL renderer (offscreen) vs gsplat at the same eye positions.

For 5 eye positions (centre of eye_volume_max + four extreme corners, including the
closest + most sideways ones) this script renders
  (a) with gs_window_renderer --offscreen (fixed offline sort, default settings), and
  (b) with gsplat through phaseB/gslib.py using the exact off-axis camera of the same eye
      (eye_map = map_from_screen * eye_screen), black background. The colours are evaluated BY
      GSPLAT from the SH coefficients (gslib.render(..., sh_degree=0 or 1)), so the SH formula of
      the shader is checked against gsplat's own implementation and not against a copy of itself,
and reports PSNR / mean / max absolute difference per position, with side-by-side and
difference images. It then compares the fixed sort with two per-frame orders:
  z    = screen-frame z recomputed every frame (identical by construction)
  dist = distance from the eye (the order a conventional viewer would use).
Diagnostic passes (quad extent 3.33 sigma, RGBA16F blending, colours clamped to [0,1], RGB10_A2
target) attribute the residual difference to its causes: quad cut-off, fixed-point blending
precision of the GL driver, and the clamp of intermediate blend results at 1.0 in a fixed-point
target.

Tilted-window check (on by default, --no-tilt-check to skip): the delivered map_from_screen is an
axis permutation, which exercises the rotation code (covariance in pack.py, SH view direction in
the shader) only weakly. The script therefore also packs the same PLY with a synthetic window that
is yawed / tilted / rolled about the screen centre and compares three eye positions against gsplat
with the matching off-axis camera, using SH degree 1 when the PLY has it.

Run inside the project python env:
  cd <project> && source env.sh
  python renderer/tools/compare_gsplat.py \
      --ply out/<session>/early/scene_full.ply --meta out/<session>/early/scene_meta.json

Everything is written to renderer/out/c1_compare/ (override with --out).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
RENDERER_DIR = HERE.parent
PROJECT = RENDERER_DIR.parent
C0 = 0.28209479177387814
TILT_DEG = (17.0, 23.0, 6.0)   # yaw, tilt, roll of the synthetic window of the tilt check


def eye_positions(meta: dict) -> list[dict]:
    b = meta["eye_volume_max"]["screen_frame"]
    lo, hi = np.asarray(b["min"], float), np.asarray(b["max"], float)
    c = 0.5 * (lo + hi)
    return [
        {"name": "center", "desc": "centre of eye_volume_max", "eye": c},
        {"name": "near_left_low", "desc": "closest, leftmost, lowest corner", "eye": np.array([lo[0], lo[1], lo[2]])},
        {"name": "near_right_high", "desc": "closest, rightmost, highest corner", "eye": np.array([hi[0], hi[1], lo[2]])},
        {"name": "far_left_high", "desc": "farthest, leftmost, highest corner", "eye": np.array([lo[0], hi[1], hi[2]])},
        {"name": "far_right_low", "desc": "farthest, rightmost, lowest corner", "eye": np.array([hi[0], lo[1], hi[2]])},
    ]


def run_renderer(binary: Path, scene: Path, profile: Path, eyes: list[dict], out_dir: Path, tag: str,
                 W: int, H: int, extra: list[str]) -> tuple[list[np.ndarray], list[dict]]:
    """Renders all eyes in one process (--batch). Returns RGB uint8 images and the per-frame info lines."""
    out_dir.mkdir(parents=True, exist_ok=True)
    batch = out_dir / f"batch_{tag}.txt"
    paths = [out_dir / f"{e['name']}_{tag}.png" for e in eyes]
    batch.write_text("".join(f"{e['eye'][0]:.9g} {e['eye'][1]:.9g} {e['eye'][2]:.9g} {p}\n" for e, p in zip(eyes, paths)))
    cmd = [str(binary), "--scene", str(scene), "--profile", str(profile), "--batch", str(batch),
           "--size", str(W), str(H)] + extra
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"renderer failed ({' '.join(cmd)}):\n{res.stderr}")
    infos = [json.loads(l) for l in res.stdout.splitlines() if l.startswith("{")]
    imgs = []
    for p in paths:
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        cv2.imwrite(str(p), bgr)   # the renderer writes uncompressed PNGs; re-encode (lossless) to save disk space
        imgs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    batch.unlink()
    return imgs, infos


def metrics(a: np.ndarray, b: np.ndarray) -> dict:
    """a, b: uint8 RGB images."""
    d = np.abs(a.astype(np.int32) - b.astype(np.int32))
    mse = float(np.mean(d.astype(np.float64) ** 2))
    psnr = float("inf") if mse == 0 else 10.0 * np.log10(255.0 ** 2 / mse)
    px = d.max(axis=2)
    return {
        "psnr_db": round(psnr, 2) if np.isfinite(psnr) else "inf",
        "mean_abs_diff_8bit": round(float(d.mean()), 4),
        "mean_signed_diff_8bit": round(float((a.astype(np.int32) - b.astype(np.int32)).mean()), 4),   # a - b
        "max_abs_diff_8bit": int(d.max()),
        "p99_abs_diff_8bit": int(np.percentile(px, 99)),
        "pixels_diff_gt2_pct": round(100.0 * float((px > 2).mean()), 3),
        "pixels_changed_pct": round(100.0 * float((px > 0).mean()), 3),
    }


def label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(out, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def side_by_side(a: np.ndarray, b: np.ndarray, la: str, lb: str, gain: int, path: Path, note: str = ""):
    d = np.abs(a.astype(np.int32) - b.astype(np.int32))
    dv = np.clip(d * gain, 0, 255).astype(np.uint8)
    row = np.concatenate([label(a, la), label(b, lb), label(dv, f"|difference| x{gain}  {note}")], axis=1)
    cv2.imwrite(str(path), cv2.cvtColor(row, cv2.COLOR_RGB2BGR))


def rot_axis(axis: int, deg: float) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    R = np.eye(3)
    R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
    return R


def tilted_meta(meta: dict, yaw: float, tilt: float, roll: float) -> dict:
    """Copy of scene_meta with the window rotated about its centre: yaw about the screen's up
    axis, tilt about its right axis, roll about its normal (all in the screen's own frame).
    The eye volumes are defined in the screen frame and stay as they are."""
    out = json.loads(json.dumps(meta))
    win = out["window"]
    M = np.asarray(win["map_from_screen"], float)
    A = M[:3, :3] @ rot_axis(1, yaw) @ rot_axis(0, tilt) @ rot_axis(2, roll)
    M2 = np.eye(4)
    M2[:3, :3], M2[:3, 3] = A, M[:3, 3]
    win["map_from_screen"] = M2.tolist()
    win["screen_from_map"] = np.linalg.inv(M2).tolist()
    win["window_anchor"] = {"center_m": M[:3, 3].tolist(), "right": A[:, 0].tolist(), "up": A[:, 1].tolist(),
                            "normal_towards_viewer": A[:, 2].tolist()}
    win["status"] = f"SYNTHETIC tilt check (yaw {yaw}, tilt {tilt}, roll {roll} deg) - not a real window"
    return out


def screen_of(meta: dict) -> dict:
    win = meta["window"]
    a = win["window_anchor"]
    return {"center": a["center_m"], "right": a["right"], "up": a["up"],
            "width_m": win["screen"]["width_m"], "height_m": win["screen"]["height_m"]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ply", required=True, type=Path)
    ap.add_argument("--meta", required=True, type=Path)
    ap.add_argument("--profile", type=Path, default=RENDERER_DIR / "device_profile.yaml")
    ap.add_argument("--renderer", type=Path, default=RENDERER_DIR / "build" / "gs_window_renderer")
    ap.add_argument("--out", type=Path, default=RENDERER_DIR / "out" / "c1_compare")
    ap.add_argument("--sh-degree", type=int, default=0, choices=[0, 1],
                    help="0 = DC colours (C1 default); 1 = check the SH degree-1 path against gsplat's SH evaluation")
    ap.add_argument("--no-tilt-check", action="store_true", help="skip the synthetic tilted-window check")
    ap.add_argument("--no-diagnostics", action="store_true", help="skip the attribution passes")
    ap.add_argument("--diff-gain", type=int, default=8)
    ap.add_argument("--keep-scene", action="store_true", help="keep the packed scene.gsw in the output directory")
    args = ap.parse_args()

    sys.path.insert(0, str(PROJECT / "phaseB"))
    sys.path.insert(0, str(RENDERER_DIR))
    import torch
    import gslib            # reference renderer (read-only)
    import pack as packer   # .gsw reader
    from gsplat import spherical_harmonics

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads(args.meta.read_text())

    # ---------------------------------------------------------------- pack
    scene = out / "scene.gsw"
    res = subprocess.run([sys.executable, str(RENDERER_DIR / "pack.py"), "--ply", str(args.ply), "--meta", str(args.meta),
                          "--profile", str(args.profile), "--out", str(scene)], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError("pack.py failed:\n" + res.stderr)
    if res.stderr.strip():
        print("pack.py:", res.stderr.strip())
    gsw = packer.read_gsw(scene)
    W, H = (int(v) for v in gsw["resolution_px"])

    # ---------------------------------------------------------------- window / camera (from scene_meta)
    win = meta["window"]
    screen = screen_of(meta)
    M = np.asarray(win["map_from_screen"], float)
    if not (np.allclose(gsw["map_from_screen"], M, atol=1e-5)
            and np.allclose(gsw["screen_size_m"], [screen["width_m"], screen["height_m"]], atol=1e-6)):
        raise RuntimeError("the packed header (device profile) and scene_meta disagree about the screen; "
                           "the comparison needs one consistent window definition")
    eyes = eye_positions(meta)
    for e in eyes:
        e["eye_map"] = (M @ np.append(e["eye"], 1.0))[:3]

    # SH degree actually compared: limited by what the PLY has (and pack.py therefore stored).
    deg = min(args.sh_degree, int(gsw["sh_degree"]))
    if deg != args.sh_degree:
        print(f"note: --sh-degree {args.sh_degree} requested but the PLY only has degree {deg}; comparing degree {deg}")

    # ---------------------------------------------------------------- (a) GL renderer, default path
    sh = ["--sh-degree", str(deg)]
    ours, infos = run_renderer(args.renderer, scene, args.profile, eyes, out, "gl", W, H, sh)

    # ---------------------------------------------------------------- (b) gsplat
    P = gslib.to_torch(gslib.load_ply(args.ply))
    n = P["means"].shape[0]
    to8 = lambda im: (im.clamp(0, 1) * 255.0 + 0.5).floor().clamp(0, 255).byte().cpu().numpy()

    def gsplat_views(scr: dict, eye_list: list[dict], degree: int, with_clamped: bool):
        """gsplat renders for the eyes: colours from gsplat's own SH evaluation (sh_degree=degree).
        with_clamped: also a render with the SH colours clamped to [0, 1] (attribution passes); those
        colours come from gsplat.spherical_harmonics, the function gsplat uses internally."""
        full, clamped = [], []
        coeffs = torch.cat([P["sh0"], P["shN"]], 1)[:, :(degree + 1) ** 2, :]
        with torch.no_grad():
            for e in eye_list:
                w2c, K = gslib.offaxis_camera(e["eye_map"], scr, W, H)
                w2c_t, K_t = torch.from_numpy(w2c).cuda(), torch.from_numpy(K).cuda()
                img, _alpha, _ = gslib.render(P, w2c_t, K_t, W, H, sh_degree=degree, bg=[0.0, 0.0, 0.0])
                full.append(to8(img))
                if with_clamped:
                    dirs = torch.nn.functional.normalize(
                        P["means"] - torch.as_tensor(e["eye_map"], dtype=torch.float32, device=P["means"].device), dim=-1)
                    colors = (spherical_harmonics(degree, dirs, coeffs) + 0.5).clamp(0.0, 1.0)
                    img, _alpha, _ = gslib.render(P, w2c_t, K_t, W, H, colors=colors, bg=[0.0, 0.0, 0.0])
                    clamped.append(to8(img))
        return full, clamped

    ref, ref_c01 = gsplat_views(screen, eyes, deg, not args.no_diagnostics)
    for e, r8 in zip(eyes, ref):
        cv2.imwrite(str(out / f"{e['name']}_gsplat.png"), cv2.cvtColor(r8, cv2.COLOR_RGB2BGR))
    overbright_pct = 100.0 * float(((0.5 + C0 * P["sh0"][:, 0, :]) > 1.0).any(dim=1).float().mean())

    # ---------------------------------------------------------------- tilted window (synthetic)
    tilt_rows = []
    if not args.no_tilt_check:
        tdir = out / "tilted"
        tdir.mkdir(parents=True, exist_ok=True)
        tmeta = tilted_meta(meta, *TILT_DEG)
        tmeta_path = tdir / "scene_meta_tilted.json"
        tmeta_path.write_text(json.dumps(tmeta, indent=1))
        tscene = tdir / "scene_tilted.gsw"
        res = subprocess.run([sys.executable, str(RENDERER_DIR / "pack.py"), "--ply", str(args.ply), "--meta", str(tmeta_path),
                              "--profile", str(args.profile), "--out", str(tscene), "--sh-degree", "1"],
                             capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError("pack.py failed for the tilted window:\n" + res.stderr)
        tdeg = int(packer.read_gsw(tscene)["sh_degree"])   # 1 when the PLY has degree-1 coefficients
        Mt = np.asarray(tmeta["window"]["map_from_screen"], float)
        teyes = [dict(e) for e in eyes if e["name"] in ("center", "near_right_high", "far_left_high")]
        for e in teyes:
            e["eye_map"] = (Mt @ np.append(e["eye"], 1.0))[:3]
        tref, _ = gsplat_views(screen_of(tmeta), teyes, tdeg, False)
        tsh = ["--sh-degree", str(tdeg)]
        tours, _ = run_renderer(args.renderer, tscene, args.profile, teyes, tdir, "gl", W, H, tsh)
        try:
            tdiag, _ = run_renderer(args.renderer, tscene, args.profile, teyes, tdir, "extent333_f16", W, H,
                                    tsh + ["--extent", "3.33", "--diag-float-target"])
        except RuntimeError:
            tdiag = [None] * len(teyes)   # no colour-buffer-float extension
        for e, a, dg, r8 in zip(teyes, tours, tdiag, tref):
            m = metrics(a, r8)
            side_by_side(a, r8, f"GL, TILTED window (synthetic), SH{tdeg}  eye_screen=({e['eye'][0]:+.3f}, {e['eye'][1]:+.3f}, {e['eye'][2]:+.3f})",
                         f"gsplat (sh_degree={tdeg}), same tilted off-axis camera", args.diff_gain,
                         out / f"tilt_{e['name']}_vs_gsplat.png", f"PSNR {m['psnr_db']} dB  max {m['max_abs_diff_8bit']}")
            tilt_rows.append({"name": e["name"], "eye_screen": [round(float(v), 4) for v in e["eye"]], "sh_degree": tdeg,
                              "default_path": m, "extent333_f16": None if dg is None else metrics(dg, r8)})
        tscene.unlink()
        for f in tdir.glob("*.png"):
            f.unlink()
    del P
    torch.cuda.empty_cache()

    report = {
        "ply": str(args.ply), "meta": str(args.meta), "profile": str(args.profile), "num_gaussians": int(n),
        "resolution_px": [W, H], "sh_degree": deg,
        "reference": f"gslib.render(sh_degree={deg}): colours evaluated by gsplat from the SH coefficients",
        "tilt_check_deg_yaw_tilt_roll": None if args.no_tilt_check else list(TILT_DEG), "tilt_check": tilt_rows,
        "renderer_settings": {"extent_sigma": infos[0]["extent_sigma"], "sort": infos[0]["sort"]},
        "window_status": win.get("status"), "eye_volume_status": meta["eye_volume_max"].get("status"),
        "gaussians_with_dc_colour_above_1_pct": round(overbright_pct, 2),
        "vs_gsplat": [], "sort": [], "diagnostics": [],
    }
    for e, a, b, info in zip(eyes, ours, ref, infos):
        m = metrics(a, b)
        side_by_side(a, b, f"GL renderer (fixed sort)  eye_screen=({e['eye'][0]:+.3f}, {e['eye'][1]:+.3f}, {e['eye'][2]:+.3f}) m",
                     f"gsplat (same off-axis camera, sh_degree={deg})", args.diff_gain, out / f"{e['name']}_vs_gsplat.png",
                     f"PSNR {m['psnr_db']} dB  max {m['max_abs_diff_8bit']}")
        report["vs_gsplat"].append({"name": e["name"], "desc": e["desc"], "eye_screen": [round(float(v), 4) for v in e["eye"]],
                                    "eye_map": [round(float(v), 4) for v in e["eye_map"]], **m,
                                    "gl_render_ms_first_frame_incl_readback_setup": info["render_ms"]})

    # ---------------------------------------------------------------- fixed vs per-frame sort
    for mode, what in (("z", "per-frame sort by screen-frame z"), ("dist", "per-frame sort by distance from the eye")):
        imgs, sinfos = run_renderer(args.renderer, scene, args.profile, eyes, out, f"sort_{mode}", W, H, sh + ["--sort", mode])
        for e, a, b, r8, si in zip(eyes, ours, imgs, ref, sinfos):
            m = metrics(a, b)
            mg = metrics(b, r8)
            side_by_side(a, b, "fixed (offline) sort", what, args.diff_gain, out / f"{e['name']}_fixed_vs_{mode}.png",
                         f"max {m['max_abs_diff_8bit']}  changed {m['pixels_changed_pct']}%")
            report["sort"].append({"name": e["name"], "eye_screen": [round(float(v), 4) for v in e["eye"]], "order": mode,
                                   "fixed_vs_order": m, "order_vs_gsplat_psnr_db": mg["psnr_db"],
                                   "cpu_sort_ms": si["sort_ms"]})

    # ---------------------------------------------------------------- attribution of the residual
    if not args.no_diagnostics:
        # (tag, description, extra renderer options, reference: False = gsplat, True = gsplat with colours clamped to [0, 1])
        passes = [
            ("extent333_f16", "extent 3.33 sigma + RGBA16F blending: no cut-off, no 8-bit effects", ["--extent", "3.33", "--diag-float-target"], False),
            ("f16", "default extent + RGBA16F blending: adds the quad cut-off", ["--diag-float-target"], False),
            ("clamp01", "default extent, RGBA8, colours clamped to [0,1] on BOTH sides: cut-off + 8-bit rounding", ["--set", "render.color_clamp_max=1"], True),
            ("extent333", "extent 3.33 sigma, RGBA8", ["--extent", "3.33"], False),
            ("rgb10a2", "default extent, RGB10_A2 target (10-bit fixed point, ES 3.0 core)", ["--target", "rgb10_a2"], False),
            ("rgb10a2_clamp01", "default extent, RGB10_A2, colours clamped to [0,1] on BOTH sides", ["--target", "rgb10_a2", "--set", "render.color_clamp_max=1"], True),
        ]
        for e, r8, rc in zip(eyes, ref, ref_c01):
            report["diagnostics"].append({"pass": "gsplat_clamp01_vs_gsplat", "name": e["name"],
                                          "what": "gsplat with colours clamped to [0,1] vs gsplat: how much the map relies on colours > 1",
                                          **metrics(rc, r8)})
        for tag, what, extra, use_c01 in passes:
            try:
                imgs, _ = run_renderer(args.renderer, scene, args.profile, eyes, out, tag, W, H, sh + extra)
            except RuntimeError as ex:
                report["diagnostics"].append({"pass": tag, "what": what, "error": str(ex).splitlines()[-1]})
                continue
            for e, a, r8 in zip(eyes, imgs, ref_c01 if use_c01 else ref):
                report["diagnostics"].append({"pass": tag, "what": what, "name": e["name"], **metrics(a, r8)})
                if tag == "extent333_f16":
                    side_by_side(a, r8, "GL, extent 3.33 + RGBA16F (diagnostic)", "gsplat", 32,
                                 out / f"{e['name']}_diag_extent333_f16_vs_gsplat.png")

    (out / "report.json").write_text(json.dumps(report, indent=1))
    if not args.keep_scene:
        scene.unlink()

    # ---------------------------------------------------------------- console / markdown summary
    lines = ["# C1 comparison: GL renderer vs gsplat", "",
             f"- PLY: `{args.ply}` ({n} Gaussians), {W}x{H}, SH degree {deg} (colours evaluated by gsplat itself), black background",
             f"- renderer: extent {infos[0]['extent_sigma']} sigma, fixed offline sort; window / eye volume status: "
             f"{win.get('status')} / {meta['eye_volume_max'].get('status')}", "",
             "## GL renderer (default path) vs gsplat", "",
             "| position | eye_screen [m] | PSNR [dB] | mean abs (8-bit) | mean signed (GL - gsplat) | max abs | p99 abs | px diff>2 [%] |",
             "|---|---|---|---|---|---|---|---|"]
    for r in report["vs_gsplat"]:
        lines.append(f"| {r['name']} | {r['eye_screen']} | {r['psnr_db']} | {r['mean_abs_diff_8bit']} | {r['mean_signed_diff_8bit']} "
                     f"| {r['max_abs_diff_8bit']} | {r['p99_abs_diff_8bit']} | {r['pixels_diff_gt2_pct']} |")
    if tilt_rows:
        lines += ["", f"## Tilted window check (synthetic window: yaw {TILT_DEG[0]}, tilt {TILT_DEG[1]}, roll {TILT_DEG[2]} deg; "
                      f"SH degree {tilt_rows[0]['sh_degree']})", "",
                  "| position | default path PSNR [dB] | mean abs | max abs | 3.33 sigma + RGBA16F PSNR [dB] | mean abs | max abs |",
                  "|---|---|---|---|---|---|---|"]
        for r in tilt_rows:
            m, dg = r["default_path"], r["extent333_f16"]
            tail = "n/a | | " if dg is None else f"{dg['psnr_db']} | {dg['mean_abs_diff_8bit']} | {dg['max_abs_diff_8bit']}"
            lines.append(f"| {r['name']} | {m['psnr_db']} | {m['mean_abs_diff_8bit']} | {m['max_abs_diff_8bit']} | {tail} |")
    lines += ["", "## Fixed (offline) sort vs per-frame sort", "",
              "| position | per-frame order | PSNR fixed vs order [dB] | mean abs | max abs | px changed [%] | px diff>2 [%] | order vs gsplat PSNR [dB] | CPU sort [ms] |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in report["sort"]:
        m = r["fixed_vs_order"]
        lines.append(f"| {r['name']} | {r['order']} | {m['psnr_db']} | {m['mean_abs_diff_8bit']} | {m['max_abs_diff_8bit']} "
                     f"| {m['pixels_changed_pct']} | {m['pixels_diff_gt2_pct']} | {r['order_vs_gsplat_psnr_db']} | {r['cpu_sort_ms']} |")
    if report["diagnostics"]:
        lines += ["", "## Attribution passes (GL variant vs gsplat; *clamp01 passes use gsplat with colours clamped to [0,1])", "",
                  f"Gaussians whose DC colour exceeds 1.0 in some channel: {report['gaussians_with_dc_colour_above_1_pct']} %", "",
                  "| pass | position | PSNR [dB] | mean abs | max abs | px diff>2 [%] |", "|---|---|---|---|---|---|"]
        for r in report["diagnostics"]:
            if "error" in r:
                lines.append(f"| {r['pass']} | - | failed: {r['error']} | | | |")
            else:
                lines.append(f"| {r['pass']} | {r['name']} | {r['psnr_db']} | {r['mean_abs_diff_8bit']} | {r['max_abs_diff_8bit']} | {r['pixels_diff_gt2_pct']} |")
    text = "\n".join(lines) + "\n"
    (out / "report.md").write_text(text)
    print(text)
    print("written:", out)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("DISPLAY", ":1")
    sys.exit(main())
