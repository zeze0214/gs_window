"""Table and chart from a stability_record.py CSV: jitter while holding still, and NPU - CPU difference per frame.

Per segment and backend (hold phase only):
  found %        frames with a face
  jitter x/y/z   std (mm) of the raw eye position around its 1 s moving average (that removes slow drift,
                 breathing and sway; what is left is frame-to-frame noise); 'filt' = after the One Euro filter
  theory z       depth std expected from 0.7 px landmark noise at that distance (geometry.depth_sigma)
  eye px noise   noise of one eye centre implied by the eye-distance jitter: std(ipd_px) / sqrt(2)
                 (geometry.py assumes 0.7 px)
  jump p95       95th percentile of the raw 3D step between consecutive frames (mm)
NPU - CPU on the same frames (both found a face):
  bias x/y/z     mean difference (mm), spread = its std, eye px = mean distance between the two eye centres (px)

    python stability_report.py stability.csv          # writes stability_summary.csv and stability.png
"""
import csv
import math
import os
import sys
from collections import defaultdict

import numpy as np

AX = "xyz"


WINDOW_S = 1.0   # slow movement (breathing, sway: below about 0.5 Hz) is removed with a moving average this long


def detrended_std(t, v):
    """Std of v around its centred moving average (WINDOW_S), samples within half a window of either end dropped.
    The residual of an N-sample mean is scaled by sqrt(N / (N - 1)) so white noise comes out at its own std."""
    if len(v) < 10 or t[-1] - t[0] < 2 * WINDOW_S:
        return float("nan")
    res = []
    for i in range(len(v)):
        if t[i] - t[0] < WINDOW_S / 2 or t[-1] - t[i] < WINDOW_S / 2:
            continue
        m = np.abs(t - t[i]) <= WINDOW_S / 2
        n = int(m.sum())
        res.append((v[i] - v[m].mean()) * math.sqrt(n / (n - 1)))
    return float(np.std(res, ddof=1))


def load(path):
    rows = defaultdict(list)          # (segment, backend) -> rows of the hold phase
    order = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["backend"] not in order:
                order.append(r["backend"])
            if r["phase"] == "hold":
                rows[(int(r["segment"]), r["backend"])].append(r)
    return rows, order


def arr(rs, key):
    return np.array([float(r[key]) for r in rs])


def theory_mm(dist_cm):
    try:
        import config
        import geometry as g
        _, cam, viewer = config.load()
        return g.depth_sigma(dist_cm * 10.0, cam, viewer.ipd_mm)
    except Exception:
        return float("nan")


def summarize(rows, order):
    segs = sorted({s for s, _ in rows})
    out = []
    for s in segs:
        ref = order[0]
        dist = int(rows[(s, ref)][0]["dist_cm"]) if rows.get((s, ref)) else None
        by_frame = {}
        for b in order:
            rs = rows.get((s, b), [])
            ok = [r for r in rs if r["valid"] == "1"]
            rec = {"segment": s, "dist_cm": dist, "backend": b, "frames": len(rs),
                   "found_pct": 100 * len(ok) / max(len(rs), 1), "theory_z": theory_mm(dist)}
            if len(ok) >= 5:
                t = arr(ok, "t")
                for k in AX:
                    rec[f"jit_{k}"] = detrended_std(t, arr(ok, f"raw_{k}"))
                    rec[f"filt_{k}"] = detrended_std(t, arr(ok, f"filt_{k}"))
                rec["z_mean"] = float(arr(ok, "raw_z").mean())
                rec["lm_px"] = detrended_std(t, arr(ok, "ipd_px")) / math.sqrt(2)
                fr = arr(ok, "frame").astype(int)
                p = np.stack([arr(ok, f"raw_{k}") for k in AX], 1)
                step = np.linalg.norm(np.diff(p, axis=0), axis=1)[np.diff(fr) == 1]
                rec["jump_med"] = float(np.median(step)) if len(step) else float("nan")
                rec["jump_p95"] = float(np.percentile(step, 95)) if len(step) else float("nan")
                rec["track_ms"] = float(np.median(arr(rs, "track_ms")))
            by_frame[b] = {int(r["frame"]): r for r in ok}
            out.append(rec)
        for b in order[1:]:                      # difference of each other backend against the first, same frames
            common = sorted(set(by_frame[ref]) & set(by_frame[b]))
            rec = next(o for o in out if o["segment"] == s and o["backend"] == b)
            rec["pair_frames"] = len(common)
            if len(common) >= 5:
                A, B = by_frame[ref], by_frame[b]
                for k in AX:
                    d = np.array([float(A[f][f"raw_{k}"]) - float(B[f][f"raw_{k}"]) for f in common])
                    rec[f"bias_{k}"] = float(d.mean())
                    rec[f"spread_{k}"] = float(d.std(ddof=1))
                    rec[f"absdiff_{k}"] = float(np.abs(d).mean())
                px = []
                for f in common:
                    for e in ("l", "r"):
                        px.append(math.hypot(float(A[f][f"{e}x"]) - float(B[f][f"{e}x"]),
                                             float(A[f][f"{e}y"]) - float(B[f][f"{e}y"])))
                rec["eye_px"] = float(np.mean(px))
    return out


def fmt(v, nd=1):
    return "  -" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{nd}f}"


def print_tables(out, order):
    print("\nJITTER while holding still (std around a 1 s moving average, mm; raw = before the One Euro filter)")
    print(f"{'seg':>3} {'cm':>3} {'backend':>8} {'frames':>6} {'found%':>6} {'z cm':>5} | {'x':>5} {'y':>5} {'z':>5} "
          f"{'theory z':>8} | {'filt x':>6} {'filt y':>6} {'filt z':>6} | {'eye px':>6} {'jump p95':>8} {'ms':>5}")
    for r in out:
        print(f"{r['segment']:>3} {r['dist_cm']:>3} {r['backend']:>8} {r['frames']:>6} {r['found_pct']:>6.0f} "
              f"{fmt(r.get('z_mean', float('nan')) / 10):>5} | "
              + " ".join(f"{fmt(r.get(f'jit_{k}')):>5}" for k in AX) + f" {fmt(r['theory_z']):>8} | "
              + " ".join(f"{fmt(r.get(f'filt_{k}')):>6}" for k in AX)
              + f" | {fmt(r.get('lm_px'), 2):>6} {fmt(r.get('jump_p95')):>8} {fmt(r.get('track_ms')):>5}")
    if any("jit_z" not in r or math.isnan(r["jit_z"]) for r in out):
        print(f"  (-: under 10 frames with a face, or a hold shorter than {2 * WINDOW_S:.0f} s)")
    pairs = [r for r in out if "pair_frames" in r]
    if pairs:
        print(f"\n{order[0].upper()} - OTHER on the same frames (mm; bias = mean difference, spread = its std)")
        print(f"{'seg':>3} {'cm':>3} {'vs':>8} {'frames':>6} | {'bias x':>6} {'bias y':>6} {'bias z':>6} | "
              f"{'sprd x':>6} {'sprd y':>6} {'sprd z':>6} | {'eye px':>6}")
        for r in pairs:
            print(f"{r['segment']:>3} {r['dist_cm']:>3} {r['backend']:>8} {r['pair_frames']:>6} | "
                  + " ".join(f"{fmt(r.get(f'bias_{k}'), 2):>6}" for k in AX) + " | "
                  + " ".join(f"{fmt(r.get(f'spread_{k}'), 2):>6}" for k in AX) + f" | {fmt(r.get('eye_px'), 2):>6}")


def per_distance(out, backend, key):
    """Mean over the repeats of each distance."""
    d = defaultdict(list)
    for r in out:
        if r["backend"] == backend and r.get(key) is not None and not math.isnan(r[key]):
            d[r["dist_cm"]].append(r[key])
    return {k: float(np.mean(v)) for k, v in sorted(d.items())}


def chart(out, order, png):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(no matplotlib here: copy the CSV to the laptop for the chart)")
        return
    BLUE, ORANGE, AQUA, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    has_pair = len(order) > 1 and any("bias_z" in r for r in out)
    fig, axes = plt.subplots(1, 2 if has_pair else 1, figsize=(11 if has_pair else 6, 4.2), squeeze=False)
    ax = axes[0, 0]
    dists = sorted({r["dist_cm"] for r in out})
    x = np.arange(len(dists))
    series = [(order[0], "jit_z", BLUE, f"{order[0].upper()} raw")]
    if len(order) > 1:
        series.append((order[1], "jit_z", ORANGE, f"{order[1].upper()} raw"))
    series.append((order[0], "filt_z", AQUA, f"{order[0].upper()} after filter"))
    bw = 0.8 / len(series)
    for i, (b, key, col, lab) in enumerate(series):
        v = per_distance(out, b, key)
        h = [v.get(d, np.nan) for d in dists]
        bars = ax.bar(x - 0.4 + bw * (i + 0.5), h, bw - 0.03, color=col, label=lab, zorder=2)
        for rect, val in zip(bars, h):
            if not math.isnan(val):
                ax.text(rect.get_x() + rect.get_width() / 2, val, f"{val:.1f}", ha="center", va="bottom",
                        fontsize=9, color=INK)
    th = [theory_mm(d) for d in dists]
    ax.scatter(x, th, marker="_", s=900, linewidths=2, color=INK, zorder=3, label="theory (0.7 px eye-centre noise)")
    ax.set_xticks(x, [f"{d} cm" for d in dists])
    ax.set_ylabel("depth jitter, std (mm)")
    ax.set_title("Depth jitter while holding still", loc="left", color=INK)
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    if has_pair:
        ax = axes[0, 1]
        b = order[1]
        cols = {"x": "#6a4ce2", "y": "#f2a600", "z": "#ee7fac"}   # not the backend colours of the left panel
        bw = 0.8 / 3
        for i, k in enumerate(AX):
            v = per_distance(out, b, f"absdiff_{k}")
            h = [v.get(d, np.nan) for d in dists]
            bars = ax.bar(x - 0.4 + bw * (i + 0.5), h, bw - 0.03, color=cols[k], label=k, zorder=2)
            for rect, val in zip(bars, h):
                if not math.isnan(val):
                    ax.text(rect.get_x() + rect.get_width() / 2, val, f"{val:.1f}", ha="center", va="bottom",
                            fontsize=9, color=INK)
        ax.set_xticks(x, [f"{d} cm" for d in dists])
        ax.set_ylabel("mean |difference| (mm)")
        ax.set_title(f"{order[0].upper()} vs {b.upper()} on the same frames", loc="left", color=INK)
        ax.yaxis.grid(True, color=GRID, zorder=0)
        ax.legend(frameon=False, fontsize=9, loc="upper left", title="axis", title_fontsize=9)
    fig.tight_layout()
    fig.savefig(png, dpi=200)
    print("wrote", png)


def main(path):
    rows, order = load(path)
    out = summarize(rows, order)
    print_tables(out, order)
    stem = os.path.splitext(path)[0]
    keys = sorted({k for r in out for k in r}, key=lambda k: (k not in ("segment", "dist_cm", "backend"), k))
    with open(stem + "_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in out:
            w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    print("\nwrote", stem + "_summary.csv")
    chart(out, order, stem + ".png")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "stability.csv")
