"""Per-minute summary of a th_run.sh recording (report Section 6.5).

Prints, for every minute, the hottest CPU, GPU, NPU and skin temperature, the renderer fps (mean and worst second),
the frames over 25 ms, the median CPU and GPU clocks and the lowest allowed GPU maximum clock (it drops when the GPU
is throttled), then one overall line. Reads ~/gs_window/latency/thermal.csv and thermal_stats.pcap.

    ~/qai/bin/python th_analyze.py
"""
import json, os, struct
import numpy as np

OUT = os.path.expanduser("~/gs_window/latency")
th = np.genfromtxt(f"{OUT}/thermal.csv", delimiter=",", names=True)

ts = []
with open(f"{OUT}/thermal_stats.pcap", "rb") as f:
    f.read(24)
    seen = set()
    while True:
        h = f.read(16)
        if len(h) < 16:
            break
        sec, us, incl, _ = struct.unpack("<IIII", h)
        data = f.read(incl)
        ihl = (data[14] & 0x0F) * 4
        try:
            d = json.loads(data[14 + ihl + 8:])
        except Exception:
            continue
        if d.get("type") == "gsw_frame" and d["frame"] not in seen:
            seen.add(d["frame"]); ts.append((sec + us / 1e6, d["frame_ms"], d.get("tracking", True)))
ts = np.array(ts)
t0 = th["t"][0]
print(f"{len(th)} s of temperatures, {len(ts)} renderer frames")
print(" min | CPU max C | GPU C | NPU C | skin C | fps (mean / worst 1 s) | frames >25 ms | CPU MHz (c0/c4/c7) | GPU MHz (max allowed)")
for m in range(int(np.ceil(len(th) / 60))):
    a, b = t0 + 60 * m, t0 + 60 * (m + 1)
    r = th[(th["t"] >= a) & (th["t"] < b)]
    fr = ts[(ts[:, 0] >= a) & (ts[:, 0] < b)] if len(ts) else np.zeros((0, 3))
    if len(r) == 0:
        continue
    secs = np.floor(fr[:, 0] - a).astype(int) if len(fr) else np.array([], int)
    per_s = np.bincount(secs, minlength=int(min(60, b - a))) if len(fr) else np.array([0])
    per_s = per_s[:max(1, len(r) - 1)]
    span = (r["t"][-1] - r["t"][0]) or 1
    fps = len(fr[(fr[:, 0] >= r["t"][0]) & (fr[:, 0] <= r["t"][-1])]) / span if len(fr) else 0
    print(f" {m + 1:3d} | {r['cpu_max_mC'].max() / 1000:9.1f} | {r['gpu_max_mC'].max() / 1000:5.1f} | {r['npu_max_mC'].max() / 1000:5.1f} | "
          f"{r['skin_mC'].max() / 1000:6.1f} | {fps:6.1f} / {per_s.min():3d}            | {int((fr[:, 1] > 25).sum()) if len(fr) else 0:13d} | "
          f"{np.median(r['cpu0_khz']) / 1000:4.0f}/{np.median(r['cpu4_khz']) / 1000:4.0f}/{np.median(r['cpu7_khz']) / 1000:4.0f}      | "
          f"{np.median(r['gpu_hz']) / 1e6:4.0f} ({r['gpu_max_hz'].min() / 1e6:.0f})")
print(f"overall: CPU {th['cpu_max_mC'].min() / 1000:.1f} -> {th['cpu_max_mC'].max() / 1000:.1f} C, GPU {th['gpu_max_mC'].min() / 1000:.1f} -> {th['gpu_max_mC'].max() / 1000:.1f} C, "
      f"fps {len(ts) / (ts[-1, 0] - ts[0, 0]):.1f}, frames >25 ms {int((ts[:, 1] > 25).sum())} of {len(ts)}, "
      f"face tracked in {100 * ts[:, 2].mean():.0f} % of frames")
