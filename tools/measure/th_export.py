"""Writes ~/gs_window/latency/export_thermal.csv from a th_run.sh recording: one row for each interval between two
readings, with its start time, the CPU, GPU, NPU and skin temperature, the renderer fps in that interval and the
allowed GPU maximum clock (the data of Figure 10).

    ~/qai/bin/python th_export.py
"""
import json, os, struct
import numpy as np
OUT = os.path.expanduser("~/gs_window/latency")
th = np.genfromtxt(f"{OUT}/thermal.csv", delimiter=",", names=True)
ts, seen = [], set()
with open(f"{OUT}/thermal_stats.pcap", "rb") as f:
    f.read(24)
    while True:
        h = f.read(16)
        if len(h) < 16:
            break
        sec, us, incl, _ = struct.unpack("<IIII", h)
        data = f.read(incl)
        try:
            d = json.loads(data[14 + (data[14] & 0x0F) * 4 + 8:])
        except Exception:
            continue
        if d.get("type") == "gsw_frame" and d["frame"] not in seen:
            seen.add(d["frame"]); ts.append(sec + us / 1e6)
ts = np.sort(np.array(ts))
with open(f"{OUT}/export_thermal.csv", "w") as o:
    o.write("t_s,cpu_c,gpu_c,npu_c,skin_c,fps,gpu_max_mhz\n")
    for i in range(len(th) - 1):
        a, b = th["t"][i], th["t"][i + 1]
        n = np.searchsorted(ts, b) - np.searchsorted(ts, a)
        o.write(f"{a - th['t'][0]:.1f},{th['cpu_max_mC'][i] / 1000:.1f},{th['gpu_max_mC'][i] / 1000:.1f},{th['npu_max_mC'][i] / 1000:.1f},"
                f"{th['skin_mC'][i] / 1000:.1f},{n / (b - a):.1f},{th['gpu_max_hz'][i] / 1e6:.0f}\n")
print("rows", len(th) - 1)
