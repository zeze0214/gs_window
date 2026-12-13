"""Software latency from a lat_run.sh recording (report Section 6.3 and Table 5).

Every eye sample in ~/gs_window/latency/sender_<backend>.csv (frame read and send time, from EYE_TIMING_LOG) is
matched with the first renderer frame that used it, found by its eye time stamp in stats_<backend>.pcap (the
per-frame statistics the renderer sends after each swap). Prints the median, mean, p95 and range of each stage,
for the NPU run and the CPU run.

    ~/qai/bin/python lat_analyze.py
"""
import json, struct, sys, os
import numpy as np

OUT = os.path.expanduser("~/gs_window/latency")

def read_pcap(path):
    pk = []
    with open(path, "rb") as f:
        hdr = f.read(24)
        if len(hdr) < 24:
            return pk
        magic, = struct.unpack("<I", hdr[:4])
        nano = magic == 0xa1b23c4d
        link, = struct.unpack("<I", hdr[20:24])
        while True:
            h = f.read(16)
            if len(h) < 16:
                break
            sec, frac, incl, _ = struct.unpack("<IIII", h)
            data = f.read(incl)
            ts = sec + frac / (1e9 if nano else 1e6)
            off = 14 if link == 1 else (16 if link == 113 else 4)   # ethernet / linux cooked / null
            ihl = (data[off] & 0x0F) * 4
            payload = data[off + ihl + 8:]
            try:
                pk.append((ts, json.loads(payload)))
            except Exception:
                pass
    return pk

def stats(a):
    a = np.asarray(a)
    return f"n={len(a):5d}  min {a.min():6.1f}  median {np.median(a):6.1f}  mean {a.mean():6.1f}  p95 {np.percentile(a, 95):6.1f}  max {a.max():6.1f} ms"

for be, label in (("litert", "NPU"), ("litert-cpu", "CPU")):
    sp, pp = f"{OUT}/sender_{be}.csv", f"{OUT}/stats_{be}.pcap"
    if not (os.path.exists(sp) and os.path.exists(pp)):
        print(f"== {label}: no data"); continue
    rows = np.genfromtxt(sp, delimiter=",", names=True)
    rows = np.atleast_1d(rows)
    send = {int(round(r["t_sent"] * 1e5)): r for r in rows}
    frames = {}
    for ts, d in read_pcap(pp):
        if d.get("type") == "gsw_frame":
            frames.setdefault(d["frame"], (ts, d))          # loopback may show a packet twice
    first = {}                                             # eye sample -> first frame drawn with it
    for fr in sorted(frames):
        ts, d = frames[fr]
        k = int(round(d["eye_t"] * 1e5))
        if k in send and k not in first:
            first[k] = (ts, d)
    totbuf = []
    trk, wait_render, total, buf, rcpu, rgpu, rswap, fms = [], [], [], [], [], [], [], []
    for k, (ts, d) in first.items():
        r = send[k]
        if r["valid"] != 1:
            continue
        trk.append((r["t_sent"] - r["t_cap"]) * 1000)
        wait_render.append((ts - r["t_sent"]) * 1000)
        total.append((ts - r["t_cap"]) * 1000)
        if 0 <= r["buf_age_ms"] < 500:
            buf.append(r["buf_age_ms"]); totbuf.append(total[-1] + r["buf_age_ms"])
        rcpu.append(d["cpu_ms"]); rgpu.append(d["gpu_ms"]); rswap.append(d["swap_ms"]); fms.append(d["frame_ms"])
    valid = 100 * np.mean(rows["valid"]) if len(rows) else 0
    print(f"== {label} ({be}): {len(rows)} eye samples, face found {valid:.0f} %, {len(frames)} renderer frames, matched {len(total)}")
    if not total:
        continue
    print("  frame read -> eye sent (model+3D+filter)   " + stats(trk))
    print("    of which landmark model (track_ms)       " + stats(rows["track_ms"][rows["valid"] == 1]))
    print("  eye sent -> frame swapped (wait+render)    " + stats(wait_render))
    print("  TOTAL frame read -> frame swapped          " + stats(total))
    if buf:
        print("  (extra) frame age in camera buffer at read " + stats(buf))
        print("  TOTAL incl. buffer age                     " + stats(totbuf))
    print(f"  renderer per frame (median): cpu {np.median(rcpu):.1f}  gpu {np.median(rgpu):.1f}  swap {np.median(rswap):.1f}  frame {np.median(fms):.1f} ms  ({1000 / np.median(fms):.1f} fps)")
