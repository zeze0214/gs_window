#!/usr/bin/env python3
"""Phase B: pack delivered PLY files into a compact binary for the web viewer (out/<session>/web/).

Per Gaussian (32 bytes, little endian):
  float32 x, y, z | float32 sx, sy, sz (linear scale) | uint8 r, g, b, a | uint8 qw, qx, qy, qz
Colour is the SH degree-0 term only (0.5 + C0 * f_dc), so the SH0 fine-tuned variants are the
right input. The quaternion is normalised and stored as round(q * 127.5 + 127.5).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
C0 = 0.28209479177387814
PLY_TYPES = {"float": "<f4", "float32": "<f4", "double": "<f8", "uchar": "u1", "uint8": "u1", "int": "<i4", "uint": "<u4",
             "short": "<i2", "ushort": "<u2"}


def read_ply(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        fields, n = [], 0
        while True:
            line = f.readline().decode().strip()
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            elif line.startswith("property"):
                _, t, name = line.split()
                fields.append((name, PLY_TYPES[t]))
            elif line == "end_header":
                break
        return np.frombuffer(f.read(), dtype=np.dtype(fields), count=n)


def pack(v: np.ndarray) -> bytes:
    n = len(v)
    out = np.zeros(n, dtype=np.dtype([("pos", "<f4", 3), ("scale", "<f4", 3), ("rgba", "u1", 4), ("quat", "u1", 4)]))
    out["pos"] = np.stack([v["x"], v["y"], v["z"]], 1)
    out["scale"] = np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], 1))
    rgb = 0.5 + C0 * np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], 1)
    a = 1.0 / (1.0 + np.exp(-v["opacity"].astype(np.float64)))
    out["rgba"] = np.clip(np.concatenate([rgb, a[:, None]], 1) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    q = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], 1).astype(np.float64)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    out["quat"] = np.clip(q * 127.5 + 127.5 + 0.5, 0, 255).astype(np.uint8)
    return out.tobytes()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default="2026-11-13_classroom")
    ap.add_argument("--models", nargs="+", default=["scene_300k_sh0", "scene_100k_sh0", "scene_50k_sh0"])
    args = ap.parse_args()
    src = ROOT / "out" / args.session
    dst = src / "web"
    dst.mkdir(exist_ok=True)
    info = {}
    for m in args.models:
        v = read_ply(src / f"{m}.ply")
        b = pack(v)
        (dst / f"{m}.bin").write_bytes(b)
        info[m] = {"gaussians": int(len(v)), "bytes": len(b)}
        print(m, info[m])
    (dst / "models.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
