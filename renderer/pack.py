#!/usr/bin/env python3
"""pack.py - INRIA 3DGS PLY + scene_meta.json + device_profile.yaml -> renderer binary (.gsw).

What is precomputed (see README.md, "File format"):
  * positions and the 3D covariance (6 unique values) transformed into the SCREEN frame
    (origin = screen centre, +x right, +y up, +z towards the viewer, metres)
  * opacity with the sigmoid applied
  * SH coefficients left in the MAP frame (degree 0 always, degree 1 if requested)
  * per-Gaussian object id (optional "object_id" PLY property, otherwise 0)
  * Gaussians sorted back-to-front by screen-frame z (ascending z: farthest first)

Usage:
  pack.py --ply scene.ply --meta scene_meta.json [--profile device_profile.yaml] --out scene.gsw
  pack.py --inspect scene.gsw

Input checks (each failure is a one-line error, exit code 2):
  * the PLY must have all INRIA properties, at least one Gaussian and 3*K f_rest properties
  * Gaussians with a non-finite position / scale / rotation / opacity / SH value are rejected
    (--drop-nonfinite removes them instead and reports the count)
  * screen size and resolution must be positive
  * scene_meta.json must carry a usable eye_volume_max (finite, min < max, z min > 0); without it
    the renderer's principle-10 soft stop cannot work (--allow-no-eye-volume packs anyway)

The scene must be re-packed whenever window_anchor / map_from_screen (screen pose, tilt)
changes, because positions, covariances and the sort order are baked in the screen frame.

Dependencies: numpy, plyfile, pyyaml only.
"""
from __future__ import annotations

import argparse
import datetime
import json
import struct
import sys
from pathlib import Path

import numpy as np
import yaml
from plyfile import PlyData

MAGIC = b"GSWINDOW"
VERSION = 1
HEADER_BYTES = 256
SECTION_ENTRY_BYTES = 64
ALIGN = 16

# header flags
FLAG_SORTED_BACK_TO_FRONT = 1 << 0   # ascending screen-frame z
FLAG_OPACITY_ACTIVATED = 1 << 1      # sigmoid already applied
FLAG_COV_SCREEN_FRAME = 1 << 2       # positions / covariance are in the screen frame
FLAG_SH_MAP_FRAME = 1 << 3           # SH coefficients are in the map frame
FLAG_HAS_OBJECT_IDS = 1 << 4         # the PLY carried an object_id property (else all 0)
FLAG_EYE_VOLUME_MAX = 1 << 5         # eye_volume_max fields are valid
FLAG_EYE_VOLUME_SEATED = 1 << 6      # eye_volume_seated fields are valid

# section dtypes
DT_F32, DT_F16, DT_U8, DT_U16, DT_U32 = 0, 1, 2, 3, 4
DT_NUMPY = {DT_F32: "<f4", DT_F16: "<f2", DT_U8: "u1", DT_U16: "<u2", DT_U32: "<u4"}


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """q [N,4] in (w,x,y,z) order (any norm) -> R [N,3,3]."""
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((len(q), 3, 3), np.float64)
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - w * z)
    R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y)
    R[:, 2, 1] = 2 * (y * z + w * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


class PackError(Exception):
    """Invalid input: reported as a one-line error (exit code 2)."""


REQUIRED_PROPS = (["x", "y", "z", "opacity"] + [f"f_dc_{i}" for i in range(3)]
                  + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)])


def load_ply(path: Path) -> dict:
    try:
        ply = PlyData.read(str(path))
    except Exception as ex:   # plyfile raises several types for malformed files
        raise PackError(f"cannot read PLY {path}: {ex}") from None
    if "vertex" not in ply:
        raise PackError(f"{path}: no 'vertex' element")
    v = ply["vertex"]
    names = [p.name for p in v.properties]
    missing = [k for k in REQUIRED_PROPS if k not in names]
    if missing:
        raise PackError(f"{path}: missing PLY properties: {', '.join(missing)}")
    n = len(v["x"])
    if n == 0:
        raise PackError(f"{path}: the PLY has no Gaussians")
    f64 = lambda k: np.asarray(v[k], np.float64)
    means = np.stack([f64("x"), f64("y"), f64("z")], 1)
    sh0 = np.stack([f64(f"f_dc_{i}") for i in range(3)], 1)                      # [N,3] (R,G,B)
    rest = sorted((s for s in names if s.startswith("f_rest_")), key=lambda s: int(s.split("_")[-1]))
    if len(rest) % 3 != 0:
        raise PackError(f"{path}: {len(rest)} f_rest properties (must be 3 * K: [R coeffs][G coeffs][B coeffs])")
    if rest:
        k = len(rest) // 3
        # INRIA layout is channel-major: [R coeff 1..K][G coeff 1..K][B coeff 1..K]
        shn = np.stack([f64(r) for r in rest], 1).reshape(n, 3, k).transpose(0, 2, 1)   # [N,K,3]
    else:
        shn = np.zeros((n, 0, 3))
    out = {
        "means": means,
        "sh0": sh0,
        "shN": shn,
        "opacity_logit": f64("opacity"),
        "log_scales": np.stack([f64(f"scale_{i}") for i in range(3)], 1),
        "quats": np.stack([f64(f"rot_{i}") for i in range(4)], 1),
        "has_object_id": "object_id" in names,
    }
    out["object_id"] = np.asarray(v["object_id"]).astype(np.int64) if out["has_object_id"] else np.zeros(n, np.int64)
    return out


def box(meta: dict, key: str):
    """Returns (min, max) of <key>.screen_frame, None if absent. Raises PackError if it is unusable."""
    b = (meta.get(key) or {}).get("screen_frame")
    if not b:
        return None
    try:
        lo, hi = np.asarray(b["min"], np.float64), np.asarray(b["max"], np.float64)
    except (KeyError, TypeError, ValueError):
        raise PackError(f"{key}.screen_frame must have numeric 'min' and 'max'") from None
    if lo.shape != (3,) or hi.shape != (3,) or not (np.isfinite(lo).all() and np.isfinite(hi).all()):
        raise PackError(f"{key}.screen_frame: min / max must be three finite numbers each")
    if not (hi > lo).all():
        raise PackError(f"{key}.screen_frame: min {lo.tolist()} must be below max {hi.tolist()} on every axis")
    if lo[2] <= 0:
        raise PackError(f"{key}.screen_frame: z min {lo[2]} must be > 0 (the eye is in front of the screen)")
    return lo, hi


def read_gsw(path: Path) -> dict:
    """Read a .gsw file back (used by --inspect and by tools/compare_gsplat.py)."""
    raw = Path(path).read_bytes()
    magic, version, header_bytes, nsec, entry_bytes, count, flags, sh_degree = struct.unpack_from("<8sIIIIQII", raw, 0)
    if magic != MAGIC:
        raise ValueError("not a .gsw file")
    w_m, h_m, rw, rh = struct.unpack_from("<2f2I", raw, 40)
    out = {
        "version": version, "count": count, "flags": flags, "sh_degree": sh_degree,
        "screen_size_m": [w_m, h_m], "resolution_px": [rw, rh],
        "map_from_screen": np.array(struct.unpack_from("<16f", raw, 56), np.float32).reshape(4, 4),
        "eye_volume_max": np.array(struct.unpack_from("<6f", raw, 120), np.float32).reshape(2, 3),
        "eye_volume_seated": np.array(struct.unpack_from("<6f", raw, 144), np.float32).reshape(2, 3),
        "bbox": np.array(struct.unpack_from("<6f", raw, 168), np.float32).reshape(2, 3),
        "sections": {},
    }
    for i in range(nsec):
        sid, dt, comps, _fl, off, nbytes = struct.unpack_from("<4sIIIQQ", raw, header_bytes + i * entry_bytes)
        scale = np.array(struct.unpack_from("<4f", raw, header_bytes + i * entry_bytes + 32))
        bias = np.array(struct.unpack_from("<4f", raw, header_bytes + i * entry_bytes + 48))
        arr = np.frombuffer(raw, DT_NUMPY[dt], count=nbytes // np.dtype(DT_NUMPY[dt]).itemsize, offset=off).reshape(-1, comps)
        name = sid.decode().strip()
        if name == "META":
            out["meta"] = json.loads(arr.tobytes().decode("utf-8"))
            continue
        if dt in (DT_F32, DT_F16) or not (np.all(scale == 1) and np.all(bias == 0)):
            idx = np.arange(comps) if comps <= 4 else np.zeros(comps, int)
            arr = arr.astype(np.float32) * scale[idx].astype(np.float32) + bias[idx].astype(np.float32)
        out["sections"][name] = arr
    return out


def inspect(path: Path) -> int:
    g = read_gsw(path)
    z = g["sections"]["POS"][:, 2]
    info = {
        "file": str(path), "version": g["version"], "count": g["count"], "flags": hex(g["flags"]),
        "sh_degree": g["sh_degree"], "screen_size_m": g["screen_size_m"], "resolution_px": g["resolution_px"],
        "map_from_screen": g["map_from_screen"].round(5).tolist(),
        "eye_volume_max": g["eye_volume_max"].round(4).tolist(),
        "eye_volume_seated": g["eye_volume_seated"].round(4).tolist(),
        "bbox": g["bbox"].round(4).tolist(),
        "sections": {k: [str(v.dtype), list(v.shape)] for k, v in g["sections"].items()},
        "sorted_back_to_front": bool(np.all(np.diff(z) >= 0)),
        "meta": g.get("meta"),
    }
    print(json.dumps(info, indent=1))
    return 0


def main() -> int:
    try:
        return run()
    except PackError as ex:
        print(f"error: {ex}", file=sys.stderr)
        return 2


def run() -> int:
    here = Path(__file__).resolve().parent
    if len(sys.argv) == 3 and sys.argv[1] == "--inspect":
        return inspect(Path(sys.argv[2]))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ply", required=True, type=Path)
    ap.add_argument("--meta", required=True, type=Path, help="scene_meta.json")
    ap.add_argument("--profile", type=Path, default=here / "device_profile.yaml")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--sh-degree", type=int, default=None, help="SH bands to store (0 or 1); default: profile pack.sh_degree_stored")
    ap.add_argument("--float", dest="float_format", default=None, choices=["fp32", "fp16"])
    ap.add_argument("--drop-nonfinite", action="store_true",
                    help="remove Gaussians with non-finite values instead of rejecting the PLY")
    ap.add_argument("--allow-no-eye-volume", action="store_true",
                    help="pack although scene_meta.json has no eye_volume_max (the renderer's soft stop is then OFF)")
    args = ap.parse_args()

    try:
        meta = json.loads(args.meta.read_text())
    except (OSError, ValueError) as ex:
        raise PackError(f"cannot read {args.meta}: {ex}") from None
    try:
        prof = yaml.safe_load(args.profile.read_text()) or {}
    except (OSError, yaml.YAMLError) as ex:
        raise PackError(f"cannot read {args.profile}: {ex}") from None
    ppack = prof.get("pack", {}) or {}
    pscreen = prof.get("screen", {}) or {}

    float_format = args.float_format or ppack.get("float_format", "fp32")
    if float_format != "fp32":
        print("error: only fp32 is implemented (fp16 is reserved in the format, stage C5)", file=sys.stderr)
        return 2
    sh_degree = args.sh_degree if args.sh_degree is not None else int(ppack.get("sh_degree_stored", 1))
    if sh_degree not in (0, 1):
        print("error: --sh-degree must be 0 or 1", file=sys.stderr)
        return 2

    # ------------------------------------------------------------------ window / screen
    win = meta.get("window")
    if not isinstance(win, dict) or "map_from_screen" not in win:
        raise PackError("scene_meta.json has no window.map_from_screen")
    mscreen = win.get("screen") or {}
    M = np.asarray(win["map_from_screen"], np.float64)
    if M.shape != (4, 4) or not np.isfinite(M).all():
        raise PackError("window.map_from_screen must be a finite 4x4 matrix")
    if abs(np.linalg.det(M[:3, :3])) < 1e-9:
        raise PackError("window.map_from_screen is singular")
    A = M[:3, :3]
    if not np.allclose(A @ A.T, np.eye(3), atol=1e-4) or np.linalg.det(A) < 0:
        print("warning: map_from_screen is not a proper rotation (scale/shear/reflection); "
              "the covariance is transformed with the full linear part, check the result", file=sys.stderr)
    S = np.linalg.inv(M)                 # screen_from_map
    Rs, ts = S[:3, :3], S[:3, 3]
    if "screen_from_map" in win and not np.allclose(S, np.asarray(win["screen_from_map"]), atol=1e-4):
        print("warning: window.screen_from_map is not the inverse of window.map_from_screen; using the inverse", file=sys.stderr)
    # consistency with window_anchor (informative only: map_from_screen is authoritative)
    anc = win.get("window_anchor")
    if anc:
        A_anchor = np.stack([anc["right"], anc["up"], anc["normal_towards_viewer"]], 1)
        if not (np.allclose(A_anchor, A, atol=1e-4) and np.allclose(anc["center_m"], M[:3, 3], atol=1e-4)):
            print("warning: window_anchor and map_from_screen disagree; map_from_screen is used", file=sys.stderr)

    def pick(key, cast):
        pv, mv = pscreen.get(key), mscreen.get(key)
        if pv is None:
            if mv is None:
                raise PackError(f"screen.{key} missing in both the device profile and scene_meta.json")
            return cast(mv), "scene_meta"
        if mv is not None and not np.allclose(np.asarray(pv, float), np.asarray(mv, float), rtol=1e-6):
            print(f"warning: screen.{key}: device profile {pv} != scene_meta {mv}; the device profile is used", file=sys.stderr)
        return cast(pv), "device_profile"

    width_m, src_w = pick("width_m", float)
    height_m, _ = pick("height_m", float)
    res, _ = pick("resolution_px", lambda v: [int(v[0]), int(v[1])])
    if not (np.isfinite([width_m, height_m]).all() and width_m > 0 and height_m > 0):
        raise PackError(f"screen size must be positive, got {width_m} x {height_m} m")
    if not (0 < res[0] <= 16384 and 0 < res[1] <= 16384):
        raise PackError(f"screen resolution must be positive (at most 16384), got {res}")

    ev_max = box(meta, "eye_volume_max")          # a present but unusable volume is always an error
    if ev_max is None:
        if not args.allow_no_eye_volume:
            raise PackError("scene_meta.json has no eye_volume_max.screen_frame: the renderer could not limit the eye "
                            "position (principle 10). Add it, or pass --allow-no-eye-volume to pack without it.")
        print("warning: no eye_volume_max.screen_frame (--allow-no-eye-volume): the renderer's eye soft stop will be OFF",
              file=sys.stderr)
    try:
        ev_seated = box(meta, "eye_volume_seated")
    except PackError as ex:                        # optional: only the default start position depends on it
        print(f"warning: {ex}; eye_volume_seated is not stored", file=sys.stderr)
        ev_seated = None

    # ------------------------------------------------------------------ Gaussians
    P = load_ply(args.ply)
    act = (meta.get("ply") or {}).get("activations", {})
    if act:
        expect = {"opacity": "sigmoid", "scale": "exp"}
        for k, want in expect.items():
            if want not in str(act.get(k, want)):
                raise PackError(f"unsupported activation in scene_meta ply.activations.{k}: {act.get(k)}")
        if "w,x,y,z" not in str(act.get("rotation", "w,x,y,z")).replace(" ", ""):
            raise PackError(f"unsupported quaternion order: {act.get('rotation')}")

    # Non-finite values (NaN / inf in any parameter, or a scale whose exp overflows) and zero
    # quaternions would reach the GPU as NaN, where the behaviour is undefined.
    n_in = len(P["means"])
    with np.errstate(over="ignore", invalid="ignore"):
        ok = (np.isfinite(P["means"]).all(1) & np.isfinite(np.exp(2.0 * P["log_scales"])).all(1)
              & np.isfinite(P["quats"]).all(1) & (np.linalg.norm(P["quats"], axis=1) > 1e-12)
              & np.isfinite(P["opacity_logit"]) & np.isfinite(P["sh0"]).all(1)
              & np.isfinite(P["shN"]).reshape(n_in, -1).all(1))
    num_bad = int((~ok).sum())
    if num_bad:
        if not args.drop_nonfinite:
            raise PackError(f"{num_bad} of {len(ok)} Gaussians have non-finite values (first index {int(np.argmin(ok))}); "
                            "fix the PLY or pass --drop-nonfinite to remove them")
        print(f"warning: dropped {num_bad} of {len(ok)} Gaussians with non-finite values (--drop-nonfinite)", file=sys.stderr)
        for k in ("means", "sh0", "shN", "opacity_logit", "log_scales", "quats", "object_id"):
            P[k] = P[k][ok]
        if len(P["means"]) == 0:
            raise PackError("no finite Gaussian is left")
    n = len(P["means"])

    pos_s = P["means"] @ Rs.T + ts                                   # screen frame
    R = quat_to_rotmat(P["quats"])
    s = np.exp(P["log_scales"])
    RS = R * s[:, None, :]
    cov_map = RS @ RS.transpose(0, 2, 1)
    cov_s = Rs @ cov_map @ Rs.T                                       # screen frame
    cov6 = np.stack([cov_s[:, 0, 0], cov_s[:, 0, 1], cov_s[:, 0, 2],
                     cov_s[:, 1, 1], cov_s[:, 1, 2], cov_s[:, 2, 2]], 1)
    opacity = 1.0 / (1.0 + np.exp(-P["opacity_logit"]))

    if sh_degree >= 1 and P["shN"].shape[1] < 3:
        print("warning: the PLY has no degree-1 SH; storing degree 0 only", file=sys.stderr)
        sh_degree = 0

    obj = P["object_id"]
    if obj.min() < 0 or obj.max() > 65535:
        raise PackError("object_id must fit in uint16")

    # fp32 payload, then sort on the float32 z that the renderer will see (stable -> deterministic)
    pos32 = pos_s.astype("<f4")
    order = np.argsort(pos32[:, 2], kind="stable")                    # ascending z = back to front
    sections = [
        (b"POS ", DT_F32, 3, pos32[order]),
        (b"COV ", DT_F32, 6, cov6.astype("<f4")[order]),
        (b"OPAC", DT_F32, 1, opacity.astype("<f4")[order].reshape(-1, 1)),
        (b"SH0 ", DT_F32, 3, P["sh0"].astype("<f4")[order]),
    ]
    if sh_degree >= 1:
        # [N, 3 coeffs, 3 channels] -> 9 floats: (c1.rgb, c2.rgb, c3.rgb)
        sections.append((b"SH1 ", DT_F32, 9, P["shN"][:, :3, :].reshape(n, 9).astype("<f4")[order]))
    sections.append((b"OBJ ", DT_U16, 1, obj.astype("<u2")[order].reshape(-1, 1)))
    # provenance (free-form UTF-8 JSON; loaders may ignore it)
    provenance = {
        "packer": "gs_window/renderer/pack.py", "format_version": VERSION,
        "packed_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ply": str(args.ply), "ply_bytes": args.ply.stat().st_size,
        "meta": str(args.meta), "meta_status": meta.get("status"), "session": meta.get("session"),
        "window_status": win.get("status"), "profile": str(args.profile),
        "profile_status": prof.get("status"), "device": (prof.get("device") or {}).get("name"),
        "float_format": float_format, "sort_key": "screen-frame z of the centre (float32), ascending, stable",
    }
    meta_blob = np.frombuffer(json.dumps(provenance).encode("utf-8"), np.uint8).reshape(-1, 1)
    sections.append((b"META", DT_U8, 1, meta_blob))

    flags = FLAG_SORTED_BACK_TO_FRONT | FLAG_OPACITY_ACTIVATED | FLAG_COV_SCREEN_FRAME | FLAG_SH_MAP_FRAME
    if P["has_object_id"]:
        flags |= FLAG_HAS_OBJECT_IDS
    if ev_max is not None:
        flags |= FLAG_EYE_VOLUME_MAX
    if ev_seated is not None:
        flags |= FLAG_EYE_VOLUME_SEATED
    zero3 = np.zeros(3)
    ev_max_v = ev_max or (zero3, zero3)
    ev_seated_v = ev_seated or (zero3, zero3)
    bbox = (pos32.min(0), pos32.max(0))
    if not (np.isfinite(pos32).all() and np.isfinite(cov6.astype("<f4")).all()):
        raise PackError("positions / covariance overflow float32 after the transform into the screen frame")
    num_front = int((pos32[:, 2] > 0).sum())
    if num_front:
        # Principle 3 puts the scene at z < 0. Gaussians in front of the screen plane are rendered
        # correctly, but they appear in front of the glass; whether that is intended is a map-side decision.
        print(f"warning: {num_front} of {n} Gaussians ({100.0 * num_front / n:.1f} %) are in front of the screen plane "
              f"(screen z > 0, up to {float(pos32[:, 2].max()):.3f} m); check window_anchor if that is not intended",
              file=sys.stderr)

    # ------------------------------------------------------------------ header (256 bytes, little-endian)
    hdr = struct.pack("<8sIIIIQII", MAGIC, VERSION, HEADER_BYTES, len(sections), SECTION_ENTRY_BYTES, n, flags, sh_degree)
    hdr += struct.pack("<2f2I", width_m, height_m, res[0], res[1])
    hdr += struct.pack("<16f", *M.reshape(-1))                        # row-major
    for lo, hi in (ev_max_v, ev_seated_v, bbox):
        hdr += struct.pack("<6f", *lo, *hi)
    assert len(hdr) == 192, len(hdr)
    hdr += b"\0" * (HEADER_BYTES - len(hdr))

    table_bytes = SECTION_ENTRY_BYTES * len(sections)
    offset = HEADER_BYTES + table_bytes
    table, blobs = b"", []
    for sid, dt, comps, arr in sections:
        offset = (offset + ALIGN - 1) // ALIGN * ALIGN
        raw = np.ascontiguousarray(arr.astype(DT_NUMPY[dt], copy=False)).tobytes()
        assert sid == b"META" or len(raw) == n * comps * np.dtype(DT_NUMPY[dt]).itemsize
        # decode rule: value = stored * scale[c] + bias[c]   (identity for fp32)
        table += struct.pack("<4sIIIQQ4f4f", sid, dt, comps, 0, offset, len(raw), 1, 1, 1, 1, 0, 0, 0, 0)
        blobs.append((offset, raw))
        offset += len(raw)
    assert len(table) == table_bytes

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(hdr)
        f.write(table)
        for off, raw in blobs:
            f.write(b"\0" * (off - f.tell()))
            f.write(raw)
        size = f.tell()

    info = {
        "out": str(args.out), "bytes": size, "count": n, "sh_degree_stored": sh_degree, "float_format": float_format,
        "screen": {"width_m": width_m, "height_m": height_m, "resolution_px": res, "source": src_w},
        "bbox_screen_min": [round(float(x), 4) for x in bbox[0]], "bbox_screen_max": [round(float(x), 4) for x in bbox[1]],
        "num_in_front_of_screen_plane(z>0)": num_front, "num_dropped_nonfinite": num_bad,
        "eye_volume_max": None if ev_max is None else [ev_max[0].tolist(), ev_max[1].tolist()],
        "has_object_ids": bool(P["has_object_id"]),
        "sections": [s[0].decode().strip() for s in sections],
        "flags": hex(flags),
    }
    print(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
