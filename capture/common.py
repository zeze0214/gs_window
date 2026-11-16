"""Shared helpers for the D455 capture tools (Phase A) and frame extraction (Phase B).

Keep this module OS-independent: it is imported by extract_frames.py, which also runs
on the Ubuntu desktop in Phase B.
"""
from __future__ import annotations

import contextlib
import datetime as _dt
import json
import os
import re
import shutil
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Project layout (fixed, shared with Phase B)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data"
WORK_ROOT = PROJECT_ROOT / "work"
TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"

# librealsense >= 2.58 records ROS2 rosbag2 (.db3). Older SDKs wrote ROS1 .bag.
RECORDING_EXTS = (".db3", ".bag")
TAKE_RE = re.compile(r"^take(\d+)$")

# Expected stream configuration (section A2 of the task spec).
STREAM_W, STREAM_H, STREAM_FPS = 1280, 720, 15

# Flicker-safe exposure for 60 Hz mains: integer multiples of 1/120 s.
MAINS_HZ = 60
FLICKER_PERIOD_S = 1.0 / (2 * MAINS_HZ)

# Approximate data rate used for disk-space warnings (uncompressed upper bound).
GB_PER_MIN_UNCOMPRESSED = 4.2

# Tag configuration
TAG_FAMILY = "tag36h11"
TAG_IDS = (0, 1, 2, 3)

# Blur score is computed on a gray image resized to this width so that the number is
# comparable across tools regardless of processing scale.
BLUR_REF_WIDTH = 640


def now_iso() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def today_session(label: str = "classroom") -> str:
    return f"{_dt.date.today().isoformat()}_{label}"


def session_dir(session: str) -> Path:
    return DATA_ROOT / session


def find_recordings(folder: Path) -> list[Path]:
    out = []
    for ext in RECORDING_EXTS:
        out.extend(folder.glob(f"take*{ext}"))
    return sorted(out)


def next_take_name(folder: Path) -> str:
    """Return takeNN with NN = 1 + highest existing take number (recordings or sidecars)."""
    highest = 0
    if folder.exists():
        for p in folder.iterdir():
            m = TAKE_RE.match(p.stem.split("_")[0]) if p.stem.startswith("take") else None
            if m:
                highest = max(highest, int(m.group(1)))
    return f"take{highest + 1:02d}"


def disk_free_gb(path: Path) -> float:
    p = Path(path)
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free / 1e9


# ---------------------------------------------------------------------------
# Unicode-path safety
# ---------------------------------------------------------------------------
@contextlib.contextmanager
def rs_safe_path(path: Path):
    """Yield a filename that librealsense can open.

    On Windows librealsense converts the path with the ANSI code page, which breaks
    non-ASCII directories (e.g. Korean folder names). Work around it by temporarily
    switching the working directory to the file's folder and passing the bare
    (ASCII) file name. Harmless on Linux.
    """
    path = Path(path).resolve()
    name = path.name
    if not name.isascii():
        raise ValueError(f"Recording file name must be ASCII: {name!r}")
    old = os.getcwd()
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chdir(path.parent)
    try:
        yield name
    finally:
        os.chdir(old)


def imwrite(path: Path, img: np.ndarray, params: list[int] | None = None) -> None:
    """cv2.imwrite replacement that handles non-ASCII paths on every OS."""
    path = Path(path)
    ok, buf = cv2.imencode(path.suffix, img, params or [])
    if not ok:
        raise IOError(f"cv2.imencode failed for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(path))


def imread(path: Path, flags: int = cv2.IMREAD_UNCHANGED) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, flags)
    if img is None:
        raise IOError(f"cannot decode image {path}")
    return img


def write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


# ---------------------------------------------------------------------------
# Image quality / tags
# ---------------------------------------------------------------------------
def to_gray(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def blur_score(gray: np.ndarray) -> float:
    """Variance of the Laplacian on a gray image normalised to BLUR_REF_WIDTH wide."""
    h, w = gray.shape[:2]
    if w != BLUR_REF_WIDTH:
        nh = int(round(h * BLUR_REF_WIDTH / w))
        gray = cv2.resize(gray, (BLUR_REF_WIDTH, nh), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def rolling_percentile(values: np.ndarray, window: int, q: float) -> np.ndarray:
    """Centered rolling percentile (simple O(n*w), fine for a few thousand frames)."""
    n = len(values)
    out = np.empty(n, dtype=np.float64)
    half = window // 2
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        out[i] = np.percentile(values[lo:hi], q)
    return out


def sharp_mask(scores: np.ndarray, abs_min: float, rel_min: float, window: int = 31) -> np.ndarray:
    """A frame is 'sharp' if it is above an absolute floor AND not much worse than its
    temporal neighbourhood (motion blur shows up as a dip relative to neighbours)."""
    scores = np.asarray(scores, dtype=np.float64)
    if len(scores) == 0:
        return np.zeros(0, dtype=bool)
    ref = rolling_percentile(scores, window, 90)
    return (scores >= abs_min) & (scores >= rel_min * ref)


class TagDetector:
    """AprilTag tag36h11 detector built on OpenCV's aruco module (no extra dependency)."""

    def __init__(self, scale: float = 1.0, valid_ids=TAG_IDS):
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(dictionary, params)
        self.scale = float(scale)
        self.valid_ids = set(valid_ids) if valid_ids is not None else None

    def detect(self, gray: np.ndarray) -> dict[int, np.ndarray]:
        """Return {tag_id: corners(4x2 float32, full-resolution pixel coords)}."""
        img = gray
        if self.scale != 1.0:
            img = cv2.resize(gray, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        corners, ids, _ = self.detector.detectMarkers(img)
        out: dict[int, np.ndarray] = {}
        if ids is None:
            return out
        for c, i in zip(corners, ids.flatten()):
            i = int(i)
            if self.valid_ids is not None and i not in self.valid_ids:
                continue
            out[i] = c.reshape(4, 2).astype(np.float32) / self.scale
        return out


def tag_side_px(corners: np.ndarray) -> float:
    """Mean side length of a detected tag (black border, outer edge) in pixels."""
    d = np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1)
    return float(d.mean())


def draw_tags(bgr: np.ndarray, tags: dict[int, np.ndarray], scale: float = 1.0) -> None:
    for tid, c in tags.items():
        pts = (c * scale).astype(np.int32)
        cv2.polylines(bgr, [pts], True, (0, 255, 0), 2)
        cv2.circle(bgr, tuple(pts[0]), 4, (0, 0, 255), -1)
        ctr = pts.mean(axis=0).astype(int)
        cv2.putText(bgr, f"ID{tid}", tuple(ctr - [20, 0]), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(bgr, f"ID{tid}", tuple(ctr - [20, 0]), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)


def put_lines(img: np.ndarray, lines: list[tuple[str, tuple[int, int, int]]], org=(10, 28), scale=0.65,
              line_h=26) -> None:
    """Draw outlined text lines (readable on any background)."""
    x, y = org
    for text, color in lines:
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
        y += line_h


# ---------------------------------------------------------------------------
# RealSense helpers (import lazily so pure-image helpers work without the SDK)
# ---------------------------------------------------------------------------
def rs():
    import pyrealsense2 as _rs
    return _rs


def intrinsics_to_dict(intr) -> dict:
    return {
        "width": intr.width, "height": intr.height,
        "fx": intr.fx, "fy": intr.fy, "ppx": intr.ppx, "ppy": intr.ppy,
        "model": str(intr.model), "coeffs": list(intr.coeffs),
    }


def extrinsics_to_dict(ext) -> dict:
    return {"rotation_col_major": list(ext.rotation), "translation_m": list(ext.translation)}


def option_value_lookup(sensor, option, *keywords: str):
    """Find the enumerated value of `option` whose device-reported description contains
    all keywords (case-insensitive). Returns (value, description) or (None, None)."""
    r = sensor.get_option_range(option)
    v = r.min
    while v <= r.max + 1e-9:
        try:
            desc = sensor.get_option_value_description(option, v) or ""
        except Exception:
            desc = ""
        if all(k.lower() in desc.lower() for k in keywords):
            return v, desc
        v += r.step if r.step > 0 else 1
    return None, None


def dump_sensor_options(sensor) -> dict:
    """Snapshot of every supported option: value, range, description, enum labels."""
    _rs = rs()
    out = {}
    for opt in sensor.get_supported_options():
        name = str(opt).split(".")[-1]
        entry = {}
        try:
            entry["value"] = sensor.get_option(opt)
        except Exception as e:  # some options are write-only or unavailable while streaming
            entry["value_error"] = str(e)
        try:
            r = sensor.get_option_range(opt)
            entry["range"] = {"min": r.min, "max": r.max, "step": r.step, "default": r.default}
        except Exception:
            pass
        try:
            entry["description"] = sensor.get_option_description(opt)
        except Exception:
            pass
        try:
            entry["read_only"] = bool(sensor.is_option_read_only(opt))
        except Exception:
            pass
        try:
            if "value" in entry:
                vd = sensor.get_option_value_description(opt, entry["value"])
                if vd:
                    entry["value_description"] = vd
        except Exception:
            pass
        out[name] = entry
    return out


def frame_md(frame, key):
    """Read a frame metadata value or None if unsupported."""
    _rs = rs()
    k = getattr(_rs.frame_metadata_value, key)
    if frame.supports_frame_metadata(k):
        return int(frame.get_frame_metadata(k))
    return None


def find_sensors(device):
    """Return (color_sensor, depth_sensor) for a D4xx device or record/playback wrapper."""
    color = depth = None
    for s in device.query_sensors():
        if s.is_depth_sensor() and depth is None:
            depth = s.as_depth_sensor()
        elif s.is_color_sensor() and color is None:
            color = s
    if color is None:  # fallback by name
        for s in device.query_sensors():
            if "RGB" in s.get_info(rs().camera_info.name):
                color = s
    return color, depth


def device_info_dict(device) -> dict:
    _rs = rs()
    info = {}
    for key in ("name", "serial_number", "firmware_version", "recommended_firmware_version",
                "usb_type_descriptor", "product_line", "product_id", "physical_port"):
        ci = getattr(_rs.camera_info, key, None)
        if ci is not None and device.supports(ci):
            info[key] = device.get_info(ci)
    return info


def iter_recording(path: Path, timeout_ms: int = 3000, dedupe_color: bool = True):
    """Iterate a recording deterministically (non-real-time playback).

    Yields (pipeline_profile, frameset, color_frame|None, depth_frame|None).
    With dedupe_color=True each color frame number is yielded at most once (framesets
    without color are deduped by depth frame number).
    """
    _rs = rs()
    path = Path(path)
    with rs_safe_path(path) as fname:
        pipe = _rs.pipeline()
        cfg = _rs.config()
        cfg.enable_device_from_file(fname, repeat_playback=False)
        profile = pipe.start(cfg)
    try:
        pb = profile.get_device().as_playback()
        pb.set_real_time(False)
        seen = set()
        while True:
            ok, fs = pipe.try_wait_for_frames(timeout_ms)
            if not ok:
                if pb.current_status() == _rs.playback_status.stopped:
                    break
                # one more chance (slow decompression on a busy machine)
                ok, fs = pipe.try_wait_for_frames(timeout_ms)
                if not ok:
                    break
            c = fs.get_color_frame()
            d = fs.get_depth_frame()
            if dedupe_color:
                key = ("c", c.get_frame_number()) if c else ("d", d.get_frame_number() if d else None)
                if key in seen:
                    continue
                seen.add(key)
            yield profile, fs, (c if c else None), (d if d else None)
    finally:
        try:
            pipe.stop()
        except Exception:
            pass
