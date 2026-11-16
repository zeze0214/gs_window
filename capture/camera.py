"""Live-camera helpers shared by preview.py and record.py (not needed in Phase B).

Findings on the target laptop (D455 FW 5.12.7, Windows 11, pyrealsense2 2.59.1),
measured by device_info.py --probe-exposure:
  * color `exposure` option unit = 100 us, but the value actually applied is quantized
    to powers of two seconds (1/256, 1/128, 1/64, 1/32 ... s); read-back and metadata
    report the quantized value. Exact k/120 s is therefore impossible on this host.
  * while auto exposure is ON, color metadata has no actual_exposure / gain_level and
    the AWB result is not readable either, so "lock near the auto values" is done by
    matching the AE/AWB image (mean luma and B/R ratio) with manual gain / WB.
"""
from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path

import numpy as np

import common

DEFAULT_EXPOSURE_UNIT_US = 100.0  # UVC exposure_time_absolute unit


def exposure_calibration(session: str) -> dict:
    """Exposure unit and quantization measured by device_info.py --probe-exposure."""
    p = common.session_dir(session) / "device_info.json"
    cal = {"unit_us": DEFAULT_EXPOSURE_UNIT_US, "verified": False, "quantized": None,
           "available": None, "source": "default"}
    if p.exists():
        probe = common.read_json(p).get("exposure_probe") or {}
        if probe.get("exposure_unit_us"):
            cal.update(unit_us=float(probe["exposure_unit_us"]), verified=True, source=str(p))
        cal["quantized"] = probe.get("quantized")
        if probe.get("available_exposures"):
            cal["available"] = [float(v) for v in probe["available_exposures"]]
    return cal


def choose_exposure(cal: dict, target_s: float, max_s: float) -> dict:
    """Pick the option value whose real exposure is closest (log scale) to target_s,
    never longer than max_s. Returns {option, exposure_s, error_pct}."""
    unit = cal["unit_us"] * 1e-6
    if cal.get("quantized") and cal.get("available"):
        cands = [v for v in cal["available"] if v * unit <= max_s + 1e-9] or [min(cal["available"])]
        opt = min(cands, key=lambda v: abs(math.log(v * unit / target_s)))
    else:
        opt = max(1, min(round(target_s / unit), math.floor(max_s / unit)))
    exp_s = opt * unit
    return {"option": opt, "exposure_s": exp_s, "error_pct": 100.0 * (exp_s / target_s - 1)}


def flicker_modulation(exposure_s: float, mains_hz: float = common.MAINS_HZ) -> float:
    """Residual brightness modulation (fraction of the lamp's 2*mains ripple depth) when
    integrating over exposure_s. 0 for exact multiples of 1/(2*mains)."""
    x = math.pi * 2 * mains_hz * exposure_s
    return abs(math.sin(x) / x)


def set_option_checked(sensor, option, value) -> tuple[float, float]:
    """Clamp to the device-reported range, set, read back. Returns (requested, actual)."""
    r = sensor.get_option_range(option)
    v = min(max(value, r.min), r.max)
    if r.step > 0:
        v = r.min + round((v - r.min) / r.step) * r.step
    sensor.set_option(option, v)
    return value, sensor.get_option(option)


def set_power_line_60hz(color) -> str:
    rs = common.rs()
    v, desc = common.option_value_lookup(color, rs.option.power_line_frequency, "60")
    if v is None:
        raise RuntimeError("device does not report a 60 Hz power-line-frequency value")
    color.set_option(rs.option.power_line_frequency, v)
    return f"{v:g} ({desc})"


def set_emitter_on(depth) -> str:
    rs = common.rs()
    for kw in (("laser",), ("on",)):
        v, desc = common.option_value_lookup(depth, rs.option.emitter_enabled, *kw)
        if v is not None and "auto" not in desc.lower() and "off" not in desc.lower():
            depth.set_option(rs.option.emitter_enabled, v)
            return f"{v:g} ({desc})"
    depth.set_option(rs.option.emitter_enabled, 1)
    return "1 (description not reported)"


def apply_capture_settings(color, settings: dict) -> dict:
    """Apply locked settings to the color sensor and return what the device reports back."""
    rs = common.rs()
    applied = {}
    color.set_option(rs.option.enable_auto_exposure, 0)
    color.set_option(rs.option.enable_auto_white_balance, 0)
    applied["power_line_frequency"] = set_power_line_60hz(color)
    if color.supports(rs.option.auto_exposure_priority):
        color.set_option(rs.option.auto_exposure_priority, 0)
    for key, opt in (("exposure", rs.option.exposure), ("gain", rs.option.gain),
                     ("white_balance", rs.option.white_balance)):
        req, act = set_option_checked(color, opt, settings[key])
        applied[key] = {"requested": req, "actual": act}
    return applied


def load_settings(path: Path) -> dict:
    if not Path(path).exists():
        raise SystemExit(f"{path} not found - run capture/preview.py and press 'l' to lock exposure first")
    s = common.read_json(path)
    for k in ("exposure", "gain", "white_balance"):
        if k not in s:
            raise SystemExit(f"{path} lacks '{k}'")
    return s


# ---------------------------------------------------------------------------
# Image statistics used to match manual settings to the auto result
# ---------------------------------------------------------------------------
def image_stats(rgb: np.ndarray) -> dict:
    """Mean luma and B/R ratio over mid-tone pixels (ignores clipped / black areas)."""
    small = rgb[::4, ::4].astype(np.float32)
    luma = small @ np.array([0.299, 0.587, 0.114], np.float32)
    m = (luma > 20) & (luma < 235)
    if m.sum() < 100:
        m = np.ones_like(m)
    r, b = small[..., 0][m].mean(), small[..., 2][m].mean()
    return {"luma": float(luma.mean()), "b_over_r": float(b / max(r, 1e-3)),
            "clip": float((luma >= 250).mean())}


def grab_stats(pipe, n: int = 4, skip: int = 3) -> dict:
    for _ in range(skip):
        pipe.wait_for_frames(5000)
    vals = []
    for _ in range(n):
        c = pipe.wait_for_frames(5000).get_color_frame()
        vals.append(image_stats(np.asanyarray(c.get_data())))
    return {k: float(np.median([v[k] for v in vals])) for k in vals[0]}


def lock_to_targets(pipe, color, exposure_opt: float, target: dict, max_clip: float = 0.01,
                    log=print) -> dict:
    """Switch to manual exposure/WB and tune gain + WB so the image matches `target`
    (luma, b_over_r), then lower gain while more than `max_clip` of pixels are clipped.
    Blocks ~5-10 s."""
    rs = common.rs()
    gr = color.get_option_range(rs.option.gain)
    wr = color.get_option_range(rs.option.white_balance)
    color.set_option(rs.option.enable_auto_exposure, 0)
    color.set_option(rs.option.enable_auto_white_balance, 0)
    if color.supports(rs.option.auto_exposure_priority):
        color.set_option(rs.option.auto_exposure_priority, 0)
    color.set_option(rs.option.exposure, exposure_opt)

    # Brightness first: the colour balance of this sensor shifts with signal level
    # (black-level offset), so WB must be matched at the final gain.
    color.set_option(rs.option.white_balance, wr.default)

    # --- gain: multiplicative update toward target luma ---------------------
    # start from the device default (64), not the current value: a multiplicative
    # update can never leave gain 0
    gain = float(min(gr.max, max(gr.min + 1, gr.default)))
    for _ in range(10):
        color.set_option(rs.option.gain, gain)
        luma = grab_stats(pipe)["luma"]
        if abs(luma / target["luma"] - 1) < 0.03:
            break
        new = gain * (target["luma"] / max(luma, 1.0)) ** 1.5
        new = float(min(gr.max, max(gr.min, round(new))))
        if new == gain:
            break
        gain = new
    # --- clip guard ---------------------------------------------------------
    st = grab_stats(pipe)
    while st["clip"] > max_clip and gain > gr.min:
        gain = float(max(gr.min, round(gain * 0.85)))
        color.set_option(rs.option.gain, gain)
        st = grab_stats(pipe)

    # --- white balance: bisection on B/R (monotonic in the WB setting) --------
    lo, hi = wr.min, wr.max
    color.set_option(rs.option.white_balance, lo)
    br_lo = grab_stats(pipe)["b_over_r"]
    color.set_option(rs.option.white_balance, hi)
    br_hi = grab_stats(pipe)["b_over_r"]
    increasing = br_hi > br_lo
    wb = wr.default
    for _ in range(8):
        wb = round(((lo + hi) / 2) / wr.step) * wr.step if wr.step else (lo + hi) / 2
        color.set_option(rs.option.white_balance, wb)
        br = grab_stats(pipe)["b_over_r"]
        if (br < target["b_over_r"]) == increasing:
            lo = wb
        else:
            hi = wb

    st = grab_stats(pipe, n=6)
    log(f"  gain {gain:.0f}, WB {wb:.0f} K -> luma {st['luma']:.1f} (target {target['luma']:.1f}), "
        f"B/R {st['b_over_r']:.3f} (target {target['b_over_r']:.3f}), clipped {st['clip'] * 100:.1f}%")
    return {"gain": gain, "white_balance": wb,
            "achieved": {"luma": st["luma"], "b_over_r": st["b_over_r"], "clip": st["clip"]}}


def ms(seconds: float) -> str:
    return f"{seconds * 1000:.2f} ms (1/{1 / seconds:.0f} s)" if seconds > 0 else "?"


def k_label(k: int) -> str:
    """k * 1/120 s as a reduced fraction, e.g. 1 -> '1/120 s', 2 -> '1/60 s'."""
    f = Fraction(k, 2 * common.MAINS_HZ)
    return f"{f.numerator}/{f.denominator} s"
