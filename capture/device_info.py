#!/usr/bin/env python3
"""A1 device check: identify the D455, verify USB 3.x, firmware, frame metadata,
dump every option (value/range/description) and save calibration.

Writes into data/<session>/:
  d455_calib.txt      output of `rs-enumerate-devices -c` (falls back to a pyrealsense2 dump)
  device_info.json    device info, option snapshot, metadata support, exposure-unit probe

The exposure-unit probe (--probe-exposure) measures the real unit of the color
`exposure` option instead of assuming it: with auto-exposure priority ON, a long manual
exposure must lower the frame rate, so unit ~= frame_period / option_value. It also
compares metadata `actual_exposure` against the option value.

Example:
  python capture/device_info.py --session 2026-11-13_classroom --probe-exposure
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

SDK_TOOL_DIRS = [
    Path(r"C:\Program Files (x86)\Intel RealSense SDK 2.0\tools"),
    Path(r"C:\Program Files\Intel RealSense SDK 2.0\tools"),
    Path(r"C:\Program Files (x86)\RealSense SDK 2.0\tools"),
    Path(r"C:\Program Files\RealSense SDK 2.0\tools"),
]


def sdk_dirs_from_registry() -> list[Path]:
    """InstallLocation of 'RealSense SDK 2.0' from the Windows uninstall registry (empty elsewhere)."""
    try:
        import winreg
    except ImportError:
        return []
    found = []
    roots = [(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
             (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall"),
             (winreg.HKEY_CURRENT_USER, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall")]
    for hive, path in roots:
        try:
            with winreg.OpenKey(hive, path) as k:
                for i in range(winreg.QueryInfoKey(k)[0]):
                    try:
                        with winreg.OpenKey(k, winreg.EnumKey(k, i)) as sub:
                            name = winreg.QueryValueEx(sub, "DisplayName")[0]
                            if "RealSense SDK" in name:
                                loc = winreg.QueryValueEx(sub, "InstallLocation")[0]
                                found.append(Path(loc) / "tools")
                    except OSError:
                        continue
        except OSError:
            continue
    return found


def find_tool(name: str) -> str | None:
    p = shutil.which(name)
    if p:
        return p
    for d in sdk_dirs_from_registry() + SDK_TOOL_DIRS:
        for cand in (d / f"{name}.exe", d / name):
            if cand.exists():
                return str(cand)
    return None


def pyrs_calib_dump(ctx) -> str:
    rs = common.rs()
    lines = ["# rs-enumerate-devices not found; calibration dumped with pyrealsense2", ""]
    for dev in ctx.query_devices():
        lines.append(str(common.device_info_dict(dev)))
        profiles = {}
        for s in dev.query_sensors():
            for p in s.get_stream_profiles():
                if p.is_video_stream_profile():
                    vp = p.as_video_stream_profile()
                    key = (str(p.stream_type()), p.stream_index(), vp.width(), vp.height())
                    if key not in profiles:
                        profiles[key] = vp
        for key, vp in sorted(profiles.items(), key=lambda kv: str(kv[0])):
            try:
                lines.append(f"{key}: {common.intrinsics_to_dict(vp.get_intrinsics())}")
            except Exception as e:
                lines.append(f"{key}: intrinsics error {e}")
    return "\n".join(lines) + "\n"


def measure(pipe, seconds: float):
    ts, md = [], []
    t_end = time.time() + seconds
    while time.time() < t_end:
        fs = pipe.wait_for_frames(5000)
        c = fs.get_color_frame()
        if c:
            ts.append(c.get_timestamp())
            md.append(common.frame_md(c, "actual_exposure"))
    fps = (len(ts) - 1) / ((ts[-1] - ts[0]) / 1000.0) if len(ts) > 2 else 0.0
    md_vals = [m for m in md if m is not None]
    return fps, (float(np.median(md_vals)) if md_vals else None)


def probe_exposure(serial: str | None) -> dict:
    """Measure what the color `exposure` option really does on this host/device.

    - unit: with AE priority ON, exposures longer than the frame period lower the fps,
      so unit_us = frame_period / effective_value (effective = read-back value).
    - quantization: on Windows (Media Foundation backend) the D455 RGB exposure is
      applied in powers of two seconds (log2), so set != read-back. The distinct
      read-back values are the exposures that can actually be used.
    """
    rs = common.rs()
    pipe, cfg = rs.pipeline(), rs.config()
    if serial:
        cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, common.STREAM_W, common.STREAM_H, rs.format.rgb8, common.STREAM_FPS)
    prof = pipe.start(cfg)
    color, _ = common.find_sensors(prof.get_device())
    r = color.get_option_range(rs.option.exposure)
    result = {"exposure_range": {"min": r.min, "max": r.max, "step": r.step, "default": r.default},
              "exposure_description": color.get_option_description(rs.option.exposure)}
    prio_prev = color.get_option(rs.option.auto_exposure_priority)
    try:
        color.set_option(rs.option.enable_auto_exposure, 0)
        color.set_option(rs.option.auto_exposure_priority, 1)
        trials = []
        for val in (39, 50, 67, 78, 120, 133, 156, 312, 400, 625, 1000, 1250, 2000):
            val = min(r.max, max(r.min, val))
            color.set_option(rs.option.exposure, val)
            time.sleep(0.3)
            measure(pipe, 0.5)  # settle
            fps, md = measure(pipe, 3.0 if val >= 1000 else 1.2)
            rb = color.get_option(rs.option.exposure)
            trials.append({"option_value": val, "readback": rb, "fps": round(fps, 2), "md_actual_exposure": md})
            print(f"  exposure={val:<6} readback {rb:<7g} fps {fps:5.2f}  metadata actual_exposure {md}")
        result["trials"] = trials

        # unit from trials whose exposure exceeded the frame period
        slow = [t for t in trials if 0 < t["fps"] < common.STREAM_FPS * 0.8]
        if slow:
            est = float(np.median([1e6 / t["fps"] / (t["md_actual_exposure"] or t["readback"]) for t in slow]))
            result["exposure_unit_us_estimate"] = round(est, 1)
            near = min((1, 10, 100, 1000), key=lambda u: abs(np.log(u / est)))
            # accept a round unit only if the measurement agrees within 10 %
            result["exposure_unit_us"] = near if abs(est / near - 1) < 0.10 else round(est, 1)
        else:
            result["exposure_unit_us"] = None
            result["note"] = "frame rate did not drop for long exposure; unit probably < 33 us (check manually)"

        quantized = any(abs(t["readback"] - t["option_value"]) > 0.5 for t in trials)
        result["quantized"] = quantized
        if quantized:
            steps = sorted({t["md_actual_exposure"] or t["readback"] for t in trials})
            result["available_exposures"] = steps
            result["note_quantization"] = ("exposure is applied in discrete steps (powers of two seconds on "
                                           "Windows/MF); exact k/120 s is not possible - nearest step is used")
    finally:
        color.set_option(rs.option.auto_exposure_priority, prio_prev)
        color.set_option(rs.option.enable_auto_exposure, 1)
        pipe.stop()
    return result


def metadata_check(serial: str | None) -> dict:
    rs = common.rs()
    pipe, cfg = rs.pipeline(), rs.config()
    if serial:
        cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, common.STREAM_W, common.STREAM_H, rs.format.rgb8, common.STREAM_FPS)
    cfg.enable_stream(rs.stream.depth, common.STREAM_W, common.STREAM_H, rs.format.z16, common.STREAM_FPS)
    prof = pipe.start(cfg)
    color, _ = common.find_sensors(prof.get_device())
    out = {}
    try:
        # Check in the recording condition (manual exposure): on D455 + Windows the color
        # actual_exposure / gain_level metadata are only reported while AE is off.
        color.set_option(rs.option.enable_auto_exposure, 0)
        for _ in range(20):
            fs = pipe.wait_for_frames(5000)
        for name, f in (("color", fs.get_color_frame()), ("depth", fs.get_depth_frame())):
            sup = []
            for k in dir(rs.frame_metadata_value):
                if k.startswith("_") or k in ("name", "value"):
                    continue
                if f.supports_frame_metadata(getattr(rs.frame_metadata_value, k)):
                    sup.append(k)
            out[name] = sup
    finally:
        color.set_option(rs.option.enable_auto_exposure, 1)
        pipe.stop()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default=common.today_session(), help="session folder name under data/")
    ap.add_argument("--serial", default=None, help="device serial (if several cameras)")
    ap.add_argument("--probe-exposure", action="store_true", help="measure the exposure option unit (~15 s)")
    args = ap.parse_args()

    rs = common.rs()
    sdir = common.session_dir(args.session)
    sdir.mkdir(parents=True, exist_ok=True)
    ctx = rs.context()
    devs = list(ctx.query_devices())
    if not devs:
        sys.exit("No RealSense device found. Connect the D455 directly to a USB-A port (no hub).")
    dev = devs[0]
    if args.serial:
        dev = next((d for d in devs if d.get_info(rs.camera_info.serial_number) == args.serial), None)
        if dev is None:
            sys.exit(f"serial {args.serial} not found")
    info = common.device_info_dict(dev)
    report = {"checked_at": common.now_iso(), "pyrealsense2": getattr(rs, "__version__", "?"), "device": info}
    problems = []

    print("Device:", info)
    if "D455" not in info.get("name", ""):
        problems.append(f"not a D455: {info.get('name')}")
    usb = info.get("usb_type_descriptor", "")
    if not usb.startswith("3"):
        problems.append(f"USB {usb or '?'} - must be USB 3.x. Reconnect directly to a USB-A 3.x port with the original cable.")
    fw, rec = info.get("firmware_version"), info.get("recommended_firmware_version")
    if fw and rec:
        newer = tuple(map(int, fw.split("."))) >= tuple(map(int, rec.split(".")))
        report["firmware_ok"] = newer
        if not newer:
            print(f"  NOTE firmware {fw} is older than recommended {rec} (update optional; ask before flashing)")

    color, depth = common.find_sensors(dev)
    report["options"] = {"color": common.dump_sensor_options(color), "depth": common.dump_sensor_options(depth)}
    report["depth_scale_m"] = depth.get_depth_scale()

    if not problems:
        md = metadata_check(args.serial)
        report["metadata_supported"] = md
        needed = {"actual_exposure", "gain_level", "frame_counter"}
        missing = needed - set(md.get("color", []))
        if missing:
            problems.append(f"color frame metadata missing {sorted(missing)} - on Windows run the metadata "
                            f"registry script (admin) and reconnect the camera")
        if args.probe_exposure:
            print("Exposure-unit probe (keep the camera still, any scene) ...")
            report["exposure_probe"] = probe_exposure(args.serial)
            print("  ->", {k: v for k, v in report["exposure_probe"].items() if k != "trials"})

    calib_path = sdir / "d455_calib.txt"
    tool = find_tool("rs-enumerate-devices")
    if tool:
        out = subprocess.run([tool, "-c"], capture_output=True, text=True, encoding="utf-8", errors="replace")
        calib_path.write_text(out.stdout + (("\n# stderr:\n" + out.stderr) if out.stderr.strip() else ""),
                              encoding="utf-8")
        report["calib_source"] = tool
    else:
        calib_path.write_text(pyrs_calib_dump(ctx), encoding="utf-8")
        report["calib_source"] = "pyrealsense2 fallback (rs-enumerate-devices not found)"
    print(f"saved {calib_path} ({report['calib_source']})")

    report["problems"] = problems
    common.write_json(sdir / "device_info.json", report)
    print(f"saved {sdir / 'device_info.json'}")
    if problems:
        print("\nPROBLEMS:")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print("\nOK: D455 on USB", usb, "firmware", fw)


if __name__ == "__main__":
    main()
