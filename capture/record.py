#!/usr/bin/env python3
"""Record takes for 3DGS: color 1280x720 RGB8 + depth 1280x720 Z16 at 15 fps, emitter on.

The color sensor uses the locked settings from data/<session>/capture_settings.json
(auto exposure off, fixed gain, auto white balance off, 60 Hz power-line frequency,
auto-exposure priority off). Each take is written to data/<session>/takeNN.db3
(librealsense >= 2.58 records ROS2 rosbag2 .db3, losslessly compressed) with a sidecar
takeNN.json holding the applied option values, intrinsics/extrinsics, depth scale,
device serial and start/stop time.

Keys:
  space / r   start / stop a take (take01, take02, ... auto-increment)
  q / Esc     quit (stops a running take first)

Example:
  python capture/record.py --session 2026-11-13_classroom
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camera  # noqa: E402
import common  # noqa: E402

WIN = "record (space=start/stop  q=quit)"


class Beeper:
    """Non-blocking audio feedback so the operator does not need to see the screen while
    holding the camera up (e.g. during the all-4-tags pass). Windows: winsound; elsewhere
    the terminal bell."""

    def __init__(self, enabled: bool = True):
        import queue
        import threading
        self.enabled = enabled
        self.q = queue.Queue(maxsize=4)
        self.last = {}  # per-tone rate limiting
        if enabled:
            threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            import winsound
            play = winsound.Beep
        except ImportError:  # non-Windows fallback
            def play(freq, dur):
                print("\a", end="", flush=True)
                time.sleep(dur / 1000)
        while True:
            freq, dur = self.q.get()
            try:
                play(freq, dur)
            except Exception:
                pass

    def beep(self, freq: int, dur_ms: int, min_interval: float = 0.0):
        if not self.enabled:
            return
        now = time.time()
        if now - self.last.get(freq, 0.0) < min_interval:
            return
        self.last[freq] = now
        try:
            self.q.put_nowait((freq, dur_ms))
        except Exception:
            pass


class Session:
    def __init__(self, args):
        self.args = args
        self.rs = common.rs()
        self.sdir = common.session_dir(args.session)
        self.sdir.mkdir(parents=True, exist_ok=True)
        self.settings_path = args.settings or self.sdir / "capture_settings.json"
        self.settings = camera.load_settings(self.settings_path)
        self.pipe = None
        self.profile = None
        self.take = None
        self.sidecar = None

    # -- pipeline ---------------------------------------------------------------
    def start(self, record_to: Path | None):
        rs = self.rs
        cfg = rs.config()
        if self.args.serial:
            cfg.enable_device(self.args.serial)
        cfg.enable_stream(rs.stream.color, common.STREAM_W, common.STREAM_H, rs.format.rgb8, common.STREAM_FPS)
        cfg.enable_stream(rs.stream.depth, common.STREAM_W, common.STREAM_H, rs.format.z16, common.STREAM_FPS)
        self.pipe = rs.pipeline()
        if record_to is not None:
            with common.rs_safe_path(record_to) as fname:
                cfg.enable_record_to_file(fname)
                self.profile = self.pipe.start(cfg)
        else:
            self.profile = self.pipe.start(cfg)
        return self.apply_options()

    def stop(self):
        if self.pipe is not None:
            self.pipe.stop()
        self.pipe = None
        self.profile = None
        gc.collect()  # release the recorder so the file is finalised

    def apply_options(self) -> dict:
        rs = self.rs
        dev = self.profile.get_device()
        color, depth = common.find_sensors(dev)
        applied = {"color": camera.apply_capture_settings(color, self.settings)}
        applied["depth"] = {"emitter_enabled": camera.set_emitter_on(depth)}
        # Warn about read-back mismatches (e.g. value outside device range)
        for k, v in applied["color"].items():
            if isinstance(v, dict) and abs(v["requested"] - v["actual"]) > 1e-6:
                print(f"WARNING: {k} requested {v['requested']} but device reports {v['actual']}")
        return applied

    def stream_meta(self) -> dict:
        rs = self.rs
        dev = self.profile.get_device()
        cs = self.profile.get_stream(rs.stream.color).as_video_stream_profile()
        ds = self.profile.get_stream(rs.stream.depth).as_video_stream_profile()
        color, depth = common.find_sensors(dev)
        return {
            "device": common.device_info_dict(dev),
            "pyrealsense2": getattr(rs, "__version__", "?"),
            "streams": {
                "color": {"format": str(cs.format()).split(".")[-1], "width": cs.width(), "height": cs.height(),
                          "fps": cs.fps(), "intrinsics": common.intrinsics_to_dict(cs.get_intrinsics())},
                "depth": {"format": str(ds.format()).split(".")[-1], "width": ds.width(), "height": ds.height(),
                          "fps": ds.fps(), "intrinsics": common.intrinsics_to_dict(ds.get_intrinsics())},
            },
            "depth_to_color_extrinsics": common.extrinsics_to_dict(ds.get_extrinsics_to(cs)),
            "color_to_depth_extrinsics": common.extrinsics_to_dict(cs.get_extrinsics_to(ds)),
            "depth_scale_m": depth.get_depth_scale(),
            "options_readback": {"color": common.dump_sensor_options(color),
                                 "depth": common.dump_sensor_options(depth)},
        }


def disk_status(sdir: Path, min_free_min: float) -> tuple[float, float, str | None]:
    free = common.disk_free_gb(sdir)
    minutes = free / common.GB_PER_MIN_UNCOMPRESSED
    warn = None
    if minutes < 1.5:
        warn = f"DISK FULL: {free:.1f} GB free (< one take)"
    elif minutes < min_free_min:
        warn = f"LOW DISK: {free:.1f} GB free (~{minutes:.0f} min at {common.GB_PER_MIN_UNCOMPRESSED} GB/min)"
    return free, minutes, warn


def depth_inset(depth_frame, w=320) -> tuple[np.ndarray, float]:
    d = np.asanyarray(depth_frame.get_data())
    valid = float((d > 0).mean())
    small = cv2.resize(d, (w, int(w * d.shape[0] / d.shape[1])), interpolation=cv2.INTER_NEAREST)
    vis = cv2.applyColorMap(cv2.convertScaleAbs(small, alpha=255.0 / 2000.0), cv2.COLORMAP_JET)
    vis[small == 0] = 0
    return vis, valid


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default=common.today_session(), help="session folder name under data/")
    ap.add_argument("--settings", type=Path, default=None,
                    help="capture_settings.json (default data/<session>/capture_settings.json)")
    ap.add_argument("--serial", default=None, help="device serial (if several cameras)")
    ap.add_argument("--min-free-minutes", type=float, default=10.0, help="warn below this many recording minutes")
    ap.add_argument("--blur-abs-min", type=float, default=60.0, help="absolute blur floor for the warning")
    ap.add_argument("--blur-rel-min", type=float, default=0.5, help="warn if blur < this x recent p90")
    ap.add_argument("--detect-scale", type=float, default=1.0,
                    help="tag detection scale (default 1.0 = full res, ~13 ms/frame on the laptop)")
    ap.add_argument("--all4-goal", type=int, default=20,
                    help="long beep once this many all-4-tag frames are recorded (default 20; check needs 10)")
    ap.add_argument("--auto-start", type=float, default=None, metavar="SECONDS",
                    help="hands-free: start a take automatically after this many seconds (ticks in the last 5 s)")
    ap.add_argument("--duration", type=float, default=None, metavar="SECONDS",
                    help="hands-free: stop the take after this many seconds and quit "
                         "(low ticks during the last 10 s, long low beep at the end)")
    ap.add_argument("--no-beep", action="store_true",
                    help="disable audio feedback (short beeps while all 4 tags are visible during recording)")
    args = ap.parse_args()

    s = Session(args)
    template = common.TEMPLATE_DIR / "tag_layout.yaml"
    if template.exists() and not (s.sdir / "tag_layout.yaml").exists():
        (s.sdir / "tag_layout.yaml").write_bytes(template.read_bytes())
        print(f"copied tag_layout.yaml template into {s.sdir}")

    free, minutes, warn = disk_status(s.sdir, args.min_free_minutes)
    print(f"session {s.sdir}  |  disk free {free:.1f} GB (~{minutes:.0f} min uncompressed)")
    if warn:
        print("WARNING:", warn)
    print(f"settings {s.settings_path}: exposure {s.settings['exposure']}, gain {s.settings['gain']}, "
          f"WB {s.settings['white_balance']}")

    s.start(None)
    det = common.TagDetector(scale=args.detect_scale)
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, common.STREAM_W, common.STREAM_H)

    beeper = Beeper(enabled=not args.no_beep)
    recording = False
    t0 = 0.0
    n_frames = drops = all4 = 0
    last_fn = None
    blur_hist = deque(maxlen=45)
    bad_blur_run = 0
    msg, msg_ttl = "", 0
    t_launch, auto_started = time.time(), False

    def start_take():
        nonlocal recording, t0, n_frames, drops, all4, last_fn, msg, msg_ttl
        free, minutes, warn = disk_status(s.sdir, args.min_free_minutes)
        if minutes < 1.5:
            msg, msg_ttl = warn, 90
            return
        s.take = common.next_take_name(s.sdir)
        path = s.sdir / f"{s.take}.db3"
        s.stop()
        applied = s.start(path)
        meta = s.stream_meta()
        s.sidecar = {
            "take": s.take, "recording": path.name, "session": args.session,
            "start_time": common.now_iso(), "settings_file": str(s.settings_path.name),
            "capture_settings": s.settings, "applied": applied, **meta,
            "disk_free_gb_at_start": round(free, 1),
        }
        common.write_json(s.sdir / f"{s.take}.json", s.sidecar)
        recording, t0 = True, time.time()
        n_frames = drops = all4 = 0
        last_fn = None
        msg, msg_ttl = (f"REC {s.take}" + (f"  ({warn})" if warn else "")), 45
        print(f"[{s.take}] recording -> {path}")

    def stop_take(restart: bool = True):
        nonlocal recording, msg, msg_ttl
        elapsed = time.time() - t0
        s.stop()
        path = s.sdir / f"{s.take}.db3"
        s.sidecar.update({
            "stop_time": common.now_iso(), "duration_s_wall": round(elapsed, 2),
            "live_stats": {"color_frames_seen": n_frames, "drops_live_estimate": drops, "all4_frames_live": all4},
            "file_size_bytes": path.stat().st_size if path.exists() else None,
        })
        common.write_json(s.sdir / f"{s.take}.json", s.sidecar)
        recording = False
        size = (path.stat().st_size / 1e9) if path.exists() else 0
        print(f"[{s.take}] stopped: {elapsed:.1f}s, {n_frames} frames, ~{drops} drops, {size:.2f} GB")
        print(f"   next: python capture/check_take.py \"{path}\"")
        msg, msg_ttl = f"saved {s.take} ({elapsed:.0f}s, {size:.2f} GB) - run check_take.py", 120
        if restart:
            s.start(None)

    try:
        while True:
            fs = s.pipe.wait_for_frames(5000)
            c, d = fs.get_color_frame(), fs.get_depth_frame()
            if not c:
                continue
            fn = c.get_frame_number()
            rgb = np.asanyarray(c.get_data())
            gray = common.to_gray(rgb)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            tags = det.detect(gray)
            common.draw_tags(bgr, tags)
            blur = common.blur_score(gray)
            blur_hist.append(blur)
            ref = float(np.percentile(blur_hist, 90))
            bad = blur < args.blur_abs_min or blur < args.blur_rel_min * ref
            bad_blur_run = bad_blur_run + 1 if bad else 0

            if recording:
                if last_fn is not None and fn > last_fn + 1:
                    drops += fn - last_fn - 1
                if last_fn is None or fn > last_fn:
                    n_frames += 1
                    if len(tags) == 4:
                        all4 += 1
                        if all4 == args.all4_goal:
                            beeper.beep(1600, 600)               # goal reached: long high beep
                        else:
                            beeper.beep(1000, 60, min_interval=0.33)  # all 4 visible: short ticks
                last_fn = fn

            if d:
                inset, valid = depth_inset(d)
                h, w = inset.shape[:2]
                bgr[-h - 10:-10, -w - 10:-10] = inset
            else:
                valid = 0.0

            lines = []
            if recording:
                el = time.time() - t0
                lines.append((f"REC {s.take}  {int(el // 60):02d}:{el % 60:04.1f}  frames {n_frames}  drops {drops}",
                              (0, 0, 255)))
            else:
                lines.append((f"IDLE  next {common.next_take_name(s.sdir)}  (space = start)", (0, 255, 255)))
            lines += [
                (f"blur {blur:.0f} (recent p90 {ref:.0f})", (0, 0, 255) if bad else (255, 255, 255)),
                (f"tags {sorted(tags)}" + ("  ALL 4" if len(tags) == 4 else "")
                 + (f"   all4 frames {all4}" if recording else ""),
                 (0, 255, 0) if len(tags) == 4 else (255, 255, 255)),
                (f"depth valid {valid * 100:.0f}%", (255, 255, 255) if valid > 0.5 else (0, 165, 255)),
            ]
            if bad_blur_run >= 3:
                lines.append(("BLUR! move slower (< 10 cm/s), no rotation in place", (0, 0, 255)))
            if msg_ttl > 0:
                lines.append((msg, (0, 255, 0)))
                msg_ttl -= 1
            if recording and all4 >= args.all4_goal:
                lines.append((f"ALL-4 GOAL REACHED ({all4} >= {args.all4_goal}) - go on with the object arcs",
                              (0, 255, 0)))
            common.put_lines(bgr, lines)
            if len(tags) == 4:  # big frame-wide border, visible from a distance
                cv2.rectangle(bgr, (0, 0), (common.STREAM_W - 1, common.STREAM_H - 1), (0, 255, 0), 18)
            if recording:
                cv2.circle(bgr, (common.STREAM_W - 30, 30), 12, (0, 0, 255), -1)
            cv2.imshow(WIN, bgr)

            key = cv2.waitKey(1) & 0xFF
            closed = cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1
            # --- hands-free mode -------------------------------------------------
            if args.auto_start is not None and not auto_started and not recording:
                remaining = args.auto_start - (time.time() - t_launch)
                if remaining <= 0:
                    auto_started = True
                    beeper.beep(1300, 500)
                    start_take()
                    continue
                if remaining <= 5:
                    beeper.beep(800, 80, min_interval=1.0)
            if args.duration is not None and recording:
                left = args.duration - (time.time() - t0)
                if left <= 0:
                    stop_take(restart=False)
                    beeper.beep(500, 900)
                    time.sleep(1.3)
                    break
                if left <= 10:
                    beeper.beep(600, 120, min_interval=1.0)
            if key in (ord("q"), 27) or closed:
                if recording:
                    stop_take(restart=False)
                break
            if key in (ord(" "), ord("r")):
                if recording:
                    stop_take()
                else:
                    start_take()
    finally:
        s.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
