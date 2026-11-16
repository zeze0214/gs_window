#!/usr/bin/env python3
"""Live preview for setting up exposure / white balance and checking tags.

Shows the color stream with tag36h11 detections, blur score, clipping and a
brightness-ripple (flicker) meter. Pressing 'l' locks the camera:

  1. the current auto-exposure / auto-white-balance image is measured (mean luma,
     B/R ratio) - on D455 + Windows the AE/AWB values themselves are not readable;
  2. exposure is fixed to the available value closest to the flicker-safe target
     (default 1/60 s = 2 x 1/120 s for 60 Hz mains). On Windows the D455 RGB exposure
     is quantized to powers of two seconds, so the closest value is 1/64 s;
  3. gain and white balance are tuned until the manual image matches step 1;
  4. everything is saved to data/<session>/capture_settings.json.

Keys:
  l       lock (see above) and save
  [ / ]   (locked) shorter / longer exposure step, gain re-matched, save
  - / =   (locked) gain down / up, save
  , / .   (locked) white balance -/+ (K), save
  a       back to auto exposure / auto white balance (file unchanged)
  q, Esc  quit

Run device_info.py --probe-exposure first (same session) so the real exposure unit
and quantization of this device/host are known.

Example:
  python capture/preview.py --session 2026-11-13_classroom
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camera  # noqa: E402
import common  # noqa: E402

WIN = "preview (l=lock  [ ]=exposure  - ==gain  , .=WB  a=auto  q=quit)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default=common.today_session(), help="session folder name under data/")
    ap.add_argument("--serial", default=None, help="device serial (if several cameras)")
    ap.add_argument("--target-k", type=int, default=2,
                    help="target exposure = k x 1/120 s (default 2 = 1/60 s, limits motion blur)")
    ap.add_argument("--max-exposure-ms", type=float, default=35.0,
                    help="never lock a longer exposure than this (default 35 ms)")
    ap.add_argument("--min-luma", type=float, default=100.0,
                    help="lower bound for the target mean luma (default 100). D455 AE often under-exposes "
                         "scenes with bright screens, and dark images turn magenta (black-level offset)")
    ap.add_argument("--max-clip", type=float, default=1.0, help="max %% of clipped pixels after locking (default 1)")
    ap.add_argument("--gain-step", type=float, default=4, help="gain change per key press (default 4)")
    ap.add_argument("--wb-step", type=float, default=100, help="white balance change per key press (default 100)")
    ap.add_argument("--detect-scale", type=float, default=1.0, help="tag detection scale (default 1.0 = full res)")
    ap.add_argument("--auto-lock", type=float, default=None, metavar="SECONDS",
                    help="hands-free: lock automatically after this many seconds (ticks during the last 10 s, "
                         "long high beep = locked, long low beep = failed), save lock_snapshot.jpg and quit")
    ap.add_argument("--load", action="store_true", help="start locked with the saved capture_settings.json")
    args = ap.parse_args()

    rs = common.rs()
    sdir = common.session_dir(args.session)
    sdir.mkdir(parents=True, exist_ok=True)
    settings_path = sdir / "capture_settings.json"
    cal = camera.exposure_calibration(args.session)
    if not cal["verified"]:
        print(f"WARNING: exposure unit/quantization not measured for this session, assuming {cal['unit_us']} us "
              f"and no quantization. Run: python capture/device_info.py --session {args.session} --probe-exposure")
    else:
        print(f"exposure unit {cal['unit_us']} us, quantized={cal['quantized']}, available={cal['available']}")

    pipe, cfg = rs.pipeline(), rs.config()
    if args.serial:
        cfg.enable_device(args.serial)
    cfg.enable_stream(rs.stream.color, common.STREAM_W, common.STREAM_H, rs.format.rgb8, common.STREAM_FPS)
    prof = pipe.start(cfg)
    dev = prof.get_device()
    color, _ = common.find_sensors(dev)
    plf = camera.set_power_line_60hz(color)
    gain_range = color.get_option_range(rs.option.gain)
    exp_range = color.get_option_range(rs.option.exposure)
    wb_range = color.get_option_range(rs.option.white_balance)
    print(f"power_line_frequency -> {plf}")
    max_s = min(args.max_exposure_ms / 1000.0, 1.0 / common.STREAM_FPS)

    locked = None
    if args.load and settings_path.exists():
        locked = camera.load_settings(settings_path)
        camera.apply_capture_settings(color, locked)
    else:
        color.set_option(rs.option.enable_auto_exposure, 1)
        color.set_option(rs.option.enable_auto_white_balance, 1)

    det = common.TagDetector(scale=args.detect_scale)
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, common.STREAM_W, common.STREAM_H)
    luma_hist = deque(maxlen=30)
    auto_hist = deque(maxlen=10)
    msg, msg_ttl = "", 0
    t_start = time.time()
    auto_done, t_quit, snap_count = False, None, 0
    if args.auto_lock is not None:
        from record import Beeper  # audio feedback helper
        beeper = Beeper()

    def save(lk: dict) -> dict:
        nonlocal msg, msg_ttl
        applied = camera.apply_capture_settings(color, lk)
        exp_s = applied["exposure"]["actual"] * cal["unit_us"] / 1e6
        lk = dict(lk)
        lk.update({
            "saved_at": common.now_iso(),
            "exposure_s": exp_s,
            "exposure_unit_us": cal["unit_us"], "exposure_unit_verified": cal["verified"],
            "exposure_quantized": cal["quantized"], "exposure_available": cal["available"],
            "flicker_target_s": args.target_k / (2 * common.MAINS_HZ),
            "flicker_error_pct": 100.0 * (exp_s * 2 * common.MAINS_HZ / args.target_k - 1),
            "flicker_residual_modulation": camera.flicker_modulation(exp_s),
            "mains_hz": common.MAINS_HZ,
            "power_line_frequency": applied["power_line_frequency"],
            "auto_exposure": 0, "auto_white_balance": 0, "auto_exposure_priority": 0,
            "applied_readback": applied,
            "ranges": {"exposure": [exp_range.min, exp_range.max, exp_range.step],
                       "gain": [gain_range.min, gain_range.max, gain_range.step],
                       "white_balance": [wb_range.min, wb_range.max, wb_range.step]},
            "device": common.device_info_dict(dev),
        })
        common.write_json(settings_path, lk)
        msg, msg_ttl = f"saved {settings_path.name}", 45
        print(f"saved {settings_path}: exposure {lk['exposure']} ({camera.ms(exp_s)}), gain {lk['gain']}, "
              f"WB {lk['white_balance']}")
        return lk

    def exposure_steps() -> list[float]:
        steps = cal["available"] or []
        return sorted(s for s in steps if s * cal["unit_us"] / 1e6 <= max_s + 1e-9)

    def do_lock(exposure_opt: float, target: dict, extra: dict, allow_step: bool = True) -> dict:
        nonlocal msg, msg_ttl
        print(f"locking: exposure option {exposure_opt}, matching luma {target['luma']:.1f}, "
              f"B/R {target['b_over_r']:.3f} ...")
        res = camera.lock_to_targets(pipe, color, exposure_opt, target, max_clip=args.max_clip / 100.0)
        ratio = res["achieved"]["luma"] / max(target["luma"], 1e-3)
        clip_limited = ratio < 1 and res["achieved"]["clip"] >= 0.5 * args.max_clip / 100.0
        steps = exposure_steps()
        # Gain saturated -> move one exposure step (only once) and match again.
        if allow_step and steps and exposure_opt in steps:
            i = steps.index(exposure_opt)
            if res["gain"] <= gain_range.min and ratio > 1.15 and i > 0:
                print("  gain at minimum but still too bright -> one step shorter exposure")
                return do_lock(steps[i - 1], target, extra, allow_step=False)
            if res["gain"] >= gain_range.max and ratio < 0.85 and not clip_limited and i < len(steps) - 1:
                print("  gain at maximum but still too dark -> one step longer exposure")
                return do_lock(steps[i + 1], target, extra, allow_step=False)
        br_err = abs(res["achieved"]["b_over_r"] / max(target["b_over_r"], 1e-3) - 1)
        lk = {"exposure": exposure_opt, "gain": res["gain"], "white_balance": res["white_balance"],
              "auto_reference": target, "match_achieved": res["achieved"],
              "clip_limited": bool(clip_limited),
              "match_ok": bool((abs(ratio - 1) <= 0.10 or clip_limited) and br_err <= 0.10), **extra}
        lk = save(lk)
        if not lk["match_ok"]:
            msg, msg_ttl = (f"MATCH FAILED (luma {res['achieved']['luma']:.0f} vs {target['luma']:.0f}) - "
                            f"press 'a', aim at the scene, keep still, press 'l' again"), 150
        return lk

    def show_busy(img, text):
        common.put_lines(img, [(text, (0, 255, 255))], org=(10, common.STREAM_H // 2))
        cv2.imshow(WIN, img)
        cv2.waitKey(1)

    try:
        while True:
            fs = pipe.wait_for_frames(5000)
            c = fs.get_color_frame()
            if not c:
                continue
            rgb = np.asanyarray(c.get_data())
            gray = common.to_gray(rgb)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            if snap_count > 0:  # a few frames after an automatic lock: save the locked view
                snap_count -= 1
                if snap_count == 0:
                    common.imwrite(sdir / "lock_snapshot.jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
            st = camera.image_stats(rgb)
            luma_hist.append(st["luma"])
            if locked is None:
                auto_hist.append(st)
            md_exp = common.frame_md(c, "actual_exposure")
            md_gain = common.frame_md(c, "gain_level")

            tags = det.detect(gray)
            common.draw_tags(bgr, tags)
            blur = common.blur_score(gray)
            over = float((gray >= 250).mean() * 100)
            under = float((gray <= 5).mean() * 100)
            ripple = (float(np.std(luma_hist) / max(np.mean(luma_hist), 1e-3) * 100)
                      if len(luma_hist) >= 10 else 0.0)
            target_s = args.target_k / (2 * common.MAINS_HZ)
            cand = camera.choose_exposure(cal, target_s, max_s)

            lines = []
            if locked is None:
                lines += [
                    ("AUTO  (press 'l' to lock)", (0, 255, 255)),
                    (f"auto image: luma {st['luma']:.0f}  B/R {st['b_over_r']:.3f}", (255, 255, 255)),
                    (f"lock -> exposure {cand['option']:g} = {camera.ms(cand['exposure_s'])} "
                     f"({cand['error_pct']:+.1f}% vs {camera.k_label(args.target_k)})", (200, 255, 200)),
                ]
            else:
                exp_s = locked["exposure_s"]
                lines += [
                    ("LOCKED  (a = back to auto)", (0, 255, 0)),
                    (f"exposure {locked['exposure']:g} = {camera.ms(exp_s)}   gain {locked['gain']:.0f}   "
                     f"WB {locked['white_balance']:.0f} K", (255, 255, 255)),
                    (f"metadata: exposure {md_exp}  gain {md_gain}   luma {st['luma']:.0f} "
                     f"(auto ref {locked['auto_reference']['luma']:.0f})", (180, 180, 180)),
                ]
            lines += [
                (f"blur {blur:.0f}   overexposed {over:.1f}%   black {under:.1f}%",
                 (0, 0, 255) if over > 2 else (255, 255, 255)),
                (f"brightness ripple {ripple:.2f}%  (hold camera still; > 1% = flicker)",
                 (0, 165, 255) if ripple > 1.0 else (255, 255, 255)),
                (f"tags {sorted(tags)}" + ("   ALL 4" if len(tags) == 4 else "")
                 + (f"   side {np.median([common.tag_side_px(v) for v in tags.values()]):.0f}px" if tags else ""),
                 (0, 255, 0) if len(tags) == 4 else (255, 255, 255)),
            ]
            if not cal["verified"]:
                lines.append(("exposure unit NOT MEASURED - run device_info.py --probe-exposure", (0, 165, 255)))
            if msg_ttl > 0:
                lines.append((msg, (0, 0, 255) if msg.startswith("MATCH FAILED") else (0, 255, 0)))
                msg_ttl -= 1
            common.put_lines(bgr, lines)
            cv2.imshow(WIN, bgr)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
            now = time.time()
            if t_quit is not None and now > t_quit and snap_count == 0:
                break
            auto_trigger = False
            if args.auto_lock is not None and not auto_done and locked is None:
                remaining = args.auto_lock - (now - t_start)
                if 0 < remaining <= 10:
                    beeper.beep(800, 80, min_interval=1.0)
                auto_trigger = remaining <= 0 and len(auto_hist) >= 5
            if key == ord("l") or auto_trigger:
                if locked is not None or len(auto_hist) < 5:
                    msg, msg_ttl = "press 'a' first and wait for auto to settle", 45
                    continue
                target = {k: float(np.median([h[k] for h in auto_hist])) for k in ("luma", "b_over_r")}
                target["auto_luma"] = target["luma"]
                target["luma"] = max(target["luma"], args.min_luma)
                if auto_trigger:
                    beeper.beep(1200, 250)
                show_busy(bgr, "LOCKING ... keep the camera still")
                locked = do_lock(cand["option"], target, {"target_k": args.target_k})
                if auto_trigger:
                    auto_done = True
                    if locked.get("match_ok"):
                        beeper.beep(1600, 700)
                    else:
                        beeper.beep(400, 900)
                    snap_count, t_quit = 8, time.time() + 2.5
            elif locked is not None and key in (ord("["), ord("]")):
                steps = cal["available"] or [locked["exposure"] / 2, locked["exposure"] * 2]
                steps = sorted(s for s in steps if s * cal["unit_us"] / 1e6 <= max_s + 1e-9)
                cur = min(range(len(steps)), key=lambda i: abs(steps[i] - locked["exposure"]))
                nxt = steps[max(0, min(len(steps) - 1, cur + (1 if key == ord("]") else -1)))]
                if nxt != locked["exposure"]:
                    show_busy(bgr, "RE-MATCHING GAIN ... keep the camera still")
                    locked = do_lock(nxt, locked["auto_reference"], {"target_k": args.target_k}, allow_step=False)
            elif locked is not None and key in (ord("-"), ord("=")):
                g = locked["gain"] + (args.gain_step if key == ord("=") else -args.gain_step)
                locked["gain"] = max(gain_range.min, min(gain_range.max, g))
                locked = save(locked)
            elif locked is not None and key in (ord(","), ord(".")):
                w = locked["white_balance"] + (args.wb_step if key == ord(".") else -args.wb_step)
                locked["white_balance"] = max(wb_range.min, min(wb_range.max, w))
                locked = save(locked)
            elif key == ord("a"):
                locked = None
                auto_hist.clear()
                color.set_option(rs.option.enable_auto_exposure, 1)
                color.set_option(rs.option.enable_auto_white_balance, 1)
                msg, msg_ttl = "auto mode (saved file unchanged)", 45
    finally:
        pipe.stop()
        cv2.destroyAllWindows()
    if settings_path.exists():
        print(f"settings: {settings_path}")


if __name__ == "__main__":
    main()
