"""Bridge: head tracking (this folder) -> gs_window renderer.

Runs the same chain as demo.py (camera -> landmarks -> eye position -> smoothing: One Euro filter by default,
or --filter kalman = the Kalman prediction of demo.py) without drawing anything, and sends the eye position to the 3DGS renderer, one UDP datagram per camera frame:

    {"t": <unix seconds>, "eye": [x, y, z], "valid": true|false}

eye = midpoint between the two eyes in the screen frame (origin = screen centre, +x right, +y up,
+z towards the viewer). The tracker works in mm, the renderer in metres: converted here.

    # board, USB webcam, NPU (renderer started with: ./run_demo.sh local)
    ~/qai/bin/python eye_sender.py --backend litert --model face_landmark_detector.tflite --camera N
    # no camera, real landmark model: frames from a video file, looped at its frame rate
    ~/qai/bin/python eye_sender.py --backend litert --model face_landmark_detector.tflite --video clip.mp4
    # no camera: synthetic face moving on a known path through the real geometry code (pipeline test)
    python3 eye_sender.py --synth --duration 10

Needs config.py, geometry.py and (with a camera) tracker.py from this folder; none of them is modified.
"""
from __future__ import annotations

import argparse
import json
import math
import socket
import sys
import time

import cv2
import numpy as np

import config
import geometry as g


# ---------------------------------------------------------------- synthetic face (test without a camera)

def synth_landmarks(eye_screen, cam, screen, viewer, yaw_deg: float = 0.0) -> np.ndarray:
    """Landmarks (478, 2) of a face whose eye midpoint is at eye_screen [mm, screen frame]. Same model as test_geometry.py."""
    f, cx, cy = cam.focal_px, cam.width / 2, cam.height / 2
    cpos = np.array(cam.position_mm(screen))
    mid_cam = np.array([cpos[0] - eye_screen[0], cpos[1] - eye_screen[1], eye_screen[2] - cpos[2]])
    R, _ = cv2.Rodrigues(np.array([0.0, np.radians(yaw_deg), 0.0]))
    scale = 0.21
    model_mid = np.array([0.0, -170.0, 135.0]) * scale
    lm = np.zeros((478, 2))

    def proj(p):
        p = R @ (p - model_mid) + mid_cam
        return np.array([f * p[0] / p[2] + cx, f * p[1] / p[2] + cy])

    for idx, p in zip(g.PNP_IDX, g.FACE_MODEL * scale):
        lm[idx] = proj(p)
    inner = viewer.ipd_mm - 225.0 * scale
    lm[133] = proj(model_mid + np.array([-inner, 0, 0]))
    lm[362] = proj(model_mid + np.array([inner, 0, 0]))
    return lm


def synth_path(t: float) -> np.ndarray:
    """Known eye path [mm, screen frame]: left-right, forward-back, rise; 4 s each."""
    rest = np.array([0.0, 120.0, 450.0])
    u = (t / 4.0) % 3
    k = u % 1
    s = math.sin(2 * math.pi * k)
    if u < 1:
        return rest + [200.0 * s, 0, 0]
    if u < 2:
        return rest + [0, 0, -120.0 * s]
    return rest + [0, 180.0 * math.sin(math.pi * k) ** 2, 0]


class SynthSource:
    """Stands in for camera + landmark model: landmarks of a face on synth_path, with pixel noise, at a fixed rate."""

    name = "synthetic"

    def __init__(self, cam, screen, viewer, rate: float, noise_px: float, dropout):
        self.cam, self.screen, self.viewer = cam, screen, viewer
        self.rate, self.noise, self.dropout = rate, noise_px, dropout
        self.rng = np.random.default_rng(0)
        self.t0 = time.perf_counter()
        self.n = 0
        self.truth = synth_path(0.0)

    def next(self):
        self.n += 1
        delay = self.t0 + self.n / self.rate - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        t = time.perf_counter() - self.t0
        self.truth = synth_path(t)
        if self.dropout and self.dropout[0] <= t < self.dropout[1]:
            return t, None                                    # face lost
        lm = synth_landmarks(self.truth, self.cam, self.screen, self.viewer)
        return t, lm + self.rng.normal(0, self.noise, lm.shape)


class VideoFileCamera:
    """A video file standing in for the webcam: looped, paced at the file's frame rate, optionally cropped,
    resized to the camera resolution of calib.json so that the geometry sees webcam-sized frames."""

    def __init__(self, path: str, size: tuple[int, int], crop=None):
        self.path, self.size, self.crop = path, size, crop
        self.cap = cv2.VideoCapture(path)
        self.period = 1.0 / (self.cap.get(cv2.CAP_PROP_FPS) or 30.0)
        self.next_t = time.perf_counter()

    def read(self):
        ok, frame = self.cap.read()
        if not ok:                                   # end of file: start again
            self.cap.release()
            self.cap = cv2.VideoCapture(self.path)
            ok, frame = self.cap.read()
            if not ok:
                return False, None
        if self.crop:
            x, y, w, h = self.crop                   # may reach outside the frame: the edge pixels are repeated
            fh, fw = frame.shape[:2]
            pad = max(0, -x, -y, x + w - fw, y + h - fh)
            if pad:
                frame = cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
            frame = frame[y + pad:y + pad + h, x + pad:x + pad + w]
        frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_LINEAR)
        self.next_t += self.period
        delay = self.next_t - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        else:
            self.next_t = time.perf_counter()        # running late: do not try to catch up
        return True, frame

    def release(self):
        self.cap.release()


# ---------------------------------------------------------------- main

def open_camera(args, cam):
    if args.video:
        return VideoFileCamera(args.video, (cam.width, cam.height), args.video_crop)
    if args.gst:
        return cv2.VideoCapture(args.gst, cv2.CAP_GSTREAMER)
    if sys.platform.startswith("linux"):   # MJPG: 720p at 30 fps over USB 2 (same settings as demo.py)
        cap = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FPS, 30)
    else:
        cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam.height)
    return cap


def check_screen(meta_path: str, screen) -> None:
    """The tracker (calib.json) and the renderer (scene_meta.json) must describe the same monitor."""
    w = json.load(open(meta_path))["window"]["screen"]
    dw, dh = screen.width_mm - w["width_m"] * 1000, screen.height_mm - w["height_m"] * 1000
    if max(abs(dw), abs(dh)) > 2.0:
        print(f"warning: calib.json screen {screen.width_mm:.1f} x {screen.height_mm:.1f} mm differs from the renderer's "
              f"{w['width_m'] * 1000:.1f} x {w['height_m'] * 1000:.1f} mm (scene_meta.json). "
              f"Fix with setup_screen.py --size, or the eye height will be off by about {abs(dh) / 2:.0f} mm.", flush=True)
    else:
        print("screen size matches the renderer's scene_meta.json", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1", help="where the renderer listens")
    ap.add_argument("--port", type=int, default=47800)
    ap.add_argument("--backend", default="mediapipe", choices=["mediapipe", "litert", "litert-cpu"])
    ap.add_argument("--model", help=".tflite path for the litert backends")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--gst", help="GStreamer pipeline ending in appsink (CSI camera)")
    ap.add_argument("--video", help="video file instead of a camera (looped; test without a webcam)")
    ap.add_argument("--video-crop", type=int, nargs=4, metavar=("X", "Y", "W", "H"), help="part of the video frame to use")
    ap.add_argument("--save-debug", help="write one camera frame with the found eye positions to this image file")
    ap.add_argument("--search-every", type=int, default=5,
                    help="while no face is found, run the (expensive) face search only on every Nth frame")
    ap.add_argument("--filter", choices=["oneeuro", "kalman", "none"], default="oneeuro",
                    help="smoothing of the eye position: oneeuro = adaptive low-pass (steady when still, quick when "
                         "moving; default), kalman = constant-velocity Kalman + prediction by --latency-ms (amplifies "
                         "noise when the head is still), none = raw")
    ap.add_argument("--min-cutoff", type=float, nargs=3, default=[0.5, 0.5, 0.3], metavar=("X", "Y", "Z"),
                    help="oneeuro: cut-off frequency [Hz] while still, per axis (lower = steadier, more lag)")
    ap.add_argument("--beta", type=float, default=0.02, help="oneeuro: cut-off increase per mm/s of head speed")
    ap.add_argument("--min-dist-mm", type=float, default=150.0,
                    help="a face closer to the camera than this is not plausible: treated as lost")
    ap.add_argument("--max-dist-mm", type=float, default=2000.0,
                    help="a face farther than this is not the viewer (someone behind, a picture): treated as lost")
    ap.add_argument("--latency-ms", type=float, default=40.0, help="delay compensated by the Kalman prediction")
    ap.add_argument("--no-kalman", action="store_true", help="same as --filter none")
    ap.add_argument("--reacquire-ms", type=float, default=120.0,
                    help="after the face was lost, glide from the held position to the new one with this time constant (0 = jump)")
    ap.add_argument("--scene-meta", help="scene_meta.json of the map: warn if its screen size differs from calib.json")
    ap.add_argument("--duration", type=float, default=0.0, help="stop after this many seconds (0 = until Ctrl+C)")
    ap.add_argument("--quiet", action="store_true", help="no once-per-second status line")
    ap.add_argument("--synth", action="store_true", help="no camera and no model: synthetic face on a known path")
    ap.add_argument("--synth-rate", type=float, default=30.0)
    ap.add_argument("--synth-noise-px", type=float, default=0.7, help="landmark noise (0.7 px is what geometry.py assumes)")
    ap.add_argument("--synth-dropout", type=float, nargs=2, metavar=("T0", "T1"), help="face lost between T0 and T1 seconds")
    args = ap.parse_args()
    if args.no_kalman:
        args.filter = "none"

    screen, cam, viewer = config.load()
    if args.scene_meta:
        check_screen(args.scene_meta, screen)

    if args.synth:
        src = SynthSource(cam, screen, viewer, args.synth_rate, args.synth_noise_px, args.synth_dropout)
        backend_name, cap, backend = src.name, None, None
    else:
        from tracker import make_backend
        backend = make_backend(args.backend, args.model)
        backend_name = backend.name
        cap = open_camera(args, cam)
        ok, frame = cap.read()
        if not ok:
            raise SystemExit("cannot open the camera (check --camera; v4l2-ctl --list-devices)")
        cam.height, cam.width = frame.shape[:2]
    if not cam.f_px:
        print("warning: camera focal length is not calibrated (calib.json has no f_px): distance will be off. "
              "Run demo.py --calibrate first.", flush=True)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    dest = (args.host, args.port)
    head, kalman = g.HeadRotation(cam), g.KalmanCV()
    euro = g.OneEuro(args.min_cutoff, args.beta)
    eye = np.array([0.0, 0.0, 500.0])
    sent = None                      # last position sent with valid=true (the renderer holds it while the face is lost)
    glide = np.zeros(3)              # remaining offset of the glide after a re-acquisition
    lost = False
    last_t = time.perf_counter()
    t_start = last_t
    n = n_valid = 0
    dts, track_ms, errs = [], [], []
    print(f"eye_sender: filter {args.filter}" + (f" (min cut-off {args.min_cutoff} Hz, beta {args.beta})" if args.filter == "oneeuro" else ""), flush=True)
    print(f"eye_sender: {backend_name} -> udp {args.host}:{args.port}  (Ctrl+C to stop)", flush=True)
    try:
        while True:
            if args.synth:
                _, lm = src.next()
                t_track = 0.0
            else:
                ok, frame = cap.read()
                if not ok:
                    print("camera stopped delivering frames", flush=True)
                    break
                t0 = time.perf_counter()
                # Without a face the tracker scans a grid of regions (about 60 ms on the board), which would halve the
                # frame rate and take CPU from the renderer: search on every Nth frame only.
                if lost and args.search_every > 1 and n % args.search_every:
                    lm = None
                else:
                    lm = backend(frame, int(t0 * 1000))
                t_track = (time.perf_counter() - t0) * 1000
            now = time.perf_counter()
            dt, last_t = now - last_t, now

            if lm is not None:
                p_cam = g.eye_position_camera(lm, cam, viewer.ipd_mm, head.foreshortening(lm))
                if not (args.min_dist_mm <= p_cam[2] <= args.max_dist_mm):
                    lm = None                                  # not a plausible face (half a face at the edge, ...)
                    # and the tracker must look for the face afresh: kept on the same region it would find the same
                    # implausible "face" in every frame and never get the real one back
                    getattr(backend, "reset", lambda: None)()
            if lm is not None:
                raw = g.camera_to_screen(p_cam, cam, screen)
                if args.filter == "none":
                    eye = raw
                elif args.filter == "oneeuro":
                    eye = euro.update(raw, dt)
                else:
                    sz = g.depth_sigma(p_cam[2], cam, viewer.ipd_mm)
                    sxy = max(p_cam[2] / cam.focal_px * 0.7, 0.3)
                    kalman.update(raw, dt, np.array([sxy, sxy, sz]))
                    eye = kalman.predict(args.latency_ms / 1000)
                if lost and sent is not None and args.reacquire_ms > 0:
                    glide = sent - eye                         # start where the picture was frozen
                lost = False
                glide = glide * math.exp(-dt * 1000 / args.reacquire_ms) if args.reacquire_ms > 0 else glide * 0
                out = eye + glide
                sent = out
                n_valid += 1
                if args.save_debug and n_valid == 60:          # after the tracker has settled on the face
                    dbg = frame.copy()
                    for p in lm:
                        cv2.circle(dbg, (int(p[0]), int(p[1])), 1, (0, 255, 0), -1)
                    for p in g.eye_pixels(lm):
                        cv2.circle(dbg, (int(p[0]), int(p[1])), 8, (0, 200, 255), 2)
                    cv2.imwrite(args.save_debug, dbg)
                if args.synth:                                 # error against where the face will be when the frame is shown
                    ahead = args.latency_ms / 1000 if args.filter == "kalman" else 0.0
                    if np.abs(glide).max() < 1.0:
                        errs.append(out - synth_path(now - src.t0 + ahead))
            else:
                lost = True
                out = sent if sent is not None else eye
                kalman.reset()                                 # a re-acquired face must not be extrapolated from old motion
                euro.reset()
            msg = {"t": round(time.time(), 6), "eye": [round(float(v) / 1000, 5) for v in out], "valid": lm is not None}
            sock.sendto(json.dumps(msg).encode(), dest)

            n += 1
            dts.append(dt)
            track_ms.append(t_track)
            if not args.quiet and n % 30 == 0:
                print(f"{backend_name}  track {np.mean(track_ms[-30:]):5.1f} ms  {1 / max(np.median(dts[-30:]), 1e-3):5.1f} fps  "
                      f"eye {msg['eye']} m  valid={msg['valid']}", flush=True)
            if args.duration and now - t_start >= args.duration:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if cap is not None:
            cap.release()
        if n > 30:
            print(f"\n=== eye_sender summary ({backend_name}) ===")
            print(f"  sent {n} datagrams, face found in {100 * min(n_valid, n) / n:.1f} %")
            print(f"  rate {1 / np.median(dts[30:]):.1f} per second" + ("" if args.synth else f", landmark model median {np.median(track_ms[30:]):.2f} ms"))
            if errs:
                signed = np.array(errs[30:])
                e = np.abs(signed)
                jit = np.abs(np.diff(signed, axis=0))
                print(f"  shake (frame-to-frame change of the error) [mm]: median x {np.median(jit[:, 0]):.2f}  "
                      f"y {np.median(jit[:, 1]):.2f}  z {np.median(jit[:, 2]):.2f}   95 % x {np.percentile(jit[:, 0], 95):.2f}  "
                      f"y {np.percentile(jit[:, 1], 95):.2f}  z {np.percentile(jit[:, 2], 95):.2f}")
                print(f"  error against the known path [mm]: mean x {e[:, 0].mean():.1f}  y {e[:, 1].mean():.1f}  z {e[:, 2].mean():.1f}"
                      f"   95 % x {np.percentile(e[:, 0], 95):.1f}  y {np.percentile(e[:, 1], 95):.1f}  z {np.percentile(e[:, 2], 95):.1f}")


if __name__ == "__main__":
    main()
