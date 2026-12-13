"""Record how steady the eye position is, and how far the NPU and the CPU disagree, on the same webcam frames.

Accuracy needs a ground truth (where the eyes really are), and a person standing on a floor mark is not one: neck
angle and body lean move the eyes by centimetres. These two measures need no ground truth:

  jitter      the person holds still for a few seconds at 40 / 60 / 80 cm; the spread of the tracked position
              around its slow drift is the tracker's own noise (theory: about 2 / 4 / 7 mm in depth).
  NPU - CPU   every camera frame goes to two copies of the tracker, one on the NPU (QNN delegate) and one on the
              CPU (no delegate); the difference between the two on the same frame is what running on the NPU
              costs. With the same INT8 model on both, it is the cost of the NPU's arithmetic; give --cpu-model
              a float model to measure the cost of the quantization as well.

For each segment: press Enter, hold still; the first --settle seconds are logged as "settle" (the trackers lock on,
the camera buffer empties) and the next --hold seconds as "hold". Every frame and backend is one CSV row.
stability_report.py turns the CSV into the table and the chart.

    # board (Rubik Pi), webcam on /dev/video2
    ~/qai/bin/python stability_record.py --camera 2 --out stability.csv
    # anywhere, no camera and no model: synthetic face, to check the pipeline
    python stability_record.py --synth --out stability_synth.csv
"""
import argparse
import csv
import sys
import time

import cv2
import numpy as np

import config
import geometry as g

FIELDS = ["frame", "t", "segment", "dist_cm", "phase", "backend", "valid", "track_ms",
          "lx", "ly", "rx", "ry", "ipd_px", "raw_x", "raw_y", "raw_z", "filt_x", "filt_y", "filt_z"]


class Track:
    """One copy of the tracking chain: landmark model -> eye position (screen frame, mm) -> One Euro filter."""

    def __init__(self, name, model_fn, cam, screen, viewer, args):
        self.name, self.model_fn = name, model_fn
        self.cam, self.screen, self.viewer, self.args = cam, screen, viewer, args
        self.head = g.HeadRotation(cam)
        self.euro = g.OneEuro(args.min_cutoff, args.beta)

    def step(self, frame, t_ms, dt):
        t0 = time.perf_counter()
        lm = self.model_fn(frame, t_ms)
        ms = (time.perf_counter() - t0) * 1000
        row = {"backend": self.name, "track_ms": f"{ms:.2f}", "valid": 0}
        if lm is None:
            self.euro.reset()
            return row
        p_cam = g.eye_position_camera(lm, self.cam, self.viewer.ipd_mm, self.head.foreshortening(lm))
        if not (self.args.min_dist_mm <= p_cam[2] <= self.args.max_dist_mm):   # same plausibility rule as eye_sender
            self.euro.reset()
            return row
        raw = g.camera_to_screen(p_cam, self.cam, self.screen)
        filt = self.euro.update(raw, dt)
        left, right = g.eye_pixels(lm)
        row.update(valid=1, lx=f"{left[0]:.3f}", ly=f"{left[1]:.3f}", rx=f"{right[0]:.3f}", ry=f"{right[1]:.3f}",
                   ipd_px=f"{np.linalg.norm(right - left):.3f}",
                   **{f"raw_{k}": f"{v:.2f}" for k, v in zip("xyz", raw)},
                   **{f"filt_{k}": f"{v:.2f}" for k, v in zip("xyz", filt)})
        return row


class SynthScene:
    """No camera, no model: a seated person at the segment's distance with a slow sway (breathing, about 3 mm),
    seen by two 'models' that each add 0.7 px of landmark noise; the 'CPU' one is also off by 0.3 px, like a
    small arithmetic difference. Checks the recording and the report end to end."""

    def __init__(self, cam, screen, viewer, rate=30.0):
        self.cam, self.screen, self.viewer, self.rate = cam, screen, viewer, rate
        self.rng = np.random.default_rng(1)
        self.dist_mm = 600.0
        self.t = 0.0
        self.lm = None

    def read(self):
        self.t += 1 / self.rate
        sway = 3.0 * np.array([np.sin(2 * np.pi * 0.25 * self.t), 0.5 * np.sin(2 * np.pi * 0.2 * self.t + 1),
                               np.sin(2 * np.pi * 0.15 * self.t + 2)])
        eye = np.array([0.0, 60.0, self.dist_mm]) + sway
        from eye_sender import synth_landmarks
        self.lm = synth_landmarks(eye, self.cam, self.screen, self.viewer)
        return True, None

    def model(self, offset_px):
        def run(_frame, _t_ms):
            return self.lm + offset_px + self.rng.normal(0, 0.7, self.lm.shape)
        return run

    def release(self):
        pass


def open_camera(args, cam):
    if args.video:
        from eye_sender import VideoFileCamera
        return VideoFileCamera(args.video, (cam.width, cam.height), None)
    if sys.platform.startswith("linux"):   # MJPG: 720p at 30 fps over USB 2 (same as eye_sender.py)
        cap = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FPS, 30)
    else:
        cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam.height)
    if not cap.isOpened():
        raise SystemExit(f"camera {args.camera} did not open")
    return cap


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="stability.csv")
    ap.add_argument("--model", default="face_landmark_detector.tflite", help="landmark model for the NPU run")
    ap.add_argument("--cpu-model", help="landmark model for the CPU run (default: the same file as --model)")
    ap.add_argument("--backends", default="litert,litert-cpu",
                    help="comma list from litert, litert-cpu, mediapipe (first one = the reference in the report)")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", help="video file instead of the camera")
    ap.add_argument("--distances", default="40,60,80", help="segments, in cm from the screen")
    ap.add_argument("--repeat", type=int, default=1, help="go through the distances this many times")
    ap.add_argument("--settle", type=float, default=1.5, help="seconds dropped at the start of each segment")
    ap.add_argument("--hold", type=float, default=5.0, help="seconds recorded while holding still")
    ap.add_argument("--no-wait", action="store_true", help="do not wait for Enter between segments")
    ap.add_argument("--min-cutoff", type=float, nargs=3, default=[0.5, 0.5, 0.3])
    ap.add_argument("--beta", type=float, default=0.02)
    ap.add_argument("--min-dist-mm", type=float, default=150.0)
    ap.add_argument("--max-dist-mm", type=float, default=1200.0)
    ap.add_argument("--synth", action="store_true", help="no camera and no model (pipeline check)")
    args = ap.parse_args()

    screen, cam, viewer = config.load()
    if args.synth:
        src = SynthScene(cam, screen, viewer)
        tracks = [Track("npu", src.model(0.0), cam, screen, viewer, args),
                  Track("cpu", src.model(0.3), cam, screen, viewer, args)]
        args.no_wait = True
    else:
        from tracker import make_backend
        tracks = []
        for kind in args.backends.split(","):
            model = args.cpu_model if (kind == "litert-cpu" and args.cpu_model) else args.model
            backend = make_backend(kind, model)
            name = {"litert": "npu", "litert-cpu": "cpu"}.get(kind, kind)
            tracks.append(Track(name, backend, cam, screen, viewer, args))
            print(f"backend {name}: {kind} {model if kind != 'mediapipe' else ''}", flush=True)
        src = open_camera(args, cam)

    segments = [int(d) for d in args.distances.split(",")] * args.repeat
    print(f"calib: f {cam.focal_px:.0f} px, IPD {viewer.ipd_mm} mm, {cam.width}x{cam.height}", flush=True)
    print("theory (0.7 px eye-centre noise): depth std " +
          ", ".join(f"{d} cm {g.depth_sigma(d * 10, cam, viewer.ipd_mm):.1f} mm" for d in sorted(set(segments))), flush=True)

    n_frame = 0
    t_start = time.perf_counter()
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        try:
            for si, dist in enumerate(segments):
                if args.synth:
                    src.dist_mm = dist * 10.0
                msg = (f"\n[{si + 1}/{len(segments)}] sit with your eyes {dist} cm from the screen, look at the middle "
                       f"of the screen and hold still")
                if args.no_wait:
                    print(msg, flush=True)
                else:
                    input(msg + ", then press Enter ")
                seg_t0 = time.perf_counter()
                last = seg_t0
                counts = {tr.name: [0, 0] for tr in tracks}
                while True:
                    ok, frame = src.read()
                    if not ok:
                        raise SystemExit("camera stopped delivering frames")
                    now = time.perf_counter()
                    # synthetic frames come as fast as they can be made: count time in frames
                    el = counts[tracks[0].name][0] / src.rate if args.synth else now - seg_t0
                    if el >= args.settle + args.hold:
                        break
                    phase = "settle" if el < args.settle else "hold"
                    dt = (now - last) if not args.synth else 1 / src.rate
                    last = now
                    t_ms = int((now - t_start) * 1000)
                    for tr in tracks:
                        row = tr.step(frame, t_ms, dt)
                        row.update(frame=n_frame, t=f"{el:.4f}", segment=si, dist_cm=dist, phase=phase)
                        w.writerow(row)
                        counts[tr.name][0] += 1
                        counts[tr.name][1] += row["valid"]
                    n_frame += 1
                found = ", ".join(f"{k} {100 * v[1] / max(v[0], 1):.0f} %" for k, v in counts.items())
                print(f"  done: {counts[tracks[0].name][0]} frames, face found {found}", flush=True)
        except KeyboardInterrupt:
            print("\nstopped", flush=True)
        finally:
            src.release()
    print(f"\nwrote {args.out} ({n_frame} frames). Next: python stability_report.py {args.out}", flush=True)


if __name__ == "__main__":
    main()
