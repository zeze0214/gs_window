#!/usr/bin/env python3
"""Generate a synthetic D455-like recording (.db3) for testing check_take.py and
extract_frames.py without a camera.

The scene is the table plane z=0 with the four tag36h11 tags at the default layout
(ID0 (0,0), ID1 (0.7,0), ID2 (0.7,0.5), ID3 (0,0.5); 150 mm outer black edge) on a
random texture. A virtual camera does a top-down tag pass followed by a frontal arc.
Color (RGB8) and depth (Z16, aligned to color, identity extrinsics) are 1280x720@15.
Some frames are dropped and some are motion-blurred on purpose.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common  # noqa: E402

W, H, FPS = common.STREAM_W, common.STREAM_H, common.STREAM_FPS
FX = FY = 640.0
CX, CY = W / 2, H / 2
K = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1]], dtype=np.float64)

# Canvas: 1 px per mm covering x in [-0.25, 0.95], y in [-0.25, 0.75] (metres)
X0, X1, Y0, Y1 = -0.25, 0.95, -0.25, 0.75
PPM = 1000.0
TAG_CENTERS = {0: (0.0, 0.0), 1: (0.7, 0.0), 2: (0.7, 0.5), 3: (0.0, 0.5)}
TAG_EDGE_M = 0.150


def make_canvas(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    cw, ch = int((X1 - X0) * PPM), int((Y1 - Y0) * PPM)
    noise = rng.integers(0, 255, size=(ch // 8, cw // 8, 3), dtype=np.uint8)
    canvas = cv2.resize(noise, (cw, ch), interpolation=cv2.INTER_CUBIC)
    canvas = cv2.GaussianBlur(canvas, (0, 0), 3)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    edge_px = int(TAG_EDGE_M * PPM)            # 8 cells (black border + 6x6 data)
    margin = edge_px // 8                       # 1 cell of white quiet zone
    for tid, (x, y) in TAG_CENTERS.items():
        tag = cv2.aruco.generateImageMarker(dictionary, tid, edge_px, borderBits=1)
        tag = cv2.cvtColor(tag, cv2.COLOR_GRAY2RGB)
        u, v = int((x - X0) * PPM), int((Y1 - y) * PPM)   # canvas row increases toward -y
        s = edge_px // 2 + margin
        canvas[v - s:v + s, u - s:u + s] = 255
        canvas[v - edge_px // 2:v - edge_px // 2 + edge_px, u - edge_px // 2:u - edge_px // 2 + edge_px] = tag
    return canvas


def canvas_to_world() -> np.ndarray:
    """3x3 matrix mapping canvas pixel (u, v, 1) to world (x, y, 1) on z=0."""
    return np.array([[1 / PPM, 0, X0], [0, -1 / PPM, Y1], [0, 0, 1]], dtype=np.float64)


def look_at(eye, target, up=(0, 0, 1)):
    """Return R, t (world->camera, RealSense convention: x right, y down, z forward)."""
    eye, target, up = map(lambda a: np.asarray(a, np.float64), (eye, target, up))
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    t = -R @ eye
    return R, t


def render(canvas, R, t):
    Hm = K @ np.column_stack([R[:, 0], R[:, 1], t]) @ canvas_to_world()
    color = cv2.warpPerspective(canvas, Hm, (W, H), flags=cv2.INTER_LINEAR, borderValue=(40, 40, 40))
    # depth via ray/plane intersection
    n_c = R @ np.array([0, 0, 1.0])
    uu, vv = np.meshgrid(np.arange(W), np.arange(H))
    rays = np.stack([(uu - CX) / FX, (vv - CY) / FY, np.ones_like(uu, dtype=np.float64)], -1)
    denom = rays @ n_c
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (n_c @ t) / denom
    z = np.where((z > 0.2) & (z < 6.0), z, 0)
    depth = (z * 1000).astype(np.uint16)
    return color, depth


def camera_path(n_frames: int):
    target = np.array([0.35, 0.25, 0.05])
    n_top = max(1, n_frames // 5)
    poses = []
    for i in range(n_top):  # tag pass: high, slightly in front, small lateral sweep
        a = i / max(1, n_top - 1)
        eye = np.array([0.25 + 0.2 * a, -0.25, 0.85])
        poses.append(look_at(eye, target))
    n_arc = n_frames - n_top
    for i in range(n_arc):  # frontal arc +-60 deg, radius 0.75 m, height 0.35 m
        a = -60 + 120 * i / max(1, n_arc - 1)
        r = np.deg2rad(a)
        eye = target + np.array([0.75 * np.sin(r), -0.75 * np.cos(r), 0.30])
        poses.append(look_at(eye, target))
    return poses


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path, help="output recording path (*.db3)")
    ap.add_argument("--seconds", type=float, default=10.0, help="duration (default 10 s)")
    ap.add_argument("--drop", type=int, nargs="*", default=[50, 51, 97], help="frame numbers to drop")
    ap.add_argument("--blur-every", type=int, default=17, help="motion-blur every N-th frame (0=off)")
    ap.add_argument("--exposure", type=int, default=83, help="metadata actual_exposure value")
    ap.add_argument("--gain", type=int, default=64, help="metadata gain_level value")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rs = common.rs()
    n = int(round(args.seconds * FPS))
    canvas = make_canvas(args.seed)

    dev = rs.software_device()
    dev.register_info(rs.camera_info.name, "Synthetic D455")
    dev.register_info(rs.camera_info.serial_number, "000000000000")
    dev.register_info(rs.camera_info.firmware_version, "0.0.0.0")
    depth_s = dev.add_sensor("Stereo Module")
    color_s = dev.add_sensor("RGB Camera")

    intr = rs.intrinsics()
    intr.width, intr.height, intr.ppx, intr.ppy, intr.fx, intr.fy = W, H, CX, CY, FX, FY
    intr.model, intr.coeffs = rs.distortion.brown_conrady, [0, 0, 0, 0, 0]

    def vstream(kind, uid, fmt, bpp):
        vs = rs.video_stream()
        vs.type, vs.index, vs.uid = kind, 0, uid
        vs.width, vs.height, vs.fps, vs.bpp, vs.fmt, vs.intrinsics = W, H, FPS, bpp, fmt, intr
        return vs

    dprof = depth_s.add_video_stream(vstream(rs.stream.depth, 0, rs.format.z16, 2)).as_video_stream_profile()
    cprof = color_s.add_video_stream(vstream(rs.stream.color, 1, rs.format.rgb8, 3)).as_video_stream_profile()
    depth_s.add_read_only_option(rs.option.depth_units, 0.001)
    ext = rs.extrinsics()
    ext.rotation, ext.translation = [1, 0, 0, 0, 1, 0, 0, 0, 1], [0, 0, 0]
    dprof.register_extrinsics_to(cprof, ext)
    dev.create_matcher(rs.matchers.dlr_c)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with common.rs_safe_path(args.out) as fname:
        rec = rs.recorder(fname, dev)
        qd, qc = rs.frame_queue(64), rs.frame_queue(64)
        depth_s.open(dprof)
        color_s.open(cprof)
        depth_s.start(qd)
        color_s.start(qc)
        drops = set(args.drop)
        t0 = time.time()
        for i, (R, t) in enumerate(camera_path(n)):
            if i in drops:
                continue
            color, depth = render(canvas, R, t)
            if args.blur_every and i % args.blur_every == 0 and i > 0:
                k = np.zeros((1, 25), np.float32)
                k[0, :] = 1 / 25
                color = cv2.filter2D(color, -1, k)
            ts = i * 1000.0 / FPS
            for sensor, prof, img, bpp in ((depth_s, dprof, depth, 2), (color_s, cprof, color, 3)):
                f = rs.software_video_frame()
                f.pixels = np.ascontiguousarray(img)
                f.bpp, f.stride = bpp, W * bpp
                f.timestamp, f.domain, f.frame_number = ts, rs.timestamp_domain.hardware_clock, i
                f.profile = prof
                if sensor is color_s:
                    sensor.set_metadata(rs.frame_metadata_value.actual_exposure, args.exposure)
                    sensor.set_metadata(rs.frame_metadata_value.gain_level, args.gain)
                sensor.on_video_frame(f)
            # drain queues so they never fill up
            while qd.poll_for_frame():
                pass
            while qc.poll_for_frame():
                pass
        time.sleep(0.5)
        color_s.stop(); depth_s.stop(); color_s.close(); depth_s.close()
        del rec
    print(f"wrote {args.out} ({n - len(drops & set(range(n)))} frames/stream, {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
