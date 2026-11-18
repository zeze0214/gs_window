"""웹캠 → 눈 3D 위치 → off-axis frustum → 와이어프레임 '창문' 미리보기.

    python demo.py                      # 노트북 (MediaPipe, CPU)
    python demo.py --backend litert --model face_landmark.tflite   # Rubik Pi 3 (NPU)
    python demo.py --backend litert-cpu --model ... --headless --frames 600   # 보드 CPU 기준선
    python demo.py --backend litert     --model ... --headless --frames 600   # 보드 NPU
    (Ctrl+C 나 q 로 끝내도 마지막에 측정 요약이 찍힌다)

키:  q 종료 · c 초점거리 보정(얼굴을 --calib-dist mm 에 두고) · k 칼만 on/off
     p 지연 예측 on/off · d 웹캠 패널(눈 표시) on/off · m frustum 지도 on/off · f 전체화면 on/off
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import cv2
import numpy as np

import config
import geometry as g
import viz
from tracker import make_backend


STATS = {"track_ms": [], "cpu_ms": [], "dt": [], "tracked": [], "backend": ""}


def print_summary(skip: int = 30) -> None:
    """측정 요약. 처음 skip 프레임은 워밍업으로 보고 뺀다."""
    n = len(STATS["track_ms"])
    if n <= skip:
        return
    tr = np.array(STATS["track_ms"][skip:])
    cpu = np.array(STATS["cpu_ms"][skip:])
    dt = np.array(STATS["dt"][skip:])
    ok = np.array(STATS["tracked"][skip:])
    print(f"\n=== 측정 요약 ({STATS['backend']}, {n - skip} 프레임) ===")
    print(f"  추적(랜드마크) : 평균 {tr.mean():6.2f} ms   중앙값 {np.median(tr):6.2f}   95% {np.percentile(tr, 95):6.2f}   최대 {tr.max():6.2f}")
    print(f"  CPU 기하 계산  : 평균 {cpu.mean():6.3f} ms   95% {np.percentile(cpu, 95):6.3f}")
    print(f"  프레임 간격    : 중앙값 {np.median(dt) * 1000:6.1f} ms  →  {1 / np.median(dt):5.1f} fps   "
          f"(50 ms 넘은 프레임 {np.mean(dt > 0.05) * 100:4.1f}%)")
    print(f"  얼굴 검출 비율 : {ok.mean() * 100:5.1f}%")


def calibrate(cap, backend, cam, screen, viewer, dist_mm: float, n: int = 60) -> None:
    """얼굴을 dist_mm 에 두고 정면을 볼 때의 눈 사이 픽셀 거리로 초점거리를 역산한다."""
    print(f"보정: 카메라에서 {dist_mm:.0f} mm 떨어져 정면을 보세요. 얼굴 {n} 프레임을 모읍니다 ...", flush=True)
    ipds = []
    while len(ipds) < n:
        ok, frame = cap.read()
        if not ok:
            raise SystemExit("카메라 프레임을 읽지 못했습니다")
        lm = backend(frame, int(time.perf_counter() * 1000))
        if lm is not None:
            left, right = g.eye_pixels(lm)
            ipds.append(float(np.linalg.norm(right - left)))
    ipd_px = float(np.median(ipds))
    cam.f_px = ipd_px * dist_mm / viewer.ipd_mm
    config.save(screen, cam, viewer)
    spread = (np.percentile(ipds, 90) - np.percentile(ipds, 10)) / ipd_px * 100
    print(f"눈 사이 {ipd_px:.1f} px (흔들림 {spread:.1f}%)  →  f = {cam.f_px:.1f} px, 수평 시야각 {cam.hfov_deg:.1f}°")
    print(f"calib.json 저장 완료 ({cam.width}x{cam.height} 기준)")


def build_scene(screen: config.Screen, depth: float = 400.0):
    """화면 뒤 상자 방 + 화면 앞뒤에 뜬 정육면체들. (선분 시작점, 끝점, 색) 목록."""
    hw, hh = screen.width_mm / 2, screen.height_mm / 2
    segs = []

    def line(a, b, color):
        segs.append((a, b, color))

    grid = (70, 90, 110)
    for z in np.linspace(0, -depth, 9):                       # 벽을 따라 도는 고리
        c = [(-hw, -hh, z), (hw, -hh, z), (hw, hh, z), (-hw, hh, z)]
        for i in range(4):
            line(c[i], c[(i + 1) % 4], grid)
    for x in np.linspace(-hw, hw, 9):                         # 바닥·천장·뒷벽
        line((x, -hh, 0), (x, -hh, -depth), grid)
        line((x, hh, 0), (x, hh, -depth), grid)
        line((x, -hh, -depth), (x, hh, -depth), grid)
    for y in np.linspace(-hh, hh, 6):                         # 옆벽·뒷벽
        line((-hw, y, 0), (-hw, y, -depth), grid)
        line((hw, y, 0), (hw, y, -depth), grid)
        line((-hw, y, -depth), (hw, y, -depth), grid)

    def cube(center, size, color):
        cx, cy, cz = center
        h = size / 2
        v = [(cx + sx * h, cy + sy * h, cz + sz * h) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
        for i in range(8):
            for j in range(i + 1, 8):
                if sum(a != b for a, b in zip(v[i], v[j])) == 1:
                    line(v[i], v[j], color)

    cube((-90, -hh + 30, -120), 60, (80, 200, 255))           # 앞쪽 상자
    cube((-40, -hh + 25, -300), 50, (120, 255, 140))          # 앞 상자에 가려지는 자리
    cube((100, 10, -220), 45, (255, 170, 90))
    cube((30, 20, 60), 25, (200, 120, 255))                   # 화면 앞으로 튀어나온 상자
    return segs


def render(segs, eye, screen: config.Screen) -> np.ndarray:
    img = np.zeros((screen.res_y, screen.res_x, 3), np.uint8)
    fr = g.off_axis_frustum(eye, screen)
    a = np.array([s[0] for s in segs], dtype=float)
    b = np.array([s[1] for s in segs], dtype=float)
    pa, oka = g.project_points(a, eye, screen, fr)
    pb, okb = g.project_points(b, eye, screen, fr)
    lim = 20000
    for i, (_, _, color) in enumerate(segs):
        if oka[i] and okb[i] and np.abs(pa[i]).max() < lim and np.abs(pb[i]).max() < lim:
            cv2.line(img, tuple(int(v) for v in pa[i]), tuple(int(v) for v in pb[i]), color, 2, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="mediapipe", choices=["mediapipe", "litert", "litert-cpu"])
    ap.add_argument("--model", help="litert 백엔드용 .tflite 경로")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--gst", help="GStreamer 파이프라인 문자열 (CSI 카메라용, appsink 로 끝나야 함)")
    ap.add_argument("--listen", type=int, help="노트북 웹캠을 네트워크로 받기 (보드에서, 포트 번호)")
    ap.add_argument("--headless", action="store_true", help="창 없이 1초마다 측정값만 출력 (SSH용)")
    ap.add_argument("--calib-dist", type=float, default=500.0, help="'c' 를 누를 때의 눈–화면 거리(mm)")
    ap.add_argument("--latency-ms", type=float, default=40.0, help="칼만 예측으로 보상할 지연")
    ap.add_argument("--windowed", action="store_true")
    ap.add_argument("--frames", type=int, default=0, help="이 프레임 수만큼 돌고 요약을 찍고 종료 (0 = 무한)")
    ap.add_argument("--calibrate", action="store_true",
                    help="창 없이 초점거리 보정: --calib-dist 거리에서 정면을 보고 실행하면 calib.json 저장 후 종료")
    ap.add_argument("--json", action="store_true", help="프레임별 상태를 표준 출력으로 내보냄")
    args = ap.parse_args()

    screen, cam, viewer = config.load()
    backend = make_backend(args.backend, args.model)
    STATS["backend"] = backend.name

    if args.listen:
        from netcam import TcpCamera
        cap = TcpCamera(args.listen)
    elif args.gst:
        cap = cv2.VideoCapture(args.gst, cv2.CAP_GSTREAMER)
    elif sys.platform.startswith("linux"):
        # USB 웹캠은 MJPG 로 받아야 720p 30fps 가 나온다 (기본 YUYV 는 USB2 대역폭 때문에 10fps 안팎)
        cap = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam.height)
        cap.set(cv2.CAP_PROP_FPS, 30)
    else:
        cap = cv2.VideoCapture(args.camera)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam.height)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("웹캠을 열 수 없습니다 (--camera 번호 확인)")
    cam.height, cam.width = frame.shape[:2]          # 실제로 잡힌 해상도에 맞춘다
    if args.listen:
        cap.push_back(frame)                          # 노트북이 이 프레임의 응답을 기다린다

    if args.calibrate:
        calibrate(cap, backend, cam, screen, viewer, args.calib_dist)
        return

    win = "window"
    fullscreen = not args.windowed and not args.headless
    if not args.headless:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    if fullscreen:
        cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    segs = build_scene(screen)
    head = g.HeadRotation(cam)
    kalman = g.KalmanCV()
    use_kalman = use_predict = show_cam = show_map = True
    fmap = viz.FrustumMap(screen, cam)
    eye = np.array([0.0, 0.0, 500.0])
    raw = eye.copy()
    last_t = time.perf_counter()
    t_track = t_cpu = 0.0
    last_lm = None
    n_frames = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = time.perf_counter()
        dt, last_t = now - last_t, now

        t0 = time.perf_counter()
        lm = backend(frame, int(now * 1000))
        t1 = time.perf_counter()

        if lm is not None:
            last_lm = lm
            p_cam = g.eye_position_camera(lm, cam, viewer.ipd_mm, head.foreshortening(lm))
            raw = g.camera_to_screen(p_cam, cam, screen)
            if use_kalman:
                sz = g.depth_sigma(p_cam[2], cam, viewer.ipd_mm)
                sxy = max(p_cam[2] / cam.focal_px * 0.7, 0.3)
                kalman.update(raw, dt, np.array([sxy, sxy, sz]))
                eye = kalman.predict(args.latency_ms / 1000 if use_predict else 0.0)
            else:
                eye = raw
        fr = g.off_axis_frustum(eye, screen)
        t2 = time.perf_counter()
        t_track = 0.9 * t_track + 0.1 * (t1 - t0) * 1000
        t_cpu = 0.9 * t_cpu + 0.1 * (t2 - t1) * 1000
        if args.listen:
            cap.reply({"tracked": lm is not None, "eye_mm": [float(v) for v in eye],
                       "frustum": [float(v) for v in (fr.left, fr.right, fr.bottom, fr.top, fr.near, fr.far)],
                       "track_ms": (t1 - t0) * 1000, "cpu_ms": (t2 - t1) * 1000,
                       "decode_ms": cap.decode_ms, "backend": backend.name,
                       "eyes": viz.eye_marks(lm) if lm is not None else None})
        STATS["track_ms"].append((t1 - t0) * 1000)
        STATS["cpu_ms"].append((t2 - t1) * 1000)
        STATS["dt"].append(dt)
        STATS["tracked"].append(lm is not None)
        if args.frames and len(STATS["track_ms"]) >= args.frames:
            break

        if args.json:
            print(json.dumps({"t": now, "tracked": lm is not None, "eye_mm": [round(float(v), 1) for v in eye],
                              "frustum": [round(float(v), 3) for v in (fr.left, fr.right, fr.bottom, fr.top)],
                              "near": fr.near, "far": fr.far}), flush=True)

        if args.headless:
            n_frames += 1
            if n_frames % 30 == 0:
                print(f"{backend.name}  track {t_track:5.1f} ms  cpu {t_cpu:5.2f} ms  {1 / max(dt, 1e-3):5.1f} fps  "
                      f"eye {eye.round(0)}  tracked={lm is not None}", flush=True)
            continue

        fmap.push(now, eye, lm is not None)
        img = render(segs, eye, screen)
        H, W = img.shape[:2]
        hf, vf = fr.fov_deg()
        hud = [f"{backend.name}  track {t_track:4.1f} ms   cpu {t_cpu:4.2f} ms   {1 / max(dt, 1e-3):4.1f} fps",
               f"eye (mm)  x {eye[0]:+7.1f}   y {eye[1]:+7.1f}   z {eye[2]:7.1f}" + ("" if lm is not None else "   [no face]"),
               f"frustum fov  {hf:4.1f} x {vf:4.1f} deg   cam f {cam.focal_px:6.1f} px (hfov {cam.hfov_deg:4.1f})",
               f"kalman {'on' if use_kalman else 'off'}   predict {'on' if use_predict else 'off'} ({args.latency_ms:.0f} ms)"]
        for i, text in enumerate(hud):
            cv2.putText(img, text, (24, 40 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (230, 230, 230), 1, cv2.LINE_AA)
        if show_cam:
            viz.draw_camera_panel(img, frame, viz.eye_marks(lm) if lm is not None else None,
                                  eye[2] if lm is not None else None, W - 500, H - 290)
        if show_map:
            fmap.draw(img, eye, 20, H - 320)
        cv2.imshow(win, img)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("k"):
            use_kalman = not use_kalman
            kalman.reset()
        elif key == ord("p"):
            use_predict = not use_predict
        elif key == ord("d"):
            show_cam = not show_cam
        elif key == ord("m"):
            show_map = not show_map
        elif key == ord("f"):
            fullscreen = not fullscreen
            cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
        elif key == ord("c") and last_lm is not None:
            # 지금 얼굴이 calib-dist 에 있다고 보고 f 를 역산한다 (정면을 볼 것)
            left, right = g.eye_pixels(last_lm)
            cam.f_px = float(np.linalg.norm(right - left)) * args.calib_dist / viewer.ipd_mm
            head = g.HeadRotation(cam)
            kalman.reset()
            config.save(screen, cam, viewer)
            print(f"보정 완료: f = {cam.f_px:.1f} px (hfov {cam.hfov_deg:.1f}°) → calib.json")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    finally:
        print_summary()
