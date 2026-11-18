"""노트북 쪽: 내장 웹캠 프레임을 보드로 보내고, 보드(NPU)가 계산한 눈 위치로 화면을 그린다.

보드에서 먼저 (서버 역할):
    ~/qai/bin/python demo.py --backend litert --model face_landmark_detector.tflite --listen 5000 --headless
노트북 PowerShell에서:
    python remote_view.py --host <보드 IP>

화면 표시: 노트북 → 보드 · 보드 처리 · 보드 → 노트북 지연을 따로 보여 준다 (netcam.py 의 시계 맞추기).
키:  q 종료 · d 웹캠 패널 · m frustum 지도 · f 전체화면
"""
from __future__ import annotations

import argparse
import socket
import time

import cv2
import numpy as np

import config
import demo
import viz
from netcam import BoardLink


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True, help="보드 IP 주소")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--quality", type=int, default=80, help="JPEG 품질 (낮추면 전송이 빨라짐)")
    ap.add_argument("--windowed", action="store_true")
    args = ap.parse_args()

    screen, cam_cfg, _ = config.load()
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_cfg.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_cfg.height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("웹캠을 열 수 없습니다 (--camera 번호 확인)")

    print(f"보드 {args.host}:{args.port} 에 연결 중 ...")
    link = BoardLink(args.host, args.port)
    link.sync(30)
    print(f"연결됨. 시계 맞추기 오차 ±{link.clock.uncertainty_ms:.1f} ms")

    win = "window"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    fullscreen = not args.windowed
    if fullscreen:
        cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    segs = demo.build_scene(screen)
    fmap = viz.FrustumMap(screen, cam_cfg)
    show_cam = show_map = True
    last_t = time.perf_counter()
    log = {k: [] for k in ("enc_ms", "up_ms", "board_ms", "down_ms", "total_ms", "track_ms", "dt", "kb")}
    n = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now = time.perf_counter()
            dt, last_t = now - last_t, now

            te = time.perf_counter()
            ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
            enc_ms = (time.perf_counter() - te) * 1000
            r, lat = link.exchange(jpg.tobytes())
            n += 1
            if n % 150 == 0:
                link.sync(3)          # 두 시계가 조금씩 어긋나므로 10초마다 다시 맞춘다
            for k, v in (("enc_ms", enc_ms), ("up_ms", lat["up_ms"]), ("board_ms", lat["board_ms"]),
                         ("down_ms", lat["down_ms"]), ("total_ms", lat["total_ms"]),
                         ("track_ms", r["track_ms"]), ("dt", dt), ("kb", len(jpg) / 1024)):
                log[k].append(v)

            eye = np.array(r["eye_mm"])
            fmap.push(now, eye, r["tracked"])
            img = demo.render(segs, eye, screen)
            H, W = img.shape[:2]

            hud = [
                f"laptop -> board {lat['up_ms']:5.1f} ms   board {lat['board_ms']:5.1f} ms   board -> laptop {lat['down_ms']:5.1f} ms"
                f"   (clock sync +-{lat['sync_pm_ms']:.1f} ms)",
                f"board: decode {r['decode_ms']:4.1f}  track {r['track_ms']:4.1f} ({r['backend']})  cpu {r['cpu_ms']:4.2f} ms"
                f"     laptop: encode {enc_ms:4.1f} ms   frame {len(jpg) / 1024:5.1f} KB   {1 / max(dt, 1e-3):4.1f} fps",
                f"eye (mm)  x {eye[0]:+7.1f}   y {eye[1]:+7.1f}   z {eye[2]:7.1f}" + ("" if r["tracked"] else "   [no face]"),
            ]
            for i, text in enumerate(hud):
                cv2.putText(img, text, (24, 40 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 230, 230), 1, cv2.LINE_AA)
            viz.draw_latency_bar(img, [
                ("encode", enc_ms, (180, 180, 180)),
                ("up", lat["up_ms"], (255, 190, 60)),
                ("board", lat["board_ms"], (0, 215, 255)),
                ("down", lat["down_ms"], (120, 220, 0)),
            ], 24, 40 + 30 * len(hud) - 8, w=min(900, W - 200), full_ms=100.0)

            if show_cam:
                marks = r.get("eyes") if r["tracked"] else None
                note = None
                if r["tracked"] and marks is None:   # 옛 demo 파일은 눈 좌표를 안 보낸다
                    note = f"tracked (z {eye[2]:.0f} mm) - board sends no eye boxes"
                viz.draw_camera_panel(img, frame, marks, eye[2] if r["tracked"] else None, W - 500, H - 290, note=note)
            if show_map:
                fmap.draw(img, eye, 20, H - 320)
            cv2.imshow(win, img)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("d"):
                show_cam = not show_cam
            elif key == ord("m"):
                show_map = not show_map
            elif key == ord("f"):
                fullscreen = not fullscreen
                cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
    except (ConnectionError, socket.timeout) as e:
        print(f"보드와 연결이 끊겼습니다: {e}")
    finally:
        link.close()
        cap.release()
        cv2.destroyAllWindows()
        print_summary(log, link.clock.uncertainty_ms if link.clock.samples else 0.0)


def print_summary(log: dict, sync_pm: float, skip: int = 30) -> None:
    if len(log["total_ms"]) <= skip:
        return
    med = {k: float(np.median(v[skip:])) for k, v in log.items()}
    p95 = {k: float(np.percentile(v[skip:], 95)) for k, v in log.items()}
    print(f"\n=== 원격 측정 요약 ({len(log['total_ms']) - skip} 프레임, 중앙값 / 95%) ===")
    print(f"  노트북 JPEG 압축   : {med['enc_ms']:6.1f} / {p95['enc_ms']:6.1f} ms")
    print(f"  노트북 → 보드      : {med['up_ms']:6.1f} / {p95['up_ms']:6.1f} ms   (프레임 평균 {np.mean(log['kb'][skip:]):.1f} KB)")
    print(f"  보드 처리          : {med['board_ms']:6.1f} / {p95['board_ms']:6.1f} ms   (그중 추적 {med['track_ms']:.1f} ms)")
    print(f"  보드 → 노트북      : {med['down_ms']:6.1f} / {p95['down_ms']:6.1f} ms")
    print(f"  보내고 받기까지    : {med['total_ms']:6.1f} / {p95['total_ms']:6.1f} ms")
    print(f"  화면 갱신          : {1 / med['dt']:5.1f} fps")
    print(f"  (한 방향 값의 시계 오차 ±{sync_pm:.1f} ms)")


if __name__ == "__main__":
    main()
