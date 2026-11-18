"""새 컴퓨터 · 모니터 · 웹캠에 맞춰 calib.json 을 만든다.

    python setup_screen.py --show                                  # 지금 쓰는 값 보기
    python setup_screen.py --diag 15.6 --res 1920x1080             # 대각 인치 + 해상도
    python setup_screen.py --size 309.6x174.2 --res 2880x1620      # 자로 잰 화면 크기(mm)
    python setup_screen.py --diag 14 --res 1920x1200 --cam-above 6 --ipd 61

화면 크기는 테두리를 뺀, 그림이 나오는 부분의 가로 x 세로다.
웹캠이 바뀌면 이전 초점거리 보정값을 지우므로, 끝나면 반드시 다시 보정할 것:
    python demo.py              → 50 cm 에 앉아 c 키
    python demo.py --calibrate  → 창 없이 (보드)
"""
from __future__ import annotations

import argparse
import math

import config


def parse_pair(text: str, kind=float) -> tuple:
    a, b = text.lower().replace("×", "x").split("x")
    return kind(a), kind(b)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--show", action="store_true", help="현재 값만 출력하고 종료")
    ap.add_argument("--diag", type=float, help="화면 대각선 (인치)")
    ap.add_argument("--size", help="화면 표시 영역 가로x세로 (mm). --diag 보다 정확")
    ap.add_argument("--res", help="화면 해상도 가로x세로 (예: 1920x1080)")
    ap.add_argument("--cam-above", type=float, help="화면 윗변에서 웹캠 렌즈 중심까지 (mm)")
    ap.add_argument("--cam-x", type=float, help="화면 가로 중심에서 렌즈까지 (mm, 오른쪽 +)")
    ap.add_argument("--dfov", type=float, help="웹캠 대각 시야각 (도). 모르면 두고 보정으로 맞춘다")
    ap.add_argument("--ipd", type=float, help="본인 눈 사이 거리 (mm, 안경 처방전의 PD)")
    ap.add_argument("--keep-camera", action="store_true", help="같은 웹캠이면 기존 초점거리 보정값 유지")
    args = ap.parse_args()

    screen, cam, viewer = config.load()

    if not args.show:
        if args.res:
            screen.res_x, screen.res_y = parse_pair(args.res, int)
        if args.size:
            screen.width_mm, screen.height_mm = parse_pair(args.size)
        elif args.diag:
            aspect = screen.res_x / screen.res_y
            diag_mm = args.diag * 25.4
            screen.width_mm = round(diag_mm * aspect / math.hypot(aspect, 1), 1)
            screen.height_mm = round(screen.width_mm / aspect, 1)
        if args.cam_above is not None:
            cam.offset_above_top_mm = args.cam_above
        if args.cam_x is not None:
            cam.offset_x_mm = args.cam_x
        if args.dfov:
            cam.dfov_deg = args.dfov
        if args.ipd:
            viewer.ipd_mm = args.ipd
        if not args.keep_camera:
            cam.f_px = None
        config.save(screen, cam, viewer)

        ratio = (screen.width_mm / screen.height_mm) / (screen.res_x / screen.res_y)
        if abs(ratio - 1) > 0.03:
            print(f"주의: 화면 크기 비율과 해상도 비율이 {abs(ratio - 1) * 100:.0f}% 다릅니다. 값을 다시 확인하세요")

    print(f"calib.json  ({config.CALIB_FILE})")
    print(f"  화면    {screen.width_mm:.1f} x {screen.height_mm:.1f} mm, {screen.res_x} x {screen.res_y} px")
    print(f"  웹캠    화면 윗변 위 {cam.offset_above_top_mm:.1f} mm, 가로 {cam.offset_x_mm:+.1f} mm")
    if cam.f_px:
        print(f"  초점거리 {cam.f_px:.1f} px (보정됨, 수평 시야각 {cam.hfov_deg:.1f}°)")
    else:
        print(f"  초점거리 보정 안 됨 → 대각 {cam.dfov_deg:.0f}° 가정. 데모에서 c 키 또는 --calibrate 로 보정하세요")
    print(f"  눈 사이 {viewer.ipd_mm:.1f} mm")


if __name__ == "__main__":
    main()
