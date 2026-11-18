"""화면 위 시각화.

  draw_camera_panel : 웹캠 썸네일에 눈 상자 · 눈 사이 선 · 거리 표시
  FrustumMap        : 위(x–z) · 옆(y–z)에서 본 화면 · 방 · frustum · 최근 2초 눈 궤적
  draw_latency_bar  : 구간별 지연을 한 줄 막대로
"""
from __future__ import annotations

import collections

import cv2
import numpy as np

from config import Camera, Screen
import geometry as g

FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN = (120, 220, 0)
YELLOW = (0, 215, 255)
CYAN = (255, 190, 60)
WHITE = (235, 235, 235)
GRAY = (120, 120, 120)


# ---------------------------------------------------------------- 눈 표시

def eye_marks(lm: np.ndarray) -> dict:
    """랜드마크 → 눈 중심 2개 · 눈 상자 2개 (카메라 픽셀). JSON 으로 보낼 수 있게 리스트로."""
    centers, boxes = [], []
    for outer, inner in (g.EYE_IMG_LEFT, g.EYE_IMG_RIGHT):
        c = (lm[outer] + lm[inner]) / 2
        half = 0.75 * float(np.linalg.norm(lm[outer] - lm[inner]))
        centers.append([float(c[0]), float(c[1])])
        boxes.append([float(c[0] - half), float(c[1] - half), float(c[0] + half), float(c[1] + half)])
    return {"centers": centers, "boxes": boxes}


def draw_camera_panel(img: np.ndarray, frame: np.ndarray, marks: dict | None, z_mm: float | None,
                      x: int, y: int, w: int = 480, h: int = 270, note: str | None = None) -> None:
    """img 의 (x, y) 에 거울 모드 웹캠 썸네일을 그리고 그 위에 눈 추적 표시를 얹는다."""
    fh, fw = frame.shape[:2]
    thumb = cv2.flip(cv2.resize(frame, (w, h)), 1)
    sx, sy = w / fw, h / fh

    def m(px, py):                       # 카메라 픽셀 → 거울 썸네일 픽셀
        return int(round(w - px * sx)), int(round(py * sy))

    if marks:
        for x0, y0, x1, y1 in marks["boxes"]:
            a, b = m(x0, y0), m(x1, y1)
            cv2.rectangle(thumb, (min(a[0], b[0]), a[1]), (max(a[0], b[0]), b[1]), GREEN, 2, cv2.LINE_AA)
        (lx, ly), (rx, ry) = marks["centers"]
        p, q = m(lx, ly), m(rx, ry)
        cv2.line(thumb, p, q, YELLOW, 2, cv2.LINE_AA)
        mid = ((p[0] + q[0]) // 2, (p[1] + q[1]) // 2)
        cv2.circle(thumb, mid, 4, YELLOW, -1, cv2.LINE_AA)
        ipd_px = float(np.hypot(rx - lx, ry - ly))
        label = f"eyes {ipd_px:.0f} px" + (f"  ->  z {z_mm:.0f} mm" if z_mm is not None else "")
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.6, 1)
        cv2.rectangle(thumb, (0, 0), (tw + 16, th + 14), (0, 0, 0), -1)
        cv2.putText(thumb, label, (8, th + 7), FONT, 0.6, YELLOW, 1, cv2.LINE_AA)
    else:
        msg, col = (note, YELLOW) if note else ("no face", (80, 80, 255))
        (tw, th), _ = cv2.getTextSize(msg, FONT, 0.6, 1)
        cv2.rectangle(thumb, (0, 0), (tw + 16, th + 14), (0, 0, 0), -1)
        cv2.putText(thumb, msg, (8, th + 7), FONT, 0.6, col, 1, cv2.LINE_AA)
    cv2.rectangle(thumb, (0, 0), (w - 1, h - 1), GRAY, 1)
    cv2.putText(thumb, "CAMERA (mirrored)", (8, h - 10), FONT, 0.45, WHITE, 1, cv2.LINE_AA)
    img[y:y + h, x:x + w] = thumb


# ---------------------------------------------------------------- frustum 지도

class FrustumMap:
    """위 · 옆에서 본 시야. 눈에서 화면 양 끝을 지나는 선이 방 안으로 뻗는 모습과 눈 궤적."""

    def __init__(self, screen: Screen, cam: Camera, depth: float = 400.0, trail_s: float = 2.0):
        self.screen, self.cam, self.depth, self.trail_s = screen, cam, depth, trail_s
        self.trail: collections.deque = collections.deque()

    def push(self, t: float, eye: np.ndarray, tracked: bool = True) -> None:
        if tracked:
            self.trail.append((t, np.asarray(eye, dtype=float).copy()))
        while self.trail and t - self.trail[0][0] > self.trail_s:
            self.trail.popleft()

    def _view(self, canvas, eye2, half, cam2, idx, title, side):
        """canvas 하나에 단면 하나. eye2 = (가로 · 세로 중 화면 방향 값, z), half = 화면 반폭 또는 반높이."""
        h, w = canvas.shape[:2]
        z_min, z_max, a_rng, top = -self.depth - 60, 850.0, 330.0, 26
        if not side:   # 위에서: 가로 = x, 세로 = z (장면이 위, 관람자가 아래)
            s = min((w - 10) / (2 * a_rng), (h - top - 6) / (z_max - z_min))
            def P(a, z):
                return int(round(w / 2 + a * s)), int(round(top + (z - z_min) * s))
        else:          # 옆에서: 가로 = z (장면이 왼쪽, 관람자가 오른쪽), 세로 = y (위가 +)
            s = min((w - 10) / (z_max - z_min), (h - top - 6) / (2 * a_rng))
            def P(a, z):
                return int(round(5 + (z - z_min) * s)), int(round(top + (h - top) / 2 - a * s))
        # 방
        cv2.rectangle(canvas, P(-half, 0), P(half, -self.depth), (70, 70, 70), 1)
        for k in (1, 2, 3):
            zz = -self.depth * k / 4
            cv2.line(canvas, P(-half, zz), P(half, zz), (50, 50, 50), 1)
        # frustum: 눈 → 화면 양 끝 → 방 뒷벽까지
        e_a, e_z = eye2
        if e_z > 1:
            far = []
            for edge in (-half, half):
                t = (e_z + self.depth) / e_z
                far.append((e_a + (edge - e_a) * t, -self.depth))
            poly = np.array([P(-half, 0), P(*far[0]), P(*far[1]), P(half, 0)], np.int32)
            overlay = canvas.copy()
            cv2.fillPoly(overlay, [poly], CYAN)
            cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0, canvas)
            for edge, f in zip((-half, half), far):
                cv2.line(canvas, P(e_a, e_z), P(edge, 0), CYAN, 1, cv2.LINE_AA)
                cv2.line(canvas, P(edge, 0), P(*f), CYAN, 1, cv2.LINE_AA)
        # 화면 · 카메라
        cv2.line(canvas, P(-half, 0), P(half, 0), WHITE, 3)
        cv2.circle(canvas, P(cam2, 0), 4, (0, 0, 0), -1)
        cv2.circle(canvas, P(cam2, 0), 4, WHITE, 1)
        # 궤적 (오래된 점일수록 흐리게)
        n = len(self.trail)
        for i in range(1, n):
            a0, a1 = self.trail[i - 1][1], self.trail[i][1]
            k = i / n
            col = tuple(int(c * (0.25 + 0.75 * k)) for c in YELLOW)
            cv2.line(canvas, P(a0[idx], a0[2]), P(a1[idx], a1[2]), col, 2, cv2.LINE_AA)
        cv2.circle(canvas, P(e_a, e_z), 7, YELLOW, -1, cv2.LINE_AA)
        cv2.circle(canvas, P(e_a, e_z), 7, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(canvas, title, (8, 18), FONT, 0.5, WHITE, 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (0, 0), (w - 1, h - 1), GRAY, 1)

    def draw(self, img: np.ndarray, eye: np.ndarray, x: int, y: int, w: int = 640, h: int = 300) -> None:
        region = img[y:y + h, x:x + w]
        canvas = (region * 0.08).astype(np.uint8)
        half_w, half_h = self.screen.width_mm / 2, self.screen.height_mm / 2
        cx, cy, _ = self.cam.position_mm(self.screen)
        gap = 10
        vw = (w - gap) // 2
        self._view(canvas[:, :vw], (eye[0], eye[2]), half_w, cx, 0,
                   f"TOP   x {eye[0]:+.0f}  z {eye[2]:.0f} mm", side=False)
        self._view(canvas[:, vw + gap:], (eye[1], eye[2]), half_h, cy, 1,
                   f"SIDE  y {eye[1]:+.0f}  z {eye[2]:.0f} mm", side=True)
        img[y:y + h, x:x + w] = canvas


# ---------------------------------------------------------------- 지연 막대

def draw_latency_bar(img: np.ndarray, parts: list[tuple[str, float, tuple]], x: int, y: int,
                     w: int = 900, h: int = 26, full_ms: float = 100.0) -> None:
    """parts = [(이름, ms, BGR 색), ...] 를 왼쪽부터 이어 붙인 막대. full_ms 가 막대 전체 폭."""
    cv2.rectangle(img, (x, y), (x + w, y + h), (60, 60, 60), 1)
    cur = x
    for name, ms, col in parts:
        seg = int(round(max(ms, 0.0) / full_ms * w))
        if seg <= 0:
            continue
        end = min(cur + seg, x + w)
        cv2.rectangle(img, (cur, y + 1), (end, y + h - 1), col, -1)
        label = f"{name} {ms:.1f}"
        (tw, _), _ = cv2.getTextSize(label, FONT, 0.45, 1)
        if end - cur > tw + 8:
            cv2.putText(img, label, (cur + 4, y + h - 8), FONT, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        cur = end
    total = sum(max(p[1], 0.0) for p in parts)
    cv2.putText(img, f"{total:.1f} ms", (x + w + 10, y + h - 7), FONT, 0.55, WHITE, 1, cv2.LINE_AA)
    for k in range(1, int(full_ms // 10)):
        tx = x + int(w * k * 10 / full_ms)
        cv2.line(img, (tx, y + h), (tx, y + h + 4), GRAY, 1)
