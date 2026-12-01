"""CPU 단계: 랜드마크 → 눈 3D 위치 → 칼만 예측 → off-axis frustum.

백엔드(MediaPipe / LiteRT+NPU)와 무관하게 동작하도록 홍채 대신
눈꼬리·눈머리 중점을 눈 중심으로 쓴다 (468점 모델에도 있는 점들).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from config import Camera, Screen

# MediaPipe Face Mesh 인덱스 (이미지 기준 왼쪽 눈 = 피사체의 오른쪽 눈)
EYE_IMG_LEFT = (33, 133)     # 바깥 눈꼬리, 안쪽 눈머리
EYE_IMG_RIGHT = (362, 263)   # 안쪽 눈머리, 바깥 눈꼬리
PNP_IDX = (1, 152, 33, 263, 61, 291)   # 코끝, 턱, 양 눈꼬리, 양 입꼬리

# 일반 얼굴 모델. 카메라 좌표계와 같은 방향(x 오른쪽, y 아래, z 카메라에서 멀어짐)으로
# 정의해서 정면 얼굴일 때 R ≈ I 가 되도록 했다. 단위는 임의(회전만 쓴다).
FACE_MODEL = np.array([
    (0.0, 0.0, 0.0),          # 코끝
    (0.0, 330.0, 65.0),       # 턱
    (-225.0, -170.0, 135.0),  # 이미지 왼쪽 눈꼬리
    (225.0, -170.0, 135.0),   # 이미지 오른쪽 눈꼬리
    (-150.0, 150.0, 125.0),   # 이미지 왼쪽 입꼬리
    (150.0, 150.0, 125.0),    # 이미지 오른쪽 입꼬리
], dtype=np.float64)


# ---------------------------------------------------------------- 눈 3D 위치

def eye_pixels(lm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """lm: (N,2) 픽셀 좌표. 두 눈 중심(픽셀)을 돌려준다."""
    left = lm[list(EYE_IMG_LEFT)].mean(axis=0)
    right = lm[list(EYE_IMG_RIGHT)].mean(axis=0)
    return left, right


class HeadRotation:
    """solvePnP로 머리 회전만 구해, 고개를 돌렸을 때 눈 사이 거리가
    화면상에서 줄어드는 비율(foreshortening)을 돌려준다."""

    def __init__(self, cam: Camera):
        f = cam.focal_px
        self.K = np.array([[f, 0, cam.width / 2], [0, f, cam.height / 2], [0, 0, 1]], dtype=np.float64)
        self.rvec = None
        self.tvec = None

    def foreshortening(self, lm: np.ndarray) -> float:
        pts = lm[list(PNP_IDX)].astype(np.float64)
        try:
            if self.rvec is None:
                ok, rvec, tvec = cv2.solvePnP(FACE_MODEL, pts, self.K, None, flags=cv2.SOLVEPNP_EPNP)
            else:
                ok, rvec, tvec = cv2.solvePnP(FACE_MODEL, pts, self.K, None, self.rvec, self.tvec,
                                              useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
        except cv2.error:
            ok = False
        if not ok or tvec[2, 0] <= 0:
            self.rvec = self.tvec = None
            return 1.0
        self.rvec, self.tvec = rvec, tvec
        R, _ = cv2.Rodrigues(rvec)
        # 두 눈을 잇는 머리 x축 r 이 이미지에 투영된 길이. 얼굴이 광축에서 벗어나 있으면
        # 깊이 성분 r_z 도 픽셀 이동을 만들므로 (X/Z, Y/Z) 만큼 빼 준다.
        left, right = eye_pixels(lm)
        a, b = ((left + right) / 2 - self.K[:2, 2]) / self.K[0, 0]
        r = R[:, 0]
        return float(np.clip(np.hypot(r[0] - a * r[2], r[1] - b * r[2]), 0.5, 1.2))


def eye_position_camera(lm: np.ndarray, cam: Camera, ipd_mm: float, foreshorten: float = 1.0) -> np.ndarray:
    """두 눈의 중점을 카메라 좌표계(mm; x 이미지 오른쪽, y 아래, z 앞)로 구한다.
    Z = f · IPD · foreshorten / ipd_px
    """
    left, right = eye_pixels(lm)
    ipd_px = float(np.linalg.norm(right - left))
    if ipd_px < 1e-3:
        raise ValueError("눈 사이 픽셀 거리가 0")
    f = cam.focal_px
    z = f * ipd_mm * foreshorten / ipd_px
    u, v = (left + right) / 2
    return np.array([(u - cam.width / 2) * z / f, (v - cam.height / 2) * z / f, z])


def camera_to_screen(p_cam: np.ndarray, cam: Camera, screen: Screen) -> np.ndarray:
    """카메라는 관람자를 마주 보므로 화면 좌표계와 z축 기준 180° 돌아 있다.
    광축이 화면 법선보다 pitch_up_deg 만큼 위를 향하면(x축 둘레 회전) 그만큼 돌려서 화면 좌표계로 옮긴다."""
    cx, cy, cz = cam.position_mm(screen)
    x, y, z = -p_cam[0], -p_cam[1], p_cam[2]          # 화면과 나란한 카메라 기준: x 오른쪽, y 위, z 관람자 쪽
    pitch = np.radians(getattr(cam, "pitch_up_deg", 0.0))
    if pitch:
        c, s = np.cos(pitch), np.sin(pitch)
        y, z = y * c + z * s, -y * s + z * c           # 광축 위의 점 (0, 0, z) -> (0, z sin, z cos)
    return np.array([cx + x, cy + y, cz + z])


def depth_sigma(z_mm: float, cam: Camera, ipd_mm: float, sigma_px: float = 0.7) -> float:
    """랜드마크 잡음 sigma_px 가 깊이 잡음으로 번지는 크기. Z² 에 비례한다."""
    return z_mm ** 2 / (cam.focal_px * ipd_mm) * sigma_px * np.sqrt(2)


# ---------------------------------------------------------------- 칼만 필터

class KalmanCV:
    """등속 모델 칼만 필터. 상태 = [위치(3), 속도(3)] (mm, mm/s)."""

    def __init__(self, accel_sigma: float = 2500.0):
        self.accel_sigma = accel_sigma   # 머리 가속도 잡음 (mm/s²)
        self.x = None
        self.P = None

    def update(self, z: np.ndarray, dt: float, meas_sigma: np.ndarray) -> np.ndarray:
        if self.x is None:
            self.x = np.concatenate([z, np.zeros(3)])
            self.P = np.diag([*(meas_sigma ** 2), 1e6, 1e6, 1e6])
            return self.x[:3].copy()
        dt = float(np.clip(dt, 1e-3, 0.2))
        I3 = np.eye(3)
        F = np.block([[I3, dt * I3], [np.zeros((3, 3)), I3]])
        q = self.accel_sigma ** 2
        Q = q * np.block([[dt ** 4 / 4 * I3, dt ** 3 / 2 * I3], [dt ** 3 / 2 * I3, dt ** 2 * I3]])
        x = F @ self.x
        P = F @ self.P @ F.T + Q
        H = np.hstack([I3, np.zeros((3, 3))])
        S = H @ P @ H.T + np.diag(meas_sigma ** 2)
        K = P @ H.T @ np.linalg.inv(S)
        self.x = x + K @ (z - H @ x)
        self.P = (np.eye(6) - K @ H) @ P
        return self.x[:3].copy()

    def predict(self, ahead_s: float) -> np.ndarray:
        """지연 보상: ahead_s 초 뒤의 위치 (상태는 바꾸지 않는다)."""
        return self.x[:3] + self.x[3:] * ahead_s

    def reset(self) -> None:
        self.x = self.P = None


class OneEuro:
    """One Euro filter (Casiez et al., CHI 2012) for the eye position, in mm.

    An adaptive low-pass filter: while the head is still the cut-off frequency is min_cutoff (strong smoothing,
    the picture holds steady); the faster the head moves, the higher the cut-off (min_cutoff + beta * speed),
    so fast movements follow with little lag. It does not extrapolate, so measurement noise is never amplified
    (the Kalman prediction does that when the head is still). Speed = length of the smoothed 3D velocity, so
    all axes open up together; z (from the apparent face size) is noisier and gets its own, lower min_cutoff."""

    def __init__(self, min_cutoff=(0.5, 0.5, 0.3), beta: float = 0.02, d_cutoff: float = 1.0):
        self.min_cutoff = np.asarray(min_cutoff, dtype=float)   # Hz, per axis
        self.beta = beta                                        # Hz per (mm/s)
        self.d_cutoff = d_cutoff                                # Hz, smoothing of the speed estimate
        self.x = self.dx = None

    @staticmethod
    def _alpha(cutoff, dt: float):
        tau = 1.0 / (2.0 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def update(self, z: np.ndarray, dt: float) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        if self.x is None:
            self.x, self.dx = z.copy(), np.zeros(3)
            return self.x.copy()
        dt = float(np.clip(dt, 1e-3, 0.2))
        dz = (z - self.x) / dt
        self.dx = self.dx + self._alpha(self.d_cutoff, dt) * (dz - self.dx)
        cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(self.dx))
        self.x = self.x + self._alpha(cutoff, dt) * (z - self.x)
        return self.x.copy()

    def reset(self) -> None:
        self.x = self.dx = None


# ---------------------------------------------------------------- off-axis frustum

@dataclass
class Frustum:
    left: float
    right: float
    bottom: float
    top: float
    near: float
    far: float

    def projection(self) -> np.ndarray:
        """OpenGL glFrustum 과 같은 4x4 행렬 (열 벡터 규약)."""
        l, r, b, t, n, f = self.left, self.right, self.bottom, self.top, self.near, self.far
        return np.array([
            [2 * n / (r - l), 0, (r + l) / (r - l), 0],
            [0, 2 * n / (t - b), (t + b) / (t - b), 0],
            [0, 0, -(f + n) / (f - n), -2 * f * n / (f - n)],
            [0, 0, -1, 0],
        ])

    def fov_deg(self) -> tuple[float, float]:
        h = np.degrees(np.arctan(self.right / self.near) - np.arctan(self.left / self.near))
        v = np.degrees(np.arctan(self.top / self.near) - np.arctan(self.bottom / self.near))
        return float(h), float(v)


def off_axis_frustum(eye: np.ndarray, screen: Screen, near: float = 10.0, far: float = 5000.0) -> Frustum:
    """눈 위치와 화면 네 모서리로 정해지는 비대칭 frustum.
    화면이 z=0 평면에 축 정렬돼 있으므로 Kooima의 일반식이 아래로 단순해진다."""
    ex, ey, ez = eye
    ez = max(float(ez), 1.0)
    s = near / ez
    hw, hh = screen.width_mm / 2, screen.height_mm / 2
    return Frustum((-hw - ex) * s, (hw - ex) * s, (-hh - ey) * s, (hh - ey) * s, near, far)


def view_matrix(eye: np.ndarray) -> np.ndarray:
    """화면이 축 정렬이라 회전 없이 눈 위치만큼 평행이동하면 된다."""
    V = np.eye(4)
    V[:3, 3] = -np.asarray(eye, dtype=float)
    return V


def project_points(points: np.ndarray, eye: np.ndarray, screen: Screen, fr: Frustum | None = None):
    """화면 좌표계의 점(N,3) → 화면 픽셀(N,2) 과 유효 여부(N,)."""
    fr = fr or off_axis_frustum(eye, screen)
    PV = fr.projection() @ view_matrix(eye)
    clip = np.c_[points, np.ones(len(points))] @ PV.T
    w = clip[:, 3]
    ok = w > fr.near
    ndc = clip[:, :2] / np.where(ok, w, 1.0)[:, None]
    px = np.c_[(ndc[:, 0] + 1) / 2 * screen.res_x, (1 - ndc[:, 1]) / 2 * screen.res_y]
    return px, ok
