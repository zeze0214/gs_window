"""기하 계산 검증. 웹캠 없이 돈다:  python test_geometry.py"""
import cv2
import numpy as np

import config
import geometry as g

screen, cam, viewer = config.Screen(), config.Camera(), config.Viewer()
f, cx, cy = cam.focal_px, cam.width / 2, cam.height / 2


def synth_landmarks(eye_screen, yaw_deg=0.0, pitch_deg=0.0):
    """화면 좌표계의 눈 중점 + 머리 회전 → 가짜 랜드마크 (N,2)."""
    cpos = np.array(cam.position_mm(screen))
    mid_cam = np.array([cpos[0] - eye_screen[0], cpos[1] - eye_screen[1], eye_screen[2] - cpos[2]])
    R, _ = cv2.Rodrigues(np.array([np.radians(pitch_deg), np.radians(yaw_deg), 0.0]))
    scale = 0.21                                   # 모델 단위 → mm (대략)
    model_mid = np.array([0.0, -170.0, 135.0]) * scale   # 모델에서 두 눈 사이 중점
    lm = np.zeros((478, 2))

    def proj(p_head_mm):
        p = R @ (p_head_mm - model_mid) + mid_cam
        return np.array([f * p[0] / p[2] + cx, f * p[1] / p[2] + cy])

    for idx, p in zip(g.PNP_IDX, g.FACE_MODEL * scale):
        lm[idx] = proj(p)
    # 눈꼬리(33, 263)는 위 PnP 점으로 이미 찍혔다. 눈머리는 두 점의 중점이 IPD/2 에 오도록 둔다.
    outer = 225.0 * scale
    inner = viewer.ipd_mm - outer
    lm[133] = proj(model_mid + np.array([-inner, 0, 0]))
    lm[362] = proj(model_mid + np.array([inner, 0, 0]))
    return lm


def recover(lm, use_pnp=True):
    fs = g.HeadRotation(cam).foreshortening(lm) if use_pnp else 1.0
    return g.camera_to_screen(g.eye_position_camera(lm, cam, viewer.ipd_mm, fs), cam, screen)


# 1. 정면 얼굴: 눈 위치가 그대로 복원되는가
for eye in [(0, 0, 500), (120, -40, 450), (-200, 80, 700), (60, 150, 350)]:
    err = np.abs(recover(synth_landmarks(eye)) - eye).max()
    assert err < 1.0, (eye, err)
print("1. 정면 얼굴 복원 오차 < 1 mm")

# 2. 고개를 돌렸을 때: PnP 보정이 깊이 오차를 줄이는가
eye = np.array([50.0, 0.0, 500.0])
for yaw in (15, 30):
    lm = synth_landmarks(eye, yaw_deg=yaw)
    e_raw = abs(recover(lm, use_pnp=False)[2] - eye[2])
    e_pnp = abs(recover(lm, use_pnp=True)[2] - eye[2])
    print(f"2. yaw {yaw:2d}°: 깊이 오차  보정 없음 {e_raw:5.1f} mm → PnP 보정 {e_pnp:4.1f} mm")
    assert e_pnp < e_raw and e_pnp < 10

# 3. frustum: 화면 네 모서리가 NDC 모서리에, 임의 점은 눈–점 광선과 화면의 교점에 떨어지는가
rng = np.random.default_rng(0)
hw, hh = screen.width_mm / 2, screen.height_mm / 2
for _ in range(200):
    eye = np.array([rng.uniform(-300, 300), rng.uniform(-200, 200), rng.uniform(250, 900)])
    corners = np.array([(-hw, -hh, 0), (hw, -hh, 0), (hw, hh, 0), (-hw, hh, 0)], dtype=float)
    px, ok = g.project_points(corners, eye, screen)
    want = np.array([(0, screen.res_y), (screen.res_x, screen.res_y), (screen.res_x, 0), (0, 0)])
    assert ok.all() and np.abs(px - want).max() < 1e-6
    pts = np.c_[rng.uniform(-400, 400, 20), rng.uniform(-300, 300, 20), rng.uniform(-800, 150, 20)]
    px, ok = g.project_points(pts, eye, screen)
    s = eye + (pts - eye) * (eye[2] / (eye[2] - pts[:, 2]))[:, None]      # 광선 ∩ z=0
    want = np.c_[(s[:, 0] + hw) / screen.width_mm * screen.res_x, (hh - s[:, 1]) / screen.height_mm * screen.res_y]
    assert ok.all() and np.abs(px - want).max() < 1e-6
print("3. off-axis 투영 = 눈–점 광선과 화면의 교점 (200개 눈 위치)")

# 4. 칼만: 잡음을 줄이고, 등속 운동에서 예측이 실제 미래 위치에 가까운가
dt, v = 1 / 30, np.array([300.0, 0.0, -100.0])
kf, sig = g.KalmanCV(), np.array([0.5, 0.5, 6.0])
err_raw, err_kf, err_lag, err_pred = [], [], [], []
for i in range(300):
    truth = np.array([-200.0, 0.0, 600.0]) + v * (i * dt)
    future = truth + v * 0.04                      # 화면에 그려질 시점(40 ms 뒤)의 실제 위치
    z = truth + rng.normal(0, sig)
    est = kf.update(z, dt, sig)
    if i > 60:
        err_raw.append(np.linalg.norm(z - truth))
        err_kf.append(np.linalg.norm(est - truth))
        err_lag.append(np.linalg.norm(z - future))
        err_pred.append(np.linalg.norm(kf.predict(0.04) - future))
print(f"4. 칼만 (등속 316 mm/s): 현재 위치 오차  측정 {np.mean(err_raw):.1f} → 필터 {np.mean(err_kf):.1f} mm")
print(f"   40 ms 뒤 위치 오차  예측 없음 {np.mean(err_lag):.1f} → 예측 {np.mean(err_pred):.1f} mm")
assert np.mean(err_kf) < np.mean(err_raw) and np.mean(err_pred) < np.mean(err_lag)

print(f"\n카메라 초점거리(기본값) {f:.1f} px, HFOV {cam.hfov_deg:.1f}°")
for z in (400, 500, 700):
    print(f"  Z={z} mm 에서 눈 사이 {f * viewer.ipd_mm / z:5.1f} px, 깊이 잡음 ≈ {g.depth_sigma(z, cam, viewer.ipd_mm):.1f} mm")
