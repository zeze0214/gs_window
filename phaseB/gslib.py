"""Shared helpers for the Phase B 3DGS scripts (gsplat backend).

Conventions
  world  = metric tag frame (metres): origin tag ID0 centre, +x ID0->ID1, +y away from the
           viewer, +z up (table normal)
  camera = OpenCV / COLMAP (x right, y down, z forward); w2c is 4x4 cam_from_world
  params = dict of tensors in the INRIA 3DGS parameterisation:
           means [N,3], scales [N,3] (log), quats [N,4] (wxyz, unnormalised),
           opacities [N] (logit), sh0 [N,1,3], shN [N,K-1,3]
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from plyfile import PlyData, PlyElement

C0 = 0.28209479177387814
ROOT = Path(__file__).resolve().parent.parent


# ----------------------------------------------------------------------------- metrics
def ssim_map(a, b, win=11, sigma=1.5):
    """a, b: [B,3,H,W] in [0,1] -> SSIM map [B,3,H,W]."""
    g = torch.arange(win, device=a.device, dtype=a.dtype) - win // 2
    g = torch.exp(-(g ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    k = (g[:, None] * g[None, :])[None, None].repeat(3, 1, 1, 1)
    mu_a = F.conv2d(a, k, padding=win // 2, groups=3)
    mu_b = F.conv2d(b, k, padding=win // 2, groups=3)
    s_aa = F.conv2d(a * a, k, padding=win // 2, groups=3) - mu_a ** 2
    s_bb = F.conv2d(b * b, k, padding=win // 2, groups=3) - mu_b ** 2
    s_ab = F.conv2d(a * b, k, padding=win // 2, groups=3) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return ((2 * mu_a * mu_b + c1) * (2 * s_ab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (s_aa + s_bb + c2))


def psnr_ssim(pred, gt, mask=None):
    """pred, gt: [H,W,3] in [0,1]; mask [H,W] bool (True = evaluate). Returns (psnr, ssim)."""
    sm = ssim_map(pred.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])[0].mean(0)
    se = ((pred - gt) ** 2).mean(-1)
    if mask is not None:
        if mask.sum() == 0:
            return float("nan"), float("nan")
        se, sm = se[mask], sm[mask]
    return float(-10 * torch.log10(se.mean().clamp_min(1e-12))), float(sm.mean())


# ----------------------------------------------------------------------------- data
def load_colmap_scene(dense: Path, load_images=True):
    """Undistorted COLMAP workspace (images/ + sparse/) -> dict."""
    import pycolmap
    rec = pycolmap.Reconstruction(dense / "sparse")
    ims = sorted((im for im in rec.images.values() if im.has_pose), key=lambda im: im.name)
    names, w2c, Ks, imgs = [], [], [], []
    W = H = None
    for im in ims:
        cam = rec.cameras[im.camera_id]
        p = cam.params
        model = str(cam.model)
        if "SIMPLE_PINHOLE" in model:
            K = np.array([[p[0], 0, p[1]], [0, p[0], p[2]], [0, 0, 1]])
        elif "PINHOLE" in model:
            K = np.array([[p[0], 0, p[2]], [0, p[1], p[3]], [0, 0, 1]])
        else:
            raise ValueError(f"expected an undistorted PINHOLE camera, got {model}")
        T = im.cam_from_world
        T = T() if callable(T) else T
        M = np.eye(4)
        M[:3, :4] = np.asarray(T.matrix())[:3, :4]
        if load_images:
            bgr = cv2.imread(str(dense / "images" / im.name), cv2.IMREAD_COLOR)
            imgs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        W, H = int(cam.width), int(cam.height)
        names.append(im.name)
        w2c.append(M)
        Ks.append(K)
    xyz = np.array([p.xyz for p in rec.points3D.values()], dtype=np.float32).reshape(-1, 3)
    rgb = np.array([p.color for p in rec.points3D.values()], dtype=np.float32).reshape(-1, 3) / 255.0
    err = np.array([p.error for p in rec.points3D.values()])
    return {"names": names, "w2c": np.stack(w2c).astype(np.float32), "K": np.stack(Ks).astype(np.float32),
            "images": np.stack(imgs) if load_images else None, "W": W, "H": H,
            "xyz": xyz, "rgb": rgb, "err": err}


# ----------------------------------------------------------------------------- PLY (INRIA layout)
def save_ply(path: Path, P: dict):
    g = lambda k: (P[k].detach().cpu().numpy() if torch.is_tensor(P[k]) else np.asarray(P[k]))
    means = g("means")
    sh0 = np.transpose(g("sh0"), (0, 2, 1)).reshape(len(means), -1)
    shN = np.transpose(g("shN"), (0, 2, 1)).reshape(len(means), -1)
    op = g("opacities").reshape(-1, 1)
    sc = g("scales")
    q = g("quats")
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    names = ["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{i}" for i in range(sh0.shape[1])] \
        + [f"f_rest_{i}" for i in range(shN.shape[1])] + ["opacity"] \
        + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)]
    data = np.concatenate([means, np.zeros_like(means), sh0, shN, op, sc, q], axis=1).astype(np.float32)
    dtype = [(n, "f4") for n in names]
    if "object_id" in P:          # optional extra property (after the standard INRIA ones)
        dtype.append(("object_id", "u1"))
    arr = np.empty(len(data), dtype=dtype)
    for i, n in enumerate(names):
        arr[n] = data[:, i]
    if "object_id" in P:
        arr["object_id"] = g("object_id").astype(np.uint8)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(arr, "vertex")]).write(str(path))


def load_ply(path: Path) -> dict:
    v = PlyData.read(str(path))["vertex"]
    n = len(v["x"])
    means = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32)
    sh0 = np.stack([v[f"f_dc_{i}"] for i in range(3)], 1).astype(np.float32)[:, None, :]
    rest = sorted((p.name for p in v.properties if p.name.startswith("f_rest_")), key=lambda s: int(s.split("_")[-1]))
    if rest:
        shN = np.stack([v[r] for r in rest], 1).astype(np.float32).reshape(n, 3, -1).transpose(0, 2, 1)
    else:
        shN = np.zeros((n, 0, 3), np.float32)
    extra = {"object_id": np.asarray(v["object_id"])} if "object_id" in [p.name for p in v.properties] else {}
    return {**extra, "means": means, "sh0": sh0, "shN": np.ascontiguousarray(shN),
            "opacities": np.asarray(v["opacity"], np.float32),
            "scales": np.stack([v[f"scale_{i}"] for i in range(3)], 1).astype(np.float32),
            "quats": np.stack([v[f"rot_{i}"] for i in range(4)], 1).astype(np.float32)}


def to_torch(P: dict, dev="cuda"):
    """Gaussian parameters as float tensors (an optional object_id array is dropped)."""
    return {k: (v if torch.is_tensor(v) else torch.from_numpy(np.ascontiguousarray(v))).float().to(dev) for k, v in P.items()
            if k != "object_id"}


def subset(P: dict, keep):
    return {k: v[keep] for k, v in P.items()}


# ----------------------------------------------------------------------------- render
def render(P, w2c, K, W, H, sh_degree=None, bg=None, near=0.05, far=100.0, colors=None, render_mode="RGB"):
    """Classic (non-antialiased) gsplat rasterisation of one view.
    Returns (image [H,W,C] (not clamped), alpha [H,W], info)."""
    from gsplat import rasterization
    if colors is None:
        colors = torch.cat([P["sh0"], P["shN"]], 1)
        if sh_degree is None:
            sh_degree = int(round(colors.shape[1] ** 0.5)) - 1
    else:
        sh_degree = None
    bgs = None if bg is None else torch.as_tensor(bg, dtype=torch.float32, device=P["means"].device)[None]
    out, alpha, info = rasterization(
        P["means"], P["quats"], torch.exp(P["scales"]), torch.sigmoid(P["opacities"]), colors,
        w2c[None], K[None], W, H, sh_degree=sh_degree, near_plane=near, far_plane=far,
        packed=False, absgrad=False, rasterize_mode="classic", backgrounds=bgs, render_mode=render_mode)
    return out[0], alpha[0, ..., 0], info


def eval_color(P, eye):
    """RGB of every Gaussian as seen from the map-frame point `eye` (full SH evaluation, clamped)."""
    from gsplat import spherical_harmonics
    coeffs = torch.cat([P["sh0"], P["shN"]], 1)
    dirs = torch.nn.functional.normalize(P["means"] - torch.as_tensor(eye, dtype=torch.float32, device=P["means"].device), dim=-1)
    deg = int(round(coeffs.shape[1] ** 0.5)) - 1
    return (spherical_harmonics(deg, dirs, coeffs) + 0.5).clamp(0, 1)


# ----------------------------------------------------------------------------- regions
def in_aabb(xyz, lo, hi):
    lo = torch.as_tensor(lo, dtype=xyz.dtype, device=xyz.device)
    hi = torch.as_tensor(hi, dtype=xyz.dtype, device=xyz.device)
    return ((xyz >= lo) & (xyz <= hi)).all(-1)


def in_obb(xyz, center, axes, half):
    """Oriented box: axes rows = box axes (unit), half = half extents."""
    c = torch.as_tensor(center, dtype=xyz.dtype, device=xyz.device)
    A = torch.as_tensor(axes, dtype=xyz.dtype, device=xyz.device)
    h = torch.as_tensor(half, dtype=xyz.dtype, device=xyz.device)
    local = (xyz - c) @ A.T
    return (local.abs() <= h).all(-1)


def obb_corners(center, axes, half):
    c, A, h = np.asarray(center, float), np.asarray(axes, float), np.asarray(half, float)
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    return c + (signs * h) @ A


def load_regions(path: Path) -> dict:
    """regions.json: crop AABB, tag squares, privacy OBB (see export.py)."""
    return json.loads(Path(path).read_text())


def privacy_masks(regions: dict, w2c: np.ndarray, K: np.ndarray, W: int, H: int, dilate_px=8):
    """Per-image bool masks (True = private pixel) from the privacy OBB(s) projected into each view."""
    masks = np.zeros((len(w2c), H, W), bool)
    for reg in regions.get("privacy", []):
        corners = obb_corners(reg["center"], reg["axes"], reg["half"])
        for i in range(len(w2c)):
            pc = corners @ w2c[i, :3, :3].T + w2c[i, :3, 3]
            if (pc[:, 2] < 0.02).any():
                if (pc[:, 2] < 0.02).all():
                    continue
                pc = pc[pc[:, 2] >= 0.02]
            uv = pc[:, :2] / pc[:, 2:3]
            uv = uv @ np.diag([K[i, 0, 0], K[i, 1, 1]]) + np.array([K[i, 0, 2], K[i, 1, 2]])
            hull = cv2.convexHull(uv.astype(np.float32)).astype(np.int32)
            m = np.zeros((H, W), np.uint8)
            cv2.fillConvexPoly(m, hull, 1)
            if dilate_px > 0:
                m = cv2.dilate(m, np.ones((2 * dilate_px + 1, 2 * dilate_px + 1), np.uint8))
            masks[i] |= m.astype(bool)
    return masks


def region_masks(P_means, regions: dict, floor=True):
    """Boolean keep-mask over Gaussians for the exported scene:
    inside the crop box, outside the tag squares, outside the privacy boxes, optionally z >= floor_z."""
    keep = in_aabb(P_means, regions["crop"]["min"], regions["crop"]["max"])
    for t in regions.get("tags", []):
        keep &= ~in_obb(P_means, t["center"], t["axes"], t["half"])
    for r in regions.get("privacy", []):
        keep &= ~in_obb(P_means, r["center"], r["axes"], r["half"])
    if not floor:
        keep &= P_means[:, 2] >= regions.get("floor_z", 0.005)
    return keep


# ----------------------------------------------------------------------------- off-axis window camera
def offaxis_camera(eye, screen: dict, W: int, H: int):
    """Generalised perspective projection for a "window" display.

    screen: {"center": [x,y,z], "right": [..] unit, "up": [..] unit, "width_m": w, "height_m": h}
    (the screen normal n = right x up points from the screen towards the viewer).
    Returns (w2c 4x4, K 3x3) such that the screen rectangle maps exactly onto the W x H image.
    """
    e = np.asarray(eye, float)
    c = np.asarray(screen["center"], float)
    r = np.asarray(screen["right"], float)
    u = np.asarray(screen["up"], float)
    r = r / np.linalg.norm(r)
    u = u - np.dot(u, r) * r
    u = u / np.linalg.norm(u)
    n = np.cross(r, u)
    d = float(np.dot(e - c, n))
    if d <= 1e-6:
        raise ValueError("eye must be in front of the screen (positive normal side)")
    ex, ey = float(np.dot(e - c, r)), float(np.dot(e - c, u))
    w, h = float(screen["width_m"]), float(screen["height_m"])
    Rcw = np.stack([r, -u, -n])              # rows: camera x (right), y (down), z (forward, into the screen)
    w2c = np.eye(4)
    w2c[:3, :3] = Rcw
    w2c[:3, 3] = -Rcw @ e
    fx, fy = d * W / w, d * H / h
    # the optical axis meets the screen plane at screen coords (ex, ey) -> that pixel is (cx, cy)
    cx, cy = W / 2 + ex * W / w, H / 2 - ey * H / h
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    return w2c.astype(np.float32), K.astype(np.float32)
