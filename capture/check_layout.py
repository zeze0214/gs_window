#!/usr/bin/env python3
"""Check the placed tag layout with the camera (no tape measure needed).

Collects frames in which all four tags are visible (live camera, or a recording with
--from-recording) and, from the known tag edge length, estimates:

  * that IDs 0-3 sit at the right places (0 front-left, 1 front-right, 2 back-right,
    3 back-left => x = ID0->ID1, y = ID0->ID3 must be right-handed with z up);
  * the in-plane rotation of every tag relative to the printed convention
    (OpenCV corner0 = front-right for the printout used in this project);
  * center-to-center distances d01, d12, d23, d30 and diagonals d02, d13 (estimates,
    typically a few mm; Phase B computes the accurate layout from the reconstruction);
  * coplanarity of the four tag centers.

Live mode beeps while all four tags are visible and gives a long beep when done, so
the camera can be hand-held without watching the screen. Results are written to
data/<session>/layout_check.json (+ layout_check.jpg).

Examples:
  python capture/check_layout.py --session 2026-11-13_classroom
  python capture/check_layout.py --from-recording data/2026-11-13_classroom/take01.db3
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

PAIRS = (("d01", 0, 1), ("d12", 1, 2), ("d23", 2, 3), ("d30", 3, 0), ("d02", 0, 2), ("d13", 1, 3))
EXPECTED_CORNER0_DEG = -45.0  # corner0 at (+x, -y) = front-right


def load_edges(session_dir: Path, edge_mm: float | None) -> dict[int, float]:
    if edge_mm is not None:
        return {i: edge_mm / 1000.0 for i in common.TAG_IDS}
    p = session_dir / "tag_layout.yaml"
    if p.exists():
        import yaml
        d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        e = d.get("tag_edge_mm") or {}
        if all(e.get(i) for i in common.TAG_IDS):
            return {i: float(e[i]) / 1000.0 for i in common.TAG_IDS}
    raise SystemExit("tag edge unknown: fill tag_edge_mm in tag_layout.yaml or pass --edge-mm")


def normalize(intr, corners: np.ndarray) -> np.ndarray:
    """Pixel -> undistorted normalized image coordinates using the stream's own model."""
    rs = common.rs()
    return np.array([rs.rs2_deproject_pixel_to_point(intr, [float(u), float(v)], 1.0)[:2] for u, v in corners],
                    dtype=np.float64)


def tag_corners_3d(norm_pts: np.ndarray, edge: float, n_hint: np.ndarray | None) -> np.ndarray:
    """Planar PnP (IPPE) for one tag; returns the 4 corners in the camera frame (4x3).
    With n_hint (plane normal toward the camera) the IPPE solution facing it is used."""
    s = edge / 2.0
    obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], dtype=np.float64)
    _, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj, norm_pts.reshape(-1, 1, 2), np.eye(3), None,
                                             flags=cv2.SOLVEPNP_IPPE_SQUARE)
    best = 0
    if n_hint is not None and len(rvecs) > 1:
        best = int(np.argmax([float(cv2.Rodrigues(r)[0][:, 2] @ n_hint) for r in rvecs]))
    R = cv2.Rodrigues(rvecs[best])[0]
    return (R @ obj.T).T + tvecs[best].reshape(1, 3)


def plane_normal(centers: dict[int, np.ndarray]) -> np.ndarray:
    n = np.cross(centers[2] - centers[0], centers[3] - centers[1])
    n /= np.linalg.norm(n)
    if n @ centers[0] > 0:  # make it point toward the camera (camera at origin)
        n = -n
    return n


def analyse_frame(intr, tags: dict[int, np.ndarray], edges: dict[int, float]) -> dict:
    norm = {i: normalize(intr, tags[i]) for i in common.TAG_IDS}
    c3 = {i: tag_corners_3d(norm[i], edges[i], None) for i in common.TAG_IDS}
    n = plane_normal({i: c3[i].mean(0) for i in common.TAG_IDS})
    c3 = {i: tag_corners_3d(norm[i], edges[i], n) for i in common.TAG_IDS}
    ctr = {i: c3[i].mean(0) for i in common.TAG_IDS}
    n = plane_normal(ctr)
    ex = ctr[1] - ctr[0]
    ex -= (ex @ n) * n
    ex /= np.linalg.norm(ex)
    ey = np.cross(n, ex)
    out = {name: float(np.linalg.norm(ctr[a] - ctr[b]) * 1000) for name, a, b in PAIRS}
    out["handed"] = float((ctr[3] - ctr[0]) @ ey)            # > 0: IDs placed correctly
    out["skew_deg"] = float(np.degrees(np.arctan2((ctr[3] - ctr[0]) @ ex, (ctr[3] - ctr[0]) @ ey)))
    cen = np.mean([ctr[i] for i in common.TAG_IDS], axis=0)
    out["coplanarity_mm"] = float(max(abs((ctr[i] - cen) @ n) for i in common.TAG_IDS) * 1000)
    for i in common.TAG_IDS:
        v = c3[i][0] - ctr[i]
        ang = np.degrees(np.arctan2(v @ ey, v @ ex))
        out[f"rot{i}_deg"] = float((ang - EXPECTED_CORNER0_DEG + 180) % 360 - 180)
        out[f"side{i}_px"] = common.tag_side_px(tags[i])
    out["camera_y_m"] = float(-ctr[0] @ ey)                  # < 0: camera on the viewer side
    out["camera_dist_m"] = float(np.linalg.norm(cen))
    return out


def frames_live(args):
    from record import Beeper  # audio feedback helper
    rs = common.rs()
    pipe, cfg = rs.pipeline(), rs.config()
    if args.serial:
        cfg.enable_device(args.serial)
    cfg.enable_stream(rs.stream.color, common.STREAM_W, common.STREAM_H, rs.format.rgb8, common.STREAM_FPS)
    prof = pipe.start(cfg)
    intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    beeper = Beeper(enabled=not args.no_beep)
    win = "check_layout (show all 4 tags; q=quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    t_end = time.time() + args.timeout
    got = 0
    try:
        while time.time() < t_end and got < args.frames:
            c = pipe.wait_for_frames(5000).get_color_frame()
            if not c:
                continue
            rgb = np.asanyarray(c.get_data())
            ok = yield intr, rgb
            got += bool(ok)
            if ok:
                beeper.beep(1000, 60, min_interval=0.33)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            common.put_lines(bgr, [(f"all-4 frames {got}/{args.frames}   {max(0, t_end - time.time()):.0f}s left",
                                    (0, 255, 0) if ok else (0, 255, 255))])
            cv2.imshow(win, bgr)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
        if got >= args.frames:
            beeper.beep(1600, 600)
            time.sleep(0.8)
    finally:
        pipe.stop()
        cv2.destroyAllWindows()


def frames_recording(path: Path, max_frames: int):
    got = 0
    for prof, fs, c, d in common.iter_recording(path):
        if c is None:
            continue
        intr = c.get_profile().as_video_stream_profile().get_intrinsics()
        ok = yield intr, np.asanyarray(c.get_data())
        got += bool(ok)
        if got >= max_frames:
            break


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default=common.today_session(), help="session folder name under data/")
    ap.add_argument("--from-recording", type=Path, default=None, help="use a recorded take instead of the camera")
    ap.add_argument("--edge-mm", type=float, default=None,
                    help="tag black-border edge in mm (default: tag_edge_mm in the session tag_layout.yaml)")
    ap.add_argument("--frames", type=int, default=45, help="all-4 frames to collect (default 45)")
    ap.add_argument("--timeout", type=float, default=90.0, help="live mode: give up after this many seconds")
    ap.add_argument("--max-rot-deg", type=float, default=12.0, help="FAIL if a tag is rotated more than this")
    ap.add_argument("--serial", default=None, help="device serial (if several cameras)")
    ap.add_argument("--no-beep", action="store_true", help="disable audio feedback")
    args = ap.parse_args()

    if args.from_recording:
        rec = args.from_recording.resolve()
        sdir, out_json = rec.parent, rec.with_name(f"{rec.stem}_layout.json")
        gen = frames_recording(rec, args.frames)
    else:
        sdir = common.session_dir(args.session)
        sdir.mkdir(parents=True, exist_ok=True)
        out_json = sdir / "layout_check.json"
        gen = frames_live(args)
    edges = load_edges(sdir, args.edge_mm)
    det = common.TagDetector()

    rows, seen, snapshot = [], {i: 0 for i in common.TAG_IDS}, None
    ok = None
    try:
        while True:
            intr, rgb = gen.send(ok)
            tags = det.detect(common.to_gray(rgb))
            for i in tags:
                seen[i] += 1
            ok = all(i in tags for i in common.TAG_IDS)
            if ok:
                rows.append(analyse_frame(intr, tags, edges))
                snapshot = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                common.draw_tags(snapshot, tags)
    except StopIteration:
        pass

    print(f"tag detections per ID: {seen}; frames with all 4: {len(rows)}")
    if len(rows) < 5:
        sys.exit("FAIL: fewer than 5 frames with all four tags - show all four tags in one view "
                 "(0.6-0.9 m away, looking down at an angle)")

    med = {k: float(np.median([r[k] for r in rows])) for k in rows[0]}
    iqr = {k: float(np.subtract(*np.percentile([r[k] for r in rows], [75, 25]))) for k in rows[0]}
    problems, warnings = [], []
    if med["handed"] <= 0:
        problems.append("IDs are mirrored: seen from the seat it must be 0 front-left, 1 front-right, "
                        "2 back-right, 3 back-left")
    for i in common.TAG_IDS:
        if abs(med[f"rot{i}_deg"]) > args.max_rot_deg:
            problems.append(f"ID {i} is rotated {med[f'rot{i}_deg']:+.0f} deg relative to the convention "
                            f"(label toward the viewer, edges parallel to ID0->ID1)")
    if abs(med["d01"] - med["d23"]) > 10 or abs(med["d12"] - med["d30"]) > 10 or abs(med["d02"] - med["d13"]) > 10:
        warnings.append("layout is not a clean rectangle (opposite sides / diagonals differ by > 10 mm) - "
                        "allowed, but note it")
    if med["coplanarity_mm"] > 8:
        warnings.append(f"tag centers deviate {med['coplanarity_mm']:.0f} mm from a common plane "
                        "(tags not flat / at different heights?)")
    if med["camera_y_m"] > 0:
        warnings.append("camera was behind the front tag row (y > 0); view from the seat side if possible")

    result = {"checked_at": common.now_iso(), "source": str(args.from_recording or "live"),
              "tag_edge_mm": {i: edges[i] * 1000 for i in edges}, "frames_all4": len(rows),
              "median": med, "iqr": iqr, "problems": problems, "warnings": warnings,
              "overall": "FAIL" if problems else "PASS",
              "note": "distances are single-view PnP estimates from the tag edge length (a few mm); "
                      "Phase B derives the accurate layout from the reconstruction"}
    common.write_json(out_json, result)
    if snapshot is not None:
        common.imwrite(out_json.with_suffix(".jpg"), snapshot, [cv2.IMWRITE_JPEG_QUALITY, 90])

    print(f"\n=== tag layout: {result['overall']} ===")
    print("  distances mm (median, IQR): " + ", ".join(f"{k} {med[k]:.0f} (+-{iqr[k]:.0f})" for k, _, _ in PAIRS))
    print("  tag rotation deg: " + ", ".join(f"ID{i} {med[f'rot{i}_deg']:+.1f}" for i in common.TAG_IDS)
          + f"   skew {med['skew_deg']:+.1f}")
    print(f"  coplanarity {med['coplanarity_mm']:.1f} mm, camera {med['camera_dist_m']:.2f} m away, "
          f"tag side {np.median([med[f'side{i}_px'] for i in common.TAG_IDS]):.0f} px")
    for p in problems:
        print("  [FAIL]", p)
    for w in warnings:
        print("  [WARN]", w)
    print(f"saved {out_json}")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
