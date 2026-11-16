#!/usr/bin/env python3
"""Generate a printable A4 PDF with AprilTag tag36h11 IDs 0-3, one per page.

Each tag is drawn as vector cells: the outer black border edge is exactly
--edge-mm (default 150.0 mm) when printed at 100 % ("Actual size"); the white quiet
zone is one cell (edge/8 = 18.75 mm). Below the tag: a label and a 100 mm scale bar
to verify the print scale. The page top (opposite the label) must face +y, i.e. the
back of the desk, away from the viewer.

Example:
  python capture/make_tags.py --out tags_tag36h11_150mm.pdf
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

MM = 72.0 / 25.4
A4_W, A4_H = 210.0, 297.0
NAMES = {0: "front-left", 1: "front-right", 2: "back-right", 3: "back-left"}


def tag_bits(tag_id: int):
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    img = cv2.aruco.generateImageMarker(d, tag_id, 8, borderBits=1)  # 8x8 cells incl. black border
    return img > 127  # True = white


def page_content(tag_id: int, edge_mm: float) -> bytes:
    cell = edge_mm / 8.0
    x0 = (A4_W - edge_mm) / 2.0
    y_top = A4_H - 45.0
    ops = []

    def text(x_mm, y_mm, size, s, center=True):
        s = s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        # rough Helvetica width (0.5 em avg) for centering
        w = len(s) * size * 0.5 / MM if center else 0
        ops.append(f"BT /F1 {size} Tf {(x_mm - w / 2) * MM:.3f} {y_mm * MM:.3f} Td ({s}) Tj ET")

    # tag: union of black cells in one path (no seams between cells)
    bits = tag_bits(tag_id)
    ops.append("0 g")
    rects = []
    for r in range(8):
        for c in range(8):
            if not bits[r, c]:
                x = (x0 + c * cell) * MM
                y = (y_top - (r + 1) * cell) * MM
                rects.append(f"{x:.4f} {y:.4f} {cell * MM:.4f} {cell * MM:.4f} re")
    ops.append("\n".join(rects) + "\nf")

    # light corner ticks marking the quiet-zone extent (do not cut inside these)
    q = cell
    ops.append("0.6 G 0.3 w")
    for (cx, cy) in ((x0 - q, y_top + q), (x0 + edge_mm + q, y_top + q),
                     (x0 - q, y_top - edge_mm - q), (x0 + edge_mm + q, y_top - edge_mm - q)):
        sx = 1 if cx < A4_W / 2 else -1
        sy = 1 if cy < A4_H / 2 else -1
        ops.append(f"{cx * MM:.3f} {cy * MM:.3f} m {(cx - sx * 4) * MM:.3f} {cy * MM:.3f} l S")
        ops.append(f"{cx * MM:.3f} {cy * MM:.3f} m {cx * MM:.3f} {(cy - sy * 4) * MM:.3f} l S")

    # top arrow + text
    ops.append("0 g 0 G 0.8 w")
    ax = A4_W / 2
    ops.append(f"{ax * MM:.3f} {283 * MM:.3f} m {ax * MM:.3f} {291 * MM:.3f} l S")
    ops.append(f"{(ax - 2.5) * MM:.3f} {288 * MM:.3f} m {ax * MM:.3f} {291.5 * MM:.3f} l {(ax + 2.5) * MM:.3f} "
               f"{288 * MM:.3f} l f")
    text(ax, 277.5, 9, "THIS EDGE -> +y (back of desk, away from viewer)")

    # label
    yb = y_top - edge_mm - cell  # bottom of quiet zone
    text(A4_W / 2, yb - 9, 16, f"tag36h11   ID {tag_id}   ({NAMES.get(tag_id, '')})")
    text(A4_W / 2, yb - 16, 9, f"outer black edge = {edge_mm:.1f} mm nominal. Print at 100% / Actual size (no fit-to-page).")
    text(A4_W / 2, yb - 21, 9, "Measure the black edge and the 100 mm bar; record the measured edge in tag_layout.yaml.")

    # 100 mm scale bar
    bx, by = (A4_W - 100) / 2, yb - 36
    ops.append("0 G 0.5 w")
    ops.append(f"{bx * MM:.3f} {by * MM:.3f} m {(bx + 100) * MM:.3f} {by * MM:.3f} l S")
    for i in range(11):
        h = 4 if i % 5 == 0 else 2.5
        x = (bx + i * 10) * MM
        ops.append(f"{x:.3f} {by * MM:.3f} m {x:.3f} {(by + h) * MM:.3f} l S")
    text(bx, by - 5, 8, "0")
    text(bx + 50, by - 5, 8, "50")
    text(bx + 100, by - 5, 8, "100 mm")
    text(A4_W / 2, by - 13, 9, "measured edge: ________ mm      bar: ________ mm")
    return "\n".join(ops).encode("ascii")


def build_pdf(ids, edge_mm: float) -> bytes:
    objs: list[bytes] = []

    def add(b: bytes) -> int:
        objs.append(b)
        return len(objs)

    font = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    kids = []
    content_ids = []
    for tid in ids:
        c = page_content(tid, edge_mm)
        content_ids.append(add(b"<< /Length %d >>\nstream\n" % len(c) + c + b"\nendstream"))
    pages_id = len(objs) + len(ids) + 1  # page objects come next, then the Pages node
    for cid in content_ids:
        kids.append(add(
            (f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 {A4_W * MM:.3f} {A4_H * MM:.3f}] "
             f"/Resources << /Font << /F1 {font} 0 R >> >> /Contents {cid} 0 R >>").encode()))
    assert add(("<< /Type /Pages /Kids [" + " ".join(f"{k} 0 R" for k in kids) +
                f"] /Count {len(kids)} >>").encode()) == pages_id
    catalog = add(f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode())

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for i, b in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + b + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root {catalog} 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=common.PROJECT_ROOT / "capture" / "tags_tag36h11_150mm.pdf")
    ap.add_argument("--edge-mm", type=float, default=150.0, help="outer black border edge (default 150.0)")
    ap.add_argument("--ids", type=int, nargs="+", default=list(common.TAG_IDS))
    args = ap.parse_args()
    if args.edge_mm * 10 / 8 > A4_W - 10:
        sys.exit("tag + quiet zone does not fit on A4")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(build_pdf(args.ids, args.edge_mm))
    print(f"wrote {args.out} ({len(args.ids)} pages, edge {args.edge_mm} mm)")


if __name__ == "__main__":
    main()
