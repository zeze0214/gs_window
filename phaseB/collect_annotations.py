#!/usr/bin/env python3
"""Collect the image-point designations of the annotation workflow into annotations.json.

Reads the workflow journal (one JSON object per line; agent start lines carry key + label,
result lines carry key + result), keeps every annotator's points, and applies the checker's
flags: a flagged point is replaced by the checker's suggestion when one was given, otherwise
dropped. The raw designations and the flags are kept in the output for the record.

Output format (align.py --annotations):
  {"annotators": [{"id": "keyboard_1", "object": "keyboard",
                   "images": {"take02_000055.png": {"back_left": [u, v], ...}, ...}}, ...]}
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("journal", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--no-checker", action="store_true", help="ignore checker flags (raw designations)")
    args = ap.parse_args()

    labels, results = {}, {}
    for line in args.journal.read_text().splitlines():
        try:
            j = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "label" in j and "key" in j:
            labels[j["key"]] = j["label"]
        if "result" in j and "key" in j:
            results[j["key"]] = j["result"]
    ann, chk = {}, {}
    for key, lab in labels.items():
        if key not in results or results[key] is None:
            continue
        kind, aid = lab.split(":")
        (ann if kind == "annotate" else chk)[aid] = results[key]

    out = {"annotators": [], "pending": sorted(lab.split(":")[1] for k, lab in labels.items()
                                               if lab.startswith("annotate:") and k not in results)}
    for aid, a in sorted(ann.items()):
        flags = {} if args.no_checker else {(f["image"], f["name"]): f for f in (chk.get(aid) or {}).get("flags", [])}
        images, n_fixed, n_dropped, n = {}, 0, 0, 0
        for im in a.get("images", []):
            pts = {}
            for p in im["points"]:
                n += 1
                f = flags.get((im["image"], p["name"]))
                if f is None:
                    pts[p["name"]] = [p["u"], p["v"]]
                elif f.get("suggested_u") is not None and f.get("suggested_v") is not None \
                        and f["problem"] == "off_by_more_than_3px":
                    pts[p["name"]] = [f["suggested_u"], f["suggested_v"]]
                    n_fixed += 1
                else:
                    n_dropped += 1
            if pts:
                images[im["image"]] = pts
        out["annotators"].append({
            "id": aid, "object": aid.rsplit("_", 1)[0], "images": images,
            "points_designated": n, "points_corrected_by_checker": n_fixed, "points_dropped_by_checker": n_dropped,
            "checked": aid in chk, "checker_flags": (chk.get(aid) or {}).get("flags", []),
            "notes": a.get("notes", ""), "checker_notes": (chk.get(aid) or {}).get("notes", "")})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    for a in out["annotators"]:
        print(f"{a['id']:12s} images {len(a['images']):2d} points {a['points_designated']:3d} "
              f"corrected {a['points_corrected_by_checker']} dropped {a['points_dropped_by_checker']} checked {a['checked']}")
    print("pending:", out["pending"])


if __name__ == "__main__":
    main()
