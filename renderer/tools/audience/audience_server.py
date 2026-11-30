#!/usr/bin/env python3
"""Audience view server. Runs on the board next to the renderer; standard library only.

The renderer sends one JSON datagram per frame (--stats-udp 127.0.0.1:47811). This server relays
the eye position to browsers as server-sent events and serves the page that draws the map with
the viewer's eye, the window (monitor) and the view frustum. A laptop only needs a browser:

    http://<board address>:8080/            100k-Gaussian map
    http://<board address>:8080/?scene=300k denser map (needs a better GPU in the laptop)

Files expected next to this script: audience.html, scene_meta.json, scene_<name>_sh0.bin
(32-byte records written by phaseB/export_web.py).

Moving objects (touch drag, the cat of the mini-game): the renderer writes scene_live.bin here at start-up
(--audience-scene, done by run_demo.sh): the scene as it draws it, with the object id of every Gaussian. The
page then loads that file instead of scene_<name>_sh0.bin, and the frame records carry where the objects are
("objs"), the cat ("cat") and the state of the game ("game"), which are passed on to the page.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent


class Pose:
    """Newest eye sample from the renderer, shared between the UDP thread and the HTTP threads."""

    def __init__(self):
        self.cond = threading.Condition()
        self.seq = 0
        self.payload = "{}"
        self.stamp = 0.0          # time.monotonic() of the newest sample

    def publish(self, payload: str):
        with self.cond:
            self.payload = payload
            self.stamp = time.monotonic()
            self.seq += 1
            self.cond.notify_all()


POSE = Pose()


def udp_loop(sock: socket.socket):
    while True:
        data, _ = sock.recvfrom(8192)
        try:
            d = json.loads(data)
            out = {"eye": d["eye_map"], "eye_s": d["eye"], "tracking": bool(d.get("tracking", True)),
                   "limited": bool(d.get("limited", False)), "fps": d.get("fps", 0), "frame": d.get("frame", 0),
                   "gaussians": d.get("gaussians", 0)}
            for k in ("objs", "cat", "game"):   # object moves and the mini-game, when the renderer sends them
                if k in d:
                    out[k] = d[k]
        except (ValueError, KeyError, TypeError):
            continue   # not a renderer frame record
        POSE.publish(json.dumps(out, separators=(",", ":")))


def audience_meta() -> dict:
    m = json.loads((HERE / "scene_meta.json").read_text())
    w = m["window"]
    return {"screen": {"width_m": w["screen"]["width_m"], "height_m": w["screen"]["height_m"],
                       "center": w["window_anchor"]["center_m"], "right": w["window_anchor"]["right"],
                       "up": w["window_anchor"]["up"], "normal": w["window_anchor"]["normal_towards_viewer"]},
            "eye_volume_max": m["eye_volume_max"]["map_frame"], "eye_volume_max_screen": m["eye_volume_max"]["screen_frame"],
            "crop_box": {"min": m["crop_box"]["min"], "max": m["crop_box"]["max"]},
            "scenes": sorted(p.name[len("scene_"):-len("_sh0.bin")] for p in HERE.glob("scene_*_sh0.bin")),
            # the renderer's own scene with object ids (44-byte records); its age tells a stale file from a fresh one
            "live": (HERE / "scene_live.bin").is_file(),
            "live_bytes": (HERE / "scene_live.bin").stat().st_size if (HERE / "scene_live.bin").is_file() else 0}


class Handler(BaseHTTPRequestHandler):
    server_version = "gsw-audience/1"

    def log_message(self, fmt, *args):   # everything except the long-lived event stream
        if not getattr(self, "path", "").startswith("/events"):   # path is unset for a malformed request
            super().log_message(fmt, *args)

    def send_bytes(self, body: bytes, ctype: str):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        try:
            if path in ("/", "/index.html"):
                self.send_bytes((HERE / "audience.html").read_bytes(), "text/html; charset=utf-8")
            elif path == "/meta.json":
                self.send_bytes(json.dumps(audience_meta()).encode(), "application/json")
            elif (re.fullmatch(r"/scene_[A-Za-z0-9]+_sh0\.bin", path) or path == "/scene_live.bin") and (HERE / path[1:]).is_file():
                self.send_bytes((HERE / path[1:]).read_bytes(), "application/octet-stream")
            elif path == "/events":
                self.events()
            else:
                self.send_error(404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except OSError as e:   # e.g. a missing file next to the script
            try:
                self.send_error(500, str(e))
            except OSError:
                pass

    def events(self):
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with POSE.cond:   # do not replay an old sample to a new client: it would look like live tracking
            last = POSE.seq if time.monotonic() - POSE.stamp > 1.0 else -1
        beat = 0.0
        while True:
            with POSE.cond:
                fresh = POSE.cond.wait_for(lambda: POSE.seq != last, timeout=1.0)
                seq, payload = POSE.seq, POSE.payload
            out = f"data: {payload}\n\n".encode() if fresh else b""
            now = time.monotonic()
            if now - beat >= 1.0:   # heartbeat once per second, with or without renderer data (page watchdog)
                out += b"event: hb\ndata: 1\n\n"
                beat = now
            if out:
                self.wfile.write(out)
                self.wfile.flush()
            last = seq


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--http-port", type=int, default=8080)
    ap.add_argument("--stats-port", type=int, default=47811, help="UDP port the renderer sends --stats-udp to")
    ap.add_argument("--stats-bind", default="127.0.0.1")
    args = ap.parse_args()
    for f in ("audience.html", "scene_meta.json"):
        if not (HERE / f).is_file():
            raise SystemExit(f"error: {f} is missing next to {Path(__file__).name}")
    # Bind both sockets before anything runs, so a port that is already taken ends the process with a clear message.
    stats = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        stats.bind((args.stats_bind, args.stats_port))
        srv = ThreadingHTTPServer(("0.0.0.0", args.http_port), Handler)
    except OSError as e:
        raise SystemExit(f"error: cannot open the stats port {args.stats_port} or the HTTP port {args.http_port}: {e}")
    (HERE / "audience.pid").write_text(str(os.getpid()))
    threading.Thread(target=udp_loop, args=(stats,), daemon=True).start()
    srv.daemon_threads = True
    print(f"audience view on port {args.http_port} (renderer stats on {args.stats_bind}:{args.stats_port}), started {time.strftime('%H:%M:%S')}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
