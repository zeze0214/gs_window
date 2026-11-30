"""Laptop screen as the window, with touch: shows the board's picture full screen and sends every
tap / drag to the renderer on the board, which moves an object of the map (default: the Rubik Pi box)
along the desk. The picture comes either over the network (no extra hardware) or from a USB HDMI
capture card on the board's HDMI output.

    python touch_view.py --stream 172.20.60.18          # network picture (board: OUTPUT=stream ./run_demo.sh ...)
    python touch_view.py --list                         # which capture device number is the dongle
    python touch_view.py --capture 1                    # full screen, board at 10.42.0.1
    python touch_view.py --capture 1 --board 192.168.0.42 --windowed
    python touch_view.py --test-pattern --board 127.0.0.1   # no dongle: grey grid, still sends touches

The renderer on the board must run with touch input, e.g.  ./run_demo.sh track  (TOUCH=1 is the default).

A touchscreen tap arrives in Windows as a left mouse click, so a mouse works the same way.
Keys: r = put the object back, s = mini-game on/off, f = full screen on/off, d = touch marker on/off,
q / Esc = quit.

Mini-game "find the cat" (s, or GAME=1 ./run_demo.sh on the board): the cat figure hides behind an object.
Lean to look behind the objects or drag them away, then tap the cat: SUCCESS and the time it took. The cat
sneaks to a new hiding place every few seconds and when it has been seen. The next tap starts a 3 s count and
a new round.

Message (UDP, one JSON object per datagram, to <board>:47802):
    {"touch": "down" | "move" | "up", "uv": [u, v]}    u, v in [0, 1] of the picture, origin top-left
    {"touch": "reset"}
    {"touch": "game"}                                  mini-game on / off
While the finger is down, the last position is re-sent every 0.2 s so that the renderer can release
the object if this program stops (it lets go after 1 s without a message).

The picture must fill the laptop screen exactly (full screen, no letterbox) for the perspective to be
right, and the renderer's screen size (renderer/device_profile.yaml, screen.width_m / height_m) must be
the size of the laptop's display area.
"""
from __future__ import annotations

import argparse
import json
import socket
import struct
import sys
import threading
import time

import cv2
import numpy as np

WINDOW = "gs_window touch"
KEEPALIVE_S = 0.2


class TouchSender:
    def __init__(self, host: str, port: int):
        self.addr = (host, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.down = False
        self.uv = (0.5, 0.5)
        self.last_send = 0.0
        self.sent = 0
        self.errors = 0

    def send(self, phase: str, uv=None):
        msg = {"touch": phase}
        if uv is not None:
            msg["uv"] = [round(float(uv[0]), 5), round(float(uv[1]), 5)]
        try:
            self.sock.sendto(json.dumps(msg).encode("utf-8"), self.addr)
            self.sent += 1
        except OSError:   # e.g. not connected to the board's network yet: keep going
            self.errors += 1
        self.last_send = time.perf_counter()

    def keepalive(self):
        if self.down and time.perf_counter() - self.last_send > KEEPALIVE_S:
            self.send("move", self.uv)


class StreamReceiver:
    """Frames from the renderer's network picture output (renderer --stream PORT, run_demo.sh OUTPUT=stream).

    Per frame (little-endian): "GSW2" u32 jpeg_bytes u16 width u16 height u32 frame_number u32 age_us
    u32 encode_us, then the JPEG (age = board time from taking the eye position to sending). The older
    16-byte "GSWF" header (no timing) is still read. A background thread keeps only the newest decoded frame
    and reconnects when the board restarts."""

    def __init__(self, host: str, port: int):
        self.addr = (host, port)
        self.lock = threading.Lock()
        self.frame = None
        self.seq = 0            # frames received since start (the main loop shows a frame once per change)
        self.state = f"connecting to {host}:{port}"
        self.stop = False
        self.bytes = 0
        self.t_ready = 0.0      # monotonic time the newest frame was decoded
        # timing sums since the last report [ms]: board (frame start -> sent), transfer, decode; frame count
        self.timing = [0.0, 0.0, 0.0, 0]
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def latest(self):
        with self.lock:
            return self.frame, self.seq

    def _read(self, sock, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("the board closed the connection")
            buf += chunk
        return bytes(buf)

    def _run(self):
        while not self.stop:
            try:
                with socket.create_connection(self.addr, timeout=2.0) as sock:
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    sock.settimeout(5.0)
                    self.state = f"connected to {self.addr[0]}:{self.addr[1]}"
                    while not self.stop:
                        hdr = self._read(sock, 16)
                        t_first = time.perf_counter()
                        if hdr[:4] == b"GSW2":
                            age_us, _enc_us = struct.unpack("<II", self._read(sock, 8))
                        elif hdr[:4] == b"GSWF":
                            age_us = 0
                        else:
                            raise ConnectionError("not a gs_window picture stream")
                        size, w, h, _num = struct.unpack("<IHHI", hdr[4:])
                        if size > 16 * 1024 * 1024:
                            raise ConnectionError("frame too large")
                        data = self._read(sock, size)
                        t_data = time.perf_counter()
                        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                        t_dec = time.perf_counter()
                        if img is None:
                            continue
                        with self.lock:
                            self.frame = img
                            self.seq += 1
                            self.bytes += size
                            self.t_ready = t_dec
                            tm = self.timing
                            tm[0] += age_us / 1000.0
                            tm[1] += (t_data - t_first) * 1000.0
                            tm[2] += (t_dec - t_data) * 1000.0
                            tm[3] += 1
            except (OSError, ConnectionError) as e:
                self.state = f"no picture from {self.addr[0]}:{self.addr[1]} ({e}); retrying"
                time.sleep(1.0)


def waiting_picture(w: int, h: int, text: str) -> np.ndarray:
    img = np.zeros((h, w, 3), np.uint8)
    cv2.putText(img, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
    cv2.putText(img, "start the renderer on the board with OUTPUT=stream (run_demo.sh)", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
    return img


def open_capture(index: int, width: int, height: int, fps: int):
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_V4L2
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))   # most dongles: MJPG for 720p60 over USB 2
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # newest frame, not a queue of old ones (less delay)
    return cap


def list_devices(max_index: int = 6):
    print("capture devices (the dongle usually reports 1920x1080 or 1280x720; the built-in webcam is usually 0):")
    for i in range(max_index):
        cap = open_capture(i, 1280, 720, 60)
        if cap is None:
            continue
        ok, frame = cap.read()
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"  --capture {i}: {w}x{h}, {cap.get(cv2.CAP_PROP_FPS):.0f} fps{'' if ok else '  (no frame)'}")
        cap.release()


def test_pattern(w: int, h: int) -> np.ndarray:
    img = np.full((h, w, 3), 60, np.uint8)
    for x in range(0, w, w // 16):
        cv2.line(img, (x, 0), (x, h), (90, 90, 90), 1)
    for y in range(0, h, h // 9):
        cv2.line(img, (0, y), (w, y), (90, 90, 90), 1)
    cv2.putText(img, "test pattern (no capture device): taps are still sent", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (220, 220, 220), 2)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stream", metavar="BOARD[:PORT]",
                    help="picture over the network from the board (renderer --stream, port 47803) instead of a "
                         "capture device; touches go to the same board unless --board is given")
    ap.add_argument("--board", help="address of the board (renderer); default: the --stream host, else 10.42.0.1")
    ap.add_argument("--port", type=int, default=47802, help="renderer touch port (interact.touch_port)")
    ap.add_argument("--capture", type=int, default=1, help="capture device number of the HDMI dongle (see --list)")
    ap.add_argument("--size", default="1280x720", help="capture size to ask the dongle for (the board sends 1280x720)")
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--windowed", action="store_true", help="window instead of full screen (perspective is then off)")
    ap.add_argument("--list", action="store_true", help="list capture devices and exit")
    ap.add_argument("--test-pattern", action="store_true", help="no capture device: show a grid, still send touches")
    args = ap.parse_args()

    if args.list:
        list_devices()
        return
    w, h = (int(v) for v in args.size.lower().split("x"))

    receiver = None
    if args.stream:
        host, _, port = args.stream.partition(":")
        receiver = StreamReceiver(host, int(port) if port else 47803)
        if not args.board:
            args.board = host
    if not args.board:
        args.board = "10.42.0.1"

    cap = None
    if not args.test_pattern and receiver is None:
        cap = open_capture(args.capture, w, h, args.fps)
        if cap is None:
            raise SystemExit(f"cannot open capture device {args.capture} (python touch_view.py --list)")
        print(f"capture {args.capture}: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")

    sender = TouchSender(args.board, args.port)
    state = {"shape": (h, w), "marker": True, "fullscreen": not args.windowed}

    def on_mouse(event, x, y, flags, _param):
        ih, iw = state["shape"]
        uv = (min(max(x / iw, 0.0), 1.0), min(max(y / ih, 0.0), 1.0))   # mouse x, y are in picture pixels
        if event == cv2.EVENT_LBUTTONDOWN:
            sender.down, sender.uv = True, uv
            sender.send("down", uv)
        elif event == cv2.EVENT_MOUSEMOVE and sender.down and (flags & cv2.EVENT_FLAG_LBUTTON):
            sender.uv = uv
            sender.send("move", uv)
        elif event == cv2.EVENT_LBUTTONUP and sender.down:
            sender.down, sender.uv = False, uv
            sender.send("up", uv)

    def handle_key(key: int):
        if key == ord("r"):
            sender.send("reset")
        elif key == ord("s"):   # mini-game "find the cat" on / off (the renderer draws its text into the picture)
            sender.send("game")
        elif key == ord("d"):
            state["marker"] = not state["marker"]
        elif key == ord("f"):
            state["fullscreen"] = not state["fullscreen"]
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if state["fullscreen"] else cv2.WINDOW_NORMAL)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    if state["fullscreen"]:
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    else:
        cv2.resizeWindow(WINDOW, 1280, 720)
    cv2.setMouseCallback(WINDOW, on_mouse)
    print(f"sending touches to {args.board}:{args.port}  (r = put the object back, s = mini-game on/off, f = full screen, q = quit)")

    frame = test_pattern(w, h) if cap is None and receiver is None else None
    misses = 0
    shown_seq, report_t, report_seq, report_bytes = 0, time.perf_counter(), 0, 0
    show_wait = [0.0, 0]          # time from decoded to shown [ms], frames
    frame_ready = time.perf_counter()
    try:
        while True:
            if receiver is not None:
                img, seq = receiver.latest()
                if img is None:
                    frame = waiting_picture(w, h, receiver.state)
                elif seq == shown_seq:   # nothing new: keep the window responsive without redrawing
                    sender.keepalive()
                    key = cv2.waitKey(2) & 0xFF
                    if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                        break
                    if key != 255:
                        handle_key(key)
                    continue
                else:
                    frame, shown_seq = img, seq
                    frame_ready = receiver.t_ready
                now = time.perf_counter()
                if now - report_t >= 2.0:
                    with receiver.lock:
                        total = receiver.bytes
                        tm = receiver.timing[:]
                        receiver.timing = [0.0, 0.0, 0.0, 0]
                    n = receiver.seq - report_seq
                    if n:
                        line = f"picture: {n / (now - report_t):.1f} fps, {(total - report_bytes) / n / 1024:.0f} KB/frame"
                        if tm[3] and tm[0] > 0:
                            board, xfer, dec = tm[0] / tm[3], tm[1] / tm[3], tm[2] / tm[3]
                            shw = show_wait[0] / show_wait[1] if show_wait[1] else 0.0
                            line += (f"  | delay ms: board {board:.0f} + transfer {xfer:.0f} + decode {dec:.0f} + show {shw:.0f}"
                                     f" = {board + xfer + dec + shw:.0f} (+ Wi-Fi one way)")
                        print(line)
                    show_wait = [0.0, 0]
                    report_t, report_seq, report_bytes = now, receiver.seq, total
            elif cap is not None:
                ok, img = cap.read()
                if ok:
                    frame, misses = img, 0
                else:
                    misses += 1
                    if frame is None or misses > 30:
                        frame = np.zeros((h, w, 3), np.uint8)
                        cv2.putText(frame, "no signal from the capture device", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                                    (0, 0, 255), 2)
            state["shape"] = frame.shape[:2]
            shown = frame
            if state["marker"] and sender.down:
                ih, iw = state["shape"]
                shown = frame.copy()
                cv2.circle(shown, (int(sender.uv[0] * iw), int(sender.uv[1] * ih)), 14, (0, 200, 255), 2)
            cv2.imshow(WINDOW, shown)
            sender.keepalive()
            key = cv2.waitKey(1) & 0xFF
            if receiver is not None and receiver.frame is not None and shown_seq:
                show_wait[0] += (time.perf_counter() - frame_ready) * 1000.0
                show_wait[1] += 1
            if key in (ord("q"), 27):
                break
            if key != 255:
                handle_key(key)
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:   # window closed with the mouse
                break
    finally:
        if receiver is not None:
            receiver.stop = True
        if sender.down:
            sender.send("up", sender.uv)
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        print(f"sent {sender.sent} touch messages" + (f", {sender.errors} send errors (network?)" if sender.errors else ""))


if __name__ == "__main__":
    main()
