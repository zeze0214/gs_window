"""Laptop screen as the window, with touch: shows the board's HDMI picture (USB HDMI capture dongle)
full screen and sends every tap / drag to the renderer on the board, which moves an object of the map
(default: the Rubik Pi box) along the desk.

    python touch_view.py --list                         # which capture device number is the dongle
    python touch_view.py --capture 1                    # full screen, board at 10.42.0.1
    python touch_view.py --capture 1 --board 192.168.0.42 --windowed
    python touch_view.py --test-pattern --board 127.0.0.1   # no dongle: grey grid, still sends touches

The renderer on the board must run with touch input, e.g.  ./run_demo.sh track  (TOUCH=1 is the default).

A touchscreen tap arrives in Windows as a left mouse click, so a mouse works the same way.
Keys: r = put the object back, f = full screen on/off, d = touch marker on/off, q / Esc = quit.

Message (UDP, one JSON object per datagram, to <board>:47802):
    {"touch": "down" | "move" | "up", "uv": [u, v]}    u, v in [0, 1] of the picture, origin top-left
    {"touch": "reset"}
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
import sys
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
        self.last_send = time.monotonic()

    def keepalive(self):
        if self.down and time.monotonic() - self.last_send > KEEPALIVE_S:
            self.send("move", self.uv)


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
    ap.add_argument("--board", default="10.42.0.1", help="address of the board (renderer)")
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

    cap = None
    if not args.test_pattern:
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

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    if state["fullscreen"]:
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    else:
        cv2.resizeWindow(WINDOW, 1280, 720)
    cv2.setMouseCallback(WINDOW, on_mouse)
    print(f"sending touches to {args.board}:{args.port}  (r = put the object back, f = full screen, q = quit)")

    frame = test_pattern(w, h) if cap is None else None
    misses = 0
    try:
        while True:
            if cap is not None:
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
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                sender.send("reset")
            elif key == ord("d"):
                state["marker"] = not state["marker"]
            elif key == ord("f"):
                state["fullscreen"] = not state["fullscreen"]
                cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if state["fullscreen"] else cv2.WINDOW_NORMAL)
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:   # window closed with the mouse
                break
    finally:
        if sender.down:
            sender.send("up", sender.uv)
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        print(f"sent {sender.sent} touch messages" + (f", {sender.errors} send errors (network?)" if sender.errors else ""))


if __name__ == "__main__":
    main()
