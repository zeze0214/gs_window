#!/usr/bin/env python3
"""send_eye_udp.py - test sender for the PROPOSED eye-input transport (not confirmed yet).

One UDP datagram per sample, UTF-8 JSON:
    {"t": <seconds, float>, "eye": [x, y, z], "valid": true|false}
eye is in the screen frame (origin = screen centre, +x right, +y up, +z towards the viewer), metres.

  python3 tools/send_eye_udp.py --port 47800 --rate 60 --duration 5 [--dropout 2.0 3.0] [--overshoot]
"""
import argparse
import json
import math
import socket
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=47800)
    ap.add_argument("--rate", type=float, default=60.0, help="samples per second")
    ap.add_argument("--duration", type=float, default=5.0)
    ap.add_argument("--center", type=float, nargs=3, default=[0.0, 0.1, 0.45])
    ap.add_argument("--amplitude", type=float, nargs=3, default=[0.2, 0.0, 0.0], help="sinusoidal sweep amplitude per axis [m]")
    ap.add_argument("--period", type=float, default=4.0)
    ap.add_argument("--dropout", type=float, nargs=2, default=None, metavar=("T0", "T1"), help="send valid=false in [T0, T1) s")
    ap.add_argument("--overshoot", action="store_true", help="double the amplitude to exercise the soft stop")
    args = ap.parse_args()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    t0 = time.time()
    n = 0
    while True:
        t = time.time() - t0
        if t >= args.duration:
            break
        s = math.sin(2 * math.pi * t / args.period) * (2.0 if args.overshoot else 1.0)
        eye = [c + a * s for c, a in zip(args.center, args.amplitude)]
        valid = not (args.dropout and args.dropout[0] <= t < args.dropout[1])
        msg = {"t": round(time.time(), 6), "eye": [round(v, 5) for v in eye], "valid": valid}
        sock.sendto(json.dumps(msg).encode("utf-8"), (args.host, args.port))
        n += 1
        time.sleep(max(0.0, t0 + n / args.rate - time.time()))
    print(f"sent {n} datagrams to {args.host}:{args.port}")


if __name__ == "__main__":
    main()
