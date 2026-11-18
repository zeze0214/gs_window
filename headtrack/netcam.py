"""노트북 웹캠 ↔ 보드 사이의 TCP 연결과 한 방향 지연 측정.

메시지 (노트북 → 보드):  [4바이트 길이] [종류 1바이트] [보낸 시각 t0, 8바이트] [JPEG]
    종류 F = 프레임, P = 시계 맞추기용 ping (JPEG 없음)
응답 (보드 → 노트북):    [4바이트 길이] [JSON]  — t0 를 되돌려 주고, 보드가 받은 시각 t1 · 보낸 시각 t2 를 붙인다

두 기기의 시계는 서로 다르므로, 작은 ping 을 여러 번 주고받아 시계 차이 θ 를 구한다 (NTP 방식).
왕복이 가장 짧았던 ping 은 오가는 시간이 거의 같다고 볼 수 있어, 그때의 θ 를 쓴다.
    노트북 → 보드 = t1 − t0 − θ        보드 처리 = t2 − t1        보드 → 노트북 = t3 − t2 + θ
θ 의 오차는 그 ping 왕복 시간의 절반 이내다 (화면에 ± 로 표시).
"""
from __future__ import annotations

import collections
import json
import socket
import struct
import time

import cv2
import numpy as np

MSG_FRAME, MSG_PING = b"F", b"P"
_T = struct.Struct("!d")


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("상대가 연결을 끊었습니다")
        buf += chunk
    return bytes(buf)


def send_msg(sock: socket.socket, data: bytes) -> None:
    sock.sendall(struct.pack("!I", len(data)) + data)


def recv_msg(sock: socket.socket) -> bytes:
    (n,) = struct.unpack("!I", _recv_exact(sock, 4))
    return _recv_exact(sock, n)


# ---------------------------------------------------------------- 보드 쪽

class TcpCamera:
    """노트북이 보낸 JPEG 프레임을 cv2.VideoCapture 처럼 read() 로 읽는다. ping 은 알아서 답한다."""

    def __init__(self, port: int):
        self.srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind(("0.0.0.0", port))
        self.srv.listen(1)
        print(f"노트북 연결 대기 중 (포트 {port}) ...", flush=True)
        self.conn, addr = self.srv.accept()
        self.conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print(f"연결됨: {addr[0]}", flush=True)
        self.decode_ms = 0.0
        self._pushed = None
        self._t0 = self._t1 = 0.0

    def push_back(self, frame) -> None:
        """해상도 확인용으로 읽은 첫 프레임을 되돌려, 루프에서 다시 읽고 응답하게 한다."""
        self._pushed = frame

    def read(self):
        if self._pushed is not None:
            frame, self._pushed = self._pushed, None
            return True, frame
        while True:
            try:
                data = recv_msg(self.conn)
            except (ConnectionError, OSError):
                return False, None
            t1 = time.perf_counter()
            kind, (t0,) = data[:1], _T.unpack_from(data, 1)
            if kind == MSG_PING:
                self._send({"pong": True, "t0": t0, "t1": t1})
                continue
            self._t0, self._t1 = t0, t1
            t = time.perf_counter()
            frame = cv2.imdecode(np.frombuffer(data, np.uint8, offset=1 + _T.size), cv2.IMREAD_COLOR)
            self.decode_ms = (time.perf_counter() - t) * 1000
            return frame is not None, frame

    def _send(self, obj: dict) -> None:
        obj["t2"] = time.perf_counter()
        try:
            send_msg(self.conn, json.dumps(obj).encode())
        except OSError:
            pass

    def reply(self, obj: dict) -> None:
        obj.update(t0=self._t0, t1=self._t1)
        self._send(obj)

    def set(self, *args) -> bool:
        return False

    def release(self) -> None:
        for s in (self.conn, self.srv):
            try:
                s.close()
            except OSError:
                pass


# ---------------------------------------------------------------- 노트북 쪽

class ClockSync:
    """ping 결과로 시계 차이 θ(보드 시계 − 노트북 시계)를 추정한다."""

    def __init__(self, keep: int = 15):
        self.samples: collections.deque = collections.deque(maxlen=keep)

    def add(self, t0: float, t1: float, t2: float, t3: float) -> None:
        rtt = (t3 - t0) - (t2 - t1)
        theta = ((t1 - t0) + (t2 - t3)) / 2
        self.samples.append((rtt, theta))

    @property
    def theta(self) -> float:
        return min(self.samples)[1]

    @property
    def uncertainty_ms(self) -> float:
        return min(self.samples)[0] / 2 * 1000


class BoardLink:
    """노트북에서 보드로 프레임을 보내고 응답 · 구간별 지연을 받는다."""

    def __init__(self, host: str, port: int, timeout: float = 5.0):
        self.sock = socket.create_connection((host, port), timeout=10)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.settimeout(timeout)
        self.clock = ClockSync()

    def sync(self, n: int = 3) -> None:
        for _ in range(n):
            t0 = time.perf_counter()
            send_msg(self.sock, MSG_PING + _T.pack(t0))
            r = json.loads(recv_msg(self.sock))
            self.clock.add(r["t0"], r["t1"], r["t2"], time.perf_counter())

    def exchange(self, jpg: bytes) -> tuple[dict, dict]:
        """프레임 하나를 보내고 (보드 응답, 구간별 ms) 를 돌려준다."""
        t0 = time.perf_counter()
        send_msg(self.sock, MSG_FRAME + _T.pack(t0) + jpg)
        r = json.loads(recv_msg(self.sock))
        t3 = time.perf_counter()
        th = self.clock.theta
        lat = {
            "up_ms": (r["t1"] - t0 - th) * 1000,
            "board_ms": (r["t2"] - r["t1"]) * 1000,
            "down_ms": (t3 - r["t2"] + th) * 1000,
            "total_ms": (t3 - t0) * 1000,
            "sync_pm_ms": self.clock.uncertainty_ms,
        }
        return r, lat

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass
