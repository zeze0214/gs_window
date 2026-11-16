#!/usr/bin/env python3
"""Like cdp_shot.py, but prints the page's status line at several times (seconds after navigation)."""
import base64, json, os, socket, struct, subprocess, sys, time, urllib.request
url, times = sys.argv[1], [float(x) for x in sys.argv[2:]]
port = 9334
proc = subprocess.Popen(["google-chrome", "--headless=new", "--no-sandbox", "--enable-unsafe-swiftshader", "--use-angle=swiftshader",
                         "--window-size=1600,900", f"--remote-debugging-port={port}", "--remote-allow-origins=*", "about:blank"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(50):
        try:
            tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json")); break
        except Exception: time.sleep(0.2)
    ws = [t for t in tabs if t["type"] == "page"][0]["webSocketDebuggerUrl"]
    host, path = ws[5:].split("/", 1)
    s = socket.create_connection(("127.0.0.1", port))
    key = base64.b64encode(os.urandom(16)).decode()
    s.sendall(f"GET /{path} HTTP/1.1\r\nHost: {host}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n".encode())
    buf = b""
    while b"\r\n\r\n" not in buf: buf += s.recv(4096)
    buf = buf.split(b"\r\n\r\n", 1)[1]
    def send(obj):
        d = json.dumps(obj).encode(); mask = os.urandom(4)
        hdr = b"\x81" + (bytes([0x80 | len(d)]) if len(d) < 126 else b"\xfe" + struct.pack(">H", len(d)))
        s.sendall(hdr + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(d)))
    def need(n):
        global buf
        while len(buf) < n: buf += s.recv(1 << 20)
        r, buf = buf[:n], buf[n:]; return r
    def recv():
        msg = b""
        while True:
            b0, b1 = need(2); n = b1 & 0x7f
            if n == 126: n = struct.unpack(">H", need(2))[0]
            elif n == 127: n = struct.unpack(">Q", need(8))[0]
            msg += need(n)
            if b0 & 0x80: return json.loads(msg)
    def call(i, method, **params):
        send({"id": i, "method": method, "params": params})
        while True:
            m = recv()
            if m.get("id") == i: return m.get("result", m)
    call(1, "Runtime.enable"); call(2, "Page.enable"); call(3, "Page.navigate", url=url)
    t0 = time.time()
    for k, t in enumerate(times):
        time.sleep(max(0, t0 + t - time.time()))
        r = call(10 + k, "Runtime.evaluate", expression="document.getElementById('state').textContent")
        print(f"t={t:4.0f} s: {r['result'].get('value')}", flush=True)
finally:
    proc.terminate()
