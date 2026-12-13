#!/bin/bash
# Adds the EYE_TIMING_LOG option to ~/headtrack/eye_sender.py on the board (needed once, before lat_run.sh).
# With EYE_TIMING_LOG=<path>, eye_sender.py writes one CSV line per datagram: send time, frame read time,
# tracking time, valid flag, and how long the frame had waited in the camera buffer. Without it, nothing changes.
# The original file is kept next to it as eye_sender.py.bak-<date>.
# Usage (on the board): bash p_sender.sh
cd ~/headtrack || exit 1
grep -q EYE_TIMING_LOG eye_sender.py && { echo "already patched"; exit; }
B=eye_sender.py.bak-$(date +%Y%m%d-%H%M%S); cp -p eye_sender.py $B; echo "backup: $B"
python3 - <<'PY'
p = "eye_sender.py"
s = open(p).read()
def rep(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)
rep("import math\n", "import math\nimport os\n")
rep("    try:\n        while True:\n",
    "    # EYE_TIMING_LOG=path: one line per datagram (latency measurement; off unless set)\n"
    "    tlog = open(os.environ[\"EYE_TIMING_LOG\"], \"w\", buffering=1) if os.environ.get(\"EYE_TIMING_LOG\") else None\n"
    "    if tlog:\n        tlog.write(\"t_sent,t_cap,track_ms,valid,buf_age_ms\\n\")\n"
    "    try:\n        while True:\n")
rep("                _, lm = src.next()\n",
    "                _, lm = src.next()\n                t_cap, buf_age = time.time(), -1.0\n")
rep("                t0 = time.perf_counter()\n                # Without",
    "                t_cap = time.time()\n"
    "                ts = cap.get(cv2.CAP_PROP_POS_MSEC) if hasattr(cap, 'get') else 0  # V4L2 buffer time (CLOCK_MONOTONIC, ms); none for --video\n"
    "                buf_age = (time.monotonic() * 1000 - ts) if ts and ts > 0 else -1.0\n"
    "                t0 = time.perf_counter()\n                # Without")
rep("            sock.sendto(json.dumps(msg).encode(), dest)\n",
    "            sock.sendto(json.dumps(msg).encode(), dest)\n"
    "            if tlog:\n"
    "                tlog.write(f\"{msg['t']:.6f},{t_cap:.6f},{t_track:.3f},{int(msg['valid'])},{buf_age:.2f}\\n\")\n")
open(p, "w").write(s)
PY
python3 -m py_compile eye_sender.py && echo "compile ok"
diff $B eye_sender.py
