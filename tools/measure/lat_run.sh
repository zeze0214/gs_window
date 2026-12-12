#!/bin/bash
# Software latency: camera frame read -> eye datagram sent -> first renderer frame drawn with it (stats datagram after swap).
# Runs NPU (litert) then CPU (litert-cpu), $1 s each, then puts the normal tracker back.
# Report: Section 6.3 and Table 5. Needs the demo running (gs-window.service; run_demo.sh starts the renderer with
# --stats-udp 127.0.0.1:47811), tcpdump, passwordless sudo, and the EYE_TIMING_LOG option in ~/headtrack/eye_sender.py
# (run p_sender.sh once). Writes ~/gs_window/latency/sender_*.csv, stats_*.pcap and run.log; then run lat_analyze.py.
# Usage (on the board): bash lat_run.sh 60
D=${1:-60}
OUT=~/gs_window/latency; mkdir -p $OUT
HT=~/headtrack; PY=~/qai/bin/python
CAM=$(tr '\0' '\n' < /proc/$(pgrep -f '[e]ye_sender.py' | head -1)/cmdline 2>/dev/null | grep -A1 -x -- --camera | tail -1)
CAM=${CAM:-2}
META=/home/ubuntu/gs_window/renderer/p158ft/scene_meta.json
echo "camera=$CAM duration=$D s" > $OUT/run.log
pkill -f '[e]ye_sender.py'; sleep 2
for be in litert litert-cpu; do
    sudo -n tcpdump -i lo -U -w $OUT/stats_$be.pcap udp dst port 47811 2>>$OUT/run.log &
    TD=$!; sleep 1
    (cd $HT && EYE_TIMING_LOG=$OUT/sender_$be.csv $PY eye_sender.py --backend $be --model face_landmark_detector.tflite \
        --camera $CAM --quiet --scene-meta $META --duration $D) >> $OUT/run.log 2>&1
    sleep 1; sudo -n kill $TD; wait $TD 2>/dev/null; sleep 2
done
# normal tracker back (same arguments as run_demo.sh track)
cd $HT && setsid nohup $PY eye_sender.py --backend litert --model face_landmark_detector.tflite --camera $CAM --quiet \
    --scene-meta $META > /dev/null 2>&1 < /dev/null &
echo "DONE" >> $OUT/run.log
