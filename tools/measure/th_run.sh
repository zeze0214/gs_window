#!/bin/bash
# Thermal run: the normal demo keeps running; every second log temperatures + clocks, and capture the renderer's
# per-frame stats datagrams (fps). $1 = number of readings (default 600; one loop takes about 1.1 s, so 600
# readings last about 11 minutes).
# Report: Section 6.5 and Figure 10. Thermal zones on this board (QCS6490, /sys/class/thermal/thermal_zoneN):
# 10-17, 19-23 and 25 = cpu0..cpu11-thermal and cpuss0/1-thermal; 28-29 = gpuss0/1; 31-32 = nspss0/1 (NPU);
# 35 = sdm-skin; 36 = ddr. To check: for z in /sys/class/thermal/thermal_zone*; do echo ${z##*zone} $(cat $z/type); done
# Writes ~/gs_window/latency/thermal.csv and thermal_stats.pcap; then run th_analyze.py and th_export.py.
# Usage (on the board, with the demo running): bash th_run.sh 600
D=${1:-600}
OUT=~/gs_window/latency; mkdir -p $OUT
rd() { cat "$1" 2>/dev/null || echo -1; }
mx() { local m=-1 v; for z in "$@"; do v=$(rd /sys/class/thermal/thermal_zone$z/temp); [ "$v" -gt "$m" ] && m=$v; done; echo $m; }
sudo -n tcpdump -i lo -U -w $OUT/thermal_stats.pcap udp dst port 47811 2>/dev/null &
TD=$!
echo "t,cpu_max_mC,gpu_max_mC,npu_max_mC,skin_mC,ddr_mC,cpu0_khz,cpu4_khz,cpu7_khz,gpu_hz,gpu_max_hz" > $OUT/thermal.csv
for i in $(seq $D); do
    echo "$(date +%s.%N | cut -c1-14),$(mx 10 11 12 13 14 15 16 17 19 20 21 22 23 25),$(mx 28 29),$(mx 31 32),$(rd /sys/class/thermal/thermal_zone35/temp),$(rd /sys/class/thermal/thermal_zone36/temp),$(rd /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq),$(rd /sys/devices/system/cpu/cpu4/cpufreq/scaling_cur_freq),$(rd /sys/devices/system/cpu/cpu7/cpufreq/scaling_cur_freq),$(rd /sys/class/kgsl/kgsl-3d0/gpuclk),$(rd /sys/class/kgsl/kgsl-3d0/max_gpuclk)" >> $OUT/thermal.csv
    sleep 1
done
sudo -n kill $TD
echo DONE > $OUT/thermal.done
