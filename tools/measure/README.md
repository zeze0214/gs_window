# Measurement scripts

These scripts produced the numbers in Chapter 6 of the final report; Section 5.7 describes how they work. They ran on
our Rubik Pi 3 and assume its layout:

- the tracker in `~/headtrack`, run with `~/qai/bin/python`
- this repository in `~/gs_window`
- the demo running as `gs-window.service`; `renderer/tools/run_demo.sh` starts the renderer with
  `--stats-udp 127.0.0.1:47811`, the per-frame statistics these scripts record

They need passwordless `sudo` for `tcpdump`, `systemctl` and `/dev/fb0`. They write their data to
`~/gs_window/latency/`. On another setup, change the paths at the top of each script.

| Measurement | On the board | Analysis | Report |
|---|---|---|---|
| Software latency, NPU vs CPU: camera frame read → first frame drawn with it | `bash p_sender.sh` once, then `bash lat_run.sh 60` with the demo running | `~/qai/bin/python lat_analyze.py` | 6.3, Figure 8, Table 5 |
| Camera + display delay (flash test) | `bash flash_test.sh` with the webcam facing the monitor | printed by the script | 6.3, Table 5, Figure 9 |
| Temperatures, clocks and frame rate over about 11 minutes | `bash th_run.sh 600` with the demo running | `~/qai/bin/python th_analyze.py`; `th_export.py` writes the data of Figure 10 | 6.5, Figure 10 |
| Eye-position stability, NPU vs CPU | `headtrack/stability_record.py`, copied to `~/headtrack`: `~/qai/bin/python stability_record.py --camera N --out stability.csv` | `python stability_report.py stability.csv` | 6.4, Table 6 |

`p_sender.sh` adds the `EYE_TIMING_LOG` option to `~/headtrack/eye_sender.py` and keeps a backup of the original. With
the variable set, the tracker logs when each frame was read and when its eye position was sent. Without it, the tracker
behaves as before.

The scripts are as they were run for the report, with comments added and two small code changes:

- `th_run.sh` now creates `~/gs_window/latency/` if it does not exist.
- The line that `p_sender.sh` adds to read the camera's buffer time now skips a video file (`eye_sender.py --video`),
  which has no such time. Before, a patched tracker stopped with an error in that mode.
