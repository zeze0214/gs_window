#!/usr/bin/env bash
# Starts the demo by itself when a monitor is connected to the board: no keyboard, no laptop.
# Lives next to run_demo.sh in ~/gs_window/renderer/ and is run by the service below. It waits until a display
# is connected (the USB-C monitor or HDMI), then runs "./run_demo.sh track" with the board's setup.env; when the
# renderer ends (monitor unplugged, an error) it waits and starts again.
#
# Before the first start it checks that the monitor, its touch panel, the webcam and the HDMI projector are there
# (see boot_check below: a reboot if not, at most a few times in a row).
#
# Safety: if the renderer ends within 20 s three times in a row, autostart stops until the next boot (a start
# that takes the board down must not turn into an endless loop), and ~/gs_window/NO_AUTOSTART switches it off.
#
# Install (once, on the board):
#   sudo cp gs-window.service /etc/systemd/system/ && sudo systemctl daemon-reload && sudo systemctl enable gs-window
#   sudo systemctl start gs-window        # or reboot;  journalctl -u gs-window -f  shows the log
cd "$(dirname "$0")" || exit 1
# Supply voltages every 0.2 s (power_log.sh), so that a sudden reset can be told apart afterwards: a power dip shows
# in the last lines before the log stops. The log starts over when it gets large.
if [ -x ./power_log.sh ]; then
    log=../power.log
    [ -f "$log" ] && [ "$(stat -c %s "$log")" -gt 20000000 ] && mv "$log" "$log.old"
    ./power_log.sh "$log" > /dev/null 2>&1 &
fi
[ -f setup.env ] && . ./setup.env

# Boot check: the demo needs the USB-C monitor (picture: dp, touch panel: touch), the webcam (webcam) and the
# projector on HDMI (hdmi). They are waited for up to WATCHDOG_WAIT s; if one is still missing then, the board is
# rebooted (a monitor or a USB device that did not come up at boot usually does after a restart), at most
# WATCHDOG_MAX_REBOOTS times in a row (counted in ~/gs_window/watchdog_reboots, cleared by a boot where all are
# there); after that the demo runs with what there is. ~/gs_window/NO_REBOOT switches the reboots off.
: "${WATCHDOG_REQUIRE:=dp touch webcam hdmi}"
: "${WATCHDOG_WAIT:=120}"
: "${WATCHDOG_MAX_REBOOTS:=5}"
missing() {
    local d out=""
    for d in $WATCHDOG_REQUIRE; do
        case $d in
            dp) grep -qs "^connected" /sys/class/drm/card0-DP-1/status || out="$out dp" ;;
            hdmi) grep -qs "^connected" /sys/class/drm/card0-HDMI-A-1/status || out="$out hdmi" ;;
            touch) grep -qis "touch" /sys/class/input/event*/device/name || out="$out touch" ;;
            webcam) ls /dev/v4l/by-id/usb-* > /dev/null 2>&1 || out="$out webcam" ;;
        esac
    done
    echo "$out"
}
boot_check() {
    local t=0 m n count=../watchdog_reboots
    m=$(missing)
    while [ -n "$m" ] && [ "$t" -lt "$WATCHDOG_WAIT" ]; do
        sleep 5
        t=$((t + 5))
        m=$(missing)
    done
    if [ -z "$m" ]; then
        echo "boot check: all there ($WATCHDOG_REQUIRE) after $t s"
        rm -f "$count"
        return
    fi
    n=$(cat "$count" 2>/dev/null || echo 0)
    if [ "$n" -lt "$WATCHDOG_MAX_REBOOTS" ] && [ ! -e ../NO_REBOOT ]; then
        echo "boot check: still missing after $WATCHDOG_WAIT s:$m -> reboot ($((n + 1)) of at most $WATCHDOG_MAX_REBOOTS in a row)"
        echo $((n + 1)) > "$count"
        sync
        sudo -n systemctl reboot
        sleep 120
    fi
    echo "boot check: missing:$m ($n reboots in a row already): the demo runs without"
}
[ -e ../NO_AUTOSTART ] || boot_check

connected() { grep -qs "^connected" /sys/class/drm/card0-DP-1/status /sys/class/drm/card0-HDMI-A-1/status; }
quick=0
while :; do
    [ -e ../NO_AUTOSTART ] && { echo "autostart is off (~/gs_window/NO_AUTOSTART)"; sleep 10; continue; }
    if ! connected; then sleep 1; continue; fi
    sleep 2                                   # let the monitor settle (touch device, modes)
    echo "display connected: starting the demo"
    t0=$(date +%s)
    ./run_demo.sh "${AUTOSTART_MODE:-track}"
    dt=$(( $(date +%s) - t0 ))
    echo "the demo ended after $dt s"
    if [ "$dt" -lt 20 ]; then quick=$((quick + 1)); else quick=0; fi
    if [ "$quick" -ge 3 ]; then echo "it ended quickly three times: autostart stops until the next boot"; exec sleep infinity; fi
    sleep 3
done
