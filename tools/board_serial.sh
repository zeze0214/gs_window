#!/usr/bin/env bash
# Rubik Pi 3 debug UART helper (CH343 -> /dev/ttyACM0, 115200 8N1).
# The desktop user is not in "dialout", so a long-lived docker container ("rubik_serial") holds
# the port open ONCE and appends everything to tools/serial/serial.log; this script only writes
# to the already-open port (no re-open, no DTR toggling) and prints the new log output.
#   tools/board_serial.sh start|stop|status
#   tools/board_serial.sh send "<line>" [seconds to wait, default 2]
#   tools/board_serial.sh tail [bytes]
D=$(cd "$(dirname "$0")" && pwd)
LOG=$D/serial/serial.log
clean() { tr -d '\000' | sed -e 's/\x1b\[[0-9;?]*[a-zA-Z]//g' -e 's/\r//g'; }
case "$1" in
  start) docker rm -f rubik_serial >/dev/null 2>&1; mkdir -p "$D/serial"
         docker run -d --name rubik_serial --device=${BOARD_TTY:-/dev/ttyACM0} -v "$D/serial":/log ubuntu:22.04 \
           bash -c 'stty -F /dev/ttyACM0 115200 raw -echo -crtscts -hupcl clocal; exec cat /dev/ttyACM0 >> /log/serial.log' ;;
  stop) docker rm -f rubik_serial ;;
  status) docker ps --filter name=rubik_serial --format '{{.Names}} {{.Status}}' ;;
  send) before=$(stat -c %s "$LOG" 2>/dev/null || echo 0)
        docker exec -e LINE="$2" rubik_serial bash -c 'printf "%s\r" "$LINE" > /dev/ttyACM0'
        sleep "${3:-2}"; tail -c +$((before + 1)) "$LOG" | clean ;;
  tail) tail -c "${2:-1500}" "$LOG" | clean ;;
  *) echo "usage: $0 start|stop|status|send <line> [secs]|tail [bytes]"; exit 1 ;;
esac
