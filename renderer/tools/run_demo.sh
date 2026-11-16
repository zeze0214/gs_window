#!/usr/bin/env bash
# One-line launcher for the board (Rubik Pi 3). Lives next to the renderer in ~/gs_window/renderer/.
# Output goes straight to HDMI (KMS, 1280x720 @ 60 Hz); there is no keyboard input, stop with Ctrl+C.
#
#   ./run_demo.sh                 scripted eye path (left-right, forward-back, rise), loops until Ctrl+C
#   ./run_demo.sh lr|fb|rise      one scripted path, loops until Ctrl+C
#   ./run_demo.sh udp             eye position from the network (any host, UDP port 47800)
#   ./run_demo.sh local           eye position from a tracker on this board (127.0.0.1:47800)
#   ./run_demo.sh ab [seconds]    default quad size, then the small quad size, [seconds] each (default 12)
#   ./run_demo.sh fps [frames]    on-screen frame-rate measurement, prints a JSON summary (default 600)
#
# Settings (environment):
#   SCENE=100k   50k | 100k | 200k | 300k                    (scene_<SCENE>_sh0.gsw)
#   QUAD=small   small = +-sqrt(5) sigma (faster), full = +-sqrt(8) sigma
#   HUD=0        1 shows fps / eye position on screen
#   AUDIENCE=1   0 = do not start the audience view server (../audience/audience_server.py, port 8080),
#                restart = stop a running server first (after updating its files)
set -u
cd "$(dirname "$0")" || exit 1
export GSW_PLATFORM=egl          # the SDL path crashes in the Adreno driver; EGL + GBM + KMS works

SCENE=${SCENE:-100k}
QUAD=${QUAD:-small}
HUD=${HUD:-0}
scene_file="scene_${SCENE}_sh0.gsw"
[ -f "$scene_file" ] || { echo "error: $scene_file not found in $(pwd)"; exit 1; }
extent() { [ "$1" = full ] && echo 2.8284271247 || echo 2.2360679775; }
hud() { [ "$HUD" = 1 ] && echo --hud || echo --no-hud; }

# Audience view: a laptop on the same network opens http://<this board>:8080/ in a browser and sees the map
# with the viewer's eye and view frustum. The server keeps running after the renderer stops.
aud=../audience
port_up() { (exec 3<>/dev/tcp/127.0.0.1/8080) 2>/dev/null; }
if [ "${AUDIENCE:-1}" != 0 ] && [ -f $aud/audience_server.py ]; then
    if [ "${AUDIENCE:-1}" = restart ] && [ -f $aud/audience.pid ]; then   # e.g. after copying a new server to the board
        pid=$(cat $aud/audience.pid)
        grep -qs audience_server "/proc/$pid/cmdline" && kill "$pid" && sleep 0.5
    fi
    if ! port_up; then   # own session (setsid): Ctrl+C on the demo must not stop the server
        # exec + redirections on the subshell itself: nothing of the caller's terminal or pipe stays open in the server
        (cd $aud && exec setsid nohup python3 audience_server.py) >$aud/audience.log 2>&1 < /dev/null &
        for _ in 1 2 3 4 5 6 7 8 9 10; do port_up && break; sleep 0.2; done
    fi
    if port_up; then for ip in $(hostname -I); do echo "audience view: http://$ip:8080/"; done
    else echo "audience view did not start:"; tail -n 3 $aud/audience.log; fi
fi

run() {   # run <quad> <extra renderer options...>
    local q=$1; shift
    ./gs_window_renderer --scene "$scene_file" --shader-dir shaders --profile device_profile.yaml \
        --fullscreen --fullscreen-mode-switch --extent "$(extent "$q")" "$(hud)" --stats-udp 127.0.0.1:47811 "$@" \
        2> >(trap '' INT; exec grep --line-buffered -v -E 'Branch|^$|Build Date|QUALCOMM build|Compiler Version|Build Config|Driver Path|Driver Version|Process Name|PFP:|Pre-rotation|MSM_GEM_NEW|GEM Handle' >&2)
}

mode=${1:-demo}
case "$mode" in
    demo)       run "$QUAD" --trajectory bench --set mock.bench_cycle_frames=1800 ;;   # one cycle = 30 s at 60 fps
    lr|fb|rise) run "$QUAD" --trajectory "$mode" ;;
    udp)        echo "waiting for eye positions on UDP port 47800 (all interfaces)"
                run "$QUAD" --eye-source udp --set eye.udp_bind=0.0.0.0 ;;
    local)      echo "waiting for eye positions on 127.0.0.1:47800"
                run "$QUAD" --eye-source udp ;;
    ab)         secs=${2:-12}
                echo "A: default quad (+-sqrt8 sigma), $secs s"; run full  --trajectory lr --duration "$secs" | tail -1
                echo "B: small quad (+-sqrt5 sigma), $secs s";   run small --trajectory lr --duration "$secs" | tail -1 ;;
    fps)        run "$QUAD" --trajectory bench --frames "${2:-600}" ;;
    *)          sed -n '2,16p' "$0"; exit 1 ;;
esac
