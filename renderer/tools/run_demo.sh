#!/usr/bin/env bash
# One-line launcher for the board (Rubik Pi 3). Lives next to the renderer in ~/gs_window/renderer/.
# Output goes straight to HDMI (KMS, 1280x720 @ 60 Hz); there is no keyboard input, stop with Ctrl+C.
#
#   ./run_demo.sh                 scripted eye path (left-right, forward-back, rise), loops until Ctrl+C
#   ./run_demo.sh lr|fb|rise      one scripted path, loops until Ctrl+C
#   ./run_demo.sh udp             eye position from the network (any host, UDP port 47800)
#   ./run_demo.sh local           eye position from a tracker on this board (127.0.0.1:47800)
#   ./run_demo.sh track           face tracking on this board (~/headtrack/eye_sender.py, NPU) + renderer, one command
#   ./run_demo.sh ab [seconds]    default quad size, then the small quad size, [seconds] each (default 12)
#   ./run_demo.sh fps [frames]    on-screen frame-rate measurement, prints a JSON summary (default 600)
#
# Settings (environment):
#   SCENE=100k   50k | 100k | 200k | 300k                    (scene_<SCENE>_sh0.gsw)
#   QUAD=small   small = +-sqrt(5) sigma (faster), full = +-sqrt(8) sigma
#   HUD=0        1 shows fps / eye position on screen
#   CAMERA       webcam number for "track"; default: the first USB webcam, found by itself (v4l2-ctl --list-devices)
#   CAM_FULL_FPS=1  0 = let the webcam drop to a lower frame rate in dim light (the camera's default)
#   TRACK_SRC    other frame source for "track", e.g. TRACK_SRC="--video clip.mp4" or "--synth" (test without a webcam)
#   TRACK_PY, TRACK_MODEL   python and landmark model for "track" (default ~/qai/bin/python, face_landmark_detector.tflite)
#   AUDIENCE=1   0 = do not start the audience view server (../audience/audience_server.py, port 8080),
#                restart = stop a running server first (after updating its files)
#   OUTPUT=hdmi  stream = no display on the board: the picture goes over the network (TCP port 47803) to
#                headtrack/touch_view.py --stream <this board> on a laptop, whose screen is then the window
#                (set screen.width_m / height_m in device_profile.yaml to the laptop's display)
#   TOUCH=1      0 = no touch input. 1 = take taps from headtrack/touch_view.py on any host (UDP port 47802)
#                and drag the Rubik Pi box (interact.object_id in device_profile.yaml) along the desk
#   SCENE_DIR=.  folder with the scene_<SCENE>_sh0.gsw files. A folder made for one monitor (screen pose baked in,
#                e.g. a tilted portable monitor: renderer/tools/tilt_window.py + pack.py) also holds its
#                scene_meta.json, which is then given to the audience view and to the face tracker
#   RENDER_OPTS  more renderer options, e.g. "--set screen.width_m=0.3454 --set screen.height_m=0.1943 --scene-scale 0.65"
#   WINDOW       dp | hdmi: which display is the window when two are connected (default: USB-C monitor if there is one)
#   setup.env    a file next to this script with defaults for this board, one per line as  : "${NAME:=value}"
#                (what is given on the command line wins). Used by the autostart service (tools/autostart.sh).
#   GAME=0       1 = start with the mini-game "find the cat" on (needs TOUCH=1; s in touch_view.py switches it too)
set -u
cd "$(dirname "$0")" || exit 1
export GSW_PLATFORM=egl          # the SDL path crashes in the Adreno driver; EGL + GBM + KMS works
[ -f setup.env ] && . ./setup.env   # this board's defaults (monitor, scene folder, game on, ...)

# The renderer drives the display itself (KMS). A desktop session (weston) holds the display and makes the
# renderer stop with "drmModeSetCrtc: Permission denied": stop it for this boot (user-level service, no sudo).
OUTPUT=${OUTPUT:-hdmi}
if [ "$OUTPUT" != stream ] && pgrep -x weston >/dev/null; then
    echo "stopping the desktop session (weston) so the renderer can use the display; it comes back after a reboot"
    systemctl --user stop weston-autostart.service 2>/dev/null; sleep 1
fi

SCENE=${SCENE:-100k}
QUAD=${QUAD:-small}
HUD=${HUD:-0}
SCENE_DIR=${SCENE_DIR:-.}
scene_file="$SCENE_DIR/scene_${SCENE}_sh0.gsw"
[ -f "$scene_file" ] || { echo "error: $scene_file not found in $(pwd)"; exit 1; }
extent() { [ "$1" = full ] && echo 2.8284271247 || echo 2.2360679775; }
hud() { [ "$HUD" = 1 ] && echo --hud || echo --no-hud; }
out_opts=(--fullscreen --fullscreen-mode-switch)
# Which display is the window when two are connected: WINDOW=dp | hdmi. Default: a monitor on the USB-C port
# (DisplayPort, e.g. a portable touch monitor) if one is connected, else HDMI.
if [ -z "${WINDOW:-}" ]; then grep -qs "^connected" /sys/class/drm/card0-DP-1/status && WINDOW=dp || WINDOW=hdmi; fi
[ "$WINDOW" = dp ] && export GSW_CONNECTOR=DP || export GSW_CONNECTOR=HDMI
if [ "$OUTPUT" = stream ]; then
    out_opts=(--stream "${STREAM_PORT:-47803}")
    for ip in $(hostname -I); do echo "picture over the network: laptop runs  python touch_view.py --stream $ip"; done
elif [ "$OUTPUT" != hdmi ]; then
    echo "error: OUTPUT must be hdmi or stream"; exit 1
fi
touch_opts=()
if [ "${TOUCH:-1}" != 0 ]; then
    # taps from touch_view.py over the network, and from a touchscreen plugged into this board if there is one
    touch_opts=(--touch --set interact.touch_bind=0.0.0.0 --set interact.touch_device=auto)
    echo "touch input: UDP port 47802 (laptop: python touch_view.py --capture N --board <this board>)"
    if [ "${GAME:-0}" = 1 ]; then
        touch_opts+=(--game)
        echo "mini-game: find the cat (tap to start; s in touch_view.py = game on / off)"
    fi
fi

# Audience view: a laptop on the same network opens http://<this board>:8080/ in a browser and sees the map
# with the viewer's eye and view frustum. The server keeps running after the renderer stops.
aud=../audience
# A scene folder with its own scene_meta.json (another screen pose): the audience view draws the window from it.
scene_meta=$aud/scene_meta.json
if [ -f "$SCENE_DIR/scene_meta.json" ] && [ "$SCENE_DIR" != . ]; then
    scene_meta=$(cd "$SCENE_DIR" && pwd)/scene_meta.json
    [ -d $aud ] && ! cmp -s "$scene_meta" $aud/scene_meta.json && cp "$scene_meta" $aud/scene_meta.json && echo "audience view: scene_meta.json taken from $SCENE_DIR"
fi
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

# With touch input the audience view also shows dragged objects and the cat of the mini-game where they are: the
# renderer writes the scene it draws (with object ids) next to the audience server, and the page loads that file.
aud_opts=()
if [ "${TOUCH:-1}" != 0 ] && [ -d $aud ]; then aud_opts=(--audience-scene "$aud/scene_live.bin"); else rm -f $aud/scene_live.bin 2>/dev/null; fi

usb_video_nodes() {   # numbers N of /dev/videoN that belong to USB cameras, in v4l2-ctl order (capture node first)
    command -v v4l2-ctl >/dev/null || return 0
    v4l2-ctl --list-devices 2>/dev/null | awk '/^[^ \t]/ { usb = ($0 ~ /\(usb-/) ; next }
        usb && /\/dev\/video[0-9]+/ { sub(/.*\/dev\/video/, ""); print }'
}

run() {   # run <quad> <extra renderer options...>
    local q=$1; shift
    ./gs_window_renderer --scene "$scene_file" --shader-dir shaders --profile device_profile.yaml \
        "${out_opts[@]}" --extent "$(extent "$q")" "$(hud)" --stats-udp 127.0.0.1:47811 "${aud_opts[@]}" \
        "${touch_opts[@]}" ${RENDER_OPTS:-} "$@" \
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
    track)      ht=${HEADTRACK:-$HOME/headtrack}; py=${TRACK_PY:-$HOME/qai/bin/python}
                [ -f "$ht/eye_sender.py" ] || { echo "error: $ht/eye_sender.py not found"; exit 1; }
                [ -x "$py" ] || { echo "error: $py not found (python with ai-edge-litert; set TRACK_PY)"; exit 1; }
                # Webcam number: the first USB camera, found by itself (the number changes with what is plugged in
                # at boot). A CAMERA= that is not a USB camera falls back to the one found.
                if [ -z "${TRACK_SRC:-}" ]; then
                    usb_cams=$(usb_video_nodes)
                    found=$(echo "$usb_cams" | head -n 1)
                    if [ -z "${CAMERA:-}" ]; then
                        [ -n "$found" ] || { echo "error: no USB webcam found (v4l2-ctl --list-devices); plug it into the board"; exit 1; }
                        CAMERA=$found
                        echo "webcam: /dev/video$CAMERA (found by itself; CAMERA=N chooses another)"
                    elif [ -n "$found" ] && ! echo "$usb_cams" | grep -qx "$CAMERA"; then
                        echo "warning: CAMERA=$CAMERA is not a USB webcam; using /dev/video$found instead"
                        CAMERA=$found
                    fi
                fi
                # Many UVC webcams (e.g. Logitech C270) halve their frame rate in dim light to expose longer
                # (15 instead of 30 fps). Keep the full rate: a slightly darker image tracks better than a late one.
                if [ -z "${TRACK_SRC:-}" ] && [ "${CAM_FULL_FPS:-1}" != 0 ] && command -v v4l2-ctl >/dev/null; then
                    v4l2-ctl -d "/dev/video${CAMERA:-0}" -c exposure_dynamic_framerate=0 2>/dev/null \
                        && echo "webcam /dev/video${CAMERA:-0}: dim-light frame-rate drop off (CAM_FULL_FPS=0 keeps it)"
                fi
                (cd "$ht" && exec "$py" eye_sender.py --backend litert --model "${TRACK_MODEL:-face_landmark_detector.tflite}" \
                    ${TRACK_SRC:---camera ${CAMERA:-0}} --quiet --scene-meta "$scene_meta") 2>&1 | sed -u 's/^/[track] /' &
                trap 'pkill -f "[e]ye_sender.py" 2>/dev/null' EXIT
                run "$QUAD" --eye-source udp ;;
    ab)         secs=${2:-12}
                echo "A: default quad (+-sqrt8 sigma), $secs s"; run full  --trajectory lr --duration "$secs" | tail -1
                echo "B: small quad (+-sqrt5 sigma), $secs s";   run small --trajectory lr --duration "$secs" | tail -1 ;;
    fps)        run "$QUAD" --trajectory bench --frames "${2:-600}" ;;
    *)          sed -n '2,20p' "$0"; exit 1 ;;
esac
