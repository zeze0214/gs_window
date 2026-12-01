# gs_window: a monitor as a window

This project makes a monitor look like a window. A real desk scene is captured as a 3D Gaussian Splatting (3DGS) map. Face tracking finds the viewer's eye position, and the scene is drawn as it would be seen from that eye through the monitor. When the viewer moves their head, the picture changes the way a view through a window does.

Face tracking (NPU) and rendering (GPU) both run on one Rubik Pi 3 board, without a laptop: a portable touch monitor on the board's USB-C port is the window (picture and touch input over one cable), and a projector on its HDMI port shows the audience view. A mini-game, "catch the cat", is played on it by touch. Team project for KAIST AIS405 (Introduction to On-Device AI).

## Quick start

**A. Demo on the board (already set up, starts by itself).** The board holds the renderer, the maps, the face model and `calib.json`, and runs the demo at boot. Nothing has to be cloned, built or typed.

1. Connect the webcam (USB-A) and the projector or a monitor (HDMI) to the board. Power the board with its own USB-C charger (12 V PD is what Thundercomm asks for) and the touch monitor (BitM P158FT) with its own charger on its second USB-C port: powered by the board alone it resets the board.
2. Wait until the board has booted (about 30 s), then connect the touch monitor to the board's USB-C port. (Plugged in at boot, the monitor's touch panel often does not come up.)
3. The window appears on the touch monitor and the audience view on HDMI. `PLAY GAME` in the lower right corner starts the mini-game; tap the screen to play, `EXIT GAME` ends it.

At boot the board waits up to 2 minutes for the monitor, its touch panel, the webcam and HDMI and reboots if one is missing (at most 5 times in a row; `renderer/README.md`, "Touch monitor on the board"). To work on the board, log in over Wi-Fi (see [Connecting to the board](#connecting-to-the-board)); `run_demo.sh` still starts any mode by hand:

```bash
cd ~/gs_window/renderer
sudo systemctl stop gs-window   # the demo started at boot
./run_demo.sh            # scripted eye path, no webcam needed (checks the picture)
./run_demo.sh track      # webcam + NPU face tracking + renderer (what the autostart runs)
sudo systemctl start gs-window
```

**B. Working on the code on a PC.**

```bash
git clone git@github.com:zeze0214/gs_window.git
cd gs_window
git restore --source origin/maps --worktree -- gsw ply     # map files (about 77 MB) from the maps branch
```

After that, `gsw/` holds the scene files for the renderer and `ply/` the maps. Three things are not in the repository and have to be prepared on each machine:

| What | How |
|---|---|
| Python packages for face tracking | `pip install -r headtrack/requirements-laptop.txt` (on the board: `requirements-board.txt`) |
| Face model (`face_landmarker.task` on a laptop, `face_landmark_detector.tflite` on the board) | `headtrack/README.md`, sections 4-3 and 5-4 |
| `headtrack/calib.json` (screen size and webcam calibration, different for every monitor and webcam) | `python headtrack/setup_screen.py`, then the calibration in `headtrack/README.md`, section 6 |

Then see [Running](#running): the link test without a camera is the fastest way to check that everything works.

## Demo

What the monitor shows while the eye moves (100k-Gaussian map, scripted eye path).

| Moving left and right | Moving up and down | Moving closer and away |
|---|---|---|
| ![left-right](docs/media/window_left_right.gif) | ![up-down](docs/media/window_up_down.gif) | ![near-far](docs/media/window_near_far.gif) |

Source videos: [left-right](docs/media/scene_100k_lr_h264.mp4) · [up-down](docs/media/scene_100k_vertical_h264.mp4) · [near-far](docs/media/scene_100k_fb_h264.mp4)

**3DGS map** (300k Gaussians, web viewer)

![3DGS map](docs/media/map_viewer.jpg)

**Web viewer** (`docs/viewer/`). The map in a browser: drag to orbit, switch between 300k / 100k / 50k Gaussians. Its "viewer pose demo" mode (the button labelled 체험자 시점 시연, or open the page with `#demo`) draws the eye, the monitor and the view frustum on the map, with the eye moved by a scripted path, sliders or the mouse. No board needed.

![Web viewer, viewer pose demo mode](docs/media/viewer_pose_demo.jpg)

```bash
cd docs/viewer && python3 -m http.server 8000     # then open http://localhost:8000/ (or http://localhost:8000/#demo)
```

The page has to be served over HTTP as above; opening `index.html` by double-click does not load the scene files.

**Audience view.** The screen that everyone other than the viewer watches on a projector, drawn by the renderer itself on the board's HDMI output: the map seen from above at an angle while the camera slowly swings around it, the viewer's eye (orange), the monitor (yellow), what the viewer can see (blue), the range the eye may move in (grey), the webcam (pink), the cat (yellow while hidden, red while seen, green when found) and the viewer's own picture in the lower right corner.

![Audience view on HDMI](docs/media/audience_view_hdmi.jpg)

The earlier version of it is a web page (`renderer/tools/audience/`, still started by `run_demo.sh` at `http://<board>:8080/`):

![Audience view in a browser](docs/media/audience_view.jpg)

**Face-tracking link test.** A synthetic face moves along a known path. Left: the picture drawn from the true eye position. Middle: the picture drawn from the tracked eye position. Right: their difference, amplified 4 times.

![Pictures from the true and the tracked eye position](docs/media/headtrack_true_vs_tracked.jpg)

![Known path and the eye position received by the renderer](docs/media/headtrack_eye_path.png)

## Overview

```mermaid
flowchart LR
  subgraph PC["Desktop (once)"]
    A[D455 capture<br>capture/] --> B[Build the 3DGS map<br>phaseB/]
    B --> C[Scene file for the board<br>renderer/pack.py]
  end
  subgraph BOARD["Rubik Pi 3 (real time)"]
    D[USB webcam] --> E[Face landmarks on the NPU<br>headtrack/tracker.py]
    E --> F[3D eye position + Kalman prediction<br>headtrack/geometry.py]
    F -- "UDP: eye position" --> G[Off-axis 3DGS renderer on the GPU<br>renderer/]
    G --> H[USB-C touch monitor = the window]
    H -- "touch (USB)" --> G
    G --> I[HDMI projector = audience view]
  end
  C --> G
```

## How it works

**1. Building the map (`capture/`, `phaseB/`)**
The desk scene is recorded with a RealSense D455. Four AprilTags on the desk fix the coordinate frame and the real-world scale (metres). 3DGS is trained on that, the part seen through the window is cropped out, and the map is reduced to 300k, 100k and 50k Gaussians. Map frame: origin at the centre of tag ID0, +x right, +y away from the viewer, +z up.

**2. Finding the eye position (`headtrack/`)**
A face landmark model (MediaPipe face landmark; on the board it runs on the NPU through LiteRT + QNN) locates the eyes in the webcam image. The distance to the eyes follows from the pixel distance between them, and the error caused by a turned head is corrected using the head rotation. A Kalman filter reduces jitter and predicts the position at the moment the frame will be shown (about 40 ms ahead). `headtrack/eye_sender.py` sends the result to the renderer.

**3. Drawing the window (`renderer/`)**
A 3DGS renderer written in C++17 and OpenGL ES 3.0. It draws the map with an asymmetric (off-axis) frustum whose apex is the eye and whose edges pass through the four corners of the monitor, so moving the eye to the right reveals more of the left side behind the window. On the board it outputs straight to the displays without a display server (EGL + GBM + KMS) and draws the 100k-Gaussian map at 1280×720 and 60 fps on the touch monitor, which leans back 15 degrees on its own stand (the map is packed for that screen pose, the virtual desk stays level). Touching the screen drags the objects of the map (cup, box, scarf, cat).

**4. Audience view (`renderer/`, HDMI)**
The same renderer draws the scene a second time, from a camera above the desk, on the second display (HDMI, 1920×1080). It does so while the window's picture waits for its vblank and only when something in the scene has moved, so the window keeps 60 fps.

**5. Mini-game "catch the cat" (`renderer/src/game.*`, `cat_visibility.*`)**
The cat hides behind the cup, the box or the scarf, out of sight of where the viewer's eye is: rays from the eye to the cat are followed through the map's Gaussians as the renderer blends them, and the place is checked against all of the cat's Gaussians. The player leans to look behind the objects or drags them away and taps the cat. The cat sneaks to another place every few seconds, and runs away 0.1 s after any part of it has come into view.

### What the two programs exchange

- Screen frame (shared by face tracking and the renderer): origin = centre of the screen, +x right, +y up, +z from the screen towards the viewer.
- Eye position: UDP port 47800, one JSON object per frame. `{"t": time, "eye": [x, y, z], "valid": true}` (metres, midpoint between the two eyes). When the face is lost the sender reports `valid: false` and the renderer keeps the last picture.

## Folders

| Folder | Contents |
|---|---|
| `capture/` | D455 capture tools, printable AprilTags |
| `phaseB/` | Python code that builds the map: SfM (`sfm.py`), frame alignment (`align.py`), training (`train.py`), cropping and reduction (`make_regions.py`, `variants.py`), export (`export.py`, `export_web.py`) |
| `renderer/` | Renderer sources (`src/`), shaders, scene file conversion (`pack.py`), cross-build setup for the board (`cross/`), launcher and audience view (`tools/`) |
| `headtrack/` | Face tracking code and the link to the renderer (`eye_sender.py`). Setup and calibration are described in `headtrack/README.md` (Korean) |
| `out/<session>/` | Map description (`scene_meta.json`) and the web viewer page |
| `docs/viewer/` | Web viewer of the map (`index.html` + scene files), see Demo |
| `docs/media/` | Images and videos used in this document |
| `tools/` | Helper scripts such as the board's serial console |

Map files (`ply/*.ply`) and scene files for the renderer (`gsw/*.gsw`) are on the separate `maps` branch so that `main` stays small (see Quick start). Face models (`*.tflite`, `*.task`) are not in the repository; `headtrack/README.md` says where to download them. The cross-build docker image is built from `renderer/cross/Dockerfile`.

## Running

### Demo on the board

The team's board is already set up this way. On a new board, put the executable, `shaders/`, `device_profile.yaml`, the `*.gsw` files and `run_demo.sh` in `~/gs_window/renderer/`. The picture goes straight to HDMI; stop with Ctrl+C.

```bash
cd ~/gs_window/renderer
./run_demo.sh            # scripted eye path in a loop (checks the picture without face tracking)
./run_demo.sh track      # webcam + NPU face tracking and the renderer together (CAMERA=N selects the webcam)
./run_demo.sh udp        # eye position sent by another device (UDP 47800)
./run_demo.sh fps        # on-screen frame-rate measurement
SCENE=300k QUAD=full ./run_demo.sh   # other map size and splat size
```

`run_demo.sh` also starts the web audience view server and prints its address. `~/gs_window/audience/` on the board must hold the two files from `renderer/tools/audience/`, `scene_meta.json` and `scene_*_sh0.bin` (written by `phaseB/export_web.py`).

The board's setup for the touch monitor is `~/gs_window/renderer/setup.env` (from `renderer/tools/setup_p158ft.env`: scene folder `p158ft/` packed for the tilted screen, screen size, scene scale 0.65, the range the eye may move in, `WINDOW=dp`). With a second display connected the renderer draws the audience view there (`audience:` in `device_profile.yaml`). The autostart is `renderer/tools/autostart.sh` + `gs-window.service` (installed; the board's desktop `weston-autostart` is disabled). Details: `renderer/README.md`, "Touch monitor on the board".

`track` mode needs the `.py` files from `headtrack/`, the face model and `calib.json` in `~/headtrack/` on the board. The screen size in `calib.json` has to match the real monitor; for the Logitech C270 on top of the touch monitor it holds `dfov_deg: 55` (the webcam's field of view; a wrong one makes every distance and the parallax wrong). The focal length can be calibrated more precisely (`headtrack/README.md`, section 6).

### Moving the Rubik Pi box by touch (laptop screen + HDMI capture dongle)

A laptop with a touchscreen can be the window: the board's HDMI goes into a USB capture dongle on the
laptop, `headtrack/touch_view.py` shows that picture full screen, and every tap / drag goes back to the
renderer, which drags the Rubik Pi box along the desk. The box moves only when the finger moves; moving
the head while holding it does not move it. Details: `renderer/README.md`, "Object move".

```bash
./run_demo.sh track                                 # board (touch input is on unless TOUCH=0)
```

```powershell
python touch_view.py --list                         # laptop: which capture number is the dongle
python touch_view.py --capture 1                    # full screen; r = put the box back, q = quit
```

`renderer/device_profile.yaml` (`screen.width_m`, `height_m`) and `headtrack/calib.json` must hold the
laptop's display size (15.6" 16:9 = 0.3454 x 0.1943 m), and the webcam sits on the laptop's top edge.

Without a capture card the picture can go over the network instead (adds roughly 30-50 ms of delay;
`renderer/README.md`, "Network picture"):

```bash
OUTPUT=stream CAMERA=2 ./run_demo.sh track            # board: no display needed, port 47803
```

```powershell
python touch_view.py --stream 172.20.60.18          # laptop: picture from the board, touches back to it
```

**Mini-game: catch the cat.** The `PLAY GAME` button on the screen (or `GAME=1 ./run_demo.sh track`, or `s` in
`touch_view.py`) turns the scene into hide-and-seek: the cat figure hides behind the cup, the box or the scarf,
the player leans to look behind the objects or drags them away and taps the cat: `SUCCESS!` and the time it
took. The cat hides out of sight of where the viewer's eye is, sneaks to a new hiding place every few seconds and
runs away as soon as it has been seen. The next tap starts a 3 s count and a new round. The audience view shows
all of it live. Details: `renderer/README.md`, "Mini-game".

### Testing the link without a camera

```bash
# terminal 1: renderer (Linux PC, built as described below)
./renderer/build/gs_window_renderer --scene gsw/scene_100k_sh0.gsw --shader-dir renderer/shaders \
    --profile renderer/device_profile.yaml --eye-source udp
# terminal 2: synthetic face moving along a known path
python3 headtrack/eye_sender.py --synth --duration 20
```

The picture in the renderer window moves left-right, near-far and up-down, and the sender prints a summary with the number of datagrams sent. The synthetic mode needs only `numpy` and `opencv`, no face model and no `calib.json`.

### Building the renderer for the board (docker)

```bash
docker build -t gswin-cross:22.04 renderer/cross      # once
cd renderer
docker run --rm -u $(id -u):$(id -g) -v "$PWD":/src -w /src gswin-cross:22.04 bash -c \
  'cmake -S . -B build_arm64 -DCMAKE_TOOLCHAIN_FILE=/src/cross/toolchain-aarch64.cmake -DCMAKE_BUILD_TYPE=Release && cmake --build build_arm64 -j 8'
```

The result is `renderer/build_arm64/gs_window_renderer`. In Windows PowerShell drop `-u $(id -u):$(id -g)` and write `-v "${PWD}:/src"` (not tried on Windows).

### Building the renderer on a PC (Linux)

Needs `cmake`, a C++17 compiler, `libsdl2-dev` and `libgles-dev`.

```bash
cmake -S renderer -B renderer/build -DCMAKE_BUILD_TYPE=Release && cmake --build renderer/build -j 8
```

Options are described in `renderer/README.md`.

### Converting a map into a scene file for the board

```bash
python renderer/pack.py --ply ply/scene_100k_sh0.ply --meta out/2026-11-13_classroom/scene_meta.json \
    --profile renderer/device_profile.yaml --out gsw/scene_100k_sh0.gsw
```

### Rebuilding the map from scratch

Needs Linux with an NVIDIA GPU. Install the packages listed in `requirements-phaseB.lock.txt` into a Python 3.12 virtual environment (torch 2.7.0+cu128, gsplat 1.5.3, pycolmap 4.2.1). The paths in `env.sh` are those of the original desktop and have to be adapted.

## Connecting to the board

- About 30 seconds after power-on the board joins a Wi-Fi network it knows (saved with `nmcli`, e.g. a laptop's mobile hotspot, which it prefers); if there is none, it opens its own hotspot `gswin-board` (board address 10.42.0.1). A PC logs in with `ssh ubuntu@<board address>` and the board's password; adding the PC's SSH public key to `~/.ssh/authorized_keys` on the board removes the password prompt.
- While the hotspot is on, neither the board nor a PC connected to it has internet over that Wi-Fi. For internet on the board, switch it to a known network with `nmcli con up <name>`; the hotspot comes back after a reboot.
- If the renderer stops with `drmModeSetCrtc: Permission denied`, something else holds the display: the demo started at boot (`sudo systemctl stop gs-window`) or a desktop session (`systemctl --user stop weston-autostart.service`).
- The debug UART (CH343, 115200) is read with `tools/board_serial.sh`.
- If the board boots into emergency mode, run `udevadm trigger --action=change /dev/sda2; systemctl default` on the console.

## Status

- The whole demo runs on the board without a laptop (2026-12-01): face tracking from the webcam on the NPU (30 fps, about 6 ms per frame), the window on the touch monitor at 60 fps with touch input, the audience view on HDMI, the mini-game, all started at boot.
- The demo monitor is a BitM P158FT (15.6", 344 × 194 mm) leaning back 15 degrees on its stand; the scenes in `p158ft/` on the board are packed for that pose (`renderer/tools/tilt_window.py`).
- Open: the board's own charger should give 12 V (USB-C PD); the webcam's focal length is taken from its datasheet (55 degrees), not calibrated.
