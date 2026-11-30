# gs_window: a monitor as a window

This project makes a monitor look like a window. A real desk scene is captured as a 3D Gaussian Splatting (3DGS) map. Face tracking finds the viewer's eye position, and the scene is drawn as it would be seen from that eye through the monitor. When the viewer moves their head, the picture changes the way a view through a window does.

Face tracking (NPU) and rendering (GPU) both run on one Rubik Pi 3 board. Team project for KAIST AIS405 (Introduction to On-Device AI).

## Quick start

**A. Demo on the board (already set up).** The board holds the renderer, the maps, the face model and a provisional `calib.json`. Nothing has to be cloned or built.

1. Plug the HDMI monitor and the USB webcam into the board, then power it on and wait about 30 seconds.
2. Join the Wi-Fi network `gswin-board` from a laptop (ask the team for the Wi-Fi and login passwords).
3. Log in and start the demo:

   ```bash
   ssh ubuntu@10.42.0.1
   cd ~/gs_window/renderer
   ./run_demo.sh            # scripted eye path, no webcam needed (checks the picture)
   ./run_demo.sh track      # webcam + NPU face tracking + renderer
   ```

4. Open `http://10.42.0.1:8080/` in the laptop's browser for the audience view. Stop the demo with Ctrl+C.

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

**Audience view.** The screen that everyone other than the viewer watches on a projector. The viewer's eye (orange), the monitor (yellow) and the visible range (blue) are drawn live on the map, with the viewer's own picture in the lower right corner.

![Audience view](docs/media/audience_view.jpg)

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
    G --> H[HDMI monitor = the window]
    G -- "UDP: frame info" --> I[Audience view server<br>renderer/tools/audience/]
  end
  C --> G
  I -- "HTTP" --> J[Laptop browser → projector]
```

## How it works

**1. Building the map (`capture/`, `phaseB/`)**
The desk scene is recorded with a RealSense D455. Four AprilTags on the desk fix the coordinate frame and the real-world scale (metres). 3DGS is trained on that, the part seen through the window is cropped out, and the map is reduced to 300k, 100k and 50k Gaussians. Map frame: origin at the centre of tag ID0, +x right, +y away from the viewer, +z up.

**2. Finding the eye position (`headtrack/`)**
A face landmark model (MediaPipe face landmark; on the board it runs on the NPU through LiteRT + QNN) locates the eyes in the webcam image. The distance to the eyes follows from the pixel distance between them, and the error caused by a turned head is corrected using the head rotation. A Kalman filter reduces jitter and predicts the position at the moment the frame will be shown (about 40 ms ahead). `headtrack/eye_sender.py` sends the result to the renderer.

**3. Drawing the window (`renderer/`)**
A 3DGS renderer written in C++17 and OpenGL ES 3.0. It draws the map with an asymmetric (off-axis) frustum whose apex is the eye and whose edges pass through the four corners of the monitor, so moving the eye to the right reveals more of the left side behind the window. On the board it outputs straight to HDMI without a display server (EGL + GBM + KMS) and draws the 100k-Gaussian map at 1280×720 and 60 fps.

**4. Audience view (`renderer/tools/audience/`)**
A small web server on the board receives the eye position from the renderer and passes it to browsers. A laptop on the same network opens `http://<board address>:8080/` and shows the screen pictured above.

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

`run_demo.sh` also starts the audience view server and prints its address. `~/gs_window/audience/` on the board must hold the two files from `renderer/tools/audience/`, `scene_meta.json` and `scene_*_sh0.bin` (written by `phaseB/export_web.py`).

`track` mode needs the `.py` files from `headtrack/`, the face model and `calib.json` in `~/headtrack/` on the board. The screen size in `calib.json` has to match the real monitor and the map's `scene_meta.json`, and the webcam's focal length has to be calibrated (`headtrack/README.md`, section 6).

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

**Mini-game: find the cat.** `GAME=1 ./run_demo.sh track` on the board (or `s` in `touch_view.py`) turns
the scene into hide-and-seek: the cat figure hides behind an object, the player leans to look behind the
objects or drags them away and taps the cat: `SUCCESS!` and the time it took. The cat hides out of sight of
where the viewer's eye is, and sneaks to a new hiding place every few seconds and when it has been seen. The
next tap starts a 3 s count and a new round. The audience view shows all of it live: dragged objects where
they are, and the cat with a frame around it (red while the viewer can see it). Details: `renderer/README.md`,
"Mini-game".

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

- The board opens the Wi-Fi hotspot `gswin-board` by itself about 30 seconds after power-on (board address 10.42.0.1). A PC joins it and logs in with `ssh ubuntu@10.42.0.1` and the board's password; adding the PC's SSH public key to `~/.ssh/authorized_keys` on the board removes the password prompt.
- While the hotspot is on, neither the board nor a PC connected to it has internet over that Wi-Fi. For internet on the board, switch it to a known network with `nmcli con up <name>`; the hotspot comes back after a reboot.
- If the renderer stops with `drmModeSetCrtc: Permission denied`, a desktop session holds the display: run `systemctl --user stop weston-autostart.service` and start the demo again (`run_demo.sh` normally does this by itself).
- The debug UART (CH343, 115200) is read with `tools/board_serial.sh`.
- If the board boots into emergency mode, run `udevadm trigger --action=change /dev/sda2; systemctl default` on the console.

## Status

- The map, the renderer and the audience view have been run on the board.
- The link between face tracking and the renderer has been checked with a synthetic face, and on the board with the NPU model reading a recorded video (`./run_demo.sh track` with `TRACK_SRC`). A real webcam on the board is still to be done, including the webcam's focal-length calibration.
- The size and position of the monitor are provisional. Once the demo monitor is chosen, `scene_meta.json` and `calib.json` get the measured values.
