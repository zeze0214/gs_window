<div align="center">

# 🪟 gs_window

### A monitor as a window: 3DGS-based Fishtank VR on a single Rubik Pi 3

A real desk scene, captured as a **3D Gaussian Splatting** map, drawn behind the monitor as if the monitor were a window.<br>
Move your head and the view follows: **what you see depends on where your eyes are, not where you look.**

![Rubik Pi 3](https://img.shields.io/badge/board-Rubik%20Pi%203-E4572E)
![NPU](https://img.shields.io/badge/NPU-QNN%20HTP-7B61FF)
![GPU](https://img.shields.io/badge/GPU-OpenGL%20ES%203.0%20·%20Adreno%20643-2E86DE)
![C++17](https://img.shields.io/badge/renderer-C%2B%2B17-00599C)
![Python](https://img.shields.io/badge/tracking%20·%20mapping-Python-3776AB)
![Course](https://img.shields.io/badge/KAIST-AIS405%20On--Device%20AI-004191)

| ↔ Lean left · right | ↕ Rise up · down | ⇅ Move closer · away |
|:---:|:---:|:---:|
| ![left-right](docs/media/window_left_right.gif) | ![up-down](docs/media/window_up_down.gif) | ![near-far](docs/media/window_near_far.gif) |
| see the sides of objects | look down from above | see more through the window |

[Idea](#-idea) · [At a glance](#-at-a-glance) · [Quick start](#-quick-start) · [Demo](#-demo) · [Pipeline](#-pipeline) · [How it works](#-how-it-works) · [Running](#-running) · [Board](#connecting-to-the-board) · [Status](#-status)

</div>

---

## 💡 Idea

The screen is rendered like a window that follows the viewer's eyes (Fishtank VR). A webcam finds the viewer's eye position, and the 3DGS scene behind the screen is drawn as it would be seen from that eye through the monitor. When the viewer moves their head, the picture changes the way a view through a window does.

- **Why on-device:** low latency, and the camera video never leaves the device (privacy).
- **Why 3DGS:** renders photorealistic scenes in real time.
- **The challenge:** eye tracking *and* 3DGS rendering on a single Rubik Pi 3 board.

Face tracking (NPU) and rendering (GPU) both run on one Rubik Pi 3, without a laptop: a portable touch monitor on the board's USB-C port is the window (picture and touch input over one cable), and a projector on its HDMI port shows the audience view. A mini-game, **"catch the cat"**, is played on it by touch.

> Team project for KAIST AIS405 (Introduction to On-Device AI) · Dongjae Kim, Rana Lim

## 📊 At a glance

| Unit | Role | Measured |
|---|---|---|
| **NPU** | Face-landmark NN inference (QNN HTP), every camera frame | **0.745 ms** per inference (CPU, 4 threads: 7.68 ms → **10.3× faster**) |
| **CPU** | Camera input, 3D eye position + Kalman (40 ms prediction), UDP link, off-axis frustum | Tracking at **30 fps**, about 6 ms per frame |
| **GPU** | Renders 100k Gaussians, OpenGL ES on Adreno 643 | **7.4 ms** per frame → **60 fps** at 1280×720 |
| **All together** | Tracking (NPU) + rendering (GPU) at once | Renderer **58.9 fps** (60.1 fps alone), peak **51 °C** |

| Map | |
|---|---|
| Capture | RealSense D455, 4 AprilTags (frame + metric scale), 300 frames → COLMAP SfM |
| Training | gsplat, 30k steps → 708k Gaussians → window crop 503k |
| Board map | Viewing-volume pruning to **100k** + fine-tune (3,000 steps): **23.32 → 24.00 dB**; SH truncated to degree 0 (≈0.4 dB lower) |
| Link test | Synthetic face → tracker → UDP → renderer: **1.5 · 1.1 · 2.8 mm** mean error (left-right · height · distance), 390 / 390 packets received |

## 🚀 Quick start

### A. Demo on the board (already set up, starts by itself)

The board holds the renderer, the maps, the face model and `calib.json`, and runs the demo at boot. Nothing has to be cloned, built or typed.

1. **Connect** the webcam (USB-A) and the projector or a monitor (HDMI) to the board.
   **Power** the board with its own USB-C charger (12 V PD is what Thundercomm asks for) and the touch monitor (BitM P158FT) with its own charger on its second USB-C port: powered by the board alone it resets the board.
2. **Wait** until the board has booted (about 30 s), *then* connect the touch monitor to the board's USB-C port. (Plugged in at boot, the monitor's touch panel often does not come up.)
3. **Play.** The window appears on the touch monitor and the audience view on HDMI. `PLAY GAME` in the lower right corner starts the mini-game; tap the screen to play, `EXIT GAME` ends it.

> [!NOTE]
> At boot the board waits up to 2 minutes for the monitor, its touch panel, the webcam and HDMI and reboots if one is missing (at most 5 times in a row; `renderer/README.md`, "Touch monitor on the board").

To work on the board, log in over Wi-Fi (see [Connecting to the board](#connecting-to-the-board)); `run_demo.sh` still starts any mode by hand:

```bash
cd ~/gs_window/renderer
sudo systemctl stop gs-window   # the demo started at boot
./run_demo.sh            # scripted eye path, no webcam needed (checks the picture)
./run_demo.sh track      # webcam + NPU face tracking + renderer (what the autostart runs)
sudo systemctl start gs-window
```

### B. Working on the code on a PC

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

> [!TIP]
> Then see [Running](#-running): the [link test without a camera](#testing-the-link-without-a-camera) is the fastest way to check that everything works.

## 🎬 Demo

The GIFs at the top show what the monitor shows while the eye moves (100k-Gaussian map, scripted eye path). Source videos: [left-right](docs/media/scene_100k_lr_h264.mp4) · [up-down](docs/media/scene_100k_vertical_h264.mp4) · [near-far](docs/media/scene_100k_fb_h264.mp4)

### 🐱 Mini-game: catch the cat

Hide-and-seek on the desk. The cat figure hides behind the cup, the box or the scarf, out of sight of where the viewer's eye is.

1. **Drag to move:** press and hold an object on the desk, then drag it away.
2. **Find the cat:** lean and look behind objects, then tap the cat → `SUCCESS!` and the time it took.

The cat sneaks to a new hiding place every few seconds and runs away as soon as it has been seen. The next tap starts a 3 s count and a new round. The audience view shows all of it live.

### 🗺️ 3DGS map & web viewer

<table>
<tr>
<td width="50%"><img src="docs/media/map_viewer.jpg" alt="3DGS map"><br><sub><b>3DGS map</b> (300k Gaussians, web viewer)</sub></td>
<td width="50%"><img src="docs/media/viewer_pose_demo.jpg" alt="Web viewer, viewer pose demo mode"><br><sub><b>Viewer pose demo</b>: eye, monitor and view frustum on the map</sub></td>
</tr>
</table>

**Web viewer** (`docs/viewer/`). The map in a browser: drag to orbit, switch between 300k / 100k / 50k Gaussians. Its "viewer pose demo" mode (the button labelled 체험자 시점 시연, or open the page with `#demo`) draws the eye, the monitor and the view frustum on the map, with the eye moved by a scripted path, sliders or the mouse. No board needed.

```bash
cd docs/viewer && python3 -m http.server 8000     # then open http://localhost:8000/ (or http://localhost:8000/#demo)
```

The page has to be served over HTTP as above; opening `index.html` by double-click does not load the scene files.

### 📽️ Audience view

The screen that everyone other than the viewer watches on a projector, drawn by the renderer itself on the board's HDMI output: the map seen from above at an angle while the camera slowly swings around it.

<table>
<tr>
<td width="62%"><img src="docs/media/audience_view_hdmi.jpg" alt="Audience view on HDMI"></td>
<td>

| Colour | Shows |
|---|---|
| 🟠 orange | viewer's eye |
| 🟡 yellow | the monitor |
| 🔵 blue | what the viewer can see |
| ⚪ grey | range the eye may move in |
| 🩷 pink | webcam |
| 🐱 cat | yellow hidden · red seen · green found |

The viewer's own picture is in the lower right corner.

</td>
</tr>
</table>

<details>
<summary>Earlier version: the audience view as a web page</summary>

`renderer/tools/audience/`, still started by `run_demo.sh` at `http://<board>:8080/`:

![Audience view in a browser](docs/media/audience_view.jpg)

</details>

### 🎯 Face-tracking link test

A synthetic face moves along a known path. **Left:** the picture drawn from the true eye position. **Middle:** the picture drawn from the tracked eye position. **Right:** their difference, amplified 4 times.

![Pictures from the true and the tracked eye position](docs/media/headtrack_true_vs_tracked.jpg)

![Known path and the eye position received by the renderer](docs/media/headtrack_eye_path.png)

## 🧭 Pipeline

**Webcam → eye detection → 3D eye position → off-axis frustum → 3DGS render → display**

```mermaid
flowchart TB
  subgraph PC["🖥️ A. Map building — desktop, once, offline"]
    direction LR
    A["📸 Capture<br>D455 + 4 AprilTags<br><i>capture/</i>"] --> B["SfM + metric frame<br>COLMAP<br><i>phaseB/</i>"]
    B --> B2["3DGS training<br>gsplat · 30k steps"]
    B2 --> B3["Crop · prune → 100k<br>+ fine-tune"]
    B3 --> C["Board export .gsw<br><i>renderer/pack.py</i>"]
  end

  PC == "only the map file is copied to the board" ==> BOARD

  subgraph BOARD["⚡ B. Real time — Rubik Pi 3, every frame"]
    direction LR
    D["📷 USB webcam"] --> E["Face landmarks<br><b>NPU</b> · QNN HTP<br><i>headtrack/tracker.py</i>"]
    E --> F["3D eye + Kalman<br>40 ms prediction<br><b>CPU</b> · <i>geometry.py</i>"]
    F -- "UDP<br>{t, eye, valid}" --> G["Off-axis 3DGS render<br><b>GPU</b> · OpenGL ES<br><i>renderer/</i>"]
    G --> H["🪟 USB-C touch monitor<br>= the window"]
    H -. "touch" .-> G
    G --> I["📽️ HDMI projector<br>= audience view"]
  end

  classDef step fill:#f6f8fa,stroke:#8c959f,color:#1f2328;
  classDef npu fill:#ede7ff,stroke:#7B61FF,stroke-width:2px,color:#1f2328;
  classDef cpu fill:#e8f5e9,stroke:#43a047,stroke-width:2px,color:#1f2328;
  classDef gpu fill:#e3f0fc,stroke:#2E86DE,stroke-width:2px,color:#1f2328;
  classDef io fill:#fff8e1,stroke:#f0a500,color:#1f2328;
  class A,B,B2,B3,C step;
  class E npu;
  class F cpu;
  class G gpu;
  class D,H,I io;
  style PC fill:#ffffff00,stroke:#8c959f,stroke-dasharray:4 3
  style BOARD fill:#ffffff00,stroke:#8c959f,stroke-dasharray:4 3
```

## 🔧 How it works

<details open>
<summary><b>1. Building the map</b> (<code>capture/</code>, <code>phaseB/</code>)</summary>
<br>

The desk scene is recorded with a RealSense D455. Four AprilTags on the desk fix the coordinate frame and the real-world scale (metres). 3DGS is trained on that, the part seen through the window is cropped out, and the map is reduced to 300k, 100k and 50k Gaussians. Map frame: origin at the centre of tag ID0, +x right, +y away from the viewer, +z up.

Each Gaussian has a position $\mu$, a colour $c$ (spherical harmonics), an opacity $o$ and a covariance $\Sigma = R S S^\top R^\top$. Projected to the screen it becomes a 2D ellipse $\Sigma' = J W \Sigma W^\top J^\top$, and pixels are blended front to back: $C = \sum_i c_i \alpha_i \prod_{j<i} (1-\alpha_j)$.

**Fine-tune after pruning:** the remaining Gaussians are re-optimized on the training frames (count fixed, no densification, background frozen, 3,000 steps), which recovers the quality lost by pruning.

</details>

<details open>
<summary><b>2. Finding the eye position</b> (<code>headtrack/</code>)</summary>
<br>

A face landmark model (MediaPipe face landmark; on the board it runs on the NPU through LiteRT + QNN) locates the eyes in the webcam image. The distance to the eyes follows from the pixel distance between them, and the error caused by a turned head is corrected using the head rotation. A Kalman filter reduces jitter and predicts the position at the moment the frame will be shown (about 40 ms ahead). `headtrack/eye_sender.py` sends the result to the renderer.

</details>

<details open>
<summary><b>3. Drawing the window</b> (<code>renderer/</code>)</summary>
<br>

A 3DGS renderer written in C++17 and OpenGL ES 3.0. It draws the map with an asymmetric (**off-axis**) frustum whose apex is the eye and whose edges pass through the four corners of the monitor, so moving the eye to the right reveals more of the left side behind the window. On the board it outputs straight to the displays without a display server (EGL + GBM + KMS) and draws the 100k-Gaussian map at 1280×720 and 60 fps on the touch monitor, which leans back 15 degrees on its own stand (the map is packed for that screen pose, the virtual desk stays level). Touching the screen drags the objects of the map (cup, box, scarf, cat).

</details>

<details open>
<summary><b>4. Audience view</b> (<code>renderer/</code>, HDMI)</summary>
<br>

The same renderer draws the scene a second time, from a camera above the desk, on the second display (HDMI, 1920×1080). It does so while the window's picture waits for its vblank and only when something in the scene has moved, so the window keeps 60 fps.

</details>

<details open>
<summary><b>5. Mini-game "catch the cat"</b> (<code>renderer/src/game.*</code>, <code>cat_visibility.*</code>)</summary>
<br>

The cat hides behind the cup, the box or the scarf, out of sight of where the viewer's eye is: rays from the eye to the cat are followed through the map's Gaussians as the renderer blends them, and the place is checked against all of the cat's Gaussians. The player leans to look behind the objects or drags them away and taps the cat. The cat sneaks to another place every few seconds, and runs away 0.1 s after any part of it has come into view.

</details>

### What the two programs exchange

| | |
|---|---|
| **Screen frame** (shared by face tracking and the renderer) | origin = centre of the screen, +x right, +y up, +z from the screen towards the viewer |
| **Eye position** | UDP port 47800, one JSON object per frame: `{"t": time, "eye": [x, y, z], "valid": true}` (metres, midpoint between the two eyes) |
| **Face lost** | the sender reports `valid: false` and the renderer keeps the last picture |

## 📁 Folders

| Folder | Contents |
|---|---|
| `capture/` | D455 capture tools, printable AprilTags |
| `phaseB/` | Python code that builds the map: SfM (`sfm.py`), frame alignment (`align.py`), training (`train.py`), cropping and reduction (`make_regions.py`, `variants.py`), export (`export.py`, `export_web.py`) |
| `renderer/` | Renderer sources (`src/`), shaders, scene file conversion (`pack.py`), cross-build setup for the board (`cross/`), launcher and audience view (`tools/`) |
| `headtrack/` | Face tracking code and the link to the renderer (`eye_sender.py`). Setup and calibration are described in `headtrack/README.md` (Korean) |
| `out/<session>/` | Map description (`scene_meta.json`) and the web viewer page |
| `docs/viewer/` | Web viewer of the map (`index.html` + scene files), see [Demo](#-demo) |
| `docs/media/` | Images and videos used in this document |
| `tools/` | Helper scripts such as the board's serial console |

Map files (`ply/*.ply`) and scene files for the renderer (`gsw/*.gsw`) are on the separate `maps` branch so that `main` stays small (see [Quick start](#-quick-start)). Face models (`*.tflite`, `*.task`) are not in the repository; `headtrack/README.md` says where to download them. The cross-build docker image is built from `renderer/cross/Dockerfile`.

## ▶️ Running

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

<details>
<summary>Board setup details (audience server, touch monitor, autostart, <code>track</code> mode)</summary>
<br>

`run_demo.sh` also starts the web audience view server and prints its address. `~/gs_window/audience/` on the board must hold the two files from `renderer/tools/audience/`, `scene_meta.json` and `scene_*_sh0.bin` (written by `phaseB/export_web.py`).

The board's setup for the touch monitor is `~/gs_window/renderer/setup.env` (from `renderer/tools/setup_p158ft.env`: scene folder `p158ft/` packed for the tilted screen, screen size, scene scale 0.65, the range the eye may move in, `WINDOW=dp`). With a second display connected the renderer draws the audience view there (`audience:` in `device_profile.yaml`). The autostart is `renderer/tools/autostart.sh` + `gs-window.service` (installed; the board's desktop `weston-autostart` is disabled). Details: `renderer/README.md`, "Touch monitor on the board".

`track` mode needs the `.py` files from `headtrack/`, the face model and `calib.json` in `~/headtrack/` on the board. The screen size in `calib.json` has to match the real monitor; for the Logitech C270 on top of the touch monitor it holds `dfov_deg: 55` (the webcam's field of view; a wrong one makes every distance and the parallax wrong). The focal length can be calibrated more precisely (`headtrack/README.md`, section 6).

</details>

### Mini-game

The `PLAY GAME` button on the screen (or `GAME=1 ./run_demo.sh track`, or `s` in `touch_view.py`) turns the scene into hide-and-seek; see [Catch the cat](#-mini-game-catch-the-cat). Details: `renderer/README.md`, "Mini-game".

<details>
<summary><b>Moving the Rubik Pi box by touch</b> (laptop screen + HDMI capture dongle)</summary>
<br>

A laptop with a touchscreen can be the window: the board's HDMI goes into a USB capture dongle on the laptop, `headtrack/touch_view.py` shows that picture full screen, and every tap / drag goes back to the renderer, which drags the Rubik Pi box along the desk. The box moves only when the finger moves; moving the head while holding it does not move it. Details: `renderer/README.md`, "Object move".

```bash
./run_demo.sh track                                 # board (touch input is on unless TOUCH=0)
```

```powershell
python touch_view.py --list                         # laptop: which capture number is the dongle
python touch_view.py --capture 1                    # full screen; r = put the box back, q = quit
```

`renderer/device_profile.yaml` (`screen.width_m`, `height_m`) and `headtrack/calib.json` must hold the laptop's display size (15.6" 16:9 = 0.3454 x 0.1943 m), and the webcam sits on the laptop's top edge.

Without a capture card the picture can go over the network instead (adds roughly 30-50 ms of delay; `renderer/README.md`, "Network picture"):

```bash
OUTPUT=stream CAMERA=2 ./run_demo.sh track            # board: no display needed, port 47803
```

```powershell
python touch_view.py --stream 172.20.60.18          # laptop: picture from the board, touches back to it
```

</details>

### Testing the link without a camera

```bash
# terminal 1: renderer (Linux PC, built as described below)
./renderer/build/gs_window_renderer --scene gsw/scene_100k_sh0.gsw --shader-dir renderer/shaders \
    --profile renderer/device_profile.yaml --eye-source udp
# terminal 2: synthetic face moving along a known path
python3 headtrack/eye_sender.py --synth --duration 20
```

The picture in the renderer window moves left-right, near-far and up-down, and the sender prints a summary with the number of datagrams sent. The synthetic mode needs only `numpy` and `opencv`, no face model and no `calib.json`.

### Building

<details>
<summary><b>Renderer for the board</b> (docker cross-build)</summary>
<br>

```bash
docker build -t gswin-cross:22.04 renderer/cross      # once
cd renderer
docker run --rm -u $(id -u):$(id -g) -v "$PWD":/src -w /src gswin-cross:22.04 bash -c \
  'cmake -S . -B build_arm64 -DCMAKE_TOOLCHAIN_FILE=/src/cross/toolchain-aarch64.cmake -DCMAKE_BUILD_TYPE=Release && cmake --build build_arm64 -j 8'
```

The result is `renderer/build_arm64/gs_window_renderer`. In Windows PowerShell drop `-u $(id -u):$(id -g)` and write `-v "${PWD}:/src"` (not tried on Windows).

</details>

<details>
<summary><b>Renderer on a PC</b> (Linux)</summary>
<br>

Needs `cmake`, a C++17 compiler, `libsdl2-dev` and `libgles-dev`.

```bash
cmake -S renderer -B renderer/build -DCMAKE_BUILD_TYPE=Release && cmake --build renderer/build -j 8
```

Options are described in `renderer/README.md`.

</details>

<details>
<summary><b>Converting a map into a scene file for the board</b></summary>
<br>

```bash
python renderer/pack.py --ply ply/scene_100k_sh0.ply --meta out/2026-11-13_classroom/scene_meta.json \
    --profile renderer/device_profile.yaml --out gsw/scene_100k_sh0.gsw
```

</details>

<details>
<summary><b>Rebuilding the map from scratch</b></summary>
<br>

Needs Linux with an NVIDIA GPU. Install the packages listed in `requirements-phaseB.lock.txt` into a Python 3.12 virtual environment (torch 2.7.0+cu128, gsplat 1.5.3, pycolmap 4.2.1). The paths in `env.sh` are those of the original desktop and have to be adapted.

</details>

## Connecting to the board

- About 30 seconds after power-on the board joins a Wi-Fi network it knows (saved with `nmcli`, e.g. a laptop's mobile hotspot, which it prefers); if there is none, it opens its own hotspot `gswin-board` (board address 10.42.0.1). A PC logs in with `ssh ubuntu@<board address>` and the board's password; adding the PC's SSH public key to `~/.ssh/authorized_keys` on the board removes the password prompt.
- While the hotspot is on, neither the board nor a PC connected to it has internet over that Wi-Fi. For internet on the board, switch it to a known network with `nmcli con up <name>`; the hotspot comes back after a reboot.
- The debug UART (CH343, 115200) is read with `tools/board_serial.sh`.

> [!WARNING]
> **Troubleshooting**
> - `drmModeSetCrtc: Permission denied`: something else holds the display, either the demo started at boot (`sudo systemctl stop gs-window`) or a desktop session (`systemctl --user stop weston-autostart.service`).
> - Board boots into emergency mode: run `udevadm trigger --action=change /dev/sda2; systemctl default` on the console.

## ✅ Status

- [x] The whole demo runs on the board without a laptop (2026-12-01): face tracking from the webcam on the NPU (30 fps, about 6 ms per frame), the window on the touch monitor at 60 fps with touch input, the audience view on HDMI, the mini-game, all started at boot.
- [x] The demo monitor is a BitM P158FT (15.6", 344 × 194 mm) leaning back 15 degrees on its stand; the scenes in `p158ft/` on the board are packed for that pose (`renderer/tools/tilt_window.py`).
- [ ] The board's own charger should give 12 V (USB-C PD).
- [ ] The webcam's focal length is taken from its datasheet (55 degrees), not calibrated.

---

<div align="center">
<sub>KAIST AIS405 Introduction to On-Device AI · Final Project · 2026</sub>
</div>
