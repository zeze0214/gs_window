# gs_window renderer (Phase C)

Off-axis "window" renderer for a 3D Gaussian Splatting map: the monitor shows the map as if the
screen were a window, the image follows the tracked eye position.

Status: **stage C1 (desktop minimal renderer), review findings applied**. Target device: Rubik Pi 3 (QCS6490 / Adreno 643),
1280x720 full screen, >= 30 fps with 100k-300k Gaussians (C2/C3, not done yet).
All window / screen / eye-volume numbers are **provisional (TBD)**; nothing is hard-coded, everything
comes from `scene_meta.json` (through the packed file) and `device_profile.yaml`. The shipped profile
carries no screen numbers of its own (`screen.*: null`), so `scene_meta.json` is the single source.

```
renderer/
  pack.py                PLY + scene_meta.json + device_profile.yaml -> scene.gsw
  device_profile.yaml    per-device settings (TBD values)
  CMakeLists.txt
  src/                   C++17 renderer (OpenGL ES 3.0)
    main.cpp             options, offscreen / interactive / benchmark loops
    scene.*              .gsw loader
    profile.*            YAML-subset reader for device_profile.yaml
    platform.h           thin platform interface (window, GL context, input, swap)
    platform_sdl.cpp     SDL2 implementation (the only file that includes SDL)
    splat_renderer.*     instanced-quad splatting, test-only per-frame sort
    eye_input.*          eye message, mock / fixed / UDP sources, safety stage (principle 10)
    stats.*              CPU / GPU timing, CSV, JSON-lines and UDP export
    hud.*, font8x16.h    on-screen HUD (bitmap font)
    gl_util.*, png_writer.*
  shaders/               GLSL ES 3.00 (splat.vert/.frag, hud.vert/.frag) - WebGL2 compatible
  tools/
    compare_gsplat.py    C1 check against gsplat (5 eye positions, tilted-window check, sort comparison, attribution)
    send_eye_udp.py      test sender for the proposed eye transport
    gen_font.py          regenerates src/font8x16.h
  out/                   generated files: scene_full.gsw, scene_100k_sh0.gsw, c1_compare*/ (reports, images);
                         review_*/ are the reviewers' scratch directories
```

## Design (binding principles from PHASE_B_REVISION3.md, section C)

1. Instanced quads, hardware rasterisation, back-to-front alpha blending. No compute / geometry shaders.
2. OpenGL ES 3.0 API only (`<GLES3/gl3.h>`), shaders in GLSL ES 3.00, no extension needed for
   correctness (GPU timer queries are used only if `EXT_disjoint_timer_query` is present).
   No float render targets in any shipping path.
3. Screen frame: origin = screen centre, +x right, +y up, +z towards the viewer, metres.
   Scene at z < 0 (the map may also have Gaussians at z > 0, in front of the glass), eye at z > 0.
4. Off-axis projection: the view rotation is always the identity. Per frame only the eye changes:
   `focal_px = eye.z * (pixels / metre)`, principal point = foot of the eye on the screen.
5. No run-time sorting: the depth order (screen-frame z) does not depend on the eye, so `pack.py`
   sorts once and the renderer draws in file order.
6. The projection clamp for off-screen Gaussians uses the real asymmetric frustum edges.
7. SH coefficients stay in the map frame; the view direction is rotated into the map frame.
   Degree 0 is the C1 default, degree 1 is implemented behind `--sh-degree 1`.
8. (C4) virtual objects: opaque meshes first with depth write, then Gaussians with depth test on / write off.
9. (C4) moving objects: per-object rigid transforms as a uniform array, asynchronous re-sort.
10. Eye safety: smooth stop at `eye_volume_max`, hold the last value while the input is invalid.

## Build

Dependencies: CMake >= 3.16, a C++17 compiler, SDL2 (`libsdl2-dev`), OpenGL ES 3 headers and
`libGLESv2` (`libgles-dev`). No other library is used (PNG writer, YAML reader and font are built in).

```bash
cd renderer
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/gs_window_renderer --selftest        # CPU-side self tests (no window); prints three expected "error: setting" lines
./build/gs_window_renderer --print-gl        # GL_RENDERER / GL_VERSION / extensions (hidden window)
```

## Pack (PLY -> .gsw)

```bash
cd <project> && source env.sh      # python with numpy, plyfile, pyyaml
python renderer/pack.py \
    --ply  out/<session>/early/scene_full.ply \
    --meta out/<session>/early/scene_meta.json \
    --profile renderer/device_profile.yaml \
    --out  renderer/out/scene_full.gsw
python renderer/pack.py --inspect renderer/out/scene_full.gsw
```

**Re-pack whenever the screen pose changes.** Positions, the 3D covariance and the sort order
are baked in the screen frame, so the file is only valid for one `window.map_from_screen`
(`window_anchor`: centre, right, up - i.e. where the screen sits in the map and how it is tilted).
If the screen tilt or the window anchor changes, or a new map is delivered, run `pack.py` again.
Changing only the physical screen size, the resolution or the eye volume does not change the
Gaussian data, but they are stored in the header, so re-packing is still the simplest way to keep
everything consistent (the device profile can override screen size / resolution at run time).

Screen size and resolution come from `scene_meta.json` `window.screen` unless the device profile
sets `screen.width_m / height_m / resolution_px` (measured values of a real device; they then win at
pack time and at run time, with a warning when they differ from `scene_meta.json`).

`pack.py` checks its input and stops with a one-line error (exit code 2) instead of writing a file
the renderer cannot use safely:

* PLY: all INRIA properties present, at least one Gaussian, `f_rest` count a multiple of 3;
  Gaussians with a non-finite position / scale / rotation / opacity / SH value (or a zero quaternion)
  are rejected - `--drop-nonfinite` removes them instead and reports how many.
* screen size and resolution must be positive.
* `eye_volume_max.screen_frame` must exist and be usable (finite, min < max, z min > 0), because the
  eye soft stop (principle 10) depends on it. `--allow-no-eye-volume` packs a scene without it; the
  renderer then prints a warning and shows "EYE LIMIT OFF" on the HUD.
* It warns when Gaussians lie in front of the screen plane (screen z > 0); they are rendered
  correctly, but principle 3 expects the scene at z < 0, so check `window_anchor` if it is not intended.

The delivered lighter maps (`out/<session>/scene_100k_sh0.ply`, `scene_100k_sh1.ply`,
`scene_300k_sh0.ply`, ...) use the same frame and the same `scene_meta.json`; pack them the same way.
The `*_sh0` files (fine-tuned with SH degree 0) are the ones meant for an SH-degree-0 renderer. An SH-0 render of `scene_full.ply` (trained with SH degree 3) is colour-shifted
by construction; that is expected and identical in gsplat.

## Run

```bash
# Offscreen (hidden window + FBO + glReadPixels, RGBA8) - used by all automated checks
./build/gs_window_renderer --scene out/scene_full.gsw --offscreen --eye 0 0.175 0.45 --out frame.png
./build/gs_window_renderer --scene out/scene_full.gsw --batch eyes.txt      # lines: "x y z out.png"

# Interactive (windowed by default on the desktop profile; --fullscreen for the board)
./build/gs_window_renderer --scene out/scene_full.gsw
./build/gs_window_renderer --scene out/scene_full.gsw --trajectory lr --csv frames.csv
./build/gs_window_renderer --scene out/scene_full.gsw --fullscreen               # renders at screen.resolution_px
./build/gs_window_renderer --scene out/scene_full.gsw --fullscreen --fullscreen-mode-switch
#   keys: arrows / WASD = eye x,y   Q / E or mouse wheel = eye z   left-drag = eye x,y
#         1 / 2 / 3 = scripted left-right / forward-back / vertical-rise   0 = manual   R = reset
#         Space = pause   V = toggle "valid" (tracking loss)   H = HUD   Esc = quit

# Benchmark without showing a window (N frames into an FBO, glFinish per frame, JSON summary)
./build/gs_window_renderer --scene out/scene_full.gsw --bench 300
./build/gs_window_renderer --scene out/scene_full.gsw --bench 300 --extent 2.2360679775 --size 960 540
# The same eye path through the real display path (swap, vsync, scaling blit) - use this for C3:
./build/gs_window_renderer --scene out/scene_full.gsw --fullscreen --trajectory bench --frames 300 --no-hud --csv c3.csv

# Automated run of the interactive loop without mapping a window
./build/gs_window_renderer --scene out/scene_full.gsw --hidden --trajectory rise --frames 120 \
    --screenshot hud.png --csv frames.csv --stats-jsonl frames.jsonl
```

**Fullscreen resolution.** Fullscreen always renders at `screen.resolution_px` (1280x720 for the
target). If the display's current mode is different (for example a 1080p monitor), the frame is
rendered into an FBO of that size and scaled to the display with one blit, and a warning says so
(the HUD shows it too). `--fullscreen-mode-switch` (`display.fullscreen_mode_switch: true`) instead
asks the display for the mode closest to `screen.resolution_px`, which gives 1:1 scan-out without
the blit; if the display does not offer that mode the renderer falls back to scaling. The summary
JSON reports both `size` (render) and `drawable`. Windowed mode renders 1:1 at the window size.
`render.render_resolution_px` / `--size` overrides the render size in every mode.

**Benchmark path.** `--bench N` and `--trajectory bench` use a frame-indexed eye path: left-right,
forward-back (the z sweep, where fill changes most) and vertical-rise, one third of the frames
each. The eye of frame *i* does not depend on the frame rate, so runs on different devices or with
different settings average exactly the same views. One cycle is N frames (`--bench N` or
`--frames N`), otherwise `mock.bench_cycle_frames`.

`--help` lists every option. Any profile value can be overridden with `--set key=value`
(for example `--set render.alpha_max=1.0`). Precedence: command line > `device_profile.yaml` >
`.gsw` header > built-in default. Input is validated: numbers must be finite numbers, a malformed
`--batch` line stops the run before anything is rendered (the message names the line), an unknown
`--set` key or a malformed setting value is an error, and an unknown key in the profile file gives
a warning. The shader directory and the profile default to the source tree
(`--shader-dir`, `--profile` override them, e.g. after copying the binary to the board).

Test-only options: `--sort z|dist` (per-frame CPU sort), `--diag-float-target` (RGBA16F blending,
needs a colour-buffer-float extension, diagnostic only), `--target rgb10_a2` (10-bit fixed-point FBO,
ES 3.0 core, experimental), `--no-eye-safety`, `--no-focus` (X11 window that never takes focus).

## Coordinate conventions

| frame | definition |
|---|---|
| map ("tag") | metres; origin = AprilTag ID0 centre; +x right (ID0 -> ID1); +y away from the viewer into the scene; +z up |
| screen | metres; origin = screen centre; +x right; +y up; +z towards the viewer. `p_map = map_from_screen * p_screen` (4x4 from `scene_meta.json`, stored in the header) |
| pixel | x right; the shader works with y up (GL window coordinates); images on disk have the top row first |

Projection of a Gaussian centre `p` (screen frame) for the eye `e` (screen frame), render size `W x H`,
physical screen `w x h` metres:

```
t      = p - e                  depth = -t.z        (> 0 in front of the eye plane)
focal  = e.z * (W / w, H / h)                       [px]
pp     = (W / 2, H / 2) + e.xy * (W / w, H / h)     principal point [px, y up]
pixel  = pp + focal * t.xy / depth
J      = [ fx/depth  0         fx * rx / depth ]    rx, ry = t.xy / depth clamped to the
         [ 0         fy/depth  fy * ry / depth ]    real frustum: [-(pp/focal + m*tan), (WH - pp)/focal + m*tan]
Sigma2 = J * Sigma3_screen * J^T + 0.3 * I          (m = 0.3, tan = 0.5 * WH / focal, as in gsplat)
alpha  = min(0.999, opacity * exp(-0.5 * d^T Sigma2^-1 d)),   fragments with alpha < 1/255 are discarded
colour = max(0, 0.5 + C0 * sh0 [+ degree-1 terms with the direction in the map frame])
blend  = premultiplied "over", back to front (glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA)), no gamma
```

The quad of a Gaussian is the oriented rectangle of half-size `extent * sqrt(eigenvalue)` along the
eigenvectors of `Sigma2` (`render.quad_extent_sigma`, default sqrt(8)). With
`render.opacity_aware_extent: true` (default) the half-size is `min(extent, sqrt(2 ln(opacity * 255)))`:
outside that radius alpha is below 1/255 and the fragment would be discarded anyway, so no coverage
is lost and fill is saved. The image is not bit-identical to the full quad, though: the interpolated
quad coordinates change slightly, which flips rounding in a few pixels (reviewer measurement: up to
3 levels in about 1 % of RGBA8 pixels, 70-73 dB).

## File format `.gsw` (version 1, little-endian)

`pack.py` writes it, `src/scene.cpp` reads it, `pack.read_gsw()` reads it back in Python.

Header, 256 bytes:

| offset | type | field |
|---|---|---|
| 0 | char[8] | magic `GSWINDOW` |
| 8 | u32 | version = 1 |
| 12 | u32 | header_bytes = 256 (offset of the section table) |
| 16 | u32 | section_count |
| 20 | u32 | section_entry_bytes = 64 |
| 24 | u64 | count (number of Gaussians) |
| 32 | u32 | flags (below) |
| 36 | u32 | sh_degree stored in the file (0 or 1) |
| 40 | f32[2] | screen width, height [m] |
| 48 | u32[2] | nominal resolution [px] |
| 56 | f32[16] | map_from_screen, row-major 4x4 |
| 120 | f32[6] | eye_volume_max: min xyz, max xyz (screen frame, m) |
| 144 | f32[6] | eye_volume_seated: min xyz, max xyz |
| 168 | f32[6] | bounding box of the Gaussian centres: min xyz, max xyz (screen frame) |
| 192 | u8[64] | reserved (0) |

Flags: bit 0 sorted back-to-front (ascending screen z), bit 1 opacity activated (sigmoid applied),
bit 2 positions / covariance in the screen frame, bit 3 SH in the map frame, bit 4 the PLY had an
`object_id` property, bit 5 eye_volume_max valid, bit 6 eye_volume_seated valid.

Section table: `section_count` entries of 64 bytes, directly after the header:

| offset | type | field |
|---|---|---|
| 0 | char[4] | id (`POS `, `COV `, `OPAC`, `SH0 `, `SH1 `, `OBJ `, `META`) |
| 4 | u32 | dtype: 0 = f32, 1 = f16, 2 = u8, 3 = u16, 4 = u32 |
| 8 | u32 | components per Gaussian |
| 12 | u32 | section flags (0) |
| 16 | u64 | byte offset of the payload from the start of the file (16-byte aligned) |
| 24 | u64 | payload size in bytes |
| 32 | f32[4] | scale per component |
| 48 | f32[4] | bias per component; decoded value = stored * scale[c] + bias[c] (c = 0 if components > 4) |

Sections (struct-of-arrays, every array in the same back-to-front order):

| id | components | content |
|---|---|---|
| `POS ` | 3 | centre in the screen frame [m] |
| `COV ` | 6 | 3D covariance in the screen frame [m^2]: xx, xy, xz, yy, yz, zz |
| `OPAC` | 1 | opacity, sigmoid applied |
| `SH0 ` | 3 | SH degree-0 coefficients (f_dc R, G, B), map frame; colour = 0.5 + C0 * sh0 |
| `SH1 ` | 9 | optional, present if sh_degree >= 1: coefficient 1 (RGB), 2 (RGB), 3 (RGB), map frame, INRIA order (basis -C1*y, +C1*z, -C1*x) |
| `OBJ ` | 1 (u16) | object id per Gaussian (optional PLY property `object_id`; all 0 for now) |
| `META` | - (u8) | UTF-8 JSON with provenance (source PLY, meta status, pack time); informative |

Forward compatibility: a loader skips unknown section ids; header and section entries carry their
own sizes, so fields can be appended. The planned fp16 variant (C5) only changes `dtype` /
`scale` / `bias` of existing sections (for example `POS ` as u16 normalised over the bounding box,
the rest as f16); the loader already decodes f16 / u16 / u8 payloads to fp32. Higher SH degrees would
be additional sections (`SH2 `, ...). Today `pack.py` writes fp32 only.

Sort key: float32 screen-frame z of the centre, ascending (farthest from the viewer first), stable.

## Device profile

`device_profile.yaml` (every value is marked TBD): physical screen size and resolution (`null` =
taken from `scene_meta.json` `window.screen`; fill in only values measured on a real device), pack settings, render settings (quad extent, SH degree, clamp
margin, sort mode, render resolution), display (fullscreen, vsync, HUD), eye input, mock and stats
settings. It is read by `pack.py` (PyYAML) and by the renderer (a YAML-subset reader: nested maps,
scalars and `[a, b, c]` lists only).

## Eye input

Message (fixed): `{ t, eye: [x, y, z], valid }` - `eye` in the screen frame, metres; `t` in seconds.
In the code this is `gsw::EyeSample`; every source implements `gsw::EyeSource::poll()`.

* `mock` (default): keyboard / mouse and three scripted trajectories that sweep `eye_volume_max`
  (`left-right`, `forward-back`, `vertical-rise`); `V` toggles `valid` to simulate tracking loss.
* Safety stage (`gsw::EyeSafety`, principle 10): every axis is passed through a smooth saturation
  (identity inside the volume, tanh knee of width `eye.soft_stop_margin_m` in front of each face,
  never crosses the face); an invalid, non-finite or missing sample holds the last position;
  `eye.timeout_s` without a valid sample drops the `tracking` flag; `eye.min_z_m` is a hard floor.
  The start / fallback position (`eye.default`, `--eye`) passes through the same limits.
  If the scene file has no usable `eye_volume_max` (only possible with `pack.py --allow-no-eye-volume`
  or a damaged header), the soft stop cannot work: the renderer prints a warning at start-up and the
  HUD shows `EYE LIMIT OFF`.
  Offscreen mode (`--offscreen --eye`) deliberately bypasses this stage so that test positions are exact.

### Eye input transport - PROPOSAL (needs confirmation, off by default)

* UDP, one datagram per sample, sent to the renderer (default bind `127.0.0.1:47800`).
* Payload: UTF-8 JSON, one object, for example
  `{"t": 1731480000.123, "eye": [0.012, 0.118, 0.452], "valid": true}`
* Accepted encoding: any valid JSON object (any whitespace, any key order, extra keys and nested
  values are ignored; only top-level keys count). `valid` is required (`true` / `false`, or a number).
  `eye` must be an array of exactly three numbers when `valid` is true; with `valid: false` it may be
  `null` or missing, and the message is an invalid sample (the renderer holds the last position and
  drops the tracking flag at once). `t` is optional. Anything else is counted as a bad datagram and
  ignored (`bad=` on the HUD).
* Semantics: the newest datagram wins (the renderer drains the socket once per frame), no reply,
  no ordering guarantee needed; `t` is the sender's clock (suggested: Unix time in seconds). The
  renderer does not use `t` for anything yet; it is logged as `eye_t` (CSV column, JSON field) for
  the sample the rendered eye position came from, so latency can be analysed later.
* Enable with `--eye-source udp` (or `eye.source: udp`); test sender: `tools/send_eye_udp.py`.
* Alternative if JSON parsing cost or datagram size matters on the board: a packed little-endian
  struct `<4s H H d 3f B` (magic "GSWE", version, flags, t, eye, valid) on the same port.

## Object move (touch drag)

Objects of the map can be dragged along the desk by touching the screen: `interact.objects`, default
`[6, 4, 5, 10]` = Rubik Pi box, green scarf, coffee cup, black cat figure (2026-11-13 map). Built for the
setup where a laptop with a touchscreen is the window: `headtrack/touch_view.py` shows the board's
picture full screen (network stream or HDMI capture card) and sends the taps to the renderer.

* Enable with `--touch` (or `interact.touch: true`); `run_demo.sh` does this unless `TOUCH=0`, bound to
  all interfaces. Settings: `interact.*` in `device_profile.yaml`.
* Message: UDP port 47802, one JSON object per datagram:
  `{"touch": "down" | "move" | "up", "uv": [u, v]}` (u, v in [0, 1] of the picture, origin top-left)
  or `{"touch": "reset"}` or `{"touch": "game"}` (mini-game on / off, below). Every datagram is used, in arrival order. `bad=` on the HUD counts rejects.
* Picking: the tap becomes a ray from the current eye through that point of the screen (screen size
  from the profile, so it must be the laptop's display size). Of the objects whose box (1..99 % bounds of
  their Gaussians, grown by `interact.pick_margin_m`) the ray hits, the nearest is held and brightened
  (the cat stands behind the box: move the box first). `r` in `touch_view.py` puts all objects back.
* Dragging ("option B"): the object moves by how far the finger moved, measured on a horizontal plane
  (map up) at the height where the ray entered the box, both rays from the current eye. Moving the
  head while holding the object does not move it. It stays inside the map's bounding box and behind
  the screen plane; one message moves it at most 15 cm. Held with no message for
  `interact.hold_timeout_s` (1 s) = released (`touch_view.py` re-sends while the finger is down).
* Drawing: every Gaussian carries its object id (attribute 8); the vertex shader adds that object's offset
  (`u_obj_move[id]`, one row per id) to its centre (a translation leaves the covariance unchanged). When a
  moved object's depth changes, its Gaussians are merged back into the back-to-front order at their new
  depth (stable sort of the moved ones + merge with the untouched rest).
* What the capture never saw, and how it is hidden when an object is moved away:
  * the desk right under an object, trained to the object's colour: unlabelled Gaussians within
    `interact.adopt_margin_m` (15 mm) of it and `interact.adopt_below_m` (20 mm) under it move with it;
  * the space behind it, filled by training with a few big blurred Gaussians (a bright smudge): the
    ones larger than `interact.filler_min_sigma_m` (8 mm) in the `interact.filler_depth_m` (25 cm)
    behind it fade out over the first 3 cm of moving it (`interact.hide_fillers`);
  * a hole in a repeating background (`interact.fill_copy_labels`, the keyboard): along x, 1 cm bins
    under the object with less than half the background's median density are filled with a copy of the
    background a whole number of `interact.fill_copy_pitch_m` (19.05 mm = one key) to the side, so the
    keys line up; the copies fade in and the thin original fades out as the object moves away. The cup
    leaves a 7 cm hole; it is filled from 5 keys to the right.
  With nothing moved the picture is unchanged (checked: max pixel difference 0). Known limits: copied
  keys are copies, not the real keys; the desk under an object stays a darker patch; sides the capture
  never saw look thin; objects pass through each other.
* Offscreen checks: `--move-object DX DY DZ` draws the object moved (screen frame, metres).

## Mini-game: find the cat (hide-and-seek)

A game on top of the object move (`src/game.h` = the rules, `src/cat_visibility.h` = what the viewer can see of
the cat; neither uses GL). The cat figure (`game.cat_object`, 10) hides behind another object and sneaks from
one hiding place to the next; the player leans to look behind the objects or drags them away, and taps the cat.

* Start: `--game` (`game.enabled: true`, `GAME=1 ./run_demo.sh ...`) or `s` in `touch_view.py`
  (`{"touch": "game"}` = game on / off; on a desktop build the key is `g`, because `s` moves the mock eye).
  Needs `--touch`.
* One round: `TAP TO START` -> the picture goes black and counts 3, 2, 1 (`game.countdown_s`) while the other
  objects go back to their places and the cat is hidden -> the clock runs (`CATCH THE CAT 4.2 s` at the top) ->
  a tap on the cat shows `SUCCESS!` and the time it took (and the best time so far), with a blinking frame
  around the cat -> the next tap starts the count again.
* A tap finds the cat only with a free line of sight: the finger's ray (from the current eye) has to reach the
  cat's box (grown by `interact.pick_margin_m`) before the box of any other movable object. A tap on the box
  the cat sits behind picks up the box, as without the game. Seeing the cat is not enough: it has to be
  tapped. During a game the cat itself cannot be dragged, and `r` (reset) puts the other objects back but
  leaves the cat where it is.
* The cat sneaks around during the round (main loop, `CatRun`):
  * by itself every `game.move_every_s` (7 s, 30 % more or less);
  * when it has been seen: a bit of it in view for `game.flee_after_s` (0.1 s) without a tap
    (`faceVisible` / `outlineVisible`: every second frame, rays from the current eye through the screen
    rectangle to 6 points on its head and to its outline points, objects where they have been dragged to; 2 of
    either free = in view), or an object dragged into it (`pushedByObject`).
  It then runs (`game.run_speed_m_s`, 0.5 m/s, in little hops, in a straight line) to another place that
  the viewer cannot see from where they are at that moment: behind the objects still in place first, every
  second try also behind the ones that have been moved (never behind the one being dragged). If no place is
  fully hidden from this eye (a high eye, low objects) it runs to the best covered one behind an object (at
  least half of its outline covered) and stays there for 2 s. It can be tapped on the way. `0` switches either
  off. This search is limited to 90 ms (on the board a few dozen places per object, in random order).
* Where the cat hides (`CatVisibility::findHidingPlace`): out of sight of the viewer's eye at that moment. Rays
  from the eye to points on the cat's outline (per cell of a 4 x 5 grid over it, its Gaussian nearest to the
  viewer: ear tips, sides, legs; 17 in the 2026-11-13 map) are followed through the map's Gaussians, blended as the renderer does:
  it draws back to front by the screen z of the centres, so what covers the cat is every Gaussian whose centre
  is nearer to the viewer than the cat's front, with the opacity it has where the ray passes it. A place counts
  only if every ray is blocked (less than 15 % of the light gets through), also from 3 cm to the left, to the
  right and higher, so a small head move does not give it away. A place that passes is then checked against
  all of the cat's solid Gaussians (245, thinned out; none may get more than half the light through), and
  after every hide the log says how many of them show from the eye (`game: check (hidden): 0 of 245 ...`).
  Checked on the laptop (tilted P158FT scene, eye moving, 36 rounds): none showed.
  * Candidates: around each movable object, from the middle of its box to 12 cm behind it and up to 4 cm beyond
    its sides (steps of 1.2 x 0.6 cm), plus `game.spots`. Boxes only say where to look. Whether the cat fits is
    measured from the map: the space it would take up (its footprint, from 1.5 cm above the desk to the top of
    its head) must hold no more than a few solid Gaussians, and it must not be under an object (the scarf is a
    hollow shell in the map: "inside the scarf" is not behind it). What hangs over its edge does not count (the
    rim of the cup's lid), nor does what the capture never saw (the back of the cup near the desk). It always
    stands on the desk. The list is built once at start-up (about 0.5 s). In each search the places right
    against the back of their object are tried first: they are the best hidden ones.
  * The scarf (object 4) is too low to cover the whole cat from a normal eye height (5-7 cm high, the cat 5 cm),
    and right behind it there are only 1-2 cm of desk before the keyboard. So the cat may press up to 3 cm into
    the scarf's back (`game.overlap_ok: [4]`, `game.overlap_m`: the scarf's own Gaussians do not count as taking
    up the space there; that part of the scarf is never seen from behind). Then it is fully hidden there too.
    `game.ears_ok` (empty by default) would instead let the ear tips show behind an object.
  * Never on or behind the keyboard (`game.keep_off`, object 2): the keyboard's front edge is measured per
    centimetre across it (it lies at an angle: an axis-aligned box would swallow the free strip of desk in front
    of it), and nothing of the cat may be at or behind that edge; a run in the middle of a round does not cross
    that area either. Measured in the 2026-11-13 map: 3-10 cm of free desk between the cup and the keyboard at
    the cat's height, 3.5-7 cm between the scarf and the keyboard.
  * Only behind the cup, the box or the scarf: a place is used only if dragging one of the movable objects
    away would show the cat's face. Where something that cannot be moved (the keyboard) hides the cat as
    well, it does not hide.
  * Which object: one of the movable objects (cup, box, scarf) is drawn first, each with the same chance, and
    the place is looked for behind it; the next one gets its turn only if the cat cannot hide behind the drawn
    one from where the eye is. A place counts as behind an object only if dragging that very object away would
    show the cat (a place beside the cup that the box covers belongs to the box). `game.spots` is used only when
    there is no movable object. About 70 % of the rounds ask for a place a lean reveals, if one is found.
  * The search runs once per round behind the black screen and stops after 150 ms (one long frame). The
    renderer prints what it chose (`game: cat hidden behind object 5 ... 36 of 36 rays blocked ...`).
    `GSW_GAME_DEBUG=1` in the environment prints every candidate and why it was dropped.
* Checked on the 100k map (board screen size, software rendering), everything in place, eye at the centre and
  24 cm above the desk, 40 rounds with random seeds: scarf 17, cup 13, box 10 (expected 13.3 each; in every
  round the object drawn first had a place, the search never had to move on to another one). All scarf places
  were of the "ear tips may show" kind, all others fully hidden. Every place was in front of the keyboard's
  edge and on the desk. In the picture of a scarf round nothing of the cat shows over the scarf. With the cup
  dragged away the cat stands on the desk in front of the keyboard. Places that a lean alone reveals are rare;
  most rounds need an object dragged away. The search took 111 ms on average, 156 ms at most (150 ms limit, one
  frame behind the black screen); the log line `game: looked behind 4: ear tips (243 of 348, 149 ms)` says per
  object how many places were tried. In the middle of a round (40 ms limit) the cup was never reached in time
  in 16 tries: the cat then ran behind the scarf or the box.
  Sneaking: left alone for 30 s it moved three times (15-22 cm, 0.5-0.7 s each); with the box dragged away it ran
  off 0.8 s later; no round ended without a tap, and a tap on the uncovered cat ended it.
* Use the 100k map or larger: in the 50k map the cat has too few Gaussians and its eyes are gone.
* Audience view: with `--audience-scene PATH` (run_demo.sh: `../audience/scene_live.bin`, whenever touch is on)
  the renderer writes the scene as it draws it, in the map frame and with the object id of every Gaussian
  (44-byte records: position, covariance, colour, id; the ids include the adopted desk Gaussians, fillers
  and copies). The audience page loads that file instead of the static map, and every frame record
  (`--stats-udp`) carries `objs` (`[id, dx, dy, dz, away, held]` per movable object, map frame), `cat`
  (centre and half size of the cat's box) and `game` (state, time, best, found, running, seen). The page
  moves and fades the Gaussians as the renderer does, in the third-person view and in the small "what the
  viewer sees" picture, re-sorts them when something moved, and during a game draws a frame around the cat:
  yellow while hidden, red with the sight line while the viewer can see its face, green when found (key `C`
  = frame on / off). Checked with the renderer in Docker and a headless browser: the box dragged away is
  drawn where it was dragged to and the cat behind it shows as seen. On the board the two files of
  `renderer/tools/audience/` have to be copied to `~/gs_window/audience/` again (`AUDIENCE=restart`).
* The game's text is drawn whether the diagnostic HUD is on or not, and it is part of the network picture.
  With the HUD on, one more line shows the game state. On exit the renderer prints how many cats were found
  and the best time.
* `--selftest` covers the rules (states, clock, double tap, a new spot every round) and the `game` message.

## Touch monitor on the board (no laptop)

A portable touch monitor on the board's USB-C port can be the window and the touch input at once (checked with
a BitM P158FT, 15.6", 344 x 194 mm: the board shows it as DRM connector `DP-1` with a 1280x720 mode, and its
touch panel as the input device "WingCool Inc. TouchScreen").

* Touch: `interact.touch_device: auto` (run_demo.sh sets it) reads the first touchscreen in `/dev/input` directly
  (Linux evdev, first finger only; `src/eye_input.cpp`). The user has to be in the group `input`
  (`sudo usermod -aG input ubuntu`). Taps over the network (`touch_view.py`) keep working next to it.
* Game on / off without a keyboard: the button `PLAY GAME` / `EXIT GAME` in the lower right corner of the picture
  (`game.button`).
* Which display is the window when two are connected: `WINDOW=dp|hdmi` for run_demo.sh (`GSW_CONNECTOR` for the
  renderer); by default the USB-C monitor if there is one, else HDMI.
* A screen that leans back (the monitor on its own stand): `tools/tilt_window.py` writes a `scene_meta.json` with
  the window turned about its bottom edge (`--tilt-deg 15`, or `--rise-over-run 15 4` = 15 cm up per 4 cm back),
  and `pack.py --meta` packs the scenes for it. The virtual desk stays level. The mini-game works in a level
  frame internally (`cat_visibility.h`), so the cat stays on the desk; checked at 15 degrees: 12 rounds, places
  behind the scarf, the cup and the box, no height error.
* Smaller screen: `render.scene_scale` (0.65 for this monitor) shows the whole map; the eye volume shrinks with
  it, so `tilt_window.py --eye-z-max 1.0` allows the eye up to 65 cm from the screen instead of 39 cm.
* One setup per monitor: a scene folder (`SCENE_DIR`, with its own `scene_meta.json`) and `setup.env` next to
  run_demo.sh (`tools/setup_p158ft.env` is the one for this monitor).
* Start at boot: `tools/autostart.sh` + `tools/gs-window.service` (enabled on the team's board, with the board's
  desktop `weston-autostart` disabled). First a boot check: the USB-C monitor (`dp`), its touch panel (`touch`), the
  webcam (`webcam`) and HDMI (`hdmi`) are waited for up to 120 s; if one is missing then, the board reboots, at most
  5 times in a row, then the demo runs with what there is (`WATCHDOG_REQUIRE`, `WATCHDOG_WAIT`,
  `WATCHDOG_MAX_REBOOTS` in setup.env; `~/gs_window/NO_REBOOT` switches the reboots off). Then `./run_demo.sh track`
  whenever a display is connected; it stops after three quick failures in a row, `~/gs_window/NO_AUTOSTART`
  switches it off. `power_log.sh` runs next to it (supply voltages in `~/gs_window/power.log`).
* Power: the monitor needs its own charger on its second USB-C port. Powered by the board alone it reset the board
  (the board's USB-C port gives 5 V 1.5 A; Thundercomm: no displays on the board's USB ports, the board itself wants
  a 12 V PD supply). With its own charger the monitor even powers the board through the cable.
* Plug the monitor in after the board has booted: plugged in at boot, its touch panel (a USB hub inside it) often
  does not come up. The renderer looks for the touch panel again every 2 s, so a late one is taken.
* Webcam (Logitech C270): `dfov_deg: 55` in the board's `headtrack/calib.json` (the default 87 made every distance
  about half the real one, and the parallax too strong). Clipped on top of a tilted monitor the tracker assumes the
  camera looks along the screen normal; if it looks level instead, set `pitch_up_deg` (-15 for a screen leaning back
  15 degrees) and `offset_front_mm`, or turn the webcam flush with the monitor.
* Audience view on HDMI (`audience:` in device_profile.yaml): with a second display connected the renderer draws a
  third-person view there itself (one process holds the display hardware, so a browser cannot show anything on the
  HDMI): the map seen from above at an angle, the camera swinging slowly around it, with the window, the player's
  eye and what it sees, the range the eye may move in, the webcam, the cat (yellow hidden, red seen, green found)
  and the player's picture in the corner; 1920x1080, the middle 80 % of it (for a projector). The scene is drawn
  only when something has moved and at most every 6 frames, while the window's picture waits for its vblank
  (`swapStart` / `swapFinish`): the window keeps 60 fps (median 16.7 ms; one late frame when the scene is redrawn).
  The camera's draw order is sorted again on another thread every 2 degrees it turns.
  `GSW_AUX_PNG=file` writes one picture of it (debugging from afar).

## Network picture (no display on the board)

`--stream PORT` (`run_demo.sh` with `OUTPUT=stream`, port 47803) renders without any display (headless
EGL context, FBO) and sends every frame to a viewer on another machine: `headtrack/touch_view.py
--stream <board>` shows it full screen on a laptop, which is then the window, and sends touches back.
No capture card is needed; the cost is delay.

* Per frame: the FBO (HUD included) is scaled down on the GPU by `stream.scale` (0.75: 960x540), read
  back with `glReadPixels` (rows left bottom-up, the encoder flips them), then a worker thread compresses
  it to JPEG with libturbojpeg (`libturbojpeg.so.0`, loaded with `dlopen`, so it is not a build
  dependency; Ubuntu package `libturbojpeg`) and sends it over TCP (`TCP_NODELAY`).
* Message (little-endian): `"GSW2"`, u32 JPEG bytes, u16 width, u16 height, u32 frame number, u32 age_us
  (frame start, when the eye position was taken, to sending), u32 encode_us, then the JPEG. The board
  listens on `stream.bind:stream.port`; one viewer at a time, a new connection replaces the old one.
  Only the newest frame is kept, so a slow link drops frames instead of building a queue. Nothing is
  read back while no viewer is connected. `touch_view.py` also reads the older 16-byte `"GSWF"` header.
* There is no vsync without a display, so the loop is paced to `stream.fps` (60). `stream.quality` = JPEG
  quality (80). The HUD line `stream` shows the viewer, frames sent / dropped, size, encode and send time
  and the frame's age when sent; `touch_view.py` prints the delay split into board, transfer, decode and
  show time every 2 s.
* Measured on the Rubik Pi 3 over Wi-Fi (2026-11-25, bench path, q80; three alternating runs each), from
  frame start to decoded on the laptop:
  * 1280x720 at 30 fps (the old default): 26-29 fps, 102 KB/frame, JPEG 17 ms, median 53-62 ms;
  * 960x540 at 60 fps (`stream.scale` 0.75, the default): 40-48 fps, 64 KB/frame, JPEG 10 ms, median
    39-47 ms. The renderer also starts a new frame twice as often, so a new eye position or touch waits
    less before it is drawn.
  Wi-Fi transfer (10-28 ms per frame) varies most; a cable or an HDMI display removes it.
* `screen.width_m` / `height_m` must be the laptop's display size, and the webcam sits on the laptop lid
  (still plugged into the board).

## Instrumentation

* Per frame: `frame_ms` (CPU wall time of the whole frame), `cpu_ms` (input + sort + GL submission),
  `sort_ms`, `swap_ms` (vsync wait), `gpu_ms` (timer query; -1 if `EXT_disjoint_timer_query` is
  missing, the query was disjoint, or the 32-bit result is saturated), `fps`, eye (used / raw),
  `eye_t` (sender time stamp of the eye sample used, -1 = none), tracking and limit flags.
* `--csv file` writes one row per frame; the summary JSON printed at exit has mean / median / p95.
  The summary never uses the GPU time of frame 0 and skips the first frame(s) as warm-up; report
  the median next to the mean.
* HUD: `display.hud`, `--hud` / `--no-hud`, key `H`.
* Export for a future third-person audience view: `--stats-jsonl file|-` (JSON lines) or
  `--stats-udp host:port` (one JSON datagram per frame; same PROPOSAL status as the eye transport).
  Each record carries `eye` (screen frame), `eye_map` (map frame), `eye_t`, `tracking`, `limited`, timing.
  Live sinks (UDP, JSON lines on stdout) are written in the frame they belong to and are never held
  back by the GPU timer: their `gpu_ms` is the newest finished measurement and `gpu_frame` says
  which frame it belongs to. File sinks (CSV, JSON-lines file) keep one row per frame with that
  frame's own GPU time (`gpu_frame` = `frame`), so their rows can leave a few frames late.

## Verification (C1)

```bash
cd <project> && source env.sh
python renderer/tools/compare_gsplat.py \
    --ply out/<session>/early/scene_full.ply --meta out/<session>/early/scene_meta.json
# -> renderer/out/c1_compare/report.md, report.json, *_vs_gsplat.png, tilt_*_vs_gsplat.png, *_fixed_vs_{z,dist}.png
python renderer/tools/compare_gsplat.py --ply out/<session>/scene_100k_sh1.ply --meta out/<session>/scene_meta.json \
    --sh-degree 1 --no-diagnostics --out renderer/out/c1_compare_100k_sh1
```

The gsplat side evaluates the colours itself from the SH coefficients (`gslib.render(..., sh_degree=0|1)`),
so the shader's SH formula is checked against gsplat's implementation. The script also runs a
tilted-window check: the same PLY packed with a synthetic window yawed 17, tilted 23 and rolled 6 degrees,
compared at three eye positions with SH degree 1 when the PLY has it (the delivered `map_from_screen`
is an axis permutation and would not catch a mistake in the rotation code).

Measured numbers are kept in the local experiment log (not part of the repository).

For the board (C2/C3): render the same five eye positions with `--batch` on the board, copy the PNGs
back and compare them with the desktop `*_gsplat.png` references (PSNR and signed mean). The 8-bit
blending residual is driver-specific, so the desktop numbers do not carry over to Adreno.

## Platform notes for the board (C2, not done yet)

* Only `src/platform_sdl.cpp` depends on SDL2. If SDL2 cannot create an ES 3.0 context on the
  board (Wayland / KMSDRM), implement `gsw::Platform` with GLFW or raw EGL + GBM/KMS.
* If no native ES 3.x context is available at all, the shaders run unchanged in WebGL2; the
  instancing, blending and (optional) RGB10_A2 target used here are all WebGL2 core features.
* The fragment shader uses `highp`; whether `mediump` is enough on Adreno is a C3 measurement.
* The window is requested without alpha bits and presented frames are cleared to alpha 1, so a
  compositor or KMS plane that honours alpha cannot show the image translucent.
* `--print-gl`, `--bench` and `--offscreen` create a hidden SDL window, so they need a working
  window system on the board.
* `--fullscreen-mode-switch` was only run on a display that offers a single mode (it fell back to
  scaling); the real mode switch has to be tried on the board's HDMI output.
* For the C3 table use `--fullscreen --trajectory bench --frames N --no-hud` (real swap path) and add a
  quality column: the reviewers measured about 40 dB for a sqrt(5) quad against 53 dB for sqrt(8)
  (float target, against the uncut image).
