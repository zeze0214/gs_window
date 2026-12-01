// gs_window_renderer - off-axis "window" renderer for 3D Gaussian Splatting maps.
// Stage C1: desktop minimal renderer (OpenGL ES 3.0, instanced quads, fixed offline sort).
#include <GLES3/gl3.h>

#include <execinfo.h>
#include <signal.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "eye_input.h"
#include "frame_stream.h"
#include "cat_visibility.h"
#include "game.h"
#include "gl_util.h"
#include "hud.h"
#include "object_drag.h"
#include "platform.h"
#include "png_writer.h"
#include "profile.h"
#include "scene.h"
#include "splat_renderer.h"
#include "stats.h"

#ifndef GSW_SOURCE_DIR
#define GSW_SOURCE_DIR "."
#endif

using namespace gsw;

namespace {

const char* kUsage = R"(gs_window_renderer - off-axis window renderer for 3DGS maps (stage C1)

  gs_window_renderer --scene scene.gsw [options]

General
  --scene PATH            packed scene (pack.py output)                           [required]
  --profile PATH          device profile (default: <source>/device_profile.yaml)
  --shader-dir PATH       GLSL directory (default: <source>/shaders)
  --set KEY=VALUE         override any profile value, e.g. --set render.alpha_max=1.0
  --extent S              quad half-extent in sigma       (render.quad_extent_sigma)
  --sort fixed|z|dist     fixed = offline order (default); z / dist = per-frame CPU sort (tests)
  --sh-degree N           0 (default) or 1
  --size W H              render resolution               (render.render_resolution_px)
  --target rgba8|rgb10_a2 blending target format          (render.target_format; rgb10_a2 = 10-bit
                          fixed point through an FBO, ES 3.0 core, experimental)
  --print-gl              print GL_VENDOR / RENDERER / VERSION / extensions and exit
  --selftest              run CPU-side self tests (eye safety, profile parser, ...) and exit

Offscreen (hidden window + FBO + glReadPixels; never shows a window)
  --offscreen --eye X Y Z --out frame.png     eye in the screen frame [m]
  --batch FILE            lines of "X Y Z out.png" (several frames in one process; blank lines and
                          lines starting with '#' are skipped, any other malformed line is an error)
  --out-alpha             keep the alpha channel in the PNG (default: RGB)
  --diag-float-target     DIAGNOSTIC: blend in an RGBA16F target (needs a colour-buffer-float
                          extension; isolates 8-bit blending quantisation; never the default)

Interactive (mock eye input: arrows/WASD = x/y, Q/E or wheel = z, left-drag = x/y,
             1/2/3 = left-right / forward-back / vertical-rise, 0 = manual, R = reset,
             Space = pause, V = toggle "valid", H = HUD, Esc = quit)
  --window W H            window size                      (display.window_px)
  --fullscreen | --windowed   fullscreen renders at screen.resolution_px; if the display mode differs
                          the image is scaled (FBO + blit) and a warning is printed
  --fullscreen-mode-switch    with --fullscreen: switch the display to the mode closest to
                          screen.resolution_px instead of scaling (display.fullscreen_mode_switch)
  --vsync | --no-vsync
  --hud | --no-hud
  --eye X Y Z             start position of the mock eye
  --eye-source mock|udp   udp is a PROPOSAL (see README.md), off by default
  --trajectory lr|fb|rise|bench   start with a scripted trajectory. bench = lr, fb, rise one after the
                          other, advanced by FRAME INDEX (same views at any frame rate); one cycle
                          takes --frames N frames if given, else mock.bench_cycle_frames
  --no-eye-safety         disable the principle-10 soft stop (tests only)
  --duration S | --frames N   stop automatically
  --hidden                run the interactive loop without mapping a window (automated tests)
  --no-focus              test aid (X11): unmanaged window that never takes the keyboard focus
  --screenshot PATH       save the last rendered frame as PNG
  --bench N               hidden benchmark: N frames of the bench trajectory (one full cycle) into an
                          FBO with glFinish, prints a summary. For the real display path use
                          --fullscreen --trajectory bench --frames N --no-hud instead.

Object move (drag an object of the map, e.g. the Rubik Pi box, by touching the screen)
  --touch                 take touch events on UDP (interact.touch_bind:interact.touch_port, default
                          127.0.0.1:47802) from headtrack/touch_view.py and drag object interact.object_id
                          (default 6 = rubik_pi_box_upright); the object moves only when the finger moves
  --move-object DX DY DZ  draw object interact.object_id moved by (DX, DY, DZ) m in the screen frame
                          (offscreen checks; clamped like a drag)       (interact.offset)
  --game                  start with the mini-game "find the cat" on (game.enabled; needs --touch). The cat
                          (game.cat_object) hides behind another object; lean to look behind it or drag
                          it away, then tap the cat (it sneaks to a new hiding place every few seconds and
                          when it has been seen): SUCCESS and the time it took. The next tap starts a
                          3 s count (game.countdown_s) and the cat hides again. touch_view.py s (desktop key g) =
                          game on / off.

Scene scale (the whole map on a smaller screen)
  --scene-scale K         show the map at K times its real size (render.scene_scale, default 1). K < 1 =
                          a miniature, e.g. 0.65 on a 34.5 cm wide laptop for a map made for a 53 cm screen.
                          Head tracking stays consistent; the allowed eye range shrinks by K in real metres.

Network picture (no display on the board: the frames go to headtrack/touch_view.py --stream on a laptop)
  --stream PORT           render without a display and send every frame as JPEG over TCP to the viewer
                          that connects to stream.bind:PORT (default bind 0.0.0.0)   (stream.port)
                          stream.quality = JPEG quality 1-100 (default 80), stream.fps = frame rate
                          limit (default 60), stream.scale = size of the sent picture relative to the
                          render size (default 0.75 = 960x540 from 1280x720: faster to compress and
                          send). Needs libturbojpeg.so.0 on the board.

Stats
  --csv PATH              per-frame CSV                    (stats.csv)
  --stats-jsonl PATH      per-frame JSON lines, "-" = stdout (stats.jsonl)
  --stats-udp HOST:PORT   per-frame JSON datagram (PROPOSAL) (stats.udp)
  --audience-scene PATH   write the scene as the renderer draws it (map frame, with the object id of every
                          Gaussian) for the audience view, which then shows dragged objects and the cat of
                          the mini-game where they are (stats.audience_scene; run_demo.sh: ../audience/
                          scene_live.bin). The moves themselves go out with --stats-udp.
)";

struct Job {
    float eye[3];
    std::string out;
};

struct Options {
    std::string scene, profile, shader_dir;
    std::vector<std::pair<std::string, std::string>> overrides;
    bool offscreen = false, out_alpha = false, diag_float = false, print_gl = false, selftest = false;
    bool have_eye = false, hidden = false, eye_safety = true, no_focus = false;
    float eye[3] = {0, 0, 0.5f};
    std::string out, batch, screenshot, trajectory;
    double duration = -1;
    long frames = -1;
    long bench = -1;
};

double nowSeconds() {
    using clock = std::chrono::steady_clock;
    static const clock::time_point t0 = clock::now();
    return std::chrono::duration<double>(clock::now() - t0).count();
}

bool fileExists(const std::string& p) {
    std::ifstream f(p);
    return static_cast<bool>(f);
}

// Whole-string, finite numbers only ("abc", "1x", "nan", "inf" are rejected).
bool parseDouble(const char* s, double& out) {
    if (!s || !*s) return false;
    char* end = nullptr;
    out = std::strtod(s, &end);
    return end != s && *end == 0 && std::isfinite(out);
}

bool parseLong(const char* s, long& out) {
    if (!s || !*s) return false;
    char* end = nullptr;
    out = std::strtol(s, &end, 10);
    return end != s && *end == 0;
}

// Keys the renderer or pack.py read. An unknown key in the profile is a warning (a newer profile may
// carry more); an unknown key given with --set is an error (most likely a typo).
bool knownKey(const std::string& k) {
    static const char* const kKeys[] = {
        "profile_version", "status",
        "screen.width_m", "screen.height_m", "screen.resolution_px",
        "pack.float_format", "pack.sh_degree_stored",
        "render.quad_extent_sigma", "render.opacity_aware_extent", "render.sh_degree", "render.cov_dilation_px2",
        "render.alpha_min", "render.alpha_max", "render.near_m", "render.far_m", "render.frustum_clamp_margin",
        "render.sort", "render.color_clamp_max", "render.scene_scale", "render.target_format", "render.render_resolution_px",
        "display.fullscreen", "display.fullscreen_mode_switch", "display.vsync", "display.hud", "display.window_px",
        "eye.source", "eye.default", "eye.soft_stop_margin_m", "eye.timeout_s", "eye.min_z_m", "eye.udp_bind",
        "eye.return_after_s", "eye.return_time_s", "eye.reacquire_s",
        "eye.udp_port", "eye.volume_max",
        "mock.trajectory_period_s", "mock.trajectory_overshoot", "mock.bench_cycle_frames", "mock.key_speed_m_s",
        "mock.mouse_m_per_px", "mock.wheel_m_per_step",
        "stats.csv", "stats.jsonl", "stats.udp", "stats.audience_scene",
        "interact.touch", "interact.touch_bind", "interact.touch_port", "interact.touch_device", "interact.object_id", "interact.pick_margin_m",
        "interact.highlight", "interact.hold_timeout_s", "interact.offset", "interact.adopt_nearby", "interact.objects",
        "interact.hide_fillers", "interact.filler_min_sigma_m", "interact.filler_depth_m", "interact.fill_copy",
        "interact.fill_copy_labels", "interact.fill_copy_pitch_m",
        "interact.adopt_margin_m", "interact.adopt_below_m",
        "game.enabled", "game.cat_object", "game.spots", "game.countdown_s", "game.seed", "game.move_every_s",
        "game.flee_after_s", "game.run_speed_m_s", "game.keep_off", "game.ears_ok", "game.overlap_ok", "game.overlap_m", "game.button",
        "audience.display", "audience.every_n_frames", "audience.mode_px", "audience.render_scale", "audience.top_height", "audience.top_span", "audience.top_center", "audience.redraw_frames", "audience.camera", "audience.orbit_elev_deg", "audience.orbit_swing_deg", "audience.orbit_period_s", "audience.area",
        "stream.port", "stream.bind", "stream.quality", "stream.fps", "stream.scale",
    };
    if (k.rfind("device.", 0) == 0) return true;   // free-form description of the device
    for (const char* key : kKeys)
        if (k == key) return true;
    return false;
}

bool parseArgs(int argc, char** argv, Options& o, std::string& err) {
    auto need = [&](int& i, int n) {
        if (i + n >= argc) {
            err = std::string("missing value for ") + argv[i];
            return false;
        }
        return true;
    };
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto set = [&](const char* key, const std::string& v) { o.overrides.emplace_back(key, v); };
        if (a == "--help" || a == "-h") {
            fputs(kUsage, stdout);
            exit(0);
        } else if (a == "--scene") { if (!need(i, 1)) return false; o.scene = argv[++i]; }
        else if (a == "--profile") { if (!need(i, 1)) return false; o.profile = argv[++i]; }
        else if (a == "--shader-dir") { if (!need(i, 1)) return false; o.shader_dir = argv[++i]; }
        else if (a == "--set") {
            if (!need(i, 1)) return false;
            const std::string kv = argv[++i];
            const size_t eq = kv.find('=');
            if (eq == std::string::npos) { err = "--set expects KEY=VALUE"; return false; }
            if (!knownKey(kv.substr(0, eq))) { err = "--set: unknown key '" + kv.substr(0, eq) + "'"; return false; }
            o.overrides.emplace_back(kv.substr(0, eq), kv.substr(eq + 1));
        }
        else if (a == "--extent") { if (!need(i, 1)) return false; set("render.quad_extent_sigma", argv[++i]); }
        else if (a == "--sort") { if (!need(i, 1)) return false; set("render.sort", argv[++i]); }
        else if (a == "--target") { if (!need(i, 1)) return false; set("render.target_format", argv[++i]); }
        else if (a == "--sh-degree") { if (!need(i, 1)) return false; set("render.sh_degree", argv[++i]); }
        else if (a == "--size") {
            if (!need(i, 2)) return false;
            set("render.render_resolution_px", std::string("[") + argv[i + 1] + ", " + argv[i + 2] + "]");
            i += 2;
        }
        else if (a == "--window") {
            if (!need(i, 2)) return false;
            set("display.window_px", std::string("[") + argv[i + 1] + ", " + argv[i + 2] + "]");
            i += 2;
        }
        else if (a == "--fullscreen") set("display.fullscreen", "true");
        else if (a == "--fullscreen-mode-switch") set("display.fullscreen_mode_switch", "true");
        else if (a == "--windowed") set("display.fullscreen", "false");
        else if (a == "--vsync") set("display.vsync", "true");
        else if (a == "--no-vsync") set("display.vsync", "false");
        else if (a == "--hud") set("display.hud", "true");
        else if (a == "--no-hud") set("display.hud", "false");
        else if (a == "--eye-source") { if (!need(i, 1)) return false; set("eye.source", argv[++i]); }
        else if (a == "--csv") { if (!need(i, 1)) return false; set("stats.csv", argv[++i]); }
        else if (a == "--stats-jsonl") { if (!need(i, 1)) return false; set("stats.jsonl", argv[++i]); }
        else if (a == "--stats-udp") { if (!need(i, 1)) return false; set("stats.udp", argv[++i]); }
        else if (a == "--audience-scene") { if (!need(i, 1)) return false; set("stats.audience_scene", argv[++i]); }
        else if (a == "--touch") set("interact.touch", "true");
        else if (a == "--game") set("game.enabled", "true");
        else if (a == "--scene-scale") { if (!need(i, 1)) return false; set("render.scene_scale", argv[++i]); }
        else if (a == "--stream") { if (!need(i, 1)) return false; set("stream.port", argv[++i]); }
        else if (a == "--move-object") {
            if (!need(i, 3)) return false;
            for (int k = 1; k <= 3; ++k) {
                double v = 0;
                if (!parseDouble(argv[i + k], v)) {
                    err = std::string("--move-object: '") + argv[i + k] + "' is not a finite number";
                    return false;
                }
            }
            set("interact.offset", std::string("[") + argv[i + 1] + ", " + argv[i + 2] + ", " + argv[i + 3] + "]");
            i += 3;
        }
        else if (a == "--offscreen") o.offscreen = true;
        else if (a == "--out-alpha") o.out_alpha = true;
        else if (a == "--diag-float-target") o.diag_float = true;
        else if (a == "--print-gl") o.print_gl = true;
        else if (a == "--selftest") o.selftest = true;
        else if (a == "--hidden") o.hidden = true;
        else if (a == "--no-focus") o.no_focus = true;
        else if (a == "--no-eye-safety") o.eye_safety = false;
        else if (a == "--eye") {
            if (!need(i, 3)) return false;
            for (int k = 0; k < 3; ++k) {
                double v = 0;
                if (!parseDouble(argv[++i], v)) {
                    err = std::string("--eye: '") + argv[i] + "' is not a finite number";
                    return false;
                }
                o.eye[k] = static_cast<float>(v);
            }
            o.have_eye = true;
        }
        else if (a == "--out") { if (!need(i, 1)) return false; o.out = argv[++i]; }
        else if (a == "--batch") { if (!need(i, 1)) return false; o.batch = argv[++i]; }
        else if (a == "--screenshot") { if (!need(i, 1)) return false; o.screenshot = argv[++i]; }
        else if (a == "--trajectory") { if (!need(i, 1)) return false; o.trajectory = argv[++i]; }
        else if (a == "--duration") {
            if (!need(i, 1)) return false;
            if (!parseDouble(argv[++i], o.duration) || o.duration <= 0) { err = "--duration expects a positive number of seconds"; return false; }
        }
        else if (a == "--frames") {
            if (!need(i, 1)) return false;
            if (!parseLong(argv[++i], o.frames) || o.frames <= 0) { err = "--frames expects a positive integer"; return false; }
        }
        else if (a == "--bench") {
            if (!need(i, 1)) return false;
            if (!parseLong(argv[++i], o.bench) || o.bench <= 0) { err = "--bench expects a positive integer"; return false; }
        }
        else {
            err = "unknown option " + a + " (see --help)";
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------- self test (CPU only)
int selfTest() {
    int fails = 0;
    auto check = [&](bool ok, const char* what) {
        if (!ok) {
            fprintf(stderr, "SELFTEST FAIL: %s\n", what);
            ++fails;
        }
    };
    // softClamp: identity inside, monotonic, bounded, C1 at the knee
    check(softClamp(0.1f, -0.25f, 0.25f, 0.03f) == 0.1f, "softClamp identity inside");
    float prev = -1e9f;
    bool mono = true, bounded = true;
    for (float x = -1.f; x <= 1.f; x += 0.001f) {
        const float y = softClamp(x, -0.25f, 0.25f, 0.03f);
        mono = mono && (y >= prev);
        bounded = bounded && (y >= -0.25f && y <= 0.25f);
        prev = y;
    }
    check(mono, "softClamp monotonic");
    check(bounded, "softClamp bounded by the volume");
    check(std::fabs(softClamp(5.f, -0.25f, 0.25f, 0.03f) - 0.25f) < 1e-5f, "softClamp saturates at the face");
    const float k = 0.22f, e = 1e-3f;
    const float slope = (softClamp(k + e, -0.25f, 0.25f, 0.03f) - softClamp(k, -0.25f, 0.25f, 0.03f)) / e;
    check(std::fabs(slope - 1.f) < 0.01f, "softClamp slope 1 at the knee");

    // EyeSafety: soft stop, hold while invalid, timeout
    EyeSafetyConfig cfg;
    cfg.volume.valid = true;
    const float lo[3] = {-0.25f, 0.f, 0.3f}, hi[3] = {0.25f, 0.35f, 0.6f};
    for (int i = 0; i < 3; ++i) {
        cfg.volume.lo[i] = lo[i];
        cfg.volume.hi[i] = hi[i];
    }
    cfg.default_eye[0] = 0;
    cfg.default_eye[1] = 0.1f;
    cfg.default_eye[2] = 0.45f;
    EyeSafety safety(cfg);
    check(!safety.update(nullptr, 0.0).tracking, "no tracking before the first sample");
    check(safety.state().eye[2] == 0.45f, "default eye before the first sample");
    EyeSample s;
    s.valid = true;
    s.eye[0] = 0.1f;
    s.eye[1] = 0.1f;
    s.eye[2] = 0.4f;
    const EyeState& st = safety.update(&s, 1.0);
    check(st.tracking && !st.limited && st.eye[0] == 0.1f, "valid sample inside passes unchanged");
    s.eye[0] = 0.9f;
    s.eye[2] = 0.01f;
    safety.update(&s, 1.1);
    check(st.limited && st.eye[0] <= 0.25f && st.eye[0] > 0.24f && st.eye[2] >= 0.3f, "sample outside is stopped at the face");
    const float held = st.eye[0];
    s.valid = false;
    s.eye[0] = -0.2f;
    safety.update(&s, 1.2);
    check(st.eye[0] == held && !st.tracking, "invalid sample holds the last value");
    safety.update(nullptr, 2.5);
    check(st.eye[0] == held && !st.tracking, "timeout: hold, tracking flag drops");
    s.valid = true;
    s.eye[0] = std::nanf("");
    safety.update(&s, 2.6);
    check(st.eye[0] == held, "NaN sample is ignored");

    // eye JSON (transport proposal)
    EyeSample j;
    check(parseEyeJson("{\"t\": 12.5, \"eye\": [0.01, -0.2, 0.45], \"valid\": true}", j) && j.valid && j.t == 12.5 &&
              std::fabs(j.eye[1] + 0.2f) < 1e-6f && std::fabs(j.eye[2] - 0.45f) < 1e-6f, "eye JSON parse");
    check(parseEyeJson("{\"valid\":false,\"eye\":[0,0,0.5],\"t\":1}", j) && !j.valid, "eye JSON valid=false");
    check(!parseEyeJson("{\"eye\":[0,0],\"valid\":true}", j), "eye JSON rejects short vectors");
    check(!parseEyeJson("{\"eye\":[0,0,0.5,1],\"valid\":true}", j), "eye JSON rejects long vectors");
    check(parseEyeJson("{\n \"t\": 3.5,\n \"eye\": [\n  0.12,\n  0.22,\n  0.52\n ],\n \"valid\": true\n}\n", j) && j.valid &&
              std::fabs(j.eye[0] - 0.12f) < 1e-6f && j.t == 3.5, "eye JSON with newlines / indentation");
    check(parseEyeJson("{\"meta\":{\"eye\":\"left\",\"valid\":false},\"eye\":[0.12,0.22,0.52],\"valid\":true}", j) && j.valid &&
              std::fabs(j.eye[2] - 0.52f) < 1e-6f && j.t == -1, "eye JSON uses top-level keys only, t optional");
    check(parseEyeJson("{\"t\":1,\"eye\":null,\"valid\":false}", j) && !j.valid, "eye JSON valid=false with eye=null is an invalid sample");
    check(parseEyeJson("{\"valid\":false}", j) && !j.valid, "eye JSON valid=false without eye");
    check(!parseEyeJson("{\"t\":1,\"eye\":null,\"valid\":true}", j), "eye JSON valid=true needs an eye");
    check(!parseEyeJson("{\"eye\":[0,0,0.5]}", j), "eye JSON needs valid");
    check(!parseEyeJson("{\"eye\":[0,0,0.5],\"valid\":true} x", j), "eye JSON rejects trailing garbage");
    check(!parseEyeJson("{\"eye\":[0,0,0.5],\"valid\":true", j), "eye JSON rejects a truncated object");
    check(!parseEyeJson("[0,0,0.5]", j), "eye JSON must be an object");
    check(parseEyeJson("{\"eye\":[NaN,0,0.5],\"valid\":1,\"s\":\"a\\\"b\",\"l\":[1,{\"k\":[]}]}", j) && j.valid && std::isnan(j.eye[0]),
          "eye JSON: NaN token, numeric valid, strings with escapes, nested values");

    // start / fallback eye goes through the limits; a degenerate volume switches the soft stop off
    {
        EyeSafetyConfig c2 = cfg;
        c2.default_eye[0] = 0.9f;
        c2.default_eye[1] = 0.9f;
        c2.default_eye[2] = 0.2f;
        EyeSafety s2(c2);
        const EyeState& d = s2.state();
        check(s2.clampActive() && d.limited && d.eye[0] <= 0.25f && d.eye[1] <= 0.35f && d.eye[2] >= 0.3f,
              "default eye outside eye_volume_max is stopped at the faces");
        EyeSafetyConfig c3 = cfg;
        std::swap(c3.volume.lo[0], c3.volume.hi[0]);
        EyeSafety s3(c3);
        check(!s3.clampActive(), "inverted eye volume: soft stop reported as off");
        EyeSample v;
        v.valid = true;
        v.t = 42.0;
        v.eye[0] = 0.1f;
        v.eye[1] = 0.1f;
        v.eye[2] = 0.4f;
        check(s3.update(&v, 0.0).eye[0] == 0.1f && s3.state().sample_t == 42.0, "inverted eye volume does not pin the eye; t is carried");
    }

    // face lost: hold, then glide back to the start view; face back: glide to it without a jump
    {
        EyeSafetyConfig c4 = cfg;
        c4.default_eye[0] = 0.f;
        c4.default_eye[1] = 0.1f;
        c4.default_eye[2] = 0.45f;
        c4.return_after_s = 1.0f;
        c4.return_time_s = 0.3f;
        c4.reacquire_s = 0.2f;
        EyeSafety s4(c4);
        EyeSample v;
        v.valid = true;
        v.eye[0] = 0.15f;
        v.eye[1] = 0.1f;
        v.eye[2] = 0.45f;
        double t = 0;
        for (int k = 0; k < 30; ++k, t += 0.033) s4.update(&v, t);   // 1 s: the start-up glide has settled
        EyeSample lost = v;
        lost.valid = false;
        s4.update(&lost, t);
        for (const double t_lost = t; t < t_lost + 0.9; t += 0.033) s4.update(nullptr, t);
        check(std::fabs(s4.state().eye[0] - 0.15f) < 1e-4f && !s4.state().returning, "face lost: holds the last position first");
        for (const double t_lost = t - 0.9; t < t_lost + 3.5; t += 0.033) s4.update(nullptr, t);
        check(s4.state().returning && std::fabs(s4.state().eye[0]) < 0.002f, "face lost for long: back at the start view");
        v.eye[0] = -0.1f;
        const float before = s4.state().eye[0];
        s4.update(&v, t);
        // one frame (33 ms) of a 0.2 s glide covers about 15 % of the 10 cm way, a jump would cover all of it
        check(std::fabs(s4.state().eye[0] - before) < 0.03f && !s4.state().returning, "face back: no jump");
        for (int k = 0; k < 40; ++k) s4.update(&v, t += 0.033);
        check(std::fabs(s4.state().eye[0] + 0.1f) < 0.002f, "face back: reaches the tracked position");
        EyeSafety s5(c4);   // the first face found eases in from the start view as well
        s5.update(nullptr, 0.0);
        v.eye[0] = 0.15f;
        s5.update(&v, 0.033);
        check(std::fabs(s5.state().eye[0]) < 0.03f, "first face found: no jump from the start view");
    }

    // strict number parsing (command line / batch)
    {
        double dv = 0;
        long lv = 0;
        check(parseDouble("-0.25", dv) && dv == -0.25 && !parseDouble("abc", dv) && !parseDouble("1x", dv) &&
                  !parseDouble("nan", dv) && !parseDouble("inf", dv) && !parseDouble("", dv), "parseDouble is strict");
        check(parseLong("300", lv) && lv == 300 && !parseLong("3.5", lv) && !parseLong("x", lv), "parseLong is strict");
        check(knownKey("render.quad_extent_sigma") && !knownKey("render.quad_extent_sgima") && knownKey("device.name"), "known keys");
    }

    // profile parser
    Profile p;
    std::string err;
    const char* yaml = "a: 1   # c\nscreen:\n  width_m: 0.531\n  resolution_px: [1280, 720]\n  nested:\n    deep: \"x # y\"\n"
                       "render:\n  sort: fixed\n  off: null\n  flag: true\nempty: \"\"\n";
    check(p.loadFromString(yaml, err), "profile parse");
    check(p.num("screen.width_m", 0) == 0.531 && p.list("screen.resolution_px").size() == 2 &&
              p.list("screen.resolution_px")[1] == 720, "profile numbers / lists");
    check(p.str("screen.nested.deep") == "x # y" && p.str("render.sort") == "fixed", "profile strings");
    check(!p.has("render.off") && p.boolean("render.flag", false) && !p.has("empty") && p.num("a", 0) == 1, "profile null / bool");
    check(p.malformed() == 0, "profile: no malformed value so far");
    {
        Profile q;
        q.set("x", "1.5abc");
        q.set("l", "[1, two]");
        q.set("b", "maybe");
        fprintf(stderr, "(selftest: the next three 'error: setting' lines are expected)\n");
        check(q.num("x", 7) == 7 && q.list("l").empty() && q.boolean("b", true) && q.malformed() == 3, "profile reports malformed values");
    }

    // trajectories stay inside the volume with overshoot 1
    MockConfig mc;
    mc.volume = cfg.volume;
    mc.start[1] = 0.1f;
    mc.start[2] = 0.45f;
    bool inside = true;
    for (Trajectory t : {Trajectory::kLeftRight, Trajectory::kForwardBack, Trajectory::kVerticalRise})
        for (double tt = 0; tt < 12; tt += 0.05) {
            float eye[3];
            trajectoryEye(t, mc, tt, eye);
            for (int i = 0; i < 3; ++i) inside = inside && eye[i] >= lo[i] - 1e-5f && eye[i] <= hi[i] + 1e-5f;
        }
    check(inside, "trajectories stay inside eye_volume_max");

    // mock source: keyboard / mouse / wheel / trajectory keys (synthetic input, no window)
    {
        MockEyeSource mock(mc);
        EyeSample ms;
        InputState in;
        mock.poll(0.0, ms);
        check(ms.valid && ms.eye[0] == 0.f && ms.eye[1] == 0.1f && ms.eye[2] == 0.45f, "mock starts at the start position");
        in.down[kKeyRight] = true;
        for (int i = 0; i < 10; ++i) mock.handleInput(in, 0.1);   // 1 s at 0.3 m/s
        in.down[kKeyRight] = false;
        in.down['w'] = true;
        mock.handleInput(in, 0.5);
        in.down['w'] = false;
        in.wheel = 2;   // two steps towards the screen
        mock.handleInput(in, 0.0);
        in.wheel = 0;
        in.mouse_left = true;
        in.mouse_dx = 100;
        in.mouse_dy = 50;
        mock.handleInput(in, 0.0);
        in.mouse_left = false;
        in.mouse_dx = in.mouse_dy = 0;
        mock.poll(1.0, ms);
        check(std::fabs(ms.eye[0] - 0.4f) < 1e-4f && std::fabs(ms.eye[1] - 0.2f) < 1e-4f && std::fabs(ms.eye[2] - 0.41f) < 1e-4f,
              "mock keyboard / wheel / mouse-drag motion");
        in.pressed = {'v'};
        mock.handleInput(in, 0.0);
        mock.poll(1.1, ms);
        check(!ms.valid, "mock 'V' toggles valid");
        in.pressed = {'v', '2'};
        mock.handleInput(in, 0.0);
        mock.poll(1.1 + 3.0, ms);   // half a period (6 s) after the start of forward-back: nearest point
        check(ms.valid && std::fabs(ms.eye[2] - 0.3f) < 1e-4f, "mock trajectory key starts forward-back");
        in.pressed = {'r'};
        mock.handleInput(in, 0.0);
        mock.poll(5.0, ms);
        check(ms.eye[0] == 0.f && ms.eye[2] == 0.45f, "mock 'R' resets");
    }

    // bench trajectory: advanced by frame index, independent of the clock
    {
        MockConfig bc = mc;
        bc.bench_cycle_frames = 30;
        MockEyeSource a(bc), b(bc);
        a.setTrajectory(Trajectory::kBench, 0.0);
        b.setTrajectory(Trajectory::kBench, 0.0);
        bool same = true, in_volume = true;
        float e0[3] = {0, 0, 0}, e10[3] = {0, 0, 0}, e15[3] = {0, 0, 0}, e20[3] = {0, 0, 0};
        for (int f = 0; f < 30; ++f) {
            EyeSample sa, sb;
            a.poll(f * 0.001, sa);          // 1000 fps clock
            b.poll(f * 0.0333 + 5.0, sb);   // 30 fps clock with an offset
            for (int i = 0; i < 3; ++i) {
                same = same && sa.eye[i] == sb.eye[i];
                in_volume = in_volume && sa.eye[i] >= lo[i] - 1e-5f && sa.eye[i] <= hi[i] + 1e-5f;
            }
            float* dst = f == 0 ? e0 : (f == 10 ? e10 : (f == 15 ? e15 : (f == 20 ? e20 : nullptr)));
            if (dst)
                for (int i = 0; i < 3; ++i) dst[i] = sa.eye[i];
        }
        check(same, "bench trajectory is identical for different clocks (frame-indexed)");
        check(in_volume, "bench trajectory stays inside eye_volume_max");
        check(std::fabs(e0[0]) < 1e-5f && std::fabs(e10[2] - 0.6f) < 1e-5f && std::fabs(e15[2] - 0.3f) < 1e-5f &&
                  std::fabs(e20[1] - 0.0f) < 1e-5f, "bench trajectory: lr, then forward-back (z sweep), then rise");
    }

    // stats recorder: live sinks get a frame at once, file sinks wait for the frame's own GPU time
    {
        struct TestSink final : StatsSink {
            std::vector<FrameStats>* rows;
            bool is_live;
            TestSink(std::vector<FrameStats>* r, bool l) : rows(r), is_live(l) {}
            void write(const FrameStats& s) override { rows->push_back(s); }
            bool live() const override { return is_live; }
        };
        std::vector<FrameStats> live_rows, file_rows;
        StatsRecorder rec;
        rec.addSink(std::make_unique<TestSink>(&live_rows, true));
        rec.addSink(std::make_unique<TestSink>(&file_rows, false));
        FrameStats f0, f1, f2;
        f0.frame = 0;
        f1.frame = 1;
        f2.frame = 2;
        f0.frame_ms = f1.frame_ms = f2.frame_ms = 10;
        rec.push(f0, true);
        rec.push(f1, true);
        check(live_rows.size() == 2 && file_rows.empty() && live_rows[1].gpu_frame == -1, "live sink is not held back by the GPU timer");
        rec.resolveGpu(0, 4294.0);   // a bogus first query
        rec.push(f2, true);
        check(live_rows.size() == 3 && live_rows[2].gpu_frame == 0 && file_rows.size() == 1 && file_rows[0].gpu_ms == 4294.0,
              "file sink row leaves with its own GPU time; live row carries the newest result");
        rec.resolveGpu(2, 3.0);      // arrives before frame 1's result
        rec.resolveGpu(1, 2.0);
        check(file_rows.size() == 3 && file_rows[1].gpu_ms == 2.0 && file_rows[2].gpu_ms == 3.0, "file sink rows stay in frame order");
        const StatsRecorder::Summary su = rec.summary(0);
        check(std::fabs(su.mean_gpu_ms - 2.5) < 1e-6, "summary never uses the GPU time of frame 0");
    }

    // touch message
    {
        TouchEvent te;
        check(parseTouchJson("{\"touch\": \"down\", \"uv\": [0.25, 0.75]}", te) && te.phase == TouchEvent::kDown &&
                  te.uv[0] == 0.25f && te.uv[1] == 0.75f, "touch JSON down");
        check(parseTouchJson("{\"t\":1,\"touch\":\"reset\"}", te) && te.phase == TouchEvent::kReset, "touch JSON reset without uv");
        check(parseTouchJson("{\"uv\":[1,0],\"x\":{\"touch\":\"up\"},\"touch\":\"up\"}", te) && te.phase == TouchEvent::kUp,
              "touch JSON: top-level keys only, any order");
        check(!parseTouchJson("{\"touch\":\"move\"}", te), "touch JSON move needs uv");
        check(!parseTouchJson("{\"touch\":\"tap\",\"uv\":[0,0]}", te), "touch JSON rejects unknown phases");
        check(!parseTouchJson("{\"touch\":\"move\",\"uv\":[NaN,0]}", te), "touch JSON rejects NaN");
        check(!parseTouchJson("{\"touch\":\"move\",\"uv\":[0.5,0.5,1]}", te), "touch JSON uv needs exactly two numbers");
        check(!parseTouchJson("{\"touch\":\"move\",\"uv\":[9,0.5]}", te), "touch JSON rejects uv far outside the picture");
        check(!parseTouchJson("{\"uv\":[0.5,0.5]}", te), "touch JSON needs touch");
        check(parseTouchJson("{\"touch\":\"game\"}", te) && te.phase == TouchEvent::kGame, "touch JSON game switch without uv");
    }

    // mini-game "find the cat": ready -> count -> seek -> found -> count -> ...
    {
        HideSeekConfig gc;
        gc.spots = {{0.1f, 0.f, 0.f}, {0.2f, 0.f, 0.f}, {0.3f, 0.f, 0.f}};
        gc.seed = 7;
        HideSeekGame g;
        g.init(gc);
        check(!g.active() && !g.onTap(true, 0.0), "game: off = taps are not used");
        g.setActive(true, 1.0);
        check(g.state() == HideSeekGame::kReady && !g.placed() && !g.catDraggable(), "game: on = ready, cat not hidden yet");
        check(!g.update(1.5) && g.state() == HideSeekGame::kReady, "game: ready waits for a tap");
        check(g.onTap(false, 2.0) && g.state() == HideSeekGame::kCountdown, "game: a tap starts the count");
        std::vector<std::string> big;
        std::string top;
        int digit = 0;
        bool big_top = false;
        g.lines(2.05, big, big_top, top, digit);
        check(digit == 3 && big.empty(), "game: the count starts at 3");
        check(!g.update(2.1) && !g.placed(), "game: the cat does not move before the curtain is closed");
        check(g.update(2.3) && g.placed() && g.curtain(2.3) == 1.f, "game: the cat hides behind the closed curtain");
        check(!g.update(2.4), "game: the cat hides once per count");
        check(g.onTap(true, 3.0) && g.state() == HideSeekGame::kCountdown, "game: taps during the count do nothing");
        g.lines(4.5, big, big_top, top, digit);
        check(digit == 1, "game: the count ends with 1");
        g.update(5.1);
        check(g.state() == HideSeekGame::kSeek && std::fabs(g.elapsed(5.1) - 0.1) < 1e-9, "game: the clock starts when the count ends");
        check(g.curtain(5.1) > 0.f && g.curtain(5.5) == 0.f, "game: the curtain opens");
        check(!g.onTap(false, 6.0) && g.state() == HideSeekGame::kSeek, "game: a tap that misses the cat is left to the drag");
        check(g.onTap(true, 9.25) && g.state() == HideSeekGame::kFound, "game: a tap on the cat finds it");
        check(std::fabs(g.lastTime() - 4.25) < 1e-9 && g.found() == 1 && g.catHighlight(9.3) > 0.f, "game: the time it took");
        g.lines(9.3, big, big_top, top, digit);
        check(big.size() >= 2 && big[0] == "SUCCESS!" && big[1] == "4.25 s" && big_top, "game: SUCCESS and the time are shown");
        check(g.onTap(true, 9.4) && g.state() == HideSeekGame::kFound, "game: a double tap does not skip the result");
        const int first = g.spot();
        check(g.onTap(false, 11.0) && g.state() == HideSeekGame::kCountdown, "game: the next tap starts a new count");
        check(g.spot() == first && g.update(11.3) && g.spot() != first, "game: the cat hides somewhere else");
        bool differs = true;
        for (int i = 0; i < 50; ++i) {   // never the same place twice in a row, always a valid place
            const int before = g.spot();
            const double t = 20.0 + 10.0 * i;
            g.update(t);                 // count over -> seek
            g.onTap(true, t + 1.0);      // found
            g.onTap(true, t + 3.0);      // again
            g.update(t + 3.5);           // hidden
            if (g.spot() == before || g.spot() < 0 || g.spot() > 2) differs = false;
        }
        check(differs, "game: 50 rounds, a new place every time");
        check(g.bestTime() > 0 && g.bestTime() <= g.lastTime() + 1e-9, "game: best time");
        g.setActive(false, 999.0);
        check(!g.active() && g.catDraggable() && !g.placed(), "game: off again");
    }

    // object drag ("option B": the object moves only when the finger moves)
    {
        Scene s;
        const float mfs[16] = {1, 0, 0, 0.361f, 0, 0, -1, -0.03f, 0, 1, 0, 0.1495f, 0, 0, 0, 1};   // the 2026-11-13 map
        std::copy(mfs, mfs + 16, s.map_from_screen);
        // a 10 x 8 x 4 cm box (object 6) on the desk 18..22 cm behind the screen, and some other object
        for (int i = 0; i < 11; ++i)
            for (int j = 0; j < 9; ++j)
                for (int k = 0; k < 5; ++k) {
                    const float p[3] = {-0.05f + 0.01f * i, -0.10f + 0.01f * j, -0.22f + 0.01f * k};
                    s.pos.insert(s.pos.end(), p, p + 3);
                    s.obj.push_back(6);
                    s.pos.insert(s.pos.end(), {p[0] + 0.3f, p[1], p[2] - 0.1f});
                    s.obj.push_back(1);
                }
        s.count = s.obj.size();
        s.flags = kFlagHasObjectIds;
        s.bbox.valid = true;
        const float blo[3] = {-0.5f, -0.12f, -0.6f}, bhi[3] = {0.5f, 0.2f, 0.f};
        for (int i = 0; i < 3; ++i) {
            s.bbox.lo[i] = blo[i];
            s.bbox.hi[i] = bhi[i];
        }
        const float sw = 0.3f, sh = 0.2f;
        auto project = [&](const float eye[3], const float q[3], float uv[2]) {   // scene point -> picture uv
            const float f = eye[2] / (eye[2] - q[2]);
            uv[0] = (eye[0] + (q[0] - eye[0]) * f) / sw + 0.5f;
            uv[1] = 0.5f - (eye[1] + (q[1] - eye[1]) * f) / sh;
        };
        auto ev = [](TouchEvent::Phase ph, const float uv[2]) {
            TouchEvent e;
            e.phase = ph;
            if (uv) {
                e.uv[0] = uv[0];
                e.uv[1] = uv[1];
            }
            return e;
        };
        auto near3 = [](const float* a, float x, float y, float z, float tol) {
            return std::fabs(a[0] - x) < tol && std::fabs(a[1] - y) < tol && std::fabs(a[2] - z) < tol;
        };
        ObjectDrag d;
        ObjectDragConfig dc;
        check(d.init(s, dc, err) && d.ready(), "drag: init finds object 6");
        check(std::fabs(d.restBounds().lo[0] + 0.05f) < 0.011f && std::fabs(d.restBounds().hi[2] + 0.18f) < 0.011f,
              "drag: object bounds");
        ObjectDragConfig bad = dc;
        bad.object_id = 9;
        ObjectDrag d9;
        check(!d9.init(s, bad, err), "drag: unknown object id is an error");

        float eye[3] = {0.f, 0.05f, 0.5f};
        const float far_uv[2] = {0.05f, 0.05f};
        d.handle(ev(TouchEvent::kDown, far_uv), eye, sw, sh, 0.0);
        check(!d.held(), "drag: a tap away from the object picks nothing");

        const float c[3] = {0.f, -0.06f, -0.2f};
        float uv0[2];
        project(eye, c, uv0);
        d.handle(ev(TouchEvent::kDown, uv0), eye, sw, sh, 0.1);
        check(d.held(), "drag: a tap on the object picks it up");
        // The drag plane is at the height where the ray entered the grown box.
        float dir0[3], t = 0;
        ObjectDrag::touchRay(eye, uv0, sw, sh, dir0);
        Box3 grown = d.restBounds();
        ObjectDrag::rayBox(eye, dir0, grown, dc.pick_margin_m, t);
        const float grab[3] = {eye[0] + t * dir0[0], eye[1] + t * dir0[1], eye[2] + t * dir0[2]};
        const float target[3] = {grab[0] + 0.05f, grab[1], grab[2] - 0.03f};
        float uv1[2];
        project(eye, target, uv1);
        d.handle(ev(TouchEvent::kMove, uv1), eye, sw, sh, 0.2);
        check(near3(d.offset(), 0.05f, 0.f, -0.03f, 1e-4f), "drag: the object follows the finger on the desk plane");

        // Head moves, finger stays: nothing moves (neither between events nor with a repeated event).
        const float before[3] = {d.offset()[0], d.offset()[1], d.offset()[2]};
        eye[0] = 0.12f;
        eye[1] = 0.1f;
        eye[2] = 0.42f;
        d.handle(ev(TouchEvent::kMove, uv1), eye, sw, sh, 0.3);
        check(near3(d.offset(), before[0], before[1], before[2], 1e-6f), "drag: moving the head does not move the object");
        // ... and a finger move after the head moved is measured with the NEW eye on the same desk plane.
        const float uv2[2] = {uv1[0] - 0.05f, uv1[1] + 0.02f};
        auto deskHit = [&](const float uv[2], float out[3]) {   // independent: ray from eye hits y = grab[1]
            float dir[3];
            ObjectDrag::touchRay(eye, uv, sw, sh, dir);
            const float tt = (grab[1] - eye[1]) / dir[1];
            for (int i = 0; i < 3; ++i) out[i] = eye[i] + tt * dir[i];
        };
        float h1[3], h2[3];
        deskHit(uv1, h1);
        deskHit(uv2, h2);
        d.handle(ev(TouchEvent::kMove, uv2), eye, sw, sh, 0.4);
        check(near3(d.offset(), before[0] + h2[0] - h1[0], 0.f, before[2] + h2[2] - h1[2], 1e-4f) && h2[0] < h1[0],
              "drag: after a head move, finger moves are measured from the new eye");

        d.handle(ev(TouchEvent::kUp, nullptr), eye, sw, sh, 0.5);
        const float rel[3] = {d.offset()[0], d.offset()[1], d.offset()[2]};
        d.handle(ev(TouchEvent::kMove, uv0), eye, sw, sh, 0.6);
        check(!d.held() && near3(d.offset(), rel[0], rel[1], rel[2], 1e-6f), "drag: after up, moves do nothing");

        // Lost "up": the hold times out.
        float uvh[2];
        const float ch[3] = {c[0] + rel[0], c[1], c[2] + rel[2]};
        project(eye, ch, uvh);
        d.handle(ev(TouchEvent::kDown, uvh), eye, sw, sh, 1.0);
        check(d.held(), "drag: the moved object is picked at its new place");
        d.update(1.5);
        check(d.held(), "drag: still held within the timeout");
        d.update(2.5);
        check(!d.held(), "drag: released after hold_timeout_s without events");

        // Limits: never in front of the glass, never outside the map's box.
        const float toward_viewer[3] = {0.f, 0.f, 1.f};
        d.setOffset(toward_viewer);
        check(c[2] + d.offset()[2] <= -0.02f - dc.glass_gap_m + 1e-4f, "drag: the object stays behind the screen");
        const float sideways[3] = {5.f, 0.f, 0.f};
        d.setOffset(sideways);
        check(c[0] + d.offset()[0] <= 0.5f - 0.05f + 1e-4f, "drag: the object stays inside the map");
        d.handle(ev(TouchEvent::kReset, nullptr), eye, sw, sh, 3.0);
        check(near3(d.offset(), 0, 0, 0, 1e-9f) && !d.held(), "drag: reset puts the object back");
    }

    printf("selftest: %s (%d failure%s)\n", fails ? "FAILED" : "ok", fails, fails == 1 ? "" : "s");
    return fails ? 1 : 0;
}

void mapFromScreen(const Scene& sc, const float e[3], float out[3]) {
    const float* m = sc.map_from_screen;
    for (int r = 0; r < 3; ++r) out[r] = m[4 * r] * e[0] + m[4 * r + 1] * e[1] + m[4 * r + 2] * e[2] + m[4 * r + 3];
}

// The scene as it is drawn, for the audience view (renderer/tools/audience): map frame, one 44-byte record per
// Gaussian, little endian: f32 x y z | f32 covariance xx xy xz yy yz zz | u8 r g b a | u16 object id | u16 0.
// The ids are the renderer's own (adopted desk Gaussians, fillers 100 + k, copies 200 + k), so the page can move
// and fade them exactly as the renderer does.
bool writeAudienceScene(const Scene& sc, const std::string& path) {
    const float* m = sc.map_from_screen;
    std::vector<uint8_t> out(static_cast<size_t>(sc.count) * 44);
    for (uint64_t i = 0; i < sc.count; ++i) {
        float rec[9];
        mapFromScreen(sc, &sc.pos[3 * i], rec);
        const float* c = &sc.cov[6 * i];
        const float S[3][3] = {{c[0], c[1], c[2]}, {c[1], c[3], c[4]}, {c[2], c[4], c[5]}};
        float RS[3][3], C[3][3];
        for (int r = 0; r < 3; ++r)
            for (int k = 0; k < 3; ++k) RS[r][k] = m[4 * r] * S[0][k] + m[4 * r + 1] * S[1][k] + m[4 * r + 2] * S[2][k];
        for (int r = 0; r < 3; ++r)
            for (int k = 0; k < 3; ++k) C[r][k] = RS[r][0] * m[4 * k] + RS[r][1] * m[4 * k + 1] + RS[r][2] * m[4 * k + 2];
        rec[3] = C[0][0];
        rec[4] = C[0][1];
        rec[5] = C[0][2];
        rec[6] = C[1][1];
        rec[7] = C[1][2];
        rec[8] = C[2][2];
        uint8_t* o = &out[static_cast<size_t>(i) * 44];
        std::memcpy(o, rec, 36);
        for (int k = 0; k < 3; ++k) {
            const float v = 0.5f + 0.28209479f * sc.sh0[3 * i + k];
            o[36 + k] = static_cast<uint8_t>(std::min(255.f, std::max(0.f, v * 255.f + 0.5f)));
        }
        o[39] = static_cast<uint8_t>(std::min(255.f, std::max(0.f, sc.opacity[i] * 255.f + 0.5f)));
        const uint16_t id = i < sc.obj.size() ? sc.obj[i] : 0;
        o[40] = static_cast<uint8_t>(id & 255);
        o[41] = static_cast<uint8_t>(id >> 8);
        o[42] = o[43] = 0;
    }
    const std::string tmp = path + ".tmp";   // the server must never read half a file
    FILE* f = fopen(tmp.c_str(), "wb");
    if (!f) return false;
    const bool ok = fwrite(out.data(), 1, out.size(), f) == out.size();
    if (fclose(f) != 0 || !ok) return false;
    return std::rename(tmp.c_str(), path.c_str()) == 0;
}

bool parseSort(const std::string& s, SortMode& m) {
    if (s == "fixed") m = SortMode::kFixed;
    else if (s == "z") m = SortMode::kZ;
    else if (s == "dist") m = SortMode::kDist;
    else return false;
    return true;
}

const char* sortName(SortMode m) { return m == SortMode::kFixed ? "fixed" : (m == SortMode::kZ ? "z" : "dist"); }

std::string fmt(const char* f, ...) {
    char b[512];
    va_list ap;
    va_start(ap, f);
    vsnprintf(b, sizeof(b), f, ap);
    va_end(ap);
    return b;
}

}  // namespace

// Crash diagnostics for devices without a debugger (the board): print a raw backtrace on SIGSEGV / SIGBUS / SIGABRT.
// Resolve the addresses on the build host with addr2line -e gs_window_renderer <offset>.
static void crashHandler(int sig) {
    void* frames[48];
    const int n = backtrace(frames, 48);
    const char msg[] = "\nfatal signal, backtrace:\n";
    if (write(2, msg, sizeof(msg) - 1) < 0) _exit(128 + sig);
    backtrace_symbols_fd(frames, n, 2);
    _exit(128 + sig);
}

int main(int argc, char** argv) {
    for (int sig : {SIGSEGV, SIGBUS, SIGABRT}) signal(sig, crashHandler);
    Options opt;
    std::string err;
    if (!parseArgs(argc, argv, opt, err)) {
        fprintf(stderr, "error: %s\n", err.c_str());
        return 2;
    }
    if (opt.selftest) return selfTest();

    // ------------------------------------------------------------ profile
    Profile prof;
    std::string profile_path = opt.profile.empty() ? std::string(GSW_SOURCE_DIR) + "/device_profile.yaml" : opt.profile;
    if (fileExists(profile_path)) {
        if (!prof.load(profile_path, err)) {
            fprintf(stderr, "error: device profile %s: %s\n", profile_path.c_str(), err.c_str());
            return 2;
        }
    } else if (!opt.profile.empty()) {
        fprintf(stderr, "error: cannot open device profile %s\n", profile_path.c_str());
        return 2;
    } else {
        fprintf(stderr, "warning: no device profile found (%s); using the .gsw header and built-in defaults\n",
                profile_path.c_str());
        profile_path = "(none)";
    }
    for (const std::string& k : prof.keys())
        if (!knownKey(k)) fprintf(stderr, "warning: device profile key '%s' is not used by the renderer (typo?)\n", k.c_str());
    for (const auto& kv : opt.overrides) prof.set(kv.first, kv.second);
    // Malformed values (reported by the Profile accessors) are errors, checked at a few points below.
    auto configBad = [&]() { return prof.malformed() > 0; };
    // A list setting must have exactly n entries when it is set.
    auto listN = [&](const char* key, size_t n, std::vector<double>& out) {
        out = prof.list(key);
        if (prof.has(key) && out.size() != n && !configBad()) {
            fprintf(stderr, "error: setting %s needs exactly %zu numbers\n", key, n);
            return false;
        }
        return out.size() == n;
    };

    std::string shader_dir = opt.shader_dir.empty() ? std::string(GSW_SOURCE_DIR) + "/shaders" : opt.shader_dir;

    // ------------------------------------------------------------ scene
    Scene scene;
    if (!opt.print_gl) {
        if (opt.scene.empty()) {
            fprintf(stderr, "error: --scene is required (see --help)\n");
            return 2;
        }
        const double t0 = nowSeconds();
        if (!scene.load(opt.scene, err)) {
            fprintf(stderr, "error: %s: %s\n", opt.scene.c_str(), err.c_str());
            return 2;
        }
        fprintf(stderr, "scene: %s  %llu Gaussians, SH degree stored %u, loaded in %.0f ms\n", opt.scene.c_str(),
                static_cast<unsigned long long>(scene.count), scene.sh_degree, (nowSeconds() - t0) * 1e3);
        for (const std::string& w : scene.warnings) fprintf(stderr, "warning: %s\n", w.c_str());
    }

    // Screen: command line (--set screen.*) > device profile > .gsw header.
    float screen_w_m = static_cast<float>(prof.num("screen.width_m", scene.screen_w_m));
    float screen_h_m = static_cast<float>(prof.num("screen.height_m", scene.screen_h_m));
    int res_w = static_cast<int>(scene.res_w), res_h = static_cast<int>(scene.res_h);
    {
        std::vector<double> r;
        if (listN("screen.resolution_px", 2, r)) {
            res_w = static_cast<int>(r[0]);
            res_h = static_cast<int>(r[1]);
        } else if (prof.has("screen.resolution_px")) {
            return 2;
        }
    }
    if (!opt.print_gl) {
        if (std::fabs(screen_w_m - scene.screen_w_m) > 1e-5f || std::fabs(screen_h_m - scene.screen_h_m) > 1e-5f)
            fprintf(stderr, "warning: screen size from the profile (%.4f x %.4f m) differs from the .gsw header "
                            "(%.4f x %.4f m); the profile is used\n",
                    screen_w_m, screen_h_m, scene.screen_w_m, scene.screen_h_m);
        if (!(screen_w_m > 0 && screen_h_m > 0) || res_w <= 0 || res_h <= 0 || res_w > 16384 || res_h > 16384) {
            fprintf(stderr, "error: invalid screen size / resolution\n");
            return 2;
        }
    } else {
        if (res_w <= 0) res_w = 64;
        if (res_h <= 0) res_h = 64;
    }

    // Scene scale k: the map is shown k times its real size (k < 1 = a miniature, so a screen smaller than the
    // one the map was made for still shows the whole scene). Scaling the scene by k about the screen centre is
    // the same as keeping the scene and scaling the screen and the viewer's eye by 1/k, so from here on the
    // screen size is in map units and every measured eye position (tracker, --eye) is divided by k.
    const double scene_scale = prof.num("render.scene_scale", 1.0);
    if (!(scene_scale >= 0.05 && scene_scale <= 20.0)) {
        fprintf(stderr, "error: render.scene_scale must be in [0.05, 20]\n");
        return 2;
    }
    const float inv_scale = static_cast<float>(1.0 / scene_scale);
    {   // eye.volume_max [x0, y0, z0, x1, y1, z1] (real metres from the screen centre, screen frame): the range the
        // eye may move in, instead of the one in the scene file (where the viewer sits on the day: chair, desk)
        std::vector<double> v;
        if (listN("eye.volume_max", 6, v)) {
            Box3& b = scene.eye_volume_max;
            for (int i = 0; i < 3; ++i) {
                b.lo[i] = static_cast<float>(std::min(v[i], v[3 + i])) * inv_scale;
                b.hi[i] = static_cast<float>(std::max(v[i], v[3 + i])) * inv_scale;
            }
            b.valid = true;
            if (!opt.print_gl) fprintf(stderr, "eye.volume_max: the eye may move in x %.2f..%.2f, y %.2f..%.2f, z %.2f..%.2f m (real)\n",
                                       std::min(v[0], v[3]), std::max(v[0], v[3]), std::min(v[1], v[4]), std::max(v[1], v[4]),
                                       std::min(v[2], v[5]), std::max(v[2], v[5]));
        }
    }
    if (scene_scale != 1.0 && !opt.print_gl) {
        screen_w_m *= inv_scale;
        screen_h_m *= inv_scale;
        fprintf(stderr, "scene scale %.3f: the map is shown at %.0f %% of its real size (screen %.4f x %.4f m in map units)\n",
                scene_scale, scene_scale * 100.0, screen_w_m, screen_h_m);
        const Box3& v = scene.eye_volume_max;
        if (v.valid)
            fprintf(stderr, "scene scale %.3f: eye_volume_max allows the viewer's eye at x %.2f..%.2f, y %.2f..%.2f, "
                            "z %.2f..%.2f m from the real screen\n", scene_scale, v.lo[0] * scene_scale,
                    v.hi[0] * scene_scale, v.lo[1] * scene_scale, v.hi[1] * scene_scale, v.lo[2] * scene_scale,
                    v.hi[2] * scene_scale);
    }
    auto toMapEye = [&](float e[3]) {
        for (int i = 0; i < 3; ++i) e[i] *= inv_scale;
    };

    SortMode sort_mode = SortMode::kFixed;
    if (!parseSort(prof.str("render.sort", "fixed"), sort_mode)) {
        fprintf(stderr, "error: render.sort must be fixed, z or dist\n");
        return 2;
    }

    RenderParams rp;
    rp.screen_w_m = screen_w_m;
    rp.screen_h_m = screen_h_m;
    rp.extent_sigma = static_cast<float>(prof.num("render.quad_extent_sigma", std::sqrt(8.0)));
    rp.opacity_aware_extent = prof.boolean("render.opacity_aware_extent", true);
    rp.dilation_px2 = static_cast<float>(prof.num("render.cov_dilation_px2", 0.3));
    rp.alpha_min = static_cast<float>(prof.num("render.alpha_min", 1.0 / 255.0));
    rp.alpha_max = static_cast<float>(prof.num("render.alpha_max", 0.999));
    rp.near_m = static_cast<float>(prof.num("render.near_m", 0.05));
    rp.far_m = static_cast<float>(prof.num("render.far_m", 100.0));
    rp.clamp_margin = static_cast<float>(prof.num("render.frustum_clamp_margin", 0.3));
    rp.sh_degree = static_cast<int>(prof.num("render.sh_degree", 0));
    rp.color_max = static_cast<float>(prof.num("render.color_clamp_max", 1e30));
    const std::string target_format = prof.str("render.target_format", "rgba8");
    if (target_format != "rgba8" && target_format != "rgb10_a2") {
        fprintf(stderr, "error: render.target_format must be rgba8 or rgb10_a2\n");
        return 2;
    }
    if (rp.sh_degree > static_cast<int>(scene.sh_degree) && !opt.print_gl) {
        fprintf(stderr, "warning: render.sh_degree %d but the file stores degree %u; using %u\n", rp.sh_degree,
                scene.sh_degree, scene.sh_degree);
        rp.sh_degree = static_cast<int>(scene.sh_degree);
    }

    const bool bench = opt.bench > 0;
    const bool offscreen = opt.offscreen || !opt.batch.empty();
    // Network picture: no display is used at all (headless context, frames read back from the FBO).
    const int stream_port = static_cast<int>(prof.num("stream.port", 0));
    const bool stream_on = stream_port > 0 && !offscreen && !bench && !opt.print_gl;
    const bool hidden = offscreen || bench || opt.hidden || opt.print_gl || stream_on;

    int win_w = res_w, win_h = res_h;
    {
        std::vector<double> w;
        if (listN("display.window_px", 2, w)) {
            win_w = static_cast<int>(w[0]);
            win_h = static_cast<int>(w[1]);
        } else if (prof.has("display.window_px")) {
            return 2;
        }
        if (win_w <= 0 || win_h <= 0 || win_w > 16384 || win_h > 16384) {
            fprintf(stderr, "error: invalid window size\n");
            return 2;
        }
    }

    // ------------------------------------------------------------ window + context
    std::unique_ptr<Platform> platform = createPlatform();
    WindowConfig wc;
    wc.width = hidden ? 64 : win_w;
    wc.height = hidden ? 64 : win_h;
    wc.hidden = hidden;
    wc.no_focus = opt.no_focus;
    wc.fullscreen = !hidden && prof.boolean("display.fullscreen", false);
    wc.fullscreen_mode_switch = wc.fullscreen && prof.boolean("display.fullscreen_mode_switch", false);
    wc.mode_w = res_w;
    wc.mode_h = res_h;
    wc.vsync = !hidden && prof.boolean("display.vsync", true);
    if (configBad()) return 2;
    if (!platform->init(wc, err)) {
        fprintf(stderr, "error: %s\n", err.c_str());
        return 3;
    }
    const char* gl_version = reinterpret_cast<const char*>(glGetString(GL_VERSION));
    const char* gl_renderer = reinterpret_cast<const char*>(glGetString(GL_RENDERER));
    fprintf(stderr, "GL: %s | %s | %s | platform %s\n", gl_version ? gl_version : "?", gl_renderer ? gl_renderer : "?",
            reinterpret_cast<const char*>(glGetString(GL_SHADING_LANGUAGE_VERSION)), platform->name());
    if (opt.print_gl) {
        printf("GL_VENDOR: %s\nGL_RENDERER: %s\nGL_VERSION: %s\nGLSL: %s\n", reinterpret_cast<const char*>(glGetString(GL_VENDOR)),
               gl_renderer, gl_version, reinterpret_cast<const char*>(glGetString(GL_SHADING_LANGUAGE_VERSION)));
        GLint n = 0, v = 0;
        glGetIntegerv(GL_MAX_VERTEX_ATTRIBS, &v);
        printf("GL_MAX_VERTEX_ATTRIBS: %d\n", v);
        glGetIntegerv(GL_MAX_TEXTURE_SIZE, &v);
        printf("GL_MAX_TEXTURE_SIZE: %d\n", v);
        glGetIntegerv(GL_NUM_EXTENSIONS, &n);
        printf("extensions (%d):\n", n);
        for (GLint i = 0; i < n; ++i) printf("  %s\n", reinterpret_cast<const char*>(glGetStringi(GL_EXTENSIONS, static_cast<GLuint>(i))));
        return 0;
    }

    int draw_w = 0, draw_h = 0;
    platform->drawableSize(draw_w, draw_h);

    // Render resolution: explicit render.render_resolution_px
    //   > hidden / offscreen and FULLSCREEN: screen.resolution_px (the target the fps gate is defined at;
    //     if the display mode differs the image goes through an FBO and is scaled to the display)
    //   > windowed: the window drawable size (1:1).
    int rw = (hidden || wc.fullscreen) ? res_w : draw_w, rh = (hidden || wc.fullscreen) ? res_h : draw_h;
    {
        std::vector<double> r;
        if (listN("render.render_resolution_px", 2, r)) {
            rw = static_cast<int>(r[0]);
            rh = static_cast<int>(r[1]);
        } else if (prof.has("render.render_resolution_px")) {
            return 2;
        }
    }
    if (rw <= 0 || rh <= 0 || rw > 16384 || rh > 16384) {
        fprintf(stderr, "error: invalid render resolution %dx%d\n", rw, rh);
        return 2;
    }
    if (!hidden && (draw_w != res_w || draw_h != res_h)) {
        if (wc.fullscreen)
            fprintf(stderr, "warning: the fullscreen drawable is %dx%d but screen.resolution_px is %dx%d; rendering at "
                            "%dx%d into an FBO and scaling to the display%s\n",
                    draw_w, draw_h, res_w, res_h, rw, rh,
                    wc.fullscreen_mode_switch ? " (the mode switch did not give the requested mode)"
                                              : " (use --fullscreen-mode-switch or set the monitor mode for 1:1 scan-out)");
        else
            fprintf(stderr, "note: the window drawable is %dx%d, screen.resolution_px is %dx%d; rendering at %dx%d\n",
                    draw_w, draw_h, res_w, res_h, rw, rh);
    }
    rp.width = rw;
    rp.height = rh;
    if (configBad()) return 2;

    // Object move: the unlabelled Gaussians under and right around the object (the never-seen desk under it,
    // trained to the object's colour) get its id, so no blurred patch stays behind when it is moved. This has to
    // happen before the upload; the drag keeps the object's own bounds from before.
    // Movable objects: interact.objects (list of ids), else the single interact.object_id.
    std::vector<int> object_ids;
    {
        const std::vector<double> l = prof.list("interact.objects");
        if (!l.empty()) {
            for (double v : l) object_ids.push_back(static_cast<int>(v));
        } else {
            object_ids.push_back(static_cast<int>(prof.num("interact.object_id", 6)));
        }
        for (size_t a = 0; a < object_ids.size(); ++a) {
            if (object_ids[a] <= 0 || object_ids[a] >= kMaxObjects) {
                fprintf(stderr, "error: interact.objects: object ids must be 1..%d\n", kMaxObjects - 1);
                return 2;
            }
            for (size_t b = 0; b < a; ++b)
                if (object_ids[a] == object_ids[b]) {
                    fprintf(stderr, "error: interact.objects: object %d is listed twice\n", object_ids[a]);
                    return 2;
                }
        }
    }
    std::vector<Box3> drag_rest(object_ids.size());
    {
        const bool moving = prof.boolean("interact.touch", false) || prof.list("interact.offset").size() == 3;
        if (moving && !opt.print_gl && prof.boolean("interact.adopt_nearby", true)) {
            const float margin = static_cast<float>(prof.num("interact.adopt_margin_m", 0.015));
            const float below = static_cast<float>(prof.num("interact.adopt_below_m", 0.02));
            for (size_t k = 0; k < object_ids.size(); ++k) {
                const size_t n = ObjectDrag::adoptNearby(scene, object_ids[k], margin, below, drag_rest[k]);
                if (drag_rest[k].valid)
                    fprintf(stderr, "object move: %zu unlabelled Gaussians within %.0f mm of object %d (down to %.0f mm under "
                                    "it) move with it (interact.adopt_*)\n", n, margin * 1000.0, object_ids[k], below * 1000.0);
            }
        }
        // The space behind each object was never seen; training filled it with a few big blurred Gaussians that
        // show as a bright smudge once the object is moved away. Mark them so they fade out then.
        if (moving && !opt.print_gl && prof.boolean("interact.hide_fillers", true)) {
            const float min_sigma = static_cast<float>(prof.num("interact.filler_min_sigma_m", 0.008));
            const float depth = static_cast<float>(prof.num("interact.filler_depth_m", 0.25));
            for (size_t k = 0; k < object_ids.size(); ++k) {
                Box3 b = drag_rest[k];
                if (!b.valid && !ObjectDrag::objectBounds(scene, object_ids[k], b)) continue;
                const size_t n = ObjectDrag::markShadowFillers(scene, object_ids[k], b, object_ids, 0.015f, 0.02f, depth,
                                                               min_sigma, static_cast<uint16_t>(kFillerBase + object_ids[k]));
                fprintf(stderr, "object move: %zu blurred Gaussians (> %.0f mm) in the %.0f cm behind object %d fade out "
                                "when it is moved away (interact.hide_fillers)\n", n, min_sigma * 1000.0, depth * 100.0,
                        object_ids[k]);
            }
        }
        // A repeating background (the keyboard) that an object hid during the capture: fill its hole with a copy of
        // the background beside it, shown once the object is moved away.
        if (moving && !opt.print_gl && prof.boolean("interact.fill_copy", true)) {
            std::vector<double> labels = prof.list("interact.fill_copy_labels");
            if (!prof.has("interact.fill_copy_labels")) labels = {2.0};   // 2 = keyboard (2026-11-13 map)
            const float pitch = static_cast<float>(prof.num("interact.fill_copy_pitch_m", 0.01905));
            size_t total = 0;
            for (size_t k = 0; k < object_ids.size(); ++k) {
                Box3 b = drag_rest[k];
                if (!b.valid && !ObjectDrag::objectBounds(scene, object_ids[k], b)) continue;
                for (double l : labels) {
                    std::string log;
                    const size_t n = ObjectDrag::fillHoleByCopy(scene, b, static_cast<int>(l), pitch,
                                                                static_cast<uint16_t>(kFillerBase + object_ids[k]),
                                                                static_cast<uint16_t>(kCopyBase + object_ids[k]), log);
                    if (n) fprintf(stderr, "object move: behind object %d: %s (interact.fill_copy)\n", object_ids[k], log.c_str());
                    total += n;
                }
            }
            if (total) ObjectDrag::sortByDepth(scene);
        }
    }

    SplatRenderer renderer;
    if (!renderer.init(scene, shader_dir, rp.sh_degree, err)) {
        fprintf(stderr, "error: %s\n", err.c_str());
        return 3;
    }

    bool need_target = hidden || rw != draw_w || rh != draw_h || opt.diag_float || target_format != "rgba8";
    ColorTarget target;
    if (need_target) {
        GLenum fmt_internal = (target_format == "rgb10_a2") ? GL_RGB10_A2 : GL_RGBA8;
        if (opt.diag_float) {
            if (!hasExtension("GL_EXT_color_buffer_half_float") && !hasExtension("GL_EXT_color_buffer_float")) {
                fprintf(stderr, "error: --diag-float-target needs EXT_color_buffer_half_float / _float\n");
                return 3;
            }
            fmt_internal = GL_RGBA16F;
            fprintf(stderr, "DIAGNOSTIC: blending in an RGBA16F target (not a shipping path)\n");
        }
        if (!target.create(rw, rh, fmt_internal, err)) {
            fprintf(stderr, "error: %s\n", err.c_str());
            return 3;
        }
    } else {
        // Direct rendering to the window: the colours must not be sRGB-encoded on write.
        GLint enc = 0;
        glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_BACK, GL_FRAMEBUFFER_ATTACHMENT_COLOR_ENCODING, &enc);
        if (glGetError() == GL_NO_ERROR && enc == GL_SRGB)
            fprintf(stderr, "warning: the window framebuffer is sRGB-encoded; colours will look washed out\n");
    }

    auto renderScene = [&](const float eye[3]) {
        for (int i = 0; i < 3; ++i) rp.eye[i] = eye[i];
        glBindFramebuffer(GL_FRAMEBUFFER, need_target ? target.fbo : 0);
        glViewport(0, 0, rw, rh);
        // Offscreen keeps coverage alpha (--out-alpha). Everything that is presented is cleared to
        // alpha 1 and stays opaque (dst alpha = a + 1 * (1 - a)), so a compositor / KMS plane that
        // honours alpha cannot show the image translucent. The colour channels are not affected.
        glClearColor(0.f, 0.f, 0.f, offscreen ? 0.f : 1.f);
        glClear(GL_COLOR_BUFFER_BIT);
        renderer.draw(rp);
    };

    // ------------------------------------------------------------ object move (touch drag)
    // One ObjectDrag per movable object. A touch goes to the object the finger's ray hits first (nearest the eye);
    // moves and the release go to the object being held. --move-object places the first object of the list.
    std::vector<ObjectDrag> drags;
    int active_drag = -1;            // index into drags of the object being held, -1 = none
    unsigned long drag_misses = 0;   // touches that hit no object
    const bool touch_on = prof.boolean("interact.touch", false);
    std::vector<double> fixed_offset;
    const bool have_offset = listN("interact.offset", 3, fixed_offset);
    if (prof.has("interact.offset") && !have_offset) return 2;
    if (touch_on || have_offset) {
        for (size_t k = 0; k < object_ids.size(); ++k) {
            ObjectDragConfig dc;
            dc.object_id = object_ids[k];
            dc.pick_margin_m = static_cast<float>(prof.num("interact.pick_margin_m", dc.pick_margin_m));
            dc.highlight = static_cast<float>(prof.num("interact.highlight", dc.highlight));
            dc.hold_timeout_s = static_cast<float>(prof.num("interact.hold_timeout_s", dc.hold_timeout_s));
            if (drag_rest[k].valid) dc.rest_override = drag_rest[k];   // the object's own bounds, before adoptNearby
            if (configBad()) return 2;
            ObjectDrag d;
            if (!d.init(scene, dc, err)) {
                if (object_ids.size() == 1) {
                    fprintf(stderr, "error: object move: %s\n", err.c_str());
                    return 2;
                }
                fprintf(stderr, "warning: object move: %s; it cannot be moved\n", err.c_str());
                continue;
            }
            if (have_offset && drags.empty()) {
                const float o[3] = {static_cast<float>(fixed_offset[0]), static_cast<float>(fixed_offset[1]),
                                    static_cast<float>(fixed_offset[2])};
                d.setOffset(o);
            }
            const Box3& bb = d.restBounds();
            fprintf(stderr, "object move: object %d, box (%.3f %.3f %.3f)..(%.3f %.3f %.3f) m (screen frame)%s\n", d.objectId(),
                    bb.lo[0], bb.lo[1], bb.lo[2], bb.hi[0], bb.hi[1], bb.hi[2],
                    (have_offset && drags.empty()) ? fmt(", offset (%.3f %.3f %.3f) m", d.offset()[0], d.offset()[1], d.offset()[2]).c_str() : "");
            drags.push_back(d);
        }
        if (drags.empty()) {
            fprintf(stderr, "error: object move: none of the objects in interact.objects is in the scene\n");
            return 2;
        }
    }
    // The shader takes the newest offsets every frame. The draw order (moved objects merged in at their new depth)
    // is rebuilt only when a held object's depth changed by > 2 mm, and exactly on release.
    std::vector<std::array<float, 3>> sorted_offset(drags.size(), std::array<float, 3>{0.f, 0.f, 0.f});
    auto applyDrag = [&]() {
        for (size_t k = 0; k < drags.size(); ++k) {
            const ObjectDrag& d = drags[k];
            if (!d.ready()) continue;
            const float* o = d.offset();
            float* row = rp.obj_move[d.objectId()];
            for (int i = 0; i < 3; ++i) row[i] = o[i];
            row[3] = d.highlight();
            // Its shadow fillers fade out over the first 3 cm of moving it away.
            const float dist = std::sqrt(o[0] * o[0] + o[1] * o[1] + o[2] * o[2]);
            rp.obj_away[d.objectId()] = std::min(1.f, dist / 0.03f);
            if (!d.held() || std::fabs(o[2] - sorted_offset[k][2]) > 0.002f) {
                for (int i = 0; i < 3; ++i) sorted_offset[k][i] = o[i];
                renderer.setObjectOffset(d.objectId(), sorted_offset[k].data());
            }
        }
    };
    // ------------------------------------------------------------ mini-game "find the cat" (game.h)
    // The cat (game.cat_object, one of the movable objects) hides at one of game.spots: x, y pairs in the MAP
    // frame (metres, on the desk). Default: the four hide spots of scene_meta.json (2026-11-13 map; two beside
    // the box, two behind the scarf) and the place the cat was captured at (right behind the box).
    HideSeekGame game;
    CatVisibility cat_vis;   // hides the cat out of the viewer's sight and notices when its face shows
    std::vector<std::array<float, 3>> game_spots;
    bool face_ready = false;
    // The cat sneaks around during a round: every game.move_every_s, and when its face has been in view for
    // game.flee_after_s without being tapped, it runs (game.run_speed_m_s, with little hops) to another place the
    // viewer cannot see from where they are now. It can be tapped on the way.
    struct CatRun {
        bool moving = false;
        float from[3] = {0, 0, 0}, to[3] = {0, 0, 0};
        double t0 = 0, dur = 0;
        double next_move = 0;        // time of the next move by itself
        double exposed_since = -1;   // since when its face is in view (-1 = it is not)
        double retry_after = 0;      // no new search before this (the last one found no place)
        double calm_until = 0;       // after running to a place that is not fully hidden: no new flight before this
        int fails = 0;               // searches in a row that found no fully hidden place
        int moves = 0;
    } cat_run;
    const double cat_move_every = prof.num("game.move_every_s", 7.0);
    const double cat_flee_after = prof.num("game.flee_after_s", 0.1);
    const double cat_run_speed = std::max(0.02, prof.num("game.run_speed_m_s", 0.5));
    int cat_up = 1;   // screen axis of the map's up (for the hops)
    {
        const float* m = scene.map_from_screen;
        for (int k = 0; k < 3; ++k)
            if (std::fabs(m[8 + k]) > std::fabs(m[8 + cat_up])) cat_up = k;
    }
    const float cat_up_sign = scene.map_from_screen[8 + cat_up] >= 0 ? 1.f : -1.f;
    HideSeekGame::State game_last_state = HideSeekGame::kOff;
    int cat_drag = -1;
    const int cat_id = static_cast<int>(prof.num("game.cat_object", 10));
    if (touch_on) {
        for (size_t k = 0; k < drags.size(); ++k)
            if (drags[k].objectId() == cat_id) cat_drag = static_cast<int>(k);
        std::vector<double> sp = prof.list("game.spots");
        if (!prof.has("game.spots")) sp = {0.26, 0.258, 0.39, 0.278, 0.594, 0.343, 0.644, 0.293, 0.3294, 0.2617};
        if (configBad()) return 2;
        if (sp.empty() || sp.size() % 2) {
            fprintf(stderr, "error: game.spots needs x, y pairs (map frame, metres)\n");
            return 2;
        }
        if (cat_drag >= 0) {
            HideSeekConfig gc;
            gc.countdown_s = static_cast<float>(prof.num("game.countdown_s", gc.countdown_s));
            gc.seed = static_cast<unsigned>(prof.num("game.seed", 0));
            float c[3], cm[3];
            drags[static_cast<size_t>(cat_drag)].restBounds().center(c);
            mapFromScreen(scene, c, cm);
            const float* m = scene.map_from_screen;
            for (size_t i = 0; i + 1 < sp.size(); i += 2) {
                // Map-frame step on the desk (no height change) -> screen frame (rotation transposed), limited like a drag.
                const float dm[3] = {static_cast<float>(sp[i]) - cm[0], static_cast<float>(sp[i + 1]) - cm[1], 0.f};
                float off[3];
                for (int j = 0; j < 3; ++j) off[j] = m[j] * dm[0] + m[4 + j] * dm[1] + m[8 + j] * dm[2];
                ObjectDrag probe = drags[static_cast<size_t>(cat_drag)];
                probe.setOffset(off);
                gc.spots.push_back({probe.offset()[0], probe.offset()[1], probe.offset()[2]});
            }
            game.init(gc);
            game_spots = gc.spots;
            std::vector<int> others;
            for (const ObjectDrag& d : drags)
                if (d.objectId() != cat_id) others.push_back(d.objectId());
            std::string verr;
            // Objects the cat keeps away from: not on them, not behind their front edge (2 = keyboard, 2026-11-13 map).
            std::vector<int> keep_off;
            if (!prof.has("game.keep_off")) keep_off = {2};
            for (double v : prof.list("game.keep_off")) keep_off.push_back(static_cast<int>(v));
            // Objects too low to cover the whole cat: behind them the tips of its ears may show (4 = scarf).
            std::vector<int> ears_ok;
            if (!prof.has("game.ears_ok")) ears_ok = {};
            for (double v : prof.list("game.ears_ok")) ears_ok.push_back(static_cast<int>(v));
            if (!cat_vis.init(scene, cat_id, drags[static_cast<size_t>(cat_drag)].restBounds(), others, verr, keep_off, ears_ok))
                fprintf(stderr, "warning: game: no visibility test (%s): the cat hides at game.spots and has to be tapped\n",
                        verr.c_str());
            {   // Objects the cat may stand a little inside of, at their back (the low scarf: only pressed into its back
                // is the cat covered up to the ear tips; that part of the scarf is never seen from behind).
                std::vector<int> overlap_ok;
                if (!prof.has("game.overlap_ok")) overlap_ok = {4};
                for (double v : prof.list("game.overlap_ok")) overlap_ok.push_back(static_cast<int>(v));
                cat_vis.setOverlap(overlap_ok, static_cast<float>(prof.num("game.overlap_m", 0.03)));
            }
            if (cat_vis.ready()) {   // one search now: it builds the list of places (a scan of the map) before the first round
                const ObjectDrag& cd = drags[static_cast<size_t>(cat_drag)];
                auto clamp = [&](float o[3]) {
                    ObjectDrag probe = cd;
                    probe.setOffset(o);
                    for (int i = 0; i < 3; ++i) o[i] = probe.offset()[i];
                };
                const float warm_eye[3] = {0.f, 0.1f, 0.45f};
                std::mt19937 warm_rng(1);
                CatVisibility::Place warm;
                cat_vis.findHidingPlace(warm_eye, game_spots, nullptr, clamp, warm_rng, warm);
                // Debugging a search in the middle of a round from the log of the board:
                //   GSW_GAME_PROBE="eye x y z;cat dx dy dz;ID dx dy dz;..." (offsets as "object ID moved by" prints them)
                if (const char* probe = std::getenv("GSW_GAME_PROBE")) {
                    float eye[3] = {0, 0.1f, 0.6f}, cat[3] = {0, 0, 0};
                    static float mvv[kMaxObjects][4] = {};
                    static float away[kMaxObjects] = {};
                    std::string s = probe;
                    size_t pos = 0;
                    while (pos <= s.size()) {
                        const size_t e = s.find(';', pos);
                        const std::string item = s.substr(pos, e == std::string::npos ? std::string::npos : e - pos);
                        char key[16] = {};
                        float a = 0, b = 0, c = 0;
                        if (sscanf(item.c_str(), "%15s %f %f %f", key, &a, &b, &c) == 4) {
                            float* dst = nullptr;
                            if (!strcmp(key, "eye")) dst = eye;
                            else if (!strcmp(key, "cat")) dst = cat;
                            else {
                                const int id = atoi(key);
                                if (id > 0 && id < kMaxObjects) {
                                    dst = mvv[id];
                                    away[id] = 1.f;
                                }
                            }
                            if (dst) dst[0] = a, dst[1] = b, dst[2] = c;
                        }
                        if (e == std::string::npos) break;
                        pos = e + 1;
                    }
                    CatVisibility::Moves pm;
                    pm.obj_move = mvv;
                    pm.obj_away = away;
                    pm.allow_moved = std::getenv("GSW_GAME_PROBE_MOVED") != nullptr;
                    cat_vis.setCatPlace(cat);
                    int total = 0;
                    fprintf(stderr, "probe: cat visible %d of %d, face %d, outline %d%c", cat_vis.auditVisible(eye, pm, 0.531f, 0.299f, total),
                            total, cat_vis.faceVisible(eye, pm, 0.531f, 0.299f), cat_vis.outlineVisible(eye, pm, 0.531f, 0.299f), 10);
                    CatVisibility::Place pp;
                    std::mt19937 prng(2);
                    const bool ok = cat_vis.findHidingPlace(eye, game_spots, cat, clamp, prng, pp, 0.7f, &pm, 1000.0);
                    fprintf(stderr, "probe: found %d behind %d at %+.3f %+.3f %+.3f, %d of %d rays, %d of %d covered; %s%c", ok, pp.behind,
                            pp.offset[0], pp.offset[1], pp.offset[2], pp.hidden_rays, pp.rays, pp.covered, pp.outline, pp.trace.c_str(), 10);
                    return 0;
                }
            }
            fprintf(stderr, "game: find the cat (object %d), %zu hide spots, count %.0f s (s in touch_view.py = on / off)\n",
                    cat_id, gc.spots.size(), gc.countdown_s);
        }
    }
    {   // audience view: the scene with the labels as they are now (after adopting / marking / copying above)
        const std::string live = prof.str("stats.audience_scene");
        if (!live.empty() && !opt.print_gl && !offscreen) {
            if (writeAudienceScene(scene, live))
                fprintf(stderr, "audience view: scene with object ids written to %s (%llu Gaussians)\n", live.c_str(),
                        static_cast<unsigned long long>(scene.count));
            else
                fprintf(stderr, "warning: audience view: cannot write %s (it will show the objects where they were captured)\n", live.c_str());
        }
    }
    if (prof.boolean("game.enabled", false)) {
        if (!game.usable()) {
            fprintf(stderr, "error: game.enabled needs touch input (--touch) and the cat (game.cat_object %d) in "
                            "interact.objects\n", cat_id);
            return 2;
        }
        game.setActive(true, 0.0);
    }
    auto resetObjects = [&](const float eye[3], double now) {
        TouchEvent r;
        r.phase = TouchEvent::kReset;
        for (ObjectDrag& d : drags) d.handle(r, eye, screen_w_m, screen_h_m, now);
        active_drag = -1;
    };
    // The finger's ray reaches the cat (its box grown by the pick margin) before the box of any other movable
    // object: the player has a free line of sight to it.
    auto catHit = [&](const float eye[3], const float uv[2]) {
        float t_cat = 0.f;
        if (cat_drag < 0 || !drags[static_cast<size_t>(cat_drag)].pickDistance(eye, uv, screen_w_m, screen_h_m, t_cat)) return false;
        float dir[3];
        ObjectDrag::touchRay(eye, uv, screen_w_m, screen_h_m, dir);
        for (size_t k = 0; k < drags.size(); ++k) {
            if (static_cast<int>(k) == cat_drag) continue;
            Box3 b = drags[k].restBounds();
            for (int i = 0; i < 3; ++i) {
                b.lo[i] += drags[k].offset()[i];
                b.hi[i] += drags[k].offset()[i];
            }
            float t = 0.f;
            if (ObjectDrag::rayBox(eye, dir, b, 0.f, t) && t < t_cat) return false;
        }
        return true;
    };
    // A touch button in the lower right corner switches the game on / off: for a touch monitor plugged straight
    // into the board, where there is no keyboard (touch_view.py has the key s). game.button: false = no button.
    const bool game_button = prof.boolean("game.button", true);
    static const float kBtn[4] = {0.835f, 0.875f, 0.985f, 0.972f};   // u0, v0, u1, v1 of the picture
    auto onGameButton = [&](const float uv[2]) {
        return game_button && game.usable() && uv[0] >= kBtn[0] && uv[0] <= kBtn[2] && uv[1] >= kBtn[1] && uv[1] <= kBtn[3];
    };
    auto handleTouch = [&](const TouchEvent& te, const float eye[3], double now) {
        if (te.phase == TouchEvent::kGame || (te.phase == TouchEvent::kDown && onGameButton(te.uv))) {
            if (!game.usable()) return;
            game.setActive(!game.active(), now);
            resetObjects(eye, now);
            fprintf(stderr, "game: %s\n", game.active() ? "on" : "off");
            return;
        }
        if (te.phase == TouchEvent::kDown && game.active() && game.onTap(catHit(eye, te.uv), now)) {
            if (active_drag >= 0) {   // the tap belongs to the game: let go of whatever was held
                TouchEvent up = te;
                up.phase = TouchEvent::kUp;
                drags[static_cast<size_t>(active_drag)].handle(up, eye, screen_w_m, screen_h_m, now);
                active_drag = -1;
            }
            if (game.state() == HideSeekGame::kFound)
                fprintf(stderr, "game: cat found in %.2f s (best %.2f s, %d found)\n", game.lastTime(), game.bestTime(), game.found());
            return;
        }
        if (te.phase == TouchEvent::kDown) {
            int best = -1;
            float best_t = 0.f;
            for (size_t k = 0; k < drags.size(); ++k) {
                if (static_cast<int>(k) == cat_drag && !game.catDraggable()) continue;   // in a game the cat is found, not dragged
                float t = 0.f;
                if (drags[k].pickDistance(eye, te.uv, screen_w_m, screen_h_m, t) && (best < 0 || t < best_t)) {
                    best = static_cast<int>(k);
                    best_t = t;
                }
            }
            if (active_drag >= 0 && active_drag != best) {   // a new finger-down without an up: let go of the old one
                TouchEvent up = te;
                up.phase = TouchEvent::kUp;
                drags[active_drag].handle(up, eye, screen_w_m, screen_h_m, now);
            }
            active_drag = best;
            if (best >= 0) drags[best].handle(te, eye, screen_w_m, screen_h_m, now);
            else ++drag_misses;
        } else if (te.phase == TouchEvent::kReset) {
            for (ObjectDrag& d : drags) d.handle(te, eye, screen_w_m, screen_h_m, now);
            active_drag = -1;
        } else if (active_drag >= 0) {
            drags[active_drag].handle(te, eye, screen_w_m, screen_h_m, now);
            if (te.phase == TouchEvent::kUp) active_drag = -1;
        }
    };
    auto dragStatus = [&]() -> std::string {
        if (active_drag >= 0) return drags[active_drag].status();
        std::string ids;
        int moved = 0;
        unsigned long picks = 0;
        for (const ObjectDrag& d : drags) {
            ids += (ids.empty() ? "" : ",") + std::to_string(d.objectId());
            const float* o = d.offset();
            if (o[0] != 0.f || o[1] != 0.f || o[2] != 0.f) ++moved;
            picks += d.picks();
        }
        return fmt("objects %s movable, %d moved  picks %lu misses %lu", ids.c_str(), moved, picks, drag_misses);
    };
    applyDrag();

    // ------------------------------------------------------------ offscreen
    if (configBad()) return 2;
    if (offscreen) {
        std::vector<Job> jobs;
        if (!opt.batch.empty()) {
            std::ifstream f(opt.batch);
            if (!f) {
                fprintf(stderr, "error: cannot open %s\n", opt.batch.c_str());
                return 2;
            }
            std::string line;
            int line_no = 0, bad_lines = 0;
            while (std::getline(f, line)) {
                ++line_no;
                const size_t a = line.find_first_not_of(" \t\r");
                if (a == std::string::npos || line[a] == '#') continue;   // blank line / comment
                std::istringstream ls(line);
                std::string tok[3];
                Job j;
                bool ok = static_cast<bool>(ls >> tok[0] >> tok[1] >> tok[2] >> j.out);
                for (int k = 0; ok && k < 3; ++k) {
                    double v = 0;
                    ok = parseDouble(tok[k].c_str(), v);
                    j.eye[k] = static_cast<float>(v);
                }
                std::string extra;
                if (ok && (ls >> extra)) ok = false;
                if (!ok) {
                    fprintf(stderr, "error: %s:%d: expected \"X Y Z out.png\" with finite numbers, got: %s\n",
                            opt.batch.c_str(), line_no, line.c_str());
                    ++bad_lines;
                    continue;
                }
                jobs.push_back(j);
            }
            if (bad_lines) {
                fprintf(stderr, "error: %d malformed line(s) in %s; nothing was rendered\n", bad_lines, opt.batch.c_str());
                return 2;
            }
        }
        if (opt.have_eye && !opt.out.empty()) {
            Job j;
            for (int i = 0; i < 3; ++i) j.eye[i] = opt.eye[i];
            j.out = opt.out;
            jobs.push_back(j);
        }
        if (jobs.empty()) {
            fprintf(stderr, "error: offscreen mode needs --eye X Y Z --out file.png or --batch FILE\n");
            return 2;
        }
        for (const Job& j : jobs) {   // validate everything before the first frame is written
            if (!(std::isfinite(j.eye[0]) && std::isfinite(j.eye[1]) && j.eye[2] > 0.f && std::isfinite(j.eye[2]))) {
                fprintf(stderr, "error: eye (%g, %g, %g) for %s: x, y, z must be finite and z > 0 (eye in front of the screen)\n",
                        j.eye[0], j.eye[1], j.eye[2], j.out.c_str());
                return 2;
            }
        }
        std::vector<uint8_t> pixels;
        for (const Job& j : jobs) {
            float e[3] = {j.eye[0], j.eye[1], j.eye[2]};   // measured eye -> map units (render.scene_scale)
            toMapEye(e);
            if (scene.eye_volume_max.valid && !scene.eye_volume_max.contains(e))
                fprintf(stderr, "note: eye (%.3f, %.3f, %.3f) is outside eye_volume_max (offscreen mode does not clamp)\n",
                        e[0], e[1], e[2]);
            const double sort_ms = renderer.sortForEye(sort_mode, e);
            const double t0 = nowSeconds();
            renderScene(e);
            glFinish();
            const double render_ms = (nowSeconds() - t0) * 1e3;
            if (!target.readRgba8(pixels) || !writePng(j.out, pixels.data(), rw, rh, 4, opt.out_alpha)) {
                fprintf(stderr, "error: cannot read back / write %s\n", j.out.c_str());
                return 4;
            }
            printf("{\"out\":\"%s\",\"eye\":[%.6f,%.6f,%.6f],\"size\":[%d,%d],\"gaussians\":%u,\"sort\":\"%s\","
                   "\"sort_ms\":%.2f,\"render_ms\":%.2f,\"extent_sigma\":%.4f,\"sh_degree\":%d,\"target\":\"%s\"}\n",
                   j.out.c_str(), j.eye[0], j.eye[1], j.eye[2], rw, rh, renderer.count(), sortName(sort_mode), sort_ms,
                   render_ms, rp.extent_sigma, rp.sh_degree, opt.diag_float ? "rgba16f(diagnostic)" : target_format.c_str());
        }
        return 0;
    }

    // ------------------------------------------------------------ interactive / benchmark
    // Eye safety (principle 10) and the eye source.
    EyeSafetyConfig sc;
    sc.volume = scene.eye_volume_max;
    sc.soft_margin_m = static_cast<float>(prof.num("eye.soft_stop_margin_m", 0.03));
    sc.timeout_s = static_cast<float>(prof.num("eye.timeout_s", 0.5));
    sc.min_z_m = static_cast<float>(prof.num("eye.min_z_m", 0.05));
    sc.enabled = opt.eye_safety;
    if (scene.eye_volume_seated.valid) scene.eye_volume_seated.center(sc.default_eye);
    else if (scene.eye_volume_max.valid) scene.eye_volume_max.center(sc.default_eye);
    {
        std::vector<double> d;
        if (listN("eye.default", 3, d)) {
            for (int i = 0; i < 3; ++i) sc.default_eye[i] = static_cast<float>(d[i]);
        } else if (prof.has("eye.default")) {
            return 2;
        }
    }
    if (opt.have_eye)
        for (int i = 0; i < 3; ++i) sc.default_eye[i] = opt.eye[i] * inv_scale;
    sc.return_after_s = static_cast<float>(prof.num("eye.return_after_s", 1.0));
    sc.return_time_s = static_cast<float>(prof.num("eye.return_time_s", 0.8));
    sc.reacquire_s = static_cast<float>(prof.num("eye.reacquire_s", 0.25));
    // The start / fallback eye goes through the same limits as every sample (principle 10).
    EyeSafety safety(sc);
    if (!opt.eye_safety) {
        fprintf(stderr, "warning: eye safety stage DISABLED by --no-eye-safety (tests only)\n");
    } else if (!safety.clampActive()) {
        fprintf(stderr, "warning: the scene file has NO usable eye_volume_max: the principle-10 soft stop is OFF, only the "
                        "z floor (%.3f m) limits the eye. Re-pack with a scene_meta.json that has eye_volume_max.\n",
                sc.min_z_m);
    }
    if (safety.state().limited)
        fprintf(stderr, "warning: start eye (%.3f, %.3f, %.3f) is outside the allowed range; using (%.3f, %.3f, %.3f)\n",
                sc.default_eye[0], sc.default_eye[1], sc.default_eye[2], safety.state().eye[0], safety.state().eye[1],
                safety.state().eye[2]);

    MockConfig mc;
    mc.volume = scene.eye_volume_max;
    if (!mc.volume.valid) {   // no eye volume in the file: sweep a small box around the start position
        const float half[3] = {0.2f, 0.1f, 0.15f};
        for (int i = 0; i < 3; ++i) {
            mc.volume.lo[i] = sc.default_eye[i] - half[i];
            mc.volume.hi[i] = sc.default_eye[i] + half[i];
        }
    }
    for (int i = 0; i < 3; ++i) mc.start[i] = safety.state().eye[i];
    mc.period_s = static_cast<float>(prof.num("mock.trajectory_period_s", 6.0));
    mc.overshoot = static_cast<float>(prof.num("mock.trajectory_overshoot", 1.0));
    mc.key_speed_m_s = static_cast<float>(prof.num("mock.key_speed_m_s", 0.3));
    mc.mouse_m_per_px = static_cast<float>(prof.num("mock.mouse_m_per_px", 0.001));
    mc.wheel_m_per_step = static_cast<float>(prof.num("mock.wheel_m_per_step", 0.02));
    // Frame-indexed bench path: one cycle = the whole run when its length is known.
    mc.bench_cycle_frames = static_cast<long>(prof.num("mock.bench_cycle_frames", 300));
    if (bench) mc.bench_cycle_frames = opt.bench;
    else if (opt.frames > 0) mc.bench_cycle_frames = opt.frames;
    if (mc.bench_cycle_frames < 1) mc.bench_cycle_frames = 1;

    std::unique_ptr<EyeSource> source;
    const std::string src_name = prof.str("eye.source", "mock");
    if (src_name == "udp") {
        source = createUdpEyeSource(prof.str("eye.udp_bind", "127.0.0.1"), static_cast<int>(prof.num("eye.udp_port", 47800)), err);
        if (!source) {
            fprintf(stderr, "error: %s\n", err.c_str());
            return 3;
        }
        fprintf(stderr, "eye source: %s (transport PROPOSAL, not confirmed)\n", source->status().c_str());
    } else if (src_name == "mock") {
        auto mock = std::make_unique<MockEyeSource>(mc);
        Trajectory traj = Trajectory::kNone;
        std::string tn = opt.trajectory;
        if (tn.empty() && bench) tn = "bench";
        if (!tn.empty() && !parseTrajectory(tn, traj)) {
            fprintf(stderr, "error: --trajectory must be lr, fb, rise or bench\n");
            return 2;
        }
        mock->setTrajectory(traj, 0.0);
        source = std::move(mock);
    } else {
        fprintf(stderr, "error: eye.source must be mock or udp\n");
        return 2;
    }

    std::unique_ptr<TouchSource> touch, touch_dev;
    std::string touch_dev_name;
    std::vector<TouchEvent> touch_events;
    if (touch_on) {
        touch = createUdpTouchSource(prof.str("interact.touch_bind", "127.0.0.1"),
                                     static_cast<int>(prof.num("interact.touch_port", 47802)), err);
        if (!touch) {
            fprintf(stderr, "error: touch input: %s\n", err.c_str());
            return 3;
        }
        fprintf(stderr, "touch input: %s, %s\n", touch->status().c_str(), dragStatus().c_str());
        // A touchscreen on this machine as well (a touch monitor plugged into the board): interact.touch_device.
        touch_dev_name = prof.str("interact.touch_device", "");
        if (!touch_dev_name.empty()) {
            touch_dev = createEvdevTouchSource(touch_dev_name, err);
            if (touch_dev) fprintf(stderr, "touch input: %s\n", touch_dev->status().c_str());
            else fprintf(stderr, "%s: touch input: %s (looking again every 2 s)\n", touch_dev_name == "auto" ? "note" : "warning", err.c_str());
        }
    }
    // The touch panel of a USB-C monitor can show up a few seconds after the picture (the renderer is started as
    // soon as the display is there): look for it again now and then until it is found.
    double touch_dev_retry = 2.0;

    std::unique_ptr<FrameStreamer> streamer;
    std::vector<uint8_t> stream_buf;
    double stream_period = 0;
    ColorTarget stream_small;        // the picture scaled down by stream.scale (GPU blit), if < 1
    int stream_w = rw, stream_h = rh;
    if (stream_on) {
        const double fps = prof.num("stream.fps", 60.0);
        const int quality = static_cast<int>(prof.num("stream.quality", 80));
        const std::string bind = prof.str("stream.bind", "0.0.0.0");
        const double scale = prof.num("stream.scale", 0.75);
        if (!(fps > 0 && fps <= 240)) {
            fprintf(stderr, "error: stream.fps must be in (0, 240]\n");
            return 2;
        }
        if (!(scale >= 0.1 && scale <= 1.0)) {
            fprintf(stderr, "error: stream.scale must be in [0.1, 1]\n");
            return 2;
        }
        stream_w = std::max(16, static_cast<int>(std::lround(rw * scale / 2.0)) * 2);   // even sizes for 4:2:0 JPEG
        stream_h = std::max(16, static_cast<int>(std::lround(rh * scale / 2.0)) * 2);
        if (stream_w != rw || stream_h != rh) {
            if (!stream_small.create(stream_w, stream_h, GL_RGBA8, err)) {
                fprintf(stderr, "error: stream.scale: %s\n", err.c_str());
                return 3;
            }
        }
        streamer = std::make_unique<FrameStreamer>();
        if (!streamer->start(bind, stream_port, quality, err)) {
            fprintf(stderr, "error: %s\n", err.c_str());
            return 3;
        }
        stream_period = 1.0 / fps;
        fprintf(stderr, "stream: %dx%d JPEG q%d (rendered %dx%d), up to %.0f fps, waiting for a viewer on %s:%d "
                        "(laptop: python touch_view.py --stream <this board>)\n",
                stream_w, stream_h, quality, rw, rh, fps, bind.c_str(), stream_port);
    }

    StatsRecorder recorder;
    {
        const std::string csv = prof.str("stats.csv"), jsonl = prof.str("stats.jsonl"), udp = prof.str("stats.udp");
        std::unique_ptr<StatsSink> s;
        if (!csv.empty() && !(s = createCsvSink(csv, err))) { fprintf(stderr, "error: %s\n", err.c_str()); return 2; }
        if (s) recorder.addSink(std::move(s));
        if (!jsonl.empty() && !(s = createJsonlSink(jsonl, err))) { fprintf(stderr, "error: %s\n", err.c_str()); return 2; }
        if (s) recorder.addSink(std::move(s));
        if (!udp.empty() && !(s = createUdpJsonSink(udp, err))) { fprintf(stderr, "error: %s\n", err.c_str()); return 2; }
        if (s) recorder.addSink(std::move(s));
    }

    GpuTimer gpu;
    gpu.init();
    fprintf(stderr, "GPU timer query: %s\n", gpu.available() ? "EXT_disjoint_timer_query" : "not available");

    Hud hud;
    bool hud_on = prof.boolean("display.hud", true) && !bench;
    bool hud_ok = true;
    if (!hud.init(shader_dir, err)) {
        fprintf(stderr, "warning: HUD disabled: %s\n", err.c_str());
        hud_on = hud_ok = false;
    }
    const int hud_scale = (rh >= 1000) ? 2 : 1;

    // Audience view on a second display (the board: the window is the USB-C monitor, HDMI shows the desk from
    // above: the scene, the window, the player's eye and what it can see, the range the eye may move in, the
    // webcam, the cat, and in the corner the picture the player sees). The renderer draws it itself: one process
    // holds the display hardware, so nothing else can show a picture on the HDMI.
    bool aux_on = false;
    const int aux_every = std::max(1, static_cast<int>(prof.num("audience.every_n_frames", 2)));
    const float aux_scale = static_cast<float>(std::min(1.0, std::max(0.2, prof.num("audience.render_scale", 1.0))));
    const long aux_redraw = std::max(1, static_cast<int>(prof.num("audience.redraw_frames", 6)));
    ColorTarget aux_target, aux_inset;
    // The camera. Level frame of the desk: lv_x = the screen's x made level, lv_y = level, away from the player
    // (into the scene), lv_up = up. It looks at cam_target (the desk below the screen's lower edge, moved along
    // lv_y by audience.top_center) from audience.top_height away, through a window audience.top_span high there.
    //   audience.camera: orbit = from above at an angle (orbit_elev_deg over the desk), swinging around the map
    //                    (orbit_swing_deg to either side of the player's side, there and back in orbit_period_s;
    //                    360 = all the way round); top = straight down, still.
    // Its frame (rows of cam_rot): x right, y up in the picture, z towards the camera.
    float cam_rot[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, cam_target[3] = {0, 0, 0}, lv_x[3], lv_y[3], lv_up[3];
    const float cam_dist = static_cast<float>(prof.num("audience.top_height", 2.4)) * inv_scale;
    const float cam_span = static_cast<float>(prof.num("audience.top_span", 2.0)) * inv_scale;
    const bool cam_orbit = prof.str("audience.camera", "orbit") != "top";
    const double kPi = 3.14159265358979;
    const double orbit_elev = prof.num("audience.orbit_elev_deg", 50.0) * kPi / 180.0;
    const double orbit_swing = prof.num("audience.orbit_swing_deg", 70.0);
    const double orbit_period = std::max(5.0, prof.num("audience.orbit_period_s", 40.0));
    const float aux_area = static_cast<float>(std::min(1.0, std::max(0.3, prof.num("audience.area", 0.8))));
    {
        const float* mm = scene.map_from_screen;
        float up[3] = {mm[8], mm[9], mm[10]};
        float ul = std::sqrt(up[0] * up[0] + up[1] * up[1] + up[2] * up[2]);
        if (!(ul > 0.5f)) up[0] = 0, up[1] = 1, up[2] = 0, ul = 1;
        for (float& u : up) u /= ul;
        float xa[3] = {1.f - up[0] * up[0], -up[0] * up[1], -up[0] * up[2]};
        const float xl = std::sqrt(xa[0] * xa[0] + xa[1] * xa[1] + xa[2] * xa[2]);
        for (float& u : xa) u /= xl;
        const float ya[3] = {up[1] * xa[2] - up[2] * xa[1], up[2] * xa[0] - up[0] * xa[2], up[0] * xa[1] - up[1] * xa[0]};
        const float center = static_cast<float>(prof.num("audience.top_center", 0.0)) * inv_scale;
        const float edge[3] = {0.f, -0.5f * screen_h_m, 0.f};
        for (int k = 0; k < 3; ++k) {
            lv_x[k] = xa[k], lv_y[k] = ya[k], lv_up[k] = up[k];
            cam_target[k] = edge[k] + ya[k] * center;
        }
    }
    // Where the camera is at time t [s]: fills cam_rot.
    auto aimCamera = [&](double t) {
        float zc[3], xc[3];
        if (!cam_orbit) {
            for (int k = 0; k < 3; ++k) zc[k] = lv_up[k], xc[k] = lv_x[k];
        } else {
            const double ph = 2.0 * kPi * t / orbit_period;
            const double th = orbit_swing >= 360.0 ? ph : orbit_swing * kPi / 180.0 * std::sin(ph);
            const float ce = static_cast<float>(std::cos(orbit_elev)), se = static_cast<float>(std::sin(orbit_elev));
            const float ct = static_cast<float>(std::cos(th)), st = static_cast<float>(std::sin(th));
            for (int k = 0; k < 3; ++k) zc[k] = ce * (-ct * lv_y[k] + st * lv_x[k]) + se * lv_up[k];
            xc[0] = lv_up[1] * zc[2] - lv_up[2] * zc[1];   // up x z: level, to the right
            xc[1] = lv_up[2] * zc[0] - lv_up[0] * zc[2];
            xc[2] = lv_up[0] * zc[1] - lv_up[1] * zc[0];
            const float l = std::sqrt(xc[0] * xc[0] + xc[1] * xc[1] + xc[2] * xc[2]);
            for (float& v : xc) v /= l;
        }
        const float yc[3] = {zc[1] * xc[2] - zc[2] * xc[1], zc[2] * xc[0] - zc[0] * xc[2], zc[0] * xc[1] - zc[1] * xc[0]};
        for (int k = 0; k < 3; ++k) cam_rot[k] = xc[k], cam_rot[3 + k] = yc[k], cam_rot[6 + k] = zc[k];
    };
    aimCamera(0.0);
    // The camera's draw order (back to front along its view) is sorted again on another thread whenever it has
    // turned by 2 degrees since the last one.
    float sorted_dir[3] = {0, 0, 0}, sort_job_dir[3] = {0, 0, 0};
    float drawn_rot[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};   // camera of the scene picture on the screen (the marks use it)
    std::future<std::vector<uint32_t>> sort_job;
    {
        const std::string where = prof.str("audience.display", "auto");
        if (!hidden && where != "off") {
            std::vector<double> m;
            int mw = 1920, mh = 1080;   // (a projector shows every missing pixel)
            if (listN("audience.mode_px", 2, m)) {
                mw = static_cast<int>(m[0]);
                mh = static_cast<int>(m[1]);
            }
            std::string aerr;
            aux_on = platform->auxInit(mw, mh, aerr);
            if (aux_on && !renderer.setAltOrder(&cam_rot[6], aerr)) {
                fprintf(stderr, "warning: audience view: %s\n", aerr.c_str());
                aux_on = false;
            }
            for (int k = 0; k < 3; ++k) sorted_dir[k] = cam_rot[6 + k];
            if (aux_on) {
                const int iw = std::min(draw_w, 960), ih = std::max(16, iw * draw_h / std::max(1, draw_w));
                if (!aux_inset.create(iw, ih, GL_RGBA8, aerr)) fprintf(stderr, "warning: audience view: no inset (%s)\n", aerr.c_str());
                fprintf(stderr, "audience view on the second display: camera %.2f m away, %s, %.2f m shown, every %d frame(s)\n",
                        cam_dist / inv_scale,
                        cam_orbit ? fmt("%.0f deg over the desk, swinging %.0f deg in %.0f s", orbit_elev * 180.0 / kPi, orbit_swing,
                                        orbit_period).c_str()
                                  : "straight down",
                        cam_span / inv_scale, aux_every);
            } else if (where != "auto" || aerr != "no second display connected") {
                fprintf(stderr, "note: audience view on a second display: %s\n", aerr.c_str());
            }
        }
    }

    const long max_frames = bench ? opt.bench : opt.frames;
    if (configBad()) return 2;
    fprintf(stderr, "%s: %dx%d render, %dx%d drawable, %s, vsync %s, sort %s, extent %.3f sigma, eye source %s [%s]\n",
            bench ? "benchmark" : "interactive", rw, rh, draw_w, draw_h,
            hidden ? "hidden window" : (wc.fullscreen ? "fullscreen" : "windowed"),
            platform->vsyncActive() ? "on" : "off", sortName(sort_mode), rp.extent_sigma, source->name(),
            source->status().c_str());

    InputState input;
    float last_eye[3] = {safety.state().eye[0], safety.state().eye[1], safety.state().eye[2]};
    uint64_t frame = 0;
    double t_prev = nowSeconds();
    const double t_start = t_prev;
    double hud_fps = 0, hud_frame_ms = 0, hud_cpu_ms = 0, hud_gpu_ms = -1;
    bool running = true;
    while (running) {
        const double t0 = nowSeconds();
        const double dt = t0 - t_prev;
        t_prev = t0;

        platform->poll(input);
        if (input.quit) running = false;
        if (input.resized && !hidden) {   // e.g. a mode change or a window resize after start-up
            int nw = 0, nh = 0;
            platform->drawableSize(nw, nh);
            if (nw > 0 && nh > 0 && (nw != draw_w || nh != draw_h)) {
                draw_w = nw;
                draw_h = nh;
                if (!need_target) {
                    if (wc.fullscreen) {   // keep rendering at screen.resolution_px, scale from now on
                        if (target.create(rw, rh, GL_RGBA8, err)) need_target = true;
                        else fprintf(stderr, "warning: %s\n", err.c_str());
                    }
                    if (!need_target) {    // windowed: follow the window 1:1
                        rw = nw;
                        rh = nh;
                        rp.width = rw;
                        rp.height = rh;
                    }
                }
                fprintf(stderr, "note: the drawable size changed to %dx%d; rendering at %dx%d%s\n", draw_w, draw_h, rw, rh,
                        need_target ? " (FBO, scaled to the display)" : "");
            }
        }
        for (int k : input.pressed) {
            if (k == kKeyEscape) running = false;
            if (k == 'h') hud_on = !hud_on;
            if (k == 'g' && touch) {   // mini-game on / off, as {"touch": "game"}
                TouchEvent ge;
                ge.phase = TouchEvent::kGame;
                handleTouch(ge, last_eye, t0 - t_start);
            }
        }
        source->handleInput(input, dt);
        EyeSample sample;
        const bool got = source->poll(t0 - t_start, sample);
        if (got && src_name != "mock") toMapEye(sample.eye);   // tracker eyes are real metres (render.scene_scale)
        const EyeState& es = safety.update(got ? &sample : nullptr, t0 - t_start);

        if (touch) {   // touches are turned into rays from the eye this frame is drawn with
            touch_events.clear();
            touch->poll(touch_events);
            if (!touch_dev && !touch_dev_name.empty() && t0 - t_start >= touch_dev_retry) {
                touch_dev_retry = t0 - t_start + 2.0;
                std::string terr;
                touch_dev = createEvdevTouchSource(touch_dev_name, terr);
                if (touch_dev) fprintf(stderr, "touch input: %s (found now)\n", touch_dev->status().c_str());
            }
            if (touch_dev) touch_dev->poll(touch_events);
            for (const TouchEvent& te : touch_events) handleTouch(te, es.eye, t0 - t_start);
            for (ObjectDrag& d : drags) d.update(t0 - t_start);
            if (active_drag >= 0 && !drags[active_drag].held()) active_drag = -1;   // released by the hold timeout
            const double gnow = t0 - t_start;
            const bool had_place = game.placed();
            const float prev[3] = {game.catOffset()[0], game.catOffset()[1], game.catOffset()[2]};
            auto catClamp = [&](float o[3]) {   // limits an offset of the cat as a drag would
                ObjectDrag probe = drags[static_cast<size_t>(cat_drag)];
                probe.setOffset(o);
                for (int i = 0; i < 3; ++i) o[i] = probe.offset()[i];
            };
            // Check of a place the cat has just been put at, against all of its solid Gaussians (not only the points
            // the search looks at): how many the eye sees. 0 = fully hidden. For the log.
            auto auditCat = [&](const char* what, const float eye[3], const CatVisibility::Moves* mvp) {
                CatVisibility::Moves none;
                cat_vis.setCatPlace(game.catOffset());
                face_ready = true;
                int total = 0;
                const double ta = nowSeconds();
                const int vis = cat_vis.auditVisible(eye, mvp ? *mvp : none, screen_w_m, screen_h_m, total);
                fprintf(stderr, "game: check (%s): %d of %d of the cat's Gaussians visible from eye %+.2f %+.2f %+.2f%s (%.0f ms)%c", what,
                        vis, total, eye[0], eye[1], eye[2], vis ? "  <-- shows" : "", (nowSeconds() - ta) * 1000.0, 10);
            };
            auto nextMoveIn = [&]() {   // game.move_every_s, 30 % more or less
                return cat_move_every * std::uniform_real_distribution<double>(0.7, 1.3)(game.rng());
            };
            if (game.update(gnow)) {   // the cat hides now: the other objects go back, then a place out of sight
                resetObjects(es.eye, gnow);
                if (cat_vis.ready()) {
                    CatVisibility::Place pl;
                    if (cat_vis.findHidingPlace(es.eye, game_spots, had_place ? prev : nullptr, catClamp, game.rng(), pl)) {
                        game.place(pl.offset);
                        fprintf(stderr, "game: cat hidden %s%d, offset %+.3f %+.3f %+.3f m: %d of %d rays blocked from eye "
                                        "%+.2f %+.2f %+.2f, %s (%d places tried, %.0f ms)\n",
                                pl.behind ? "behind object " : "at fixed spot ", pl.behind, pl.offset[0], pl.offset[1], pl.offset[2],
                                pl.hidden_rays, pl.rays, es.eye[0], es.eye[1], es.eye[2],
                                pl.ears_show ? "the ear tips may show" : (pl.leanable ? "a lean shows it" : "an object has to be moved"),
                                pl.tried, pl.ms);
                        fprintf(stderr, "game: looked behind %s%c", pl.trace.c_str(), 10);
                        {   // on a tilted screen a place on the desk must stay on the desk: height change in the map frame
                            const float* mm = scene.map_from_screen;
                            const float dz = mm[8] * pl.offset[0] + mm[9] * pl.offset[1] + mm[10] * pl.offset[2];
                            if (std::fabs(dz) > 0.002f) fprintf(stderr, "game: note: the cat stands %+.1f mm above where it was captured%c", dz * 1000.f, 10);
                        }
                        auditCat("hidden", es.eye, nullptr);
                    }
                }
                cat_run = CatRun();
                face_ready = false;
            }
            const HideSeekGame::State gstate = game.state();
            if (gstate == HideSeekGame::kSeek && game_last_state != HideSeekGame::kSeek) cat_run.next_move = gnow + nextMoveIn();
            if (gstate != HideSeekGame::kSeek) cat_run.moving = false;   // found (or no round): it stays where it is
            game_last_state = gstate;
            if (gstate == HideSeekGame::kSeek && cat_vis.ready()) {
                if (cat_run.moving) {   // on its way: a smooth run with little hops
                    const double u = (gnow - cat_run.t0) / cat_run.dur;
                    float pos[3];
                    if (u >= 1.0) {
                        for (int i = 0; i < 3; ++i) pos[i] = cat_run.to[i];
                        cat_run.moving = false;
                        cat_run.next_move = gnow + nextMoveIn();
                        cat_run.exposed_since = -1;
                        game.place(pos);
                        {
                            CatVisibility::Moves amv;
                            amv.obj_move = rp.obj_move;
                            amv.obj_away = rp.obj_away;
                            auditCat("arrived", es.eye, &amv);   // (also sets the place for the seen test)
                        }
                    } else {
                        const float e = static_cast<float>(u * u * (3.0 - 2.0 * u));
                        float dist2 = 0;
                        for (int i = 0; i < 3; ++i) {
                            pos[i] = cat_run.from[i] + (cat_run.to[i] - cat_run.from[i]) * e;
                            dist2 += (cat_run.to[i] - cat_run.from[i]) * (cat_run.to[i] - cat_run.from[i]);
                        }
                        const double hops = std::max(1.0, std::round(std::sqrt(dist2) / 0.06));
                        pos[cat_up] += cat_up_sign * 0.012f * static_cast<float>(std::fabs(std::sin(3.14159265 * u * hops)));
                    }
                    game.place(pos);
                } else {
                    if (frame % 2 == 0) {   // does any of it show now? (objects where they have been dragged to)
                        if (!face_ready) {
                            cat_vis.setCatPlace(game.catOffset());
                            face_ready = true;
                        }
                        CatVisibility::Moves mv;
                        mv.obj_move = rp.obj_move;
                        mv.obj_away = rp.obj_away;
                        // Seen = a bit of its face (2 of 6 points) or of its outline (2 points: ear tips, a side,
                        // a paw): it notices at once, not only when the whole face is in view.
                        // ... or an object has been pushed into it: it runs as well.
                        const bool seen = cat_vis.faceVisible(es.eye, mv, screen_w_m, screen_h_m) >= 2 ||
                                          cat_vis.outlineVisible(es.eye, mv, screen_w_m, screen_h_m) >= 2 ||
                                          cat_vis.pushedByObject(mv);
                        if (!seen) cat_run.exposed_since = -1;
                        else if (cat_run.exposed_since < 0) cat_run.exposed_since = gnow;
                    }
                    const bool flee = cat_flee_after > 0 && cat_run.exposed_since >= 0 && gnow - cat_run.exposed_since >= cat_flee_after &&
                                      gnow >= cat_run.calm_until;
                    const bool wander = cat_move_every > 0 && gnow >= cat_run.next_move;
                    if ((flee || wander) && gnow >= cat_run.retry_after) {
                        CatVisibility::Moves mv;
                        mv.obj_move = rp.obj_move;
                        mv.obj_away = rp.obj_away;
                        for (const ObjectDrag& d : drags)
                            if (d.held()) mv.held_id = d.objectId();
                        CatVisibility::Place pl;
                        const float cur[3] = {game.catOffset()[0], game.catOffset()[1], game.catOffset()[2]};
                        // A short search (it runs in the middle of the round): only a place that is fully hidden counts.
                        // (90 ms: enough to look behind the objects still in place.)
                        // Seen, and no fully hidden place (the eye is high, the objects are low): it
                        // runs anyway, to the best covered place behind an object still in place, and then stays
                        // there for a moment (no running back and forth).
                        // Every second try also behind the objects that have been moved (not the one being dragged):
                        // the ones still in place may be too low to hide it from this eye.
                        mv.allow_moved = cat_run.fails % 2 == 1;
                        const bool found = cat_vis.findHidingPlace(es.eye, game_spots, cur, catClamp, game.rng(), pl, 0.7f, &mv, 90.0);
                        const bool full = found && pl.hidden_rays >= pl.rays;
                        // (only a place where the eye sees less than half of its outline: not beside the object)
                        const bool best_effort = !full && found && flee && pl.behind > 0 &&
                                                 2 * pl.covered >= pl.outline;
                        if (!full && !best_effort) {
                            ++cat_run.fails;
                            fprintf(stderr, "game: cat %s, no hidden place found (%s; %d places tried, %.0f ms; best: %d of %d outline points covered, %d of %d rays, behind %d at %+.3f %+.3f %+.3f; cat at %+.3f %+.3f %+.3f; eye %+.2f %+.2f %+.2f)%c",
                                    flee ? "was seen" : "wants to move on", pl.trace.c_str(), pl.tried, pl.ms, pl.covered, pl.outline,
                                    pl.hidden_rays, pl.rays, pl.behind, pl.offset[0], pl.offset[1], pl.offset[2], cur[0], cur[1], cur[2],
                                    es.eye[0], es.eye[1], es.eye[2], 10);
                            for (const ObjectDrag& d : drags)
                                if (std::fabs(d.offset()[0]) + std::fabs(d.offset()[1]) + std::fabs(d.offset()[2]) > 0.002f)
                                    fprintf(stderr, "game:   object %d moved by %+.3f %+.3f %+.3f%s%c", d.objectId(), d.offset()[0],
                                            d.offset()[1], d.offset()[2], d.held() ? " (held)" : "", 10);
                        }
                        if (full || best_effort) {
                            cat_run.fails = 0;
                            cat_run.calm_until = best_effort ? gnow + 2.0 : 0.0;
                            float dist2 = 0;
                            for (int i = 0; i < 3; ++i) {
                                cat_run.from[i] = cur[i];
                                cat_run.to[i] = pl.offset[i];
                                dist2 += (pl.offset[i] - cur[i]) * (pl.offset[i] - cur[i]);
                            }
                            cat_run.t0 = gnow;
                            cat_run.dur = std::max(0.25, std::sqrt(dist2) / cat_run_speed);
                            cat_run.moving = true;
                            ++cat_run.moves;
                            fprintf(stderr, "game: cat %s, runs %.0f cm in %.1f s to %s%d%s (%d places tried, %.0f ms)\n",
                                    flee ? "was seen" : "moves on", std::sqrt(dist2) * 100.0, cat_run.dur,
                                    pl.behind ? "behind object " : "fixed spot ", pl.behind,
                                    best_effort ? " (best place there is, not fully hidden)" : "", pl.tried, pl.ms);
                            if (best_effort) fprintf(stderr, "game: (there %d of %d outline points are covered from the eye)%c", pl.covered, pl.outline, 10);
                            fprintf(stderr, "game: looked behind %s%c", pl.trace.c_str(), 10);
                        } else {   // nowhere to go right now (everything dragged away?): try again in a moment
                            cat_run.retry_after = gnow + (flee ? 0.6 : 1.0);   // seen: try again soon (each try is a hitch of up to 90 ms)
                        }
                    }
                }
            }
            if (game.active() && game.placed()) drags[static_cast<size_t>(cat_drag)].setOffset(game.catOffset());
            applyDrag();
        }

        const double sort_ms = renderer.sortForEye(sort_mode, es.eye);

        gpu.begin(frame);
        renderScene(es.eye);
        for (int i = 0; i < 3; ++i) last_eye[i] = es.eye[i];
        if (hud_on) {
            std::vector<std::string> lines;
            lines.push_back(fmt("gs_window C1  %u Gaussians  %dx%d  sort=%s  extent=%.2f  SH%d%s", renderer.count(), rw, rh,
                                sortName(sort_mode), rp.extent_sigma, rp.sh_degree,
                                scene_scale != 1.0 ? fmt("  scale %.2f", scene_scale).c_str() : ""));
            lines.push_back(hud_gpu_ms >= 0
                                ? fmt("fps %6.1f  frame %6.2f ms  cpu %5.2f ms  gpu %5.2f ms", hud_fps, hud_frame_ms, hud_cpu_ms, hud_gpu_ms)
                                : fmt("fps %6.1f  frame %6.2f ms  cpu %5.2f ms  gpu n/a", hud_fps, hud_frame_ms, hud_cpu_ms));
            lines.push_back(fmt("eye %+.3f %+.3f %+.3f m  [%s: %s]", es.eye[0], es.eye[1], es.eye[2], source->name(),
                                source->status().c_str()));
            lines.push_back(fmt("input %s%s%s", es.tracking ? "TRACKING" : fmt(es.returning ? "RETURN to the start view (no face for %.1f s)" : "HOLD (no valid sample for %.1f s)", es.sample_age_s > 99 ? 99.0 : es.sample_age_s).c_str(),
                                es.limited ? "  LIMIT (eye_volume_max soft stop)" : "",
                                safety.clampActive() ? "" : "  !! EYE LIMIT OFF (no eye_volume_max) !!"));
            if (touch) lines.push_back("touch " + touch->status() + "  " + dragStatus());
            if (touch_dev) lines.push_back(touch_dev->status());
            if (game.active()) lines.push_back(game.status(t0 - t_start));
            if (streamer) lines.push_back("stream " + streamer->status());
            if (!hidden && (rw != draw_w || rh != draw_h)) lines.push_back(fmt("render %dx%d scaled to display %dx%d", rw, rh, draw_w, draw_h));
            hud.draw(lines, rw, rh, hud_scale);
        }
        if (game.active() && hud_ok) {   // the game's own text is shown whether the diagnostic HUD is on or not
            std::vector<std::string> big;
            std::string top;
            int digit = 0;
            bool big_top = false;
            game.lines(t0 - t_start, big, big_top, top, digit);
            // The cat that was found gets a blinking frame (its box projected from the eye; a wash over the figure
            // would hide its face).
            float mark[4] = {1e9f, 1e9f, -1e9f, -1e9f};
            const float mark_alpha = game.catHighlight(t0 - t_start);
            if (mark_alpha > 0.f && cat_drag >= 0) {
                const ObjectDrag& cd = drags[static_cast<size_t>(cat_drag)];
                const Box3& b = cd.restBounds();
                for (int k = 0; k < 8; ++k) {
                    const float q[3] = {((k & 1) ? b.hi[0] : b.lo[0]) + cd.offset()[0], ((k & 2) ? b.hi[1] : b.lo[1]) + cd.offset()[1],
                                        ((k & 4) ? b.hi[2] : b.lo[2]) + cd.offset()[2]};
                    const float f = es.eye[2] / std::max(es.eye[2] - q[2], 1e-3f);
                    const float x = ((es.eye[0] + (q[0] - es.eye[0]) * f) / screen_w_m + 0.5f) * static_cast<float>(rw);
                    const float y = (0.5f - (es.eye[1] + (q[1] - es.eye[1]) * f) / screen_h_m) * static_cast<float>(rh);
                    mark[0] = std::min(mark[0], x);
                    mark[1] = std::min(mark[1], y);
                    mark[2] = std::max(mark[2], x);
                    mark[3] = std::max(mark[3], y);
                }
                const float grow = 0.012f * static_cast<float>(rh);
                mark[0] -= grow;
                mark[1] -= grow;
                mark[2] += grow;
                mark[3] += grow;
            }
            hud.drawOverlay(big, big_top, top, digit, game.curtain(t0 - t_start), rw, rh, std::max(1, rh / 540),
                            mark_alpha > 0.f ? mark : nullptr, mark_alpha);
        }
        if (touch && game_button && game.usable() && hud_ok)   // always there, also while the game is off
            hud.drawButton(game.active() ? "EXIT GAME" : "PLAY GAME", kBtn[0], kBtn[1], kBtn[2], kBtn[3], game.active(), rw, rh,
                           std::max(1, rh / 540));
        if (need_target && !hidden) {   // present the offscreen target (scaled if the sizes differ)
            glBindFramebuffer(GL_READ_FRAMEBUFFER, target.fbo);
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
            glBlitFramebuffer(0, 0, rw, rh, 0, 0, draw_w, draw_h, GL_COLOR_BUFFER_BIT, GL_LINEAR);
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
        }
        gpu.end();
        const double t1 = nowSeconds();
        if (streamer && streamer->connected()) {   // read back (waits for the GPU) and hand over to the encoder
            GLuint src = target.fbo;
            if (stream_small.fbo) {   // scale down on the GPU: less to read back, compress and send
                glBindFramebuffer(GL_READ_FRAMEBUFFER, target.fbo);
                glBindFramebuffer(GL_DRAW_FRAMEBUFFER, stream_small.fbo);
                glBlitFramebuffer(0, 0, rw, rh, 0, 0, stream_w, stream_h, GL_COLOR_BUFFER_BIT, GL_LINEAR);
                src = stream_small.fbo;
            }
            // Rows stay bottom-up as GL gives them; the JPEG encoder flips them for free.
            stream_buf.resize(static_cast<size_t>(stream_w) * stream_h * 4);
            glBindFramebuffer(GL_READ_FRAMEBUFFER, src);
            glReadBuffer(GL_COLOR_ATTACHMENT0);
            glPixelStorei(GL_PACK_ALIGNMENT, 1);
            glReadPixels(0, 0, stream_w, stream_h, GL_RGBA, GL_UNSIGNED_BYTE, stream_buf.data());
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
            if (glGetError() == GL_NO_ERROR) streamer->submit(stream_buf, stream_w, stream_h, true, nowSeconds() - t0);
        }
        // Audience view (second display): the desk from above, with what the player does.
        auto drawAudience = [&](int aw_full, int ah_full) {
            aimCamera(t0 - t_start);
            // Only the middle audience.area of the display is used (a projector's picture is not sharp to its edges)
            const int aw = std::max(16, static_cast<int>(aw_full * aux_area)), ah = std::max(16, static_cast<int>(ah_full * aux_area));
            const int ox = (aw_full - aw) / 2, oy = (ah_full - ah) / 2;   // (GL: from the lower left)
            // The scene is drawn at audience.render_scale into a texture, and only when something in it has changed
            // (an object, the cat, the camera), at most every audience.redraw_frames frames: it costs as much GPU
            // time as the window's own picture. The marks on top (eye, lines of sight) are new every time.
            const int sw = std::max(16, static_cast<int>(aw * aux_scale)), sh = std::max(16, static_cast<int>(ah * aux_scale));
            bool fresh = false;
            if (aux_target.width != sw || aux_target.height != sh) {
                std::string terr;
                aux_target.destroy();
                if (!aux_target.create(sw, sh, GL_RGBA8, terr)) {
                    fprintf(stderr, "warning: audience view: %s%c", terr.c_str(), 10);
                    aux_on = false;
                    return;
                }
                fresh = true;
            }
            const float span_w = cam_span * static_cast<float>(aw) / static_cast<float>(ah);
            static float last_move[kMaxObjects][4], last_away[kMaxObjects];
            static long last_frame = -1000000;
            const bool moved = cam_orbit || std::memcmp(last_move, rp.obj_move, sizeof last_move) != 0 ||
                               std::memcmp(last_away, rp.obj_away, sizeof last_away) != 0;
            // A new draw order for the camera: take one that is ready; start the next once it has turned 2 degrees.
            if (sort_job.valid() && sort_job.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
                std::string serr;
                if (renderer.uploadAltOrder(sort_job.get(), serr))
                    for (int k = 0; k < 3; ++k) sorted_dir[k] = sort_job_dir[k];
            }
            if (cam_orbit && !sort_job.valid() &&
                cam_rot[6] * sorted_dir[0] + cam_rot[7] * sorted_dir[1] + cam_rot[8] * sorted_dir[2] < 0.99939f) {
                for (int k = 0; k < 3; ++k) sort_job_dir[k] = cam_rot[6 + k];
                const float dir[3] = {cam_rot[6], cam_rot[7], cam_rot[8]};
                const SplatRenderer* sr = &renderer;
                sort_job = std::async(std::launch::async, [sr, dir]() { return sr->altOrder(dir); });
            }
            if (fresh || (moved && frame - last_frame >= aux_redraw)) {
                std::memcpy(last_move, rp.obj_move, sizeof last_move);
                std::memcpy(last_away, rp.obj_away, sizeof last_away);
                last_frame = frame;
                RenderParams ap = rp;   // the objects where they are now
                ap.width = sw;
                ap.height = sh;
                ap.eye[0] = 0.f, ap.eye[1] = 0.f, ap.eye[2] = cam_dist;
                ap.screen_w_m = span_w;
                ap.screen_h_m = cam_span;
                ap.view = true;
                ap.alt_order = true;
                for (int k = 0; k < 9; ++k) ap.view_rot[k] = drawn_rot[k] = cam_rot[k];
                for (int k = 0; k < 3; ++k) ap.view_origin[k] = cam_target[k];
                glBindFramebuffer(GL_FRAMEBUFFER, aux_target.fbo);
                glViewport(0, 0, sw, sh);
                glClearColor(0.05f, 0.055f, 0.07f, 1.f);
                glClear(GL_COLOR_BUFFER_BIT);
                renderer.draw(ap);
            }
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
            glViewport(0, 0, aw_full, ah_full);
            glClearColor(0.f, 0.f, 0.f, 1.f);
            glClear(GL_COLOR_BUFFER_BIT);
            glBindFramebuffer(GL_READ_FRAMEBUFFER, aux_target.fbo);
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
            glBlitFramebuffer(0, 0, sw, sh, ox, oy, ox + aw, oy + ah, GL_COLOR_BUFFER_BIT, GL_LINEAR);
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
            const float unit = std::max(1.f, ah / 600.f);
            const float hx = static_cast<float>(ox), hy = static_cast<float>(ah_full - oy - ah);   // top left of the area (y down)
            // the player's picture in the lower right corner
            const float iw = aux_inset.fbo ? 0.3f * aw : 0.f, ih = aux_inset.fbo ? iw * aux_inset.height / aux_inset.width : 0.f;
            const float im = 16.f * unit;
            if (aux_inset.fbo) {
                glBindFramebuffer(GL_READ_FRAMEBUFFER, aux_inset.fbo);
                glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
                glBlitFramebuffer(0, 0, aux_inset.width, aux_inset.height, static_cast<GLint>(ox + aw - im - iw), static_cast<GLint>(oy + im),
                                  static_cast<GLint>(ox + aw - im), static_cast<GLint>(oy + im + ih), GL_COLOR_BUFFER_BIT, GL_LINEAR);
                glBindFramebuffer(GL_FRAMEBUFFER, 0);
            }
            if (!hud_ok) return;
            const float ppm = static_cast<float>(aw) / span_w;
            auto proj = [&](const float p[3], float& px, float& py) {   // screen frame -> pixel (y down)
                float q[3];
                for (int r = 0; r < 3; ++r)
                    q[r] = drawn_rot[3 * r] * (p[0] - cam_target[0]) + drawn_rot[3 * r + 1] * (p[1] - cam_target[1]) +
                           drawn_rot[3 * r + 2] * (p[2] - cam_target[2]);
                if (!(q[2] < cam_dist - 1e-3f)) return false;
                const float f = cam_dist / (cam_dist - q[2]);
                px = hx + 0.5f * aw + q[0] * f * ppm;
                py = hy + 0.5f * ah - q[1] * f * ppm;
                return true;
            };
            static const float white[4] = {1.f, 1.f, 1.f, 0.95f}, orange[4] = {1.f, 0.62f, 0.2f, 1.f},
                               yellow_w[4] = {1.f, 0.85f, 0.45f, 1.f}, blue[4] = {0.35f, 0.75f, 1.f, 0.95f},
                               blue_fill[4] = {0.35f, 0.75f, 1.f, 0.10f}, grey[4] = {0.62f, 0.66f, 0.72f, 0.8f},
                               magenta[4] = {1.f, 0.4f, 0.9f, 1.f}, cat_hid[4] = {1.f, 0.85f, 0.2f, 1.f},
                               red[4] = {1.f, 0.3f, 0.25f, 1.f}, green[4] = {0.35f, 1.f, 0.4f, 1.f},
                               panel[4] = {0.03f, 0.035f, 0.05f, 0.85f};
            auto line3 = [&](const float a[3], const float b[3], float w, const float c[4]) {
                float x0, y0, x1, y1;
                if (proj(a, x0, y0) && proj(b, x1, y1)) hud.shapeLine(x0, y0, x1, y1, w, c);
            };
            hud.shapesBegin();
            // the range the eye may move in (eye_volume_max), grey
            if (scene.eye_volume_max.valid) {
                const Box3& v = scene.eye_volume_max;
                for (int a = 0; a < 8; ++a)
                    for (int bit = 0; bit < 3; ++bit) {
                        const int b = a | (1 << bit);
                        if (b == a) continue;
                        const float pa[3] = {(a & 1) ? v.hi[0] : v.lo[0], (a & 2) ? v.hi[1] : v.lo[1], (a & 4) ? v.hi[2] : v.lo[2]};
                        const float pb[3] = {(b & 1) ? v.hi[0] : v.lo[0], (b & 2) ? v.hi[1] : v.lo[1], (b & 4) ? v.hi[2] : v.lo[2]};
                        line3(pa, pb, 1.5f * unit, grey);
                    }
            }
            const float hw = 0.5f * screen_w_m, hh = 0.5f * screen_h_m;
            const float corner[4][3] = {{-hw, -hh, 0}, {hw, -hh, 0}, {hw, hh, 0}, {-hw, hh, 0}};
            // what the player sees: from the eye through the window's corners into the scene, blue
            const bool eye_ok = es.tracking || src_name == "mock";
            if (eye_ok && es.eye[2] > 0.02f) {
                const float zf = -0.55f * inv_scale;   // how far into the scene the lines are drawn (the back of the map)
                const float s = (es.eye[2] - zf) / es.eye[2];
                float far[4][3];
                for (int k = 0; k < 4; ++k)
                    for (int i = 0; i < 3; ++i) far[k][i] = es.eye[i] + (corner[k][i] - es.eye[i]) * s;
                float ex, ey, fx[4], fy[4];
                bool ok = proj(es.eye, ex, ey);
                for (int k = 0; k < 4; ++k) ok = proj(far[k], fx[k], fy[k]) && ok;
                if (ok) {
                    for (int k = 0; k < 4; ++k) hud.shapeTri(ex, ey, fx[k], fy[k], fx[(k + 1) % 4], fy[(k + 1) % 4], blue_fill);
                    for (int k = 0; k < 4; ++k) hud.shapeLine(ex, ey, fx[k], fy[k], 2.f * unit, blue);
                    for (int k = 0; k < 4; ++k) hud.shapeLine(fx[k], fy[k], fx[(k + 1) % 4], fy[(k + 1) % 4], 1.5f * unit, blue);
                }
            }
            // the window (the touch monitor), yellow
            for (int k = 0; k < 4; ++k) line3(corner[k], corner[(k + 1) % 4], 3.f * unit, yellow_w);
            // the webcam on the monitor's top edge and where it looks (along the screen's normal), magenta
            {
                const float cam[3] = {0.f, hh + 0.015f * inv_scale, 0.f};
                const float L = 0.12f * inv_scale, tx = 0.4537f, ty = 0.2552f;   // C270: 55 degrees diagonal, 16:9
                float c4[4][3];
                for (int k = 0; k < 4; ++k) {
                    const float sx = (k == 1 || k == 2) ? tx : -tx, sy = (k >= 2) ? ty : -ty;
                    c4[k][0] = cam[0] + L * sx, c4[k][1] = cam[1] + L * sy, c4[k][2] = cam[2] + L;
                }
                for (int k = 0; k < 4; ++k) {
                    line3(cam, c4[k], 1.5f * unit, magenta);
                    line3(c4[k], c4[(k + 1) % 4], 1.5f * unit, magenta);
                }
                float px, py;
                if (proj(cam, px, py)) {
                    hud.shapeRect(px - 5.f * unit, py - 5.f * unit, px + 5.f * unit, py + 5.f * unit, magenta);
                    hud.shapeText(px + 8.f * unit, py - 22.f * unit, "WEBCAM", static_cast<int>(unit), magenta);
                }
            }
            // the player's eye, orange, with its line to the window
            if (eye_ok) {
                float ex, ey;
                const float foot[3] = {es.eye[0], es.eye[1], 0.f};
                line3(es.eye, foot, 1.5f * unit, orange);
                if (proj(es.eye, ex, ey)) {
                    const float r = 9.f * unit;
                    hud.shapeTri(ex, ey - r, ex + r, ey, ex, ey + r, orange);
                    hud.shapeTri(ex, ey - r, ex, ey + r, ex - r, ey, orange);
                    hud.shapeText(ex + r + 4.f * unit, ey - 8.f * unit, "PLAYER", static_cast<int>(unit), orange);
                }
            }
            // the cat: a frame around it, yellow = hidden, red = in view, green = found
            if (game.active() && game.placed() && cat_drag >= 0) {
                const ObjectDrag& cd = drags[static_cast<size_t>(cat_drag)];
                const Box3& b = cd.restBounds();
                float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
                bool any = false;
                for (int c = 0; c < 8; ++c) {
                    const float p[3] = {((c & 1) ? b.hi[0] : b.lo[0]) + cd.offset()[0], ((c & 2) ? b.hi[1] : b.lo[1]) + cd.offset()[1],
                                        ((c & 4) ? b.hi[2] : b.lo[2]) + cd.offset()[2]};
                    float px, py;
                    if (!proj(p, px, py)) continue;
                    any = true;
                    x0 = std::min(x0, px), y0 = std::min(y0, py), x1 = std::max(x1, px), y1 = std::max(y1, py);
                }
                if (any) {
                    const float g = 6.f * unit, t = 2.5f * unit;
                    x0 -= g, y0 -= g, x1 += g, y1 += g;
                    const bool found = game.state() == HideSeekGame::kFound;
                    const bool seen = cat_run.exposed_since >= 0;
                    const float* col = found ? green : (seen ? red : cat_hid);
                    hud.shapeLine(x0, y0, x1, y0, t, col);
                    hud.shapeLine(x1, y0, x1, y1, t, col);
                    hud.shapeLine(x1, y1, x0, y1, t, col);
                    hud.shapeLine(x0, y1, x0, y0, t, col);
                    hud.shapeText(x0, y0 - 20.f * unit, found ? "CAT - FOUND" : (seen ? "CAT - SEEN" : "CAT"), static_cast<int>(unit), col);
                }
            }
            // legend and the state of the game, top left
            {
                const int ts = std::max(1, static_cast<int>(unit + 0.5f));
                const float lh = 22.f * unit, x = hx + 16.f * unit;
                float y = hy + 12.f * unit;
                std::string status = "AUDIENCE VIEW";
                if (game.active()) {
                    const double gt = t0 - t_start;
                    switch (game.state()) {
                        case HideSeekGame::kReady: status += " - CATCH THE CAT: waiting for the player"; break;
                        case HideSeekGame::kCountdown: status += " - the cat is hiding..."; break;
                        case HideSeekGame::kSeek: status += fmt(" - CATCH THE CAT  %.1f s", game.elapsed(gt)); break;
                        case HideSeekGame::kFound: status += fmt(" - SUCCESS!  %.2f s", game.lastTime()); break;
                        default: break;
                    }
                }
                struct Item {
                    const float* c;
                    const char* s;
                } items[] = {{orange, "PLAYER EYE"}, {yellow_w, "WINDOW (MONITOR)"}, {blue, "VISIBLE RANGE"},
                             {grey, "EYE RANGE"}, {magenta, "WEBCAM"}, {cat_hid, "CAT"}};
                float lw = 0;
                for (const Item& it : items) lw += (std::strlen(it.s) * 8.f * ts + 36.f * unit);
                const float pw = std::max(lw, static_cast<float>(status.size()) * 16.f * ts) + 2.f * x;
                hud.shapeRect(hx, hy, hx + pw, y + 2.f * lh + 16.f * unit, panel);
                hud.shapeText(x, y, status, 2 * ts, white);
                y += 2.f * lh - 4.f * unit;
                float cx = x;
                for (const Item& it : items) {
                    hud.shapeRect(cx, y + 6.f * unit, cx + 18.f * unit, y + 10.f * unit, it.c);
                    hud.shapeText(cx + 24.f * unit, y, it.s, ts, white);
                    cx += std::strlen(it.s) * 8.f * ts + 36.f * unit;
                }
            }
            // frame and title of the player's picture
            if (aux_inset.fbo) {
                const float x0 = hx + aw - im - iw, x1 = hx + aw - im, y1 = hy + ah - im, y0 = y1 - ih;   // (y down)
                hud.shapeLine(x0, y0, x1, y0, 2.f * unit, white);
                hud.shapeLine(x1, y0, x1, y1, 2.f * unit, white);
                hud.shapeLine(x1, y1, x0, y1, 2.f * unit, white);
                hud.shapeLine(x0, y1, x0, y0, 2.f * unit, white);
                hud.shapeRect(x0, y0 - 26.f * unit, x0 + 150.f * unit, y0, panel);
                hud.shapeText(x0 + 8.f * unit, y0 - 21.f * unit, "PLAYER'S VIEW", static_cast<int>(unit), white);
            }
            // the edge of the area used
            hud.shapeLine(hx, hy, hx + aw, hy, 1.f, grey);
            hud.shapeLine(hx + aw, hy, hx + aw, hy + ah, 1.f, grey);
            hud.shapeLine(hx + aw, hy + ah, hx, hy + ah, 1.f, grey);
            hud.shapeLine(hx, hy + ah, hx, hy, 1.f, grey);
            hud.shapesDraw(aw_full, ah_full);
            // Debugging without a look at the HDMI screen: GSW_AUX_PNG=file writes one picture of it (once, after
            // 10 s; and again whenever the file has been deleted)
            static const char* aux_png = std::getenv("GSW_AUX_PNG");
            static double aux_png_t = -1;
            if (aux_png && t0 - t_start > 10.0 && t0 - aux_png_t > 5.0 && access(aux_png, F_OK) != 0) {
                std::vector<uint8_t> px;
                if (readFramebufferRgba8(0, aw_full, ah_full, false, px) && writePng(aux_png, px.data(), aw_full, ah_full, 4, false))
                    fprintf(stderr, "audience view: picture written to %s\n", aux_png);
                aux_png_t = t0;
            }
        };
        if (hidden) glFinish();   // no swap on a hidden window: wait for the GPU so the timing is meaningful
        else {
            const bool aux_now = aux_on && frame % aux_every == 0;
            if (aux_now && aux_inset.fbo) {   // the player's picture, small, for the corner of the audience view
                glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
                glBindFramebuffer(GL_DRAW_FRAMEBUFFER, aux_inset.fbo);
                glBlitFramebuffer(0, 0, draw_w, draw_h, 0, 0, aux_inset.width, aux_inset.height, GL_COLOR_BUFFER_BIT, GL_LINEAR);
                glBindFramebuffer(GL_FRAMEBUFFER, 0);
            }
            // The window's picture goes to its display; while it waits for the vblank, the GPU draws the audience
            // view (drawn after the wait it would push the next window frame past its vblank).
            platform->swapStart();
            int aw = 0, ah = 0;
            if (aux_now && platform->auxBegin(aw, ah)) {
                drawAudience(aw, ah);
                platform->auxEnd();
            }
            platform->swapFinish();
        }
        if (stream_period > 0) {   // no vsync without a display: pace the loop to stream.fps
            const double wait = t0 + stream_period - nowSeconds();
            if (wait > 0) std::this_thread::sleep_for(std::chrono::duration<double>(wait));
        }
        const double t2 = nowSeconds();

        FrameStats fs;
        fs.frame = frame;
        fs.t = t0 - t_start;
        fs.cpu_ms = (t1 - t0) * 1e3;
        fs.sort_ms = sort_ms;
        fs.swap_ms = (t2 - t1) * 1e3;
        fs.frame_ms = (t2 - t0) * 1e3;
        fs.fps = fs.frame_ms > 0 ? 1000.0 / fs.frame_ms : 0;
        for (int i = 0; i < 3; ++i) {
            fs.eye[i] = es.eye[i];
            fs.eye_raw[i] = es.raw[i];
        }
        mapFromScreen(scene, es.eye, fs.eye_map);
        fs.eye_t = es.sample_t;
        fs.tracking = es.tracking;
        fs.limited = es.limited;
        fs.gaussians = renderer.count();
        fs.width = rw;
        fs.height = rh;
        if (recorder.hasSinks() && !drags.empty()) {   // audience view: where the objects are, the cat, the game
            const float* m = scene.map_from_screen;
            auto toMapDir = [&](const float v[3], float o[3]) {
                for (int r = 0; r < 3; ++r) o[r] = m[4 * r] * v[0] + m[4 * r + 1] * v[1] + m[4 * r + 2] * v[2];
            };
            std::string x = ",\"objs\":[";
            for (size_t k = 0; k < drags.size(); ++k) {
                const int id = drags[k].objectId();
                float om[3];
                toMapDir(rp.obj_move[id], om);
                x += fmt("%s[%d,%.4f,%.4f,%.4f,%.3f,%d]", k ? "," : "", id, om[0], om[1], om[2], rp.obj_away[id], drags[k].held() ? 1 : 0);
            }
            x += "]";
            if (game.active() && cat_drag >= 0) {
                const ObjectDrag& cd = drags[static_cast<size_t>(cat_drag)];
                const Box3& b = cd.restBounds();
                float c[3], cm[3], h[3], hm[3] = {0, 0, 0};
                for (int i = 0; i < 3; ++i) {
                    c[i] = 0.5f * (b.lo[i] + b.hi[i]) + cd.offset()[i];
                    h[i] = 0.5f * (b.hi[i] - b.lo[i]);
                }
                mapFromScreen(scene, c, cm);
                for (int r = 0; r < 3; ++r) hm[r] = std::fabs(m[4 * r]) * h[0] + std::fabs(m[4 * r + 1]) * h[1] + std::fabs(m[4 * r + 2]) * h[2];
                static const char* const names[] = {"off", "ready", "count", "seek", "found"};
                x += fmt(",\"cat\":[%.4f,%.4f,%.4f,%.4f,%.4f,%.4f],\"game\":{\"state\":\"%s\",\"t\":%.2f,\"best\":%.2f,"
                         "\"found\":%d,\"run\":%d,\"seen\":%d}",
                         cm[0], cm[1], cm[2], hm[0], hm[1], hm[2], names[game.state()], game.elapsed(t0 - t_start),
                         game.bestTime(), game.found(), cat_run.moving ? 1 : 0, cat_run.exposed_since >= 0 ? 1 : 0);
            }
            fs.extra = x;
        }
        // Collect finished GPU timer results first, so that live sinks carry the newest one.
        uint64_t gf = 0;
        double gms = 0;
        while (gpu.poll(gf, gms)) {
            recorder.resolveGpu(gf, gms);
            if (gms >= 0) hud_gpu_ms = hud_gpu_ms < 0 ? gms : 0.9 * hud_gpu_ms + 0.1 * gms;
        }
        recorder.push(fs, gpu.available());
        const double a = frame == 0 ? 1.0 : 0.1;
        hud_frame_ms += a * (fs.frame_ms - hud_frame_ms);
        hud_cpu_ms += a * (fs.cpu_ms - hud_cpu_ms);
        hud_fps = hud_frame_ms > 0 ? 1000.0 / hud_frame_ms : 0;

        ++frame;
        if (max_frames > 0 && static_cast<long>(frame) >= max_frames) running = false;
        if (opt.duration > 0 && (t2 - t_start) >= opt.duration) running = false;
    }
    glFinish();
    {   // collect late GPU timer results
        uint64_t gf = 0;
        double gms = 0;
        while (gpu.poll(gf, gms)) recorder.resolveGpu(gf, gms);
    }
    recorder.flush(true);
    if (touch) fprintf(stderr, "touch input: %s, %s\n", touch->status().c_str(), dragStatus().c_str());
    if (game.found() > 0) fprintf(stderr, "game: %d cats found, best %.2f s\n", game.found(), game.bestTime());
    if (streamer) fprintf(stderr, "stream: %s\n", streamer->status().c_str());

    if (!opt.screenshot.empty()) {
        std::vector<uint8_t> pixels;
        bool ok;
        if (need_target) {
            ok = target.readRgba8(pixels);   // last frame, including the HUD
        } else {
            // Direct path: the back buffer is undefined after a swap, so draw the last eye once more
            // (without HUD) and read the window back buffer before it is presented.
            renderScene(last_eye);
            glFinish();
            ok = readFramebufferRgba8(0, rw, rh, false, pixels);
        }
        if (!ok || !writePng(opt.screenshot, pixels.data(), rw, rh, 4, false))
            fprintf(stderr, "warning: cannot write %s\n", opt.screenshot.c_str());
    }

    // Drop warm-up frames from the summary (the GPU time of frame 0 is never used, see StatsRecorder).
    const size_t skip = frame > 20 ? 5 : (frame > 1 ? 1 : 0);
    const StatsRecorder::Summary sm = recorder.summary(skip);
    printf("{\"mode\":\"%s\",\"frames\":%llu,\"gaussians\":%u,\"size\":[%d,%d],\"drawable\":[%d,%d],\"fullscreen\":%s,"
           "\"eye_path\":\"%s\",\"sort\":\"%s\",\"extent_sigma\":%.4f,"
           "\"vsync\":%s,\"hidden\":%s,\"mean_frame_ms\":%.3f,\"median_frame_ms\":%.3f,\"p95_frame_ms\":%.3f,"
           "\"max_frame_ms\":%.3f,\"mean_cpu_ms\":%.3f,\"mean_gpu_ms\":%.3f,\"median_gpu_ms\":%.3f,\"fps_mean\":%.1f,"
           "\"gl_renderer\":\"%s\"}\n",
           bench ? "bench" : "interactive", static_cast<unsigned long long>(sm.frames), renderer.count(), rw, rh,
           draw_w, draw_h, wc.fullscreen ? "true" : "false", source->status().c_str(), sortName(sort_mode), rp.extent_sigma, platform->vsyncActive() ? "true" : "false", hidden ? "true" : "false",
           sm.mean_frame_ms, sm.median_frame_ms, sm.p95_frame_ms, sm.max_frame_ms, sm.mean_cpu_ms, sm.mean_gpu_ms,
           sm.median_gpu_ms, sm.mean_frame_ms > 0 ? 1000.0 / sm.mean_frame_ms : 0.0, gl_renderer ? gl_renderer : "?");
    return 0;
}
