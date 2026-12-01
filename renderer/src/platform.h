// Thin platform layer: window + OpenGL ES 3.0 context + input events + buffer swap.
// Everything else in the renderer only includes <GLES3/gl3.h>, so replacing SDL2 by GLFW or
// raw EGL/KMS on the board means re-implementing this one interface (see platform_sdl.cpp).
#pragma once
#include <memory>
#include <string>
#include <vector>

namespace gsw {

struct WindowConfig {
    int width = 1280;
    int height = 720;
    bool fullscreen = false;
    // Fullscreen only. false: borderless window at the CURRENT display mode (no mode switch; the
    // caller scales). true: ask the display for the mode closest to mode_w x mode_h (real scan-out
    // at that resolution, no scaling blit); falls back to the current mode if that fails.
    bool fullscreen_mode_switch = false;
    int mode_w = 0, mode_h = 0;
    bool hidden = false;      // never mapped: offscreen / automated runs render into an FBO
    bool vsync = true;
    bool no_focus = false;    // test aid (X11): unmanaged window that never takes the keyboard focus
    int depth_bits = 0;       // C4 (virtual objects) will ask for a depth buffer
    std::string title = "gs_window";
};

// Platform-independent key codes: printable keys are their lower-case ASCII code.
enum Key : int {
    kKeyEscape = 256,
    kKeyLeft,
    kKeyRight,
    kKeyUp,
    kKeyDown,
    kKeyPageUp,
    kKeyPageDown,
    kKeySpace = ' ',
};

struct InputState {
    bool quit = false;
    bool resized = false;             // the drawable size changed since the last poll
    std::vector<int> pressed;         // key-down events since the last poll (no auto-repeat)
    bool down[512] = {};              // current key state, indexed by Key
    bool mouse_left = false;
    float mouse_dx = 0, mouse_dy = 0; // motion since the last poll [px], +y down
    float wheel = 0;                  // wheel steps since the last poll
    bool isDown(int key) const { return key >= 0 && key < 512 && down[key]; }
};

class Platform {
public:
    virtual ~Platform() = default;
    virtual bool init(const WindowConfig& cfg, std::string& err) = 0;
    // Updates `in` (per-poll fields are reset first).
    virtual void poll(InputState& in) = 0;
    virtual void swap() = 0;
    virtual void drawableSize(int& w, int& h) = 0;
    virtual bool vsyncActive() const = 0;
    virtual const char* name() const = 0;

    // A second display next to the window (the board: the audience view on HDMI while the window is the USB-C
    // monitor). auxInit: take the other connected display, at the mode closest to w x h. auxBegin: its surface
    // becomes the one drawn to (false = not now: there is none, or its last picture is not shown yet); auxEnd:
    // show what was drawn (without waiting for the vblank) and make the window's surface current again.
    virtual bool auxInit(int w, int h, std::string& err) {
        (void)w, (void)h;
        err = "no second display on this platform";
        return false;
    }
    virtual bool auxBegin(int& w, int& h) {
        (void)w, (void)h;
        return false;
    }
    virtual void auxEnd() {}
    // swap() in two halves, so that the second display can be drawn while the window's new picture waits for its
    // vblank (the GPU would sit idle meanwhile): swapStart() hands the picture over, swapFinish() waits until it
    // is shown.
    virtual void swapStart() { swap(); }
    virtual void swapFinish() {}
};

std::unique_ptr<Platform> createPlatform();

}  // namespace gsw
