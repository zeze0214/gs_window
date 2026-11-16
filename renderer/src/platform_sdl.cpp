// SDL2 implementation of the platform layer (OpenGL ES 3.0 context).
#include "platform.h"

#include <SDL.h>

#include <cstdio>

namespace gsw {
namespace {

int mapKey(SDL_Keycode k) {
    switch (k) {
        case SDLK_ESCAPE: return kKeyEscape;
        case SDLK_LEFT: return kKeyLeft;
        case SDLK_RIGHT: return kKeyRight;
        case SDLK_UP: return kKeyUp;
        case SDLK_DOWN: return kKeyDown;
        case SDLK_PAGEUP: return kKeyPageUp;
        case SDLK_PAGEDOWN: return kKeyPageDown;
        default: break;
    }
    if (k >= 32 && k < 127) return static_cast<int>(k);   // SDL keycodes are lower-case ASCII
    return -1;
}

class SdlPlatform final : public Platform {
public:
    ~SdlPlatform() override {
        if (ctx_) SDL_GL_DeleteContext(ctx_);
        if (win_) SDL_DestroyWindow(win_);
        if (inited_) SDL_Quit();
    }

    bool init(const WindowConfig& cfg, std::string& err) override {
        SDL_SetHint(SDL_HINT_NO_SIGNAL_HANDLERS, "0");
        if (SDL_Init(SDL_INIT_VIDEO) != 0) {
            err = std::string("SDL_Init: ") + SDL_GetError();
            return false;
        }
        inited_ = true;
        SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_ES);
        SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3);
        SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 0);
        SDL_GL_SetAttribute(SDL_GL_RED_SIZE, 8);
        SDL_GL_SetAttribute(SDL_GL_GREEN_SIZE, 8);
        SDL_GL_SetAttribute(SDL_GL_BLUE_SIZE, 8);
        // No alpha in the window surface: the blend never reads destination alpha, and a compositor
        // or KMS plane that honours alpha would otherwise show the coverage alpha as transparency.
        SDL_GL_SetAttribute(SDL_GL_ALPHA_SIZE, 0);
        SDL_GL_SetAttribute(SDL_GL_DEPTH_SIZE, cfg.depth_bits);
        SDL_GL_SetAttribute(SDL_GL_STENCIL_SIZE, 0);
        SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
        SDL_GL_SetAttribute(SDL_GL_FRAMEBUFFER_SRGB_CAPABLE, 0);   // colours are written as-is (no sRGB encode)

        Uint32 flags = SDL_WINDOW_OPENGL;
        if (cfg.hidden) flags |= SDL_WINDOW_HIDDEN;
        else if (cfg.fullscreen) flags |= (cfg.fullscreen_mode_switch ? SDL_WINDOW_FULLSCREEN : SDL_WINDOW_FULLSCREEN_DESKTOP);
        else if (cfg.no_focus) flags |= SDL_WINDOW_TOOLTIP;   // override-redirect on X11: no focus, no decorations
        const int pos = cfg.no_focus ? 40 : SDL_WINDOWPOS_UNDEFINED;
        int w = cfg.width, h = cfg.height;
        SDL_DisplayMode want{}, got{};
        bool have_mode = false;
        if (cfg.fullscreen && cfg.fullscreen_mode_switch && !cfg.hidden) {
            // Real mode switch: pick the display mode closest to the requested resolution.
            want.w = cfg.mode_w;
            want.h = cfg.mode_h;
            have_mode = SDL_GetClosestDisplayMode(0, &want, &got) != nullptr;
            if (have_mode) {
                w = got.w;
                h = got.h;
            } else {
                fprintf(stderr, "warning: no display mode close to %dx%d (%s); using the current mode\n", cfg.mode_w,
                        cfg.mode_h, SDL_GetError());
                flags |= SDL_WINDOW_FULLSCREEN_DESKTOP;
            }
        }
        win_ = SDL_CreateWindow(cfg.title.c_str(), pos, pos, w, h, flags);
        if (!win_) {
            err = std::string("SDL_CreateWindow: ") + SDL_GetError();
            return false;
        }
        if (have_mode && SDL_SetWindowDisplayMode(win_, &got) != 0)
            fprintf(stderr, "warning: SDL_SetWindowDisplayMode(%dx%d): %s\n", got.w, got.h, SDL_GetError());
        ctx_ = SDL_GL_CreateContext(win_);
        if (!ctx_) {
            err = std::string("SDL_GL_CreateContext (OpenGL ES 3.0): ") + SDL_GetError();
            return false;
        }
        SDL_GL_MakeCurrent(win_, ctx_);
        vsync_ = false;
        if (cfg.vsync && !cfg.hidden) vsync_ = (SDL_GL_SetSwapInterval(1) == 0);
        else SDL_GL_SetSwapInterval(0);
        if (cfg.fullscreen && !cfg.hidden) SDL_ShowCursor(SDL_DISABLE);
        hidden_ = cfg.hidden;
        return true;
    }

    void poll(InputState& in) override {
        in.pressed.clear();
        in.mouse_dx = in.mouse_dy = in.wheel = 0;
        in.resized = false;
        SDL_Event e;
        while (SDL_PollEvent(&e)) {
            switch (e.type) {
                case SDL_QUIT: in.quit = true; break;
                case SDL_WINDOWEVENT:
                    if (e.window.event == SDL_WINDOWEVENT_SIZE_CHANGED) in.resized = true;
                    break;
                case SDL_KEYDOWN:
                case SDL_KEYUP: {
                    const int k = mapKey(e.key.keysym.sym);
                    if (k < 0) break;
                    in.down[k] = (e.type == SDL_KEYDOWN);
                    if (e.type == SDL_KEYDOWN && !e.key.repeat) in.pressed.push_back(k);
                    break;
                }
                case SDL_MOUSEBUTTONDOWN:
                case SDL_MOUSEBUTTONUP:
                    if (e.button.button == SDL_BUTTON_LEFT) in.mouse_left = (e.type == SDL_MOUSEBUTTONDOWN);
                    break;
                case SDL_MOUSEMOTION:
                    in.mouse_dx += static_cast<float>(e.motion.xrel);
                    in.mouse_dy += static_cast<float>(e.motion.yrel);
                    break;
                case SDL_MOUSEWHEEL: in.wheel += static_cast<float>(e.wheel.y); break;
                default: break;
            }
        }
    }

    void swap() override {
        if (!hidden_) SDL_GL_SwapWindow(win_);
    }
    void drawableSize(int& w, int& h) override { SDL_GL_GetDrawableSize(win_, &w, &h); }
    bool vsyncActive() const override { return vsync_; }
    const char* name() const override { return "SDL2"; }

private:
    SDL_Window* win_ = nullptr;
    SDL_GLContext ctx_ = nullptr;
    bool inited_ = false, vsync_ = false, hidden_ = false;
};

}  // namespace

std::unique_ptr<Platform> createPlatformSdl() { return std::make_unique<SdlPlatform>(); }

}  // namespace gsw
