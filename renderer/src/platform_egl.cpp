// Board platform: raw EGL on a GBM device (DRM node), no window system.
//
// Why: on the Rubik Pi 3 (Adreno 643, driver 0855.3) the SDL2 "offscreen" video driver crashes inside
// libGLESv2_adreno while creating the context, EGL_DEFAULT_DISPLAY does not initialise, the
// surfaceless platform falls back to llvmpipe, and the stock Weston session does not come up.
// eglGetPlatformDisplay(EGL_PLATFORM_GBM_KHR) on /dev/dri/card0 gives a working hardware context
// (measured 2026-11-16, renderer/cross/probe).
//
// Two modes:
//   hidden runs (--offscreen, --batch, --bench, --hidden, --print-gl): a small pbuffer; the renderer
//     draws into its own FBO.
//   display runs: KMS scan-out. A GBM surface is the EGL window; every swap() locks the front
//     buffer and page-flips it onto the CRTC (the flip is synchronised to vblank, so vsync is always
//     on). There is no "windowed" mode: the drawable is the display mode. With
//     --fullscreen-mode-switch the mode closest to screen.resolution_px is set (1:1 scan-out),
//     otherwise the connector's preferred mode is used and the renderer scales with one blit.
//     Needs DRM master, i.e. no compositor may be running on the card.
//
// Selected with GSW_PLATFORM=egl (see platform.cpp). GSW_DRM_DEVICE overrides /dev/dri/card0.
// Input: none (no keyboard handling); SIGINT / SIGTERM end the run and restore the previous CRTC.
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <gbm.h>
#include <xf86drm.h>
#include <xf86drmMode.h>

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "platform.h"

#ifndef EGL_PLATFORM_GBM_KHR
#define EGL_PLATFORM_GBM_KHR 0x31D7
#endif

namespace gsw {
namespace {

volatile sig_atomic_t g_quit = 0;
void onQuitSignal(int) { g_quit = 1; }

std::string eglErr(const char* what) {
    char buf[96];
    snprintf(buf, sizeof buf, "%s failed (EGL error 0x%x)", what, static_cast<unsigned>(eglGetError()));
    return buf;
}

// Page-flip event: the user data is the "flip pending" flag of the display that flipped.
void onPageFlip(int, unsigned, unsigned, unsigned, void* pending) { *static_cast<bool*>(pending) = false; }

void destroyFb(gbm_bo* bo, void* data) {
    const uint32_t fb = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(data));
    if (fb) drmModeRmFB(gbm_device_get_fd(gbm_bo_get_device(bo)), fb);
}

class EglGbmPlatform : public Platform {
public:
    ~EglGbmPlatform() override {
        if (dpy_ != EGL_NO_DISPLAY) {
            eglMakeCurrent(dpy_, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
            if (aux_surf_ != EGL_NO_SURFACE) eglDestroySurface(dpy_, aux_surf_);
            if (surf_ != EGL_NO_SURFACE) eglDestroySurface(dpy_, surf_);
            if (ctx_ != EGL_NO_CONTEXT) eglDestroyContext(dpy_, ctx_);
        }
        if (saved_crtc_) {   // put the previous picture (console) back
            drmModeSetCrtc(fd_, saved_crtc_->crtc_id, saved_crtc_->buffer_id, saved_crtc_->x, saved_crtc_->y, &connector_id_, 1,
                           &saved_crtc_->mode);
            drmModeFreeCrtc(saved_crtc_);
        }
        if (aux_saved_crtc_) {
            drmModeSetCrtc(fd_, aux_saved_crtc_->crtc_id, aux_saved_crtc_->buffer_id, aux_saved_crtc_->x, aux_saved_crtc_->y,
                           &aux_connector_, 1, &aux_saved_crtc_->mode);
            drmModeFreeCrtc(aux_saved_crtc_);
        }
        if (aux_pending_bo_) gbm_surface_release_buffer(aux_gbm_surf_, aux_pending_bo_);
        if (aux_shown_bo_) gbm_surface_release_buffer(aux_gbm_surf_, aux_shown_bo_);
        if (aux_gbm_surf_) gbm_surface_destroy(aux_gbm_surf_);
        if (wait_bo_) gbm_surface_release_buffer(gbm_surf_, wait_bo_);
        if (shown_bo_) gbm_surface_release_buffer(gbm_surf_, shown_bo_);
        if (gbm_surf_) gbm_surface_destroy(gbm_surf_);
        if (dpy_ != EGL_NO_DISPLAY) eglTerminate(dpy_);
        if (gbm_) gbm_device_destroy(gbm_);
        if (fd_ >= 0) close(fd_);
    }

    bool init(const WindowConfig& cfg, std::string& err) override {
        hidden_ = cfg.hidden;
        const char* node = getenv("GSW_DRM_DEVICE");
        if (!node || !*node) node = "/dev/dri/card0";
        fd_ = open(node, O_RDWR | O_CLOEXEC);
        if (fd_ < 0) {
            err = std::string("cannot open ") + node + ": " + strerror(errno);
            return false;
        }
        if (!hidden_ && !pickOutput(cfg, err)) return false;
        gbm_ = gbm_create_device(fd_);
        if (!gbm_) {
            err = std::string("gbm_create_device failed on ") + node;
            return false;
        }
        dpy_ = eglGetPlatformDisplay(EGL_PLATFORM_GBM_KHR, gbm_, nullptr);
        if (dpy_ == EGL_NO_DISPLAY) {
            err = eglErr("eglGetPlatformDisplay(GBM)");
            return false;
        }
        EGLint major = 0, minor = 0;
        if (!eglInitialize(dpy_, &major, &minor)) {
            err = eglErr("eglInitialize");
            return false;
        }
        if (!eglBindAPI(EGL_OPENGL_ES_API)) {
            err = eglErr("eglBindAPI");
            return false;
        }
        EGLConfig config = nullptr;
        if (!chooseConfig(cfg, config, err)) return false;
        config_ = config;
        const EGLint ctx_attr[] = {EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 0, EGL_NONE};
        ctx_ = eglCreateContext(dpy_, config, EGL_NO_CONTEXT, ctx_attr);
        if (ctx_ == EGL_NO_CONTEXT) {
            err = eglErr("eglCreateContext (OpenGL ES 3.0)");
            return false;
        }
        if (hidden_) {
            w_ = cfg.width > 0 ? cfg.width : 64;
            h_ = cfg.height > 0 ? cfg.height : 64;
            const EGLint pb_attr[] = {EGL_WIDTH, w_, EGL_HEIGHT, h_, EGL_NONE};
            surf_ = eglCreatePbufferSurface(dpy_, config, pb_attr);
            if (surf_ == EGL_NO_SURFACE) {
                err = eglErr("eglCreatePbufferSurface");
                return false;
            }
        } else {
            w_ = mode_.hdisplay;
            h_ = mode_.vdisplay;
            gbm_surf_ = gbm_surface_create(gbm_, static_cast<uint32_t>(w_), static_cast<uint32_t>(h_), GBM_FORMAT_XRGB8888,
                                           GBM_BO_USE_SCANOUT | GBM_BO_USE_RENDERING);
            if (!gbm_surf_) {
                err = "gbm_surface_create (XRGB8888, scanout) failed";
                return false;
            }
            surf_ = eglCreateWindowSurface(dpy_, config, reinterpret_cast<EGLNativeWindowType>(gbm_surf_), nullptr);
            if (surf_ == EGL_NO_SURFACE) {
                err = eglErr("eglCreateWindowSurface (GBM surface)");
                return false;
            }
            struct sigaction sa {};
            sa.sa_handler = onQuitSignal;
            sigaction(SIGINT, &sa, nullptr);
            sigaction(SIGTERM, &sa, nullptr);
        }
        if (!eglMakeCurrent(dpy_, surf_, surf_, ctx_)) {
            err = eglErr("eglMakeCurrent");
            return false;
        }
        if (!hidden_) {
            eglSwapInterval(dpy_, 0);   // pacing is done by the page flip, not by eglSwapBuffers
            fprintf(stderr, "KMS: connector %u, CRTC %u, mode %dx%d @ %d Hz (%s)\n", connector_id_, crtc_id_, w_, h_,
                    static_cast<int>(mode_.vrefresh), mode_.name);
        }
        return true;
    }

    void poll(InputState& in) override {
        in.pressed.clear();
        in.mouse_dx = in.mouse_dy = in.wheel = 0;
        in.resized = false;
        if (g_quit) in.quit = true;
    }

    void swap() override {
        swapStart();
        swapFinish();
    }

    void swapFinish() override {
        if (!wait_bo_) return;
        drmEventContext ev{};
        ev.version = 2;
        ev.page_flip_handler = onPageFlip;   // (also takes the second display's flips)
        while (flip_pending_ && !g_quit) {   // wait for the vblank at which the new buffer is shown
            pollfd pfd{fd_, POLLIN, 0};
            const int r = ::poll(&pfd, 1, 1000);
            if (r > 0) drmHandleEvent(fd_, &ev);
            else if (r == 0) {
                failOnce("page flip event timed out after 1 s");
                flip_pending_ = false;
            } else if (errno != EINTR) {
                flip_pending_ = false;
            }
        }
        if (shown_bo_) gbm_surface_release_buffer(gbm_surf_, shown_bo_);
        shown_bo_ = wait_bo_;
        wait_bo_ = nullptr;
    }

    void swapStart() override {
        if (hidden_) return;   // hidden runs never present; main() calls glFinish() instead
        if (wait_bo_) swapFinish();   // (a swapStart without its swapFinish)
        if (!eglSwapBuffers(dpy_, surf_)) {
            failOnce(eglErr("eglSwapBuffers").c_str());
            return;
        }
        gbm_bo* bo = gbm_surface_lock_front_buffer(gbm_surf_);
        if (!bo) {
            failOnce("gbm_surface_lock_front_buffer returned no buffer");
            return;
        }
        const uint32_t fb = framebufferFor(bo);
        if (!fb) {
            gbm_surface_release_buffer(gbm_surf_, bo);
            return;
        }
        if (!mode_set_) {
            if (drmModeSetCrtc(fd_, crtc_id_, fb, 0, 0, &connector_id_, 1, &mode_) != 0) {
                failOnce((std::string("drmModeSetCrtc: ") + strerror(errno) + " (is a compositor holding the display?)").c_str());
                gbm_surface_release_buffer(gbm_surf_, bo);
                g_quit = 1;
                return;
            }
            mode_set_ = true;
            if (shown_bo_) gbm_surface_release_buffer(gbm_surf_, shown_bo_);
            shown_bo_ = bo;
            return;
        }
        flip_pending_ = true;
        if (drmModePageFlip(fd_, crtc_id_, fb, DRM_MODE_PAGE_FLIP_EVENT, &flip_pending_) != 0) {
            flip_pending_ = false;
            failOnce((std::string("drmModePageFlip: ") + strerror(errno)).c_str());
            gbm_surface_release_buffer(gbm_surf_, bo);
            return;
        }
        wait_bo_ = bo;   // swapFinish() waits for the vblank at which it is shown
    }

    void drawableSize(int& w, int& h) override {
        w = w_;
        h = h_;
    }
    bool vsyncActive() const override { return !hidden_; }
    const char* name() const override { return hidden_ ? "EGL + GBM (headless)" : "EGL + GBM + KMS scan-out"; }

    // Second display: another connected connector on its own CRTC, its own GBM surface, the same GL context.
    bool auxInit(int want_w, int want_h, std::string& err) override {
        if (hidden_ || !gbm_ || aux_surf_ != EGL_NO_SURFACE) {
            err = hidden_ ? "no display (hidden run)" : "already set up";
            return false;
        }
        drmModeRes* res = drmModeGetResources(fd_);
        if (!res) {
            err = std::string("drmModeGetResources: ") + strerror(errno);
            return false;
        }
        drmModeConnector* con = nullptr;
        for (int i = 0; i < res->count_connectors && !con; ++i) {
            drmModeConnector* c = drmModeGetConnector(fd_, res->connectors[i]);
            if (!c) continue;
            if (c->connector_id != connector_id_ && c->connection == DRM_MODE_CONNECTED && c->count_modes > 0 &&
                c->connector_type != DRM_MODE_CONNECTOR_WRITEBACK)
                con = c;
            else
                drmModeFreeConnector(c);
        }
        if (!con) {
            drmModeFreeResources(res);
            err = "no second display connected";
            return false;
        }
        aux_connector_ = con->connector_id;
        int pick = 0;   // closest to the size asked for, then to 60 Hz
        long best_cost = -1;
        for (int i = 0; i < con->count_modes; ++i) {
            const drmModeModeInfo& m = con->modes[i];
            if (m.flags & DRM_MODE_FLAG_INTERLACE) continue;
            const long dw = m.hdisplay - want_w, dh = m.vdisplay - want_h, dr = static_cast<long>(m.vrefresh) - 60;
            const long cost = (dw * dw + dh * dh) * 1000 + dr * dr;
            if (best_cost < 0 || cost < best_cost) {
                best_cost = cost;
                pick = i;
            }
        }
        aux_mode_ = con->modes[pick];
        aux_crtc_ = 0;
        for (int i = 0; i < con->count_encoders && !aux_crtc_; ++i) {
            drmModeEncoder* e = drmModeGetEncoder(fd_, con->encoders[i]);
            if (!e) continue;
            for (int k = 0; k < res->count_crtcs && !aux_crtc_; ++k)
                if ((e->possible_crtcs & (1u << k)) && res->crtcs[k] != crtc_id_) aux_crtc_ = res->crtcs[k];
            drmModeFreeEncoder(e);
        }
        const unsigned type = con->connector_type;
        drmModeFreeConnector(con);
        drmModeFreeResources(res);
        if (!aux_crtc_) {
            err = "no free CRTC for the second display";
            return false;
        }
        aux_w_ = aux_mode_.hdisplay;
        aux_h_ = aux_mode_.vdisplay;
        aux_gbm_surf_ = gbm_surface_create(gbm_, static_cast<uint32_t>(aux_w_), static_cast<uint32_t>(aux_h_), GBM_FORMAT_XRGB8888,
                                           GBM_BO_USE_SCANOUT | GBM_BO_USE_RENDERING);
        if (!aux_gbm_surf_) {
            err = "gbm_surface_create for the second display failed";
            return false;
        }
        aux_surf_ = eglCreateWindowSurface(dpy_, config_, reinterpret_cast<EGLNativeWindowType>(aux_gbm_surf_), nullptr);
        if (aux_surf_ == EGL_NO_SURFACE) {
            err = eglErr("eglCreateWindowSurface (second display)");
            gbm_surface_destroy(aux_gbm_surf_);
            aux_gbm_surf_ = nullptr;
            return false;
        }
        aux_saved_crtc_ = drmModeGetCrtc(fd_, aux_crtc_);
        fprintf(stderr, "KMS: second display: connector %u (%s), CRTC %u, mode %dx%d @ %d Hz\n", aux_connector_,
                type == DRM_MODE_CONNECTOR_HDMIA || type == DRM_MODE_CONNECTOR_HDMIB ? "HDMI" : "DP", aux_crtc_, aux_w_, aux_h_,
                static_cast<int>(aux_mode_.vrefresh));
        return true;
    }

    bool auxBegin(int& w, int& h) override {
        if (aux_surf_ == EGL_NO_SURFACE || aux_failed_) return false;
        if (aux_pending_) {   // take a flip event that came in meanwhile, without waiting
            pollfd pfd{fd_, POLLIN, 0};
            if (::poll(&pfd, 1, 0) > 0) {
                drmEventContext ev{};
                ev.version = 2;
                ev.page_flip_handler = onPageFlip;
                drmHandleEvent(fd_, &ev);
            }
            if (aux_pending_) return false;   // its last picture is not on the screen yet: skip this one
        }
        if (aux_pending_bo_) {   // the flip is done: the buffer shown before is free again
            if (aux_shown_bo_) gbm_surface_release_buffer(aux_gbm_surf_, aux_shown_bo_);
            aux_shown_bo_ = aux_pending_bo_;
            aux_pending_bo_ = nullptr;
        }
        if (!eglMakeCurrent(dpy_, aux_surf_, aux_surf_, ctx_)) {
            auxFail(eglErr("eglMakeCurrent (second display)").c_str());
            return false;
        }
        w = aux_w_;
        h = aux_h_;
        return true;
    }

    void auxEnd() override {
        if (!eglSwapBuffers(dpy_, aux_surf_)) {
            auxFail(eglErr("eglSwapBuffers (second display)").c_str());
        } else if (gbm_bo* bo = gbm_surface_lock_front_buffer(aux_gbm_surf_)) {
            const uint32_t fb = framebufferFor(bo);
            if (!fb) {
                gbm_surface_release_buffer(aux_gbm_surf_, bo);
            } else if (!aux_mode_set_) {
                if (drmModeSetCrtc(fd_, aux_crtc_, fb, 0, 0, &aux_connector_, 1, &aux_mode_) != 0) {
                    auxFail((std::string("drmModeSetCrtc (second display): ") + strerror(errno)).c_str());
                    gbm_surface_release_buffer(aux_gbm_surf_, bo);
                } else {
                    aux_mode_set_ = true;
                    aux_shown_bo_ = bo;
                }
            } else {
                aux_pending_ = true;
                if (drmModePageFlip(fd_, aux_crtc_, fb, DRM_MODE_PAGE_FLIP_EVENT, &aux_pending_) != 0) {
                    aux_pending_ = false;
                    auxFail((std::string("drmModePageFlip (second display): ") + strerror(errno)).c_str());
                    gbm_surface_release_buffer(aux_gbm_surf_, bo);
                } else {
                    aux_pending_bo_ = bo;
                }
            }
        }
        eglMakeCurrent(dpy_, surf_, surf_, ctx_);
    }

private:
    void auxFail(const char* msg) {   // the window goes on without the second display
        fprintf(stderr, "error: %s: no more pictures on the second display\n", msg);
        aux_failed_ = true;
    }

    void failOnce(const char* msg) {
        if (!warned_) fprintf(stderr, "error: %s\n", msg);
        warned_ = true;
    }

    // Connected connector, its mode and a CRTC that can drive it. Which one if several are connected:
    // GSW_CONNECTOR=DP or HDMI (a touch monitor on USB-C is "DP"), else HDMI first.
    bool pickOutput(const WindowConfig& cfg, std::string& err) {
        drmModeRes* res = drmModeGetResources(fd_);
        if (!res) {
            err = std::string("drmModeGetResources: ") + strerror(errno);
            return false;
        }
        const char* want_env = getenv("GSW_CONNECTOR");
        const std::string want = want_env ? want_env : "";
        auto preferred = [&](const drmModeConnector* c) {
            const bool hdmi = c->connector_type == DRM_MODE_CONNECTOR_HDMIA || c->connector_type == DRM_MODE_CONNECTOR_HDMIB;
            const bool dp = c->connector_type == DRM_MODE_CONNECTOR_DisplayPort || c->connector_type == DRM_MODE_CONNECTOR_eDP;
            if (want == "DP" || want == "dp") return dp;
            return hdmi;
        };
        drmModeConnector* best = nullptr;
        for (int i = 0; i < res->count_connectors; ++i) {
            drmModeConnector* c = drmModeGetConnector(fd_, res->connectors[i]);
            if (!c) continue;
            const bool usable = c->connection == DRM_MODE_CONNECTED && c->count_modes > 0 && c->connector_type != DRM_MODE_CONNECTOR_WRITEBACK;
            if (usable && (!best || (preferred(c) && !preferred(best)))) {
                if (best) drmModeFreeConnector(best);
                best = c;
            } else {
                drmModeFreeConnector(c);
            }
        }
        if (!best) {
            drmModeFreeResources(res);
            err = "no connected display (HDMI / DP) with a mode";
            return false;
        }
        connector_id_ = best->connector_id;
        // Mode: closest to the requested size (then closest to 60 Hz) for a mode switch, otherwise the preferred mode.
        int pick = 0;
        if (cfg.fullscreen_mode_switch && cfg.mode_w > 0 && cfg.mode_h > 0) {
            long best_cost = -1;
            for (int i = 0; i < best->count_modes; ++i) {
                const drmModeModeInfo& m = best->modes[i];
                if (m.flags & DRM_MODE_FLAG_INTERLACE) continue;
                const long dw = m.hdisplay - cfg.mode_w, dh = m.vdisplay - cfg.mode_h;
                const long dr = static_cast<long>(m.vrefresh) - 60;
                const long cost = (dw * dw + dh * dh) * 1000 + dr * dr;
                if (best_cost < 0 || cost < best_cost) {
                    best_cost = cost;
                    pick = i;
                }
            }
        } else {
            for (int i = 0; i < best->count_modes; ++i)
                if (best->modes[i].type & DRM_MODE_TYPE_PREFERRED) {
                    pick = i;
                    break;
                }
        }
        mode_ = best->modes[pick];
        // CRTC: the one already driving the connector, else the first one an encoder of the connector can use.
        crtc_id_ = 0;
        if (best->encoder_id) {
            if (drmModeEncoder* e = drmModeGetEncoder(fd_, best->encoder_id)) {
                crtc_id_ = e->crtc_id;
                drmModeFreeEncoder(e);
            }
        }
        for (int i = 0; i < best->count_encoders && !crtc_id_; ++i) {
            drmModeEncoder* e = drmModeGetEncoder(fd_, best->encoders[i]);
            if (!e) continue;
            for (int k = 0; k < res->count_crtcs && !crtc_id_; ++k)
                if (e->possible_crtcs & (1u << k)) crtc_id_ = res->crtcs[k];
            drmModeFreeEncoder(e);
        }
        drmModeFreeConnector(best);
        drmModeFreeResources(res);
        if (!crtc_id_) {
            err = "no CRTC for the connected display";
            return false;
        }
        saved_crtc_ = drmModeGetCrtc(fd_, crtc_id_);
        return true;
    }

    bool chooseConfig(const WindowConfig& cfg, EGLConfig& out, std::string& err) {
        const EGLint attr[] = {EGL_SURFACE_TYPE, hidden_ ? EGL_PBUFFER_BIT : EGL_WINDOW_BIT,
                               EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
                               EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8,
                               EGL_DEPTH_SIZE, cfg.depth_bits, EGL_NONE};
        EGLConfig configs[64];
        EGLint n = 0;
        if (!eglChooseConfig(dpy_, attr, configs, 64, &n) || n < 1) {
            err = eglErr("eglChooseConfig (ES3, RGB888)");
            return false;
        }
        out = configs[0];
        if (!hidden_) {   // prefer the config whose native visual is the scan-out format
            for (EGLint i = 0; i < n; ++i) {
                EGLint visual = 0;
                if (eglGetConfigAttrib(dpy_, configs[i], EGL_NATIVE_VISUAL_ID, &visual) &&
                    static_cast<uint32_t>(visual) == GBM_FORMAT_XRGB8888) {
                    out = configs[i];
                    break;
                }
            }
        }
        return true;
    }

    // DRM framebuffer for a GBM buffer (created once per buffer, removed with it).
    uint32_t framebufferFor(gbm_bo* bo) {
        if (void* data = gbm_bo_get_user_data(bo)) return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(data));
        const uint32_t handles[4] = {gbm_bo_get_handle(bo).u32, 0, 0, 0};
        const uint32_t strides[4] = {gbm_bo_get_stride(bo), 0, 0, 0};
        const uint32_t offsets[4] = {0, 0, 0, 0};
        uint32_t fb = 0;
        int rc = drmModeAddFB2(fd_, gbm_bo_get_width(bo), gbm_bo_get_height(bo), gbm_bo_get_format(bo), handles, strides, offsets, &fb, 0);
        if (rc != 0)   // legacy call for drivers without AddFB2 for this format
            rc = drmModeAddFB(fd_, gbm_bo_get_width(bo), gbm_bo_get_height(bo), 24, 32, strides[0], handles[0], &fb);
        if (rc != 0) {
            failOnce((std::string("drmModeAddFB2: ") + strerror(errno)).c_str());
            return 0;
        }
        gbm_bo_set_user_data(bo, reinterpret_cast<void*>(static_cast<uintptr_t>(fb)), destroyFb);
        return fb;
    }

    int fd_ = -1;
    gbm_device* gbm_ = nullptr;
    gbm_surface* gbm_surf_ = nullptr;
    gbm_bo* shown_bo_ = nullptr;
    EGLDisplay dpy_ = EGL_NO_DISPLAY;
    EGLContext ctx_ = EGL_NO_CONTEXT;
    EGLSurface surf_ = EGL_NO_SURFACE;
    uint32_t connector_id_ = 0, crtc_id_ = 0;
    drmModeModeInfo mode_{};
    drmModeCrtc* saved_crtc_ = nullptr;
    bool hidden_ = true, mode_set_ = false, flip_pending_ = false, warned_ = false;
    int w_ = 64, h_ = 64;
    EGLConfig config_ = nullptr;
    gbm_bo* wait_bo_ = nullptr;   // flip requested by swapStart(), not waited for yet
    // second display
    gbm_surface* aux_gbm_surf_ = nullptr;
    gbm_bo* aux_shown_bo_ = nullptr;     // on the screen
    gbm_bo* aux_pending_bo_ = nullptr;   // flip requested, not done yet / done but not taken over
    EGLSurface aux_surf_ = EGL_NO_SURFACE;
    uint32_t aux_connector_ = 0, aux_crtc_ = 0;
    drmModeModeInfo aux_mode_{};
    drmModeCrtc* aux_saved_crtc_ = nullptr;
    bool aux_mode_set_ = false, aux_pending_ = false, aux_failed_ = false;
    int aux_w_ = 0, aux_h_ = 0;
};

}  // namespace

std::unique_ptr<Platform> createPlatformEglGbm() { return std::make_unique<EglGbmPlatform>(); }

}  // namespace gsw
