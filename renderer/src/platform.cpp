// Platform selection. GSW_PLATFORM=sdl (default) or egl (headless EGL + GBM, used on the board; see platform_egl.cpp).
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "platform.h"

namespace gsw {

std::unique_ptr<Platform> createPlatformSdl();
#ifdef GSW_HAVE_EGL_GBM
std::unique_ptr<Platform> createPlatformEglGbm();
#endif

std::unique_ptr<Platform> createPlatform() {
    const char* want = getenv("GSW_PLATFORM");
    if (want && strcmp(want, "egl") == 0) {
#ifdef GSW_HAVE_EGL_GBM
        return createPlatformEglGbm();
#else
        fprintf(stderr, "warning: GSW_PLATFORM=egl, but this build has no EGL/GBM platform; using SDL\n");
#endif
    } else if (want && *want && strcmp(want, "sdl") != 0) {
        fprintf(stderr, "warning: unknown GSW_PLATFORM '%s' (sdl | egl); using SDL\n", want);
    }
    return createPlatformSdl();
}

}  // namespace gsw
