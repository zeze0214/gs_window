// Board probe: which EGL display / surface combination gives a working OpenGL ES 3 context on the Adreno driver.
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl3.h>
#include <stdio.h>
#include <string.h>
#include <fcntl.h>
struct gbm_device;
struct gbm_device* gbm_create_device(int fd);   // libgbm.so.1 (no headers on the build image)

static int try_display(const char* label, EGLDisplay dpy, int surfaceless) {
    printf("== %s%s\n", label, surfaceless ? " (no surface)" : " (pbuffer 1280x720)");
    if (dpy == EGL_NO_DISPLAY) { printf("  no display\n"); return 1; }
    EGLint maj = 0, min = 0;
    if (!eglInitialize(dpy, &maj, &min)) { printf("  eglInitialize failed 0x%x\n", eglGetError()); return 1; }
    printf("  EGL %d.%d vendor %s\n", maj, min, eglQueryString(dpy, EGL_VENDOR));
    const char* ext = eglQueryString(dpy, EGL_EXTENSIONS);
    printf("  surfaceless_context ext: %s\n", ext && strstr(ext, "EGL_KHR_surfaceless_context") ? "yes" : "no");
    eglBindAPI(EGL_OPENGL_ES_API);
    const EGLint cattr[] = {EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT, EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8,
                            EGL_BLUE_SIZE, 8, EGL_NONE};
    EGLConfig cfg; EGLint n = 0;
    if (!eglChooseConfig(dpy, cattr, &cfg, 1, &n) || n < 1) { printf("  no config 0x%x\n", eglGetError()); return 1; }
    const EGLint ctxattr[] = {EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE};
    EGLContext ctx = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, ctxattr);
    if (ctx == EGL_NO_CONTEXT) { printf("  eglCreateContext failed 0x%x\n", eglGetError()); return 1; }
    EGLSurface surf = EGL_NO_SURFACE;
    if (!surfaceless) {
        const EGLint pattr[] = {EGL_WIDTH, 1280, EGL_HEIGHT, 720, EGL_NONE};
        surf = eglCreatePbufferSurface(dpy, cfg, pattr);
        if (surf == EGL_NO_SURFACE) { printf("  pbuffer failed 0x%x\n", eglGetError()); return 1; }
    }
    fflush(stdout);
    if (!eglMakeCurrent(dpy, surf, surf, ctx)) { printf("  eglMakeCurrent failed 0x%x\n", eglGetError()); return 1; }
    printf("  GL_RENDERER %s\n  GL_VERSION %s\n", (const char*)glGetString(GL_RENDERER), (const char*)glGetString(GL_VERSION));
    GLuint fbo, tex; glGenFramebuffers(1, &fbo); glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex); glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 1280, 720);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo); glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    printf("  FBO status 0x%x (complete = 0x8cd5)\n", glCheckFramebufferStatus(GL_FRAMEBUFFER));
    glClearColor(0.25f, 0.5f, 0.75f, 1); glClear(GL_COLOR_BUFFER_BIT);
    unsigned char px[4] = {0}; glReadPixels(10, 10, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    printf("  readback %d %d %d %d (expect 64 128 191 255)\n", px[0], px[1], px[2], px[3]);
    fflush(stdout);
    eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    return 0;
}

int main(int argc, char** argv) {
    int mode = argc > 1 ? argv[1][0] - '0' : 0;
    const char* cext = eglQueryString(EGL_NO_DISPLAY, EGL_EXTENSIONS);
    printf("client extensions: %s\n", cext ? cext : "(none)");
    if (mode == 0) return try_display("EGL_DEFAULT_DISPLAY", eglGetDisplay(EGL_DEFAULT_DISPLAY), 0);
    if (mode == 1) return try_display("EGL_DEFAULT_DISPLAY", eglGetDisplay(EGL_DEFAULT_DISPLAY), 1);
    if (mode == 2) return try_display("surfaceless platform", eglGetPlatformDisplay(0x31DD /*EGL_PLATFORM_SURFACELESS_MESA*/, EGL_DEFAULT_DISPLAY, NULL), 1);
    if (mode == 3) return try_display("surfaceless platform", eglGetPlatformDisplay(0x31DD, EGL_DEFAULT_DISPLAY, NULL), 0);
    if (mode == 4 || mode == 5) {
        typedef EGLBoolean (*QD)(EGLint, EGLDeviceEXT*, EGLint*);
        typedef const char* (*QS)(EGLDeviceEXT, EGLint);
        QD qd = (QD)eglGetProcAddress("eglQueryDevicesEXT");
        QS qs = (QS)eglGetProcAddress("eglQueryDeviceStringEXT");
        EGLDeviceEXT dev[8]; EGLint n = 0;
        if (!qd || !qd(8, dev, &n)) { printf("eglQueryDevicesEXT failed\n"); return 1; }
        printf("%d EGL devices\n", n);
        int rc = 1;
        for (int i = 0; i < n; ++i) {
            const char* e = qs ? qs(dev[i], EGL_EXTENSIONS) : NULL;
            const char* f = (qs && e && strstr(e, "EGL_EXT_device_drm")) ? qs(dev[i], 0x3233 /*EGL_DRM_DEVICE_FILE_EXT*/) : NULL;
            printf("device %d: ext [%s] drm file %s\n", i, e ? e : "", f ? f : "-");
            char label[64]; snprintf(label, sizeof label, "device platform, device %d", i);
            if (!try_display(label, eglGetPlatformDisplay(0x313F /*EGL_PLATFORM_DEVICE_EXT*/, dev[i], NULL), mode == 5)) rc = 0;
        }
        return rc;
    }
    if (mode == 6 || mode == 7) {
        int fd = open(argc > 2 ? argv[2] : "/dev/dri/card0", O_RDWR | O_CLOEXEC);
        if (fd < 0) { perror("open drm"); return 1; }
        struct gbm_device* g = gbm_create_device(fd);
        if (!g) { printf("gbm_create_device failed\n"); return 1; }
        return try_display("gbm platform", eglGetPlatformDisplay(0x31D7 /*EGL_PLATFORM_GBM_KHR*/, g, NULL), mode == 7);
    }
    return 2;
}
