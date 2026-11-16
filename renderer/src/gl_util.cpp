#include "gl_util.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

namespace gsw {

bool readTextFile(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::stringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

static GLuint compile(GLenum type, const std::string& src, const std::string& label, std::string& err) {
    GLuint s = glCreateShader(type);
    const char* p = src.c_str();
    glShaderSource(s, 1, &p, nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[4096] = {};
        glGetShaderInfoLog(s, sizeof(log) - 1, nullptr, log);
        err = "shader compile failed (" + label + "):\n" + log;
        glDeleteShader(s);
        return 0;
    }
    return s;
}

GLuint buildProgramFromFiles(const std::string& vert_path, const std::string& frag_path, std::string& err) {
    std::string vs, fs;
    if (!readTextFile(vert_path, vs)) {
        err = "cannot read " + vert_path;
        return 0;
    }
    if (!readTextFile(frag_path, fs)) {
        err = "cannot read " + frag_path;
        return 0;
    }
    GLuint v = compile(GL_VERTEX_SHADER, vs, vert_path, err);
    if (!v) return 0;
    GLuint f = compile(GL_FRAGMENT_SHADER, fs, frag_path, err);
    if (!f) {
        glDeleteShader(v);
        return 0;
    }
    GLuint p = glCreateProgram();
    glAttachShader(p, v);
    glAttachShader(p, f);
    glLinkProgram(p);
    glDeleteShader(v);
    glDeleteShader(f);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[4096] = {};
        glGetProgramInfoLog(p, sizeof(log) - 1, nullptr, log);
        err = "program link failed (" + vert_path + " + " + frag_path + "):\n" + log;
        glDeleteProgram(p);
        return 0;
    }
    return p;
}

bool hasExtension(const char* name) {
    GLint n = 0;
    glGetIntegerv(GL_NUM_EXTENSIONS, &n);
    for (GLint i = 0; i < n; ++i) {
        const char* e = reinterpret_cast<const char*>(glGetStringi(GL_EXTENSIONS, static_cast<GLuint>(i)));
        if (e && std::strcmp(e, name) == 0) return true;
    }
    return false;
}

bool ColorTarget::create(int w, int h, GLenum fmt, std::string& err) {
    destroy();
    width = w;
    height = h;
    internal_format = fmt;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, fmt, w, h);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    const GLenum st = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    if (st != GL_FRAMEBUFFER_COMPLETE) {
        err = "framebuffer incomplete (status 0x" + [st] {
            char b[16];
            snprintf(b, sizeof(b), "%04x", st);
            return std::string(b);
        }() + ")";
        destroy();
        return false;
    }
    return true;
}

void ColorTarget::destroy() {
    if (fbo) glDeleteFramebuffers(1, &fbo);
    if (tex) glDeleteTextures(1, &tex);
    fbo = tex = 0;
}

bool ColorTarget::readRgba8(std::vector<uint8_t>& out) const {
    if (!fbo) return false;
    return readFramebufferRgba8(fbo, width, height, internal_format == GL_RGBA16F, out);
}

bool readFramebufferRgba8(GLuint fbo, int width, int height, bool float_target, std::vector<uint8_t>& out) {
    const size_t row = static_cast<size_t>(width) * 4;
    std::vector<uint8_t> tmp(row * height);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
    glReadBuffer(fbo ? GL_COLOR_ATTACHMENT0 : GL_BACK);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    if (!float_target) {   // normalised fixed point (RGBA8, RGB10_A2, window)
        glReadPixels(0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, tmp.data());
    } else {
        // Diagnostic float target: read floats and convert with round-to-nearest.
        std::vector<float> f(static_cast<size_t>(width) * height * 4);
        glReadPixels(0, 0, width, height, GL_RGBA, GL_FLOAT, f.data());
        for (size_t i = 0; i < f.size(); ++i) {
            float v = f[i] < 0.f ? 0.f : (f[i] > 1.f ? 1.f : f[i]);
            tmp[i] = static_cast<uint8_t>(v * 255.f + 0.5f);
        }
    }
    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    if (glGetError() != GL_NO_ERROR) return false;
    out.resize(tmp.size());
    for (int y = 0; y < height; ++y)   // GL rows are bottom-up
        std::memcpy(&out[row * y], &tmp[row * (height - 1 - y)], row);
    return true;
}

}  // namespace gsw
