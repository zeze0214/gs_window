// Small OpenGL ES 3.0 helpers (no extension is required by anything in here).
#pragma once
#include <GLES3/gl3.h>

#include <cstdint>
#include <string>
#include <vector>

namespace gsw {

bool readTextFile(const std::string& path, std::string& out);
// Compiles and links a program from two GLSL ES 3.00 files. Returns 0 and fills err on failure.
GLuint buildProgramFromFiles(const std::string& vert_path, const std::string& frag_path, std::string& err);
bool hasExtension(const char* name);

// Colour target (texture) for offscreen rendering / reduced render resolution.
struct ColorTarget {
    GLuint fbo = 0, tex = 0;
    int width = 0, height = 0;
    GLenum internal_format = GL_RGBA8;
    // internal_format: GL_RGBA8 (default) or GL_RGB10_A2 (both colour-renderable in ES 3.0 core).
    // GL_RGBA16F is accepted for the diagnostic --diag-float-target mode only and needs
    // EXT_color_buffer_half_float / _float.
    bool create(int w, int h, GLenum internal_format, std::string& err);
    void destroy();
    // Reads the target back as tightly packed RGBA8 rows, top row first.
    bool readRgba8(std::vector<uint8_t>& out) const;
};

// Reads a framebuffer (0 = the window back buffer) as tightly packed RGBA8 rows, top row first.
bool readFramebufferRgba8(GLuint fbo, int width, int height, bool float_target, std::vector<uint8_t>& out);

}  // namespace gsw
