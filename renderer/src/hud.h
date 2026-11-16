// On-screen HUD: bitmap-font text over a translucent panel (OpenGL ES 3.0 core).
#pragma once
#include <GLES3/gl3.h>

#include <string>
#include <vector>

namespace gsw {

class Hud {
public:
    ~Hud();
    bool init(const std::string& shader_dir, std::string& err);
    // Draws the lines in the top-left corner of the currently bound framebuffer.
    void draw(const std::vector<std::string>& lines, int viewport_w, int viewport_h, int scale);

private:
    void rect(float x0, float y0, float x1, float y1, const float rgba[4]);
    void text(float x, float y, const std::string& s, int scale, const float rgba[4]);

    GLuint program_ = 0, vao_ = 0, vbo_ = 0, tex_ = 0;
    GLint u_viewport_ = -1, u_font_ = -1;
    std::vector<float> verts_;   // x, y, u, v, r, g, b, a
};

}  // namespace gsw
