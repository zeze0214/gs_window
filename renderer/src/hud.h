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
    // Mini-game overlay. First a black curtain over the whole picture (opacity curtain, 0 = none), then:
    //   big    lines on a dark panel, centred left-right; the first one is the title (3x the size of the rest).
    //          big_top: the panel sits at the top edge instead of the middle (it must not cover the desk)
    //   top    one line centred at the top edge
    //   digit  a very large number in the middle (countdown), 0 = none
    //   mark   corner brackets around a rectangle x0, y0, x1, y1 [px, y down] with opacity mark_alpha (the cat
    //          that was found: a frame around it instead of a wash over it); nullptr = none
    // unit = glyph scale of the small text (1 = 8x16 px).
    void drawOverlay(const std::vector<std::string>& big, bool big_top, const std::string& top, int digit, float curtain,
                     int viewport_w, int viewport_h, int unit, const float* mark = nullptr, float mark_alpha = 0.f);

private:
    void flush(int viewport_w, int viewport_h);
    void rect(float x0, float y0, float x1, float y1, const float rgba[4]);
    void text(float x, float y, const std::string& s, int scale, const float rgba[4]);

    GLuint program_ = 0, vao_ = 0, vbo_ = 0, tex_ = 0;
    GLint u_viewport_ = -1, u_font_ = -1;
    std::vector<float> verts_;   // x, y, u, v, r, g, b, a
};

}  // namespace gsw
