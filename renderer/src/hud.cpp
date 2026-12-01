#include "hud.h"

#include <algorithm>
#include <cmath>

#include "font8x16.h"
#include "gl_util.h"

namespace gsw {
namespace {
constexpr int kAtlasCols = 16, kAtlasRows = 6;   // 96 cells >= 95 glyphs
constexpr int kAtlasW = kAtlasCols * kFontW, kAtlasH = kAtlasRows * kFontH;
}  // namespace

Hud::~Hud() {
    if (program_) glDeleteProgram(program_);
    if (vbo_) glDeleteBuffers(1, &vbo_);
    if (vao_) glDeleteVertexArrays(1, &vao_);
    if (tex_) glDeleteTextures(1, &tex_);
}

bool Hud::init(const std::string& shader_dir, std::string& err) {
    program_ = buildProgramFromFiles(shader_dir + "/hud.vert", shader_dir + "/hud.frag", err);
    if (!program_) return false;
    u_viewport_ = glGetUniformLocation(program_, "u_viewport");
    u_font_ = glGetUniformLocation(program_, "u_font");

    std::vector<uint8_t> atlas(static_cast<size_t>(kAtlasW) * kAtlasH, 0);
    for (int g = 0; g < kFontCount; ++g) {
        const int cx = (g % kAtlasCols) * kFontW, cy = (g / kAtlasCols) * kFontH;
        for (int y = 0; y < kFontH; ++y)
            for (int x = 0; x < kFontW; ++x)
                if (kFont8x16[g][y] & (0x80 >> x)) atlas[static_cast<size_t>(cy + y) * kAtlasW + cx + x] = 255;
    }
    glGenTextures(1, &tex_);
    glBindTexture(GL_TEXTURE_2D, tex_);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_R8, kAtlasW, kAtlasH, 0, GL_RED, GL_UNSIGNED_BYTE, atlas.data());
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    glGenVertexArrays(1, &vao_);
    glBindVertexArray(vao_);
    glGenBuffers(1, &vbo_);
    glBindBuffer(GL_ARRAY_BUFFER, vbo_);
    const GLsizei stride = 8 * sizeof(float);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, stride, nullptr);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<const void*>(2 * sizeof(float)));
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 4, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<const void*>(4 * sizeof(float)));
    glBindVertexArray(0);
    return true;
}

void Hud::rect(float x0, float y0, float x1, float y1, const float c[4]) {
    const float v[6][2] = {{x0, y0}, {x1, y0}, {x0, y1}, {x1, y0}, {x1, y1}, {x0, y1}};
    for (const auto& p : v) verts_.insert(verts_.end(), {p[0], p[1], -1.f, -1.f, c[0], c[1], c[2], c[3]});
}

void Hud::text(float x, float y, const std::string& s, int scale, const float c[4]) {
    const float gw = static_cast<float>(kFontW * scale), gh = static_cast<float>(kFontH * scale);
    for (char ch : s) {
        int g = static_cast<unsigned char>(ch) - kFontFirst;
        if (g < 0 || g >= kFontCount) g = '?' - kFontFirst;
        if (g != 0) {
            const float u0 = static_cast<float>((g % kAtlasCols) * kFontW) / kAtlasW;
            const float v0 = static_cast<float>((g / kAtlasCols) * kFontH) / kAtlasH;
            const float u1 = u0 + static_cast<float>(kFontW) / kAtlasW, v1 = v0 + static_cast<float>(kFontH) / kAtlasH;
            const float q[6][4] = {{x, y, u0, v0},      {x + gw, y, u1, v0},      {x, y + gh, u0, v1},
                                   {x + gw, y, u1, v0}, {x + gw, y + gh, u1, v1}, {x, y + gh, u0, v1}};
            for (const auto& p : q) verts_.insert(verts_.end(), {p[0], p[1], p[2], p[3], c[0], c[1], c[2], c[3]});
        }
        x += gw;
    }
}

void Hud::draw(const std::vector<std::string>& lines, int vw, int vh, int scale) {
    if (lines.empty() || !program_) return;
    verts_.clear();
    size_t longest = 0;
    for (const auto& l : lines) longest = std::max(longest, l.size());
    const float pad = 6.f, lh = static_cast<float>((kFontH + 2) * scale);
    static const float bg[4] = {0.f, 0.f, 0.f, 0.6f}, fg[4] = {0.9f, 1.f, 0.9f, 1.f};
    rect(4.f, 4.f, 4.f + 2 * pad + static_cast<float>(longest) * static_cast<float>(kFontW * scale),
         4.f + 2 * pad + lh * static_cast<float>(lines.size()), bg);
    float y = 4.f + pad;
    for (const auto& l : lines) {
        text(4.f + pad, y, l, scale, fg);
        y += lh;
    }
    flush(vw, vh);
}

void Hud::drawOverlay(const std::vector<std::string>& big, bool big_top, const std::string& top, int digit, float curtain,
                      int vw, int vh, int unit, const float* mark, float mark_alpha) {
    if (!program_) return;
    verts_.clear();
    const float W = static_cast<float>(vw), H = static_cast<float>(vh);
    static const float panel[4] = {0.f, 0.f, 0.f, 0.62f}, white[4] = {1.f, 1.f, 1.f, 1.f},
                       yellow[4] = {1.f, 0.86f, 0.25f, 1.f}, soft[4] = {0.85f, 0.9f, 0.95f, 1.f};
    if (curtain > 0.f) {   // premultiplied black: only the alpha counts
        const float c[4] = {0.f, 0.f, 0.f, std::min(curtain, 1.f)};
        rect(0.f, 0.f, W, H, c);
    }
    if (mark && mark_alpha > 0.f) {   // four corner brackets
        const float c[4] = {1.f, 0.86f, 0.25f, std::min(mark_alpha, 1.f)};
        const float t = 3.f * static_cast<float>(unit), x0 = mark[0], y0 = mark[1], x1 = mark[2], y1 = mark[3];
        const float lx = 0.3f * (x1 - x0), ly = 0.3f * (y1 - y0);
        for (int k = 0; k < 4; ++k) {
            const bool right = k & 1, low = k & 2;
            const float cx = right ? x1 : x0, cy = low ? y1 : y0;
            rect(right ? cx - lx : cx, low ? cy - t : cy, right ? cx : cx + lx, low ? cy : cy + t, c);   // horizontal arm
            rect(right ? cx - t : cx, low ? cy - ly : cy, right ? cx : cx + t, low ? cy : cy + ly, c);   // vertical arm
        }
    }
    auto width = [](const std::string& s, int scale) { return static_cast<float>(s.size()) * static_cast<float>(kFontW * scale); };
    auto centred = [&](const std::string& s, float y, int scale, const float* col) { text(0.5f * (W - width(s, scale)), y, s, scale, col); };
    if (!top.empty()) {
        const int sc = 2 * unit;
        const float w = width(top, sc), pad = 6.f * static_cast<float>(unit), h = static_cast<float>(kFontH * sc);
        rect(0.5f * (W - w) - pad, pad, 0.5f * (W + w) + pad, 3.f * pad + h, panel);
        centred(top, 2.f * pad, sc, white);
    }
    if (digit > 0) {
        const std::string s = std::to_string(digit);
        const int sc = 10 * unit;
        centred(s, 0.5f * (H - static_cast<float>(kFontH * sc)), sc, yellow);
    }
    if (!big.empty()) {
        // Title 3x the body size; the last line (what to do next) in yellow.
        const int body = 2 * unit, title = 6 * unit;
        const float gap = 6.f * static_cast<float>(unit), pad = 14.f * static_cast<float>(unit);
        float total = 0.f, widest = 0.f;
        for (size_t i = 0; i < big.size(); ++i) {
            const int sc = i == 0 ? title : body;
            total += static_cast<float>(kFontH * sc) + (i ? gap : 0.f);
            widest = std::max(widest, width(big[i], sc));
        }
        float y = big_top ? 2.f * pad : 0.5f * (H - total);
        rect(0.5f * (W - widest) - pad, y - pad, 0.5f * (W + widest) + pad, y + total + pad, panel);
        for (size_t i = 0; i < big.size(); ++i) {
            const int sc = i == 0 ? title : body;
            centred(big[i], y, sc, i == 0 ? white : (i + 1 == big.size() ? yellow : soft));
            y += static_cast<float>(kFontH * sc) + gap;
        }
    }
    if (!verts_.empty()) flush(vw, vh);
}

void Hud::drawButton(const std::string& label, float u0, float v0, float u1, float v1, bool active, int vw, int vh, int unit) {
    if (!program_) return;
    verts_.clear();
    const float x0 = u0 * static_cast<float>(vw), y0 = v0 * static_cast<float>(vh), x1 = u1 * static_cast<float>(vw), y1 = v1 * static_cast<float>(vh);
    static const float edge_on[4] = {1.f, 0.86f, 0.25f, 0.95f}, edge_off[4] = {0.85f, 0.9f, 0.95f, 0.8f}, fill[4] = {0.f, 0.f, 0.f, 0.6f},
                       text_on[4] = {1.f, 0.86f, 0.25f, 1.f}, text_off[4] = {1.f, 1.f, 1.f, 1.f};
    const float t = 2.f * static_cast<float>(unit);
    rect(x0, y0, x1, y1, active ? edge_on : edge_off);
    rect(x0 + t, y0 + t, x1 - t, y1 - t, fill);
    int sc = 2 * unit;   // the largest text that fits
    while (sc > 1 && static_cast<float>(label.size()) * static_cast<float>(kFontW * sc) > (x1 - x0) - 4.f * t) --sc;
    const float w = static_cast<float>(label.size()) * static_cast<float>(kFontW * sc), h = static_cast<float>(kFontH * sc);
    text(0.5f * (x0 + x1 - w), 0.5f * (y0 + y1 - h), label, sc, active ? text_on : text_off);
    flush(vw, vh);
}

namespace {
void premul(const float in[4], float out[4]) {
    for (int i = 0; i < 3; ++i) out[i] = in[i] * in[3];
    out[3] = in[3];
}
}  // namespace

void Hud::shapeLine(float x0, float y0, float x1, float y1, float width, const float rgba[4]) {
    float c[4];
    premul(rgba, c);
    const float dx = x1 - x0, dy = y1 - y0, len = std::sqrt(dx * dx + dy * dy);
    if (!(len > 1e-3f)) return;
    const float nx = -dy / len * 0.5f * width, ny = dx / len * 0.5f * width;
    const float v[6][2] = {{x0 + nx, y0 + ny}, {x1 + nx, y1 + ny}, {x0 - nx, y0 - ny},
                           {x1 + nx, y1 + ny}, {x1 - nx, y1 - ny}, {x0 - nx, y0 - ny}};
    for (const auto& p : v) verts_.insert(verts_.end(), {p[0], p[1], -1.f, -1.f, c[0], c[1], c[2], c[3]});
}

void Hud::shapeRect(float x0, float y0, float x1, float y1, const float rgba[4]) {
    float c[4];
    premul(rgba, c);
    rect(x0, y0, x1, y1, c);
}

void Hud::shapeTri(float x0, float y0, float x1, float y1, float x2, float y2, const float rgba[4]) {
    float c[4];
    premul(rgba, c);
    const float v[3][2] = {{x0, y0}, {x1, y1}, {x2, y2}};
    for (const auto& p : v) verts_.insert(verts_.end(), {p[0], p[1], -1.f, -1.f, c[0], c[1], c[2], c[3]});
}

void Hud::shapeText(float x, float y, const std::string& s, int scale, const float rgba[4]) {
    float c[4];
    premul(rgba, c);
    text(x, y, s, scale, c);
}

void Hud::flush(int vw, int vh) {
    glDisable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
    glUseProgram(program_);
    glUniform2f(u_viewport_, static_cast<float>(vw), static_cast<float>(vh));
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex_);
    glUniform1i(u_font_, 0);
    glBindVertexArray(vao_);
    glBindBuffer(GL_ARRAY_BUFFER, vbo_);
    glBufferData(GL_ARRAY_BUFFER, verts_.size() * sizeof(float), verts_.data(), GL_STREAM_DRAW);
    glDrawArrays(GL_TRIANGLES, 0, static_cast<GLsizei>(verts_.size() / 8));
    glBindVertexArray(0);
    glDisable(GL_BLEND);
}

}  // namespace gsw
