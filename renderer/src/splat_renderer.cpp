#include "splat_renderer.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <numeric>

#include "gl_util.h"

namespace gsw {
namespace {
constexpr int kInstFloats = 13;   // pos3, cov_a3, cov_b3, sh0 rgb + opacity
constexpr int kSh1Floats = 9;
}  // namespace

SplatRenderer::~SplatRenderer() {
    if (program_) glDeleteProgram(program_);
    if (vbo_quad_) glDeleteBuffers(1, &vbo_quad_);
    if (vbo_inst_) glDeleteBuffers(1, &vbo_inst_);
    if (vbo_sh1_) glDeleteBuffers(1, &vbo_sh1_);
    if (vao_) glDeleteVertexArrays(1, &vao_);
}

bool SplatRenderer::init(const Scene& scene, const std::string& shader_dir, int sh_degree_max, std::string& err) {
    scene_ = &scene;
    count_ = static_cast<uint32_t>(scene.count);
    has_sh1_ = sh_degree_max >= 1 && !scene.sh1.empty();

    program_ = buildProgramFromFiles(shader_dir + "/splat.vert", shader_dir + "/splat.frag", err);
    if (!program_) return false;
    u_eye_ = glGetUniformLocation(program_, "u_eye");
    u_viewport_ = glGetUniformLocation(program_, "u_viewport");
    u_px_per_m_ = glGetUniformLocation(program_, "u_px_per_m");
    u_params_ = glGetUniformLocation(program_, "u_params");
    u_near_far_aware_ = glGetUniformLocation(program_, "u_near_far_aware");
    u_sh_degree_ = glGetUniformLocation(program_, "u_sh_degree");
    u_map_from_screen_ = glGetUniformLocation(program_, "u_map_from_screen");
    u_alpha_limits_ = glGetUniformLocation(program_, "u_alpha_limits");
    u_color_max_ = glGetUniformLocation(program_, "u_color_max");

    // Interleave the per-Gaussian attributes (file order = back to front).
    base_.resize(static_cast<size_t>(count_) * kInstFloats);
    for (uint32_t i = 0; i < count_; ++i) {
        float* d = &base_[static_cast<size_t>(i) * kInstFloats];
        std::memcpy(d, &scene.pos[3 * static_cast<size_t>(i)], 3 * sizeof(float));
        std::memcpy(d + 3, &scene.cov[6 * static_cast<size_t>(i)], 6 * sizeof(float));
        std::memcpy(d + 9, &scene.sh0[3 * static_cast<size_t>(i)], 3 * sizeof(float));
        d[12] = scene.opacity[i];
    }

    glGenVertexArrays(1, &vao_);
    glBindVertexArray(vao_);

    static const float quad[8] = {-1, -1, 1, -1, -1, 1, 1, 1};   // triangle strip
    glGenBuffers(1, &vbo_quad_);
    glBindBuffer(GL_ARRAY_BUFFER, vbo_quad_);
    glBufferData(GL_ARRAY_BUFFER, sizeof(quad), quad, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, nullptr);

    glGenBuffers(1, &vbo_inst_);
    glBindBuffer(GL_ARRAY_BUFFER, vbo_inst_);
    glBufferData(GL_ARRAY_BUFFER, base_.size() * sizeof(float), nullptr, GL_STATIC_DRAW);
    const GLsizei stride = kInstFloats * sizeof(float);
    const int sizes[4] = {3, 3, 3, 4};
    size_t off = 0;
    for (int a = 0; a < 4; ++a) {
        glEnableVertexAttribArray(1 + a);
        glVertexAttribPointer(1 + a, sizes[a], GL_FLOAT, GL_FALSE, stride, reinterpret_cast<const void*>(off));
        glVertexAttribDivisor(1 + a, 1);
        off += sizes[a] * sizeof(float);
    }
    if (has_sh1_) {
        glGenBuffers(1, &vbo_sh1_);
        glBindBuffer(GL_ARRAY_BUFFER, vbo_sh1_);
        glBufferData(GL_ARRAY_BUFFER, scene.sh1.size() * sizeof(float), nullptr, GL_STATIC_DRAW);
        for (int a = 0; a < 3; ++a) {
            glEnableVertexAttribArray(5 + a);
            glVertexAttribPointer(5 + a, 3, GL_FLOAT, GL_FALSE, kSh1Floats * sizeof(float),
                                  reinterpret_cast<const void*>(static_cast<size_t>(a) * 3 * sizeof(float)));
            glVertexAttribDivisor(5 + a, 1);
        }
    }
    glBindVertexArray(0);
    upload(nullptr);
    if (glGetError() != GL_NO_ERROR) {
        err = "GL error while uploading the scene";
        return false;
    }
    return true;
}

void SplatRenderer::upload(const std::vector<uint32_t>* order) {
    const float* inst = base_.data();
    const float* sh1 = scene_->sh1.data();
    std::vector<float> sh1_tmp;
    if (order) {
        scratch_.resize(base_.size());
        for (uint32_t i = 0; i < count_; ++i)
            std::memcpy(&scratch_[static_cast<size_t>(i) * kInstFloats],
                        &base_[static_cast<size_t>((*order)[i]) * kInstFloats], kInstFloats * sizeof(float));
        inst = scratch_.data();
        if (has_sh1_) {
            sh1_tmp.resize(scene_->sh1.size());
            for (uint32_t i = 0; i < count_; ++i)
                std::memcpy(&sh1_tmp[static_cast<size_t>(i) * kSh1Floats],
                            &scene_->sh1[static_cast<size_t>((*order)[i]) * kSh1Floats], kSh1Floats * sizeof(float));
            sh1 = sh1_tmp.data();
        }
    }
    glBindBuffer(GL_ARRAY_BUFFER, vbo_inst_);
    glBufferSubData(GL_ARRAY_BUFFER, 0, base_.size() * sizeof(float), inst);
    if (has_sh1_) {
        glBindBuffer(GL_ARRAY_BUFFER, vbo_sh1_);
        glBufferSubData(GL_ARRAY_BUFFER, 0, scene_->sh1.size() * sizeof(float), sh1);
    }
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    order_is_file_ = (order == nullptr);
}

double SplatRenderer::sortForEye(SortMode mode, const float eye[3]) {
    if (mode == SortMode::kFixed) {
        if (!order_is_file_) upload(nullptr);
        return 0.0;
    }
    const auto t0 = std::chrono::steady_clock::now();
    order_.resize(count_);
    std::iota(order_.begin(), order_.end(), 0u);
    keys_.resize(count_);
    const float* pos = scene_->pos.data();
    if (mode == SortMode::kZ) {
        // Same key and same (stable, ascending) rule as pack.py -> the same order as the file.
        for (uint32_t i = 0; i < count_; ++i) keys_[i] = pos[3 * static_cast<size_t>(i) + 2];
    } else {
        // Farthest from the eye first: ascending in -distance^2.
        for (uint32_t i = 0; i < count_; ++i) {
            const float* p = &pos[3 * static_cast<size_t>(i)];
            const float dx = p[0] - eye[0], dy = p[1] - eye[1], dz = p[2] - eye[2];
            keys_[i] = -(dx * dx + dy * dy + dz * dz);
        }
    }
    std::stable_sort(order_.begin(), order_.end(), [&](uint32_t a, uint32_t b) { return keys_[a] < keys_[b]; });
    upload(&order_);
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void SplatRenderer::draw(const RenderParams& p) {
    glDisable(GL_DEPTH_TEST);   // C4: depth test on / depth write off once opaque virtual objects exist
    glDepthMask(GL_FALSE);
    glDisable(GL_CULL_FACE);
    glDisable(GL_DITHER);
    glEnable(GL_BLEND);
    glBlendEquation(GL_FUNC_ADD);
    glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);   // premultiplied "over", back to front

    glUseProgram(program_);
    glUniform3f(u_eye_, p.eye[0], p.eye[1], p.eye[2]);
    glUniform2f(u_viewport_, static_cast<float>(p.width), static_cast<float>(p.height));
    glUniform2f(u_px_per_m_, static_cast<float>(p.width) / p.screen_w_m, static_cast<float>(p.height) / p.screen_h_m);
    glUniform4f(u_params_, p.extent_sigma, p.dilation_px2, p.alpha_min, p.clamp_margin);
    glUniform3f(u_near_far_aware_, p.near_m, p.far_m, p.opacity_aware_extent ? 1.0f : 0.0f);
    glUniform1i(u_sh_degree_, (p.sh_degree >= 1 && has_sh1_) ? 1 : 0);
    // map_from_screen is stored row-major; GL wants column-major -> transpose = GL_FALSE with swapped indices.
    const float* m = scene_->map_from_screen;
    const float rot[9] = {m[0], m[4], m[8], m[1], m[5], m[9], m[2], m[6], m[10]};
    glUniformMatrix3fv(u_map_from_screen_, 1, GL_FALSE, rot);
    glUniform2f(u_alpha_limits_, p.alpha_min, p.alpha_max);
    glUniform1f(u_color_max_, p.color_max);

    glBindVertexArray(vao_);
    glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, static_cast<GLsizei>(count_));
    glBindVertexArray(0);
    glDisable(GL_BLEND);
}

}  // namespace gsw
