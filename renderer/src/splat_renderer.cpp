#include "splat_renderer.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <numeric>

#include "gl_util.h"

namespace gsw {
namespace {
constexpr int kInstFloats = 14;   // pos3, cov_a3, cov_b3, sh0 rgb + opacity, object id
constexpr int kSh1Floats = 9;
}  // namespace

SplatRenderer::~SplatRenderer() {
    if (program_) glDeleteProgram(program_);
    if (vbo_quad_) glDeleteBuffers(1, &vbo_quad_);
    if (vbo_inst_) glDeleteBuffers(1, &vbo_inst_);
    if (vbo_sh1_) glDeleteBuffers(1, &vbo_sh1_);
    if (vao_) glDeleteVertexArrays(1, &vao_);
    if (vbo_inst_alt_) glDeleteBuffers(1, &vbo_inst_alt_);
    if (vbo_sh1_alt_) glDeleteBuffers(1, &vbo_sh1_alt_);
    if (vao_alt_) glDeleteVertexArrays(1, &vao_alt_);
}

void SplatRenderer::bindInstanceAttribs(GLuint vbo_inst, GLuint vbo_sh1) {
    glBindBuffer(GL_ARRAY_BUFFER, vbo_quad_);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, nullptr);
    glBindBuffer(GL_ARRAY_BUFFER, vbo_inst);
    const GLsizei stride = kInstFloats * sizeof(float);
    const int sizes[4] = {3, 3, 3, 4};
    size_t off = 0;
    for (int a = 0; a < 4; ++a) {
        glEnableVertexAttribArray(1 + a);
        glVertexAttribPointer(1 + a, sizes[a], GL_FLOAT, GL_FALSE, stride, reinterpret_cast<const void*>(off));
        glVertexAttribDivisor(1 + a, 1);
        off += sizes[a] * sizeof(float);
    }
    glEnableVertexAttribArray(8);   // object id
    glVertexAttribPointer(8, 1, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<const void*>(off));
    glVertexAttribDivisor(8, 1);
    if (vbo_sh1) {
        glBindBuffer(GL_ARRAY_BUFFER, vbo_sh1);
        for (int a = 0; a < 3; ++a) {
            glEnableVertexAttribArray(5 + a);
            glVertexAttribPointer(5 + a, 3, GL_FLOAT, GL_FALSE, kSh1Floats * sizeof(float),
                                  reinterpret_cast<const void*>(static_cast<size_t>(a) * 3 * sizeof(float)));
            glVertexAttribDivisor(5 + a, 1);
        }
    }
}

std::vector<uint32_t> SplatRenderer::altOrder(const float towards[3]) const {
    std::vector<uint32_t> order(count_);
    std::iota(order.begin(), order.end(), 0u);
    std::vector<float> key(count_);
    for (uint32_t i = 0; i < count_; ++i) {
        const float* p = &scene_->pos[3 * static_cast<size_t>(i)];
        key[i] = p[0] * towards[0] + p[1] * towards[1] + p[2] * towards[2];   // farthest from the camera first
    }
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return key[a] < key[b] || (key[a] == key[b] && a < b); });
    return order;
}

bool SplatRenderer::setAltOrder(const float towards[3], std::string& err) {
    return uploadAltOrder(altOrder(towards), err);
}

bool SplatRenderer::uploadAltOrder(const std::vector<uint32_t>& order, std::string& err) {
    if (order.size() != count_) {
        err = "order of the wrong size";
        return false;
    }
    std::vector<float> inst(base_.size());
    for (uint32_t i = 0; i < count_; ++i)
        std::memcpy(&inst[static_cast<size_t>(i) * kInstFloats], &base_[static_cast<size_t>(order[i]) * kInstFloats],
                    kInstFloats * sizeof(float));
    if (!vao_alt_) {
        glGenVertexArrays(1, &vao_alt_);
        glGenBuffers(1, &vbo_inst_alt_);
        if (has_sh1_) glGenBuffers(1, &vbo_sh1_alt_);
    }
    glBindBuffer(GL_ARRAY_BUFFER, vbo_inst_alt_);
    glBufferData(GL_ARRAY_BUFFER, inst.size() * sizeof(float), inst.data(), GL_STATIC_DRAW);
    if (has_sh1_) {
        std::vector<float> sh1(scene_->sh1.size());
        for (uint32_t i = 0; i < count_; ++i)
            std::memcpy(&sh1[static_cast<size_t>(i) * kSh1Floats], &scene_->sh1[static_cast<size_t>(order[i]) * kSh1Floats],
                        kSh1Floats * sizeof(float));
        glBindBuffer(GL_ARRAY_BUFFER, vbo_sh1_alt_);
        glBufferData(GL_ARRAY_BUFFER, sh1.size() * sizeof(float), sh1.data(), GL_STATIC_DRAW);
    }
    glBindVertexArray(vao_alt_);
    bindInstanceAttribs(vbo_inst_alt_, has_sh1_ ? vbo_sh1_alt_ : 0);
    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    if (glGetError() != GL_NO_ERROR) {
        err = "GL error while uploading the second order";
        return false;
    }
    return true;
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
    u_obj_move_ = glGetUniformLocation(program_, "u_obj_move");
    u_obj_away_ = glGetUniformLocation(program_, "u_obj_away");
    u_view_ = glGetUniformLocation(program_, "u_view");
    u_view_origin_ = glGetUniformLocation(program_, "u_view_origin");

    // Interleave the per-Gaussian attributes (file order = back to front).
    base_.resize(static_cast<size_t>(count_) * kInstFloats);
    for (uint32_t i = 0; i < count_; ++i) {
        float* d = &base_[static_cast<size_t>(i) * kInstFloats];
        std::memcpy(d, &scene.pos[3 * static_cast<size_t>(i)], 3 * sizeof(float));
        std::memcpy(d + 3, &scene.cov[6 * static_cast<size_t>(i)], 6 * sizeof(float));
        std::memcpy(d + 9, &scene.sh0[3 * static_cast<size_t>(i)], 3 * sizeof(float));
        d[12] = scene.opacity[i];
        d[13] = scene.obj.empty() ? 0.f : static_cast<float>(scene.obj[i]);   // u16 ids are exact in fp32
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
    glEnableVertexAttribArray(8);   // object id
    glVertexAttribPointer(8, 1, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<const void*>(off));
    glVertexAttribDivisor(8, 1);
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

void SplatRenderer::setObjectOffset(int obj, const float offset[3]) {
    if (obj <= 0 || obj >= kMaxObjects) return;
    float* o = obj_off_[obj];
    if (offset[0] == o[0] && offset[1] == o[1] && offset[2] == o[2]) return;
    for (int i = 0; i < 3; ++i) o[i] = offset[i];
    order_stale_ = true;
}

bool SplatRenderer::moveActive() const {
    for (int k = 1; k < kMaxObjects; ++k)
        if (obj_off_[k][0] != 0.f || obj_off_[k][1] != 0.f || obj_off_[k][2] != 0.f) return true;
    return false;
}

const float* SplatRenderer::offsetOf(uint32_t i) const {
    if (i >= scene_->obj.size()) return nullptr;
    const int k = scene_->obj[i];
    if (k <= 0 || k >= kMaxObjects) return nullptr;
    const float* o = obj_off_[k];
    return (o[0] != 0.f || o[1] != 0.f || o[2] != 0.f) ? o : nullptr;
}

float SplatRenderer::keyZ(uint32_t i) const {
    const float z = scene_->pos[3 * static_cast<size_t>(i) + 2];
    const float* o = offsetOf(i);
    return o ? z + o[2] : z;
}

double SplatRenderer::sortForEye(SortMode mode, const float eye[3]) {
    if (mode == SortMode::kFixed) {
        if (!moveActive()) {
            if (!order_is_file_) upload(nullptr);
            order_stale_ = false;
            return 0.0;
        }
        if (!order_stale_ && !order_is_file_) return 0.0;
        // File order = ascending screen z. Only the moved objects' depths changed. Each object's Gaussians keep
        // their order among themselves (one offset per object), so a stable sort of the moved ones by their new
        // depth plus a merge with the untouched rest gives the full order.
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<uint32_t> moved, rest;
        moved.reserve(8192);
        rest.reserve(count_);
        for (uint32_t i = 0; i < count_; ++i) (offsetOf(i) ? moved : rest).push_back(i);
        std::stable_sort(moved.begin(), moved.end(), [&](uint32_t a, uint32_t b) { return keyZ(a) < keyZ(b); });
        order_.resize(count_);
        // Ties keep the file rule (stable): the file's own Gaussian first when the keys are equal.
        std::merge(rest.begin(), rest.end(), moved.begin(), moved.end(), order_.begin(),
                   [&](uint32_t a, uint32_t b) { return keyZ(a) < keyZ(b); });
        upload(&order_);
        order_stale_ = false;
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    const auto t0 = std::chrono::steady_clock::now();
    order_.resize(count_);
    std::iota(order_.begin(), order_.end(), 0u);
    keys_.resize(count_);
    const float* pos = scene_->pos.data();
    if (mode == SortMode::kZ) {
        // Same key and same (stable, ascending) rule as pack.py -> the same order as the file.
        for (uint32_t i = 0; i < count_; ++i) keys_[i] = keyZ(i);
    } else {
        // Farthest from the eye first: ascending in -distance^2.
        for (uint32_t i = 0; i < count_; ++i) {
            const float* p = &pos[3 * static_cast<size_t>(i)];
            const float* o = offsetOf(i);
            const float dx = p[0] + (o ? o[0] : 0.f) - eye[0], dy = p[1] + (o ? o[1] : 0.f) - eye[1],
                        dz = p[2] + (o ? o[2] : 0.f) - eye[2];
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
    // With another camera the SH direction is in its frame: map_from_screen * view^T.
    const float* m = scene_->map_from_screen;
    const float* v = p.view_rot;
    float mv[3][3];   // row-major M * V^T
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            mv[r][c] = p.view ? m[4 * r] * v[3 * c] + m[4 * r + 1] * v[3 * c + 1] + m[4 * r + 2] * v[3 * c + 2] : m[4 * r + c];
    const float rot[9] = {mv[0][0], mv[1][0], mv[2][0], mv[0][1], mv[1][1], mv[2][1], mv[0][2], mv[1][2], mv[2][2]};
    glUniformMatrix3fv(u_map_from_screen_, 1, GL_FALSE, rot);
    static const float ident[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const float* vr = p.view ? v : ident;
    const float view_cm[9] = {vr[0], vr[3], vr[6], vr[1], vr[4], vr[7], vr[2], vr[5], vr[8]};   // column-major
    glUniformMatrix3fv(u_view_, 1, GL_FALSE, view_cm);
    glUniform3f(u_view_origin_, p.view ? p.view_origin[0] : 0.f, p.view ? p.view_origin[1] : 0.f, p.view ? p.view_origin[2] : 0.f);
    glUniform2f(u_alpha_limits_, p.alpha_min, p.alpha_max);
    glUniform1f(u_color_max_, p.color_max);
    glUniform4fv(u_obj_move_, kMaxObjects, &p.obj_move[0][0]);
    glUniform1fv(u_obj_away_, kMaxObjects, p.obj_away);

    glBindVertexArray(p.alt_order && vao_alt_ ? vao_alt_ : vao_);
    glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, static_cast<GLsizei>(count_));
    glBindVertexArray(0);
    glDisable(GL_BLEND);
}

}  // namespace gsw
