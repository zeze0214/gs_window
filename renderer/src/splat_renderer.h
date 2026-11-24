// Instanced-quad Gaussian splat renderer (OpenGL ES 3.0 core only).
#pragma once
#include <GLES3/gl3.h>

#include <cstdint>
#include <string>
#include <vector>

#include "scene.h"

namespace gsw {

enum class SortMode {
    kFixed,   // offline order from the file (default, principle 5): nothing is sorted at run time
    kZ,       // test: re-sort by screen-frame z every frame (must reproduce kFixed exactly)
    kDist,    // test: re-sort by distance from the eye every frame (conventional viewer order)
};

struct RenderParams {
    float eye[3] = {0, 0, 0.5f};      // screen frame [m]
    int width = 1280, height = 720;   // render target size [px]
    float screen_w_m = 0.5f, screen_h_m = 0.3f;
    float extent_sigma = 2.8284271f;
    bool opacity_aware_extent = true;
    float dilation_px2 = 0.3f;
    float alpha_min = 1.0f / 255.0f, alpha_max = 0.999f;
    float near_m = 0.05f, far_m = 100.0f;
    float clamp_margin = 0.3f;
    int sh_degree = 0;
    float color_max = 1e30f;          // upper clamp of the SH colour; 1e30 = none (gsplat convention)
    // Object move (touch drag): Gaussians with object id move_obj are drawn translated by move_offset
    // (screen frame [m]) and brightened by move_highlight (0 = unchanged, 1 = white). move_obj 0 = none.
    int move_obj = 0;
    float move_offset[3] = {0, 0, 0};
    float move_highlight = 0.f;
};

class SplatRenderer {
public:
    ~SplatRenderer();
    // Uploads the scene (file order). sh_degree_max > 0 also uploads the SH degree-1 buffer.
    bool init(const Scene& scene, const std::string& shader_dir, int sh_degree_max, std::string& err);
    // Test-only per-frame sorting: reorders the instance buffers on the CPU and re-uploads them.
    // Returns the time spent [ms]. With kFixed this is a no-op.
    double sortForEye(SortMode mode, const float eye[3]);
    // Object move: the Gaussians of object `obj` are drawn translated by `offset`. In kFixed mode the
    // next sortForEye() merges them back into the back-to-front order at their new depth (O(n) merge,
    // the rest keeps the file order); call it again only when the depth changed noticeably.
    // obj 0 or a zero offset = the file order.
    void setMovedObject(int obj, const float offset[3]);
    // Draws all Gaussians into the currently bound framebuffer (blend state is set here).
    void draw(const RenderParams& p);
    uint32_t count() const { return count_; }

private:
    void upload(const std::vector<uint32_t>* order);
    bool moveActive() const { return move_obj_ > 0 && (move_off_[0] != 0.f || move_off_[1] != 0.f || move_off_[2] != 0.f); }
    float keyZ(uint32_t i) const;   // screen z of Gaussian i, moved object included

    const Scene* scene_ = nullptr;
    uint32_t count_ = 0;
    GLuint program_ = 0, vao_ = 0, vbo_quad_ = 0, vbo_inst_ = 0, vbo_sh1_ = 0;
    GLint u_eye_ = -1, u_viewport_ = -1, u_px_per_m_ = -1, u_params_ = -1, u_near_far_aware_ = -1,
          u_sh_degree_ = -1, u_map_from_screen_ = -1, u_alpha_limits_ = -1, u_color_max_ = -1,
          u_move_obj_ = -1, u_move_offset_ = -1, u_move_highlight_ = -1;
    bool has_sh1_ = false;
    bool order_is_file_ = true;
    int move_obj_ = 0;
    float move_off_[3] = {0, 0, 0};
    bool order_stale_ = false;     // the moved object changed since the order was built (kFixed)
    std::vector<float> base_;      // interleaved instance data in file order (14 floats / Gaussian)
    std::vector<float> scratch_;
    std::vector<uint32_t> order_;
    std::vector<float> keys_;
};

}  // namespace gsw
