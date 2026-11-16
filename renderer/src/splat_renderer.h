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
};

class SplatRenderer {
public:
    ~SplatRenderer();
    // Uploads the scene (file order). sh_degree_max > 0 also uploads the SH degree-1 buffer.
    bool init(const Scene& scene, const std::string& shader_dir, int sh_degree_max, std::string& err);
    // Test-only per-frame sorting: reorders the instance buffers on the CPU and re-uploads them.
    // Returns the time spent [ms]. With kFixed this is a no-op.
    double sortForEye(SortMode mode, const float eye[3]);
    // Draws all Gaussians into the currently bound framebuffer (blend state is set here).
    void draw(const RenderParams& p);
    uint32_t count() const { return count_; }

private:
    void upload(const std::vector<uint32_t>* order);

    const Scene* scene_ = nullptr;
    uint32_t count_ = 0;
    GLuint program_ = 0, vao_ = 0, vbo_quad_ = 0, vbo_inst_ = 0, vbo_sh1_ = 0;
    GLint u_eye_ = -1, u_viewport_ = -1, u_px_per_m_ = -1, u_params_ = -1, u_near_far_aware_ = -1,
          u_sh_degree_ = -1, u_map_from_screen_ = -1, u_alpha_limits_ = -1, u_color_max_ = -1;
    bool has_sh1_ = false;
    bool order_is_file_ = true;
    std::vector<float> base_;      // interleaved instance data in file order (13 floats / Gaussian)
    std::vector<float> scratch_;
    std::vector<uint32_t> order_;
    std::vector<float> keys_;
};

}  // namespace gsw
