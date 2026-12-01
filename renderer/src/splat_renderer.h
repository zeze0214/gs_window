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

// Object ids the renderer can move (scene_meta.json "objects"; the 2026-11-13 map uses 1..13).
constexpr int kMaxObjects = 32;
// Gaussians in the never-seen space behind object k that only fill it with a blur carry the id kFillerBase + k.
constexpr int kFillerBase = 100;
// Copies of background (ObjectDrag::fillHoleByCopy) that fill the hole behind object k carry kCopyBase + k: they
// appear as the object is moved away.
constexpr int kCopyBase = 200;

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
    // Object move (touch drag): the Gaussians of object id k are drawn translated by obj_move[k][0..2]
    // (screen frame [m]) and brightened by obj_move[k][3] (0 = unchanged, 1 = white). Row 0 = no object.
    float obj_move[kMaxObjects][4] = {};
    // How far object k has been moved away from where it was captured: 0 = in place, 1 = away (its shadow
    // fillers are hidden by this much).
    float obj_away[kMaxObjects] = {};
    // Another camera (audience view): rows of view_rot = its x, y, z axes in the screen frame; the picture is the
    // window z' = 0 of that frame around view_origin; eye is then in that frame. alt_order: draw in the order made
    // by setAltOrder() (back to front for that camera) instead of the file order.
    bool view = false;
    float view_rot[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    float view_origin[3] = {0, 0, 0};
    bool alt_order = false;
};

class SplatRenderer {
public:
    ~SplatRenderer();
    // Uploads the scene (file order). sh_degree_max > 0 also uploads the SH degree-1 buffer.
    bool init(const Scene& scene, const std::string& shader_dir, int sh_degree_max, std::string& err);
    // Test-only per-frame sorting: reorders the instance buffers on the CPU and re-uploads them.
    // Returns the time spent [ms]. With kFixed this is a no-op.
    double sortForEye(SortMode mode, const float eye[3]);
    // Object move: the Gaussians of object `obj` (1..kMaxObjects-1) are drawn translated by `offset`. In kFixed
    // mode the next sortForEye() merges all moved objects back into the back-to-front order at their new depth
    // (the rest keeps the file order); call it again only when a depth changed noticeably.
    // All offsets zero = the file order.
    void setObjectOffset(int obj, const float offset[3]);
    // Draws all Gaussians into the currently bound framebuffer (blend state is set here).
    void draw(const RenderParams& p);
    uint32_t count() const { return count_; }
    // A second order of the Gaussians, back to front along `towards` (screen frame, pointing to the camera): for a
    // camera that looks along -towards (e.g. down from above). Built once; moved objects keep their place in it.
    bool setAltOrder(const float towards[3], std::string& err);
    // The same in two steps, for a camera that keeps moving: the order (CPU only, may run on another thread; the
    // scene must stay alive), then its upload (GL thread).
    std::vector<uint32_t> altOrder(const float towards[3]) const;
    bool uploadAltOrder(const std::vector<uint32_t>& order, std::string& err);

private:
    void bindInstanceAttribs(GLuint vbo_inst, GLuint vbo_sh1);
    void upload(const std::vector<uint32_t>* order);
    bool moveActive() const;
    const float* offsetOf(uint32_t i) const;   // offset of Gaussian i's object, nullptr = not moved
    float keyZ(uint32_t i) const;   // screen z of Gaussian i, moved object included

    const Scene* scene_ = nullptr;
    uint32_t count_ = 0;
    GLuint program_ = 0, vao_ = 0, vbo_quad_ = 0, vbo_inst_ = 0, vbo_sh1_ = 0;
    GLint u_eye_ = -1, u_viewport_ = -1, u_px_per_m_ = -1, u_params_ = -1, u_near_far_aware_ = -1,
          u_sh_degree_ = -1, u_map_from_screen_ = -1, u_alpha_limits_ = -1, u_color_max_ = -1,
          u_obj_move_ = -1, u_obj_away_ = -1, u_view_ = -1, u_view_origin_ = -1;
    GLuint vao_alt_ = 0, vbo_inst_alt_ = 0, vbo_sh1_alt_ = 0;
    bool has_sh1_ = false;
    bool order_is_file_ = true;
    float obj_off_[kMaxObjects][3] = {};   // per object id [m]
    bool order_stale_ = false;     // the moved object changed since the order was built (kFixed)
    std::vector<float> base_;      // interleaved instance data in file order (14 floats / Gaussian)
    std::vector<float> scratch_;
    std::vector<uint32_t> order_;
    std::vector<float> keys_;
};

}  // namespace gsw
