#include "object_drag.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace gsw {
namespace {

constexpr int kFillerBaseId = 100;   // = kFillerBase (splat_renderer.h): ids from here on are shadow fillers

float dot3(const float a[3], const float b[3]) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

}  // namespace

void ObjectDrag::touchRay(const float eye[3], const float uv[2], float screen_w_m, float screen_h_m, float dir[3]) {
    // Picture coordinates -> point on the screen plane (z = 0); the picture's top is +y.
    const float p[3] = {(uv[0] - 0.5f) * screen_w_m, (0.5f - uv[1]) * screen_h_m, 0.f};
    for (int i = 0; i < 3; ++i) dir[i] = p[i] - eye[i];
}

bool ObjectDrag::rayBox(const float origin[3], const float dir[3], const Box3& box, float margin, float& t) {
    float t0 = 0.f, t1 = 1e30f;
    for (int i = 0; i < 3; ++i) {
        const float lo = box.lo[i] - margin, hi = box.hi[i] + margin;
        if (std::fabs(dir[i]) < 1e-12f) {
            if (origin[i] < lo || origin[i] > hi) return false;
            continue;
        }
        float a = (lo - origin[i]) / dir[i], b = (hi - origin[i]) / dir[i];
        if (a > b) std::swap(a, b);
        t0 = std::max(t0, a);
        t1 = std::min(t1, b);
        if (t0 > t1) return false;
    }
    t = t0;
    return true;
}

bool ObjectDrag::objectBounds(const Scene& scene, int id, Box3& out) {
    std::vector<float> axis[3];
    for (uint64_t i = 0; i < scene.count && i < scene.obj.size(); ++i)
        if (scene.obj[i] == id)
            for (int k = 0; k < 3; ++k) axis[k].push_back(scene.pos[3 * i + k]);
    const size_t n = axis[0].size();
    if (n == 0) return false;
    // 1..99 % per axis: a few stray Gaussians labelled with the object must not blow up its box.
    for (int k = 0; k < 3; ++k) {
        std::vector<float>& v = axis[k];
        const size_t a = (n - 1) / 100, b = n - 1 - (n - 1) / 100;
        std::nth_element(v.begin(), v.begin() + a, v.end());
        out.lo[k] = v[a];
        std::nth_element(v.begin(), v.begin() + b, v.end());
        out.hi[k] = v[b];
    }
    out.valid = true;
    return true;
}

size_t ObjectDrag::adoptNearby(Scene& scene, int id, float margin_m, float below_m, Box3& before) {
    if (!objectBounds(scene, id, before)) return 0;
    // Up axis of the map in the screen frame (third row of map_from_screen's rotation): the largest component.
    const float* m = scene.map_from_screen;
    const float up[3] = {m[8], m[9], m[10]};
    int ua = 0;
    for (int k = 1; k < 3; ++k)
        if (std::fabs(up[k]) > std::fabs(up[ua])) ua = k;
    float lo[3], hi[3];
    for (int k = 0; k < 3; ++k) {
        lo[k] = before.lo[k] - margin_m;
        hi[k] = before.hi[k] + margin_m;
    }
    lo[2] = before.lo[2];   // screen z: nothing behind the object (away from the viewer)
    if (up[ua] >= 0) lo[ua] = before.lo[ua] - below_m;
    else hi[ua] = before.hi[ua] + below_m;
    size_t n = 0;
    for (uint64_t i = 0; i < scene.count && i < scene.obj.size(); ++i) {
        if (scene.obj[i] != 0) continue;
        const float* p = &scene.pos[3 * i];
        if (p[0] >= lo[0] && p[0] <= hi[0] && p[1] >= lo[1] && p[1] <= hi[1] && p[2] >= lo[2] && p[2] <= hi[2]) {
            scene.obj[i] = static_cast<uint16_t>(id);
            ++n;
        }
    }
    return n;
}

size_t ObjectDrag::markShadowFillers(Scene& scene, int id, const Box3& b, const std::vector<int>& movable,
                                     float margin_m, float below_m, float depth_m, float min_sigma_m, uint16_t mark) {
    if (!b.valid || scene.cov.size() < 6 * scene.count) return 0;
    (void)id;
    const float* m = scene.map_from_screen;
    const float up[3] = {m[8], m[9], m[10]};
    int ua = 0;
    for (int k = 1; k < 3; ++k)
        if (std::fabs(up[k]) > std::fabs(up[ua])) ua = k;
    float lo[3], hi[3];
    for (int k = 0; k < 3; ++k) {
        lo[k] = b.lo[k] - margin_m;
        hi[k] = b.hi[k] + margin_m;
    }
    lo[2] = b.lo[2] - depth_m;   // screen z: the column runs away from the viewer, behind the object
    if (up[ua] >= 0) lo[ua] = b.lo[ua] - below_m;
    else hi[ua] = b.hi[ua] + below_m;
    const float min_var = min_sigma_m * min_sigma_m;
    size_t n = 0;
    for (uint64_t i = 0; i < scene.count && i < scene.obj.size(); ++i) {
        const int o = scene.obj[i];
        if (o >= kFillerBaseId) continue;   // already a filler of another object
        if (std::find(movable.begin(), movable.end(), o) != movable.end()) continue;
        const float* p = &scene.pos[3 * i];
        if (p[0] < lo[0] || p[0] > hi[0] || p[1] < lo[1] || p[1] > hi[1] || p[2] < lo[2] || p[2] > hi[2]) continue;
        const float* c = &scene.cov[6 * i];   // xx, xy, xz, yy, yz, zz
        if (std::max(c[0], std::max(c[3], c[5])) <= min_var) continue;
        scene.obj[i] = mark;
        ++n;
    }
    return n;
}

size_t ObjectDrag::fillHoleByCopy(Scene& scene, const Box3& ob, int label, float pitch_m, uint16_t filler_mark,
                                  uint16_t copy_mark, std::string& log) {
    log.clear();
    Box3 lb;
    if (!ob.valid || !(pitch_m > 0.f) || !objectBounds(scene, label, lb)) return 0;
    const float kBin = 0.01f, kSmall2 = 0.008f * 0.008f;
    const int nbins = static_cast<int>(std::ceil((lb.hi[0] - lb.lo[0]) / kBin));
    if (nbins < 8) return 0;
    std::vector<int> dens(static_cast<size_t>(nbins), 0);
    auto small = [&](uint64_t i) {
        const float* c = &scene.cov[6 * i];
        return std::max(c[0], std::max(c[3], c[5])) < kSmall2;
    };
    for (uint64_t i = 0; i < scene.count; ++i) {
        if (scene.obj[i] != label || !small(i)) continue;
        const int b = static_cast<int>(std::floor((scene.pos[3 * i] - lb.lo[0]) / kBin));
        if (b >= 0 && b < nbins) ++dens[static_cast<size_t>(b)];
    }
    std::vector<int> sorted = dens;
    std::nth_element(sorted.begin(), sorted.begin() + nbins / 2, sorted.end());
    const float med = static_cast<float>(sorted[static_cast<size_t>(nbins / 2)]);
    if (med < 20.f) return 0;
    // The hole: bins under the object with less than half the median density.
    int b0 = -1, b1 = -1;
    for (int b = 0; b < nbins; ++b) {
        const float x0 = lb.lo[0] + b * kBin;
        const bool under = x0 + kBin > ob.lo[0] - 0.015f && x0 < ob.hi[0] + 0.015f;
        if (under && dens[static_cast<size_t>(b)] < 0.5f * med) {
            if (b0 < 0) b0 = b;
            b1 = b;
        }
    }
    if (b0 < 0) return 0;
    const float h0 = lb.lo[0] + b0 * kBin, h1 = lb.lo[0] + (b1 + 1) * kBin;
    // The source: the nearest well-captured stretch a whole number of pitches away, on the label.
    float shift = 0.f;
    bool found = false;
    for (int k = static_cast<int>(std::ceil((h1 - h0) / pitch_m)); k < 20 && !found; ++k) {
        for (int sgn = 1; sgn >= -1 && !found; sgn -= 2) {
            const float s = sgn * k * pitch_m, a = h0 + s, b = h1 + s;
            if (a < lb.lo[0] || b > lb.hi[0]) continue;
            bool ok = true;
            for (int bb = 0; bb < nbins && ok; ++bb) {
                const float x0 = lb.lo[0] + bb * kBin;
                if (x0 >= a - 0.005f && x0 < b - 0.005f && dens[static_cast<size_t>(bb)] < 0.8f * med) ok = false;
            }
            if (ok) {
                shift = s;
                found = true;
            }
        }
    }
    if (!found) return 0;
    auto inBand = [&](uint64_t i) {
        const float* p = &scene.pos[3 * i];
        return p[1] >= lb.lo[1] - 0.01f && p[1] <= lb.hi[1] + 0.01f && p[2] >= lb.lo[2] - 0.01f && p[2] <= lb.hi[2] + 0.01f;
    };
    std::vector<uint64_t> src;
    for (uint64_t i = 0; i < scene.count; ++i) {
        if (scene.obj[i] != label || !inBand(i)) continue;
        const float x = scene.pos[3 * i];
        if (x >= h0 + shift && x < h1 + shift) src.push_back(i);
        else if (x >= h0 && x < h1) scene.obj[i] = filler_mark;   // the thin, partly seen background in the hole
    }
    const bool sh1 = scene.sh1.size() >= 9 * scene.count;
    for (uint64_t i : src) {
        for (int k = 0; k < 3; ++k) scene.pos.push_back(scene.pos[3 * i + k] - (k == 0 ? shift : 0.f));
        for (int k = 0; k < 6; ++k) scene.cov.push_back(scene.cov[6 * i + k]);
        scene.opacity.push_back(scene.opacity[i]);
        for (int k = 0; k < 3; ++k) scene.sh0.push_back(scene.sh0[3 * i + k]);
        if (sh1)
            for (int k = 0; k < 9; ++k) scene.sh1.push_back(scene.sh1[9 * i + k]);
        scene.obj.push_back(copy_mark);
    }
    scene.count += src.size();
    char b[200];
    snprintf(b, sizeof b, "hole in object %d at x %.3f..%.3f m, filled with %zu copies from %+.1f cm (%.0f x %.2f mm)",
             label, h0, h1, src.size(), shift * 100.f, std::fabs(shift) / pitch_m, pitch_m * 1000.f);
    log = b;
    return src.size();
}

void ObjectDrag::sortByDepth(Scene& s) {
    std::vector<uint64_t> ord(s.count);
    for (uint64_t i = 0; i < s.count; ++i) ord[i] = i;
    std::stable_sort(ord.begin(), ord.end(), [&](uint64_t a, uint64_t b) { return s.pos[3 * a + 2] < s.pos[3 * b + 2]; });
    auto perm = [&](std::vector<float>& v, size_t n) {
        if (v.size() < n * s.count) return;
        std::vector<float> o(v.size());
        for (uint64_t i = 0; i < s.count; ++i)
            for (size_t k = 0; k < n; ++k) o[n * i + k] = v[n * ord[i] + k];
        v.swap(o);
    };
    perm(s.pos, 3);
    perm(s.cov, 6);
    perm(s.opacity, 1);
    perm(s.sh0, 3);
    perm(s.sh1, 9);
    std::vector<uint16_t> o(s.obj.size());
    for (uint64_t i = 0; i < s.count; ++i) o[i] = s.obj[ord[i]];
    s.obj.swap(o);
}

bool ObjectDrag::init(const Scene& scene, const ObjectDragConfig& cfg, std::string& err) {
    cfg_ = cfg;
    ready_ = held_ = false;
    for (float& o : offset_) o = 0.f;
    if (cfg.object_id <= 0 || cfg.object_id > 65535) {
        err = "object id must be 1..65535";
        return false;
    }
    if (cfg.rest_override.valid) {
        rest_ = cfg.rest_override;
    } else if (!objectBounds(scene, cfg.object_id, rest_)) {
        err = "the scene has no Gaussian with object id " + std::to_string(cfg.object_id) +
              ((scene.flags & kFlagHasObjectIds) ? "" : " (the scene file carries no object ids: re-pack from a PLY with object_id)");
        return false;
    }
    rest_.valid = true;
    rest_.center(centre_);

    // Map up (+z of the map frame) in the screen frame = third row of the rotation of map_from_screen.
    const float* m = scene.map_from_screen;
    float up[3] = {m[8], m[9], m[10]};
    const float len = std::sqrt(dot3(up, up));
    if (!(len > 0.5f)) {
        up[0] = 0;
        up[1] = 1;
        up[2] = 0;
    } else {
        for (float& u : up) u /= len;
    }
    for (int k = 0; k < 3; ++k) up_[k] = up[k];

    // Movement limits for the centre: inside the map's bounding box, and behind the screen plane.
    for (int k = 0; k < 3; ++k) {
        const float half = 0.5f * (rest_.hi[k] - rest_.lo[k]);
        lo_[k] = scene.bbox.valid ? scene.bbox.lo[k] + half : centre_[k] - 1.f;
        hi_[k] = scene.bbox.valid ? scene.bbox.hi[k] - half : centre_[k] + 1.f;
        if (k == 2) hi_[k] = std::min(hi_[k], -half - cfg.glass_gap_m);
        if (lo_[k] > centre_[k]) lo_[k] = centre_[k];   // the captured place is always allowed
        if (hi_[k] < centre_[k]) hi_[k] = centre_[k];
    }
    ready_ = true;
    return true;
}

bool ObjectDrag::planeHit(const float eye[3], const float dir[3], float out[3]) const {
    const float denom = dot3(up_, dir);
    if (std::fabs(denom) < 1e-6f) return false;
    const float t = (grab_h_ - dot3(up_, eye)) / denom;
    if (!(t > 0.f) || !std::isfinite(t)) return false;
    float d2 = 0;
    for (int i = 0; i < 3; ++i) {
        out[i] = eye[i] + t * dir[i];
        d2 += (out[i] - eye[i]) * (out[i] - eye[i]);
    }
    return d2 <= cfg_.max_reach_m * cfg_.max_reach_m;
}

void ObjectDrag::clampOffset(float off[3]) const {
    // The drag happens in a horizontal plane, so only the horizontal axes are limited.
    for (int k = 0; k < 3; ++k) {
        if (std::fabs(up_[k]) > 0.5f) continue;
        const float c = std::min(std::max(centre_[k] + off[k], lo_[k]), hi_[k]);
        off[k] = c - centre_[k];
    }
}

void ObjectDrag::setOffset(const float off[3]) {
    for (int k = 0; k < 3; ++k) offset_[k] = std::isfinite(off[k]) ? off[k] : 0.f;
    clampOffset(offset_);
}

void ObjectDrag::handle(const TouchEvent& e, const float eye[3], float screen_w_m, float screen_h_m, double now) {
    if (!ready_) return;
    last_event_t_ = now;
    switch (e.phase) {
        case TouchEvent::kGame:   // the mini-game switch is handled in main.cpp
            return;
        case TouchEvent::kReset:
            held_ = false;
            for (float& o : offset_) o = 0.f;
            return;
        case TouchEvent::kUp:
            held_ = false;
            return;
        case TouchEvent::kDown: {
            float dir[3];
            touchRay(eye, e.uv, screen_w_m, screen_h_m, dir);
            Box3 now_box = rest_;
            for (int k = 0; k < 3; ++k) {
                now_box.lo[k] += offset_[k];
                now_box.hi[k] += offset_[k];
            }
            float t = 0;
            if (rayBox(eye, dir, now_box, cfg_.pick_margin_m, t) && t > 0.f) {
                float grab[3];
                for (int k = 0; k < 3; ++k) grab[k] = eye[k] + t * dir[k];
                grab_h_ = dot3(up_, grab);
                held_ = true;
                last_uv_[0] = e.uv[0];
                last_uv_[1] = e.uv[1];
                ++picks_;
            } else {
                held_ = false;
                ++misses_;
            }
            return;
        }
        case TouchEvent::kMove: {
            if (!held_) return;
            float d_old[3], d_new[3], h_old[3], h_new[3];
            touchRay(eye, last_uv_, screen_w_m, screen_h_m, d_old);
            touchRay(eye, e.uv, screen_w_m, screen_h_m, d_new);
            last_uv_[0] = e.uv[0];
            last_uv_[1] = e.uv[1];
            // A ray that misses the plane (finger above the horizon, grazing angle) moves nothing; the
            // next event continues from this finger position, so the object never jumps.
            if (!planeHit(eye, d_old, h_old) || !planeHit(eye, d_new, h_new)) return;
            float step[3], s2 = 0;
            for (int k = 0; k < 3; ++k) {
                step[k] = h_new[k] - h_old[k];
                s2 += step[k] * step[k];
            }
            const float s = std::sqrt(s2);
            if (s > cfg_.max_step_m)
                for (float& v : step) v *= cfg_.max_step_m / s;
            for (int k = 0; k < 3; ++k) offset_[k] += step[k];
            clampOffset(offset_);
            return;
        }
    }
}

bool ObjectDrag::pickDistance(const float eye[3], const float uv[2], float screen_w_m, float screen_h_m, float& t) const {
    if (!ready_) return false;
    float dir[3];
    touchRay(eye, uv, screen_w_m, screen_h_m, dir);
    Box3 now_box = rest_;
    for (int k = 0; k < 3; ++k) {
        now_box.lo[k] += offset_[k];
        now_box.hi[k] += offset_[k];
    }
    return rayBox(eye, dir, now_box, cfg_.pick_margin_m, t) && t > 0.f;
}

void ObjectDrag::update(double now) {
    if (held_ && now - last_event_t_ > cfg_.hold_timeout_s) held_ = false;
}

std::string ObjectDrag::status() const {
    char b[160];
    snprintf(b, sizeof(b), "object %d %s  offset %+.1f %+.1f %+.1f cm  picks %lu misses %lu", cfg_.object_id,
             held_ ? "HELD" : "idle", offset_[0] * 100.f, offset_[1] * 100.f, offset_[2] * 100.f, picks_, misses_);
    return b;
}

}  // namespace gsw
