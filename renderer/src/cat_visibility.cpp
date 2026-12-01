#include "cat_visibility.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "object_drag.h"
#include "splat_renderer.h"

namespace gsw {
namespace {

double nowMs() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
constexpr float kHiddenBelow = 0.15f;   // a ray counts as blocked when less than this much light gets through
constexpr float kSeenAbove = 0.5f;      // ... and as free (the face is seen) when more than this does

}  // namespace

bool CatVisibility::init(const Scene& s, int cat_id, const Box3& cat_rest, const std::vector<int>& movable, std::string& err,
                         const std::vector<int>& keep_off, const std::vector<int>& ears_ok) {
    ready_ = false;
    if (s.cov.size() < 6 * s.count || s.obj.size() < s.count || s.opacity.size() < s.count || s.pos.size() < 3 * s.count) {
        err = "the scene has no covariance / object ids";
        return false;
    }
    cat_id_ = cat_id;
    cat_ = cat_rest;
    movable_ = movable;
    keep_off_ = keep_off;
    ears_ok_ = ears_ok;
    // Level frame: y = the map's up, x = the screen's x axis made horizontal, z = x cross y (horizontal, towards
    // the viewer). level = L * screen.
    const float* m = s.map_from_screen;
    float up[3] = {m[8], m[9], m[10]};
    const float ul = std::sqrt(up[0] * up[0] + up[1] * up[1] + up[2] * up[2]);
    if (!(ul > 0.5f)) {
        up[0] = 0;
        up[1] = 1;
        up[2] = 0;
    } else {
        for (float& u : up) u /= ul;
    }
    float xa[3] = {1.f - up[0] * up[0], -up[0] * up[1], -up[0] * up[2]};   // ex minus its part along up
    const float xl = std::sqrt(xa[0] * xa[0] + xa[1] * xa[1] + xa[2] * xa[2]);
    if (!(xl > 0.2f)) {
        err = "the map's up axis points along the screen's x axis";
        return false;
    }
    for (float& v : xa) v /= xl;
    const float za[3] = {xa[1] * up[2] - xa[2] * up[1], xa[2] * up[0] - xa[0] * up[2], xa[0] * up[1] - xa[1] * up[0]};
    if (!(za[2] > 0.3f)) {
        err = "the screen is too close to horizontal (or the map's up points away from it)";
        return false;
    }
    for (int k = 0; k < 3; ++k) {
        L_[k] = xa[k];
        L_[3 + k] = up[k];
        L_[6 + k] = za[k];
    }
    up_ = 1;
    up_sign_ = 1.f;
    cat_front_zs_ = cat_rest.hi[2];
    std::vector<float> lp(3 * s.count);   // level-frame positions
    for (uint64_t i = 0; i < s.count; ++i) toLevel(&s.pos[3 * i], &lp[3 * i]);
    // Robust (1..99 % per axis) bounds of a set of Gaussians in the level frame.
    auto bounds = [&](const std::function<bool(uint64_t)>& take, Box3& out) {
        std::vector<float> axis[3];
        for (uint64_t i = 0; i < s.count; ++i)
            if (take(i))
                for (int k = 0; k < 3; ++k) axis[k].push_back(lp[3 * i + k]);
        const size_t n = axis[0].size();
        if (n == 0) return false;
        for (int k = 0; k < 3; ++k) {
            std::vector<float>& v = axis[k];
            const size_t lo = (n - 1) / 100, hi = n - 1 - (n - 1) / 100;
            std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(lo), v.end());
            out.lo[k] = v[lo];
            std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(hi), v.end());
            out.hi[k] = v[hi];
        }
        out.valid = true;
        return true;
    };
    // The cat's own box: its Gaussians inside the box the drag uses (which leaves out the desk Gaussians that
    // were given its id so that they move with it).
    const bool cat_ok = bounds([&](uint64_t i) {
        if (s.obj[i] != cat_id) return false;
        for (int k = 0; k < 3; ++k)
            if (s.pos[3 * i + k] < cat_rest.lo[k] - 0.003f || s.pos[3 * i + k] > cat_rest.hi[k] + 0.003f) return false;
        return true;
    }, cat_);
    if (!cat_ok) {   // no Gaussians to measure: the corners of the given box
        for (int c = 0; c < 8; ++c) {
            const float p[3] = {(c & 1) ? cat_rest.hi[0] : cat_rest.lo[0], (c & 2) ? cat_rest.hi[1] : cat_rest.lo[1],
                                (c & 4) ? cat_rest.hi[2] : cat_rest.lo[2]};
            float l[3];
            toLevel(p, l);
            for (int k = 0; k < 3; ++k) {
                cat_.lo[k] = c ? std::min(cat_.lo[k], l[k]) : l[k];
                cat_.hi[k] = c ? std::max(cat_.hi[k], l[k]) : l[k];
            }
        }
        cat_.valid = true;
    }
    // Points on the cat's outline: a grid of 4 columns x 5 rows over its width and height (level frame); in each
    // cell, of its solid Gaussians, the one nearest to the viewer. Top row first (the ear tips go first: they are
    // what shows first over an object). Plus all its solid Gaussians (thinned out) for auditVisible.
    body_.clear();
    all_.clear();
    {
        constexpr int kCols = 4, kRows = 5;
        std::array<float, 3> best[kRows][kCols];
        int cnt[kRows][kCols] = {};
        std::vector<std::array<float, 3>> solid;
        for (uint64_t i = 0; cat_ok && i < s.count; ++i) {
            if (s.obj[i] != cat_id || s.opacity[i] < 0.5f) continue;
            bool in = true;
            for (int k = 0; k < 3 && in; ++k)
                in = s.pos[3 * i + k] >= cat_rest.lo[k] - 0.003f && s.pos[3 * i + k] <= cat_rest.hi[k] + 0.003f;
            if (!in) continue;
            const std::array<float, 3> l = {lp[3 * i], lp[3 * i + 1], lp[3 * i + 2]};
            solid.push_back(l);
            const float wx = cat_.hi[0] - cat_.lo[0], wy = cat_.hi[1] - cat_.lo[1];
            if (!(wx > 1e-4f) || !(wy > 1e-4f)) continue;
            const int c = std::min(kCols - 1, std::max(0, static_cast<int>((l[0] - cat_.lo[0]) / wx * kCols)));
            const int r = std::min(kRows - 1, std::max(0, static_cast<int>((cat_.hi[1] - l[1]) / wy * kRows)));   // 0 = top
            if (cnt[r][c] == 0 || l[2] > best[r][c][2]) best[r][c] = l;
            ++cnt[r][c];
        }
        for (int r = 0; r < kRows; ++r) {
            for (int c = 0; c < kCols; ++c)
                if (cnt[r][c] >= 3) body_.push_back(best[r][c]);   // (a cell with a stray Gaussian or two: left out)
            if (r == 0) top_row_ = static_cast<int>(body_.size());
        }
        const size_t step = std::max<size_t>(1, solid.size() / 400);
        for (size_t i = 0; i < solid.size(); i += step) all_.push_back(solid[i]);
    }
    if (body_.size() < 6) {   // no Gaussians to take them from: 3 heights x 3 across, in the middle of its depth
        body_.clear();
        static const float hs[3] = {0.93f, 0.68f, 0.38f}, ls[3] = {0.5f, 0.15f, 0.85f};
        for (int k = 0; k < 9; ++k)
            body_.push_back({cat_.lo[0] + ls[k % 3] * (cat_.hi[0] - cat_.lo[0]), cat_.lo[1] + hs[k / 3] * (cat_.hi[1] - cat_.lo[1]),
                             0.5f * (cat_.lo[2] + cat_.hi[2])});
        top_row_ = 3;
    }
    kBody = static_cast<int>(body_.size());
    kRays = kEyes * kBody;
    boxes_.assign(kMaxObjects, Box3());
    for (int id = 1; id < kMaxObjects; ++id)
        if (id != cat_id) bounds([&](uint64_t i) { return s.obj[i] == id; }, boxes_[static_cast<size_t>(id)]);
    // Front edge (towards the viewer) of every keep-off object, per centimetre of x: the 98th percentile of the
    // z of its solid Gaussians in that strip. Strips with too few Gaussians (hidden behind something when the
    // map was captured) take the value of the nearest strip that has one.
    edges_.clear();
    for (int id : keep_off_) {
        if (id <= 0 || id >= kMaxObjects || !boxes_[static_cast<size_t>(id)].valid) continue;
        const Box3& b = boxes_[static_cast<size_t>(id)];
        const int n = std::max(1, static_cast<int>(std::ceil((b.hi[0] - b.lo[0]) / 0.01f)));
        std::vector<std::vector<float>> zs(static_cast<size_t>(n));
        for (uint64_t i = 0; i < s.count; ++i) {
            if (s.obj[i] != id || s.opacity[i] < 0.3f) continue;
            const int k = static_cast<int>(std::floor((lp[3 * i] - b.lo[0]) / 0.01f));
            if (k >= 0 && k < n) zs[static_cast<size_t>(k)].push_back(lp[3 * i + 2]);
        }
        Edge e;
        e.x0 = b.lo[0];
        e.front.assign(static_cast<size_t>(n), std::nanf(""));
        for (int k = 0; k < n; ++k) {
            std::vector<float>& v = zs[static_cast<size_t>(k)];
            if (v.size() < 15) continue;
            const size_t q = v.size() * 98 / 100;
            std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(q), v.end());
            e.front[static_cast<size_t>(k)] = v[q];
        }
        for (int k = 0; k < n; ++k) {
            if (!std::isnan(e.front[static_cast<size_t>(k)])) continue;
            for (int d = 1; d < n; ++d) {
                const int lo = k - d, hi = k + d;
                if (lo >= 0 && zs[static_cast<size_t>(lo)].size() >= 15) {
                    e.front[static_cast<size_t>(k)] = e.front[static_cast<size_t>(lo)];
                    break;
                }
                if (hi < n && zs[static_cast<size_t>(hi)].size() >= 15) {
                    e.front[static_cast<size_t>(k)] = e.front[static_cast<size_t>(hi)];
                    break;
                }
            }
        }
        edges_.push_back(e);
    }
    g_.clear();
    g_.reserve(s.count);
    for (uint64_t i = 0; i < s.count; ++i) {
        const int id = s.obj[i];
        if (id == cat_id || id == kFillerBase + cat_id || id == kCopyBase + cat_id) continue;   // the cat itself
        if (s.opacity[i] < 0.02f) continue;
        // Covariance in the level frame: L S L^T.
        const float* cs = &s.cov[6 * i];
        const double S[3][3] = {{cs[0], cs[1], cs[2]}, {cs[1], cs[3], cs[4]}, {cs[2], cs[4], cs[5]}};
        double LS[3][3], Cl[3][3];
        for (int r = 0; r < 3; ++r)
            for (int k = 0; k < 3; ++k) LS[r][k] = L_[3 * r] * S[0][k] + L_[3 * r + 1] * S[1][k] + L_[3 * r + 2] * S[2][k];
        for (int r = 0; r < 3; ++r)
            for (int k = 0; k < 3; ++k) Cl[r][k] = LS[r][0] * L_[3 * k] + LS[r][1] * L_[3 * k + 1] + LS[r][2] * L_[3 * k + 2];
        const double xx = Cl[0][0] + 1e-9, xy = Cl[0][1], xz = Cl[0][2], yy = Cl[1][1] + 1e-9, yz = Cl[1][2], zz = Cl[2][2] + 1e-9;
        const double det = xx * (yy * zz - yz * yz) - xy * (xy * zz - yz * xz) + xz * (xy * yz - yy * xz);
        if (!(det > 1e-30) || !std::isfinite(det)) continue;
        G g;
        for (int k = 0; k < 3; ++k) g.c[k] = lp[3 * i + k];
        g.zs = s.pos[3 * i + 2];
        g.a[0] = static_cast<float>((yy * zz - yz * yz) / det);
        g.a[1] = static_cast<float>((xz * yz - xy * zz) / det);
        g.a[2] = static_cast<float>((xy * yz - xz * yy) / det);
        g.a[3] = static_cast<float>((xx * zz - xz * xz) / det);
        g.a[4] = static_cast<float>((xy * xz - xx * yz) / det);
        g.a[5] = static_cast<float>((xx * yy - xy * xy) / det);
        g.op = s.opacity[i];
        g.r2 = 9.f * static_cast<float>(xx + yy + zz);
        g.id = static_cast<uint16_t>(id);
        g_.push_back(g);
    }
    ready_ = !g_.empty();
    if (!ready_) err = "no Gaussians";
    return ready_;
}

float CatVisibility::transmittance(const float o[3], const float p[3], float z_front, const Moves* mv,
                                   const std::vector<uint32_t>* subset, float stop_below) const {
    const float d[3] = {p[0] - o[0], p[1] - o[1], p[2] - o[2]};
    const float dd = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    if (!(dd > 1e-12f)) return 1.f;
    float T = 1.f;
    const size_t n = subset ? subset->size() : g_.size();
    for (size_t j = 0; j < n; ++j) {
        const G& g = g_[subset ? (*subset)[j] : j];
        float c[3] = {g.c[0], g.c[1], g.c[2]};
        float zs = g.zs;
        float op = g.op;
        if (g.id) {
            if (g.id >= kCopyBase) {   // copies of background show only once their object is moved away
                const int k = g.id - kCopyBase;
                op *= (mv && mv->obj_away && k < kMaxObjects) ? mv->obj_away[k] : 0.f;
            } else if (g.id >= kFillerBase) {   // fillers fade out then
                const int k = g.id - kFillerBase;
                if (mv && mv->obj_away && k < kMaxObjects) op *= 1.f - mv->obj_away[k];
            } else if (mv && mv->obj_move && g.id < kMaxObjects) {
                for (int k = 0; k < 3; ++k) c[k] += mv->obj_move[g.id][k];
                zs += screenZ(mv->obj_move[g.id]);
            }
            if (op < 0.004f) continue;
        }
        const float q[3] = {c[0] - o[0], c[1] - o[1], c[2] - o[2]};
        // Drawn over the cat = centre nearer to the viewer than the cat's front in SCREEN z (the renderer's draw
        // order), and in front of the eye.
        if (zs <= z_front) continue;
        const float t = (q[0] * d[0] + q[1] * d[1] + q[2] * d[2]) / dd;
        if (t < 0.02f) continue;
        const float dist2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] - t * t * dd;
        if (dist2 > g.r2) continue;
        // Smallest Mahalanobis distance of the line o + t d to the Gaussian (w = o - centre): the peak of the
        // Gaussian along the ray, which is what the splat contributes to that pixel.
        const float* a = g.a;
        const float w[3] = {-q[0], -q[1], -q[2]};
        const float aw[3] = {a[0] * w[0] + a[1] * w[1] + a[2] * w[2], a[1] * w[0] + a[3] * w[1] + a[4] * w[2],
                             a[2] * w[0] + a[4] * w[1] + a[5] * w[2]};
        const float ad[3] = {a[0] * d[0] + a[1] * d[1] + a[2] * d[2], a[1] * d[0] + a[3] * d[1] + a[4] * d[2],
                             a[2] * d[0] + a[4] * d[1] + a[5] * d[2]};
        const float dad = d[0] * ad[0] + d[1] * ad[1] + d[2] * ad[2];
        if (!(dad > 0.f)) continue;
        const float daw = d[0] * aw[0] + d[1] * aw[1] + d[2] * aw[2];
        const float m2 = w[0] * aw[0] + w[1] * aw[1] + w[2] * aw[2] - daw * daw / dad;
        if (m2 > 11.f) continue;   // alpha below 1/255
        const float alpha = std::min(0.99f, op * std::exp(-0.5f * std::max(m2, 0.f)));
        if (alpha < 1.f / 255.f) continue;
        T *= 1.f - alpha;
        if (T < stop_below) return T;
    }
    return T;
}

std::vector<uint32_t> CatVisibility::bundle(const float eye[3], const float off[3], const std::vector<uint32_t>& sub,
                                            const Moves* mv, float eye_spread) const {
    std::vector<uint32_t> out;
    float c0[3], half2 = 0.f;
    for (int i = 0; i < 3; ++i) {
        c0[i] = 0.5f * (cat_.lo[i] + cat_.hi[i]) + off[i];
        half2 += 0.25f * (cat_.hi[i] - cat_.lo[i]) * (cat_.hi[i] - cat_.lo[i]);
    }
    const float d[3] = {c0[0] - eye[0], c0[1] - eye[1], c0[2] - eye[2]};
    const float dd = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    if (!(dd > 1e-12f)) return out;
    const float tube = std::max(std::sqrt(half2), eye_spread) + 0.005f;   // the rays stay within this of the middle line
    const float z_front = cat_front_zs_ + screenZ(off);
    for (uint32_t idx : sub) {
        const G& g = g_[idx];
        float c[3] = {g.c[0], g.c[1], g.c[2]};
        float zs = g.zs;
        if (g.id && g.id < kFillerBase && mv && mv->obj_move && g.id < kMaxObjects) {
            for (int k = 0; k < 3; ++k) c[k] += mv->obj_move[g.id][k];
            zs += screenZ(mv->obj_move[g.id]);
        }
        if (zs <= z_front) continue;
        const float q[3] = {c[0] - eye[0], c[1] - eye[1], c[2] - eye[2]};
        const float t = (q[0] * d[0] + q[1] * d[1] + q[2] * d[2]) / dd;
        if (t < 0.02f) continue;
        const float dist2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] - t * t * dd;
        const float reach = tube + std::sqrt(g.r2);
        if (dist2 > reach * reach) continue;
        out.push_back(idx);
    }
    return out;
}

void CatVisibility::bodyPoint(int k, const float off[3], float p[3]) const {
    for (int i = 0; i < 3; ++i) p[i] = body_[static_cast<size_t>(k)][static_cast<size_t>(i)] + off[i];
}

void CatVisibility::facePoint(int k, const float off[3], float p[3]) const {
    // The head is the upper third of the figure and looks at the viewer: two heights x three across, on the
    // side towards the viewer.
    static const float hs[2] = {0.84f, 0.66f}, ls[3] = {0.5f, 0.22f, 0.78f};
    const int lat = up_ == 0 ? 1 : 0;
    for (int i = 0; i < 3; ++i) p[i] = 0.5f * (cat_.lo[i] + cat_.hi[i]) + off[i];
    p[lat] = cat_.lo[lat] + ls[k % 3] * (cat_.hi[lat] - cat_.lo[lat]) + off[lat];
    const float bottom = up_sign_ > 0 ? cat_.lo[up_] : cat_.hi[up_];
    p[up_] = bottom + up_sign_ * hs[k / 3] * (cat_.hi[up_] - cat_.lo[up_]) + off[up_];
    p[2] = cat_.lo[2] + 0.75f * (cat_.hi[2] - cat_.lo[2]) + off[2];
}

int CatVisibility::hiddenRays(const float eye[3], const float off[3], const std::vector<uint32_t>& sub, const Moves* mv) const {
    // The eye itself first, then 3 cm to the left, right and higher: a small head move must not give it away.
    static const float de[kEyes][2] = {{0, 0}, {-0.03f, 0}, {0.03f, 0}, {0, 0.03f}};
    const std::vector<uint32_t> near = bundle(eye, off, sub, mv, 0.03f);
    int n = 0;
    for (int e = 0; e < kEyes; ++e) {
        const float o[3] = {eye[0] + de[e][0], eye[1] + de[e][1], eye[2]};
        for (int k = 0; k < kBody; ++k) {
            float p[3];
            bodyPoint(k, off, p);
            if (transmittance(o, p, cat_front_zs_ + screenZ(off), mv, &near, kHiddenBelow) >= kHiddenBelow) return n;
            ++n;
        }
    }
    return n;
}

int CatVisibility::outlineCovered(const float eye[3], const float off[3], const std::vector<uint32_t>& sub, const Moves* mv) const {
    const std::vector<uint32_t> near = bundle(eye, off, sub, mv, 0.f);
    const float zf = cat_front_zs_ + screenZ(off);
    int n = 0;
    for (int k = 0; k < kBody; ++k) {
        float p[3];
        bodyPoint(k, off, p);
        if (transmittance(eye, p, zf, mv, &near, kSeenAbove) < kSeenAbove) ++n;
    }
    return n;
}

bool CatVisibility::allHidden(const float eye[3], const float off[3], const std::vector<uint32_t>& sub, const Moves* mv) const {
    static const float de[kEyes][2] = {{0, 0}, {-0.03f, 0}, {0.03f, 0}, {0, 0.03f}};
    const std::vector<uint32_t> near = bundle(eye, off, sub, mv, 0.03f);
    const float zf = cat_front_zs_ + screenZ(off);
    for (int e = 0; e < kEyes; ++e) {
        const float o[3] = {eye[0] + de[e][0], eye[1] + de[e][1], eye[2]};
        for (const auto& a : all_) {
            const float p[3] = {a[0] + off[0], a[1] + off[1], a[2] + off[2]};
            if (transmittance(o, p, zf, mv, &near, kSeenAbove) >= kSeenAbove) return false;
        }
    }
    return true;
}

int CatVisibility::faceSeenFrom(const float eye[3], const float off[3], const std::vector<uint32_t>& sub, const Moves* mv) const {
    const std::vector<uint32_t> near = bundle(eye, off, sub, mv, 0.f);
    int seen = 0;
    for (int k = 0; k < kFacePoints; ++k) {
        float p[3];
        facePoint(k, off, p);
        if (transmittance(eye, p, cat_front_zs_ + screenZ(off), mv, &near, kSeenAbove) >= kSeenAbove) ++seen;
    }
    return seen;
}

bool CatVisibility::hiddenButEars(const float eye[3], const float off[3], const std::vector<uint32_t>& sub, const Moves* mv) const {
    static const float de[3] = {0.f, -0.03f, 0.03f};
    const float zf = cat_front_zs_ + screenZ(off);
    const std::vector<uint32_t> near = bundle(eye, off, sub, mv, 0.03f);
    for (int k = 0; k < kFacePoints; ++k) {   // the face, from the eye itself
        float p[3];
        facePoint(k, off, p);
        if (transmittance(eye, p, zf, mv, &near, kHiddenBelow) >= kHiddenBelow) return false;
    }
    for (int e = 0; e < 3; ++e) {   // the two lower rows of the body, also from 3 cm to either side
        const float o[3] = {eye[0] + de[e], eye[1], eye[2]};
        for (int k = top_row_; k < kBody; ++k) {
            float p[3];
            bodyPoint(k, off, p);
            if (transmittance(o, p, zf, mv, &near, kHiddenBelow) >= kHiddenBelow) return false;
        }
    }
    return true;
}

bool CatVisibility::shownByMoving(const float eye[3], const float off[3], const std::vector<uint32_t>& sub, const Moves* now,
                                  int only_id) const {
    for (int id : movable_) {
        if (only_id > 0 && id != only_id) continue;
        if (id <= 0 || id >= kMaxObjects) continue;
        float move[kMaxObjects][4] = {};
        float away[kMaxObjects] = {};
        if (now && now->obj_move && now->obj_away)   // the other objects stay where they are now
            for (int k = 0; k < kMaxObjects; ++k) {
                for (int i = 0; i < 4; ++i) move[k][i] = now->obj_move[k][i];
                away[k] = now->obj_away[k];
            }
        move[id][0] += 10.f;   // far out of the way
        away[id] = 1.f;
        Moves mv;
        mv.obj_move = move;
        mv.obj_away = away;
        const std::vector<uint32_t> near = bundle(eye, off, sub, &mv, 0.f);
        int seen = 0;
        for (int k = 0; k < kFacePoints; ++k) {
            float p[3];
            facePoint(k, off, p);
            if (transmittance(eye, p, cat_front_zs_ + screenZ(off), &mv, &near, kSeenAbove) >= kSeenAbove) ++seen;
        }
        if (seen >= 4) return true;
    }
    return false;
}

bool CatVisibility::offLimits(const float off[3]) const {
    // Across the cat's width (plus 2 mm each side), nothing of it may be at or behind the front edge of a
    // keep-off object (behind = away from the viewer = smaller screen z): not on it, not behind it.
    const float half_x = 0.5f * (cat_.hi[0] - cat_.lo[0]) + 0.002f, half_z = 0.5f * (cat_.hi[2] - cat_.lo[2]);
    const float x = 0.5f * (cat_.lo[0] + cat_.hi[0]) + off[0], back = 0.5f * (cat_.lo[2] + cat_.hi[2]) + off[2] - half_z;
    for (const Edge& e : edges_) {
        const int n = static_cast<int>(e.front.size());
        const int k0 = static_cast<int>(std::floor((x - half_x - e.x0) / 0.01f)), k1 = static_cast<int>(std::floor((x + half_x - e.x0) / 0.01f));
        for (int k = std::max(k0, 0); k <= k1 && k < n; ++k) {
            const float f = e.front[static_cast<size_t>(k)];
            if (!std::isnan(f) && back < f) return true;   // (the edge is already the outermost 2 % of the keyboard)
        }
    }
    return false;
}

float CatVisibility::standHeight(float x, float z, bool& blocked, bool skip_movable, int ignore_id) const {
    // Is the space the cat would take up free? Counts the solid Gaussians inside its footprint between 1.5 cm
    // above the level of its feet (the desk mat and its noise lie below that) and the top of its head. What is
    // above its head at the edge does not matter (the lid of the cup hangs over the free strip behind the cup), nor does
    // what the capture never saw (the back of the cup near the desk is missing in the map: that space is free
    // here, as it is in the picture). Fillers (blur that fades out) do not count; copies that fill a hole in the
    // keyboard do, they are what is drawn there once the object in front is moved.
    // The cat always stands at the level it was captured at (on the desk), so the height returned is 0.
    const float half_x = 0.5f * (cat_.hi[0] - cat_.lo[0]) + 0.003f, half_z = 0.5f * (cat_.hi[2] - cat_.lo[2]);
    const float feet = up_sign_ > 0 ? cat_.lo[up_] : cat_.hi[up_];
    const float top = (cat_.hi[up_] - cat_.lo[up_]) + 0.005f;
    int inside = 0, ground = 0, over = 0;   // over: right above its head (it would be under / inside an object)
    for (const G& g : g_) {
        if (g.id >= kFillerBase && g.id < kCopyBase) continue;
        if (ignore_id && g.id == ignore_id) continue;
        if (skip_movable && g.id > 0 && g.id < kFillerBase && std::find(movable_.begin(), movable_.end(), static_cast<int>(g.id)) != movable_.end()) continue;
        if (g.op < 0.3f || std::fabs(g.c[0] - x) > half_x || std::fabs(g.c[2] - z) > half_z) continue;
        const float h = up_sign_ * (g.c[up_] - feet);
        if (h > 0.015f && h < top) ++inside;
        else if (h >= -0.01f && h <= 0.015f) ++ground;
        else if (h >= top && h < top + 0.12f && std::fabs(g.c[0] - x) < 0.5f * half_x && std::fabs(g.c[2] - z) < 0.5f * half_z) ++over;
    }
    if (std::getenv("GSW_GAME_DEBUG"))
        fprintf(stderr, "game debug: stand x %+.3f z %+.3f: %d Gaussians in the cat's space, %d at desk level, %d right above%c", x, z, inside, ground, over, 10);
    // Not under an object either: the scarf is a hollow shell in the map, and "inside the scarf" is not behind
    // it. Only the middle of the footprint is looked at, so the rim of the cup's lid may still hang over the cat.
    blocked = inside > 20 || over > 6;
    return 0.f;
}

void CatVisibility::levelMoves(const Moves* in, LevelMoves& out) const {
    for (int k = 0; k < kMaxObjects; ++k) {
        if (in && in->obj_move) {
            toLevel(in->obj_move[k], out.move[k]);
            out.move[k][3] = in->obj_move[k][3];
        } else {
            for (float& v : out.move[k]) v = 0.f;
        }
    }
    out.mv.obj_move = out.move;
    out.mv.obj_away = in ? in->obj_away : nullptr;
    out.mv.held_id = in ? in->held_id : 0;
    out.mv.allow_moved = in ? in->allow_moved : false;
}

bool CatVisibility::findHidingPlace(const float eye[3], const std::vector<std::array<float, 3>>& extra, const float* prev,
                                    const std::function<void(float[3])>& clamp, std::mt19937& rng, Place& out,
                                    float lean_share, const Moves* mv, double budget_ms) const {
    // Screen frame in, screen frame out; the search itself works in the level frame.
    float eye_l[3], prev_l[3];
    toLevel(eye, eye_l);
    if (prev) toLevel(prev, prev_l);
    std::vector<std::array<float, 3>> extra_l(extra.size());
    for (size_t i = 0; i < extra.size(); ++i) toLevel(extra[i].data(), extra_l[i].data());
    LevelMoves lm;
    if (mv) levelMoves(mv, lm);
    const std::function<void(float[3])> clamp_l = [&](float o[3]) {
        if (!clamp) return;
        float s[3];
        toScreen(o, s);
        clamp(s);
        toLevel(s, o);
    };
    if (!findLevel(eye_l, extra_l, prev ? prev_l : nullptr, clamp_l, rng, out, lean_share, mv ? &lm.mv : nullptr, budget_ms)) return false;
    float off_s[3];
    toScreen(out.offset, off_s);
    for (int k = 0; k < 3; ++k) out.offset[k] = off_s[k];
    return true;
}

bool CatVisibility::findLevel(const float eye[3], const std::vector<std::array<float, 3>>& extra, const float* prev,
                                    const std::function<void(float[3])>& clamp, std::mt19937& rng, Place& out,
                                    float lean_share, const Moves* mv, double budget_ms) const {
    if (!ready_) return false;
    const double t0 = nowMs();
    const float half_x = 0.5f * (cat_.hi[0] - cat_.lo[0]), half_z = 0.5f * (cat_.hi[2] - cat_.lo[2]);
    const float cx = 0.5f * (cat_.lo[0] + cat_.hi[0]), cz = 0.5f * (cat_.lo[2] + cat_.hi[2]);
    // The cat's footprint at `off` must not overlap one of the movable objects (their boxes); everything else
    // is judged by the height of what is there (standHeight).
    const bool dbg = std::getenv("GSW_GAME_DEBUG") != nullptr;   // prints why candidates were dropped
    static const float kZero[4] = {0.f, 0.f, 0.f, 0.f};
    int hit_id = 0;
    auto collides = [&](const float off[3]) {
        const float m = 0.004f;
        for (int id : movable_) {
            if (id <= 0 || id >= kMaxObjects) continue;
            const Box3& b = boxes_[static_cast<size_t>(id)];
            if (!b.valid) continue;
            const float* mo = (mv && mv->obj_move) ? mv->obj_move[id] : kZero;   // where the object is now
            if (cat_.lo[up_] + off[up_] > b.hi[up_] + mo[up_] || cat_.hi[up_] + off[up_] < b.lo[up_] + mo[up_]) continue;
            if (cx + off[0] + half_x + m > b.lo[0] + mo[0] && cx + off[0] - half_x - m < b.hi[0] + mo[0] &&
                cz + off[2] + half_z + m > b.lo[2] + mo[2] && cz + off[2] - half_z - m < b.hi[2] + mo[2]) {
                hit_id = id;
                return true;
            }
        }
        return false;
    };
    // Candidates behind each movable object (away from the viewer = smaller screen z), one group per object.
    if (!cands_built_) {
    cands_built_ = true;
    for (int id : movable_) {
        if (id <= 0 || id >= kMaxObjects || !boxes_[static_cast<size_t>(id)].valid) continue;
        const Box3& b = boxes_[static_cast<size_t>(id)];
        std::vector<Cand> g;
        int n_all = 0, n_clamp = 0, n_tall = 0, n_on = 0, n_hit[kMaxObjects] = {};
        // Also a little beyond its sides and further back: places a lean can reveal (they are used only if the
        // eye cannot see them now).
        // The box is only where to look: an object is not a box (the cup is wider at the top than at the desk, the
        // back of the scarf runs at an angle), so the rows start at the middle of the box, and standHeight() decides
        // from the map whether the space is free.
        const bool overlap = std::find(overlap_ok_.begin(), overlap_ok_.end(), id) != overlap_ok_.end() && overlap_m_ > 0.f;
        for (float x = b.lo[0] - 0.04f + half_x; x <= b.hi[0] + 0.04f - half_x + 1e-4f; x += 0.012f) {
            int rank = 0;   // free places in this column so far, going away from the viewer
            // An object the cat may press into (setOverlap): where its back is in this column (the 3rd percentile
            // of the level z of its solid Gaussians across the cat's width).
            float back_edge = std::nanf("");
            if (overlap) {
                std::vector<float> zs;
                for (const G& gg : g_)
                    if (gg.id == id && gg.op >= 0.3f && std::fabs(gg.c[0] - x) < half_x) zs.push_back(gg.c[2]);
                if (zs.size() >= 20) {
                    const size_t q = zs.size() * 3 / 100;
                    std::nth_element(zs.begin(), zs.begin() + static_cast<std::ptrdiff_t>(q), zs.end());
                    back_edge = zs[q];
                }
            }
            for (float gap = -0.5f * (b.hi[2] - b.lo[2]); gap <= 0.125f; gap += 0.006f) {
                Cand c;
                c.off[0] = x - cx;
                c.off[1] = 0.f;
                c.off[2] = (b.lo[2] - gap - half_z) - cz;
                c.off[up_] = 0.f;
                c.behind = id;
                ++n_all;
                float cl[3] = {c.off[0], c.off[1], c.off[2]};
                if (clamp) clamp(cl);
                if (std::fabs(cl[0] - c.off[0]) > 1e-4f || std::fabs(cl[2] - c.off[2]) > 1e-4f) {   // outside the map
                    ++n_clamp;
                    continue;
                }
                if (gap > 0.f && collides(c.off)) {   // (behind the box of this object, but inside another one's)
                    ++n_hit[hit_id];
                    continue;
                }
                bool blocked = false;
                float lift = standHeight(x, cz + c.off[2], blocked);
                // Pressed into the back of an object it may overlap: only that object is in the way there.
                if (blocked && !std::isnan(back_edge) && cz + c.off[2] + half_z - back_edge <= overlap_m_) {
                    blocked = false;
                    lift = standHeight(x, cz + c.off[2], blocked, false, id);
                }
                if (dbg && std::getenv("GSW_GAME_DEBUG")[0] == '2')
                    fprintf(stderr, "game debug2: obj %d x %+.3f gap %+.3f z %+.3f: %s lift %.3f%c", id, x - cx, gap, c.off[2],
                            blocked ? "blocked" : (offLimits(c.off) ? "offlimits" : "free"), lift, 10);
                if (blocked || lift > 0.012f || offLimits(c.off)) {   // only on the desk itself, away from the keyboard
                    ++n_tall;
                    continue;
                }
                c.off[up_] = up_sign_ * lift;   // on the desk (the mat is a few mm thick)
                if (lift > 0.f) ++n_on;
                c.rank = rank++;
                g.push_back(c);
            }
        }
        if (dbg) {
            fprintf(stderr, "game debug: behind object %d (box x %.3f..%.3f, up %.3f..%.3f, z %.3f..%.3f): %d candidates, %d outside the map, %d something tall there, %zu kept (%d of them standing on something low); inside object",
                    id, b.lo[0], b.hi[0], b.lo[up_], b.hi[up_], b.lo[2], b.hi[2], n_all, n_clamp, n_tall, g.size(), n_on);
            for (int k = 1; k < kMaxObjects; ++k)
                if (n_hit[k]) fprintf(stderr, " %d: %d (box x %.3f..%.3f up %.3f..%.3f z %.3f..%.3f)", k, n_hit[k], boxes_[k].lo[0], boxes_[k].hi[0], boxes_[k].lo[up_], boxes_[k].hi[up_], boxes_[k].lo[2], boxes_[k].hi[2]);
            fputc('\n', stderr);
        }
        if (!g.empty()) cand_groups_.push_back(std::move(g));
    }
    }
    std::vector<std::vector<Cand>> groups = cand_groups_;
    // An object that has been dragged takes the places behind it along.
    if (mv && mv->obj_move)
        for (auto& g : groups) {
            const float* mo = mv->obj_move[g[0].behind];
            if (std::fabs(mo[0]) < 1e-3f && std::fabs(mo[2]) < 1e-3f) continue;
            if (dbg) fprintf(stderr, "game debug: object %d moved (level frame) %+.3f %+.3f %+.3f%c", g[0].behind, mo[0], mo[1], mo[2], 10);
            for (Cand& c : g) {
                c.off[0] += mo[0];
                c.off[2] += mo[2];
                c.off[up_] = 0.f;
                c.moved = true;
            }
        }
    // Random order, but the places right against the back of their object first: they are the best hidden ones
    // (a low object like the scarf covers the cat only there).
    // In the middle of a round (mv) the search is short (the board looks at a few dozen places per object): all of
    // them in random order, so that those few are spread over the whole area behind the object, not only the row
    // right against its back (from a high eye that row shows the ear tips over a low object).
    for (auto& g : groups) {
        std::shuffle(g.begin(), g.end(), rng);
        if (!mv) std::stable_sort(g.begin(), g.end(), [](const Cand& a, const Cand& b) { return a.rank / 2 < b.rank / 2; });
    }
    if (groups.empty()) {   // no movable object to hide behind: the fixed spots
        std::vector<Cand> g;
        for (const auto& e : extra) {
            Cand c;
            for (int i = 0; i < 3; ++i) c.off[i] = e[static_cast<size_t>(i)];
            c.behind = 0;
            g.push_back(c);
        }
        std::shuffle(g.begin(), g.end(), rng);
        if (!g.empty()) groups.push_back(std::move(g));
    }
    if (groups.empty()) return false;
    std::shuffle(groups.begin(), groups.end(), rng);
    if (mv) {
        // In the middle of a round: not behind the object being dragged (it is about to move again), and the
        // objects that are still where they were first (the one the player has moved away is where they looked).
        groups.erase(std::remove_if(groups.begin(), groups.end(), [&](const std::vector<Cand>& g) { return g[0].behind == mv->held_id; }),
                     groups.end());
        // Only behind objects that are still in place, as long as there is one: the player has moved the others to
        // look, the cat goes somewhere else.
        if (!mv->allow_moved && std::any_of(groups.begin(), groups.end(), [](const std::vector<Cand>& g) { return !g[0].moved; }))
            groups.erase(std::remove_if(groups.begin(), groups.end(), [](const std::vector<Cand>& g) { return g[0].moved; }),
                         groups.end());
        if (groups.empty()) return false;
    }
    if (const char* only = std::getenv("GSW_GAME_ONLY")) {   // debugging: that object first
        const int id = std::atoi(only);
        std::stable_partition(groups.begin(), groups.end(), [&](const std::vector<Cand>& g) { return g[0].behind == id; });
    }

    // Only Gaussians that can lie on a ray from an eye above the desk to the cat: above the level of the cat's
    // feet, and not behind the farthest candidate.
    std::vector<uint32_t> sub;
    {
        float z_far = 1e9f;
        for (const auto& g : groups)
            for (const Cand& c : g) z_far = std::min(z_far, cat_.lo[2] + c.off[2]);
        const float feet = up_sign_ > 0 ? cat_.lo[up_] : cat_.hi[up_];
        const bool eye_above = up_sign_ * (eye[up_] - feet) > 0.05f;
        for (size_t i = 0; i < g_.size(); ++i) {
            const G& g = g_[i];
            const float reach = std::sqrt(g.r2);
            const bool movable = mv && g.id > 0 && g.id < kFillerBase &&
                                 std::find(movable_.begin(), movable_.end(), static_cast<int>(g.id)) != movable_.end();
            if (!movable) {   // (a dragged object can be anywhere)
                if (g.c[2] + reach < z_far) continue;
                if (eye_above && up_sign_ * (g.c[up_] - feet) + reach < 0.f) continue;
            }
            sub.push_back(static_cast<uint32_t>(i));
        }
    }
    out = Place();
    out.rays = kRays;
    const bool want_lean = std::uniform_real_distribution<float>(0.f, 1.f)(rng) < lean_share;
    static const float lean[3][2] = {{-0.15f, 0.f}, {0.15f, 0.f}, {0.f, 0.15f}};
    struct Pick {
        bool have = false;
        bool leanable = false;
        Cand c;
    };
    Cand fallback = groups[0][0];   // the place with most of the outline covered, if none is hidden
    int fallback_h = -1, fallback_cover = -1;
    const Pick* chosen = nullptr;
    bool chosen_ears = false;
    Pick any, want, ears;   // of the object being looked at: fully hidden / of the kind wanted this round / but for the ear tips
    bool time_up = false;
    // The objects one after the other, in random order (shuffled above): the first one is the object drawn for
    // this round. The next one is looked at only if the cat cannot hide behind this one from where the eye is.
    for (size_t gi = 0; gi < groups.size() && !chosen && !time_up; ++gi) {
        const auto& g = groups[gi];
        any = want = ears = Pick();
        const bool ears_ok = std::find(ears_ok_.begin(), ears_ok_.end(), g[0].behind) != ears_ok_.end();
        int after_any = 0;   // places tried since a fully hidden one was found (the kind wanted is worth a few more)
        int after_ears = 0;
        const int tried0 = out.tried;
        const double tg = nowMs();
        for (size_t i = 0; i < g.size(); ++i) {
            if (!dbg && nowMs() - t0 > budget_ms && (fallback_h >= kBody || mv)) {
                time_up = true;
                break;
            }
            // Each object gets its share of the time left: one that cannot hide the cat from this eye (the low
            // scarf, seen from high up) must not use it all before the next object is looked at.
            if (!dbg && gi + 1 < groups.size() &&
                nowMs() - tg > (budget_ms - (tg - t0)) / static_cast<double>(groups.size() - gi))
                break;
            if (!dbg && (want.have || (any.have && ++after_any > 8))) break;
            // A low object: once a place with only the ear tips showing is known, a fully hidden one is worth a
            // few more tries, not all the rest.
            if (!dbg && ears.have && !any.have && ++after_ears > 12) break;
            Cand c = g[i];
            if (mv) {   // objects have been dragged: nothing of them may stand there now
                if (collides(c.off)) continue;
                if (c.moved) {
                    float cl[3] = {c.off[0], c.off[1], c.off[2]};
                    if (clamp) clamp(cl);
                    if (std::fabs(cl[0] - c.off[0]) > 1e-4f || std::fabs(cl[2] - c.off[2]) > 1e-4f) continue;   // outside the map
                }
            }
            if (offLimits(c.off)) continue;   // (game.spots and places behind a dragged object are checked here)
            if (prev && mv) {   // in the middle of a round it runs there in a straight line: not across the keep-off area
                bool crosses = false;
                for (int k = 1; k < 8 && !crosses; ++k) {
                    const float u = static_cast<float>(k) / 8.f;
                    const float p[3] = {prev[0] + (c.off[0] - prev[0]) * u, 0.f, prev[2] + (c.off[2] - prev[2]) * u};
                    crosses = offLimits(p);
                }
                if (crosses) continue;
            }
            if (prev) {   // not where it was last time
                const float dx = c.off[0] - prev[0], dz = c.off[2] - prev[2];
                if (dx * dx + dz * dz < 0.06f * 0.06f) continue;
            }
            ++out.tried;
            const int h = hiddenRays(eye, c.off, sub, mv);
            if (dbg) fprintf(stderr, "game debug: behind %d off x %+.3f z %+.3f: %d rays blocked%c", c.behind, c.off[0], c.off[2], h, 10);
            // For the case that no place is fully hidden: how much of its outline the eye itself does not see here
            // (all points counted, not only up to the first one that shows).
            const int cover = h >= kRays ? kBody : outlineCovered(eye, c.off, sub, mv);
            if (cover > fallback_cover || (cover == fallback_cover && h > fallback_h)) {
                fallback_cover = cover;
                fallback_h = h;
                fallback = c;
            }
            bool ear_tips = false;
            if (h < kRays) {   // not all of it. Behind a low object (ears_ok): is it at least covered up to the face?
                if (!ears_ok || (ears.have && !dbg) || !hiddenButEars(eye, c.off, sub, mv)) continue;
                ear_tips = true;
                if (dbg) fprintf(stderr, "game debug: behind %d off x %+.3f z %+.3f: hidden but for the ear tips%c", c.behind, c.off[0], c.off[2], 10);
            }
            // The points above passed: now all of the cat's solid Gaussians, from the eye and 3 cm around it.
            if (!ear_tips && !allHidden(eye, c.off, sub, mv)) {
                if (dbg) {
                    const std::vector<uint32_t> nb = bundle(eye, c.off, sub, mv, 0.f);
                    const float zf = cat_front_zs_ + screenZ(c.off);
                    int vis = 0;
                    float top_vis = -1e9f;
                    for (const auto& a : all_) {
                        const float p[3] = {a[0] + c.off[0], a[1] + c.off[1], a[2] + c.off[2]};
                        if (transmittance(eye, p, zf, mv, &nb, kSeenAbove) >= kSeenAbove) {
                            ++vis;
                            top_vis = std::max(top_vis, a[1] - cat_.lo[1]);
                        }
                    }
                    fprintf(stderr, "game debug: behind %d off x %+.3f z %+.3f: a Gaussian of the cat shows (%d of %zu from the eye itself, highest at %.1f cm of %.1f cm)%c",
                            c.behind, c.off[0], c.off[2], vis, all_.size(), top_vis * 100.f, (cat_.hi[1] - cat_.lo[1]) * 100.f, 10);
                }
                continue;
            }
            if (c.moved) {   // is the space free there? (measured only now, for the few places that are hidden)
                bool blocked = false;
                standHeight(cx + c.off[0], cz + c.off[2], blocked, true);
                if (blocked) continue;
            }
            // Behind THIS object: dragging it away has to show the face. That keeps out places which something
            // that cannot be moved (the keyboard) hides as well, and places next to this object that another one
            // covers (they belong to that one).
            if (!shownByMoving(eye, c.off, sub, mv, c.behind)) continue;
            // Does a lean of 15 cm show the face?
            bool leanable = false;
            for (int e = 0; e < 3 && !leanable; ++e) {
                const float o[3] = {eye[0] + lean[e][0], eye[1] + lean[e][1], eye[2]};
                leanable = faceSeenFrom(o, c.off, sub, mv) >= 4;
            }
            Pick pk;
            pk.have = true;
            pk.leanable = leanable;
            pk.c = c;
            if (ear_tips) {
                ears = pk;
                continue;
            }
            if (!any.have) any = pk;
            if (leanable == want_lean) want = pk;
        }
        // Behind this object: the kind of place wanted, else any fully hidden one, else one where the ear tips may show.
        if (want.have) chosen = &want;
        else if (any.have) chosen = &any;
        else if (ears.have) {
            chosen = &ears;
            chosen_ears = true;
        }
        char tb[96];
        snprintf(tb, sizeof tb, "%s%d: %s (%d of %zu, %.0f ms)", out.trace.empty() ? "" : "; ", g[0].behind,
                 chosen ? (chosen_ears ? "ear tips" : "hidden") : (time_up ? "time up" : "none"), out.tried - tried0, g.size(), nowMs() - tg);
        out.trace += tb;
    }
    out.ms = nowMs() - t0;
    if (chosen) {
        for (int k = 0; k < 3; ++k) out.offset[k] = chosen->c.off[k];
        out.behind = chosen->c.behind;
        out.hidden_rays = kRays;
        out.covered = out.outline = kBody;
        out.leanable = chosen->leanable;
        out.ears_show = chosen_ears;
        return true;
    }
    if (fallback_h < 0) return false;
    for (int k = 0; k < 3; ++k) out.offset[k] = fallback.off[k];
    out.behind = fallback.behind;
    out.hidden_rays = std::min(fallback_h, kRays - 1);   // (all points blocked but a Gaussian of it shows: not hidden)
    out.covered = fallback_cover;
    out.outline = kBody;
    return true;
}

void CatVisibility::setCatPlace(const float cat_off[3]) {
    toLevel(cat_off, cat_off_);
    // Only what can get between the viewer and the cat: everything not far behind the cat (the margin covers a
    // tilted screen, where "nearer in screen z" and "nearer in the level frame" differ), and the objects that
    // can be dragged anywhere.
    near_.clear();
    const float z_back = cat_.lo[2] + cat_off_[2] - 0.12f;
    for (size_t i = 0; i < g_.size(); ++i) {
        const G& g = g_[i];
        const int base = g.id >= kCopyBase ? g.id - kCopyBase : (g.id >= kFillerBase ? g.id - kFillerBase : g.id);
        const bool moves = base > 0 && std::find(movable_.begin(), movable_.end(), base) != movable_.end();
        if (moves || g.c[2] >= z_back) near_.push_back(static_cast<uint32_t>(i));
    }
}

bool CatVisibility::pushedByObject(const Moves& mv_s) const {
    if (!ready_ || !mv_s.obj_move) return false;
    LevelMoves lm;
    levelMoves(&mv_s, lm);
    for (int id : movable_) {
        if (id <= 0 || id >= kMaxObjects || !boxes_[static_cast<size_t>(id)].valid) continue;
        const float* mo = lm.move[id];
        if (std::fabs(mo[0]) + std::fabs(mo[1]) + std::fabs(mo[2]) < 0.005f) continue;   // in place (the scarf may overlap it there)
        const Box3& b = boxes_[static_cast<size_t>(id)];
        bool overlap = true;
        for (int k = 0; k < 3 && overlap; ++k)
            overlap = cat_.lo[k] + cat_off_[k] < b.hi[k] + mo[k] - 0.01f && cat_.hi[k] + cat_off_[k] > b.lo[k] + mo[k] + 0.01f;
        if (overlap) return true;
    }
    return false;
}

int CatVisibility::faceVisible(const float eye_s[3], const Moves& mv_s, float screen_w_m, float screen_h_m) const {
    return countVisible(eye_s, mv_s, screen_w_m, screen_h_m, [&](size_t k, float p[3]) { facePoint(static_cast<int>(k), cat_off_, p); },
                        kFacePoints, 0.f);
}

int CatVisibility::outlineVisible(const float eye_s[3], const Moves& mv_s, float screen_w_m, float screen_h_m) const {
    return countVisible(eye_s, mv_s, screen_w_m, screen_h_m, [&](size_t k, float p[3]) { bodyPoint(static_cast<int>(k), cat_off_, p); },
                        body_.size(), 0.f);
}

int CatVisibility::auditVisible(const float eye_s[3], const Moves& mv_s, float screen_w_m, float screen_h_m, int& total) const {
    total = static_cast<int>(all_.size());
    return countVisible(eye_s, mv_s, screen_w_m, screen_h_m,
                        [&](size_t k, float p[3]) {
                            for (int i = 0; i < 3; ++i) p[i] = all_[k][static_cast<size_t>(i)] + cat_off_[i];
                        },
                        all_.size(), 0.f);
}

int CatVisibility::countVisible(const float eye_s[3], const Moves& mv_s, float screen_w_m, float screen_h_m,
                                const std::function<void(size_t, float[3])>& point, size_t n, float tube_extra) const {
    if (!ready_ || !(eye_s[2] > 0.f)) return 0;
    float eye[3];
    toLevel(eye_s, eye);
    LevelMoves lm;
    levelMoves(&mv_s, lm);
    const Moves& mv = lm.mv;
    const std::vector<uint32_t> near = bundle(eye, cat_off_, near_, &mv, tube_extra);
    int seen = 0;
    for (size_t k = 0; k < n; ++k) {
        float p[3], ps[3];
        point(k, p);
        toScreen(p, ps);
        if (!(ps[2] < eye_s[2] - 1e-3f)) continue;
        // Where the ray crosses the screen plane (screen z = 0): outside the picture = not shown.
        const float f = eye_s[2] / (eye_s[2] - ps[2]);
        const float sx = eye_s[0] + (ps[0] - eye_s[0]) * f, sy = eye_s[1] + (ps[1] - eye_s[1]) * f;
        if (std::fabs(sx) > 0.5f * screen_w_m || std::fabs(sy) > 0.5f * screen_h_m) continue;
        if (transmittance(eye, p, cat_front_zs_ + screenZ(cat_off_), &mv, &near, kSeenAbove) >= kSeenAbove) ++seen;
    }
    return seen;
}

}  // namespace gsw
