// What the viewer sees of the cat (mini-game "find the cat", game.h).
//
// Rays from the eye to points on the cat are followed through the map's Gaussians: every Gaussian with its own
// shape and opacity, objects where they have been dragged to, blended as the renderer blends them. Two uses:
//   * hiding: put the cat where the viewer cannot see it from where they are NOW (and not from 3 cm to the
//     left, right or higher either), behind one of the movable objects;
//   * finding: notice the moment the cat's face comes into view through the screen, so the round ends without
//     a tap.
// CPU only (no GL): the hiding search runs once per round behind the curtain, the face test on a few rays
// every few frames.
//
// The screen may be tilted (a portable monitor leaning back on its stand): everything in the interface is in the
// screen frame, as elsewhere in the renderer, but inside this class the work is done in a LEVEL frame: x = the
// screen's x made horizontal, y = the map's up, z = horizontal, towards the viewer. There "behind an object" is
// -z, "on the desk" is a constant y, and a place on the desk stays on the desk. For an upright screen the two
// frames are the same. Only the draw order of the renderer (by screen z) is still taken from the screen frame.
#pragma once
#include <array>
#include <cstdint>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "scene.h"

namespace gsw {

class CatVisibility {
public:
    // How the renderer draws the moved objects (RenderParams::obj_move / obj_away). nullptr = everything in place.
    struct Moves {
        const float (*obj_move)[4] = nullptr;
        const float* obj_away = nullptr;
        int held_id = 0;   // the object a finger is dragging right now (the cat does not run behind it)
        bool allow_moved = false;   // in the middle of a round also behind objects that have been moved (else only
                                    // behind those still in place, as long as there is one)
    };
    struct Place {
        float offset[3] = {0, 0, 0};    // of the cat from where it was captured (screen frame [m])
        int behind = 0;                 // object id it hides behind (0 = one of the fixed spots)
        int tried = 0;                  // candidates looked at
        int hidden_rays = 0, rays = 0;  // rays that were blocked before the first one that was not
        bool leanable = false;          // its face shows from 15 cm to the left, right or higher (no drag needed)
        bool ears_show = false;         // hidden up to the face, but the tips of its ears may show over the object
        int covered = 0, outline = 0;   // outline points the eye does not see, of all (= outline when hidden)
        double ms = 0;
        std::string trace;              // per object looked at, in order: "id: result (places tried, ms)"
    };
    static constexpr int kFacePoints = 6;

    // The scene must stay alive. cat_rest = the cat's own box where it was captured; movable = ids of the other
    // objects that can be dragged (the cat hides behind them).
    // keep_off = ids of objects the cat keeps away from (the keyboard): it never stands on one, nor anywhere
    // behind its front edge, and it does not run across that area. The front edge is measured from the map,
    // centimetre by centimetre across the object (an object's box would be too coarse: the keyboard lies at an
    // angle, and its box would swallow the free strip of desk between it and the cup or the scarf).
    bool init(const Scene& scene, int cat_id, const Box3& cat_rest, const std::vector<int>& movable, std::string& err,
              const std::vector<int>& keep_off = {}, const std::vector<int>& ears_ok = {});
    // ears_ok = ids of objects behind which the tips of the cat's ears may show (the scarf: too low to cover all
    // of it). Behind every other object the cat has to be hidden completely.
    // The cat at `off` would be on / behind one of the keep-off objects.
    bool offLimits(const float off[3]) const;
    // Objects (ids) the cat may stand up to `depth` metres inside of, at their back: their own Gaussians do not
    // count as taking up the space there (the scarf: pressed into its back the cat is covered to the ear tips,
    // and that part of the scarf is never seen from behind). Call before the first search.
    void setOverlap(const std::vector<int>& ids, float depth) {
        overlap_ok_ = ids;
        overlap_m_ = depth;
    }
    bool ready() const { return ready_; }

    // The object is drawn first, each with the same chance (cup, box, scarf: one in three), and the place is
    // looked for behind it; only if it has none (from where the eye is) does the next one get its turn. A place
    // counts as "behind" an object only if dragging that very object away would show the cat. `extra` is used
    // only when there is no movable object to hide behind.
    // A place for the cat that the eye cannot see: behind one of the movable objects (all in place), standing
    // on the desk or on something low (e.g. the front of the keyboard), not inside another object. `extra` = more offsets to try (game.spots); `prev` = where it was last
    // round (not there again), may be nullptr; `clamp` limits an offset as a drag would. Returns false if there
    // is no candidate at all; out.hidden_rays < out.rays = the best place found still shows a little.
    // An object that is too low to cover the whole cat (the scarf, seen from a normal height) still counts as a
    // hiding place if it covers the cat up to its face and only the tips of the ears may show (out.ears_show);
    // a fully hidden place behind the same object is preferred.
    // Of the hidden places, most rounds (lean_share) take one whose face shows after leaning about 15 cm, the
    // rest one that needs an object dragged away. Only places that one of the movable objects hides are used:
    // dragging that object away has to show the face (never hidden by the keyboard or other fixed things).
    // mv = where the objects are now (nullptr = all in place): the cat can also be sent to a new place in the
    // middle of a round, behind the objects where they have been dragged to. budget_ms limits the search.
    bool findHidingPlace(const float eye[3], const std::vector<std::array<float, 3>>& extra, const float* prev,
                         const std::function<void(float[3])>& clamp, std::mt19937& rng, Place& out,
                         float lean_share = 0.7f, const Moves* mv = nullptr, double budget_ms = 150.0) const;
    // Call when the cat has been put at cat_off: prepares faceVisible().
    void setCatPlace(const float cat_off[3]);
    // How many of the kFacePoints points on the cat's head the eye sees through the screen (w x h metres).
    int faceVisible(const float eye[3], const Moves& mv, float screen_w_m, float screen_h_m) const;
    // How many of the points on the cat's outline (bodyPoint: ear tips, edges, legs) the eye sees through the
    // screen. Used with faceVisible to notice any part of the cat coming into view (it then runs away).
    int outlineVisible(const float eye[3], const Moves& mv, float screen_w_m, float screen_h_m) const;
    // A dragged object has been pushed into the cat (their boxes overlap by more than 1 cm): it has to get away.
    bool pushedByObject(const Moves& mv) const;
    int outlinePoints() const { return static_cast<int>(body_.size()); }
    // Check of a hiding place against the cat's own Gaussians (all of its solid ones, not just the points the
    // search looks at): how many of them the eye sees (more than half the light gets through, inside the
    // picture). total = how many were looked at. For the log after every hide.
    int auditVisible(const float eye[3], const Moves& mv, float screen_w_m, float screen_h_m, int& total) const;

    // Fraction of the light that gets from p to the eye o (1 = free view), as the renderer blends: it draws the
    // Gaussians back to front by the screen z of their centres, so what covers the cat is every Gaussian whose
    // centre is nearer to the viewer than the cat's front (z_front), with the opacity it has where the ray
    // passes it. A large blurred Gaussian a little in front of the cat hides it; one centred behind it does
    // not, however large. Returns early once below stop_below.
    float transmittance(const float o[3], const float p[3], float z_front, const Moves* mv,
                        const std::vector<uint32_t>* subset, float stop_below) const;

private:
    struct G {
        float c[3];    // centre (level frame)
        float zs;      // screen z of the centre: the renderer's draw order
        float a[6];    // inverse covariance: xx xy xz yy yz zz
        float op;      // opacity
        float r2;      // (3 sigma)^2 bound
        uint16_t id;   // object id (>= 100: filler / copy of an object, see splat_renderer.h)
    };
    static constexpr int kEyes = 4;
    int kBody = 9, kRays = kEyes * 9;   // set by init(): points on the cat's outline, x the eyes
    int top_row_ = 3;                   // of them, the first top_row_ are the top row (ear tips, head)
    std::vector<std::array<float, 3>> body_;   // the outline points where the cat was captured (level frame)
    std::vector<std::array<float, 3>> all_;    // its solid Gaussians (level frame, thinned out): auditVisible
    int countVisible(const float eye_s[3], const Moves& mv_s, float screen_w_m, float screen_h_m,
                     const std::function<void(size_t, float[3])>& point, size_t n, float tube_extra) const;
    struct Cand {
        float off[3];
        int behind;
        bool moved = false;   // its object has been dragged: the ground there is measured when it is used
        int rank = 0;         // 0 = the first free place behind the object in its column (right against its back)
    };
    // Is the space the cat would take up, with its centre at screen x, z, free in the map? blocked = more than a
    // few solid Gaussians inside its footprint between the desk and the top of its head. Returns the height
    // to stand at above the level it was captured at (always 0: on the desk).
    // skip_movable: leave the movable objects out (they are not where they were captured).
    // ignore_id: that object's own Gaussians do not count (setOverlap).
    float standHeight(float x, float z, bool& blocked, bool skip_movable = false, int ignore_id = 0) const;
    std::vector<int> overlap_ok_;
    float overlap_m_ = 0.f;
    // kBody points on the cat's outline, top row first: per cell of a 4 x 5 grid over its width and height, the
    // Gaussian of the cat nearest to the viewer (so the ear tips, the sides and the legs are looked at, not only
    // the middle of the body).
    void bodyPoint(int k, const float off[3], float p[3]) const;
    void facePoint(int k, const float off[3], float p[3]) const;   // kFacePoints points on its head
    // The Gaussians of `sub` that can lie on a ray from around the eye (within eye_spread) to the cat at off:
    // nearer to the viewer than the cat's front and inside a tube around the line eye -> cat. One pass over
    // `sub`; the rays then only look at these few (on the board this is what makes a search affordable).
    std::vector<uint32_t> bundle(const float eye[3], const float off[3], const std::vector<uint32_t>& sub, const Moves* mv,
                                 float eye_spread) const;
    // Through the Gaussians of `sub` only, the objects where mv says:
    int hiddenRays(const float eye[3], const float off[3], const std::vector<uint32_t>& sub, const Moves* mv) const;   // rays blocked before the first free one
    int faceSeenFrom(const float eye[3], const float off[3], const std::vector<uint32_t>& sub, const Moves* mv) const; // face points seen
    // None of the cat's solid Gaussians (all_) shows (more than half the light) from the eye or 3 cm around it.
    bool allHidden(const float eye[3], const float off[3], const std::vector<uint32_t>& sub, const Moves* mv) const;
    // Outline points (of kBody) the eye itself does not see (less than half the light).
    int outlineCovered(const float eye[3], const float off[3], const std::vector<uint32_t>& sub, const Moves* mv) const;
    // Hidden except for the tips of the ears: its face and everything below (from the eye and 3 cm to either side).
    bool hiddenButEars(const float eye[3], const float off[3], const std::vector<uint32_t>& sub, const Moves* mv) const;
    // Dragging one of the movable objects away would show the face to this eye (so the round can be won).
    // only_id > 0: dragging THAT object away (it is the one that hides the cat).
    bool shownByMoving(const float eye[3], const float off[3], const std::vector<uint32_t>& sub, const Moves* mv,
                       int only_id = 0) const;

    // The search itself, everything in the level frame.
    bool findLevel(const float eye[3], const std::vector<std::array<float, 3>>& extra, const float* prev,
                   const std::function<void(float[3])>& clamp, std::mt19937& rng, Place& out, float lean_share,
                   const Moves* mv, double budget_ms) const;
    void toLevel(const float s[3], float l[3]) const {
        for (int r = 0; r < 3; ++r) l[r] = L_[3 * r] * s[0] + L_[3 * r + 1] * s[1] + L_[3 * r + 2] * s[2];
    }
    void toScreen(const float l[3], float s[3]) const {
        for (int c = 0; c < 3; ++c) s[c] = L_[c] * l[0] + L_[3 + c] * l[1] + L_[6 + c] * l[2];
    }
    float screenZ(const float l[3]) const { return L_[2] * l[0] + L_[5] * l[1] + L_[8] * l[2]; }   // of a level-frame vector
    // The moves of the objects (screen frame, as the renderer has them) in the level frame.
    struct LevelMoves {
        float move[32][4];
        Moves mv;
    };
    void levelMoves(const Moves* in, LevelMoves& out) const;

    float L_[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};   // level_from_screen (rows: level x, y, z in screen coordinates)
    float cat_front_zs_ = 0;                     // screen z of the cat's front where it was captured
    bool ready_ = false;
    int cat_id_ = 0, up_ = 1;          // up_: screen axis of the map's "up"
    float up_sign_ = 1.f;
    Box3 cat_;
    std::vector<int> movable_, keep_off_, ears_ok_;
    struct Edge {                      // front edge of a keep-off object: screen z per 1 cm of x, from x0
        float x0 = 0;
        std::vector<float> front;
    };
    std::vector<Edge> edges_;
    std::vector<Box3> boxes_;          // every other labelled object (index = id): "not inside an object"
    std::vector<G> g_;
    std::vector<uint32_t> near_;       // subset for faceVisible: nearer the viewer than the cat, or movable
    // Places behind the movable objects where the cat can stand (built at the first search; they depend only
    // on where the objects were captured), one group per object.
    mutable std::vector<std::vector<Cand>> cand_groups_;
    mutable bool cands_built_ = false;
    float cat_off_[3] = {0, 0, 0};
};

}  // namespace gsw
