// Touch drag of one scene object (for example the Rubik Pi box, object 6 of the 2026-11-13 map).
//
// A touch is a point on the screen. The ray from the eye through that point is tested against the
// object's box: a "down" on the object picks it up. While it is held, the object moves by how far the
// FINGER moved, measured on a horizontal plane at the height where the ray first touched the object:
//   offset += hit(eye, new finger point) - hit(eye, previous finger point)
// Both rays use the CURRENT eye, so moving the head without moving the finger changes nothing: the
// object stays where it is on the desk, like a real object, and is seen from the new eye position
// ("option B"; it may drift out from under the fingertip when the head moves a lot).
//
// Everything is in the screen frame (origin = screen centre, +x right, +y up, +z towards the viewer,
// metres). The map's "up" (+z of the map frame) comes from the scene's map_from_screen.
// The renderer only draws the result: SplatRenderer translates the object's Gaussians by offset().
#pragma once
#include <string>
#include <vector>

#include "eye_input.h"
#include "scene.h"

namespace gsw {

struct ObjectDragConfig {
    int object_id = 6;             // scene_meta.json "objects" id (6 = rubik_pi_box_upright)
    float pick_margin_m = 0.02f;   // the box is grown by this much for picking (fingertips are wide)
    float highlight = 0.12f;       // brightening of the object while it is held (0 = none)
    float hold_timeout_s = 1.0f;   // held and no touch event for this long -> released (lost "up")
    float max_reach_m = 2.0f;      // desk hits farther than this from the eye are ignored (grazing rays)
    float max_step_m = 0.15f;      // largest move of one event (a glitch cannot throw the object away)
    float glass_gap_m = 0.01f;     // the object always stays at least this far behind the screen plane
    Box3 rest_override;            // valid: use these bounds instead of measuring the object (see adoptNearby)
};

class ObjectDrag {
public:
    // Finds the object's Gaussians (robust 1..99 % bounds) and the movement limits (scene bounding box,
    // behind the screen). Returns false with err if the scene has no Gaussian with that id.
    bool init(const Scene& scene, const ObjectDragConfig& cfg, std::string& err);

    // One touch event. eye = the eye position the current frame is drawn with; screen size in metres.
    void handle(const TouchEvent& e, const float eye[3], float screen_w_m, float screen_h_m, double now);
    // Where a touch at uv would pick the object (as drawn now, with its offset): true and the ray parameter t of
    // the hit (smaller = nearer the eye), false if it misses. Used to give a touch to the nearest of several objects.
    bool pickDistance(const float eye[3], const float uv[2], float screen_w_m, float screen_h_m, float& t) const;
    // Releases the object if no event came for hold_timeout_s (call once per frame).
    void update(double now);

    // Direct placement (offscreen tests, --move-object): the offset is clamped like a drag.
    void setOffset(const float off[3]);

    bool ready() const { return ready_; }
    bool held() const { return held_; }
    int objectId() const { return cfg_.object_id; }
    unsigned long picks() const { return picks_; }
    const float* offset() const { return offset_; }
    float highlight() const { return held_ ? cfg_.highlight : 0.f; }
    const Box3& restBounds() const { return rest_; }
    std::string status() const;

    // Robust (1..99 % per axis) bounds of the Gaussians with object id `id`; false if there is none.
    static bool objectBounds(const Scene& scene, int id, Box3& out);
    // Gives unlabelled Gaussians (id 0) next to object `id` that id, so they move with it. The capture missed
    // the surface under an object (the desk under the box was never seen), and the training filled it with the
    // object's colour: without this a blurred patch in the object's colour stays behind when it is moved.
    // Region = the object's bounds grown by margin_m, down to below_m under its bottom (along the map's up axis),
    // nothing behind it (away from the viewer) so objects behind it stay. Returns how many were relabelled and
    // the bounds before (for ObjectDragConfig::rest_override).
    static size_t adoptNearby(Scene& scene, int id, float margin_m, float below_m, Box3& before);
    // Marks the "shadow fillers" of object `id`: Gaussians that belong to no movable object (id 0 or another
    // static label, not one of `movable`), lie in the column behind the object (its bounds grown by margin_m,
    // from below_m under its bottom, up to depth_m behind it) and are larger than min_sigma_m. The capture never
    // saw that space, and training filled it with a few big blurred Gaussians; they get the id `mark` so the
    // renderer can fade them out once the object is moved away. Returns how many were marked.
    static size_t markShadowFillers(Scene& scene, int id, const Box3& bounds, const std::vector<int>& movable,
                                    float margin_m, float below_m, float depth_m, float min_sigma_m, uint16_t mark);
    // Fills the hole that object `id` left in a repeating background object (`label`, e.g. the keyboard) with a
    // copy of that background from beside the hole. Along the screen x axis, 1 cm bins of the label's small
    // Gaussians under the object (bounds grown 1.5 cm) with less than half the label's median density are the
    // hole; the copy comes from the nearest stretch a whole number of `pitch_m` away (19.05 mm = one keyboard
    // key, so the copied keys line up) that lies on the label and is well captured. The thin, partly seen label
    // Gaussians in the hole get `filler_mark` (they fade out once the object is moved away), the copies are
    // appended with `copy_mark` (they fade in). Call sortByDepth() after the last call. Returns the number of
    // copies and describes what it did in `log`.
    static size_t fillHoleByCopy(Scene& scene, const Box3& bounds, int label, float pitch_m, uint16_t filler_mark,
                                 uint16_t copy_mark, std::string& log);
    // Restores the back-to-front order (ascending screen z, stable) after Gaussians were appended.
    static void sortByDepth(Scene& scene);
    // Ray from the eye through the screen point of picture coordinates uv (origin top-left, v down).
    static void touchRay(const float eye[3], const float uv[2], float screen_w_m, float screen_h_m, float dir[3]);
    // Entry parameter t >= 0 of the ray origin + t * dir into the box grown by margin; false if missed.
    static bool rayBox(const float origin[3], const float dir[3], const Box3& box, float margin, float& t);

private:
    bool planeHit(const float eye[3], const float dir[3], float out[3]) const;
    void clampOffset(float off[3]) const;

    ObjectDragConfig cfg_;
    bool ready_ = false, held_ = false;
    Box3 rest_;                      // object bounds where it was captured (screen frame)
    float centre_[3] = {0, 0, 0};    // centre of rest_
    float up_[3] = {0, 1, 0};        // map "up" in the screen frame
    float lo_[3] = {0, 0, 0}, hi_[3] = {0, 0, 0};   // allowed range of the moved centre
    float offset_[3] = {0, 0, 0};
    float grab_h_ = 0;               // height (along up_) of the drag plane
    float last_uv_[2] = {0, 0};
    double last_event_t_ = 0;
    unsigned long picks_ = 0, misses_ = 0;
};

}  // namespace gsw
