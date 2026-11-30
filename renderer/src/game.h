// Mini-game "find the cat" (hide-and-seek) on top of the touch drag.
//
// The cat figure (one of the movable objects) is put behind another object. The player finds it by leaning
// to look behind the objects or by dragging them away, and taps it:
//
//   kReady      "tap to start"                       any tap -> kCountdown
//   kCountdown  black curtain, 3 .. 2 .. 1           the cat is hidden (and the other objects put back) behind
//                                                    the curtain; when the count ends -> kSeek
//   kSeek       the clock runs; the cat sneaks to    a tap with a free line of sight to the cat -> kFound;
//               new hiding places (main.cpp)         every other tap drags objects as usual
//   kFound      "SUCCESS" and the time it took       any tap -> kCountdown (the cat hides somewhere else)
//
// This class is only the rules (no GL, no sockets), so --selftest covers it. main.cpp feeds it the taps and
// the time, moves the cat to catOffset() and draws lines() / curtain().
#pragma once
#include <array>
#include <random>
#include <string>
#include <vector>

namespace gsw {

struct HideSeekConfig {
    // Places the cat can hide in: its offset from where it was captured (screen frame [m]).
    std::vector<std::array<float, 3>> spots;
    float countdown_s = 3.f;       // length of the count before each round
    float curtain_fade_s = 0.25f;  // the curtain closes / opens over this time
    float found_lock_s = 0.6f;     // taps this soon after a find are ignored (a double tap must not skip the result)
    unsigned seed = 0;             // 0 = from the clock
};

class HideSeekGame {
public:
    enum State { kOff, kReady, kCountdown, kSeek, kFound };

    void init(const HideSeekConfig& cfg);
    bool usable() const { return !cfg_.spots.empty(); }
    // Switches the game on (-> kReady) or off.
    void setActive(bool on, double now);
    bool active() const { return state_ != kOff; }
    State state() const { return state_; }

    // A finger-down. cat_hit: the finger's ray reaches the cat before any other movable object.
    // Returns true when the game used the tap (it must then not pick up an object).
    bool onTap(bool cat_hit, double now);
    // Once per frame. Returns true in the frame the cat was hidden: the caller puts the other objects back.
    bool update(double now);
    // The place the caller chose for the round that update() just started (CatVisibility::findHidingPlace),
    // instead of the one of cfg.spots that update() picked.
    void place(const float offset[3]);
    // The player sees the cat's face: found, as with a tap on it (kSeek only, and not while the curtain is
    // still opening). Returns true if that ended the round.
    bool catSeen(double now);
    std::mt19937& rng() { return rng_; }

    bool placed() const { return spot_ >= 0; }              // the cat has been hidden at least once
    int spot() const { return spot_; }
    const float* catOffset() const { return cat_off_; }
    bool catDraggable() const { return state_ == kOff; }    // during a game a tap on the cat finds it

    float curtain(double now) const;        // opacity of the black curtain, 0..1
    float catHighlight(double now) const;   // opacity of the frame around the cat after it was found (pulses), 0 = none
    double elapsed(double now) const;       // time of the running round [s]
    double lastTime() const { return last_time_; }
    double bestTime() const { return best_time_; }
    int found() const { return found_; }

    // Text to show. `big`: a panel of lines (title first), in the middle of the screen or, with big_top, at its top
    // edge so that the desk stays visible; `top`: one line at the top edge.
    // `digit`: the countdown number (0 = none).
    void lines(double now, std::vector<std::string>& big, bool& big_top, std::string& top, int& digit) const;
    std::string status(double now) const;   // one line for the diagnostic HUD / the log

private:
    void hide();

    HideSeekConfig cfg_;
    State state_ = kOff;
    double t_state_ = 0;     // when the current state began
    double t_seek_end_ = 0;  // when the cat was found (kFound)
    bool hidden_this_count_ = false;
    int spot_ = -1;
    float cat_off_[3] = {0, 0, 0};
    int found_ = 0;
    double last_time_ = -1, best_time_ = -1;
    std::mt19937 rng_;
};

}  // namespace gsw
