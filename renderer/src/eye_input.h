// Eye-position input.
//
// Message (fixed by the spec):  { t, eye: [x, y, z] (screen frame, metres), valid }
// The tracker is a team mate's module; the renderer only depends on the EyeSource interface.
// Sources: MockEyeSource (mouse / keyboard / scripted trajectories), FixedEyeSource and
// UdpEyeSource (transport PROPOSAL, off by default - see README.md).
// EyeSafety implements principle 10 (smooth stop at eye_volume_max, hold while invalid).
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "platform.h"
#include "scene.h"

namespace gsw {

struct EyeSample {
    double t = -1;                // sender time stamp [s]; -1 = the message carried none
    float eye[3] = {0, 0, 0};     // screen frame [m]
    bool valid = false;
};

class EyeSource {
public:
    virtual ~EyeSource() = default;
    // Returns true and fills `out` when a NEW sample arrived since the last call.
    virtual bool poll(double now, EyeSample& out) = 0;
    // Interactive input for sources that want it (mock); others ignore it.
    virtual void handleInput(const InputState&, double /*dt*/) {}
    virtual const char* name() const = 0;
    virtual std::string status() const { return ""; }
};

// ---------------------------------------------------------------- safety (principle 10)
struct EyeSafetyConfig {
    Box3 volume;                   // eye_volume_max (screen frame); !valid or degenerate -> no soft stop
    float soft_margin_m = 0.03f;   // width of the soft knee in front of each face
    float timeout_s = 0.5f;        // no sample for this long -> invalid (hold last value)
    float min_z_m = 0.05f;         // hard floor for z, applied always
    float default_eye[3] = {0, 0, 0.5f};
    bool enabled = true;           // false: pass the raw eye through (only the z floor remains)
    // Face lost (no valid sample for return_after_s): glide back to the start view (default_eye) with time
    // constant return_time_s instead of holding the last position forever. < 0 = hold forever.
    float return_after_s = -1.f;
    float return_time_s = 0.8f;
    // Face found again after such a return: glide from the shown position to the tracked one (time constant),
    // so the view does not jump. 0 = jump.
    float reacquire_s = 0.25f;
};

struct EyeState {
    float eye[3] = {0, 0, 0.5f};   // position to render with
    float raw[3] = {0, 0, 0.5f};   // last valid raw input
    bool tracking = false;         // the newest sample is valid and fresh (false = holding the last value)
    bool limited = false;          // the soft stop changed the position
    bool returning = false;        // face lost for return_after_s: gliding back to the start view
    double sample_age_s = 0;       // time since the last valid sample
    double sample_t = -1;          // sender time stamp `t` of the sample `eye` came from (-1 = none yet)
};

// Smooth saturation of x into [lo, hi]: identity inside [lo + m, hi - m], C1-continuous knee,
// approaches the face asymptotically (never crosses it).
float softClamp(float x, float lo, float hi, float margin);

class EyeSafety {
public:
    explicit EyeSafety(const EyeSafetyConfig& cfg);
    // sample == nullptr: nothing new arrived this frame.
    const EyeState& update(const EyeSample* sample, double now);
    const EyeState& state() const { return state_; }
    // False when the soft stop cannot work: disabled, no eye_volume_max, or a degenerate volume.
    bool clampActive() const { return clamp_active_; }

private:
    void applyLimits(const float in[3]);   // soft stop + z floor -> state_.eye / state_.limited
    EyeSafetyConfig cfg_;
    bool clamp_active_ = false;
    EyeState state_;
    double last_valid_time_ = -1;
    bool have_valid_ = false, last_sample_valid_ = false;
    // Return to the start view: target_ = newest limited sample (or the start view), home_ = the start view
    // after the limits, shown_ = what is rendered, glide_ = remaining offset after a re-acquisition.
    float target_[3] = {0, 0, 0.5f}, home_[3] = {0, 0, 0.5f}, shown_[3] = {0, 0, 0.5f}, glide_[3] = {0, 0, 0};
    double last_now_ = -1;
    bool away_ = false;            // shown_ left the held position towards home_
};

// ---------------------------------------------------------------- sources
// kBench: left-right, forward-back and vertical-rise one after the other, one period each. In the
// mock source this path advances by FRAME INDEX (not by wall-clock time), so that runs at
// different frame rates render exactly the same views (benchmark / C3 fps table).
enum class Trajectory { kNone, kLeftRight, kForwardBack, kVerticalRise, kBench };
bool parseTrajectory(const std::string& s, Trajectory& out);
const char* trajectoryName(Trajectory t);

struct MockConfig {
    Box3 volume;                   // sweep range (eye_volume_max)
    float start[3] = {0, 0, 0.5f};
    float period_s = 6.0f;
    float overshoot = 1.0f;
    long bench_cycle_frames = 300; // frames for one full kBench cycle (three sweeps)
    float key_speed_m_s = 0.3f;
    float mouse_m_per_px = 0.001f;
    float wheel_m_per_step = 0.02f;
};

// Scripted trajectory position at phase time t (also used by the benchmark).
void trajectoryEye(Trajectory traj, const MockConfig& cfg, double t, float eye[3]);

class MockEyeSource final : public EyeSource {
public:
    explicit MockEyeSource(const MockConfig& cfg);
    bool poll(double now, EyeSample& out) override;
    void handleInput(const InputState& in, double dt) override;
    const char* name() const override { return "mock"; }
    std::string status() const override;
    void setTrajectory(Trajectory t, double now);
    Trajectory trajectory() const { return traj_; }

private:
    double phaseTime(double now) const;   // trajectory time [s] for the current mode
    MockConfig cfg_;
    float manual_[3];
    Trajectory traj_ = Trajectory::kNone;
    double traj_t0_ = 0, last_now_ = 0, paused_at_ = -1;
    long bench_frame_ = 0;         // frames polled since the kBench path started (not advanced while paused)
    bool valid_ = true;
};

class FixedEyeSource final : public EyeSource {
public:
    explicit FixedEyeSource(const float eye[3]) { for (int i = 0; i < 3; ++i) eye_[i] = eye[i]; }
    bool poll(double now, EyeSample& out) override {
        out.t = now;
        for (int i = 0; i < 3; ++i) out.eye[i] = eye_[i];
        out.valid = true;
        return true;
    }
    const char* name() const override { return "fixed"; }

private:
    float eye_[3];
};

// PROPOSAL (not confirmed): one UDP datagram per sample, UTF-8 JSON
//   {"t": 1731480000.123, "eye": [0.012, 0.118, 0.452], "valid": true}
// Latest datagram wins; no reply. See README.md "Eye input transport (proposal)".
//
// parseEyeJson is a small real JSON reader (any whitespace, any key order, nested values and
// unknown keys are skipped, only TOP-LEVEL keys are used). Accepted message:
//   "valid": true | false (or a number, non-zero = true)   required
//   "eye":   [x, y, z] exactly three numbers                 required when valid is true;
//            may be null / missing / anything when valid is false (-> an invalid sample)
//   "t":     number                                          optional (EyeSample::t = -1 if missing)
// NaN / Infinity number tokens (Python json.dumps) are accepted and later treated as invalid.
// Returns false for anything else (the datagram is counted as bad and ignored).
bool parseEyeJson(const char* text, EyeSample& out);
std::unique_ptr<EyeSource> createUdpEyeSource(const std::string& bind_addr, int port, std::string& err);

// ---------------------------------------------------------------- touch input (object drag)
// One UDP datagram per touch event, UTF-8 JSON, sent by headtrack/touch_view.py on the laptop that
// shows the renderer's picture (HDMI capture) and takes the taps:
//   {"touch": "down" | "move" | "up", "uv": [u, v]}     u, v in [0, 1] of the shown picture,
//                                                        origin top-left, u right, v down
//   {"touch": "reset"}                                   put the object back where it was captured
//   {"touch": "game"}                                    mini-game "find the cat" on / off (game.h)
// Unknown keys are skipped (as for the eye message). "uv" is required for down / move / up.
// Unlike the eye input, EVERY datagram is used, in arrival order (down / move / up is a sequence).
struct TouchEvent {
    enum Phase { kDown, kMove, kUp, kReset, kGame } phase = kMove;   // kGame: {"touch": "game"} = mini-game on / off
    float uv[2] = {0, 0};
};
bool parseTouchJson(const char* text, TouchEvent& out);

class TouchSource {
public:
    virtual ~TouchSource() = default;
    // Appends the events that arrived since the last call, oldest first.
    virtual void poll(std::vector<TouchEvent>& out) = 0;
    virtual std::string status() const = 0;
};
std::unique_ptr<TouchSource> createUdpTouchSource(const std::string& bind_addr, int port, std::string& err);
// A touchscreen plugged into this machine (Linux evdev), for a touch monitor on the board: no laptop, no
// network. device = "/dev/input/eventN", or "auto" = the first device that reports multi-touch positions and
// is a direct-input device (a screen, not a touchpad). The first finger is the touch: down / move / up with
// uv = position / range of the panel (origin top-left). While the finger rests, the position is repeated every
// 0.2 s so that a held object is not released. The user needs read access to the device (group "input").
std::unique_ptr<TouchSource> createEvdevTouchSource(const std::string& device, std::string& err);

}  // namespace gsw
