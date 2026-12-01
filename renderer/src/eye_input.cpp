#include "eye_input.h"

#include <arpa/inet.h>
#include <dirent.h>
#include <fcntl.h>
#include <linux/input.h>
#include <netinet/in.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace gsw {

// ---------------------------------------------------------------- safety
float softClamp(float x, float lo, float hi, float margin) {
    if (hi <= lo) return lo;
    float m = margin;
    if (m > 0.5f * (hi - lo)) m = 0.5f * (hi - lo);
    if (m <= 0.f) return x < lo ? lo : (x > hi ? hi : x);
    const float knee_hi = hi - m, knee_lo = lo + m;
    if (x > knee_hi) return knee_hi + m * std::tanh((x - knee_hi) / m);
    if (x < knee_lo) return knee_lo - m * std::tanh((knee_lo - x) / m);
    return x;
}

namespace {
bool boxUsable(const Box3& b) {
    if (!b.valid) return false;
    for (int i = 0; i < 3; ++i)
        if (!std::isfinite(b.lo[i]) || !std::isfinite(b.hi[i]) || !(b.hi[i] > b.lo[i])) return false;
    return true;
}
}  // namespace

EyeSafety::EyeSafety(const EyeSafetyConfig& cfg) : cfg_(cfg) {
    clamp_active_ = cfg_.enabled && boxUsable(cfg_.volume);
    // The start / fallback position goes through the same limits as every sample, so a default
    // outside eye_volume_max can never be rendered (it is shown while no valid sample has arrived).
    for (int i = 0; i < 3; ++i) state_.raw[i] = cfg.default_eye[i];
    applyLimits(cfg.default_eye);
    for (int i = 0; i < 3; ++i) home_[i] = target_[i] = shown_[i] = state_.eye[i];
    // With the return feature on, the first face found also eases in from the start view instead of jumping.
    away_ = cfg_.return_after_s >= 0;
}

void EyeSafety::applyLimits(const float in[3]) {
    state_.limited = false;
    for (int i = 0; i < 3; ++i) {
        float v = in[i];
        if (clamp_active_) {
            const float c = softClamp(v, cfg_.volume.lo[i], cfg_.volume.hi[i], cfg_.soft_margin_m);
            if (std::fabs(c - v) > 1e-6f) state_.limited = true;
            v = c;
        }
        state_.eye[i] = v;
    }
    if (state_.eye[2] < cfg_.min_z_m) {
        state_.eye[2] = cfg_.min_z_m;
        state_.limited = true;
    }
}

const EyeState& EyeSafety::update(const EyeSample* s, double now) {
    bool finite = false;
    if (s && s->valid) finite = std::isfinite(s->eye[0]) && std::isfinite(s->eye[1]) && std::isfinite(s->eye[2]);
    if (s) last_sample_valid_ = finite;
    double dt = last_now_ < 0 ? 0.0 : now - last_now_;
    if (dt < 0) dt = 0;
    if (dt > 0.2) dt = 0.2;
    last_now_ = now;
    if (finite) {
        have_valid_ = true;
        last_valid_time_ = now;
        for (int i = 0; i < 3; ++i) state_.raw[i] = s->eye[i];
        applyLimits(s->eye);
        for (int i = 0; i < 3; ++i) target_[i] = state_.eye[i];
        state_.sample_t = s->t;
        if (away_) {   // the face is back after a return: start from what is shown, not with a jump
            for (int i = 0; i < 3; ++i) glide_[i] = cfg_.reacquire_s > 0 ? shown_[i] - target_[i] : 0.f;
            away_ = false;
        }
    }
    // invalid / missing sample: target_ keeps the last value (hold)
    state_.sample_age_s = have_valid_ ? now - last_valid_time_ : 1e9;
    state_.tracking = have_valid_ && last_sample_valid_ && state_.sample_age_s <= cfg_.timeout_s;
    state_.returning = !state_.tracking && have_valid_ && cfg_.return_after_s >= 0 &&
                       state_.sample_age_s > cfg_.return_after_s;
    if (state_.returning) {   // face gone for a while: back to the start view (home_ is already inside the limits)
        away_ = true;
        const double a = 1.0 - std::exp(-dt / std::max(1e-3, static_cast<double>(cfg_.return_time_s)));
        for (int i = 0; i < 3; ++i) {
            shown_[i] += static_cast<float>((home_[i] - shown_[i]) * a);
            glide_[i] = 0.f;
        }
    } else {
        const float k = cfg_.reacquire_s > 0 ? static_cast<float>(std::exp(-dt / cfg_.reacquire_s)) : 0.f;
        for (int i = 0; i < 3; ++i) {
            glide_[i] *= k;
            shown_[i] = target_[i] + glide_[i];
        }
    }
    for (int i = 0; i < 3; ++i) state_.eye[i] = shown_[i];
    return state_;
}

// ---------------------------------------------------------------- trajectories
bool parseTrajectory(const std::string& s, Trajectory& out) {
    if (s == "none" || s == "manual") out = Trajectory::kNone;
    else if (s == "lr" || s == "left-right") out = Trajectory::kLeftRight;
    else if (s == "fb" || s == "forward-back") out = Trajectory::kForwardBack;
    else if (s == "rise" || s == "vertical-rise") out = Trajectory::kVerticalRise;
    else if (s == "bench") out = Trajectory::kBench;
    else return false;
    return true;
}

const char* trajectoryName(Trajectory t) {
    switch (t) {
        case Trajectory::kLeftRight: return "left-right";
        case Trajectory::kForwardBack: return "forward-back";
        case Trajectory::kVerticalRise: return "vertical-rise";
        case Trajectory::kBench: return "bench";
        default: return "manual";
    }
}

void trajectoryEye(Trajectory traj, const MockConfig& cfg, double t, float eye[3]) {
    if (traj == Trajectory::kBench) {   // left-right, forward-back, vertical-rise: one period each
        const double per = cfg.period_s > 0 ? cfg.period_s : 1.0;
        double u = std::fmod(t, 3.0 * per);
        if (u < 0) u += 3.0 * per;
        int seg = static_cast<int>(u / per);
        if (seg > 2) seg = 2;
        const Trajectory part = seg == 0 ? Trajectory::kLeftRight : (seg == 1 ? Trajectory::kForwardBack : Trajectory::kVerticalRise);
        trajectoryEye(part, cfg, u - seg * per, eye);
        return;
    }
    float c[3], h[3];
    for (int i = 0; i < 3; ++i) {
        c[i] = 0.5f * (cfg.volume.lo[i] + cfg.volume.hi[i]);
        h[i] = 0.5f * (cfg.volume.hi[i] - cfg.volume.lo[i]) * cfg.overshoot;
    }
    const double ph = 2.0 * M_PI * t / (cfg.period_s > 0 ? cfg.period_s : 1.0);
    // All trajectories start at their natural rest point and are smooth (sinusoidal ease).
    switch (traj) {
        case Trajectory::kLeftRight:      // centre -> right -> left -> centre, at the start height / depth
            eye[0] = c[0] + h[0] * static_cast<float>(std::sin(ph));
            eye[1] = cfg.start[1];
            eye[2] = cfg.start[2];
            break;
        case Trajectory::kForwardBack:    // far -> near -> far
            eye[0] = cfg.start[0];
            eye[1] = cfg.start[1];
            eye[2] = c[2] + h[2] * static_cast<float>(std::cos(ph));
            break;
        case Trajectory::kVerticalRise:   // seated (bottom) -> standing (top) -> back down
            eye[0] = cfg.start[0];
            eye[1] = c[1] - h[1] * static_cast<float>(std::cos(ph));
            eye[2] = cfg.start[2];
            break;
        default:
            for (int i = 0; i < 3; ++i) eye[i] = cfg.start[i];
            break;
    }
}

// ---------------------------------------------------------------- mock
MockEyeSource::MockEyeSource(const MockConfig& cfg) : cfg_(cfg) {
    for (int i = 0; i < 3; ++i) manual_[i] = cfg.start[i];
}

void MockEyeSource::setTrajectory(Trajectory t, double now) {
    traj_ = t;
    traj_t0_ = now;
    paused_at_ = -1;
    bench_frame_ = 0;
}

double MockEyeSource::phaseTime(double now) const {
    if (traj_ == Trajectory::kBench) {   // frame-indexed: the same views at any frame rate
        const double per = cfg_.period_s > 0 ? cfg_.period_s : 1.0;
        const long n = cfg_.bench_cycle_frames > 0 ? cfg_.bench_cycle_frames : 1;
        return static_cast<double>(bench_frame_) * (3.0 * per / static_cast<double>(n));
    }
    return (paused_at_ >= 0 ? paused_at_ : now) - traj_t0_;
}

void MockEyeSource::handleInput(const InputState& in, double dt) {
    for (int k : in.pressed) {
        switch (k) {
            case '1': setTrajectory(Trajectory::kLeftRight, last_now_); break;
            case '2': setTrajectory(Trajectory::kForwardBack, last_now_); break;
            case '3': setTrajectory(Trajectory::kVerticalRise, last_now_); break;
            case '0': setTrajectory(Trajectory::kNone, last_now_); break;
            case 'r':
                for (int i = 0; i < 3; ++i) manual_[i] = cfg_.start[i];
                setTrajectory(Trajectory::kNone, last_now_);
                break;
            case 'v': valid_ = !valid_; break;   // simulate tracking loss
            case kKeySpace:
                if (paused_at_ < 0) paused_at_ = last_now_;
                else {
                    traj_t0_ += last_now_ - paused_at_;
                    paused_at_ = -1;
                }
                break;
            default: break;
        }
    }
    const float step = cfg_.key_speed_m_s * static_cast<float>(dt);
    float d[3] = {0, 0, 0};
    if (in.isDown(kKeyLeft) || in.isDown('a')) d[0] -= step;
    if (in.isDown(kKeyRight) || in.isDown('d')) d[0] += step;
    if (in.isDown(kKeyUp) || in.isDown('w')) d[1] += step;
    if (in.isDown(kKeyDown) || in.isDown('s')) d[1] -= step;
    if (in.isDown(kKeyPageUp) || in.isDown('e')) d[2] -= step;     // towards the screen
    if (in.isDown(kKeyPageDown) || in.isDown('q')) d[2] += step;   // away from the screen
    if (in.mouse_left) {
        d[0] += in.mouse_dx * cfg_.mouse_m_per_px;
        d[1] -= in.mouse_dy * cfg_.mouse_m_per_px;
    }
    d[2] -= in.wheel * cfg_.wheel_m_per_step;
    if (d[0] != 0 || d[1] != 0 || d[2] != 0) {
        if (traj_ != Trajectory::kNone) {   // manual input takes over from where the trajectory is
            trajectoryEye(traj_, cfg_, phaseTime(last_now_), manual_);
            traj_ = Trajectory::kNone;
        }
        for (int i = 0; i < 3; ++i) manual_[i] += d[i];
    }
}

bool MockEyeSource::poll(double now, EyeSample& out) {
    last_now_ = now;
    out.t = now;
    out.valid = valid_;
    if (traj_ == Trajectory::kNone) {
        for (int i = 0; i < 3; ++i) out.eye[i] = manual_[i];
    } else {
        trajectoryEye(traj_, cfg_, phaseTime(now), out.eye);
        if (traj_ == Trajectory::kBench && paused_at_ < 0) ++bench_frame_;
    }
    return true;
}

std::string MockEyeSource::status() const {
    std::string s = trajectoryName(traj_);
    if (traj_ == Trajectory::kBench) s += " (frame-indexed, " + std::to_string(cfg_.bench_cycle_frames) + " frames per cycle)";
    if (paused_at_ >= 0) s += " (paused)";
    if (!valid_) s += " [valid=false]";
    return s;
}

// ---------------------------------------------------------------- UDP (proposal)
namespace {

// Minimal JSON reader (RFC 8259 plus the NaN / Infinity tokens that Python's json.dumps emits).
void skipWs(const char*& p) {
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') ++p;
}

bool parseString(const char*& p, std::string* out) {
    if (*p != '"') return false;
    ++p;
    while (*p && *p != '"') {
        if (*p == '\\') {
            ++p;
            if (*p == 'u') {
                for (int i = 1; i <= 4; ++i)
                    if (!std::isxdigit(static_cast<unsigned char>(p[i]))) return false;
                p += 5;
                if (out) out->push_back('?');   // escaped code points never match one of our keys
                continue;
            }
            if (!*p || !std::strchr("\"\\/bfnrt", *p)) return false;
            if (out) out->push_back('?');
            ++p;
            continue;
        }
        if (out) out->push_back(*p);
        ++p;
    }
    if (*p != '"') return false;
    ++p;
    return true;
}

bool parseLiteral(const char*& p, const char* word) {
    const size_t n = std::strlen(word);
    if (std::strncmp(p, word, n) != 0) return false;
    p += n;
    return true;
}

bool parseNumber(const char*& p, double& v) {
    const char* q = p;
    const bool neg = (*q == '-');
    if (neg) ++q;
    if (parseLiteral(q, "NaN")) {
        v = std::nan("");
        p = q;
        return true;
    }
    if (parseLiteral(q, "Infinity")) {
        v = neg ? -HUGE_VAL : HUGE_VAL;
        p = q;
        return true;
    }
    if (!std::isdigit(static_cast<unsigned char>(*q))) return false;
    if (q[0] == '0' && (q[1] == 'x' || q[1] == 'X')) return false;   // strtod would read hex
    char* end = nullptr;
    v = std::strtod(p, &end);
    if (end == p) return false;
    p = end;
    return true;
}

bool skipValue(const char*& p, int depth = 0) {
    if (depth > 32) return false;
    skipWs(p);
    if (*p == '"') return parseString(p, nullptr);
    if (*p == '{' || *p == '[') {
        const char close = (*p == '{') ? '}' : ']';
        const bool object = (*p == '{');
        ++p;
        skipWs(p);
        if (*p == close) {
            ++p;
            return true;
        }
        for (;;) {
            skipWs(p);
            if (object) {
                if (!parseString(p, nullptr)) return false;
                skipWs(p);
                if (*p != ':') return false;
                ++p;
            }
            if (!skipValue(p, depth + 1)) return false;
            skipWs(p);
            if (*p == ',') {
                ++p;
                continue;
            }
            if (*p == close) {
                ++p;
                return true;
            }
            return false;
        }
    }
    if (parseLiteral(p, "true") || parseLiteral(p, "false") || parseLiteral(p, "null")) return true;
    double v;
    return parseNumber(p, v);
}

// "[x, y, z]" with exactly three numbers. Leaves p untouched on failure.
bool parseVec3(const char*& p, float out[3]) {
    const char* q = p;
    if (*q != '[') return false;
    ++q;
    for (int i = 0; i < 3; ++i) {
        skipWs(q);
        double v;
        if (!parseNumber(q, v)) return false;
        out[i] = static_cast<float>(v);
        skipWs(q);
        if (*q != (i < 2 ? ',' : ']')) return false;
        ++q;
    }
    p = q;
    return true;
}

}  // namespace

bool parseEyeJson(const char* text, EyeSample& out) {
    const char* p = text;
    skipWs(p);
    if (*p != '{') return false;
    ++p;
    bool have_valid = false, valid = false, have_eye = false;
    float eye[3] = {0, 0, 0};
    double t = -1;
    skipWs(p);
    if (*p == '}') {
        ++p;
    } else {
        for (;;) {   // top-level members only; nested values are skipped as a whole
            skipWs(p);
            std::string key;
            if (!parseString(p, &key)) return false;
            skipWs(p);
            if (*p != ':') return false;
            ++p;
            skipWs(p);
            if (key == "valid") {
                double v;
                if (parseLiteral(p, "true")) valid = true;
                else if (parseLiteral(p, "false")) valid = false;
                else if (parseNumber(p, v)) valid = (v != 0.0) && !std::isnan(v);
                else return false;
                have_valid = true;
            } else if (key == "eye") {
                have_eye = parseVec3(p, eye);
                if (!have_eye && !skipValue(p)) return false;   // null / other shapes: no usable eye
            } else if (key == "t") {
                double v;
                if (parseNumber(p, v)) t = v;
                else if (!skipValue(p)) return false;
            } else if (!skipValue(p)) {
                return false;
            }
            skipWs(p);
            if (*p == ',') {
                ++p;
                continue;
            }
            if (*p == '}') {
                ++p;
                break;
            }
            return false;
        }
    }
    skipWs(p);
    if (*p) return false;                    // trailing garbage
    if (!have_valid) return false;
    if (valid && !have_eye) return false;    // a valid sample needs a position
    out.valid = valid;
    out.t = t;
    for (int i = 0; i < 3; ++i) out.eye[i] = have_eye ? eye[i] : 0.f;
    return true;
}

bool parseTouchJson(const char* text, TouchEvent& out) {
    const char* p = text;
    skipWs(p);
    if (*p != '{') return false;
    ++p;
    std::string phase;
    bool have_phase = false, have_uv = false;
    float uv[2] = {0, 0};
    skipWs(p);
    if (*p == '}') {
        ++p;
    } else {
        for (;;) {   // top-level members only
            skipWs(p);
            std::string key;
            if (!parseString(p, &key)) return false;
            skipWs(p);
            if (*p != ':') return false;
            ++p;
            skipWs(p);
            if (key == "touch") {
                phase.clear();
                if (!parseString(p, &phase)) return false;
                have_phase = true;
            } else if (key == "uv") {
                // "[u, v]" with exactly two numbers; other shapes are skipped (-> no usable uv).
                const char* q = p;
                bool ok = (*q == '[');
                if (ok) ++q;
                for (int i = 0; ok && i < 2; ++i) {
                    skipWs(q);
                    double v;
                    ok = parseNumber(q, v);
                    uv[i] = static_cast<float>(v);
                    skipWs(q);
                    ok = ok && *q == (i == 0 ? ',' : ']');
                    if (ok) ++q;
                }
                if (ok) {
                    p = q;
                    have_uv = true;
                } else if (!skipValue(p)) {
                    return false;
                }
            } else if (!skipValue(p)) {
                return false;
            }
            skipWs(p);
            if (*p == ',') {
                ++p;
                continue;
            }
            if (*p == '}') {
                ++p;
                break;
            }
            return false;
        }
    }
    skipWs(p);
    if (*p || !have_phase) return false;
    TouchEvent e;
    if (phase == "down") e.phase = TouchEvent::kDown;
    else if (phase == "move") e.phase = TouchEvent::kMove;
    else if (phase == "up") e.phase = TouchEvent::kUp;
    else if (phase == "reset") e.phase = TouchEvent::kReset;
    else if (phase == "game") e.phase = TouchEvent::kGame;
    else return false;
    if (e.phase != TouchEvent::kReset && e.phase != TouchEvent::kGame) {
        // uv must be finite; slightly outside [0, 1] is allowed (finger on the bezel), far outside is not.
        if (!have_uv || !std::isfinite(uv[0]) || !std::isfinite(uv[1]) || std::fabs(uv[0] - 0.5f) > 1.f ||
            std::fabs(uv[1] - 0.5f) > 1.f)
            return false;
        e.uv[0] = uv[0];
        e.uv[1] = uv[1];
    }
    out = e;
    return true;
}

namespace {

// Non-blocking UDP socket bound to bind_addr:port (shared by the eye and the touch receivers).
int openUdpSocket(const std::string& bind_addr, int port, std::string& err) {
    const int fd = socket(AF_INET, SOCK_DGRAM, 0);
    if (fd < 0) {
        err = std::string("socket: ") + std::strerror(errno);
        return -1;
    }
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(static_cast<uint16_t>(port));
    if (inet_pton(AF_INET, bind_addr.c_str(), &a.sin_addr) != 1) {
        err = "bad bind address " + bind_addr;
        close(fd);
        return -1;
    }
    if (bind(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0) {
        err = "bind " + bind_addr + ":" + std::to_string(port) + ": " + std::strerror(errno);
        close(fd);
        return -1;
    }
    fcntl(fd, F_SETFL, fcntl(fd, F_GETFL, 0) | O_NONBLOCK);
    return fd;
}

class UdpTouchSource final : public TouchSource {
public:
    ~UdpTouchSource() override {
        if (fd_ >= 0) close(fd_);
    }
    bool open(const std::string& bind_addr, int port, std::string& err) {
        fd_ = openUdpSocket(bind_addr, port, err);
        label_ = "udp " + bind_addr + ":" + std::to_string(port);
        return fd_ >= 0;
    }
    void poll(std::vector<TouchEvent>& out) override {
        char buf[1024];
        for (;;) {   // every datagram, in arrival order
            const ssize_t n = recv(fd_, buf, sizeof(buf) - 1, 0);
            if (n <= 0) break;
            buf[n] = 0;
            TouchEvent e;
            if (parseTouchJson(buf, e)) {
                out.push_back(e);
                ++received_;
            } else {
                ++bad_;
            }
        }
    }
    std::string status() const override {
        return label_ + " rx=" + std::to_string(received_) + " bad=" + std::to_string(bad_);
    }

private:
    int fd_ = -1;
    std::string label_;
    uint64_t received_ = 0, bad_ = 0;
};

class EvdevTouchSource final : public TouchSource {
public:
    ~EvdevTouchSource() override {
        if (fd_ >= 0) close(fd_);
    }
    // Opens the device and reads the range of its position axes. multi = it reports ABS_MT_POSITION_X / Y.
    bool open(const std::string& path, std::string& err) {
        fd_ = ::open(path.c_str(), O_RDONLY | O_NONBLOCK);
        if (fd_ < 0) {
            err = path + ": " + std::strerror(errno) + (errno == EACCES ? " (add the user to the group \"input\")" : "");
            return false;
        }
        input_absinfo ax{}, ay{};
        multi_ = ioctl(fd_, EVIOCGABS(ABS_MT_POSITION_X), &ax) == 0 && ioctl(fd_, EVIOCGABS(ABS_MT_POSITION_Y), &ay) == 0 &&
                 ax.maximum > ax.minimum && ay.maximum > ay.minimum;
        if (!multi_ && !(ioctl(fd_, EVIOCGABS(ABS_X), &ax) == 0 && ioctl(fd_, EVIOCGABS(ABS_Y), &ay) == 0 &&
                         ax.maximum > ax.minimum && ay.maximum > ay.minimum)) {
            err = path + " reports no touch position";
            close(fd_);
            fd_ = -1;
            return false;
        }
        x0_ = ax.minimum;
        x1_ = ax.maximum;
        y0_ = ay.minimum;
        y1_ = ay.maximum;
        char name[128] = "?";
        ioctl(fd_, EVIOCGNAME(sizeof(name) - 1), name);
        label_ = "touchscreen " + path + " (" + name + ", " + std::to_string(x1_ - x0_ + 1) + " x " + std::to_string(y1_ - y0_ + 1) + ")";
        return true;
    }
    static bool isTouchscreen(const std::string& path) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK);
        if (fd < 0) return false;
        unsigned long absbits[(ABS_MAX + 8 * sizeof(long)) / (8 * sizeof(long))] = {};
        unsigned long props[(INPUT_PROP_MAX + 8 * sizeof(long)) / (8 * sizeof(long))] = {};
        auto bit = [](const unsigned long* a, int b) { return (a[b / (8 * sizeof(long))] >> (b % (8 * sizeof(long)))) & 1UL; };
        const bool ok = ioctl(fd, EVIOCGBIT(EV_ABS, sizeof(absbits)), absbits) >= 0 && bit(absbits, ABS_MT_POSITION_X) &&
                        bit(absbits, ABS_MT_POSITION_Y) && ioctl(fd, EVIOCGPROP(sizeof(props)), props) >= 0 &&
                        bit(props, INPUT_PROP_DIRECT);
        close(fd);
        return ok;
    }
    void poll(std::vector<TouchEvent>& out) override {
        input_event ev[64];
        for (;;) {
            const ssize_t n = read(fd_, ev, sizeof(ev));
            if (n < static_cast<ssize_t>(sizeof(input_event))) break;
            for (size_t i = 0; i < static_cast<size_t>(n) / sizeof(input_event); ++i) handle(ev[i], out);
        }
        // The finger rests: repeat its position, as touch_view.py does, so the hold does not time out.
        const double now = seconds();
        if (down_ && now - last_emit_ > 0.2) emit(TouchEvent::kMove, out);
    }
    std::string status() const override { return label_ + " events=" + std::to_string(events_); }

private:
    static double seconds() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    void emit(TouchEvent::Phase ph, std::vector<TouchEvent>& out) {
        TouchEvent e;
        e.phase = ph;
        e.uv[0] = static_cast<float>(x_ - x0_) / static_cast<float>(x1_ - x0_);
        e.uv[1] = static_cast<float>(y_ - y0_) / static_cast<float>(y1_ - y0_);
        out.push_back(e);
        last_emit_ = seconds();
        ++events_;
    }
    void handle(const input_event& e, std::vector<TouchEvent>& out) {
        if (e.type == EV_ABS) {
            if (multi_) {   // protocol B: only the first slot (the first finger) is used
                if (e.code == ABS_MT_SLOT) slot_ = e.value;
                else if (slot_ == 0 && e.code == ABS_MT_TRACKING_ID) want_down_ = e.value >= 0;
                else if (slot_ == 0 && e.code == ABS_MT_POSITION_X) x_ = e.value, moved_ = true;
                else if (slot_ == 0 && e.code == ABS_MT_POSITION_Y) y_ = e.value, moved_ = true;
            } else {
                if (e.code == ABS_X) x_ = e.value, moved_ = true;
                else if (e.code == ABS_Y) y_ = e.value, moved_ = true;
            }
        } else if (e.type == EV_KEY && e.code == BTN_TOUCH && !multi_) {
            want_down_ = e.value != 0;
        } else if (e.type == EV_SYN && e.code == SYN_REPORT) {   // one complete report
            if (want_down_ && !down_) {
                down_ = true;
                emit(TouchEvent::kDown, out);
            } else if (!want_down_ && down_) {
                down_ = false;
                emit(TouchEvent::kUp, out);
            } else if (down_ && moved_) {
                emit(TouchEvent::kMove, out);
            }
            moved_ = false;
        } else if (e.type == EV_SYN && e.code == SYN_DROPPED) {   // the kernel dropped events: let go
            if (down_) {
                down_ = want_down_ = false;
                emit(TouchEvent::kUp, out);
            }
        }
    }

    int fd_ = -1;
    bool multi_ = false, down_ = false, want_down_ = false, moved_ = false;
    int slot_ = 0, x_ = 0, y_ = 0, x0_ = 0, x1_ = 1, y0_ = 0, y1_ = 1;
    double last_emit_ = 0;
    uint64_t events_ = 0;
    std::string label_;
};

class UdpEyeSource final : public EyeSource {
public:
    ~UdpEyeSource() override {
        if (fd_ >= 0) close(fd_);
    }
    bool open(const std::string& bind_addr, int port, std::string& err) {
        fd_ = openUdpSocket(bind_addr, port, err);
        if (fd_ < 0) return false;
        label_ = "udp " + bind_addr + ":" + std::to_string(port);
        return true;
    }
    bool poll(double /*now*/, EyeSample& out) override {
        bool got = false;
        char buf[1024];
        for (;;) {   // drain the socket, keep the newest parsable datagram
            const ssize_t n = recv(fd_, buf, sizeof(buf) - 1, 0);
            if (n <= 0) break;
            buf[n] = 0;
            EyeSample s;
            if (parseEyeJson(buf, s)) {
                out = s;
                got = true;
                ++received_;
            } else {
                ++bad_;
            }
        }
        return got;
    }
    const char* name() const override { return "udp"; }
    std::string status() const override {
        return label_ + " rx=" + std::to_string(received_) + " bad=" + std::to_string(bad_);
    }

private:
    int fd_ = -1;
    std::string label_;
    uint64_t received_ = 0, bad_ = 0;
};

}  // namespace

std::unique_ptr<EyeSource> createUdpEyeSource(const std::string& bind_addr, int port, std::string& err) {
    auto s = std::make_unique<UdpEyeSource>();
    if (!s->open(bind_addr, port, err)) return nullptr;
    return s;
}

std::unique_ptr<TouchSource> createEvdevTouchSource(const std::string& device, std::string& err) {
    std::string path = device;
    if (device == "auto") {
        path.clear();
        std::vector<std::string> names;
        if (DIR* d = opendir("/dev/input")) {
            while (dirent* e = readdir(d))
                if (std::strncmp(e->d_name, "event", 5) == 0) names.push_back(std::string("/dev/input/") + e->d_name);
            closedir(d);
        }
        bool denied = false;
        for (const std::string& n : names) {
            if (access(n.c_str(), R_OK) != 0) denied = true;
            else if (path.empty() && EvdevTouchSource::isTouchscreen(n)) path = n;
        }
        if (path.empty()) {
            err = denied ? "no readable touchscreen in /dev/input (add the user to the group \"input\")" : "no touchscreen in /dev/input";
            return nullptr;
        }
    }
    auto s = std::make_unique<EvdevTouchSource>();
    if (!s->open(path, err)) return nullptr;
    return s;
}

std::unique_ptr<TouchSource> createUdpTouchSource(const std::string& bind_addr, int port, std::string& err) {
    auto s = std::make_unique<UdpTouchSource>();
    if (!s->open(bind_addr, port, err)) return nullptr;
    return s;
}

}  // namespace gsw
