#include "game.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace gsw {
namespace {

std::string fmtS(const char* f, double v) {
    char b[96];
    snprintf(b, sizeof b, f, v);
    return b;
}

}  // namespace

void HideSeekGame::init(const HideSeekConfig& cfg) {
    cfg_ = cfg;
    state_ = kOff;
    spot_ = -1;
    found_ = 0;
    last_time_ = best_time_ = -1;
    rng_.seed(cfg.seed ? cfg.seed : std::random_device{}());
}

void HideSeekGame::setActive(bool on, double now) {
    if (on == active()) return;
    if (on && !usable()) return;
    state_ = on ? kReady : kOff;
    t_state_ = now;
    if (!on) spot_ = -1;
}

void HideSeekGame::hide() {
    const int n = static_cast<int>(cfg_.spots.size());
    int s = 0;
    if (n > 1) {   // never the same place twice in a row
        s = std::uniform_int_distribution<int>(0, spot_ < 0 ? n - 1 : n - 2)(rng_);
        if (spot_ >= 0 && s >= spot_) ++s;
    }
    spot_ = s;
    for (int i = 0; i < 3; ++i) cat_off_[i] = cfg_.spots[static_cast<size_t>(s)][static_cast<size_t>(i)];
}

void HideSeekGame::place(const float offset[3]) {
    if (spot_ < 0) spot_ = 0;
    for (int i = 0; i < 3; ++i) cat_off_[i] = offset[i];
}

bool HideSeekGame::catSeen(double now) {
    if (state_ != kSeek || now - t_state_ < 2.0 * cfg_.curtain_fade_s) return false;
    return onTap(true, now);
}

bool HideSeekGame::onTap(bool cat_hit, double now) {
    switch (state_) {
        case kOff:
            return false;
        case kReady:
            state_ = kCountdown;
            t_state_ = now;
            hidden_this_count_ = false;
            return true;
        case kCountdown:
            return true;   // nothing can be touched behind the curtain
        case kSeek:
            if (!cat_hit) return false;
            state_ = kFound;
            t_seek_end_ = now;
            last_time_ = now - t_state_;
            if (best_time_ < 0 || last_time_ < best_time_) best_time_ = last_time_;
            ++found_;
            t_state_ = now;
            return true;
        case kFound:
            if (now - t_state_ >= cfg_.found_lock_s) {
                state_ = kCountdown;
                t_state_ = now;
                hidden_this_count_ = false;
            }
            return true;
    }
    return false;
}

bool HideSeekGame::update(double now) {
    if (state_ != kCountdown) return false;
    bool hid = false;
    // The cat moves once the curtain is fully closed, so nobody sees where it goes.
    if (!hidden_this_count_ && now - t_state_ >= std::min(cfg_.curtain_fade_s, cfg_.countdown_s)) {
        hide();
        hidden_this_count_ = true;
        hid = true;
    }
    if (now - t_state_ >= cfg_.countdown_s) {
        state_ = kSeek;
        t_state_ += cfg_.countdown_s;   // the clock starts exactly when the count ends
    }
    return hid;
}

float HideSeekGame::curtain(double now) const {
    const float fade = std::max(cfg_.curtain_fade_s, 1e-3f);
    const float dt = static_cast<float>(now - t_state_);
    if (state_ == kCountdown) return std::min(1.f, dt / fade);
    if (state_ == kSeek) return std::max(0.f, 1.f - dt / fade);
    return 0.f;
}

float HideSeekGame::catHighlight(double now) const {
    if (state_ != kFound) return 0.f;
    return 0.65f + 0.35f * static_cast<float>(std::sin((now - t_state_) * 8.0));
}

double HideSeekGame::elapsed(double now) const {
    if (state_ == kSeek) return std::max(0.0, now - t_state_);
    if (state_ == kFound) return last_time_;
    return 0.0;
}

void HideSeekGame::lines(double now, std::vector<std::string>& big, bool& big_top, std::string& top, int& digit) const {
    big.clear();
    big_top = state_ == kFound;   // the cat that was just found stays in view under the result
    top.clear();
    digit = 0;
    switch (state_) {
        case kOff:
            break;
        case kReady:
            big.push_back("CATCH THE CAT");
            big.push_back("The cat hides behind the objects and sneaks around.");
            big.push_back("Lean to look behind them or drag them away. Tap the cat!");
            big.push_back("TAP TO START");
            break;
        case kCountdown: {
            const double left = cfg_.countdown_s - (now - t_state_);
            digit = std::max(1, static_cast<int>(std::ceil(left)));
            top = "The cat is hiding...";
            break;
        }
        case kSeek:
            top = fmtS("CATCH THE CAT   %.1f s", elapsed(now));
            break;
        case kFound:
            big.push_back("SUCCESS!");
            big.push_back(fmtS("%.2f s", last_time_));
            if (found_ > 1) big.push_back(fmtS("best %.2f s", best_time_));
            big.push_back("TAP TO PLAY AGAIN");
            break;
    }
}

std::string HideSeekGame::status(double now) const {
    static const char* const names[] = {"off", "READY", "COUNTDOWN", "SEEK", "FOUND"};
    char b[160];
    snprintf(b, sizeof b, "game %s  spot %d/%zu  t %.1f s  found %d  last %.2f  best %.2f", names[state_], spot_ + 1,
             cfg_.spots.size(), elapsed(now), found_, last_time_, best_time_);
    return b;
}

}  // namespace gsw
