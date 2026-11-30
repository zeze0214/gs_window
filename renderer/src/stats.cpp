#include "stats.h"

#include <GLES3/gl3.h>
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <numeric>

#include "gl_util.h"

// EXT_disjoint_timer_query tokens (the query object API itself is core in ES 3.0).
#ifndef GL_TIME_ELAPSED_EXT
#define GL_TIME_ELAPSED_EXT 0x88BF
#endif
#ifndef GL_GPU_DISJOINT_EXT
#define GL_GPU_DISJOINT_EXT 0x8FBB
#endif

namespace gsw {

// ---------------------------------------------------------------- GPU timer
void GpuTimer::init() {
    available_ = hasExtension("GL_EXT_disjoint_timer_query");
    if (!available_) return;
    slots_.resize(8);
    for (auto& s : slots_) glGenQueries(1, &s.id);
    GLint disjoint = 0;
    glGetIntegerv(GL_GPU_DISJOINT_EXT, &disjoint);   // clear the flag
    while (glGetError() != GL_NO_ERROR) {
    }
}

void GpuTimer::begin(uint64_t frame) {
    if (!available_) return;
    Slot& s = slots_[head_ % slots_.size()];
    if (s.pending) return;   // ring full: skip this frame
    s.frame = frame;
    glBeginQuery(GL_TIME_ELAPSED_EXT, s.id);
    active_ = true;
}

void GpuTimer::end() {
    if (!available_ || !active_) return;
    glEndQuery(GL_TIME_ELAPSED_EXT);
    slots_[head_ % slots_.size()].pending = true;
    ++head_;
    active_ = false;
}

bool GpuTimer::poll(uint64_t& frame, double& ms) {
    if (!available_ || tail_ == head_) return false;
    Slot& s = slots_[tail_ % slots_.size()];
    GLuint ready = 0;
    glGetQueryObjectuiv(s.id, GL_QUERY_RESULT_AVAILABLE, &ready);
    if (!ready) return false;
    GLuint ns = 0;
    glGetQueryObjectuiv(s.id, GL_QUERY_RESULT, &ns);   // 32-bit getter (ES 3.0 core): saturates at 4.29 s
    GLint disjoint = 0;
    glGetIntegerv(GL_GPU_DISJOINT_EXT, &disjoint);
    frame = s.frame;
    // A saturated result (0xFFFFFFFF ns, seen for the first query on Mesa llvmpipe) is not a frame time.
    ms = (disjoint || ns == 0xFFFFFFFFu) ? -1.0 : static_cast<double>(ns) * 1e-6;
    s.pending = false;
    ++tail_;
    return true;
}

// ---------------------------------------------------------------- sinks
std::string statsToJson(const FrameStats& s) {
    char b[1024];
    snprintf(b, sizeof(b),
             "{\"type\":\"gsw_frame\",\"frame\":%llu,\"t\":%.6f,\"frame_ms\":%.3f,\"cpu_ms\":%.3f,\"sort_ms\":%.3f,"
             "\"swap_ms\":%.3f,\"gpu_ms\":%.3f,\"gpu_frame\":%lld,\"fps\":%.2f,\"eye\":[%.5f,%.5f,%.5f],"
             "\"eye_raw\":[%.5f,%.5f,%.5f],\"eye_map\":[%.5f,%.5f,%.5f],\"eye_t\":%.6f,\"tracking\":%s,\"limited\":%s,"
             "\"gaussians\":%u,\"size\":[%d,%d]",
             static_cast<unsigned long long>(s.frame), s.t, s.frame_ms, s.cpu_ms, s.sort_ms, s.swap_ms, s.gpu_ms,
             s.gpu_frame, s.fps, s.eye[0], s.eye[1], s.eye[2], s.eye_raw[0], s.eye_raw[1], s.eye_raw[2], s.eye_map[0],
             s.eye_map[1], s.eye_map[2], s.eye_t, s.tracking ? "true" : "false", s.limited ? "true" : "false", s.gaussians,
             s.width, s.height);
    return std::string(b) + s.extra + "}";
}

namespace {

class CsvSink final : public StatsSink {
public:
    ~CsvSink() override {
        if (f_) fclose(f_);
    }
    bool open(const std::string& path, std::string& err) {
        f_ = fopen(path.c_str(), "w");
        if (!f_) {
            err = "cannot write " + path;
            return false;
        }
        fprintf(f_, "frame,t_s,frame_ms,cpu_ms,sort_ms,swap_ms,gpu_ms,fps,eye_x,eye_y,eye_z,raw_x,raw_y,raw_z,"
                    "tracking,limited,gaussians,width,height,eye_t\n");
        return true;
    }
    void write(const FrameStats& s) override {
        fprintf(f_, "%llu,%.6f,%.3f,%.3f,%.3f,%.3f,%.3f,%.2f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%d,%d,%u,%d,%d,%.6f\n",
                static_cast<unsigned long long>(s.frame), s.t, s.frame_ms, s.cpu_ms, s.sort_ms, s.swap_ms, s.gpu_ms,
                s.fps, s.eye[0], s.eye[1], s.eye[2], s.eye_raw[0], s.eye_raw[1], s.eye_raw[2], s.tracking ? 1 : 0,
                s.limited ? 1 : 0, s.gaussians, s.width, s.height, s.eye_t);
    }

private:
    FILE* f_ = nullptr;
};

class JsonlSink final : public StatsSink {
public:
    ~JsonlSink() override {
        if (f_ && f_ != stdout) fclose(f_);
    }
    bool open(const std::string& path, std::string& err) {
        f_ = (path == "-") ? stdout : fopen(path.c_str(), "w");
        if (!f_) {
            err = "cannot write " + path;
            return false;
        }
        return true;
    }
    void write(const FrameStats& s) override {
        fputs(statsToJson(s).c_str(), f_);
        fputc('\n', f_);
        if (f_ == stdout) fflush(f_);
    }
    bool live() const override { return f_ == stdout; }   // a pipe to a viewer; a file is a log

private:
    FILE* f_ = nullptr;
};

class UdpJsonSink final : public StatsSink {
public:
    ~UdpJsonSink() override {
        if (fd_ >= 0) close(fd_);
    }
    bool open(const std::string& host_port, std::string& err) {
        const size_t c = host_port.rfind(':');
        if (c == std::string::npos) {
            err = "stats udp target must be host:port";
            return false;
        }
        addrinfo hints{}, *res = nullptr;
        hints.ai_family = AF_INET;
        hints.ai_socktype = SOCK_DGRAM;
        if (getaddrinfo(host_port.substr(0, c).c_str(), host_port.substr(c + 1).c_str(), &hints, &res) != 0 || !res) {
            err = "cannot resolve " + host_port;
            return false;
        }
        std::memcpy(&addr_, res->ai_addr, sizeof(addr_));
        freeaddrinfo(res);
        fd_ = socket(AF_INET, SOCK_DGRAM, 0);
        if (fd_ < 0) {
            err = std::string("socket: ") + std::strerror(errno);
            return false;
        }
        return true;
    }
    void write(const FrameStats& s) override {
        const std::string j = statsToJson(s);
        sendto(fd_, j.data(), j.size(), MSG_DONTWAIT, reinterpret_cast<sockaddr*>(&addr_), sizeof(addr_));
    }
    bool live() const override { return true; }

private:
    int fd_ = -1;
    sockaddr_in addr_{};
};

template <class T, class... A>
std::unique_ptr<StatsSink> openSink(std::string& err, A&&... a) {
    auto s = std::make_unique<T>();
    if (!s->open(std::forward<A>(a)..., err)) return nullptr;
    return s;
}

}  // namespace

std::unique_ptr<StatsSink> createCsvSink(const std::string& path, std::string& err) {
    return openSink<CsvSink>(err, path);
}
std::unique_ptr<StatsSink> createJsonlSink(const std::string& path, std::string& err) {
    return openSink<JsonlSink>(err, path);
}
std::unique_ptr<StatsSink> createUdpJsonSink(const std::string& host_port, std::string& err) {
    return openSink<UdpJsonSink>(err, host_port);
}

// ---------------------------------------------------------------- recorder
void StatsRecorder::push(const FrameStats& s, bool expect_gpu) {
    frame_ms_.push_back(static_cast<float>(s.frame_ms));
    cpu_ms_.push_back(static_cast<float>(s.cpu_ms));
    Row row{s, expect_gpu};
    for (size_t i = 0; i < early_.size(); ++i) {   // the GPU result was polled before the row was pushed
        if (early_[i].first != s.frame) continue;
        row.s.gpu_ms = early_[i].second;
        row.s.gpu_frame = early_[i].second >= 0 ? static_cast<long long>(s.frame) : -1;
        row.wait_gpu = false;
        early_.erase(early_.begin() + static_cast<long>(i));
        break;
    }
    // Live sinks never wait: eye / timing of this frame, GPU time of the newest finished query.
    FrameStats live = s;
    live.gpu_ms = last_gpu_ms_;
    live.gpu_frame = last_gpu_frame_;
    for (auto& sink : sinks_)
        if (sink->live()) sink->write(live);
    pending_.push_back(row);
    flush(false);
}

void StatsRecorder::resolveGpu(uint64_t frame, double ms) {
    if (ms >= 0) {
        gpu_ms_.emplace_back(frame, static_cast<float>(ms));
        last_gpu_ms_ = ms;
        last_gpu_frame_ = static_cast<long long>(frame);
    }
    bool found = false;
    for (auto& r : pending_) {
        if (r.s.frame == frame) {
            r.s.gpu_ms = ms;
            r.s.gpu_frame = ms >= 0 ? static_cast<long long>(frame) : -1;
            r.wait_gpu = false;
            found = true;
            break;
        }
    }
    if (!found) {
        early_.emplace_back(frame, ms);
        if (early_.size() > 64) early_.erase(early_.begin());
    }
    flush(false);
}

void StatsRecorder::flush(bool all) {
    // File sinks: rows leave in frame order; a row waits at most 16 frames for its GPU time.
    while (!pending_.empty()) {
        Row& r = pending_.front();
        if (!all && r.wait_gpu && pending_.size() <= 16) break;
        for (auto& s : sinks_)
            if (!s->live()) s->write(r.s);
        pending_.pop_front();
    }
}

StatsRecorder::Summary StatsRecorder::summary(size_t skip_first) const {
    Summary out;
    auto slice = [&](const std::vector<float>& v) {
        return std::vector<float>(v.begin() + std::min(skip_first, v.size()), v.end());
    };
    auto mean = [](const std::vector<float>& v) {
        return v.empty() ? 0.0 : std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
    };
    auto pct = [](std::vector<float> v, double q) {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        return static_cast<double>(v[std::min(v.size() - 1, static_cast<size_t>(q * static_cast<double>(v.size())))]);
    };
    const std::vector<float> f = slice(frame_ms_), c = slice(cpu_ms_);
    std::vector<float> g;
    // never the query of frame 0 (first query of the context), and not the warm-up frames
    const uint64_t first_used = std::max<uint64_t>(skip_first, 1);
    for (const auto& q : gpu_ms_)
        if (q.first >= first_used) g.push_back(q.second);
    out.frames = f.size();
    out.mean_frame_ms = mean(f);
    out.median_frame_ms = pct(f, 0.5);
    out.p95_frame_ms = pct(f, 0.95);
    out.max_frame_ms = f.empty() ? 0.0 : *std::max_element(f.begin(), f.end());
    out.mean_cpu_ms = mean(c);
    if (!g.empty()) {
        out.mean_gpu_ms = mean(g);
        out.median_gpu_ms = pct(g, 0.5);
    }
    return out;
}

}  // namespace gsw
