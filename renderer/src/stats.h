// Instrumentation: per-frame CPU / GPU timing, CSV log, per-frame stats export
// (JSON lines to a file / stdout, or one JSON datagram per frame over UDP - the UDP export is
// a PROPOSAL and off by default) for the future third-person audience view.
#pragma once
#include <cstdint>
#include <cstdio>
#include <deque>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace gsw {

struct FrameStats {
    uint64_t frame = 0;
    double t = 0;               // seconds since start (start of the frame)
    double frame_ms = 0;        // CPU wall time from this frame's start to the next frame's start
    double cpu_ms = 0;          // CPU time spent in input + sort + GL submission (excludes the swap wait)
    double sort_ms = 0;         // per-frame CPU sort (0 in the default fixed-order path)
    double swap_ms = 0;         // time inside the buffer swap (vsync wait)
    double gpu_ms = -1;         // GPU time from a timer query, -1 = not available. CSV / JSON-lines file: of this
                                // frame. Live sinks (UDP, JSON lines on stdout): newest result, see gpu_frame.
    long long gpu_frame = -1;   // frame index that gpu_ms belongs to (-1 = none)
    double fps = 0;             // 1000 / frame_ms
    float eye[3] = {0, 0, 0};       // eye used for rendering (screen frame, after the safety stage)
    float eye_raw[3] = {0, 0, 0};   // last valid raw input
    float eye_map[3] = {0, 0, 0};   // the same eye in the map frame (for a third-person view)
    double eye_t = -1;          // sender time stamp `t` of the eye sample that was used (-1 = none)
    bool tracking = false;      // valid + fresh input
    bool limited = false;       // soft stop engaged
    uint32_t gaussians = 0;
    int width = 0, height = 0;
    // More members for the live record (audience view): JSON text that starts with a comma, e.g.
    // ,"objs":[...],"game":{...}. Not written to the CSV.
    std::string extra;
};

// GPU timer through EXT_disjoint_timer_query (optional; inactive when the extension is missing).
class GpuTimer {
public:
    void init();
    bool available() const { return available_; }
    void begin(uint64_t frame);
    void end();
    // Pops one finished measurement, oldest first. Returns false if none is ready.
    bool poll(uint64_t& frame, double& ms);

private:
    struct Slot {
        unsigned id = 0;
        uint64_t frame = 0;
        bool pending = false;
    };
    bool available_ = false, active_ = false;
    std::vector<Slot> slots_;
    size_t head_ = 0, tail_ = 0;
};

class StatsSink {
public:
    virtual ~StatsSink() = default;
    virtual void write(const FrameStats& s) = 0;
    // Live sinks (audience view) get every frame immediately; the others get rows in frame order
    // once the frame's own GPU time has arrived.
    virtual bool live() const { return false; }
};

std::unique_ptr<StatsSink> createCsvSink(const std::string& path, std::string& err);
std::unique_ptr<StatsSink> createJsonlSink(const std::string& path, std::string& err);   // "-" = stdout
std::unique_ptr<StatsSink> createUdpJsonSink(const std::string& host_port, std::string& err);
std::string statsToJson(const FrameStats& s);

// Collects frames and forwards them to the sinks. Live sinks are written in push() with the newest
// resolved GPU time; file sinks wait (at most 16 frames) for the frame's own GPU time.
class StatsRecorder {
public:
    void addSink(std::unique_ptr<StatsSink> s) { sinks_.push_back(std::move(s)); }
    bool hasSinks() const { return !sinks_.empty(); }
    void push(const FrameStats& s, bool expect_gpu);
    void resolveGpu(uint64_t frame, double ms);
    void flush(bool all);
    // Summary over everything pushed so far, without the first `skip_first` frames. The first GPU
    // timer query of the context is never included (it can be bogus on some drivers).
    struct Summary {
        uint64_t frames = 0;
        double mean_frame_ms = 0, median_frame_ms = 0, p95_frame_ms = 0, max_frame_ms = 0;
        double mean_cpu_ms = 0, mean_gpu_ms = -1, median_gpu_ms = -1;
    };
    Summary summary(size_t skip_first) const;

private:
    struct Row {
        FrameStats s;
        bool wait_gpu;
    };
    std::deque<Row> pending_;
    std::vector<std::unique_ptr<StatsSink>> sinks_;
    std::vector<float> frame_ms_, cpu_ms_;
    std::vector<std::pair<uint64_t, float>> gpu_ms_;   // (frame, ms), valid results only
    std::vector<std::pair<uint64_t, double>> early_;   // GPU results that arrived before their row
    double last_gpu_ms_ = -1;
    long long last_gpu_frame_ = -1;
};

}  // namespace gsw
