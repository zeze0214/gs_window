#include "frame_stream.h"

#include <arpa/inet.h>
#include <dlfcn.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cerrno>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>

namespace gsw {
namespace {

// The few TurboJPEG 1.x/2.x API entries used here (turbojpeg.h; stable ABI, soname libturbojpeg.so.0).
using tjhandle = void*;
constexpr int kTJPF_RGBA = 7;
constexpr int kTJSAMP_420 = 2;
constexpr int kTJFLAG_BOTTOMUP = 2;
constexpr int kTJFLAG_FASTDCT = 2048;
using FnInitCompress = tjhandle (*)();
using FnCompress2 = int (*)(tjhandle, const unsigned char*, int, int, int, int, unsigned char**, unsigned long*, int, int, int);
using FnFree = void (*)(unsigned char*);
using FnDestroy = int (*)(tjhandle);
using FnGetErrorStr = char* (*)();

double now() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

bool sendAll(int fd, const void* data, size_t n) {
    const char* p = static_cast<const char*>(data);
    while (n > 0) {
        const ssize_t k = ::send(fd, p, n, MSG_NOSIGNAL);
        if (k <= 0) return false;   // error, peer gone, or SO_SNDTIMEO expired (viewer stuck)
        p += k;
        n -= static_cast<size_t>(k);
    }
    return true;
}

void put32(uint8_t* p, uint32_t v) {
    for (int i = 0; i < 4; ++i) p[i] = static_cast<uint8_t>(v >> (8 * i));
}

}  // namespace

struct FrameStreamer::Impl {
    // libturbojpeg
    void* lib = nullptr;
    tjhandle tj = nullptr;
    FnCompress2 compress = nullptr;
    FnFree tjfree = nullptr;
    FnDestroy destroy = nullptr;
    FnGetErrorStr errstr = nullptr;
    int quality = 80;

    int listen_fd = -1, client_fd = -1;
    std::thread worker;
    std::atomic<bool> stop{false}, has_client{false};

    // Hand-over slot (main thread -> worker): only the newest frame is kept.
    mutable std::mutex m;
    std::condition_variable cv;
    std::vector<uint8_t> pending;
    bool has_pending = false;
    int pw = 0, ph = 0;
    bool p_bottom_up = false;
    double p_t0 = 0;     // when the pending frame started (this clock: now() - spent)
    uint32_t submitted = 0;

    // Worker-side statistics (read under m).
    std::string client_name;
    uint64_t sent = 0, dropped = 0, disconnects = 0;
    double avg_bytes = 0, avg_encode_ms = 0, avg_send_ms = 0, avg_age_ms = 0;

    ~Impl() {
        stop = true;
        cv.notify_all();
        if (worker.joinable()) worker.join();
        if (client_fd >= 0) ::close(client_fd);
        if (listen_fd >= 0) ::close(listen_fd);
        if (tj && destroy) destroy(tj);
        if (lib) dlclose(lib);
    }

    bool load(std::string& err) {
        for (const char* name : {"libturbojpeg.so.0", "libturbojpeg.so"}) {
            lib = dlopen(name, RTLD_NOW | RTLD_LOCAL);
            if (lib) break;
        }
        if (!lib) {
            err = "libturbojpeg.so.0 not found (sudo apt install libturbojpeg)";
            return false;
        }
        auto init = reinterpret_cast<FnInitCompress>(dlsym(lib, "tjInitCompress"));
        compress = reinterpret_cast<FnCompress2>(dlsym(lib, "tjCompress2"));
        tjfree = reinterpret_cast<FnFree>(dlsym(lib, "tjFree"));
        destroy = reinterpret_cast<FnDestroy>(dlsym(lib, "tjDestroy"));
        errstr = reinterpret_cast<FnGetErrorStr>(dlsym(lib, "tjGetErrorStr"));
        if (!init || !compress || !tjfree || !destroy) {
            err = "libturbojpeg: missing tjInitCompress / tjCompress2 / tjFree / tjDestroy";
            return false;
        }
        tj = init();
        if (!tj) {
            err = "libturbojpeg: tjInitCompress failed";
            return false;
        }
        return true;
    }

    bool listenOn(const std::string& bind, int port, std::string& err) {
        listen_fd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
        if (listen_fd < 0) {
            err = std::string("stream: socket: ") + strerror(errno);
            return false;
        }
        int one = 1;
        setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_port = htons(static_cast<uint16_t>(port));
        if (inet_pton(AF_INET, bind.c_str(), &a.sin_addr) != 1) {
            err = "stream: bad bind address '" + bind + "'";
            return false;
        }
        if (::bind(listen_fd, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0 || ::listen(listen_fd, 2) != 0) {
            err = "stream: cannot listen on " + bind + ":" + std::to_string(port) + ": " + strerror(errno);
            return false;
        }
        return true;
    }

    void dropClient(const char* why) {
        if (client_fd < 0) return;
        ::close(client_fd);
        client_fd = -1;
        has_client = false;
        std::lock_guard<std::mutex> lk(m);
        ++disconnects;
        fprintf(stderr, "stream: viewer %s %s\n", client_name.c_str(), why);
        client_name.clear();
    }

    void acceptPending(int timeout_ms) {
        pollfd p{listen_fd, POLLIN, 0};
        if (::poll(&p, 1, timeout_ms) <= 0 || !(p.revents & POLLIN)) return;
        sockaddr_in a{};
        socklen_t al = sizeof a;
        const int c = ::accept4(listen_fd, reinterpret_cast<sockaddr*>(&a), &al, SOCK_CLOEXEC);
        if (c < 0) return;
        if (client_fd >= 0) dropClient("replaced by a new connection");
        int one = 1;
        setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        timeval tv{2, 0};   // a viewer that stops reading is dropped after 2 s instead of blocking forever
        setsockopt(c, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
        char ip[INET_ADDRSTRLEN] = "?";
        inet_ntop(AF_INET, &a.sin_addr, ip, sizeof ip);
        client_fd = c;
        {
            std::lock_guard<std::mutex> lk(m);
            client_name = ip;
        }
        has_client = true;
        fprintf(stderr, "stream: viewer %s connected\n", ip);
    }

    void run() {
        std::vector<uint8_t> work;
        while (!stop) {
            acceptPending(client_fd < 0 ? 100 : 0);
            if (client_fd < 0) continue;
            int w = 0, h = 0;
            uint32_t seq = 0;
            bool bottom_up = false;
            double frame_t0 = 0;
            {
                std::unique_lock<std::mutex> lk(m);
                cv.wait_for(lk, std::chrono::milliseconds(100), [&] { return has_pending || stop.load(); });
                if (!has_pending) continue;
                work.swap(pending);
                has_pending = false;
                w = pw;
                h = ph;
                seq = submitted;
                bottom_up = p_bottom_up;
                frame_t0 = p_t0;
            }
            const double t0 = now();
            unsigned char* jpg = nullptr;
            unsigned long size = 0;
            const int flags = kTJFLAG_FASTDCT | (bottom_up ? kTJFLAG_BOTTOMUP : 0);
            if (compress(tj, work.data(), w, w * 4, h, kTJPF_RGBA, &jpg, &size, kTJSAMP_420, quality, flags) != 0) {
                fprintf(stderr, "stream: JPEG encode failed: %s\n", errstr ? errstr() : "?");
                if (jpg) tjfree(jpg);
                continue;
            }
            const double t1 = now();
            uint8_t hdr[24];
            std::memcpy(hdr, "GSW2", 4);
            put32(hdr + 4, static_cast<uint32_t>(size));
            hdr[8] = static_cast<uint8_t>(w);
            hdr[9] = static_cast<uint8_t>(w >> 8);
            hdr[10] = static_cast<uint8_t>(h);
            hdr[11] = static_cast<uint8_t>(h >> 8);
            put32(hdr + 12, seq);
            const double age_s = t1 - frame_t0, enc_s = t1 - t0;
            put32(hdr + 16, static_cast<uint32_t>(age_s > 0 ? age_s * 1e6 : 0));
            put32(hdr + 20, static_cast<uint32_t>(enc_s > 0 ? enc_s * 1e6 : 0));
            const bool ok = sendAll(client_fd, hdr, sizeof hdr) && sendAll(client_fd, jpg, size);
            tjfree(jpg);
            const double t2 = now();
            if (!ok) {
                dropClient("disconnected");
                continue;
            }
            std::lock_guard<std::mutex> lk(m);
            const double a = sent == 0 ? 1.0 : 0.05;
            avg_bytes += a * (static_cast<double>(size) - avg_bytes);
            avg_encode_ms += a * ((t1 - t0) * 1e3 - avg_encode_ms);
            avg_send_ms += a * ((t2 - t1) * 1e3 - avg_send_ms);
            avg_age_ms += a * (age_s * 1e3 - avg_age_ms);
            ++sent;
        }
    }
};

FrameStreamer::FrameStreamer() : impl_(new Impl) {}
FrameStreamer::~FrameStreamer() = default;

bool FrameStreamer::start(const std::string& bind, int port, int quality, std::string& err) {
    if (port <= 0 || port > 65535) {
        err = "stream: port must be 1..65535";
        return false;
    }
    impl_->quality = quality < 1 ? 1 : (quality > 100 ? 100 : quality);
    if (!impl_->load(err) || !impl_->listenOn(bind, port, err)) return false;
    impl_->worker = std::thread([this] { impl_->run(); });
    return true;
}

bool FrameStreamer::connected() const { return impl_->has_client; }

void FrameStreamer::submit(std::vector<uint8_t>& rgba, int width, int height, bool bottom_up, double spent_s) {
    {
        std::lock_guard<std::mutex> lk(impl_->m);
        if (impl_->has_pending) ++impl_->dropped;   // the worker has not taken the previous one yet
        impl_->pending.swap(rgba);
        impl_->has_pending = true;
        impl_->pw = width;
        impl_->ph = height;
        impl_->p_bottom_up = bottom_up;
        impl_->p_t0 = now() - spent_s;
        ++impl_->submitted;
    }
    impl_->cv.notify_one();
}

std::string FrameStreamer::status() const {
    std::lock_guard<std::mutex> lk(impl_->m);
    char b[260];
    if (impl_->client_name.empty())
        snprintf(b, sizeof b, "waiting for a viewer (sent %llu)", static_cast<unsigned long long>(impl_->sent));
    else
        snprintf(b, sizeof b, "viewer %s, sent %llu, dropped %llu, %.0f KB/frame, encode %.1f ms, send %.1f ms, "
                 "frame age at send %.1f ms", impl_->client_name.c_str(), static_cast<unsigned long long>(impl_->sent),
                 static_cast<unsigned long long>(impl_->dropped), impl_->avg_bytes / 1024.0, impl_->avg_encode_ms,
                 impl_->avg_send_ms, impl_->avg_age_ms);
    return b;
}

}  // namespace gsw
