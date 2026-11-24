// Network picture output: the rendered frames go to a viewer on another machine (headtrack/touch_view.py
// --stream) instead of a display connected to the board. Each frame is JPEG-compressed with libturbojpeg
// (loaded at run time with dlopen, so it is not a build dependency) in a worker thread and sent over TCP.
//
// The board is the server (stream.bind:stream.port); one viewer at a time, a new connection replaces the
// old one. Only the newest frame is kept: if the network or the encoder is slower than the renderer, older
// frames are dropped instead of queued, so the delay stays at about one frame.
//
// Wire format (little-endian), one message per frame:
//   "GSWF"  u32 jpeg_bytes  u16 width  u16 height  u32 frame_number   then jpeg_bytes of JPEG data
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace gsw {

class FrameStreamer {
public:
    FrameStreamer();
    ~FrameStreamer();
    FrameStreamer(const FrameStreamer&) = delete;
    FrameStreamer& operator=(const FrameStreamer&) = delete;

    // Loads libturbojpeg, opens the listening socket and starts the worker thread.
    bool start(const std::string& bind, int port, int quality, std::string& err);
    // True while a viewer is connected (the caller skips the read-back otherwise).
    bool connected() const;
    // Hands over one top-down RGBA8 frame (the vector is taken over; it comes back empty or with an
    // old buffer to reuse). A frame still waiting to be encoded is replaced.
    void submit(std::vector<uint8_t>& rgba, int width, int height);
    // "client 192.168.0.5, sent 1234, dropped 12, 31 KB/frame, encode 6.1 ms" etc.
    std::string status() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace gsw
