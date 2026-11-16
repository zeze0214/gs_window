// Minimal dependency-free PNG writer (8-bit RGB or RGBA, zlib "stored" blocks = no compression).
#pragma once
#include <cstdint>
#include <string>

namespace gsw {
// pixels: `channels_in` bytes per pixel (3 or 4), rows top to bottom. If keep_alpha is false,
// an RGB PNG is written (alpha dropped).
bool writePng(const std::string& path, const uint8_t* pixels, int width, int height, int channels_in, bool keep_alpha);
}  // namespace gsw
