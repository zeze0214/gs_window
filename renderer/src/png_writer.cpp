#include "png_writer.h"

#include <cstdio>
#include <cstring>
#include <vector>

namespace gsw {
namespace {

uint32_t crcTable[256];
bool crcInit = false;

uint32_t crc32(uint32_t crc, const uint8_t* p, size_t n) {
    if (!crcInit) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            crcTable[i] = c;
        }
        crcInit = true;
    }
    crc = ~crc;
    for (size_t i = 0; i < n; ++i) crc = crcTable[(crc ^ p[i]) & 0xFF] ^ (crc >> 8);
    return ~crc;
}

void put32(std::vector<uint8_t>& v, uint32_t x) {
    v.push_back(uint8_t(x >> 24));
    v.push_back(uint8_t(x >> 16));
    v.push_back(uint8_t(x >> 8));
    v.push_back(uint8_t(x));
}

bool writeChunk(FILE* f, const char type[4], const std::vector<uint8_t>& data) {
    std::vector<uint8_t> head;
    put32(head, static_cast<uint32_t>(data.size()));
    head.insert(head.end(), type, type + 4);
    uint32_t crc = crc32(0, reinterpret_cast<const uint8_t*>(type), 4);
    if (!data.empty()) crc = crc32(crc, data.data(), data.size());
    std::vector<uint8_t> tail;
    put32(tail, crc);
    return fwrite(head.data(), 1, head.size(), f) == head.size() &&
           (data.empty() || fwrite(data.data(), 1, data.size(), f) == data.size()) &&
           fwrite(tail.data(), 1, tail.size(), f) == tail.size();
}

}  // namespace

bool writePng(const std::string& path, const uint8_t* pixels, int width, int height, int channels_in, bool keep_alpha) {
    if (width <= 0 || height <= 0 || (channels_in != 3 && channels_in != 4)) return false;
    const int ch = (keep_alpha && channels_in == 4) ? 4 : 3;
    // raw scanlines: filter byte 0 + pixels
    const size_t row = static_cast<size_t>(width) * ch + 1;
    std::vector<uint8_t> raw(row * height);
    for (int y = 0; y < height; ++y) {
        uint8_t* dst = &raw[row * y];
        *dst++ = 0;
        const uint8_t* src = pixels + static_cast<size_t>(y) * width * channels_in;
        if (ch == channels_in) {
            std::memcpy(dst, src, static_cast<size_t>(width) * ch);
        } else {
            for (int x = 0; x < width; ++x) {
                dst[0] = src[0];
                dst[1] = src[1];
                dst[2] = src[2];
                dst += 3;
                src += channels_in;
            }
        }
    }
    // zlib stream with stored blocks
    std::vector<uint8_t> z;
    z.reserve(raw.size() + raw.size() / 65535 * 5 + 16);
    z.push_back(0x78);
    z.push_back(0x01);
    uint32_t a = 1, b = 0;
    size_t pos = 0;
    while (pos < raw.size()) {
        const size_t n = (raw.size() - pos > 65535) ? 65535 : raw.size() - pos;
        z.push_back(pos + n == raw.size() ? 1 : 0);
        z.push_back(uint8_t(n & 0xFF));
        z.push_back(uint8_t(n >> 8));
        z.push_back(uint8_t(~n & 0xFF));
        z.push_back(uint8_t((~n >> 8) & 0xFF));
        z.insert(z.end(), raw.begin() + pos, raw.begin() + pos + n);
        for (size_t i = 0; i < n; ++i) {   // Adler-32
            a += raw[pos + i];
            if (a >= 65521) a -= 65521;
            b += a;
            if (b >= 65521) b -= 65521;
        }
        pos += n;
    }
    put32(z, (b << 16) | a);

    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;
    static const uint8_t sig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    bool ok = fwrite(sig, 1, 8, f) == 8;
    std::vector<uint8_t> ihdr;
    put32(ihdr, static_cast<uint32_t>(width));
    put32(ihdr, static_cast<uint32_t>(height));
    ihdr.push_back(8);
    ihdr.push_back(ch == 4 ? 6 : 2);
    ihdr.push_back(0);
    ihdr.push_back(0);
    ihdr.push_back(0);
    ok = ok && writeChunk(f, "IHDR", ihdr) && writeChunk(f, "IDAT", z) && writeChunk(f, "IEND", {});
    ok = (fclose(f) == 0) && ok;
    return ok;
}

}  // namespace gsw
