// Scene binary (.gsw) loader. The layout is documented in README.md ("File format")
// and produced by pack.py. Everything is little-endian.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace gsw {

constexpr char kMagic[8] = {'G', 'S', 'W', 'I', 'N', 'D', 'O', 'W'};
constexpr uint32_t kVersion = 1;
// Upper limit for the Gaussian count accepted by the loader (the target is 100k-300k; a larger
// header value means a corrupted file). Also keeps every count below INT32_MAX for GL.
constexpr uint64_t kMaxGaussians = 1ull << 24;

enum HeaderFlags : uint32_t {
    kFlagSortedBackToFront = 1u << 0,
    kFlagOpacityActivated = 1u << 1,
    kFlagCovScreenFrame = 1u << 2,
    kFlagShMapFrame = 1u << 3,
    kFlagHasObjectIds = 1u << 4,
    kFlagEyeVolumeMax = 1u << 5,
    kFlagEyeVolumeSeated = 1u << 6,
};

enum SectionDtype : uint32_t { kF32 = 0, kF16 = 1, kU8 = 2, kU16 = 3, kU32 = 4 };

#pragma pack(push, 1)
struct FileHeader {              // 256 bytes
    char magic[8];
    uint32_t version;
    uint32_t header_bytes;
    uint32_t section_count;
    uint32_t section_entry_bytes;
    uint64_t count;
    uint32_t flags;
    uint32_t sh_degree;          // SH bands present in the file (0 or 1)
    float screen_size_m[2];      // width, height
    uint32_t resolution_px[2];   // nominal resolution (the renderer uses the real framebuffer size)
    float map_from_screen[16];   // row-major 4x4
    float eye_volume_max[6];     // min xyz, max xyz (screen frame)
    float eye_volume_seated[6];
    float bbox[6];               // AABB of the Gaussian centres (screen frame)
    uint8_t reserved[64];
};
struct SectionEntry {            // 64 bytes
    char id[4];
    uint32_t dtype;
    uint32_t components;
    uint32_t flags;
    uint64_t offset;
    uint64_t bytes;
    float scale[4];              // value = stored * scale[c] + bias[c] (identity for fp32)
    float bias[4];
};
#pragma pack(pop)
static_assert(sizeof(FileHeader) == 256, "header layout");
static_assert(sizeof(SectionEntry) == 64, "section entry layout");

struct Box3 {
    float lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0};
    bool valid = false;
    void center(float c[3]) const {
        for (int i = 0; i < 3; ++i) c[i] = 0.5f * (lo[i] + hi[i]);
    }
    bool contains(const float p[3]) const {
        for (int i = 0; i < 3; ++i)
            if (p[i] < lo[i] || p[i] > hi[i]) return false;
        return true;
    }
};

struct Scene {
    uint64_t count = 0;
    uint32_t flags = 0;
    uint32_t sh_degree = 0;
    float screen_w_m = 0, screen_h_m = 0;
    uint32_t res_w = 0, res_h = 0;
    float map_from_screen[16] = {};
    Box3 eye_volume_max, eye_volume_seated, bbox;

    // Struct-of-arrays payload in file order (back-to-front by screen-frame z).
    std::vector<float> pos;        // 3 per Gaussian, screen frame [m]
    std::vector<float> cov;        // 6 per Gaussian: xx xy xz yy yz zz, screen frame [m^2]
    std::vector<float> opacity;    // 1 per Gaussian, activated
    std::vector<float> sh0;        // 3 per Gaussian (f_dc RGB), map frame
    std::vector<float> sh1;        // 9 per Gaussian (c1.rgb c2.rgb c3.rgb), map frame; empty if absent
    std::vector<uint16_t> obj;     // 1 per Gaussian (all 0 until the map side delivers ids)
    std::string meta_json;         // provenance written by pack.py (optional, informative)
    std::vector<std::string> warnings;   // non-fatal problems found while loading (e.g. an unusable eye volume)

    // Returns false and fills err on failure. Unknown sections are skipped.
    bool load(const std::string& path, std::string& err);

private:
    bool loadImpl(const std::string& path, std::string& err);
};

}  // namespace gsw
