#include "scene.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <new>
#include <stdexcept>

namespace gsw {
namespace {

struct File {
    FILE* f = nullptr;
    ~File() {
        if (f) fclose(f);
    }
};

bool readAt(FILE* f, uint64_t off, void* dst, uint64_t n) {
    if (fseeko(f, static_cast<off_t>(off), SEEK_SET) != 0) return false;
    return fread(dst, 1, n, f) == n;
}

// IEEE 754 binary16 -> binary32.
float halfToFloat(uint16_t h) {
    const uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu, bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {   // subnormal
            int e = -1;
            do {
                ++e;
                man <<= 1;
            } while (!(man & 0x400u));
            bits = sign | ((127 - 15 - e) << 23) | ((man & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

size_t dtypeBytes(uint32_t dt) {
    switch (dt) {
        case kF32: case kU32: return 4;
        case kF16: case kU16: return 2;
        case kU8: return 1;
        default: return 0;
    }
}

void setBox(Box3& b, const float v[6], bool valid) {
    for (int i = 0; i < 3; ++i) {
        b.lo[i] = v[i];
        b.hi[i] = v[3 + i];
    }
    b.valid = valid;
}

bool allFinite(const float* v, int n) {
    for (int i = 0; i < n; ++i)
        if (!std::isfinite(v[i])) return false;
    return true;
}

// An eye volume is usable when it is finite, min < max on every axis and entirely in front of the screen.
bool eyeBoxUsable(const Box3& b) {
    for (int i = 0; i < 3; ++i)
        if (!std::isfinite(b.lo[i]) || !std::isfinite(b.hi[i]) || !(b.hi[i] > b.lo[i])) return false;
    return b.lo[2] > 0.f;
}

}  // namespace

bool Scene::load(const std::string& path, std::string& err) {
    // A corrupted header must end in a load error, never in an uncaught exception.
    try {
        return loadImpl(path, err);
    } catch (const std::bad_alloc&) {
        err = "out of memory while loading (corrupted header?)";
    } catch (const std::exception& e) {
        err = std::string("exception while loading: ") + e.what();
    }
    return false;
}

bool Scene::loadImpl(const std::string& path, std::string& err) {
    File file;
    file.f = fopen(path.c_str(), "rb");
    if (!file.f) {
        err = "cannot open " + path;
        return false;
    }
    if (fseeko(file.f, 0, SEEK_END) != 0) {
        err = "cannot seek";
        return false;
    }
    const uint64_t file_bytes = static_cast<uint64_t>(ftello(file.f));
    FileHeader h;
    if (!readAt(file.f, 0, &h, sizeof(h))) {
        err = "file too short for a header";
        return false;
    }
    if (memcmp(h.magic, kMagic, 8) != 0) {
        err = "bad magic (not a .gsw file)";
        return false;
    }
    if (h.version != kVersion) {
        err = "unsupported file version " + std::to_string(h.version);
        return false;
    }
    if (h.header_bytes < sizeof(FileHeader) || h.section_entry_bytes < sizeof(SectionEntry)) {
        err = "header / section entry smaller than this loader expects";
        return false;
    }
    if (!(h.flags & kFlagSortedBackToFront) || !(h.flags & kFlagCovScreenFrame) || !(h.flags & kFlagOpacityActivated)) {
        err = "file is not sorted / not in the screen frame / opacity not activated";
        return false;
    }
    count = h.count;
    flags = h.flags;
    sh_degree = h.sh_degree;
    screen_w_m = h.screen_size_m[0];
    screen_h_m = h.screen_size_m[1];
    res_w = h.resolution_px[0];
    res_h = h.resolution_px[1];
    memcpy(map_from_screen, h.map_from_screen, sizeof(map_from_screen));
    setBox(eye_volume_max, h.eye_volume_max, (h.flags & kFlagEyeVolumeMax) != 0);
    setBox(eye_volume_seated, h.eye_volume_seated, (h.flags & kFlagEyeVolumeSeated) != 0);
    setBox(bbox, h.bbox, true);
    warnings.clear();
    if (count == 0) {
        err = "empty scene (count = 0)";
        return false;
    }
    // Even the most compact encoding needs 13 bytes per Gaussian (POS 3, COV 6, OPAC 1, SH0 3 components),
    // so the count is bounded by the file size.
    if (count > kMaxGaussians || count > file_bytes / 13) {
        err = "implausible Gaussian count " + std::to_string(count) + " for a file of " + std::to_string(file_bytes) +
              " bytes (limit " + std::to_string(kMaxGaussians) + "); corrupted header?";
        return false;
    }
    if (!(std::isfinite(screen_w_m) && std::isfinite(screen_h_m) && screen_w_m > 0 && screen_h_m > 0)) {
        err = "invalid screen size in the header";
        return false;
    }
    if (!allFinite(map_from_screen, 16)) {
        err = "map_from_screen in the header is not finite";
        return false;
    }
    if (eye_volume_max.valid && !eyeBoxUsable(eye_volume_max)) {
        eye_volume_max.valid = false;
        warnings.push_back("eye_volume_max in the file is not usable (non-finite, min >= max, or z min <= 0)");
    }
    if (eye_volume_seated.valid && !eyeBoxUsable(eye_volume_seated)) {
        eye_volume_seated.valid = false;
        warnings.push_back("eye_volume_seated in the file is not usable (non-finite, min >= max, or z min <= 0)");
    }

    bool have_pos = false, have_cov = false, have_op = false, have_sh0 = false;
    obj.assign(count, 0);
    for (uint32_t i = 0; i < h.section_count; ++i) {
        SectionEntry e;
        if (!readAt(file.f, h.header_bytes + uint64_t(i) * h.section_entry_bytes, &e, sizeof(e))) {
            err = "truncated section table";
            return false;
        }
        const std::string id(e.id, 4);
        auto readFloats = [&](std::vector<float>& dst, uint32_t comps) -> bool {
            // Payload types: fp32 (what pack.py writes today), fp16 and unsigned-normalised integers
            // (reserved for the compact variant, stage C5). All are expanded to fp32 on load.
            const size_t item = dtypeBytes(e.dtype);
            if (item == 0 || e.dtype == kU32) {
                err = "section " + id + ": unsupported payload type " + std::to_string(e.dtype);
                return false;
            }
            if (e.components != comps || e.bytes != count * comps * item) {
                err = "section " + id + ": unexpected size";
                return false;
            }
            if (e.offset > file_bytes || e.bytes > file_bytes - e.offset) {
                err = "section " + id + ": truncated";
                return false;
            }
            dst.resize(count * comps);
            if (e.dtype == kF32) {
                if (!readAt(file.f, e.offset, dst.data(), e.bytes)) {
                    err = "section " + id + ": truncated";
                    return false;
                }
            } else {
                std::vector<uint8_t> raw(e.bytes);
                if (!readAt(file.f, e.offset, raw.data(), e.bytes)) {
                    err = "section " + id + ": truncated";
                    return false;
                }
                for (uint64_t k = 0; k < dst.size(); ++k) {
                    if (e.dtype == kU8) {
                        dst[k] = static_cast<float>(raw[k]);
                    } else {
                        uint16_t v;
                        memcpy(&v, &raw[2 * k], 2);
                        dst[k] = (e.dtype == kF16) ? halfToFloat(v) : static_cast<float>(v);
                    }
                }
            }
            // decode rule value = stored * scale + bias (identity for fp32 files written by pack.py)
            for (uint32_t c = 0; c < comps; ++c) {
                const float s = e.scale[comps > 4 ? 0 : c], b = e.bias[comps > 4 ? 0 : c];
                if (s == 1.0f && b == 0.0f) continue;
                for (uint64_t k = c; k < dst.size(); k += comps) dst[k] = dst[k] * s + b;
            }
            return true;
        };
        if (id == "POS ") {
            if (!readFloats(pos, 3)) return false;
            have_pos = true;
        } else if (id == "COV ") {
            if (!readFloats(cov, 6)) return false;
            have_cov = true;
        } else if (id == "OPAC") {
            if (!readFloats(opacity, 1)) return false;
            have_op = true;
        } else if (id == "SH0 ") {
            if (!readFloats(sh0, 3)) return false;
            have_sh0 = true;
        } else if (id == "SH1 ") {
            if (!readFloats(sh1, 9)) return false;
        } else if (id == "OBJ ") {
            if (e.dtype != kU16 || e.components != 1 || e.bytes != count * sizeof(uint16_t)) {
                err = "section OBJ : unexpected layout";
                return false;
            }
            if (e.offset > file_bytes || e.bytes > file_bytes - e.offset) {
                err = "section OBJ : truncated";
                return false;
            }
            if (!readAt(file.f, e.offset, obj.data(), e.bytes)) {
                err = "section OBJ : truncated";
                return false;
            }
        } else if (id == "META") {
            if (e.dtype == kU8 && e.bytes < (1u << 20) && e.offset <= file_bytes && e.bytes <= file_bytes - e.offset) {
                meta_json.resize(e.bytes);
                if (!readAt(file.f, e.offset, meta_json.data(), e.bytes)) meta_json.clear();
            }
        }
        // any other id: a newer writer added a section this loader does not know -> ignore
    }
    if (!(have_pos && have_cov && have_op && have_sh0)) {
        err = "missing a required section (POS, COV, OPAC, SH0)";
        return false;
    }
    if (sh1.empty()) sh_degree = 0;
    return true;
}

}  // namespace gsw
