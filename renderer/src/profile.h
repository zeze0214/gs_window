// Device profile reader: a tiny YAML-subset parser (nested maps by space indentation,
// "key: scalar", "key: [a, b, c]", '#' comments, optional quotes). Values are addressed by
// dotted paths ("render.quad_extent_sigma"). "null" / "~" / empty mean "not set".
#pragma once
#include <map>
#include <string>
#include <vector>

namespace gsw {

class Profile {
public:
    bool load(const std::string& path, std::string& err);
    bool loadFromString(const std::string& text, std::string& err);

    bool has(const std::string& key) const;                       // set and not null
    std::string str(const std::string& key, const std::string& def = "") const;
    double num(const std::string& key, double def) const;
    bool boolean(const std::string& key, bool def) const;
    std::vector<double> list(const std::string& key) const;       // empty if not set
    // Command-line overrides use the same dotted keys.
    void set(const std::string& key, const std::string& value) { kv_[key] = value; }
    // All keys that are present (set or null), for "unknown key" checks.
    std::vector<std::string> keys() const;
    // Number of malformed values met by num() / boolean() / list() so far (each one is reported
    // on stderr and the default is returned); the caller turns a non-zero count into an error.
    int malformed() const { return malformed_; }

private:
    void bad(const std::string& key, const char* expected) const;
    std::map<std::string, std::string> kv_;
    mutable int malformed_ = 0;
    mutable std::map<std::string, bool> reported_;
};

}  // namespace gsw
