#include "profile.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace gsw {
namespace {

std::string trim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

// Removes a trailing comment ('#' outside quotes, at line start or after whitespace).
std::string stripComment(const std::string& s) {
    char quote = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (quote) {
            if (c == quote) quote = 0;
        } else if (c == '"' || c == '\'') {
            quote = c;
        } else if (c == '#' && (i == 0 || s[i - 1] == ' ' || s[i - 1] == '\t')) {
            return s.substr(0, i);
        }
    }
    return s;
}

std::string unquote(const std::string& s) {
    if (s.size() >= 2 && (s.front() == '"' || s.front() == '\'') && s.back() == s.front())
        return s.substr(1, s.size() - 2);
    return s;
}

bool isNull(const std::string& v) { return v.empty() || v == "null" || v == "~" || v == "Null" || v == "NULL"; }

// Whole-string number (no trailing garbage). YAML's .nan / .inf are not numbers for this renderer.
bool strictNumber(const std::string& v, double& out) {
    const std::string t = trim(v);
    if (t.empty()) return false;
    char* end = nullptr;
    out = std::strtod(t.c_str(), &end);
    return end == t.c_str() + t.size() && std::isfinite(out);
}

}  // namespace

bool Profile::load(const std::string& path, std::string& err) {
    std::ifstream f(path);
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    std::stringstream ss;
    ss << f.rdbuf();
    return loadFromString(ss.str(), err);
}

bool Profile::loadFromString(const std::string& text, std::string& err) {
    struct Level {
        int indent;
        std::string prefix;
    };
    std::vector<Level> stack;
    std::istringstream in(text);
    std::string raw;
    int line_no = 0;
    while (std::getline(in, raw)) {
        ++line_no;
        std::string line = stripComment(raw);
        if (trim(line).empty()) continue;
        if (line.find('\t') != std::string::npos && line.find_first_not_of(" \t") > line.find('\t')) {
            err = "line " + std::to_string(line_no) + ": tabs are not allowed for indentation";
            return false;
        }
        const int indent = static_cast<int>(line.find_first_not_of(' '));
        const std::string body = trim(line);
        if (body[0] == '-') {
            err = "line " + std::to_string(line_no) + ": block lists are not supported (use [a, b, c])";
            return false;
        }
        const size_t colon = body.find(':');
        if (colon == std::string::npos) {
            err = "line " + std::to_string(line_no) + ": expected 'key: value'";
            return false;
        }
        const std::string key = unquote(trim(body.substr(0, colon)));
        const std::string value = trim(body.substr(colon + 1));
        while (!stack.empty() && stack.back().indent >= indent) stack.pop_back();
        const std::string full = (stack.empty() ? "" : stack.back().prefix + ".") + key;
        if (value.empty()) {
            stack.push_back({indent, full});   // a nested map follows
        } else {
            kv_[full] = unquote(value);
        }
    }
    return true;
}

bool Profile::has(const std::string& key) const {
    auto it = kv_.find(key);
    return it != kv_.end() && !isNull(it->second);
}

std::string Profile::str(const std::string& key, const std::string& def) const {
    auto it = kv_.find(key);
    // an explicitly empty string ("") is a valid value for str(): it is stored as "" after unquote
    if (it == kv_.end() || it->second == "null" || it->second == "~") return def;
    return it->second;
}

void Profile::bad(const std::string& key, const char* expected) const {
    if (reported_[key]) return;
    reported_[key] = true;
    ++malformed_;
    fprintf(stderr, "error: setting %s = '%s' is not %s\n", key.c_str(), kv_.at(key).c_str(), expected);
}

std::vector<std::string> Profile::keys() const {
    std::vector<std::string> out;
    for (const auto& kv : kv_) out.push_back(kv.first);
    return out;
}

double Profile::num(const std::string& key, double def) const {
    if (!has(key)) return def;
    double d = 0;
    if (!strictNumber(kv_.at(key), d)) {
        bad(key, "a finite number");
        return def;
    }
    return d;
}

bool Profile::boolean(const std::string& key, bool def) const {
    if (!has(key)) return def;
    const std::string& v = kv_.at(key);
    if (v == "true" || v == "True" || v == "yes" || v == "on" || v == "1") return true;
    if (v == "false" || v == "False" || v == "no" || v == "off" || v == "0") return false;
    bad(key, "a boolean (true / false)");
    return def;
}

std::vector<double> Profile::list(const std::string& key) const {
    std::vector<double> out;
    if (!has(key)) return out;
    std::string v = kv_.at(key);
    if (v.size() >= 2 && v.front() == '[' && v.back() == ']') v = v.substr(1, v.size() - 2);
    std::istringstream in(v);
    std::string item;
    while (std::getline(in, item, ',')) {
        double d = 0;
        if (!strictNumber(item, d)) {
            bad(key, "a list of finite numbers like [a, b, c]");
            return {};
        }
        out.push_back(d);
    }
    return out;
}

}  // namespace gsw
