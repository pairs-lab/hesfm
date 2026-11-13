/**
 * @file json_min.cpp
 * @brief Minimal recursive-descent JSON reader (see json_min.h).
 * @author Anonymous Authors
 * @date 2026
 */

#include "helix_sim/json_min.h"

#include <cstdlib>
#include <fstream>
#include <sstream>

namespace helix_sim {

std::size_t JsonValue::size() const {
    if (type != Type::Array) {
        return 0;
    }
    return elements.empty() ? numbers.size() : elements.size();
}

double JsonValue::numberAt(std::size_t i, double fallback) const {
    if (type != Type::Array) {
        return fallback;
    }
    if (elements.empty()) {
        return i < numbers.size() ? numbers[i] : fallback;
    }
    if (i < elements.size() && elements[i].type == Type::Number) {
        return elements[i].number;
    }
    return fallback;
}

const JsonValue* JsonValue::at(std::size_t i) const {
    if (type != Type::Array || i >= elements.size()) {
        return nullptr;
    }
    return &elements[i];
}

const JsonValue* JsonValue::find(const std::string& key) const {
    if (type != Type::Object) {
        return nullptr;
    }
    for (const auto& m : members) {
        if (m.first == key) {
            return &m.second;
        }
    }
    return nullptr;
}

namespace {

constexpr int kMaxDepth = 256;

class Parser {
public:
    Parser(const std::string& text) : s_(text) {}

    bool parseDocument(JsonValue& out) {
        skipWhitespace();
        if (!parseValue(out, 0)) {
            return false;
        }
        skipWhitespace();
        if (pos_ != s_.size()) {
            return fail("trailing characters after the JSON value");
        }
        return true;
    }

    std::string error() const {
        std::ostringstream os;
        os << message_ << " at byte " << error_pos_;
        return os.str();
    }

private:
    bool fail(const char* message) {
        if (message_.empty()) {
            message_ = message;
            error_pos_ = pos_;
        }
        return false;
    }

    void skipWhitespace() {
        while (pos_ < s_.size()) {
            const char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool consumeLiteral(const char* literal) {
        std::size_t n = 0;
        while (literal[n] != '\0') {
            ++n;
        }
        if (s_.compare(pos_, n, literal) != 0) {
            return fail("invalid literal");
        }
        pos_ += n;
        return true;
    }

    bool parseValue(JsonValue& out, int depth) {
        if (depth > kMaxDepth) {
            return fail("nesting too deep");
        }
        if (pos_ >= s_.size()) {
            return fail("unexpected end of input");
        }
        const char c = s_[pos_];
        switch (c) {
            case '{':
                return parseObject(out, depth);
            case '[':
                return parseArray(out, depth);
            case '"':
                out.type = JsonValue::Type::String;
                return parseString(out.string);
            case 't':
                out.type = JsonValue::Type::Bool;
                out.boolean = true;
                return consumeLiteral("true");
            case 'f':
                out.type = JsonValue::Type::Bool;
                out.boolean = false;
                return consumeLiteral("false");
            case 'n':
                out.type = JsonValue::Type::Null;
                return consumeLiteral("null");
            default:
                out.type = JsonValue::Type::Number;
                return parseNumber(out.number);
        }
    }

    bool parseNumber(double& out) {
        const std::size_t start = pos_;
        std::size_t p = pos_;
        if (p < s_.size() && s_[p] == '-') {
            ++p;
        }
        const std::size_t int_start = p;
        while (p < s_.size() && s_[p] >= '0' && s_[p] <= '9') {
            ++p;
        }
        if (p == int_start) {
            return fail("invalid value");
        }
        if (p < s_.size() && s_[p] == '.') {
            ++p;
            const std::size_t frac_start = p;
            while (p < s_.size() && s_[p] >= '0' && s_[p] <= '9') {
                ++p;
            }
            if (p == frac_start) {
                return fail("invalid number");
            }
        }
        if (p < s_.size() && (s_[p] == 'e' || s_[p] == 'E')) {
            ++p;
            if (p < s_.size() && (s_[p] == '+' || s_[p] == '-')) {
                ++p;
            }
            const std::size_t exp_start = p;
            while (p < s_.size() && s_[p] >= '0' && s_[p] <= '9') {
                ++p;
            }
            if (p == exp_start) {
                return fail("invalid number");
            }
        }
        // strtod stops at the first character that is not part of the number;
        // the token is always followed by ',', ']', '}', whitespace or the
        // terminating NUL of the std::string buffer.
        out = std::strtod(s_.c_str() + start, nullptr);
        pos_ = p;
        return true;
    }

    static void appendUtf8(std::string& out, unsigned cp) {
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    bool parseHex4(unsigned& out) {
        if (pos_ + 4 > s_.size()) {
            return fail("truncated \\u escape");
        }
        out = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = s_[pos_ + i];
            unsigned d;
            if (c >= '0' && c <= '9') {
                d = static_cast<unsigned>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                d = static_cast<unsigned>(c - 'a') + 10U;
            } else if (c >= 'A' && c <= 'F') {
                d = static_cast<unsigned>(c - 'A') + 10U;
            } else {
                return fail("invalid \\u escape");
            }
            out = (out << 4) | d;
        }
        pos_ += 4;
        return true;
    }

    bool parseString(std::string& out) {
        out.clear();
        ++pos_;  // opening quote
        while (true) {
            if (pos_ >= s_.size()) {
                return fail("unterminated string");
            }
            const char c = s_[pos_++];
            if (c == '"') {
                return true;
            }
            if (static_cast<unsigned char>(c) < 0x20) {
                --pos_;
                return fail("control character in string");
            }
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (pos_ >= s_.size()) {
                return fail("unterminated escape");
            }
            const char e = s_[pos_++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    unsigned cp = 0;
                    if (!parseHex4(cp)) {
                        return false;
                    }
                    if (cp >= 0xD800 && cp <= 0xDBFF && pos_ + 1 < s_.size() &&
                        s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                        pos_ += 2;
                        unsigned low = 0;
                        if (!parseHex4(low)) {
                            return false;
                        }
                        if (low < 0xDC00 || low > 0xDFFF) {
                            return fail("invalid surrogate pair");
                        }
                        cp = 0x10000U + ((cp - 0xD800U) << 10) + (low - 0xDC00U);
                    }
                    appendUtf8(out, cp);
                    break;
                }
                default:
                    --pos_;
                    return fail("invalid escape");
            }
        }
    }

    bool parseArray(JsonValue& out, int depth) {
        out.type = JsonValue::Type::Array;
        ++pos_;  // '['
        skipWhitespace();
        if (pos_ < s_.size() && s_[pos_] == ']') {
            ++pos_;
            return true;
        }
        while (true) {
            skipWhitespace();
            JsonValue v;
            if (!parseValue(v, depth + 1)) {
                return false;
            }
            if (v.type == JsonValue::Type::Number && out.elements.empty()) {
                out.numbers.push_back(v.number);
            } else {
                if (!out.numbers.empty()) {
                    // Mixed array: move the numeric prefix into `elements`.
                    out.elements.reserve(out.numbers.size() + 1);
                    for (double n : out.numbers) {
                        JsonValue nv;
                        nv.type = JsonValue::Type::Number;
                        nv.number = n;
                        out.elements.push_back(std::move(nv));
                    }
                    out.numbers.clear();
                }
                out.elements.push_back(std::move(v));
            }
            skipWhitespace();
            if (pos_ >= s_.size()) {
                return fail("unterminated array");
            }
            if (s_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (s_[pos_] == ']') {
                ++pos_;
                return true;
            }
            return fail("expected ',' or ']'");
        }
    }

    bool parseObject(JsonValue& out, int depth) {
        out.type = JsonValue::Type::Object;
        ++pos_;  // '{'
        skipWhitespace();
        if (pos_ < s_.size() && s_[pos_] == '}') {
            ++pos_;
            return true;
        }
        while (true) {
            skipWhitespace();
            if (pos_ >= s_.size() || s_[pos_] != '"') {
                return fail("expected a member name");
            }
            std::string key;
            if (!parseString(key)) {
                return false;
            }
            skipWhitespace();
            if (pos_ >= s_.size() || s_[pos_] != ':') {
                return fail("expected ':'");
            }
            ++pos_;
            skipWhitespace();
            JsonValue v;
            if (!parseValue(v, depth + 1)) {
                return false;
            }
            out.members.emplace_back(std::move(key), std::move(v));
            skipWhitespace();
            if (pos_ >= s_.size()) {
                return fail("unterminated object");
            }
            if (s_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (s_[pos_] == '}') {
                ++pos_;
                return true;
            }
            return fail("expected ',' or '}'");
        }
    }

    const std::string& s_;
    std::size_t pos_ = 0;
    std::string message_;
    std::size_t error_pos_ = 0;
};

}  // namespace

bool parseJson(const std::string& text, JsonValue& out, std::string* error) {
    out = JsonValue();
    Parser parser(text);
    if (!parser.parseDocument(out)) {
        if (error != nullptr) {
            *error = "JSON: " + parser.error();
        }
        return false;
    }
    return true;
}

bool parseJsonFile(const std::string& path, JsonValue& out, std::string* error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        if (error != nullptr) {
            *error = "cannot open " + path;
        }
        return false;
    }
    std::ostringstream buffer;
    buffer << in.rdbuf();
    const std::string text = buffer.str();
    std::string local;
    if (!parseJson(text, out, &local)) {
        if (error != nullptr) {
            *error = path + ": " + local;
        }
        return false;
    }
    return true;
}

}  // namespace helix_sim
