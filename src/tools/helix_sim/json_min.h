/**
 * @file json_min.h
 * @brief Minimal JSON reader for the HELIX simulator (no external dependency).
 * @author Anonymous Authors
 * @date 2026
 *
 * Reads the ScanNet annotation files (<scan>.aggregation.json and
 * <scan>_vh_clean_2.0.010000.segs.json). Full JSON value grammar, UTF-8
 * passed through, \uXXXX escapes decoded to UTF-8. Arrays that hold only
 * numbers are stored compactly (segIndices has one entry per mesh vertex).
 * Object members keep their file order, so nothing depends on a hash order.
 */

#ifndef HESFM_HELIX_SIM_JSON_MIN_H
#define HESFM_HELIX_SIM_JSON_MIN_H

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace helix_sim {

struct JsonValue {
    enum class Type { Null, Bool, Number, String, Array, Object };

    Type type = Type::Null;
    bool boolean = false;
    double number = 0.0;
    std::string string;

    /// Array elements. A numbers-only array is stored in `numbers` instead
    /// and `elements` stays empty; use size() / at() / numberAt() for both.
    std::vector<JsonValue> elements;
    std::vector<double> numbers;

    /// Object members in file order.
    std::vector<std::pair<std::string, JsonValue>> members;

    bool isNull() const { return type == Type::Null; }
    bool isNumber() const { return type == Type::Number; }
    bool isString() const { return type == Type::String; }
    bool isArray() const { return type == Type::Array; }
    bool isObject() const { return type == Type::Object; }

    /// Number of array elements (0 for a non-array).
    std::size_t size() const;

    /// True when the array holds only numbers (also true for an empty array).
    bool isNumberArray() const { return type == Type::Array && elements.empty(); }

    /// i-th array element as a number; `fallback` if it is not a number.
    double numberAt(std::size_t i, double fallback = 0.0) const;

    /// i-th array element of a mixed array, nullptr for a numbers-only array.
    const JsonValue* at(std::size_t i) const;

    /// First member named `key`, nullptr if absent or not an object.
    const JsonValue* find(const std::string& key) const;
};

/// Parse a complete JSON document. Returns false and fills `error`
/// (with a byte offset) on malformed input or trailing garbage.
bool parseJson(const std::string& text, JsonValue& out, std::string* error = nullptr);

/// Read a whole file and parse it.
bool parseJsonFile(const std::string& path, JsonValue& out, std::string* error = nullptr);

}  // namespace helix_sim

#endif  // HESFM_HELIX_SIM_JSON_MIN_H
