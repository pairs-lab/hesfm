/**
 * @file hesfm_benchmark.cpp
 * @brief Offline benchmark runner: drives the HESFM core pipeline on
 *        precomputed semantic LiDAR frames (.hbf) and computes the paper's
 *        mapping metrics (per-class IoU, mIoU, Acc, ECE, Brier, AUPRC of
 *        misclassification vs. vacuity / conflict).
 * @author Anonymous Authors
 * @date 2026
 *
 * No ROS master is needed: the tool links hesfm_core (which only uses the
 * ROS_* logging macros) and reads/writes plain files.
 *
 * Input contract (written by scripts/benchmark/rellis_precompute.py or
 * scripts/benchmark/make_synthetic_frames.py):
 *
 *   <frames_dir>/index.json   {"sequence","lidar","num_classes","class_names",
 *                              "checkpoint","world_frame",
 *                              "frames":[{"file","index","n"[,"role"]},...]}
 *                             in playback order; optional "role" =
 *                             "input" | "query" | "both" (default both)
 *   <frames_dir>/NNNNNN.hbf   little-endian, no padding:
 *       char[4]  magic "HBF1"
 *       uint32   N, uint32 C, uint32 frame_index
 *       float64  timestamp
 *       float32  origin[3]          sensor origin, WORLD frame
 *       float32  xyz[N][3]          points, WORLD frame
 *       float32  alpha[N][C]        Dirichlet concentration (alpha >= 1). All 1 = no
 *                                   network output, the point adds to the weight of
 *                                   a cell but never to its label
 *       uint8    gt[N]              ground-truth class id, 255 = ignore
 *       uint8    rgb[N][3]
 *
 * World frame: both sides use the frame of the FIRST pose of the sequence.
 * The runner does NOT re-centre: it sets MapConfig::origin_{x,y,z} and
 * size_{x,y,z} to the bounding box of the frames it is about to insert
 * (points + sensor origins + query points) plus --margin, because
 * SemanticMap has hard bounds (MapConfig::isInBounds) and an out-of-bounds
 * query is reported as unobserved.
 *
 * Protocol knobs (CLI overrides the `benchmark:` block of the YAML, which
 * overrides the built-in default):
 *   - map lifetime: fresh map per bin of --bin-size input frames
 *     (reset_map_per_bin=true, the simple protocol) or ONE map accumulated
 *     over the whole playback and evaluated once at the end (--accumulate,
 *     the E2-BKI/EBS protocol where bins only chunk the insertion);
 *   - input stride: every k-th playback frame is inserted, ALL frames are
 *     evaluated (E2-BKI: 20 % availability, all annotated frames queried);
 *   - uncertainty gate: drop the top p % most uncertain primitives per
 *     update (E2-BKI's dynamic percentile threshold);
 *   - query set: raw labelled points (query_voxel=0) or label-consistent
 *     voxels of size query_voxel built from all query frames (E2-BKI).
 */

#include "hesfm/hesfm.h"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <map>
#include <unordered_map>
#include <vector>

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// =============================================================================
// Minimal JSON value + parser (enough for index.json; no external dependency)
// =============================================================================

struct Json {
    enum Type { Null, Bool, Number, String, Array, Object };
    Type type = Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<Json> arr;
    std::vector<std::pair<std::string, Json>> obj;

    const Json* get(const std::string& key) const {
        if (type != Object) return nullptr;
        for (const auto& kv : obj) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }
    std::string asString(const std::string& def = "") const { return type == String ? str : def; }
    double asNumber(double def = 0.0) const { return type == Number ? num : def; }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& text) : s_(text), i_(0) {}

    bool parse(Json& out, std::string& err) {
        try {
            skipWs();
            out = parseValue();
            skipWs();
            if (i_ != s_.size()) throw std::runtime_error("trailing characters");
            return true;
        } catch (const std::exception& e) {
            err = std::string(e.what()) + " at offset " + std::to_string(i_);
            return false;
        }
    }

private:
    const std::string& s_;
    size_t i_;

    void skipWs() {
        while (i_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[i_]))) ++i_;
    }
    char peek() const { return i_ < s_.size() ? s_[i_] : '\0'; }
    void expect(char c) {
        if (peek() != c) throw std::runtime_error(std::string("expected '") + c + "'");
        ++i_;
    }
    bool consume(const char* lit) {
        size_t n = std::strlen(lit);
        if (s_.compare(i_, n, lit) == 0) { i_ += n; return true; }
        return false;
    }

    Json parseValue() {
        Json v;
        char c = peek();
        if (c == '{') { parseObject(v); }
        else if (c == '[') { parseArray(v); }
        else if (c == '"') { v.type = Json::String; v.str = parseString(); }
        else if (consume("true")) { v.type = Json::Bool; v.b = true; }
        else if (consume("false")) { v.type = Json::Bool; v.b = false; }
        else if (consume("null")) { v.type = Json::Null; }
        else { v.type = Json::Number; v.num = parseNumber(); }
        return v;
    }

    double parseNumber() {
        const char* begin = s_.c_str() + i_;
        char* end = nullptr;
        double d = std::strtod(begin, &end);
        if (end == begin) throw std::runtime_error("bad number");
        i_ += static_cast<size_t>(end - begin);
        return d;
    }

    std::string parseString() {
        expect('"');
        std::string out;
        while (true) {
            if (i_ >= s_.size()) throw std::runtime_error("unterminated string");
            char c = s_[i_++];
            if (c == '"') break;
            if (c == '\\') {
                if (i_ >= s_.size()) throw std::runtime_error("bad escape");
                char e = s_[i_++];
                switch (e) {
                    case '"': out += '"'; break;
                    case '\\': out += '\\'; break;
                    case '/': out += '/'; break;
                    case 'b': out += '\b'; break;
                    case 'f': out += '\f'; break;
                    case 'n': out += '\n'; break;
                    case 'r': out += '\r'; break;
                    case 't': out += '\t'; break;
                    case 'u': {
                        if (i_ + 4 > s_.size()) throw std::runtime_error("bad \\u escape");
                        unsigned code = std::stoul(s_.substr(i_, 4), nullptr, 16);
                        i_ += 4;
                        if (code < 0x80) out += static_cast<char>(code);
                        else if (code < 0x800) {
                            out += static_cast<char>(0xC0 | (code >> 6));
                            out += static_cast<char>(0x80 | (code & 0x3F));
                        } else {
                            out += static_cast<char>(0xE0 | (code >> 12));
                            out += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
                            out += static_cast<char>(0x80 | (code & 0x3F));
                        }
                        break;
                    }
                    default: throw std::runtime_error("bad escape");
                }
            } else {
                out += c;
            }
        }
        return out;
    }

    void parseArray(Json& v) {
        v.type = Json::Array;
        expect('[');
        skipWs();
        if (peek() == ']') { ++i_; return; }
        while (true) {
            skipWs();
            v.arr.push_back(parseValue());
            skipWs();
            if (peek() == ',') { ++i_; continue; }
            expect(']');
            return;
        }
    }

    void parseObject(Json& v) {
        v.type = Json::Object;
        expect('{');
        skipWs();
        if (peek() == '}') { ++i_; return; }
        while (true) {
            skipWs();
            std::string key = parseString();
            skipWs();
            expect(':');
            skipWs();
            v.obj.emplace_back(key, parseValue());
            skipWs();
            if (peek() == ',') { ++i_; continue; }
            expect('}');
            return;
        }
    }
};

// JSON writer helpers -----------------------------------------------------------

std::string jsonNum(double d) {
    if (!std::isfinite(d)) return "null";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.6g", d);
    return buf;
}
std::string jsonInt(long long v) { return std::to_string(v); }
std::string jsonBool(bool b) { return b ? "true" : "false"; }
std::string jsonStr(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\t': out += "\\t"; break;
            case '\r': out += "\\r"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += c;
                }
        }
    }
    return out + "\"";
}
/// Re-serialise a parsed Json value (used to copy the frames' index.json
/// provenance verbatim into the results file, so a table can be traced back to
/// the checkpoint, scale, extrinsic convention and GT source that produced it
/// even after the frames directory is gone).
std::string jsonValue(const Json& v) {
    switch (v.type) {
        case Json::Null:   return "null";
        case Json::Bool:   return v.b ? "true" : "false";
        case Json::Number: return jsonNum(v.num);
        case Json::String: return jsonStr(v.str);
        case Json::Array: {
            std::string out = "[";
            for (size_t i = 0; i < v.arr.size(); ++i) { if (i) out += ", "; out += jsonValue(v.arr[i]); }
            return out + "]";
        }
        case Json::Object: {
            std::string out = "{";
            for (size_t i = 0; i < v.obj.size(); ++i) {
                if (i) out += ", ";
                out += jsonStr(v.obj[i].first) + ": " + jsonValue(v.obj[i].second);
            }
            return out + "}";
        }
    }
    return "null";
}

/// Last two components of a path ("checkpoints/segformer_b2_rellis7/best.pth"
/// -> "segformer_b2_rellis7/best.pth"), the identifier index.json records.
std::string checkpointTag(const std::string& path) {
    std::string p = path;
    while (p.size() > 1 && p.back() == '/') p.pop_back();
    size_t last = p.find_last_of('/');
    if (last == std::string::npos) return p;
    size_t prev = p.find_last_of('/', last - 1);
    return prev == std::string::npos ? p : p.substr(prev + 1);
}

template <typename T, typename F>
std::string jsonList(const std::vector<T>& v, F fmt) {
    std::string out = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) out += ", ";
        out += fmt(v[i]);
    }
    return out + "]";
}

// =============================================================================
// .hbf frame reader
// =============================================================================

struct Frame {
    uint32_t index = 0;
    uint32_t n = 0;
    uint32_t c = 0;
    double timestamp = 0.0;
    std::array<float, 3> origin{{0.f, 0.f, 0.f}};
    std::vector<float> xyz;      // n*3
    std::vector<float> alpha;    // n*c
    std::vector<uint8_t> gt;     // n
    std::vector<uint8_t> rgb;    // n*3
};

template <typename T>
bool readRaw(std::ifstream& in, T* dst, size_t count) {
    in.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(sizeof(T) * count));
    return static_cast<size_t>(in.gcount()) == sizeof(T) * count;
}

bool readHBF(const std::string& path, Frame& f, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { err = "cannot open " + path; return false; }
    char magic[4];
    if (!readRaw(in, magic, 4) || std::memcmp(magic, "HBF1", 4) != 0) {
        err = "bad magic in " + path;
        return false;
    }
    if (!readRaw(in, &f.n, 1) || !readRaw(in, &f.c, 1) || !readRaw(in, &f.index, 1) ||
        !readRaw(in, &f.timestamp, 1) || !readRaw(in, f.origin.data(), 3)) {
        err = "truncated header in " + path;
        return false;
    }
    if (f.c == 0 || f.c > 1024) { err = "implausible class count in " + path; return false; }
    // Validate N against the file size BEFORE allocating: a corrupt or
    // half-copied header (the writer is atomic, a manual copy is not) would
    // otherwise ask for gigabytes and die in bad_alloc instead of reporting a
    // truncated file. Body layout = N * (12 + 4C + 1 + 3), exactly the check
    // scripts/benchmark/frame_format.py:read_frame performs.
    const std::streamoff header_end = in.tellg();
    in.seekg(0, std::ios::end);
    const std::streamoff file_end = in.tellg();
    in.seekg(header_end, std::ios::beg);
    if (!in || header_end < 0 || file_end < header_end) { err = "cannot size " + path; return false; }
    const uint64_t per_point = 12ull + 4ull * static_cast<uint64_t>(f.c) + 1ull + 3ull;
    const uint64_t want = static_cast<uint64_t>(f.n) * per_point;
    const uint64_t have = static_cast<uint64_t>(file_end - header_end);
    if (want != have) {
        err = "size mismatch in " + path + ": body " + std::to_string(have) + " B but N=" +
              std::to_string(f.n) + " C=" + std::to_string(f.c) + " needs " + std::to_string(want) + " B";
        return false;
    }
    const size_t n = f.n;
    f.xyz.resize(n * 3);
    f.alpha.resize(n * static_cast<size_t>(f.c));
    f.gt.resize(n);
    f.rgb.resize(n * 3);
    if (!readRaw(in, f.xyz.data(), n * 3) ||
        !readRaw(in, f.alpha.data(), n * static_cast<size_t>(f.c)) ||
        !readRaw(in, f.gt.data(), n) ||
        !readRaw(in, f.rgb.data(), n * 3)) {
        err = "truncated payload in " + path;
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Optional core fields.  The kernel/primitive work adds
// PrimitiveConfig::random_seed (deterministic K-Means++) and
// PrimitiveConfig::split_on_conflict (the real conflict-driven split that the
// NO_SPLIT ablation is named after).  These detectors let the benchmark build
// against a core with or without them and say so at runtime instead of
// silently ignoring the flag.
// Both fields are present in include/hesfm/config.h as of this writing; the
// detectors stay so that this tool still builds against an older core and
// turns a missing field into an explicit error instead of a flag that is
// accepted and then ignored.
// ---------------------------------------------------------------------------
template <typename T>
auto trySetRandomSeed(T& p, int seed, int) -> decltype(p.random_seed = seed, true) {
    p.random_seed = seed;
    return true;
}
template <typename T>
bool trySetRandomSeed(T&, int, long) { return false; }

template <typename T>
auto trySetSplitOnConflict(T& p, bool v, int) -> decltype(p.split_on_conflict = v, true) {
    p.split_on_conflict = v;
    return true;
}
template <typename T>
bool trySetSplitOnConflict(T&, bool, long) { return false; }

template <typename T>
auto trySetClassPartitioned(T& p, bool v, int) -> decltype(p.class_partitioned = v, true) {
    p.class_partitioned = v;
    return true;
}
template <typename T>
bool trySetClassPartitioned(T&, bool, long) { return false; }

template <typename T>
auto trySetMaxSplitDepth(T& p, int v, int) -> decltype(p.max_split_depth = v, true) {
    p.max_split_depth = v;
    return true;
}
template <typename T>
bool trySetMaxSplitDepth(T&, int, long) { return false; }

/// Read back an optional core field for the results JSON ("unset" when this
/// build has no such field).
template <typename T>
auto splitOnConflictOf(const T& p, int) -> decltype(std::string(p.split_on_conflict ? "true" : "false")) {
    return p.split_on_conflict ? "true" : "false";
}
template <typename T>
std::string splitOnConflictOf(const T&, long) { return "null"; }

template <typename T>
auto classPartitionedOf(const T& p, int) -> decltype(std::string(p.class_partitioned ? "true" : "false")) {
    return p.class_partitioned ? "true" : "false";
}
template <typename T>
std::string classPartitionedOf(const T&, long) { return "null"; }

inline bool finite3(const float* p) {
    return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
}

// =============================================================================
// CLI
// =============================================================================

struct Options {
    std::string frames_dir;
    std::string config_path;
    std::string out_path;
    std::string gt_source;      // --gt-source: reference the frames must carry, instead of the YAML's
    std::string dump_prims;     // --dump-primitives: primitives and points of one frame (figures)
    int dump_prims_frame = -1;  // --dump-primitives-frame: source frame index to dump
    std::string dump_dir;
    std::string print_frame;        // debug: dump one .hbf and exit
    std::string serve;              // --serve: bounds of a map that stays alive and answers commands
    int bin_size = -1;              // -1: YAML benchmark.bin_frames, else 30
    int reset_per_bin = -1;         // -1: YAML benchmark.reset_map_per_bin, else true
    int input_stride = -1;          // -1: YAML benchmark.input_frame_stride, else 1
    int input_offset = -1;          // -1: YAML benchmark.input_frame_offset, else 0
    double drop_top_pct = -1.0;     // -1: YAML benchmark.drop_top_uncertain_pct, else 0
    double prior_tau = 0.0;         // diagnostic prior-balanced readout; 0 = plain argmax
    double query_voxel = -1.0;      // -1: YAML benchmark.query_voxel, else 0 (raw points)
    int query_consistent = -1;      // -1: YAML benchmark.query_consistent_only, else true
    int class_partitioned = -1;     // -1: YAML benchmark.class_partitioned_clustering, else false
    int ignore_unobserved = -1;     // -1: YAML benchmark.unobserved_query, else false
    int max_frames = -1;
    int max_bins = -1;
    int seed = -1;                  // -1: leave the core's default (random_device)
    double margin = 2.0;
    bool quiet = false;
    std::vector<std::pair<std::string, std::string>> overrides;
};

void printUsage() {
    std::cerr <<
        "Usage: hesfm_benchmark --frames <dir> --config <yaml> [options]\n"
        "  --frames <dir>            directory with index.json + *.hbf (required)\n"
        "  --config <yaml>           HESFM config (HESFMConfig::loadFromYAML schema; its optional\n"
        "                            `benchmark:` block supplies the protocol defaults below)\n"
        "  --out <json>              results JSON (default: <frames>/benchmark_results.json)\n"
        "  --gt-source NAME          reference the frames carry, e.g. lidar_label for the 3D annotation\n"
        "                            of RELLIS-3D (default YAML gt_source; other frames are refused)\n"
        "  --bin-size N              input frames per bin (default: YAML bin_frames, else 30; 0 = one bin)\n"
        "  --reset-per-bin | --accumulate\n"
        "                            fresh map per bin (default) or one map over the whole run,\n"
        "                            evaluated once at the end (E2-BKI/EBS protocol)\n"
        "  --input-stride K          insert every K-th playback frame, evaluate all (default YAML, else 1)\n"
        "  --input-offset O          first inserted frame position (default YAML, else 0)\n"
        "  --prior-adjust TAU        diagnostic: argmax of log_odds - TAU*log(input class freq);\n"
        "                            0 = plain argmax (default). A protocol deviation when nonzero.\n"
        "  --drop-top-uncertain-pct P\n"
        "                            per update drop the P (0..1) most uncertain primitives, or points with\n"
        "                            map.evidence=points (default YAML, else 0)\n"
        "  --query-voxel V           evaluate label-consistent V-metre voxels of the query frames\n"
        "                            instead of raw points (default YAML, else 0 = raw points)\n"
        "  --query-all-voxels        keep mixed-label voxels too (first label wins)\n"
        "  --class-partitioned | --spatial-clustering\n"
        "                            run K-means per predicted class with a proportional primitive\n"
        "                            budget (E2-BKI style) instead of one spatial K-means per frame\n"
        "  --eval-ignore-unobserved | --eval-count-unobserved\n"
        "                            primary metrics skip / count GT queries with no map cell\n"
        "                            (default YAML unobserved_query, else count as misclassified)\n"
        "  --max-frames N            use only the first N playback frames\n"
        "  --max-bins N              stop after N bins\n"
        "  --seed N                  deterministic clustering: PrimitiveConfig::random_seed = N\n"
        "                            (fails if this build of hesfm_core has no random_seed)\n"
        "  --margin M                map-bounds margin around the bounding box, metres (default 2.0)\n"
        "  --set section.key=value   config override applied after loadFromYAML (repeatable)\n"
        "  --dump-map <dir>          write cell CSVs (x,y,z,label,conf,vacuity,conflict,\n"
        "                            f_trav,f_obs,nav_cost,weight, the conflict by source\n"
        "                            point,space,time, the surface shape and measured or filled)\n"
        "  --dump-primitives <csv> --dump-primitives-frame N\n"
        "                            write the primitives and points of source frame N (figures)\n"
        "  --serve x0,y0,z0,x1,y1,z1 keep one empty map with these bounds alive and answer the commands on stdin, for a\n"
        "                            robot that drives with its map (drive_eval.py). --frames gives only the classes\n"
        "  --print-frame <file.hbf>  debug: print the header, per-point sample and checksums of one frame, then exit\n"
        "  --quiet                   only print the summary table\n"
        "  --help\n"
        "Overridable keys: uncertainty.{fusion_mode,w_semantic,w_spatial,w_observation,\n"
        "  w_temporal,spatial_radius,min_neighbors,coherence_sigma,geo_range_sigma,\n"
        "  use_paper_geometric,temporal_resolution,max_density,\n"
        "  use_evidential,use_coherence,use_geometric,use_temporal,\n"
        "  evidential_coherence,evidential_temporal,geo_use_density,geo_use_incidence},\n"
        "  primitives.{target_primitives,\n"
        "  min_points_per_primitive,conflict_threshold,split_on_conflict,class_partitioned,\n"
        "  budget_voxel,max_extent,\n"
        "  max_split_depth,random_seed,regularization,kmeans_max_iter,\n"
        "  kmeans_tolerance,use_incremental_updates,incremental_max_distance,\n"
        "  full_rebuild_interval,uncertainty_weight_lambda}, kernel.{length_scale_min,\n"
        "  length_scale_max,uncertainty_threshold,uncertainty_onset,uncertainty_low,gamma,\n"
        "  use_fa_gating,use_paper_sparse_kernel,reachability_lambda,\n"
        "  length_scale_mode,max_support_radius,min_support_radius,support_core_sigma,\n"
        "  traversable_classes},\n"
        "  map.{resolution,max_cells,evidential_ema_decay,log_odds_min,log_odds_max,\n"
        "  evidence,fusion,dirichlet_prior,view_correlation,base_rate,\n"
        "  reach_min,reach_max,reach_slope,reach_dilution,one_hot,occupied_weight},\n"
        "  functional.{enable,environment,traversable_classes,obstacle_classes,lambda_u,lambda_delta,\n"
        "  risk_aversion},\n"
        "  sensor.{min_range,max_range}\n";
}

bool parseArgs(int argc, char** argv, Options& o) {
    auto need = [&](int& i, const char* name) -> const char* {
        if (i + 1 >= argc) { std::cerr << "missing value for " << name << "\n"; return nullptr; }
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        const char* v = nullptr;
        if (a == "--frames") { if (!(v = need(i, "--frames"))) return false; o.frames_dir = v; }
        else if (a == "--config") { if (!(v = need(i, "--config"))) return false; o.config_path = v; }
        else if (a == "--out") { if (!(v = need(i, "--out"))) return false; o.out_path = v; }
        else if (a == "--gt-source") { if (!(v = need(i, "--gt-source"))) return false; o.gt_source = v; }
        else if (a == "--dump-primitives") { if (!(v = need(i, "--dump-primitives"))) return false; o.dump_prims = v; }
        else if (a == "--dump-primitives-frame") { if (!(v = need(i, "--dump-primitives-frame"))) return false; o.dump_prims_frame = std::atoi(v); }
        else if (a == "--bin-size") { if (!(v = need(i, "--bin-size"))) return false; o.bin_size = std::atoi(v); }
        else if (a == "--reset-per-bin") { o.reset_per_bin = 1; }
        else if (a == "--accumulate") { o.reset_per_bin = 0; }
        else if (a == "--input-stride") { if (!(v = need(i, "--input-stride"))) return false; o.input_stride = std::atoi(v); }
        else if (a == "--input-offset") { if (!(v = need(i, "--input-offset"))) return false; o.input_offset = std::atoi(v); }
        else if (a == "--drop-top-uncertain-pct") { if (!(v = need(i, "--drop-top-uncertain-pct"))) return false; o.drop_top_pct = std::atof(v); }
        else if (a == "--prior-adjust") { if (!(v = need(i, "--prior-adjust"))) return false; o.prior_tau = std::atof(v); }
        else if (a == "--query-voxel") { if (!(v = need(i, "--query-voxel"))) return false; o.query_voxel = std::atof(v); }
        else if (a == "--query-all-voxels") { o.query_consistent = 0; }
        else if (a == "--class-partitioned") { o.class_partitioned = 1; }
        else if (a == "--spatial-clustering") { o.class_partitioned = 0; }
        else if (a == "--eval-ignore-unobserved") { o.ignore_unobserved = 1; }
        else if (a == "--eval-count-unobserved") { o.ignore_unobserved = 0; }
        else if (a == "--max-frames") { if (!(v = need(i, "--max-frames"))) return false; o.max_frames = std::atoi(v); }
        else if (a == "--max-bins") { if (!(v = need(i, "--max-bins"))) return false; o.max_bins = std::atoi(v); }
        else if (a == "--seed") { if (!(v = need(i, "--seed"))) return false; o.seed = std::atoi(v); }
        else if (a == "--margin") { if (!(v = need(i, "--margin"))) return false; o.margin = std::atof(v); }
        else if (a == "--dump-map") { if (!(v = need(i, "--dump-map"))) return false; o.dump_dir = v; }
        else if (a == "--set") {
            if (!(v = need(i, "--set"))) return false;
            std::string kv = v;
            size_t eq = kv.find('=');
            if (eq == std::string::npos) { std::cerr << "--set expects key=value: " << kv << "\n"; return false; }
            o.overrides.emplace_back(kv.substr(0, eq), kv.substr(eq + 1));
        }
        else if (a == "--serve") { if (!(v = need(i, "--serve"))) return false; o.serve = v; }
        else if (a == "--print-frame") { if (!(v = need(i, "--print-frame"))) return false; o.print_frame = v; }
        else if (a == "--quiet") { o.quiet = true; }
        else if (a == "--help" || a == "-h") { printUsage(); std::exit(0); }
        else { std::cerr << "unknown argument: " << a << "\n"; return false; }
    }
    if (!o.print_frame.empty()) return true;  // debug mode needs nothing else
    if (o.frames_dir.empty()) { std::cerr << "--frames is required\n"; return false; }
    if (o.out_path.empty()) o.out_path = o.frames_dir + "/benchmark_results.json";
    return true;
}

// =============================================================================
// Config overrides (--set section.key=value)
// =============================================================================

bool parseBool(const std::string& v, bool& out) {
    std::string s = v;
    std::transform(s.begin(), s.end(), s.begin(), ::tolower);
    if (s == "true" || s == "1" || s == "yes" || s == "on") { out = true; return true; }
    if (s == "false" || s == "0" || s == "no" || s == "off") { out = false; return true; }
    return false;
}

bool parseIntSet(const std::string& v, std::set<int>& out) {
    std::string s;
    for (char c : v) if (c != '[' && c != ']' && c != ' ') s += c;
    out.clear();
    if (s.empty()) return true;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        char* end = nullptr;
        long x = std::strtol(tok.c_str(), &end, 10);
        if (*end != '\0') return false;
        out.insert(static_cast<int>(x));
    }
    return true;
}

bool applyOverride(hesfm::HESFMConfig& cfg, const std::string& key,
                   const std::string& val, std::string& err) {
    using namespace hesfm;
    auto D = [&](double& f) { char* e; f = std::strtod(val.c_str(), &e); if (*e) { err = "bad number"; return false; } return true; };
    auto I = [&](int& f) { char* e; f = static_cast<int>(std::strtol(val.c_str(), &e, 10)); if (*e) { err = "bad int"; return false; } return true; };
    auto B = [&](bool& f) { if (!parseBool(val, f)) { err = "bad bool"; return false; } return true; };
    auto S = [&](std::set<int>& f) { if (!parseIntSet(val, f)) { err = "bad int list"; return false; } return true; };

    size_t dot = key.find('.');
    if (dot == std::string::npos) { err = "expected section.key"; return false; }
    std::string sec = key.substr(0, dot), k = key.substr(dot + 1);

    if (sec == "uncertainty") {
        auto& u = cfg.uncertainty;
        if (k == "fusion_mode") {
            std::string s = val; std::transform(s.begin(), s.end(), s.begin(), ::tolower);
            if (s == "dst") u.fusion_mode = FusionMode::DST;
            else if (s == "averaging" || s == "avg" || s == "linear" || s == "sum") u.fusion_mode = FusionMode::AVERAGING;
            else { err = "fusion_mode must be dst|averaging"; return false; }
            return true;
        }
        if (k == "w_semantic") return D(u.w_semantic);
        if (k == "w_spatial") return D(u.w_spatial);
        if (k == "w_observation") return D(u.w_observation);
        if (k == "w_temporal") return D(u.w_temporal);
        if (k == "spatial_radius") return D(u.spatial_radius);
        if (k == "min_neighbors") return I(u.min_neighbors);
        if (k == "coherence_sigma") return D(u.coherence_sigma);
        if (k == "geo_range_sigma") return D(u.geo_range_sigma);
        if (k == "use_paper_geometric") return B(u.use_paper_geometric);
        if (k == "use_evidential") return B(u.use_evidential);
        if (k == "use_coherence")  return B(u.use_coherence);
        if (k == "use_geometric")  return B(u.use_geometric);
        if (k == "use_temporal")   return B(u.use_temporal);
        if (k == "evidential_coherence") return B(u.evidential_coherence);
        if (k == "evidential_temporal")  return B(u.evidential_temporal);
        if (k == "geo_use_density")      return B(u.geo_use_density);
        if (k == "geo_use_incidence")    return B(u.geo_use_incidence);
        if (k == "temporal_resolution") return D(u.temporal_resolution);
        if (k == "temporal_window") return I(u.temporal_window);
        if (k == "sigma_range") return D(u.sigma_range);
        if (k == "sigma_density") return D(u.sigma_density);
        if (k == "sigma_angle") return D(u.sigma_angle);
        if (k == "max_density") return D(u.max_density);
    } else if (sec == "primitives" || sec == "primitive") {
        auto& p = cfg.primitive;
        if (k == "target_primitives") return I(p.target_primitives);
        if (k == "min_points_per_primitive") return I(p.min_points_per_primitive);
        if (k == "max_points_per_primitive") return I(p.max_points_per_primitive);
        if (k == "conflict_threshold") return D(p.conflict_threshold);
        if (k == "regularization") return D(p.regularization);
        if (k == "uncertainty_weight_lambda") return D(p.uncertainty_weight_lambda);
        if (k == "kmeans_max_iter") return I(p.kmeans_max_iter);
        if (k == "kmeans_tolerance") return D(p.kmeans_tolerance);
        if (k == "class_partitioned") {
            bool b;
            if (!parseBool(val, b)) { err = "bad bool"; return false; }
            if (!trySetClassPartitioned(p, b, 0)) {
                err = "primitives.class_partitioned is not in this build of hesfm_core";
                return false;
            }
            return true;
        }
        if (k == "max_split_depth") {
            int v2;
            if (!I(v2)) return false;
            if (!trySetMaxSplitDepth(p, v2, 0)) {
                err = "primitives.max_split_depth is not in this build of hesfm_core";
                return false;
            }
            return true;
        }
        if (k == "random_seed") {
            int v2;
            if (!I(v2)) return false;
            if (!trySetRandomSeed(p, v2, 0)) {
                err = "primitives.random_seed is not in this build of hesfm_core";
                return false;
            }
            return true;
        }
        if (k == "split_on_conflict") {
            bool b;
            if (!parseBool(val, b)) { err = "bad bool"; return false; }
            if (!trySetSplitOnConflict(p, b, 0)) {
                err = "primitives.split_on_conflict is not in this build of hesfm_core "
                      "(conflict-driven splitting has not landed yet)";
                return false;
            }
            return true;
        }
        if (k == "budget_voxel") return D(p.budget_voxel);
        if (k == "max_extent") return D(p.max_extent);
        if (k == "use_incremental_updates") return B(p.use_incremental_updates);
        if (k == "incremental_max_distance") return D(p.incremental_max_distance);
        if (k == "full_rebuild_interval") return I(p.full_rebuild_interval);
    } else if (sec == "kernel") {
        auto& kc = cfg.kernel;
        if (k == "length_scale_min") return D(kc.length_scale_min);
        if (k == "length_scale_max") return D(kc.length_scale_max);
        if (k == "max_support_radius") return D(kc.max_support_radius);
        if (k == "min_support_radius") return D(kc.min_support_radius);
        if (k == "support_core_sigma") return D(kc.support_core_sigma);
        if (k == "length_scale_mode") {
            std::string s = val; std::transform(s.begin(), s.end(), s.begin(), ::tolower);
            if (s == "adaptive") kc.length_scale_mode = LengthScaleMode::ADAPTIVE;
            else if (s == "fixed") kc.length_scale_mode = LengthScaleMode::FIXED;
            else if (s == "metric") kc.length_scale_mode = LengthScaleMode::METRIC;
            else { err = "length_scale_mode must be adaptive|fixed|metric"; return false; }
            return true;
        }
        if (k == "uncertainty_threshold") return D(kc.uncertainty_threshold);
        if (k == "uncertainty_low") return D(kc.uncertainty_low);
        if (k == "uncertainty_onset") return D(kc.uncertainty_onset);
        if (k == "gamma") return D(kc.gamma);
        if (k == "use_fa_gating") {
            // Refuse a combination that would silently run a DIFFERENT experiment.
            // gatedCovariance short-circuits on anisotropy_gate=="none" before it
            // ever reads use_fa_gating, so asking for the raw ellipsoid while the
            // gate is off returns an isotropic kernel instead, with no warning.
            // That cost 25 benchmark runs and nearly put four identical curves in a
            // figure labelled as four different methods.
            bool want = kc.use_fa_gating;
            if (!parseBool(val, want)) { err = "bad bool"; return false; }
            if (!want && (kc.anisotropy_gate == "none" || kc.force_isotropic)) {
                err = "use_fa_gating=false asks for the raw covariance ellipsoid, "
                      "but anisotropy_gate=none/force_isotropic=true already force "
                      "an isotropic kernel and take precedence. Set "
                      "kernel.anisotropy_gate=fa first if you want the ellipsoid.";
                return false;
            }
            kc.use_fa_gating = want;
            return true;
        }
        if (k == "force_isotropic") return B(kc.force_isotropic);
        if (k == "shape") {
            if (val != "gated" && val != "raw" && val != "sphere") {
                err = "kernel.shape must be gated|raw|sphere"; return false;
            }
            kc.shape = val; return true;
        }
        if (k == "anisotropy_gate") {
            if (val != "fa" && val != "planar" && val != "none") {
                err = "anisotropy_gate must be fa|planar|none"; return false;
            }
            kc.anisotropy_gate = val; return true;
        }
        if (k == "use_paper_sparse_kernel") return B(kc.use_paper_sparse_kernel);
        if (k == "reachability_lambda") return D(kc.reachability_lambda);
        if (k == "confidence_weight_beta") return D(kc.confidence_weight_beta);
        if (k == "entropy_weight_gamma") return D(kc.entropy_weight_gamma);
        if (k == "traversable_classes") return S(kc.traversable_classes);
    } else if (sec == "map") {
        auto& m = cfg.map;
        if (k == "resolution") return D(m.resolution);
        if (k == "evidential_ema_decay") return D(m.evidential_ema_decay);
        if (k == "log_odds_min") return D(m.log_odds_min);
        if (k == "log_odds_max") return D(m.log_odds_max);
        if (k == "evidence") {
            if (val != "points" && val != "primitives" && val != "both") {
                err = "map.evidence must be points|primitives|both"; return false;
            }
            m.evidence = val; return true;
        }
        if (k == "fusion") {
            if (val != "opinion" && val != "evidence" && val != "counts" && val != "log_odds") {
                err = "map.fusion must be opinion|evidence|counts|log_odds"; return false;
            }
            m.fusion = val; return true;
        }
        if (k == "dirichlet_prior") return D(m.dirichlet_prior);
        if (k == "view_correlation") return D(m.view_correlation);
        if (k == "base_rate") {
            if (val != "uniform" && val != "class" && val != "shape") { err = "map.base_rate must be uniform|class|shape"; return false; }
            m.base_rate = val; return true;
        }
        if (k == "reach_min") return D(m.reach_min);
        if (k == "reach_max") return D(m.reach_max);
        if (k == "reach_slope") return D(m.reach_slope);
        if (k == "reach_dilution") return D(m.reach_dilution);
        if (k == "one_hot") return B(m.one_hot);
        if (k == "occupied_weight") return D(m.occupied_weight);
        if (k == "max_cells") { int v; if (!I(v)) return false; m.max_cells = v > 0 ? static_cast<size_t>(v) : 0u; return true; }
    } else if (sec == "functional") {
        auto& f = cfg.functional;
        if (k == "enable") return B(f.enable);
        if (k == "environment") {
            std::string s = val; std::transform(s.begin(), s.end(), s.begin(), ::tolower);
            f.environment = (s == "outdoor" || s == "offroad" || s == "off-road") ? Environment::OUTDOOR : Environment::INDOOR;
            return true;
        }
        if (k == "traversable_classes") return S(f.traversable_classes);
        if (k == "obstacle_classes") return S(f.obstacle_classes);
        if (k == "lambda_u") return D(f.lambda_u);
        if (k == "lambda_delta") return D(f.lambda_delta);
        if (k == "risk_aversion") return D(f.risk_aversion);
    } else if (sec == "sensor") {
        auto& s = cfg.processing.sensor_model;
        if (k == "min_range") return D(s.min_range);
        if (k == "max_range") return D(s.max_range);
    }
    err = "unknown override key";
    return false;
}

// =============================================================================
// Metrics accumulation
// =============================================================================

constexpr int kEceBins = 15;
constexpr int kScoreBins = 4096;   // AUPRC score histogram (score in [0,1])

/// Histogram of a score in [0, 1] over positive and negative queries. Folds are pooled by adding
/// histograms, so every ranking metric is computed once, from the pooled counts.
struct ScoreHist {
    std::vector<long long> pos = std::vector<long long>(kScoreBins, 0);
    std::vector<long long> neg = std::vector<long long>(kScoreBins, 0);

    void add(double score, bool positive) {
        const double s = score >= 0.0 ? std::min(score, 1.0) : 0.0;
        const int b = std::min(static_cast<int>(s * kScoreBins), kScoreBins - 1);
        (positive ? pos : neg)[static_cast<size_t>(b)]++;
    }
    void merge(const ScoreHist& o) {
        for (size_t b = 0; b < pos.size(); ++b) { pos[b] += o.pos[b]; neg[b] += o.neg[b]; }
    }
    double positives() const { return static_cast<double>(std::accumulate(pos.begin(), pos.end(), 0LL)); }
    double negatives() const { return static_cast<double>(std::accumulate(neg.begin(), neg.end(), 0LL)); }

    /// Average precision, sum of (recall step) x precision: a constant score gets the positive rate.
    double ap() const {
        const double P = positives();
        if (P == 0.0) return kNaN;
        double tp = 0.0, fp = 0.0, area = 0.0;
        for (int b = kScoreBins - 1; b >= 0; --b) {
            const double p = static_cast<double>(pos[b]);
            tp += p; fp += static_cast<double>(neg[b]);
            if (p > 0.0) area += p / P * tp / (tp + fp);
        }
        return area;
    }
    /// Probability that a positive scores above a negative, a tie counting one half.
    double auroc() const {
        const double P = positives(), N = negatives();
        if (P == 0.0 || N == 0.0) return kNaN;
        double tp = 0.0, area = 0.0;
        for (int b = kScoreBins - 1; b >= 0; --b) {
            area += static_cast<double>(neg[b]) * (tp + 0.5 * static_cast<double>(pos[b]));
            tp += static_cast<double>(pos[b]);
        }
        return area / (P * N);
    }
    /// False-positive rate at the highest threshold that finds `recall` of the positives.
    double fprAt(double recall) const {
        const double P = positives(), N = negatives();
        if (P == 0.0 || N == 0.0) return kNaN;
        double tp = 0.0, fp = 0.0;
        for (int b = kScoreBins - 1; b >= 0; --b) {
            tp += static_cast<double>(pos[b]); fp += static_cast<double>(neg[b]);
            if (tp >= recall * P) return fp / N;
        }
        return 1.0;
    }
    /// The older area under the curve: trapezoids from the added point (recall 0, precision 1), so a
    /// constant score gets (1 + positive rate) / 2. Kept to compare with earlier result files.
    double anchoredArea() const {
        const double P = positives();
        if (P == 0.0) return kNaN;
        double tp = 0.0, fp = 0.0, prev_recall = 0.0, prev_precision = 1.0, area = 0.0;
        for (int b = kScoreBins - 1; b >= 0; --b) {
            if (pos[b] == 0 && neg[b] == 0) continue;
            tp += static_cast<double>(pos[b]); fp += static_cast<double>(neg[b]);
            const double recall = tp / P, precision = tp / (tp + fp);
            area += (recall - prev_recall) * 0.5 * (precision + prev_precision);
            prev_recall = recall; prev_precision = precision;
        }
        return area;
    }
    /// {"positive": [...], "negative": [...]} with 1024 bins.
    std::string json() const {
        auto coarse = [](const std::vector<long long>& h) {
            std::vector<long long> out(1024, 0);
            for (size_t b = 0; b < h.size(); ++b) out[b * out.size() / h.size()] += h[b];
            return jsonList(out, jsonInt);
        };
        return "{\"positive\": " + coarse(pos) + ", \"negative\": " + coarse(neg) + "}";
    }
};

struct EvalAccumulator {
    int C = 0;
    std::set<int> traversable;               // functional.traversable_classes; the rest is a hazard
    std::vector<long long> confusion;        // [gt*C + pred], observed queries only
    std::vector<long long> unobserved_gt;    // per GT class: no cell / cell never observed
    std::array<double, kEceBins> ece_conf_sum{};
    std::array<long long, kEceBins> ece_correct{};
    std::array<long long, kEceBins> ece_n{};
    // Which labels are wrong (positive = wrong label), and which queries are hazards.
    ScoreHist vacuity, conflict, total, maxprob, hazard;
    ScoreHist from_points, from_space, from_time;  // the conflict by source
    double vac_correct_sum = 0, vac_wrong_sum = 0;
    double conf_correct_sum = 0, conf_wrong_sum = 0;
    double brier_1mu_sum = 0, brier_maxprob_sum = 0;
    long long n_correct = 0, n_wrong = 0;

    explicit EvalAccumulator(int num_classes = 0, const std::set<int>& traversable_classes = {})
        : C(num_classes), traversable(traversable_classes),
          confusion(static_cast<size_t>(num_classes * num_classes), 0),
          unobserved_gt(static_cast<size_t>(num_classes), 0) {}

    void addObserved(int gt, int pred, double confidence, double u, double delta,
                     const hesfm::ConflictSources& sources, double risk) {
        const bool correct = (gt == pred);
        confusion[static_cast<size_t>(gt) * C + pred]++;
        // ECE on the map cell's confidence of its predicted class
        // (SemanticMap::getConfidence() = belief in the label + base rate x vacuity).
        double cf = std::min(std::max(confidence, 0.0), 1.0);
        int eb = std::min(static_cast<int>(cf * kEceBins), kEceBins - 1);
        ece_conf_sum[eb] += cf;
        ece_correct[eb] += correct ? 1 : 0;
        ece_n[eb]++;
        // Brier scores (E2-BKI: Conf = 1 - u; ours: probability of the label).
        const double y = correct ? 1.0 : 0.0;
        const double vac = std::min(std::max(u, 0.0), 1.0);
        brier_1mu_sum += (y - (1.0 - vac)) * (y - (1.0 - vac));
        brier_maxprob_sum += (y - cf) * (y - cf);
        vacuity.add(u, !correct);
        conflict.add(delta, !correct);
        // Most parts are far below 0.1. Their roots use the bins better and keep the order.
        from_points.add(std::sqrt(static_cast<double>(sources.point)), !correct);
        from_space.add(std::sqrt(static_cast<double>(sources.space)), !correct);
        from_time.add(std::sqrt(static_cast<double>(sources.time)), !correct);
        total.add(u + delta, !correct);   // 1 - belief in the label
        maxprob.add(1.0 - cf, !correct);  // 1 - probability of the label, the disagreement of the votes
        hazard.add(risk, traversable.count(gt) == 0);
        if (correct) {
            vac_correct_sum += u; conf_correct_sum += delta; n_correct++;
        } else {
            vac_wrong_sum += u; conf_wrong_sum += delta; n_wrong++;
        }
    }

    /// A place the map says nothing about: a miss for its class, and a risk to the robot.
    void addUnobserved(int gt) {
        unobserved_gt[gt]++;
        hazard.add(1.0, traversable.count(gt) == 0);
    }

    void merge(const EvalAccumulator& o) {
        for (size_t i = 0; i < confusion.size(); ++i) confusion[i] += o.confusion[i];
        for (int c = 0; c < C; ++c) unobserved_gt[c] += o.unobserved_gt[c];
        for (int b = 0; b < kEceBins; ++b) {
            ece_conf_sum[b] += o.ece_conf_sum[b];
            ece_correct[b] += o.ece_correct[b];
            ece_n[b] += o.ece_n[b];
        }
        vacuity.merge(o.vacuity); conflict.merge(o.conflict); total.merge(o.total);
        maxprob.merge(o.maxprob); hazard.merge(o.hazard);
        from_points.merge(o.from_points); from_space.merge(o.from_space); from_time.merge(o.from_time);
        vac_correct_sum += o.vac_correct_sum; vac_wrong_sum += o.vac_wrong_sum;
        conf_correct_sum += o.conf_correct_sum; conf_wrong_sum += o.conf_wrong_sum;
        brier_1mu_sum += o.brier_1mu_sum; brier_maxprob_sum += o.brier_maxprob_sum;
        n_correct += o.n_correct; n_wrong += o.n_wrong;
    }

    long long observed() const { return n_correct + n_wrong; }
    long long unobserved() const { return std::accumulate(unobserved_gt.begin(), unobserved_gt.end(), 0LL); }
};

struct Metrics {
    std::vector<double> iou;     // per class (NaN if class absent from GT and never predicted)
    // Three mIoU conventions, all reported so no reader has to guess which one
    // a number uses (benchmark.miou_classes pins the protocol set):
    //   miou          mean over every class PRESENT in the evaluated GT;
    //   miou_excl     the same, restricted to the protocol classes;
    //   miou_protocol mean over ALL protocol classes, a class absent from the
    //                 evaluated window counting 0 -- the E2-BKI Table II
    //                 convention (RELLIS-3D: a fixed 6-class denominator).
    // They coincide when every protocol class occurs in the evaluated GT,
    // which is what `miou_protocol_complete` reports.
    double miou = kNaN;
    double miou_excl = kNaN;
    double miou_protocol = kNaN;
    bool miou_protocol_complete = false;
    int n_classes_averaged = 0;        // denominator of miou
    int n_classes_averaged_excl = 0;   // denominator of miou_excl
    std::vector<int> miou_classes;     // the protocol set (benchmark.miou_classes)
    std::vector<int> miou_missing;     // protocol classes with no GT in this evaluation
    double acc = kNaN;
    double ece = kNaN;           // observed queries only (unobserved cells carry no confidence)
    double brier_1mu = kNaN;     // observed only, Conf = 1 - vacuity (E2-BKI BS)
    double brier_maxprob = kNaN; // observed only, Conf = probability of the label
    double auprc_vacuity = kNaN; // observed only, ScoreHist::anchoredArea()
    double auprc_conflict = kNaN;
    // Finding wrong labels from the uncertainty of the cell, observed queries only
    double ap_vacuity = kNaN, ap_conflict = kNaN, ap_total = kNaN, ap_maxprob = kNaN;
    double auroc_vacuity = kNaN, auroc_conflict = kNaN, auroc_total = kNaN, auroc_maxprob = kNaN;
    // Finding what the robot must not drive on from the functional layer, all queries
    double ap_hazard = kNaN, auroc_hazard = kNaN, fpr95_hazard = kNaN, hazard_rate = kNaN;
    double misclass_rate = kNaN; // AUPRC chance level (observed queries)
    double vac_correct = kNaN, vac_wrong = kNaN, conf_correct = kNaN, conf_wrong = kNaN;
    long long n_points = 0, n_observed = 0, n_unobserved = 0;
    /// Raw sufficient statistics, emitted so that several folds can be POOLED
    /// into one confusion matrix before IoU is computed. E2-BKI Table II reports
    /// ONE per-class IoU per dataset across its five folds, not a mean of
    /// per-fold IoUs, and pooling is also the only way to handle a class with no
    /// ground truth in a particular sequence (seq 00000 has zero `paved`
    /// pixels, so its per-fold paved IoU is 0/FP = 0 and averaging that in
    /// depresses the mean for a reason that has nothing to do with the mapper).
    std::vector<long long> confusion;      // row-major [gt * C + pred], observed only
    std::vector<long long> unobserved_gt;  // per GT class, queries no evidence reached
};

Metrics computeMetrics(const EvalAccumulator& a, bool count_unobserved, const std::set<int>& excl) {
    const int C = a.C;
    Metrics m;
    m.iou.assign(C, kNaN);
    std::vector<long long> tp(C, 0), fp(C, 0), fn(C, 0), gt_total(C, 0);
    long long correct = 0, total_obs = 0;
    for (int g = 0; g < C; ++g) {
        for (int p = 0; p < C; ++p) {
            long long v = a.confusion[static_cast<size_t>(g) * C + p];
            total_obs += v;
            gt_total[g] += v;
            if (g == p) { tp[g] += v; correct += v; }
            else { fn[g] += v; fp[p] += v; }
        }
        gt_total[g] += a.unobserved_gt[g];
        if (count_unobserved) fn[g] += a.unobserved_gt[g];
    }
    long long denom = count_unobserved ? total_obs + a.unobserved() : total_obs;
    m.confusion = a.confusion;
    m.unobserved_gt = a.unobserved_gt;
    m.n_observed = total_obs;
    m.n_unobserved = a.unobserved();
    m.n_points = denom;
    m.acc = denom > 0 ? static_cast<double>(correct) / static_cast<double>(denom) : kNaN;

    double sum = 0, sum_excl = 0, sum_proto = 0; int n = 0, n_excl = 0, n_proto = 0;
    for (int c = 0; c < C; ++c) {
        long long u = tp[c] + fp[c] + fn[c];
        if (u > 0) m.iou[c] = static_cast<double>(tp[c]) / static_cast<double>(u);
        const bool in_protocol = !excl.count(c);
        if (in_protocol) {
            m.miou_classes.push_back(c);
            ++n_proto;
            // A protocol class the evaluated window never shows counts 0 (and
            // is listed in miou_missing so the run can be marked partial).
            sum_proto += std::isfinite(m.iou[c]) ? m.iou[c] : 0.0;
            if (gt_total[c] == 0) m.miou_missing.push_back(c);
        }
        if (gt_total[c] > 0 && std::isfinite(m.iou[c])) {
            sum += m.iou[c]; n++;
            if (in_protocol) { sum_excl += m.iou[c]; n_excl++; }
        }
    }
    m.miou = n > 0 ? sum / n : kNaN;
    m.miou_excl = n_excl > 0 ? sum_excl / n_excl : kNaN;
    m.miou_protocol = n_proto > 0 ? sum_proto / n_proto : kNaN;
    m.miou_protocol_complete = (n_proto > 0) && m.miou_missing.empty();
    m.n_classes_averaged = n;
    m.n_classes_averaged_excl = n_excl;

    if (total_obs > 0) {
        double ece = 0.0;
        for (int b = 0; b < kEceBins; ++b) {
            if (a.ece_n[b] == 0) continue;
            double acc_b = static_cast<double>(a.ece_correct[b]) / a.ece_n[b];
            double conf_b = a.ece_conf_sum[b] / a.ece_n[b];
            ece += (static_cast<double>(a.ece_n[b]) / total_obs) * std::fabs(acc_b - conf_b);
        }
        m.ece = ece;
        m.misclass_rate = static_cast<double>(a.n_wrong) / total_obs;
        m.brier_1mu = a.brier_1mu_sum / total_obs;
        m.brier_maxprob = a.brier_maxprob_sum / total_obs;
    }
    m.auprc_vacuity = a.vacuity.anchoredArea();
    m.auprc_conflict = a.conflict.anchoredArea();
    m.ap_vacuity = a.vacuity.ap(); m.auroc_vacuity = a.vacuity.auroc();
    m.ap_conflict = a.conflict.ap(); m.auroc_conflict = a.conflict.auroc();
    m.ap_total = a.total.ap(); m.auroc_total = a.total.auroc();
    m.ap_maxprob = a.maxprob.ap(); m.auroc_maxprob = a.maxprob.auroc();
    m.ap_hazard = a.hazard.ap(); m.auroc_hazard = a.hazard.auroc(); m.fpr95_hazard = a.hazard.fprAt(0.95);
    const double hazards = a.hazard.positives(), places = hazards + a.hazard.negatives();
    if (places > 0.0) m.hazard_rate = hazards / places;
    if (a.n_correct > 0) { m.vac_correct = a.vac_correct_sum / a.n_correct; m.conf_correct = a.conf_correct_sum / a.n_correct; }
    if (a.n_wrong > 0) { m.vac_wrong = a.vac_wrong_sum / a.n_wrong; m.conf_wrong = a.conf_wrong_sum / a.n_wrong; }
    return m;
}

std::string metricsJson(const Metrics& m) {
    std::ostringstream o;
    o << "{"
      << "\"iou\": " << jsonList(m.iou, jsonNum) << ", "
      << "\"miou\": " << jsonNum(m.miou) << ", "
      << "\"miou_excl_unpaved\": " << jsonNum(m.miou_excl) << ", "
      << "\"miou_protocol\": " << jsonNum(m.miou_protocol) << ", "
      << "\"miou_protocol_complete\": " << jsonBool(m.miou_protocol_complete) << ", "
      << "\"miou_protocol_classes\": " << jsonList(m.miou_classes, [](int v) { return std::to_string(v); }) << ", "
      << "\"miou_protocol_missing\": " << jsonList(m.miou_missing, [](int v) { return std::to_string(v); }) << ", "
      << "\"n_classes_averaged\": " << m.n_classes_averaged << ", "
      << "\"n_classes_averaged_excl\": " << m.n_classes_averaged_excl << ", "
      << "\"miou_convention\": \"miou = classes present in the evaluated GT; "
         "miou_excl_unpaved = the same restricted to miou_protocol_classes; "
         "miou_protocol = all miou_protocol_classes with an absent class counted 0 "
         "(E2-BKI Table II convention) -- comparable only when miou_protocol_complete\", "
      << "\"acc\": " << jsonNum(m.acc) << ", "
      << "\"ece\": " << jsonNum(m.ece) << ", "
      << "\"brier_1mu\": " << jsonNum(m.brier_1mu) << ", "
      << "\"brier_maxprob\": " << jsonNum(m.brier_maxprob) << ", "
      << "\"auprc_vacuity\": " << jsonNum(m.auprc_vacuity) << ", "
      << "\"auprc_conflict\": " << jsonNum(m.auprc_conflict) << ", "
      << "\"ap_vacuity\": " << jsonNum(m.ap_vacuity) << ", "
      << "\"ap_conflict\": " << jsonNum(m.ap_conflict) << ", "
      << "\"ap_total\": " << jsonNum(m.ap_total) << ", "
      << "\"ap_maxprob\": " << jsonNum(m.ap_maxprob) << ", "
      << "\"auroc_vacuity\": " << jsonNum(m.auroc_vacuity) << ", "
      << "\"auroc_conflict\": " << jsonNum(m.auroc_conflict) << ", "
      << "\"auroc_total\": " << jsonNum(m.auroc_total) << ", "
      << "\"auroc_maxprob\": " << jsonNum(m.auroc_maxprob) << ", "
      << "\"misclass_rate\": " << jsonNum(m.misclass_rate) << ", "
      << "\"ap_hazard\": " << jsonNum(m.ap_hazard) << ", "
      << "\"auroc_hazard\": " << jsonNum(m.auroc_hazard) << ", "
      << "\"fpr95_hazard\": " << jsonNum(m.fpr95_hazard) << ", "
      << "\"hazard_rate\": " << jsonNum(m.hazard_rate) << ", "
      << "\"vacuity_correct_mean\": " << jsonNum(m.vac_correct) << ", "
      << "\"vacuity_wrong_mean\": " << jsonNum(m.vac_wrong) << ", "
      << "\"conflict_correct_mean\": " << jsonNum(m.conf_correct) << ", "
      << "\"conflict_wrong_mean\": " << jsonNum(m.conf_wrong) << ", "
      << "\"n_points\": " << jsonInt(m.n_points) << ", "
      << "\"n_observed\": " << jsonInt(m.n_observed) << ", "
      << "\"n_unobserved\": " << jsonInt(m.n_unobserved) << ", "
      << "\"confusion\": " << jsonList(m.confusion, jsonInt) << ", "
      << "\"unobserved_gt\": " << jsonList(m.unobserved_gt, jsonInt) << ", "
      << "\"confusion_layout\": \"row-major gt*C+pred over observed queries; pool "
         "these across folds, add unobserved_gt to each class fn, then compute IoU once\""
      << "}";
    return o.str();
}

// =============================================================================
// Query voxels (E2-BKI reference set: label-consistent voxels of all queries)
// =============================================================================

class QueryVoxels {
public:
    explicit QueryVoxels(double res) : res_(res), inv_(1.0 / res) {}

    void add(const float* p, int gt) {
        int64_t key;
        if (!keyOf(p, key)) return;
        auto [it, inserted] = map_.try_emplace(key, Entry{static_cast<uint8_t>(gt), false});
        if (!inserted && it->second.label != gt) it->second.mixed = true;
    }
    void clear() { map_.clear(); }
    size_t size() const { return map_.size(); }
    size_t mixed() const {
        size_t n = 0;
        for (const auto& kv : map_) if (kv.second.mixed) ++n;
        return n;
    }

    template <typename F>
    void forEach(bool consistent_only, F fn) const {
        for (const auto& kv : map_) {
            if (consistent_only && kv.second.mixed) continue;
            int ix, iy, iz;
            decode(kv.first, ix, iy, iz);
            hesfm::Vector3d c((ix + 0.5) * res_, (iy + 0.5) * res_, (iz + 0.5) * res_);
            fn(c, static_cast<int>(kv.second.label));
        }
    }

private:
    struct Entry { uint8_t label; bool mixed; };
    static constexpr int64_t kOff = 1 << 20;   // +-1M cells per axis
    static constexpr int64_t kMask = (1 << 21) - 1;

    bool keyOf(const float* p, int64_t& key) const {
        int64_t ix = static_cast<int64_t>(std::floor(p[0] * inv_)) + kOff;
        int64_t iy = static_cast<int64_t>(std::floor(p[1] * inv_)) + kOff;
        int64_t iz = static_cast<int64_t>(std::floor(p[2] * inv_)) + kOff;
        if (ix < 0 || iy < 0 || iz < 0 || ix > kMask || iy > kMask || iz > kMask) return false;
        key = (ix << 42) | (iy << 21) | iz;
        return true;
    }
    static void decode(int64_t key, int& ix, int& iy, int& iz) {
        ix = static_cast<int>(((key >> 42) & kMask) - kOff);
        iy = static_cast<int>(((key >> 21) & kMask) - kOff);
        iz = static_cast<int>((key & kMask) - kOff);
    }

    double res_, inv_;
    std::unordered_map<int64_t, Entry> map_;
};

// =============================================================================
// Frame list, bins, bounds
// =============================================================================

struct FrameEntry {
    std::string path;
    uint32_t index = 0;
    bool input = true;
    bool query = true;
};

struct Bin {
    int id = 0;
    int first = 0, last = 0;      // playback positions [first, last)
    int n_input = 0, n_query = 0;
};

/// Streaming bounding box over points + sensor origins of frames [f0, f1).
bool boundsPass(const std::vector<FrameEntry>& frames, int f0, int f1, int C,
                Eigen::Vector3d& mn, Eigen::Vector3d& mx, std::string& err) {
    mn = Eigen::Vector3d(1e30, 1e30, 1e30);
    mx = Eigen::Vector3d(-1e30, -1e30, -1e30);
    Frame fr;
    for (int i = f0; i < f1; ++i) {
        if (!readHBF(frames[i].path, fr, err)) return false;
        if (static_cast<int>(fr.c) != C) { err = "class-count mismatch in " + frames[i].path; return false; }
        for (int k = 0; k < 3; ++k) {
            mn[k] = std::min(mn[k], static_cast<double>(fr.origin[k]));
            mx[k] = std::max(mx[k], static_cast<double>(fr.origin[k]));
        }
        for (uint32_t p = 0; p < fr.n; ++p) {
            const float* q = &fr.xyz[static_cast<size_t>(p) * 3];
            if (!finite3(q)) continue;
            for (int k = 0; k < 3; ++k) {
                mn[k] = std::min(mn[k], static_cast<double>(q[k]));
                mx[k] = std::max(mx[k], static_cast<double>(q[k]));
            }
        }
    }
    if (mn.x() > mx.x()) { err = "no finite points in frames"; return false; }
    return true;
}

// =============================================================================
// Per-frame processing (mirrors HESFMPipeline::process, hesfm.h)
// =============================================================================

struct ProcessState {
    std::vector<hesfm::GaussianPrimitive> last;   // frame-local primitive set
    size_t count = 0;
};

/// Processes one frame. With drop_top_pct <= 0 this is exactly
/// HESFMPipeline::process(). Otherwise the same three stages are driven
/// through the pipeline's component accessors so that the top drop_top_pct
/// most uncertain primitives of THIS frame can be removed before the map
/// update (E2-BKI's dynamic percentile gate); dropping a primitive is
/// equivalent to kappa_unc = 0 for it. A point without a network output is not
/// uncertain in this sense, it stays and only tells that its place is occupied.
int processFrame(hesfm::HESFMPipeline& pipeline, std::vector<hesfm::SemanticPoint>& pts,
                 const hesfm::Vector3d& origin, double drop_top_pct, bool class_partitioned,
                 ProcessState& st) {
    const hesfm::HESFMConfig& cfg = pipeline.getConfig();
    if (cfg.map.evidence != "primitives") {
        // The gate acts on what the map is fed: here the points, as in the released EBS code.
        if (cfg.map.evidence == "points" && drop_top_pct > 0.0 && !pts.empty()) {
            std::vector<double> u;
            u.reserve(pts.size());
            for (const auto& p : pts) if (p.uncertainty_semantic < 1.0) u.push_back(p.uncertainty_semantic);
            double limit = 1.0;
            if (!u.empty()) {
                const size_t k = static_cast<size_t>(std::floor((1.0 - drop_top_pct) * static_cast<double>(u.size() - 1)));
                std::nth_element(u.begin(), u.begin() + static_cast<long>(k), u.end());
                limit = u[k];
            }
            pts.erase(std::remove_if(pts.begin(), pts.end(), [&](const hesfm::SemanticPoint& p) {
                return p.uncertainty_semantic > limit && p.uncertainty_semantic < 1.0; }), pts.end());
        }
        pipeline.getMap().integratePoints(pts, origin, cfg.kernel.use_paper_sparse_kernel);
        if (cfg.map.evidence == "points") { ++st.count; return 0; }
    }
    if (drop_top_pct <= 0.0 && !class_partitioned) {
        if (cfg.map.evidence == "primitives") return pipeline.process(pts, origin);
    }
    pipeline.getUncertaintyDecomposer().processPointCloud(pts, origin);

    const auto& pc = pipeline.getConfig().primitive;
    if (class_partitioned) {
        // E2-BKI-style clustering: K-means++ inside each predicted class, the
        // frame's primitive budget split in proportion to the class point
        // share (at least one cluster per class that has enough points).
        // Primitives are frame-local, so per-class sets simply concatenate;
        // the incremental seed-reuse path is not used in this mode.
        hesfm::GaussianPrimitiveBuilder& builder = pipeline.getPrimitiveBuilder();
        const hesfm::PrimitiveConfig base = builder.getConfig();
        std::map<int, std::vector<hesfm::SemanticPoint>> groups;
        for (const auto& p : pts) groups[p.semantic_class].push_back(p);
        st.last.clear();
        for (auto& kv : groups) {
            const auto& sub = kv.second;
            if (sub.size() < static_cast<size_t>(base.min_points_per_primitive)) continue;
            hesfm::PrimitiveConfig pc2 = base;
            pc2.target_primitives = std::max(1, static_cast<int>(std::lround(
                base.target_primitives * static_cast<double>(sub.size()) / static_cast<double>(pts.size()))));
            builder.setConfig(pc2);
            auto prims = builder.buildPrimitives(sub);
            st.last.insert(st.last.end(), prims.begin(), prims.end());
        }
        builder.setConfig(base);
    } else {
        const bool rebuild = !pc.use_incremental_updates || st.last.empty() ||
            (pc.full_rebuild_interval > 0 && st.count > 0 &&
             st.count % static_cast<size_t>(pc.full_rebuild_interval) == 0);
        st.last = rebuild
            ? pipeline.getPrimitiveBuilder().buildPrimitives(pts)
            : pipeline.getPrimitiveBuilder().updatePrimitives(st.last, pts, pc.incremental_max_distance);
    }


    const hesfm::FunctionalLayer& fl = pipeline.getMap().getFunctionalLayer();
    for (auto& g : st.last) {
        g.functional = fl.compute(g.class_probabilities, g.uncertainty, g.conflict);
    }

    // Percentile gate: keep u <= (1 - p) quantile of this frame's primitive vacuity.
    std::vector<hesfm::GaussianPrimitive> kept;
    if (drop_top_pct <= 0.0) {
        kept = st.last;
    } else if (!st.last.empty()) {
        std::vector<double> u;
        u.reserve(st.last.size());
        for (const auto& g : st.last) u.push_back(g.uncertainty);
        size_t k = static_cast<size_t>(std::floor((1.0 - drop_top_pct) * (u.size() - 1)));
        std::nth_element(u.begin(), u.begin() + k, u.end());
        const double thr = u[k];
        kept.reserve(st.last.size());
        for (const auto& g : st.last) if (g.uncertainty <= thr) kept.push_back(g);
    }
    pipeline.getMap().update(kept, pipeline.getKernel());
    ++st.count;
    return static_cast<int>(kept.size());
}

/// Converts a frame into SemanticPoints (documented field semantics).
void buildPoints(const Frame& fr, int C, const std::set<int>& trav_set,
                 std::vector<hesfm::SemanticPoint>& pts, hesfm::Vector3d& origin) {
    origin = hesfm::Vector3d(fr.origin[0], fr.origin[1], fr.origin[2]);
    pts.clear();
    pts.reserve(fr.n);
    for (uint32_t i = 0; i < fr.n; ++i) {
        const float* p = &fr.xyz[static_cast<size_t>(i) * 3];
        if (!finite3(p)) continue;
        const float* a = &fr.alpha[static_cast<size_t>(i) * C];
        double S = 0.0, amax = -1.0; int cls = 0;
        for (int c = 0; c < C; ++c) {
            double v = a[c];
            if (!std::isfinite(v) || v < 1.0) v = 1.0;   // Dirichlet floor
            S += v;
            if (v > amax) { amax = v; cls = c; }
        }
        if (!(S > 0.0)) continue;

        hesfm::SemanticPoint sp;
        sp.position = hesfm::Vector3d(p[0], p[1], p[2]);
        sp.semantic_class = cls;
        // Dirichlet mean of the predicted class, E[p_c] = alpha_c / S.
        // GaussianPrimitiveBuilder::computePrimitive materialises the
        // per-point distribution as {conf at argmax, (1-conf)/(C-1) elsewhere}.
        sp.semantic_confidence = static_cast<float>(amax / S);
        // Evidential vacuity u_evi = C / S. UncertaintyDecomposer
        // (uncertainty.cpp, processPointCloud Phase 1) uses this field when it
        // lies in [0,1] and only falls back to `evidence` (which it interprets
        // as alpha-1, computeSemanticUncertainty: S = sum(e+1)) otherwise; the
        // default 1.0 is in range, so it must be set explicitly.
        sp.uncertainty_semantic = static_cast<double>(C) / S;
        sp.uncertainty_total = sp.uncertainty_semantic;   // overwritten by process()
        sp.evidence.resize(C);
        for (int c = 0; c < C; ++c) sp.evidence[c] = std::max(0.0, static_cast<double>(a[c]) - 1.0);
        sp.depth = (sp.position - origin).norm();
        const uint8_t* rgb = &fr.rgb[static_cast<size_t>(i) * 3];
        sp.r = rgb[0]; sp.g = rgb[1]; sp.b = rgb[2];
        sp.timestamp = fr.timestamp;
        sp.is_traversable = trav_set.count(cls) > 0;
        pts.push_back(std::move(sp));
    }
}

// =============================================================================
// Evaluation
// =============================================================================

/// Optional prior-balanced readout (diagnostic, OFF by default).
///
/// The map's decision rule is argmax of the accumulated log-odds. On an
/// imbalanced evidence stream that rule is dominated by the majority classes:
/// on RELLIS-3D seq 00004, 66 % of inserted points are predicted `grass`, so a
/// rare class must overcome the sheer volume of majority evidence rather than
/// just the evidence at its own location. Subtracting tau*log(freq_c), with
/// freq estimated from the INPUT frames' predictions (never from the evaluation
/// ground truth), is the standard logit-adjustment correction for long-tailed
/// decision rules. tau = 0 reproduces plain argmax exactly.
///
/// This changes only the readout, not the map, and it is a deviation from the
/// baselines' plain-argmax protocol -- report it as such, never folded into a
/// protocol number.
static double g_prior_tau = 0.0;
static std::vector<double> g_log_prior;   // log frequency per class, input frames

static inline int predictedClassAdjusted(const hesfm::SemanticState& st) {
    if (g_prior_tau == 0.0 || g_log_prior.empty()) return st.getPredictedClass();
    int best = 0;
    double best_score = -std::numeric_limits<double>::infinity();
    for (int c = 0; c < st.log_odds.size() && c < static_cast<int>(g_log_prior.size()); ++c) {
        const double score = st.log_odds(c) - g_prior_tau * g_log_prior[static_cast<size_t>(c)];
        if (score > best_score) { best_score = score; best = c; }
    }
    return best;
}

void evalAt(const hesfm::SemanticMap& map, const hesfm::Vector3d& pos, int gt, EvalAccumulator& acc) {
    auto cell = map.getCell(pos);
    if (!cell || !cell->state.isObserved()) { acc.addUnobserved(gt); return; }
    acc.addObserved(gt, predictedClassAdjusted(cell->state), map.getConfidence(*cell),
                    cell->vacuity, cell->conflict, cell->sources, map.getRisk(*cell));
}

/// Raw-point queries: every labelled point of the query frames in [f0, f1).
bool evalRawPoints(const hesfm::SemanticMap& map, const std::vector<FrameEntry>& frames,
                   int f0, int f1, int C, EvalAccumulator& acc, std::string& err) {
    Frame fr;
    for (int i = f0; i < f1; ++i) {
        if (!frames[i].query) continue;
        if (!readHBF(frames[i].path, fr, err)) return false;
        for (uint32_t p = 0; p < fr.n; ++p) {
            const int gt = fr.gt[p];
            if (gt == 255 || gt >= C) continue;
            const float* q = &fr.xyz[static_cast<size_t>(p) * 3];
            if (!finite3(q)) continue;
            evalAt(map, hesfm::Vector3d(q[0], q[1], q[2]), gt, acc);
        }
    }
    return true;
}

void evalVoxels(const hesfm::SemanticMap& map, const QueryVoxels& qv, bool consistent_only,
                EvalAccumulator& acc) {
    qv.forEach(consistent_only, [&](const hesfm::Vector3d& c, int gt) { evalAt(map, c, gt, acc); });
}

/** Writes one line per cell. The threads format blocks of cells, the file keeps their order. %g prints what a stream prints. */
bool dumpMap(const hesfm::SemanticMap& map, const std::string& path) {
    std::ofstream dump(path, std::ios::binary);
    if (!dump) return false;
    dump << "x,y,z,label,conf,vacuity,conflict,f_trav,f_obs,nav_cost,weight,point,space,time,shape,measured\n";
    const auto cells = map.getCellViews();
    const size_t block = 1 << 15;
    const int n_blocks = static_cast<int>((cells.size() + block - 1) / block);
    #pragma omp parallel for ordered schedule(static, 1)
    for (int b = 0; b < n_blocks; ++b) {
        std::string text;
        char line[512];
        for (size_t i = b * block; i < std::min(cells.size(), (b + 1) * block); ++i) {
            const auto& v = cells[i];
            text.append(line, std::snprintf(line, sizeof(line), "%g,%g,%g,%d,%g,%g,%g,%g,%g,%d,%g,%g,%g,%g,%d,%d\n", v.x, v.y, v.z, v.pred_class,
                                            v.confidence, v.vacuity, v.conflict, v.trav, v.obs, v.nav_cost, v.weight, v.sources.point,
                                            v.sources.space, v.sources.time, v.shape, v.measured));
        }
        #pragma omp ordered
        dump.write(text.data(), static_cast<std::streamsize>(text.size()));
    }
    return static_cast<bool>(dump.flush());
}

// =============================================================================
// A map that a driving robot asks
// =============================================================================

/// The risk that a robot of this height meets in every column of the map, NaN where no cell lies between z_min and z_max. It is the
/// largest risk of the cells up to `tall` above the lowest one. Filled cells only count in columns without a measured one.
bool writeColumns(const hesfm::SemanticMap& map, const hesfm::MapConfig& m, double z_min, double z_max, double tall,
                  const std::string& path, int& nx, int& ny) {
    nx = static_cast<int>(std::ceil(m.size_x / m.resolution));
    ny = static_cast<int>(std::ceil(m.size_y / m.resolution));
    const float none = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> low(static_cast<size_t>(nx) * ny, none), seen = low, risk = low;
    const auto cells = map.getCellViews();
    auto column = [&](const hesfm::SemanticMap::CellView& v) -> long {
        const long i = static_cast<long>(std::floor((v.x - m.origin_x) / m.resolution));
        const long j = static_cast<long>(std::floor((v.y - m.origin_y) / m.resolution));
        return i >= 0 && i < nx && j >= 0 && j < ny && v.z >= z_min && v.z <= z_max ? j * nx + i : -1;
    };
    for (const auto& v : cells) {
        const long c = column(v);
        if (c >= 0 && !(low[c] <= v.z)) low[c] = v.z;
    }
    for (const auto& v : cells) {
        const long c = column(v);
        if (c < 0 || v.z > low[c] + tall) continue;
        const float r = v.nav_cost < 0 ? 1.0f : 0.01f * static_cast<float>(v.nav_cost), s = v.measured ? 1.0f : 0.0f;
        if (!(seen[c] >= s)) { seen[c] = s; risk[c] = r; }                    // the first cell, or the first measured one
        else if (seen[c] == s && r > risk[c]) risk[c] = r;
    }
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(risk.data()), static_cast<std::streamsize>(risk.size() * sizeof(float)));
    return static_cast<bool>(file.flush());
}

/// Answers one line per command.
///   frame <file.hbf>                        inserts a frame       -> ok <cells of the map>
///   columns <z_min> <z_max> <tall> <file>   see writeColumns      -> ok <nx> <ny> <origin x> <origin y> <cell size>
///   map <file.csv>                          all cells, dumpMap    -> ok
int serve(hesfm::HESFMPipeline& pipeline, int C, const std::set<int>& trav_set, double drop_top_pct) {
    const hesfm::MapConfig& m = pipeline.getConfig().map;
    ProcessState state;
    Frame fr;
    std::vector<hesfm::SemanticPoint> pts;
    for (std::string line; std::getline(std::cin, line);) {
        std::stringstream words(line);
        std::string what, path, err;
        words >> what;
        if (what == "frame" && words >> path && readHBF(path, fr, err) && static_cast<int>(fr.c) == C) {
            hesfm::Vector3d origin;
            buildPoints(fr, C, trav_set, pts, origin);
            if (!pts.empty()) processFrame(pipeline, pts, origin, drop_top_pct, false, state);
            std::cout << "ok " << pipeline.getMap().getNumCells() << std::endl;
        } else if (what == "columns") {
            double z_min, z_max, tall; int nx = 0, ny = 0;
            if (words >> z_min >> z_max >> tall >> path && writeColumns(pipeline.getMap(), m, z_min, z_max, tall, path, nx, ny))
                std::cout << "ok " << nx << " " << ny << " " << std::setprecision(12) << m.origin_x << " " << m.origin_y << " "
                          << m.resolution << std::endl;
            else std::cout << "failed " << line << std::endl;
        } else if (what == "map" && words >> path && dumpMap(pipeline.getMap(), path)) {
            std::cout << "ok" << std::endl;
        } else {
            std::cout << "failed " << line << " " << err << std::endl;
        }
    }
    return 0;
}

// =============================================================================
// Per-bin bookkeeping + table
// =============================================================================

struct BinStats {
    int bin = 0;
    uint32_t first_index = 0, last_index = 0;
    int frames_input = 0, frames_query = 0;
    long long points_in = 0;
    double process_ms_mean = 0, process_ms_max = 0, process_ms_total = 0;
    double eval_ms = 0;
    double primitives_per_frame = 0;
    size_t cells = 0;
    size_t query_voxels = 0, query_voxels_mixed = 0;
    Eigen::Vector3d bbox_min = Eigen::Vector3d::Zero(), bbox_max = Eigen::Vector3d::Zero();
    bool has_metrics = false;
    EvalAccumulator acc;
    Metrics observed, all;
};

double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

void printTableHeader() {
    std::printf("%-5s %6s %9s %6s %7s %7s %7s %7s %7s %7s %7s %8s %6s %9s\n",
                "bin", "frames", "queries", "obs%", "mIoU", "mIoU*", "Acc", "ECE", "Brier",
                "AUPRCv", "AUPRCc", "ms/frm", "prims", "cells");
}

void printTableRow(const std::string& name, int frames, const Metrics* m, double obs_frac,
                   double ms, double prims, size_t cells) {
    auto f = [](double v) { char b[16]; if (std::isfinite(v)) std::snprintf(b, sizeof(b), "%.3f", v); else std::snprintf(b, sizeof(b), "nan"); return std::string(b); };
    if (!m) {
        std::printf("%-5s %6d %9s %6s %7s %7s %7s %7s %7s %7s %7s %8.1f %6.0f %9zu\n",
                    name.c_str(), frames, "-", "-", "-", "-", "-", "-", "-", "-", "-", ms, prims, cells);
        return;
    }
    std::printf("%-5s %6d %9lld %5.1f%% %7s %7s %7s %7s %7s %7s %7s %8.1f %6.0f %9zu\n",
                name.c_str(), frames, m->n_points, 100.0 * obs_frac,
                f(m->miou).c_str(), f(m->miou_excl).c_str(), f(m->acc).c_str(), f(m->ece).c_str(),
                f(m->brier_1mu).c_str(), f(m->auprc_vacuity).c_str(), f(m->auprc_conflict).c_str(),
                ms, prims, cells);
}

std::string binJson(const BinStats& bs, bool ignore_unobserved) {
    std::ostringstream j;
    j << "{\"bin\": " << bs.bin << ", \"first_index\": " << bs.first_index
      << ", \"last_index\": " << bs.last_index
      << ", \"frames\": " << bs.frames_input << ", \"frames_query\": " << bs.frames_query
      << ", \"points_in\": " << bs.points_in
      << ", \"process_ms_mean\": " << jsonNum(bs.process_ms_mean)
      << ", \"process_ms_max\": " << jsonNum(bs.process_ms_max)
      << ", \"eval_ms\": " << jsonNum(bs.eval_ms)
      << ", \"primitives_per_frame\": " << jsonNum(bs.primitives_per_frame)
      << ", \"cells\": " << bs.cells
      << ", \"n_query_voxels\": " << bs.query_voxels << ", \"n_query_voxels_mixed\": " << bs.query_voxels_mixed
      << ", \"bbox_min\": [" << jsonNum(bs.bbox_min.x()) << ", " << jsonNum(bs.bbox_min.y()) << ", " << jsonNum(bs.bbox_min.z()) << "]"
      << ", \"bbox_max\": [" << jsonNum(bs.bbox_max.x()) << ", " << jsonNum(bs.bbox_max.y()) << ", " << jsonNum(bs.bbox_max.z()) << "]";
    if (bs.has_metrics) {
        j << ",\n     \"metrics\": " << metricsJson(ignore_unobserved ? bs.observed : bs.all)
          << ",\n     \"metrics_observed\": " << metricsJson(bs.observed)
          << ",\n     \"metrics_all\": " << metricsJson(bs.all);
    } else {
        j << ", \"metrics\": null, \"metrics_observed\": null, \"metrics_all\": null";
    }
    j << "}";
    return j.str();
}

}  // namespace

// =============================================================================
// main
// =============================================================================

static int run(int argc, char** argv) {
    Options opt;
    if (!parseArgs(argc, argv, opt)) { printUsage(); return 2; }

    // ---- debug: echo one .hbf frame (cross-language format check) ---------
    if (!opt.print_frame.empty()) {
        Frame f; std::string ferr;
        if (!readHBF(opt.print_frame, f, ferr)) { std::cerr << ferr << "\n"; return 1; }
        std::cout << std::setprecision(9);
        std::cout << "file " << opt.print_frame << "\nn " << f.n << "\nc " << f.c << "\nindex " << f.index
                  << "\ntimestamp " << f.timestamp << "\norigin " << f.origin[0] << " " << f.origin[1] << " "
                  << f.origin[2] << "\n";
        double sum_xyz = 0.0, sum_alpha = 0.0; size_t n_ignore = 0; unsigned long long sum_rgb = 0;
        float min_alpha = std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < f.n; ++i) {
            for (int k = 0; k < 3; ++k) { sum_xyz += f.xyz[i * 3 + k]; sum_rgb += f.rgb[i * 3 + k]; }
            for (uint32_t k = 0; k < f.c; ++k) { sum_alpha += f.alpha[i * f.c + k]; min_alpha = std::min(min_alpha, f.alpha[i * f.c + k]); }
            if (f.gt[i] == 255) ++n_ignore;
        }
        std::cout << "sum_xyz " << sum_xyz << "\nsum_alpha " << sum_alpha << "\nmin_alpha " << min_alpha
                  << "\nn_ignore " << n_ignore << "\nsum_rgb " << sum_rgb << "\n";
        const size_t show = std::min<size_t>(f.n, 5);
        for (size_t i = 0; i < show; ++i) {
            std::cout << "pt " << i << " xyz " << f.xyz[i * 3] << " " << f.xyz[i * 3 + 1] << " " << f.xyz[i * 3 + 2]
                      << " gt " << static_cast<int>(f.gt[i]) << " rgb " << static_cast<int>(f.rgb[i * 3]) << " "
                      << static_cast<int>(f.rgb[i * 3 + 1]) << " " << static_cast<int>(f.rgb[i * 3 + 2]) << " alpha";
            for (uint32_t k = 0; k < f.c; ++k) std::cout << " " << f.alpha[i * f.c + k];
            std::cout << "\n";
        }
        return 0;
    }

    // ---- index.json --------------------------------------------------------
    std::string index_path = opt.frames_dir + "/index.json";
    std::ifstream idx_in(index_path);
    if (!idx_in) { std::cerr << "cannot open " << index_path << "\n"; return 1; }
    std::stringstream idx_ss; idx_ss << idx_in.rdbuf();
    Json index; std::string jerr;
    if (!JsonParser(idx_ss.str()).parse(index, jerr)) {
        std::cerr << "index.json parse error: " << jerr << "\n"; return 1;
    }
    const Json* frames_node = index.get("frames");
    if (!frames_node || frames_node->type != Json::Array || frames_node->arr.empty()) {
        std::cerr << "index.json has no frames\n"; return 1;
    }
    int C = static_cast<int>(index.get("num_classes") ? index.get("num_classes")->asNumber(0) : 0);
    std::vector<std::string> class_names;
    if (const Json* cn = index.get("class_names")) {
        for (const auto& v : cn->arr) class_names.push_back(v.asString());
    }
    std::vector<FrameEntry> frames;
    for (const auto& f : frames_node->arr) {
        const Json* file = f.get("file");
        if (!file) { std::cerr << "frame entry without 'file'\n"; return 1; }
        FrameEntry fe;
        fe.path = opt.frames_dir + "/" + file->asString();
        fe.index = static_cast<uint32_t>(f.get("index") ? f.get("index")->asNumber(0) : 0);
        std::string role = f.get("role") ? f.get("role")->asString("both") : "both";
        fe.input = (role != "query");
        fe.query = (role != "input");
        frames.push_back(fe);
    }
    if (opt.max_frames > 0 && static_cast<int>(frames.size()) > opt.max_frames) {
        frames.resize(opt.max_frames);
    }
    const std::string sequence = index.get("sequence") ? index.get("sequence")->asString() : "";
    const std::string lidar = index.get("lidar") ? index.get("lidar")->asString() : "";
    const std::string checkpoint = index.get("checkpoint") ? index.get("checkpoint")->asString() : "";
    // Ground truth actually written into the frames, and everything else the
    // precompute recorded about how it produced them: copied into the results
    // JSON so a number can be traced without the frames directory.
    const std::string frames_gt_source =
        index.get("gt_source") ? index.get("gt_source")->asString() : "";
    std::string frames_meta = "{";
    {
        bool first = true;
        for (const auto& kv : index.obj) {
            if (kv.first == "frames" || kv.first == "class_names") continue;
            if (!first) frames_meta += ", ";
            first = false;
            frames_meta += jsonStr(kv.first) + ": " + jsonValue(kv.second);
        }
    }
    frames_meta += "}";

    // ---- config -------------------------------------------------------------
    hesfm::HESFMConfig cfg;
    // Protocol defaults (may be overwritten by the YAML `benchmark:` block, then CLI).
    int bin_size = 30;
    bool reset_per_bin = true;
    int input_stride = 1, input_offset = 0;
    double drop_top_pct = 0.0;
    double query_voxel = 0.0;
    bool query_consistent = true;
    bool class_partitioned = false;
    // Whether benchmark.class_partitioned_clustering was written at all. An
    // explicit `false` must reach PrimitiveConfig::class_partitioned; an absent
    // key must leave the core's own default alone.
    bool class_partitioned_set = false;
    bool ignore_unobserved = false;
    std::set<int> miou_classes;   // empty = all classes except the one named "unpaved"
    std::string cfg_gt_source, cfg_lidar, cfg_checkpoint;
    std::vector<std::string> cfg_sequences;
    // MapConfig::max_cells is not part of the loadFromYAML schema (only the
    // ROS node reads it); the default 1e6 would silently prune outdoor-scale
    // maps, so the benchmark defaults to unbounded.
    cfg.map.max_cells = 0;

    if (!opt.config_path.empty()) {
        if (!cfg.loadFromYAML(opt.config_path)) {
            std::cerr << "failed to load config " << opt.config_path << "\n"; return 1;
        }
        // Node-only keys and the protocol block, read here with yaml-cpp.
        try {
            YAML::Node root = YAML::LoadFile(opt.config_path);
            if (root["map"] && root["map"]["max_cells"]) {
                long long v = root["map"]["max_cells"].as<long long>();
                cfg.map.max_cells = v > 0 ? static_cast<size_t>(v) : 0u;
            }
            if (root["uncertainty"] && root["uncertainty"]["max_density"]) {
                cfg.uncertainty.max_density = root["uncertainty"]["max_density"].as<double>();
            }
            if (root["uncertainty"] && root["uncertainty"]["temporal_resolution"]) {
                cfg.uncertainty.temporal_resolution = root["uncertainty"]["temporal_resolution"].as<double>();
            }
            if (root["primitives"] && root["primitives"]["kmeans_max_iter"]) {
                cfg.primitive.kmeans_max_iter = root["primitives"]["kmeans_max_iter"].as<int>();
            }
            if (root["primitives"] && root["primitives"]["kmeans_tolerance"]) {
                cfg.primitive.kmeans_tolerance = root["primitives"]["kmeans_tolerance"].as<double>();
            }
            if (YAML::Node b = root["benchmark"]) {
                if (b["bin_frames"]) bin_size = b["bin_frames"].as<int>();
                if (b["reset_map_per_bin"]) reset_per_bin = b["reset_map_per_bin"].as<bool>();
                if (b["input_frame_stride"]) input_stride = b["input_frame_stride"].as<int>();
                if (b["input_frame_offset"]) input_offset = b["input_frame_offset"].as<int>();
                if (b["drop_top_uncertain_pct"]) drop_top_pct = b["drop_top_uncertain_pct"].as<double>();
                if (b["query_voxel"]) query_voxel = b["query_voxel"].as<double>();
                if (b["query_consistent_only"]) query_consistent = b["query_consistent_only"].as<bool>();
                if (b["class_partitioned_clustering"]) {
                    class_partitioned = b["class_partitioned_clustering"].as<bool>();
                    class_partitioned_set = true;
                }
                if (b["unobserved_query"]) {
                    std::string s = b["unobserved_query"].as<std::string>();
                    ignore_unobserved = (s == "ignore" || s == "skip" || s == "observed_only");
                }
                if (b["miou_classes"]) {
                    for (const auto& v : b["miou_classes"]) miou_classes.insert(v.as<int>());
                }
                // Declarative keys: not settings the runner applies, but claims
                // about the frames it is fed. They are checked below instead of
                // being decorative (they used to be neither read nor enforced).
                if (b["gt_source"]) cfg_gt_source = b["gt_source"].as<std::string>();
                if (b["lidar"]) cfg_lidar = b["lidar"].as<std::string>();
                if (b["checkpoint"]) cfg_checkpoint = b["checkpoint"].as<std::string>();
                if (b["checkpoint_of_sequence"] && b["checkpoint_of_sequence"][sequence]) {
                    cfg_checkpoint = b["checkpoint_of_sequence"][sequence].as<std::string>();
                }
                if (b["sequences"]) {
                    for (const auto& v : b["sequences"]) cfg_sequences.push_back(v.as<std::string>());
                }
                // Anything else in the block is a typo or a key nothing honours.
                static const std::set<std::string> kKnownBenchmarkKeys = {
                    // applied by this runner
                    "bin_frames", "reset_map_per_bin", "input_frame_stride", "input_frame_offset",
                    "drop_top_uncertain_pct", "query_voxel", "query_consistent_only",
                    "class_partitioned_clustering", "unobserved_query", "miou_classes",
                    // checked against index.json / documented conventions
                    "gt_source", "lidar", "checkpoint", "sequences",
                    // declarative record of the protocol (see protocol_rellis.md)
                    "dataset", "class_names", "ignore_label", "fold_of_sequence",
                    "checkpoint_of_sequence", "lidar_today",
                    "frame_source", "world_frame", "dist_coeff", "inference_scale", "inference_fp16",
                    "uncertainty_gate_level", "ece_bins", "ece_confidence", "brier_confidence",
                    "report_percent"};
                for (const auto& kv : b) {
                    const std::string key = kv.first.as<std::string>();
                    if (!kKnownBenchmarkKeys.count(key)) {
                        std::cerr << "[warn] benchmark." << key << ": unknown key, nothing reads it\n";
                    }
                }
            }
        } catch (const YAML::Exception& e) {
            std::cerr << "[warn] reading benchmark block: " << e.what() << "\n";
        }
    }
    if (!opt.gt_source.empty()) cfg_gt_source = opt.gt_source;
    // The ground truth in the .hbf files decides what every IoU/Acc/Brier means.
    // Scoring frames labelled one way against a config that declares the other
    // produces numbers that are not comparable to anything, so refuse.
    if (!cfg_gt_source.empty() && !frames_gt_source.empty() && cfg_gt_source != frames_gt_source) {
        std::cerr << "ground-truth mismatch: config declares benchmark.gt_source='" << cfg_gt_source
                  << "' but the frames in " << opt.frames_dir << " were written with gt_source='"
                  << frames_gt_source << "'.\nRe-run rellis_precompute.py --gt-source "
                  << cfg_gt_source << " into a fresh directory, or score this reference with --gt-source "
                  << frames_gt_source << ".\n";
        return 1;
    }
    if (!cfg_gt_source.empty() && frames_gt_source.empty()) {
        std::cerr << "[warn] index.json records no gt_source (frames predate the field); the config "
                     "declares '" << cfg_gt_source << "' but nothing verifies it.\n";
    }
    if (!cfg_lidar.empty() && !lidar.empty() && cfg_lidar != lidar) {
        std::cerr << "[warn] config declares benchmark.lidar='" << cfg_lidar << "' but the frames are '"
                  << lidar << "'\n";
    }
    if (!cfg_checkpoint.empty() && !checkpoint.empty()) {
        const std::string want = checkpointTag(cfg_checkpoint);
        if (checkpoint.find('/') == std::string::npos) {
            // Frames written before the checkpoint tag existed record only the
            // file name ("best.pth"/"last.pth"), identical for every model.
            const std::string want_base = want.substr(want.find_last_of('/') + 1);
            std::cerr << "[warn] index.json predates checkpoint tagging: it records only '"
                      << checkpoint << "'" << (checkpoint == want_base
                          ? ", consistent with the config but not traceable to a run directory"
                          : std::string(", while the config declares '") + want + "'") << "\n";
        } else if (want != checkpoint) {
            std::cerr << "[warn] config declares benchmark.checkpoint='" << want
                      << "' but the frames were produced with '" << checkpoint << "'\n";
        }
    }
    if (!cfg_sequences.empty() && !sequence.empty() &&
        std::find(cfg_sequences.begin(), cfg_sequences.end(), sequence) == cfg_sequences.end()) {
        std::cerr << "[warn] sequence " << sequence << " is not in the config's benchmark.sequences\n";
    }

    for (const auto& kv : opt.overrides) {
        std::string err;
        if (!applyOverride(cfg, kv.first, kv.second, err)) {
            std::cerr << "--set " << kv.first << "=" << kv.second << ": " << err << "\n"; return 1;
        }
    }
    bool seed_applied = false;
    if (opt.seed >= 0) {
        seed_applied = trySetRandomSeed(cfg.primitive, opt.seed, 0);
        if (!seed_applied) {
            std::cerr << "--seed: this build of hesfm_core has no PrimitiveConfig::random_seed, so "
                         "clustering stays seeded from random_device; rebuild against a core that "
                         "has it or drop --seed.\n";
            return 1;
        }
    }
    cfg.uncertainty.normalizeWeights();
    if (opt.bin_size >= 0) bin_size = opt.bin_size;
    if (opt.reset_per_bin >= 0) reset_per_bin = opt.reset_per_bin == 1;
    if (opt.input_stride > 0) input_stride = opt.input_stride;
    if (opt.input_offset >= 0) input_offset = opt.input_offset;
    if (opt.drop_top_pct >= 0.0) drop_top_pct = opt.drop_top_pct;

    if (opt.query_voxel >= 0.0) query_voxel = opt.query_voxel;
    if (opt.query_consistent >= 0) query_consistent = opt.query_consistent == 1;
    if (opt.class_partitioned >= 0) class_partitioned = opt.class_partitioned == 1;
    // The core's GaussianPrimitiveBuilder now partitions by class itself
    // (PrimitiveConfig::class_partitioned), sharing the frame budget by
    // occupied volume rather than point count. The runner's own per-class loop
    // below predates that and would double up, so --class-partitioned /
    // --spatial-clustering and benchmark.class_partitioned_clustering are
    // routed to the core field and the local loop stays off.
    if (class_partitioned_set || opt.class_partitioned >= 0) {
        const bool want = class_partitioned;
        if (!trySetClassPartitioned(cfg.primitive, want, 0)) {
            std::cerr << "--class-partitioned/--spatial-clustering: this build of hesfm_core has no "
                         "PrimitiveConfig::class_partitioned\n";
            return 1;
        }
        class_partitioned = false;   // retire the tool-level loop
    }
    if (opt.ignore_unobserved >= 0) ignore_unobserved = opt.ignore_unobserved == 1;
    if (input_stride < 1) input_stride = 1;
    if (drop_top_pct >= 1.0) { std::cerr << "drop-top-uncertain-pct must be < 1\n"; return 1; }

    // Input stride: every input_stride-th playback frame (from input_offset)
    // is inserted; frames the index marks as query-only stay query-only.
    {
        int pos = 0;
        for (auto& fe : frames) {
            if (!fe.input) continue;
            const bool selected = (pos >= input_offset) && ((pos - input_offset) % input_stride == 0);
            fe.input = selected;
            ++pos;
        }
    }

    // Class count comes from the frames (peek the first one) and overrides
    // whatever the YAML says, mirroring hesfm_mapper_node (primitive.num_classes
    // = map.num_classes, prior_prob = 1/num_classes).
    {
        Frame probe; std::string err;
        if (!readHBF(frames.front().path, probe, err)) { std::cerr << err << "\n"; return 1; }
        if (C <= 0) C = static_cast<int>(probe.c);
        if (static_cast<int>(probe.c) != C) {
            std::cerr << "index.json num_classes=" << C << " but frame has C=" << probe.c << "\n"; return 1;
        }
    }
    if (cfg.map.num_classes != C && !opt.quiet) {
        std::cerr << "[warn] config map.num_classes=" << cfg.map.num_classes
                  << " != frames C=" << C << "; using " << C << "\n";
    }
    cfg.map.num_classes = C;
    cfg.primitive.num_classes = C;
    cfg.map.prior_prob = 1.0 / static_cast<double>(std::max(C, 1));
    if (class_names.size() != static_cast<size_t>(C)) {
        class_names.resize(C);
        for (int c = 0; c < C; ++c) if (class_names[c].empty()) class_names[c] = "c" + std::to_string(c);
    }
    std::set<int> excl_classes;
    if (!miou_classes.empty()) {
        for (int c = 0; c < C; ++c) if (!miou_classes.count(c)) excl_classes.insert(c);
    } else {
        for (int c = 0; c < C; ++c) if (class_names[c] == "unpaved") excl_classes.insert(c);
    }

    // Traversable set: one set drives map + kernel (+ functional via
    // setTraversableClasses), as navigation/traversable_classes does in the node.
    const std::set<int> trav_set = cfg.functional.traversable_classes;

    // ---- bins (over INPUT frames; query-only frames join the current bin) ----
    const int total_frames = static_cast<int>(frames.size());
    int total_input = 0, total_query = 0;
    for (const auto& fe : frames) { total_input += fe.input; total_query += fe.query; }
    if (total_input == 0) { std::cerr << "no input frames selected\n"; return 1; }
    if (bin_size <= 0) bin_size = total_input;
    std::vector<Bin> bins;
    {
        Bin cur; cur.first = 0;
        for (int i = 0; i < total_frames; ++i) {
            if (frames[i].input && cur.n_input >= bin_size) {
                cur.last = i; cur.id = static_cast<int>(bins.size()); bins.push_back(cur);
                cur = Bin(); cur.first = i;
            }
            cur.n_input += frames[i].input;
            cur.n_query += frames[i].query;
        }
        cur.last = total_frames; cur.id = static_cast<int>(bins.size()); bins.push_back(cur);
        if (opt.max_bins > 0 && static_cast<int>(bins.size()) > opt.max_bins) bins.resize(opt.max_bins);
    }
    const int eval_last = bins.back().last;   // playback frames actually used

    // ---- optional prior-balanced readout: estimate the class prior from the
    // INPUT frames' argmax predictions. Never from the evaluation ground truth,
    // which would be fitting the decision rule to the test labels.
    g_prior_tau = opt.prior_tau;
    if (g_prior_tau != 0.0) {
        std::vector<double> counts(static_cast<size_t>(C), 0.0);
        double total = 0.0;
        Frame fr; std::string perr;
        for (int i = 0; i < eval_last; ++i) {
            if (!frames[i].input) continue;
            if (!readHBF(frames[i].path, fr, perr)) { std::cerr << perr << "\n"; return 1; }
            for (uint32_t q = 0; q < fr.n; ++q) {
                const float* a = &fr.alpha[static_cast<size_t>(q) * static_cast<size_t>(C)];
                int best = 0; float bv = a[0];
                for (int c = 1; c < C; ++c) if (a[c] > bv) { bv = a[c]; best = c; }
                counts[static_cast<size_t>(best)] += 1.0; total += 1.0;
            }
        }
        g_log_prior.assign(static_cast<size_t>(C), 0.0);
        const double floor_p = 1e-6;   // a class the front-end never predicts must not give -inf
        for (int c = 0; c < C; ++c) {
            const double p = total > 0.0 ? counts[static_cast<size_t>(c)] / total : 1.0 / C;
            g_log_prior[static_cast<size_t>(c)] = std::log(std::max(p, floor_p));
        }
        if (!opt.quiet) {
            std::cerr << "[prior-adjust] tau=" << g_prior_tau << " input-frame class prior:";
            for (int c = 0; c < C; ++c)
                std::cerr << " " << class_names[static_cast<size_t>(c)] << "="
                          << (total > 0.0 ? counts[static_cast<size_t>(c)] / total : 0.0);
            std::cerr << "  (DEVIATION from plain-argmax protocol)\n";
        }
    }

    if (!opt.quiet) {
        // Report the support law that is actually in force: length_scale_min/max
        // are read only by the `adaptive` and `fixed` modes, so printing them
        // under `metric` would name a parameter the run does not use.
        char support[128];
        switch (cfg.kernel.length_scale_mode) {
        case hesfm::LengthScaleMode::METRIC:
            std::snprintf(support, sizeof(support), "metric(%.3g sigma+%.3gm)",
                          cfg.kernel.support_core_sigma, cfg.kernel.max_support_radius);
            break;
        case hesfm::LengthScaleMode::FIXED:
            std::snprintf(support, sizeof(support), "fixed(l=%.3g)", cfg.kernel.length_scale_max);
            break;
        default:
            std::snprintf(support, sizeof(support), "adaptive(l=[%.3g,%.3g])",
                          cfg.kernel.length_scale_min, cfg.kernel.length_scale_max);
            break;
        }
        if (cfg.kernel.max_support_radius > 0.0
            && cfg.kernel.length_scale_mode != hesfm::LengthScaleMode::METRIC) {
            std::snprintf(support + std::strlen(support), sizeof(support) - std::strlen(support),
                          " cap %.3gm@%.3gsigma",
                          cfg.kernel.max_support_radius, cfg.kernel.support_core_sigma);
        }
        std::printf("[hesfm_benchmark] evidence=%s fusion=%s view_correlation=%.2g base_rate=%s ", cfg.map.evidence.c_str(),
                    cfg.map.fusion.c_str(), cfg.map.view_correlation, cfg.map.base_rate.c_str());
        if (cfg.map.reach_min < 0.0) std::printf("no kernel\n");
        else std::printf("reach=[%.2g, %.2g] m, slope %.2g, dilution %.2g\n",
                         std::min(cfg.map.reach_max, std::max(cfg.map.reach_min, 1.5 * cfg.map.resolution)),
                         cfg.map.reach_max, cfg.map.reach_slope, cfg.map.reach_dilution);
        std::printf("[hesfm_benchmark] frames=%d input=%d query=%d bins=%zu bin_size=%d mode=%s stride=%d "
                    "gate=%.2f query_voxel=%.3g clustering=%s C=%d res=%.3f fusion=%s fa_gating=%s conflict_thr=%.3g "
                    "support=%s prims=%d env=%s sources=%d/4[%s%s%s%s]\n",
                    total_frames, total_input, total_query, bins.size(), bin_size,
                    reset_per_bin ? "reset-per-bin" : "accumulate", input_stride, drop_top_pct, query_voxel,
                    classPartitionedOf(cfg.primitive, 0) == "true" ? "per-class(core)" : "spatial",
                    C, cfg.map.resolution,
                    cfg.uncertainty.fusion_mode == hesfm::FusionMode::DST ? "dst" : "averaging",
                    cfg.kernel.use_fa_gating ? "on" : "off", cfg.primitive.conflict_threshold,
                    support,
                    cfg.primitive.target_primitives,
                    cfg.functional.environment == hesfm::Environment::OUTDOOR ? "outdoor" : "indoor",
                    cfg.uncertainty.numEnabledSources(),
                    cfg.uncertainty.use_evidential ? "e" : "-",
                    cfg.uncertainty.use_coherence  ? "c" : "-",
                    cfg.uncertainty.use_geometric  ? "g" : "-",
                    cfg.uncertainty.use_temporal   ? "t" : "-");
    }

    // ---- pipeline factory ------------------------------------------------------
    auto makePipeline = [&](const Eigen::Vector3d& mn, const Eigen::Vector3d& mx) {
        hesfm::HESFMConfig bcfg = cfg;
        bcfg.map.origin_x = mn.x() - opt.margin;
        bcfg.map.origin_y = mn.y() - opt.margin;
        bcfg.map.origin_z = mn.z() - opt.margin;
        bcfg.map.size_x = (mx.x() - mn.x()) + 2 * opt.margin;
        bcfg.map.size_y = (mx.y() - mn.y()) + 2 * opt.margin;
        bcfg.map.size_z = (mx.z() - mn.z()) + 2 * opt.margin;
        auto p = std::make_unique<hesfm::HESFMPipeline>(bcfg);
        if (!trav_set.empty()) {
            p->getMap().setTraversableClasses(trav_set);
            p->getKernel().setTraversableClasses(trav_set);
        }
        return p;
    };

    if (!opt.serve.empty()) {
        double b[6];
        if (std::sscanf(opt.serve.c_str(), "%lf,%lf,%lf,%lf,%lf,%lf", b, b + 1, b + 2, b + 3, b + 4, b + 5) != 6) {
            std::cerr << "--serve expects x0,y0,z0,x1,y1,z1\n"; return 1;
        }
        opt.margin = 0.0;
        return serve(*makePipeline({b[0], b[1], b[2]}, {b[3], b[4], b[5]}), C, trav_set, drop_top_pct);
    }

    std::unique_ptr<hesfm::HESFMPipeline> pipeline;
    ProcessState pstate;
    Eigen::Vector3d run_min = Eigen::Vector3d::Zero(), run_max = Eigen::Vector3d::Zero();
    if (!reset_per_bin) {
        std::string err;
        if (!boundsPass(frames, 0, eval_last, C, run_min, run_max, err)) { std::cerr << err << "\n"; return 1; }
        pipeline = makePipeline(run_min, run_max);
        if (!opt.quiet) {
            std::printf("[hesfm_benchmark] run bounds x[%.1f,%.1f] y[%.1f,%.1f] z[%.1f,%.1f] (+%.1f m margin)\n",
                        run_min.x(), run_max.x(), run_min.y(), run_max.y(), run_min.z(), run_max.z(), opt.margin);
        }
    }

    QueryVoxels qvox(query_voxel > 0 ? query_voxel : 1.0);
    std::vector<BinStats> stats;
    EvalAccumulator agg(C, trav_set);
    double agg_ms_total = 0, agg_ms_max = 0; long long agg_frames = 0; double agg_prims = 0;
    size_t agg_cells = 0;
    std::vector<hesfm::SemanticPoint> pts;
    Frame fr;

    for (const Bin& b : bins) {
        BinStats bs; bs.acc = EvalAccumulator(C, trav_set);
        bs.bin = b.id;
        bs.first_index = frames[b.first].index; bs.last_index = frames[b.last - 1].index;
        bs.frames_input = b.n_input; bs.frames_query = b.n_query;

        if (reset_per_bin) {
            std::string err;
            if (!boundsPass(frames, b.first, b.last, C, bs.bbox_min, bs.bbox_max, err)) { std::cerr << err << "\n"; return 1; }
            pipeline = makePipeline(bs.bbox_min, bs.bbox_max);
            pstate = ProcessState();
        } else {
            bs.bbox_min = run_min; bs.bbox_max = run_max;
        }

        // ---- playback ------------------------------------------------------
        for (int i = b.first; i < b.last; ++i) {
            const FrameEntry& fe = frames[i];
            if (!fe.input && !(fe.query && query_voxel > 0)) continue;
            std::string err;
            if (!readHBF(fe.path, fr, err)) { std::cerr << err << "\n"; return 1; }
            if (static_cast<int>(fr.c) != C) { std::cerr << "class-count mismatch in " << fe.path << "\n"; return 1; }

            if (fe.query && query_voxel > 0) {
                for (uint32_t p = 0; p < fr.n; ++p) {
                    const int gt = fr.gt[p];
                    if (gt == 255 || gt >= C) continue;
                    const float* q = &fr.xyz[static_cast<size_t>(p) * 3];
                    if (finite3(q)) qvox.add(q, gt);
                }
            }
            if (!fe.input) continue;

            hesfm::Vector3d origin;
            buildPoints(fr, C, trav_set, pts, origin);
            bs.points_in += static_cast<long long>(pts.size());
            if (pts.empty()) continue;

            double t0 = now_ms();
            int n_prims = processFrame(*pipeline, pts, origin, drop_top_pct, class_partitioned, pstate);
            if (!opt.dump_prims.empty() && static_cast<int>(fr.index) == opt.dump_prims_frame) {
                // Read-only figure dump: the primitives this frame built (before the uncertainty
                // gate) and the labelled points they came from. Changes nothing in the run.
                std::ofstream gp(opt.dump_prims);
                gp << "id,cx,cy,cz,cxx,cxy,cxz,cyy,cyz,czz,class,uncertainty,conflict,fa\n";
                for (const auto& g : pstate.last) {
                    const auto& C3 = g.covariance;
                    gp << g.id << ',' << g.centroid.x() << ',' << g.centroid.y() << ',' << g.centroid.z() << ','
                       << C3(0,0) << ',' << C3(0,1) << ',' << C3(0,2) << ',' << C3(1,1) << ',' << C3(1,2) << ','
                       << C3(2,2) << ',' << g.semantic_class << ',' << g.uncertainty << ',' << g.conflict << ','
                       << g.fractional_anisotropy << '\n';
                }
                std::ofstream gq(opt.dump_prims + ".points.csv");
                gq << "x,y,z,class,u_total\n";
                for (const auto& q : pts)
                    gq << q.position.x() << ',' << q.position.y() << ',' << q.position.z() << ','
                       << q.semantic_class << ',' << q.uncertainty_total << '\n';
                std::fprintf(stderr, "dumped %zu primitives and %zu points of frame %d\n",
                             pstate.last.size(), pts.size(), opt.dump_prims_frame);
            }
            double dt = now_ms() - t0;
            bs.process_ms_total += dt;
            bs.process_ms_max = std::max(bs.process_ms_max, dt);
            bs.primitives_per_frame += n_prims;
            if (!opt.quiet) {
                std::printf("  bin %d frame %06u: %zu pts -> %d prims, %.1f ms, %zu cells\n",
                            b.id, fr.index, pts.size(), n_prims, dt, pipeline->getMap().getNumCells());
            }
        }
        bs.process_ms_mean = bs.frames_input > 0 ? bs.process_ms_total / bs.frames_input : 0.0;
        bs.primitives_per_frame = bs.frames_input > 0 ? bs.primitives_per_frame / bs.frames_input : 0.0;
        bs.cells = pipeline->getMap().getNumCells();

        // ---- evaluation (per bin only when the map is reset per bin) ------
        if (reset_per_bin) {
            double te0 = now_ms();
            std::string err;
            if (query_voxel > 0) {
                bs.query_voxels = qvox.size(); bs.query_voxels_mixed = qvox.mixed();
                evalVoxels(pipeline->getMap(), qvox, query_consistent, bs.acc);
                qvox.clear();
            } else if (!evalRawPoints(pipeline->getMap(), frames, b.first, b.last, C, bs.acc, err)) {
                std::cerr << err << "\n"; return 1;
            }
            bs.eval_ms = now_ms() - te0;
            bs.observed = computeMetrics(bs.acc, false, excl_classes);
            bs.all = computeMetrics(bs.acc, true, excl_classes);
            bs.has_metrics = true;
            agg.merge(bs.acc);
        }

        // Per-bin map snapshot. Outside the reset_per_bin branch on purpose: under
        // --accumulate the map is cumulative, so the snapshots are the map building
        // up over the sequence, which is what a supplementary video shows. Writing
        // is gated on --dump-map, a diagnostic flag, so no measured path changes.
        // A single snapshot would repeat map_final.csv, so it is left out.
        if (!opt.dump_dir.empty() && (reset_per_bin || bins.size() > 1)) {
            char name[64];
            std::snprintf(name, sizeof(name), "/bin_%03d.csv", b.id);
            if (!dumpMap(pipeline->getMap(), opt.dump_dir + name)) {
                std::cerr << "[warn] cannot write map dump into " << opt.dump_dir << " (does it exist?)\n";
            }
        }

        agg_ms_total += bs.process_ms_total; agg_ms_max = std::max(agg_ms_max, bs.process_ms_max);
        agg_frames += bs.frames_input; agg_prims += bs.primitives_per_frame * bs.frames_input;
        agg_cells = reset_per_bin ? agg_cells + bs.cells : bs.cells;
        stats.push_back(std::move(bs));
    }

    // ---- accumulate mode: single evaluation of the final map -------------------
    double final_eval_ms = 0.0;
    size_t n_query_voxels = 0, n_query_mixed = 0;
    if (reset_per_bin) {
        for (const auto& bs : stats) { n_query_voxels += bs.query_voxels; n_query_mixed += bs.query_voxels_mixed; }
    } else {
        double te0 = now_ms();
        std::string err;
        if (query_voxel > 0) {
            n_query_voxels = qvox.size(); n_query_mixed = qvox.mixed();
            evalVoxels(pipeline->getMap(), qvox, query_consistent, agg);
        } else if (!evalRawPoints(pipeline->getMap(), frames, 0, eval_last, C, agg, err)) {
            std::cerr << err << "\n"; return 1;
        }
        final_eval_ms = now_ms() - te0;
        if (!opt.dump_dir.empty() && !dumpMap(pipeline->getMap(), opt.dump_dir + "/map_final.csv")) {
            std::cerr << "[warn] cannot write map dump into " << opt.dump_dir << " (does it exist?)\n";
        }
    }

    Metrics agg_obs = computeMetrics(agg, false, excl_classes);
    Metrics agg_all = computeMetrics(agg, true, excl_classes);
    const double agg_ms_mean = agg_frames > 0 ? agg_ms_total / agg_frames : 0.0;
    const double agg_prims_mean = agg_frames > 0 ? agg_prims / agg_frames : 0.0;

    // ---- stdout table ---------------------------------------------------------
    std::printf("\n[hesfm_benchmark] primary convention: %s; map %s; queries: %s; gt: %s\n",
                ignore_unobserved ? "observed queries only" : "unobserved GT queries count as errors",
                reset_per_bin ? "reset per bin" : "accumulated over the run (evaluated once at the end)",
                query_voxel > 0 ? (query_consistent ? "label-consistent voxels" : "all voxels") : "raw labelled points",
                frames_gt_source.empty() ? "unspecified (frames predate the field)" : frames_gt_source.c_str());
    printTableHeader();
    for (const auto& bs : stats) {
        const Metrics* m = bs.has_metrics ? (ignore_unobserved ? &bs.observed : &bs.all) : nullptr;
        double obs_frac = (bs.has_metrics && bs.all.n_points > 0)
            ? static_cast<double>(bs.all.n_observed) / bs.all.n_points : 0.0;
        printTableRow(std::to_string(bs.bin), bs.frames_input, m, obs_frac, bs.process_ms_mean,
                      bs.primitives_per_frame, bs.cells);
    }
    {
        const Metrics& m = ignore_unobserved ? agg_obs : agg_all;
        double obs_frac = agg_all.n_points > 0 ? static_cast<double>(agg_all.n_observed) / agg_all.n_points : 0.0;
        printTableRow("all", static_cast<int>(agg_frames), &m, obs_frac, agg_ms_mean, agg_prims_mean, agg_cells);
        std::printf("per-class IoU (%s):", ignore_unobserved ? "observed" : "all");
        for (int c = 0; c < C; ++c) {
            if (std::isfinite(m.iou[c])) std::printf(" %s=%.3f", class_names[c].c_str(), m.iou[c]);
            else std::printf(" %s=nan", class_names[c].c_str());
        }
        std::printf("\nobserved-only: mIoU %.3f mIoU* %.3f Acc %.3f | all-queries: mIoU %.3f mIoU* %.3f Acc %.3f | "
                    "ECE %.3f Brier(1-u) %.3f Brier(maxp) %.3f | wrong labels: AP vac %.3f conf %.3f total %.3f "
                    "(chance %.3f), AUROC total %.3f | hazards: AP %.3f AUROC %.3f FPR95 %.3f | "
                    "vac correct/wrong %.3f/%.3f\n",
                    agg_obs.miou, agg_obs.miou_excl, agg_obs.acc, agg_all.miou, agg_all.miou_excl, agg_all.acc,
                    agg_obs.ece, agg_obs.brier_1mu, agg_obs.brier_maxprob, agg_obs.ap_vacuity,
                    agg_obs.ap_conflict, agg_obs.ap_total, agg_obs.misclass_rate, agg_obs.auroc_total,
                    agg_obs.ap_hazard, agg_obs.auroc_hazard, agg_obs.fpr95_hazard,
                    agg_obs.vac_correct, agg_obs.vac_wrong);
        std::printf("timing: process %.1f ms/frame mean, %.1f ms max, %.0f primitives/frame, %zu cells%s\n",
                    agg_ms_mean, agg_ms_max, agg_prims_mean, agg_cells, reset_per_bin ? " (summed over bins)" : "");
        // mIoU conventions, spelled out: a mean over "the classes that happened
        // to occur" is not the protocol's fixed-denominator mean and must not be
        // put next to a published one.
        std::printf("mIoU conventions: present-in-GT %.3f over %d classes | protocol set {",
                    m.miou, m.n_classes_averaged);
        for (size_t i = 0; i < m.miou_classes.size(); ++i) {
            std::printf("%s%s", i ? "," : "", class_names[m.miou_classes[i]].c_str());
        }
        std::printf("} %.3f over %zu classes (absent counted 0)%s\n", m.miou_protocol,
                    m.miou_classes.size(), m.miou_protocol_complete ? "" : "  <-- PARTIAL");
        if (!m.miou_protocol_complete) {
            std::printf("*** NOT COMPARABLE to the published tables: the evaluated queries contain no");
            for (int c : m.miou_missing) std::printf(" %s", class_names[c].c_str());
            std::printf(", counted as IoU 0 in miou_protocol. Evaluate the full sequence before "
                        "quoting this number.\n");
        }
    }

    // ---- JSON ---------------------------------------------------------------
    std::ostringstream j;
    j << "{\n";
    j << "  \"frames_dir\": " << jsonStr(opt.frames_dir) << ",\n";
    j << "  \"config\": " << jsonStr(opt.config_path) << ",\n";
    j << "  \"overrides\": " << jsonList(opt.overrides, [](const std::pair<std::string, std::string>& kv) {
            return jsonStr(kv.first + "=" + kv.second); }) << ",\n";
    j << "  \"sequence\": " << jsonStr(sequence) << ", \"lidar\": " << jsonStr(lidar)
      << ", \"checkpoint\": " << jsonStr(checkpoint)
      << ", \"gt_source\": " << jsonStr(frames_gt_source.empty() ? "unspecified" : frames_gt_source) << ",\n";
    j << "  \"frames_index\": " << frames_meta << ",\n";
    j << "  \"declared\": {\"gt_source\": " << jsonStr(cfg_gt_source)
      << ", \"lidar\": " << jsonStr(cfg_lidar)
      << ", \"checkpoint\": " << jsonStr(cfg_checkpoint) << "},\n";
    j << "  \"num_classes\": " << C << ", \"class_names\": " << jsonList(class_names, jsonStr) << ",\n";
    j << "  \"miou_excluded_classes\": " << jsonList(std::vector<int>(excl_classes.begin(), excl_classes.end()),
                                                     [](int v) { return std::to_string(v); }) << ",\n";
    j << "  \"protocol\": {\"bin_size\": " << bin_size
      << ", \"reset_map_per_bin\": " << jsonBool(reset_per_bin)
      << ", \"input_stride\": " << input_stride << ", \"input_offset\": " << input_offset
      << ", \"drop_top_uncertain_pct\": " << jsonNum(drop_top_pct)
      << ", \"query_voxel\": " << jsonNum(query_voxel)
      << ", \"query_consistent_only\": " << jsonBool(query_consistent)
      << ", \"class_partitioned_clustering\": "
      << (classPartitionedOf(cfg.primitive, 0) == "true" ? "true" : "false")
      << ", \"eval_ignore_unobserved\": " << jsonBool(ignore_unobserved)
      << ", \"total_frames\": " << total_frames << ", \"input_frames\": " << total_input
      << ", \"query_frames\": " << total_query
      << ", \"n_query_voxels\": " << n_query_voxels << ", \"n_query_voxels_mixed\": " << n_query_mixed
      << ", \"final_eval_ms\": " << jsonNum(final_eval_ms) << "},\n";
    j << "  \"conventions\": {\"world_frame\": \"first pose of the sequence (no re-centring)\", "
      << "\"map_bounds\": \"bbox of the inserted+queried frames (points, origins) plus margin\", "
      << "\"confidence\": \"SemanticMap::getConfidence() = belief in the label + base rate x vacuity\", "
      << "\"ece\": \"15 equal-width bins, observed queries only\", "
      << "\"brier_1mu\": \"mean (1_correct - (1 - cell vacuity))^2, observed only\", "
      << "\"brier_maxprob\": \"mean (1_correct - confidence)^2, observed only\", "
      << "\"auprc\": \"positives = misclassified observed queries; score histogram 1/4096; trapezoid with (0,1) start, "
         "so a constant score gets (1 + error rate) / 2; prefer ap\", "
      << "\"ap\": \"average precision, sum of recall step x precision; a constant score gets the positive rate; "
         "total = vacuity + conflict = 1 - belief in the label, maxprob = 1 - its probability\", "
      << "\"hazard\": \"positives = queries whose true class is not in functional.traversable_classes; score = navigation "
         "risk; an unobserved query scores 1\", "
      << "\"evidence\": \"SemanticPoint.evidence = alpha-1, uncertainty_semantic = C/sum(alpha), semantic_confidence = max(alpha)/sum(alpha)\", "
      << "\"gate\": \"drop_top_uncertain_pct removes the most uncertain primitives of each frame, or its most uncertain "
         "points with map.evidence=points\", "
      << "\"gt_source\": \"per-query reference label written into the .hbf by rellis_precompute.py "
         "(lidar_label = the scan's own label; image_projection = the image annotation at the projected pixel); "
         "runs with different gt_source are not comparable\", "
      << "\"miou\": \"see metrics.miou_convention; miou_protocol is the E2-BKI fixed-denominator mean\"},\n";
    j << "  \"config_effective\": {\"resolution\": " << jsonNum(cfg.map.resolution)
      << ", \"margin\": " << jsonNum(opt.margin)
      << ", \"max_cells\": " << cfg.map.max_cells
      << ", \"fusion_mode\": " << jsonStr(cfg.uncertainty.fusion_mode == hesfm::FusionMode::DST ? "dst" : "averaging")
      << ", \"use_evidential\": " << jsonBool(cfg.uncertainty.use_evidential)
      << ", \"use_coherence\": " << jsonBool(cfg.uncertainty.use_coherence)
      << ", \"use_geometric\": " << jsonBool(cfg.uncertainty.use_geometric)
      << ", \"use_temporal\": " << jsonBool(cfg.uncertainty.use_temporal)
      << ", \"num_sources\": " << cfg.uncertainty.numEnabledSources()
      << ", \"use_fa_gating\": " << jsonBool(cfg.kernel.use_fa_gating)
      << ", \"force_isotropic\": " << jsonBool(cfg.kernel.force_isotropic)
      << ", \"anisotropy_gate\": \"" << cfg.kernel.anisotropy_gate << "\""
      << ", \"use_paper_sparse_kernel\": " << jsonBool(cfg.kernel.use_paper_sparse_kernel)
      << ", \"conflict_threshold\": " << jsonNum(cfg.primitive.conflict_threshold)
      << ", \"target_primitives\": " << cfg.primitive.target_primitives
      << ", \"use_incremental_updates\": " << jsonBool(cfg.primitive.use_incremental_updates)
      << ", \"regularization\": " << jsonNum(cfg.primitive.regularization)
      << ", \"length_scale_min\": " << jsonNum(cfg.kernel.length_scale_min)
      << ", \"length_scale_max\": " << jsonNum(cfg.kernel.length_scale_max)
      << ", \"uncertainty_threshold\": " << jsonNum(cfg.kernel.uncertainty_threshold)
      << ", \"geo_range_sigma\": " << jsonNum(cfg.uncertainty.geo_range_sigma)
      << ", \"spatial_radius\": " << jsonNum(cfg.uncertainty.spatial_radius)
      << ", \"evidential_ema_decay\": " << jsonNum(cfg.map.evidential_ema_decay)
      << ", \"evidence\": " << jsonStr(cfg.map.evidence) << ", \"fusion\": " << jsonStr(cfg.map.fusion)
      << ", \"dirichlet_prior\": " << jsonNum(cfg.map.dirichlet_prior)
      << ", \"view_correlation\": " << jsonNum(cfg.map.view_correlation) << ", \"base_rate\": " << jsonStr(cfg.map.base_rate)
      << ", \"reach_min\": " << jsonNum(cfg.map.reach_min) << ", \"reach_max\": " << jsonNum(cfg.map.reach_max)
      << ", \"reach_slope\": " << jsonNum(cfg.map.reach_slope)
      << ", \"reach_dilution\": " << jsonNum(cfg.map.reach_dilution)
      << ", \"one_hot\": " << jsonBool(cfg.map.one_hot)
      << ", \"occupied_weight\": " << jsonNum(cfg.map.occupied_weight)
      << ", \"kernel_shape\": " << jsonStr(cfg.kernel.shape)
      << ", \"risk_aversion\": " << jsonNum(cfg.functional.risk_aversion)
      << ", \"environment\": " << jsonStr(cfg.functional.environment == hesfm::Environment::OUTDOOR ? "outdoor" : "indoor")
      << ", \"traversable_classes\": " << jsonList(std::vector<int>(trav_set.begin(), trav_set.end()), [](int v) { return std::to_string(v); })
      << ", \"random_seed\": " << (seed_applied ? std::to_string(opt.seed) : std::string("null"))
      << ", \"core_split_on_conflict\": " << splitOnConflictOf(cfg.primitive, 0)
      << ", \"core_class_partitioned\": " << classPartitionedOf(cfg.primitive, 0)
      << "},\n";
    j << "  \"bins\": [\n";
    for (size_t i = 0; i < stats.size(); ++i) {
        j << "    " << binJson(stats[i], ignore_unobserved) << (i + 1 < stats.size() ? "," : "") << "\n";
    }
    j << "  ],\n";
    j << "  \"aggregate\": {\"frames\": " << agg_frames << ", \"bins\": " << stats.size()
      << ", \"process_ms_mean\": " << jsonNum(agg_ms_mean) << ", \"process_ms_max\": " << jsonNum(agg_ms_max)
      << ", \"primitives_per_frame\": " << jsonNum(agg_prims_mean) << ", \"cells\": " << agg_cells
      << ",\n     \"metrics\": " << metricsJson(ignore_unobserved ? agg_obs : agg_all)
      << ",\n     \"metrics_observed\": " << metricsJson(agg_obs)
      << ",\n     \"metrics_all\": " << metricsJson(agg_all)
      << ",\n     \"ece_bins\": {\"n\": " << jsonList(std::vector<long long>(agg.ece_n.begin(), agg.ece_n.end()), jsonInt)
      << ", \"confidence_sum\": " << jsonList(std::vector<double>(agg.ece_conf_sum.begin(), agg.ece_conf_sum.end()), jsonNum)
      << ", \"correct\": " << jsonList(std::vector<long long>(agg.ece_correct.begin(), agg.ece_correct.end()), jsonInt)
      << "},\n     \"score_histograms\": {\"vacuity\": " << agg.vacuity.json()
      << ",\n       \"conflict\": " << agg.conflict.json()
      << ",\n       \"conflict_point\": " << agg.from_points.json()
      << ",\n       \"conflict_space\": " << agg.from_space.json()
      << ",\n       \"conflict_time\": " << agg.from_time.json()
      << ",\n       \"total\": " << agg.total.json()
      << ",\n       \"maxprob\": " << agg.maxprob.json()
      << ",\n       \"hazard\": " << agg.hazard.json() << "}}\n";
    j << "}\n";

    std::ofstream out(opt.out_path);
    if (!out) { std::cerr << "cannot write " << opt.out_path << "\n"; return 1; }
    out << j.str();
    if (!opt.quiet) std::printf("results -> %s\n", opt.out_path.c_str());

    return 0;
}

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {  // for example two settings that exclude each other
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
