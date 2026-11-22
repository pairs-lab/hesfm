/**
 * @file semantic_model.cpp
 * @brief Semantic input models and mapper frames of the HELIX simulator.
 * @author Anonymous Authors
 * @date 2026
 */

#include "helix_sim/semantic_model.h"

#include "helix_sim/bank.h"
#include "helix_sim/json_min.h"
#include "helix_sim/noise_pool.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>

namespace helix_sim {

// =============================================================================
// M0 oracle
// =============================================================================

OracleModel::OracleModel(double vacuity)
    : vacuity_(std::min(std::max(vacuity, 1e-6), 1.0)),
      peak_alpha_(static_cast<float>(1.0 + kNumSun37 / vacuity_ - kNumSun37)) {}

bool OracleModel::alpha(const RenderedFrame& frame, int pixel, float* alpha) {
    const uint8_t label = frame.label[static_cast<std::size_t>(pixel)];
    if (label >= kNumSun37) {
        ++num_ignore_;
        return false;
    }
    std::fill(alpha, alpha + kNumSun37, 1.0f);
    alpha[label] = peak_alpha_;
    ++num_points_;
    return true;
}

std::string OracleModel::describeJson() const {
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "{\"model\": \"oracle\", \"is_oracle\": true, \"vacuity\": %.6f, "
                  "\"peak_alpha\": %.6f, \"points\": %lld, \"ignore_pixels\": %lld}",
                  vacuity_, static_cast<double>(peak_alpha_), num_points_, num_ignore_);
    return buf;
}

std::unique_ptr<SemanticModel> makeSemanticModel(const SemanticModelConfig& config,
                                                 std::string* error, const Scene* scene) {
    if (config.model == "oracle" || config.model == "M0") {
        if (!(config.oracle_vacuity > 0.0) || config.oracle_vacuity > 1.0) {
            if (error != nullptr) {
                *error = "oracle vacuity must be in (0, 1]";
            }
            return nullptr;
        }
        return std::make_unique<OracleModel>(config.oracle_vacuity);
    }
    if (config.model == "pool" || config.model == "M1p") {
        if (config.pool_path.empty()) {
            if (error != nullptr) {
                *error = "the pool model needs a noise pool file (--pool)";
            }
            return nullptr;
        }
        auto pool = std::make_shared<NoisePool>();
        if (!pool->load(config.pool_path, error)) {
            return nullptr;
        }
        const std::size_t slash = config.pool_path.find_last_of('/');
        auto model = std::make_unique<PoolModel>(
            pool, config.pool_seed,
            slash == std::string::npos ? config.pool_path : config.pool_path.substr(slash + 1));
        JsonValue meta;
        if (parseJsonFile(config.pool_path + ".json", meta, nullptr)) {
            const JsonValue* v = meta.find("sha256");
            model->json_check = (v != nullptr && v->string == pool->sha256()) ? "match" : "mismatch";
        }
        return model;
    }
    if (config.model == "bank" || config.model == "M2") {
        if (scene == nullptr) {
            if (error != nullptr) {
                *error = "the bank model needs the scene";
            }
            return nullptr;
        }
        if (config.bank_path.empty()) {
            if (error != nullptr) {
                *error = "the bank model needs a bank file (--bank-dir)";
            }
            return nullptr;
        }
        auto bank = std::make_shared<EvidenceBank>();
        if (!bank->load(config.bank_path, scene->numVertices(), error)) {
            return nullptr;
        }
        const std::size_t slash = config.bank_path.find_last_of('/');
        auto model = std::make_unique<BankModel>(
            bank, *scene,
            slash == std::string::npos ? config.bank_path : config.bank_path.substr(slash + 1));
        JsonValue meta;
        if (parseJsonFile(config.bank_path + ".json", meta, nullptr)) {
            if (const JsonValue* v = meta.find("checkpoint_sha256")) {
                model->checkpoint_sha256 = v->string;
            }
            if (const JsonValue* v = meta.find("frame_step")) {
                model->frame_step = static_cast<int>(v->number);
            }
            if (const JsonValue* v = meta.find("frames_used")) {
                model->frames_used = static_cast<int>(v->number);
            }
            if (const JsonValue* v = meta.find("bank_sha256")) {
                model->json_check = v->string == bank->sha256() ? "match" : "mismatch";
            }
        }
        return model;
    }
    if (error != nullptr) {
        *error = "unknown semantic model: " + config.model;
    }
    return nullptr;
}

// =============================================================================
// Mapper frame
// =============================================================================

void buildMapperFrame(const RenderedFrame& frame, SemanticModel& model, const Scene* scene,
                      uint32_t index, double timestamp, MapperFrame& out,
                      FrameBuildStats* stats) {
    const int num_classes = model.numClasses();
    out.index = index;
    out.timestamp = timestamp;
    out.num_classes = num_classes;
    out.origin = {{static_cast<float>(frame.origin.x()), static_cast<float>(frame.origin.y()),
                   static_cast<float>(frame.origin.z())}};
    out.xyz.clear();
    out.alpha.clear();
    out.gt.clear();
    out.rgb.clear();
    out.pixel.clear();
    out.xyz.reserve(frame.returns.size() * 3);
    out.alpha.reserve(frame.returns.size() * static_cast<std::size_t>(num_classes));
    out.gt.reserve(frame.returns.size());
    out.rgb.reserve(frame.returns.size() * 3);
    out.pixel.reserve(frame.returns.size());

    FrameBuildStats local;
    local.returns = static_cast<int>(frame.returns.size());
    std::vector<float> alpha(static_cast<std::size_t>(num_classes));
    const bool have_colours =
        scene != nullptr && scene->colors.size() == scene->vertices.size();

    model.beginFrame(frame);
    for (const int32_t pixel : frame.returns) {
        const std::size_t i = static_cast<std::size_t>(pixel);
        if (!model.alpha(frame, pixel, alpha.data())) {
            ++local.no_semantic;
            continue;
        }
        const Eigen::Vector3f& p = frame.point_noisy[i];
        out.xyz.push_back(p.x());
        out.xyz.push_back(p.y());
        out.xyz.push_back(p.z());
        out.alpha.insert(out.alpha.end(), alpha.begin(), alpha.end());
        out.gt.push_back(frame.label[i]);
        const int32_t vertex = frame.vertex[i];
        if (have_colours && vertex >= 0) {
            const auto& c = scene->colors[static_cast<std::size_t>(vertex)];
            out.rgb.insert(out.rgb.end(), c.begin(), c.end());
        } else {
            out.rgb.insert(out.rgb.end(), 3, static_cast<uint8_t>(0));
        }
        out.pixel.push_back(pixel);
        ++local.semantic_points;
    }
    if (stats != nullptr) {
        *stats = local;
    }
}

// =============================================================================
// .hbf
// =============================================================================

namespace {

template <typename T>
void put(std::ofstream& out, const T* data, std::size_t count) {
    out.write(reinterpret_cast<const char*>(data),
              static_cast<std::streamsize>(sizeof(T) * count));
}

template <typename T>
bool get(std::ifstream& in, T* data, std::size_t count) {
    in.read(reinterpret_cast<char*>(data), static_cast<std::streamsize>(sizeof(T) * count));
    return static_cast<std::size_t>(in.gcount()) == sizeof(T) * count;
}

bool fail(std::string* error, const std::string& message) {
    if (error != nullptr) {
        *error = message;
    }
    return false;
}

}  // namespace

bool writeHbf(const std::string& path, const MapperFrame& frame, std::string* error) {
    const uint32_t n = frame.numPoints();
    const uint32_t c = static_cast<uint32_t>(frame.num_classes);
    if (frame.xyz.size() != static_cast<std::size_t>(n) * 3 ||
        frame.alpha.size() != static_cast<std::size_t>(n) * c ||
        frame.rgb.size() != static_cast<std::size_t>(n) * 3) {
        return fail(error, "inconsistent frame arrays for " + path);
    }
    const std::string tmp = path + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary);
        if (!out) {
            return fail(error, "cannot write " + tmp);
        }
        out.write("HBF1", 4);
        put(out, &n, 1);
        put(out, &c, 1);
        put(out, &frame.index, 1);
        put(out, &frame.timestamp, 1);
        put(out, frame.origin.data(), 3);
        put(out, frame.xyz.data(), frame.xyz.size());
        put(out, frame.alpha.data(), frame.alpha.size());
        put(out, frame.gt.data(), frame.gt.size());
        put(out, frame.rgb.data(), frame.rgb.size());
        out.close();
        if (!out) {
            return fail(error, "write failed: " + tmp);
        }
    }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        return fail(error, "cannot rename " + tmp);
    }
    return true;
}

bool readHbf(const std::string& path, MapperFrame& frame, std::string* error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return fail(error, "cannot open " + path);
    }
    char magic[4];
    uint32_t n = 0;
    uint32_t c = 0;
    if (!get(in, magic, 4) || std::memcmp(magic, "HBF1", 4) != 0) {
        return fail(error, "bad magic in " + path);
    }
    if (!get(in, &n, 1) || !get(in, &c, 1) || !get(in, &frame.index, 1) ||
        !get(in, &frame.timestamp, 1) || !get(in, frame.origin.data(), 3)) {
        return fail(error, "truncated header in " + path);
    }
    if (c == 0 || c > 1024) {
        return fail(error, "implausible class count in " + path);
    }
    const std::streamoff header_end = in.tellg();
    in.seekg(0, std::ios::end);
    const std::streamoff file_end = in.tellg();
    in.seekg(header_end, std::ios::beg);
    const uint64_t want = static_cast<uint64_t>(n) * (12ULL + 4ULL * c + 1ULL + 3ULL);
    if (!in || file_end < header_end || static_cast<uint64_t>(file_end - header_end) != want) {
        return fail(error, "size mismatch in " + path);
    }
    frame.num_classes = static_cast<int>(c);
    frame.xyz.resize(static_cast<std::size_t>(n) * 3);
    frame.alpha.resize(static_cast<std::size_t>(n) * c);
    frame.gt.resize(n);
    frame.rgb.resize(static_cast<std::size_t>(n) * 3);
    frame.pixel.clear();
    if (!get(in, frame.xyz.data(), frame.xyz.size()) ||
        !get(in, frame.alpha.data(), frame.alpha.size()) ||
        !get(in, frame.gt.data(), frame.gt.size()) ||
        !get(in, frame.rgb.data(), frame.rgb.size())) {
        return fail(error, "truncated payload in " + path);
    }
    return true;
}

}  // namespace helix_sim
