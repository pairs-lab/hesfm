/**
 * @file mapper_adapter.cpp
 * @brief In-process HESFM mapper for the HELIX teleport simulator.
 * @author Anonymous Authors
 * @date 2026
 *
 * applyMapperOverride, buildPoints and the body of insert() are copied from
 * src/tools/hesfm_benchmark.cpp (applyOverride, buildPoints, processFrame) so
 * that the published benchmark binary stays byte-identical.
 */

#include "helix_sim/mapper_adapter.h"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>

namespace helix_sim {

namespace {

bool parseBool(const std::string& v, bool& out) {
    std::string s = v;
    std::transform(s.begin(), s.end(), s.begin(), ::tolower);
    if (s == "true" || s == "1" || s == "yes" || s == "on") {
        out = true;
        return true;
    }
    if (s == "false" || s == "0" || s == "no" || s == "off") {
        out = false;
        return true;
    }
    return false;
}

bool parseIntSet(const std::string& v, std::set<int>& out) {
    std::string s;
    for (char c : v) {
        if (c != '[' && c != ']' && c != ' ') {
            s += c;
        }
    }
    out.clear();
    if (s.empty()) {
        return true;
    }
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) {
            continue;
        }
        char* end = nullptr;
        const long x = std::strtol(tok.c_str(), &end, 10);
        if (*end != '\0') {
            return false;
        }
        out.insert(static_cast<int>(x));
    }
    return true;
}

inline bool finite3(const float* p) {
    return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
}

uint64_t packKey(const hesfm::HelixMapView::Key& k) {
    const uint64_t off = 1ULL << 20;
    return ((static_cast<uint64_t>(static_cast<int64_t>(k.x) + static_cast<int64_t>(off)) &
             0x1FFFFFULL) << 42) |
           ((static_cast<uint64_t>(static_cast<int64_t>(k.y) + static_cast<int64_t>(off)) &
             0x1FFFFFULL) << 21) |
           (static_cast<uint64_t>(static_cast<int64_t>(k.z) + static_cast<int64_t>(off)) &
            0x1FFFFFULL);
}

}  // namespace

// =============================================================================
// Overrides
// =============================================================================

bool applyMapperOverride(hesfm::HESFMConfig& cfg, const std::string& key,
                         const std::string& val, std::string& err) {
    using namespace hesfm;
    auto D = [&](double& f) {
        char* e = nullptr;
        f = std::strtod(val.c_str(), &e);
        if (*e) { err = "bad number"; return false; }
        return true;
    };
    auto I = [&](int& f) {
        char* e = nullptr;
        f = static_cast<int>(std::strtol(val.c_str(), &e, 10));
        if (*e) { err = "bad int"; return false; }
        return true;
    };
    auto B = [&](bool& f) {
        if (!parseBool(val, f)) { err = "bad bool"; return false; }
        return true;
    };
    auto S = [&](std::set<int>& f) {
        if (!parseIntSet(val, f)) { err = "bad int list"; return false; }
        return true;
    };

    const std::size_t dot = key.find('.');
    if (dot == std::string::npos) {
        err = "expected section.key";
        return false;
    }
    const std::string sec = key.substr(0, dot);
    const std::string k = key.substr(dot + 1);

    if (sec == "uncertainty") {
        auto& u = cfg.uncertainty;
        if (k == "fusion_mode") {
            std::string s = val;
            std::transform(s.begin(), s.end(), s.begin(), ::tolower);
            if (s == "dst") {
                u.fusion_mode = FusionMode::DST;
            } else if (s == "averaging" || s == "avg" || s == "linear" || s == "sum") {
                u.fusion_mode = FusionMode::AVERAGING;
            } else {
                err = "fusion_mode must be dst|averaging";
                return false;
            }
            return true;
        }
        if (k == "use_evidential") return B(u.use_evidential);
        if (k == "use_coherence") return B(u.use_coherence);
        if (k == "use_geometric") return B(u.use_geometric);
        if (k == "use_temporal") return B(u.use_temporal);
        if (k == "evidential_coherence") return B(u.evidential_coherence);
        if (k == "evidential_temporal") return B(u.evidential_temporal);
    } else if (sec == "primitives" || sec == "primitive") {
        auto& p = cfg.primitive;
        if (k == "target_primitives") return I(p.target_primitives);
        if (k == "min_points_per_primitive") return I(p.min_points_per_primitive);
        if (k == "conflict_threshold") return D(p.conflict_threshold);
        if (k == "class_partitioned") return B(p.class_partitioned);
        if (k == "split_on_conflict") return B(p.split_on_conflict);
        if (k == "random_seed") {
            int v = 0;
            if (!I(v)) return false;
            p.random_seed = v;
            return true;
        }
    } else if (sec == "kernel") {
        auto& kc = cfg.kernel;
        if (k == "max_support_radius") return D(kc.max_support_radius);
        if (k == "traversable_classes") return S(kc.traversable_classes);
    } else if (sec == "map") {
        auto& m = cfg.map;
        if (k == "resolution") return D(m.resolution);
        if (k == "evidential_ema_decay") return D(m.evidential_ema_decay);
        if (k == "max_cells") {
            int v = 0;
            if (!I(v)) return false;
            m.max_cells = v > 0 ? static_cast<std::size_t>(v) : 0u;
            return true;
        }
    } else if (sec == "functional") {
        auto& f = cfg.functional;
        if (k == "enable") return B(f.enable);
        if (k == "environment") {
            std::string s = val;
            std::transform(s.begin(), s.end(), s.begin(), ::tolower);
            f.environment = (s == "outdoor" || s == "offroad" || s == "off-road")
                                ? Environment::OUTDOOR : Environment::INDOOR;
            return true;
        }
        if (k == "traversable_classes") return S(f.traversable_classes);
        if (k == "obstacle_classes") return S(f.obstacle_classes);
        if (k == "lambda_u") return D(f.lambda_u);
        if (k == "lambda_delta") return D(f.lambda_delta);
    } else if (sec == "sensor") {
        auto& s = cfg.processing.sensor_model;
        if (k == "min_range") return D(s.min_range);
        if (k == "max_range") return D(s.max_range);
    }
    err = "unknown override key";
    return false;
}

bool loadMapperSettings(const std::string& base_config_path, const OverrideList& overrides,
                        int num_classes, MapperSettings& settings, std::string* error) {
    auto fail = [&](const std::string& message) {
        if (error != nullptr) {
            *error = message;
        }
        return false;
    };
    settings = MapperSettings();
    settings.base_config_path = base_config_path;
    settings.overrides = overrides;
    hesfm::HESFMConfig& cfg = settings.config;

    // hesfm_benchmark: MapConfig::max_cells is not part of loadFromYAML and
    // its default would prune; the benchmark defaults to unbounded.
    cfg.map.max_cells = 0;
    if (!cfg.loadFromYAML(base_config_path)) {
        return fail("failed to load config " + base_config_path);
    }
    try {
        const YAML::Node root = YAML::LoadFile(base_config_path);
        if (root["map"] && root["map"]["max_cells"]) {
            const long long v = root["map"]["max_cells"].as<long long>();
            cfg.map.max_cells = v > 0 ? static_cast<std::size_t>(v) : 0u;
        }
        if (root["uncertainty"] && root["uncertainty"]["max_density"]) {
            cfg.uncertainty.max_density = root["uncertainty"]["max_density"].as<double>();
        }
        if (root["uncertainty"] && root["uncertainty"]["temporal_resolution"]) {
            cfg.uncertainty.temporal_resolution =
                root["uncertainty"]["temporal_resolution"].as<double>();
        }
        if (root["primitives"] && root["primitives"]["kmeans_max_iter"]) {
            cfg.primitive.kmeans_max_iter = root["primitives"]["kmeans_max_iter"].as<int>();
        }
        if (root["primitives"] && root["primitives"]["kmeans_tolerance"]) {
            cfg.primitive.kmeans_tolerance = root["primitives"]["kmeans_tolerance"].as<double>();
        }
        if (const YAML::Node b = root["benchmark"]) {
            if (b["drop_top_uncertain_pct"]) {
                settings.drop_top_uncertain_pct = b["drop_top_uncertain_pct"].as<double>();
            }
            // hesfm_benchmark routes benchmark.class_partitioned_clustering
            // to PrimitiveConfig::class_partitioned.
            if (b["class_partitioned_clustering"]) {
                cfg.primitive.class_partitioned = b["class_partitioned_clustering"].as<bool>();
            }
        }
    } catch (const YAML::Exception& e) {
        return fail(std::string("reading ") + base_config_path + ": " + e.what());
    }

    for (const auto& kv : overrides) {
        if (kv.first == "benchmark.light_map") {
            if (kv.second != "true" && kv.second != "false") {
                return fail("benchmark.light_map wants true or false");
            }
            settings.light_map = kv.second == "true";
            continue;
        }
        if (kv.first == "benchmark.drop_top_uncertain_pct") {
            char* end = nullptr;
            settings.drop_top_uncertain_pct = std::strtod(kv.second.c_str(), &end);
            if (*end != '\0') {
                return fail("override " + kv.first + "=" + kv.second + ": bad number");
            }
            continue;
        }
        std::string err;
        if (!applyMapperOverride(cfg, kv.first, kv.second, err)) {
            return fail("override " + kv.first + "=" + kv.second + ": " + err);
        }
    }
    if (settings.drop_top_uncertain_pct < 0.0 || settings.drop_top_uncertain_pct >= 1.0) {
        return fail("drop_top_uncertain_pct must be in [0, 1)");
    }
    cfg.uncertainty.normalizeWeights();

    // Class count comes from the frames, as in hesfm_benchmark.
    cfg.map.num_classes = num_classes;
    cfg.primitive.num_classes = num_classes;
    cfg.map.prior_prob = 1.0 / static_cast<double>(std::max(num_classes, 1));
    return true;
}

// =============================================================================
// Bounds
// =============================================================================

MapBounds startCentredBounds(const Eigen::Vector3d& start, double margin_xy, double z_min,
                             double z_max, double resolution) {
    const Eigen::Vector3d lo(start.x() - margin_xy, start.y() - margin_xy, z_min);
    const Eigen::Vector3d hi(start.x() + margin_xy, start.y() + margin_xy, z_max);
    MapBounds b;
    for (int k = 0; k < 3; ++k) {
        // Snap outwards to the lattice; the small slack keeps a face that is
        // already on the lattice where it is.
        const double i_lo = std::floor(lo[k] / resolution + 1e-9);
        const double i_hi = std::ceil(hi[k] / resolution - 1e-9);
        b.origin[k] = i_lo * resolution;
        b.size[k] = (i_hi - i_lo) * resolution;
    }
    return b;
}

void FrameBoundsAccumulator::add(const MapperFrame& fr) {
    for (int k = 0; k < 3; ++k) {
        min_[k] = std::min(min_[k], static_cast<double>(fr.origin[k]));
        max_[k] = std::max(max_[k], static_cast<double>(fr.origin[k]));
    }
    const std::size_t n = fr.numPoints();
    for (std::size_t p = 0; p < n; ++p) {
        const float* q = &fr.xyz[p * 3];
        if (!finite3(q)) {
            continue;
        }
        for (int k = 0; k < 3; ++k) {
            min_[k] = std::min(min_[k], static_cast<double>(q[k]));
            max_[k] = std::max(max_[k], static_cast<double>(q[k]));
        }
    }
}

MapBounds FrameBoundsAccumulator::bounds(double margin) const {
    MapBounds b;
    // Same arithmetic as hesfm_benchmark's makePipeline.
    b.origin = Eigen::Vector3d(min_.x() - margin, min_.y() - margin, min_.z() - margin);
    b.size = Eigen::Vector3d((max_.x() - min_.x()) + 2 * margin,
                             (max_.y() - min_.y()) + 2 * margin,
                             (max_.z() - min_.z()) + 2 * margin);
    return b;
}

// =============================================================================
// Snapshot
// =============================================================================

MapSnapshot::ClassTop3 classTop3(const Eigen::VectorXd& probabilities) {
    MapSnapshot::ClassTop3 top;
    for (int c = 0; c < static_cast<int>(probabilities.size()); ++c) {
        const double p = probabilities(c);
        if (!(p >= 0.0)) {
            continue;  // NaN
        }
        // Strictly larger: a tie keeps the lower class id in front.
        int slot = 3;
        while (slot > 0 && (top.cls[slot - 1] < 0 || p > top.p[slot - 1])) {
            --slot;
        }
        if (slot >= 3) {
            continue;
        }
        for (int s = 2; s > slot; --s) {
            top.cls[s] = top.cls[s - 1];
            top.p[s] = top.p[s - 1];
        }
        top.cls[slot] = static_cast<int16_t>(c);
        top.p[slot] = static_cast<float>(p);
    }
    return top;
}

const MapSnapshot::ClassTop3* MapSnapshot::classTop3At(const Key& key) const {
    const auto it = class_top3.find(key);
    return it == class_top3.end() ? nullptr : &it->second;
}

float MapSnapshot::entropyAt(const Key& key) const {
    const auto it = entropy.find(key);
    return it == entropy.end() ? 1.0f : it->second;
}

float MapSnapshot::entropyAt(const Eigen::Vector3d& position) const {
    return entropyAt(view.keyOf(position));
}

MapQuery snapshotQuery(const MapSnapshot& snapshot) {
    return [&snapshot](const Eigen::Vector3d& centre, CellSample& sample) {
        const hesfm::HelixCell* cell = snapshot.view.at(centre);
        if (cell == nullptr) {
            return false;
        }
        sample.pred_class = cell->pred_class;
        sample.confidence = cell->confidence;
        sample.vacuity = cell->vacuity;
        sample.conflict = cell->conflict;
        return true;
    };
}

MapQuery semanticMapQuery(const hesfm::SemanticMap& map) {
    return [&map](const Eigen::Vector3d& centre, CellSample& sample) {
        bool observed = false;
        map.visitCell(centre, [&](const hesfm::MapCell& cell) {
            observed = cell.state.isObserved();
            if (observed) {
                sample.pred_class = cell.state.getPredictedClass();
                sample.confidence = cell.state.getConfidence();
                sample.vacuity = cell.vacuity;
                sample.conflict = cell.conflict;
            }
        });
        return observed;
    };
}

MapQuery semanticMapVacuityQuery(const hesfm::SemanticMap& map) {
    return [&map](const Eigen::Vector3d& centre, CellSample& sample) {
        bool observed = false;
        map.visitCell(centre, [&](const hesfm::MapCell& cell) {
            observed = cell.state.isObserved();
            if (observed) {
                sample = CellSample();
                sample.vacuity = cell.vacuity;
                sample.conflict = cell.conflict;
            }
        });
        return observed;
    };
}

std::string observationCountJson(const MapSnapshot& s) {
    const auto block = [&](const std::array<std::size_t, MapSnapshot::kObsBins>& hist,
                           long long sum, long long max) {
        char mean[32];
        std::snprintf(mean, sizeof(mean), "%.4f",
                      s.num_cells > 0 ? static_cast<double>(sum) / s.num_cells : 0.0);
        std::string out = std::string("{\"mean\": ") + mean + ", \"max\": " +
                          std::to_string(max) + ", \"hist\": [";
        for (std::size_t i = 0; i < hist.size(); ++i) {
            out += (i ? ", " : "") + std::to_string(hist[i]);
        }
        return out + "]}";
    };
    return "{\"cells\": " + std::to_string(s.num_cells) + ", \"num_obs\": " +
           block(s.num_obs_hist, s.num_obs_sum, s.num_obs_max) +
           ", \"mapper_observation_count\": " +
           block(s.mapper_obs_hist, s.mapper_obs_sum, s.mapper_obs_max) + "}";
}

bool writeMapCsv(const hesfm::SemanticMap& map, const std::string& path, std::string* error) {
    std::vector<std::string> rows;
    for (const auto& v : map.getCellViews()) {
        std::ostringstream row;
        row << v.x << ',' << v.y << ',' << v.z << ',' << static_cast<int>(v.pred_class) << ','
            << v.confidence << ',' << v.vacuity << ',' << v.conflict << ',' << v.trav << ','
            << v.obs << ',' << static_cast<int>(v.nav_cost);
        rows.push_back(row.str());
    }
    std::sort(rows.begin(), rows.end());
    std::ofstream out(path);
    if (!out) {
        if (error != nullptr) {
            *error = "cannot write " + path;
        }
        return false;
    }
    out << "x,y,z,label,conf,vacuity,conflict,f_trav,f_obs,nav_cost\n";
    for (const std::string& row : rows) {
        out << row << '\n';
    }
    out.close();
    if (!out) {
        if (error != nullptr) {
            *error = "cannot write " + path;
        }
        return false;
    }
    return true;
}

std::string mapDumpStepPath(const std::string& path, int step) {
    const std::string suffix = ".csv";
    std::string stem = path;
    if (stem.size() >= suffix.size() &&
        stem.compare(stem.size() - suffix.size(), suffix.size(), suffix) == 0) {
        stem.resize(stem.size() - suffix.size());
    }
    char number[32];
    std::snprintf(number, sizeof(number), "_step%03d.csv", step);
    return stem + number;
}

// =============================================================================
// Adapter
// =============================================================================

MapperAdapter::MapperAdapter(const MapperSettings& settings, const MapBounds& bounds)
    : settings_(settings), bounds_(bounds) {
    hesfm::HESFMConfig cfg = settings_.config;
    cfg.map.origin_x = bounds.origin.x();
    cfg.map.origin_y = bounds.origin.y();
    cfg.map.origin_z = bounds.origin.z();
    cfg.map.size_x = bounds.size.x();
    cfg.map.size_y = bounds.size.y();
    cfg.map.size_z = bounds.size.z();
    pipeline_ = std::make_unique<hesfm::HESFMPipeline>(cfg);
    // One traversable set drives map + kernel, as in hesfm_benchmark.
    traversable_ = cfg.functional.traversable_classes;
    if (!traversable_.empty()) {
        pipeline_->getMap().setTraversableClasses(traversable_);
        pipeline_->getKernel().setTraversableClasses(traversable_);
    }

    static std::atomic<uint64_t> adapters{0};
    id_ = ++adapters;
    aligned_ = true;
    for (int axis = 0; axis < 3; ++axis) {
        const double steps = bounds.origin[axis] / cfg.map.resolution;
        aligned_ = aligned_ && std::fabs(steps - std::round(steps)) < 1e-6;
    }
}

const hesfm::SemanticMap& MapperAdapter::map() const { return pipeline_->getMap(); }

std::size_t MapperAdapter::numCells() const {
    return settings_.light_map ? light_keys_.size() : pipeline_->getMap().getNumCells();
}

void MapperAdapter::buildPoints(const MapperFrame& fr, const std::set<int>& trav_set,
                                std::vector<hesfm::SemanticPoint>& pts, hesfm::Vector3d& origin) {
    const int C = fr.num_classes;
    const uint32_t n = fr.numPoints();
    origin = hesfm::Vector3d(fr.origin[0], fr.origin[1], fr.origin[2]);
    pts.clear();
    pts.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
        const float* p = &fr.xyz[static_cast<std::size_t>(i) * 3];
        if (!finite3(p)) {
            continue;
        }
        const float* a = &fr.alpha[static_cast<std::size_t>(i) * C];
        double S = 0.0;
        double amax = -1.0;
        int cls = 0;
        for (int c = 0; c < C; ++c) {
            double v = a[c];
            if (!std::isfinite(v) || v < 1.0) {
                v = 1.0;  // Dirichlet floor
            }
            S += v;
            if (v > amax) {
                amax = v;
                cls = c;
            }
        }
        if (!(S > 0.0)) {
            continue;
        }
        hesfm::SemanticPoint sp;
        sp.position = hesfm::Vector3d(p[0], p[1], p[2]);
        sp.semantic_class = cls;
        sp.semantic_confidence = static_cast<float>(amax / S);
        sp.uncertainty_semantic = static_cast<double>(C) / S;
        sp.uncertainty_total = sp.uncertainty_semantic;  // overwritten by the decomposer
        sp.evidence.resize(C);
        for (int c = 0; c < C; ++c) {
            sp.evidence[c] = std::max(0.0, static_cast<double>(a[c]) - 1.0);
        }
        sp.depth = (sp.position - origin).norm();
        const uint8_t* rgb = &fr.rgb[static_cast<std::size_t>(i) * 3];
        sp.r = rgb[0];
        sp.g = rgb[1];
        sp.b = rgb[2];
        sp.timestamp = fr.timestamp;
        sp.is_traversable = trav_set.count(cls) > 0;
        pts.push_back(std::move(sp));
    }
}

void MapperAdapter::insertLight(const MapperFrame& frame) {
    const std::size_t classes = static_cast<std::size_t>(frame.num_classes);
    std::vector<Eigen::Vector3f> points(frame.numPoints());
    std::vector<uint8_t> labels(frame.numPoints());
    for (std::size_t i = 0; i < points.size(); ++i) {
        points[i] = Eigen::Vector3f(frame.xyz[3 * i], frame.xyz[3 * i + 1], frame.xyz[3 * i + 2]);
        const float* a = &frame.alpha[i * classes];
        labels[i] = static_cast<uint8_t>(std::max_element(a, a + classes) - a);
    }
    insertSurface(Eigen::Vector3d(frame.origin[0], frame.origin[1], frame.origin[2]), points, labels);
}

void MapperAdapter::insertSurface(const Eigen::Vector3d& sensor, const std::vector<Eigen::Vector3f>& points,
                                  const std::vector<uint8_t>& labels) {
    const double resolution = settings_.config.map.resolution;
    ++num_frames_;
    for (std::size_t i = 0; i < points.size(); ++i) {
        if (!points[i].allFinite()) {
            continue;
        }
        const int8_t cls = static_cast<int8_t>(labels[i]);
        const MapSnapshot::Key key = hesfm::helixVoxelKeyOf(points[i].cast<double>(), resolution);
        LightCell& cell = light_.at(key);
        if (cell.votes == 0) {
            cell.cls = cls;
            cell.votes = 1;
        } else {
            cell.votes += cell.cls == cls ? 1 : -1;
        }
        if (cell.last_frame == num_frames_) {
            continue;
        }
        if (cell.last_frame == 0) {
            light_keys_.push_back(key);
        }
        cell.last_frame = num_frames_;
        if (cell.frames < std::numeric_limits<uint16_t>::max()) {
            ++cell.frames;
        }
        const Eigen::Vector3d centre((key.x + 0.5) * resolution, (key.y + 0.5) * resolution,
                                     (key.z + 0.5) * resolution);
        cell.view_mask |= (1u << hesfm::helixViewBin(sensor, centre));
        changed_cells_.push_back(centre);
        if (snapshot_calls_ > 0) {
            changed_keys_.insert(key);
        }
    }
}

void MapperAdapter::clearSurface() {
    light_.clear();
    light_keys_.clear();
    changed_cells_.clear();
    changed_keys_.clear();
    num_frames_ = 0;
    snapshot_calls_ = 0;
}

void MapperAdapter::snapshotLight(MapSnapshot& out) {
    const double resolution = settings_.config.map.resolution;
    const bool update =
        snapshot_calls_ > 0 && out.adapter_id == id_ && out.adapter_call == snapshot_calls_;
    std::vector<MapSnapshot::Key> keys;
    if (update) {
        keys.assign(changed_keys_.begin(), changed_keys_.end());
    } else {
        if (std::fabs(out.view.resolution() - resolution) > 1e-12) {
            out.view = hesfm::HelixMapView(resolution);
        }
        out.view.clear();
        out.entropy.clear();
        out.class_top3.clear();
        keys = light_keys_;
    }
    changed_keys_.clear();
    std::sort(keys.begin(), keys.end(), [](const MapSnapshot::Key& a, const MapSnapshot::Key& b) {
        return packKey(a) < packKey(b);
    });
    for (const MapSnapshot::Key& key : keys) {
        const LightCell& c = *light_.find(key);
        hesfm::HelixCell cell;
        cell.pred_class = c.cls;
        cell.confidence = static_cast<float>(1.0 - settings_.light_vacuity);
        cell.vacuity = static_cast<float>(settings_.light_vacuity);
        cell.nav_cost = traversable_.count(c.cls) > 0 ? 0 : 100;
        cell.num_obs = c.frames;
        cell.view_mask = c.view_mask;
        out.view.upsert(out.view.centerOf(key), cell);
    }
    out.view.finalize();
    out.num_cells = out.view.size();
    out.vacuity_sum = out.view.totalVacuity();
    out.cells_written = keys.size();
    out.adapter_id = id_;
    out.adapter_call = ++snapshot_calls_;
}

InsertStats MapperAdapter::insert(const MapperFrame& frame) {
    InsertStats stats;
    if (settings_.light_map) {
        const auto start = std::chrono::steady_clock::now();
        insertLight(frame);
        stats.points = static_cast<int>(frame.numPoints());
        stats.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                       .count();
        return stats;
    }
    hesfm::Vector3d origin;
    buildPoints(frame, traversable_, points_, origin);
    stats.points = static_cast<int>(points_.size());
    ++num_frames_;
    if (points_.empty()) {
        return stats;  // hesfm_benchmark skips an empty frame
    }
    const auto t0 = std::chrono::steady_clock::now();
    hesfm::HESFMPipeline& pipeline = *pipeline_;
    const double drop = settings_.drop_top_uncertain_pct;
    if (drop <= 0.0) {
        stats.primitives = pipeline.process(points_, origin);
        stats.primitives_built = stats.primitives;
    } else {
        // hesfm_benchmark processFrame with the per-frame percentile gate.
        pipeline.getUncertaintyDecomposer().processPointCloud(points_, origin);
        const auto& pc = pipeline.getConfig().primitive;
        const bool rebuild =
            !pc.use_incremental_updates || last_primitives_.empty() ||
            (pc.full_rebuild_interval > 0 && processed_ > 0 &&
             processed_ % static_cast<std::size_t>(pc.full_rebuild_interval) == 0);
        last_primitives_ = rebuild
            ? pipeline.getPrimitiveBuilder().buildPrimitives(points_)
            : pipeline.getPrimitiveBuilder().updatePrimitives(last_primitives_, points_,
                                                              pc.incremental_max_distance);
        const hesfm::FunctionalLayer& fl = pipeline.getMap().getFunctionalLayer();
        for (auto& g : last_primitives_) {
            g.functional = fl.compute(g.class_probabilities, g.uncertainty, g.conflict);
        }
        stats.primitives_built = static_cast<int>(last_primitives_.size());
        std::vector<hesfm::GaussianPrimitive> kept;
        if (!last_primitives_.empty()) {
            std::vector<double> u;
            u.reserve(last_primitives_.size());
            for (const auto& g : last_primitives_) {
                u.push_back(g.uncertainty);
            }
            const std::size_t k =
                static_cast<std::size_t>(std::floor((1.0 - drop) * (u.size() - 1)));
            std::nth_element(u.begin(), u.begin() + static_cast<std::ptrdiff_t>(k), u.end());
            const double thr = u[k];
            kept.reserve(last_primitives_.size());
            for (const auto& g : last_primitives_) {
                if (g.uncertainty <= thr) {
                    kept.push_back(g);
                }
            }
        }
        pipeline.getMap().update(kept, pipeline.getKernel());
        ++processed_;
        stats.primitives = static_cast<int>(kept.size());
    }
    stats.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                   .count();

    // One more frame for every cell this update touched. The mapper's own
    // observation_count counts kernel updates (several per frame), so the
    // frames are counted here, from the map's dirty set.
    // The same cells also record the side they were seen from: the view bin
    // of the look from this frame's sensor position (hesfm::helixViewBin).
    const double resolution = settings_.config.map.resolution;
    const Eigen::Vector3d sensor(origin.x(), origin.y(), origin.z());
    for (const hesfm::SemanticMap::CellView& v : pipeline.getMap().popDirtyViews()) {
        const Eigen::Vector3d centre(v.x, v.y, v.z);
        const MapSnapshot::Key key = hesfm::helixVoxelKeyOf(centre, resolution);
        uint16_t& frames = frame_counts_[key];
        if (frames < std::numeric_limits<uint16_t>::max()) {
            ++frames;
        }
        view_masks_[key] |= (1u << hesfm::helixViewBin(sensor, centre));
        changed_cells_.push_back(centre);
        if (snapshot_calls_ > 0) {
            changed_keys_.insert(key);
        }
    }
    return stats;
}

void MapperAdapter::takeChangedCells(std::vector<Eigen::Vector3d>& out) {
    out.insert(out.end(), changed_cells_.begin(), changed_cells_.end());
    changed_cells_.clear();
}

bool MapperAdapter::mayHavePruned() const {
    const std::size_t limit = settings_.config.map.max_cells;
    return limit > 0 && numCells() >= limit;
}

uint32_t MapperAdapter::viewMask(const MapSnapshot::Key& key) const {
    const auto it = view_masks_.find(key);
    return it == view_masks_.end() ? 0u : it->second;
}

uint16_t MapperAdapter::frameCount(const MapSnapshot::Key& key) const {
    const auto it = frame_counts_.find(key);
    return it == frame_counts_.end() ? static_cast<uint16_t>(0) : it->second;
}

void MapperAdapter::snapshot(MapSnapshot& out) {
    if (settings_.light_map) {
        snapshotLight(out);
        return;
    }
    const hesfm::SemanticMap& map = pipeline_->getMap();
    const double resolution = settings_.config.map.resolution;
    // Pruned cells are not in the dirty set, so a map at its size limit is
    // copied as a whole.
    const bool update = aligned_ && !mayHavePruned() && snapshot_calls_ > 0 &&
                        out.adapter_id == id_ && out.adapter_call == snapshot_calls_;
    if (!update) {
        if (std::fabs(out.view.resolution() - resolution) > 1e-12) {
            out.view = hesfm::HelixMapView(resolution);
        }
        out.view.clear();
        out.entropy.clear();
        out.class_top3.clear();
        records_.clear();
    }

    // The cells to write: those changed since the last snapshot, or all.
    struct Item {
        CellRecord record;
        MapSnapshot::Key key;
        MapSnapshot::ClassTop3 top3;
    };
    std::vector<Item> items;
    const auto add = [&](const hesfm::MapCell& c) {
        Item item;
        item.key = out.view.keyOf(c.position);
        item.record.packed = packKey(item.key);
        // The mapper's own counter, for the log only.
        item.record.mapper_updates = c.state.observation_count;
        hesfm::HelixCell& cell = item.record.cell;
        cell.pred_class = static_cast<int8_t>(c.state.getPredictedClass());
        cell.confidence = static_cast<float>(c.state.getConfidence());
        cell.vacuity = static_cast<float>(c.vacuity);
        cell.conflict = static_cast<float>(c.conflict);
        cell.nav_cost = c.nav_cost;
        // For the entropy baselines; the top-3 classes are for SSMI.
        const double h = c.state.getNormalizedEntropy();
        cell.entropy =
            static_cast<float>(std::isfinite(h) ? std::min(std::max(h, 0.0), 1.0) : 1.0);
        item.top3 = classTop3(c.state.getProbabilities());
        cell.num_obs = frameCount(item.key);  // frames, not the mapper's kernel updates
        cell.view_mask = viewMask(item.key);  // the sides those frames saw it from
        items.push_back(item);
    };
    if (update) {
        items.reserve(changed_keys_.size());
        for (const MapSnapshot::Key& key : changed_keys_) {
            map.visitCell(out.view.centerOf(key), add);
        }
    } else {
        items.reserve(map.getNumCells());
        map.visitCells(add);
    }
    changed_keys_.clear();
    std::sort(items.begin(), items.end(),
              [](const Item& a, const Item& b) { return a.record.packed < b.record.packed; });

    // Put them into the copy and into the sorted records.
    std::vector<CellRecord> merged;
    merged.reserve(records_.size() + items.size());
    std::size_t next = 0;
    for (const Item& item : items) {
        out.view.upsert(out.view.centerOf(item.key), item.record.cell);
        out.entropy[item.key] = item.record.cell.entropy;
        out.class_top3[item.key] = item.top3;
        while (next < records_.size() && records_[next].packed < item.record.packed) {
            merged.push_back(records_[next++]);
        }
        if (next < records_.size() && records_[next].packed == item.record.packed) {
            ++next;  // replaced
        }
        merged.push_back(item.record);
    }
    merged.insert(merged.end(), records_.begin() + static_cast<std::ptrdiff_t>(next),
                  records_.end());
    records_.swap(merged);
    out.view.finalize();

    // Sums in sorted key order: no hash order reaches them.
    out.vacuity_sum = 0.0;
    out.entropy_sum = 0.0;
    out.num_lethal = 0;
    out.num_high_vacuity = 0;
    out.num_free = 0;
    out.num_obs_hist.fill(0);
    out.mapper_obs_hist.fill(0);
    out.num_obs_max = 0;
    out.num_obs_sum = 0;
    out.mapper_obs_max = 0;
    out.mapper_obs_sum = 0;
    const auto bin = [](long long count) {
        return static_cast<std::size_t>(std::min<long long>(
            std::max<long long>(count, 0), static_cast<long long>(MapSnapshot::kObsBins) - 1));
    };
    for (const CellRecord& record : records_) {
        const hesfm::HelixCell& cell = record.cell;
        ++out.mapper_obs_hist[bin(record.mapper_updates)];
        out.mapper_obs_max = std::max(out.mapper_obs_max, record.mapper_updates);
        out.mapper_obs_sum += record.mapper_updates;
        ++out.num_obs_hist[bin(cell.num_obs)];
        out.num_obs_max = std::max<long long>(out.num_obs_max, cell.num_obs);
        out.num_obs_sum += cell.num_obs;
        out.entropy_sum += static_cast<double>(cell.entropy);
        out.vacuity_sum += static_cast<double>(cell.vacuity);
        out.num_high_vacuity += cell.vacuity > 0.25f ? 1U : 0U;
        out.num_lethal += cell.nav_cost >= 90 ? 1U : 0U;
        out.num_free += (cell.nav_cost >= 0 && cell.nav_cost <= 50) ? 1U : 0U;
    }
    out.num_cells = out.view.size();
    out.cells_written = items.size();
    out.adapter_id = id_;
    out.adapter_call = ++snapshot_calls_;
}

}  // namespace helix_sim
