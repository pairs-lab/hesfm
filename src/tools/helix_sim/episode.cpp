/**
 * @file episode.cpp
 * @brief One simulated episode: render -> semantic model -> mapper -> metrics.
 * @author Anonymous Authors
 * @date 2026
 */

#include "helix_sim/episode.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <set>
#include <sstream>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace helix_sim {

namespace {

using Clock = std::chrono::steady_clock;

constexpr double kCheckpointEps = 1e-9;  ///< [s] a frame this close before a checkpoint is at it

double msSince(const Clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::string fixed(double value, int digits) {
    if (!std::isfinite(value)) {
        return "null";
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", digits, value);
    return buf;
}

StageTiming stageTiming(const std::vector<StepRecord>& steps, double StepRecord::*field) {
    StageTiming t;
    for (const StepRecord& s : steps) {
        t.total += s.*field;
        t.max = std::max(t.max, s.*field);
    }
    t.mean = steps.empty() ? 0.0 : t.total / static_cast<double>(steps.size());
    return t;
}

std::string timingObject(const StageTiming& t) {
    return "{\"mean\": " + fixed(t.mean, 3) + ", \"max\": " + fixed(t.max, 3) +
           ", \"total\": " + fixed(t.total, 1) + "}";
}

std::string baseName(const std::string& path) {
    const std::size_t slash = path.find_last_of('/');
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

/// First line of a command's output, "" on failure.
std::string firstLineOf(const std::string& command) {
    FILE* pipe = popen(command.c_str(), "r");
    if (pipe == nullptr) {
        return "";
    }
    char buf[512];
    std::string line;
    if (std::fgets(buf, sizeof(buf), pipe) != nullptr) {
        line = buf;
    }
    pclose(pipe);
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) {
        line.pop_back();
    }
    return line;
}

}  // namespace

// =============================================================================
// Frame observers
// =============================================================================

std::vector<Eigen::Vector3f> FrameObservation::sensorPoints(
    const std::vector<Eigen::Vector3f>& world_points) const {
    const Eigen::Matrix3f to_sensor = sensor_rotation.transpose().cast<float>();
    const Eigen::Vector3f centre = origin.cast<float>();
    std::vector<Eigen::Vector3f> out;
    out.reserve(world_points.size());
    for (const Eigen::Vector3f& p : world_points) {
        out.push_back(to_sensor * (p - centre));
    }
    return out;
}

void buildFrameObservation(const RenderedFrame& frame, const MapperFrame& mapper_frame,
                           const CameraModel& camera, FrameObservation& out) {
    out.body_pose = frame.body_pose;
    out.estimated_body_pose = frame.body_pose;
    out.origin = frame.origin;
    out.sensor_rotation = frame.sensor_rotation;
    out.mount_rotation = camera.mountRotation();
    out.range_min = camera.range_min;
    out.range_max = camera.range_max;
    out.rendered = &frame;
    out.mapper_frame = &mapper_frame;

    const int C = mapper_frame.num_classes;
    const std::size_t n = mapper_frame.numPoints();
    out.num_classes = C;
    out.points.resize(n);
    out.pixel.resize(n);
    out.label.resize(n);
    out.gt_label.resize(n);
    out.gt_instance.resize(n);
    out.alpha = mapper_frame.alpha;
    for (std::size_t i = 0; i < n; ++i) {
        out.points[i] = Eigen::Vector3f(mapper_frame.xyz[3 * i], mapper_frame.xyz[3 * i + 1],
                                        mapper_frame.xyz[3 * i + 2]);
        const int32_t px = i < mapper_frame.pixel.size() ? mapper_frame.pixel[i] : -1;
        out.pixel[i] = px;
        const float* a = mapper_frame.alpha.data() + i * static_cast<std::size_t>(C);
        int best = 0;
        for (int c = 1; c < C; ++c) {
            if (a[c] > a[best]) {
                best = c;
            }
        }
        out.label[i] = static_cast<uint8_t>(best);
        out.gt_label[i] = mapper_frame.gt[i];
        out.gt_instance[i] =
            (px >= 0 && px < static_cast<int32_t>(frame.instance.size())) ? frame.instance[px] : -1;
    }

    out.returns.clear();
    out.returns.reserve(frame.returns.size());
    for (int32_t px : frame.returns) {
        out.returns.push_back(frame.point_noisy[px]);
    }
    out.free_directions.clear();
    out.free_directions.reserve(frame.free_rays.size());
    for (int32_t px : frame.free_rays) {
        out.free_directions.push_back(frame.direction[px]);
    }
    out.beyond_range_directions.clear();
    out.beyond_range_directions.reserve(frame.beyond_range_rays.size());
    for (int32_t px : frame.beyond_range_rays) {
        out.beyond_range_directions.push_back(frame.direction[px]);
    }
    out.beyond_range_known = frame.traced_beyond_range;
    out.true_hits.clear();
    out.true_hits.reserve(static_cast<std::size_t>(frame.num_in_range));
    for (std::size_t px = 0; px < frame.in_range.size(); ++px) {
        if (frame.in_range[px] != 0) {
            out.true_hits.push_back(frame.point_true[px]);
        }
    }
}

MapDumpObserver::MapDumpObserver(const MapperAdapter& mapper, std::string path, int every)
    : mapper_(mapper), path_(std::move(path)), every_(std::max(every, 1)) {}

void MapDumpObserver::onFrame(const FrameObservation& observation) {
    if (observation.frame % every_ != 0) {
        return;
    }
    std::string error;
    if (writeMapCsv(mapper_.map(), mapDumpStepPath(path_, observation.frame), &error)) {
        ++written_;
        return;
    }
    if (failed_++ == 0) {
        error_ = error;
    }
}

// =============================================================================
// Policies
// =============================================================================

uint64_t SimRng::next() {
    uint64_t z = (state_ += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

double SimRng::uniform() {
    return (static_cast<double>(next() >> 11) + 0.5) / 9007199254740992.0;
}

int SimRng::uniformInt(int n) {
    if (n <= 0) {
        return 0;
    }
    return std::min(n - 1, static_cast<int>(uniform() * n));
}

SimRng SimRng::fork(uint64_t stream) const {
    SimRng mixer(state_ ^ (0xD1B54A32D192ED03ULL * (stream + 1)));
    return SimRng(mixer.next());
}

uint64_t episodeSeed(const std::string& scan, int start_index, uint64_t seed,
                     const std::string& stream) {
    const std::string key = scan + "|" + std::to_string(start_index) + "|" +
                            std::to_string(seed) + "|" + stream;
    SimRng mixer(fnv1a64(key));
    return mixer.next();
}

// =============================================================================
// Records
// =============================================================================

std::string stepJson(const StepRecord& r) {
    std::ostringstream o;
    o << "{\"step\": " << r.step;
    if (!r.type.empty()) {
        o << ", \"type\": " << jsonString(r.type);
    }
    if (r.zero_path) {
        o << ", \"zero_path\": true";
    }
    o << ", \"source_frame\": " << r.source_frame
      << ", \"noise_key\": [" << r.noise_step << ", " << r.noise_frame << "]"
      << ", \"pose\": {\"x\": " << fixed(r.position.x(), 4) << ", \"y\": "
      << fixed(r.position.y(), 4) << ", \"z\": " << fixed(r.position.z(), 4)
      << ", \"yaw\": " << fixed(r.yaw, 5) << ", \"pitch_down\": " << fixed(r.pitch_down, 5)
      << "}"
      << ", \"path_length\": " << fixed(r.path_length, 4)
      << ", \"sim_time\": " << fixed(r.sim_time, 4)
      << ", \"c_s\": " << fixed(r.c_s, 6) << ", \"c_m\": " << fixed(r.c_m, 6)
      << ", \"k\": " << fixed(r.k, 6)
      << ", \"mean_observed_vacuity\": " << fixed(r.mean_observed_vacuity, 6)
      << ", \"c_s_no_zero_path\": " << fixed(r.c_s_no_zero_path, 6)
      << ", \"cells\": " << r.cells << ", \"observed_cells\": "
      << (r.has_snapshot ? std::to_string(r.observed_cells) : std::string("null"))
      << ", \"in_range\": " << r.in_range << ", \"returns\": " << r.returns;
    if (r.rays_no_hit >= 0 && r.rays_beyond_range >= 0) {
        o << ", \"rays_no_hit\": " << r.rays_no_hit
          << ", \"rays_beyond_range\": " << r.rays_beyond_range;
    }
    o << ", \"points\": " << r.points << ", \"primitives_built\": " << r.primitives_built
      << ", \"primitives\": " << r.primitives << ", \"new_voxels\": " << r.new_voxels
      << ", \"volatile\": {\"ms\": {\"render\": " << fixed(r.ms_render, 3)
      << ", \"semantic\": " << fixed(r.ms_semantic, 3)
      << ", \"mapper\": " << fixed(r.ms_mapper, 3)
      << ", \"snapshot\": " << fixed(r.ms_snapshot, 3)
      << ", \"metrics\": " << fixed(r.ms_metrics, 3)
      << ", \"observers\": " << fixed(r.ms_observers, 3) << "}}}";
    return o.str();
}

std::string resultJson(const EpisodeResult& r) {
    std::ostringstream o;
    o << "{\"frames\": " << r.frames
      << ", \"path_length\": " << fixed(r.path_length, 4)
      << ", \"sim_time\": " << fixed(r.sim_time, 4)
      << ", \"integration_range_m\": " << fixed(r.budget, 3)
      << ",\n    \"c_s\": " << fixed(r.c_s, 6) << ", \"c_m\": " << fixed(r.c_m, 6)
      << ", \"k\": " << fixed(r.k, 6)
      << ", \"mean_observed_vacuity\": " << fixed(r.mean_observed_vacuity, 6)
      << ", \"c_m_labelled\": " << fixed(r.c_m_labelled, 6)
      << ", \"k_labelled\": " << fixed(r.k_labelled, 6)
      << ",\n    \"cov_rate\": " << fixed(r.cov_rate, 6)
      << ", \"ep_auc\": " << fixed(r.ep_auc, 6)
      << ", \"cov_rate_no_zero_path\": " << fixed(r.cov_rate_no_zero_path, 6)
      << ", \"c_s_no_zero_path\": " << fixed(r.c_s_no_zero_path, 6)
      << ", \"zero_path_frames\": " << r.zero_path_frames
      << ", \"zero_path_c_s_gain\": " << fixed(r.zero_path_c_s_gain, 6)
      << ", \"c_s_at\": {";
    for (std::size_t i = 0; i < r.coverage_lengths.size(); ++i) {
        o << (i ? ", " : "") << "\"" << fixed(r.coverage_lengths[i], 1) << "\": "
          << fixed(r.c_s_at[i], 6);
    }
    o << "}, \"l80\": " << (r.l80 < 0 ? std::string("null") : fixed(r.l80, 4))
      << ", \"l90\": " << (r.l90 < 0 ? std::string("null") : fixed(r.l90, 4))
      << ",\n    \"miou\": " << fixed(r.metrics_all.miou_excl, 6)
      << ", \"miou_observed\": " << fixed(r.metrics_observed.miou_excl, 6)
      << ", \"miou_protocol\": " << fixed(r.metrics_all.miou_protocol, 6)
      << ", \"miou_protocol_observed\": " << fixed(r.metrics_observed.miou_protocol, 6)
      << ", \"miou_classes_present\": " << r.metrics_all.n_classes_averaged_excl
      << ", \"acc\": " << fixed(r.metrics_all.acc, 6)
      << ", \"acc_observed\": " << fixed(r.metrics_observed.acc, 6)
      << ",\n    \"ece\": " << fixed(r.metrics_observed.ece, 6)
      << ", \"brier_1mu\": " << fixed(r.metrics_observed.brier_1mu, 6)
      << ", \"brier_maxprob\": " << fixed(r.metrics_observed.brier_maxprob, 6)
      << ", \"auprc_vacuity\": " << fixed(r.metrics_observed.auprc_vacuity, 6)
      << ", \"ap_vacuity\": " << fixed(r.metrics_observed.ap_vacuity, 6)
      << ", \"misclass_rate\": " << fixed(r.metrics_observed.misclass_rate, 6)
      << ",\n    \"cells\": " << r.cells << ", \"observed_cells\": " << r.observed_cells
      << ", \"mean_cell_vacuity\": " << fixed(r.mean_cell_vacuity, 6)
      << ", \"cell_vacuity_above_025\": " << fixed(r.cell_vacuity_above_025, 6)
      << ", \"mean_cell_entropy\": " << fixed(r.mean_cell_entropy, 6)
      << ", \"lethal_cells\": " << r.lethal_cells << ", \"free_cells\": " << r.free_cells
      << ", \"points\": " << r.points_total
      << ", \"primitives_built\": " << r.primitives_built_total
      << ", \"primitives\": " << r.primitives_total
      << ",\n    \"voxels\": {\"observable\": " << r.num_observable
      << ", \"observable_labelled\": " << r.num_observable_labelled
      << ", \"hit\": " << r.num_hit
      << ", \"scored\": " << r.eval_counts.queries
      << ", \"scored_observed\": " << r.eval_counts.observed
      << ", \"not_consistent\": " << r.eval_counts.not_consistent
      << ", \"not_scored_class\": " << r.eval_counts.not_scored_class
      << ", \"in_range_hits\": " << r.in_range_hits
      << ", \"hits_outside_gt\": " << r.hits_outside_gt
      << ", \"hits_not_observable\": " << r.hits_not_observable << "}"
      << ",\n    \"snapshot_check\": {\"c_m\": " << fixed(r.c_m_snapshot, 6)
      << ", \"k\": " << fixed(r.k_snapshot, 6)
      << ", \"matches_map\": " << (r.snapshot_matches ? "true" : "false") << "}"
      // ---- the time axis ----
      << ",\n    \"time_range_s\": " << fixed(r.time_range, 3)
      << ", \"cov_time_auc\": " << fixed(r.cov_time_auc, 6) << ", \"c_s_at_time\": {";
    for (std::size_t i = 0; i < r.coverage_times.size(); ++i) {
        o << (i ? ", " : "") << "\"" << fixed(r.coverage_times[i], 1) << "\": "
          << fixed(r.c_s_at_time[i], 6);
    }
    o << "},\n    \"quality_at_time\": [";
    for (std::size_t i = 0; i < r.quality_at_time.size(); ++i) {
        const QualityCheckpoint& q = r.quality_at_time[i];
        o << (i ? ",\n      " : "\n      ") << "{\"t\": " << fixed(q.t, 3)
          << ", \"frame\": " << q.frame << ", \"frame_time\": " << fixed(q.frame_time, 4)
          << ", \"at_end\": " << (q.at_end ? "true" : "false")
          << ", \"c_s\": " << fixed(q.c_s, 6) << ", \"c_m\": " << fixed(q.c_m, 6)
          << ", \"miou\": " << fixed(q.metrics_all.miou_excl, 6)
          << ", \"miou_observed\": " << fixed(q.metrics_observed.miou_excl, 6)
          << ", \"miou_classes_present\": " << q.metrics_all.n_classes_averaged_excl
          << ", \"acc\": " << fixed(q.metrics_all.acc, 6)
          << ", \"acc_observed\": " << fixed(q.metrics_observed.acc, 6)
          << ", \"mean_vacuity\": " << fixed(q.k, 6)
          << ", \"mean_observed_vacuity\": " << fixed(q.mean_observed_vacuity, 6)
          << ", \"scored\": " << q.eval_counts.queries
          << ", \"scored_observed\": " << q.eval_counts.observed << ",\n       \"confusion\": [";
        for (std::size_t j = 0; j < q.metrics_all.confusion.size(); ++j) {
            o << (j ? ", " : "") << q.metrics_all.confusion[j];
        }
        o << "],\n       \"unobserved_gt\": [";
        for (std::size_t j = 0; j < q.metrics_all.unobserved_gt.size(); ++j) {
            o << (j ? ", " : "") << q.metrics_all.unobserved_gt[j];
        }
        o << "]}";
    }
    o << "]}";
    return o.str();
}

std::string timingJson(const EpisodeResult& r) {
    const double total = r.ms_render.mean + r.ms_semantic.mean + r.ms_mapper.mean +
                         r.ms_snapshot.mean + r.ms_metrics.mean + r.ms_observers.mean;
    return "{\"render\": " + timingObject(r.ms_render) +
           ", \"semantic\": " + timingObject(r.ms_semantic) +
           ", \"mapper\": " + timingObject(r.ms_mapper) +
           ", \"snapshot\": " + timingObject(r.ms_snapshot) +
           ", \"metrics\": " + timingObject(r.ms_metrics) +
           ", \"observers\": " + timingObject(r.ms_observers) +
           ", \"per_frame_mean\": " + fixed(total, 3) +
           ", \"final_eval\": " + fixed(r.ms_final_eval, 3) +
           ", \"quality_checkpoints\": {\"evaluations\": " +
           std::to_string(r.quality_evaluations) + ", \"total\": " +
           fixed(r.ms_quality_checkpoints, 3) + "}}";
}

// =============================================================================
// Episode
// =============================================================================

Episode::Episode(const SimConfig& config, const MapperSettings& mapper, const Scene& scene,
                 const VoxelSet& voxels, SemanticModel& model, const MapBounds& bounds,
                 uint64_t noise_seed)
    : config_(config),
      scene_(scene),
      voxels_(voxels),
      model_(model),
      mapper_(mapper, bounds),
      coverage_(voxels),
      coverage_no_zero_path_(voxels),
      map_coverage_(voxels),
      snapshot_(mapper.config.map.resolution),
      noise_seed_(noise_seed) {}

bool Episode::openStepLog(const std::string& path, std::string* error) {
    step_log_.open(path);
    if (!step_log_) {
        if (error != nullptr) {
            *error = "cannot write " + path;
        }
        return false;
    }
    return true;
}

void Episode::refreshSnapshot() { mapper_.snapshot(snapshot_); }

void Episode::addObserver(FrameObserver* observer) {
    if (observer != nullptr) {
        observers_.push_back(observer);
    }
}

void Episode::setQualityCheckpoints(const std::vector<double>& times) {
    checkpoint_times_ = times;
    std::sort(checkpoint_times_.begin(), checkpoint_times_.end());
}

std::vector<double> qualityCheckpointTimes(const SimConfig& config) {
    std::vector<double> times;
    const double range = config.timeRange();
    for (int j = 1; j <= config.quality_checkpoints; ++j) {
        times.push_back(j == config.quality_checkpoints
                            ? range
                            : range * j / config.quality_checkpoints);
    }
    return times;
}

void Episode::evaluateMap(VoxelEvalCounts& counts, EvalMetrics& all,
                          EvalMetrics& observed) const {
    const int C = model_.numClasses();
    const std::set<int> scored(config_.scored_classes.begin(), config_.scored_classes.end());
    std::set<int> excluded;
    for (int c = 0; c < C; ++c) {
        if (scored.count(c) == 0) {
            excluded.insert(c);
        }
    }
    EvalAccumulator acc(C);
    counts = VoxelEvalCounts();
    evaluateVoxels(voxels_, scored, semanticMapQuery(mapper_.map()), acc, &counts);
    all = computeEvalMetrics(acc, true, excluded);
    observed = computeEvalMetrics(acc, false, excluded);
}

void Episode::setNextEstimatedPose(const Eigen::Isometry3d& estimated_body_pose) {
    estimate_ = estimated_body_pose;
    has_estimate_ = true;
}

bool Episode::tracesBeyondRange() const {
    for (const FrameObserver* observer : observers_) {
        if (observer->wantsRaysBeyondRange()) {
            return true;
        }
    }
    return false;
}

const StepRecord& Episode::observe(const Renderer& renderer, const Eigen::Isometry3d& body_pose,
                                   double path_length, double sim_time, int64_t noise_step,
                                   int64_t noise_frame, int source_frame) {
    StepRecord rec;
    rec.step = static_cast<int>(steps_.size());
    rec.source_frame = source_frame;
    rec.noise_step = noise_step;
    rec.noise_frame = noise_frame;
    rec.type = next_type_;
    next_type_.clear();
    rec.zero_path = next_zero_path_;
    next_zero_path_ = false;
    rec.path_length = path_length;
    rec.sim_time = sim_time;

    // ---- render ----
    RenderOptions options;
    options.noise = config_.noise;
    options.key.seed = noise_seed_;
    options.key.step = noise_step;
    options.key.frame_index = noise_frame;
    // Up to range_max, unless an observer must tell a ray that leaves the
    // mesh from one whose surface lies beyond range_max: then without limit
    // (every in-range hit, and so the mapper input, is the same either way).
    options.max_trace_range = tracesBeyondRange() ? std::numeric_limits<double>::infinity()
                                                  : renderer.camera().range_max;
    options.measured_range = next_range_.empty() ? nullptr : &next_range_;
    auto t0 = Clock::now();
    renderer.render(body_pose, options, frame_);
    next_range_.clear();
    rec.ms_render = msSince(t0);
    rec.position = frame_.origin;
    const Eigen::Vector3d boresight = frame_.sensor_rotation.col(0);
    rec.yaw = std::atan2(boresight.y(), boresight.x());
    rec.pitch_down = -std::asin(std::min(std::max(boresight.z(), -1.0), 1.0));
    rec.in_range = frame_.num_in_range;
    if (frame_.traced_beyond_range) {
        rec.rays_beyond_range = static_cast<int>(frame_.beyond_range_rays.size());
        rec.rays_no_hit =
            static_cast<int>(frame_.free_rays.size() - frame_.beyond_range_rays.size());
    }

    // ---- semantic model ----
    t0 = Clock::now();
    FrameBuildStats build;
    buildMapperFrame(frame_, model_, &scene_, static_cast<uint32_t>(rec.step), sim_time,
                     mapper_frame_, &build);
    rec.ms_semantic = msSince(t0);
    rec.returns = build.returns;

    // ---- mapper ----
    const InsertStats inserted = mapper_.insert(mapper_frame_);
    rec.ms_mapper = inserted.ms;
    const std::size_t earlier_changes = changes_.map_cells.size();
    // What a caching planner must recompute (PolicyInput::changes): this
    // frame (the free-space layer fuses it below) and the cells the mapper
    // changed.
    {
        const CameraModel& camera = renderer.camera();
        MapChanges::Frame record;
        record.origin = frame_.origin;
        record.sensor_rotation = frame_.sensor_rotation;
        changes_.frames.push_back(record);
        const double w = static_cast<double>(camera.width);
        const double h = static_cast<double>(camera.height);
        changes_.corner_rays = {{camera.pixelRaySensor(0.0, 0.0), camera.pixelRaySensor(w, 0.0),
                                 camera.pixelRaySensor(0.0, h), camera.pixelRaySensor(w, h)}};
        changes_.range_max = camera.range_max;
        mapper_.takeChangedCells(changes_.map_cells);
        changes_.complete = changes_.complete && !mapper_.mayHavePruned();
    }
    rec.points = inserted.points;
    rec.primitives_built = inserted.primitives_built;
    rec.primitives = inserted.primitives;
    rec.cells = mapper_.numCells();

    // ---- planner view ----
    if (snapshot_each_step_) {
        t0 = Clock::now();
        mapper_.snapshot(snapshot_);
        rec.ms_snapshot = msSince(t0);
        rec.observed_cells = snapshot_.num_cells;
        rec.has_snapshot = true;
    }

    // ---- observers ----
    if (!observers_.empty()) {
        t0 = Clock::now();
        buildFrameObservation(frame_, mapper_frame_, renderer.camera(), observation_);
        observation_.frame = rec.step;
        observation_.plan_step = static_cast<int>(noise_step);
        observation_.frame_in_step = static_cast<int>(noise_frame);
        observation_.sim_time = sim_time;
        observation_.path_length = path_length;
        observation_.estimated_body_pose = has_estimate_ ? estimate_ : body_pose;
        for (FrameObserver* observer : observers_) {
            observer->onFrame(observation_);
        }
        rec.ms_observers = msSince(t0);
    }
    has_estimate_ = false;

    // ---- metrics ----
    t0 = Clock::now();
    rec.new_voxels = coverage_.addFrame(frame_);
    rec.c_s = coverage_.coverage();
    if (!rec.zero_path) {
        coverage_no_zero_path_.addFrame(frame_);
    }
    rec.c_s_no_zero_path = coverage_no_zero_path_.coverage();
    const MapQuery query = semanticMapVacuityQuery(mapper_.map());
    if (mapper_.latticeAligned() && !mapper_.mayHavePruned() &&
        std::fabs(voxels_.resolution - mapper_.settings().config.map.resolution) < 1e-12) {
        const Eigen::Vector3d* cells = changes_.map_cells.data();
        map_coverage_.update(query, cells + earlier_changes, cells + changes_.map_cells.size());
    } else {
        map_coverage_.reset(query);
    }
    const MapCoverage mc = map_coverage_.coverage();
    rec.c_m = mc.coverage;
    rec.k = mc.mean_vacuity;
    rec.mean_observed_vacuity = mc.mean_observed_vacuity;
    rec.ms_metrics = msSince(t0);

    // ---- quality checkpoints: the map after the first frame at or after t ----
    if (checkpoints_.size() < checkpoint_times_.size() &&
        sim_time >= checkpoint_times_[checkpoints_.size()] - kCheckpointEps) {
        t0 = Clock::now();
        QualityCheckpoint q;
        q.frame = rec.step;
        q.frame_time = sim_time;
        q.c_s = rec.c_s;
        q.c_m = rec.c_m;
        q.k = rec.k;
        q.mean_observed_vacuity = rec.mean_observed_vacuity;
        evaluateMap(q.eval_counts, q.metrics_all, q.metrics_observed);
        q.ms = msSince(t0);
        ms_checkpoints_ += q.ms;
        ++checkpoint_evaluations_;
        // One frame can pass several checkpoints: they share the evaluation.
        while (checkpoints_.size() < checkpoint_times_.size() &&
               sim_time >= checkpoint_times_[checkpoints_.size()] - kCheckpointEps) {
            q.t = checkpoint_times_[checkpoints_.size()];
            checkpoints_.push_back(q);
            q.ms = 0.0;
        }
    }

    steps_.push_back(rec);
    if (step_log_.is_open()) {
        step_log_ << stepJson(rec) << '\n';
        step_log_.flush();
    }
    return steps_.back();
}

MapChanges Episode::takeChanges() {
    MapChanges out;
    std::swap(out, changes_);
    changes_.corner_rays = out.corner_rays;
    changes_.range_max = out.range_max;
    return out;
}

EpisodeResult Episode::finish() {
    EpisodeResult r;
    r.frames = static_cast<int>(steps_.size());
    r.budget = config_.pathRange();
    r.num_observable = coverage_.numObservable();
    r.num_hit = coverage_.numHit();
    r.hits_outside_gt = coverage_.numHitsOutsideGt();
    r.hits_not_observable = coverage_.numHitsNotObservable();
    r.in_range_hits = coverage_.numInRangeHits();
    r.cells = mapper_.numCells();

    std::vector<double> length;
    std::vector<double> time;
    std::vector<double> c_s;
    std::vector<double> c_s_no_zero_path;
    std::vector<double> k;
    long long zero_path_hits = 0;
    for (const StepRecord& s : steps_) {
        length.push_back(s.path_length);
        time.push_back(s.sim_time);
        c_s.push_back(s.c_s);
        c_s_no_zero_path.push_back(s.c_s_no_zero_path);
        k.push_back(s.k);
        r.points_total += s.points;
        r.primitives_built_total += s.primitives_built;
        r.primitives_total += s.primitives;
        if (s.zero_path) {
            ++r.zero_path_frames;
            zero_path_hits += s.new_voxels;
        }
    }
    if (!steps_.empty()) {
        const StepRecord& last = steps_.back();
        r.path_length = last.path_length;
        r.sim_time = last.sim_time;
        r.c_s = last.c_s;
        r.c_s_no_zero_path = last.c_s_no_zero_path;
        r.c_m = last.c_m;
        r.k = last.k;
        r.mean_observed_vacuity = last.mean_observed_vacuity;
    }
    r.cov_rate = pathAverage(length, c_s, r.budget, 0.0);
    r.ep_auc = 1.0 - pathAverage(length, k, r.budget, 1.0);
    r.cov_rate_no_zero_path = pathAverage(length, c_s_no_zero_path, r.budget, 0.0);
    if (r.num_observable > 0) {
        r.zero_path_c_s_gain =
            static_cast<double>(zero_path_hits) / static_cast<double>(r.num_observable);
    }
    r.coverage_lengths = config_.coverage_lengths;
    for (double at : r.coverage_lengths) {
        r.c_s_at.push_back(valueAtLength(length, c_s, at, 0.0));
    }
    r.l80 = firstLengthReaching(length, c_s, 0.8);
    r.l90 = firstLengthReaching(length, c_s, 0.9);
    // The same curve rule on the time axis.
    r.time_range = config_.timeRange();
    r.cov_time_auc = pathAverage(time, c_s, r.time_range, 0.0);
    r.coverage_times = config_.coverage_times;
    for (double at : r.coverage_times) {
        r.c_s_at_time.push_back(valueAtLength(time, c_s, at, 0.0));
    }

    // ---- final semantic evaluation (hesfm_benchmark accumulator) ----
    const auto t0 = Clock::now();
    evaluateMap(r.eval_counts, r.metrics_all, r.metrics_observed);
    // The checkpoints no frame has reached: the final map.
    r.quality_at_time = checkpoints_;
    for (std::size_t i = checkpoints_.size(); i < checkpoint_times_.size(); ++i) {
        QualityCheckpoint q;
        q.t = checkpoint_times_[i];
        q.at_end = true;
        if (!steps_.empty()) {
            const StepRecord& last = steps_.back();
            q.frame = last.step;
            q.frame_time = last.sim_time;
            q.c_s = last.c_s;
            q.c_m = last.c_m;
            q.k = last.k;
            q.mean_observed_vacuity = last.mean_observed_vacuity;
        }
        q.eval_counts = r.eval_counts;
        q.metrics_all = r.metrics_all;
        q.metrics_observed = r.metrics_observed;
        r.quality_at_time.push_back(q);
    }
    r.ms_quality_checkpoints = ms_checkpoints_;
    r.quality_evaluations = checkpoint_evaluations_;

    // ---- planner view against the map ----
    mapper_.snapshot(snapshot_);
    r.observed_cells = snapshot_.num_cells;
    if (snapshot_.num_cells > 0) {
        r.mean_cell_vacuity = snapshot_.vacuity_sum / static_cast<double>(snapshot_.num_cells);
        r.cell_vacuity_above_025 = static_cast<double>(snapshot_.num_high_vacuity) /
                                   static_cast<double>(snapshot_.num_cells);
        r.mean_cell_entropy = snapshot_.entropy_sum / static_cast<double>(snapshot_.num_cells);
    }
    r.lethal_cells = snapshot_.num_lethal;
    r.free_cells = snapshot_.num_free;
    const MapCoverage via_map = measureMapCoverage(voxels_, semanticMapVacuityQuery(mapper_.map()));
    const MapCoverage via_view = measureMapCoverage(voxels_, snapshotQuery(snapshot_));
    const MapCoverage labelled =
        measureMapCoverage(voxels_, semanticMapVacuityQuery(mapper_.map()), true);
    r.c_m_labelled = labelled.coverage;
    r.k_labelled = labelled.mean_vacuity;
    r.num_observable_labelled = labelled.num_voxels;
    r.c_m_snapshot = via_view.coverage;
    r.k_snapshot = via_view.mean_vacuity;
    // A light map has no semantic map to compare with.
    r.snapshot_matches = mapper_.settings().light_map ||
                         (via_view.num_observed == via_map.num_observed &&
                          std::fabs(via_view.mean_vacuity - via_map.mean_vacuity) < 1e-6);
    r.ms_final_eval = msSince(t0);

    r.ms_render = stageTiming(steps_, &StepRecord::ms_render);
    r.ms_semantic = stageTiming(steps_, &StepRecord::ms_semantic);
    r.ms_mapper = stageTiming(steps_, &StepRecord::ms_mapper);
    r.ms_snapshot = stageTiming(steps_, &StepRecord::ms_snapshot);
    r.ms_metrics = stageTiming(steps_, &StepRecord::ms_metrics);
    r.ms_observers = stageTiming(steps_, &StepRecord::ms_observers);
    return r;
}

// =============================================================================
// Provenance
// =============================================================================

void parseGitHashValue(const std::string& value, std::string& hash, bool& dirty) {
    static const std::string kDirty = "+dirty";
    hash = value;
    dirty = false;
    if (hash.size() > kDirty.size() &&
        hash.compare(hash.size() - kDirty.size(), kDirty.size(), kDirty) == 0) {
        hash.resize(hash.size() - kDirty.size());
        dirty = true;
    }
}

void readGitState(const std::string& directory, std::string& hash, bool& dirty,
                  std::string* source) {
    hash = "unknown";
    dirty = false;
    if (source != nullptr) {
        *source = "unknown";
    }
    // A frozen copy of the tool is not in a git tree: the hash it was built
    // from comes with its environment.
    const char* given = std::getenv(kGitHashVariable);
    if (given != nullptr && given[0] != '\0') {
        parseGitHashValue(given, hash, dirty);
        if (source != nullptr) {
            *source = "environment";
        }
        return;
    }
    if (directory.empty() || directory.find('\'') != std::string::npos) {
        return;
    }
    const std::string git = "git -C '" + directory + "' ";
    const std::string head = firstLineOf(git + "rev-parse HEAD 2>/dev/null");
    if (head.size() < 7) {
        return;
    }
    hash = head;
    dirty = !firstLineOf(git + "status --porcelain --untracked-files=no 2>/dev/null").empty();
    if (source != nullptr) {
        *source = "git";
    }
}

int ompThreadLimit() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

std::string loadAverageJson() {
    double load[3] = {0.0, 0.0, 0.0};
    if (getloadavg(load, 3) != 3) {
        return "null";
    }
    return "[" + fixed(load[0], 2) + ", " + fixed(load[1], 2) + ", " + fixed(load[2], 2) + "]";
}

std::string provenanceJson(const Provenance& p) {
    std::ostringstream o;
    o << "{\"git_hash\": " << jsonString(p.git_hash)
      << ", \"git_dirty\": " << (p.git_dirty ? "true" : "false")
      << ", \"git_hash_source\": " << jsonString(p.git_source)
      << ", \"config_hash\": " << jsonString(p.config_hash)
      << ", \"config\": " << jsonString(baseName(p.config_file))
      << ", \"mapper_base_config\": " << jsonString(baseName(p.base_config_file))
      << ",\n    \"mapper_overrides\": [";
    for (std::size_t i = 0; i < p.overrides.size(); ++i) {
        o << (i ? ", " : "") << jsonString(p.overrides[i].first + "=" + p.overrides[i].second);
    }
    o << "],\n    \"seeds\": {\"depth_noise\": " << p.noise_seed
      << ", \"mapper_random_seed\": " << p.mapper_random_seed << "}"
      << ", \"omp_threads\": " << p.omp_threads;
    if (!p.bank_sha256.empty()) {
        o << ",\n    \"semantic_bank\": {\"file\": " << jsonString(baseName(p.bank_file))
          << ", \"sha256\": " << jsonString(p.bank_sha256) << "}";
    }
    o << "}";
    return o.str();
}

std::string protocolJson(const SimConfig& config, const MapperSettings& mapper,
                         const MapBounds& bounds, const CameraModel& camera) {
    const hesfm::HESFMConfig& cfg = mapper.config;
    std::ostringstream o;
    o << "{\"camera\": {\"width\": " << camera.width << ", \"height\": " << camera.height
      << ", \"hfov_deg\": " << fixed(camera.hfov_deg, 2)
      << ", \"vfov_deg\": " << fixed(camera.vfov_deg, 2)
      << ", \"range_min\": " << fixed(camera.range_min, 3)
      << ", \"range_max\": " << fixed(camera.range_max, 3)
      << ", \"mount_pitch_deg\": " << fixed(camera.mount_pitch_deg, 2) << "}"
      << ",\n    \"noise\": {\"enabled\": " << (config.noise.enabled ? "true" : "false")
      << ", \"sigma_base\": " << fixed(config.noise.sigma_base, 4)
      << ", \"sigma_quadratic\": " << fixed(config.noise.sigma_quadratic, 4)
      << ", \"dropout_probability\": " << fixed(config.noise.dropout_probability, 4)
      << ", \"max_incidence_deg\": " << fixed(config.noise.max_incidence_deg, 2) << "}"
      << ",\n    \"mapper\": {\"resolution\": " << fixed(cfg.map.resolution, 4)
      << ", \"num_classes\": " << cfg.map.num_classes
      << ", \"evidential_ema_decay\": " << fixed(cfg.map.evidential_ema_decay, 4)
      << ", \"use_evidential\": " << (cfg.uncertainty.use_evidential ? "true" : "false")
      << ", \"use_coherence\": " << (cfg.uncertainty.use_coherence ? "true" : "false")
      << ", \"use_geometric\": " << (cfg.uncertainty.use_geometric ? "true" : "false")
      << ", \"use_temporal\": " << (cfg.uncertainty.use_temporal ? "true" : "false")
      << ", \"functional_enable\": " << (cfg.functional.enable ? "true" : "false")
      << ", \"drop_top_uncertain_pct\": " << fixed(mapper.drop_top_uncertain_pct, 4)
      << ", \"target_primitives\": " << cfg.primitive.target_primitives
      << ", \"class_partitioned\": " << (cfg.primitive.class_partitioned ? "true" : "false")
      << ", \"max_cells\": " << cfg.map.max_cells << "}"
      << ",\n    \"map_bounds\": {\"origin\": [" << fixed(bounds.origin.x(), 4) << ", "
      << fixed(bounds.origin.y(), 4) << ", " << fixed(bounds.origin.z(), 4) << "], \"size\": ["
      << fixed(bounds.size.x(), 4) << ", " << fixed(bounds.size.y(), 4) << ", "
      << fixed(bounds.size.z(), 4) << "]}"
      << ",\n    \"scored_classes\": [";
    for (std::size_t i = 0; i < config.scored_classes.size(); ++i) {
        o << (i ? ", " : "") << config.scored_classes[i];
    }
    o << "]}";
    return o.str();
}

}  // namespace helix_sim
