/**
 * @file helix_loc_replay.cpp
 * @brief Localisation of recorded episodes: drift, back end, usable coverage.
 * @author Anonymous Authors
 * @date 2026
 *
 * Replays the frames of a simulated episode (its *.steps.jsonl), draws the
 * odometry noise many times and runs the HELIX back end on every draw. A
 * planner whose goals do not depend on the noise can be judged this way
 * without flying it again.
 *
 * The metric (usable coverage) and the noise of a draw are those of
 * helix_sim/localization.h, so a run with --loc "...;draw=d" and the replay
 * of its step log with draw d give the same numbers.
 *
 * Usage:
 *   helix_loc_replay --scan S --scannet-root D --cache-root D --steps F.steps.jsonl
 *     --budget-time T [--seed 1] [--frames-cache FILE] [--draws 10] [--first-draw 0]
 *     [--level name:q_xy:q_psi[:q_turn] ...] [--mode odometry|sequential|loops|full ...]
 *     [--eps e1,e2,...] [--time-step 5] [--threads 1] [--factors FILE] --out FILE.tsv
 *     [--predictions FILE] [--beliefs FILE] [--map-scores FILE [--map-step 30]]
 *     [--dump PREFIX [--dump-time T] [--film S]] [--covariances PREFIX]
 *
 * --predictions checks the planner's loop prediction: before frame k is
 * added, the planner (which knows frames 0 .. k-1) says which loops the frame
 * will close; the file compares that with what the back end then does.
 *
 * --map-scores writes the completion ratio and the precision of the map by
 * nearest neighbour, at 5 and 10 cm, every --map-step seconds and at the end.
 *
 * --dump writes the map of the first job for figures, at --dump-time or at the
 * end: PREFIX.voxels.bin (float32 x, y, z, rms displacement [m], -1 where
 * nothing was seen; observable voxels only), PREFIX.map.bin (the map as the
 * robot has it: float32 x, y, z, displacement [m] of every point),
 * PREFIX.poses.tsv (true and estimated poses) and PREFIX.loops.tsv.
 * --film adds the same map every S seconds: PREFIX.film.xyz (float32 x, y, z of
 * the observable voxels), PREFIX.film.bin (one byte per voxel and moment, 0 not
 * seen, else 1 + the displacement in mm, 255 at most), PREFIX.film.poses (float32
 * x, y, yaw of all keyframes so far, estimated) and PREFIX.film.tsv (time,
 * keyframes, loops, share of the building seen and usable at the first of --eps).
 *
 * The columns auc_E and end_E are in the frame of the first pose, placed_auc_E
 * and placed_end_E after the whole map has been laid over the building
 * (UsableCoverage::placement()). The maps and beliefs are placed, the map scores
 * are for the map after the fit of the trajectory (fitTrajectory()).
 *
 * --beliefs checks the covariances the planner works with, every 20 s: the
 * expected usable share of the surface against the true one (tolerance: the
 * first of --eps), the normalised squared pose errors (3 expected), and for
 * ten bins of the probability of a keyframe the surface in the bin, its
 * expected and its true usable part.
 */

#include "helix_sim/bvh.h"
#include "helix_sim/camera.h"
#include "helix_sim/json_min.h"
#include "helix_sim/layers.h"
#include "helix_sim/localization.h"
#include "helix_sim/metrics.h"
#include "helix_sim/prepare.h"
#include "helix_sim/scene.h"

#include "hesfm/helix_localizer.h"
#include "hesfm/helix_usable_planner.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <unistd.h>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using hesfm::HelixPlanarPose;

struct Frame {
    double x = 0.0, y = 0.0, z = 0.0, yaw = 0.0;
    double path = 0.0;
    double time = 0.0;
    double c_s = 0.0;                 ///< of the log
    hesfm::HelixSurfelList surfels;   ///< planar body frame, z = height
    std::vector<int32_t> hits;        ///< V_obs voxels, sorted
};

struct Level {
    std::string name;
    helix_sim::DriftConfig drift;
};

struct Recording {
    std::vector<Frame> frames;
    std::vector<helix_sim::SeenFrame> seen;  ///< pose and hits of every frame
};

[[noreturn]] void die(const std::string& message) {
    std::fprintf(stderr, "error: %s\n", message.c_str());
    std::exit(1);
}

std::vector<std::string> split(const std::string& text, char at) {
    std::vector<std::string> out;
    std::stringstream in(text);
    std::string part;
    while (std::getline(in, part, at)) {
        out.push_back(part);
    }
    return out;
}

double number(const helix_sim::JsonValue& object, const char* key) {
    const helix_sim::JsonValue* v = object.find(key);
    if (v == nullptr || !v->isNumber()) {
        die(std::string("step log: no number ") + key);
    }
    return v->number;
}

// ---- frame cache ------------------------------------------------------------

constexpr uint32_t kMagic = 0x4c4f4334;  // "LOC4"

template <typename T>
void put(std::ofstream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}
template <typename T>
bool get(std::ifstream& in, T& value) {
    return static_cast<bool>(in.read(reinterpret_cast<char*>(&value), sizeof(T)));
}

void writeCache(const std::string& path, const std::vector<Frame>& frames) {
    const std::string tmp = path + ".tmp" + std::to_string(::getpid());
    {
        std::ofstream out(tmp, std::ios::binary);
        put(out, kMagic);
        put(out, static_cast<uint32_t>(frames.size()));
        for (const Frame& f : frames) {
            for (double v : {f.x, f.y, f.z, f.yaw, f.path, f.time, f.c_s}) {
                put(out, v);
            }
            put(out, static_cast<uint32_t>(f.surfels.size()));
            for (const hesfm::HelixSurfel& s : f.surfels) {
                for (float v : {s.position.x(), s.position.y(), s.position.z(), s.normal.x(),
                                s.normal.y(), s.normal.z(), s.sigma, s.turn}) {
                    put(out, v);
                }
            }
            put(out, static_cast<uint32_t>(f.hits.size()));
            out.write(reinterpret_cast<const char*>(f.hits.data()),
                      static_cast<std::streamsize>(f.hits.size() * sizeof(int32_t)));
        }
        if (!out) {
            die("cannot write " + tmp);
        }
    }
    std::rename(tmp.c_str(), path.c_str());
}

bool readCache(const std::string& path, std::vector<Frame>& frames) {
    std::ifstream in(path, std::ios::binary);
    uint32_t magic = 0;
    uint32_t count = 0;
    if (!in || !get(in, magic) || magic != kMagic || !get(in, count)) {
        return false;
    }
    frames.assign(count, Frame());
    for (Frame& f : frames) {
        double v[7];
        for (double& x : v) {
            get(in, x);
        }
        f.x = v[0];
        f.y = v[1];
        f.z = v[2];
        f.yaw = v[3];
        f.path = v[4];
        f.time = v[5];
        f.c_s = v[6];
        uint32_t n = 0;
        if (!get(in, n)) {
            return false;
        }
        f.surfels.resize(n);
        for (hesfm::HelixSurfel& s : f.surfels) {
            float a[8];
            for (float& x : a) {
                get(in, x);
            }
            s.position = Eigen::Vector3f(a[0], a[1], a[2]);
            s.normal = Eigen::Vector3f(a[3], a[4], a[5]);
            s.sigma = a[6];
            s.turn = a[7];
        }
        if (!get(in, n)) {
            return false;
        }
        f.hits.resize(n);
        in.read(reinterpret_cast<char*>(f.hits.data()),
                static_cast<std::streamsize>(n * sizeof(int32_t)));
    }
    return static_cast<bool>(in);
}

// ---- recording --------------------------------------------------------------

std::vector<Frame> readSteps(const std::string& path, std::vector<helix_sim::NoiseKey>& keys,
                             uint64_t seed) {
    std::ifstream in(path);
    if (!in) {
        die("cannot read " + path);
    }
    std::vector<Frame> frames;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) {
            continue;
        }
        helix_sim::JsonValue row;
        std::string error;
        if (!helix_sim::parseJson(line, row, &error)) {
            die(path + ": " + error);
        }
        const helix_sim::JsonValue* pose = row.find("pose");
        const helix_sim::JsonValue* key = row.find("noise_key");
        if (pose == nullptr || key == nullptr || key->size() != 2) {
            die(path + ": a line without pose or noise_key");
        }
        Frame f;
        f.x = number(*pose, "x");
        f.y = number(*pose, "y");
        f.z = number(*pose, "z");
        f.yaw = number(*pose, "yaw");
        f.path = number(row, "path_length");
        f.time = number(row, "sim_time");
        f.c_s = number(row, "c_s");
        frames.push_back(f);
        helix_sim::NoiseKey k;
        k.seed = seed;
        k.step = static_cast<int64_t>(key->numberAt(0));
        k.frame_index = static_cast<int64_t>(key->numberAt(1));
        keys.push_back(k);
    }
    return frames;
}

// ---- one draw ---------------------------------------------------------------

struct Mode {
    std::string name;
    bool sequential = false;
    bool loops = false;
};

struct DrawResult {
    double final_error = 0.0;      ///< [m] of the last pose estimate, online
    double final_yaw = 0.0;        ///< [deg], absolute
    double mean_error = 0.0;       ///< [m] online estimate, mean over the frames
    double rmse_final = 0.0;       ///< [m] all keyframes in the final graph
    std::vector<double> auc;       ///< usable coverage AUC per eps
    std::vector<double> end;       ///< usable coverage at the end per eps
    std::vector<double> placed_auc, placed_end;  ///< after the map has been laid over the building
    hesfm::HelixLocalizerStats stats;
    int false_loops = 0;           ///< see helix_sim::countFalseLoops()
    double ms = 0.0;
};

struct PredictionRow {
    int frame;
    int predicted, tried, added;   ///< loops
    double share;                  ///< largest predicted overlap
    int keyframe, found;           ///< first predicted and first added old keyframe (-1 none)
    double log_det, log_det_found; ///< of the information of those two
};

/// An old place in a view that was predicted `ahead` frames before it was taken, and what the back end then found.
struct AheadRow {
    int frame, ahead;
    int rays, known, unknown;      ///< rays on known vertical surface, and into unknown space
    int rank, keyframe;            ///< 0 the best old place, 1 the second one
    double share;                  ///< predicted overlap
    double overlap;                ///< the same by the back end
    int vertical;                  ///< vertical surfels of the frame
    int tried, added;              ///< loops of the frame
    int closed;                    ///< one of them is with this place
};

struct BeliefRow {
    double time, expected, actual;
    double head_nees, mean_nees;
    std::array<double, 10> surface{}, promised{}, kept{};
};

struct MapRow {
    double time = 0.0;
    std::vector<helix_sim::MapScores::Score> scores;  ///< at kMapDistances
};
const std::vector<double> kMapDistances = {0.05, 0.1};

struct FactorRow {
    char kind;                     ///< 's'equential or 'l'oop
    double ex, ey, eyaw;           ///< error of the measurement against the truth
    double chi2;                   ///< of that error under the factor information
    double overlap;
    double sxy, syaw;              ///< predicted standard deviations (largest planar, yaw)
    double prior, ratio;           ///< [m] of the prediction, share of inliers (loops)
    int from = 0;
    int to = 0;
    int inliers = 0;
    int true_inliers = -1;  ///< of a wrong loop: registered from the true pose (0: refused there)
    double true_ratio = 0.0;
    double contradiction = 0.0;
    double true_contradiction = 0.0;
};

/// (1/T) integral of a curve given at the sample times (held to the end).
double timeAverage(const std::vector<double>& t, const std::vector<double>& v, double range) {
    return helix_sim::pathAverage(t, v, range, 0.0);
}

DrawResult runDraw(const Recording& rec, const helix_sim::VoxelSet& voxels, const Level& level, const Mode& mode, uint64_t draw,
                   const std::vector<double>& eps, double budget, double time_step,
                   const hesfm::HelixLocalizerConfig& base, std::vector<FactorRow>* factors,
                   std::vector<PredictionRow>* predictions, std::vector<AheadRow>* aheads, std::vector<BeliefRow>* beliefs,
                   const helix_sim::MapScores* map_scores, double map_step, std::vector<MapRow>* map_rows,
                   const std::string& dump, double dump_time, double film_step, const std::string& covariances) {
    const auto t0 = std::chrono::steady_clock::now();
    const std::size_t n = rec.frames.size();
    hesfm::HelixLocalizerConfig config = base;
    config.sequential = mode.sequential;
    config.loops = mode.loops;
    hesfm::HelixLocalizer localizer(config);

    helix_sim::OdometryDrift drift(level.drift, helix_sim::odometryDrawSeed(draw));
    helix_sim::UsableCoverage coverage(voxels);
    hesfm::HelixUsablePlannerConfig planner_config;
    planner_config.tolerance = eps.front();
    hesfm::HelixUsablePlanner planner(planner_config);
    double next_belief = 20.0;
    double next_map = map_step;
    bool dumped = false;
    double next_film = film_step;
    std::ofstream film, film_poses, film_index;
    if (film_step > 0.0 && !dump.empty()) {
        std::ofstream xyz(dump + ".film.xyz", std::ios::binary);
        for (const auto& v : voxels.voxels) {
            if (v.observable()) {
                const Eigen::Vector3f c = voxels.centre(v).cast<float>();
                xyz.write(reinterpret_cast<const char*>(c.data()), 3 * sizeof(float));
            }
        }
        film.open(dump + ".film.bin", std::ios::binary);
        film_poses.open(dump + ".film.poses", std::ios::binary);
        film_index.open(dump + ".film.tsv");
        film_index << "time\tkeyframes\tloops\tseen\tusable\n";
    }

    DrawResult out;
    std::vector<double> times;
    std::vector<std::vector<double>> usable(eps.size());
    std::vector<std::vector<double>> placed(eps.size());
    // The estimates after the whole map of the first `count` frames has been laid over the building.
    const auto placedPoses = [&](std::size_t count, double tolerance) {
        coverage.shares(rec.seen, count, localizer.graph().poses(), {});
        const HelixPlanarPose motion = coverage.placement(tolerance);
        std::vector<HelixPlanarPose> out_poses;
        for (const HelixPlanarPose& e : localizer.graph().poses()) {
            out_poses.push_back(motion.compose(e));
        }
        return out_poses;
    };
    HelixPlanarPose previous;
    double next_sample = 0.0;
    double error_sum = 0.0;
    double odometry_path = 0.0;
    std::vector<AheadRow> open;  // predicted views that are still to be taken
    for (std::size_t k = 0; k < n; ++k) {
        const Frame& f = rec.frames[k];
        helix_sim::RobotPose truth;
        truth.x = f.x;
        truth.y = f.y;
        truth.z = f.z;
        truth.yaw = f.yaw;
        const helix_sim::RobotPose e = drift.advance(truth, f.path);
        const HelixPlanarPose odometry(e.x, e.y, e.yaw);
        const double ds = k == 0 ? 0.0 : f.path - odometry_path;
        odometry_path = f.path;
        const HelixPlanarPose step = k == 0 ? HelixPlanarPose() : previous.between(odometry);
        std::vector<hesfm::HelixPredictedLoop> expected;
        const hesfm::HelixLocalizerStats stats_before = localizer.stats();
        const std::size_t loops_before = localizer.loops().size();
        double share = 0.0;
        if (predictions != nullptr) {
            expected = planner.expectedLoops(localizer, HelixPlanarPose(f.x, f.y, f.yaw), f.z, f.path);
            hesfm::HelixPredictedView view;
            planner.surface().predictView(HelixPlanarPose(f.x, f.y, f.yaw), f.z,
                                          f.path - config.loop_min_path, 0.0, view);
            share = view.overlaps.empty() ? 0.0 : view.overlaps.front().share;
        }
        localizer.addKeyframe(step, level.drift.step(ds, step.yaw), f.path, f.surfels,
                              HelixPlanarPose(f.x, f.y, f.yaw), f.z);
        previous = odometry;
        if (predictions != nullptr) {
            const auto logDet = [](const Eigen::Matrix3d& information) {
                const Eigen::Matrix3d i = information + Eigen::Vector3d(1.0, 1.0, 1.0).asDiagonal().toDenseMatrix();
                return std::log(i.determinant());
            };
            PredictionRow r;
            r.frame = static_cast<int>(k);
            r.predicted = static_cast<int>(expected.size());
            r.tried = localizer.stats().loops_tried - stats_before.loops_tried;
            r.added = localizer.stats().loops_added - stats_before.loops_added;
            r.share = share;
            r.keyframe = expected.empty() ? -1 : expected.front().keyframe;
            r.log_det = expected.empty() ? 0.0 : logDet(expected.front().information);
            const bool any = localizer.loops().size() > loops_before;
            r.found = any ? localizer.loops()[loops_before].from : -1;
            r.log_det_found = any ? logDet(localizer.loops()[loops_before].registration.information) : 0.0;
            predictions->push_back(r);
        }
        if (predictions != nullptr || aheads != nullptr || beliefs != nullptr) {
            planner.addKeyframe(HelixPlanarPose(f.x, f.y, f.yaw), f.z, f.path, f.surfels);
        }
        if (aheads != nullptr) {
            for (auto r = open.begin(); r != open.end();) {
                if (r->frame != static_cast<int>(k)) {
                    ++r;
                    continue;
                }
                r->overlap = localizer.overlap(r->frame, r->keyframe);
                r->vertical = static_cast<int>(std::count_if(f.surfels.begin(), f.surfels.end(), [&](const hesfm::HelixSurfel& s) {
                    return std::hypot(s.normal.x(), s.normal.y()) >= config.registration.min_horizontal_normal;
                }));
                r->tried = localizer.stats().loops_tried - stats_before.loops_tried;
                r->added = localizer.stats().loops_added - stats_before.loops_added;
                const double at = rec.frames[static_cast<std::size_t>(r->keyframe)].path;
                r->closed = std::any_of(localizer.loops().begin() + static_cast<std::ptrdiff_t>(loops_before), localizer.loops().end(),
                                        [&](const hesfm::HelixLoopRecord& l) {
                                            return std::fabs(rec.frames[static_cast<std::size_t>(l.from)].path - at) <= config.submap_path;
                                        });
                aheads->push_back(*r);
                r = open.erase(r);
            }
            for (const int ahead : {2, 4, 6}) {
                if (k % 3 != 0 || k + static_cast<std::size_t>(ahead) >= n) {
                    continue;
                }
                const Frame& g = rec.frames[k + static_cast<std::size_t>(ahead)];
                const HelixPlanarPose there(g.x, g.y, g.yaw);
                hesfm::HelixPredictedView view;
                planner.surface().predictView(there, g.z, g.path - config.loop_min_path, 0.05, view);
                AheadRow r{};
                r.frame = static_cast<int>(k) + ahead;
                r.ahead = ahead;
                r.rays = planner.surface().config().rays_h * planner.surface().config().rays_v;
                r.known = static_cast<int>(view.ends.size());
                r.unknown = view.unknown;
                double first = -1e9;
                for (const hesfm::HelixPredictedView::Overlap& o : view.overlaps) {  // the places that the planner would promise
                    const double at = rec.frames[static_cast<std::size_t>(o.keyframe)].path;
                    if (r.rank < 2 && std::fabs(at - first) >= config.loop_min_path) {
                        r.share = o.share;
                        r.keyframe = o.keyframe;
                        open.push_back(r);
                        ++r.rank;
                        first = at;
                    }
                }
            }
        }
        if (!covariances.empty()) {
            // What is known of every frame when it is taken: time, pose, new surface and its centre, covariance.
            planner.expectedShare(localizer);
            const HelixPlanarPose& p = planner.accuracy().pose(static_cast<int>(k));
            const Eigen::Vector2d c = planner.surface().centre(static_cast<int>(k));
            const Eigen::Matrix3d s = planner.accuracy().marginal(static_cast<int>(k));
            std::ofstream(covariances + ".heads", k == 0 ? std::ios::trunc : std::ios::app)
                << f.time << ' ' << p.x << ' ' << p.y << ' ' << p.yaw << ' ' << planner.surface().weight(static_cast<int>(k)) << ' '
                << c.x() << ' ' << c.y() << ' ' << s(0, 0) << ' ' << s(0, 1) << ' ' << s(0, 2) << ' ' << s(1, 1) << ' ' << s(1, 2)
                << ' ' << s(2, 2) << '\n';
        }
        if (beliefs != nullptr && (f.time + 1e-9 >= next_belief || k + 1 == n)) {
            next_belief += 20.0;
            BeliefRow b;
            b.time = f.time;
            b.expected = planner.expectedShare(localizer);
            const std::vector<HelixPlanarPose> estimates = placedPoses(k + 1, planner_config.tolerance);
            b.actual = coverage.shares(rec.seen, k + 1, estimates, {planner_config.tolerance}).front() /
                       std::max(f.c_s, 1e-9);
            b.head_nees = b.mean_nees = 0.0;
            const hesfm::HelixToleranceTable table(planner_config.tolerance);
            for (std::size_t i = 1; i <= k; ++i) {
                const int index = static_cast<int>(i);
                const HelixPlanarPose& t = rec.seen[i].pose;
                const HelixPlanarPose& p = estimates[i];
                const Eigen::Vector3d err(p.x - t.x, p.y - t.y, hesfm::helixWrapAngle(p.yaw - t.yaw));
                Eigen::Matrix3d s = planner.accuracy().marginal(index);
                const Eigen::Vector2d c = planner.surface().centre(index);
                const double sure = table(hesfm::helixPointCovariance(t, s, c));
                const Eigen::Vector2d moved(err.x() - err.z() * (c.y() - t.y),
                                            err.y() + err.z() * (c.x() - t.x));
                const double w = planner.surface().weight(index);
                const std::size_t bin = std::min<std::size_t>(9, static_cast<std::size_t>(10.0 * sure));
                b.surface[bin] += w;
                b.promised[bin] += w * sure;
                b.kept[bin] += moved.norm() <= planner_config.tolerance ? w : 0.0;
                s.diagonal() += Eigen::Vector3d(1e-6, 1e-6, 1e-8);
                b.head_nees = err.dot(s.inverse() * err);
                b.mean_nees += b.head_nees / static_cast<double>(k);
            }
            beliefs->push_back(b);
            if (!covariances.empty()) {
                // The joint covariance of the placed map: frames, then time, pose, weight, centre of each, then 3n x 3n floats.
                std::ofstream co(covariances + "." + std::to_string(k) + ".cov", std::ios::binary);
                const int count = static_cast<int>(k) + 1;
                co.write(reinterpret_cast<const char*>(&count), sizeof(count));
                for (int i = 0; i < count; ++i) {
                    const HelixPlanarPose& p = planner.accuracy().pose(i);
                    const Eigen::Vector2d c = planner.surface().centre(i);
                    const double row[7] = {rec.frames[static_cast<std::size_t>(i)].time, p.x, p.y, p.yaw, planner.surface().weight(i), c.x(), c.y()};
                    co.write(reinterpret_cast<const char*>(row), sizeof(row));
                }
                const Eigen::MatrixXf s = planner.accuracy().covariance().cast<float>();
                co.write(reinterpret_cast<const char*>(s.data()), static_cast<std::streamsize>(sizeof(float) * static_cast<std::size_t>(s.size())));
            }
        }
        if (map_rows != nullptr && (f.time + 1e-9 >= next_map || k + 1 == n)) {
            next_map = f.time + map_step;
            std::vector<HelixPlanarPose> estimates = localizer.graph().poses();
            const HelixPlanarPose motion = helix_sim::fitTrajectory(rec.seen, estimates).motion;
            for (HelixPlanarPose& e : estimates) {
                e = motion.compose(e);
            }
            map_rows->push_back({f.time, map_scores->scores(rec.seen, k + 1, estimates, kMapDistances)});
        }
        if (!dump.empty() && !dumped && (f.time + 1e-9 >= dump_time || k + 1 == n)) {
            dumped = true;
            const std::vector<HelixPlanarPose> estimates = placedPoses(k + 1, planner_config.tolerance);
            coverage.shares(rec.seen, k + 1, estimates, {});
            const std::vector<float> moved = coverage.displacements();
            std::ofstream vo(dump + ".voxels.bin", std::ios::binary);
            for (std::size_t v = 0; v < moved.size(); ++v) {
                if (voxels.voxels[v].observable()) {
                    const Eigen::Vector3f c = voxels.centre(voxels.voxels[v]).cast<float>();
                    const float row[4] = {c.x(), c.y(), c.z(), moved[v]};
                    vo.write(reinterpret_cast<const char*>(row), sizeof(row));
                }
            }
            std::ofstream mo(dump + ".map.bin", std::ios::binary);
            for (const Eigen::Vector4f& p : map_scores->points(rec.seen, k + 1, estimates)) {
                mo.write(reinterpret_cast<const char*>(p.data()), 4 * sizeof(float));
            }
            std::ofstream po(dump + ".poses.tsv");
            po << "time\tx\ty\tyaw\tx_est\ty_est\tyaw_est\n";
            for (std::size_t i = 0; i <= k; ++i) {
                const HelixPlanarPose& e = estimates[i];
                po << rec.frames[i].time << '\t' << rec.frames[i].x << '\t' << rec.frames[i].y << '\t'
                   << rec.frames[i].yaw << '\t' << e.x << '\t' << e.y << '\t' << e.yaw << "\n";
            }
            std::ofstream lo(dump + ".loops.tsv");
            lo << "from\tto\n";
            for (const hesfm::HelixLoopRecord& l : localizer.loops()) {
                lo << l.from << '\t' << l.to << "\n";
            }
        }
        if (film.is_open() && (f.time + 1e-9 >= next_film || k + 1 == n)) {
            next_film = f.time + film_step;
            const std::vector<HelixPlanarPose> estimates = placedPoses(k + 1, planner_config.tolerance);
            coverage.shares(rec.seen, k + 1, estimates, {});
            const std::vector<float> moved = coverage.displacements();
            std::vector<uint8_t> row;
            std::size_t seen = 0;
            std::size_t good = 0;
            for (std::size_t v = 0; v < moved.size(); ++v) {
                if (voxels.voxels[v].observable()) {
                    row.push_back(moved[v] < 0.0F ? 0 : static_cast<uint8_t>(std::min(255.0F, 1.0F + std::round(1000.0F * moved[v]))));
                    seen += moved[v] >= 0.0F ? 1 : 0;
                    good += moved[v] >= 0.0F && moved[v] <= planner_config.tolerance ? 1 : 0;
                }
            }
            film.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(row.size()));
            for (std::size_t i = 0; i <= k; ++i) {
                const float pose[3] = {static_cast<float>(estimates[i].x), static_cast<float>(estimates[i].y),
                                       static_cast<float>(estimates[i].yaw)};
                film_poses.write(reinterpret_cast<const char*>(pose), sizeof(pose));
            }
            film_index << f.time << '\t' << k + 1 << '\t' << localizer.loops().size() << '\t'
                       << static_cast<double>(seen) / static_cast<double>(row.size()) << '\t'
                       << static_cast<double>(good) / static_cast<double>(row.size()) << "\n";
        }
        const HelixPlanarPose& now = localizer.pose(static_cast<int>(k));
        out.final_error = std::hypot(now.x - f.x, now.y - f.y);
        out.final_yaw = std::fabs(hesfm::helixWrapAngle(now.yaw - f.yaw)) * 180.0 / 3.14159265358979;
        error_sum += out.final_error;

        // ---- usable coverage now ----
        if (f.time + 1e-9 < next_sample && k + 1 < n) {
            continue;
        }
        next_sample = f.time + time_step;
        const std::vector<double> now_usable =
            coverage.shares(rec.seen, k + 1, localizer.graph().poses(), eps);
        times.push_back(f.time);
        for (std::size_t j = 0; j < eps.size(); ++j) {
            usable[j].push_back(now_usable[j]);
            placed[j].push_back(coverage.placedShare(coverage.placement(eps[j]), eps[j]));
        }
    }
    out.mean_error = error_sum / static_cast<double>(n);
    double sq = 0.0;
    for (std::size_t k = 0; k < n; ++k) {
        const HelixPlanarPose& p = localizer.pose(static_cast<int>(k));
        sq += std::pow(p.x - rec.frames[k].x, 2) + std::pow(p.y - rec.frames[k].y, 2);
    }
    out.rmse_final = std::sqrt(sq / static_cast<double>(n));
    for (std::size_t j = 0; j < eps.size(); ++j) {
        out.auc.push_back(timeAverage(times, usable[j], budget));
        out.end.push_back(usable[j].back());
        out.placed_auc.push_back(timeAverage(times, placed[j], budget));
        out.placed_end.push_back(placed[j].back());
    }
    out.stats = localizer.stats();
    out.false_loops = helix_sim::countFalseLoops(localizer, rec.seen);

    auto truthOf = [&](int i) {
        const Frame& f = rec.frames[static_cast<std::size_t>(i)];
        return HelixPlanarPose(f.x, f.y, f.yaw);
    };
    const std::vector<hesfm::HelixPoseFactor>& all = localizer.graph().factors();
    std::size_t loop = 0;
    for (std::size_t i = 0; i < all.size(); ++i) {
        const hesfm::HelixPoseFactor& f = all[i];
        const bool sequential = !f.robust && i > 0 && !all[i - 1].robust && all[i - 1].to == f.to;
        if (!f.robust && !sequential) {
            continue;
        }
        const Eigen::Vector3d e = hesfm::helixFactorError(truthOf(f.from), truthOf(f.to), f.measurement);
        while (f.robust && i >= localizer.loops()[loop].first_factor + localizer.loops()[loop].factors) {
            ++loop;
        }
        const hesfm::HelixLoopRecord record = f.robust ? localizer.loops()[loop] : hesfm::HelixLoopRecord();
        if (factors != nullptr) {
            Eigen::Matrix3d info = f.information;
            info.diagonal() += Eigen::Vector3d(1e-6, 1e-6, 1e-6);
            const Eigen::Matrix3d cov = info.inverse();
            const double mean = 0.5 * (cov(0, 0) + cov(1, 1));
            const double half = std::hypot(0.5 * (cov(0, 0) - cov(1, 1)), cov(0, 1));
            FactorRow row{f.robust ? 'l' : 's', e.x(), e.y(), e.z(), e.dot(f.information * e),
                          record.overlap, std::sqrt(mean + half), std::sqrt(cov(2, 2)), record.prior_xy,
                          record.registration.inlier_ratio, f.from, f.to, record.registration.inliers, -1, 0.0,
                          record.registration.contradiction, 0.0};
            if (f.robust && std::hypot(e.x(), e.y()) > 0.3) {
                // The same two views, matched from the true pose.
                hesfm::HelixSurfelList all_surfels, moved;
                hesfm::HelixFreeSpace space;
                std::vector<hesfm::HelixFreeView> views;
                views.reserve(static_cast<std::size_t>(2 * config.submap_keyframes) + 2);
                const auto view = [&](int j) {
                    const Frame& g = rec.frames[static_cast<std::size_t>(j)];
                    views.emplace_back();
                    views.back().build(g.surfels, Eigen::Vector3f(0.0F, 0.0F, static_cast<float>(g.z)));
                    return &views.back();
                };
                const int last = std::min(f.from + config.submap_keyframes, f.to - 1);
                for (int j = std::max(0, f.from - config.submap_keyframes); j <= last; ++j) {
                    const Frame& g = rec.frames[static_cast<std::size_t>(j)];
                    if (std::fabs(g.path - rec.frames[static_cast<std::size_t>(f.from)].path) <= config.submap_path) {
                        hesfm::helixTransformSurfels(g.surfels, truthOf(f.from).between(truthOf(j)), moved);
                        all_surfels.insert(all_surfels.end(), moved.begin(), moved.end());
                        space.target.push_back({truthOf(f.from).between(truthOf(j)), view(j)});
                    }
                }
                hesfm::HelixSurfelIndex index;
                index.build(all_surfels, config.index_cell);
                const Eigen::Matrix3d tight = Eigen::Vector3d(4e-4, 4e-4, 1e-4).asDiagonal();
                space.source = view(f.to);
                const hesfm::HelixRegistration r = hesfm::helixRegister(
                    rec.frames[static_cast<std::size_t>(f.to)].surfels, index, truthOf(f.from).between(truthOf(f.to)),
                    tight, config.registration, &space);
                row.true_inliers = r.inliers;
                row.true_ratio = r.inlier_ratio;
                row.true_contradiction = r.contradiction;
            }
            factors->push_back(row);
        }
    }
    out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    // Eigen splits a matrix product by the caches of the core it runs on, and one processor may have two kinds of cores.
    // With fixed sizes the sums, and so the flights, are the same on all of them.
    Eigen::setCpuCacheSizes(48 << 10, 2 << 20, 30 << 20);
    std::string scan, root, cache_root, steps, cache_file, out_path, factor_path, prediction_path, ahead_path;
    std::string belief_path, map_path;
    double map_step = 30.0;
    std::string dump_path, covariance_path;
    double dump_time = 1e9;
    double film_step = 0.0;
    uint64_t seed = 1;
    int draws = 10;
    int first_draw = 0;
    int threads = 1;
    double budget = 0.0;
    double time_step = 5.0;
    double max_difference = 0.01;  ///< of C_s between the log and the rendered frames
    std::vector<double> eps = {0.05, 0.1, 0.2, 0.3, 0.5};
    std::vector<Level> levels;
    std::vector<Mode> modes;
    hesfm::HelixLocalizerConfig config;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (i + 1 >= argc) {
            die("no value for " + key);
        }
        const std::string value = argv[++i];
        if (key == "--scan") scan = value;
        else if (key == "--scannet-root") root = value;
        else if (key == "--cache-root") cache_root = value;
        else if (key == "--steps") steps = value;
        else if (key == "--frames-cache") cache_file = value;
        else if (key == "--seed") seed = std::strtoull(value.c_str(), nullptr, 10);
        else if (key == "--draws") draws = std::atoi(value.c_str());
        else if (key == "--first-draw") first_draw = std::atoi(value.c_str());
        else if (key == "--threads") threads = std::atoi(value.c_str());
        else if (key == "--budget-time") budget = std::atof(value.c_str());
        else if (key == "--time-step") time_step = std::atof(value.c_str());
        else if (key == "--max-difference") max_difference = std::atof(value.c_str());
        else if (key == "--out") out_path = value;
        else if (key == "--factors") factor_path = value;
        else if (key == "--predictions") prediction_path = value;
        else if (key == "--ahead") ahead_path = value;
        else if (key == "--covariances") covariance_path = value;
        else if (key == "--beliefs") belief_path = value;
        else if (key == "--map-scores") map_path = value;
        else if (key == "--map-step") map_step = std::atof(value.c_str());
        else if (key == "--dump") dump_path = value;
        else if (key == "--dump-time") dump_time = std::atof(value.c_str());
        else if (key == "--film") film_step = std::atof(value.c_str());
        else if (key == "--max-contradiction") config.registration.max_contradiction = std::atof(value.c_str());
        else if (key == "--independent") config.registration.independent = std::atoi(value.c_str()) != 0;
        else if (key == "--normal-noise") config.registration.normal_noise = std::atof(value.c_str());
        else if (key == "--submap-error") config.submap_error = std::atoi(value.c_str()) != 0;
        else if (key == "--per-view") config.per_view = std::atoi(value.c_str()) != 0;
        else if (key == "--covariance-scale") config.registration.covariance_scale = std::atof(value.c_str());
        else if (key == "--eps") {
            eps.clear();
            for (const std::string& e : split(value, ',')) {
                eps.push_back(std::atof(e.c_str()));
            }
        } else if (key == "--level") {
            const std::vector<std::string> p = split(value, ':');
            if (p.size() != 3 && p.size() != 4) {
                die("--level name:q_xy:q_psi[:q_turn]");
            }
            levels.push_back({p[0], {std::atof(p[1].c_str()), std::atof(p[2].c_str()),
                                     p.size() == 4 ? std::atof(p[3].c_str()) : 0.0}});
        } else if (key == "--mode") {
            if (value == "odometry") modes.push_back({value, false, false});
            else if (value == "sequential") modes.push_back({value, true, false});
            else if (value == "loops") modes.push_back({value, false, true});
            else if (value == "full") modes.push_back({value, true, true});
            else die("unknown mode " + value);
        } else {
            die("unknown option " + key);
        }
    }
    if (scan.empty() || root.empty() || cache_root.empty() || steps.empty() || out_path.empty() ||
        !(budget > 0.0) || levels.empty() || modes.empty()) {
        die("--scan --scannet-root --cache-root --steps --budget-time --level --mode --out are required");
    }

    std::string error;
    helix_sim::VoxelSet voxels;
    if (!helix_sim::readVoxels(cache_root + "/" + scan + "/voxels.bin", voxels, &error)) {
        die(error);
    }
    Recording rec;

    if (cache_file.empty() || !readCache(cache_file, rec.frames)) {
        std::vector<helix_sim::NoiseKey> keys;
        rec.frames = readSteps(steps, keys, seed);
        helix_sim::SceneLoadOptions load;
        load.scannet_root = root;
        load.scan = scan;
        helix_sim::Scene scene;
        if (!helix_sim::loadScanNetScene(load, scene, &error)) {
            die(error);
        }
        helix_sim::Bvh bvh;
        bvh.build(scene.vertices, scene.faces);
        const helix_sim::CameraModel camera;  // the camera and noise of the protocol
        const helix_sim::Renderer renderer(scene, bvh, camera);
        const hesfm::HelixSurfelConfig surfel_config;
        helix_sim::CoverageTracker tracker(voxels);
        helix_sim::RenderedFrame frame;
        double worst = 0.0;
        long long on_border = 0;
        long long in_range = 0;
        for (std::size_t k = 0; k < rec.frames.size(); ++k) {
            Frame& f = rec.frames[k];
            helix_sim::RenderOptions options;
            options.key = keys[k];
            options.max_trace_range = camera.range_max;
            renderer.render(helix_sim::makeBodyPose(f.x, f.y, f.z, f.yaw), options, frame);
            tracker.addFrame(frame);
            worst = std::max(worst, std::fabs(tracker.coverage() - f.c_s));
            for (std::size_t p = 0; p < frame.in_range.size(); ++p) {
                if (frame.in_range[p] == 0) {
                    continue;
                }
                ++in_range;
                // A surface on a voxel border: rounding decides the voxel.
                bool border = false;
                for (int a = 0; a < 3; ++a) {
                    const double g = frame.point_true[p](a) / voxels.resolution;
                    border = border || std::fabs(g - std::round(g)) < 1e-4;
                }
                on_border += border ? 1 : 0;
            }
            f.hits = helix_sim::observedVoxels(frame, voxels);
            helix_sim::frameSurfels(frame, HelixPlanarPose(f.x, f.y, f.yaw), f.z, surfel_config,
                                    f.surfels);
        }
        std::fprintf(stderr,
                     "%s: %zu frames rendered, C_s %.6f at the end (log %.6f), largest difference "
                     "%.6f, %.1f %% of the hits on a voxel border\n",
                     scan.c_str(), rec.frames.size(), tracker.coverage(), rec.frames.back().c_s,
                     worst, 100.0 * static_cast<double>(on_border) /
                                static_cast<double>(std::max<long long>(in_range, 1)));
        if (worst > max_difference) {
            die("the rendered frames do not match the log");
        }
        if (!cache_file.empty()) {
            writeCache(cache_file, rec.frames);
        }
    }
    std::vector<double> t, c;
    for (Frame& f : rec.frames) {
        t.push_back(f.time);
        c.push_back(f.c_s);
        rec.seen.push_back({HelixPlanarPose(f.x, f.y, f.yaw), std::move(f.hits)});
    }
    const double raw_auc = timeAverage(t, c, budget);

    struct Job {
        std::size_t level, mode;
        int draw;
    };
    std::vector<Job> jobs;
    for (std::size_t l = 0; l < levels.size(); ++l) {
        for (std::size_t m = 0; m < modes.size(); ++m) {
            for (int d = 0; d < draws; ++d) {
                jobs.push_back({l, m, first_draw + d});
            }
        }
    }
    std::vector<DrawResult> results(jobs.size());
    std::vector<std::vector<FactorRow>> factors(jobs.size());
    std::vector<std::vector<PredictionRow>> predictions(jobs.size());
    std::vector<std::vector<AheadRow>> aheads(jobs.size());
    std::vector<std::vector<BeliefRow>> beliefs(jobs.size());
    std::vector<std::vector<MapRow>> map_rows(jobs.size());
    const helix_sim::MapScores map_scores(voxels);
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (std::size_t j = 0; j < jobs.size(); ++j) {
        results[j] = runDraw(rec, voxels, levels[jobs[j].level], modes[jobs[j].mode],
                             static_cast<uint64_t>(jobs[j].draw), eps, budget, time_step, config,
                             factor_path.empty() ? nullptr : &factors[j],
                             prediction_path.empty() ? nullptr : &predictions[j],
                             ahead_path.empty() ? nullptr : &aheads[j],
                             belief_path.empty() ? nullptr : &beliefs[j], &map_scores, map_step,
                             map_path.empty() ? nullptr : &map_rows[j], j == 0 ? dump_path : std::string(),
                             dump_time, film_step, j == 0 ? covariance_path : std::string());
    }

    std::ofstream out(out_path);
    out << "scan\tlevel\tq_xy\tq_psi\tq_turn\tmode\tdraw\tframes\tpath\traw_auc\traw_end\tfinal_error\t"
           "final_yaw_deg\tmean_error\trmse_final\tseq_tried\tseq_added\tloops_tried\tloops_added\t"
           "false_loops\trej_reg\trej_gate\tms";
    for (double e : eps) {
        out << "\tauc_" << e << "\tend_" << e << "\tplaced_auc_" << e << "\tplaced_end_" << e;
    }
    out << "\n";
    for (std::size_t j = 0; j < jobs.size(); ++j) {
        const DrawResult& r = results[j];
        const Level& l = levels[jobs[j].level];
        out << scan << '\t' << l.name << '\t' << l.drift.q_xy << '\t' << l.drift.q_psi << '\t' << l.drift.q_turn << '\t'
            << modes[jobs[j].mode].name << '\t' << jobs[j].draw << '\t' << rec.frames.size() << '\t'
            << rec.frames.back().path << '\t' << raw_auc << '\t' << rec.frames.back().c_s << '\t'
            << r.final_error << '\t' << r.final_yaw << '\t' << r.mean_error << '\t' << r.rmse_final
            << '\t' << r.stats.sequential_tried << '\t' << r.stats.sequential_added << '\t'
            << r.stats.loops_tried << '\t' << r.stats.loops_added << '\t' << r.false_loops << '\t'
            << r.stats.rejected_registration << '\t' << r.stats.rejected_gate << '\t' << r.ms;
        for (std::size_t e = 0; e < eps.size(); ++e) {
            out << '\t' << r.auc[e] << '\t' << r.end[e] << '\t' << r.placed_auc[e] << '\t' << r.placed_end[e];
        }
        out << "\n";
    }
    if (!factor_path.empty()) {
        std::ofstream fo(factor_path);
        fo << "level\tmode\tdraw\tkind\tex\tey\teyaw\tchi2\toverlap\tsxy\tsyaw\tprior\tratio\tfrom\tto\tinliers\ttrue_inliers\ttrue_ratio\tcontradiction\ttrue_contradiction\n";
        for (std::size_t j = 0; j < jobs.size(); ++j) {
            for (const FactorRow& r : factors[j]) {
                fo << levels[jobs[j].level].name << '\t' << modes[jobs[j].mode].name << '\t'
                   << jobs[j].draw << '\t' << r.kind << '\t' << r.ex << '\t' << r.ey << '\t'
                   << r.eyaw << '\t' << r.chi2 << '\t' << r.overlap << '\t' << r.sxy << '\t'
                   << r.syaw << '\t' << r.prior << '\t' << r.ratio << '\t' << r.from << '\t' << r.to << '\t'
                   << r.inliers << '\t' << r.true_inliers << '\t' << r.true_ratio << '\t'
                   << r.contradiction << '\t' << r.true_contradiction << "\n";
            }
        }
    }
    if (!prediction_path.empty()) {
        std::ofstream po(prediction_path);
        po << "level\tmode\tdraw\tframe\tpredicted\ttried\tadded\tshare\tkeyframe\tfound\tlog_det\t"
              "log_det_found\n";
        for (std::size_t j = 0; j < jobs.size(); ++j) {
            for (const PredictionRow& r : predictions[j]) {
                po << levels[jobs[j].level].name << '\t' << modes[jobs[j].mode].name << '\t'
                   << jobs[j].draw << '\t' << r.frame << '\t' << r.predicted << '\t' << r.tried << '\t'
                   << r.added << '\t' << r.share << '\t' << r.keyframe << '\t' << r.found << '\t'
                   << r.log_det << '\t' << r.log_det_found << "\n";
            }
        }
    }
    if (!ahead_path.empty()) {
        std::ofstream ao(ahead_path);
        ao << "level\tdraw\tframe\tahead\trays\tknown\tunknown\trank\tkeyframe\tshare\toverlap\tvertical\ttried\tadded\tclosed\n";
        for (std::size_t j = 0; j < jobs.size(); ++j) {
            for (const AheadRow& r : aheads[j]) {
                ao << levels[jobs[j].level].name << '\t' << jobs[j].draw << '\t' << r.frame << '\t' << r.ahead << '\t'
                   << r.rays << '\t' << r.known << '\t' << r.unknown << '\t' << r.rank << '\t' << r.keyframe << '\t'
                   << r.share << '\t' << r.overlap << '\t' << r.vertical << '\t' << r.tried << '\t' << r.added << '\t'
                   << r.closed << "\n";
            }
        }
    }
    if (!map_path.empty()) {
        std::ofstream mo(map_path);
        mo << "level\tmode\tdraw\ttime";
        for (const double d : kMapDistances) {
            mo << "\tcompletion_" << d << "\tprecision_" << d << "\tf_" << d;
        }
        mo << "\n";
        for (std::size_t j = 0; j < jobs.size(); ++j) {
            for (const MapRow& r : map_rows[j]) {
                mo << levels[jobs[j].level].name << '\t' << modes[jobs[j].mode].name << '\t' << jobs[j].draw << '\t'
                   << r.time;
                for (const helix_sim::MapScores::Score& q : r.scores) {
                    mo << '\t' << q.completion << '\t' << q.precision << '\t' << q.f();
                }
                mo << "\n";
            }
        }
    }
    if (!belief_path.empty()) {
        std::ofstream bo(belief_path);
        bo << "level\tmode\tdraw\ttime\texpected\tactual\thead_nees\tmean_nees";
        for (int i = 0; i < 10; ++i) {
            bo << "\tsurface" << i << "\tpromised" << i << "\tkept" << i;
        }
        bo << "\n";
        for (std::size_t j = 0; j < jobs.size(); ++j) {
            for (const BeliefRow& r : beliefs[j]) {
                bo << levels[jobs[j].level].name << '\t' << modes[jobs[j].mode].name << '\t'
                   << jobs[j].draw << '\t' << r.time << '\t' << r.expected << '\t' << r.actual << '\t'
                   << r.head_nees << '\t' << r.mean_nees;
                for (std::size_t i = 0; i < r.surface.size(); ++i) {
                    bo << '\t' << r.surface[i] << '\t' << r.promised[i] << '\t' << r.kept[i];
                }
                bo << "\n";
            }
        }
    }
    return out ? 0 : 1;
}
