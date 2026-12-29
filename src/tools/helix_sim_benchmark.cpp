/**
 * @file helix_sim_benchmark.cpp
 * @brief Offline teleport-camera exploration benchmark on ScanNet meshes.
 * @author Anonymous Authors
 * @date 2026
 *
 * ROS-free. A simulated depth camera is placed at chosen poses; depth and
 * semantics are rendered from the labelled ground-truth mesh.
 *
 * Subcommands
 *   render-check   load a scan, render a set of poses, print the hit fraction,
 *                  the in-range fraction, the label histogram and the time per
 *                  frame. Optionally dump the noise-free depth for an
 *                  independent check (scripts/benchmark/helix_sim_check_render.py).
 *
 *   prepare        per-scan ground truth, cached under <cache-root>/<scan>/:
 *                  surface voxels V_gt, the navigable mask, the observable set
 *                  V_obs, the start poses and the per-instance ground truth.
 *   path-check     plan a path between every pair of start poses on the cached
 *                  navigable grid (a check of the cache and of the planner).
 *
 *   replay-human   replay the scan's real camera trajectory (cached poses, real
 *                  height and pitch) through renderer -> semantic model ->
 *                  mapper -> metrics. The reference row of the benchmark and
 *                  the end-to-end check of everything except the planners.
 *   dump-hbf       write the frames of the same replay as .hbf files so the
 *                  stock hesfm_benchmark can map them (independent check).
 *
 *   run            one planned episode from a frozen start pose: an in-place
 *                  360 deg scan at the start (--start-panorama), then a
 *                  policy proposes ranked goals, the executor moves the camera
 *                  along the oracle path, every frame is fused and measured.
 *                  Every policy runs on the same shared layers
 *                  (helix_sim/layers.h): simulated odometry drift, the
 *                  free-space layer (built from the depth returns and the
 *                  max-range rays, --carve-max-range; --carve-no-return on also
 *                  carves the rays that leave the mesh) and the object layer, and
 *                  every policy that plans on clusters keeps the same target
 *                  memory (helix_sim/helix_policy.h). Policies: helix_full,
 *                  the ablations abl_p4, abl_p3p4, abl_p2p3p4, abl_p1p2p3, abl_p1p2p4,
 *                  helix_entropy (all tiers, entropy as the uncertainty signal) and
 *                  helix_surface (helix_sim/helix_policy.h), the baselines
 *                  nearest_frontier, fuel_style (helix_sim/baselines.h),
 *                  entropy_ig, nbvp (helix_sim/nbvp_policy.h), and random.
 *
 * The dataset root comes from --scannet-root or the environment variable
 * HELIX_SIM_SCANNET_ROOT, the cache root from --cache-root or HELIX_SIM_CACHE_ROOT.
 * render-check writes nothing unless --dump or --json is given. run and
 * replay-human write the final map with --dump-map <csv> (the CSV layout of
 * hesfm_benchmark --dump-map) and, with --dump-map-every <n>, the map after
 * every n-th frame; the dumps read the map only.
 *
 * This file is the command line as a library function,
 * helix_sim::benchmarkMain() (helix_sim/benchmark_main.h). The stock binary
 * is helix_sim_benchmark_main.cpp; a binary that adds policies registers them
 * first and then calls the same function (the separate package helix_fuel
 * adds `fuel` this way).
 */

#include "helix_sim/benchmark_main.h"
#include "helix_sim/bvh.h"
#include "helix_sim/camera.h"
#include "helix_sim/episode.h"
#include "helix_sim/estimated_map.h"
#include "helix_sim/executor.h"
#include "helix_sim/flight_link.h"
#include "helix_sim/helix_policy.h"
#include "helix_sim/json_min.h"
#include "helix_sim/layers.h"
#include "helix_sim/localization.h"
#include "helix_sim/mapper_adapter.h"
#include "helix_sim/metrics.h"
#include "helix_sim/navgrid.h"
#include "helix_sim/policies.h"
#include "helix_sim/prepare.h"
#include "helix_sim/replay.h"
#include "helix_sim/scene.h"
#include "helix_sim/bank.h"
#include "helix_sim/semantic_model.h"
#include "helix_sim/sim_config.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

using helix_sim::Bvh;
using helix_sim::CameraModel;
using helix_sim::RenderedFrame;
using helix_sim::Scene;

constexpr double kPi = 3.14159265358979323846;

// =============================================================================
// Command line
// =============================================================================

/// "--key value" options and bare "--flag" switches.
class Args {
public:
    Args(int argc, char** argv, int first) {
        for (int i = first; i < argc; ++i) {
            std::string a = argv[i];
            if (a.rfind("--", 0) != 0) {
                error_ = "unexpected argument: " + a;
                return;
            }
            a = a.substr(2);
            // Values may start with '-' (negative numbers) but never with "--".
            if (i + 1 < argc && std::strncmp(argv[i + 1], "--", 2) != 0) {
                const std::string value = argv[++i];
                // "--set" may be given more than once: the lists are joined.
                if (a == "set" && values_.count(a) > 0 && !values_[a].empty()) {
                    values_[a] += ";" + value;
                } else {
                    values_[a] = value;
                }
            } else {
                values_[a] = "";
            }
        }
    }

    const std::string& error() const { return error_; }
    bool has(const std::string& key) const { return values_.count(key) > 0; }

    std::string str(const std::string& key, const std::string& fallback = "") {
        used_.push_back(key);
        const auto it = values_.find(key);
        return it == values_.end() ? fallback : it->second;
    }
    double num(const std::string& key, double fallback) {
        const std::string s = str(key);
        return s.empty() ? fallback : std::strtod(s.c_str(), nullptr);
    }
    long long integer(const std::string& key, long long fallback) {
        const std::string s = str(key);
        return s.empty() ? fallback : std::strtoll(s.c_str(), nullptr, 10);
    }
    bool flag(const std::string& key) {
        used_.push_back(key);
        return values_.count(key) > 0;
    }

    /// First option that no accessor asked for (a typo), empty if none.
    std::string firstUnknown() const {
        for (const auto& kv : values_) {
            if (std::find(used_.begin(), used_.end(), kv.first) == used_.end()) {
                return kv.first;
            }
        }
        return "";
    }

private:
    std::map<std::string, std::string> values_;
    std::vector<std::string> used_;
    std::string error_;
};

std::string scannetRoot(Args& args) {
    std::string root = args.str("scannet-root");
    if (root.empty()) {
        const char* env = std::getenv("HELIX_SIM_SCANNET_ROOT");
        if (env != nullptr) {
            root = env;
        }
    }
    return root;
}

/// Seeded 64-bit generator for pose sampling (splitmix64).
struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double uniform() { return (static_cast<double>(next() >> 11) + 0.5) / 9007199254740992.0; }
};

struct Pose4 {
    double x, y, z, yaw;  // yaw [rad]
};

bool parsePoses(const std::string& text, std::vector<Pose4>& poses) {
    std::stringstream all(text);
    std::string item;
    while (std::getline(all, item, ';')) {
        if (item.empty()) {
            continue;
        }
        std::replace(item.begin(), item.end(), ',', ' ');
        std::istringstream ss(item);
        Pose4 p;
        double yaw_deg;
        if (!(ss >> p.x >> p.y >> p.z >> yaw_deg)) {
            return false;
        }
        p.yaw = yaw_deg * kPi / 180.0;
        poses.push_back(p);
    }
    return !poses.empty();
}

// =============================================================================
// render-check
// =============================================================================

int usageRenderCheck() {
    std::fprintf(stderr,
        "usage: helix_sim_benchmark render-check --scan <scan> [options]\n"
        "  --scannet-root <dir>   dataset root (default: $HELIX_SIM_SCANNET_ROOT)\n"
        "  --poses \"x,y,z,yaw_deg;...\"  explicit body poses (axis-aligned frame)\n"
        "  --num-poses <N>        number of sampled poses when --poses is absent (8)\n"
        "  --sample centre|bbox   centre: along the long centre line of the bounding box,\n"
        "                         yaw stepping 45 deg; bbox: seeded uniform in the box\n"
        "                         (0.3 m inset) with uniform yaw (default centre)\n"
        "  --height <m>           z of sampled poses (1.2)\n"
        "  --pitch-deg <deg>      mount pitch, positive down (20)\n"
        "  --seed <n>             seed of pose sampling and depth noise (0)\n"
        "  --no-noise             disable depth noise and dropout\n"
        "  --label-source auto|ply|rebuilt   (auto)\n"
        "  --brute-force <K>      also check K rays per pose against brute force (0)\n"
        "  --dump <file>          write poses + noise-free range + triangle ids\n"
        "  --json <file>          write the summary as JSON\n");
    return 2;
}

int runRenderCheck(Args& args) {
    using clock = std::chrono::steady_clock;

    helix_sim::SceneLoadOptions load;
    load.scannet_root = scannetRoot(args);
    load.scan = args.str("scan");
    const std::string label_source = args.str("label-source", "auto");
    const std::string poses_text = args.str("poses");
    const int num_poses = static_cast<int>(args.integer("num-poses", 8));
    const std::string sample = args.str("sample", "centre");
    const double height = args.num("height", 1.2);
    const uint64_t seed = static_cast<uint64_t>(args.integer("seed", 0));
    const bool no_noise = args.flag("no-noise");
    const int brute_force = static_cast<int>(args.integer("brute-force", 0));
    const std::string dump_path = args.str("dump");
    const std::string json_path = args.str("json");
    CameraModel camera;
    camera.mount_pitch_deg = args.num("pitch-deg", camera.mount_pitch_deg);

    if (!args.error().empty() || !args.firstUnknown().empty()) {
        std::fprintf(stderr, "error: %s\n",
                     !args.error().empty() ? args.error().c_str()
                                           : ("unknown option --" + args.firstUnknown()).c_str());
        return usageRenderCheck();
    }
    if (load.scan.empty() || load.scannet_root.empty()) {
        std::fprintf(stderr, "error: --scan and a dataset root are required\n");
        return usageRenderCheck();
    }
    if (label_source == "auto") {
        load.label_source = helix_sim::LabelSource::AUTO;
    } else if (label_source == "ply") {
        load.label_source = helix_sim::LabelSource::LABELS_PLY;
    } else if (label_source == "rebuilt") {
        load.label_source = helix_sim::LabelSource::REBUILT;
    } else {
        std::fprintf(stderr, "error: bad --label-source %s\n", label_source.c_str());
        return usageRenderCheck();
    }
    if (sample != "centre" && sample != "bbox") {
        std::fprintf(stderr, "error: bad --sample %s\n", sample.c_str());
        return usageRenderCheck();
    }

    // ---- scene ----
    Scene scene;
    std::string error;
    const auto t_load0 = clock::now();
    if (!helix_sim::loadScanNetScene(load, scene, &error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    const double load_ms = std::chrono::duration<double, std::milli>(clock::now() - t_load0).count();

    std::size_t labelled = 0;
    std::size_t with_instance = 0;
    for (std::size_t i = 0; i < scene.numVertices(); ++i) {
        labelled += scene.vertex_sun37[i] != helix_sim::kIgnoreLabel ? 1U : 0U;
        with_instance += scene.vertex_instance[i] >= 0 ? 1U : 0U;
    }
    const double labelled_frac = static_cast<double>(labelled) / scene.numVertices();
    const double instance_frac = static_cast<double>(with_instance) / scene.numVertices();

    const auto t_bvh0 = clock::now();
    Bvh bvh;
    bvh.build(scene.vertices, scene.faces);
    const double bvh_ms = std::chrono::duration<double, std::milli>(clock::now() - t_bvh0).count();

    const char* source_name =
        scene.label_source == helix_sim::LabelSource::LABELS_PLY ? "labels_ply" : "rebuilt";
    std::printf("scan %s: %zu vertices, %zu faces, %zu instances\n", scene.name.c_str(),
                scene.numVertices(), scene.numFaces(), scene.instances.size());
    std::printf("bbox [%.3f %.3f %.3f] .. [%.3f %.3f %.3f] (axis-aligned)\n", scene.bbox_min.x(),
                scene.bbox_min.y(), scene.bbox_min.z(), scene.bbox_max.x(), scene.bbox_max.y(),
                scene.bbox_max.z());
    std::printf("labels: source %s, sun37-labelled vertices %.4f, vertices with an instance %.4f, "
                "unknown raw labels %d, duplicate segments %d\n",
                source_name, labelled_frac, instance_frac, scene.num_unknown_raw_labels,
                scene.num_duplicate_segments);
    if (scene.rebuilt_vs_labels_ply >= 0.0) {
        std::printf("rebuilt labels vs labels.ply: agreement %.6f\n", scene.rebuilt_vs_labels_ply);
    } else {
        std::printf("rebuilt labels vs labels.ply: n/a (no labels.ply)\n");
    }
    std::printf("bvh: %zu nodes, depth %d, build %.1f ms (scene load %.1f ms)\n", bvh.numNodes(),
                bvh.maxDepth(), bvh_ms, load_ms);

    // ---- poses ----
    std::vector<Pose4> poses;
    std::string pose_source;
    if (!poses_text.empty()) {
        if (!parsePoses(poses_text, poses)) {
            std::fprintf(stderr, "error: cannot parse --poses\n");
            return usageRenderCheck();
        }
        pose_source = "explicit";
    } else if (sample == "centre") {
        // Along the centre line of the longer horizontal side, 25 % .. 75 %.
        const Eigen::Vector3d lo = scene.bbox_min.cast<double>();
        const Eigen::Vector3d hi = scene.bbox_max.cast<double>();
        const Eigen::Vector3d centre = 0.5 * (lo + hi);
        const int long_axis = (hi.x() - lo.x()) >= (hi.y() - lo.y()) ? 0 : 1;
        for (int i = 0; i < num_poses; ++i) {
            const double s = num_poses > 1 ? 0.25 + 0.5 * i / (num_poses - 1) : 0.5;
            Pose4 p{centre.x(), centre.y(), height, (i % 8) * kPi / 4.0};
            (long_axis == 0 ? p.x : p.y) = lo[long_axis] + s * (hi[long_axis] - lo[long_axis]);
            poses.push_back(p);
        }
        pose_source = "centre";
    } else {
        SplitMix64 rng(seed);
        const double inset = 0.3;
        for (int i = 0; i < num_poses; ++i) {
            Pose4 p;
            p.x = scene.bbox_min.x() + inset +
                  rng.uniform() * std::max(0.0, scene.bbox_max.x() - scene.bbox_min.x() - 2 * inset);
            p.y = scene.bbox_min.y() + inset +
                  rng.uniform() * std::max(0.0, scene.bbox_max.y() - scene.bbox_min.y() - 2 * inset);
            p.z = height;
            p.yaw = (2.0 * rng.uniform() - 1.0) * kPi;
            poses.push_back(p);
        }
        pose_source = "bbox";
    }

    // ---- render ----
    helix_sim::Renderer renderer(scene, bvh, camera);
    helix_sim::RenderOptions options;
    options.noise.enabled = !no_noise;
    options.key.seed = seed;
    helix_sim::BvhStats bvh_stats;
    options.bvh_stats = &bvh_stats;

    std::ofstream dump;
    if (!dump_path.empty()) {
        dump.open(dump_path, std::ios::binary);
        if (!dump) {
            std::fprintf(stderr, "error: cannot write %s\n", dump_path.c_str());
            return 1;
        }
        const char magic[8] = {'H', 'S', 'I', 'M', 'R', 'C', '1', '\0'};
        const int32_t header_int[4] = {camera.width, camera.height,
                                       static_cast<int32_t>(poses.size()), 0};
        const double header_double[5] = {camera.hfov_deg, camera.vfov_deg, camera.mount_pitch_deg,
                                         camera.range_min, camera.range_max};
        dump.write(magic, sizeof(magic));
        dump.write(reinterpret_cast<const char*>(header_int), sizeof(header_int));
        dump.write(reinterpret_cast<const char*>(header_double), sizeof(header_double));
    }

    const long long pixels_per_frame = camera.numPixels();
    long long rays = 0, hits = 0, in_range = 0, backface = 0, returns = 0, free_rays = 0;
    long long too_close = 0, drop_random = 0, drop_incidence = 0, noise_out = 0;
    long long ignore_in_range = 0;
    long long brute_checked = 0, brute_mismatch = 0;
    std::vector<long long> label_hist(helix_sim::kNumSun37, 0);
    std::vector<double> frame_ms;
    RenderedFrame frame;

    for (std::size_t k = 0; k < poses.size(); ++k) {
        const Pose4& p = poses[k];
        const Eigen::Isometry3d body = helix_sim::makeBodyPose(p.x, p.y, p.z, p.yaw);
        options.key.step = static_cast<int64_t>(k);
        options.key.frame_index = 0;
        const auto t0 = clock::now();
        renderer.render(body, options, frame);
        frame_ms.push_back(std::chrono::duration<double, std::milli>(clock::now() - t0).count());

        rays += pixels_per_frame;
        hits += frame.num_hits;
        in_range += frame.num_in_range;
        backface += frame.num_backface;
        returns += static_cast<long long>(frame.returns.size());
        free_rays += static_cast<long long>(frame.free_rays.size());
        too_close += frame.num_too_close;
        drop_random += frame.num_dropout_random;
        drop_incidence += frame.num_dropout_incidence;
        noise_out += frame.num_noise_out_of_range;
        for (long long i = 0; i < pixels_per_frame; ++i) {
            if (!frame.in_range[i]) {
                continue;
            }
            if (frame.label[i] == helix_sim::kIgnoreLabel) {
                ++ignore_in_range;
            } else {
                ++label_hist[frame.label[i]];
            }
        }

        if (brute_force > 0) {
            SplitMix64 pick(seed * 1000003ULL + k);
            for (int b = 0; b < brute_force; ++b) {
                const std::size_t i = static_cast<std::size_t>(pick.next() % pixels_per_frame);
                const helix_sim::RayHit ref = bvh.bruteForceClosestHit(
                    frame.origin, frame.sensor_rotation *
                                      camera.pixelRaySensor((i % camera.width) + 0.5,
                                                            (i / camera.width) + 0.5));
                ++brute_checked;
                const bool same_hit = ref.tri == frame.triangle[i];
                const bool same_t = !ref.valid() ||
                                    static_cast<float>(ref.t) == frame.range_true[i];
                brute_mismatch += (same_hit && same_t) ? 0 : 1;
            }
        }

        if (dump.is_open()) {
            const double pose[4] = {p.x, p.y, p.z, p.yaw};
            dump.write(reinterpret_cast<const char*>(pose), sizeof(pose));
            dump.write(reinterpret_cast<const char*>(frame.range_true.data()),
                       static_cast<std::streamsize>(frame.range_true.size() * sizeof(float)));
            dump.write(reinterpret_cast<const char*>(frame.triangle.data()),
                       static_cast<std::streamsize>(frame.triangle.size() * sizeof(int32_t)));
        }
    }
    if (dump.is_open()) {
        dump.close();
        if (!dump) {
            std::fprintf(stderr, "error: write failed: %s\n", dump_path.c_str());
            return 1;
        }
    }

    // ---- report ----
    std::vector<double> sorted_ms = frame_ms;
    std::sort(sorted_ms.begin(), sorted_ms.end());
    double mean_ms = 0.0;
    for (double v : frame_ms) {
        mean_ms += v;
    }
    mean_ms /= std::max<std::size_t>(1, frame_ms.size());
    const double median_ms = sorted_ms.empty() ? 0.0 : sorted_ms[sorted_ms.size() / 2];
    const double max_ms = sorted_ms.empty() ? 0.0 : sorted_ms.back();
    const double denom = static_cast<double>(std::max(1LL, rays));
    const double in_range_denom = static_cast<double>(std::max(1LL, in_range));

    std::printf("camera: %dx%d, %.0fx%.0f deg, range %.2f-%.2f m, mount pitch %.1f deg down, "
                "noise %s, seed %llu\n",
                camera.width, camera.height, camera.hfov_deg, camera.vfov_deg, camera.range_min,
                camera.range_max, camera.mount_pitch_deg, no_noise ? "off" : "on",
                static_cast<unsigned long long>(seed));
    std::printf("poses: %zu (%s), %lld rays\n", poses.size(), pose_source.c_str(), rays);
    std::printf("hit fraction (any range)      %.4f\n", hits / denom);
    std::printf("in-range fraction (%.1f-%.1f m) %.4f\n", camera.range_min, camera.range_max,
                in_range / denom);
    std::printf("returns after noise           %.4f\n", returns / denom);
    std::printf("free rays (no return <= %.1f m) %.4f\n", camera.range_max, free_rays / denom);
    std::printf("too close %.4f, random dropout %.4f, incidence dropout %.4f, "
                "noise out of range %.6f\n",
                too_close / denom, drop_random / denom, drop_incidence / denom, noise_out / denom);
    std::printf("back-face among in-range hits %.4f\n", backface / in_range_denom);
    std::printf("label histogram over in-range noise-free hits:\n");
    for (int c = 0; c < helix_sim::kNumSun37; ++c) {
        if (label_hist[c] > 0) {
            std::printf("  %2d %-14s %9lld  %.4f\n", c, helix_sim::sun37Name(c), label_hist[c],
                        label_hist[c] / in_range_denom);
        }
    }
    std::printf("  %2d %-14s %9lld  %.4f\n", 255, "ignore", ignore_in_range,
                ignore_in_range / in_range_denom);
    std::printf("render time per frame: mean %.2f ms, median %.2f ms, max %.2f ms "
                "(single thread)\n", mean_ms, median_ms, max_ms);
    std::printf("bvh traversal per ray: %.1f nodes, %.1f triangle tests\n",
                bvh_stats.nodes_visited / denom, bvh_stats.triangles_tested / denom);
    if (brute_force > 0) {
        std::printf("brute-force check: %lld rays, %lld mismatches\n", brute_checked,
                    brute_mismatch);
    }
    if (!dump_path.empty()) {
        std::printf("dump: %s\n", dump_path.c_str());
    }

    if (!json_path.empty()) {
        std::ofstream js(json_path);
        if (!js) {
            std::fprintf(stderr, "error: cannot write %s\n", json_path.c_str());
            return 1;
        }
        char buf[256];
        js << "{\n";
        js << "  \"scan\": \"" << scene.name << "\",\n";
        js << "  \"vertices\": " << scene.numVertices() << ",\n";
        js << "  \"faces\": " << scene.numFaces() << ",\n";
        js << "  \"instances\": " << scene.instances.size() << ",\n";
        js << "  \"label_source\": \"" << source_name << "\",\n";
        std::snprintf(buf, sizeof(buf), "%.6f", scene.rebuilt_vs_labels_ply);
        js << "  \"rebuilt_vs_labels_ply\": " << buf << ",\n";
        js << "  \"pose_source\": \"" << pose_source << "\",\n";
        js << "  \"poses\": " << poses.size() << ",\n";
        js << "  \"seed\": " << seed << ",\n";
        js << "  \"noise\": " << (no_noise ? "false" : "true") << ",\n";
        std::snprintf(buf, sizeof(buf), "%.1f", camera.mount_pitch_deg);
        js << "  \"mount_pitch_deg\": " << buf << ",\n";
        js << "  \"rays\": " << rays << ",\n";
        js << "  \"hits\": " << hits << ",\n";
        js << "  \"in_range\": " << in_range << ",\n";
        js << "  \"returns\": " << returns << ",\n";
        js << "  \"free_rays\": " << free_rays << ",\n";
        js << "  \"too_close\": " << too_close << ",\n";
        js << "  \"dropout_random\": " << drop_random << ",\n";
        js << "  \"dropout_incidence\": " << drop_incidence << ",\n";
        js << "  \"noise_out_of_range\": " << noise_out << ",\n";
        js << "  \"backface_in_range\": " << backface << ",\n";
        js << "  \"ignore_in_range\": " << ignore_in_range << ",\n";
        js << "  \"label_histogram\": {";
        bool first = true;
        for (int c = 0; c < helix_sim::kNumSun37; ++c) {
            if (label_hist[c] > 0) {
                js << (first ? "" : ", ") << "\"" << helix_sim::sun37Name(c)
                   << "\": " << label_hist[c];
                first = false;
            }
        }
        js << "},\n";
        js << "  \"bvh_nodes_visited\": " << bvh_stats.nodes_visited << ",\n";
        js << "  \"bvh_triangles_tested\": " << bvh_stats.triangles_tested << ",\n";
        js << "  \"brute_force_checked\": " << brute_checked << ",\n";
        js << "  \"brute_force_mismatch\": " << brute_mismatch << ",\n";
        // Timing is the only non-deterministic part of this file.
        std::snprintf(buf, sizeof(buf),
                      "{\"render_ms_mean\": %.3f, \"render_ms_median\": %.3f, "
                      "\"render_ms_max\": %.3f, \"bvh_build_ms\": %.1f, \"scene_load_ms\": %.1f}",
                      mean_ms, median_ms, max_ms, bvh_ms, load_ms);
        js << "  \"timing\": " << buf << "\n";
        js << "}\n";
    }
    return brute_mismatch == 0 ? 0 : 1;
}

// =============================================================================
// prepare
// =============================================================================

int usagePrepare() {
    std::fprintf(stderr,
        "usage: helix_sim_benchmark prepare --scan <scan> [options]\n"
        "  --scannet-root <dir>   directory holding scans/ and the label tsv\n"
        "                         (default: $HELIX_SIM_SCANNET_ROOT)\n"
        "  --cache-root <dir>     cache directory; files go to <dir>/<scan>/\n"
        "                         (default: $HELIX_SIM_CACHE_ROOT)\n"
        "  --poses <file>         real trajectory written by helix_sim_export_poses.py\n"
        "                         (default: <cache-root>/<scan>/real_poses.txt)\n"
        "  --starts-dir <dir>     also write <dir>/starts_<scan>.yaml (frozen: an existing\n"
        "                         file with other content is an error)\n"
        "  --overwrite-starts     replace a differing starts file\n"
        "  --seed <n>             base seed (default 20261113)\n"
        "  --label-source <s>     auto | ply | rebuilt (default auto)\n"
        "writes voxels.bin, nav.bin, nav.pgm, instances.tsv, starts.yaml, summary.json\n");
    return 2;
}

std::string readTextFile(const std::string& path, bool& ok) {
    std::ifstream in(path, std::ios::binary);
    ok = static_cast<bool>(in);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

double secondsSince(const std::chrono::steady_clock::time_point& t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

int runPrepare(Args& args) {
    using namespace helix_sim;
    const auto t_start = std::chrono::steady_clock::now();
    const std::string scan = args.str("scan");
    const std::string root = scannetRoot(args);
    std::string cache_root = args.str("cache-root");
    if (cache_root.empty()) {
        const char* env = std::getenv("HELIX_SIM_CACHE_ROOT");
        if (env != nullptr) {
            cache_root = env;
        }
    }
    std::string poses_path = args.str("poses");
    const std::string starts_dir = args.str("starts-dir");
    const bool overwrite_starts = args.flag("overwrite-starts");
    PrepareConfig config;
    config.seed = static_cast<uint64_t>(args.integer("seed", static_cast<long long>(config.seed)));
    const std::string label_source = args.str("label-source", "auto");

    if (!args.error().empty()) {
        std::fprintf(stderr, "error: %s\n", args.error().c_str());
        return usagePrepare();
    }
    const std::string unknown = args.firstUnknown();
    if (!unknown.empty()) {
        std::fprintf(stderr, "error: unknown option --%s\n", unknown.c_str());
        return usagePrepare();
    }
    if (scan.empty() || root.empty() || cache_root.empty()) {
        std::fprintf(stderr, "error: --scan, --scannet-root and --cache-root are required\n");
        return usagePrepare();
    }

    SceneLoadOptions load;
    load.scannet_root = root;
    load.scan = scan;
    if (label_source == "auto") {
        load.label_source = LabelSource::AUTO;
    } else if (label_source == "ply") {
        load.label_source = LabelSource::LABELS_PLY;
    } else if (label_source == "rebuilt") {
        load.label_source = LabelSource::REBUILT;
    } else {
        std::fprintf(stderr, "error: --label-source must be auto, ply or rebuilt\n");
        return 2;
    }

    const std::string dir = cache_root + "/" + scan;
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        std::fprintf(stderr, "error: cannot create %s\n", dir.c_str());
        return 1;
    }
    if (poses_path.empty()) {
        poses_path = dir + "/real_poses.txt";
    }

    std::string error;
    Scene scene;
    auto t0 = std::chrono::steady_clock::now();
    if (!loadScanNetScene(load, scene, &error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    Bvh bvh;
    bvh.build(scene.vertices, scene.faces);
    const double t_load = secondsSince(t0);

    std::vector<RealPose> real_poses;
    int skipped_nonfinite = 0;
    if (!readRealPoses(poses_path, real_poses, &skipped_nonfinite, &error)) {
        std::fprintf(stderr, "error: %s (run scripts/benchmark/helix_sim_export_poses.py first)\n",
                     error.c_str());
        return 1;
    }
    std::vector<Eigen::Vector2d> real_xy;
    int real_in_bbox = 0;
    for (const auto& p : real_poses) {
        const Eigen::Vector3d c = p.camera_to_world.block<3, 1>(0, 3);
        real_xy.emplace_back(c.x(), c.y());
        const bool in = c.x() >= scene.bbox_min.x() && c.x() <= scene.bbox_max.x() &&
                        c.y() >= scene.bbox_min.y() && c.y() <= scene.bbox_max.y();
        real_in_bbox += in ? 1 : 0;
    }

    // ---- V_gt ----
    t0 = std::chrono::steady_clock::now();
    std::vector<SurfaceSample> samples;
    sampleSurface(scene, config.sample_spacing, scanSeed(config.seed, scan), samples);
    VoxelSet voxels;
    buildGtVoxels(samples, config.resolution, config.consistency, voxels);
    const double t_voxels = secondsSince(t0);

    // ---- navigable mask ----
    t0 = std::chrono::steady_clock::now();
    NavGrid grid;
    NavReport nav;
    buildNavGrid(samples, scene.bbox_min, scene.bbox_max, real_xy, config, grid, nav);
    const double t_nav = secondsSince(t0);

    // ---- V_obs ----
    t0 = std::chrono::steady_clock::now();
    ObservableReport obs;
    computeObservable(scene, bvh, grid, config, voxels, obs);
    const double t_obs = secondsSince(t0);

    // ---- starts ----
    StartSet starts;
    selectStarts(grid, real_xy, config, scan, nav.mode, starts);
    int starts_from_trajectory = 0;
    for (const auto& s : starts.starts) {
        starts_from_trajectory += s.how.rfind("trajectory", 0) == 0 ? 1 : 0;
    }

    // ---- statistics ----
    std::vector<uint8_t> is_protocol(kNumSun37, 0);
    for (int c : protocolClasses()) {
        is_protocol[c] = 1;
    }
    std::size_t vgt_protocol = 0;
    std::size_t vobs_protocol = 0;
    std::size_t vobs_ignore = 0;
    std::size_t vobs_consistent = 0;
    for (const auto& v : voxels.voxels) {
        const bool prot = v.label < kNumSun37 && is_protocol[v.label] != 0;
        vgt_protocol += prot ? 1 : 0;
        if (v.observable()) {
            vobs_protocol += prot ? 1 : 0;
            vobs_ignore += v.label == kIgnoreLabel ? 1 : 0;
            vobs_consistent += v.consistent() ? 1 : 0;
        }
    }
    const std::size_t n_gt = voxels.size();
    const std::size_t n_obs = voxels.numObservable();
    const std::size_t n_ignore = voxels.numIgnore();
    const double obs_ratio = n_gt > 0 ? static_cast<double>(n_obs) / n_gt : 0.0;
    const double ignore_share = n_gt > 0 ? static_cast<double>(n_ignore) / n_gt : 0.0;

    // ---- cache files ----
    if (!writeVoxels(dir + "/voxels.bin", voxels, &error) ||
        !writeNavGrid(dir + "/nav.bin", grid, &error) ||
        !writeNavPgm(dir + "/nav.pgm", grid, &error) ||
        !writeInstancesTsv(dir + "/instances.tsv", scene, &error) ||
        !writeStartsYaml(dir + "/starts.yaml", starts, &error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }

    // ---- tracked starts file (frozen) ----
    std::string starts_state = "not_requested";
    if (!starts_dir.empty()) {
        std::filesystem::create_directories(starts_dir, ec);
        const std::string path = starts_dir + "/starts_" + scan + ".yaml";
        const std::string fresh = startsToYaml(starts);
        bool exists = false;
        const std::string old = readTextFile(path, exists);
        if (exists && old == fresh) {
            starts_state = "unchanged";
        } else if (exists && !overwrite_starts) {
            std::fprintf(stderr,
                         "error: %s exists with other content; start poses are frozen "
                         "(--overwrite-starts replaces it)\n",
                         path.c_str());
            return 3;
        } else {
            if (!writeStartsYaml(path, starts, &error)) {
                std::fprintf(stderr, "error: %s\n", error.c_str());
                return 1;
            }
            starts_state = exists ? "overwritten" : "written";
        }
    }
    const double t_total = secondsSince(t_start);

    // ---- summary ----
    {
        std::ofstream js(dir + "/summary.json");
        char buf[1024];
        js << "{\n";
        js << "  \"scan\": \"" << scan << "\",\n";
        js << "  \"seed\": " << config.seed << ",\n";
        js << "  \"scan_seed\": " << scanSeed(config.seed, scan) << ",\n";
        js << "  \"label_source\": \""
           << (scene.label_source == LabelSource::LABELS_PLY ? "labels_ply" : "rebuilt") << "\",\n";
        js << "  \"vertices\": " << scene.numVertices() << ",\n";
        js << "  \"faces\": " << scene.numFaces() << ",\n";
        js << "  \"instances\": " << scene.instances.size() << ",\n";
        std::snprintf(buf, sizeof(buf),
                      "  \"config\": {\"resolution\": %.3f, \"sample_spacing\": %.3f, "
                      "\"consistency\": %.2f, \"z_flight\": %.2f, \"clearance\": %.2f, "
                      "\"floor_max_z\": %.2f, \"closing_iterations\": %d, \"viewpoint_spacing\": %.2f, "
                      "\"num_yaws\": %d, \"mount_pitch_deg\": %.1f, \"range_min\": %.2f, "
                      "\"range_max\": %.2f, \"width\": %d, \"height\": %d, \"hfov_deg\": %.1f, "
                      "\"vfov_deg\": %.1f},\n",
                      config.resolution, config.sample_spacing, config.consistency, config.z_flight,
                      config.clearance, config.floor_max_z, config.closing_iterations,
                      config.viewpoint_spacing, config.num_yaws, config.camera.mount_pitch_deg,
                      config.camera.range_min, config.camera.range_max, config.camera.width,
                      config.camera.height, config.camera.hfov_deg, config.camera.vfov_deg);
        js << buf;
        js << "  \"surface_samples\": " << samples.size() << ",\n";
        std::snprintf(buf, sizeof(buf),
                      "  \"vgt\": {\"voxels\": %zu, \"consistent\": %zu, \"ignore\": %zu, "
                      "\"ignore_share\": %.6f, \"protocol\": %zu},\n",
                      n_gt, voxels.numConsistent(), n_ignore, ignore_share, vgt_protocol);
        js << buf;
        std::snprintf(buf, sizeof(buf),
                      "  \"vobs\": {\"voxels\": %zu, \"ratio\": %.6f, \"front_face\": %zu, "
                      "\"consistent\": %zu, \"ignore\": %zu, \"protocol\": %zu, \"viewpoints\": %d, "
                      "\"frames\": %d, \"in_range_hits\": %lld, \"backface_hits\": %lld, "
                      "\"hits_outside_vgt\": %lld},\n",
                      n_obs, obs_ratio, obs.num_observable_front, vobs_consistent, vobs_ignore,
                      vobs_protocol, obs.num_viewpoints, obs.num_frames, obs.num_in_range_hits,
                      obs.num_backface_hits, obs.num_hits_outside_vgt);
        js << buf;
        std::snprintf(buf, sizeof(buf),
                      "  \"nav\": {\"mode\": \"%s\", \"nx\": %d, \"ny\": %d, \"ix0\": %d, \"iy0\": %d, "
                      "\"footprint_area\": %.4f, \"free_area\": %.4f, \"navigable_area\": %.4f, "
                      "\"free_components\": %d, \"navigable_components\": %d, "
                      "\"largest_navigable_component_area\": %.4f},\n",
                      nav.mode.c_str(), grid.nx, grid.ny, grid.ix0, grid.iy0, nav.footprint_area,
                      nav.free_area, nav.navigable_area, nav.num_free_components,
                      nav.num_navigable_components,
                      nav.largest_navigable_component_cells * config.resolution * config.resolution);
        js << buf;
        std::snprintf(buf, sizeof(buf),
                      "  \"real_poses\": {\"read\": %zu, \"skipped_nonfinite\": %d, "
                      "\"in_mesh_bbox_xy\": %d, \"in_grid\": %d, \"in_free\": %d, \"in_navigable\": %d},\n",
                      real_poses.size(), skipped_nonfinite, real_in_bbox, nav.num_real_poses_in_grid,
                      nav.num_real_poses_in_free, nav.num_real_poses_in_navigable);
        js << buf;
        std::snprintf(buf, sizeof(buf),
                      "  \"starts\": {\"count\": %zu, \"from_trajectory\": %d, "
                      "\"trajectory_cells\": %d, \"min_separation\": %.3f},\n",
                      starts.starts.size(), starts_from_trajectory, starts.num_trajectory_cells,
                      starts.min_separation);
        js << buf;
        std::snprintf(buf, sizeof(buf),
                      "  \"timing\": {\"load_s\": %.3f, \"voxels_s\": %.3f, \"nav_s\": %.3f, "
                      "\"observable_s\": %.3f, \"total_s\": %.3f}\n",
                      t_load, t_voxels, t_nav, t_obs, t_total);
        js << buf;
        js << "}\n";
    }

    std::printf("%s vertices %zu vgt %zu vobs %zu ratio %.4f nav_area %.2f mode %s comps %d "
                "starts %zu (traj %d, min_sep %.2f) ignore_share %.4f starts_file %s seconds %.1f\n",
                scan.c_str(), scene.numVertices(), n_gt, n_obs, obs_ratio, nav.navigable_area,
                nav.mode.c_str(), nav.num_navigable_components, starts.starts.size(),
                starts_from_trajectory, starts.min_separation, ignore_share, starts_state.c_str(),
                t_total);
    return 0;
}

// =============================================================================
// path-check
// =============================================================================

int usagePathCheck() {
    std::fprintf(stderr,
        "usage: helix_sim_benchmark path-check --scan <scan> [options]\n"
        "  --cache-root <dir>   cache written by `prepare` (default: $HELIX_SIM_CACHE_ROOT)\n"
        "  --starts <file>      start poses (default: <cache-root>/<scan>/starts.yaml)\n"
        "plans a path between every ordered pair of start poses on the cached navigable\n"
        "grid and checks every segment; exit code 1 if a start is not navigable, a pair\n"
        "is unreachable or a segment leaves the mask\n");
    return 2;
}

int runPathCheck(Args& args) {
    using namespace helix_sim;
    const std::string scan = args.str("scan");
    std::string cache_root = args.str("cache-root");
    if (cache_root.empty()) {
        const char* env = std::getenv("HELIX_SIM_CACHE_ROOT");
        if (env != nullptr) {
            cache_root = env;
        }
    }
    std::string starts_path = args.str("starts");
    const std::string unknown = args.firstUnknown();
    if (!args.error().empty() || !unknown.empty() || scan.empty() || cache_root.empty()) {
        return usagePathCheck();
    }
    const std::string dir = cache_root + "/" + scan;
    if (starts_path.empty()) {
        starts_path = dir + "/starts.yaml";
    }
    std::string error;
    NavGrid grid;
    StartSet starts;
    if (!readNavGrid(dir + "/nav.bin", grid, &error) || !readStartsYaml(starts_path, starts, &error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    int not_navigable = 0;
    for (const auto& s : starts.starts) {
        not_navigable += grid.isNavigableAt(s.x, s.y) ? 0 : 1;
    }
    int pairs = 0;
    int found = 0;
    int bad_segments = 0;
    int max_expanded = 0;
    double sum_raw = 0.0;
    double sum_smooth = 0.0;
    double sum_straight = 0.0;
    double max_length = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (const auto& a : starts.starts) {
        for (const auto& b : starts.starts) {
            if (a.id == b.id) {
                continue;
            }
            ++pairs;
            const Eigen::Vector2d pa(a.x, a.y);
            const Eigen::Vector2d pb(b.x, b.y);
            const PathResult path = planPath(grid, pa, pb);
            if (!path.found) {
                continue;
            }
            ++found;
            sum_raw += path.raw_length;
            sum_smooth += path.length;
            sum_straight += (pb - pa).norm();
            max_length = std::max(max_length, path.length);
            max_expanded = std::max(max_expanded, path.expanded);
            for (std::size_t k = 1; k < path.waypoints.size(); ++k) {
                bad_segments += lineOfSight(grid, path.waypoints[k - 1], path.waypoints[k]) ? 0 : 1;
            }
        }
    }
    const double ms = pairs > 0 ? 1e3 * secondsSince(t0) / pairs : 0.0;
    const int denom = std::max(found, 1);
    std::printf("%s starts %zu not_navigable %d pairs %d found %d bad_segments %d "
                "mean_straight %.3f mean_smooth %.3f mean_raw %.3f max_smooth %.3f "
                "max_expanded %d ms_per_plan %.3f\n",
                scan.c_str(), starts.starts.size(), not_navigable, pairs, found, bad_segments,
                sum_straight / denom, sum_smooth / denom, sum_raw / denom, max_length, max_expanded,
                ms);
    return (not_navigable == 0 && found == pairs && bad_segments == 0) ? 0 : 1;
}

// =============================================================================
// replay-human and dump-hbf
// =============================================================================

int usageReplay(const char* name) {
    std::fprintf(stderr,
        "usage: helix_sim_benchmark %s --scan <scan> [options]\n"
        "  --config <yaml>        simulator protocol, config/helix_sim_scannet.yaml\n"
        "                         (default: $HELIX_SIM_CONFIG)\n"
        "  --scannet-root <dir>   dataset root (default: $HELIX_SIM_SCANNET_ROOT)\n"
        "  --cache-root <dir>     cache written by `prepare` (default: $HELIX_SIM_CACHE_ROOT)\n"
        "  --out-dir <dir>        output directory (default: $HELIX_SIM_RUNS_ROOT)\n"
        "  --seed <n>             depth-noise seed (0)\n"
        "  --budget-m <m>         stop where the path would pass this length; 0 = the whole\n"
        "                         trajectory (default: budget.path_length_m of the config)\n"
        "  --pose-stride <k>      use every k-th cached pose (1)\n"
        "  --max-frames <n>       stop after n frames (0 = no limit)\n"
        "  --semantic <model>     oracle (M0, a ceiling) or bank (M2, real network evidence);\n"
        "                         default: the config's\n"
        "  --bank-dir <dir>       directory of <scan>.bank files, for --semantic bank\n"
        "                         (default: $HELIX_SIM_BANK_ROOT)\n"
        "  --mapper-set <k=v;..>  extra mapper overrides after the config's list, e.g.\n"
        "                         benchmark.drop_top_uncertain_pct=0 (a sensitivity row)\n"
        "  --no-noise             disable depth noise and dropout\n"
        "  --tag <text>           appended to the output file names\n"
        "  --label-source <s>     auto | ply | rebuilt (auto)\n",
        name);
    if (std::strcmp(name, "replay-human") == 0) {
        std::fprintf(stderr,
            "  --dump-map <csv>       write the final map (hesfm_benchmark --dump-map layout,\n"
            "                         rows sorted; scripts/tools/render_map.py reads it)\n"
            "  --dump-map-every <n>   also write the map after every n-th frame (frames 0, n,\n"
            "                         2n, ...: the step of the step log) to <csv>_step<NNN>.csv\n"
            "                         (<csv> without .csv, NNN = the frame); needs --dump-map\n");
    }
    if (std::strcmp(name, "dump-hbf") == 0) {
        std::fprintf(stderr,
            "  --margin <m>           hesfm_benchmark map margin for the in-process check (2.0)\n"
            "  --dump-map <csv>       write the in-process map of the check (hesfm_benchmark\n"
            "                         --dump-map layout, rows sorted)\n"
            "writes <out-dir>/NNNNNN.hbf + index.json (scripts/benchmark/frame_format.py),\n"
            "maps the written frames in-process with hesfm_benchmark's bounds rule and prints\n"
            "the cell count and the matching hesfm_benchmark command\n");
    } else {
        std::fprintf(stderr,
            "replays the cached real camera trajectory (real height, pitch and roll) through\n"
            "renderer -> semantic model -> mapper -> metrics and writes\n"
            "<out-dir>/<scan>_human_replay_<model>_s<seed>[_<tag>].steps.jsonl and .json\n");
    }
    return 2;
}

std::string envOr(Args& args, const char* option, const char* variable) {
    std::string value = args.str(option);
    if (value.empty()) {
        const char* env = std::getenv(variable);
        if (env != nullptr) {
            value = env;
        }
    }
    return value;
}

/// Append "key=value;key=value" (the --mapper-set option) to the mapper
/// overrides of the protocol. The pairs end up in provenance.mapper_overrides.
bool appendMapperOverrides(const std::string& text, helix_sim::OverrideList& overrides,
                           std::string& error) {
    std::stringstream all(text);
    std::string item;
    while (std::getline(all, item, ';')) {
        if (item.empty()) {
            continue;
        }
        const std::size_t eq = item.find('=');
        if (eq == std::string::npos || eq == 0) {
            error = "--mapper-set wants key=value[;key=value], got \"" + item + "\"";
            return false;
        }
        overrides.emplace_back(item.substr(0, eq), item.substr(eq + 1));
    }
    return true;
}

std::string directoryOf(const std::string& path) {
    const std::size_t slash = path.find_last_of('/');
    return slash == std::string::npos ? std::string(".") : path.substr(0, slash);
}

std::string classNamesJson() {
    std::string out = "[";
    for (int c = 0; c < helix_sim::kNumSun37; ++c) {
        out += (c ? ", " : "") + helix_sim::jsonString(helix_sim::sun37Name(c));
    }
    return out + "]";
}

std::string shellQuote(const std::string& text) {
    return "'" + text + "'";
}

/// --dump-map <csv> and --dump-map-every <n> of run and replay-human: the
/// final map, and the map after every n-th frame (0 = none). False, with
/// `error`, for a bad n or an n without a path.
bool readMapDumpOptions(Args& args, std::string& path, int& every, std::string& error) {
    path = args.str("dump-map");
    const std::string every_text = args.str("dump-map-every");
    every = 0;
    if (args.has("dump-map") && path.empty()) {
        error = "--dump-map wants a file name";
        return false;
    }
    if (args.has("dump-map-every")) {
        char* end = nullptr;
        const long n = std::strtol(every_text.c_str(), &end, 10);
        if (every_text.empty() || end == nullptr || *end != '\0' || n < 1 || n > 1000000) {
            error = "--dump-map-every wants a whole number of frames >= 1, got \"" + every_text +
                    "\"";
            return false;
        }
        every = static_cast<int>(n);
    }
    if (every > 0 && path.empty()) {
        error = "--dump-map-every needs --dump-map <csv>: the snapshots are named after it";
        return false;
    }
    return true;
}

/// Create the directory of a map dump (nothing to do for an empty path).
bool makeDumpDirectory(const std::string& path, std::string& error) {
    if (path.empty()) {
        return true;
    }
    std::error_code ec;
    std::filesystem::create_directories(directoryOf(path), ec);
    if (ec) {
        error = "cannot create the directory of " + path;
        return false;
    }
    return true;
}

/// `run --first-hit`: <stem>.firsthit.bin = "HXFHIT01", int32 voxel count, then
/// one uint16 per voxel of the cache's voxels.bin (same order): 1 + the "step"
/// of the step log of the frame that hit it first (steps count from 0), 0 =
/// never hit. It only reads the coverage: no result changes. False after
/// printing the error.
bool writeFirstHit(const std::string& path, const std::vector<uint16_t>& first) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    const int32_t count = static_cast<int32_t>(first.size());
    out.write("HXFHIT01", 8);
    out.write(reinterpret_cast<const char*>(&count), sizeof(count));
    out.write(reinterpret_cast<const char*>(first.data()),
              static_cast<std::streamsize>(first.size() * sizeof(uint16_t)));
    if (!out) {
        std::fprintf(stderr, "error: cannot write %s\n", path.c_str());
        return false;
    }
    return true;
}

/// `run --first-hit-close`: <stem>.firsthit_close.bin = "HXFHCL01", int32 voxel
/// count n, int32 K, float32 range[K], then K arrays of n uint16 (order of
/// voxels.bin): 1 + the step of the first frame that hit the voxel with a return
/// of range <= range[k], 0 = never. Reads the coverage only.
bool writeFirstHitClose(const std::string& path, const helix_sim::CoverageTracker& coverage) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    const auto& ranges = coverage.closeRanges();
    const int32_t count = static_cast<int32_t>(coverage.firstFrame().size());
    const int32_t k = static_cast<int32_t>(ranges.size());
    out.write("HXFHCL01", 8);
    out.write(reinterpret_cast<const char*>(&count), sizeof(count));
    out.write(reinterpret_cast<const char*>(&k), sizeof(k));
    for (double r : ranges) {
        const float f = static_cast<float>(r);
        out.write(reinterpret_cast<const char*>(&f), sizeof(f));
    }
    for (std::size_t i = 0; i < ranges.size(); ++i) {
        const std::vector<uint16_t>& a = coverage.firstCloseFrame(i);
        out.write(reinterpret_cast<const char*>(a.data()), static_cast<std::streamsize>(a.size() * sizeof(uint16_t)));
    }
    if (!out) {
        std::fprintf(stderr, "error: cannot write %s\n", path.c_str());
        return false;
    }
    return true;
}

/// "1.5:2:2.5" -> {1.5, 2, 2.5}; false for an empty list or a value that is not > 0.
bool parseRanges(const std::string& text, std::vector<double>& out) {
    out.clear();
    std::stringstream ss(text);
    std::string item;
    while (std::getline(ss, item, ':')) {
        char* end = nullptr;
        const double v = std::strtod(item.c_str(), &end);
        if (item.empty() || end == item.c_str() || *end != '\0' || !(v > 0.0) || !std::isfinite(v)) {
            return false;
        }
        out.push_back(v);
    }
    return !out.empty();
}

/// After the last frame: write the final map to `path` (nothing for an empty
/// path) and check the snapshots of `dumps` (may be null). False after
/// printing the error.
bool writeEpisodeMapDumps(const helix_sim::Episode& episode, const std::string& path,
                          const helix_sim::MapDumpObserver* dumps) {
    if (path.empty()) {
        return true;
    }
    std::string error;
    if (!helix_sim::writeMapCsv(episode.mapper().map(), path, &error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return false;
    }
    if (dumps != nullptr && dumps->failed() > 0) {
        std::fprintf(stderr, "error: %d map snapshot(s) not written: %s\n", dumps->failed(),
                     dumps->error().c_str());
        return false;
    }
    std::printf("map: %s, %d snapshot(s) before it\n", path.c_str(),
                dumps != nullptr ? dumps->written() : 0);
    return true;
}

/// `, "map": "<path>"` for the volatile paths of a result (empty: nothing).
std::string mapPathJson(const std::string& path) {
    return path.empty() ? std::string() : ", \"map\": " + helix_sim::jsonString(path);
}

int runReplay(Args& args, bool dump_mode) {
    using namespace helix_sim;
    const char* name = dump_mode ? "dump-hbf" : "replay-human";
    const auto wall0 = std::chrono::steady_clock::now();
    const std::string load_start = loadAverageJson();

    const std::string scan = args.str("scan");
    const std::string config_path = envOr(args, "config", "HELIX_SIM_CONFIG");
    const std::string root = scannetRoot(args);
    const std::string cache_root = envOr(args, "cache-root", "HELIX_SIM_CACHE_ROOT");
    const std::string out_dir = envOr(args, "out-dir", "HELIX_SIM_RUNS_ROOT");
    const uint64_t seed = static_cast<uint64_t>(args.integer("seed", 0));
    const double budget_arg = args.num("budget-m", -1.0);
    const int pose_stride = static_cast<int>(args.integer("pose-stride", 1));
    const int max_frames = static_cast<int>(args.integer("max-frames", 0));
    std::string semantic = args.str("semantic");
    const std::string bank_dir = envOr(args, "bank-dir", "HELIX_SIM_BANK_ROOT");
    const std::string mapper_set = args.str("mapper-set");
    const bool no_noise = args.flag("no-noise");
    const std::string tag = args.str("tag");
    const std::string label_source = args.str("label-source", "auto");
    const double margin = dump_mode ? args.num("margin", 2.0) : 2.0;
    // dump-hbf: the map of the in-process check; replay-human: the episode map
    // (final, and every n-th frame with --dump-map-every).
    std::string dump_map;
    int dump_every = 0;
    std::string dump_error;
    bool dump_ok = true;
    if (dump_mode) {
        dump_map = args.str("dump-map");
    } else {
        dump_ok = readMapDumpOptions(args, dump_map, dump_every, dump_error);
    }

    if (!args.error().empty() || !args.firstUnknown().empty()) {
        std::fprintf(stderr, "error: %s\n",
                     !args.error().empty() ? args.error().c_str()
                                           : ("unknown option --" + args.firstUnknown()).c_str());
        return usageReplay(name);
    }
    if (scan.empty() || config_path.empty() || root.empty() || cache_root.empty() ||
        out_dir.empty()) {
        std::fprintf(stderr, "error: --scan, --config, --scannet-root, --cache-root and "
                             "--out-dir are required\n");
        return usageReplay(name);
    }
    if (!dump_ok || !makeDumpDirectory(dump_mode ? std::string() : dump_map, dump_error)) {
        std::fprintf(stderr, "error: %s\n", dump_error.c_str());
        return 2;
    }

    // ---- configuration ----
    std::string error;
    SimConfig config;
    if (!loadSimConfig(config_path, config, &error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    if (no_noise) {
        config.noise.enabled = false;
    }
    if (!appendMapperOverrides(mapper_set, config.mapper_overrides, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 2;
    }
    if (semantic == "m0" || semantic == "M0") {
        semantic = "oracle";
    } else if (semantic == "m2" || semantic == "M2") {
        semantic = "bank";
    }
    if (!semantic.empty()) {
        config.semantic.model = semantic;
    }
    if (config.semantic.model == "bank") {
        if (bank_dir.empty()) {
            std::fprintf(stderr, "error: --semantic bank needs --bank-dir (or "
                                 "$HELIX_SIM_BANK_ROOT)\n");
            return 2;
        }
        config.semantic.bank_path = bank_dir + "/" + scan + ".bank";
    }
    const double budget_m = budget_arg >= 0.0 ? budget_arg : config.budget_path_m;

    // ---- scene and cache ----
    SceneLoadOptions load;
    load.scannet_root = root;
    load.scan = scan;
    if (label_source == "auto") {
        load.label_source = LabelSource::AUTO;
    } else if (label_source == "ply") {
        load.label_source = LabelSource::LABELS_PLY;
    } else if (label_source == "rebuilt") {
        load.label_source = LabelSource::REBUILT;
    } else {
        std::fprintf(stderr, "error: --label-source must be auto, ply or rebuilt\n");
        return 2;
    }
    Scene scene;
    if (!loadScanNetScene(load, scene, &error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    Bvh bvh;
    bvh.build(scene.vertices, scene.faces);

    // The semantic input model (the bank needs the mesh) and the mapper.
    std::unique_ptr<SemanticModel> model = makeSemanticModel(config.semantic, &error, &scene);
    if (!model) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    MapperSettings mapper;
    if (!loadMapperSettings(config.base_config_path, config.mapper_overrides,
                            model->numClasses(), mapper, &error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }

    const std::string cache_dir = cache_root + "/" + scan;
    VoxelSet voxels;
    std::vector<RealPose> real_poses;
    int skipped_nonfinite = 0;
    if (!readVoxels(cache_dir + "/voxels.bin", voxels, &error) ||
        !readRealPoses(cache_dir + "/real_poses.txt", real_poses, &skipped_nonfinite, &error)) {
        std::fprintf(stderr, "error: %s (run `prepare` first)\n", error.c_str());
        return 1;
    }
    if (std::fabs(voxels.resolution - mapper.config.map.resolution) > 1e-9) {
        std::fprintf(stderr, "error: cache voxel size %.4f differs from the map resolution %.4f\n",
                     voxels.resolution, mapper.config.map.resolution);
        return 1;
    }
    long long prepare_seed = -1;
    {
        JsonValue summary;
        if (parseJsonFile(cache_dir + "/summary.json", summary, nullptr)) {
            if (const JsonValue* s = summary.find("seed")) {
                prepare_seed = static_cast<long long>(s->number);
            }
        }
    }

    const ReplayPlan plan = planReplay(real_poses, pose_stride, budget_m, max_frames,
                                       config.replay_frame_rate_hz);
    if (plan.frames.empty()) {
        std::fprintf(stderr, "error: no pose to replay in %s\n", cache_dir.c_str());
        return 1;
    }

    // The replay camera carries the real orientation, so its mount pitch is 0.
    CameraModel camera = config.camera;
    camera.mount_pitch_deg = 0.0;
    const Renderer renderer(scene, bvh, camera);
    const MapBounds bounds =
        startCentredBounds(plan.frames.front().sensor_pose.translation(), config.bounds_margin_xy,
                           config.bounds_z_min, config.bounds_z_max, mapper.config.map.resolution);

    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    if (ec) {
        std::fprintf(stderr, "error: cannot create %s\n", out_dir.c_str());
        return 1;
    }
    const std::string stem = out_dir + "/" + scan + "_human_replay_" + model->name() + "_s" +
                             std::to_string(seed) + (tag.empty() ? "" : "_" + tag);

    Episode episode(config, mapper, scene, voxels, *model, bounds, seed);
    if (!dump_mode && !episode.openStepLog(stem + ".steps.jsonl", &error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::unique_ptr<MapDumpObserver> map_dumps;  // reads the map only
    if (dump_every > 0) {
        map_dumps = std::make_unique<MapDumpObserver>(episode.mapper(), dump_map, dump_every);
        episode.addObserver(map_dumps.get());
    }

    // ---- frames ----
    FrameBoundsAccumulator frame_bounds;
    std::vector<std::string> dumped;  // index.json entries
    long long dumped_points = 0;
    for (std::size_t i = 0; i < plan.frames.size(); ++i) {
        const ReplayFrame& f = plan.frames[i];
        episode.observe(renderer, f.sensor_pose, f.path_length, f.sim_time,
                        static_cast<int64_t>(i), 0, f.source_frame);
        if (dump_mode) {
            const MapperFrame& mf = episode.lastMapperFrame();
            char file[32];
            std::snprintf(file, sizeof(file), "%06zu.hbf", i);
            if (!writeHbf(out_dir + "/" + file, mf, &error)) {
                std::fprintf(stderr, "error: %s\n", error.c_str());
                return 1;
            }
            frame_bounds.add(mf);
            dumped_points += mf.numPoints();
            dumped.push_back(std::string("{\"file\": \"") + file + "\", \"index\": " +
                             std::to_string(mf.index) + ", \"n\": " +
                             std::to_string(mf.numPoints()) + ", \"source_frame\": " +
                             std::to_string(f.source_frame) + "}");
        }
    }
    const EpisodeResult result = episode.finish();
    if (!dump_mode && !writeEpisodeMapDumps(episode, dump_map, map_dumps.get())) {
        return 1;
    }

    Provenance provenance;
    readGitState(directoryOf(config_path), provenance.git_hash, provenance.git_dirty,
                 &provenance.git_source);
    provenance.config_hash = config.hash;
    provenance.config_file = config.path;
    provenance.base_config_file = config.base_config_path;
    provenance.overrides = config.mapper_overrides;
    provenance.noise_seed = seed;
    provenance.mapper_random_seed = mapper.config.primitive.random_seed;
    provenance.omp_threads = ompThreadLimit();
    if (const BankModel* bank_model = dynamic_cast<const BankModel*>(model.get())) {
        provenance.bank_file = config.semantic.bank_path;
        provenance.bank_sha256 = bank_model->bank().sha256();
    }

    if (dump_mode) {
        // ---- index.json ----
        {
            std::ofstream idx(out_dir + "/index.json");
            idx << "{\n \"sequence\": " << jsonString(scan) << ",\n \"lidar\": \"sim_depth\",\n"
                << " \"num_classes\": " << model->numClasses() << ",\n \"class_names\": "
                << classNamesJson() << ",\n \"checkpoint\": " << jsonString(model->name())
                << ",\n \"world_frame\": \"scannet_axis_aligned\",\n"
                << " \"is_oracle\": " << (model->isOracle() ? "true" : "false") << ",\n"
                << " \"labels\": \"mesh vertex label of the hit triangle (sun37)\",\n"
                << " \"source\": \"helix_sim_benchmark dump-hbf\",\n"
                << " \"depth_noise_seed\": " << seed << ",\n \"frames\": [\n";
            for (std::size_t i = 0; i < dumped.size(); ++i) {
                idx << "  " << dumped[i] << (i + 1 < dumped.size() ? ",\n" : "\n");
            }
            idx << " ]\n}\n";
            if (!idx) {
                std::fprintf(stderr, "error: cannot write %s/index.json\n", out_dir.c_str());
                return 1;
            }
        }
        // ---- in-process map of the WRITTEN frames, hesfm_benchmark bounds ----
        const MapBounds stock_bounds = frame_bounds.bounds(margin);
        MapperAdapter check(mapper, stock_bounds);
        MapperFrame mf;
        for (std::size_t i = 0; i < dumped.size(); ++i) {
            char file[32];
            std::snprintf(file, sizeof(file), "%06zu.hbf", i);
            if (!readHbf(out_dir + "/" + file, mf, &error)) {
                std::fprintf(stderr, "error: %s\n", error.c_str());
                return 1;
            }
            check.insert(mf);
        }
        if (!dump_map.empty() && !writeMapCsv(check.map(), dump_map, &error)) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 1;
        }
        MapSnapshot check_view(mapper.config.map.resolution);
        check.snapshot(check_view);

        std::string stock = "hesfm_benchmark --frames " + shellQuote(out_dir) + " --config " +
                            shellQuote(config.base_config_path) +
                            " --accumulate --input-stride 1 --bin-size 0";
        {
            char buf[64];
            std::snprintf(buf, sizeof(buf), " --margin %g --drop-top-uncertain-pct %g", margin,
                          mapper.drop_top_uncertain_pct);
            stock += buf;
        }
        for (const auto& kv : config.mapper_overrides) {
            if (kv.first != "benchmark.drop_top_uncertain_pct") {
                stock += " --set " + shellQuote(kv.first + "=" + kv.second);
            }
        }
        {
            std::ofstream js(out_dir + "/helix_sim_dump.json");
            js << "{\n  \"scan\": " << jsonString(scan) << ",\n  \"frames\": " << dumped.size()
               << ",\n  \"points\": " << dumped_points
               << ",\n  \"margin\": " << jsonNumber(margin)
               << ",\n  \"cells_stock_bounds\": " << check.numCells()
               << ",\n  \"observed_cells_stock_bounds\": " << check_view.num_cells
               << ",\n  \"cells_protocol_bounds\": " << result.cells
               << ",\n  \"observed_cells_protocol_bounds\": " << result.observed_cells
               << ",\n  \"provenance\": " << provenanceJson(provenance)
               << ",\n  \"stock_command\": " << jsonString(stock) << "\n}\n";
        }
        std::printf("%s dump-hbf frames %zu points %lld cells_stock_bounds %zu "
                    "observed_cells_stock_bounds %zu cells_protocol_bounds %zu\n",
                    scan.c_str(), dumped.size(), dumped_points, check.numCells(),
                    check_view.num_cells, result.cells);
        std::printf("stock command: %s\n", stock.c_str());
        return 0;
    }

    // ---- result ----
    const double wall_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
    {
        std::ofstream js(stem + ".json");
        char buf[512];
        js << "{\n";
        js << "  \"tool\": \"helix_sim_benchmark\", \"format\": 1, \"subcommand\": \"replay-human\",\n";
        js << "  \"method\": \"human_replay\", \"scan\": " << jsonString(scan)
           << ", \"split\": " << jsonString(splitOfScan(config, scan));
        if (!tag.empty()) {
            js << ", \"tag\": " << jsonString(tag);
        }
        js << ",\n";
        js << "  \"is_oracle\": " << (model->isOracle() ? "true" : "false")
           << ", \"semantic_model\": " << model->describeJson() << ",\n";
        js << "  \"num_classes\": " << model->numClasses() << ", \"class_names\": "
           << classNamesJson() << ",\n";
        js << "  \"provenance\": " << provenanceJson(provenance) << ",\n";
        js << "  \"prepare\": {\"seed\": " << prepare_seed << ", \"voxels\": " << voxels.size()
           << ", \"observable\": " << voxels.numObservable()
           << ", \"label_source\": \""
           << (scene.label_source == LabelSource::LABELS_PLY ? "labels_ply" : "rebuilt")
           << "\"},\n";
        js << "  \"protocol\": " << protocolJson(config, mapper, bounds, camera) << ",\n";
        std::snprintf(buf, sizeof(buf),
                      "  \"budget\": {\"path_length_m\": %.3f, \"max_frames\": %d, "
                      "\"pose_stride\": %d, \"poses_in_cache\": %d, \"poses_selected\": %d, "
                      "\"frames_used\": %zu, \"full_path_length\": %.4f, "
                      "\"skipped_nonfinite_poses\": %d, \"stop_reason\": \"%s\"},\n",
                      budget_m, max_frames, pose_stride, plan.poses_available,
                      plan.poses_selected, plan.frames.size(), plan.full_path_length,
                      skipped_nonfinite, plan.stop_reason.c_str());
        js << buf;
        js << "  \"final\": " << resultJson(result) << ",\n";
        js << "  \"aggregate\": {\"frames\": " << result.frames << ", \"cells\": " << result.cells
           << ",\n     \"metrics\": " << evalMetricsJson(result.metrics_all)
           << ",\n     \"metrics_observed\": " << evalMetricsJson(result.metrics_observed)
           << ",\n     \"metrics_all\": " << evalMetricsJson(result.metrics_all) << "},\n";
        std::snprintf(buf, sizeof(buf), "%.3f", wall_s);
        js << "  \"volatile\": {\"load_average_start\": " << load_start
           << ", \"load_average_end\": " << loadAverageJson() << ", \"wall_seconds\": " << buf
           << ",\n     \"ms\": " << timingJson(result)
           << ",\n     \"paths\": {\"config\": " << jsonString(config_path)
           << ", \"cache\": " << jsonString(cache_dir) << ", \"steps\": "
           << jsonString(stem + ".steps.jsonl") << ", \"result\": " << jsonString(stem + ".json")
           << mapPathJson(dump_map) << "}}\n";
        js << "}\n";
        if (!js) {
            std::fprintf(stderr, "error: cannot write %s.json\n", stem.c_str());
            return 1;
        }
    }
    std::printf("%s human_replay %s seed %llu frames %d path %.2f m (full %.2f, stop %s) "
                "C_s %.4f C_m %.4f K %.4f CovRate %.4f EpAUC %.4f mIoU %.4f (observed %.4f) "
                "ECE %.4f cells %zu ms/frame render %.1f semantic %.1f mapper %.1f snapshot %.1f "
                "metrics %.1f\n",
                scan.c_str(), model->name().c_str(), static_cast<unsigned long long>(seed),
                result.frames, result.path_length, plan.full_path_length,
                plan.stop_reason.c_str(), result.c_s, result.c_m, result.k, result.cov_rate,
                result.ep_auc, result.metrics_all.miou_excl, result.metrics_observed.miou_excl,
                result.metrics_observed.ece, result.cells, result.ms_render.mean,
                result.ms_semantic.mean, result.ms_mapper.mean, result.ms_snapshot.mean,
                result.ms_metrics.mean);
    std::printf("result: %s.json\n", stem.c_str());
    return result.snapshot_matches ? 0 : 1;
}

// =============================================================================
// run: one planned episode
// =============================================================================

int usageRun() {
    std::string names;
    for (const std::string& n : helix_sim::policyNames()) {
        names += (names.empty() ? "" : ", ") + n;
    }
    std::fprintf(stderr,
        "usage: helix_sim_benchmark run --scan <scan> --start-index <k> --policy <name> "
        "--out <dir> [options]\n"
        "  --policy <name>        one of: %s\n"
        "  --policy-set <k=v,..>  parameters of the policy. nearest_frontier: ranking=centroid|\n"
        "                         viewpoint|time (time = the clock time of the motion to the\n"
        "                         viewpoint: overhead + distance / speed + yaw change /\n"
        "                         yaw rate), radii=r1:r2:.., after=stop|random. fuel_style:\n"
        "                         speed=, yaw_rate= (default: the clock of the config),\n"
        "                         min_coverage=, after=stop|random. after=random: when no\n"
        "                         frontier goal is left the method goes on with the random\n"
        "                         walk until the budget ends (no \"no_goal\" stop). random:\n"
        "                         radius=, candidates=. ssmi (ssmi_policy.h): select=paper|\n"
        "                         release, cost=length|time, overlap=remove|keep,\n"
        "                         min_contour=, frontier_res=, band=, footprint=,\n"
        "                         goal_tolerance=, min_path=, rays=<h>x<v>, psi=, phi=,\n"
        "                         ray_cutoff=, after=random|stop (default random).\n"
        "                         nbvp (nbvp_policy.h): gain_range=, lambda=,\n"
        "                         extension_range=, bbx_x=, bbx_y=, bbx_z=, overshoot=,\n"
        "                         initial_iterations=, cutoff_iterations=, zero_gain=,\n"
        "                         margin_xy=, z_min=, z_max=, whole_branch=true|false,\n"
        "                         exact_root=true|false (true), empty_retries= (2000),\n"
        "                         on_limit=path_back|best_edge\n"
        "  --start-index <k>      start pose id in the frozen starts file (0)\n"
        "  --seed <n>             depth-noise seed, also seeds the policy stream (0)\n"
        "  --semantic <model>     oracle (M0, a ceiling), bank (M2, real network evidence) or\n"
        "                         pool (M1p, real network looks per ground-truth class and\n"
        "                         range, noise_pool.h); default: the config's\n"
        "  --bank-dir <dir>       directory of <scan>.bank files, for --semantic bank\n"
        "                         (default: $HELIX_SIM_BANK_ROOT)\n"
        "  --pool <file>          noise pool (helix_sim_noise_pool.py), for --semantic pool\n"
        "                         (default: $HELIX_SIM_POOL); the draws follow --seed\n"
        "  --mapper-set <k=v;..>  extra mapper overrides after the config's list, e.g.\n"
        "                         benchmark.drop_top_uncertain_pct=0 (a sensitivity row)\n"
        "  --set <helix.k=v;..>   planner parameters after config/helix_params.yaml and the\n"
        "                         forced keys of the config, e.g. helix.tau_lc=0.2 (may be\n"
        "                         repeated; the tier switches belong to the method name).\n"
        "                         The frontier baselines read the same planner parameters\n"
        "                         (clustering, viewpoint validity, target memory), so e.g.\n"
        "                         helix.target_max_attempts=0 switches the target memory off\n"
        "                         for every method.\n"
        "                         objects.<key>=<value> overrides the object layer the same\n"
        "                         way, e.g. objects.loop_closure_mode=move_landmark\n"
        "  --drift-q-xy <q>       simulated odometry drift [m^2/m]: 0, 0.0125 or 0.025\n"
        "                         (default: the config's sim.drift.q_xy)\n"
        "  --objects <on|off>     run the object layer (default: the config's)\n"
        "  --carve-no-return <on|off>  free-space layer: carve the pixels without a depth\n"
        "                         return free out to the camera range (default: the config's\n"
        "                         sim.free_space.carve_no_return, off in the protocol)\n"
        "  --carve-max-range <on|off>  free-space layer: carve the pixels whose first surface\n"
        "                         lies beyond the camera range free out to it, not the rays\n"
        "                         that leave the mesh (default: the config's\n"
        "                         sim.free_space.carve_max_range, on in the protocol)\n"
        "  --start-panorama <n>   frames of the in-place 360 deg scan at the start, the start\n"
        "                         frame included; 1 = the start frame only (default: the\n"
        "                         config's episode.start_panorama_frames)\n"
        "  --no-goal-stop <on|off>  end with \"no_goal\" (not \"stuck\") when the policy offered\n"
        "                         no goal in each of the last fallback steps (default: the\n"
        "                         config's episode.no_goal_stop)\n"
        "  --out <dir>            output directory (default: $HELIX_SIM_RUNS_ROOT)\n"
        "  --config <yaml>        simulator protocol (default: $HELIX_SIM_CONFIG)\n"
        "  --starts <yaml>        starts file (default: helix_sim/starts_<scan>.yaml next to\n"
        "                         the config)\n"
        "  --scannet-root <dir>   dataset root (default: $HELIX_SIM_SCANNET_ROOT)\n"
        "  --cache-root <dir>     cache written by `prepare` (default: $HELIX_SIM_CACHE_ROOT)\n"
        "  --budget-m <m>         path budget, 0 = none (default: the config's)\n"
        "  --budget-time-s <s>    mission-time budget in simulated seconds, 0 = none (default:\n"
        "                         the config's budget.time_s). The step that would pass it is\n"
        "                         cut where the clock reaches it; stop reason \"budget_time\"\n"
        "  --max-steps <n>        planning-step budget (default: the config's)\n"
        "  --goal-overhead-s <s>  clock: seconds per motion (an executed goal, a fallback\n"
        "                         rotation, one turn of the start panorama), spent before the\n"
        "                         robot moves (default: the config's motion.goal_overhead_s)\n"
        "  --speed <m/s>          clock: flight speed (default: the config's motion.speed_m_s)\n"
        "  --yaw-rate <rad/s>     clock: yaw rate (default: the config's motion.yaw_rate_rad_s)\n"
        "  --plan-time-s <s>      clock: seconds charged per planning step (default: the\n"
        "                         config's motion.plan_time_s)\n"
        "  --frame-period-s <s>   one frame every <s> seconds of the mission clock, also\n"
        "                         while the robot turns; 0 = frames every frame_spacing_m\n"
        "                         of path (default: the config's motion.frame_period_s)\n"
        "  --time-horizon <s>     range T of final.cov_time_auc and of the quality checkpoints\n"
        "                         when there is no time budget (default: the config's\n"
        "                         metrics.time_horizon_s, 120)\n"
        "  --wall-cap-s <s>       wall-clock cap, 0 = none (1800)\n"
        "  --flight-link <folder> closed loop: a vehicle flies every motion and its frames,\n"
        "                         times and poses replace those of the clock; the folder is\n"
        "                         shared with scripts/flight/helix_flight_node.py\n"
        "  --loc <k=v;..>         localise every frame with a pose graph and report the usable\n"
        "                         coverage: q_xy, q_psi (odometry noise per metre), q_turn (per radian), draw,\n"
        "                         sequential, loops, covariance_scale, time_step\n"
        "  --goal-rule <k=v;..>   rank the goals by usable map per second (needs --loc):\n"
        "                         rule=passive|usable|threshold|trace|pareto, tolerance, ...\n"
        "  --host <policy>        with --goal-rule: this policy explores, the rule only looks back\n"
        "                         on the way to its goals (fuel_style, nearest_frontier, ...)\n"
        "  --host-set <k=v,..>    parameters of that policy, as in --policy-set\n"
        "  --explain <jsonl>      write what stands behind every decision of the goal rule\n"
        "  --estimated-map        the policy plans on a map built with the poses of the back\n"
        "                         end instead of the true ones (needs --loc and the light map)\n"
        "  --no-noise             disable depth noise and dropout\n"
        "  --tag <text>           appended to the output file names\n"
        "  --label-source <s>     auto | ply | rebuilt (auto)\n"
        "  --dump-map <csv>       write the final map (hesfm_benchmark --dump-map layout,\n"
        "                         rows sorted; scripts/tools/render_map.py reads it)\n"
        "  --dump-map-every <n>   also write the map after every n-th frame (frames 0, n,\n"
        "                         2n, ...: the step of the step log) to <csv>_step<NNN>.csv\n"
        "                         (<csv> without .csv, NNN = the frame); needs --dump-map.\n"
        "                         The dumps only read the map: no result changes (their time\n"
        "                         counts towards --wall-cap-s)\n"
        "  --first-hit            also write <stem>.firsthit.bin: per voxel of the cache's\n"
        "                         voxels.bin, 1 + the step (step log) of the frame that hit\n"
        "                         it first (0 = never). Reads the coverage only: no result\n"
        "                         changes\n"
        "  --first-hit-close <r1:r2..>  also write <stem>.firsthit_close.bin: the same per\n"
        "                         range r_k [m], counting only returns of range <= r_k (close\n"
        "                         looks). Reads the coverage only: no result changes\n"
        "writes <out>/<scan>_<policy>_<model>_st<k>_s<seed>[_<tag>].steps.jsonl (one line per\n"
        "frame), .cycles.jsonl (one line per planning step) and .json (the result).\n"
        "The behaviour before the protocol amendments A5-A8: --start-panorama 1 --max-steps 30\n"
        "--carve-max-range off --no-goal-stop off --wall-cap-s 600.\n"
        "$HELIX_SIM_GIT_HASH (hash, \"+dirty\" appended for a modified tree), when set, is\n"
        "recorded as the git state instead of the git tree of the config.\n",
        names.c_str());
    return 2;
}

/// "on" / "off" -> value; empty -> unchanged. False for anything else.
bool parseOnOff(const std::string& text, bool& value) {
    if (text == "on" || text == "off") {
        value = text == "on";
        return true;
    }
    return text.empty();
}

int runRun(Args& args) {
    using namespace helix_sim;
    const auto wall0 = std::chrono::steady_clock::now();
    const std::string load_start = loadAverageJson();

    const std::string scan = args.str("scan");
    const int start_index = static_cast<int>(args.integer("start-index", 0));
    const uint64_t seed = static_cast<uint64_t>(args.integer("seed", 0));
    const std::string policy_name = args.str("policy");
    const std::string policy_set = args.str("policy-set");
    std::string semantic = args.str("semantic");
    const std::string bank_dir = envOr(args, "bank-dir", "HELIX_SIM_BANK_ROOT");
    const std::string pool_path = envOr(args, "pool", "HELIX_SIM_POOL");
    const std::string mapper_set = args.str("mapper-set");
    const std::string helix_set = args.str("set");
    const std::string drift_arg = args.str("drift-q-xy");
    const std::string objects_arg = args.str("objects");
    const std::string carve_arg = args.str("carve-no-return");
    const std::string carve_max_arg = args.str("carve-max-range");
    const std::string panorama_arg = args.str("start-panorama");
    const std::string no_goal_arg = args.str("no-goal-stop");
    const std::string out_dir = envOr(args, "out", "HELIX_SIM_RUNS_ROOT");
    const std::string config_path = envOr(args, "config", "HELIX_SIM_CONFIG");
    std::string starts_path = args.str("starts");
    const std::string root = scannetRoot(args);
    const std::string cache_root = envOr(args, "cache-root", "HELIX_SIM_CACHE_ROOT");
    const double budget_arg = args.num("budget-m", -1.0);
    const long long steps_arg = args.integer("max-steps", -1);
    // Budget and clock overrides: option, the text given, the value to set.
    struct NumberOption {
        const char* name;
        std::string text;
        double SimConfig::*target;
    };
    std::vector<NumberOption> clock_options = {
        {"budget-time-s", "", &SimConfig::budget_time_s},
        {"goal-overhead-s", "", &SimConfig::goal_overhead_s},
        {"speed", "", &SimConfig::speed_m_s},
        {"yaw-rate", "", &SimConfig::yaw_rate_rad_s},
        {"plan-time-s", "", &SimConfig::plan_time_s},
        {"frame-period-s", "", &SimConfig::frame_period_s},
        {"time-horizon", "", &SimConfig::time_horizon_s},
    };
    for (NumberOption& option : clock_options) {
        option.text = args.str(option.name);
    }
    const double wall_cap = args.num("wall-cap-s", 1800.0);
    const bool no_noise = args.flag("no-noise");
    const std::string tag = args.str("tag");
    const std::string label_source = args.str("label-source", "auto");
    std::string dump_map;
    int dump_every = 0;
    std::string dump_error;
    const bool dump_ok = readMapDumpOptions(args, dump_map, dump_every, dump_error);
    const std::string flight_folder = args.str("flight-link");
    const bool first_hit = args.flag("first-hit");
    const std::string first_hit_close_arg = args.str("first-hit-close");
    std::vector<double> close_ranges;
    const std::string loc_arg = args.str("loc");
    const std::string rule_arg = args.str("goal-rule");
    const bool estimated_map = args.flag("estimated-map");
    const std::string explain_path = args.str("explain");
    const std::string host_arg = args.str("host");
    const std::string host_set = args.str("host-set");

    if (!args.error().empty() || !args.firstUnknown().empty()) {
        std::fprintf(stderr, "error: %s\n",
                     !args.error().empty() ? args.error().c_str()
                                           : ("unknown option --" + args.firstUnknown()).c_str());
        return usageRun();
    }
    if (scan.empty() || policy_name.empty() || config_path.empty() || root.empty() ||
        cache_root.empty() || out_dir.empty()) {
        std::fprintf(stderr, "error: --scan, --policy, --out, --config, --scannet-root and "
                             "--cache-root are required\n");
        return usageRun();
    }
    if (!dump_ok || !makeDumpDirectory(dump_map, dump_error)) {
        std::fprintf(stderr, "error: %s\n", dump_error.c_str());
        return 2;
    }
    if (!first_hit_close_arg.empty() && !parseRanges(first_hit_close_arg, close_ranges)) {
        std::fprintf(stderr, "error: --first-hit-close wants ranges > 0 separated by ':', got \"%s\"\n",
                     first_hit_close_arg.c_str());
        return 2;
    }

    // ---- configuration ----
    std::string error;
    SimConfig config;
    if (!loadSimConfig(config_path, config, &error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    if (no_noise) {
        config.noise.enabled = false;
    }
    if (!appendMapperOverrides(mapper_set, config.mapper_overrides, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 2;
    }
    if (budget_arg >= 0.0) {
        config.budget_path_m = budget_arg;
    }
    if (steps_arg >= 0) {
        config.budget_steps = static_cast<int>(steps_arg);
    }
    for (const NumberOption& option : clock_options) {
        if (!args.has(option.name)) {
            continue;
        }
        char* end = nullptr;
        const double value = std::strtod(option.text.c_str(), &end);
        if (option.text.empty() || end == nullptr || *end != '\0' || !std::isfinite(value) ||
            value < 0.0) {
            std::fprintf(stderr, "error: --%s wants a number >= 0, got \"%s\"\n", option.name,
                         option.text.c_str());
            return 2;
        }
        config.*option.target = value;
    }
    {
        const std::string budget_error = checkBudgetsAndClock(config);
        if (!budget_error.empty()) {
            std::fprintf(stderr, "error: %s\n", budget_error.c_str());
            return 2;
        }
    }
    // ---- localisation layer and goal rule ----
    LocalizationConfig loc_config;
    hesfm::HelixUsablePlannerConfig rule_config;
    if (!loc_arg.empty() && !parseLocalization(loc_arg, loc_config, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 2;
    }
    if (!rule_arg.empty()) {
        rule_config.overhead = config.goal_overhead_s;
        rule_config.speed = config.speed_m_s;
        rule_config.yaw_rate = config.yaw_rate_rad_s;
        rule_config.frame_period = config.frame_period_s > 0.0 ? config.frame_period_s : 1.0;
        rule_config.q_xy = loc_config.believed * loc_config.drift.q_xy;
        rule_config.q_psi = loc_config.believed * loc_config.drift.q_psi;
        rule_config.q_turn = loc_config.believed * loc_config.drift.q_turn;
        if (loc_arg.empty()) {
            error = "--goal-rule needs --loc";
        } else {
            parseGoalRule(rule_arg, rule_config, error);
            rule_config.explain = !explain_path.empty();
        }
        if (!error.empty()) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 2;
        }
    }
    if (estimated_map && loc_arg.empty()) {
        std::fprintf(stderr, "error: --estimated-map needs --loc\n");
        return 2;
    }
    // ---- shared layers and planner overrides ----
    if (!loc_arg.empty()) {
        // The object layer drifts like the odometry of the localisation layer.
        config.drift_q_xy = loc_config.drift.q_xy;
        config.drift_q_psi_per_q_xy =
            loc_config.drift.q_xy > 0.0 ? loc_config.drift.q_psi / loc_config.drift.q_xy : 0.0;
    }
    if (!drift_arg.empty()) {
        char* end = nullptr;
        const double q = std::strtod(drift_arg.c_str(), &end);
        if (end == nullptr || *end != '\0' || !std::isfinite(q) || q < 0.0) {
            std::fprintf(stderr, "error: --drift-q-xy wants a number >= 0, got \"%s\"\n",
                         drift_arg.c_str());
            return 2;
        }
        config.drift_q_xy = q;
    }
    if (objects_arg == "on" || objects_arg == "off") {
        config.objects_enabled = objects_arg == "on";
    } else if (!objects_arg.empty()) {
        std::fprintf(stderr, "error: --objects wants on or off\n");
        return 2;
    }
    if (carve_arg == "on" || carve_arg == "off") {
        config.free_space_carve_no_return = carve_arg == "on";
    } else if (args.has("carve-no-return")) {
        std::fprintf(stderr, "error: --carve-no-return wants on or off\n");
        return 2;
    }
    // ---- the protocol amendments: each one can be switched back ----
    if (!parseOnOff(carve_max_arg, config.free_space_carve_max_range) ||
        (args.has("carve-max-range") && carve_max_arg.empty())) {
        std::fprintf(stderr, "error: --carve-max-range wants on or off\n");
        return 2;
    }
    if (!parseOnOff(no_goal_arg, config.no_goal_stop) ||
        (args.has("no-goal-stop") && no_goal_arg.empty())) {
        std::fprintf(stderr, "error: --no-goal-stop wants on or off\n");
        return 2;
    }
    if (args.has("start-panorama")) {
        char* end = nullptr;
        const long frames = std::strtol(panorama_arg.c_str(), &end, 10);
        if (panorama_arg.empty() || end == nullptr || *end != '\0' || frames < 1 ||
            frames > 360) {
            std::fprintf(stderr, "error: --start-panorama wants a whole number of frames in "
                                 "[1, 360], got \"%s\"\n",
                         panorama_arg.c_str());
            return 2;
        }
        config.start_panorama_frames = static_cast<int>(frames);
    }
    KeyValueList object_overrides;  // from the command line, for the result
    {
        std::stringstream all(helix_set);
        std::string item;
        while (std::getline(all, item, ';')) {
            if (item.empty()) {
                continue;
            }
            const std::size_t eq = item.find('=');
            const std::size_t dot = item.find('.');
            const std::string section = dot == std::string::npos ? "" : item.substr(0, dot);
            if ((section != "helix" && section != "objects") || eq == std::string::npos ||
                eq <= dot + 1) {
                std::fprintf(stderr, "error: --set wants helix.<key>=<value> or "
                                     "objects.<key>=<value>, got \"%s\"\n",
                             item.c_str());
                return 2;
            }
            const std::string key = item.substr(dot + 1, eq - dot - 1);
            const std::string value = item.substr(eq + 1);
            if (section == "helix") {
                config.helix_overrides.emplace_back(key, value);
            } else {
                // After the config's sim.objects.overrides, in order.
                config.objects_overrides.emplace_back(key, value);
                object_overrides.emplace_back(key, value);
            }
        }
    }
    LayersConfig layers_config;
    if (!layersConfigFrom(config, layers_config, &error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    if (semantic == "m0" || semantic == "M0") {
        semantic = "oracle";
    } else if (semantic == "m2" || semantic == "M2") {
        semantic = "bank";
    }
    if (!semantic.empty()) {
        config.semantic.model = semantic;
    }
    if (config.semantic.model == "bank") {
        if (bank_dir.empty()) {
            std::fprintf(stderr, "error: --semantic bank needs --bank-dir (or "
                                 "$HELIX_SIM_BANK_ROOT)\n");
            return 2;
        }
        config.semantic.bank_path = bank_dir + "/" + scan + ".bank";
    }
    if (config.semantic.model == "pool" || config.semantic.model == "M1p") {
        if (pool_path.empty()) {
            std::fprintf(stderr, "error: --semantic pool needs --pool (or $HELIX_SIM_POOL)\n");
            return 2;
        }
        config.semantic.pool_path = pool_path;
        config.semantic.pool_seed = seed;
    }

    PolicyOptions policy_options, host_options;
    policy_options.config = host_options.config = &config;
    const auto readParams = [](const char* option, const std::string& text, PolicyOptions& options) {
        std::stringstream all(text);
        std::string item;
        while (std::getline(all, item, ',')) {
            const std::size_t eq = item.find('=');
            if (eq == std::string::npos || eq == 0) {
                std::fprintf(stderr, "error: %s wants key=value, got \"%s\"\n", option, item.c_str());
                return false;
            }
            if (options.params.count(item.substr(0, eq)) != 0) {
                std::fprintf(stderr, "error: %s sets %s twice\n", option, item.substr(0, eq).c_str());
                return false;
            }
            options.params[item.substr(0, eq)] = item.substr(eq + 1);
        }
        return true;
    };
    if (!readParams("--policy-set", policy_set, policy_options) || !readParams("--host-set", host_set, host_options)) {
        return 2;
    }
    std::unique_ptr<Policy> policy = makePolicy(policy_name, policy_options, &error);
    if (!policy) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 2;
    }

    // ---- start pose ----
    if (starts_path.empty()) {
        starts_path = directoryOf(config_path) + "/helix_sim/starts_" + scan + ".yaml";
    }
    StartSet starts;
    if (!readStartsYaml(starts_path, starts, &error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    const StartPose* start = nullptr;
    for (const StartPose& s : starts.starts) {
        if (s.id == start_index) {
            start = &s;
        }
    }
    if (start == nullptr || starts.scan != scan) {
        std::fprintf(stderr, "error: %s has no start %d of %s\n", starts_path.c_str(),
                     start_index, scan.c_str());
        return 1;
    }

    // ---- scene and cache ----
    SceneLoadOptions load;
    load.scannet_root = root;
    load.scan = scan;
    if (label_source == "auto") {
        load.label_source = LabelSource::AUTO;
    } else if (label_source == "ply") {
        load.label_source = LabelSource::LABELS_PLY;
    } else if (label_source == "rebuilt") {
        load.label_source = LabelSource::REBUILT;
    } else {
        std::fprintf(stderr, "error: --label-source must be auto, ply or rebuilt\n");
        return 2;
    }
    Scene scene;
    if (!loadScanNetScene(load, scene, &error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    Bvh bvh;
    bvh.build(scene.vertices, scene.faces);

    // The semantic input model (the bank needs the mesh) and the mapper.
    std::unique_ptr<SemanticModel> model = makeSemanticModel(config.semantic, &error, &scene);
    if (!model) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    MapperSettings mapper;
    if (!loadMapperSettings(config.base_config_path, config.mapper_overrides,
                            model->numClasses(), mapper, &error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }

    const std::string cache_dir = cache_root + "/" + scan;
    VoxelSet voxels;
    NavGrid grid;
    if (!readVoxels(cache_dir + "/voxels.bin", voxels, &error) ||
        !readNavGrid(cache_dir + "/nav.bin", grid, &error)) {
        std::fprintf(stderr, "error: %s (run `prepare` first)\n", error.c_str());
        return 1;
    }
    if (std::fabs(voxels.resolution - mapper.config.map.resolution) > 1e-9) {
        std::fprintf(stderr, "error: cache voxel size %.4f differs from the map resolution %.4f\n",
                     voxels.resolution, mapper.config.map.resolution);
        return 1;
    }
    if (!grid.isNavigableAt(start->x, start->y)) {
        std::fprintf(stderr, "error: start %d of %s is not in the navigable mask of %s\n",
                     start_index, starts_path.c_str(), cache_dir.c_str());
        return 1;
    }
    long long prepare_seed = -1;
    {
        JsonValue summary;
        if (parseJsonFile(cache_dir + "/summary.json", summary, nullptr)) {
            if (const JsonValue* s = summary.find("seed")) {
                prepare_seed = static_cast<long long>(s->number);
            }
        }
    }

    ExecutorConfig executor_config = executorConfigFrom(config);
    executor_config.wall_clock_cap_s = wall_cap;

    RobotPose start_pose;
    start_pose.x = start->x;
    start_pose.y = start->y;
    start_pose.z = executor_config.z_flight;
    start_pose.yaw = start->yaw;

    const Renderer renderer(scene, bvh, config.camera);
    const MapBounds bounds = startCentredBounds(
        Eigen::Vector3d(start_pose.x, start_pose.y, start_pose.z), config.bounds_margin_xy,
        config.bounds_z_min, config.bounds_z_max, mapper.config.map.resolution);

    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    if (ec) {
        std::fprintf(stderr, "error: cannot create %s\n", out_dir.c_str());
        return 1;
    }
    const std::string stem = out_dir + "/" + scan + "_" + policy->name() + "_" + model->name() +
                             "_st" + std::to_string(start_index) + "_s" + std::to_string(seed) +
                             (tag.empty() ? "" : "_" + tag);

    // A planner reads the map at one resolution.
    if (const HelixPolicy* helix = dynamic_cast<const HelixPolicy*>(policy.get())) {
        if (std::fabs(helix->config().map_resolution - mapper.config.map.resolution) > 1e-9) {
            std::fprintf(stderr, "error: helix.map_resolution %.4f differs from the map "
                                 "resolution %.4f\n",
                         helix->config().map_resolution, mapper.config.map.resolution);
            return 1;
        }
    }

    Episode episode(config, mapper, scene, voxels, *model, bounds, seed);
    episode.setQualityCheckpoints(qualityCheckpointTimes(config));
    if (!close_ranges.empty()) {
        episode.setCloseRanges(close_ranges);
    }
    const uint64_t policy_seed = episodeSeed(scan, start_index, seed, "policy");
    const uint64_t drift_seed = episodeSeed(scan, start_index, seed, "drift");
    // The shared layers: every method gets the same ones.
    SimLayers layers(layers_config, drift_seed, &scene);
    episode.addObserver(&layers);
    std::unique_ptr<LocalizationLayer> localization;
    if (!loc_arg.empty()) {
        localization = std::make_unique<LocalizationLayer>(loc_config, voxels);
        episode.addObserver(localization.get());
    }
    std::ofstream explain;
    if (!rule_arg.empty()) {
        HelixPolicy* helix = dynamic_cast<HelixPolicy*>(policy.get());
        if (helix == nullptr) {
            std::fprintf(stderr, "error: --goal-rule works with the HELIX policies only\n");
            return 2;
        }
        helix->setGoalRule(rule_config, *localization, executor_config.budget_time);
        if (!host_arg.empty()) {
            std::unique_ptr<Policy> host = makePolicy(host_arg, host_options, &error);
            if (host == nullptr) {
                std::fprintf(stderr, "error: --host: %s\n", error.c_str());
                return 2;
            }
            helix->setHost(std::move(host));
        }
        if (rule_config.explain) {
            explain.open(explain_path);
            helix->setExplain(explain);
        }
    }
    std::unique_ptr<EstimatedMap> own_map;
    if (estimated_map) {
        if (!mapper.light_map) {
            std::fprintf(stderr, "error: --estimated-map needs benchmark.light_map=true\n");
            return 2;
        }
        own_map = std::make_unique<EstimatedMap>(EstimatedMapConfig(), mapper, bounds, layers_config,
                                                 *localization, *policy);
        episode.addObserver(own_map.get());
        if (HelixPolicy* helix = dynamic_cast<HelixPolicy*>(policy.get())) {
            helix->setEstimatedMap(*own_map);
        }
    }
    Policy& flying = own_map ? static_cast<Policy&>(*own_map) : *policy;
    Executor executor(executor_config, grid, episode, renderer, flying, SimRng(policy_seed));
    executor.setPoseEstimator(&layers);
    executor.setPlanningLayers(&layers);
    std::unique_ptr<FolderFlightLink> flight;
    if (!flight_folder.empty()) {
        if (!(executor_config.frame_period > 0.0)) {
            std::fprintf(stderr, "error: --flight-link needs --frame-period-s > 0\n");
            return 2;
        }
        flight = std::make_unique<FolderFlightLink>(flight_folder, config.camera,
                                                    executor_config.frame_period);
        if (!flight->open(&error)) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 1;
        }
        executor.setFlightLink(flight.get());
    }
    // Map snapshots: registered after the layers, reads the map only.
    std::unique_ptr<MapDumpObserver> map_dumps;
    if (dump_every > 0) {
        map_dumps = std::make_unique<MapDumpObserver>(episode.mapper(), dump_map, dump_every);
        episode.addObserver(map_dumps.get());
    }
    if (!episode.openStepLog(stem + ".steps.jsonl", &error) ||
        !executor.openCycleLog(stem + ".cycles.jsonl", &error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }

    const ExecutorStats stats = executor.run(start_pose);
    if (!executor.flightError().empty()) {
        std::fprintf(stderr, "flight ended: %s\n", executor.flightError().c_str());
    }
    const EpisodeResult result = episode.finish();
    if (localization) {
        localization->finish();
    }
    if (!writeEpisodeMapDumps(episode, dump_map, map_dumps.get())) {
        return 1;
    }
    if (first_hit && !writeFirstHit(stem + ".firsthit.bin", episode.coverage().firstFrame())) {
        return 1;
    }
    if (!close_ranges.empty() && !writeFirstHitClose(stem + ".firsthit_close.bin", episode.coverage())) {
        return 1;
    }

    // Ground-truth diagnostic: free voxels of the free-space layer against the
    // floor footprint of the scan (all heights, and the flight band the
    // frontier tier reads). Counting is independent of the hash order.
    struct FootprintCount {
        std::size_t free = 0;
        std::size_t outside = 0;
    };
    FootprintCount free_all, free_band;
    {
        const hesfm::HelixOccupancy& occupancy = layers.occupancy();
        const bool have_footprint =
            grid.footprint.size() == static_cast<std::size_t>(grid.numCells());
        occupancy.forEachVoxel([&](const hesfm::HelixVoxelKey& key, float) {
            if (occupancy.state(key) != hesfm::HelixOccState::FREE) {
                return;
            }
            const Eigen::Vector3d centre = occupancy.centerOf(key);
            int i = 0;
            int j = 0;
            const bool outside = have_footprint && (!grid.cellOf(centre.x(), centre.y(), i, j) ||
                                                    grid.footprint[grid.index(i, j)] == 0);
            const bool in_band =
                std::fabs(centre.z() - start_pose.z) <= layers_config.frontier_band;
            ++free_all.free;
            free_all.outside += outside ? 1U : 0U;
            free_band.free += in_band ? 1U : 0U;
            free_band.outside += (in_band && outside) ? 1U : 0U;
        });
    }

    Provenance provenance;
    readGitState(directoryOf(config_path), provenance.git_hash, provenance.git_dirty,
                 &provenance.git_source);
    provenance.config_hash = config.hash;
    provenance.config_file = config.path;
    provenance.base_config_file = config.base_config_path;
    provenance.overrides = config.mapper_overrides;
    provenance.noise_seed = seed;
    provenance.mapper_random_seed = mapper.config.primitive.random_seed;
    provenance.omp_threads = ompThreadLimit();
    if (const BankModel* bank_model = dynamic_cast<const BankModel*>(model.get())) {
        provenance.bank_file = config.semantic.bank_path;
        provenance.bank_sha256 = bank_model->bank().sha256();
    }

    // What the less obvious keys mean (one fixed block per result).
    const std::string metric_notes =
        "{\"k\": \"mean map vacuity over V_obs, an unobserved voxel counts 1; lower is "
        "better (not a share of label-known voxels)\", "
        "\"ep_auc\": \"1 - (1/B) integral of k over the path length 0..B\", "
        "\"cov_rate\": \"(1/B) integral of c_s over the path length 0..B, last value held\", "
        "\"cov_rate_no_zero_path\": \"cov_rate of the c_s that leaves out the frames of "
        "planning steps that moved 0 m (fallback rotations, goals that only turn; zero_path "
        "in the step log): a check of cov_rate, turning on the spot after the start panorama "
        "earns nothing on it\", "
        "\"zero_path_c_s_gain\": \"c_s gained on those frames (their first hits / |V_obs|)\", "
        "\"auprc_vacuity\": \"hesfm_benchmark trapezoid from (recall 0, precision 1); a "
        "constant score gets 0.5 (1 + misclass_rate)\", "
        "\"ap_vacuity\": \"step-wise average precision of misclassification ranked by "
        "vacuity (scikit-learn average_precision_score, ties per 1/4096 score bin); a "
        "constant score gets misclass_rate\", "
        "\"misclass_rate\": \"wrong / observed scored voxels: the chance level of "
        "ap_vacuity\", "
        "\"panorama\": \"coverage right after the start panorama, before the first planning "
        "step: the floor every method starts from\"}";
    // The keys of the time axis (a block of its own: the block above is what
    // it always was).
    const std::string metric_notes_time =
        "{\"clock\": \"one motion (an executed goal, a fallback rotation, one turn of the "
        "start panorama) costs goal_overhead + path / speed + abs(turn) / yaw_rate, a planning "
        "step adds plan_time (executor_config); sim_time of a frame is on this clock\", "
        "\"time_range_s\": \"T: the mission-time budget, else the time horizon\", "
        "\"cov_time_auc\": \"(1/T) integral of c_s over the simulated time 0..T: the "
        "piecewise-linear curve through the frames (the rule of cov_rate), last value held\", "
        "\"c_s_at_time\": \"that curve at the given simulated times [s]\", "
        "\"quality_at_time\": \"the map after the first frame at or after t (at_end: no such "
        "frame, the final map): miou and acc count an unobserved voxel as wrong, "
        "miou_observed and acc_observed are over the observed voxels, mean_vacuity is k "
        "(an unobserved voxel counts 1), mean_observed_vacuity is over the observed voxels; "
        "confusion and unobserved_gt have the layout of aggregate.metrics, for pooling\", "
        "\"executor.turn\": \"every abs(yaw change) executed [rad], the start panorama "
        "included\", "
        "\"executor.motions\": \"motions on the clock: the turns of the start panorama, the "
        "executed goals and the fallback rotations\"}";

    // ---- result (written to a temporary name: a .json that exists is complete) ----
    const double wall_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
    {
        std::ofstream js(stem + ".json.tmp");
        char buf[512];
        js << "{\n";
        js << "  \"tool\": \"helix_sim_benchmark\", \"format\": 1, \"subcommand\": \"run\",\n";
        js << "  \"method\": " << jsonString(policy->name()) << ", \"scan\": " << jsonString(scan)
           << ", \"split\": " << jsonString(splitOfScan(config, scan))
           << ", \"start_index\": " << start_index << ", \"seed\": " << seed;
        if (!tag.empty()) {
            js << ", \"tag\": " << jsonString(tag);  // the grid label: a grouping key
        }
        js << ",\n";
        js << "  \"policy\": {\"name\": " << jsonString(policy->name()) << ", \"seed\": "
           << policy_seed << ", \"parameters\": " << policy->describeJson() << "},\n";
        std::snprintf(buf, sizeof(buf),
                      "  \"drift\": {\"q_xy\": %.6f, \"q_psi\": %.8f, \"seed\": %llu},\n",
                      layers_config.drift.q_xy, layers_config.drift.q_psi,
                      static_cast<unsigned long long>(drift_seed));
        js << buf;
        js << "  \"layers\": " << layers.resultJson() << ",\n";
        if (localization) {
            js << "  \"localization\": " << localization->resultJson(result.time_range) << ",\n";
            if (own_map) {
                js << "  \"estimated_map\": " << own_map->resultJson() << ",\n";
            }
        }
        js << "  \"free_space_footprint\": {\"free_voxels\": " << free_all.free
           << ", \"outside_footprint\": " << free_all.outside
           << ", \"band_free_voxels\": " << free_band.free
           << ", \"band_outside_footprint\": " << free_band.outside << "},\n";
        js << "  \"overrides\": {\"helix\": [";
        for (std::size_t i = 0; i < config.helix_overrides.size(); ++i) {
            js << (i ? ", " : "")
               << jsonString(config.helix_overrides[i].first + "=" +
                             config.helix_overrides[i].second);
        }
        js << "], \"objects\": [";
        for (std::size_t i = 0; i < object_overrides.size(); ++i) {
            js << (i ? ", " : "")
               << jsonString(object_overrides[i].first + "=" + object_overrides[i].second);
        }
        js << "]},\n";
        js << "  \"is_oracle\": " << (model->isOracle() ? "true" : "false")
           << ", \"semantic_model\": " << model->describeJson() << ",\n";
        js << "  \"num_classes\": " << model->numClasses() << ", \"class_names\": "
           << classNamesJson() << ",\n";
        js << "  \"provenance\": " << provenanceJson(provenance) << ",\n";
        js << "  \"prepare\": {\"seed\": " << prepare_seed << ", \"voxels\": " << voxels.size()
           << ", \"observable\": " << voxels.numObservable()
           << ", \"navigable_cells\": " << grid.numNavigable()
           << ", \"label_source\": \""
           << (scene.label_source == LabelSource::LABELS_PLY ? "labels_ply" : "rebuilt")
           << "\"},\n";
        std::snprintf(buf, sizeof(buf),
                      "  \"start\": {\"id\": %d, \"x\": %.3f, \"y\": %.3f, \"z\": %.3f, "
                      "\"yaw\": %.6f, \"how\": \"%s\", \"starts_seed\": %llu},\n",
                      start->id, start->x, start->y, start_pose.z, start->yaw,
                      start->how.c_str(), static_cast<unsigned long long>(starts.seed));
        js << buf;
        js << "  \"protocol\": " << protocolJson(config, mapper, bounds, config.camera) << ",\n";
        js << "  \"executor_config\": " << executorConfigJson(executor_config) << ",\n";
        std::snprintf(buf, sizeof(buf),
                      "  \"budget\": {\"path_length_m\": %.3f, \"max_steps\": %d, "
                      "\"stop_reason\": \"%s\", \"time_s\": %.3f},\n",
                      executor_config.budget_path, executor_config.budget_steps,
                      stats.stop_reason.c_str(), executor_config.budget_time);
        js << buf;
        js << "  \"executor\": " << executorStatsJson(stats) << ",\n";
        js << "  \"panorama\": " << panoramaJson(stats) << ",\n";
        js << "  \"final\": " << resultJson(result) << ",\n";
        js << "  \"metric_notes\": " << metric_notes << ",\n";
        js << "  \"metric_notes_time\": " << metric_notes_time << ",\n";
        js << "  \"aggregate\": {\"frames\": " << result.frames << ", \"cells\": " << result.cells
           << ",\n     \"metrics\": " << evalMetricsJson(result.metrics_all)
           << ",\n     \"metrics_observed\": " << evalMetricsJson(result.metrics_observed)
           << ",\n     \"metrics_all\": " << evalMetricsJson(result.metrics_all) << "},\n";
        std::snprintf(buf, sizeof(buf), "%.3f", wall_s);
        js << "  \"volatile\": {\"load_average_start\": " << load_start
           << ", \"load_average_end\": " << loadAverageJson() << ", \"wall_seconds\": " << buf
           << ",\n     \"ms\": " << timingJson(result)
           << ",\n     \"executor\": " << executorTimingJson(stats)
           << ",\n     \"layers\": " << layers.timingJson()
           << ",\n     \"paths\": {\"config\": " << jsonString(config_path)
           << ", \"starts\": " << jsonString(starts_path)
           << ", \"cache\": " << jsonString(cache_dir)
           << ", \"steps\": " << jsonString(stem + ".steps.jsonl")
           << ", \"cycles\": " << jsonString(stem + ".cycles.jsonl")
           << ", \"result\": " << jsonString(stem + ".json") << mapPathJson(dump_map) << "}}\n";
        js << "}\n";
        js.close();
        if (!js) {
            std::fprintf(stderr, "error: cannot write %s.json.tmp\n", stem.c_str());
            return 1;
        }
    }
    std::filesystem::rename(stem + ".json.tmp", stem + ".json", ec);
    if (ec) {
        std::fprintf(stderr, "error: cannot write %s.json\n", stem.c_str());
        return 1;
    }
    std::printf("%s %s %s start %d seed %llu stop %s steps %d frames %d path %.2f m "
                "sim %.1f s goals %d fallbacks %d C_s %.4f C_m %.4f K %.4f CovRate %.4f "
                "EpAUC %.4f mIoU %.4f wall %.1f s\n",
                scan.c_str(), policy->name().c_str(), model->name().c_str(), start_index,
                static_cast<unsigned long long>(seed), stats.stop_reason.c_str(), stats.steps,
                stats.frames, stats.path_length, stats.sim_time, stats.goals_executed,
                stats.fallback_rotations, result.c_s, result.c_m, result.k, result.cov_rate,
                result.ep_auc, result.metrics_all.miou_excl, wall_s);
    std::printf("start panorama: %d frame(s), C_s %.4f C_m %.4f after it, %.1f s\n",
                stats.panorama_frames, stats.panorama_c_s, stats.panorama_c_m,
                stats.panorama_sim_time);
    std::printf("zero-path frames: %d, C_s gained on them %.4f, CovRate without them %.4f\n",
                result.zero_path_frames, result.zero_path_c_s_gain,
                result.cov_rate_no_zero_path);
    std::printf("time axis: T %.1f s, CovTimeAUC %.4f, turn %.2f rad, motions %d, quality "
                "checkpoints %d evaluation(s) %.0f ms\n",
                result.time_range, result.cov_time_auc, stats.turn, stats.motions,
                result.quality_evaluations, result.ms_quality_checkpoints);
    std::printf("layers: drift q_xy %.4f ATE %.4f m final error %.4f m landmarks %d "
                "max var %.4f m2 loop closures %d corrections %d\n",
                layers_config.drift.q_xy, layers.stats().ate(),
                layers.stats().final_position_error, layers.stats().landmarks_confirmed,
                layers.stats().max_published_variance, layers.stats().loop_closure_events,
                layers.stats().robot_corrections);
    if (localization) {
        const std::vector<double> auc = localization->usableAuc(result.time_range);
        std::printf("localization: usable coverage AUC");
        for (std::size_t j = 0; j < auc.size(); ++j) {
            std::printf(" %.4f (%.2f m)", auc[j], loc_config.eps[j]);
        }
        std::printf(", %.0f ms\n", localization->ms());
    }
    std::printf("result: %s.json\n", stem.c_str());
    return result.snapshot_matches ? 0 : 1;
}

int usage() {
    std::fprintf(stderr,
        "usage: helix_sim_benchmark <subcommand> [options]\n"
        "subcommands:\n"
        "  render-check   render a set of poses of one scan and print statistics\n"
        "  prepare        build the per-scan ground truth cache and the start poses\n"
        "  path-check     plan paths between the start poses on the cached navigable grid\n"
        "  replay-human   replay the real camera trajectory through renderer, semantic\n"
        "                 model, mapper and metrics (the reference row)\n"
        "  dump-hbf       write the frames of a replay as .hbf for the stock hesfm_benchmark\n"
        "  run            one planned episode: policy -> executor -> mapper -> metrics\n");
    return 2;
}

}  // namespace

namespace helix_sim {

int benchmarkMain(int argc, char** argv) {
    // Eigen splits a matrix product by the caches of the core it runs on, and one processor may have two kinds of cores.
    // With fixed sizes the sums, and so the flights, are the same on all of them.
    Eigen::setCpuCacheSizes(48 << 10, 2 << 20, 30 << 20);
    if (argc < 2) {
        return usage();
    }
    const std::string command = argv[1];
    Args args(argc, argv, 2);
    if (command == "render-check") {
        if (args.has("help")) {
            return usageRenderCheck();
        }
        return runRenderCheck(args);
    }
    if (command == "path-check") {
        if (args.has("help")) {
            return usagePathCheck();
        }
        return runPathCheck(args);
    }
    if (command == "prepare") {
        if (args.has("help")) {
            return usagePrepare();
        }
        return runPrepare(args);
    }
    if (command == "replay-human" || command == "dump-hbf") {
        if (args.has("help")) {
            return usageReplay(command.c_str());
        }
        return runReplay(args, command == "dump-hbf");
    }
    if (command == "run") {
        if (args.has("help")) {
            return usageRun();
        }
        return runRun(args);
    }
    std::fprintf(stderr, "error: unknown subcommand %s\n", command.c_str());
    return usage();
}

}  // namespace helix_sim
