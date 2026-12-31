/**
 * @file prepare.cpp
 * @brief Per-scan ground truth of the HELIX teleport simulator.
 * @author Anonymous Authors
 * @date 2026
 */

#include "helix_sim/prepare.h"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>

namespace helix_sim {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr char kVoxelMagic[8] = {'H', 'S', 'I', 'M', 'V', 'G', 'T', '1'};
constexpr int64_t kKeyOffset = 1 << 20;
constexpr int64_t kKeyMask = (1 << 21) - 1;

void setError(std::string* error, const std::string& text) {
    if (error != nullptr) {
        *error = text;
    }
}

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

uint64_t voxelKey(int ix, int iy, int iz) {
    const uint64_t x = static_cast<uint64_t>((ix + kKeyOffset) & kKeyMask);
    const uint64_t y = static_cast<uint64_t>((iy + kKeyOffset) & kKeyMask);
    const uint64_t z = static_cast<uint64_t>((iz + kKeyOffset) & kKeyMask);
    return (x << 42) | (y << 21) | z;
}

int latticeIndex(double value, double resolution) {
    return static_cast<int>(std::floor(value / resolution));
}

int positiveModulo(int a, int n) {
    const int m = a % n;
    return m < 0 ? m + n : m;
}

template <typename T>
void writeRaw(std::ofstream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

template <typename T>
bool readRaw(std::ifstream& in, T& value) {
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    return static_cast<bool>(in);
}

}  // namespace

uint64_t scanSeed(uint64_t base_seed, const std::string& scan) {
    uint64_t h = 0xCBF29CE484222325ULL;  // FNV-1a
    for (unsigned char c : scan) {
        h ^= c;
        h *= 0x100000001B3ULL;
    }
    SplitMix64 mix(base_seed ^ h);
    return mix.next();
}

// =============================================================================
// Surface samples
// =============================================================================

void sampleSurface(const Scene& scene, double spacing, uint64_t seed,
                   std::vector<SurfaceSample>& samples) {
    samples.clear();
    const double cell_area = spacing * spacing;
    for (std::size_t f = 0; f < scene.faces.size(); ++f) {
        const auto& face = scene.faces[f];
        const Eigen::Vector3d a = scene.vertices[face[0]].cast<double>();
        const Eigen::Vector3d b = scene.vertices[face[1]].cast<double>();
        const Eigen::Vector3d c = scene.vertices[face[2]].cast<double>();
        const double area = 0.5 * (b - a).cross(c - a).norm();
        if (!std::isfinite(area)) {
            continue;
        }
        const long long n = std::max<long long>(1, static_cast<long long>(std::ceil(area / cell_area)));
        SplitMix64 rng(seed ^ (0xD1B54A32D192ED03ULL * (static_cast<uint64_t>(f) + 1)));
        for (long long k = 0; k < n; ++k) {
            const double r1 = std::sqrt(rng.uniform());
            const double r2 = rng.uniform();
            const double wa = 1.0 - r1;
            const double wb = r1 * (1.0 - r2);
            const double wc = r1 * r2;
            int dominant = face[0];
            if (wb > wa && wb >= wc) {
                dominant = face[1];
            } else if (wc > wa && wc > wb) {
                dominant = face[2];
            }
            SurfaceSample s;
            s.position = (wa * a + wb * b + wc * c).cast<float>();
            s.label = scene.vertex_sun37.empty() ? kIgnoreLabel : scene.vertex_sun37[dominant];
            samples.push_back(s);
        }
    }
}

// =============================================================================
// Ground-truth voxels
// =============================================================================

void VoxelSet::finalize() {
    std::sort(voxels.begin(), voxels.end(), [](const GtVoxel& a, const GtVoxel& b) {
        if (a.ix != b.ix) return a.ix < b.ix;
        if (a.iy != b.iy) return a.iy < b.iy;
        return a.iz < b.iz;
    });
    lookup_.clear();
    lookup_.reserve(voxels.size() * 2);
    for (std::size_t k = 0; k < voxels.size(); ++k) {
        lookup_[voxelKey(voxels[k].ix, voxels[k].iy, voxels[k].iz)] = static_cast<int32_t>(k);
    }
}

int VoxelSet::find(int ix, int iy, int iz) const {
    const auto it = lookup_.find(voxelKey(ix, iy, iz));
    return it == lookup_.end() ? -1 : it->second;
}

int VoxelSet::findPoint(const Eigen::Vector3f& p) const {
    return find(latticeIndex(p.x(), resolution), latticeIndex(p.y(), resolution),
                latticeIndex(p.z(), resolution));
}

int VoxelSet::findPoint(const Eigen::Vector3d& p) const {
    return find(latticeIndex(p.x(), resolution), latticeIndex(p.y(), resolution),
                latticeIndex(p.z(), resolution));
}

std::size_t VoxelSet::numObservable() const {
    std::size_t n = 0;
    for (const auto& v : voxels) n += v.observable() ? 1 : 0;
    return n;
}

std::size_t VoxelSet::numIgnore() const {
    std::size_t n = 0;
    for (const auto& v : voxels) n += v.label == kIgnoreLabel ? 1 : 0;
    return n;
}

std::size_t VoxelSet::numConsistent() const {
    std::size_t n = 0;
    for (const auto& v : voxels) n += v.consistent() ? 1 : 0;
    return n;
}

void buildGtVoxels(const std::vector<SurfaceSample>& samples, double resolution,
                   double consistency, VoxelSet& set) {
    set.resolution = resolution;
    set.voxels.clear();
    // Histogram slot: sun37 id, ignore in the last slot.
    using Histogram = std::array<uint32_t, kNumSun37 + 1>;
    std::unordered_map<uint64_t, int32_t> index;  // lookup only, never iterated
    std::vector<Histogram> histograms;
    for (const auto& s : samples) {
        const int ix = latticeIndex(s.position.x(), resolution);
        const int iy = latticeIndex(s.position.y(), resolution);
        const int iz = latticeIndex(s.position.z(), resolution);
        const auto inserted = index.try_emplace(voxelKey(ix, iy, iz),
                                                static_cast<int32_t>(set.voxels.size()));
        if (inserted.second) {
            GtVoxel v;
            v.ix = ix;
            v.iy = iy;
            v.iz = iz;
            set.voxels.push_back(v);
            histograms.emplace_back();
            histograms.back().fill(0);
        }
        const int slot = s.label < kNumSun37 ? s.label : kNumSun37;
        ++histograms[inserted.first->second][slot];
    }
    for (std::size_t k = 0; k < set.voxels.size(); ++k) {
        const Histogram& h = histograms[k];
        uint64_t total = 0;
        int best = 0;
        for (int c = 0; c <= kNumSun37; ++c) {
            total += h[c];
            if (h[c] > h[best]) {
                best = c;
            }
        }
        GtVoxel& v = set.voxels[k];
        v.label = best < kNumSun37 ? static_cast<uint8_t>(best) : kIgnoreLabel;
        v.flags = static_cast<double>(h[best]) >= consistency * static_cast<double>(total)
                      ? kVoxelConsistent
                      : 0;
        v.num_samples = static_cast<uint16_t>(std::min<uint64_t>(total, 65535));
    }
    set.finalize();
}

bool writeVoxels(const std::string& path, const VoxelSet& set, std::string* error) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        setError(error, "cannot write " + path);
        return false;
    }
    out.write(kVoxelMagic, 8);
    writeRaw(out, static_cast<int32_t>(set.voxels.size()));
    writeRaw(out, static_cast<int32_t>(0));
    writeRaw(out, set.resolution);
    for (const auto& v : set.voxels) {
        writeRaw(out, v.ix);
        writeRaw(out, v.iy);
        writeRaw(out, v.iz);
        writeRaw(out, v.label);
        writeRaw(out, v.flags);
        writeRaw(out, v.num_samples);
    }
    if (!out) {
        setError(error, "write failed: " + path);
        return false;
    }
    return true;
}

bool readVoxels(const std::string& path, VoxelSet& set, std::string* error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        setError(error, "cannot open " + path);
        return false;
    }
    char magic[8];
    in.read(magic, 8);
    if (!in || std::memcmp(magic, kVoxelMagic, 8) != 0) {
        setError(error, path + ": not a helix_sim voxel file");
        return false;
    }
    int32_t count = 0;
    int32_t reserved = 0;
    if (!readRaw(in, count) || !readRaw(in, reserved) || !readRaw(in, set.resolution) || count < 0) {
        setError(error, path + ": bad header");
        return false;
    }
    set.voxels.assign(static_cast<std::size_t>(count), GtVoxel());
    for (auto& v : set.voxels) {
        if (!readRaw(in, v.ix) || !readRaw(in, v.iy) || !readRaw(in, v.iz) || !readRaw(in, v.label) ||
            !readRaw(in, v.flags) || !readRaw(in, v.num_samples)) {
            setError(error, path + ": truncated");
            return false;
        }
    }
    set.finalize();
    return true;
}

// =============================================================================
// Real trajectory
// =============================================================================

bool readRealPoses(const std::string& path, std::vector<RealPose>& poses, int* skipped_nonfinite,
                   std::string* error) {
    poses.clear();
    int skipped = 0;
    std::ifstream in(path);
    if (!in) {
        setError(error, "cannot open " + path);
        return false;
    }
    std::string line;
    int line_no = 0;
    while (std::getline(in, line)) {
        ++line_no;
        const std::size_t first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos) {
            continue;
        }
        if (line[first] == '#') {
            // The exporter already dropped its non-finite poses and says how many.
            const std::string tag = "skipped_nonfinite";
            const std::size_t at = line.find(tag);
            if (at != std::string::npos) {
                skipped += std::atoi(line.c_str() + at + tag.size());
            }
            continue;
        }
        std::istringstream ss(line);
        RealPose pose;
        double values[16];
        bool ok = static_cast<bool>(ss >> pose.frame_index);
        for (int k = 0; ok && k < 16; ++k) {
            std::string token;
            ok = static_cast<bool>(ss >> token);
            if (ok) {
                char* end = nullptr;
                values[k] = std::strtod(token.c_str(), &end);
                ok = end != token.c_str();
            }
        }
        if (!ok) {
            setError(error, path + ": line " + std::to_string(line_no) + " needs 17 numbers");
            return false;
        }
        bool finite = true;
        for (int k = 0; k < 16; ++k) {
            finite = finite && std::isfinite(values[k]);
            pose.camera_to_world(k / 4, k % 4) = values[k];
        }
        if (!finite) {
            ++skipped;
            continue;
        }
        poses.push_back(pose);
    }
    if (skipped_nonfinite != nullptr) {
        *skipped_nonfinite = skipped;
    }
    return true;
}

// =============================================================================
// Navigable mask
// =============================================================================

void buildNavGrid(const std::vector<SurfaceSample>& samples, const Eigen::Vector3f& bbox_min,
                  const Eigen::Vector3f& bbox_max, const std::vector<Eigen::Vector2d>& real_xy,
                  const PrepareConfig& config, NavGrid& grid, NavReport& report) {
    report = NavReport();
    const double res = config.resolution;
    grid.resolution = res;
    grid.z_flight = config.z_flight;
    grid.clearance = config.clearance;
    grid.ix0 = latticeIndex(bbox_min.x() - config.grid_margin, res);
    grid.iy0 = latticeIndex(bbox_min.y() - config.grid_margin, res);
    const int ix1 = latticeIndex(bbox_max.x() + config.grid_margin, res);
    const int iy1 = latticeIndex(bbox_max.y() + config.grid_margin, res);
    grid.resize(ix1 - grid.ix0 + 1, iy1 - grid.iy0 + 1);
    const int nx = grid.nx;
    const int ny = grid.ny;

    Mask low(grid.numCells(), 0);
    const double band_lo = config.z_flight - config.clearance;
    const double band_hi = config.z_flight + config.clearance;
    for (const auto& s : samples) {
        int i = 0;
        int j = 0;
        if (!grid.cellOf(s.position.x(), s.position.y(), i, j)) {
            continue;
        }
        const double z = s.position.z();
        if (z < config.floor_max_z) {
            low[grid.index(i, j)] = 1;
        }
        if (z >= band_lo && z <= band_hi) {
            grid.occupied[grid.index(i, j)] = 1;
        }
    }
    grid.footprint = fillHoles4(binaryClose4(low, nx, ny, config.closing_iterations), nx, ny);

    const std::vector<float> cells = distanceTransform(grid.occupied, nx, ny);
    Mask free(grid.numCells(), 0);
    int footprint_cells = 0;
    int free_cells = 0;
    for (int c = 0; c < grid.numCells(); ++c) {
        grid.distance[c] = static_cast<float>(cells[c] * res);
        footprint_cells += grid.footprint[c] != 0 ? 1 : 0;
        if (grid.footprint[c] != 0 && grid.distance[c] >= config.clearance - 1e-6) {
            free[c] = 1;
            ++free_cells;
        }
    }

    std::vector<int32_t> labels;
    std::vector<int> sizes;
    const int num = labelComponents4(free, nx, ny, labels, sizes);
    std::vector<uint8_t> seeded(static_cast<std::size_t>(num) + 1, 0);
    report.num_real_poses = static_cast<int>(real_xy.size());
    for (const auto& p : real_xy) {
        int i = 0;
        int j = 0;
        if (!grid.cellOf(p, i, j)) {
            continue;
        }
        ++report.num_real_poses_in_grid;
        const int label = labels[grid.index(i, j)];
        if (label > 0) {
            ++report.num_real_poses_in_free;
            seeded[label] = 1;
        }
    }
    int num_seeded = 0;
    for (int k = 1; k <= num; ++k) {
        num_seeded += seeded[k];
    }
    if (num_seeded > 0) {
        report.mode = "seeded";
    } else {
        report.mode = "fallback_largest";
        int best = 0;
        for (int k = 1; k <= num; ++k) {
            if (best == 0 || sizes[k - 1] > sizes[best - 1]) {
                best = k;
            }
        }
        if (best > 0) {
            seeded[best] = 1;
            num_seeded = 1;
        }
    }
    for (int c = 0; c < grid.numCells(); ++c) {
        grid.navigable[c] = labels[c] > 0 && seeded[labels[c]] != 0 ? 1 : 0;
    }
    for (int k = 1; k <= num; ++k) {
        if (seeded[k] != 0) {
            report.largest_navigable_component_cells =
                std::max(report.largest_navigable_component_cells, sizes[k - 1]);
        }
    }
    for (const auto& p : real_xy) {
        report.num_real_poses_in_navigable += grid.isNavigableAt(p) ? 1 : 0;
    }
    const double cell_area = res * res;
    report.footprint_area = footprint_cells * cell_area;
    report.free_area = free_cells * cell_area;
    report.navigable_area = grid.navigableArea();
    report.num_free_components = num;
    report.num_navigable_components = num_seeded;
}

// =============================================================================
// Observable set
// =============================================================================

std::vector<Eigen::Vector2d> observableViewpoints(const NavGrid& grid, const PrepareConfig& config) {
    const int step = std::max(1, static_cast<int>(std::lround(config.viewpoint_spacing / grid.resolution)));
    std::vector<Eigen::Vector2d> out;
    for (int j = 0; j < grid.ny; ++j) {
        if (positiveModulo(grid.iy0 + j, step) != 0) {
            continue;
        }
        for (int i = 0; i < grid.nx; ++i) {
            if (positiveModulo(grid.ix0 + i, step) == 0 && grid.navigable[grid.index(i, j)] != 0) {
                out.push_back(grid.centre(i, j));
            }
        }
    }
    return out;
}

void computeObservable(const Scene& scene, const Bvh& bvh, const NavGrid& grid,
                       const PrepareConfig& config, VoxelSet& set, ObservableReport& report) {
    report = ObservableReport();
    for (auto& v : set.voxels) {
        v.flags = static_cast<uint8_t>(v.flags & ~(kVoxelObservable | kVoxelObservableFront));
    }
    const std::vector<Eigen::Vector2d> viewpoints = observableViewpoints(grid, config);
    report.num_viewpoints = static_cast<int>(viewpoints.size());
    RenderOptions options;
    options.noise.enabled = false;
    options.max_trace_range = config.camera.range_max;
    // Flags are joined and counts are summed, so the threads do not matter.
#pragma omp parallel
    {
        Renderer renderer(scene, bvh, config.camera);
        RenderedFrame frame;
        ObservableReport own;
        std::vector<uint8_t> flags(set.voxels.size(), 0);
#pragma omp for schedule(dynamic, 8)
        for (int i = 0; i < static_cast<int>(viewpoints.size()); ++i) {
            const Eigen::Vector2d& vp = viewpoints[static_cast<std::size_t>(i)];
            for (int k = 0; k < config.num_yaws; ++k) {
                const double yaw = 2.0 * kPi * k / config.num_yaws;
                renderer.render(makeBodyPose(vp.x(), vp.y(), config.z_flight, yaw), options, frame);
                ++own.num_frames;
                const int n = frame.numPixels();
                for (int p = 0; p < n; ++p) {
                    if (frame.in_range[p] == 0) {
                        continue;
                    }
                    ++own.num_in_range_hits;
                    const bool back = frame.backface[p] != 0;
                    own.num_backface_hits += back ? 1 : 0;
                    const int idx = set.findPoint(frame.point_true[p]);
                    if (idx < 0) {
                        ++own.num_hits_outside_vgt;
                        continue;
                    }
                    uint8_t& f = flags[static_cast<std::size_t>(idx)];
                    f = static_cast<uint8_t>(f | kVoxelObservable | (back ? 0 : kVoxelObservableFront));
                }
            }
        }
#pragma omp critical
        {
            report.num_frames += own.num_frames;
            report.num_in_range_hits += own.num_in_range_hits;
            report.num_backface_hits += own.num_backface_hits;
            report.num_hits_outside_vgt += own.num_hits_outside_vgt;
            for (std::size_t v = 0; v < flags.size(); ++v) {
                set.voxels[v].flags = static_cast<uint8_t>(set.voxels[v].flags | flags[v]);
            }
        }
    }
    for (const auto& v : set.voxels) {
        report.num_observable += (v.flags & kVoxelObservable) != 0 ? 1 : 0;
        report.num_observable_front += (v.flags & kVoxelObservableFront) != 0 ? 1 : 0;
    }
}

// =============================================================================
// Start poses
// =============================================================================

void selectStarts(const NavGrid& grid, const std::vector<Eigen::Vector2d>& real_xy,
                  const PrepareConfig& config, const std::string& scan,
                  const std::string& navigable_mode, StartSet& set) {
    set = StartSet();
    set.scan = scan;
    set.seed = config.seed;
    set.scan_seed = scanSeed(config.seed, scan);
    set.resolution = grid.resolution;
    set.z_flight = grid.z_flight;
    set.clearance = grid.clearance;
    set.navigable_mode = navigable_mode;

    // Largest navigable component: every start can reach every other one.
    std::vector<int32_t> labels;
    std::vector<int> sizes;
    const int num = labelComponents4(grid.navigable, grid.nx, grid.ny, labels, sizes);
    int main_label = 0;
    for (int k = 1; k <= num; ++k) {
        if (main_label == 0 || sizes[k - 1] > sizes[main_label - 1]) {
            main_label = k;
        }
    }
    if (main_label == 0) {
        return;
    }
    std::vector<int> component;
    for (int c = 0; c < grid.numCells(); ++c) {
        if (labels[c] == main_label) {
            component.push_back(c);
        }
    }
    std::vector<int> trajectory;
    for (const auto& p : real_xy) {
        int i = 0;
        int j = 0;
        if (grid.cellOf(p, i, j) && labels[grid.index(i, j)] == main_label) {
            trajectory.push_back(grid.index(i, j));
        }
    }
    std::sort(trajectory.begin(), trajectory.end());
    trajectory.erase(std::unique(trajectory.begin(), trajectory.end()), trajectory.end());
    set.num_trajectory_cells = static_cast<int>(trajectory.size());

    SplitMix64 rng(set.scan_seed ^ 0x5354415254535F31ULL);
    std::vector<int> chosen;
    std::vector<std::string> how;
    if (!trajectory.empty()) {
        chosen.push_back(trajectory[rng.next() % trajectory.size()]);
        how.push_back("trajectory_seeded");
    } else {
        chosen.push_back(component[rng.next() % component.size()]);
        how.push_back("navmask_seeded");
    }

    // Farthest candidate from the chosen starts (ties: lowest cell index).
    auto farthest = [&](const std::vector<int>& candidates, double& best_distance) {
        int best = -1;
        best_distance = -1.0;
        for (int cell : candidates) {
            double nearest = std::numeric_limits<double>::infinity();
            for (int other : chosen) {
                nearest = std::min(nearest, (grid.centre(cell) - grid.centre(other)).norm());
            }
            if (nearest > best_distance) {
                best_distance = nearest;
                best = cell;
            }
        }
        return best;
    };
    while (static_cast<int>(chosen.size()) < config.num_starts) {
        double d = 0.0;
        const int cell = farthest(trajectory, d);
        if (cell < 0 || d < config.min_start_separation) {
            break;
        }
        chosen.push_back(cell);
        how.push_back("trajectory_fps");
    }
    while (static_cast<int>(chosen.size()) < config.num_starts) {
        double d = 0.0;
        const int cell = farthest(component, d);
        if (cell < 0 || d <= 0.0) {
            break;
        }
        chosen.push_back(cell);
        how.push_back("navmask_fps");
    }

    for (std::size_t k = 0; k < chosen.size(); ++k) {
        StartPose s;
        s.id = static_cast<int>(k);
        const Eigen::Vector2d c = grid.centre(chosen[k]);
        s.x = c.x();
        s.y = c.y();
        s.z = grid.z_flight;
        s.yaw = -kPi + 2.0 * kPi * rng.uniform();
        s.how = how[k];
        s.clearance = grid.distance[chosen[k]];
        set.starts.push_back(s);
    }
    double min_sep = std::numeric_limits<double>::infinity();
    for (std::size_t a = 0; a < chosen.size(); ++a) {
        for (std::size_t b = a + 1; b < chosen.size(); ++b) {
            min_sep = std::min(min_sep, (grid.centre(chosen[a]) - grid.centre(chosen[b])).norm());
        }
    }
    set.min_separation = std::isfinite(min_sep) ? min_sep : 0.0;
}

std::string startsToYaml(const StartSet& set) {
    std::ostringstream out;
    char buf[320];
    out << "# HELIX simulator start poses (axis-aligned ScanNet frame, metres, radians).\n";
    out << "# FROZEN: written once by `helix_sim_benchmark prepare`; every planner starts here.\n";
    out << "scan: " << set.scan << "\n";
    out << "seed: " << set.seed << "\n";
    out << "scan_seed: " << set.scan_seed << "\n";
    std::snprintf(buf, sizeof(buf), "resolution: %.3f\nz_flight: %.3f\nclearance: %.3f\n",
                  set.resolution, set.z_flight, set.clearance);
    out << buf;
    out << "navigable_mode: " << set.navigable_mode << "\n";
    out << "num_trajectory_cells: " << set.num_trajectory_cells << "\n";
    std::snprintf(buf, sizeof(buf), "min_separation: %.3f\n", set.min_separation);
    out << buf;
    out << "starts:\n";
    for (const auto& s : set.starts) {
        std::snprintf(buf, sizeof(buf),
                      "  - {id: %d, x: %.3f, y: %.3f, z: %.3f, yaw: %.6f, how: %s, clearance: %.3f}\n",
                      s.id, s.x, s.y, s.z, s.yaw, s.how.c_str(), s.clearance);
        out << buf;
    }
    return out.str();
}

bool writeStartsYaml(const std::string& path, const StartSet& set, std::string* error) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        setError(error, "cannot write " + path);
        return false;
    }
    out << startsToYaml(set);
    if (!out) {
        setError(error, "write failed: " + path);
        return false;
    }
    return true;
}

bool readStartsYaml(const std::string& path, StartSet& set, std::string* error) {
    set = StartSet();
    try {
        const YAML::Node root = YAML::LoadFile(path);
        set.scan = root["scan"].as<std::string>();
        set.seed = root["seed"].as<uint64_t>();
        set.scan_seed = root["scan_seed"].as<uint64_t>();
        set.resolution = root["resolution"].as<double>();
        set.z_flight = root["z_flight"].as<double>();
        set.clearance = root["clearance"].as<double>();
        set.navigable_mode = root["navigable_mode"].as<std::string>();
        set.num_trajectory_cells = root["num_trajectory_cells"].as<int>();
        set.min_separation = root["min_separation"].as<double>();
        for (const auto& node : root["starts"]) {
            StartPose s;
            s.id = node["id"].as<int>();
            s.x = node["x"].as<double>();
            s.y = node["y"].as<double>();
            s.z = node["z"].as<double>();
            s.yaw = node["yaw"].as<double>();
            s.how = node["how"].as<std::string>();
            s.clearance = node["clearance"].as<double>();
            set.starts.push_back(s);
        }
    } catch (const std::exception& e) {
        setError(error, path + ": " + e.what());
        return false;
    }
    return true;
}

// =============================================================================
// Instances
// =============================================================================

bool writeInstancesTsv(const std::string& path, const Scene& scene, std::string* error) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        setError(error, "cannot write " + path);
        return false;
    }
    out << "object_id\tsun37\tnyu40\tnum_vertices\tcx\tcy\tcz\tex\tey\tez\tmin_x\tmin_y\tmin_z"
           "\tmax_x\tmax_y\tmax_z\tsun37_name\traw_label\n";
    char buf[512];
    for (const auto& inst : scene.instances) {
        const Eigen::Vector3f extent = inst.bbox_max - inst.bbox_min;
        std::snprintf(buf, sizeof(buf),
                      "%d\t%d\t%d\t%d\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t",
                      inst.object_id, static_cast<int>(inst.sun37), inst.nyu40, inst.num_vertices,
                      inst.centroid.x(), inst.centroid.y(), inst.centroid.z(), extent.x(),
                      extent.y(), extent.z(), inst.bbox_min.x(), inst.bbox_min.y(),
                      inst.bbox_min.z(), inst.bbox_max.x(), inst.bbox_max.y(), inst.bbox_max.z());
        out << buf << sun37Name(inst.sun37) << "\t" << inst.raw_label << "\n";
    }
    if (!out) {
        setError(error, "write failed: " + path);
        return false;
    }
    return true;
}

}  // namespace helix_sim
