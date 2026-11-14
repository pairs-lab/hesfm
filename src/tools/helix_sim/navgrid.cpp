/**
 * @file navgrid.cpp
 * @brief Binary grid operations, A* path planner and nav-grid cache IO.
 * @author Anonymous Authors
 * @date 2026
 */

#include "helix_sim/navgrid.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <queue>

namespace helix_sim {

namespace {

constexpr float kInf = 1.0e20f;
constexpr char kNavMagic[8] = {'H', 'S', 'I', 'M', 'N', 'A', 'V', '1'};

void setError(std::string* error, const std::string& text) {
    if (error != nullptr) {
        *error = text;
    }
}

/// 1D squared distance transform of Felzenszwalb and Huttenlocher.
void edt1d(const std::vector<float>& f, int n, std::vector<float>& d, std::vector<int>& v,
           std::vector<float>& z) {
    int k = 0;
    v[0] = 0;
    z[0] = -kInf;
    z[1] = kInf;
    for (int q = 1; q < n; ++q) {
        float s = 0.0f;
        while (true) {
            const int p = v[k];
            s = ((f[q] + static_cast<float>(q) * q) - (f[p] + static_cast<float>(p) * p)) /
                (2.0f * static_cast<float>(q - p));
            if (s <= z[k] && k > 0) {
                --k;
            } else {
                break;
            }
        }
        ++k;
        v[k] = q;
        z[k] = s;
        z[k + 1] = kInf;
    }
    k = 0;
    for (int q = 0; q < n; ++q) {
        while (z[k + 1] < static_cast<float>(q)) {
            ++k;
        }
        const int p = v[k];
        d[q] = static_cast<float>(q - p) * static_cast<float>(q - p) + f[p];
    }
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

// =============================================================================
// Binary grid operations
// =============================================================================

Mask binaryDilate4(const Mask& mask, int nx, int ny, int iterations) {
    Mask cur = mask;
    Mask next(mask.size());
    for (int it = 0; it < iterations; ++it) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const int c = j * nx + i;
                bool on = cur[c] != 0;
                on = on || (i > 0 && cur[c - 1] != 0) || (i + 1 < nx && cur[c + 1] != 0);
                on = on || (j > 0 && cur[c - nx] != 0) || (j + 1 < ny && cur[c + nx] != 0);
                next[c] = on ? 1 : 0;
            }
        }
        cur.swap(next);
    }
    return cur;
}

Mask binaryErode4(const Mask& mask, int nx, int ny, int iterations) {
    Mask cur = mask;
    Mask next(mask.size());
    for (int it = 0; it < iterations; ++it) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const int c = j * nx + i;
                bool on = cur[c] != 0;
                on = on && i > 0 && cur[c - 1] != 0 && i + 1 < nx && cur[c + 1] != 0;
                on = on && j > 0 && cur[c - nx] != 0 && j + 1 < ny && cur[c + nx] != 0;
                next[c] = on ? 1 : 0;
            }
        }
        cur.swap(next);
    }
    return cur;
}

Mask binaryClose4(const Mask& mask, int nx, int ny, int iterations) {
    return binaryErode4(binaryDilate4(mask, nx, ny, iterations), nx, ny, iterations);
}

Mask fillHoles4(const Mask& mask, int nx, int ny) {
    // Flood the background from the border; whatever is not reached is filled.
    Mask outside(mask.size(), 0);
    std::vector<int> stack;
    auto push = [&](int i, int j) {
        const int c = j * nx + i;
        if (mask[c] == 0 && outside[c] == 0) {
            outside[c] = 1;
            stack.push_back(c);
        }
    };
    for (int i = 0; i < nx; ++i) {
        push(i, 0);
        push(i, ny - 1);
    }
    for (int j = 0; j < ny; ++j) {
        push(0, j);
        push(nx - 1, j);
    }
    while (!stack.empty()) {
        const int c = stack.back();
        stack.pop_back();
        const int i = c % nx;
        const int j = c / nx;
        if (i > 0) push(i - 1, j);
        if (i + 1 < nx) push(i + 1, j);
        if (j > 0) push(i, j - 1);
        if (j + 1 < ny) push(i, j + 1);
    }
    Mask filled(mask.size());
    for (std::size_t c = 0; c < mask.size(); ++c) {
        filled[c] = outside[c] != 0 ? 0 : 1;
    }
    return filled;
}

std::vector<float> distanceTransform(const Mask& mask, int nx, int ny) {
    std::vector<float> out(mask.size(), kNoObstacleDistance);
    if (nx <= 0 || ny <= 0) {
        return out;
    }
    bool any = false;
    for (uint8_t m : mask) {
        any = any || m != 0;
    }
    if (!any) {
        return out;
    }
    const int n = std::max(nx, ny);
    std::vector<float> f(n), d(n), z(n + 1);
    std::vector<int> v(n);
    std::vector<float> sq(mask.size());
    // Columns first.
    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
            f[j] = mask[j * nx + i] != 0 ? 0.0f : kInf;
        }
        edt1d(f, ny, d, v, z);
        for (int j = 0; j < ny; ++j) {
            sq[j * nx + i] = d[j];
        }
    }
    // Then rows.
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            f[i] = sq[j * nx + i];
        }
        edt1d(f, nx, d, v, z);
        for (int i = 0; i < nx; ++i) {
            out[j * nx + i] = std::sqrt(d[i]);
        }
    }
    return out;
}

int labelComponents4(const Mask& mask, int nx, int ny, std::vector<int32_t>& labels,
                     std::vector<int>& sizes) {
    labels.assign(mask.size(), 0);
    sizes.clear();
    std::vector<int> stack;
    int count = 0;
    for (int seed = 0; seed < nx * ny; ++seed) {
        if (mask[seed] == 0 || labels[seed] != 0) {
            continue;
        }
        ++count;
        int size = 0;
        labels[seed] = count;
        stack.push_back(seed);
        while (!stack.empty()) {
            const int c = stack.back();
            stack.pop_back();
            ++size;
            const int i = c % nx;
            const int j = c / nx;
            const int nb[4] = {i > 0 ? c - 1 : -1, i + 1 < nx ? c + 1 : -1, j > 0 ? c - nx : -1,
                               j + 1 < ny ? c + nx : -1};
            for (int q : nb) {
                if (q >= 0 && mask[q] != 0 && labels[q] == 0) {
                    labels[q] = count;
                    stack.push_back(q);
                }
            }
        }
        sizes.push_back(size);
    }
    return count;
}

// =============================================================================
// NavGrid
// =============================================================================

void NavGrid::resize(int nx_cells, int ny_cells) {
    nx = nx_cells;
    ny = ny_cells;
    const std::size_t n = static_cast<std::size_t>(nx) * ny;
    navigable.assign(n, 0);
    footprint.assign(n, 0);
    occupied.assign(n, 0);
    distance.assign(n, 0.0f);
}

bool NavGrid::cellOf(double x, double y, int& i, int& j) const {
    const double fi = std::floor(x / resolution) - ix0;
    const double fj = std::floor(y / resolution) - iy0;
    if (!(fi >= 0.0 && fj >= 0.0 && fi < nx && fj < ny)) {
        return false;
    }
    i = static_cast<int>(fi);
    j = static_cast<int>(fj);
    return true;
}

bool NavGrid::isNavigableAt(double x, double y) const {
    int i = 0;
    int j = 0;
    return cellOf(x, y, i, j) && navigable[index(i, j)] != 0;
}

int NavGrid::numNavigable() const {
    int n = 0;
    for (uint8_t m : navigable) {
        n += m != 0 ? 1 : 0;
    }
    return n;
}

// =============================================================================
// Path planning
// =============================================================================

double pathLength(const std::vector<Eigen::Vector2d>& waypoints) {
    double length = 0.0;
    for (std::size_t k = 1; k < waypoints.size(); ++k) {
        length += (waypoints[k] - waypoints[k - 1]).norm();
    }
    return length;
}

bool lineOfSight(const NavGrid& grid, const Eigen::Vector2d& a, const Eigen::Vector2d& b) {
    int i = 0;
    int j = 0;
    int i_end = 0;
    int j_end = 0;
    if (!grid.cellOf(a, i, j) || !grid.cellOf(b, i_end, j_end)) {
        return false;
    }
    if (!grid.isNavigable(i, j) || !grid.isNavigable(i_end, j_end)) {
        return false;
    }
    // Amanatides-Woo traversal in cell units.
    const double inv = 1.0 / grid.resolution;
    const double ax = a.x() * inv - grid.ix0;
    const double ay = a.y() * inv - grid.iy0;
    const double dx = (b.x() - a.x()) * inv;
    const double dy = (b.y() - a.y()) * inv;
    const int step_i = dx > 0.0 ? 1 : (dx < 0.0 ? -1 : 0);
    const int step_j = dy > 0.0 ? 1 : (dy < 0.0 ? -1 : 0);
    const double inf = std::numeric_limits<double>::infinity();
    const double t_delta_i = step_i != 0 ? 1.0 / std::abs(dx) : inf;
    const double t_delta_j = step_j != 0 ? 1.0 / std::abs(dy) : inf;
    double t_max_i = inf;
    double t_max_j = inf;
    if (step_i > 0) {
        t_max_i = (i + 1 - ax) / dx;
    } else if (step_i < 0) {
        t_max_i = (i - ax) / dx;
    }
    if (step_j > 0) {
        t_max_j = (j + 1 - ay) / dy;
    } else if (step_j < 0) {
        t_max_j = (j - ay) / dy;
    }
    const double corner_eps = 1e-9;
    // Every step moves one cell towards the end cell along an axis that still
    // has distance to cover, so the walk ends exactly there.
    while (i != i_end || j != j_end) {
        const double ti = i != i_end ? t_max_i : inf;
        const double tj = j != j_end ? t_max_j : inf;
        if (i != i_end && j != j_end && std::abs(ti - tj) <= corner_eps) {
            // Through a corner: both side cells must be free.
            if (!grid.isNavigable(i + step_i, j) || !grid.isNavigable(i, j + step_j)) {
                return false;
            }
            i += step_i;
            j += step_j;
            t_max_i += t_delta_i;
            t_max_j += t_delta_j;
        } else if (ti < tj) {
            i += step_i;
            t_max_i += t_delta_i;
        } else {
            j += step_j;
            t_max_j += t_delta_j;
        }
        if (!grid.isNavigable(i, j)) {
            return false;
        }
    }
    return true;
}

PathResult planPath(const NavGrid& grid, const Eigen::Vector2d& start, const Eigen::Vector2d& goal,
                    bool smooth) {
    PathResult result;
    int si = 0;
    int sj = 0;
    int gi = 0;
    int gj = 0;
    if (!grid.cellOf(start, si, sj) || !grid.cellOf(goal, gi, gj)) {
        return result;
    }
    if (!grid.isNavigable(si, sj) || !grid.isNavigable(gi, gj)) {
        return result;
    }
    const int nx = grid.nx;
    const int start_cell = grid.index(si, sj);
    const int goal_cell = grid.index(gi, gj);
    const double sqrt2 = std::sqrt(2.0);

    auto heuristic = [&](int cell) {
        const int di = std::abs(cell % nx - gi);
        const int dj = std::abs(cell / nx - gj);
        return (std::max(di, dj) - std::min(di, dj)) + sqrt2 * std::min(di, dj);
    };

    struct Node {
        double f;
        double g;
        int cell;
    };
    // Lowest f first, then the deeper node, then the lower cell index.
    auto worse = [](const Node& a, const Node& b) {
        if (a.f != b.f) return a.f > b.f;
        if (a.g != b.g) return a.g < b.g;
        return a.cell > b.cell;
    };
    std::priority_queue<Node, std::vector<Node>, decltype(worse)> open(worse);
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> best(grid.numCells(), inf);
    std::vector<int> parent(grid.numCells(), -1);
    std::vector<uint8_t> closed(grid.numCells(), 0);
    best[start_cell] = 0.0;
    open.push({heuristic(start_cell), 0.0, start_cell});

    static const int kDi[8] = {1, -1, 0, 0, 1, 1, -1, -1};
    static const int kDj[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    bool reached = false;
    while (!open.empty()) {
        const Node node = open.top();
        open.pop();
        if (closed[node.cell] != 0) {
            continue;
        }
        closed[node.cell] = 1;
        ++result.expanded;
        if (node.cell == goal_cell) {
            reached = true;
            break;
        }
        const int ci = node.cell % nx;
        const int cj = node.cell / nx;
        for (int k = 0; k < 8; ++k) {
            const int ni = ci + kDi[k];
            const int nj = cj + kDj[k];
            if (!grid.isNavigable(ni, nj)) {
                continue;
            }
            if (k >= 4 && (!grid.isNavigable(ci + kDi[k], cj) || !grid.isNavigable(ci, cj + kDj[k]))) {
                continue;  // no corner cutting
            }
            const int nc = grid.index(ni, nj);
            if (closed[nc] != 0) {
                continue;
            }
            const double g = node.g + (k >= 4 ? sqrt2 : 1.0);
            if (g < best[nc]) {
                best[nc] = g;
                parent[nc] = node.cell;
                open.push({g + heuristic(nc), g, nc});
            }
        }
    }
    if (!reached) {
        return result;
    }

    for (int c = goal_cell; c != -1; c = parent[c]) {
        result.cells.push_back(c);
    }
    std::reverse(result.cells.begin(), result.cells.end());

    // Start point, interior cell centres, goal point.
    std::vector<Eigen::Vector2d> raw;
    raw.push_back(start);
    for (std::size_t k = 1; k + 1 < result.cells.size(); ++k) {
        raw.push_back(grid.centre(result.cells[k]));
    }
    raw.push_back(goal);
    result.raw_length = pathLength(raw);

    if (smooth && raw.size() > 2) {
        std::vector<Eigen::Vector2d> out;
        out.push_back(raw.front());
        std::size_t i = 0;
        while (i + 1 < raw.size()) {
            std::size_t j = raw.size() - 1;
            while (j > i + 1 && !lineOfSight(grid, raw[i], raw[j])) {
                --j;
            }
            out.push_back(raw[j]);
            i = j;
        }
        result.waypoints = out;
    } else {
        result.waypoints = raw;
    }
    result.length = pathLength(result.waypoints);
    result.found = true;
    return result;
}

bool snapToNavigable(const NavGrid& grid, const Eigen::Vector2d& p, double radius,
                     Eigen::Vector2d& snapped) {
    if (grid.isNavigableAt(p)) {
        snapped = p;
        return true;
    }
    if (!(radius >= 0.0)) {
        return false;
    }
    const double inv = 1.0 / grid.resolution;
    const int ci = static_cast<int>(std::floor(p.x() * inv)) - grid.ix0;
    const int cj = static_cast<int>(std::floor(p.y() * inv)) - grid.iy0;
    const int reach = static_cast<int>(std::ceil(radius * inv)) + 1;
    double best = std::numeric_limits<double>::infinity();
    int best_cell = -1;
    for (int j = std::max(0, cj - reach); j <= std::min(grid.ny - 1, cj + reach); ++j) {
        for (int i = std::max(0, ci - reach); i <= std::min(grid.nx - 1, ci + reach); ++i) {
            if (grid.navigable[grid.index(i, j)] == 0) {
                continue;
            }
            const double d = (grid.centre(i, j) - p).norm();
            if (d <= radius && d < best) {  // raster order: ties keep the lowest index
                best = d;
                best_cell = grid.index(i, j);
            }
        }
    }
    if (best_cell < 0) {
        return false;
    }
    snapped = grid.centre(best_cell);
    return true;
}

// =============================================================================
// Cache file
// =============================================================================

bool writeNavGrid(const std::string& path, const NavGrid& grid, std::string* error) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        setError(error, "cannot write " + path);
        return false;
    }
    out.write(kNavMagic, 8);
    writeRaw(out, static_cast<int32_t>(grid.nx));
    writeRaw(out, static_cast<int32_t>(grid.ny));
    writeRaw(out, static_cast<int32_t>(grid.ix0));
    writeRaw(out, static_cast<int32_t>(grid.iy0));
    writeRaw(out, grid.resolution);
    writeRaw(out, grid.z_flight);
    writeRaw(out, grid.clearance);
    const std::streamsize n = grid.numCells();
    out.write(reinterpret_cast<const char*>(grid.navigable.data()), n);
    out.write(reinterpret_cast<const char*>(grid.footprint.data()), n);
    out.write(reinterpret_cast<const char*>(grid.occupied.data()), n);
    out.write(reinterpret_cast<const char*>(grid.distance.data()),
              n * static_cast<std::streamsize>(sizeof(float)));
    if (!out) {
        setError(error, "write failed: " + path);
        return false;
    }
    return true;
}

bool readNavGrid(const std::string& path, NavGrid& grid, std::string* error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        setError(error, "cannot open " + path);
        return false;
    }
    char magic[8];
    in.read(magic, 8);
    if (!in || std::memcmp(magic, kNavMagic, 8) != 0) {
        setError(error, path + ": not a helix_sim nav grid");
        return false;
    }
    int32_t nx = 0, ny = 0, ix0 = 0, iy0 = 0;
    if (!readRaw(in, nx) || !readRaw(in, ny) || !readRaw(in, ix0) || !readRaw(in, iy0) ||
        !readRaw(in, grid.resolution) || !readRaw(in, grid.z_flight) ||
        !readRaw(in, grid.clearance) || nx <= 0 || ny <= 0 || nx > 100000 || ny > 100000) {
        setError(error, path + ": bad header");
        return false;
    }
    grid.resize(nx, ny);
    grid.ix0 = ix0;
    grid.iy0 = iy0;
    const std::streamsize n = grid.numCells();
    in.read(reinterpret_cast<char*>(grid.navigable.data()), n);
    in.read(reinterpret_cast<char*>(grid.footprint.data()), n);
    in.read(reinterpret_cast<char*>(grid.occupied.data()), n);
    in.read(reinterpret_cast<char*>(grid.distance.data()),
            n * static_cast<std::streamsize>(sizeof(float)));
    if (!in) {
        setError(error, path + ": truncated");
        return false;
    }
    return true;
}

bool writeNavPgm(const std::string& path, const NavGrid& grid, std::string* error) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        setError(error, "cannot write " + path);
        return false;
    }
    out << "P5\n" << grid.nx << " " << grid.ny << "\n255\n";
    for (int j = grid.ny - 1; j >= 0; --j) {
        for (int i = 0; i < grid.nx; ++i) {
            const int c = grid.index(i, j);
            unsigned char v = 0;
            if (grid.navigable[c] != 0) {
                v = 255;
            } else if (grid.occupied[c] != 0) {
                v = 160;
            } else if (grid.footprint[c] != 0) {
                v = 80;
            }
            out.put(static_cast<char>(v));
        }
    }
    return static_cast<bool>(out);
}

}  // namespace helix_sim
