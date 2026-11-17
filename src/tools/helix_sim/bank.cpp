/**
 * @file bank.cpp
 * @brief Evidence bank reader and the M2 semantic input model.
 * @author Anonymous Authors
 * @date 2026
 */

#include "helix_sim/bank.h"

#include "helix_sim/metrics.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

namespace helix_sim {

// =============================================================================
// SHA-256 (FIPS 180-4)
// =============================================================================

namespace {

const uint32_t kSha256K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
    0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
    0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
    0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
    0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
    0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
    0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
    0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
    0xc67178f2};

inline uint32_t rotr(uint32_t x, int n) {
    return (x >> n) | (x << (32 - n));
}

void sha256Block(uint32_t state[8], const uint8_t* block) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[4 * i]) << 24) |
               (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
               (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
               static_cast<uint32_t>(block[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        const uint32_t ch = (e & f) ^ (~e & g);
        const uint32_t t1 = h + s1 + ch + kSha256K[i] + w[i];
        const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = s0 + maj;
        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }
    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
}

bool fail(std::string* error, const std::string& message) {
    if (error != nullptr) {
        *error = message;
    }
    return false;
}

uint32_t readU32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

std::string fixedNumber(double value, int digits) {
    if (!std::isfinite(value)) {
        return "null";
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", digits, value);
    return buf;
}

constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;

/// Angle between two unit vectors [deg] from their dot product.
double angleDeg(double dot) {
    return std::acos(std::min(1.0, std::max(-1.0, dot))) * kRadToDeg;
}

/// The range term of the view distance: 45 deg per octave of range ratio.
double rangeTermDeg(double range_a, double range_b) {
    const double a = range_a > kBankViewMinRange ? range_a : kBankViewMinRange;
    const double b = range_b > kBankViewMinRange ? range_b : kBankViewMinRange;
    return kBankViewRangeWeightDeg * std::fabs(std::log2(a / b));
}

/// Quantile of a 0.1-wide histogram over `found` samples (linear inside the
/// bin); `overflow` when the histogram does not reach the quantile.
double histogramQuantile(const std::vector<long long>& histogram, long long found, double q,
                         double overflow) {
    if (found <= 0) {
        return 0.0;
    }
    const double target = std::min(1.0, std::max(0.0, q)) * static_cast<double>(found);
    double cumulative = 0.0;
    for (std::size_t bin = 0; bin < histogram.size(); ++bin) {
        const double in_bin = static_cast<double>(histogram[bin]);
        if (in_bin > 0.0 && cumulative + in_bin >= target) {
            const double inside = std::max(0.0, target - cumulative) / in_bin;
            return 0.1 * (static_cast<double>(bin) + inside);
        }
        cumulative += in_bin;
    }
    return overflow;
}

}  // namespace

std::string sha256Hex(const uint8_t* data, std::size_t size) {
    uint32_t state[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                         0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::size_t offset = 0;
    for (; offset + 64 <= size; offset += 64) {
        sha256Block(state, data + offset);
    }
    uint8_t tail[128] = {0};
    const std::size_t rest = size - offset;
    if (rest > 0) {
        std::memcpy(tail, data + offset, rest);
    }
    tail[rest] = 0x80;
    const std::size_t tail_size = rest + 9 <= 64 ? 64 : 128;
    const uint64_t bits = static_cast<uint64_t>(size) * 8ULL;
    for (int i = 0; i < 8; ++i) {
        tail[tail_size - 1 - static_cast<std::size_t>(i)] =
            static_cast<uint8_t>((bits >> (8 * i)) & 0xff);
    }
    sha256Block(state, tail);
    if (tail_size == 128) {
        sha256Block(state, tail + 64);
    }
    char hex[65];
    for (int i = 0; i < 8; ++i) {
        std::snprintf(hex + 8 * i, 9, "%08x", state[i]);
    }
    return std::string(hex, 64);
}

std::size_t bankFileSize(std::size_t num_vertices, uint32_t slots, uint32_t top,
                         uint32_t version) {
    const std::size_t k = slots;
    const std::size_t t = top;
    const std::size_t frame = version == kBankVersionMultiLook ? 4 * k : 0;
    return kBankHeaderBytes +
           num_vertices * (1 + 3 * k + 2 * k + k * t + 4 * k * t + 4 * k + frame);
}

double bankViewDistance(const Eigen::Vector3d& dir_a, double range_a,
                        const Eigen::Vector3d& dir_b, double range_b) {
    return angleDeg(dir_a.dot(dir_b)) + rangeTermDeg(range_a, range_b);
}

// =============================================================================
// EvidenceBank
// =============================================================================

bool EvidenceBank::load(const std::string& path, std::size_t expected_vertices,
                        std::string* error) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        return fail(error, "cannot open bank " + path);
    }
    const std::streamoff end = in.tellg();
    if (end < 0) {
        return fail(error, "cannot read bank " + path);
    }
    const std::size_t size = static_cast<std::size_t>(end);
    if (size < kBankHeaderBytes) {
        return fail(error, path + ": shorter than the bank header");
    }
    std::vector<uint8_t> buf(size);
    in.seekg(0);
    in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(size));
    if (static_cast<std::size_t>(in.gcount()) != size) {
        return fail(error, "cannot read bank " + path);
    }
    if (std::memcmp(buf.data(), "HXBK", 4) != 0) {
        return fail(error, path + ": bad magic (not an HXBK evidence bank)");
    }
    const uint32_t version = readU32(buf.data() + 4);
    const uint32_t n = readU32(buf.data() + 8);
    const uint32_t c = readU32(buf.data() + 12);
    const uint32_t k = readU32(buf.data() + 16);
    const uint32_t t = readU32(buf.data() + 20);
    const bool multi_look = version == kBankVersionMultiLook;
    if (version != kBankVersion && !multi_look) {
        return fail(error, path + ": version " + std::to_string(version) + ", expected " +
                               std::to_string(kBankVersion) + " or " +
                               std::to_string(kBankVersionMultiLook));
    }
    if (expected_vertices != 0 && n != expected_vertices) {
        return fail(error, path + ": " + std::to_string(n) + " vertices, the mesh has " +
                               std::to_string(expected_vertices));
    }
    if (c != static_cast<uint32_t>(kNumSun37)) {
        return fail(error, path + ": C = " + std::to_string(c) + ", expected " +
                               std::to_string(kNumSun37));
    }
    if (!multi_look && k != kBankSlots) {
        return fail(error, path + ": K = " + std::to_string(k) + ", expected " +
                               std::to_string(kBankSlots));
    }
    if (multi_look && (k < 1 || k > kBankLooksMax)) {
        return fail(error, path + ": K = " + std::to_string(k) + ", expected 1.." +
                               std::to_string(kBankLooksMax) + " in a version 2 bank");
    }
    if (t != kBankTop) {
        return fail(error, path + ": T = " + std::to_string(t) + ", expected " +
                               std::to_string(kBankTop));
    }
    if (size != bankFileSize(n, k, t, version)) {
        return fail(error, path + ": file size " + std::to_string(size) + ", expected " +
                               std::to_string(bankFileSize(n, k, t, version)) +
                               (multi_look ? " for a version 2 bank" : ""));
    }

    const std::size_t nn = n;
    const std::size_t nk = nn * k;
    const uint8_t* p = buf.data() + kBankHeaderBytes;
    count_.assign(p, p + nn);
    p += nn;
    dir_.resize(nk * 3);
    std::memcpy(dir_.data(), p, nk * 3);
    p += nk * 3;
    range_mm_.resize(nk);
    for (std::size_t i = 0; i < nk; ++i) {
        range_mm_[i] = static_cast<uint16_t>(p[2 * i] | (p[2 * i + 1] << 8));
    }
    p += nk * 2;
    cls_.assign(p, p + nk * t);
    p += nk * t;
    alpha_.resize(nk * t);
    for (std::size_t i = 0; i < nk * t; ++i) {
        const uint32_t bits = readU32(p + 4 * i);
        std::memcpy(&alpha_[i], &bits, 4);
    }
    p += nk * t * 4;
    resid_.resize(nk);
    for (std::size_t i = 0; i < nk; ++i) {
        const uint32_t bits = readU32(p + 4 * i);
        std::memcpy(&resid_[i], &bits, 4);
    }
    p += nk * 4;
    frame_.clear();
    if (multi_look) {
        frame_.resize(nk);
        for (std::size_t i = 0; i < nk; ++i) {
            frame_[i] = readU32(p + 4 * i);
        }
    }

    num_with_view_ = 0;
    num_looks_ = 0;
    nearest_slot_.assign(nn, 0);
    for (std::size_t i = 0; i < nn; ++i) {
        if (count_[i] > k) {
            return fail(error, path + ": a vertex has more than K views");
        }
        num_with_view_ += count_[i] > 0 ? 1 : 0;
        num_looks_ += count_[i];
        // The nearest-range look: the lower slot wins a tie.
        uint8_t nearest = 0;
        for (uint8_t slot = 1; slot < count_[i]; ++slot) {
            if (range_mm_[i * k + slot] < range_mm_[i * k + nearest]) {
                nearest = slot;
            }
        }
        nearest_slot_[i] = nearest;
    }
    for (std::size_t i = 0; i < nk * t; ++i) {
        if (cls_[i] >= c) {
            return fail(error, path + ": a stored class id is out of range");
        }
    }
    version_ = version;
    num_vertices_ = n;
    num_classes_ = c;
    num_slots_ = k;
    num_top_ = t;
    file_bytes_ = size;
    sha256_ = sha256Hex(buf.data(), size);
    return true;
}

int EvidenceBank::count(int32_t vertex) const {
    if (vertex < 0 || static_cast<std::size_t>(vertex) >= num_vertices_) {
        return 0;
    }
    return count_[static_cast<std::size_t>(vertex)];
}

Eigen::Vector3d EvidenceBank::direction(int32_t vertex, int slot) const {
    const std::size_t i =
        (static_cast<std::size_t>(vertex) * num_slots_ + static_cast<std::size_t>(slot)) * 3;
    Eigen::Vector3d d(dir_[i], dir_[i + 1], dir_[i + 2]);
    const double norm = d.norm();
    return norm > 0.0 ? Eigen::Vector3d(d / norm) : Eigen::Vector3d::Zero();
}

double EvidenceBank::rangeMetres(int32_t vertex, int slot) const {
    return 0.001 * range_mm_[static_cast<std::size_t>(vertex) * num_slots_ +
                             static_cast<std::size_t>(slot)];
}

double EvidenceBank::strength(int32_t vertex, int slot) const {
    const std::size_t view =
        static_cast<std::size_t>(vertex) * num_slots_ + static_cast<std::size_t>(slot);
    double s = resid_[view];
    for (uint32_t j = 0; j < num_top_; ++j) {
        s += alpha_[view * num_top_ + j];
    }
    return s;
}

long long EvidenceBank::frameIndex(int32_t vertex, int slot) const {
    if (frame_.empty()) {
        return -1;
    }
    return frame_[static_cast<std::size_t>(vertex) * num_slots_ + static_cast<std::size_t>(slot)];
}

int EvidenceBank::nearestSlot(int32_t vertex) const {
    return count(vertex) > 0 ? nearest_slot_[static_cast<std::size_t>(vertex)] : -1;
}

void EvidenceBank::reconstruct(int32_t vertex, int slot, float* alpha) const {
    const std::size_t view =
        static_cast<std::size_t>(vertex) * num_slots_ + static_cast<std::size_t>(slot);
    const float other = resid_[view] / static_cast<float>(num_classes_ - num_top_);
    std::fill(alpha, alpha + num_classes_, other);
    for (uint32_t j = 0; j < num_top_; ++j) {
        alpha[cls_[view * num_top_ + j]] = alpha_[view * num_top_ + j];
    }
}

BankSample EvidenceBank::lookup(const BankQuery& query, float* alpha) const {
    BankSample sample;
    // Vertices by descending barycentric weight; the lower corner wins a tie.
    std::array<int, 3> order{{0, 1, 2}};
    std::stable_sort(order.begin(), order.end(), [&query](int a, int b) {
        return query.weights[static_cast<std::size_t>(a)] >
               query.weights[static_cast<std::size_t>(b)];
    });
    for (int rank = 0; rank < 3; ++rank) {
        const int32_t vertex = query.vertices[static_cast<std::size_t>(order[rank])];
        const int filled = count(vertex);
        if (filled <= 0) {
            continue;
        }
        const Eigen::Vector3d view = query.view_dir.cast<double>().normalized();
        int best = -1;
        double best_dot = 0.0;
        double best_gap = 0.0;
        if (version_ == kBankVersionMultiLook) {
            // Version 2: the stored look nearest in view space, the lower slot
            // on a tie.
            double best_dist = 0.0;
            for (int slot = 0; slot < filled; ++slot) {
                const double dot = direction(vertex, slot).dot(view);
                const double dist =
                    angleDeg(dot) + rangeTermDeg(rangeMetres(vertex, slot), query.range);
                if (best < 0 || dist < best_dist) {
                    best = slot;
                    best_dist = dist;
                    best_dot = dot;
                }
            }
            best_gap = std::fabs(rangeMetres(vertex, best) - query.range);
            sample.view_dist = best_dist;
        } else {
            // Version 1: the nearest stored direction, then the nearer range.
            for (int slot = 0; slot < filled; ++slot) {
                const double dot = direction(vertex, slot).dot(view);
                const double gap = std::fabs(rangeMetres(vertex, slot) - query.range);
                const bool better = best < 0 || dot > best_dot + kBankDotTie ||
                                    (dot >= best_dot - kBankDotTie && gap < best_gap);
                if (better) {
                    best = slot;
                    best_dot = dot;
                    best_gap = gap;
                }
            }
            sample.view_dist =
                angleDeg(best_dot) + rangeTermDeg(rangeMetres(vertex, best), query.range);
        }
        reconstruct(vertex, best, alpha);
        sample.found = true;
        sample.vertex = vertex;
        sample.vertex_rank = rank;
        sample.slot = best;
        sample.angle_deg =
            std::acos(std::min(1.0, std::max(-1.0, best_dot))) * 180.0 / 3.14159265358979323846;
        sample.range_gap_m = best_gap;
        sample.nearest_look = best == nearestSlot(vertex);
        return sample;
    }
    std::fill(alpha, alpha + num_classes_, 1.0f);
    return sample;
}

// =============================================================================
// BankStats
// =============================================================================

void BankStats::add(const BankSample& sample) {
    ++queries_;
    if (!sample.found) {
        ++misses_;
        return;
    }
    ++found_;
    if (sample.vertex_rank > 0) {
        ++fallbacks_;
    }
    angle_sum_ += sample.angle_deg;
    range_gap_sum_ += sample.range_gap_m;
    const int bin = std::min(kBins - 1, std::max(0, static_cast<int>(sample.angle_deg * 10.0)));
    ++histogram_[static_cast<std::size_t>(bin)];

    view_dist_sum_ += sample.view_dist;
    // Clamp before the cast: an infinite distance must not overflow the int.
    const double view_tenths = std::min(static_cast<double>(kViewBins - 1),
                                        std::max(0.0, sample.view_dist * 10.0));
    ++view_histogram_[static_cast<std::size_t>(view_tenths)];
    if (sample.nearest_look) {
        ++nearest_;
    }
    if (sample.vertex >= 0 && sample.slot >= 0 && sample.slot < 64) {
        const std::size_t vertex = static_cast<std::size_t>(sample.vertex);
        if (vertex >= used_slots_.size()) {
            used_slots_.resize(vertex + 1, 0);
        }
        used_slots_[vertex] |= uint64_t{1} << sample.slot;
    }
}

double BankStats::missRate() const {
    return queries_ > 0 ? static_cast<double>(misses_) / static_cast<double>(queries_) : 0.0;
}

double BankStats::fallbackRate() const {
    return queries_ > 0 ? static_cast<double>(fallbacks_) / static_cast<double>(queries_) : 0.0;
}

double BankStats::meanAngleDeg() const {
    return found_ > 0 ? angle_sum_ / static_cast<double>(found_) : 0.0;
}

double BankStats::angleQuantileDeg(double q) const {
    return histogramQuantile(histogram_, found_, q, 180.0);
}

double BankStats::meanRangeGap() const {
    return found_ > 0 ? range_gap_sum_ / static_cast<double>(found_) : 0.0;
}

double BankStats::meanViewDistance() const {
    return found_ > 0 ? view_dist_sum_ / static_cast<double>(found_) : 0.0;
}

double BankStats::viewDistanceQuantile(double q) const {
    return histogramQuantile(view_histogram_, found_, q, 0.1 * kViewBins);
}

double BankStats::nearestLookShare() const {
    return found_ > 0 ? static_cast<double>(nearest_) / static_cast<double>(found_) : 0.0;
}

long long BankStats::observedVertices() const {
    long long observed = 0;
    for (const uint64_t mask : used_slots_) {
        observed += mask != 0 ? 1 : 0;
    }
    return observed;
}

double BankStats::meanDistinctLooks() const {
    long long observed = 0;
    long long looks = 0;
    for (uint64_t mask : used_slots_) {
        if (mask == 0) {
            continue;
        }
        ++observed;
        for (; mask != 0; mask &= mask - 1) {
            ++looks;
        }
    }
    return observed > 0 ? static_cast<double>(looks) / static_cast<double>(observed) : 0.0;
}

// =============================================================================
// BankModel
// =============================================================================

BankModel::BankModel(std::shared_ptr<const EvidenceBank> bank, const Scene& scene,
                     const std::string& label)
    : bank_(std::move(bank)), scene_(scene), label_(label) {}

bool BankModel::alpha(const RenderedFrame& frame, int pixel, float* alpha) {
    const std::size_t i = static_cast<std::size_t>(pixel);
    const int32_t triangle = frame.triangle[i];
    if (triangle < 0 || static_cast<std::size_t>(triangle) >= scene_.faces.size()) {
        ++pixels_without_triangle_;
        return false;
    }
    const std::array<int32_t, 3>& face = scene_.faces[static_cast<std::size_t>(triangle)];
    BankQuery query;
    query.vertices = face;
    const float u = frame.bary_u[i];
    const float v = frame.bary_v[i];
    query.weights = {{1.0f - u - v, u, v}};
    query.view_dir = frame.direction[i];
    const float measured = frame.range_noisy[i];
    query.range = std::isfinite(measured) ? measured : frame.range_true[i];
    stats_.add(bank_->lookup(query, alpha));
    return true;
}

std::string BankModel::describeJson() const {
    const bool multi_look = bank_->version() == static_cast<int>(kBankVersionMultiLook);
    const double stored_looks_mean =
        bank_->numVerticesWithView() > 0
            ? static_cast<double>(bank_->numLooks()) /
                  static_cast<double>(bank_->numVerticesWithView())
            : 0.0;
    std::ostringstream o;
    o << "{\"model\": \"bank\", \"is_oracle\": false, \"stage\": "
      << (multi_look ? "\"M2v\"" : "\"M2\"")
      << ", \"bank_file\": " << jsonString(label_)
      << ", \"bank_sha256\": " << jsonString(bank_->sha256())
      << ", \"bank_bytes\": " << bank_->fileBytes()
      << ", \"bank_json\": " << jsonString(json_check)
      << ", \"checkpoint_sha256\": " << jsonString(checkpoint_sha256)
      << ", \"frame_step\": " << frame_step << ", \"frames_used\": " << frames_used
      << ",\n    \"vertices\": " << bank_->numVertices()
      << ", \"vertices_with_view\": " << bank_->numVerticesWithView()
      << ", \"slots\": " << bank_->numSlots() << ", \"top_classes\": " << bank_->numTop()
      << ", \"miss_alpha\": \"all ones (vacuous)\""
      << ",\n    \"points\": " << stats_.queries()
      << ", \"misses\": " << stats_.misses()
      << ", \"fallback_vertex\": " << stats_.fallbacks()
      << ", \"pixels_without_triangle\": " << pixels_without_triangle_
      << ", \"miss_rate\": " << fixedNumber(stats_.missRate(), 6)
      << ", \"fallback_vertex_rate\": " << fixedNumber(stats_.fallbackRate(), 6)
      << ", \"angle_gap_mean_deg\": " << fixedNumber(stats_.meanAngleDeg(), 4)
      << ", \"angle_gap_p90_deg\": " << fixedNumber(stats_.angleQuantileDeg(0.9), 4)
      << ", \"range_gap_mean_m\": " << fixedNumber(stats_.meanRangeGap(), 5)
      // The multi-look statistics (both bank versions report them).
      << ",\n    \"bank_version\": " << bank_->version()
      << ", \"lookup\": "
      << (multi_look ? "\"nearest stored look in view space\""
                     : "\"nearest stored direction, then nearest range\"")
      << ", \"view_distance\": \"angle_deg + 45 * abs(log2(range_a / range_b))\""
      << ", \"stored_looks_mean\": " << fixedNumber(stored_looks_mean, 4)
      << ", \"view_dist_mean\": " << fixedNumber(stats_.meanViewDistance(), 4)
      << ", \"view_dist_p90\": " << fixedNumber(stats_.viewDistanceQuantile(0.9), 4)
      << ", \"nearest_look_share\": " << fixedNumber(stats_.nearestLookShare(), 6)
      << ", \"vertices_observed\": " << stats_.observedVertices()
      << ", \"distinct_looks_mean\": " << fixedNumber(stats_.meanDistinctLooks(), 4) << "}";
    return o.str();
}

}  // namespace helix_sim
