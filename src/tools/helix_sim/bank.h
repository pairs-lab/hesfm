/**
 * @file bank.h
 * @brief M2 semantic input: real network evidence stored per mesh vertex.
 * @author Anonymous Authors
 * @date 2026
 *
 * An evidence bank holds, for every vertex of <scan>_vh_clean_2.ply, the
 * Dirichlet output of the real segmentation network on up to K real looks at
 * that vertex. It is written by scripts/benchmark/helix_sim_bank.py, which is
 * the authority on the layout. Two versions exist; the reader takes both and
 * tells them apart by the version field of the header:
 *
 *   version 1  the sector bank of round 1: one look per 45 deg azimuth sector
 *              (the nearest one), K = 8.
 *   version 2  the multi-look bank of round 2: up to K looks (16 by default,
 *              1..64 allowed) chosen from all frames by farthest-point
 *              sampling in view space; slot 0 is the look with the smallest
 *              range.
 *
 *   little-endian; bytes 0-3 "HXBK"; uint32 version; uint32 N (vertices);
 *   uint32 C = 37; uint32 K look slots; uint32 T = 4 top classes; then
 *   uint8  count[N]            filled slots of the vertex (they come first)
 *   int8   dir[N*K*3]          unit vector camera centre -> vertex, times 127
 *   uint16 range_mm[N*K]       camera-to-vertex distance
 *   uint8  cls[N*K*T]          the T strongest classes, descending alpha
 *   float32 alpha[N*K*T]       their Dirichlet parameters
 *   float32 resid[N*K]         sum of alpha over the other C - T classes
 *   uint32 frame[N*K]          version 2 only: index of the real colour frame
 *   file size, version 1 = 24 + N * (1 + 3K + 2K + KT + 4KT + 4K)  (= 24 + 233 N)
 *   file size, version 2 = the same + 4 K N                (= 24 + 529 N at K = 16)
 *
 * Lookup for one rendered pixel (EvidenceBank::lookup)
 *   1. vertex: the hit triangle's dominant vertex (largest barycentric
 *      weight, the lower corner on a tie). If it has no stored look, the
 *      other two vertices are tried in order of barycentric weight.
 *   2. slot, version 1: among the filled slots of that vertex, the one whose
 *      stored direction has the largest dot product with the current viewing
 *      direction (camera centre to hit point). Dot products closer than
 *      kBankDotTie are a tie, resolved by the smaller |stored range - current
 *      range|, then by the lower slot.
 *      slot, version 2: the filled slot with the smallest view distance to
 *      the current look (bankViewDistance: the angle between the two view
 *      directions in degrees + 45 * |log2(stored range / current range)|),
 *      the lower slot on a tie. The bank builder selects the looks with the
 *      same distance.
 *   3. alpha over C classes: the T stored values, and resid / (C - T) on
 *      every other class. S and the vacuity C / S are those of the network.
 *   4. no vertex of the triangle has a look: alpha = 1 on every class
 *      (vacuous, S = C) and the pixel is counted as a bank miss.
 *
 * The model never reads a ground-truth label.
 */

#ifndef HESFM_HELIX_SIM_BANK_H
#define HESFM_HELIX_SIM_BANK_H

#include "helix_sim/semantic_model.h"

#include <Eigen/Core>

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace helix_sim {

constexpr uint32_t kBankVersion = 1;           ///< the sector bank (round 1)
constexpr uint32_t kBankVersionMultiLook = 2;  ///< the multi-look bank (round 2)
constexpr uint32_t kBankSlots = 8;             ///< K of a version-1 bank
constexpr uint32_t kBankLooks = 16;            ///< default K of a version-2 bank
constexpr uint32_t kBankLooksMax = 64;         ///< largest K of a version-2 bank
constexpr uint32_t kBankTop = 4;
constexpr std::size_t kBankHeaderBytes = 24;
/// Two stored directions whose dot products with the viewing direction differ
/// by at most this are a tie (the directions are stored as int8). Version 1.
constexpr double kBankDotTie = 1e-6;
/// View space of the multi-look bank: one octave of range counts like this
/// many degrees of direction; a range below kBankViewMinRange counts as that.
constexpr double kBankViewRangeWeightDeg = 45.0;
constexpr double kBankViewMinRange = 1e-3;

/// Lower-case hex SHA-256 of a byte buffer.
std::string sha256Hex(const uint8_t* data, std::size_t size);

/// Exact size in bytes of a bank file.
std::size_t bankFileSize(std::size_t num_vertices, uint32_t slots = kBankSlots,
                         uint32_t top = kBankTop, uint32_t version = kBankVersion);

/// View distance between two looks at one surface point: the angle between
/// the unit view directions [deg] + kBankViewRangeWeightDeg * |log2(range_a /
/// range_b)|. Same formula as view_distance() of helix_sim_bank.py.
double bankViewDistance(const Eigen::Vector3d& dir_a, double range_a,
                        const Eigen::Vector3d& dir_b, double range_b);

/// One pixel to look up.
struct BankQuery {
    std::array<int32_t, 3> vertices{{-1, -1, -1}};  ///< the hit triangle
    std::array<float, 3> weights{{0.f, 0.f, 0.f}};  ///< barycentric weights, same order
    Eigen::Vector3f view_dir = Eigen::Vector3f::UnitX();  ///< camera centre -> hit point
    float range = 0.f;                              ///< [m] camera centre to hit point
};

/// What a lookup used.
struct BankSample {
    bool found = false;       ///< false = bank miss (vacuous alpha)
    int32_t vertex = -1;      ///< vertex whose look was used
    int vertex_rank = -1;     ///< 0 = dominant vertex, 1 or 2 = fallback
    int slot = -1;
    double angle_deg = 0.0;   ///< between the stored and the current direction
    double range_gap_m = 0.0; ///< |stored range - current range|
    double view_dist = 0.0;   ///< bankViewDistance(stored look, current look)
    bool nearest_look = false;  ///< the slot is the vertex's nearest-range look
};

class EvidenceBank {
public:
    /// Load and validate a bank of either version. `expected_vertices` is the
    /// vertex count of the loaded mesh (0 = do not check). Returns false and
    /// fills `error` on a bad magic, version, N, C, K, T or file size.
    bool load(const std::string& path, std::size_t expected_vertices, std::string* error = nullptr);

    int version() const { return static_cast<int>(version_); }
    std::size_t numVertices() const { return num_vertices_; }
    int numClasses() const { return static_cast<int>(num_classes_); }
    int numSlots() const { return static_cast<int>(num_slots_); }
    int numTop() const { return static_cast<int>(num_top_); }
    const std::string& sha256() const { return sha256_; }
    std::size_t fileBytes() const { return file_bytes_; }
    std::size_t numVerticesWithView() const { return num_with_view_; }
    /// Stored looks of the whole bank (the sum of count).
    std::size_t numLooks() const { return num_looks_; }

    int count(int32_t vertex) const;
    /// Stored unit direction of a slot (the int8 vector, normalised).
    Eigen::Vector3d direction(int32_t vertex, int slot) const;
    double rangeMetres(int32_t vertex, int slot) const;
    /// Total Dirichlet strength S of a stored view.
    double strength(int32_t vertex, int slot) const;
    /// Index of the real colour frame a look comes from; -1 for a version-1
    /// bank, which does not store it.
    long long frameIndex(int32_t vertex, int slot) const;
    /// The filled slot with the smallest stored range (the lower slot on a
    /// tie); -1 for a vertex without a look.
    int nearestSlot(int32_t vertex) const;

    /// alpha over numClasses() classes of one stored view.
    void reconstruct(int32_t vertex, int slot, float* alpha) const;

    /// The lookup rule of the file header. `alpha` receives numClasses()
    /// values (all 1 on a miss).
    BankSample lookup(const BankQuery& query, float* alpha) const;

private:
    uint32_t version_ = kBankVersion;
    uint32_t num_vertices_ = 0;
    uint32_t num_classes_ = 0;
    uint32_t num_slots_ = 0;
    uint32_t num_top_ = 0;
    std::size_t file_bytes_ = 0;
    std::size_t num_with_view_ = 0;
    std::size_t num_looks_ = 0;
    std::string sha256_;
    std::vector<uint8_t> count_;
    std::vector<int8_t> dir_;
    std::vector<uint16_t> range_mm_;
    std::vector<uint8_t> cls_;
    std::vector<float> alpha_;
    std::vector<float> resid_;
    std::vector<uint32_t> frame_;       ///< version 2 only
    std::vector<uint8_t> nearest_slot_;  ///< per vertex, see nearestSlot()
};

/// Counters of the lookups of one episode.
class BankStats {
public:
    void add(const BankSample& sample);

    long long queries() const { return queries_; }
    long long misses() const { return misses_; }
    long long fallbacks() const { return fallbacks_; }
    double missRate() const;      ///< misses / queries
    double fallbackRate() const;  ///< lookups answered by a non-dominant vertex / queries
    double meanAngleDeg() const;  ///< over the lookups that found a view
    /// Quantile of the angular gap over the lookups that found a view, from a
    /// 0.1 degree histogram (linear inside the bin).
    double angleQuantileDeg(double q) const;
    double meanRangeGap() const;  ///< [m] over the lookups that found a view

    /// Mean view distance between the stored look used and the current look,
    /// over the lookups that found one.
    double meanViewDistance() const;
    /// Quantile of that view distance, from a 0.1 histogram (linear inside
    /// the bin; distances of kViewBins / 10 and more share the last bin).
    double viewDistanceQuantile(double q) const;
    /// Share of the lookups that found a look whose look is the vertex's
    /// nearest-range one.
    double nearestLookShare() const;
    /// Vertices whose stored looks answered at least one lookup.
    long long observedVertices() const;
    /// Mean number of distinct stored looks used per observed vertex.
    double meanDistinctLooks() const;

private:
    static constexpr int kBins = 1800;      ///< 0.1 degree
    static constexpr int kViewBins = 9000;  ///< 0.1 of a view distance
    long long queries_ = 0;
    long long misses_ = 0;
    long long fallbacks_ = 0;
    long long found_ = 0;
    long long nearest_ = 0;
    double angle_sum_ = 0.0;
    double range_gap_sum_ = 0.0;
    double view_dist_sum_ = 0.0;
    std::vector<long long> histogram_ = std::vector<long long>(kBins, 0);
    std::vector<long long> view_histogram_ = std::vector<long long>(kViewBins, 0);
    /// Bit s of entry v: slot s of vertex v answered a lookup (grows on demand).
    std::vector<uint64_t> used_slots_;
};

/// M2: the bank behind the semantic input interface.
class BankModel : public SemanticModel {
public:
    /// `scene` gives the triangles of the rendered mesh and must outlive the
    /// model. `label` is written into the result (the bank's file name).
    BankModel(std::shared_ptr<const EvidenceBank> bank, const Scene& scene,
              const std::string& label = std::string());

    std::string name() const override { return "bank"; }
    bool isOracle() const override { return false; }
    int numClasses() const override { return bank_->numClasses(); }
    bool alpha(const RenderedFrame& frame, int pixel, float* alpha) override;
    std::string describeJson() const override;

    const BankStats& stats() const { return stats_; }
    const EvidenceBank& bank() const { return *bank_; }

    /// Provenance copied from <bank>.json by the factory (optional).
    std::string checkpoint_sha256;
    int frame_step = -1;
    int frames_used = -1;
    /// "match", "mismatch" or "absent": bank_sha256 of <bank>.json against the file.
    std::string json_check = "absent";

private:
    std::shared_ptr<const EvidenceBank> bank_;
    const Scene& scene_;
    std::string label_;
    BankStats stats_;
    long long pixels_without_triangle_ = 0;
};

}  // namespace helix_sim

#endif  // HESFM_HELIX_SIM_BANK_H
