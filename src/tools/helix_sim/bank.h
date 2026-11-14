/**
 * @file bank.h
 * @brief M2 semantic input: real network evidence stored per mesh vertex.
 * @author Anonymous Authors
 * @date 2026
 *
 * An evidence bank holds, for every vertex of <scan>_vh_clean_2.ply, the
 * Dirichlet output of the real segmentation network on up to K real views of
 * that vertex. It is written by scripts/benchmark/helix_sim_bank.py, which is
 * the authority on the layout:
 *
 *   little-endian; bytes 0-3 "HXBK"; uint32 version = 1; uint32 N (vertices);
 *   uint32 C = 37; uint32 K = 8 view slots; uint32 T = 4 top classes; then
 *   uint8  count[N]            filled slots of the vertex (they come first)
 *   int8   dir[N*K*3]          unit vector camera centre -> vertex, times 127
 *   uint16 range_mm[N*K]       camera-to-vertex distance
 *   uint8  cls[N*K*T]          the T strongest classes, descending alpha
 *   float32 alpha[N*K*T]       their Dirichlet parameters
 *   float32 resid[N*K]         sum of alpha over the other C - T classes
 *   file size = 24 + N * (1 + 3K + 2K + KT + 4KT + 4K)  (= 24 + 233 N)
 *
 * Lookup for one rendered pixel (EvidenceBank::lookup)
 *   1. vertex: the hit triangle's dominant vertex (largest barycentric
 *      weight, the lower corner on a tie). If it has no stored view, the
 *      other two vertices are tried in order of barycentric weight.
 *   2. slot: among the filled slots of that vertex, the one whose stored
 *      direction has the largest dot product with the current viewing
 *      direction (camera centre to hit point). Dot products closer than
 *      kBankDotTie are a tie, resolved by the smaller |stored range - current
 *      range|, then by the lower slot.
 *   3. alpha over C classes: the T stored values, and resid / (C - T) on
 *      every other class. S and the vacuity C / S are those of the network.
 *   4. no vertex of the triangle has a view: alpha = 1 on every class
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

constexpr uint32_t kBankVersion = 1;
constexpr uint32_t kBankSlots = 8;
constexpr uint32_t kBankTop = 4;
constexpr std::size_t kBankHeaderBytes = 24;
/// Two stored directions whose dot products with the viewing direction differ
/// by at most this are a tie (the directions are stored as int8).
constexpr double kBankDotTie = 1e-6;

/// Lower-case hex SHA-256 of a byte buffer.
std::string sha256Hex(const uint8_t* data, std::size_t size);

/// Exact size in bytes of a version-1 bank.
std::size_t bankFileSize(std::size_t num_vertices, uint32_t slots = kBankSlots,
                         uint32_t top = kBankTop);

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
    int32_t vertex = -1;      ///< vertex whose view was used
    int vertex_rank = -1;     ///< 0 = dominant vertex, 1 or 2 = fallback
    int slot = -1;
    double angle_deg = 0.0;   ///< between the stored and the current direction
    double range_gap_m = 0.0; ///< |stored range - current range|
};

class EvidenceBank {
public:
    /// Load and validate a bank. `expected_vertices` is the vertex count of
    /// the loaded mesh (0 = do not check). Returns false and fills `error`
    /// on a bad magic, version, N, C, K, T or file size.
    bool load(const std::string& path, std::size_t expected_vertices, std::string* error = nullptr);

    std::size_t numVertices() const { return num_vertices_; }
    int numClasses() const { return static_cast<int>(num_classes_); }
    int numSlots() const { return static_cast<int>(num_slots_); }
    int numTop() const { return static_cast<int>(num_top_); }
    const std::string& sha256() const { return sha256_; }
    std::size_t fileBytes() const { return file_bytes_; }
    std::size_t numVerticesWithView() const { return num_with_view_; }

    int count(int32_t vertex) const;
    /// Stored unit direction of a slot (the int8 vector, normalised).
    Eigen::Vector3d direction(int32_t vertex, int slot) const;
    double rangeMetres(int32_t vertex, int slot) const;
    /// Total Dirichlet strength S of a stored view.
    double strength(int32_t vertex, int slot) const;

    /// alpha over numClasses() classes of one stored view.
    void reconstruct(int32_t vertex, int slot, float* alpha) const;

    /// The lookup rule of the file header. `alpha` receives numClasses()
    /// values (all 1 on a miss).
    BankSample lookup(const BankQuery& query, float* alpha) const;

private:
    uint32_t num_vertices_ = 0;
    uint32_t num_classes_ = 0;
    uint32_t num_slots_ = 0;
    uint32_t num_top_ = 0;
    std::size_t file_bytes_ = 0;
    std::size_t num_with_view_ = 0;
    std::string sha256_;
    std::vector<uint8_t> count_;
    std::vector<int8_t> dir_;
    std::vector<uint16_t> range_mm_;
    std::vector<uint8_t> cls_;
    std::vector<float> alpha_;
    std::vector<float> resid_;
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

private:
    static constexpr int kBins = 1800;  ///< 0.1 degree
    long long queries_ = 0;
    long long misses_ = 0;
    long long fallbacks_ = 0;
    long long found_ = 0;
    double angle_sum_ = 0.0;
    double range_gap_sum_ = 0.0;
    std::vector<long long> histogram_ = std::vector<long long>(kBins, 0);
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
