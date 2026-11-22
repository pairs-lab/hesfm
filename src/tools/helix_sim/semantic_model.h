/**
 * @file semantic_model.h
 * @brief Semantic input models of the HELIX teleport simulator.
 * @author Anonymous Authors
 * @date 2026
 *
 * A semantic input model turns one rendered pixel into the Dirichlet
 * concentration alpha over the C = 37 sun37 classes that the HESFM mapper
 * consumes, or says "no semantic point" for that pixel.
 *
 * Models
 *   M0 "oracle"  all evidence on the ground-truth class with a fixed vacuity
 *                kappa: S = C / kappa, alpha_gt = 1 + (S - C), every other
 *                alpha = 1. A pixel whose ground truth is ignore (255) gives
 *                NO semantic point; its depth still counts for coverage. M0
 *                is a ceiling, never a headline number.
 *   M2 "bank"    real network evidence moved to the simulated view: the
 *                output of the segmentation network on real frames, stored
 *                per mesh vertex and looked up by nearest stored viewing
 *                direction (helix_sim/bank.h). The headline input. It never
 *                reads a ground-truth label; a pixel with no stored view
 *                gets a vacuous alpha (all ones).
 *   M2v "bank"   the same model on a multi-look bank (bank format version 2,
 *                up to 16 real looks per vertex from all frames): a simulated
 *                look gets the stored look nearest in view space (angle
 *                between the view directions [deg] + 45 per octave of range
 *                ratio), so a second look from another side or range brings
 *                new evidence. The version is read from the bank header; no
 *                option selects it. The result's semantic_model block names
 *                the stage ("M2" or "M2v") and the looks used.
 *
 * A frame for the mapper (MapperFrame) holds only the pixels that have both a
 * valid noisy depth return and a semantic point. Its layout is the .hbf frame
 * of scripts/benchmark/frame_format.py, so the same frame can be mapped
 * in-process or written to disk for the stock hesfm_benchmark.
 */

#ifndef HESFM_HELIX_SIM_SEMANTIC_MODEL_H
#define HESFM_HELIX_SIM_SEMANTIC_MODEL_H

#include "helix_sim/camera.h"
#include "helix_sim/scene.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace helix_sim {

// =============================================================================
// Model interface
// =============================================================================

class SemanticModel {
public:
    virtual ~SemanticModel() = default;

    /// Short model name written into every result ("oracle", "bank").
    virtual std::string name() const = 0;

    /// True when the model reads ground-truth labels (results are a ceiling).
    virtual bool isOracle() const = 0;

    virtual int numClasses() const { return kNumSun37; }

    /// Called once per rendered frame, before the per-pixel queries.
    virtual void beginFrame(const RenderedFrame& frame) { (void)frame; }

    /// Dirichlet alpha of one pixel. `alpha` receives numClasses() values, all
    /// >= 1. Returns false when the pixel gives no semantic point; `alpha` is
    /// then undefined.
    virtual bool alpha(const RenderedFrame& frame, int pixel, float* alpha) = 0;

    /// Model parameters and counters as one JSON object (deterministic).
    virtual std::string describeJson() const = 0;
};

/// M0: oracle labels with a fixed vacuity.
class OracleModel : public SemanticModel {
public:
    explicit OracleModel(double vacuity = 0.1);

    std::string name() const override { return "oracle"; }
    bool isOracle() const override { return true; }
    bool alpha(const RenderedFrame& frame, int pixel, float* alpha) override;
    std::string describeJson() const override;

    double vacuity() const { return vacuity_; }
    /// alpha of the ground-truth class: 1 + C / kappa - C.
    float peakAlpha() const { return peak_alpha_; }

private:
    double vacuity_;
    float peak_alpha_;
    long long num_points_ = 0;
    long long num_ignore_ = 0;
};

struct SemanticModelConfig {
    std::string model = "oracle";  ///< "oracle" (M0), "bank" (M2, M2v) or "pool" (M1p)
    double oracle_vacuity = 0.1;
    std::string bank_path;         ///< <scan>.bank of either version, model "bank" only
    std::string pool_path;         ///< noise pool (noise_pool.h), model "pool" only
    uint64_t pool_seed = 0;        ///< the episode seed, model "pool" only
};

/// Model factory. Returns nullptr and fills `error` for an unknown model or
/// a bank that cannot be used. `scene` is the rendered mesh; the "bank"
/// model needs it (triangles, vertex count) and it must outlive the model.
std::unique_ptr<SemanticModel> makeSemanticModel(const SemanticModelConfig& config,
                                                 std::string* error = nullptr,
                                                 const Scene* scene = nullptr);

// =============================================================================
// Mapper frame (same layout as a .hbf frame)
// =============================================================================

struct MapperFrame {
    uint32_t index = 0;        ///< frame counter of the episode
    double timestamp = 0.0;    ///< simulated time [s]
    int num_classes = kNumSun37;
    std::array<float, 3> origin{{0.f, 0.f, 0.f}};  ///< sensor centre, world
    std::vector<float> xyz;    ///< n * 3, measured points, world
    std::vector<float> alpha;  ///< n * num_classes
    std::vector<uint8_t> gt;   ///< n, sun37 ground truth of the pixel
    std::vector<uint8_t> rgb;  ///< n * 3, mesh vertex colour (0 if unknown)
    std::vector<int32_t> pixel;  ///< n, source pixel (not written to .hbf)

    uint32_t numPoints() const { return static_cast<uint32_t>(gt.size()); }
};

struct FrameBuildStats {
    int returns = 0;          ///< pixels with a valid noisy depth return
    int semantic_points = 0;  ///< returns that also got a semantic point
    int no_semantic = 0;      ///< returns the model rejected (ignore ground truth, bank miss)
};

/// Build the mapper frame of one rendered frame: every RETURN pixel that the
/// model gives a semantic point, in ascending pixel order. `scene` is only
/// used for the colours and may be nullptr.
void buildMapperFrame(const RenderedFrame& frame, SemanticModel& model, const Scene* scene,
                      uint32_t index, double timestamp, MapperFrame& out,
                      FrameBuildStats* stats = nullptr);

/// Write one frame as .hbf (scripts/benchmark/frame_format.py layout).
bool writeHbf(const std::string& path, const MapperFrame& frame, std::string* error = nullptr);

/// Read a .hbf frame back (used by the tests and by dump-hbf verification).
bool readHbf(const std::string& path, MapperFrame& frame, std::string* error = nullptr);

}  // namespace helix_sim

#endif  // HESFM_HELIX_SIM_SEMANTIC_MODEL_H
