/**
 * @file noise_pool.h
 * @brief M1p semantic input: the real network's output on real objects of the
 *        same class, moved to the simulated view.
 * @author Anonymous Authors
 * @date 2026
 *
 * A noise pool (scripts/benchmark/helix_sim_noise_pool.py, the authority on
 * the layout) holds, per ground-truth sun37 class c and range bin r ([0, 1),
 * [1, 2), [2, inf) m), looks of the real segmentation network at vertices of
 * real ScanNet scans of class c seen from that range: the T strongest classes
 * with their Dirichlet alpha and the sum of alpha over the other classes.
 *
 *   little-endian; bytes 0-3 "HXNP"; uint32 version 1; uint32 C; uint32 R;
 *   uint32 T; then per class c = 0..C-1 and bin r = 0..R-1: uint32 n;
 *   uint8 cls[n*T]; float32 alpha[n*T]; float32 resid[n]
 *
 * Lookup for one rendered pixel (PoolModel::alpha)
 *   1. no semantic point when the pixel's ground truth is ignore (as M0).
 *   2. the pixel's group: its instance, the 1 m cell of its hit point, the
 *      azimuth sector of its viewing ray (8 sectors) and its range bin. A group
 *      gets one look of (c, r): index = splitmix64 hash of (seed, group, c)
 *      modulo n(c, r). So the errors are the network's errors on that class,
 *      shared by a patch of an object seen from one direction and range, and a
 *      look from another side or range draws again (as the multi-look bank).
 *   3. a class without looks in bin r takes the nearest bin with looks
 *      (counted); none at all: alpha = 1 on every class (vacuous), a miss.
 *   4. alpha over C classes: the T stored values, resid / (C - T) on every
 *      other class.
 */
#ifndef HESFM_HELIX_SIM_NOISE_POOL_H
#define HESFM_HELIX_SIM_NOISE_POOL_H

#include "helix_sim/semantic_model.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace helix_sim {

class NoisePool {
public:
    /// Reads and checks a pool file. False with `error` filled on failure.
    bool load(const std::string& path, std::string* error = nullptr);

    int numClasses() const { return classes_; }
    int numBins() const { return bins_n_; }
    int numTop() const { return top_; }
    std::size_t count(int c, int r) const;
    /// alpha over numClasses() classes from look `k` of (c, r).
    void fillAlpha(int c, int r, std::size_t k, float* alpha) const;
    /// [0, 1) m -> 0, [1, 2) m -> 1, else 2 (the bins of the builder).
    static int rangeBin(double range_m);

    const std::string& sha256() const { return sha256_; }
    std::size_t fileBytes() const { return bytes_; }

private:
    struct Bin {
        std::vector<uint8_t> cls;
        std::vector<float> alpha;
        std::vector<float> resid;
    };
    int classes_ = 0;
    int bins_n_ = 0;
    int top_ = 0;
    std::vector<Bin> bins_;  ///< c * numBins() + r
    std::string sha256_;
    std::size_t bytes_ = 0;
};

class PoolModel : public SemanticModel {
public:
    /// `seed`: the episode seed (one draw per group and seed, the same for
    /// every method). `label` is written into the result (the pool file name).
    PoolModel(std::shared_ptr<const NoisePool> pool, uint64_t seed,
              const std::string& label = std::string());

    std::string name() const override { return "pool"; }
    bool isOracle() const override { return false; }
    int numClasses() const override { return pool_->numClasses(); }
    bool alpha(const RenderedFrame& frame, int pixel, float* alpha) override;
    std::string describeJson() const override;

    /// The look index of a group (exposed for tests).
    static uint64_t groupHash(uint64_t seed, int instance, int cx, int cy, int cz, int sector,
                              int range_bin, int cls);

    /// "match", "mismatch" or "absent": sha256 of <pool>.json against the file.
    std::string json_check = "absent";

private:
    std::shared_ptr<const NoisePool> pool_;
    uint64_t seed_;
    std::string label_;
    long long points_ = 0;
    long long ignore_ = 0;
    long long misses_ = 0;
    long long other_bin_ = 0;
    long long top1_correct_ = 0;
};

}  // namespace helix_sim

#endif  // HESFM_HELIX_SIM_NOISE_POOL_H
