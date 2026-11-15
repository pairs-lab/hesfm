/**
 * @file helix_frame_counter.h
 * @brief Per-cell frame count of a SemanticMap: the input of the HELIX
 *        repeat discount (HelixCell::num_obs).
 * @author Anonymous Authors
 * @date 2026
 *
 * HelixCell::num_obs (helix_utility.h) is the number of FRAMES that updated a
 * map cell. The mapper's own CellState::observation_count cannot be used for
 * it: SemanticMap::update() increments that counter once per primitive whose
 * kernel reaches the cell, i.e. several times per frame.
 *
 * HelixFrameCounter counts frames the way the offline simulator does
 * (src/tools/helix_sim/mapper_adapter.cpp): after the one SemanticMap::update()
 * of a frame, every cell that update touched (SemanticMap::popDirtyViews())
 * gets one more frame, saturating at 65535. popDirtyViews() only copies the
 * touched cells and clears the map's dirty set, which nothing else reads, so
 * counting does not change the map.
 *
 * A cell is keyed by its index on the map lattice (the key of the map's own
 * cell table), recovered from the cell centre. As in the simulator, a count
 * outlives its cell when SemanticMap prunes the cell (max_cells), so the
 * table holds at most one entry per cell the map ever touched.
 */

#ifndef HESFM_HELIX_FRAME_COUNTER_H
#define HESFM_HELIX_FRAME_COUNTER_H

#include "hesfm/semantic_map.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

namespace hesfm {

/**
 * @brief Frames that updated each cell of one SemanticMap.
 *
 * Usage, once per processed frame:
 *   pipeline.process(points, origin);
 *   counter.addFrame(pipeline.getMap().popDirtyViews());
 * and at publish time counter.frames(view) for every SemanticMap::CellView.
 */
class HelixFrameCounter {
public:
    HelixFrameCounter() : HelixFrameCounter(MapConfig()) {}

    /// Counter for the cells of a map with configuration @p config (only the
    /// origin and the resolution of its lattice are used).
    explicit HelixFrameCounter(const MapConfig& config)
        : origin_x_(config.origin_x),
          origin_y_(config.origin_y),
          origin_z_(config.origin_z),
          resolution_(config.resolution) {}

    /// One more frame for every cell in @p touched: the cells that the
    /// SemanticMap::update() of one frame touched, as popDirtyViews() returns
    /// them (each cell at most once).
    void addFrame(const std::vector<SemanticMap::CellView>& touched) {
        for (const SemanticMap::CellView& cell : touched) {
            uint16_t& frames = counts_[keyOf(cell)];
            if (frames < std::numeric_limits<uint16_t>::max()) {
                ++frames;
            }
        }
    }

    /// Frames that updated @p cell; 0 when none was counted.
    uint16_t frames(const SemanticMap::CellView& cell) const {
        const auto it = counts_.find(keyOf(cell));
        return it == counts_.end() ? static_cast<uint16_t>(0) : it->second;
    }

    /// frames() of every cell of @p cells, in the same order.
    std::vector<uint16_t> frames(const std::vector<SemanticMap::CellView>& cells) const {
        std::vector<uint16_t> out;
        out.reserve(cells.size());
        for (const SemanticMap::CellView& cell : cells) {
            out.push_back(frames(cell));
        }
        return out;
    }

    /// Forget every count; call it when the map is reset.
    void clear() { counts_.clear(); }

    /// Number of cells with a count.
    std::size_t size() const { return counts_.size(); }

private:
    /// voxelKey() of the cell's lattice index. A CellView carries the cell
    /// centre as float; the centre lies half a voxel inside its cell, so the
    /// float rounding cannot move it into a neighbour.
    std::size_t keyOf(const SemanticMap::CellView& cell) const {
        return voxelKey(indexOf(cell.x, origin_x_), indexOf(cell.y, origin_y_),
                        indexOf(cell.z, origin_z_));
    }

    int indexOf(float coordinate, double origin) const {
        return static_cast<int>(
            std::floor((static_cast<double>(coordinate) - origin) / resolution_));
    }

    double origin_x_;
    double origin_y_;
    double origin_z_;
    double resolution_;
    std::unordered_map<std::size_t, uint16_t> counts_;
};

}  // namespace hesfm

#endif  // HESFM_HELIX_FRAME_COUNTER_H
