/**
 * @file helix_voxel_blocks.h
 * @brief Keys of voxels, and their values in cubes of 2^Bits voxels per edge.
 * @author Anonymous Authors
 * @date 2026
 *
 * A map writes tens of thousands of neighbouring voxels per frame. In cubes
 * they lie next to each other, where a hash map would spread them over the
 * memory. A cube is found through a table over the bounding box of all cubes,
 * and through a hash map when it lies too far away for this table.
 */

#ifndef HESFM_HELIX_VOXEL_BLOCKS_H
#define HESFM_HELIX_VOXEL_BLOCKS_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace hesfm {

// =============================================================================
// Voxel keys
// =============================================================================

/// Integer voxel index triple. Ordered lexicographically by (x, y, z).
struct HelixVoxelKey {
    int x = 0, y = 0, z = 0;

    bool operator==(const HelixVoxelKey& o) const {
        return x == o.x && y == o.y && z == o.z;
    }
    bool operator!=(const HelixVoxelKey& o) const { return !(*this == o); }
    bool operator<(const HelixVoxelKey& o) const {
        if (x != o.x) return x < o.x;
        if (y != o.y) return y < o.y;
        return z < o.z;
    }
};

struct HelixVoxelKeyHash {
    size_t operator()(const HelixVoxelKey& k) const {
        size_t h = std::hash<int>()(k.x);
        h ^= std::hash<int>()(k.y) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<int>()(k.z) + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};

// =============================================================================
// Storage
// =============================================================================

template <typename T, int Bits = 4>
class HelixVoxelBlocks {
public:
    static constexpr int kBits = Bits;
    static constexpr int kEdge = 1 << kBits;
    static constexpr std::size_t kVolume = std::size_t{1} << (3 * kBits);

    /// A voxel that nobody has written holds @p empty.
    explicit HelixVoxelBlocks(const T& empty = T()) : empty_(empty) {}
    HelixVoxelBlocks(const HelixVoxelBlocks&) = default;
    HelixVoxelBlocks& operator=(const HelixVoxelBlocks&) = default;
    HelixVoxelBlocks(HelixVoxelBlocks&& other) : HelixVoxelBlocks(other.empty_) { swap(other); }
    HelixVoxelBlocks& operator=(HelixVoxelBlocks&& other) {
        HelixVoxelBlocks taken(std::move(other));  // leaves the other one empty
        swap(taken);
        return *this;
    }

    void swap(HelixVoxelBlocks& other) {
        std::swap(empty_, other.empty_);
        values_.swap(other.values_);
        corners_.swap(other.corners_);
        table_.swap(other.table_);
        std::swap(low_, other.low_);
        std::swap(size_, other.size_);
        far_.swap(other.far_);
    }

    void clear() {
        values_.clear();
        corners_.clear();
        table_.clear();
        far_.clear();
        std::fill(size_, size_ + 3, 0);
    }

    /// Voxel with the smallest coordinates of every cube.
    const std::vector<HelixVoxelKey>& corners() const { return corners_; }
    /// The values of cube @p index, z runs fastest, then y, then x.
    const T* cube(std::size_t index) const { return values_.data() + index * kVolume; }

    /// nullptr when no cube holds this voxel.
    const T* find(const HelixVoxelKey& key) const {
        const int32_t block = blockOf(key.x >> kBits, key.y >> kBits, key.z >> kBits);
        return block < 0 ? nullptr : cube(static_cast<std::size_t>(block)) + offsetOf(key);
    }

    /// The value of a voxel, with its cube if this is new. Valid until the next new cube.
    T& at(const HelixVoxelKey& key) {
        return cubeAt(key.x >> kBits, key.y >> kBits, key.z >> kBits)[offsetOf(key)];
    }

    /// Cube (bx, by, bz), a new one if there was none. Valid until the next new one.
    T* cubeAt(int bx, int by, int bz) {
        int32_t block = blockOf(bx, by, bz);
        if (block < 0) {
            block = static_cast<int32_t>(corners_.size());
            HelixVoxelKey corner;
            corner.x = bx * kEdge;
            corner.y = by * kEdge;
            corner.z = bz * kEdge;
            corners_.push_back(corner);
            values_.resize(values_.size() + kVolume, empty_);
            enter(bx, by, bz, block);
        }
        return values_.data() + static_cast<std::size_t>(block) * kVolume;
    }

    static std::size_t offsetOf(const HelixVoxelKey& key) {
        constexpr int kMask = kEdge - 1;
        return (static_cast<std::size_t>(key.x & kMask) << (2 * kBits)) |
               (static_cast<std::size_t>(key.y & kMask) << kBits) | static_cast<std::size_t>(key.z & kMask);
    }

private:
    static constexpr long long kMostTable = 1LL << 22;

    int32_t blockOf(int bx, int by, int bz) const {
        const long long x = static_cast<long long>(bx) - low_[0];
        const long long y = static_cast<long long>(by) - low_[1];
        const long long z = static_cast<long long>(bz) - low_[2];
        if (x >= 0 && y >= 0 && z >= 0 && x < size_[0] && y < size_[1] && z < size_[2]) {
            const int32_t block = table_[static_cast<std::size_t>((x * size_[1] + y) * size_[2] + z)];
            if (block >= 0) {
                return block;
            }
        }
        if (far_.empty()) {
            return -1;
        }
        HelixVoxelKey key;
        key.x = bx;
        key.y = by;
        key.z = bz;
        const auto it = far_.find(key);
        return it == far_.end() ? -1 : it->second;
    }

    void enter(int bx, int by, int bz, int32_t block) {
        const long long at[3] = {bx, by, bz};
        long long low[3], size[3];
        long long all = 1;
        bool inside = true;
        for (int a = 0; a < 3; ++a) {
            const bool in = size_[a] > 0 && at[a] >= low_[a] && at[a] < low_[a] + size_[a];
            inside = inside && in;
            // Room to spare: a table that grows by one cube at a time is copied often.
            const long long first = size_[a] > 0 ? std::min(low_[a], at[a] - (at[a] < low_[a] ? 4 : 0)) : at[a] - 1;
            const long long last = size_[a] > 0 ? std::max(low_[a] + size_[a] - 1, at[a] + (at[a] >= low_[a] + size_[a] ? 4 : 0))
                                                : at[a] + 1;
            low[a] = first;
            size[a] = last - first + 1;
            all = all > kMostTable ? all : all * std::min(size[a], kMostTable + 1);
        }
        if (!inside && all > kMostTable) {
            HelixVoxelKey key;
            key.x = bx;
            key.y = by;
            key.z = bz;
            far_.emplace(key, block);
            return;
        }
        if (!inside) {
            std::vector<int32_t> table(static_cast<std::size_t>(size[0] * size[1] * size[2]), -1);
            for (long long x = 0; x < size_[0]; ++x) {
                for (long long y = 0; y < size_[1]; ++y) {
                    const auto from = table_.begin() + static_cast<std::ptrdiff_t>((x * size_[1] + y) * size_[2]);
                    std::copy(from, from + static_cast<std::ptrdiff_t>(size_[2]),
                              table.begin() + static_cast<std::ptrdiff_t>(((x + low_[0] - low[0]) * size[1] + y + low_[1] - low[1]) *
                                                                              size[2] + low_[2] - low[2]));
                }
            }
            table_.swap(table);
            std::copy(low, low + 3, low_);
            std::copy(size, size + 3, size_);
        }
        table_[static_cast<std::size_t>(((at[0] - low_[0]) * size_[1] + at[1] - low_[1]) * size_[2] + at[2] - low_[2])] = block;
    }

    T empty_;
    std::vector<T> values_;
    std::vector<HelixVoxelKey> corners_;
    std::vector<int32_t> table_;  ///< cube of every place in the box, -1: none
    long long low_[3] = {0, 0, 0};
    long long size_[3] = {0, 0, 0};
    std::unordered_map<HelixVoxelKey, int32_t, HelixVoxelKeyHash> far_;
};

}  // namespace hesfm

#endif  // HESFM_HELIX_VOXEL_BLOCKS_H
