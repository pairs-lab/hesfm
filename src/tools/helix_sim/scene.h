/**
 * @file scene.h
 * @brief ScanNet scene loader for the HELIX teleport simulator.
 * @author Anonymous Authors
 * @date 2026
 *
 * A Scene is the labelled ground-truth mesh of one ScanNet scan in the
 * axis-aligned, gravity-up frame (axisAlignment of <scan>.txt applied). The
 * whole simulator works in that frame.
 *
 * Files read from <scannet_root>/scans/<scan>/:
 *   <scan>_vh_clean_2.ply              geometry + vertex colours
 *   <scan>_vh_clean_2.labels.ply       per-vertex nyu40 id (only some scans)
 *   <scan>.aggregation.json            segGroups: objectId, raw label, segments
 *   <scan>_vh_clean_2.0.010000.segs.json  segIndices: one segment id per vertex
 *   <scan>.txt                         axisAlignment
 * and <scannet_root>/scannetv2-labels.combined.tsv (raw_category -> nyu40id).
 *
 * Label bridge, identical to scripts/benchmark/scannet_precompute.py:
 *   sun37 = nyu40 - 1 for nyu40 in 1..37, else 255 (ignore).
 */

#ifndef HESFM_HELIX_SIM_SCENE_H
#define HESFM_HELIX_SIM_SCENE_H

#include <Eigen/Core>

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace helix_sim {

// =============================================================================
// Label space
// =============================================================================

constexpr int kNumSun37 = 37;
constexpr uint8_t kIgnoreLabel = 255;

/// nyu40 id -> sun37 id (255 = ignore). Same rule as scannet_precompute.py.
inline uint8_t nyu40ToSun37(int nyu40) {
    return (nyu40 >= 1 && nyu40 <= kNumSun37) ? static_cast<uint8_t>(nyu40 - 1) : kIgnoreLabel;
}

/// Name of a sun37 class, "ignore" for 255 and anything out of range.
const char* sun37Name(int sun37);

/// The 19 scored protocol classes (ScanNet-20 minus otherfurniture), sun37 ids.
const std::vector<int>& protocolClasses();

// =============================================================================
// PLY
// =============================================================================

/// Triangle mesh as stored in a binary little-endian PLY file.
struct PlyMesh {
    std::vector<Eigen::Vector3f> positions;
    std::vector<std::array<uint8_t, 3>> colors;  ///< empty if the file has none
    std::vector<uint16_t> labels;                ///< empty if no `label` property
    std::vector<std::array<int32_t, 3>> faces;
};

/// Read a binary little-endian PLY with a `vertex` element (x y z, optional
/// red green blue, optional label) and a triangle `face` element.
bool readPly(const std::string& path, PlyMesh& mesh, std::string* error = nullptr);

// =============================================================================
// Scene
// =============================================================================

enum class LabelSource {
    AUTO,        ///< labels.ply when it exists, else rebuilt
    LABELS_PLY,  ///< <scan>_vh_clean_2.labels.ply (error if missing)
    REBUILT,     ///< aggregation.json + segs.json + tsv
};

/// One annotated object (segGroup) of the scan.
struct SceneInstance {
    int object_id = -1;
    std::string raw_label;       ///< ScanNet raw category, e.g. "office chair"
    int nyu40 = 0;               ///< 0 if the raw label is not in the tsv
    uint8_t sun37 = kIgnoreLabel;
    int num_vertices = 0;
    Eigen::Vector3f centroid = Eigen::Vector3f::Zero();  ///< mean of its vertices
    Eigen::Vector3f bbox_min = Eigen::Vector3f::Zero();
    Eigen::Vector3f bbox_max = Eigen::Vector3f::Zero();
};

struct Scene {
    std::string name;

    /// Geometry in the axis-aligned (gravity-up) frame.
    std::vector<Eigen::Vector3f> vertices;
    std::vector<std::array<uint8_t, 3>> colors;
    std::vector<std::array<int32_t, 3>> faces;

    /// Per-vertex annotation.
    std::vector<uint16_t> vertex_nyu40;    ///< 0 = unannotated
    std::vector<uint8_t> vertex_sun37;     ///< 255 = ignore
    std::vector<int32_t> vertex_instance;  ///< segGroup objectId, -1 if none

    /// Annotated objects sorted by object_id.
    std::vector<SceneInstance> instances;

    /// axisAlignment of <scan>.txt (identity if not applied).
    Eigen::Matrix4d axis_alignment = Eigen::Matrix4d::Identity();

    Eigen::Vector3f bbox_min = Eigen::Vector3f::Zero();
    Eigen::Vector3f bbox_max = Eigen::Vector3f::Zero();

    /// Where vertex_nyu40 came from (LABELS_PLY or REBUILT, never AUTO).
    LabelSource label_source = LabelSource::REBUILT;

    /// Fraction of vertices where the rebuilt nyu40 label equals labels.ply;
    /// -1 when labels.ply does not exist for this scan.
    double rebuilt_vs_labels_ply = -1.0;

    /// Loader diagnostics.
    int num_unknown_raw_labels = 0;   ///< segGroups whose label is not in the tsv
    int num_duplicate_segments = 0;   ///< segments listed by more than one segGroup

    std::size_t numVertices() const { return vertices.size(); }
    std::size_t numFaces() const { return faces.size(); }

    /// Recompute bbox_min / bbox_max from the vertices.
    void computeBounds();

    /// Instance record for an objectId, nullptr if absent.
    const SceneInstance* findInstance(int object_id) const;
};

struct SceneLoadOptions {
    std::string scannet_root;  ///< directory holding scans/ and the tsv
    std::string scan;          ///< e.g. "scene0019_00"
    LabelSource label_source = LabelSource::AUTO;
    bool apply_axis_alignment = true;
};

/// raw_category -> nyu40id from scannetv2-labels.combined.tsv.
bool loadLabelTsv(const std::string& path, std::unordered_map<std::string, int>& raw_to_nyu40,
                  std::string* error = nullptr);

/// axisAlignment (row-major 4x4) from <scan>.txt. Returns false if the file
/// cannot be read or has no axisAlignment line.
bool readAxisAlignment(const std::string& scene_txt_path, Eigen::Matrix4d& alignment,
                       std::string* error = nullptr);

/// Load one ScanNet scan. Returns false and fills `error` on any missing or
/// inconsistent file.
bool loadScanNetScene(const SceneLoadOptions& options, Scene& scene, std::string* error = nullptr);

}  // namespace helix_sim

#endif  // HESFM_HELIX_SIM_SCENE_H
